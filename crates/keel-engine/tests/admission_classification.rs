use std::sync::Arc;

use keel_engine::{
    Admission, Command, DefaultPolicy, Domain, ExternalAdmit, KvPool, KvPoolSpec, Layouts, LeaseId,
    LocalCache, LogicalAnchor, LogicalCopy, Output, RegionId, RejectReason, Replica, ReplicaConfig,
    ReplicaError, ReplicaRuntime, Request, ResourceGrant, SlotRef, StepReplica,
};
use keel_engine_mock::{MockConfig, mock_binary_path};
use keel_engine_protocol::{KindId, SamplingParams};
use keel_render::FinishReason;
use keel_transport::{Fabric, FabricConfig};

#[derive(Default)]
struct NoopOutput;

impl Output for NoopOutput {
    fn append(&self, _epoch: u32, _tokens: &[u32]) -> bool {
        true
    }

    fn finish(&self, _epoch: u32, _reason: FinishReason) -> bool {
        true
    }
}

fn make_request(id: u64, tokens: Vec<u32>, max_new: u32) -> Request {
    Request {
        id,
        tokens,
        media: Vec::new(),
        sampling: SamplingParams::default(),
        max_new_tokens: max_new,
        priority: 0,
        tenant: b"tenant-admit".to_vec(),
        extra: Vec::new(),
        top_logprobs: None,
        output: Arc::new(NoopOutput),
    }
}

fn slots_in(region: RegionId, indices: &[u32]) -> Vec<SlotRef> {
    indices
        .iter()
        .map(|&index| SlotRef {
            region,
            index,
            span: None,
        })
        .collect()
}

fn open_mock_replica(cfg: MockConfig) -> (Replica, RegionId) {
    let mut client =
        keel_engine::SessionDriver::step(cfg.spawn(mock_binary_path()).expect("spawn mock engine"))
            .unwrap();
    let fabric = Fabric::new(FabricConfig::default()).expect("fabric");
    let cache = Arc::new(LocalCache::new(Domain::of(client.capabilities())));
    let layouts = Arc::new(Layouts::default());
    let kv_pool = KvPool::alloc_and_attach(
        &fabric,
        cache.as_ref(),
        &layouts,
        &mut client,
        &KvPoolSpec::default(),
    )
    .expect("alloc kv pool");
    let region0 = kv_pool.workspace().regions[0];
    let replica = Replica::open(
        client,
        kv_pool,
        cache,
        fabric,
        layouts,
        Box::new(DefaultPolicy::default()),
        ReplicaConfig::default(),
    )
    .expect("open replica");
    (replica, region0)
}

fn managed_admit(
    lease: u64,
    matched_pages: u32,
    region: RegionId,
    slots: &[u32],
    loads: Vec<LogicalCopy>,
) -> ExternalAdmit {
    ExternalAdmit {
        restore_pos: None,
        restore_plan: None,
        lease: LeaseId(lease),
        matched_pages,
        page_tables: vec![(KindId(0), slots_in(region, slots))],
        boundary_slots: vec![],
        private_slots: vec![],
        load_ticket: None,
        loads,
        handoff_loads: vec![],
        shared_tickets: vec![],
        first_token: None,
        first_token_logprob: None,
        snapshots: None,
    }
}

#[test]
fn transient_managed_admission_errors_map_to_busy_not_invalid() {
    let (replica, region0) = open_mock_replica(MockConfig {
        page_tokens: 4,
        max_seqs: 1,
        has_boundary: false,
        has_handoff: false,
        export_slots: Some(64),
        ..MockConfig::default()
    });
    let mut step = StepReplica::new(replica).expect("wrap StepReplica");

    // 1. Missing/unmapped remote source region in `layouts.plan(&admit.loads)` -> Busy (NOT Invalid).
    let mut a1 = Admission::local(make_request(501, vec![1, 2, 3, 4], 4));
    a1.grant = ResourceGrant::Managed(Box::new(managed_admit(
        501,
        1,
        region0,
        &[0, 1],
        vec![LogicalCopy {
            kind: KindId(0),
            anchor: LogicalAnchor::Page { index: 0 },
            src: SlotRef {
                region: RegionId(9999),
                index: 0,
                span: None,
            },
            dst: SlotRef {
                region: region0,
                index: 0,
                span: None,
            },
        }],
    )));
    let err1 = step
        .try_accept(Command::Admit(Box::new(a1)))
        .expect_err("unmapped source region must be rejected");
    assert_eq!(
        err1.reason,
        RejectReason::Busy,
        "missing/fenced source region in layouts.plan must map to retryable Busy, not Invalid"
    );

    // 2. Genuine client error (empty prompt) still maps to Invalid.
    let mut a_empty = Admission::local(make_request(502, vec![], 4));
    a_empty.grant = ResourceGrant::Managed(Box::new(managed_admit(502, 0, region0, &[0], vec![])));
    let err_empty = step
        .try_accept(Command::Admit(Box::new(a_empty)))
        .expect_err("empty prompt must be rejected");
    assert_eq!(err_empty.reason, RejectReason::Invalid);

    // 3. Quarantined GPU workspace (`KV workspace has unconfirmed DMA`) -> Busy (NOT Invalid).
    step.managed().unwrap().kv_pool().quarantine_regions();
    let mut a_q = Admission::local(make_request(503, vec![1, 2, 3, 4], 4));
    a_q.grant = ResourceGrant::Managed(Box::new(managed_admit(503, 0, region0, &[0, 1], vec![])));
    let err_q = step
        .try_accept(Command::Admit(Box::new(a_q)))
        .expect_err("quarantined workspace must be rejected");
    assert_eq!(
        err_q.reason,
        RejectReason::Busy,
        "quarantined workspace must map to retryable Busy, not Invalid"
    );
    let err_q_direct = step
        .managed_mut()
        .unwrap()
        .submit_admitted(
            make_request(506, vec![1, 2, 3, 4], 4),
            false,
            managed_admit(506, 0, region0, &[0, 1], vec![]),
        )
        .expect_err("direct submit_admitted on quarantined workspace must fail");
    assert!(
        matches!(err_q_direct, ReplicaError::Busy(_)),
        "expected ReplicaError::Busy for quarantined workspace, got {err_q_direct:?}"
    );

    // 4. Exhausted sequence slots (`no free engine sequence slot`) -> Busy (NOT Invalid).
    let (replica2, region0_b) = open_mock_replica(MockConfig {
        page_tokens: 4,
        max_seqs: 1,
        has_boundary: false,
        has_handoff: false,
        export_slots: Some(64),
        ..MockConfig::default()
    });
    let mut step2 = StepReplica::new(replica2).expect("wrap StepReplica 2");
    let mut a_ok = Admission::local(make_request(504, vec![1, 2, 3, 4], 8));
    a_ok.grant = ResourceGrant::Managed(Box::new(managed_admit(
        504,
        0,
        region0_b,
        &[0, 1, 2],
        vec![],
    )));
    step2
        .try_accept(Command::Admit(Box::new(a_ok)))
        .expect("first admission consumes the only sequence slot");

    let err_slot_direct = step2
        .managed_mut()
        .unwrap()
        .submit_admitted(
            make_request(507, vec![1, 2, 3, 4], 8),
            false,
            managed_admit(507, 0, region0_b, &[3, 4, 5], vec![]),
        )
        .expect_err("direct submit_admitted with no free slots must fail");
    assert!(
        matches!(err_slot_direct, ReplicaError::Busy(_)),
        "expected ReplicaError::Busy for exhausted slots, got {err_slot_direct:?}"
    );

    let mut a_full = Admission::local(make_request(505, vec![1, 2, 3, 4], 8));
    a_full.grant = ResourceGrant::Managed(Box::new(managed_admit(
        505,
        0,
        region0_b,
        &[3, 4, 5],
        vec![],
    )));
    let err_full = step2
        .try_accept(Command::Admit(Box::new(a_full)))
        .expect_err("second admission when full must be rejected");
    assert_eq!(
        err_full.reason,
        RejectReason::Busy,
        "no free engine sequence slot must map to retryable Busy, not Invalid"
    );
}
