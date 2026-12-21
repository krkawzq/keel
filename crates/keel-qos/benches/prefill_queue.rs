//! Queue selection only, without directory probes or transport.
use keel_qos::{GroupConfig, QosConfig, QosPolicy};
use keel_router::{
    CacheDomain, NodeId, PoolId, PrefillPolicy, PrefillSchedView, QueuedPrefillView, ReplicaId,
    ReplicaRole, ReplicaState, ReqId, TierId, wire::ReplicaLoadReport,
};
use std::{
    hint::black_box,
    time::{Duration, Instant},
};

fn main() {
    let caps = keel_engine_mock::MockConfig {
        max_seqs: 64,
        ..Default::default()
    }
    .capabilities();
    let r = ReplicaState {
        parallelism: Default::default(),
        registration: None,
        device: None,
        role_generation: 0,
        pending_role: None,
        id: ReplicaId(1),
        node_id: NodeId(1),
        proc_name: "node".into(),
        ep_name: "p".into(),
        role: ReplicaRole::Prefill,
        tier: None,
        domain: CacheDomain::of(&caps),
        capabilities: caps,
        workspace_pool: PoolId(1),
        workspace_regions: vec![],
        load: ReplicaLoadReport {
            replica_id: ReplicaId(1),
            active_seqs: 0,
            queued_tokens: 0,
            active_kv_tokens: 0,
            free_kv_slots: 16384,
            tpot_us: 0,
            healthy: true,
            draining: false,
            sched: Default::default(),
            ..Default::default()
        },
        reserved_seqs: 0,
        reserved_kv_tokens: 0,
        prefill_work: Default::default(),
        free_handoff_slots: u32::MAX,
        healthy: true,
        draining: false,
        admin_draining: false,
        replica_epoch: 0,
        health_state: Default::default(),
    };
    let tiers = ["fast", "normal", "bulk"].map(TierId::new);
    let cfg = QosConfig {
        groups: tiers
            .iter()
            .enumerate()
            .map(|(index, t)| GroupConfig {
                priority: index as _,
                tier: t.0.clone(),
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    };
    let mut policy = QosPolicy::default().with_qos(cfg).unwrap();
    for depth in [64usize, 512, 4096] {
        let queued: Vec<_> = (0..depth)
            .map(|i| {
                let page_count = (1 + (i * 503) % 2048) as u32;
                QueuedPrefillView {
                    req_id: ReqId(i as u64),
                    domain: Some(&r.domain),
                    placed: None,
                    model_id: r.model_id(),
                    tier: &tiers[i % 3],
                    priority: 0,
                    prompt_tokens: r.domain.page_tokens * page_count,
                    page_count,
                    has_media: false,
                    prefix_hit: Default::default(),
                    wait_time: Duration::from_micros(((depth - i) * 900) as u64),
                    policy_meta: &[],
                }
            })
            .collect();
        let view = PrefillSchedView {
            queued: &queued,
            replicas: &[&r],
            decode_tiers: &[],
        };
        let mut times = Vec::with_capacity(500);
        let mut check = 0;
        for n in 0..520 {
            let start = Instant::now();
            let plan = black_box(policy.schedule_prefill(black_box(&view)));
            if n >= 20 {
                times.push(start.elapsed().as_nanos());
            }
            assert_eq!(plan.len(), 16);
            check += plan.iter().map(|p| p.req_id.0).sum::<u64>();
        }
        times.sort_unstable();
        println!(
            "depth={depth} p50_ns={} p99_ns={} checksum={check}",
            times[249], times[494]
        );
    }
}
