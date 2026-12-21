//! Exercise real admission, page leases and fault recovery with synthetic
//! completion events. Round counts are logical steps, never elapsed GPU time.
use keel_engine_mock::MockConfig;
use keel_engine_protocol::{Coverage, SamplingParams};
use keel_protocol::{Envelope, Surface};
use keel_qos::{GroupConfig, QosConfig, QosPolicy};
use keel_router::{
    IngressReturn, NodeId, PageKey, PreprocessedJob, ReplicaRole, ReqId, Router, RouterConfig,
    TierId,
    queue::QueueQuota,
    wire::{RegisterNodeReq, ReplicaRegistration},
};
use keel_sim::replay::{ReplayConfig, ReplayReport, run};

type Cluster = Router<QosPolicy>;

fn add(r: &mut Cluster, name: &str, tier: Option<&str>, pages: u32) -> NodeId {
    let role = if tier.is_some() {
        ReplicaRole::Decode
    } else {
        ReplicaRole::Prefill
    };
    add_with_role(r, name, tier, pages, role)
}

fn add_with_role(
    r: &mut Cluster,
    name: &str,
    tier: Option<&str>,
    pages: u32,
    role: ReplicaRole,
) -> NodeId {
    let capabilities = MockConfig {
        model_id: "replay".into(),
        page_tokens: 64,
        max_seqs: 8,
        has_boundary: false,
        support_spec: false,
        ..Default::default()
    }
    .capabilities();
    let slots_per_kind = capabilities
        .kv_kinds
        .iter()
        .map(|k| {
            if k.coverage == Coverage::EveryPage {
                pages
            } else {
                8
            }
        })
        .collect();
    r.register_node(
        RegisterNodeReq {
            proc_name: name.into(),
            control_ep: "ctrl".into(),
            transport_peer_addr: format!("loopback:{name}"),
            host_mem_bytes: 0,
            preprocess: None,
            host_pools: vec![],
            frontier_pools: Vec::new(),
            link_addr: None,
            replicas: vec![ReplicaRegistration::Managed(
                keel_router::wire::ManagedRegistration {
                    base_slots_per_kind: vec![],
                    active_slots_per_kind: vec![],
                    receipt: None,
                    role,
                    ep_name: "replica".into(),
                    tier: tier.map(TierId::new),
                    slots_per_kind,
                    capabilities,
                    exports: vec![],
                },
            )],
            node_id: None,
            incarnation: Default::default(),
            assignment_generation: 0,
        },
        None,
        None,
    )
    .expect("synthetic registration")
    .node_id
}

fn job(id: u64, tier: &str) -> PreprocessedJob {
    PreprocessedJob {
        trace_id: 0,
        tokenizer_id: None,
        usage_keys: Vec::new(),
        usage_seed: None,
        shared_page_keys: false,
        req_id: ReqId(id),
        model_id: "replay".into(),
        tier: TierId::new(tier),
        cache_domain: None,
        priority: 0,
        tenant: vec![],
        billing: Default::default(),
        tokens: vec![id as u32; 256],
        page_keys: (0..4).map(|i| PageKey(u128::from(id) * 4 + i)).collect(),
        media_spans: vec![],
        media_blobs: vec![],
        sampling: SamplingParams::default(),
        max_new_tokens: 4,
        stop_strings: vec![],
        stream: true,
        include_usage: false,
        logprobs: None,
        envelope: Envelope {
            surface: Surface::Chat,
            anthropic_version: None,
            anthropic_beta: None,
            include: None,
            reasoning_summary: None,
            reasoning_exclude: None,
            thinking_display: None,
            context_window_capped: false,
        },
        engine_extra: Default::default(),
        output_init: vec![],
        policy_meta: vec![],
        ingress: IngressReturn {
            proc_name: "gw".into(),
            ep_id: 1,
            link_addr: None,
        },
    }
}

fn replay(pages: u32, lose_first_prefiller: bool) -> ReplayReport {
    let qos = QosConfig {
        groups: vec![
            GroupConfig {
                tier: "fast".into(),
                priority: 2,
                queue: QueueQuota {
                    reserve_requests: 4,
                    ..Default::default()
                },
                prefill: keel_qos::PrefillConfig { share: 3 },
                decode: keel_qos::DecodeConfig {
                    preempt_batch: 2,
                    ..Default::default()
                },
                ..Default::default()
            },
            GroupConfig {
                tier: "batch".into(),
                priority: 1,
                decode: keel_qos::DecodeConfig {
                    preempt_batch: 1,
                    ..Default::default()
                },
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    let config = RouterConfig {
        max_prefill_queue_requests: 16,
        heartbeat_timeout: None,
        ..Default::default()
    };
    let mut r = QosPolicy::default()
        .with_qos(qos)
        .unwrap()
        .into_router("replay", config)
        .unwrap();
    add(&mut r, "p1", None, pages);
    add(&mut r, "p2", None, pages);
    for t in ["batch", "fast"] {
        add(&mut r, t, Some(t), pages);
    }
    let jobs = (1..=24).map(|id| job(id, if id <= 20 { "batch" } else { "fast" }));
    run(
        r,
        jobs,
        &ReplayConfig {
            cancel: vec![ReqId(12)],
            lose_first_prefiller,
            ..Default::default()
        },
    )
    .expect("synthetic text replay")
}

fn main() {
    for pages in [12, 64] {
        for lost in [false, true] {
            println!(
                "{}",
                serde_json::json!({"pages":pages,"lose_first_prefiller":lost,"result":replay(pages,lost)})
            );
        }
    }
}

#[test]
fn reserved_entries_and_real_page_leases_survive_prefill_loss() {
    for pages in [12, 64] {
        for lost in [false, true] {
            let r = replay(pages, lost);
            assert_eq!(r.accepted["fast"], 4);
            assert_eq!(r.rejected["batch"], 8);
            assert_eq!(r.completed.get("fast"), Some(&4), "{r:?}");
            assert_eq!(r.completed.get("batch"), Some(&11), "{r:?}");
            assert_eq!(r.retries > 0, lost);
            assert_eq!(r.failed + r.unfinished, 0);
            assert!(r.peak_pool_pages > 0 && r.peak_pool_pages <= pages);
        }
    }
}

#[test]
fn replay_handles_partial_pages_cancellation_and_round_limits() {
    let router = || {
        let mut r = QosPolicy::default()
            .into_router("replay", RouterConfig::default())
            .unwrap();
        add(&mut r, "p", None, 64);
        add(&mut r, "d", Some("fast"), 64);
        r
    };
    let mut tiny = job(1, "fast");
    tiny.tokens.truncate(73);
    tiny.page_keys.truncate(1);
    tiny.max_new_tokens = 2;
    let cfg = ReplayConfig {
        cancel: vec![ReqId(2), ReqId(2), ReqId(3)],
        ..Default::default()
    };
    let report = run(router(), [tiny.clone(), job(2, "fast")], &cfg).unwrap();
    assert_eq!(report.cancelled, 1);
    assert_eq!(report.completed["fast"], 1);
    assert_eq!(report.rounds, 4);
    let partial = run(
        router(),
        [tiny.clone()],
        &ReplayConfig {
            max_rounds: 1,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(partial.unfinished, 1);
    let mut hybrid = QosPolicy::default()
        .into_router("replay", RouterConfig::default())
        .unwrap();
    add_with_role(&mut hybrid, "hybrid", Some("fast"), 64, ReplicaRole::Hybrid);
    let local = run(hybrid, [tiny.clone()], &cfg).unwrap();
    assert_eq!(local.completed["fast"], 1);
    assert_eq!(local.rounds, 3);
    assert!(run(router(), [tiny.clone(), tiny], &cfg).is_err());
}
