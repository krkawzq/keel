use keel_engine_mock::MockConfig;
use keel_engine_protocol::{Coverage, SamplingParams};
use keel_models::custom::{
    billing::{BillingBasis, BillingConfig, PendingPressure, Unsalted, prepare_keys},
    config::{Empty, Profile},
};
use keel_protocol::{Envelope, Surface};
use keel_qos::QosPolicy;
use keel_qos::cost::{ComputeProfile, CostConfig};
use keel_router::wire::{RegisterNodeReq, ReplicaRegistration};
use keel_router::{
    IngressReturn, PageKey, PreprocessedJob, ReplicaId, ReplicaRole, ReqId, Router, RouterAction,
    RouterConfig, TierId,
};

#[derive(Clone, Debug, Default)]
struct TestProfile;

impl Profile for TestProfile {
    const MODEL_ID: &'static str = "m";
    type ModelOptions = Empty;
    type Hardware = Empty;
    type ReplicaOptions = Empty;
}

type MasterConfig = keel_models::custom::config::MasterConfig<TestProfile>;
type Billing = keel_models::custom::billing::Billing;

fn job() -> PreprocessedJob {
    PreprocessedJob {
        trace_id: 0,
        tokenizer_id: None,
        usage_keys: Vec::new(),
        usage_seed: None,
        shared_page_keys: false,
        cache_domain: None,
        req_id: ReqId(1),
        model_id: "m".into(),
        tier: TierId::new("fast"),
        priority: 0,
        tenant: vec![],
        billing: Default::default(),
        tokens: vec![42; 1024],
        page_keys: (0..16).map(PageKey).collect(),
        media_spans: Vec::new(),
        media_blobs: Vec::new(),
        sampling: SamplingParams::default(),
        max_new_tokens: 16,
        stop_strings: Vec::new(),
        stream: true,
        include_usage: true,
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
        output_init: Vec::new(),
        policy_meta: Vec::new(),
        ingress: IngressReturn {
            proc_name: "gw".into(),
            ep_id: 1,
            link_addr: None,
        },
    }
}

type TestRouter = Router<QosPolicy>;

fn register(r: &mut TestRouter, node: &str, role: ReplicaRole, pages: u32) -> ReplicaId {
    register_at(r, node, role, pages, "fast")
}

fn register_at(
    r: &mut TestRouter,
    node: &str,
    role: ReplicaRole,
    pages: u32,
    tier: &str,
) -> ReplicaId {
    register_domain(r, node, role, pages, tier, 1)
}

fn register_domain(
    r: &mut TestRouter,
    node: &str,
    role: ReplicaRole,
    pages: u32,
    tier: &str,
    domain: u128,
) -> ReplicaId {
    register_device(r, node, role, pages, tier, domain, None)
}

fn register_device(
    r: &mut TestRouter,
    node: &str,
    role: ReplicaRole,
    pages: u32,
    tier: &str,
    domain: u128,
    device: Option<&str>,
) -> ReplicaId {
    let mut caps = MockConfig {
        extra_features: vec![keel_engine_protocol::VISION_BATCH_V1.into()],
        cache_compat: format!("{domain:032x}"),
        model_id: "m".into(),
        page_tokens: 64,
        max_seqs: 8,
        has_boundary: false,
        has_handoff: true,
        ..Default::default()
    }
    .capabilities();
    if let Some(device) = device {
        caps.extensions["device"] = serde_json::json!(device);
    }
    let slots = caps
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
            proc_name: node.into(),
            control_ep: "ctrl".into(),
            link_addr: None,
            transport_peer_addr: format!("loopback:{node}"),
            host_mem_bytes: 0,
            preprocess: None,
            host_pools: vec![],
            frontier_pools: Vec::new(),
            replicas: vec![ReplicaRegistration::Managed(
                keel_router::wire::ManagedRegistration {
                    base_slots_per_kind: vec![],
                    active_slots_per_kind: vec![],
                    receipt: None,
                    role,
                    tier: role.can_decode().then(|| TierId::new(tier)),
                    ep_name: "rep".into(),
                    capabilities: caps,
                    slots_per_kind: slots,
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
    .unwrap()
    .replicas[0]
        .replica_id
}

fn place(remote_tpot_us: u32, handoff_us: u64, decode_slots: u32) -> bool {
    let mut policy = QosPolicy::default();
    policy.cost.handoff_us = handoff_us;
    let mut r = Router::new(policy, RouterConfig::default());
    let h = register(&mut r, "h", ReplicaRole::Hybrid, 64);
    let d = register(&mut r, "d", ReplicaRole::Decode, decode_slots);
    r.cluster_mut().replica_mut(h).unwrap().load.tpot_us = 10_000;
    r.cluster_mut().replica_mut(d).unwrap().load.tpot_us = remote_tpot_us;
    assert!(r.submit_job(job()).accepted);
    r.step();
    r.take_actions()
        .into_iter()
        .find_map(|a| {
            if let RouterAction::RunPrefill { cmd, .. } = a {
                assert_eq!(cmd.replica_id, h);
                Some(cmd.local.is_some())
            } else {
                None
            }
        })
        .unwrap()
}

#[test]
fn fast_decode_samples_still_charge_for_the_next_reservation() {
    let mut r = Router::new(QosPolicy::default(), RouterConfig::default());
    let id = register(&mut r, "d", ReplicaRole::Decode, 64);
    let rep = r.cluster_mut().replica_mut(id).unwrap();
    let cost = CostConfig::default();
    let idle = cost.estimator(None).decode_us(rep, 512, 64);
    rep.load.active_seqs = 1;
    rep.load.tpot_us = 1_000;
    let active = cost.estimator(None).decode_us(rep, 512, 64);
    assert!(active > idle);
    rep.reserved_seqs = 1;
    let reserved = cost.estimator(None).decode_us(rep, 512, 64);
    assert!(reserved > active);
    rep.load.tpot_us = 10_000;
    assert!(cost.estimator(None).decode_us(rep, 512, 64) > reserved);
    rep.load.active_kv_tokens = 100_000;
    rep.reserved_kv_tokens = 1_000;
    assert_eq!(
        cost.estimator(None).decode_us(rep, 1_000, 2),
        10_000 + 100 + 2
    );
}

#[test]
fn hybrid_compares_continuation_cost_only_against_feasible_decoders() {
    assert!(!place(1_000, 0, 64));
    assert!(place(12_000, 0, 64));
    assert!(place(1_000, 2_000_000, 64));
    assert!(place(1_000, 0, 4));
}

#[test]
fn small_empty_workspace_does_not_starve_a_feasible_prefill() {
    let mut r = Router::new(QosPolicy::default(), RouterConfig::default());
    register(&mut r, "small", ReplicaRole::Prefill, 4);
    let large = register(&mut r, "large", ReplicaRole::Prefill, 64);
    r.cluster_mut()
        .replica_mut(large)
        .unwrap()
        .prefill_work
        .insert(
            keel_router::LeaseId(u64::MAX),
            keel_router::cluster::PrefillWork::new(4096, 4096),
        );
    register(&mut r, "decoder", ReplicaRole::Decode, 64);
    assert!(r.submit_job(job()).accepted);
    r.step();
    assert!(
        r.take_actions()
            .into_iter()
            .any(|a| matches!(a,RouterAction::RunPrefill{cmd,..} if cmd.replica_id==large))
    );
}

#[test]
fn cost_uses_execution_width_and_charges_vision_and_live_stream_interference() {
    let mut r = Router::new(QosPolicy::default(), RouterConfig::default());
    let id = register(&mut r, "h", ReplicaRole::Hybrid, 64);
    let rep = r.cluster_mut().replica_mut(id).unwrap();
    let cost = CostConfig {
        profiles: [2, 4, 8, 16]
            .into_iter()
            .map(|width| keel_qos::cost::ProfileRule {
                tp: Some(width),
                profile: ComputeProfile {
                    prefill_ns_per_token: 8000 / u64::from(width),
                    ..Default::default()
                },
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    };
    for width in [2, 4, 8, 16] {
        rep.parallelism.tp = width;
        assert_eq!(
            cost.estimator(None).prefill_us(rep, 1024, 0),
            8192 / width as u64
        );
    }
    let idle = cost.estimator(None).prefill_us(rep, 1024, 512);
    assert!(idle > cost.estimator(None).prefill_us(rep, 1024, 0));
    rep.load.active_seqs = 2;
    assert!(cost.estimator(None).prefill_us(rep, 1024, 512) > idle);
    assert!(
        toml::from_str::<CostConfig>("remote_bytes_per_us = 0")
            .unwrap()
            .validate()
            .is_err()
    );
}

#[path = "routing/projection.rs"]
mod projection;
#[path = "routing/rules.rs"]
mod rules;
#[path = "routing/sharing.rs"]
mod sharing;

fn tiered_router(max_p: u32) -> TestRouter {
    use keel_qos::{GroupConfig, QosConfig, QosPlanner};
    let config = QosConfig {
        groups: vec![
            GroupConfig {
                tier: "fast".into(),
                priority: 20,
                prefill: keel_qos::PrefillConfig { share: 3 },
                decode: keel_qos::DecodeConfig {
                    preempt_batch: 2,
                    ..Default::default()
                },
                ..Default::default()
            },
            GroupConfig {
                tier: "batch".into(),
                priority: 10,
                prefill: keel_qos::PrefillConfig { share: 1 },
                decode: keel_qos::DecodeConfig {
                    preempt_batch: 1,
                    ..Default::default()
                },
                ..Default::default()
            },
        ],
        max_active_prefills: Some(max_p),
        max_admitted_kv_pages: Some(128),
        ..Default::default()
    };
    config.validate().unwrap();
    let policy = QosPolicy::default().with_qos(config.clone()).unwrap();
    let mut router = Router::new(policy, RouterConfig::default());
    router.set_resource_policy(QosPlanner::new("m".into(), config, CostConfig::default()));
    router
}

#[test]
fn admission_interleaves_tiers_by_uncached_work_and_preserves_local_group_policy() {
    let mut r = tiered_router(4);
    let p = register(&mut r, "prefill", ReplicaRole::Prefill, 256);
    register(&mut r, "high", ReplicaRole::Decode, 256);
    register_at(&mut r, "low", ReplicaRole::Decode, 256, "batch");
    for k in 0..16 {
        let mut j = job();
        j.req_id = ReqId(k + 1);
        if k < 8 {
            j.tier = TierId::new("batch");
            j.priority = i32::MAX;
        }
        assert!(r.submit_job(j).accepted);
    }
    r.step();
    let jobs: Vec<_> = r
        .take_actions()
        .into_iter()
        .filter_map(|a| match a {
            RouterAction::RunPrefill { cmd, .. } => Some(cmd),
            _ => None,
        })
        .collect();
    assert_eq!(jobs.len(), 4);
    assert_eq!(r.prefill_queue_len(), 12);
    assert_eq!(r.resources()[&p].active_prefill_pages, 64);
    assert_eq!(
        jobs.iter()
            .filter(|cmd| cmd.job.tier.as_str() == "fast")
            .count(),
        3
    );
    for cmd in jobs {
        let fast = cmd.job.tier.as_str() == "fast";
        assert_eq!(cmd.job.priority, if fast { 20 } else { 10 });
        assert_eq!(cmd.directive.group.unwrap().share, if fast { 3 } else { 1 });
        assert_eq!(cmd.directive.cost, CostConfig::default().default.curve());
    }
}

#[test]
fn identical_tiers_in_independent_pools_do_not_spend_one_anothers_shares() {
    let mut r = tiered_router(1);
    for domain in [1u128, 2] {
        let p = register_domain(
            &mut r,
            &format!("p{domain}"),
            ReplicaRole::Prefill,
            256,
            "fast",
            domain,
        );
        for (i, tier) in ["fast", "batch"].into_iter().enumerate() {
            register_domain(
                &mut r,
                &format!("{tier}{domain}"),
                ReplicaRole::Decode,
                256,
                tier,
                domain,
            );
            let mut j = job();
            j.cache_domain = Some(r.cluster().replica(p).unwrap().domain.clone());
            j.req_id = ReqId(domain as u64 * 2 + i as u64);
            j.tier = TierId::new(tier);
            assert!(r.submit_job(j).accepted);
        }
    }
    r.step();
    let mut admitted = r
        .take_actions()
        .into_iter()
        .filter_map(|a| match a {
            RouterAction::RunPrefill { cmd, .. } => Some(cmd.job.req_id.0),
            _ => None,
        })
        .collect::<Vec<_>>();
    admitted.sort_unstable();
    assert_eq!(admitted, [2, 4]);
}

#[test]
fn cancelling_an_attempt_returns_only_its_unsubmitted_prefill_forecast() {
    for (sent, measured, expected) in [(false, 0, 2), (true, 0, 2), (true, 32, 3)] {
        let mut r = tiered_router(1);
        let p = register(&mut r, "p", ReplicaRole::Prefill, 256);
        register(&mut r, "d", ReplicaRole::Decode, 256);
        register_at(&mut r, "b", ReplicaRole::Decode, 256, "batch");
        for id in 1..=3 {
            let mut j = job();
            j.req_id = ReqId(id);
            if id == 3 {
                j.tier = TierId::new("batch");
            }
            assert!(r.submit_job(j).accepted);
        }
        r.step();
        if sent {
            assert!(r.take_actions().into_iter().any(|a| matches!(a,
                RouterAction::RunPrefill { cmd, .. } if cmd.job.req_id == ReqId(1))));
            let hb = keel_router::wire::NodeHeartbeatMsg {
                generation: 0,
                node_id: r.cluster().replica(p).unwrap().node_id,
                group_usage: vec![(
                    p,
                    vec![keel_scheduling::GroupUsage {
                        id: 1,
                        submitted: measured,
                        submitted_ns: measured * 15000,
                        ..Default::default()
                    }],
                )],
                preprocess: None,
                replicas: vec![],
                incarnation: Default::default(),
                transfer_lanes: Default::default(),
            };
            r.apply_heartbeat(&hb);
            r.apply_heartbeat(&hb);
        }
        r.cancel_job(ReqId(1));
        r.step();
        let dispatched = r
            .take_actions()
            .into_iter()
            .filter_map(|a| match a {
                RouterAction::RunPrefill { cmd, .. } => Some(cmd.job.req_id.0),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(dispatched, [expected], "sent={sent}, measured={measured}");
    }
}

#[test]
fn rejoining_a_prefill_pool_does_not_replay_cumulative_usage() {
    let mut r = tiered_router(1);
    let p = register(&mut r, "p", ReplicaRole::Prefill, 256);
    register(&mut r, "p2", ReplicaRole::Prefill, 256);
    register(&mut r, "d", ReplicaRole::Decode, 256);
    register_at(&mut r, "b", ReplicaRole::Decode, 256, "batch");
    let heartbeat = keel_router::wire::NodeHeartbeatMsg {
        generation: 0,
        node_id: r.cluster().replica(p).unwrap().node_id,
        group_usage: vec![(
            p,
            vec![keel_scheduling::GroupUsage {
                id: 1,
                submitted: 9000,
                submitted_ns: 9000 * 15000,
                ..Default::default()
            }],
        )],
        preprocess: None,
        replicas: vec![],
        incarnation: Default::default(),
        transfer_lanes: Default::default(),
    };
    r.apply_heartbeat(&heartbeat);
    r.cluster_mut().replica_mut(p).unwrap().admin_draining = true;
    for id in 1..=3 {
        let mut j = job();
        j.req_id = ReqId(id);
        if id == 3 {
            j.tier = TierId::new("batch");
        }
        assert!(r.submit_job(j).accepted);
    }
    r.step();
    r.take_actions();
    r.cancel_job(ReqId(1));
    r.cluster_mut().replica_mut(p).unwrap().admin_draining = false;
    r.apply_heartbeat(&heartbeat);
    r.policy_mut().selection.prefill_batch = 1;
    r.step();
    assert!(r.take_actions().into_iter().any(|a| matches!(a,
        RouterAction::RunPrefill { cmd, .. } if cmd.job.req_id == ReqId(2))));
}

#[test]
fn unknown_tiers_and_oversize_prompts_do_not_pin_pages() {
    let mut r = tiered_router(1);
    register(&mut r, "p", ReplicaRole::Prefill, 256);
    register(&mut r, "d", ReplicaRole::Decode, 256);
    let mut bad = job();
    bad.tier = TierId::new("unknown");
    assert_eq!(r.submit_job(bad).reject_error.unwrap().code, "unknown_tier");
    let mut huge = job();
    huge.tokens = vec![1; 129 * 64];
    huge.page_keys = (0..129).map(PageKey).collect();
    assert!(!r.submit_job(huge).accepted);
    assert_eq!(r.prefill_queue_len(), 0);
    assert_eq!(r.prefill_queue_pinned_pages(), 0);
}

#[test]
fn per_replica_admission_limits_redirect_to_idle_capacity() {
    let mut r = tiered_router(1);
    let a = register(&mut r, "a", ReplicaRole::Prefill, 256);
    let b = register(&mut r, "b", ReplicaRole::Prefill, 256);
    let d = register(&mut r, "d", ReplicaRole::Decode, 256);
    r.cluster_mut().replica_mut(b).unwrap().prefill_work.insert(
        keel_router::LeaseId(u64::MAX),
        keel_router::cluster::PrefillWork::new(8192, 8192),
    );
    for k in 1..=4 {
        let mut j = job();
        j.req_id = ReqId(k);
        assert!(r.submit_job(j).accepted);
    }
    r.step();
    assert_eq!(r.resources()[&a].active_prefills, 1);
    assert_eq!(r.resources()[&b].active_prefills, 1);
    assert_eq!(r.resources()[&d].limits.decode, Some(2));
    assert_eq!(r.prefill_queue_len(), 2);
}

#[test]
fn last_home_decoder_returns_on_fresh_demand_and_keeps_its_workspace() {
    use keel_qos::{GroupConfig, QosConfig, QosPlanner};
    let config = QosConfig {
        groups: vec![
            GroupConfig {
                tier: "fast".into(),
                priority: 10,
                decode: keel_qos::DecodeConfig {
                    preempt_batch: 1,
                    ..Default::default()
                },
                ..Default::default()
            },
            GroupConfig {
                tier: "batch".into(),
                priority: 1,
                borrowing: keel_qos::BorrowingConfig {
                    min_replicas: 0,
                    ..Default::default()
                },
                decode: keel_qos::DecodeConfig {
                    preempt_batch: 2,
                    ..Default::default()
                },
                ..Default::default()
            },
        ],
        rebalance: keel_qos::RebalanceConfig {
            enabled: true,
            pd_balance: false,
            sustain_ms: 0,
            cooldown_ms: 0,
            ..Default::default()
        },
        ..Default::default()
    };
    let planner = || QosPlanner::new("m".into(), config.clone(), CostConfig::default());
    let mut r = Router::new(
        QosPolicy::default().with_qos(config.clone()).unwrap(),
        RouterConfig::default(),
    );
    r.set_resource_policy(planner());
    register(&mut r, "h", ReplicaRole::Hybrid, 256);
    let donor = register_at(&mut r, "donor", ReplicaRole::Decode, 256, "batch");
    let workspace = r.cluster().replica(donor).unwrap().workspace_pool;
    assert!(r.submit_job(job()).accepted);
    r.step();
    assert!(
        r.take_actions()
            .iter()
            .any(|a| matches!(a, RouterAction::RunPrefill{cmd,..} if cmd.local.is_some()))
    );
    let mut more = job();
    more.req_id = ReqId(2);
    assert!(r.submit_job(more).accepted);
    // Replacing the planner requests an immediate capacity sample.
    r.set_resource_policy(planner());
    r.step();
    let role = |r: &mut TestRouter| {
        r.take_actions()
            .into_iter()
            .find_map(|a| match a {
                RouterAction::SetReplicaRole(cmd) => Some(cmd),
                _ => None,
            })
            .expect("missing role transition")
    };
    let loan = role(&mut r);
    assert_eq!(loan.replica_id, donor);
    assert_eq!(loan.tier, Some(TierId::new("fast")));
    r.on_replica_role_applied(&loan);
    assert_eq!(r.resources()[&donor].home_tier, Some(TierId::new("batch")));
    let mut pending = job();
    pending.req_id = ReqId(3);
    pending.tier = TierId::new("batch");
    assert!(r.submit_job(pending).accepted);
    r.step();
    let recall = role(&mut r);
    assert_eq!(recall.replica_id, donor);
    assert_eq!(recall.tier, Some(TierId::new("batch")));
    r.on_replica_role_applied(&recall);
    r.step();
    assert_eq!(
        r.cluster().replica(donor).unwrap().workspace_pool,
        workspace
    );
    assert!(
        r.take_actions()
            .iter()
            .any(|a| matches!(a, RouterAction::RunPrefill{cmd,..} if cmd.job.req_id==ReqId(3)))
    );
}

#[test]
fn managed_only_declares_served_tiers_and_rejects_ambiguous_configuration() {
    let toml = r#"
[gateway]
default_tier="a"
[[router.qos.groups]]
tier="a"
priority=2
[[router.qos.groups]]
tier="b"
priority=1
[roles.decode]
replicas_per_node=2
replica_tiers=["a","b"]
"#;
    let cfg = MasterConfig::from_toml_str(toml).unwrap();
    assert_eq!(cfg.roles.decode.unwrap().replica_tiers, ["a", "b"]);
    assert!(MasterConfig::from_toml_str(&toml.replace("node=2", "node=3")).is_err());
    assert!(MasterConfig::from_toml_str(&toml.replace("a\",\"b", "a\",\"c")).is_err());
    assert!(
        MasterConfig::from_toml_str(&format!("{toml}\n[router.role_balance]\nenabled=true"))
            .is_err()
    );
}

#[test]
fn standby_tier_waits_for_a_compatible_donor_without_allocating_prompt_kv() {
    use keel_qos::{GroupConfig, QosConfig, QosPlanner};
    let config = QosConfig {
        groups: vec![
            GroupConfig {
                tier: "fast".into(),
                priority: 10,
                borrowing: keel_qos::BorrowingConfig {
                    queue_on_failover: true,
                    overflow_nodes: vec!["spare".into()],
                    borrow_from: vec!["batch".into()],
                    ..Default::default()
                },
                ..Default::default()
            },
            GroupConfig {
                tier: "batch".into(),
                priority: 1,
                borrowing: keel_qos::BorrowingConfig {
                    min_replicas: 1,
                    ..Default::default()
                },
                ..Default::default()
            },
        ],
        rebalance: keel_qos::RebalanceConfig {
            enabled: true,
            pd_balance: false,
            ..Default::default()
        },
        ..Default::default()
    };
    config.validate().unwrap();
    let mut r = Router::new(
        QosPolicy::default().with_qos(config.clone()).unwrap(),
        RouterConfig {
            reject_when_no_healthy_replicas: true,
            ..Default::default()
        },
    );
    r.set_resource_policy(QosPlanner::new("m".into(), config, CostConfig::default()));
    let p = register(&mut r, "p", ReplicaRole::Prefill, 64);
    register_at(&mut r, "base", ReplicaRole::Decode, 64, "batch");
    assert!(!r.submit_job(job()).accepted);
    let donor = register_at(&mut r, "spare", ReplicaRole::Decode, 64, "batch");
    assert!(
        r.cluster_info()
            .routes
            .iter()
            .any(|(_, t, _, _)| t.as_str() == "fast")
    );
    assert!(r.submit_job(job()).accepted);
    r.step();
    assert_eq!(r.resources()[&p].active_prefill_pages, 0);
    assert_eq!(r.prefill_queue_len(), 1);
    let cmd = r
        .take_actions()
        .into_iter()
        .find_map(|a| match a {
            RouterAction::SetReplicaRole(op) => Some(op),
            _ => None,
        })
        .unwrap();
    assert_eq!(cmd.replica_id, donor);
    assert_eq!(cmd.tier, Some(TierId::new("fast")));
    r.on_replica_role_applied(&cmd);
    r.step();
    assert!(
        r.take_actions()
            .iter()
            .any(|a| matches!(a,RouterAction::RunPrefill{cmd,..} if cmd.job.req_id==ReqId(1)))
    );
}

#[test]
fn group_wait_budget_expires_behind_a_blocked_fifo_head_and_is_counted_once() {
    use keel_qos::{GroupConfig, QosConfig, QosPlanner};
    use std::time::Duration;
    let config = QosConfig {
        groups: vec![
            GroupConfig {
                tier: "fast".into(),
                priority: 10,
                max_queue_wait_ms: Some(10),
                ..Default::default()
            },
            GroupConfig {
                tier: "batch".into(),
                priority: 1,
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    let mut r = Router::new(
        QosPolicy::default().with_qos(config.clone()).unwrap(),
        RouterConfig {
            reject_when_no_healthy_replicas: false,
            queue_timeout: Duration::ZERO,
            ..Default::default()
        },
    );
    r.set_resource_policy(QosPlanner::new("m".into(), config, CostConfig::default()));
    let mut head = job();
    head.tier = TierId::new("batch");
    head.req_id = ReqId(30);
    assert!(r.submit_job(head).accepted);
    assert!(r.submit_job(job()).accepted);
    std::thread::sleep(Duration::from_millis(15));
    r.step();
    r.step();
    let load = r.admin_cluster_status().group_load;
    let fast = load.iter().find(|g| g.tier.as_str() == "fast").unwrap();
    assert_eq!((fast.prefill_timeouts, fast.prefill_queue_cancels), (1, 0));
    assert_eq!(r.prefill_queue_len(), 1);
    assert!(r.contains_request(ReqId(30)));
    assert!(!r.contains_request(ReqId(1)));
    r.cancel_job(ReqId(30));
    r.cancel_job(ReqId(30));
    let status = r.admin_cluster_status();
    let batch = status
        .group_load
        .iter()
        .find(|g| g.tier.as_str() == "batch")
        .unwrap();
    assert_eq!(
        (batch.prefill_queue_cancels, batch.prefill_timeouts),
        (1, 0)
    );
    assert_eq!(r.prefill_queue_len(), 0);
}

#[test]
fn prefill_lookahead_is_shared_across_workers_ticks_and_isolated_by_tier() {
    let mut r = tiered_router(8);
    register(&mut r, "p1", ReplicaRole::Prefill, 256);
    register(&mut r, "p2", ReplicaRole::Prefill, 256);
    register(&mut r, "fast", ReplicaRole::Decode, 256);
    register_at(&mut r, "batch", ReplicaRole::Decode, 256, "batch");
    let submit = |r: &mut TestRouter, id, tier: &str| {
        let mut j = job();
        j.req_id = ReqId(id);
        j.tier = TierId::new(tier);
        assert!(r.submit_job(j).accepted);
    };
    for id in 1..=8 {
        submit(&mut r, id, "batch");
    }
    r.step();
    let sent = |r: &mut TestRouter| {
        r.take_actions()
            .into_iter()
            .filter_map(|a| match a {
                RouterAction::RunPrefill { cmd, .. } => Some(cmd.job.tier),
                _ => None,
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(sent(&mut r), vec![TierId::new("batch"); 2]);
    for id in 9..=12 {
        submit(&mut r, id, "fast");
    }
    r.step();
    assert_eq!(sent(&mut r), vec![TierId::new("fast"); 3]);
    r.step();
    assert!(sent(&mut r).is_empty());
    assert_eq!(r.prefill_queue_len(), 7);
}

#[test]
fn role_planning_skips_a_vision_pinned_prefiller_without_spending_the_cooldown() {
    use keel_qos::{GroupConfig, QosConfig, QosPlanner};
    let config = QosConfig {
        groups: vec![GroupConfig {
            tier: "fast".into(),
            decode: keel_qos::DecodeConfig {
                preempt_batch: 1,
                ..Default::default()
            },
            ..Default::default()
        }],
        rebalance: keel_qos::RebalanceConfig {
            enabled: true,
            sustain_ms: 0,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut r = Router::new(
        QosPolicy::default().with_qos(config.clone()).unwrap(),
        RouterConfig::default(),
    );
    let a = register(&mut r, "a", ReplicaRole::Prefill, 256);
    let b = register(&mut r, "b", ReplicaRole::Prefill, 256);
    register(&mut r, "d", ReplicaRole::Decode, 256);
    let mut media = job();
    media.media_spans.push(keel_router::MediaSpanInput {
        media_id: [7; 16],
        start_token: 0,
        end_token: 2,
    });
    assert!(r.submit_job(media).accepted);
    r.step();
    assert!(r.vision_pending_for(a));
    assert_eq!(r.resources()[&a].active_prefill_pages, 0);
    r.take_actions();
    for id in 2..=3 {
        let mut text = job();
        text.req_id = ReqId(id);
        assert!(r.submit_job(text).accepted);
    }
    r.step();
    r.take_actions();
    r.set_resource_policy(QosPlanner::new("m".into(), config, CostConfig::default()));
    r.step();
    assert!(r.vision_pending_for(a));
    assert_eq!(
        r.cluster().replica(b).unwrap().pending_role,
        Some(ReplicaRole::Decode)
    );
}

#[test]
fn vision_ready_rechecks_hybrid_continuation_after_remote_admission_pauses() {
    use keel_router::{
        resource::AdmissionLimits,
        wire::{AdminReplicaResourceReq, VisionResult},
    };
    let mut r = tiered_router(4);
    let hybrid = register(&mut r, "hybrid", ReplicaRole::Hybrid, 256);
    let remote = register(&mut r, "remote", ReplicaRole::Decode, 256);
    r.cluster_mut().replica_mut(hybrid).unwrap().load.tpot_us = 20_000;
    r.cluster_mut().replica_mut(remote).unwrap().load.tpot_us = 1_000;
    let mut media = job();
    media.media_spans.push(keel_router::MediaSpanInput {
        media_id: [5; 16],
        start_token: 0,
        end_token: 2,
    });
    assert!(r.submit_job(media).accepted);
    r.step();
    assert!(r.vision_pending_for(hybrid));
    assert_eq!(r.resources()[&hybrid].active_decodes, 0);
    let attempt = take_vision_attempt(&mut r, &[(ReqId(1), hybrid)]);
    r.update_replica_resource(AdminReplicaResourceReq {
        replica_id: remote,
        expected_generation: r.cluster().replica(remote).unwrap().role_generation,
        locked: None,
        limits: Some(AdmissionLimits {
            decode: Some(0),
            ..Default::default()
        }),
        ..Default::default()
    })
    .unwrap();
    r.on_vision_result(VisionResult {
        attempt,
        req_id: ReqId(1),
        replica_id: hybrid,
        error: None,
    });
    r.step();
    assert!(r.take_actions().iter().any(|a| matches!(a, RouterAction::RunPrefill {cmd,..} if cmd.replica_id == hybrid && cmd.local.is_some())));
    assert_eq!(r.resources()[&hybrid].active_decodes, 1);
}

#[test]
fn tier_reserves_protect_slots_bytes_and_pins_without_evicting_admitted_work() {
    use keel_qos::{GroupConfig, QosConfig, QosPlanner};
    use keel_router::{HandoffDesc, queue::QueueQuota, wire::PrefillDoneMsg};
    let config = RouterConfig {
        max_prefill_queue_requests: 4,
        max_prefill_queue_bytes: 100_000,
        max_pinned_queue_pages: 16,
        min_gather_tokens: 0,
        ..Default::default()
    };
    let mut qos = QosConfig {
        groups: vec![
            GroupConfig {
                tier: "fast".into(),
                priority: 10,
                queue: QueueQuota {
                    reserve_requests: 1,
                    reserve_bytes: 20_000,
                    reserve_pin_pages: 16,
                    ..Default::default()
                },
                ..Default::default()
            },
            GroupConfig {
                tier: "batch".into(),
                priority: 1,
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    qos.validate_queue(&config).unwrap();
    qos.groups[1].queue.reserve_pin_pages = 1;
    assert!(qos.validate_queue(&config).is_err());
    qos.groups[1].queue.reserve_pin_pages = 0;
    let mut r = Router::new(QosPolicy::default().with_qos(qos.clone()).unwrap(), config);
    r.set_resource_policy(QosPlanner::new(
        "m".into(),
        qos.clone(),
        CostConfig::default(),
    ));
    let p = register(&mut r, "p", ReplicaRole::Prefill, 256);
    register(&mut r, "d", ReplicaRole::Decode, 256);
    register_at(&mut r, "slow", ReplicaRole::Decode, 256, "batch");
    let seed = job();
    let sealed = seed.page_keys.iter().map(|k| (*k, Vec::new())).collect();
    assert!(r.submit_job(seed).accepted);
    r.step();
    let cmd = r
        .take_actions()
        .into_iter()
        .find_map(|a| {
            if let RouterAction::RunPrefill { cmd, .. } = a {
                Some(cmd)
            } else {
                None
            }
        })
        .unwrap();
    r.on_prefill_done(PrefillDoneMsg {
        handoff: HandoffDesc {
            req_id: ReqId(1),
            prefill_node: r.cluster().replica(p).unwrap().node_id,
            prefill_replica: p,
            prefill_lease: cmd.lease,
            first_token: 1,
            first_token_logprob: None,
            sealed_pages: 16,
            tail_pages: vec![],
            state_slots: vec![],
            prompt_usage: Default::default(),
        },
        sealed,
        error: None,
    });
    r.cancel_job(ReqId(1));
    let mut batch = job();
    batch.tier = TierId::new("batch");
    batch.req_id = ReqId(2);
    batch.policy_meta = vec![0; 80_000];
    assert_eq!(
        r.submit_job(batch.clone()).reject_error.unwrap().code,
        "tier_queue_memory_full"
    );
    batch.policy_meta.clear();
    for id in 2..=4 {
        batch.req_id = ReqId(id);
        assert!(r.submit_job(batch.clone()).accepted);
    }
    batch.req_id = ReqId(5);
    assert_eq!(
        r.submit_job(batch.clone()).reject_error.unwrap().code,
        "tier_queue_full"
    );
    assert_eq!(r.prefill_queue_pinned_pages(), 0);
    let mut fast = job();
    fast.req_id = ReqId(6);
    assert!(r.submit_job(fast.clone()).accepted);
    assert_eq!(r.prefill_queue_pinned_pages(), 16);
    let groups = r.admin_cluster_status().group_load;
    let slow = groups.iter().find(|g| g.tier.as_str() == "batch").unwrap();
    assert_eq!(
        (
            slow.prefill_queue_rejected,
            slow.prefill_queued,
            slow.prefill_queue_pinned_pages
        ),
        (2, 3, 0)
    );
    r.cancel_job(ReqId(6));
    assert_eq!(r.prefill_queue_pinned_pages(), 0);
    assert!(!r.submit_job(batch.clone()).accepted);
    r.cancel_job(ReqId(3));
    assert!(r.submit_job(batch).accepted);
    assert!(r.submit_job(fast).accepted);
    assert_eq!(r.prefill_queue_pinned_pages(), 16);
}

#[test]
fn independent_domains_can_drain_concurrently_and_publish_their_reasons() {
    use keel_qos::{GroupConfig, QosConfig, QosPlanner};
    let qos = QosConfig {
        groups: vec![
            GroupConfig {
                tier: "fast".into(),
                priority: 2,
                decode: keel_qos::DecodeConfig {
                    preempt_batch: 1,
                    ..Default::default()
                },
                ..Default::default()
            },
            GroupConfig {
                tier: "batch".into(),
                borrowing: keel_qos::BorrowingConfig {
                    min_replicas: 0,
                    ..Default::default()
                },
                ..Default::default()
            },
        ],
        rebalance: keel_qos::RebalanceConfig {
            enabled: true,
            pd_balance: false,
            sustain_ms: 0,
            cooldown_ms: 60_000,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut r = Router::new(
        QosPolicy::default().with_qos(qos.clone()).unwrap(),
        RouterConfig::default(),
    );
    r.set_resource_policy(QosPlanner::new(
        "m".into(),
        qos.clone(),
        CostConfig::default(),
    ));
    for domain in 1..=2 {
        let h = register_domain(
            &mut r,
            &format!("h{domain}"),
            ReplicaRole::Hybrid,
            256,
            "fast",
            domain,
        );
        register_domain(
            &mut r,
            &format!("d{domain}"),
            ReplicaRole::Decode,
            256,
            "batch",
            domain,
        );
        for k in 0..2 {
            let mut j = job();
            j.cache_domain = Some(r.cluster().replica(h).unwrap().domain.clone());
            j.req_id = ReqId(domain as u64 * 2 + k);
            assert!(r.submit_job(j).accepted);
        }
        r.step();
        // Registration invalidates the next sample without replacing planner clocks.
        register_domain(
            &mut r,
            &format!("p{domain}"),
            ReplicaRole::Prefill,
            256,
            "fast",
            domain,
        );
        r.step();
    }
    let moves: Vec<_> = r
        .take_actions()
        .into_iter()
        .filter_map(|a| match a {
            RouterAction::SetReplicaRole(op) => Some(op),
            _ => None,
        })
        .collect();
    assert_eq!(moves.len(), 2);
    for op in moves {
        r.on_replica_role_applied(&op);
        r.on_replica_role_applied(&op);
        assert_eq!(
            r.resources()[&op.replica_id].last_role_reason.as_deref(),
            Some("decode_overflow")
        );
        assert_eq!(r.resources()[&op.replica_id].applied_role_changes, 1);
    }
}

#[test]
fn expansion_counts_actual_leases_and_never_charges_a_planned_slot_twice() {
    use keel_qos::{GroupConfig, QosConfig, QosPlanner};
    let config = QosConfig {
        groups: vec![GroupConfig {
            tier: "fast".into(),
            decode: keel_qos::DecodeConfig {
                preempt_batch: 1,
                queue_batch: Some(3),
                ..Default::default()
            },
            ..Default::default()
        }],
        ..Default::default()
    };
    let mut r = Router::new(
        QosPolicy::default().with_qos(config.clone()).unwrap(),
        RouterConfig::default(),
    );
    r.set_resource_policy(QosPlanner::new("m".into(), config, CostConfig::default()));
    let h = register(&mut r, "h", ReplicaRole::Hybrid, 128);
    for id in 1..=3 {
        let mut j = job();
        j.req_id = ReqId(id);
        assert!(r.submit_job(j).accepted);
    }
    r.step();
    assert_eq!(r.resources()[&h].active_decodes, 1);
    r.cancel_job(ReqId(3));
    // Trigger an immediate sample with two live requests and just one normal slot.
    register_at(&mut r, "unrelated", ReplicaRole::Decode, 128, "other");
    r.step();
    r.step();
    let b = &r.resources()[&h];
    assert_eq!(
        (b.normal_decode_limit, b.limits.decode, b.active_decodes),
        (Some(1), Some(2), 2)
    );
    let groups = r.admin_cluster_status().group_load;
    let fast = groups.iter().find(|g| g.tier.as_str() == "fast").unwrap();
    assert_eq!(fast.degraded_decode_admissions, 1);
}

#[test]
fn n256_burst_balances_evenly_across_d0_d1_and_respects_handoff_slots() {
    use keel_router::wire::{
        HandoffStateLoadedMsg, KvLoadedMsg, NodeHeartbeatMsg, PrefillDoneMsg, ReplicaLoadReport,
    };
    use keel_router::{HandoffDesc, PromptUsage};

    let mut r = Router::new(QosPolicy::default(), RouterConfig::default());

    let reg_2p2d = |r: &mut TestRouter,
                    node: &str,
                    role: ReplicaRole,
                    max_seqs: u32,
                    pages: u32,
                    handoff_slots: u32| {
        let caps = MockConfig {
            cache_compat: format!("{:032x}", 1u128),
            model_id: "m".into(),
            page_tokens: 64,
            max_seqs,
            has_boundary: false,
            has_handoff: true,
            ..Default::default()
        }
        .capabilities();
        let slots = caps
            .kv_kinds
            .iter()
            .map(|k| {
                if k.coverage == Coverage::EveryPage {
                    pages
                } else {
                    handoff_slots
                }
            })
            .collect();
        let rep = r
            .register_node(
                RegisterNodeReq {
                    proc_name: node.into(),
                    control_ep: "ctrl".into(),
                    link_addr: None,
                    transport_peer_addr: format!("loopback:{node}"),
                    host_mem_bytes: 0,
                    preprocess: None,
                    host_pools: vec![],
                    frontier_pools: Vec::new(),
                    replicas: vec![ReplicaRegistration::Managed(
                        keel_router::wire::ManagedRegistration {
                            base_slots_per_kind: vec![],
                            active_slots_per_kind: vec![],
                            receipt: None,
                            role,
                            tier: role.can_decode().then(|| TierId::new("fast")),
                            ep_name: "rep".into(),
                            capabilities: caps,
                            slots_per_kind: slots,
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
            .unwrap();
        (rep.node_id, rep.replicas[0].replica_id)
    };

    let (p0_node, p0) = reg_2p2d(&mut r, "p0", ReplicaRole::Prefill, 64, 4096, 64);
    let (p1_node, _p1) = reg_2p2d(&mut r, "p1", ReplicaRole::Prefill, 64, 4096, 64);
    let (d0_node, d0) = reg_2p2d(&mut r, "d0", ReplicaRole::Decode, 128, 8192, 64);
    let (d1_node, d1) = reg_2p2d(&mut r, "d1", ReplicaRole::Decode, 128, 8192, 64);

    // Submit 256 short-prompt requests simultaneously.
    for id in 1..=256u64 {
        let mut j = job();
        j.req_id = ReqId(id);
        j.tokens = vec![42; 128];
        j.page_keys = vec![PageKey(u128::from(id * 2)), PageKey(u128::from(id * 2 + 1))];
        j.max_new_tokens = 64;
        assert!(r.submit_job(j).accepted);
    }

    let mut d0_count = 0usize;
    let mut d1_count = 0usize;
    let mut d0_leases = Vec::new();
    let mut d1_leases = Vec::new();

    // Drive waves through P -> D with staggered heartbeats (simulating d1 reporting a live
    // tpot_us earlier than d0, which previously caused double-counting skew).
    let mut wave = 0u32;
    while d0_count + d1_count < 256 {
        wave += 1;
        assert!(
            wave < 100,
            "stuck dispatching 256 requests: d0={d0_count}, d1={d1_count}"
        );
        r.step();
        let actions = r.take_actions();
        let mut prefills = Vec::new();
        for a in actions {
            match a {
                RouterAction::RunPrefill { cmd, .. } => {
                    prefills.push((cmd.job.req_id, cmd.replica_id, cmd.lease));
                }
                RouterAction::StartDecode { cmd, .. } => {
                    if cmd.replica_id == d0 {
                        d0_count += 1;
                        d0_leases.push((cmd.job.req_id, cmd.lease));
                    } else if cmd.replica_id == d1 {
                        d1_count += 1;
                        d1_leases.push((cmd.job.req_id, cmd.lease));
                    }
                    // Complete pull handoff (releasing P's source) and LoadState (releasing D's handoff slot).
                    r.on_kv_loaded(KvLoadedMsg {
                        req_id: cmd.job.req_id,
                        ticket: None,
                        handoff: Some(keel_engine_protocol::TransferId(cmd.lease.0)),
                        ok: true,
                        error: None,
                    });
                    r.on_handoff_state_loaded(HandoffStateLoadedMsg {
                        req_id: cmd.job.req_id,
                        lease: cmd.lease,
                    });
                }
                _ => {}
            }
        }
        // Complete prefills into DecodeQueue.
        for (req_id, rep_id, lease) in prefills {
            let p_node = if rep_id == p0 { p0_node } else { p1_node };
            r.on_prefill_done(PrefillDoneMsg {
                handoff: HandoffDesc {
                    req_id,
                    prefill_node: p_node,
                    prefill_replica: rep_id,
                    prefill_lease: lease,
                    first_token: 99,
                    first_token_logprob: None,
                    sealed_pages: 0,
                    tail_pages: Vec::new(),
                    state_slots: Vec::new(),
                    prompt_usage: PromptUsage::default(),
                },
                sealed: Vec::new(),
                error: None,
            });
        }
        // Inject staggered asymmetric heartbeats: d1 reports live tpot_us=9000 while d0 lags.
        if wave % 2 == 1 {
            r.apply_heartbeat(&NodeHeartbeatMsg {
                generation: 0,
                group_usage: Vec::new(),
                node_id: d1_node,
                preprocess: None,
                replicas: vec![ReplicaLoadReport {
                    replica_id: d1,
                    active_seqs: d1_count as u32,
                    queued_tokens: 0,
                    active_kv_tokens: (d1_count * 128) as u64,
                    free_kv_slots: 8192,
                    tpot_us: 5_000 + (d1_count as u32) * 100,
                    healthy: true,
                    draining: false,
                    sched: Default::default(),
                    ..Default::default()
                }],
                incarnation: Default::default(),
                transfer_lanes: Default::default(),
            });
            r.apply_heartbeat(&NodeHeartbeatMsg {
                generation: 0,
                group_usage: Vec::new(),
                node_id: d0_node,
                preprocess: None,
                replicas: vec![ReplicaLoadReport {
                    replica_id: d0,
                    active_seqs: d0_count as u32,
                    queued_tokens: 0,
                    active_kv_tokens: (d0_count * 128) as u64,
                    free_kv_slots: 8192,
                    tpot_us: 5_000,
                    healthy: true,
                    draining: false,
                    sched: Default::default(),
                    ..Default::default()
                }],
                incarnation: Default::default(),
                transfer_lanes: Default::default(),
            });
        }
    }

    assert_eq!(d0_count, 128, "d0 must receive exactly 128 of 256 requests");
    assert_eq!(d1_count, 128, "d1 must receive exactly 128 of 256 requests");

    // Verify handoff-slot filtering: when d0's handoff slots are exhausted, new handoffs
    // route cleanly to d1 without stalling on d0.
    let mut r2 = Router::new(QosPolicy::default(), RouterConfig::default());
    let (p_node, p_id) = reg_2p2d(&mut r2, "p0", ReplicaRole::Prefill, 16, 1024, 16);
    let (_, d0_id) = reg_2p2d(&mut r2, "d0", ReplicaRole::Decode, 16, 1024, 1);
    let (_, d1_id) = reg_2p2d(&mut r2, "d1", ReplicaRole::Decode, 16, 1024, 2);
    for id in 1..=3u64 {
        let mut j = job();
        j.req_id = ReqId(id);
        j.tokens = vec![7; 64];
        j.page_keys = vec![PageKey(u128::from(id))];
        assert!(r2.submit_job(j).accepted);
    }
    r2.step();
    let p_cmds: Vec<_> = r2
        .take_actions()
        .into_iter()
        .filter_map(|a| match a {
            RouterAction::RunPrefill { cmd, .. } => Some((cmd.job.req_id, cmd.lease)),
            _ => None,
        })
        .collect();
    assert_eq!(p_cmds.len(), 3);
    for (req_id, lease) in p_cmds {
        r2.on_prefill_done(PrefillDoneMsg {
            handoff: HandoffDesc {
                req_id,
                prefill_node: p_node,
                prefill_replica: p_id,
                prefill_lease: lease,
                first_token: 1,
                first_token_logprob: None,
                sealed_pages: 0,
                tail_pages: Vec::new(),
                state_slots: Vec::new(),
                prompt_usage: PromptUsage::default(),
            },
            sealed: Vec::new(),
            error: None,
        });
    }
    r2.step();
    let started: Vec<ReplicaId> = r2
        .take_actions()
        .into_iter()
        .filter_map(|a| match a {
            RouterAction::StartDecode { cmd, .. } => Some(cmd.replica_id),
            _ => None,
        })
        .collect();
    assert_eq!(
        started.len(),
        3,
        "all 3 handoffs must dispatch immediately across d0(1) + d1(2)"
    );
    assert_eq!(started.iter().filter(|&&id| id == d0_id).count(), 1);
    assert_eq!(started.iter().filter(|&&id| id == d1_id).count(), 2);
}

#[test]
fn p_p2k_n32_balances_evenly_across_p0_p1_despite_asynchronous_heartbeat() {
    use keel_router::wire::{NodeHeartbeatMsg, ReplicaLoadReport};

    let mut r = Router::new(QosPolicy::default(), RouterConfig::default());
    let reg = |r: &mut TestRouter, node: &str, role: ReplicaRole| {
        let caps = MockConfig {
            cache_compat: format!("{:032x}", 1u128),
            model_id: "m".into(),
            page_tokens: 64,
            max_seqs: 64,
            has_boundary: false,
            has_handoff: true,
            ..Default::default()
        }
        .capabilities();
        let slots = caps
            .kv_kinds
            .iter()
            .map(|k| {
                if k.coverage == Coverage::EveryPage {
                    4096
                } else {
                    64
                }
            })
            .collect();
        let rep = r
            .register_node(
                RegisterNodeReq {
                    proc_name: node.into(),
                    control_ep: "ctrl".into(),
                    link_addr: None,
                    transport_peer_addr: format!("loopback:{node}"),
                    host_mem_bytes: 0,
                    preprocess: None,
                    host_pools: vec![],
                    frontier_pools: Vec::new(),
                    replicas: vec![ReplicaRegistration::Managed(
                        keel_router::wire::ManagedRegistration {
                            base_slots_per_kind: vec![],
                            active_slots_per_kind: vec![],
                            receipt: None,
                            role,
                            tier: role.can_decode().then(|| TierId::new("fast")),
                            ep_name: "rep".into(),
                            capabilities: caps,
                            slots_per_kind: slots,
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
            .unwrap();
        (rep.node_id, rep.replicas[0].replica_id)
    };

    let (p0_node, p0) = reg(&mut r, "p0", ReplicaRole::Prefill);
    let (_, p1) = reg(&mut r, "p1", ReplicaRole::Prefill);
    let (_, _d0) = reg(&mut r, "d0", ReplicaRole::Decode);
    let (_, _d1) = reg(&mut r, "d1", ReplicaRole::Decode);

    // Wave 1: 16 x 2.2K prompts arrive and dispatch across p0 & p1.
    for id in 1..=16u64 {
        let mut j = job();
        j.req_id = ReqId(id);
        j.tokens = vec![42; 2200];
        j.page_keys = (0..34).map(|k| PageKey(u128::from(id * 100 + k))).collect();
        assert!(r.submit_job(j).accepted);
    }
    r.step();
    let wave1: Vec<ReplicaId> = r
        .take_actions()
        .into_iter()
        .filter_map(|a| match a {
            RouterAction::RunPrefill { cmd, .. } => Some(cmd.replica_id),
            _ => None,
        })
        .collect();
    assert_eq!(wave1.len(), 16);

    // Simulate p0 sending a heartbeat with queued_tokens=17600 while p1 has NOT heartbeated yet!
    r.apply_heartbeat(&NodeHeartbeatMsg {
        generation: 0,
        group_usage: Vec::new(),
        node_id: p0_node,
        preprocess: None,
        replicas: vec![ReplicaLoadReport {
            replica_id: p0,
            active_seqs: 8,
            queued_tokens: 8 * 2200,
            active_kv_tokens: 0,
            free_kv_slots: 3800,
            tpot_us: 0,
            healthy: true,
            draining: false,
            sched: Default::default(),
            ..Default::default()
        }],
        incarnation: Default::default(),
        transfer_lanes: Default::default(),
    });

    // Both replicas have identical reservations despite the asymmetric heartbeat.
    for id in 17..=32u64 {
        let mut j = job();
        j.req_id = ReqId(id);
        j.tokens = vec![42; 2200];
        j.page_keys = (0..34).map(|k| PageKey(u128::from(id * 100 + k))).collect();
        assert!(r.submit_job(j).accepted);
    }
    r.step();
    let wave2: Vec<ReplicaId> = r
        .take_actions()
        .into_iter()
        .filter_map(|a| match a {
            RouterAction::RunPrefill { cmd, .. } => Some(cmd.replica_id),
            _ => None,
        })
        .collect();
    assert_eq!(wave2.len(), 16);

    let total_p0 = wave1
        .iter()
        .chain(wave2.iter())
        .filter(|&&id| id == p0)
        .count();
    let total_p1 = wave1
        .iter()
        .chain(wave2.iter())
        .filter(|&&id| id == p1)
        .count();
    assert_eq!(total_p0, 16, "p0 must receive exactly 16 of 32 prompts");
    assert_eq!(total_p1, 16, "p1 must receive exactly 16 of 32 prompts");
}

#[test]
fn history_outlives_physical_pages_and_follows_the_configured_domain() {
    use keel_router::{BillSalt, DispatchFacts, UsagePolicy};
    let config: BillingConfig = toml::from_str(
        r#"
        basis = "best_and_history"
        unsalted = "partition"
        [tier_domains]
        fast = "domain_a"
        priority = "domain_a"
        regular = "domain_b"
    "#,
    )
    .unwrap();
    config.validate().unwrap();
    let mut policy = Billing::open(
        TestProfile::NAMESPACE,
        "m",
        keel_router::PhysicalNamespace::Shared,
        config,
    )
    .unwrap();
    let mut j = job();
    j.cache_domain = Some(keel_router::CacheDomain::of(
        &MockConfig {
            page_tokens: 64,
            ..Default::default()
        }
        .capabilities(),
    ));
    j.max_new_tokens = 130;
    j.tenant = vec![1];
    j.billing = keel_router::BillingIdentity::Explicit(BillSalt(1));
    j.resolve_page_keys(true).unwrap();
    assert!(j.tenant.is_empty());
    let keys = j.page_keys.clone();
    policy.stage(&j, Vec::new());
    let first = policy.observe(&j);
    policy.commit(j.req_id);
    assert_eq!(first.history_tokens, Some(0));
    let continuation = first.continuation.unwrap();
    let facts = DispatchFacts {
        prompt_tokens: 1024,
        physical_tokens: 64,
        best_candidate_tokens: 768,
    };
    assert_eq!(policy.cached_tokens(&j, facts, first), 0);
    let next = keys.last().unwrap().next(&[23; 64], None);
    policy.finish(
        j.req_id,
        Some(&[continuation.previous.next(&[23; 64], None)]),
    );
    j.tier = TierId::new("priority");
    j.tokens.extend([23; 64]);
    j.tenant = vec![2];
    j.resolve_page_keys(true).unwrap();
    assert_eq!(&j.page_keys[..16], &keys);
    assert_eq!(j.page_keys[16], next);
    policy.stage(&j, Vec::new());
    let prior = policy.observe(&j);
    policy.commit(j.req_id);
    assert_eq!(prior.history_tokens, Some(1088));
    assert_eq!(policy.cached_tokens(&j, facts, prior), 768);
    policy.finish(j.req_id, None);
    for (tier, salt) in [
        ("regular", Some(BillSalt(1))),
        ("fast", Some(BillSalt(2))),
        ("fast", None),
    ] {
        j.tier = TierId::new(tier);
        j.billing = salt
            .map(keel_router::BillingIdentity::Explicit)
            .unwrap_or_default();
        policy.stage(&j, Vec::new());
        assert_eq!(policy.observe(&j).history_tokens, Some(0));
        policy.commit(j.req_id);
        policy.finish(j.req_id, None);
    }
    let trimmed = policy.trim(&keel_router::wire::TrimSaltReq {
        salt: BillSalt(1),
        max_pages: 0,
        max_records: 0,
        ttl_ms: None,
    });
    assert_eq!(trimmed.pages, 34);
    policy.stage(&j, Vec::new());
    assert_eq!(policy.observe(&j).history_tokens, Some(1088));
}

#[test]
fn hybrid_reports_history_even_when_the_directory_is_empty() {
    let mut r = Router::new(QosPolicy::default(), RouterConfig::default()).with_usage_policy(
        Billing::open(
            TestProfile::NAMESPACE,
            "m",
            keel_router::PhysicalNamespace::Request,
            BillingConfig {
                basis: BillingBasis::History,
                ..Default::default()
            },
        )
        .unwrap(),
    );
    register(&mut r, "hybrid", ReplicaRole::Hybrid, 64);
    for (id, salt, expected) in [(1, 5, 0), (2, 6, 0), (3, 5, 1024)] {
        let mut j = job();
        j.req_id = ReqId(id);
        j.billing = keel_router::BillingIdentity::Explicit(keel_router::BillSalt(salt));
        assert!(r.submit_job(j).accepted);
        r.step();
        let cmd = r
            .take_actions()
            .into_iter()
            .find_map(|a| match a {
                RouterAction::RunPrefill { cmd, .. } => Some(cmd),
                _ => None,
            })
            .unwrap();
        let usage = cmd.local.unwrap();
        assert_eq!(usage.physical_hit_pages, 0);
        assert_eq!(usage.cached_tokens, expected);
        r.on_finish_lease(keel_router::wire::FinishLeaseMsg {
            req_id: ReqId(id),
            lease: cmd.lease,
            outputs: 1,
            output_keys: vec![],
            error: None,
            physical_depth: 0,
            confirmed_tokens: 0,
        });
    }
}

#[test]
fn best_candidate_discounts_a_short_prefix_when_the_warm_replica_is_busy() {
    let mut r = Router::new(
        QosPolicy::default(),
        RouterConfig {
            min_gather_tokens: 512,
            ..Default::default()
        },
    )
    .with_usage_policy(
        Billing::open(
            TestProfile::NAMESPACE,
            "m",
            keel_router::PhysicalNamespace::Request,
            BillingConfig {
                basis: BillingBasis::BestAndHistory,
                ..Default::default()
            },
        )
        .unwrap(),
    );
    let warm = register(&mut r, "warm", ReplicaRole::Hybrid, 64);
    let mut j = job();
    j.tokens.truncate(128);
    j.page_keys.truncate(2);
    j.billing = keel_router::BillingIdentity::Explicit(keel_router::BillSalt(42));
    let run = |router: &mut TestRouter, j: PreprocessedJob| {
        assert!(router.submit_job(j).accepted);
        router.step();
        router
            .take_actions()
            .into_iter()
            .find_map(|a| match a {
                RouterAction::RunPrefill { cmd, .. } => Some(cmd),
                _ => None,
            })
            .unwrap()
    };
    let seed = run(&mut r, j.clone());
    r.on_seal_pages(keel_router::wire::SealPagesMsg {
        lease: seed.lease,
        pages: j.page_keys.iter().map(|&k| (k, vec![])).collect(),
    });
    r.on_finish_lease(keel_router::wire::FinishLeaseMsg {
        req_id: j.req_id,
        lease: seed.lease,
        outputs: 1,
        output_keys: vec![],
        error: None,
        physical_depth: 0,
        confirmed_tokens: 0,
    });
    let cold = register(&mut r, "cold", ReplicaRole::Hybrid, 64);
    r.cluster_mut()
        .replica_mut(warm)
        .unwrap()
        .prefill_work
        .insert(
            keel_router::LeaseId(u64::MAX),
            keel_router::cluster::PrefillWork::new(50000, 50000),
        );
    j.req_id = ReqId(2);
    let dispatched = run(&mut r, j);
    assert_eq!(dispatched.replica_id, cold);
    let usage = dispatched.local.unwrap();
    assert_eq!(usage.physical_hit_pages, 2);
    assert_eq!(usage.best_candidate_tokens, 128);
    assert_eq!(usage.history_tokens, Some(128));
    assert_eq!(usage.cached_tokens, 128);
}

#[test]
fn domain_rules_and_worker_seeds_follow_the_routers_current_config() {
    use keel_router::{DispatchFacts, UsagePolicy};
    let cfg: BillingConfig = toml::from_str(
        r#"
        block_tokens = 32
        basis = "physical"
        unsalted = "partition"
        tier_domains = { fast = "domain_a", regular = "domain_b" }
        [domains.domain_a]
        basis = "history"
        ttl_seconds = 30
        retention_seconds = 60
        max_scope_pages = 33
        [domains.domain_b]
        basis = "best_and_history"
        max_bytes = 1
    "#,
    )
    .unwrap();
    let mut b = Billing::open(
        TestProfile::NAMESPACE,
        "m",
        keel_router::PhysicalNamespace::Request,
        cfg,
    )
    .unwrap();
    let stale = Billing::open(
        TestProfile::NAMESPACE,
        "m",
        keel_router::PhysicalNamespace::Request,
        BillingConfig {
            block_tokens: 64,
            unsalted: Unsalted::Partition,
            ..Default::default()
        },
    )
    .unwrap()
    .preprocess_hint();
    let facts = DispatchFacts {
        prompt_tokens: 1024,
        physical_tokens: 64,
        best_candidate_tokens: 256,
    };
    for (i, (tier, cached)) in [
        ("fast", 0),
        ("fast", 1024),
        ("regular", 0),
        ("regular", 0),
        ("fast", 1024),
    ]
    .into_iter()
    .enumerate()
    {
        let mut j = job();
        j.tier = TierId::new(tier);
        j.req_id = ReqId(i as u64);
        let hint = if i == 0 {
            stale.clone()
        } else {
            b.preprocess_hint()
        };
        let (seed, keys) = prepare_keys(TestProfile::NAMESPACE, &j, &hint).unwrap();
        j.usage_seed = Some(seed);
        b.stage(&j, keys);
        let observation = b.observe(&j);
        assert_eq!(b.cached_tokens(&j, facts, observation), cached);
        b.commit(j.req_id);
        b.finish(j.req_id, Some(&[]));
    }
    let stats = b.history_stats();
    let domain_a = stats
        .iter()
        .find(|s| s.domain.as_deref() == Some("domain_a"))
        .unwrap();
    assert_eq!(
        (
            domain_a.pages,
            domain_a.local_chains,
            domain_a.prepared_chains
        ),
        (32, 1, 2)
    );
    let domain_b = stats
        .iter()
        .find(|s| s.domain.as_deref() == Some("domain_b"))
        .unwrap();
    assert_eq!((domain_b.active_bytes, domain_b.evicted_pages), (0, 64));
}

#[test]
fn shared_pending_chains_have_a_hard_budget_and_keep_partition_credit_separate() {
    use keel_router::{BillSalt, UsagePolicy};
    let mut b = Billing::open(
        TestProfile::NAMESPACE,
        "m",
        keel_router::PhysicalNamespace::Request,
        BillingConfig {
            max_pending_bytes: 256,
            ..Default::default()
        },
    )
    .unwrap();
    let mut jobs = vec![];
    for i in 0..3 {
        let mut j = job();
        j.max_new_tokens = 100;
        j.req_id = ReqId(i);
        j.billing = keel_router::BillingIdentity::Explicit(BillSalt(i as u128));
        if i == 2 {
            j.tokens[0] += 1;
        }
        let (seed, keys) = prepare_keys(TestProfile::NAMESPACE, &j, &b.preprocess_hint()).unwrap();
        j.usage_seed = Some(seed);
        b.stage(&j, keys);
        let observation = b.observe(&j);
        assert_eq!(observation.history_tokens, Some(0));
        assert_eq!(observation.continuation.is_some(), i != 2);
        b.commit(j.req_id);
        jobs.push(j);
        assert_eq!(b.history_stats()[0].pending_bytes, 256);
    }
    let stats = b.history_stats()[0].clone();
    assert_eq!(
        (
            stats.pending_requests,
            stats.partitions,
            stats.pressure_skips
        ),
        (2, 2, 1)
    );
    for j in jobs {
        b.finish(j.req_id, None);
    }
    assert_eq!(b.history_stats()[0].pending_bytes, 0);
}

#[test]
fn capacity_pressure_is_repaid_in_bounded_steps_and_stops_new_writes() {
    use keel_router::{BillSalt, UsagePolicy};
    let mut b = Billing::open(
        TestProfile::NAMESPACE,
        "m",
        keel_router::PhysicalNamespace::Request,
        BillingConfig {
            limits: keel_accounting::HistoryLimits {
                max_pages: 16,
                reclaim_budget: 2,
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap();
    for i in 0..18 {
        let mut j = job();
        j.req_id = ReqId(i);
        j.billing = keel_router::BillingIdentity::Explicit(BillSalt(i as u128));
        if i < 16 {
            j.tokens.truncate(64);
        }
        b.stage(&j, Vec::new());
        b.commit(j.req_id);
        b.finish(j.req_id, None);
    }
    let stats = &b.history_stats()[0];
    assert_eq!(
        (stats.evicted_records, stats.pressure_skips, stats.pages),
        (4, 1, 28)
    );
    for _ in 0..6 {
        b.maintain();
    }
    let stats = &b.history_stats()[0];
    assert_eq!((stats.evicted_records, stats.pages), (16, 16));
}

#[test]
fn staging_cancel_does_not_create_credit_or_hold_a_chain() {
    use keel_router::{BillSalt, UsagePolicy};
    let mut b = Billing::open(
        TestProfile::NAMESPACE,
        "m",
        keel_router::PhysicalNamespace::Request,
        BillingConfig::default(),
    )
    .unwrap();
    let mut j = job();
    j.billing = keel_router::BillingIdentity::Explicit(BillSalt(99));
    b.stage(&j, Vec::new());
    assert_eq!(b.observe(&j).history_tokens, Some(0));
    b.finish(j.req_id, None);
    assert_eq!(b.history_stats()[0].pending_bytes, 0);
    b.stage(&j, Vec::new());
    assert_eq!(b.observe(&j).history_tokens, Some(0));
    b.commit(j.req_id);
    b.finish(j.req_id, None);
    b.stage(&j, Vec::new());
    assert_eq!(b.observe(&j).history_tokens, Some(1024));
}

#[test]
fn stale_shared_hint_cannot_cross_physical_or_logical_tenants() {
    use keel_router::{BillSalt, UsagePolicy};
    use keel_scheduling::prefix::{KeySalt, page_keys};
    let shared = Billing::open(
        TestProfile::NAMESPACE,
        "m",
        keel_router::PhysicalNamespace::Shared,
        BillingConfig::default(),
    )
    .unwrap();
    let mut restricted = Billing::open(
        TestProfile::NAMESPACE,
        "m",
        keel_router::PhysicalNamespace::Request,
        BillingConfig::default(),
    )
    .unwrap();
    let domain = keel_router::CacheDomain::of(
        &MockConfig {
            page_tokens: 64,
            ..Default::default()
        }
        .capabilities(),
    );
    for (id, tenant, expected) in [(1, 1, 0), (2, 2, 0), (3, 1, 1024)] {
        let mut j = job();
        j.req_id = ReqId(id);
        j.tenant = vec![tenant];
        j.cache_domain = Some(domain.clone());
        j.billing = keel_router::BillingIdentity::Explicit(BillSalt(3));
        j.shared_page_keys = true;
        page_keys(
            &KeySalt::new(&domain, &[]),
            &j.tokens,
            &[],
            &mut j.page_keys,
        );
        let (seed, keys) =
            prepare_keys(TestProfile::NAMESPACE, &j, &shared.preprocess_hint()).unwrap();
        j.usage_seed = Some(seed);
        j.usage_keys = keys;
        let mut isolated = Vec::new();
        page_keys(
            &KeySalt::new(&domain, &j.tenant),
            &j.tokens,
            &[],
            &mut isolated,
        );
        j.resolve_page_keys(false).unwrap();
        assert_eq!(j.page_keys, isolated);
        assert!(!j.shared_page_keys);
        let keys = std::mem::take(&mut j.usage_keys);
        restricted.stage(&j, keys);
        assert_eq!(restricted.observe(&j).history_tokens, Some(expected));
        restricted.commit(j.req_id);
        restricted.finish(j.req_id, None);
    }
    assert_eq!(restricted.history_stats()[0].local_chains, 3);
}

#[test]
fn queued_handoffs_leave_the_large_workspace_for_the_only_prompt_that_needs_it() {
    use keel_router::{
        HandoffDesc,
        resource::AdmissionLimits,
        wire::{AdminReplicaResourceReq, PrefillDoneMsg},
    };
    // Either a policy limit or KV capacity can make a destination scarce.
    for (capacity, slots) in [(64, 1), (20, 8)] {
        let mut r = Router::new(QosPolicy::default(), RouterConfig::default());
        let p = register(&mut r, "p", ReplicaRole::Prefill, 128);
        let large = register(&mut r, "large", ReplicaRole::Decode, capacity);
        let small = register(&mut r, "small", ReplicaRole::Decode, 8);
        // The short prompt can use either decoder and prefers the faster large one.
        r.cluster_mut().replica_mut(small).unwrap().load.tpot_us = 100_000;
        r.update_replica_resource(AdminReplicaResourceReq {
            replica_id: large,
            expected_generation: r.cluster().replica(large).unwrap().role_generation,
            locked: None,
            limits: Some(AdmissionLimits {
                decode: Some(slots),
                ..Default::default()
            }),
            ..Default::default()
        })
        .unwrap();

        for (id, pages) in [(1, 4), (2, 16)] {
            let mut j = job();
            j.req_id = ReqId(id);
            j.tokens = vec![id as u32; pages * 64];
            j.page_keys = (0..pages)
                .map(|i| PageKey((id * 100 + i as u64).into()))
                .collect();
            assert!(r.submit_job(j).accepted);
        }
        r.step();
        let mut runs: Vec<_> = r
            .take_actions()
            .into_iter()
            .filter_map(|a| match a {
                RouterAction::RunPrefill { cmd, .. } => Some(cmd),
                _ => None,
            })
            .collect();
        runs.sort_by_key(|cmd| cmd.job.req_id);
        for cmd in runs {
            r.on_prefill_done(PrefillDoneMsg {
                handoff: HandoffDesc {
                    req_id: cmd.job.req_id,
                    prefill_node: r.cluster().replica(p).unwrap().node_id,
                    prefill_replica: p,
                    prefill_lease: cmd.lease,
                    first_token: 1,
                    first_token_logprob: None,
                    sealed_pages: cmd.job.page_keys.len() as u32,
                    tail_pages: vec![],
                    state_slots: vec![],
                    prompt_usage: Default::default(),
                },
                sealed: cmd.job.page_keys.into_iter().map(|k| (k, vec![])).collect(),
                error: None,
            });
        }
        assert_eq!(r.decode_queue_len(), 2);
        r.step();
        let assignments: Vec<_> = r
            .take_actions()
            .into_iter()
            .filter_map(|a| match a {
                RouterAction::StartDecode { cmd, .. } => Some((cmd.job.req_id, cmd.replica_id)),
                _ => None,
            })
            .collect();
        assert_eq!(assignments, [(ReqId(1), small), (ReqId(2), large)]);
        assert_eq!(r.decode_queue_len(), 0);
    }
}

#[test]
fn billing_does_not_change_queue_charges_placements_or_execution_inputs() {
    use keel_router::{BillSalt, BillingIdentity, PhysicalNamespace, UsagePolicy};
    let run = |identity: BillingIdentity, basis: BillingBasis| {
        let mut j = job();
        j.billing = identity;
        j.tenant = vec![1, 2, 3];
        let physical = PhysicalNamespace::Shared;
        let accounting = Billing::open(
            TestProfile::NAMESPACE,
            "m",
            physical,
            BillingConfig {
                basis,
                block_tokens: 1,
                ..Default::default()
            },
        )
        .unwrap();
        if let Some((seed, keys)) =
            prepare_keys(TestProfile::NAMESPACE, &j, &accounting.preprocess_hint())
        {
            j.usage_seed = Some(seed);
            j.usage_keys = keys;
        }
        let mut r = Router::new(
            QosPolicy::default(),
            RouterConfig {
                physical,
                max_prefill_queue_bytes: job().approx_bytes() + 256,
                ..Default::default()
            },
        )
        .with_usage_policy(accounting);
        register(&mut r, "hybrid", ReplicaRole::Hybrid, 64);
        assert!(r.submit_job(j).accepted);
        r.step();
        let cmd = r
            .take_actions()
            .into_iter()
            .find_map(|a| match a {
                RouterAction::RunPrefill { cmd, .. } => Some(cmd),
                _ => None,
            })
            .unwrap();
        assert_eq!(cmd.job.billing, BillingIdentity::Missing);
        assert!(
            cmd.job.tenant.is_empty()
                && cmd.job.usage_keys.is_empty()
                && cmd.job.usage_seed.is_none()
        );
        (
            cmd.replica_id,
            cmd.job.page_keys,
            cmd.matched_pages,
            cmd.job.priority,
            cmd.directive,
        )
    };
    let baseline = run(BillingIdentity::Missing, BillingBasis::Physical);
    for billing in [
        BillingIdentity::Explicit(BillSalt(7)),
        BillingIdentity::Invalid,
    ] {
        assert_eq!(run(billing, BillingBasis::History), baseline);
    }
}

#[test]
fn decode_matching_respects_deadlines_total_wait_and_local_offload_age() {
    use keel_router::{
        DecodeDecision, DecodeJobView, DecodePolicy, DecodeSchedView, HandoffLocation, NodeId,
        QueuedDecodeView,
    };
    use std::time::Duration;
    let mut r = Router::new(QosPolicy::default(), RouterConfig::default());
    let d = register(&mut r, "d", ReplicaRole::Decode, 128);
    r.cluster_mut().replica_mut(d).unwrap().load.active_seqs = 6;
    let rep = r.cluster().replica(d).unwrap();
    let tier = TierId::new("fast");
    let queued = |id, waited, cumulative, left| QueuedDecodeView {
        job: DecodeJobView {
            req_id: ReqId(id),
            model_id: "m",
            tier: &tier,
            priority: 0,
            prompt_tokens: 64,
            max_new_tokens: 64,
            prefill_replica: None,
            prefill_node: NodeId(0),
            location: HandoffLocation::OnPrefillGpu,
            wait_time: Duration::from_millis(waited),
            policy_meta: &[],
        },
        cumulative_wait: Duration::from_millis(cumulative),
        remaining_wait: Some(Duration::from_millis(left)),
        replicas: vec![rep],
        local_pages: vec![(d, 0)],
    };
    let result = QosPolicy::default().plan_decode(&DecodeSchedView {
        queued: &[
            queued(1, 250, 500, 250),
            queued(2, 50, 700, 250),
            queued(3, 20, 900, 250),
            queued(4, 10, 200, 10),
        ],
        resources: r.resources(),
    });
    assert_eq!(
        result.iter().map(|p| p.req_id.0).collect::<Vec<_>>(),
        [4, 3, 2, 1]
    );
    assert!(result[..2].iter().all(
        |p| matches!(p.decision, DecodeDecision::Dispatch { replica_id, .. } if replica_id == d)
    ));
    assert_eq!(
        result[2].decision,
        DecodeDecision::Wait {
            offload_p_to_host: false
        }
    );
    assert_eq!(
        result[3].decision,
        DecodeDecision::Wait {
            offload_p_to_host: true
        }
    );
}

#[test]
fn planning_arms_early_grace_when_a_request_arrives_between_samples() {
    use keel_qos::{GroupConfig, QosConfig, QosPlanner};
    use std::time::{Duration, Instant};
    let qos = QosConfig {
        groups: vec![GroupConfig {
            tier: "fast".into(),
            max_queue_wait_ms: Some(150),
            decode: keel_qos::DecodeConfig {
                preempt_batch: 1,
                queue_batch: Some(2),
                degrade_after_ms: 20,
                ..Default::default()
            },
            ..Default::default()
        }],
        ..Default::default()
    };
    let mut r = Router::new(
        QosPolicy::default().with_qos(qos.clone()).unwrap(),
        RouterConfig {
            reclaim_interval: Duration::from_secs(10),
            ..Default::default()
        },
    );
    r.set_resource_policy(QosPlanner::new(
        "m".into(),
        qos.clone(),
        CostConfig::default(),
    ));
    let h = register(&mut r, "hybrid", ReplicaRole::Hybrid, 256);
    assert!(r.submit_job(job()).accepted);
    r.step();
    assert_eq!(r.resources()[&h].active_decodes, 1);
    // Sample an empty queue so no previous wakeup remains armed.
    register_at(&mut r, "refresh", ReplicaRole::Decode, 256, "other");
    r.step();
    let mut req = job();
    req.req_id = ReqId(2);
    let entered = Instant::now();
    assert!(r.submit_job(req).accepted);
    let wake = r.next_deadline().unwrap();
    assert!(wake >= entered + Duration::from_millis(20));
    assert!(wake <= Instant::now() + Duration::from_millis(20));
    // Another event can trigger planning before the threshold. The
    // threshold must survive the event loop's normal 200 ms review.
    register_at(&mut r, "extra", ReplicaRole::Decode, 256, "other");
    r.step();
    if r.prefill_queue_len() > 0 {
        assert_eq!(r.next_deadline(), Some(wake));
        std::thread::sleep(wake.saturating_duration_since(Instant::now()));
        r.step();
    }
    assert_eq!(r.resources()[&h].active_decodes, 2);
    assert_eq!(r.prefill_queue_len(), 0);
}

#[test]
fn same_prefix_different_handoffs_keep_independent_standby_reserves() {
    use keel_qos::{GroupConfig, QosConfig, QosPlanner};
    let qos = QosConfig {
        groups: vec![
            GroupConfig {
                tier: "fast".into(),
                priority: 10,
                borrowing: keel_qos::BorrowingConfig {
                    queue_on_failover: true,
                    borrow_from: vec!["batch".into()],
                    ..Default::default()
                },
                ..Default::default()
            },
            GroupConfig {
                tier: "batch".into(),
                priority: 1,
                borrowing: keel_qos::BorrowingConfig {
                    min_replicas: 1,
                    ..Default::default()
                },
                ..Default::default()
            },
        ],
        rebalance: keel_qos::RebalanceConfig {
            enabled: true,
            pd_balance: false,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut r = Router::new(
        QosPolicy::default().with_qos(qos.clone()).unwrap(),
        RouterConfig {
            reject_when_no_healthy_replicas: true,
            ..Default::default()
        },
    );
    r.set_resource_policy(QosPlanner::new(
        "m".into(),
        qos.clone(),
        CostConfig::default(),
    ));
    let other_p = register(&mut r, "other-p", ReplicaRole::Prefill, 256);
    let other = register_at(&mut r, "d2", ReplicaRole::Decode, 256, "batch");
    for id in [other_p, other] {
        let caps = &mut r.cluster_mut().replica_mut(id).unwrap().capabilities;
        caps.extensions["handoff"] = serde_json::json!(format!("{:032x}", 2));
    }
    register(&mut r, "p", ReplicaRole::Prefill, 256);
    register_at(&mut r, "d1", ReplicaRole::Decode, 256, "batch");
    // The second layout cannot cover the donor's minimum replica count.
    assert!(!r.submit_job(job()).accepted);
    register_at(&mut r, "d3", ReplicaRole::Decode, 256, "batch");
    assert!(r.submit_job(job()).accepted);
    r.step();
    let commands = r
        .take_actions()
        .into_iter()
        .filter_map(|a| match a {
            RouterAction::SetReplicaRole(op) => Some(op),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(commands.len(), 1);
    assert_ne!(commands[0].replica_id, other);
    assert_eq!(commands[0].tier, Some(TierId::new("fast")));
    r.on_replica_role_applied(&commands[0]);
    r.step();
    assert!(
        r.take_actions()
            .into_iter()
            .any(|a| matches!(a, RouterAction::RunPrefill { .. }))
    );
}

#[test]
fn invalid_identity_and_pressure_change_response_credit_only() {
    use keel_router::{
        BillSalt, BillingIdentity::*, DispatchFacts, PhysicalNamespace, UsagePolicy,
    };
    let facts = DispatchFacts {
        prompt_tokens: 1024,
        physical_tokens: 512,
        best_candidate_tokens: 768,
    };
    let mut j = job();
    for (pressure, expected) in [(PendingPressure::Miss, 0), (PendingPressure::Physical, 512)] {
        let mut b = Billing::open(
            TestProfile::NAMESPACE,
            "m",
            PhysicalNamespace::Request,
            BillingConfig {
                accept_body_salt: true,
                max_pending_bytes: 1,
                pending_pressure: pressure,
                ..Default::default()
            },
        )
        .unwrap();
        for (identity, cached) in [
            (Invalid, 0),
            (InvalidBody, 0),
            (Missing, 512),
            (Body(BillSalt(5)), expected),
            (Explicit(BillSalt(6)), expected),
        ] {
            j.billing = identity;
            b.stage(&j, Vec::new());
            let observation = b.observe(&j);
            assert_eq!(b.cached_tokens(&j, facts, observation), cached);
            b.commit(j.req_id);
            assert_eq!(b.cached_tokens(&j, facts, observation), cached);
            b.finish(j.req_id, None);
        }
        let stats = &b.history_stats()[0];
        assert_eq!(
            (stats.pending_bytes, stats.records, stats.pressure_skips),
            (0, 0, 2)
        );
    }
}

#[test]
fn each_pending_job_charges_one_handoff_pool_and_cooldowns_follow_that_pool() {
    use keel_qos::{GroupConfig, QosConfig, QosPlanner};
    let config = QosConfig {
        groups: vec![
            GroupConfig {
                tier: "fast".into(),
                priority: 10,
                decode: keel_qos::DecodeConfig {
                    preempt_batch: 1,
                    ..Default::default()
                },
                ..Default::default()
            },
            GroupConfig {
                tier: "batch".into(),
                priority: 1,
                borrowing: keel_qos::BorrowingConfig {
                    min_replicas: 0,
                    ..Default::default()
                },
                ..Default::default()
            },
        ],
        rebalance: keel_qos::RebalanceConfig {
            enabled: true,
            pd_balance: false,
            sustain_ms: 0,
            cooldown_ms: 60_000,
            ..Default::default()
        },
        ..Default::default()
    };
    let planner = || QosPlanner::new("m".into(), config.clone(), CostConfig::default());
    let mut r = Router::new(
        QosPolicy::default().with_qos(config.clone()).unwrap(),
        RouterConfig::default(),
    );
    r.set_resource_policy(planner());
    let a = register(&mut r, "a", ReplicaRole::Hybrid, 32);
    let donor_a = register_at(&mut r, "a-d", ReplicaRole::Decode, 32, "batch");
    let b = register(&mut r, "b", ReplicaRole::Hybrid, 256);
    let donor_b = register_at(&mut r, "b-d", ReplicaRole::Decode, 256, "batch");
    for id in [b, donor_b] {
        let caps = &mut r.cluster_mut().replica_mut(id).unwrap().capabilities;
        caps.extensions["handoff"] = serde_json::json!(format!("{:032x}", 3));
    }
    let request = |id, pages: usize| {
        let mut input = job();
        input.req_id = ReqId(id);
        input.tokens.resize(pages * 64, 42);
        input.tokens.fill(pages as u32);
        let base = (pages as u128) << 32;
        input.page_keys = (base..base + pages as u128).map(PageKey).collect();
        input
    };
    assert!(r.submit_job(request(1, 64)).accepted);
    r.step();
    assert!(r.submit_job(request(2, 16)).accepted);
    r.step();
    assert_eq!(r.resources()[&a].active_decodes, 1);
    assert_eq!(r.resources()[&b].active_decodes, 1);
    let moves = |r: &mut TestRouter| {
        r.take_actions()
            .into_iter()
            .filter_map(|action| match action {
                RouterAction::SetReplicaRole(cmd) => Some(cmd),
                _ => None,
            })
            .collect::<Vec<_>>()
    };
    assert!(moves(&mut r).is_empty());
    assert!(r.submit_job(request(3, 16)).accepted);
    r.set_resource_policy(planner());
    r.step();
    let first = moves(&mut r);
    assert_eq!(first.len(), 1);
    assert_eq!(first[0].replica_id, donor_a);
    r.on_replica_role_applied(&first[0]);
    // Only pool B can hold this prompt. An acknowledgement in A cannot
    // spend B's opportunity to relieve the overload.
    assert!(r.submit_job(request(4, 64)).accepted);
    r.step();
    let second = moves(&mut r);
    assert_eq!(second.len(), 1);
    assert_eq!(second[0].replica_id, donor_b);
}

#[test]
fn smooth_in_place_decode_tier_takeover_admits_below_preempt_batch_and_preserves_tier_accounting() {
    use keel_qos::{GroupConfig, QosConfig, QosPlanner};
    use keel_router::wire::{FinishLeaseMsg, KvLoadedMsg, PrefillDoneMsg};
    use keel_router::{HandoffDesc, PromptUsage};

    let qos = QosConfig {
        groups: vec![
            GroupConfig {
                tier: "fast".into(),
                priority: 20,
                decode: keel_qos::DecodeConfig {
                    preempt_batch: 2,
                    queue_batch: Some(4),
                    ..Default::default()
                },
                borrowing: keel_qos::BorrowingConfig {
                    preempt_order: vec!["standard:1".into()],
                    ..Default::default()
                },
                ..Default::default()
            },
            GroupConfig {
                tier: "standard".into(),
                priority: 10,
                decode: keel_qos::DecodeConfig {
                    preempt_batch: 4,
                    queue_batch: Some(8),
                    ..Default::default()
                },
                borrowing: keel_qos::BorrowingConfig {
                    min_replicas: 1,
                    ..Default::default()
                },
                ..Default::default()
            },
        ],
        rebalance: keel_qos::RebalanceConfig {
            enabled: true,
            pd_balance: false,
            sustain_ms: 0,
            cooldown_ms: 0,
            ..Default::default()
        },
        ..Default::default()
    };
    qos.validate().unwrap();
    let mut r = Router::new(
        QosPolicy::default().with_qos(qos.clone()).unwrap(),
        RouterConfig::default(),
    );
    r.set_resource_policy(QosPlanner::new(
        "m".into(),
        qos.clone(),
        CostConfig::default(),
    ));

    let p = register(&mut r, "p0", ReplicaRole::Prefill, 256);
    let d_fast = register_at(&mut r, "d-fast0", ReplicaRole::Decode, 256, "fast");
    let _d_std0 = register_at(&mut r, "d-std0", ReplicaRole::Decode, 256, "standard");
    let d_std1 = register_at(&mut r, "d-std1", ReplicaRole::Decode, 256, "standard");

    let make_req = |id: u64, tier: &str| {
        let mut j = job();
        j.req_id = ReqId(id);
        j.tier = TierId::new(tier);
        j.tokens.resize(64, id as u32);
        j.page_keys = vec![PageKey(id as u128)];
        j
    };

    // Helper: run Prefill -> Decode pull for a batch of requests and collect StartDecode cmds.
    let drive_to_decode = |r: &mut TestRouter| -> Vec<keel_router::wire::StartDecodeCmd> {
        let mut started = Vec::new();
        for _ in 0..8 {
            r.step();
            let actions = r.take_actions();
            if actions.is_empty() {
                break;
            }
            for action in actions {
                match action {
                    RouterAction::RunPrefill { cmd, .. } => {
                        let p_node = r.cluster().replica(p).unwrap().node_id;
                        r.on_prefill_done(PrefillDoneMsg {
                            handoff: HandoffDesc {
                                req_id: cmd.job.req_id,
                                prefill_node: p_node,
                                prefill_replica: p,
                                prefill_lease: cmd.lease,
                                first_token: 1,
                                first_token_logprob: None,
                                sealed_pages: 0,
                                tail_pages: vec![],
                                state_slots: vec![],
                                prompt_usage: PromptUsage::default(),
                            },
                            sealed: vec![],
                            error: None,
                        });
                    }
                    RouterAction::StartDecode { cmd, .. } => {
                        r.on_kv_loaded(KvLoadedMsg {
                            req_id: cmd.job.req_id,
                            ticket: cmd.load_ticket,
                            handoff: Some(keel_engine_protocol::TransferId(cmd.lease.0)),
                            ok: true,
                            error: None,
                        });
                        started.push(cmd);
                    }
                    _ => {}
                }
            }
        }
        started
    };

    // Fill d_std0 and d_std1 with 8 standard requests (4 each, so d_std1 has active_decodes=4 > fast.preempt_batch=2).
    for id in 1..=8 {
        assert!(r.submit_job(make_req(id, "standard")).accepted);
    }
    let std_decodes = drive_to_decode(&mut r);
    assert_eq!(std_decodes.len(), 8);
    let std1_reqs: Vec<_> = std_decodes
        .iter()
        .filter(|c| c.replica_id == d_std1)
        .cloned()
        .collect();
    assert_eq!(
        std1_reqs.len(),
        4,
        "d_std1 should have 4 active standard decodes"
    );

    // Fill d_fast to its preempt_batch (2), then submit 2 more fast requests to trigger preemption!
    for id in 101..=102 {
        assert!(r.submit_job(make_req(id, "fast")).accepted);
    }
    let fast_initial = drive_to_decode(&mut r);
    assert_eq!(fast_initial.len(), 2);
    assert!(fast_initial.iter().all(|c| c.replica_id == d_fast));

    for id in 103..=104 {
        assert!(r.submit_job(make_req(id, "fast")).accepted);
    }
    // Trigger immediate planner sample.
    r.set_resource_policy(QosPlanner::new(
        "m".into(),
        qos.clone(),
        CostConfig::default(),
    ));
    r.step();
    let mut role_cmd = None;
    for action in r.take_actions() {
        match action {
            RouterAction::SetReplicaRole(cmd) => role_cmd = Some(cmd),
            RouterAction::RunPrefill { cmd, .. } => {
                let p_node = r.cluster().replica(p).unwrap().node_id;
                r.on_prefill_done(PrefillDoneMsg {
                    handoff: HandoffDesc {
                        req_id: cmd.job.req_id,
                        prefill_node: p_node,
                        prefill_replica: p,
                        prefill_lease: cmd.lease,
                        first_token: 1,
                        first_token_logprob: None,
                        sealed_pages: 0,
                        tail_pages: vec![],
                        state_slots: vec![],
                        prompt_usage: PromptUsage::default(),
                    },
                    sealed: vec![],
                    error: None,
                });
            }
            _ => {}
        }
    }
    let role_cmd = role_cmd
        .expect("in-place Decode->Decode SetReplicaRole must fire WITHOUT draining d_std1 to 0");
    assert_eq!(role_cmd.replica_id, d_std1);
    assert_eq!(role_cmd.role, ReplicaRole::Decode);
    assert_eq!(role_cmd.tier, Some(TierId::new("fast")));
    assert!(!role_cmd.restart);
    assert_eq!(r.resources()[&d_std1].active_decodes, 4);

    // Apply the role switch while all 4 standard requests are still active!
    r.on_replica_role_applied(&role_cmd);
    r.step();

    // Inspect /admin/v1/cluster snapshot while 4 old-tier requests are still finishing on d_std1!
    let status = r.admin_cluster_status();
    let d1_admin = status
        .nodes
        .iter()
        .flat_map(|n| &n.replicas)
        .find(|rep| rep.replica_id == d_std1)
        .unwrap();
    assert_eq!(d1_admin.home_tier, Some(TierId::new("standard")));
    assert_eq!(d1_admin.tier, Some(TierId::new("fast")));
    assert!(d1_admin.preempted);
    assert_eq!(d1_admin.decode_batch_limit, Some(2));
    assert_eq!(d1_admin.draining_other_tier_seqs, 4);
    let std_group = status
        .group_load
        .iter()
        .find(|g| g.tier.as_str() == "standard")
        .unwrap();
    let fast_group = status
        .group_load
        .iter()
        .find(|g| g.tier.as_str() == "fast")
        .unwrap();
    assert_eq!(std_group.active_decodes, 8);
    assert_eq!(fast_group.active_decodes, 2);

    // Drive queues while active_decodes on d_std1 is 4 -> 3 -> 2: fast must NOT admit yet!
    let none_at_4 = drive_to_decode(&mut r);
    assert!(
        none_at_4.is_empty(),
        "fast must wait while d_std1 has active=4 >= 2"
    );

    let finish_std = |r: &mut TestRouter, cmd: &keel_router::wire::StartDecodeCmd| {
        r.on_finish_lease(FinishLeaseMsg {
            req_id: cmd.job.req_id,
            lease: cmd.lease,
            outputs: 5,
            output_keys: vec![],
            error: None,
            physical_depth: 0,
            confirmed_tokens: 0,
        });
    };

    finish_std(&mut r, &std1_reqs[0]); // active_decodes: 4 -> 3
    assert!(
        drive_to_decode(&mut r).is_empty(),
        "fast must wait at active=3 >= 2"
    );

    finish_std(&mut r, &std1_reqs[1]); // active_decodes: 3 -> 2
    assert!(
        drive_to_decode(&mut r).is_empty(),
        "fast must wait at active=2 >= 2"
    );

    // Now finish a 3rd standard request: active_decodes drops 2 -> 1 (1 standard STILL RUNNING!).
    // Smooth takeover: fast IMMEDIATELY admits 1 request WITHOUT waiting for active == 0!
    finish_std(&mut r, &std1_reqs[2]);
    let admitted_at_1 = drive_to_decode(&mut r);
    assert_eq!(
        admitted_at_1.len(),
        1,
        "fast must admit immediately once active_decodes drops to 1 < preempt_batch(2)"
    );
    assert_eq!(admitted_at_1[0].replica_id, d_std1);
    assert_eq!(r.resources()[&d_std1].active_decodes, 2);
    assert_eq!(
        r.resources()[&d_std1].draining_other_tier_decodes(Some(&TierId::new("fast"))),
        1
    );

    // Finish the 4th (final) standard request on d_std1 -> draining drops to 0, 2nd fast admits!
    finish_std(&mut r, &std1_reqs[3]);
    let admitted_at_0 = drive_to_decode(&mut r);
    assert_eq!(admitted_at_0.len(), 1);
    assert_eq!(admitted_at_0[0].replica_id, d_std1);
    assert_eq!(r.resources()[&d_std1].active_decodes, 2);
    assert_eq!(
        r.resources()[&d_std1].draining_other_tier_decodes(Some(&TierId::new("fast"))),
        0
    );

    // Verify all 4 finished standard requests were accounted to `standard`, NOT `fast`!
    let final_status = r.admin_cluster_status();
    let std_group = final_status
        .group_load
        .iter()
        .find(|g| g.tier.as_str() == "standard")
        .unwrap();
    let fast_group = final_status
        .group_load
        .iter()
        .find(|g| g.tier.as_str() == "fast")
        .unwrap();
    assert_eq!(
        (std_group.completed_generations, std_group.generated_tokens),
        (4, 20)
    );
    assert_eq!(
        (
            fast_group.completed_generations,
            fast_group.generated_tokens
        ),
        (0, 0)
    );
}

fn vision_job(id: u64, images: &[(u8, u32)]) -> PreprocessedJob {
    let mut j = job();
    j.req_id = ReqId(id);
    let mut offset = 0;
    for &(digest, rows) in images {
        j.media_spans.push(keel_router::MediaSpanInput {
            media_id: [digest; 16],
            start_token: offset,
            end_token: offset + rows,
        });
        offset += rows;
    }
    j
}

fn take_vision_attempt(router: &mut TestRouter, expected: &[(ReqId, ReplicaId)]) -> u64 {
    let prepared: Vec<_> = router
        .take_actions()
        .into_iter()
        .filter_map(|a| match a {
            RouterAction::PrepareVision { cmd, .. } => Some(cmd),
            _ => None,
        })
        .collect();
    assert_eq!(
        prepared
            .iter()
            .map(|cmd| (cmd.req_id, cmd.replica_id))
            .collect::<Vec<_>>(),
        expected
    );
    prepared[0].attempt
}

fn vision_round(router: &mut TestRouter) -> Vec<(ReqId, ReplicaId)> {
    router.step();
    router
        .take_actions()
        .into_iter()
        .filter_map(|a| match a {
            RouterAction::PrepareVision { cmd, .. } => Some((cmd.req_id, cmd.replica_id)),
            _ => None,
        })
        .collect()
}

#[test]
fn vision_projection_routes_around_full_replica_in_the_same_round() {
    let mut r = Router::new(QosPolicy::default(), RouterConfig::default());
    let a = register(&mut r, "a", ReplicaRole::Prefill, 256);
    let b = register(&mut r, "b", ReplicaRole::Prefill, 256);
    register(&mut r, "d", ReplicaRole::Decode, 256);
    for id in [a, b] {
        r.cluster_mut()
            .replica_mut(id)
            .unwrap()
            .capabilities
            .extensions["vision_cache_tokens"] = 10.into();
    }
    r.cluster_mut().replica_mut(b).unwrap().prefill_work.insert(
        keel_router::LeaseId(u64::MAX),
        keel_router::cluster::PrefillWork::new(500_000, 500_000),
    );
    for id in 1..=3 {
        assert!(r.submit_job(vision_job(id, &[(id as u8, 8)])).accepted);
    }
    assert_eq!(vision_round(&mut r), [(ReqId(1), a), (ReqId(2), b)]);
    assert!(vision_round(&mut r).is_empty());
    assert!(r.submit_job(vision_job(4, &[])).accepted);
    r.step();
    assert!(r.take_actions().iter().any(|a| matches!(a,
        RouterAction::RunPrefill { cmd, .. } if cmd.job.req_id == ReqId(4))));
    r.cancel_job(ReqId(1));
    assert_eq!(vision_round(&mut r), [(ReqId(3), a)]);
}

#[test]
fn vision_references_survive_ready_and_release_at_hybrid_prefill_done() {
    use keel_router::wire::{HybridPrefillDone, VisionResult};
    let mut r = Router::new(QosPolicy::default(), RouterConfig::default());
    let h = register(&mut r, "h", ReplicaRole::Hybrid, 256);
    r.cluster_mut()
        .replica_mut(h)
        .unwrap()
        .capabilities
        .extensions["vision_cache_tokens"] = 10.into();
    assert!(r.submit_job(vision_job(1, &[(1, 10), (1, 10)])).accepted);
    assert!(r.submit_job(vision_job(2, &[(1, 10)])).accepted);
    assert!(r.submit_job(vision_job(3, &[(2, 1)])).accepted);
    r.step();
    let attempt = take_vision_attempt(&mut r, &[(ReqId(1), h), (ReqId(2), h)]);
    r.cancel_job(ReqId(2));
    r.on_vision_result(VisionResult {
        attempt,
        req_id: ReqId(1),
        replica_id: h,
        error: None,
    });
    r.step();
    let actions = r.take_actions();
    assert!(
        !actions
            .iter()
            .any(|a| matches!(a, RouterAction::PrepareVision { .. }))
    );
    let lease = actions
        .iter()
        .find_map(|a| match a {
            RouterAction::RunPrefill { cmd, .. } if cmd.local.is_some() => Some(cmd.lease),
            _ => None,
        })
        .unwrap();
    assert!(vision_round(&mut r).is_empty());
    r.on_hybrid_prefill_done(HybridPrefillDone {
        replica_id: h,
        req_id: ReqId(1),
        lease,
    });
    assert_eq!(vision_round(&mut r), [(ReqId(3), h)]);
}

#[test]
fn vision_size_limit_uses_larger_replica_and_rejects_impossible_input_before_decode() {
    let mut r = Router::new(QosPolicy::default(), RouterConfig::default());
    let a = register(&mut r, "a", ReplicaRole::Prefill, 256);
    let b = register(&mut r, "b", ReplicaRole::Prefill, 256);
    register(&mut r, "d", ReplicaRole::Decode, 256);
    for (id, cap) in [(a, 5), (b, 10)] {
        r.cluster_mut()
            .replica_mut(id)
            .unwrap()
            .capabilities
            .extensions["vision_cache_tokens"] = cap.into();
    }
    assert!(r.submit_job(vision_job(1, &[(1, 8)])).accepted);
    assert_eq!(vision_round(&mut r), [(ReqId(1), b)]);
    assert!(r.submit_job(vision_job(2, &[(2, 11)])).accepted);
    r.step();
    let actions = r.take_actions();
    assert!(actions.iter().any(|a| matches!(a,
        RouterAction::JobFailed { msg, .. } if msg.req_id == ReqId(2)
        && msg.error.code == "vision_too_large" && msg.error.http_status() == 400)));
    assert!(
        !actions
            .iter()
            .any(|a| matches!(a, RouterAction::PrepareVision { .. }))
    );
}

#[test]
fn vision_error_frees_budget_and_full_local_prefix_bypasses_pressure() {
    use keel_router::wire::{PrefillDoneMsg, VisionResult};
    let mut r = Router::new(QosPolicy::default(), RouterConfig::default());
    let p = register(&mut r, "p", ReplicaRole::Prefill, 256);
    register(&mut r, "d", ReplicaRole::Decode, 256);
    let caps = &mut r.cluster_mut().replica_mut(p).unwrap().capabilities;
    caps.extensions["vision_cache_tokens"] = 8.into();
    caps.replay = Some(keel_engine_protocol::ReplayRequirements::default());
    assert!(r.submit_job(vision_job(1, &[(1, 8)])).accepted);
    r.step();
    let attempt = take_vision_attempt(&mut r, &[(ReqId(1), p)]);
    r.on_vision_result(VisionResult {
        attempt,
        req_id: ReqId(1),
        replica_id: p,
        error: Some(keel_protocol::ApiError::upstream(
            "vision_failed",
            "encoder failed",
        )),
    });
    let seed = vision_job(2, &[(2, 8)]);
    let sealed = seed.page_keys.iter().map(|k| (*k, Vec::new())).collect();
    assert!(r.submit_job(seed).accepted);
    r.step();
    let attempt = take_vision_attempt(&mut r, &[(ReqId(2), p)]);
    r.on_vision_result(VisionResult {
        attempt,
        req_id: ReqId(2),
        replica_id: p,
        error: None,
    });
    r.step();
    let cmd = r
        .take_actions()
        .into_iter()
        .find_map(|a| match a {
            RouterAction::RunPrefill { cmd, .. } => Some(cmd),
            _ => None,
        })
        .unwrap();
    r.on_prefill_done(PrefillDoneMsg {
        handoff: keel_router::HandoffDesc {
            req_id: ReqId(2),
            prefill_node: r.cluster().replica(p).unwrap().node_id,
            prefill_replica: p,
            prefill_lease: cmd.lease,
            first_token: 1,
            first_token_logprob: None,
            sealed_pages: 16,
            tail_pages: vec![],
            state_slots: vec![],
            prompt_usage: Default::default(),
        },
        sealed,
        error: None,
    });
    r.cancel_job(ReqId(2));
    let mut occupying = vision_job(3, &[(3, 8)]);
    occupying.page_keys = (100..116).map(PageKey).collect();
    assert!(r.submit_job(occupying).accepted);
    assert_eq!(vision_round(&mut r), [(ReqId(3), p)]);
    assert!(r.submit_job(vision_job(4, &[(2, 8)])).accepted);
    r.step();
    assert!(r.take_actions().iter().any(|a| matches!(a,
        RouterAction::RunPrefill { cmd, .. } if cmd.job.req_id == ReqId(4) && cmd.matched_pages > 0)));
}

#[test]
fn unrelated_tier_quota_does_not_turn_context_into_an_aggregate_limit() {
    use keel_qos::{GroupConfig, QosConfig, QosPlanner};
    let mut limited = GroupConfig {
        tier: "limited".into(),
        ..Default::default()
    };
    limited.running.max_requests = Some(2);
    let config = QosConfig {
        groups: vec![
            GroupConfig {
                tier: "fast".into(),
                priority: 10,
                ..Default::default()
            },
            limited,
        ],
        max_active_prefills: Some(4),
        max_admitted_kv_pages: Some(64),
        ..Default::default()
    };
    let policy = QosPolicy::default().with_qos(config.clone()).unwrap();
    let mut r = Router::new(policy, RouterConfig::default());
    r.set_resource_policy(QosPlanner::new("m".into(), config, CostConfig::default()));
    let p = register(&mut r, "p", ReplicaRole::Prefill, 256);
    register(&mut r, "d", ReplicaRole::Decode, 256);
    r.cluster_mut()
        .replica_mut(p)
        .unwrap()
        .capabilities
        .extensions["max_context_tokens"] = 1152.into();
    for id in 1..=5 {
        let mut j = job();
        j.req_id = ReqId(id);
        j.page_keys = (0..16).map(|k| PageKey(k + 16 * id as u128)).collect();
        assert!(r.submit_job(j).accepted);
    }
    r.step();
    assert_eq!(r.resources()[&p].active_prefills, 4);
    assert_eq!(r.resources()[&p].active_prefill_pages, 64);
    assert_eq!(r.prefill_queue_len(), 1);
}

#[test]
fn progress_is_scoped_to_the_live_lease_even_when_counts_match() {
    use keel_router::wire::{NodeHeartbeatMsg, PrefillProgress, ReplicaLoadReport};
    let mut r = Router::new(QosPolicy::default(), RouterConfig::default());
    let p = register(&mut r, "producer", ReplicaRole::Prefill, 256);
    register(&mut r, "consumer", ReplicaRole::Decode, 256);
    let node_id = r.cluster().replica(p).unwrap().node_id;
    let send = |r: &mut TestRouter, id| {
        let mut j = job();
        j.req_id = ReqId(id);
        assert!(r.submit_job(j).accepted);
        r.step();
        r.take_actions()
            .into_iter()
            .find_map(|a| match a {
                RouterAction::RunPrefill { cmd, .. } => Some(cmd.lease),
                _ => None,
            })
            .unwrap()
    };
    let report = |r: &mut TestRouter, lease, sequence, remaining| {
        r.apply_heartbeat(&NodeHeartbeatMsg {
            generation: 0,
            node_id,
            group_usage: vec![],
            preprocess: None,
            incarnation: Default::default(),
            transfer_lanes: Default::default(),
            replicas: vec![ReplicaLoadReport {
                replica_id: p,
                healthy: true,
                active_seqs: 1,
                queued_tokens: remaining as u64,
                progress_sequence: sequence,
                prefill_progress: vec![PrefillProgress {
                    service_age: (remaining == 128).then_some(keel_scheduling::turns::ServiceAge {
                        started: true,
                        wait_ms: 400,
                    }),
                    lease,
                    remaining,
                    submitted: if remaining == 128 { 0 } else { 16 },
                    loading: false,
                }],
                ..Default::default()
            }],
        });
    };
    let first = send(&mut r, 1);
    report(&mut r, first, 1, 32);
    let pressure = |r: &TestRouter| r.cluster().replica(p).unwrap().prefill_telemetry();
    assert_eq!(pressure(&r).prefill_remaining_tokens, 32);
    r.cancel_job(ReqId(1));
    assert_eq!(pressure(&r).prefill_remaining_tokens, 0);
    let second = send(&mut r, 2);
    report(&mut r, first, 2, 16);
    assert_eq!(pressure(&r).prefill_remaining_tokens, 1024);
    report(&mut r, second, 4, 128);
    report(&mut r, second, 3, 512);
    assert_eq!(pressure(&r).prefill_remaining_tokens, 128);
    assert_eq!(pressure(&r).prefill_in_flight_tokens, 0);
    assert_eq!(pressure(&r).prefill_oldest_ready_ms, 400);
    assert_eq!(pressure(&r).prefill_ready_shallow, 1);
    report(&mut r, second, 5, 256);
    assert_eq!(pressure(&r).prefill_in_flight_tokens, 16);
    assert_eq!(pressure(&r).prefill_oldest_ready_ms, 0);
    assert_eq!(pressure(&r).prefill_remaining_tokens, 256);
}
