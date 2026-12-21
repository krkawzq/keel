use super::*;
use keel_qos::{GroupConfig, QosConfig, QosPlanner};
use keel_router::{HandoffDesc, wire::PrefillDoneMsg};

fn router(cost: CostConfig, target: u32, backlog: u32) -> TestRouter {
    let cfg = QosConfig {
        groups: vec![GroupConfig {
            tier: "fast".into(),
            decode: keel_qos::DecodeConfig {
                preempt_batch: target,
                handoff_backlog_per_replica: backlog,
                ..Default::default()
            },
            ..Default::default()
        }],
        ..Default::default()
    };
    let policy = QosPolicy {
        cost: cost.clone(),
        ..Default::default()
    };
    let mut router = Router::new(
        policy.with_qos(cfg.clone()).unwrap(),
        RouterConfig::default(),
    );
    router.set_resource_policy(QosPlanner::new("m".into(), cfg, cost));
    router
}

fn separate_handoff(r: &mut TestRouter, id: ReplicaId) {
    r.cluster_mut()
        .replica_mut(id)
        .unwrap()
        .capabilities
        .extensions["handoff"] = serde_json::json!("00000000000000000000000000000002");
}

fn occupy_physical_slots(r: &mut TestRouter, id: ReplicaId) {
    // The hard limit is stable while external work occupies all slots.
    r.update_replica_resource(keel_router::wire::AdminReplicaResourceReq {
        replica_id: id,
        expected_generation: r.cluster().replica(id).unwrap().role_generation,
        locked: None,
        limits: Some(keel_router::resource::AdmissionLimits {
            decode: Some(2),
            ..Default::default()
        }),
        ..Default::default()
    })
    .unwrap();
    r.cluster_mut().replica_mut(id).unwrap().load.active_seqs = 8;
}

fn submit(r: &mut TestRouter, id: u64, pages: usize) {
    let mut j = job();
    j.req_id = ReqId(id);
    j.tokens.truncate(pages * 64);
    j.page_keys.truncate(pages);
    assert!(r.submit_job(j).accepted);
}

fn sent(r: &mut TestRouter) -> Vec<keel_router::wire::RunPrefillCmd> {
    r.step();
    r.take_actions()
        .into_iter()
        .filter_map(|a| match a {
            RouterAction::RunPrefill { cmd, .. } => Some(cmd),
            _ => None,
        })
        .collect()
}

#[test]
fn shared_prefix_does_not_share_handoff_pressure_even_when_the_producer_drains() {
    let mut r = router(Default::default(), 2, 1);
    let p = register(&mut r, "p", ReplicaRole::Prefill, 128);
    let d = register(&mut r, "full", ReplicaRole::Decode, 128);
    let alternate = register(&mut r, "idle", ReplicaRole::Decode, 128);
    separate_handoff(&mut r, alternate);
    occupy_physical_slots(&mut r, d);
    for id in 1..=5 {
        submit(&mut r, id, 16);
    }
    // A full group has just its one configured backlog position.
    let cmds = sent(&mut r);
    assert_eq!(cmds.len(), 1);
    register(&mut r, "peer", ReplicaRole::Prefill, 128);
    r.cluster_mut().replica_mut(p).unwrap().admin_draining = true;
    assert!(sent(&mut r).is_empty());
    let cmd = &cmds[0];
    r.on_prefill_done(PrefillDoneMsg {
        handoff: HandoffDesc {
            req_id: cmd.job.req_id,
            prefill_node: r.cluster().replica(p).unwrap().node_id,
            prefill_replica: p,
            prefill_lease: cmd.lease,
            first_token: 1,
            first_token_logprob: None,
            sealed_pages: 0,
            tail_pages: vec![],
            state_slots: vec![],
            prompt_usage: Default::default(),
        },
        sealed: vec![],
        error: None,
    });
    assert_eq!(r.decode_queue_len(), 1);
    assert!(sent(&mut r).is_empty());
    let other = register(&mut r, "alternate-p", ReplicaRole::Prefill, 128);
    separate_handoff(&mut r, other);
    let dispatched = sent(&mut r);
    assert_eq!(dispatched.len(), 3);
    assert!(dispatched.iter().all(|cmd| cmd.replica_id == other));
    assert_eq!(r.decode_queue_len(), 1);
}

#[test]
fn private_geometry_separates_decoders_even_with_identical_tags() {
    let mut r = router(Default::default(), 1, 0);
    register(&mut r, "p", ReplicaRole::Prefill, 128);
    let full = register(&mut r, "full", ReplicaRole::Decode, 128);
    occupy_physical_slots(&mut r, full);
    let other = register(&mut r, "other", ReplicaRole::Decode, 128);
    let caps = &mut r.cluster_mut().replica_mut(other).unwrap().capabilities;
    let kind = caps
        .kv_kinds
        .iter_mut()
        .find(|k| k.coverage == Coverage::Handoff)
        .unwrap();
    kind.ranks[0].parts[0].len += 1;
    submit(&mut r, 1, 16);
    assert!(sent(&mut r).is_empty());
    r.cluster_mut().replica_mut(full).unwrap().load.active_seqs = 7;
    assert_eq!(sent(&mut r).len(), 1);
}

#[test]
fn short_only_workspace_cannot_fund_long_prompts_in_the_same_pool() {
    let mut r = router(Default::default(), 2, 1);
    register(&mut r, "p", ReplicaRole::Prefill, 256);
    register(&mut r, "large", ReplicaRole::Decode, 256);
    register(&mut r, "small", ReplicaRole::Decode, 8);
    for id in 1..=6 {
        submit(&mut r, id, 16);
    }
    assert_eq!(sent(&mut r).len(), 3);
    assert!(sent(&mut r).is_empty());
    // Exercise capacity independently of first-writer serialization.
    let mut short = job();
    short.req_id = ReqId(7);
    short.tokens = vec![7; 256];
    short.page_keys = (100..104).map(PageKey).collect();
    assert!(r.submit_job(short).accepted);
    let wave = sent(&mut r);
    assert_eq!(wave.len(), 1);
    assert_eq!(wave[0].job.req_id, ReqId(7));
}

#[test]
fn hybrid_uses_local_decode_when_batch_consumes_the_remote_opening() {
    let mut r = router(Default::default(), 1, 0);
    let p = register(&mut r, "hybrid", ReplicaRole::Hybrid, 128);
    let remote = register(&mut r, "remote", ReplicaRole::Decode, 128);
    r.cluster_mut().replica_mut(p).unwrap().load.tpot_us = 20_000;
    submit(&mut r, 1, 16);
    submit(&mut r, 2, 16);
    let wave = sent(&mut r);
    assert_eq!(wave.len(), 2);
    assert!(wave[0].local.is_none());
    assert!(wave[1].local.is_some());
    assert_eq!(r.resources()[&remote].active_decodes, 0);
    assert_eq!(r.resources()[&p].active_decodes, 1);
}

#[test]
fn future_decode_work_can_shift_the_next_prefill_to_an_independent_route() {
    let cost = CostConfig {
        default: ComputeProfile {
            decode_member_us: 4000,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut r = router(cost, 4, 0);
    let first = register(&mut r, "p1", ReplicaRole::Prefill, 128);
    register(&mut r, "d1", ReplicaRole::Decode, 128);
    let second = register(&mut r, "p2", ReplicaRole::Prefill, 128);
    let d = register(&mut r, "d2", ReplicaRole::Decode, 128);
    separate_handoff(&mut r, second);
    separate_handoff(&mut r, d);
    r.cluster_mut()
        .replica_mut(second)
        .unwrap()
        .prefill_work
        .insert(
            keel_router::LeaseId(u64::MAX),
            keel_router::cluster::PrefillWork::new(4096, 4096),
        );
    submit(&mut r, 1, 16);
    submit(&mut r, 2, 16);
    let wave = sent(&mut r);
    assert_eq!(wave.len(), 2);
    assert_eq!(wave[0].replica_id, first);
    assert_eq!(wave[1].replica_id, second);
}

#[test]
fn running_reserves_survive_multiple_polls_and_end_with_prefill() {
    use keel_qos::ActiveQuota;
    let mut cfg = QosConfig {
        trace_every: 1,
        max_active_prefills: Some(3),
        max_admitted_kv_pages: Some(48),
        groups: vec![
            GroupConfig {
                tier: "fast".into(),
                priority: 10,
                running: ActiveQuota {
                    reserve_requests: 1,
                    reserve_pages: 16,
                    ..Default::default()
                },
                ..Default::default()
            },
            GroupConfig {
                tier: "bulk".into(),
                priority: 1,
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    cfg.validate().unwrap();
    let mut r = Router::new(
        QosPolicy::default().with_qos(cfg.clone()).unwrap(),
        RouterConfig::default(),
    );
    r.set_resource_policy(QosPlanner::new(
        "m".into(),
        cfg.clone(),
        CostConfig::default(),
    ));
    let p = register(&mut r, "p", ReplicaRole::Prefill, 128);
    register(&mut r, "d", ReplicaRole::Decode, 128);
    register_at(&mut r, "b", ReplicaRole::Decode, 128, "bulk");
    for id in 1..=4 {
        let mut j = job();
        j.req_id = ReqId(id);
        j.tier = TierId::new("bulk");
        assert!(r.submit_job(j).accepted);
    }
    let first = sent(&mut r);
    assert_eq!(first.len(), 2);
    assert!(sent(&mut r).is_empty());
    let stats = r.admin_cluster_status().prefill_planning;
    assert_eq!(stats[1].proposed, 2);
    assert!(stats[1].quota_blocked > 0);
    let trace = stats[1].last_sample.unwrap();
    assert_eq!(trace.replica, p);
    assert_eq!(trace.prefill_us, 15360);
    submit(&mut r, 5, 16);
    let fast = sent(&mut r);
    assert_eq!(fast.len(), 1);
    assert_eq!(fast[0].job.req_id, ReqId(5));
    assert_eq!(r.resources()[&p].active_by_group[&2].requests, 2);
    r.cancel_job(first[0].job.req_id);
    assert_eq!(r.resources()[&p].active_by_group[&2].requests, 1);
    assert_eq!(sent(&mut r).len(), 1);
    cfg.groups[1].running.reserve_requests = 3;
    assert!(cfg.validate().is_err());
}

#[test]
fn gather_budget_prefers_a_writable_local_path_under_pressure() {
    for budget in [0, u64::MAX] {
        let cfg = QosConfig {
            max_gather_bytes_per_round: Some(budget),
            groups: vec![GroupConfig {
                tier: "fast".into(),
                ..Default::default()
            }],
            ..Default::default()
        };
        let mut r = Router::new(
            QosPolicy::default().with_qos(cfg.clone()).unwrap(),
            RouterConfig::default(),
        );
        r.set_resource_policy(QosPlanner::new("m".into(), cfg, CostConfig::default()));
        let warm = register(&mut r, "warm", ReplicaRole::Hybrid, 64);
        submit(&mut r, 1, 16);
        let first = sent(&mut r).pop().unwrap();
        r.on_seal_pages(keel_router::wire::SealPagesMsg {
            lease: first.lease,
            pages: first.job.page_keys.iter().map(|&k| (k, vec![])).collect(),
        });
        r.on_finish_lease(keel_router::wire::FinishLeaseMsg {
            req_id: ReqId(1),
            lease: first.lease,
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
                keel_router::cluster::PrefillWork::new(100000, 100000),
            );
        submit(&mut r, 2, 16);
        let second = sent(&mut r).pop().unwrap();
        assert_eq!(second.replica_id, if budget == 0 { warm } else { cold });
        assert_eq!(second.matched_pages, 16);
        assert_eq!(second.loads.is_empty(), budget == 0);
    }
}

#[test]
fn a_shared_cost_model_changes_live_routing_and_future_decode_charges() {
    use keel_qos::cost::{CostModel, DecodeWork, PrefillWork, Transfer, TransferWork};
    use std::sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    };

    #[derive(Debug, Default)]
    struct Measurement {
        prefill: AtomicU64,
        decode: AtomicU64,
        handoff: AtomicU64,
    }

    impl CostModel for Measurement {
        fn prefill_us(&self, input: PrefillWork<'_>, default: u64) -> u64 {
            if input.tokens > 0 && input.target.key.role == ReplicaRole::Prefill {
                self.prefill.fetch_add(1, Ordering::Relaxed);
                if input.target.key.device == Some("fast") {
                    return 1;
                }
            }
            default
        }
        fn decode_step_us(&self, input: DecodeWork<'_>, default: u64) -> u64 {
            if input.load.active == 0 && input.prompt_tokens > 0 {
                self.decode.fetch_add(1, Ordering::Relaxed);
            }
            default
        }
        fn transfer_us(&self, input: TransferWork<'_>, default: u64) -> u64 {
            if let Transfer::Handoff(source) = input.kind
                && input.bytes > 0
            {
                let producer = source.replica.expect("live Prefill producer");
                assert_eq!(producer.node_id, source.node);
                assert_eq!(
                    producer.capabilities.kv_kinds.len(),
                    input.destination_kinds.len()
                );
                self.handoff.fetch_add(1, Ordering::Relaxed);
            }
            default
        }
    }
    let model = Arc::new(Measurement::default());
    let cfg = QosConfig {
        groups: vec![GroupConfig {
            tier: "fast".into(),
            ..Default::default()
        }],
        rebalance: keel_qos::RebalanceConfig {
            enabled: true,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut router = QosPolicy::default()
        .with_cost_model(model.clone())
        .with_qos(cfg)
        .unwrap()
        .into_router("m", RouterConfig::default())
        .unwrap();
    register(&mut router, "first", ReplicaRole::Prefill, 128);
    let fast = register_device(
        &mut router,
        "accelerated",
        ReplicaRole::Prefill,
        128,
        "fast",
        1,
        Some("fast"),
    );
    assert_eq!(
        router.cluster().replica(fast).unwrap().device.as_deref(),
        Some("fast")
    );
    register(&mut router, "d", ReplicaRole::Decode, 128);
    submit(&mut router, 1, 16);
    let cmd = sent(&mut router).pop().unwrap();
    assert_eq!(cmd.replica_id, fast);
    // The capacity planner samples the queue, then placement scores both workers.
    assert!(model.prefill.load(Ordering::Relaxed) >= 3);
    assert!(model.decode.load(Ordering::Relaxed) > 0);
    assert!(model.handoff.load(Ordering::Relaxed) > 0);
}

fn branch(id: u64, common: usize) -> PreprocessedJob {
    let mut req = job();
    req.req_id = ReqId(id);
    req.tokens[common * 64..].fill(id as u32);
    for (n, k) in req.page_keys.iter_mut().enumerate().skip(common) {
        *k = PageKey((u128::from(id) << 64) | n as u128);
    }
    req
}

fn seal_prompt(r: &mut TestRouter, cmd: &keel_router::wire::RunPrefillCmd, from: usize, to: usize) {
    let keys = &cmd.job.page_keys;
    let ack = r
        .on_seal_range(keel_router::wire::SealRangeMsg {
            req_id: cmd.job.req_id,
            lease: cmd.lease,
            epoch: 1,
            start_depth: from as u32,
            predecessor: from.checked_sub(1).map(|i| keys[i]),
            predecessor_incarnation: None,
            pages: keys[from..to]
                .iter()
                .map(|&key| (key, Vec::new()))
                .collect(),
            confirmed_tokens: (to * 64) as u64,
            terminal: false,
        })
        .unwrap();
    assert_eq!(ack.rejected, None);
    assert_eq!(ack.sealed_depth as usize, to);
}

#[test]
fn concurrent_branches_wait_for_their_parent_only() {
    for role in [ReplicaRole::Hybrid, ReplicaRole::Prefill] {
        let mut r = Router::new(QosPolicy::default(), RouterConfig::default());
        register(&mut r, "p", role, 128);
        if role == ReplicaRole::Prefill {
            register(&mut r, "d", ReplicaRole::Decode, 128);
        }
        assert!(r.submit_job(branch(1, 3)).accepted);
        assert!(r.submit_job(branch(2, 3)).accepted);
        let mut cmds = sent(&mut r);
        assert_eq!(cmds.len(), 1);
        let leader = cmds.pop().unwrap();
        seal_prompt(&mut r, &leader, 0, 1);
        assert!(sent(&mut r).is_empty());
        seal_prompt(&mut r, &leader, 1, 3);
        let follower = sent(&mut r).pop().unwrap();
        assert_eq!(follower.matched_pages, 3);
        assert_ne!(leader.job.req_id, follower.job.req_id);
        seal_prompt(&mut r, &leader, 3, 16);
        seal_prompt(&mut r, &follower, 3, 16);
        for cmd in [&leader, &follower] {
            let domain = cmd.job.cache_domain.as_ref().unwrap();
            assert_eq!(
                r.cache()
                    .query_prefix(domain, &cmd.job.page_keys, &[], None)
                    .usable_pages,
                16
            );
        }
    }
}

#[test]
fn cancelled_writer_releases_its_claim_on_the_execution_fence() {
    let mut r = Router::new(QosPolicy::default(), RouterConfig::default());
    register(&mut r, "h", ReplicaRole::Hybrid, 128);
    assert!(r.submit_job(branch(1, 4)).accepted);
    let leader = sent(&mut r).pop().unwrap();
    assert!(r.submit_job(branch(2, 4)).accepted);
    assert!(sent(&mut r).is_empty());
    r.cancel_job(leader.job.req_id);
    r.on_finish_lease(keel_router::wire::FinishLeaseMsg {
        req_id: leader.job.req_id,
        lease: leader.lease,
        outputs: 0,
        output_keys: vec![],
        error: Some("cancelled".into()),
        physical_depth: 0,
        confirmed_tokens: 0,
    });
    let next = sent(&mut r).pop().unwrap();
    assert_eq!(next.job.req_id, ReqId(2));
    seal_prompt(&mut r, &next, 0, 16);
}

#[test]
fn gather_budget_defers_a_second_head_and_allows_a_shared_fill() {
    // Each projection has enough credit for one distinct parent.
    let mut r = Router::new(QosPolicy::default(), RouterConfig::default());
    let warm = register(&mut r, "warm", ReplicaRole::Hybrid, 128);
    for id in 1..=2 {
        let mut seed = branch(id, 0);
        seed.page_keys.truncate(3);
        seed.tokens.truncate(192);
        assert!(r.submit_job(seed).accepted);
        let cmd = sent(&mut r).pop().unwrap();
        seal_prompt(&mut r, &cmd, 0, 3);
        r.on_finish_lease(keel_router::wire::FinishLeaseMsg {
            req_id: cmd.job.req_id,
            lease: cmd.lease,
            outputs: 1,
            output_keys: vec![],
            error: None,
            physical_depth: 3,
            confirmed_tokens: 192,
        });
    }
    let cold = register(&mut r, "cold", ReplicaRole::Hybrid, 128);
    r.cluster_mut().replica_mut(warm).unwrap().admin_draining = true;
    let budget = CostConfig::default().transfer_bytes(r.cluster().replica(cold).unwrap(), 3, false);
    assert!(budget > 0);
    let cfg = QosConfig {
        max_gather_bytes_per_round: Some(budget),
        groups: vec![GroupConfig {
            tier: "fast".into(),
            ..Default::default()
        }],
        ..Default::default()
    };
    r.tune_policy(QosPolicy::default().with_qos(cfg.clone()).unwrap());
    r.set_resource_policy(QosPlanner::new("m".into(), cfg, CostConfig::default()));
    let child = |id: u64, parent: u64| {
        let mut j = branch(id, 0);
        j.tokens[..192].fill(parent as u32);
        j.page_keys[..3].copy_from_slice(&branch(parent, 0).page_keys[..3]);
        j
    };
    assert!(r.submit_job(child(3, 1)).accepted);
    assert!(r.submit_job(child(4, 2)).accepted);
    let mut first = sent(&mut r);
    assert_eq!(first.len(), 1);
    let owner = first.pop().unwrap();
    assert_eq!(owner.matched_pages, 3);
    assert!(r.submit_job(child(5, owner.job.req_id.0 - 2)).accepted);
    let second = sent(&mut r);
    assert_eq!(second.len(), 2);
    assert!(second.iter().all(|cmd| cmd.matched_pages == 3));
    let shared = second
        .iter()
        .find(|cmd| cmd.job.req_id == ReqId(5))
        .unwrap();
    assert_eq!(shared.shared_tickets, vec![owner.load_ticket.unwrap()]);
    assert!(shared.loads.is_empty());
}

#[test]
fn prefill_retains_a_reused_head_across_decode_handoffs() {
    use keel_router::wire::{FinishLeaseMsg, KvLoadedMsg};
    let mut r = Router::new(QosPolicy::default(), RouterConfig::default());
    let p = register(&mut r, "p", ReplicaRole::Prefill, 512);
    register(&mut r, "d", ReplicaRole::Decode, 512);
    for (id, expected, local) in [(1, 0, true), (2, 3, false), (3, 3, true)] {
        assert!(r.submit_job(branch(id, 3)).accepted);
        let cmd = sent(&mut r).pop().unwrap();
        assert_eq!(cmd.matched_pages, expected);
        assert_eq!(cmd.loads.is_empty(), local);
        if let Some(t) = cmd.load_ticket {
            r.on_kv_loaded(KvLoadedMsg {
                req_id: ReqId(id),
                ticket: Some(t),
                handoff: None,
                ok: true,
                error: None,
            });
        }
        seal_prompt(&mut r, &cmd, expected as usize, 16);
        r.on_prefill_done(PrefillDoneMsg {
            handoff: HandoffDesc {
                req_id: ReqId(id),
                prefill_node: r.cluster().replica(p).unwrap().node_id,
                prefill_replica: p,
                prefill_lease: cmd.lease,
                first_token: 1,
                first_token_logprob: None,
                sealed_pages: 16,
                tail_pages: vec![],
                state_slots: cmd.private_slots,
                prompt_usage: Default::default(),
            },
            sealed: vec![],
            error: None,
        });
        r.step();
        let d = r
            .take_actions()
            .into_iter()
            .find_map(|a| match a {
                RouterAction::StartDecode { cmd, .. } => Some(cmd),
                _ => None,
            })
            .unwrap();
        r.on_kv_loaded(KvLoadedMsg {
            req_id: ReqId(id),
            ticket: d.load_ticket,
            handoff: Some(keel_engine_protocol::TransferId(d.lease.0)),
            ok: true,
            error: None,
        });
        r.on_finish_lease(FinishLeaseMsg {
            req_id: ReqId(id),
            lease: d.lease,
            outputs: 1,
            output_keys: vec![],
            error: None,
            physical_depth: 16,
            confirmed_tokens: 1024,
        });
        assert_eq!(r.active_count(), 0);
    }
}

#[test]
fn dedicated_region_prefers_its_owner_and_can_borrow_a_free_neighbor() {
    let mut r = tiered_router(1);
    let producers: Vec<_> = (0..4)
        .map(|i| register(&mut r, &format!("p{i}"), ReplicaRole::Prefill, 256))
        .collect();
    register(&mut r, "fast", ReplicaRole::Decode, 256);
    register_at(&mut r, "batch", ReplicaRole::Decode, 256, "batch");
    for i in 0..2 {
        let mut j = job();
        j.req_id = ReqId(10 + i);
        j.tier = TierId::new("batch");
        j.tokens[0] += i as u32;
        assert!(r.submit_job(j).accepted);
        let cmds = sent(&mut r);
        assert_eq!(cmds.len(), 1);
        let cmd = &cmds[0];
        let group = cmd.directive.group.unwrap();
        assert_eq!(group.id, 2);
        if i == 0 {
            assert_eq!(cmd.replica_id, producers[3]);
            assert_eq!(group.share, 1_000_000);
        } else {
            assert!(producers[..3].contains(&cmd.replica_id));
            assert_eq!(group.share, 250_000);
        }
    }
}

#[test]
fn calibrated_cost_is_frozen_at_dispatch_and_released_on_cancel() {
    let mut r = router(
        CostConfig {
            default: ComputeProfile {
                prefill_ns_per_token: 16000,
                context_ns_per_128k: 800,
                ..Default::default()
            },
            ..Default::default()
        },
        4,
        0,
    );
    let p = register(&mut r, "p", ReplicaRole::Prefill, 256);
    register(&mut r, "d", ReplicaRole::Decode, 256);
    let rep = r.cluster_mut().replica_mut(p).unwrap();
    rep.load.sched.prefill_timing = keel_scheduling::turns::StepTiming {
        cost_permille: 1250,
        samples: 100,
    };
    submit(&mut r, 9, 16);
    let c = sent(&mut r).pop().unwrap();
    assert_eq!(c.directive.cost.base_ns, 20000);
    assert_eq!(c.directive.cost.context_ns_per_128k, 1000);
    let rep = r.cluster_mut().replica_mut(p).unwrap();
    rep.load.sched.prefill_timing.cost_permille = 1500;
    assert_eq!(rep.prefill_work[&c.lease].cost, Some(c.directive.cost));
    r.cancel_job(ReqId(9));
    assert!(
        !r.cluster()
            .replica(p)
            .unwrap()
            .prefill_work
            .contains_key(&c.lease)
    );
}

#[test]
fn disabling_prefill_share_barrier_removes_regions_and_ledger_and_broadcasts_runtime_toggle() {
    let build_cfg = |barrier: bool| QosConfig {
        prefill_share_barrier: barrier,
        groups: vec![
            GroupConfig {
                tier: "fast".into(),
                priority: 20,
                prefill: keel_qos::PrefillConfig { share: 3 },
                decode: keel_qos::DecodeConfig {
                    preempt_batch: 8,
                    ..Default::default()
                },
                ..Default::default()
            },
            GroupConfig {
                tier: "batch".into(),
                priority: 10,
                prefill: keel_qos::PrefillConfig { share: 1 },
                decode: keel_qos::DecodeConfig {
                    preempt_batch: 8,
                    ..Default::default()
                },
                ..Default::default()
            },
        ],
        ..Default::default()
    };

    let cfg = RouterConfig {
        min_gather_tokens: 1,
        ..RouterConfig::default()
    };
    let mut r = QosPolicy::default()
        .with_qos(build_cfg(false))
        .unwrap()
        .into_router("m", cfg.clone())
        .unwrap();
    let producers: Vec<_> = (0..4)
        .map(|i| register(&mut r, &format!("p{i}"), ReplicaRole::Prefill, 256))
        .collect();
    register(&mut r, "fast", ReplicaRole::Decode, 256);
    register_at(&mut r, "batch", ReplicaRole::Decode, 256, "batch");

    // Without the share barrier, batch is not biased to producers[3] (lands on producers[0])
    // while retaining producers[0]'s true local share for clean recovery if re-enabled.
    let mut j = job();
    j.req_id = ReqId(1);
    j.tier = TierId::new("batch");
    assert!(r.submit_job(j).accepted);
    let cmd = sent(&mut r).pop().unwrap();
    assert_eq!(cmd.replica_id, producers[0]);
    let group = cmd.directive.group.unwrap();
    assert_eq!(group.id, 2);
    assert_eq!(group.share, 250_000);
    r.cancel_job(ReqId(1));
    let _ = r.take_actions();

    // Queue ordering ignores ServiceLedger ratio: a shorter batch prompt beats a longer fast prompt
    // even after batch already ran earlier.
    let mut fast_long = job();
    fast_long.req_id = ReqId(2);
    fast_long.tier = TierId::new("fast");
    fast_long.tokens = (0..512).collect();
    fast_long.page_keys = (1..=32u128).map(PageKey).collect();
    let mut batch_short = job();
    batch_short.req_id = ReqId(3);
    batch_short.tier = TierId::new("batch");
    batch_short.tokens = (0..16).collect();
    batch_short.page_keys = vec![PageKey(99)];
    assert!(r.submit_job(fast_long).accepted);
    assert!(r.submit_job(batch_short).accepted);
    let dispatches = sent(&mut r);
    assert_eq!(dispatches.len(), 2);
    assert_eq!(dispatches[0].job.req_id, ReqId(3));
    assert_eq!(dispatches[1].job.req_id, ReqId(2));
    r.cancel_job(ReqId(2));
    r.cancel_job(ReqId(3));
    let _ = r.take_actions();

    // Even when a replica on a healthy cordoned/paused node is recovering, embedded runtime
    // toggle still pushes UpdateReplicaSchedParams to it.
    r.cluster_mut().replica_mut(producers[1]).unwrap().healthy = false;
    let p2_node = r.cluster().replica(producers[2]).unwrap().node_id;
    r.cluster_mut().node_mut(p2_node).unwrap().lifecycle = keel_router::NodeLifecycle::Paused;
    let (mut policy, planner) = QosPolicy::default()
        .with_qos(build_cfg(true))
        .unwrap()
        .prepare_router("m", &cfg)
        .unwrap();
    policy.inherit_service(r.policy_mut());
    r.tune_policy_with_resources(policy, planner.unwrap())
        .unwrap();
    let updates: Vec<_> = r
        .take_actions()
        .into_iter()
        .filter_map(|a| match a {
            RouterAction::UpdateReplicaSchedParams { cmd, .. } => Some(cmd),
            _ => None,
        })
        .collect();
    assert_eq!(updates.len(), 6);
    assert!(updates.iter().any(|u| u.replica_id == producers[1]));
    assert!(updates.iter().any(|u| u.replica_id == producers[2]));
    assert!(
        updates
            .iter()
            .all(|u| u.prefill_assembly.is_none() && u.prefill_share_barrier == Some(true))
    );
    r.cluster_mut().replica_mut(producers[1]).unwrap().healthy = true;
    r.cluster_mut().node_mut(p2_node).unwrap().lifecycle = keel_router::NodeLifecycle::Active;
    assert_eq!(
        r.admin_cluster_status().qos.unwrap().prefill_share_barrier,
        true
    );

    // After re-enabling, batch returns to its home region (producers[3]).
    let mut j = job();
    j.req_id = ReqId(4);
    j.tier = TierId::new("batch");
    assert!(r.submit_job(j).accepted);
    let cmd = sent(&mut r).pop().unwrap();
    assert_eq!(cmd.replica_id, producers[3]);
    assert_eq!(cmd.directive.group.unwrap().share, 1_000_000);
    r.cancel_job(ReqId(4));
    let _ = r.take_actions();

    // With managed worker tuning enabled, tune_policy_with_resources defers worker delivery
    // to versioned TuneNode and does not emit unversioned UpdateReplicaSchedParams.
    let mut managed = QosPolicy::default()
        .with_qos(build_cfg(true))
        .unwrap()
        .into_router("m", cfg.clone())
        .unwrap()
        .with_managed_worker_tuning(true);
    let p0 = register(&mut managed, "mp0", ReplicaRole::Prefill, 256);
    let p1 = register(&mut managed, "mp1", ReplicaRole::Prefill, 256);
    register(&mut managed, "mfast", ReplicaRole::Decode, 256);
    register_at(&mut managed, "mbatch", ReplicaRole::Decode, 256, "batch");
    let (mut off_policy, off_planner) = QosPolicy::default()
        .with_qos(build_cfg(false))
        .unwrap()
        .prepare_router("m", &cfg)
        .unwrap();
    off_policy.inherit_service(managed.policy_mut());
    managed
        .tune_policy_with_resources(off_policy, off_planner.unwrap())
        .unwrap();
    assert!(
        !managed
            .take_actions()
            .into_iter()
            .any(|a| matches!(a, RouterAction::UpdateReplicaSchedParams { .. }))
    );

    // On a 2-producer 3:1 pool, disabling the barrier preserves p1's true 1:1 local shares
    // (500_000 : 500_000) on dispatched directives for clean re-enabling.
    let mut f0 = job();
    f0.req_id = ReqId(10);
    f0.tier = TierId::new("fast");
    let mut f1 = job();
    f1.req_id = ReqId(11);
    f1.tier = TierId::new("fast");
    f1.tokens[0] += 1;
    let mut b1 = job();
    b1.req_id = ReqId(12);
    b1.tier = TierId::new("batch");
    b1.tokens[0] += 2;
    assert!(managed.submit_job(f0).accepted);
    assert!(managed.submit_job(f1).accepted);
    assert!(managed.submit_job(b1).accepted);
    let cmds = sent(&mut managed);
    assert_eq!(cmds.len(), 3);
    assert_eq!(cmds[0].replica_id, p0);
    assert_eq!(cmds[1].replica_id, p1);
    assert_eq!(cmds[1].directive.group.unwrap().share, 500_000);
    assert_eq!(cmds[2].replica_id, p0);
    assert_eq!(cmds[2].directive.group.unwrap().share, 250_000);
}
