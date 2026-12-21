use super::*;
use keel_router::resource::{
    AdmissionLimits, ResourceAction, ResourcePlan, ResourcePolicy, ResourceView,
};
use keel_router::wire::{AdminReplicaResourceReq, AdminReplicaRoleReq, HybridPrefillDone};
use keel_router::{LeaseId, PrefillQueue, PrefixQueryResult};

struct Policy(Vec<ResourceAction>);
impl ResourcePolicy for Policy {
    fn plan(&mut self, _view: &ResourceView<'_>) -> ResourcePlan {
        ResourcePlan {
            actions: self.0.clone(),
        }
    }
}

fn register<P: keel_router::RouterPolicy>(
    router: &mut Router<P>,
    name: &str,
    role: ReplicaRole,
) -> ReplicaId {
    let reply = router
        .register_node(
            RegisterNodeReq {
                proc_name: name.into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: name.into(),
                host_mem_bytes: 1 << 30,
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
                        ep_name: name.into(),
                        capabilities: test_caps("test-model", 4),
                        slots_per_kind: vec![32, 8],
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
    reply.replicas[0].replica_id
}

fn manual(id: ReplicaId) -> AdminReplicaResourceReq {
    AdminReplicaResourceReq {
        replica_id: id,
        expected_generation: 0,
        limits: None,
        ..Default::default()
    }
}

#[test]
fn zero_page_turns_respect_pauses_and_live_limit_reductions() {
    let mut router = Router::new(default_policy(), RouterConfig::default());
    let p = register(&mut router, "p", ReplicaRole::Prefill);
    let mut resource = router.resources()[&p].clone();
    resource.limits.prefill_pages = Some(0);
    assert!(!resource.allows_prefill(0));
    resource.active_prefill_pages = 2;
    resource.limits.prefill_pages = Some(1);
    assert!(!resource.allows_prefill(0));
    resource.limits.prefill_pages = Some(2);
    assert!(resource.allows_prefill(0));
    assert!(!resource.allows_prefill(1));
    resource.limits.prefill_pages = None;
    assert!(resource.allows_prefill(u32::MAX - 2));
    assert!(!resource.allows_prefill(u32::MAX - 1));
}

#[test]
fn only_local_prefix_pages_are_free_and_terminal_paths_return_the_exact_charge() {
    let mut r = Router::new(
        default_policy(),
        RouterConfig {
            min_gather_tokens: 0,
            ..Default::default()
        },
    );
    let p = register(&mut r, "p", ReplicaRole::Prefill);
    assert!(
        r.submit_job(make_job(1, "fast", vec![1; 8], vec![17, 18]))
            .accepted
    );
    r.step();
    let RouterAction::RunPrefill { cmd, .. } = r.take_actions().remove(0) else {
        panic!()
    };
    for key in [17, 18] {
        r.cache_mut().seal(cmd.lease, PageKey(key), &[]).unwrap();
    }
    let finish = |req_id, lease| FinishLeaseMsg {
        req_id,
        lease,
        outputs: 0,
        output_keys: vec![],
        error: None,
        physical_depth: 0,
        confirmed_tokens: 0,
    };
    r.cancel_job(ReqId(1));
    r.on_finish_lease(finish(ReqId(1), cmd.lease));
    let other = register(&mut r, "other", ReplicaRole::Prefill);
    for id in [p, other] {
        r.update_replica_resource(AdminReplicaResourceReq {
            limits: Some(AdmissionLimits {
                prefill_pages: Some(2),
                ..Default::default()
            }),
            ..manual(id)
        })
        .unwrap();
    }
    for id in 2..=4 {
        assert!(
            r.submit_job(make_job(id, "fast", vec![1; 9], vec![17, 18]))
                .accepted
        );
    }
    r.step();
    let mut ran = 0;
    assert_eq!(r.resources()[&p].active_prefill_pages, 2);
    assert_eq!(r.resources()[&other].active_prefills, 0);
    for action in r.take_actions() {
        if let RouterAction::RunPrefill { cmd, .. } = action {
            assert_eq!(cmd.matched_pages, 2);
            assert_eq!(cmd.replica_id, p);
            ran += 1;
            let done = PrefillDoneMsg {
                handoff: HandoffDesc {
                    req_id: cmd.job.req_id,
                    prefill_node: r.cluster().replica(p).unwrap().node_id,
                    prefill_replica: p,
                    prefill_lease: cmd.lease,
                    first_token: 9,
                    first_token_logprob: None,
                    sealed_pages: 2,
                    tail_pages: vec![(KindId(0), cmd.page_tables[0].1[2])],
                    state_slots: cmd.private_slots.clone(),
                    prompt_usage: PromptUsage::default(),
                },
                sealed: vec![],
                error: (ran == 2)
                    .then(|| keel_protocol::ApiError::upstream("prefill_failed", "failed")),
            };
            r.on_prefill_done(done.clone());
            r.on_prefill_done(done);
            assert_eq!(r.resources()[&p].active_prefill_pages, 2 - ran);
        }
    }
    assert_eq!(ran, 2);
    assert_eq!(r.resources()[&p].active_prefills, 0);
}

#[test]
fn hybrid_budgets_are_lease_scoped_and_finish_once() {
    let mut router = Router::new(default_policy(), RouterConfig::default());
    let h = register(&mut router, "hybrid", ReplicaRole::Hybrid);
    let limits = AdmissionLimits {
        prefill: Some(1),
        decode: Some(2),
        prefill_pages: Some(1),
    };
    router.set_resource_policy(Policy(vec![ResourceAction::SetLimits {
        replica_id: h,
        expected_generation: 0,
        limits,
    }]));
    // The first job exceeds the page budget; it cannot pin a physical lease or hide the shorter jobs.
    for (id, len) in [(1, 5), (2, 2), (3, 2), (4, 2)] {
        assert!(
            router
                .submit_job(make_job(
                    id,
                    "fast",
                    vec![1; len],
                    if len >= 4 { vec![123] } else { vec![] }
                ))
                .accepted
        );
    }
    router.step();
    let actions = router.take_actions();
    assert_eq!(actions.len(), 1);
    let RouterAction::RunPrefill { cmd: first, .. } = &actions[0] else {
        panic!()
    };
    assert!(first.local.is_some());
    assert_eq!(first.job.req_id, ReqId(2));
    assert_eq!(router.prefill_queue_len(), 3);
    assert_eq!(router.resources()[&h].active_prefill_pages, 1);
    assert_eq!(router.resources()[&h].active_decodes, 1);
    let done = HybridPrefillDone {
        replica_id: h,
        req_id: first.job.req_id,
        lease: first.lease,
    };
    router.on_hybrid_prefill_done(HybridPrefillDone {
        lease: LeaseId(done.lease.0 + 1),
        ..done
    });
    assert_eq!(router.resources()[&h].active_prefills, 1);
    router.on_hybrid_prefill_done(done);
    router.on_hybrid_prefill_done(done);
    assert_eq!(router.resources()[&h].active_prefills, 0);
    router.step();
    let second = router.take_actions();
    let RouterAction::RunPrefill { cmd: next, .. } = &second[0] else {
        panic!()
    };
    router.on_hybrid_prefill_done(HybridPrefillDone {
        replica_id: h,
        req_id: next.job.req_id,
        lease: next.lease,
    });
    assert_eq!(router.resources()[&h].active_decodes, 2);
    router.step();
    assert!(router.take_actions().is_empty());
    assert_eq!(router.prefill_queue_len(), 2);
    router
        .update_replica_resource(AdminReplicaResourceReq {
            limits: Some(AdmissionLimits {
                decode: Some(0),
                ..limits
            }),
            ..manual(h)
        })
        .unwrap();
    assert_eq!(router.active_count(), 2);
    let finish = FinishLeaseMsg {
        output_keys: Vec::new(),
        req_id: first.job.req_id,
        lease: first.lease,
        outputs: 7,
        error: None,
        physical_depth: 0,
        confirmed_tokens: 0,
    };
    router.on_finish_lease(finish.clone());
    router.on_finish_lease(finish);
    router.cancel_job(next.job.req_id);
    router.on_finish_lease(FinishLeaseMsg {
        output_keys: Vec::new(),
        req_id: next.job.req_id,
        lease: next.lease,
        outputs: 8,
        error: None,
        physical_depth: 0,
        confirmed_tokens: 0,
    });
    let status = router.admin_cluster_status();
    let group = &status.group_load[0];
    assert_eq!(
        (group.completed_generations, group.generated_tokens),
        (1, 7)
    );
    assert_eq!((group.active_decodes, group.decode_capacity), (0, 0));
    assert_eq!(group.prefill_queued, 2);
    assert_eq!(router.resources()[&h].active_prefill_pages, 0);
    assert_eq!(
        router.cluster().replica(h).unwrap().capabilities.max_seqs,
        4
    );
}

#[test]
fn capacity_controls_bound_and_queued_decode_without_preemption() {
    let mut router = Router::new(default_policy(), RouterConfig::default());
    let p = register(&mut router, "pre", ReplicaRole::Prefill);
    let d = register(&mut router, "dec", ReplicaRole::Decode);
    let limits = AdmissionLimits {
        decode: Some(1),
        ..Default::default()
    };
    router.set_resource_policy(Policy(vec![
        ResourceAction::SetLimits {
            replica_id: p,
            expected_generation: 0,
            limits: AdmissionLimits {
                prefill: Some(99),
                ..Default::default()
            },
        },
        ResourceAction::SetLimits {
            replica_id: d,
            expected_generation: 0,
            limits,
        },
        ResourceAction::SetLimits {
            replica_id: d,
            expected_generation: 100,
            limits: AdmissionLimits {
                decode: Some(4),
                ..Default::default()
            },
        },
    ]));
    for id in 1..=2 {
        assert!(
            router
                .submit_job(make_job(id, "fast", vec![1; 3], vec![]))
                .accepted
        );
    }
    let actions = dispatch_with_worker_lead(&mut router);
    assert_eq!(router.resources()[&p].limits.prefill, Some(4));
    let prepared: Vec<_> = actions
        .iter()
        .filter_map(|a| match a {
            RouterAction::PrepareDecode { cmd, .. } => Some(cmd),
            _ => None,
        })
        .collect();
    assert_eq!(prepared.len(), 1);
    assert_eq!(router.resources()[&d].active_decodes, 1);
    let bound = prepared[0];
    let cmd = actions
        .iter()
        .find_map(|a| match a {
            RouterAction::RunPrefill { cmd, .. } if cmd.job.req_id != bound.job.req_id => Some(cmd),
            _ => None,
        })
        .unwrap();
    router.on_prefill_done(PrefillDoneMsg {
        handoff: HandoffDesc {
            req_id: cmd.job.req_id,
            prefill_node: router.cluster().replica(p).unwrap().node_id,
            prefill_replica: p,
            prefill_lease: cmd.lease,
            first_token: 9,
            first_token_logprob: None,
            sealed_pages: 0,
            tail_pages: vec![(KindId(0), cmd.page_tables[0].1[0])],
            state_slots: cmd.private_slots.clone(),
            prompt_usage: PromptUsage::default(),
        },
        sealed: Vec::new(),
        error: None,
    });
    assert!(
        router
            .submit_job(make_job(3, "fast", vec![2; 3], vec![]))
            .accepted
    );
    router.step();
    assert_eq!(router.decode_queue_len(), 1);
    let next = router.take_actions();
    assert!(
        !next
            .iter()
            .any(|a| matches!(a, RouterAction::StartDecode { .. }))
    );
    let ahead = next
        .iter()
        .find_map(|a| match a {
            RouterAction::RunPrefill { cmd, .. } if cmd.job.req_id == ReqId(3) => Some(cmd),
            _ => None,
        })
        .unwrap();
    router.on_finish_lease(FinishLeaseMsg {
        output_keys: Vec::new(),
        req_id: bound.job.req_id,
        lease: bound.lease,
        error: None,
        outputs: 2,
        physical_depth: 0,
        confirmed_tokens: 0,
    });
    assert_eq!(router.resources()[&d].active_decodes, 0);
    // A fresh speculative bind arrived in the same input slice as the release.
    router.on_prefill_lead_trigger(PrefillLeadTriggerMsg {
        req_id: ahead.job.req_id,
        replica_id: p,
        prefill_lease: ahead.lease,
        computed_tokens: 0,
        remaining_tokens: 3,
        ready_full_pages: 0,
        remaining_steps_est: 1,
    });
    assert!(
        !router
            .take_actions()
            .iter()
            .any(|a| matches!(a, RouterAction::PrepareDecode { .. }))
    );
    router.step();
    assert_eq!(router.decode_queue_len(), 0);
    assert!(
        router
            .take_actions()
            .iter()
            .any(|a| matches!(a, RouterAction::StartDecode { .. }))
    );
    assert_eq!(router.resources()[&d].active_decodes, 1);
    assert_eq!(
        router.admin_cluster_status().group_load[0].generated_tokens,
        2
    );
}

#[test]
fn home_tier_accepts_queued_demand_and_manual_settings_are_generation_fenced() {
    let mut router = Router::new(
        default_policy(),
        RouterConfig {
            reject_when_no_healthy_replicas: true,
            ..Default::default()
        },
    );
    let _p = register(&mut router, "pre", ReplicaRole::Prefill);
    let d = register(&mut router, "dec", ReplicaRole::Decode);
    let lend = AdminReplicaRoleReq {
        replica_id: d,
        expected_generation: 0,
        role: ReplicaRole::Decode,
        tier: Some(TierId::new("slow")),
        restart: false,
    };
    router.set_resource_policy(Policy(vec![ResourceAction::ChangeRole(lend)]));
    router
        .update_replica_resource(AdminReplicaResourceReq {
            locked: Some(true),
            ..manual(d)
        })
        .unwrap();
    router.step();
    assert!(router.cluster().replica(d).unwrap().pending_role.is_none());
    router
        .update_replica_resource(AdminReplicaResourceReq {
            locked: Some(false),
            ..manual(d)
        })
        .unwrap();
    router.step();
    router.step();
    let cmd = router
        .take_actions()
        .into_iter()
        .find_map(|a| match a {
            RouterAction::SetReplicaRole(cmd) => Some(cmd),
            _ => None,
        })
        .unwrap();
    router.on_replica_role_applied(&cmd);
    assert_eq!(router.resources()[&d].home_tier, Some(TierId::new("fast")));
    assert!(
        router
            .cluster_info()
            .routes
            .iter()
            .any(|r| r.1 == TierId::new("fast"))
    );
    assert!(
        router
            .submit_job(make_job(11, "fast", vec![1; 3], vec![]))
            .accepted
    );
    assert!(
        !router
            .submit_job(make_job(12, "unknown", vec![1; 3], vec![]))
            .accepted
    );
    router.step();
    assert!(router.take_actions().is_empty());
    assert_eq!(router.prefill_queue_len(), 1);
    assert!(
        router
            .update_replica_resource(AdminReplicaResourceReq {
                locked: Some(true),
                ..manual(d)
            })
            .is_err()
    );
    assert!(
        router
            .update_replica_resource(AdminReplicaResourceReq {
                expected_generation: 1,
                limits: Some(AdmissionLimits {
                    decode: Some(5),
                    ..Default::default()
                }),
                ..manual(d)
            })
            .is_err()
    );
    assert!(
        router
            .handle_admin_replica_role(AdminReplicaRoleReq {
                replica_id: d,
                expected_generation: 1,
                role: ReplicaRole::Decode,
                tier: Some(TierId::new("fast")),
                restart: false
            })
            .ok
    );
    router.step();
    let cmd = router
        .take_actions()
        .into_iter()
        .find_map(|a| match a {
            RouterAction::SetReplicaRole(cmd) => Some(cmd),
            _ => None,
        })
        .unwrap();
    router.on_replica_role_applied(&cmd);
    assert!(router.resources()[&d].locked);
    router.step();
    assert!(
        router
            .take_actions()
            .iter()
            .any(|a| matches!(a, RouterAction::RunPrefill { .. }))
    );
}

#[test]
fn tier_fifo_drops_cancelled_entries_and_requeues_at_tail() {
    let mut q = PrefillQueue::new(64, 1 << 20);
    for (id, tier) in [(1, "fast"), (2, "slow"), (3, "fast")] {
        q.push(
            make_job(id, tier, vec![1], vec![]),
            PrefixQueryResult::default(),
        )
        .unwrap();
    }
    let e = q.remove(ReqId(1)).unwrap();
    q.push(e.job, e.prefix_hit).unwrap();
    q.remove(ReqId(2));
    assert_eq!(q.tiers().count(), 1);
    assert_eq!(
        q.iter_tier(&TierId::new("fast"))
            .map(|e| e.job.req_id.0)
            .collect::<Vec<_>>(),
        [3, 1]
    );
}

#[test]
fn manual_caps_survive_policy_updates_and_clearing_replans_before_admitting() {
    let mut router = Router::new(default_policy(), RouterConfig::default());
    let p = register(&mut router, "prefill-1", ReplicaRole::Prefill);
    let d = register(&mut router, "decode", ReplicaRole::Decode);
    let alt = register(&mut router, "prefill-2", ReplicaRole::Prefill);
    let caps = |pages| AdmissionLimits {
        prefill_pages: Some(pages),
        ..Default::default()
    };
    router.set_resource_policy(Policy(vec![ResourceAction::SetLimits {
        replica_id: p,
        expected_generation: 0,
        limits: caps(1),
    }]));
    router
        .update_replica_resource(AdminReplicaResourceReq {
            limits: Some(caps(0)),
            ..manual(p)
        })
        .unwrap();
    assert!(
        router
            .submit_job(make_job(71, "fast", vec![1, 2, 3], vec![]))
            .accepted
    );
    router.step();
    assert_eq!(router.resources()[&p].active_prefills, 0);
    assert_eq!(router.resources()[&alt].active_prefills, 1);
    assert!(router.resources()[&p].manual);
    router
        .update_replica_resource(AdminReplicaResourceReq {
            clear_limits: true,
            ..manual(p)
        })
        .unwrap();
    router.step();
    assert!(!router.resources()[&p].manual);
    assert_eq!(router.resources()[&p].limits, caps(1));
    let mut heartbeat = NodeHeartbeatMsg {
        generation: 0,
        node_id: router.cluster().replica(d).unwrap().node_id,
        group_usage: vec![(
            p,
            vec![keel_scheduling::GroupUsage {
                id: 7,
                submitted: 12,
                submitted_ns: 180000,
                completed: 8,
                aborted: 0,
            }],
        )],
        preprocess: None,
        replicas: vec![],
        incarnation: Default::default(),
        transfer_lanes: Default::default(),
    };
    router.apply_heartbeat(&heartbeat);
    assert!(router.resources()[&p].usage.is_empty());
    heartbeat.node_id = router.cluster().replica(p).unwrap().node_id;
    router.apply_heartbeat(&heartbeat);
    heartbeat.group_usage[0].1[0].submitted = 8;
    router.apply_heartbeat(&heartbeat);
    assert_eq!(router.resources()[&p].usage[0].submitted, 12);
}

#[test]
fn exhausted_group_expires_without_taking_a_lease() {
    let mut router = Router::new(
        default_policy(),
        RouterConfig {
            queue_timeout: Duration::from_millis(5),
            ..Default::default()
        },
    );
    let id = register(&mut router, "worker", ReplicaRole::Hybrid);
    router
        .update_replica_resource(AdminReplicaResourceReq {
            limits: Some(AdmissionLimits {
                decode: Some(0),
                ..Default::default()
            }),
            ..manual(id)
        })
        .unwrap();
    let pool = router.cluster().replica(id).unwrap().workspace_pool;
    let before = router.cache().pool_available_min(pool);
    assert!(
        router
            .submit_job(make_job(72, "fast", vec![2], vec![]))
            .accepted
    );
    router.step();
    assert_eq!(router.active_count(), 0);
    std::thread::sleep(Duration::from_millis(8));
    router.step();
    assert_eq!(router.prefill_queue_len(), 0);
    assert_eq!(router.cache().pool_available_min(pool), before);
    assert!(
        router
            .take_actions()
            .iter()
            .any(|a| matches!(a,RouterAction::JobFailed{msg,..} if msg.req_id==ReqId(72)))
    );
}

#[test]
fn history_publishes_in_dispatch_order_and_skips_cancelled_sends() {
    let mut router = Router::new(default_policy(), RouterConfig::default())
        .with_usage_policy(TestUsage::default());
    register(&mut router, "hybrid", ReplicaRole::Hybrid);
    for id in 1..=3 {
        let mut job = make_job(id, "fast", vec![1; 5], vec![71]);
        job.billing = keel_router::BillingIdentity::Explicit(BillSalt(17));
        job.usage_seed = Some(PageKey(123));
        job.usage_keys = vec![PageKey(456)];
        assert!(router.submit_job(job).accepted);
    }
    router.step();
    let status = router.admin_cluster_status();
    let group = &status.cache_usage[0];
    assert_eq!(
        (
            group.admitted,
            group.inflight,
            group.observations,
            group.commits
        ),
        (3, 3, 0, 0)
    );
    router.cancel_job(ReqId(1));
    let actions = router.take_actions();
    let dispatched = actions
        .iter()
        .filter_map(|a| match a {
            RouterAction::RunPrefill { cmd, .. } => Some(cmd),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(dispatched.len(), 2);
    for (i, cmd) in dispatched.iter().enumerate() {
        assert_ne!(cmd.job.req_id, ReqId(1));
        assert!(cmd.job.usage_keys.is_empty() && cmd.job.usage_seed.is_none());
        assert_eq!(cmd.local.unwrap().history_tokens, Some(4 * i as u32));
        let done = FinishLeaseMsg {
            req_id: cmd.job.req_id,
            lease: cmd.lease,
            error: None,
            outputs: 4,
            output_keys: if i == 0 { vec![] } else { vec![PageKey(52)] },
            physical_depth: 0,
            confirmed_tokens: 0,
        };
        router.on_finish_lease(FinishLeaseMsg {
            lease: LeaseId(cmd.lease.0 + 100),
            ..done.clone()
        });
        router.on_finish_lease(done.clone());
        router.on_finish_lease(done);
    }
    let status = router.admin_cluster_status();
    let group = &status.cache_usage[0];
    assert_eq!(
        (
            group.completed,
            group.failed,
            group.cancelled,
            group.inflight
        ),
        (2, 0, 1, 0)
    );
    assert_eq!(
        (group.commits, group.observations, group.prompt_tokens),
        (2, 2, 10)
    );
    assert_eq!(
        (
            group.history_tokens,
            group.cached_tokens,
            group.dropped_extensions
        ),
        (4, 4, 1)
    );
    assert_eq!(router.active_count(), 0);
}

#[test]
fn pending_send_time_survives_pre_dispatch_retry_and_handoff() {
    use keel_router::policy::{CompositePolicy, PrefillDispatch, PrefillPolicy, PrefillSchedView};
    use std::time::Instant;

    struct Budget;
    impl PrefillPolicy for Budget {
        fn queue_budget(&self, _: &PreprocessedJob) -> Option<Duration> {
            Some(Duration::from_secs(60))
        }

        fn schedule_prefill(&mut self, view: &PrefillSchedView<'_>) -> Vec<PrefillDispatch> {
            default_policy().prefill.schedule_prefill(view)
        }
    }

    let base = default_policy();
    let policy = CompositePolicy {
        prefill: Budget,
        preprocess: base.preprocess,
        decode: base.decode,
        cache: base.cache,
        handoff_lead: base.handoff_lead,
    };
    let mut router = Router::new(
        policy,
        RouterConfig {
            queue_timeout: Duration::ZERO,
            reclaim_interval: Duration::ZERO,
            heartbeat_timeout: None,
            ..Default::default()
        },
    );
    let first = register(&mut router, "p1", ReplicaRole::Prefill);
    let dead = router.cluster().replica(first).unwrap().node_id;
    assert!(
        router
            .submit_job(make_job(9, "fast", vec![7; 8], vec![101, 102]))
            .accepted
    );
    let deadline = router.next_deadline().unwrap();
    router.step();
    assert_eq!(router.next_deadline(), Some(deadline));
    let second = register(&mut router, "p2", ReplicaRole::Prefill);
    std::thread::sleep(Duration::from_millis(5));
    let before_failure = deadline.saturating_duration_since(Instant::now());
    router.on_node_down(dead);
    let remaining = router
        .next_deadline()
        .unwrap()
        .saturating_duration_since(Instant::now());
    assert!(remaining <= before_failure);
    router.step();
    std::thread::sleep(Duration::from_millis(5));
    let before_dispatch = router
        .next_deadline()
        .unwrap()
        .saturating_duration_since(Instant::now());
    let actions = router.take_actions();
    let mut dispatched = actions.iter().filter_map(|action| match action {
        RouterAction::RunPrefill { cmd, .. } => Some(cmd),
        _ => None,
    });
    let cmd = dispatched.next().unwrap();
    assert_eq!(cmd.replica_id, second);
    assert!(dispatched.next().is_none());
    assert_eq!(router.next_deadline(), None);
    router.on_prefill_done(PrefillDoneMsg {
        handoff: HandoffDesc {
            req_id: cmd.job.req_id,
            prefill_node: router.cluster().replica(second).unwrap().node_id,
            prefill_replica: second,
            prefill_lease: cmd.lease,
            first_token: 7,
            first_token_logprob: None,
            sealed_pages: 0,
            tail_pages: vec![],
            state_slots: vec![],
            prompt_usage: PromptUsage::default(),
        },
        sealed: vec![],
        error: None,
    });
    let handoff_budget = router
        .next_deadline()
        .unwrap()
        .saturating_duration_since(Instant::now());
    assert!(handoff_budget <= before_dispatch);
    assert!(handoff_budget > Duration::from_secs(50));
    router.cancel_job(ReqId(9));
    assert_eq!(router.next_deadline(), None);
}

#[test]
fn embedded_dispatch_checks_deadline_even_without_another_step() {
    let mut router = Router::new(
        default_policy(),
        RouterConfig {
            queue_timeout: Duration::from_millis(30),
            ..Default::default()
        },
    );
    let p = register(&mut router, "p", ReplicaRole::Prefill);
    register(&mut router, "d", ReplicaRole::Decode);
    router.set_resource_policy(Policy(vec![]));
    assert!(
        router
            .submit_job(make_job(10, "fast", vec![1; 4], vec![101]))
            .accepted
    );
    router.step();
    assert_eq!(router.resources()[&p].active_prefills, 1);
    std::thread::sleep(Duration::from_millis(35));
    let load = &router.admin_cluster_status().group_load[0];
    assert_eq!(load.prefill_queued, 0);
    assert!(load.oldest_queue_wait_ms >= 30);
    let actions = router.take_actions();
    assert!(
        matches!(actions.as_slice(), [RouterAction::JobFailed { msg, .. }]
        if msg.error.code == "prefill_queue_timeout")
    );
    assert_eq!(router.resources()[&p].active_prefills, 0);
    assert_eq!(
        router.admin_cluster_status().group_load[0].prefill_timeouts,
        1
    );
    router.step();
    assert!(router.take_actions().is_empty());
}

#[test]
fn queued_batch_checks_membership_duplicates_and_live_headroom() {
    use keel_router::{
        CompositePolicy, DecodeDecision, DecodeJobView, DecodePlacement, DecodePolicy,
        DecodeSchedView, DecodeTierView,
    };
    struct Proposals;
    impl DecodePolicy for Proposals {
        fn max_decode_batch(&self) -> usize {
            4
        }
        fn schedule_decode(
            &mut self,
            _: &DecodeJobView<'_>,
            _: &DecodeTierView<'_>,
        ) -> DecodeDecision {
            unreachable!()
        }
        fn plan_decode(&mut self, view: &DecodeSchedView<'_>) -> Vec<DecodePlacement> {
            let [a, b, c, d] = view.queued else {
                panic!("expected one batch")
            };
            let target = a.replicas[0].id;
            assert_eq!(view.slots(a.replicas[0]), 1);
            let dispatch = |req_id, replica_id| DecodePlacement {
                req_id,
                decision: DecodeDecision::Dispatch {
                    replica_id,
                    decode_pages: 1,
                },
            };
            vec![
                dispatch(ReqId(99), target),
                dispatch(a.job.req_id, ReplicaId(99)),
                DecodePlacement {
                    req_id: b.job.req_id,
                    decision: DecodeDecision::Wait {
                        offload_p_to_host: false,
                    },
                },
                dispatch(b.job.req_id, target),
                dispatch(d.job.req_id, target),
                dispatch(c.job.req_id, target),
            ]
        }
    }
    let base = post_prefill_policy();
    let mut router = Router::new(
        CompositePolicy {
            prefill: base.prefill,
            preprocess: base.preprocess,
            handoff_lead: base.handoff_lead,
            cache: base.cache,
            decode: Proposals,
        },
        RouterConfig::default(),
    );
    let p = register(&mut router, "pre", ReplicaRole::Prefill);
    let d = register(&mut router, "dec", ReplicaRole::Decode);
    router
        .update_replica_resource(AdminReplicaResourceReq {
            limits: Some(AdmissionLimits {
                decode: Some(1),
                ..Default::default()
            }),
            ..manual(d)
        })
        .unwrap();
    for id in 1..=4 {
        assert!(
            router
                .submit_job(make_job(id, "fast", vec![1; 3], vec![]))
                .accepted
        );
    }
    router.step();
    let mut last = None;
    for a in router.take_actions() {
        let RouterAction::RunPrefill { cmd, .. } = a else {
            continue;
        };
        last = Some(cmd.job.req_id);
        router.on_prefill_done(PrefillDoneMsg {
            handoff: HandoffDesc {
                req_id: cmd.job.req_id,
                prefill_node: router.cluster().replica(p).unwrap().node_id,
                prefill_replica: p,
                prefill_lease: cmd.lease,
                first_token: 9,
                first_token_logprob: None,
                sealed_pages: 0,
                tail_pages: vec![(KindId(0), cmd.page_tables[0].1[0])],
                state_slots: cmd.private_slots.clone(),
                prompt_usage: PromptUsage::default(),
            },
            sealed: Vec::new(),
            error: None,
        });
    }
    assert_eq!(router.decode_queue_len(), 4);
    router.step();
    assert_eq!(router.decode_queue_len(), 3);
    assert_eq!(router.resources()[&d].active_decodes, 1);
    assert!(
        matches!(&router.take_actions()[..],[RouterAction::StartDecode {cmd,..}] if Some(cmd.job.req_id) == last)
    );
}

#[path = "recovery.rs"]
mod recovery;
