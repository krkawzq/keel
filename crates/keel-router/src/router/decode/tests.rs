use super::*;
use crate::policy::defaults::default_policy;
use crate::router::handoff_tests::fixtures::make_job;

fn handoff(id: u64, tier: &str) -> DecodeQueueEntry {
    let mut job = make_job(id, "model", vec![1], vec![]);
    job.tier = TierId::new(tier);
    DecodeQueueEntry {
        handoff: crate::HandoffDesc {
            req_id: job.req_id,
            prefill_node: NodeId(0),
            prefill_replica: ReplicaId(0),
            prefill_lease: LeaseId(id),
            first_token: 1,
            first_token_logprob: None,
            sealed_pages: 0,
            tail_pages: vec![],
            state_slots: vec![],
            prompt_usage: PromptUsage::default(),
        },
        job,
        location: HandoffLocation::OffloadedToHost,
        offload_ticket: None,
        staging_grant: None,
        pin: None,
        enqueued_at: Instant::now(),
    }
}

#[test]
fn requeued_handoff_cannot_inherit_a_cancelled_position() {
    let mut router = Router::new(default_policy(), RouterConfig::default());
    for id in 1..=3 {
        router.decode_queue.push(handoff(id, "fast"));
    }
    assert!(router.drive_decode(1, &mut || false));
    let retry = router.decode_queue.remove(ReqId(2)).unwrap();
    router.decode_queue.push(retry);
    let mut visited = Vec::new();
    for _ in 0..2 {
        visited.extend(
            router
                .plan_decode_window(&mut 1, &mut || false)
                .into_iter()
                .map(|p| p.req_id),
        );
    }
    assert_eq!(visited, [ReqId(3)]);
    assert!(router.decode_sweep.is_empty());
}

#[test]
fn blocked_tier_sweep_survives_compaction_and_continuous_arrivals() {
    let mut q = DecodeQueue::new();
    let mut lanes = VecDeque::new();
    for id in 1..=256 {
        q.push(handoff(id, "fast"));
    }
    q.push(handoff(257, "slow"));
    q.start_sweep(&mut lanes);
    assert_eq!(lanes.len(), 2);
    let next =
        |q: &DecodeQueue, lanes: &mut VecDeque<_>| q.next_in_sweep(lanes).map(|e| e.job.req_id.0);
    assert_eq!(next(&q, &mut lanes), Some(1));
    assert_eq!(next(&q, &mut lanes), Some(257));
    for id in 2..=80 {
        assert_eq!(next(&q, &mut lanes), Some(id));
    }

    // Keep the head alive so cancellations compact both sides of the cursor.
    for id in 2..=210 {
        q.remove(ReqId(id)).unwrap();
    }
    assert_eq!(q.tier_len(&TierId::new("fast")), 47);
    let mut served = Vec::new();
    for id in 300..=555 {
        if lanes.is_empty() {
            break;
        }
        q.push(handoff(id, "fast"));
        served.extend(next(&q, &mut lanes));
    }
    assert_eq!(served, (211..=256).collect::<Vec<_>>());
    assert!(lanes.is_empty());
    q.start_sweep(&mut lanes);
    q.remove(ReqId(1)).unwrap();
    assert_eq!(next(&q, &mut lanes), Some(211));
    q.remove(ReqId(257)).unwrap();
    q.push(handoff(258, "slow"));
    assert_eq!(next(&q, &mut lanes), None);
    assert_eq!(next(&q, &mut lanes), Some(212));
}

#[test]
fn timeout_burst_yields_to_control_work_and_cannot_dispatch_overdue_jobs() {
    use crate::router::handoff_tests::register;

    let mut router = Router::new(default_policy(), RouterConfig::default());
    register(&mut router, "p", ReplicaRole::Prefill);
    register(&mut router, "d", ReplicaRole::Decode);
    let now = Instant::now();
    for id in 1..=10 {
        assert!(
            router
                .submit_job(make_job(id, "model", vec![1; 17], vec![id.into()]))
                .accepted
        );
        router
            .prefill_queue
            .waits
            .enter(ReqId(id), now, Duration::ZERO, Some(Duration::ZERO));
        router.decode_queue.push(handoff(id + 10, "fast"));
        router
            .decode_queue
            .waits
            .enter(ReqId(id + 10), now, Duration::ZERO, Some(Duration::ZERO));
    }
    assert!(router.step_budgeted(2, 3, &mut || false));
    assert_eq!(
        (router.decode_queue_len(), router.prefill_queue_len()),
        (8, 7)
    );
    assert!(router.step_budgeted(2, 3, &mut || true));
    assert_eq!(
        (router.decode_queue_len(), router.prefill_queue_len()),
        (7, 6)
    );
    assert!(router.queue_deadline().is_some_and(|at| at <= now));
    assert_eq!(router.cache.live_lease_count(), 0);

    router.step();
    assert_eq!(
        (router.decode_queue_len(), router.prefill_queue_len()),
        (0, 0)
    );
    assert!(router.queue_deadline().is_none());
    let mut failed = Vec::new();
    for action in router.take_actions() {
        let RouterAction::JobFailed { msg, .. } = action else {
            panic!("unexpected dispatch")
        };
        failed.push(msg.req_id.0);
    }
    failed.sort_unstable();
    assert_eq!(failed, (1..=20).collect::<Vec<_>>());

    assert!(
        router
            .submit_job(make_job(21, "model", vec![1; 17], vec![21]))
            .accepted
    );
    router.step();
    assert!(router.take_actions().iter().any(
        |action| matches!(action,RouterAction::RunPrefill {cmd,..} if cmd.job.req_id == ReqId(21))
    ));
}

#[test]
fn reopened_decoder_dispatches_last_survivor_between_two_cancelled_handoffs() {
    use crate::router::handoff_tests::register;
    let mut router = Router::new(default_policy(), RouterConfig::default());
    let p = register(&mut router, "p", ReplicaRole::Prefill);
    let d = register(&mut router, "d", ReplicaRole::Decode);
    for id in 1..=3 {
        assert!(
            router
                .submit_job(make_job(id, "model", vec![id as u32; 17], vec![id.into()]))
                .accepted
        );
    }
    router.step();
    for action in router.take_actions() {
        let RouterAction::RunPrefill { node_id, cmd } = action else {
            panic!("expected prefill")
        };
        router.on_prefill_done(PrefillDoneMsg {
            handoff: crate::HandoffDesc {
                req_id: cmd.job.req_id,
                prefill_node: node_id,
                prefill_replica: p,
                prefill_lease: cmd.lease,
                first_token: 1,
                first_token_logprob: None,
                sealed_pages: 1,
                tail_pages: vec![(KindId(0), cmd.page_tables[0].1[1])],
                state_slots: vec![],
                prompt_usage: Default::default(),
            },
            sealed: vec![(cmd.job.page_keys[0], vec![])],
            error: None,
        });
    }
    assert_eq!(router.decode_queue_len(), 3);
    let decoder = router.cluster.replica_mut(d).unwrap();
    decoder.load.active_seqs = decoder.capabilities.max_seqs;
    assert!(router.drive_decode(1, &mut || false));
    assert!(router.take_actions().is_empty());
    router.cancel_job(ReqId(1));
    router.cancel_job(ReqId(3));
    router.cluster.replica_mut(d).unwrap().load.active_seqs = 0;
    router.drive_decode(2, &mut || false);
    assert_eq!(router.decode_queue_len(), 0);
    assert!(router.decode_sweep.is_empty());
    let started: Vec<_> = router
        .take_actions()
        .into_iter()
        .filter_map(|action| match action {
            RouterAction::StartDecode { cmd, .. } => Some(cmd.job.req_id),
            _ => None,
        })
        .collect();
    assert_eq!(started, [ReqId(2)]);
}

#[test]
fn batched_decode_preserves_dispatch_order_across_yields_and_cache_hits() {
    use crate::router::handoff_tests::register;

    fn run_scenario(
        query_threads: usize,
    ) -> (Vec<(ReqId, ReplicaId, u32)>, Vec<(ReqId, ReplicaId)>) {
        use crate::policy::{CompositePolicy, DecodePolicy, DecodeTierView};
        struct Batch;
        impl DecodePolicy for Batch {
            fn max_decode_batch(&self) -> usize {
                8
            }
            fn schedule_decode(
                &mut self,
                job: &DecodeJobView<'_>,
                tier: &DecodeTierView<'_>,
            ) -> DecodeDecision {
                assert_eq!(tier.replicas.len(), tier.replica_local_prefix_pages.len());
                assert!(!tier.replicas.is_empty());
                let index = job.req_id.0 as usize % tier.replicas.len();
                DecodeDecision::Dispatch {
                    replica_id: tier.replicas[index].id,
                    decode_pages: 1,
                }
            }
        }
        let base = default_policy();
        let policy = CompositePolicy {
            preprocess: base.preprocess,
            prefill: base.prefill,
            cache: base.cache,
            decode: Batch,
            handoff_lead: base.handoff_lead,
        };
        let mut router = Router::new(
            policy,
            RouterConfig {
                query_threads,
                ..Default::default()
            },
        );
        for name in ["p1", "p2", "p3"] {
            register(&mut router, name, ReplicaRole::Prefill);
        }
        for name in ["d1", "d2", "d3"] {
            register(&mut router, name, ReplicaRole::Decode);
        }

        // Seed a shared prefix first so subsequent jobs have non-zero cache hits.
        let seed_keys = vec![101, 102, 103, 104];
        assert!(
            router
                .submit_job(make_job(1, "model", vec![7; 65], seed_keys.clone()))
                .accepted
        );
        router.step();
        let seed_actions = router.take_actions();
        let RouterAction::RunPrefill { node_id, cmd } = seed_actions
            .into_iter()
            .find(|a| matches!(a, RouterAction::RunPrefill { .. }))
            .expect("seed prefill")
        else {
            unreachable!()
        };
        assert_eq!(cmd.matched_pages, 0);
        router.on_prefill_done(PrefillDoneMsg {
            handoff: crate::HandoffDesc {
                req_id: cmd.job.req_id,
                prefill_node: node_id,
                prefill_replica: cmd.replica_id,
                prefill_lease: cmd.lease,
                first_token: 1,
                first_token_logprob: None,
                sealed_pages: seed_keys.len() as u32,
                tail_pages: vec![(KindId(0), *cmd.page_tables[0].1.last().unwrap())],
                state_slots: vec![],
                prompt_usage: Default::default(),
            },
            sealed: seed_keys.iter().map(|&k| (PageKey(k), vec![])).collect(),
            error: None,
        });
        router.step();
        let _ = router.take_actions();

        // Submit 8 jobs (> MIN_PARALLEL_ITEMS = 4) with overlapping and disjoint prefixes.
        for id in 2..=9u64 {
            let mut keys = if id % 2 == 0 {
                vec![101, 102, 103, 104]
            } else {
                vec![101, 102, 200 + id as u128, 300 + id as u128]
            };
            keys.push(400 + id as u128);
            assert!(
                router
                    .submit_job(make_job(id, "model", vec![id as u32; 81], keys))
                    .accepted
            );
        }

        // drive_prefill warms the prefix cache across all 8 jobs in parallel.
        router.step();
        let mut prefills = Vec::new();
        for action in router.take_actions() {
            if let RouterAction::RunPrefill { node_id, cmd } = action {
                let expected_matched = if cmd.job.req_id.0 % 2 == 0 { 4 } else { 2 };
                assert_eq!(cmd.matched_pages, expected_matched);
                prefills.push((cmd.job.req_id, cmd.replica_id, cmd.matched_pages));
                let sealed_pages = cmd.job.page_keys.len() as u32;
                let sealed = cmd
                    .job
                    .page_keys
                    .iter()
                    .skip(cmd.matched_pages as usize)
                    .map(|&k| (k, vec![]))
                    .collect();
                router.on_prefill_done(PrefillDoneMsg {
                    handoff: crate::HandoffDesc {
                        req_id: cmd.job.req_id,
                        prefill_node: node_id,
                        prefill_replica: cmd.replica_id,
                        prefill_lease: cmd.lease,
                        first_token: 1,
                        first_token_logprob: None,
                        sealed_pages,
                        tail_pages: vec![(KindId(0), *cmd.page_tables[0].1.last().unwrap())],
                        state_slots: vec![],
                        prompt_usage: Default::default(),
                    },
                    sealed,
                    error: None,
                });
            }
        }
        assert_eq!(prefills.len(), 8);

        // A yield charges exactly one candidate and leaves the sweep resumable.
        assert_eq!(router.decode_queue.len(), 8);
        router.decode_queue.start_sweep(&mut router.decode_sweep);
        let mut limit = 8;
        let first = router.plan_decode_window(&mut limit, &mut || true);
        assert_eq!((limit, first.len()), (0, 1));
        let rest = router.plan_decode_window(&mut 8, &mut || false);
        assert_eq!(rest.len(), 7);
        let id = rest[0].req_id;
        let entry = router.decode_queue.get(id).unwrap();
        let sealed = entry.handoff.sealed_pages as usize;
        let reps: Vec<_> = router
            .cluster
            .decode_replicas_in_tier(&entry.job.tier)
            .collect();
        let epoch = router.cache.mutation_epoch(&reps[0].domain).unwrap();
        let hits = router
            .decode_queue
            .cached_prefix(id, epoch, sealed, &reps)
            .unwrap();
        assert_eq!(
            hits,
            router
                .cache
                .workspace_chain_prefixes(&entry.job.page_keys[..sealed], &reps)
        );
        assert!(
            router
                .decode_queue
                .cached_prefix(id, epoch, sealed - 1, &reps)
                .is_none()
        );
        let mut reversed = reps.clone();
        reversed.reverse();
        assert!(
            router
                .decode_queue
                .cached_prefix(id, epoch, sealed, &reversed)
                .is_none()
        );
        let mut moved = (*reps[0]).clone();
        moved.workspace_pool = reps[1].workspace_pool;
        let mut rebound = reps.clone();
        rebound[0] = &moved;
        assert!(
            router
                .decode_queue
                .cached_prefix(id, epoch, sealed, &rebound)
                .is_none()
        );
        let entry = router.decode_queue.get_mut(id).unwrap();
        entry.enqueued_at = Instant::now();
        assert!(
            router
                .decode_queue
                .cached_prefix(id, epoch, sealed, &reps)
                .is_none()
        );
        router.step();
        let mut decodes = Vec::new();
        for action in router.take_actions() {
            if let RouterAction::StartDecode { cmd, .. } = action {
                decodes.push((cmd.job.req_id, cmd.replica_id));
            }
        }
        assert_eq!(decodes.len(), 8);
        assert!(router.decode_queue.is_empty());
        (prefills, decodes)
    }

    let serial = run_scenario(0);
    let parallel = run_scenario(4);
    assert_eq!(serial, parallel);
}
