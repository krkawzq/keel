use super::*;
use crate::{BatchPolicy, ComponentHost, SchedView, StepPlan};

fn retire(r: &mut Replica) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while !r.in_flight.is_empty() {
        assert!(Instant::now() < deadline);
        r.poll_engine(16);
        std::thread::yield_now();
    }
}

// Stand in for the external lease owner with real workspace allocations.
fn admit_incremental(r: &mut Replica, id: u64, tokens: u32) -> LeaseId {
    let grant = r
        .cache
        .admit(&crate::AdmitReq {
            checkpoint: None,
            workspace: r.kv_pool.workspace().pool,
            keys: &[],
            use_pages: crate::Use::Exactly(0),
            need: &[],
            new_pages: crate::PageGrant::Total(tokens.min(8).div_ceil(4)),
            private: &[],
            snapshots: None,
            accounted: 0,
        })
        .unwrap();
    r.submit_admitted(
        kv_request(id, tokens, 17),
        true,
        crate::ExternalAdmit {
            lease: grant.lease,
            matched_pages: 0,
            page_tables: r.every_kinds.iter().copied().zip(grant.tables).collect(),
            boundary_slots: vec![],
            private_slots: vec![],
            loads: vec![],
            handoff_loads: vec![],
            restore_pos: None,
            restore_plan: None,
            load_ticket: None,
            shared_tickets: vec![],
            first_token: None,
            first_token_logprob: None,
            snapshots: None,
        },
    )
    .unwrap();
    grant.lease
}

#[test]
fn starved_prefill_exits_while_short_peers_keep_running() {
    let mut r = prompt_replica();
    r.set_prefill_coalesce_window(Duration::ZERO);
    r.set_prefill_depth_two(false);
    r.config.grow_watermark = 0;
    r.config.grant_pages = 2;
    let timeout = Duration::from_secs(30);
    r.set_prefill_grow_timeout(timeout);
    let slots = r.free_slots.len();
    let mut leases = HashMap::new();
    for id in 1..=7 {
        leases.insert(id, admit_incremental(&mut r, id, 24));
        r.drive_steps();
        retire(&mut r);
        assert_eq!(r.active[&id].committed, 8);
        assert!(r.active[&id].acquired_on_engine);
    }
    let first_commit = r.active[&1].last_prefill_done.unwrap();
    for peer in 100..103 {
        let mut requests = HashSet::new();
        for notice in r.take_notices() {
            if let Notice::NeedGrow { req_id, lease, .. } = notice {
                assert_eq!(lease, leases[&req_id]);
                assert!(requests.insert(req_id));
                r.apply_grow(req_id, vec![], true);
            }
        }
        assert_eq!(requests.len(), 7);
        let lease = admit_incremental(&mut r, peer, 4);
        r.clear_grow_backoffs();
        r.poll();
        retire(&mut r);
        assert!(
            r.notices
                .iter()
                .any(|n| matches!(n, Notice::Handoff { id, .. } if *id == peer))
        );
        r.cache.release(lease).unwrap();
        assert_eq!(r.active[&1].last_prefill_done, Some(first_commit));
        assert_eq!(r.active[&1].grow_exhausted_count, (peer - 99) as u32);
    }

    // The deadline passes while the next growth RPCs still own their replies.
    let last = Instant::now() - timeout;
    for seq in r.active.values_mut() {
        assert!(seq.grow_in_flight);
        seq.last_prefill_done = Some(last);
    }
    r.poll_loads();
    assert!(r.active.values().all(|s| !s.failed));
    let grant = |r: &mut Replica| {
        let pages = r.cache.grow(leases[&7], 2).unwrap();
        let tables = r.every_kinds.iter().copied().zip(pages).collect();
        r.apply_grow(7, tables, false);
    };
    grant(&mut r);
    assert_eq!(r.active[&7].grow_exhausted_count, 0);
    assert_eq!(r.active[&7].prefill_grow_grants, 1);
    r.poll_loads();
    r.drive_steps();
    assert_eq!(r.active[&7].in_flight, 1);
    // A denied successor cannot fence the chunk still executing on the GPU.
    r.apply_grow(7, vec![], true);
    r.clear_grow_backoffs();
    r.prepare_page_tables();
    r.apply_grow(7, vec![], true);
    assert_eq!(r.active[&7].grow_exhausted_count, 2);
    r.poll_loads();
    assert!(!r.active[&7].failed);
    retire(&mut r);
    assert_eq!(r.active[&7].committed, 16);
    assert!(r.active[&7].last_prefill_done.unwrap() > last);
    assert_eq!(r.active[&7].grow_exhausted_count, 0);
    r.take_notices();

    let short = admit_incremental(&mut r, 103, 4);
    for id in 1..=6 {
        r.apply_grow(id, vec![], true);
    }
    assert_eq!(r.next_memory_deadline(), Some(last + timeout));
    r.poll_loads();
    for id in 1..=6 {
        assert_eq!(r.active[&id].phase, Phase::Fenced);
        assert!(r.active[&id].failed);
    }
    r.drive_steps();
    assert_eq!(r.active[&103].in_flight, 1);
    for id in 1..=6 {
        let seq = &r.active[&id];
        assert_eq!(seq.phase, Phase::Released);
        assert!(!r.free_slots.contains(&seq.slot));
        assert!(r.cache.lease_usage(seq.lease).is_some());
    }
    assert!(!r.notices.iter().any(|n| matches!(n, Notice::Failed { .. })));
    retire(&mut r);
    let mut failed = HashSet::new();
    let mut peer_done = false;
    for notice in r.take_notices() {
        match notice {
            Notice::Failed {
                id,
                error: ReplicaError::Cache(crate::CacheError::Exhausted { .. }),
                ..
            } => {
                assert!(failed.insert(id));
                assert!(!r.active.contains_key(&id));
                r.cache.release(leases[&id]).unwrap();
            }
            Notice::Handoff { id: 103, .. } => peer_done = true,
            Notice::Failed { .. } | Notice::Handoff { .. } | Notice::Finished { .. } => {
                panic!("{notice:?}")
            }
            _ => {}
        }
    }
    assert!(peer_done);
    r.cache.release(short).unwrap();
    assert_eq!(failed, (1..=6).collect::<HashSet<_>>());
    assert!(r.active[&7].grow_in_flight);
    grant(&mut r);
    r.drive_steps();
    retire(&mut r);
    assert!(
        r.take_notices()
            .iter()
            .any(|n| matches!(n, Notice::Handoff { id: 7, .. }))
    );
    r.cache.release(leases[&7]).unwrap();
    r.drive_steps();
    retire(&mut r);
    assert!(
        leases
            .values()
            .all(|&lease| r.cache.lease_usage(lease).is_none())
    );
    assert!(r.active.is_empty() && r.slot_to_req.is_empty());
    assert!(r.pending_slot_releases.is_empty() && r.pending_loads.is_empty());
    assert_eq!(r.free_slots.len(), slots);
    assert_eq!(r.free_slots.iter().collect::<HashSet<_>>().len(), slots);
    let journal = &r.client.as_ref().unwrap().journal;
    assert!(r.free_slots.iter().all(|&slot| !journal.touching(slot)));
    r.shutdown(false);
}

#[test]
fn smaller_prefill_chunk_can_run_after_denied_larger_reservation() {
    let mut r = prompt_replica();
    r.set_prefill_coalesce_window(Duration::ZERO);
    r.set_prefill_depth_two(false);
    let lease = admit_incremental(&mut r, 1, 24);
    r.policy = Box::new(DefaultPolicy {
        prefill_chunk: 16,
        ..Default::default()
    });
    r.active.get_mut(&1).unwrap().prefill_ready_at = Some(Instant::now() - Duration::from_secs(61));
    assert!(r.prepare_page_tables().contains(&1));
    r.apply_grow(1, vec![], true);
    r.clear_grow_backoffs();
    assert!(r.prepare_page_tables().contains(&1));
    assert!(r.set_prefill_directive(
        1,
        PrefillRequestDirective {
            max_chunk_tokens: Some(8),
            ..Default::default()
        }
    ));
    r.apply_grow(1, vec![], true);
    r.poll_loads();
    assert!(!r.active[&1].failed);
    r.drive_steps();
    retire(&mut r);
    assert_eq!(r.active[&1].committed, 8);
    r.shutdown(false);
    r.cache.release(lease).unwrap();
}

#[test]
fn prefill_requires_confirmed_demand_exhaustion_before_fencing() {
    let mut r = prompt_replica();
    let lease = admit_incremental(&mut r, 1, 24);
    let slot = r.active[&1].slot;
    r.active.get_mut(&1).unwrap().prefill_ready_at = Some(Instant::now() - Duration::from_secs(61));
    r.config.grow_watermark = 2;
    for _ in 0..2 {
        r.clear_grow_backoffs();
        assert!(r.prepare_page_tables().is_empty());
        assert!(r.active[&1].grow_in_flight);
        r.apply_grow(1, vec![], true);
        r.poll_loads();
        assert!(!r.active[&1].failed);
    }
    assert_eq!(r.active[&1].grow_exhausted_count, 0);

    // Increase the next chunk beyond the two mapped pages.
    r.policy = Box::new(DefaultPolicy {
        prefill_chunk: 16,
        ..Default::default()
    });
    for _ in 0..2 {
        r.clear_grow_backoffs();
        assert!(r.prepare_page_tables().contains(&1));
        r.grow_rpc_failed(1);
        r.poll_loads();
        assert!(!r.active[&1].failed);
    }
    assert_eq!(r.active[&1].grow_exhausted_count, 0);
    for attempt in 1..=2 {
        r.clear_grow_backoffs();
        assert!(r.prepare_page_tables().contains(&1));
        r.apply_grow(1, vec![], true);
        r.poll_loads();
        assert_eq!(r.active[&1].failed, attempt == 2);
    }
    assert!(!r.active[&1].acquired_on_engine);
    r.drive_steps();
    assert!(r.in_flight.is_empty());
    assert_eq!(r.free_slots.iter().filter(|&&s| s == slot).count(), 1);
    assert!(
        r.take_notices()
            .iter()
            .any(|n| matches!(n, Notice::Failed { id: 1, .. }))
    );
    r.cache.release(lease).unwrap();
    r.shutdown(false);
}

#[test]
fn full_ticket_depth_allows_idle_lookup_but_coalescing_holds_it() {
    for depth in [1, 2] {
        let mut r = prompt_replica();
        r.set_prefill_depth_two(depth == 2);
        for slot in 0..depth {
            prompt_member(&mut r, slot, Phase::Prefill { next: 0 });
            r.drive_steps();
        }
        assert!(r.prefill_depth_full());
        assert!(!r.prefill_submission_held());
        r.prefill_coalesce_deadline = Some(Instant::now() + Duration::from_secs(1));
        assert!(r.prefill_submission_held());
        assert_eq!(r.in_flight.len(), depth as usize);
    }
}

#[test]
fn published_chunk_requests_one_successor_and_maps_only_after_reply() {
    let mut r = prompt_replica();
    r.config.grow_watermark = 0;
    let region = r.kv_pool.workspace().regions[0];
    let pages = |range: std::ops::Range<u32>| {
        vec![(
            crate::KindId(0),
            range
                .map(|index| crate::SlotRef {
                    region,
                    index,
                    span: None,
                })
                .collect(),
        )]
    };
    r.submit_admitted(
        kv_request(71, 23, 17),
        true,
        crate::ExternalAdmit {
            restore_pos: None,
            restore_plan: None,
            lease: LeaseId(72),
            matched_pages: 0,
            page_tables: pages(0..3),
            boundary_slots: vec![],
            private_slots: vec![],
            loads: vec![],
            handoff_loads: vec![],
            load_ticket: None,
            shared_tickets: vec![],
            first_token: None,
            first_token_logprob: None,
            snapshots: None,
        },
    )
    .unwrap();
    r.drive_steps();
    assert!(r.prefill_depth_full());
    let seq = &r.active[&71];
    assert_eq!((seq.committed, seq.upper, seq.in_flight), (0, 8, 1));
    assert_eq!(seq.page_tables[0].len(), 3);
    assert!(matches!(
        r.take_notices().as_slice(),
        [Notice::NeedGrow {
            req_id: 71,
            lease: LeaseId(72),
            first_page: 3,
            additional_pages: 1,
        }]
    ));
    assert!(r.prepare_page_tables().contains(&71));
    assert!(r.take_notices().is_empty());
    r.apply_grow(71, pages(3..4), false);
    r.apply_grow(71, pages(3..4), false);
    assert_eq!(r.active[&71].page_tables[0].len(), 4);
    assert!(matches!(r.active[&71].staged_ops.as_slice(),
        [SlotOp::SetPageTable { first_page: 3, pages, .. }] if pages == &[3]));
    retire(&mut r);
    r.drive_steps();
    assert_eq!(r.active[&71].upper, 16);
    assert!(r.take_notices().iter().any(|n| matches!(
        n,
        Notice::NeedGrow {
            first_page: 4,
            additional_pages: 2,
            ..
        }
    )));
    r.apply_grow(71, vec![], true);
    assert!(r.active[&71].grow_retry_after.is_some());
    r.prepare_page_tables();
    assert!(
        !r.take_notices()
            .iter()
            .any(|n| matches!(n, Notice::NeedGrow { .. }))
    );
    r.cancel(71);
    r.apply_grow(71, pages(4..6), false);
    assert_eq!(r.active[&71].page_tables[0].len(), 4);
    r.shutdown(false);
}

#[test]
fn missing_kv_replans_once_for_an_unselected_mapped_peer() {
    struct Wide(DefaultPolicy);
    impl BatchPolicy for Wide {
        fn prefill_chunk_hint(&self) -> u32 {
            4
        }
        fn plan(&mut self, view: &SchedView<'_>) -> Option<StepPlan> {
            self.0.plan(view)
        }
    }
    let mut r = prompt_replica();
    r.config.grow_watermark = 0;
    r.policy = Box::new(Wide(DefaultPolicy {
        max_batch_members: 1,
        ..Default::default()
    }));
    for slot in 0..2 {
        prompt_member_with_len(&mut r, slot, Phase::Prefill { next: 0 }, 8);
        r.active
            .get_mut(&(u64::from(slot) + 1))
            .unwrap()
            .prefill_directive
            .group = Some(keel_scheduling::GroupBudget { id: slot, share: 1 });
    }
    r.active.get_mut(&1).unwrap().page_tables = vec![super::super::PageTable::Fixed(vec![0])];
    r.drive_steps();
    assert!(
        r.take_notices()
            .iter()
            .any(|n| matches!(n, Notice::NeedGrow { req_id: 1, .. }))
    );
    assert_eq!(r.in_flight[0].members[0].req_id, 2);
    assert_eq!(r.active[&1].upper, 0);
    assert_eq!(r.group_usage().len(), 1);
    assert_eq!(
        (r.group_usage()[0].id, r.group_usage()[0].submitted),
        (1, 8)
    );
    r.shutdown(false);
}

#[test]
fn replica_enforces_prefill_share_barrier_on_seq_view_for_custom_policies() {
    struct Wrapper {
        inner: DefaultPolicy,
        seen_groups: Arc<std::sync::Mutex<Vec<Option<keel_scheduling::GroupBudget>>>>,
    }
    impl BatchPolicy for Wrapper {
        fn plan(&mut self, view: &SchedView<'_>) -> Option<StepPlan> {
            self.seen_groups
                .lock()
                .unwrap()
                .extend(view.ready.iter().map(|s| s.prefill_directive.group));
            self.inner.plan(view)
        }
    }

    let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
    let mut r = prompt_replica();
    r.policy = Box::new(Wrapper {
        inner: DefaultPolicy {
            max_batch_members: 2,
            ..Default::default()
        },
        seen_groups: seen.clone(),
    });
    r.set_prefill_share_barrier(false);
    prompt_member_with_len(&mut r, 0, Phase::Prefill { next: 0 }, 8);
    r.active.get_mut(&1).unwrap().prefill_directive.group =
        Some(keel_scheduling::GroupBudget { id: 2, share: 9 });

    r.drive_steps();
    assert_eq!(*seen.lock().unwrap(), vec![None]);
    assert_eq!(r.group_usage().len(), 1);
    assert_eq!(
        (r.group_usage()[0].id, r.group_usage()[0].submitted),
        (2, 8)
    );
    retire(&mut r);

    seen.lock().unwrap().clear();
    r.set_prefill_share_barrier(true);
    prompt_member_with_len(&mut r, 1, Phase::Prefill { next: 0 }, 8);
    r.active.get_mut(&2).unwrap().prefill_directive.group =
        Some(keel_scheduling::GroupBudget { id: 1, share: 3 });
    r.drive_steps();
    assert!(
        seen.lock()
            .unwrap()
            .contains(&Some(keel_scheduling::GroupBudget { id: 1, share: 3 }))
    );
    r.shutdown(false);
}

fn compiling(len: u32) -> (Replica, Arc<TestOutput>) {
    let mut r = prompt_replica();
    r.caps
        .features
        .push("vendor.keel.constraint_early_prefill".into());
    r.set_prefill_coalesce_window(Duration::ZERO);
    let out = Arc::new(TestOutput::default());
    let mut req = kv_request(1, len, 17);
    req.output = out.clone();
    r.submit(req).unwrap();
    r.admit_queued();
    // The CPU mock executes the real slot, page and step journal. Drive compile
    // receipts separately because the mock does not implement grammar programs.
    let seq = r.active.get_mut(&1).unwrap();
    seq.constrained = true;
    seq.constraint_compile_done = false;
    seq.load_waits.constraint = true;
    seq.phase = Phase::Loading;
    (r, out)
}

#[test]
fn early_completion_cannot_finish_a_request_before_compile() {
    let (mut r, out) = compiling(20);
    r.poll_loads();
    r.drive_steps();
    let mut completions = Vec::new();
    let deadline = Instant::now() + Duration::from_secs(5);
    while completions.is_empty() {
        assert!(Instant::now() < deadline);
        r.client
            .as_mut()
            .unwrap()
            .poll_budgeted(&mut completions, 1)
            .unwrap();
        std::thread::yield_now();
    }
    let mut completion = completions.pop().unwrap();
    completion.results[0].finish = Some(super::super::EngineFinish::Length);
    r.apply_completion(completion);
    let seq = &r.active[&1];
    assert!(seq.failed && !seq.has_sampled);
    assert_eq!(seq.sealed_pages, 0);
    assert!(out.tokens.lock().is_empty());
    r.shutdown(false);
}

#[test]
fn cancel_during_early_writes_fences_the_lease_until_both_tickets_retire() {
    let (mut r, out) = compiling(24);
    r.set_prefill_depth_two(true);
    r.poll_loads();
    r.drive_steps();
    let seq = &r.active[&1];
    let (slot, lease) = (seq.slot, seq.lease);
    assert_eq!(seq.in_flight, 2);
    r.cancel(1);
    r.drive_steps();
    assert!(r.cache.lease_usage(lease).is_some() && !r.free_slots.contains(&slot));
    drive_replica_until(&mut r, Duration::from_secs(5), |notices| {
        assert!(!notices.iter().any(|n| matches!(n, Notice::Handoff { .. })));
        notices.into_iter().find(|n| {
            matches!(n, Notice::Finished { id: 1, reason: StreamFinish::Abort, tokens, .. }
                if tokens.is_empty())
        })
    });
    assert!(out.tokens.lock().is_empty());
    assert!(r.cache.lease_usage(lease).is_none());
    assert_eq!(r.free_slots.iter().filter(|&&s| s == slot).count(), 1);
    r.shutdown(false);
}

#[test]
fn compile_overlap_defers_sealing_and_the_only_sampling_chunk() {
    let (mut r, out) = compiling(20);
    for pos in [8, 16] {
        r.poll_loads();
        r.drive_steps();
        assert!(matches!(
            r.in_flight[0].members[0].advance,
            Advance::Prefill {
                rows: 8,
                sample: false
            }
        ));
        retire(&mut r);
        let seq = &r.active[&1];
        assert_eq!((seq.upper, seq.committed, seq.sealed_pages), (pos, pos, 0));
        assert!(!seq.has_sampled && out.tokens.lock().is_empty());
    }
    r.poll_loads();
    r.drive_steps();
    assert!(r.in_flight.is_empty());
    assert!(r.next_memory_deadline().is_some());
    r.active.get_mut(&1).unwrap().constraint_compile_done = true;
    r.poll_loads();
    assert_eq!(r.active[&1].sealed_pages, 4);
    r.drive_steps();
    assert!(matches!(
        r.in_flight[0].members[0].advance,
        Advance::Prefill {
            rows: 4,
            sample: true
        }
    ));
    retire(&mut r);
    assert_eq!(out.tokens.lock().len(), 1);
    r.shutdown(false);
}

#[test]
fn compile_failure_fences_before_or_after_early_completion_and_releases_once() {
    for completed in [false, true] {
        let (mut r, out) = compiling(16);
        r.poll_loads();
        r.drive_steps();
        assert_eq!(r.in_flight.len(), 1);
        if completed {
            retire(&mut r);
        }
        let seq = r.active.get_mut(&1).unwrap();
        let (slot, lease) = (seq.slot, seq.lease);
        seq.constraint_compile_done = true;
        seq.constraint_compile_failed = true;
        r.poll_loads();
        assert_eq!(r.active[&1].phase, Phase::Fenced);
        assert!(!r.free_slots.contains(&slot));
        assert_eq!(r.active[&1].sealed_pages, 0);
        drive_replica_until(&mut r, Duration::from_secs(5), |notices| {
            assert!(
                !notices
                    .iter()
                    .any(|n| matches!(n, Notice::Finished { .. } | Notice::Handoff { .. }))
            );
            notices.into_iter().find(|n| {
                matches!(
                    n,
                    Notice::Failed {
                        id: 1,
                        error: ReplicaError::Aux(_),
                        ..
                    }
                )
            })
        });
        assert!(out.tokens.lock().is_empty());
        assert!(r.cache.lease_usage(lease).is_none());
        assert_eq!(r.free_slots.iter().filter(|&&s| s == slot).count(), 1);
        assert!(!r.slot_to_req.contains_key(&slot));
        r.shutdown(false);
    }
}

#[test]
fn single_chunk_and_eager_matcher_engines_wait_for_compile() {
    for len in [8, 16] {
        let (mut r, out) = compiling(len);
        if len == 16 {
            r.caps
                .features
                .retain(|f| f != "vendor.keel.constraint_early_prefill");
        }
        r.poll_loads();
        r.drive_steps();
        assert_eq!(r.active[&1].phase, Phase::Loading);
        assert!(r.in_flight.is_empty() && out.tokens.lock().is_empty());
        r.active.get_mut(&1).unwrap().constraint_compile_done = true;
        r.poll_loads();
        r.drive_steps();
        assert_eq!(r.in_flight.len(), 1);
        r.shutdown(false);
    }
}

#[test]
fn compile_timeout_drains_two_tickets_without_publishing_pages_or_blocking_peers() {
    let (mut r, out) = compiling(24);
    r.set_prefill_depth_two(true);
    r.poll_loads();
    r.drive_steps();
    assert_eq!(r.in_flight.len(), 2);
    assert!(r.in_flight.iter().all(|f| {
        f.members
            .iter()
            .all(|m| matches!(m.advance, Advance::Prefill { sample: false, .. }))
    }));
    r.set_load_timeout(Duration::from_secs(1));
    r.active.get_mut(&1).unwrap().loading_since = Instant::now() - Duration::from_secs(2);
    r.poll_loads();
    assert!(r.active[&1].failed);
    r.submit(kv_request(2, 4, 17)).unwrap();
    let mut failed = false;
    let mut peer = false;
    drive_replica_until(&mut r, Duration::from_secs(5), |notices| {
        for notice in notices {
            match notice {
                Notice::Failed {
                    id: 1,
                    error: ReplicaError::Load,
                    ..
                } => failed = true,
                Notice::Finished { id: 2, tokens, .. } => peer = !tokens.is_empty(),
                Notice::Failed { .. } | Notice::Finished { .. } | Notice::Dead { .. } => {
                    panic!("{notice:?}")
                }
                _ => {}
            }
        }
        (failed && peer).then_some(())
    });
    assert!(out.tokens.lock().is_empty());
    r.shutdown(false);
}
