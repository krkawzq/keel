use std::os::fd::AsRawFd;
use std::sync::Arc;
use std::time::{Duration, Instant};

use keel_engine::{
    CacheError, DefaultPolicy, Domain, ExternalAdmit, KvPool, KvPoolSpec, Layouts, LeaseId,
    LocalCache, Notice, Output, RankPlace, RegionId, Replica, ReplicaConfig, ReplicaError, Request,
    SlotRef, TicketId,
};
use keel_engine_mock::{MockConfig, mock_binary_path};
use keel_engine_protocol::{KindId, SamplingParams};
use keel_render::FinishReason;
use keel_stream::Feedback;
use keel_transport::{Fabric, FabricConfig, HostOpts};
use parking_lot::Mutex;
use serde_json::json;

#[derive(Default)]
struct CaptureOutput {
    validate: bool,
    state: Mutex<CaptureState>,
}

#[derive(Default)]
struct CaptureState {
    appends: Vec<(u32, Vec<u32>)>,
    tokens: Vec<u32>,
    finish: Option<(u32, FinishReason)>,
}

impl Output for CaptureOutput {
    fn waits_for_feedback(&self) -> bool {
        self.validate
    }

    fn append(&self, epoch: u32, tokens: &[u32]) -> bool {
        let mut st = self.state.lock();
        st.appends.push((epoch, tokens.to_vec()));
        st.tokens.extend_from_slice(tokens);
        true
    }

    fn finish(&self, epoch: u32, reason: FinishReason) -> bool {
        self.state.lock().finish = Some((epoch, reason));
        true
    }
}

fn wait_ready(replica: &Replica, timeout: Duration) {
    let mut pfd = libc::pollfd {
        fd: replica.wait_fd().as_raw_fd(),
        events: libc::POLLIN,
        revents: 0,
    };
    let ms = timeout.as_millis().min(i32::MAX as u128) as i32;
    // SAFETY: pfd points to a live pollfd for this call.
    let _ = unsafe { libc::poll(&mut pfd, 1, ms) };
}

fn drive_until<T>(
    replica: &mut Replica,
    timeout: Duration,
    mut check: impl FnMut(&mut Replica, Vec<Notice>) -> Option<T>,
) -> T {
    let start = Instant::now();
    loop {
        replica.poll();
        let notices = replica.take_notices();
        if let Some(val) = check(replica, notices) {
            return val;
        }
        assert!(
            start.elapsed() < timeout,
            "replica timed out waiting for event"
        );
        wait_ready(replica, Duration::from_millis(10));
    }
}

fn make_request_with_sampling(
    id: u64,
    tokens: Vec<u32>,
    max_new: u32,
    priority: i32,
    sampling: SamplingParams,
) -> (Request, Arc<CaptureOutput>) {
    let out = Arc::new(CaptureOutput::default());
    let req = Request {
        id,
        tokens,
        media: Vec::new(),
        sampling,
        max_new_tokens: max_new,
        priority,
        tenant: b"tenant-lifecycle".to_vec(),
        extra: Vec::new(),
        top_logprobs: None,
        output: out.clone(),
    };
    (req, out)
}

fn open_mock_replica(
    cfg: MockConfig,
    policy: DefaultPolicy,
    replica_cfg: ReplicaConfig,
) -> (Replica, Arc<Fabric>, Arc<Layouts>, RegionId) {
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
        fabric.clone(),
        layouts.clone(),
        Box::new(policy),
        replica_cfg,
    )
    .expect("open replica");
    (replica, fabric, layouts, region0)
}

fn slots_in(region: RegionId, indices: &[u32]) -> Vec<SlotRef> {
    indices
        .iter()
        .map(|&index| SlotRef {
            span: None,
            region,
            index,
        })
        .collect()
}

#[test]
fn handoff_resume_terminates_immediately_on_max_new_one_eos_and_stop() {
    let cfg = MockConfig {
        page_tokens: 4,
        has_boundary: false,
        has_handoff: false,
        ..MockConfig::default()
    };
    let (mut replica, _fabric, _layouts, region0) =
        open_mock_replica(cfg, DefaultPolicy::default(), ReplicaConfig::default());
    let initial_free = replica.free_seq_slots();

    // Case 1: max_new_tokens == 1 finishes immediately with Length after emitting first_token.
    let (req1, out1) =
        make_request_with_sampling(1, vec![1, 2, 3, 4], 1, 0, SamplingParams::default());
    replica
        .submit_admitted(
            req1,
            false,
            ExternalAdmit {
                restore_pos: None,
                restore_plan: None,
                lease: LeaseId(1),
                matched_pages: 1,
                page_tables: vec![(KindId(0), slots_in(region0, &[0, 1]))],
                boundary_slots: Vec::new(),
                private_slots: Vec::new(),
                loads: Vec::new(),
                handoff_loads: Vec::new(),
                load_ticket: None,
                shared_tickets: Vec::new(),
                first_token: Some(77),
                first_token_logprob: None,
                snapshots: None,
            },
        )
        .expect("submit req1");

    let mut saw_kv_loaded = false;
    let (reason1, outputs1) = drive_until(&mut replica, Duration::from_secs(3), |_, notices| {
        let mut fin = None;
        for n in notices {
            match n {
                Notice::KvLoaded {
                    req_id: 1,
                    handoff_pulled: true,
                    ok: true,
                    ..
                } => saw_kv_loaded = true,
                Notice::Finished {
                    id: 1,
                    reason,
                    outputs,
                    ..
                } => fin = Some((reason, outputs)),
                Notice::Failed { id, error, .. } => panic!("unexpected failure for {id}: {error}"),
                _ => {}
            }
        }
        fin
    });
    assert!(saw_kv_loaded);
    assert_eq!(reason1, FinishReason::Length);
    assert_eq!(outputs1, 1);
    assert_eq!(out1.state.lock().tokens, vec![77]);
    assert_eq!(out1.state.lock().finish, Some((0, FinishReason::Length)));
    assert_eq!(replica.free_seq_slots(), initial_free);

    // Case 2: first_token matches eos_token -> finishes immediately with Eos.
    let (req2, out2) = make_request_with_sampling(
        2,
        vec![5, 6, 7, 8],
        8,
        0,
        SamplingParams {
            eos_token: Some(88),
            ..SamplingParams::default()
        },
    );
    replica
        .submit_admitted(
            req2,
            false,
            ExternalAdmit {
                restore_pos: None,
                restore_plan: None,
                lease: LeaseId(2),
                matched_pages: 1,
                page_tables: vec![(KindId(0), slots_in(region0, &[2, 3]))],
                boundary_slots: Vec::new(),
                private_slots: Vec::new(),
                loads: Vec::new(),
                handoff_loads: Vec::new(),
                load_ticket: None,
                shared_tickets: Vec::new(),
                first_token: Some(88),
                first_token_logprob: None,
                snapshots: None,
            },
        )
        .expect("submit req2");
    let (reason2, outputs2) = drive_until(&mut replica, Duration::from_secs(3), |_, notices| {
        notices.into_iter().find_map(|n| match n {
            Notice::Finished {
                id: 2,
                reason,
                outputs,
                ..
            } => Some((reason, outputs)),
            Notice::Failed { id, error, .. } => panic!("unexpected failure for {id}: {error}"),
            _ => None,
        })
    });
    assert_eq!(reason2, FinishReason::Eos);
    assert_eq!(outputs2, 1);
    assert_eq!(out2.state.lock().tokens, vec![88]);

    // Case 3: first_token matches stop_token_ids -> finishes immediately with Stop.
    let (req3, out3) = make_request_with_sampling(
        3,
        vec![9, 10, 11, 12],
        8,
        0,
        SamplingParams {
            stop_token_ids: vec![99],
            ..SamplingParams::default()
        },
    );
    replica
        .submit_admitted(
            req3,
            false,
            ExternalAdmit {
                restore_pos: None,
                restore_plan: None,
                lease: LeaseId(3),
                matched_pages: 1,
                page_tables: vec![(KindId(0), slots_in(region0, &[4, 5]))],
                boundary_slots: Vec::new(),
                private_slots: Vec::new(),
                loads: Vec::new(),
                handoff_loads: Vec::new(),
                load_ticket: None,
                shared_tickets: Vec::new(),
                first_token: Some(99),
                first_token_logprob: None,
                snapshots: None,
            },
        )
        .expect("submit req3");
    let (reason3, outputs3) = drive_until(&mut replica, Duration::from_secs(3), |_, notices| {
        notices.into_iter().find_map(|n| match n {
            Notice::Finished {
                id: 3,
                reason,
                outputs,
                ..
            } => Some((reason, outputs)),
            Notice::Failed { id, error, .. } => panic!("unexpected failure for {id}: {error}"),
            _ => None,
        })
    });
    assert_eq!(reason3, FinishReason::Stop);
    assert_eq!(outputs3, 1);
    assert_eq!(out3.state.lock().tokens, vec![99]);

    // Case 4: max_new_tokens == 0 emits zero tokens and finishes immediately with Length.
    let (req4, out4) =
        make_request_with_sampling(4, vec![13, 14, 15, 16], 0, 0, SamplingParams::default());
    replica
        .submit_admitted(
            req4,
            false,
            ExternalAdmit {
                restore_pos: None,
                restore_plan: None,
                lease: LeaseId(4),
                matched_pages: 1,
                page_tables: vec![(KindId(0), slots_in(region0, &[6, 7]))],
                boundary_slots: Vec::new(),
                private_slots: Vec::new(),
                loads: Vec::new(),
                handoff_loads: Vec::new(),
                load_ticket: None,
                shared_tickets: Vec::new(),
                first_token: Some(55),
                first_token_logprob: None,
                snapshots: None,
            },
        )
        .expect("submit req4");
    let (reason4, outputs4) = drive_until(&mut replica, Duration::from_secs(3), |_, notices| {
        notices.into_iter().find_map(|n| match n {
            Notice::Finished {
                id: 4,
                reason,
                outputs,
                ..
            } => Some((reason, outputs)),
            Notice::Failed { id, error, .. } => panic!("unexpected failure for {id}: {error}"),
            _ => None,
        })
    });
    assert_eq!(reason4, FinishReason::Length);
    assert_eq!(outputs4, 0);
    assert!(out4.state.lock().tokens.is_empty());
    assert_eq!(replica.free_seq_slots(), initial_free);
}

#[test]
fn cancel_during_loading_defers_release_and_emits_kv_loaded() {
    let cfg = MockConfig {
        page_tokens: 4,
        has_boundary: false,
        has_handoff: false,
        ..MockConfig::default()
    };
    let (mut replica, fabric, layouts, region0) =
        open_mock_replica(cfg, DefaultPolicy::default(), ReplicaConfig::default());
    let initial_free = replica.free_seq_slots();

    // Register a source host region with matching geometry so submit_admitted launches a real Fabric load.
    let dst_ranks = layouts.ranks(region0).expect("workspace ranks");
    let src_region_id = RegionId(900);
    let src_ranks: Vec<RankPlace> = dst_ranks
        .iter()
        .map(|rp| {
            let len = match &rp.region {
                keel_transport::RegionRef::Local(r) => r.len(),
                keel_transport::RegionRef::Remote(r) => r.len(),
            };
            let mem = fabric
                .alloc_host(len, HostOpts::default())
                .expect("alloc source host region");
            RankPlace::local(rp.rank, mem, rp.geometry.clone())
        })
        .collect();
    layouts.insert(src_region_id, src_ranks);

    let (req, _out) =
        make_request_with_sampling(10, vec![1, 2, 3, 4, 5, 6], 4, 0, SamplingParams::default());
    replica
        .submit_admitted(
            req,
            false,
            ExternalAdmit {
                restore_pos: None,
                restore_plan: None,
                lease: LeaseId(10),
                matched_pages: 1,
                page_tables: vec![(KindId(0), slots_in(region0, &[0, 1, 2]))],
                boundary_slots: Vec::new(),
                private_slots: Vec::new(),
                loads: vec![keel_engine::LogicalCopy {
                    kind: keel_engine::KindId(0),
                    anchor: keel_engine::LogicalAnchor::Page { index: 0 },
                    src: SlotRef {
                        span: None,
                        region: src_region_id,
                        index: 0,
                    },
                    dst: SlotRef {
                        span: None,
                        region: region0,
                        index: 0,
                    },
                }],
                handoff_loads: Vec::new(),
                load_ticket: Some(TicketId(55)),
                shared_tickets: vec![TicketId(77)],
                first_token: None,
                first_token_logprob: None,
                snapshots: None,
            },
        )
        .expect("submit loading req");
    assert_eq!(replica.free_seq_slots(), initial_free - 1);

    // Cancel immediately while in Phase::Loading.
    replica.cancel(10);

    // Once the own Fabric load finishes, KvLoaded must still be emitted for TicketId(55)
    // so Router wakes shared waiters, while slot release waits for TicketId(77).
    let mut finished_early = false;
    drive_until(&mut replica, Duration::from_secs(3), |_, notices| {
        let mut saw_loaded = false;
        for n in notices {
            match n {
                Notice::KvLoaded {
                    req_id: 10,
                    ticket: Some(TicketId(55)),
                    handoff_pulled: false,
                    ok: true,
                } => saw_loaded = true,
                Notice::Finished { id: 10, .. } => finished_early = true,
                Notice::Failed { id, error, .. } => panic!("unexpected failure for {id}: {error}"),
                _ => {}
            }
        }
        saw_loaded.then_some(())
    });
    assert!(
        !finished_early,
        "slot must remain held while shared ticket is pending"
    );
    assert_eq!(replica.free_seq_slots(), initial_free - 1);

    // Releasing the shared ticket allows fenced cleanup to complete cleanly.
    replica.notify_shared_load(TicketId(77), true);
    let reason = drive_until(&mut replica, Duration::from_secs(3), |_, notices| {
        notices.into_iter().find_map(|n| match n {
            Notice::Finished { id: 10, reason, .. } => Some(reason),
            Notice::Failed { id, error, .. } => panic!("unexpected failure for {id}: {error}"),
            _ => None,
        })
    });
    assert_eq!(reason, FinishReason::Abort);
    assert_eq!(replica.free_seq_slots(), initial_free);
}

#[test]
fn external_cache_feedback_retry_truncates_in_place() {
    let cfg = MockConfig {
        page_tokens: 4,
        max_queue_depth: 1,
        ..MockConfig::default()
    };
    let (mut replica, _fabric, _layouts, region0) = open_mock_replica(
        cfg,
        DefaultPolicy {
            lookahead: false,
            ..DefaultPolicy::default()
        },
        ReplicaConfig::default(),
    );

    let (req, out) = make_request_with_sampling(
        20,
        vec![1, 2, 3, 4],
        6,
        0,
        SamplingParams {
            seed: 123,
            ..SamplingParams::default()
        },
    );
    replica
        .submit_admitted(
            req,
            false,
            ExternalAdmit {
                restore_pos: None,
                restore_plan: None,
                lease: LeaseId(20),
                matched_pages: 0,
                page_tables: vec![(KindId(0), slots_in(region0, &[0, 1, 2, 3]))],
                boundary_slots: Vec::new(),
                private_slots: Vec::new(),
                loads: Vec::new(),
                handoff_loads: Vec::new(),
                load_ticket: None,
                shared_tickets: Vec::new(),
                first_token: None,
                first_token_logprob: None,
                snapshots: None,
            },
        )
        .expect("submit external req");

    // Wait until at least 2 tokens are emitted on epoch 0, then trigger an in-place Retry to keep 1.
    drive_until(&mut replica, Duration::from_secs(3), |_, notices| {
        for n in notices {
            if let Notice::Failed { id, error, .. } = n {
                panic!("req {id} failed before retry: {error}");
            }
        }
        (out.state.lock().tokens.len() >= 2).then_some(())
    });

    replica.feedback(
        20,
        Feedback::Retry {
            req: 20,
            epoch: 1,
            from: 1,
        },
    );

    drive_until(&mut replica, Duration::from_secs(3), |_, notices| {
        notices.into_iter().find_map(|n| match n {
            Notice::Finished { id: 20, .. } => Some(()),
            Notice::Failed { id, error, .. } => panic!("req {id} failed after retry: {error}"),
            _ => None,
        })
    });

    let st = out.state.lock();
    assert!(
        st.appends
            .iter()
            .any(|(epoch, toks)| *epoch == 1 && !toks.is_empty()),
        "expected retried tokens to be emitted on epoch 1"
    );
    assert_eq!(st.finish.map(|(epoch, _)| epoch), Some(1));
}

#[test]
fn external_cache_grow_backoff_and_deadlock_breaker() {
    let cfg = MockConfig {
        page_tokens: 4,
        has_boundary: false,
        has_handoff: false,
        ..MockConfig::default()
    };
    let (mut replica, _fabric, _layouts, region0) = open_mock_replica(
        cfg,
        DefaultPolicy::default(),
        ReplicaConfig {
            decode_pages: 1,
            grant_pages: 1,
            grow_watermark: 0,
            next_pool: None,
        },
    );

    // Two external decode resumes with 4-token prompts and only 1 page each -> both starved immediately.
    let (req1, out1) = make_request_with_sampling(
        1,
        vec![1, 2, 3, 4],
        3,
        10, // higher priority: should survive
        SamplingParams::default(),
    );
    let (req2, _out2) = make_request_with_sampling(
        2,
        vec![5, 6, 7, 8],
        3,
        1, // lower priority: victim
        SamplingParams::default(),
    );
    for (req, lease_id, slot_idx) in [(req1, 101, 0), (req2, 102, 1)] {
        replica
            .submit_admitted(
                req,
                false,
                ExternalAdmit {
                    restore_pos: None,
                    restore_plan: None,
                    lease: LeaseId(lease_id),
                    matched_pages: 1,
                    page_tables: vec![(KindId(0), slots_in(region0, &[slot_idx]))],
                    boundary_slots: Vec::new(),
                    private_slots: Vec::new(),
                    loads: Vec::new(),
                    handoff_loads: Vec::new(),
                    load_ticket: None,
                    shared_tickets: Vec::new(),
                    first_token: Some(42),
                    first_token_logprob: None,
                    snapshots: None,
                },
            )
            .expect("submit starved external req");
    }

    // Poll 1: both emit NeedGrow.
    replica.poll();
    let notices = replica.take_notices();
    let grow_ids: Vec<u64> = notices
        .iter()
        .filter_map(|n| match n {
            Notice::NeedGrow { req_id, .. } => Some(*req_id),
            _ => None,
        })
        .collect();
    assert!(grow_ids.contains(&1) && grow_ids.contains(&2));

    // Check the advertised deadline even if the test thread is descheduled
    // for the entire backoff interval.
    let start = Instant::now();
    replica.apply_grow(1, Vec::new(), true);
    replica.apply_grow(2, Vec::new(), true);
    let end = Instant::now();
    let backoff = Duration::from_millis(10);
    let retry_at = replica.next_deadline().expect("growth retry timer");
    assert!((start + backoff..=end + backoff).contains(&retry_at));
    std::thread::sleep((end + backoff).saturating_duration_since(Instant::now()));
    replica.poll();
    let retry_notices = replica.take_notices();
    let retry_ids: Vec<u64> = retry_notices
        .iter()
        .filter_map(|n| match n {
            Notice::NeedGrow { req_id, .. } => Some(*req_id),
            _ => None,
        })
        .collect();
    assert!(retry_ids.contains(&1) && retry_ids.contains(&2));

    // Both retries can become due before a busy replica is polled again.
    replica.apply_grow(1, Vec::new(), true);
    replica.apply_grow(2, Vec::new(), true);
    std::thread::sleep(Duration::from_millis(20));
    replica.poll();
    let break_notices = replica.take_notices();
    assert!(
        break_notices.iter().any(|n| matches!(
            n,
            Notice::Failed {
                id: 2,
                error: ReplicaError::Cache(CacheError::Exhausted { .. }),
                ..
            }
        )),
        "expected lower-priority req 2 to fail with Exhausted, got: {break_notices:?}"
    );
    assert!(
        !break_notices
            .iter()
            .any(|n| matches!(n, Notice::Finished { id: 2, .. })),
        "failed victim must not also emit Notice::Finished"
    );
    assert!(
        break_notices
            .iter()
            .filter_map(|n| match n {
                Notice::NeedGrow { req_id, .. } => Some(*req_id),
                _ => None,
            })
            .eq([1]),
        "only the surviving request may retry growth, got: {break_notices:?}"
    );

    // Grant req 1 pages and verify it finishes cleanly.
    replica.apply_grow(1, vec![(KindId(0), slots_in(region0, &[2, 3]))], false);
    let outputs1 = drive_until(&mut replica, Duration::from_secs(3), |_, notices| {
        notices.into_iter().find_map(|n| match n {
            Notice::Finished { id: 1, outputs, .. } => Some(outputs),
            Notice::Failed { id, error, .. } => panic!("req {id} failed: {error}"),
            _ => None,
        })
    });
    assert_eq!(outputs1, 3);
    assert_eq!(out1.state.lock().tokens.len(), 3);
}

#[test]
fn rebind_global_regions_preserves_other_layouts_on_dead_and_exposes_metrics() {
    let cfg = MockConfig {
        page_tokens: 4,
        max_queue_depth: 1,
        has_boundary: false,
        has_handoff: true,
        ..MockConfig::default()
    };
    let (mut replica, _fabric, layouts, local_region0) = open_mock_replica(
        cfg,
        DefaultPolicy {
            lookahead: false,
            ..DefaultPolicy::default()
        },
        ReplicaConfig::default(),
    );

    let local_regions = replica.kv_pool().region_ids();
    assert_eq!(local_regions.len(), 2);
    let global_regions = vec![RegionId(500), RegionId(501)];
    for (&local_r, &global_r) in local_regions.iter().zip(&global_regions) {
        let ranks = layouts.ranks(local_r).expect("local layout present");
        layouts.insert(global_r, ranks);
    }
    replica.rebind_global_regions(global_regions.clone());

    let total_slots = replica.free_seq_slots();
    assert_eq!(total_slots, replica.capabilities().max_seqs);
    assert_eq!(replica.queued_tokens(), 0);
    assert_eq!(replica.step_tpot_us(), 0);

    // Prefill-only request verifies queued_tokens and global RegionId in emitted Handoff.
    let (p_req, _) =
        make_request_with_sampling(30, vec![1, 2, 3, 4, 5, 6], 4, 0, SamplingParams::default());
    replica
        .submit_admitted(
            p_req,
            true,
            ExternalAdmit {
                restore_pos: None,
                restore_plan: None,
                lease: LeaseId(30),
                matched_pages: 0,
                page_tables: vec![(KindId(0), slots_in(RegionId(500), &[0, 1]))],
                boundary_slots: Vec::new(),
                private_slots: vec![(
                    KindId(1),
                    SlotRef {
                        span: None,
                        region: RegionId(501),
                        index: 0,
                    },
                )],
                loads: Vec::new(),
                handoff_loads: Vec::new(),
                load_ticket: None,
                shared_tickets: Vec::new(),
                first_token: None,
                first_token_logprob: None,
                snapshots: None,
            },
        )
        .expect("submit prefill");
    assert_eq!(replica.free_seq_slots(), total_slots - 1);
    assert_eq!(replica.queued_tokens(), 6);

    let handoff = drive_until(&mut replica, Duration::from_secs(3), |_, notices| {
        notices.into_iter().find_map(|n| match n {
            Notice::Handoff { id: 30, handoff } => Some(handoff),
            Notice::Failed { id, error, .. } => panic!("prefill {id} failed: {error}"),
            _ => None,
        })
    });
    assert_eq!(replica.queued_tokens(), 0);
    assert_eq!(handoff.full_pages[0][0].region, RegionId(500));
    assert_eq!(handoff.tail_pages[0].region, RegionId(500));

    // Run a decode request to verify step_tpot_us records non-zero latency.
    let (d_req, _) =
        make_request_with_sampling(31, vec![10, 11, 12, 13], 3, 0, SamplingParams::default());
    replica
        .submit_admitted(
            d_req,
            false,
            ExternalAdmit {
                restore_pos: None,
                restore_plan: None,
                lease: LeaseId(31),
                matched_pages: 0,
                page_tables: vec![(KindId(0), slots_in(RegionId(500), &[2, 3]))],
                boundary_slots: Vec::new(),
                private_slots: Vec::new(),
                loads: Vec::new(),
                handoff_loads: Vec::new(),
                load_ticket: None,
                shared_tickets: Vec::new(),
                first_token: None,
                first_token_logprob: None,
                snapshots: None,
            },
        )
        .expect("submit decode req");
    drive_until(&mut replica, Duration::from_secs(3), |_, notices| {
        notices.into_iter().find_map(|n| match n {
            Notice::Finished { id: 31, .. } => Some(()),
            Notice::Failed { id, error, .. } => panic!("req {id} failed: {error}"),
            _ => None,
        })
    });
    assert!(
        replica.step_tpot_us() > 0,
        "expected non-zero EMA TPOT after decode steps"
    );

    assert_eq!(
        replica.generation_tpot_us(),
        0,
        "idle replicas have no active stream intervals"
    );
    // Crash the Engine and verify handle_dead removes only global_region_ids from Layouts,
    // preserving unrelated entries stored under local_region0.
    replica
        .engine_client_mut()
        .expect("live client")
        .ext_call("inject_crash_after", json!({"tickets": 1}), &[])
        .expect("arm crash");
    let (crash_req, _) =
        make_request_with_sampling(32, vec![20, 21, 22, 23], 2, 0, SamplingParams::default());
    replica
        .submit_admitted(
            crash_req,
            false,
            ExternalAdmit {
                restore_pos: None,
                restore_plan: None,
                lease: LeaseId(32),
                matched_pages: 0,
                page_tables: vec![(KindId(0), slots_in(RegionId(500), &[4, 5]))],
                boundary_slots: Vec::new(),
                private_slots: Vec::new(),
                loads: Vec::new(),
                handoff_loads: Vec::new(),
                load_ticket: None,
                shared_tickets: Vec::new(),
                first_token: None,
                first_token_logprob: None,
                snapshots: None,
            },
        )
        .expect("submit crash trigger");
    drive_until(&mut replica, Duration::from_secs(3), |_, notices| {
        notices
            .into_iter()
            .find(|n| matches!(n, Notice::Dead { .. }))
    });

    assert!(
        layouts.ranks(RegionId(500)).is_none(),
        "rebound global region 500 must be removed on death"
    );
    assert!(
        layouts.ranks(RegionId(501)).is_none(),
        "rebound global region 501 must be removed on death"
    );
    assert!(
        layouts.ranks(local_region0).is_some(),
        "unrelated local_region0 entry must remain intact when external_managed"
    );
}

#[test]
fn prefill_only_one_token_finish_with_boundary_seal_still_emits_handoff() {
    use keel_engine::{BatchPolicy, BoundaryGrant, SchedView, StepPlan};
    use keel_engine_protocol::Capabilities;

    struct BoundaryPolicy(DefaultPolicy);
    impl BatchPolicy for BoundaryPolicy {
        fn plan(&mut self, view: &SchedView<'_>) -> Option<StepPlan> {
            self.0.plan(view)
        }
        fn boundary_grant(&self, _caps: &Capabilities, prompt_pages: u32) -> Option<BoundaryGrant> {
            (prompt_pages > 0).then_some(BoundaryGrant {
                every: 1,
                last: true,
                max_full: prompt_pages,
            })
        }
    }

    let cfg = MockConfig {
        page_tokens: 4,
        has_boundary: true,
        has_handoff: true,
        ..MockConfig::default()
    };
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
    let mut replica = Replica::open(
        client,
        kv_pool,
        cache,
        fabric,
        layouts,
        Box::new(BoundaryPolicy(DefaultPolicy::default())),
        ReplicaConfig::default(),
    )
    .expect("open replica");

    // max_new_tokens == 1 causes the Engine to set res.finish = Some(Length) on the
    // Prefill step while a Boundary SaveState seal is still pending.
    let (req, _) =
        make_request_with_sampling(70, vec![1, 2, 3, 4], 1, 0, SamplingParams::default());
    replica.prefill(req).expect("submit prefill_only");

    let handoff = drive_until(&mut replica, Duration::from_secs(3), |_, notices| {
        for n in notices {
            match n {
                Notice::Handoff { id: 70, handoff } => return Some(handoff),
                Notice::Finished { id: 70, reason, .. } => {
                    panic!("prefill_only must emit Handoff instead of Finished({reason:?})")
                }
                Notice::Failed { id: 70, error, .. } => {
                    panic!("prefill_only failed unexpectedly: {error}")
                }
                _ => {}
            }
        }
        None
    });
    assert_eq!(handoff.prompt, vec![1, 2, 3, 4]);
    assert!(handoff.first_token > 0);
    assert!(!handoff.state_slots.is_empty());
    replica.shutdown(false);
}

#[test]
fn cancel_followed_by_stream_retry_still_aborts() {
    let cfg = MockConfig {
        page_tokens: 4,
        max_queue_depth: 1,
        ..MockConfig::default()
    };
    let (mut replica, _fabric, _layouts, region0) = open_mock_replica(
        cfg,
        DefaultPolicy {
            lookahead: false,
            ..DefaultPolicy::default()
        },
        ReplicaConfig::default(),
    );

    let (req, out) = make_request_with_sampling(
        30,
        vec![1, 2, 3, 4],
        200,
        0,
        SamplingParams {
            seed: 7,
            ..SamplingParams::default()
        },
    );
    replica
        .submit_admitted(
            req,
            false,
            ExternalAdmit {
                restore_pos: None,
                restore_plan: None,
                lease: LeaseId(30),
                matched_pages: 0,
                page_tables: vec![(KindId(0), slots_in(region0, &[0, 1, 2, 3]))],
                boundary_slots: Vec::new(),
                private_slots: Vec::new(),
                loads: Vec::new(),
                handoff_loads: Vec::new(),
                load_ticket: None,
                shared_tickets: Vec::new(),
                first_token: None,
                first_token_logprob: None,
                snapshots: None,
            },
        )
        .expect("submit req");

    drive_until(&mut replica, Duration::from_secs(3), |_, notices| {
        for n in notices {
            if let Notice::Failed { id, error, .. } = n {
                panic!("req {id} failed before cancel: {error}");
            }
        }
        (out.state.lock().tokens.len() >= 2).then_some(())
    });

    // The client disconnects; the cancel reaches the engine before the parser's retry
    // feedback is delivered.
    replica.cancel(30);
    replica.feedback(
        30,
        Feedback::Retry {
            req: 30,
            epoch: 1,
            from: 1,
        },
    );

    let reason = drive_until(&mut replica, Duration::from_secs(5), |_, notices| {
        notices.into_iter().find_map(|n| match n {
            Notice::Finished { id: 30, reason, .. } => Some(reason),
            Notice::Failed { id, error, .. } => panic!("req {id} failed: {error}"),
            _ => None,
        })
    });
    assert_eq!(reason, FinishReason::Abort);
    let st = out.state.lock();
    assert!(
        st.appends
            .iter()
            .all(|(epoch, toks)| *epoch != 1 || toks.is_empty()),
        "cancelled request must not regenerate on the retry epoch"
    );
}

#[test]
fn terminal_validation_preserves_slot_and_budget_across_retry() {
    for (external, spec_width, keep) in [(true, 0, 0), (true, 2, 1), (false, 0, 3), (false, 2, 4)] {
        let (mut replica, _fabric, _layouts, region) = open_mock_replica(
            MockConfig {
                page_tokens: 4,
                has_handoff: false,
                ..MockConfig::default()
            },
            DefaultPolicy {
                spec_width,
                ..DefaultPolicy::default()
            },
            ReplicaConfig::default(),
        );
        let initial = replica.free_seq_slots();
        let (mut req, _) = make_request_with_sampling(
            71,
            vec![1, 2, 3, 4],
            7,
            0,
            SamplingParams {
                temperature: 0.7,
                ..SamplingParams::default()
            },
        );
        let out = Arc::new(CaptureOutput {
            validate: true,
            ..CaptureOutput::default()
        });
        req.output = out.clone();
        if external {
            replica
                .submit_admitted(
                    req,
                    false,
                    ExternalAdmit {
                        restore_pos: None,
                        restore_plan: None,
                        lease: LeaseId(71),
                        matched_pages: 1,
                        page_tables: vec![(KindId(0), slots_in(region, &[0, 1, 2, 3, 4, 5]))],
                        boundary_slots: vec![],
                        private_slots: vec![],
                        loads: vec![],
                        handoff_loads: vec![],
                        load_ticket: None,
                        shared_tickets: vec![],
                        first_token: Some(37),
                        first_token_logprob: None,
                        snapshots: None,
                    },
                )
                .unwrap();
        } else {
            replica.submit(req).unwrap();
        }
        for epoch in [0, 1] {
            drive_until(&mut replica, Duration::from_secs(4), |replica, notices| {
                assert!(
                    notices
                        .iter()
                        .all(|n| !matches!(n, Notice::Finished { .. } | Notice::Failed { .. })),
                    "{notices:?}"
                );
                replica.next_output_deadline()
            });
            assert_eq!(replica.free_seq_slots(), initial - 1);
            let st = out.state.lock();
            assert_eq!(st.finish, Some((epoch, FinishReason::Length)));
            let tokens = st
                .appends
                .iter()
                .filter(|(e, _)| *e == epoch)
                .map(|(_, t)| t.len())
                .sum::<usize>();
            assert_eq!(tokens, if epoch == 0 { 7 } else { 7 - keep });
            drop(st);
            if epoch == 0 {
                for _ in 0..2 {
                    replica.feedback(
                        71,
                        Feedback::Retry {
                            req: 71,
                            epoch: 1,
                            from: keep,
                        },
                    );
                }
                assert!(replica.next_output_deadline().is_none());
            }
        }
        // A repeated Retry from the previous epoch must not reopen a sealed generation.
        replica.feedback(
            71,
            Feedback::Retry {
                req: 71,
                epoch: 1,
                from: 0,
            },
        );
        assert!(replica.next_output_deadline().is_some());
        replica.feedback(71, Feedback::Done { req: 71 });
        replica.feedback(71, Feedback::Done { req: 71 });
        drive_until(&mut replica, Duration::from_secs(4), |_, notices| {
            notices.into_iter().find_map(|notice| match notice {
                Notice::Finished {
                    id: 71,
                    reason: FinishReason::Length,
                    outputs: 7,
                    ..
                } => Some(()),
                Notice::Failed { error, .. } => panic!("{error}"),
                _ => None,
            })
        });
        assert_eq!(replica.free_seq_slots(), initial);
        assert_eq!(replica.retry_stats().retries, 1);
        assert_eq!(replica.retry_stats().discarded_tokens, (7 - keep) as u64);
        replica.poll();
        assert!(replica.take_notices().is_empty());
    }
}

#[test]
fn handoff_decode_retry_with_frontier_restore_and_handoff_kind_succeeds() {
    use keel_engine::ReplayAdapter;
    use keel_engine_protocol::{
        ExtWriter, ExtensionCardinality, ExtensionDescriptor, ExtensionDirection,
        ExtensionRegistry, ExtensionScope, sha256_hex,
    };
    use keel_scheduling::kv::RestorePlan;

    struct FrontierReplay;
    impl ReplayAdapter for FrontierReplay {
        fn requirements(
            &self,
            _: &keel_engine_protocol::Capabilities,
        ) -> keel_engine_protocol::ReplayRequirements {
            keel_engine_protocol::ReplayRequirements {
                alignment: 2,
                ..Default::default()
            }
        }
        fn prefill(
            &self,
            _registry: &ExtensionRegistry,
            _prompt: u64,
            _start: u64,
            _end: u64,
            _protected: u64,
            _plan: Option<&RestorePlan>,
        ) -> Result<Option<(u16, Vec<u8>)>, String> {
            Ok(None)
        }
        fn restore(
            &self,
            registry: &ExtensionRegistry,
            _prompt: &[u32],
            history: &[u32],
            end: u64,
            plan: Option<&RestorePlan>,
        ) -> Result<Vec<u8>, String> {
            let Some(plan) = plan else {
                return Ok(Vec::new());
            };
            if plan.cursor != end || (plan.is_handoff && history.len() > 1) {
                return Err("stale checkpoint after retry".into());
            }
            let id = registry
                .lookup(
                    "vendor.fixture",
                    "checkpoint",
                    ExtensionScope::Restore,
                    ExtensionDirection::NodeToEngine,
                )
                .ok_or("missing checkpoint schema")?;
            let mut w = ExtWriter::new(16);
            w.push(id, true, &plan.cursor.to_le_bytes())
                .map_err(|e| e.to_string())?;
            Ok(w.into_bytes())
        }
    }

    for (spec_width, keep) in [(0, 2), (2, 2), (0, 0), (2, 0)] {
        let cfg = MockConfig {
            page_tokens: 4,
            export_slots: Some(64),
            has_boundary: false,
            has_handoff: true,
            extensions: vec![ExtensionDescriptor {
                namespace: "vendor.fixture".into(),
                name: "checkpoint".into(),
                schema_digest: sha256_hex(b"vendor.fixture.checkpoint:cursor:u64"),
                scope: ExtensionScope::Restore,
                direction: ExtensionDirection::NodeToEngine,
                cardinality: ExtensionCardinality::Singleton,
                required: true,
                max_bytes: 8,
                control_mutating: false,
                control_fd_arity: (0, 0),
            }],
            ..MockConfig::default()
        };
        let fabric = Fabric::new(FabricConfig::default()).expect("fabric");
        let mut p_client =
            keel_engine::SessionDriver::step(cfg.spawn(mock_binary_path()).expect("spawn P"))
                .unwrap();
        let mut d_client =
            keel_engine::SessionDriver::step(cfg.spawn(mock_binary_path()).expect("spawn D"))
                .unwrap();
        let cache = Arc::new(LocalCache::new(Domain::of(p_client.capabilities())));
        let layouts = Arc::new(Layouts::default());
        let pool_spec = KvPoolSpec {
            every_page_slots: 64,
            boundary_slots: 64,
            handoff_slots: 64,
            ..KvPoolSpec::default()
        };
        let p_pool =
            KvPool::alloc_and_attach(&fabric, cache.as_ref(), &layouts, &mut p_client, &pool_spec)
                .expect("P kv pool");
        let d_pool =
            KvPool::alloc_and_attach(&fabric, cache.as_ref(), &layouts, &mut d_client, &pool_spec)
                .expect("D kv pool");

        let mut p_replica = Replica::open(
            p_client,
            p_pool,
            cache.clone(),
            fabric.clone(),
            layouts.clone(),
            Box::new(DefaultPolicy::default()),
            ReplicaConfig::default(),
        )
        .expect("open P replica");
        p_replica.set_replay_adapter(FrontierReplay).unwrap();

        let mut d_replica = Replica::open(
            d_client,
            d_pool,
            cache,
            fabric,
            layouts,
            Box::new(DefaultPolicy {
                spec_width,
                ..DefaultPolicy::default()
            }),
            ReplicaConfig::default(),
        )
        .expect("open D replica");
        d_replica.set_replay_adapter(FrontierReplay).unwrap();

        let prompt = vec![10, 20, 30, 40, 50, 60];
        let (p_req, _p_out) =
            make_request_with_sampling(90, prompt.clone(), 8, 0, SamplingParams::default());
        p_replica.prefill(p_req).unwrap();
        let handoff = drive_until(&mut p_replica, Duration::from_secs(5), |_, notices| {
            notices.into_iter().find_map(|n| match n {
                Notice::Handoff { id: 90, handoff } => Some(handoff),
                Notice::Failed { id, error, .. } => panic!("P failed for {id}: {error}"),
                _ => None,
            })
        });

        let (mut d_req, _) = make_request_with_sampling(
            90,
            prompt,
            7,
            0,
            SamplingParams {
                temperature: 0.7,
                ..SamplingParams::default()
            },
        );
        let d_out = Arc::new(CaptureOutput {
            validate: true,
            ..CaptureOutput::default()
        });
        d_req.output = d_out.clone();
        d_replica.resume(handoff, d_req).expect("resume on D");

        // Wait for epoch 0 to finish and pause at output validation, then trigger in-place Retry.
        for epoch in [0, 1] {
            drive_until(
                &mut d_replica,
                Duration::from_secs(5),
                |replica, notices| {
                    for n in notices {
                        if let Notice::Failed { id, error, .. } = n {
                            panic!(
                                "D failed on epoch {epoch} (spec={spec_width}, keep={keep}) for {id}: {error}"
                            );
                        }
                    }
                    replica.next_output_deadline()
                },
            );
            if epoch == 0 {
                d_replica.feedback(
                    90,
                    Feedback::Retry {
                        req: 90,
                        epoch: 1,
                        from: keep,
                    },
                );
            }
        }
        d_replica.feedback(90, Feedback::Done { req: 90 });
        drive_until(&mut d_replica, Duration::from_secs(5), |_, notices| {
            notices.into_iter().find_map(|n| match n {
                Notice::Finished {
                    id: 90,
                    reason: FinishReason::Length,
                    outputs: 7,
                    ..
                } => Some(()),
                Notice::Failed { id, error, .. } => panic!("D finish failed for {id}: {error}"),
                _ => None,
            })
        });
        assert_eq!(d_replica.retry_stats().retries, 1);
        assert_eq!(d_replica.retry_stats().discarded_tokens, (7 - keep) as u64);
    }
}

#[test]
fn generate_sealed_prompt_page_keep_zero_retry_reacquires_and_succeeds() {
    let cfg = MockConfig {
        page_tokens: 4,
        export_slots: Some(64),
        has_boundary: false,
        has_handoff: false,
        ..MockConfig::default()
    };
    let fabric = Fabric::new(FabricConfig::default()).expect("fabric");
    let mut client =
        keel_engine::SessionDriver::step(cfg.spawn(mock_binary_path()).expect("spawn mock"))
            .unwrap();
    let cache = Arc::new(LocalCache::new(Domain::of(client.capabilities())));
    let layouts = Arc::new(Layouts::default());
    let pool_spec = KvPoolSpec {
        every_page_slots: 64,
        boundary_slots: 64,
        handoff_slots: 64,
        ..KvPoolSpec::default()
    };
    let kv_pool =
        KvPool::alloc_and_attach(&fabric, cache.as_ref(), &layouts, &mut client, &pool_spec)
            .expect("kv pool");
    let mut replica = Replica::open(
        client,
        kv_pool,
        cache,
        fabric,
        layouts,
        Box::new(DefaultPolicy::default()),
        ReplicaConfig::default(),
    )
    .expect("open replica");

    // Prompt length 8 is an exact multiple of page_tokens (4), so page 1 is sealed during prefill.
    let (mut req, _) = make_request_with_sampling(
        95,
        vec![1, 2, 3, 4, 5, 6, 7, 8],
        5,
        0,
        SamplingParams {
            temperature: 0.7,
            ..SamplingParams::default()
        },
    );
    let out = Arc::new(CaptureOutput {
        validate: true,
        ..CaptureOutput::default()
    });
    req.output = out;
    replica.submit(req).unwrap();

    for epoch in [0, 1] {
        drive_until(&mut replica, Duration::from_secs(5), |replica, notices| {
            for n in notices {
                if let Notice::Failed { id, error, .. } = n {
                    panic!("Generate failed on epoch {epoch} for {id}: {error}");
                }
            }
            replica.next_output_deadline()
        });
        if epoch == 0 {
            replica.feedback(
                95,
                Feedback::Retry {
                    req: 95,
                    epoch: 1,
                    from: 0,
                },
            );
        }
    }
    replica.feedback(95, Feedback::Done { req: 95 });
    drive_until(&mut replica, Duration::from_secs(5), |_, notices| {
        notices.into_iter().find_map(|n| match n {
            Notice::Finished {
                id: 95,
                reason: FinishReason::Length,
                outputs: 5,
                ..
            } => Some(()),
            Notice::Failed { id, error, .. } => panic!("finish failed for {id}: {error}"),
            _ => None,
        })
    });
    assert_eq!(replica.retry_stats().retries, 1);
    assert_eq!(replica.retry_stats().discarded_tokens, 5);
}
