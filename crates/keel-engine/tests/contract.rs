//! End-to-end contract tests use the standalone mock's inherited Unix socket
//! and the same sealed ring pair used by an external coordinator.
use ipc::{
    AttemptId, CancelReason, ExecutionRole, RequestOutcome, RequestUsage, SamplingParams,
    ScoreEntry, StreamId, Ticket, TransferCommand, TransferId, TransferOp, TransferStatus,
};
use keel_engine::*;
use keel_engine_mock::{MockConfig, mock_binary_path};
use keel_engine_protocol as ipc;
use keel_render::FinishReason;
use keel_stream::RawTokenLogprob;
use keel_transport::Fabric;
use parking_lot::Mutex;
use std::{
    sync::Arc,
    time::{Duration, Instant},
};

#[derive(Default, Debug, PartialEq)]
struct Trace {
    tokens: Vec<u32>,
    scores: Vec<(f32, Vec<(u32, f32)>)>,
    finished: Vec<FinishReason>,
}
#[derive(Default)]
struct Sink {
    trace: Mutex<Trace>,
    closed: bool,
}
impl Output for Sink {
    fn append(&self, e: u32, t: &[u32]) -> bool {
        self.append_with_logprobs(e, t, &[])
    }
    fn append_with_logprobs(&self, e: u32, t: &[u32], p: &[Option<RawTokenLogprob>]) -> bool {
        if self.closed || e != 0 {
            return false;
        }
        let mut log = self.trace.lock();
        log.tokens.extend_from_slice(t);
        log.scores.extend(
            p.iter()
                .flatten()
                .map(|s| (s.logprob, s.top_logprobs.clone())),
        );
        true
    }
    fn finish(&self, e: u32, r: FinishReason) -> bool {
        if self.closed || e != 0 {
            return false;
        }
        self.trace.lock().finished.push(r);
        true
    }
}
fn admission(id: u64, sink: &Arc<Sink>) -> Admission {
    Admission::local(Request {
        id,
        tokens: vec![4, 5, 6],
        media: vec![],
        sampling: SamplingParams {
            stop_token_ids: vec![33],
            ..Default::default()
        },
        max_new_tokens: 6,
        priority: 0,
        tenant: b"scope".to_vec(),
        top_logprobs: Some(1),
        extra: vec![],
        output: sink.clone(),
    })
}
fn script() -> MockConfig {
    MockConfig {
        scripted_tokens: Some(vec![11, 22, 33, 44, 55, 66]),
        script_scores: (1..=6)
            .map(|i| ScoreEntry {
                chosen_logprob: -(i as f32),
                top_scores: vec![(i * 11, -(i as f32))],
            })
            .collect(),
        has_boundary: false,
        has_handoff: false,
        ..Default::default()
    }
}
fn session(cfg: &MockConfig) -> (EngineSession, Arc<Fabric>, Arc<Layouts>) {
    let fabric = Fabric::new(Default::default()).unwrap();
    let layouts = Arc::new(Layouts::default());
    let wire = cfg.spawn(mock_binary_path()).unwrap();
    let owner = wire.offer().execution_options[0].owner();
    let mut plan = select_plan(wire.offer(), owner, RestartMode::Disabled).unwrap();
    if cfg.request_mode {
        plan.limits.max_unconsumed_tokens = 1;
    }
    let n = cfg.export_slots.unwrap_or(64);
    let s = EngineSession::bind(
        wire,
        plan,
        &fabric,
        &layouts,
        None,
        &KvPoolSpec {
            every_page_slots: n,
            boundary_slots: n,
            handoff_slots: n,
            ..Default::default()
        },
    )
    .unwrap();
    (s, fabric, layouts)
}
fn runtime(cfg: MockConfig, width: u16) -> Box<dyn ReplicaRuntime> {
    let (s, f, l) = session(&cfg);
    if cfg.request_mode {
        assert!(s.cache.is_none() && s.kv_pool.is_none());
        Box::new(RequestReplica::new(s).unwrap())
    } else {
        Box::new(
            s.into_step(
                f,
                l,
                Box::new(DefaultPolicy {
                    spec_width: width,
                    ..Default::default()
                }),
                Default::default(),
            )
            .unwrap(),
        )
    }
}
fn until(r: &mut dyn ReplicaRuntime, done: impl Fn(&[Notice]) -> bool) -> Vec<Notice> {
    let mut v = vec![];
    let start = Instant::now();
    while !done(&v) {
        let state = r.poll(PollBudget::default(), &mut v);
        assert!(
            start.elapsed() < Duration::from_secs(5),
            "timed out {state:?} {:?} {v:?}",
            r.snapshot()
        );
        if state == PollState::Waiting {
            std::thread::yield_now()
        }
    }
    v
}
fn run(cfg: MockConfig, width: u16) -> (Trace, RequestOutcome, RequestUsage) {
    let mut r = runtime(cfg, width);
    let s = Arc::new(Sink::default());
    let a = admission(7, &s);
    let attempt = a.attempt;
    r.try_accept(Command::Admit(Box::new(a))).unwrap();
    let events = until(&mut *r, |v| {
        v.iter().any(|e| matches!(e, Notice::Retired(_)))
    });
    let mut terminals = events.iter().filter_map(|e| {
        if let Notice::Terminal {
            attempt: a,
            outcome,
            usage,
        } = e
        {
            assert_eq!(a, &attempt);
            Some((*outcome, *usage))
        } else {
            None
        }
    });
    let (outcome, usage) = terminals.next().unwrap();
    assert!(terminals.next().is_none());
    assert_eq!(r.snapshot().reservations, 0);
    (std::mem::take(&mut *s.trace.lock()), outcome, usage)
}
#[test]
fn dual_driver_trace_includes_scores_usage_stop_and_no_verify_suffix() {
    let expected = run(
        MockConfig {
            request_mode: true,
            ..script()
        },
        0,
    );
    assert_eq!(expected.0.tokens, [11, 22, 33]);
    assert_eq!(expected.0.finished, [FinishReason::Stop]);
    assert_eq!(expected.0.scores.len(), 3);
    assert_eq!(expected.1, RequestOutcome::Stop);
    assert_eq!(expected.2.generated_tokens, 3);
    for (fused, width, accepted) in [
        (false, 0, None),
        (true, 2, Some(1)),
        (false, 2, Some(1)),
        (false, 3, None),
    ] {
        assert_eq!(
            run(
                MockConfig {
                    fused,
                    accept_proposals: accepted,
                    ..script()
                },
                width
            ),
            expected
        );
    }
}
#[test]
fn internal_and_exported_storage_share_the_same_execution_trace() {
    let expected = run(
        MockConfig {
            request_mode: true,
            ..script()
        },
        0,
    );
    for request_mode in [true, false] {
        assert_eq!(
            run(
                MockConfig {
                    request_mode,
                    export_slots: Some(16),
                    ..script()
                },
                0
            ),
            expected
        )
    }
}
#[test]
fn independent_stream_credit_cancel_and_epoch_closure() {
    let mut r = runtime(
        MockConfig {
            request_mode: true,
            ..script()
        },
        0,
    );
    assert!(r.snapshot().step.is_none());
    let s = Arc::new(Sink::default());
    let other = Arc::new(Sink::default());
    let mut a = admission(1, &s);
    a.grant = ResourceGrant::Private { permit: 1 };
    let attempt = a.attempt;
    r.try_accept(Command::Admit(Box::new(a))).unwrap();
    r.try_accept(Command::Admit(Box::new(admission(2, &other))))
        .unwrap();
    until(&mut *r, |v| {
        v.iter()
            .any(|n| matches!(n,Notice::Retired(a) if a.request_id==2))
    });
    assert_eq!(r.snapshot().pressure.as_ref().unwrap().free_blocks, None);
    assert_eq!(s.trace.lock().tokens, [11]);
    assert_eq!(other.trace.lock().tokens, [11, 22, 33]);
    r.try_accept(Command::Consumed {
        attempt,
        retained: 1,
        committed: 1,
    })
    .unwrap();
    until(&mut *r, |v| {
        v.iter()
            .any(|n| matches!(n, Notice::Progress { produced: 2, .. }))
    });
    r.try_accept(Command::Cancel {
        attempt,
        reason: CancelReason::ClientDisconnected,
    })
    .unwrap();
    let v = until(&mut *r, |v| {
        v.iter().any(|n| matches!(n, Notice::Retired(_)))
    });
    assert_eq!(
        v.iter()
            .filter(|n| matches!(n, Notice::Terminal { .. }))
            .count(),
        1
    );
    assert_eq!(s.trace.lock().tokens, [11, 22]);
    assert_eq!(s.trace.lock().finished, [FinishReason::Abort]);
    let closed = Arc::new(Sink {
        closed: true,
        ..Default::default()
    });
    r.try_accept(Command::Admit(Box::new(admission(3, &closed))))
        .unwrap();
    until(&mut *r, |v| {
        v.iter().any(|n| matches!(n, Notice::Retired(_)))
    });
    assert_eq!(*closed.trace.lock(), Trace::default());
}
#[test]
fn cancel_before_publication_before_decision_and_racing_end() {
    for rounds in [0, 1, 3] {
        let mut r = runtime(
            MockConfig {
                request_mode: true,
                ..script()
            },
            0,
        );
        let sink = Arc::new(Sink::default());
        let mut a = admission(1, &sink);
        a.request.max_new_tokens = 1;
        let attempt = a.attempt;
        r.try_accept(Command::Admit(Box::new(a))).unwrap();
        let mut v = vec![];
        let start = Instant::now();
        for i in 0..rounds {
            loop {
                let state = r.poll(
                    PollBudget {
                        records: 1,
                        ..Default::default()
                    },
                    &mut v,
                );
                if i < 2 || !sink.trace.lock().tokens.is_empty() {
                    break;
                }
                assert!(start.elapsed() < Duration::from_secs(3), "{state:?}");
            }
        }
        r.try_accept(Command::Cancel {
            attempt,
            reason: CancelReason::ClientDisconnected,
        })
        .unwrap();
        until(&mut *r, |v| {
            v.iter().any(|n| matches!(n, Notice::Retired(_)))
        });
        assert_eq!(sink.trace.lock().finished, [FinishReason::Abort]);
    }
}
#[test]
fn stale_generation_loses_session_without_retirement() {
    let mut r = runtime(
        MockConfig {
            stale_result: true,
            ..script()
        },
        0,
    );
    let s = Arc::new(Sink::default());
    r.try_accept(Command::Admit(Box::new(admission(1, &s))))
        .unwrap();
    let v = until(&mut *r, |v| {
        v.iter().any(|e| matches!(e, Notice::Dead { .. }))
    });
    assert!(!v.iter().any(|e| matches!(e, Notice::Retired(_))));
    assert!(s.trace.lock().tokens.is_empty());
}
fn transfer(i: u64, op: TransferOp) -> TransferCommand {
    TransferCommand {
        ticket: Ticket(i),
        transfer_id: TransferId(1),
        op,
        has_manifest: true,
        src_grant_gen: 3,
        dst_grant_gen: 7,
        flags: 0,
        manifest_digest: [9; 32],
        stream_id: StreamId(1),
        ranges: vec![],
        opaque_handle: vec![],
        ext: vec![],
    }
}
#[test]
fn leased_transfer_failure_at_every_transition_and_cache_reset() {
    use TransferOp::*;
    let ops = [
        ReserveRead,
        ReserveWrite,
        Execute,
        Import,
        Activate,
        Release,
    ];
    for failed in ops.into_iter().chain([Abort]) {
        let mut r = runtime(
            MockConfig {
                request_mode: true,
                leased: true,
                fail_transfer: Some(failed),
                ..script()
            },
            0,
        );
        r.try_accept(Command::CacheSync(ipc::CacheSync {
            feed_incarnation: 1,
            after_sequence: 0,
            op: ipc::CacheSyncOp::RequestSnapshot,
            scope: "a".into(),
            ext: vec![],
        }))
        .unwrap();
        until(&mut *r, |v| {
            v.iter()
                .any(|e| matches!(e,Notice::Cache(c) if c.gap_reset))
        });
        for (idx, op) in ops.iter().enumerate() {
            let op = if failed == Abort && idx == 2 {
                Abort
            } else {
                *op
            };
            r.try_accept(Command::Transfer(transfer(idx as u64 + 1, op)))
                .unwrap();
            let v = until(&mut *r, |v| {
                v.iter().any(|e| matches!(e, Notice::Transfer(_)))
            });
            let result = v
                .iter()
                .find_map(|e| {
                    if let Notice::Transfer(t) = e {
                        Some(t)
                    } else {
                        None
                    }
                })
                .unwrap();
            if op == failed {
                assert_eq!(result.status, TransferStatus::Failed);
                break;
            }
            assert_eq!(result.status, TransferStatus::Ok);
        }
    }
}
#[test]
fn aux_completion_is_keyed_by_ticket_not_submission_order() {
    let (s, _, _) = session(&MockConfig {
        request_mode: true,
        reverse_aux: true,
        ..script()
    });
    let task_schema_id = s
        .client
        .extensions()
        .lookup(
            "vendor.mock",
            "media",
            ipc::ExtensionScope::Aux,
            ipc::ExtensionDirection::NodeToEngine,
        )
        .unwrap();
    let mut r: Box<dyn ReplicaRuntime> = Box::new(RequestReplica::new(s).unwrap());
    for i in 1..=2 {
        r.try_accept(Command::Aux(ipc::AuxSubmit {
            ticket: Ticket(i),
            task_schema_id,
            flags: 0,
            input_slices: vec![],
            output_grants: vec![],
            artifact_keys: vec![ipc::ArtifactKey {
                artifact_id: [i as u8; 16],
                content_digest: [1; 32],
                scope_digest: [2; 16],
                encoder_digest: [3; 16],
            }],
            dependencies: vec![],
            metadata: vec![],
            ext: vec![],
        }))
        .unwrap();
    }
    let v = until(&mut *r, |v| {
        v.iter().filter(|e| matches!(e, Notice::Aux(_))).count() == 2
    });
    let order: Vec<_> = v
        .iter()
        .filter_map(|n| {
            if let Notice::Aux(a) = n {
                Some(a.ticket.0)
            } else {
                None
            }
        })
        .collect();
    assert_eq!(order, [2, 1]);
    for e in v {
        if let Notice::Aux(d) = e {
            assert_eq!(d.items[0].artifact_id, [d.ticket.0 as u8; 16])
        }
    }
}
#[test]
fn rejects_wrong_grant_without_taking_publication() {
    let mut r = runtime(
        MockConfig {
            request_mode: true,
            ..script()
        },
        0,
    );
    let sink = Arc::new(Sink::default());
    let mut a = admission(3, &sink);
    a.role = ExecutionRole::Produce;
    let rejection = r.try_accept(Command::Admit(Box::new(a))).unwrap_err();
    assert_eq!(rejection.reason, RejectReason::Unsupported);
    assert!(matches!(rejection.command, Command::Admit(_)));
    assert_eq!(r.snapshot().reservations, 0);
    let attempt = AttemptId {
        request_id: 3,
        ..Default::default()
    };
    assert!(
        r.try_accept(Command::Cancel {
            attempt,
            reason: CancelReason::Error
        })
        .is_err()
    );
}

#[test]
fn two_rank_vmm_session_uses_one_gpu_budget() {
    let Ok(driver) = keel_cuda::Driver::load(None) else {
        return;
    };
    if driver.device_count().unwrap_or_default() == 0 {
        return;
    }
    let dev = keel_cuda::Device::open(&driver, 0).unwrap();
    let g = dev.shareable_granularity(false).unwrap();
    let cfg = MockConfig {
        ranks: 2,
        gpu_ordinals: vec![0, 0],
        has_boundary: false,
        has_handoff: false,
        ..Default::default()
    };
    let fabric = Fabric::new(Default::default()).unwrap();
    let layouts = Arc::new(Layouts::default());
    let mut spec = KvPoolSpec {
        every_page_slots: 0,
        backing: KvBacking::CudaDevice {
            gpu_direct_rdma: false,
        },
        ..Default::default()
    };
    spec.memory.kv_cap = Some(2 * g);
    let wire = cfg.spawn(mock_binary_path()).unwrap();
    let plan = select_plan(
        wire.offer(),
        ipc::SchedulerOwner::Step,
        RestartMode::Disabled,
    )
    .unwrap();
    let mut session = EngineSession::bind(wire, plan, &fabric, &layouts, None, &spec).unwrap();
    let pool = session.kv_pool.as_ref().unwrap();
    assert_eq!(u64::from(pool.every_page_slots()), g / cfg.slot_bytes);
    let id = pool.region_ids()[0];
    let ranks = layouts.ranks(id).unwrap();
    assert_eq!(ranks.len(), 2);
    for r in &ranks {
        assert!(matches!(&r.region,keel_transport::RegionRef::Local(region) if region.len()==g));
    }
    drop(ranks);
    session.client.shutdown(true).unwrap();
    drop(session);
    assert!(layouts.ranks(id).is_none());
}

#[derive(Default)]
struct Validator(Mutex<Vec<(u32, u32)>>);
impl Output for Validator {
    fn waits_for_feedback(&self) -> bool {
        true
    }
    fn append(&self, epoch: u32, tokens: &[u32]) -> bool {
        self.0.lock().extend(tokens.iter().map(|&t| (epoch, t)));
        true
    }
    fn finish(&self, _: u32, _: FinishReason) -> bool {
        true
    }
}
#[test]
fn native_retry_drains_then_restores_without_republishing_history() {
    let output = Arc::new(Validator::default());
    let mut a = admission(9, &Arc::new(Sink::default()));
    a.request.output = output.clone();
    let attempt = a.attempt;
    let mut unsupported = runtime(
        MockConfig {
            request_mode: true,
            ..script()
        },
        0,
    );
    assert_eq!(
        unsupported
            .try_accept(Command::Admit(Box::new(a.clone())))
            .unwrap_err()
            .reason,
        RejectReason::Unsupported
    );
    let mut r = runtime(
        MockConfig {
            request_mode: true,
            exact_resume: true,
            ..script()
        },
        0,
    );
    r.try_accept(Command::Admit(Box::new(a))).unwrap();
    let mut log = vec![];
    let start = Instant::now();
    while output.0.lock().len() < 2 {
        r.poll(
            PollBudget {
                records: 1,
                ..Default::default()
            },
            &mut log,
        );
        assert!(start.elapsed() < Duration::from_secs(3));
    }
    r.try_accept(Command::Feedback {
        attempt,
        feedback: keel_stream::Feedback::Retry {
            req: 9,
            from: 1,
            epoch: 1,
        },
    })
    .unwrap();
    until(&mut *r, |v| {
        v.iter()
            .any(|e| matches!(e,Notice::Progress{attempt:a,produced:3} if a.output_epoch==1))
    });
    let attempt = AttemptId {
        output_epoch: 1,
        ..attempt
    };
    loop {
        r.poll(PollBudget::default(), &mut log);
        if r.try_accept(Command::Feedback {
            attempt,
            feedback: keel_stream::Feedback::Done { req: 9 },
        })
        .is_ok()
        {
            break;
        }
        assert!(start.elapsed() < Duration::from_secs(4));
    }
    let v = until(&mut *r, |v| {
        v.iter()
            .any(|n| matches!(n,Notice::Retired(a) if *a==attempt))
    });
    assert!(
        v.iter()
            .any(|n| matches!(n,Notice::Terminal{usage,..} if usage.generated_tokens==3))
    );
    assert_eq!(*output.0.lock(), [(0, 11), (0, 22), (1, 22), (1, 33)]);
}
#[test]
fn strict_shape_has_inert_padding() {
    let mut cfg = script();
    cfg.shapes = vec![ipc::StepShape {
        mode: ipc::ExecMode::Prefill,
        member_count: 1,
        token_rows: 8,
        context_class: 16,
        spec_width: 0,
        variant: 4,
    }];
    let expected = run(script(), 0);
    assert_eq!(run(cfg, 0), expected);
}
#[test]
fn managed_copy_waits_for_receipts_and_rejects_stale_grants() {
    use TransferOp::*;
    let mut t = TransferCoordinator::default();
    let id = TransferId(1);
    assert!(t.begin(&transfer(100, Activate)).is_err());
    for (i, op) in [
        ReserveRead,
        ReserveWrite,
        Execute,
        Import,
        Activate,
        Release,
    ]
    .into_iter()
    .enumerate()
    {
        let mut cmd = transfer(i as u64 + 1, op);
        assert!(t.begin(&cmd).unwrap().is_none());
        let mut r = ipc::TransferResult {
            ticket: cmd.ticket,
            transfer_id: id,
            op,
            status: TransferStatus::Ok,
            grant_gen: 0,
            manifest_digest: cmd.manifest_digest,
            bytes_transferred: 0,
            opaque_handle: vec![],
            failure: None,
            ext: vec![],
        };
        assert!(t.complete(&r).is_err());
        r.grant_gen = if op == ReserveRead { 3 } else { 7 };
        t.complete(&r).unwrap();
        cmd.ticket = Ticket(101 + i as u64);
        assert_eq!(t.begin(&cmd).unwrap().unwrap().ticket, cmd.ticket);
        cmd.dst_grant_gen += 1;
        assert!(t.begin(&cmd).is_err());
    }
    assert_eq!(t.phase(id), Some(TransferPhase::Retired));
    assert!(t.acknowledge(id));
    assert!(!t.acknowledge(id));
}

#[test]
fn buffer_lease_is_exclusive_through_aux_done() {
    use std::os::fd::AsFd;
    let cfg = MockConfig {
        request_mode: true,
        ..script()
    };
    let wire = cfg.spawn(mock_binary_path()).unwrap();
    let plan = select_plan(
        wire.offer(),
        ipc::SchedulerOwner::Request,
        RestartMode::Disabled,
    )
    .unwrap();
    let (_map, fd) = ipc::SharedMapping::create(c"aux-test", 128).unwrap();
    let desc = ipc::AuxBufferAttach {
        buffer_id: ipc::BufferId(2),
        generation: 3,
        purpose: "staging".into(),
        byte_len: 128,
        access: ipc::AccessRights::READ_WRITE,
    };
    let f = Fabric::new(Default::default()).unwrap();
    assert!(
        f.import_host_exact(
            fd.as_fd().try_clone_to_owned().unwrap(),
            127,
            Default::default()
        )
        .is_err()
    );
    let s = EngineSession::bind_with_buffers(
        wire,
        plan,
        &f,
        &Arc::new(Layouts::default()),
        None,
        &KvPoolSpec::default(),
        &[(desc, Arc::new(fd))],
    )
    .unwrap();
    let schema = s
        .client
        .extensions()
        .lookup(
            "vendor.mock",
            "media",
            ipc::ExtensionScope::Aux,
            ipc::ExtensionDirection::NodeToEngine,
        )
        .unwrap();
    let mut r = RequestReplica::new(s).unwrap();
    let submit = |i, offset| {
        Command::Aux(ipc::AuxSubmit {
            ticket: Ticket(i),
            task_schema_id: schema,
            flags: 0,
            input_slices: vec![],
            output_grants: vec![ipc::BufferSlice {
                buffer_id: ipc::BufferId(2),
                generation: 3,
                offset,
                byte_len: 64,
            }],
            artifact_keys: vec![],
            dependencies: vec![],
            metadata: vec![],
            ext: vec![],
        })
    };
    r.try_accept(submit(1, 0)).unwrap();
    let conflict = r.try_accept(submit(2, 32)).unwrap_err();
    assert_eq!(conflict.reason, RejectReason::Busy);
    assert_eq!(
        r.try_accept(submit(3, 80)).unwrap_err().reason,
        RejectReason::Invalid
    );
    r.try_accept(Command::AuxCancel(ipc::AuxCancel {
        ticket: Ticket(1),
        reason: CancelReason::Drain,
    }))
    .unwrap();
    until(&mut r, |v| {
        v.iter()
            .any(|e| matches!(e,Notice::Aux(a) if a.ticket==Ticket(1)&&a.readers_released))
    });
    r.try_accept(conflict.command).unwrap();
    until(&mut r, |v| {
        v.iter()
            .any(|e| matches!(e,Notice::Aux(a) if a.ticket==Ticket(2)))
    });
}

#[test]
fn graceful_shutdown_drains_before_stopping_on_stable_fd() {
    use std::os::fd::AsRawFd;
    for request_mode in [true, false] {
        let mut r = runtime(
            MockConfig {
                request_mode,
                ..script()
            },
            0,
        );
        let fd = r.wait_fd().as_raw_fd();
        r.try_accept(Command::Shutdown).unwrap();
        assert!(!r.snapshot().ready);
        let events = until(&mut *r, |v| {
            v.iter()
                .any(|n| matches!(n, Notice::Lifecycle(Lifecycle::Stopped)))
        });
        assert!(matches!(
            events.first(),
            Some(Notice::Lifecycle(Lifecycle::Draining))
        ));
        assert_eq!(r.wait_fd().as_raw_fd(), fd);
    }
}

#[test]
fn interleaved_aux_and_text_share_one_wire_ticket_sequence() {
    let (s, fabric, layouts) = session(&script());
    let schema = s
        .client
        .extensions()
        .lookup(
            "vendor.mock",
            "media",
            ipc::ExtensionScope::Aux,
            ipc::ExtensionDirection::NodeToEngine,
        )
        .unwrap();
    let mut r = s
        .into_step(
            fabric,
            layouts,
            Box::new(DefaultPolicy::default()),
            Default::default(),
        )
        .unwrap();
    let sink = Arc::new(Sink::default());
    r.try_accept(Command::Admit(Box::new(admission(4, &sink))))
        .unwrap();
    for ticket in [1, 2] {
        r.try_accept(Command::Aux(ipc::AuxSubmit {
            ticket: Ticket(ticket),
            task_schema_id: schema,
            flags: 0,
            input_slices: vec![],
            output_grants: vec![],
            artifact_keys: vec![],
            dependencies: if ticket == 2 { vec![Ticket(1)] } else { vec![] },
            metadata: vec![],
            ext: vec![],
        }))
        .unwrap();
    }
    let notices = until(&mut r, |v| {
        v.iter().any(|n| matches!(n, Notice::Terminal { .. }))
            && v.iter().filter(|n| matches!(n, Notice::Aux(_))).count() == 2
    });
    let ids: Vec<_> = notices
        .iter()
        .filter_map(|n| match n {
            Notice::Aux(a) => Some(a.ticket.0),
            _ => None,
        })
        .collect();
    assert_eq!(ids, [1, 2]);
    assert_eq!(sink.trace.lock().tokens, [11, 22, 33]);
}

#[test]
fn request_rejects_cross_request_feedback_and_progresses_with_minimal_budget() {
    let mut r = runtime(
        MockConfig {
            request_mode: true,
            ..script()
        },
        0,
    );
    let sink = Arc::new(Sink::default());
    let a = admission(12, &sink);
    let attempt = a.attempt;
    r.try_accept(Command::Admit(Box::new(a))).unwrap();
    assert_eq!(
        r.try_accept(Command::Feedback {
            attempt,
            feedback: keel_stream::Feedback::Stop { req: 13, at: 0 },
        })
        .unwrap_err()
        .reason,
        RejectReason::Invalid
    );
    let deadline = Instant::now() + Duration::from_secs(3);
    let mut notices = vec![];
    while !notices.iter().any(|n| matches!(n, Notice::Retired(_))) {
        r.poll(
            PollBudget {
                records: 1,
                bytes: 1,
                elapsed: Duration::from_nanos(1),
            },
            &mut notices,
        );
        assert!(Instant::now() < deadline);
        std::thread::yield_now();
    }
    assert_eq!(sink.trace.lock().tokens, [11, 22, 33]);
}

#[test]
fn unrelated_connector_grant_does_not_delay_request_retirement() {
    let mut r = runtime(
        MockConfig {
            request_mode: true,
            leased: true,
            ..script()
        },
        0,
    );
    let mut reserve = transfer(1, TransferOp::ReserveRead);
    reserve.stream_id = StreamId(99);
    r.try_accept(Command::Transfer(reserve)).unwrap();
    until(&mut *r, |v| {
        v.iter().any(|e| matches!(e, Notice::Transfer(_)))
    });
    let sink = Arc::new(Sink::default());
    r.try_accept(Command::Admit(Box::new(admission(2, &sink))))
        .unwrap();
    until(&mut *r, |v| {
        v.iter().any(|e| matches!(e, Notice::Retired(_)))
    });
    assert_eq!(r.snapshot().reservations, 0);
    assert!(!r.is_quiescent());
    let mut abort = transfer(2, TransferOp::Abort);
    abort.stream_id = StreamId(99);
    r.try_accept(Command::Transfer(abort)).unwrap();
    until(&mut *r, |v| {
        v.iter().any(|e| matches!(e, Notice::Transfer(_)))
    });
    assert!(r.is_quiescent());
}

#[test]
fn oversized_native_retry_keeps_the_original_epoch_live() {
    let cfg = MockConfig {
        request_mode: true,
        exact_resume: true,
        ..script()
    };
    let wire = cfg.spawn(mock_binary_path()).unwrap();
    let mut plan = select_plan(
        wire.offer(),
        ipc::SchedulerOwner::Request,
        RestartMode::Disabled,
    )
    .unwrap();
    plan.limits.max_unconsumed_bytes = 320;
    let session = EngineSession::bind(
        wire,
        plan,
        &Fabric::new(Default::default()).unwrap(),
        &Arc::new(Layouts::default()),
        None,
        &KvPoolSpec::default(),
    )
    .unwrap();
    let mut r = RequestReplica::new(session).unwrap();
    let mut a = admission(31, &Arc::new(Sink::default()));
    a.request.output = Arc::new(Validator::default());
    let attempt = a.attempt;
    r.try_accept(Command::Admit(Box::new(a))).unwrap();
    until(&mut r, |v| {
        v.iter()
            .any(|n| matches!(n, Notice::Progress { produced: 3, .. }))
    });
    let rejected = r
        .try_accept(Command::Feedback {
            attempt,
            feedback: keel_stream::Feedback::Retry {
                req: 31,
                epoch: 1,
                from: 1,
            },
        })
        .unwrap_err();
    assert_eq!(rejected.reason, RejectReason::Invalid);
    let limit = Instant::now() + Duration::from_secs(3);
    while r
        .try_accept(Command::Feedback {
            attempt,
            feedback: keel_stream::Feedback::Done { req: 31 },
        })
        .is_err()
    {
        assert!(Instant::now() < limit);
        r.poll(PollBudget::default(), &mut Vec::new());
    }
    let events = until(&mut r, |v| {
        v.iter().any(|n| matches!(n, Notice::Retired(_)))
    });
    assert!(
        events
            .iter()
            .any(|n| matches!(n, Notice::Terminal {attempt: a, ..} if *a == attempt))
    );
}

fn held_request(leased: bool, timeout: Duration) -> (RequestReplica, AttemptId) {
    let cfg = MockConfig {
        request_mode: true,
        leased,
        ..script()
    };
    let mut spawn = ipc::SpawnConfig::new(mock_binary_path());
    spawn.args = vec!["--config-json".into(), serde_json::to_string(&cfg).unwrap()];
    spawn.client.control_timeout = timeout;
    let mut s = EngineSession::launch(
        spawn,
        ipc::SchedulerOwner::Request,
        RestartMode::Disabled,
        &Fabric::new(Default::default()).unwrap(),
        &Arc::new(Layouts::default()),
        None,
        &KvPoolSpec::default(),
    )
    .unwrap();
    keel_engine_mock::MockScenario {
        hold_completions: true,
        ..Default::default()
    }
    .apply(&mut s.client)
    .unwrap();
    let mut r = RequestReplica::new(s).unwrap();
    let a = admission(107, &Arc::new(Sink::default()));
    let attempt = a.attempt;
    r.try_accept(Command::Admit(Box::new(a))).unwrap();
    let mut out = vec![];
    r.poll(PollBudget::default(), &mut out);
    assert!(r.session().unwrap().client.has_pending_tickets());
    (r, attempt)
}

#[test]
fn native_private_loss_retires_the_request_once() {
    let (mut r, attempt) = held_request(false, Duration::from_secs(2));
    let pid = r.session().unwrap().client.child_id().unwrap();
    // SAFETY: only this session owns the still-unreaped mock process.
    assert_eq!(unsafe { libc::kill(pid as i32, libc::SIGKILL) }, 0);
    let mut out = until(&mut r, |notices| {
        notices
            .iter()
            .any(|v| matches!(v, Notice::Lifecycle(Lifecycle::Lost)))
    });
    assert_eq!(r.poll(PollBudget::default(), &mut out), PollState::Stopped);
    assert_eq!(r.snapshot().reservations, 0);
    assert_eq!(
        out.iter()
            .filter(|n| matches!(n,Notice::Terminal{attempt:a,..} if *a==attempt))
            .count(),
        1
    );
    assert_eq!(
        out.iter()
            .filter(|n| matches!(n,Notice::Retired(a) if *a==attempt))
            .count(),
        1
    );
}

#[test]
fn native_cancel_without_end_has_a_fixed_retirement_deadline() {
    let (mut r, attempt) = held_request(false, Duration::from_millis(400));
    let cancel = || Command::Cancel {
        attempt,
        reason: CancelReason::ClientDisconnected,
    };
    r.try_accept(cancel()).unwrap();
    let deadline = r
        .next_deadline()
        .expect("accepted cancel must schedule expiry");
    r.try_accept(cancel()).unwrap();
    assert_eq!(r.next_deadline(), Some(deadline));
    let events = until(&mut r, |v| {
        v.iter()
            .any(|n| matches!(n, Notice::Lifecycle(Lifecycle::Lost)))
    });
    assert!(Instant::now() >= deadline);
    assert!(
        events
            .iter()
            .any(|n| matches!(n, Notice::Retired(a) if *a==attempt))
    );
    assert_eq!(r.snapshot().reservations, 0);
    assert!(!r.snapshot().ready);
}

#[test]
fn native_leased_loss_never_fabricates_retirement() {
    let (mut r, attempt) = held_request(true, Duration::from_secs(2));
    r.try_accept(Command::Transfer(transfer(1, TransferOp::ReserveRead)))
        .unwrap();
    r.poll(PollBudget::default(), &mut vec![]);
    let pid = r.session().unwrap().client.child_id().unwrap();
    // SAFETY: only this session owns the still-unreaped mock process.
    assert_eq!(unsafe { libc::kill(pid as i32, libc::SIGKILL) }, 0);
    let out = until(&mut r, |notices| {
        notices
            .iter()
            .any(|v| matches!(v, Notice::Lifecycle(Lifecycle::Lost)))
    });
    assert!(!r.is_quiescent());
    assert!(!r.can_rebind());
    assert!(
        !out.iter()
            .any(|n| matches!(n,Notice::Retired(a) if *a==attempt))
    );
}
