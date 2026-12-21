mod common;
#[path = "common/parser.rs"]
mod parser;

use std::io;
use std::sync::{Arc, mpsc};
use std::task::{Wake, Waker};
use std::thread;
use std::time::{Duration, Instant};

use keel_multithread::Shutdown;
use keel_render::{
    FinishReason, OutputError, OutputEvent, OutputParser, OutputSpec, PublishMode, ToolChoiceSpec,
    ToolPayload, Usage, assemble,
};
use keel_runtime::sync::oneshot;
use keel_runtime::{Cx, Flow, LoopId, Registrar, Runtime, Source, timeout};
use keel_stream::{ChunkSink, Feedback, RequestId, StreamConfig, StreamEvent, StreamTable};

use common::{
    Collected, MODES, MockHost, Rng, drain, hold_boundary, observed, once, pool, setup, tool_spec,
    wait_idle,
};
use parser::*;

#[test]
fn randomized_interleaving_matches_one_pass() {
    let fixture = Fixture::synthetic();
    for threads in [1, 4] {
        let pool = pool(threads, None);
        let mut random = Rng::new(474 + threads as u64);
        for seed in 0..8 {
            let mut host = MockHost::new(&pool);
            let mut expected = Vec::new();
            for mode in MODES {
                for _ in 0..16 {
                    let mut spec = tool_spec(mode);
                    spec.starts_in_reasoning = random.below(2) == 0;
                    let mut script = Vec::new();
                    if spec.starts_in_reasoning {
                        script.extend(std::iter::repeat_n(BODY, random.below(8)));
                        script.push(END_THINK);
                    }
                    for _ in 0..random.below(60) {
                        script.extend_from_slice(match random.below(4) {
                            0 => &[BODY],
                            1 => &[WORLD],
                            2 => &[UTF8_START, UTF8_MIDDLE, UTF8_END],
                            _ => &[TRAILING],
                        });
                    }
                    if random.below(3) != 0 {
                        script.extend(call(
                            INVOKE,
                            if random.below(2) == 0 {
                                PARAM
                            } else {
                                PARAM_JSON
                            },
                        ));
                    }
                    let finish = if random.below(2) == 0 {
                        script.push(EOS);
                        FinishReason::Eos
                    } else {
                        FinishReason::Length
                    };
                    expected.push((finish, once(fixture.init(&spec, &[]), &script, finish)));
                    host.admit(
                        fixture.init(&spec, &[]),
                        StreamConfig {
                            min_tokens: 1 + random.below(24),
                            flush: Duration::from_micros(random.below(100) as u64),
                            first_token_immediate: random.below(2) == 0,
                            ..StreamConfig::default()
                        },
                        vec![script.into()],
                        finish,
                    );
                }
            }
            host.run(seed, 8);
            assert_eq!(host.feedback.len(), expected.len());
            assert!(
                host.feedback
                    .iter()
                    .all(|item| matches!(item, Feedback::Done { .. }))
            );
            for (req, (finish, expected)) in expected.into_iter().enumerate() {
                assert_eq!(observed(host.sink.take(req as u64), finish), expected);
            }
        }
    }
}

struct Notify(mpsc::Sender<()>);

impl Wake for Notify {
    fn wake(self: Arc<Self>) {
        let _ = self.0.send(());
    }
}

#[test]
fn changed_queue_wakes_once_per_wave_and_rearms_on_drain() {
    let fixture = Fixture::synthetic();
    let pool = pool(2, None);
    let mut table = StreamTable::new(&pool, pool.lane("output").unwrap());
    let (notify, wakes) = mpsc::channel();
    table.set_waker(Some(Waker::from(Arc::new(Notify(notify)))));
    wakes.try_recv().unwrap();
    let sink = Arc::new(Collected::default());
    let slots: Vec<_> = (0..128)
        .map(|id| {
            table.admit(
                id,
                fixture.init(&tool_spec(PublishMode::Incremental), &[]),
                StreamConfig {
                    min_tokens: 1,
                    ..StreamConfig::default()
                },
                sink.clone(),
            )
        })
        .collect();
    for wave in 1..=2 {
        for slot in &slots {
            assert!(slot.append(0, &[BODY]));
        }
        assert_eq!(wakes.try_iter().count(), 1);
        table.schedule();
        wait_idle(&pool);
        assert_eq!(sink.sends(), wave * slots.len());
    }

    // Only a wake drives the consumer. A lost edge would leave a producer
    // waiting for its output or a terminal slot waiting for feedback.
    let wait = Duration::from_secs(5);
    for id in 0..128 {
        sink.take(id);
    }
    thread::scope(|scope| {
        for (worker, group) in slots.chunks(32).enumerate() {
            let sink = &sink;
            scope.spawn(move || {
                for _ in 0..64 {
                    let deadline = Instant::now() + wait;
                    for slot in group {
                        assert!(slot.append(0, &[BODY]));
                    }
                    for i in 0..group.len() {
                        while sink.take((worker * 32 + i) as u64).is_empty() {
                            assert!(Instant::now() < deadline, "missing output");
                            thread::yield_now();
                        }
                    }
                }
                for slot in group {
                    assert!(slot.finish(0, FinishReason::Length));
                }
            });
        }
        while !table.is_empty() {
            wakes.recv_timeout(wait).expect("lost stream wake");
            table.schedule();
            table.drain_feedback(|item| assert!(matches!(item, Feedback::Done { .. })));
        }
    });
}

#[test]
fn replica_can_publish_before_owner_poll_and_resume_normal_batching() {
    let pool = pool(1, None);
    let (mut table, slot, sink) = setup(
        &pool,
        Fixture::synthetic().init(&tool_spec(PublishMode::Incremental), &[]),
        StreamConfig {
            min_tokens: 16,
            first_token_immediate: true,
            flush: Duration::from_secs(30),
            ..StreamConfig::default()
        },
    );
    assert!(!slot.append_from_replica(1, &[BODY], &[]));
    for token in [UTF8_START, UTF8_MIDDLE, UTF8_END] {
        assert!(slot.append_from_replica(0, &[token], &[]));
        wait_idle(&pool);
    }
    assert_eq!(sink.sends(), 1);
    assert!(slot.append_from_replica(0, &[BODY], &[]));
    table.schedule();
    wait_idle(&pool);
    assert_eq!(sink.sends(), 1);
    assert!(table.next_deadline().is_some());
    assert!(slot.append_from_replica(0, &[BODY; 15], &[]));
    table.schedule();
    wait_idle(&pool);
    assert_eq!(sink.sends(), 2);
}

#[test]
fn first_publication_skips_flush_delay_across_incomplete_utf8() {
    let pool = pool(1, None);
    let (mut table, slot, sink) = setup(
        &pool,
        Fixture::synthetic().init(&tool_spec(PublishMode::Incremental), &[]),
        StreamConfig {
            min_tokens: 16,
            first_token_immediate: true,
            flush: Duration::from_secs(30),
            ..StreamConfig::default()
        },
    );
    for token in [UTF8_START, UTF8_MIDDLE, UTF8_END] {
        assert!(slot.append(0, &[token]));
        table.schedule();
        wait_idle(&pool);
    }
    assert_eq!(sink.sends(), 1);
    assert!(slot.append(0, &[BODY]));
    table.schedule();
    wait_idle(&pool);
    assert_eq!(sink.sends(), 1);
    assert!(table.next_deadline().is_some());
    assert!(slot.append(0, &[BODY; 15]));
    table.schedule();
    wait_idle(&pool);
    assert_eq!(sink.sends(), 2);
}

#[test]
fn owner_is_woken_for_a_flush_after_appending_during_a_claim() {
    struct Gate {
        entered: mpsc::SyncSender<()>,
        release: parking_lot::Mutex<Option<mpsc::Receiver<()>>>,
    }

    impl ChunkSink for Gate {
        fn send(&self, _: RequestId, _: Vec<StreamEvent>) {
            if let Some(release) = self.release.lock().take() {
                self.entered.send(()).unwrap();
                release.recv_timeout(Duration::from_secs(5)).unwrap();
            }
        }
    }

    let fixture = Fixture::synthetic();
    let pool = pool(1, None);
    let mut table = StreamTable::new(&pool, pool.lane("output").unwrap());
    let (entered_tx, entered) = mpsc::sync_channel(1);
    let (release, release_rx) = mpsc::channel();
    let flush = Duration::from_secs(30);
    let slot = table.admit(
        7,
        fixture.init(&tool_spec(PublishMode::Incremental), &[]),
        StreamConfig {
            flush,
            ..StreamConfig::default()
        },
        Arc::new(Gate {
            entered: entered_tx,
            release: Some(release_rx).into(),
        }),
    );
    let (notify, wakes) = mpsc::channel();
    let wait = Duration::from_secs(5);
    table.set_waker(Some(Waker::from(Arc::new(Notify(notify)))));
    wakes.recv_timeout(wait).unwrap();

    assert!(slot.append(0, &[BODY]));
    wakes.recv_timeout(wait).unwrap();
    table.schedule();
    entered.recv_timeout(wait).unwrap();
    assert!(slot.append(0, &[WORLD]));
    assert_eq!(table.next_deadline(), None);
    assert_eq!(wakes.try_recv(), Err(mpsc::TryRecvError::Empty));

    let before_release = Instant::now();
    release.send(()).unwrap();
    wakes.recv_timeout(wait).unwrap();
    let deadline = table.next_deadline().unwrap();
    assert!(deadline >= before_release + flush);
    assert!(deadline <= Instant::now() + flush);

    assert!(slot.finish(0, FinishReason::Length));
    assert_eq!(wakes.try_recv(), Err(mpsc::TryRecvError::Empty));
    table.schedule();
    wakes.recv_timeout(wait).unwrap();
    assert_eq!(drain(&mut table, &pool), [Feedback::Done { req: 7 }]);
    assert_eq!(table.next_deadline(), None);
}

#[test]
fn runtime_source_drives_flush_then_receives_terminal_feedback() {
    struct NotifyOutput(parking_lot::Mutex<Option<oneshot::Sender<()>>>);

    impl ChunkSink for NotifyOutput {
        fn send(&self, _: RequestId, _: Vec<StreamEvent>) {
            if let Some(first) = self.0.lock().take() {
                let _ = first.send(());
            }
        }
    }

    struct Driver {
        table: StreamTable,
        attached: Option<oneshot::Sender<()>>,
        finished: Option<oneshot::Sender<(Feedback, bool)>>,
        timer_fired: bool,
    }

    impl Source for Driver {
        fn attach(&mut self, reg: &mut Registrar<'_>) -> io::Result<()> {
            self.table.set_waker(Some(reg.waker()));
            let _ = self.attached.take().unwrap().send(());
            Ok(())
        }

        fn drive(&mut self, cx: &mut Cx<'_>) -> Flow {
            self.timer_fired |= cx.expired();
            self.table.schedule();
            self.table.drain_feedback(|item| {
                let _ = self.finished.take().unwrap().send((item, self.timer_fired));
            });
            if self.finished.is_none() {
                return Flow::Done;
            }
            if let Some(at) = self.table.next_deadline() {
                cx.set_deadline(at);
            } else {
                cx.clear_deadline();
            }
            Flow::Idle
        }
    }

    let rt = Runtime::current_thread().unwrap();
    let fixture = Fixture::synthetic();
    let pool = pool(1, None);
    let (output_tx, output) = oneshot::channel();
    let (attached_tx, attached) = oneshot::channel();
    let (finished_tx, finished) = oneshot::channel();
    let main = LoopId(0);
    rt.block_on(main, async {
        let mut table = StreamTable::new(&pool, pool.lane("output").unwrap());
        let slot = table.admit(
            7,
            fixture.init(&tool_spec(PublishMode::Incremental), &[]),
            StreamConfig {
                flush: Duration::from_millis(100),
                first_token_immediate: false,
                ..StreamConfig::default()
            },
            Arc::new(NotifyOutput(Some(output_tx).into())),
        );
        rt.loop_handle(main).attach(Driver {
            table,
            attached: Some(attached_tx),
            finished: Some(finished_tx),
            timer_fired: false,
        });
        timeout(Duration::from_secs(5), async {
            attached.await.unwrap();
            assert!(slot.append(0, &[BODY]));
            output.await.unwrap();
            assert!(slot.finish(0, FinishReason::Length));
            assert_eq!(finished.await.unwrap(), (Feedback::Done { req: 7 }, true));
        })
        .await
        .unwrap();
    })
    .unwrap();
}

#[test]
fn atomic_retries_at_group_entry_with_or_without_an_earlier_batch() {
    let fixture = Fixture::synthetic();
    let spec = tool_spec(PublishMode::Atomic);
    let pool = pool(3, None);
    let body = [BODY, WORLD];
    let valid: Vec<_> = body
        .into_iter()
        .chain(call(INVOKE, PARAM_JSON))
        .chain([EOS])
        .collect();
    let entry = hold_boundary(fixture.init(&spec, &[]), &valid);
    assert!(entry >= body.len());

    for separate_batch in [false, true] {
        for (invocation, parameter, truncated) in [
            (UNKNOWN, PARAM, false),
            (INVOKE, BAD_JSON, false),
            (INVOKE, PARAM, true),
        ] {
            let mut call = call(invocation, parameter);
            if truncated {
                call.pop();
            }
            let invalid: Vec<_> = body.into_iter().chain(call).chain([EOS]).collect();
            let (mut table, slot, sink) = setup(
                &pool,
                fixture.init(&spec, &[]),
                StreamConfig {
                    min_tokens: 1,
                    ..StreamConfig::default()
                },
            );
            let split = if separate_batch { entry + 1 } else { 0 };
            if split != 0 {
                assert!(slot.append(0, &invalid[..split]));
                table.schedule();
                assert!(drain(&mut table, &pool).is_empty());
            }
            assert!(slot.append(0, &invalid[split..]));
            assert!(slot.finish(0, FinishReason::Eos));
            table.schedule();
            wait_idle(&pool);
            assert_eq!(slot.epoch(), 1);
            for _ in 0..4 {
                assert!(!slot.append(0, &[TRAILING]));
                assert!(!slot.finish(0, FinishReason::Length));
                table.schedule();
            }
            assert_eq!(
                drain(&mut table, &pool),
                [Feedback::Retry {
                    req: 7,
                    epoch: 1,
                    from: entry
                }]
            );
            let mut events = sink.take(7);
            assert_eq!(
                assemble(events.iter().filter_map(|event| match event {
                    StreamEvent::Output(output) => Some(output.clone()),
                    _ => None,
                })),
                [OutputEvent::Content("Hello world".into())],
            );
            assert!(slot.append(1, &valid[entry..]));
            assert!(slot.finish(1, FinishReason::Eos));
            table.schedule();
            assert_eq!(drain(&mut table, &pool), [Feedback::Done { req: 7 }]);
            events.extend(sink.take(7));
            assert_eq!(
                observed(events, FinishReason::Eos),
                once(fixture.init(&spec, &[]), &valid, FinishReason::Eos)
            );
            assert!(table.get(7).is_none());
            assert!(!slot.append(1, &[TRAILING]));
            table.schedule();
            assert!(sink.take(7).is_empty());
        }
    }
}

#[test]
fn atomic_failure_without_retries_publishes_only_scored_prefix() {
    let fixture = Fixture::synthetic();
    let pool = pool(1, None);
    let spec = tool_spec(PublishMode::Atomic);
    let mut tokens = vec![BODY];
    tokens.extend(call(UNKNOWN, PARAM));
    let entry = hold_boundary(fixture.init(&spec, &[]), &tokens);
    let scores = vec![
        Some(keel_stream::RawTokenLogprob {
            logprob: -0.2,
            top_logprobs: vec![],
        });
        tokens.len()
    ];
    for split in [0, entry + 1] {
        let (mut table, slot, sink) = setup(
            &pool,
            fixture.init(&spec, &[]),
            StreamConfig {
                min_tokens: 1,
                max_retries: 0,
                ..StreamConfig::default()
            },
        );
        if split > 0 {
            assert!(slot.append_with_logprobs(0, &tokens[..split], &scores[..split]));
            table.schedule();
            assert!(drain(&mut table, &pool).is_empty());
        }
        assert!(slot.append_with_logprobs(0, &tokens[split..], &scores[split..]));
        assert!(slot.finish(0, FinishReason::Eos));
        table.schedule();
        assert!(matches!(drain(&mut table, &pool).as_slice(),
            [Feedback::Fail { req: 7, error, .. }] if !error.internal));
        assert!(matches!(sink.take(7).as_slice(), [
            StreamEvent::Output(OutputEvent::Content(text)),
            StreamEvent::Logprobs(scores),
            StreamEvent::Error(_)
        ] if text == "Hello" && scores.len() == 1 && scores[0].token == "Hello"));
    }
}

#[test]
fn incremental_retries_from_the_last_published_batch() {
    let fixture = Fixture::synthetic();
    let spec = tool_spec(PublishMode::Incremental);
    let pool = pool(2, None);
    let valid: Vec<_> = [BODY, WORLD]
        .into_iter()
        .chain(call(INVOKE, PARAM_JSON))
        .chain([EOS])
        .collect();
    for (invalid, split) in [
        (call(UNKNOWN, PARAM), 4),
        (call(INVOKE, BAD_JSON), 5),
        (call(INVOKE, PARAM)[..4].to_vec(), 5),
    ] {
        let invalid: Vec<_> = [BODY, WORLD].into_iter().chain(invalid).collect();
        assert_eq!(&invalid[..split], &valid[..split]);
        let (mut table, slot, sink) = setup(
            &pool,
            fixture.init(&spec, &[]),
            StreamConfig {
                min_tokens: 1,
                ..StreamConfig::default()
            },
        );
        assert!(slot.append(0, &invalid[..split]));
        table.schedule();
        assert!(drain(&mut table, &pool).is_empty());

        assert!(slot.append(0, &invalid[split..]));
        assert!(slot.finish(0, FinishReason::Eos));
        table.schedule();
        let [
            Feedback::Retry {
                req: 7,
                epoch: 1,
                from,
            },
        ] = drain(&mut table, &pool)[..]
        else {
            panic!("expected one retry for the malformed tool group");
        };
        // The checkpoint follows holding(), including parsers whose incremental mode
        // has nothing to withhold.
        let mut oracle = fixture.init(&spec, &[]);
        let mut validated = 0;
        for (pos, &token) in valid[..split].iter().enumerate() {
            oracle
                .parser
                .push(token, oracle.detokenizer.push(token), &mut Vec::new())
                .unwrap();
            if !oracle.parser.holding() {
                validated = pos + 1;
            }
        }
        assert_eq!(from, validated);
        assert!(!slot.append(0, &[TRAILING]));
        assert!(slot.append(1, &valid[from..]));
        assert!(slot.finish(1, FinishReason::Eos));
        table.schedule();
        assert_eq!(drain(&mut table, &pool), [Feedback::Done { req: 7 }]);
        assert_eq!(
            observed(sink.take(7), FinishReason::Eos),
            once(fixture.init(&spec, &[]), &valid, FinishReason::Eos),
        );
    }
}

#[test]
fn producer_release_resolves_pending_retry_with_the_original_error() {
    let fixture = Fixture::synthetic();
    let pool = pool(1, None);
    for delivered in [false, true] {
        let (mut table, slot, sink) = setup(
            &pool,
            fixture.init(&OutputSpec::default(), &[]),
            StreamConfig::default(),
        );
        assert!(slot.append(0, &[END_THINK]));
        table.schedule();
        wait_idle(&pool);
        assert_eq!(slot.epoch(), 1);
        if delivered {
            assert_eq!(
                drain(&mut table, &pool),
                [Feedback::Retry {
                    req: 7,
                    epoch: 1,
                    from: 0
                }]
            );
        }
        assert!(!slot.finish(0, FinishReason::Eos));
        assert!(slot.finish_final(0, FinishReason::Eos));
        assert!(!slot.append(1, &[BODY]));
        table.schedule();
        let feedback = drain(&mut table, &pool);
        let [Feedback::Fail { req: 7, error, .. }] = feedback.as_slice() else {
            panic!("{feedback:?}")
        };
        assert_eq!(error.code, "unexpected_control");
        assert!(!error.internal);
        assert_eq!(sink.take(7), [StreamEvent::Error(error.clone())]);
        assert!(table.is_empty());
    }
}

#[test]
fn release_of_old_epoch_cannot_close_resumed_generation() {
    let fixture = Fixture::synthetic();
    let pool = pool(1, None);
    let (mut table, slot, sink) = setup(
        &pool,
        fixture.init(&OutputSpec::default(), &[]),
        StreamConfig::default(),
    );
    assert!(slot.append(0, &[END_THINK]));
    table.schedule();
    assert!(matches!(
        drain(&mut table, &pool).as_slice(),
        [Feedback::Retry { epoch: 1, .. }]
    ));
    assert!(slot.append(1, &[BODY]));
    assert!(!slot.finish_final(0, FinishReason::Length));
    assert!(slot.finish_final(1, FinishReason::Length));
    table.schedule();
    assert_eq!(drain(&mut table, &pool), [Feedback::Done { req: 7 }]);
    assert_eq!(
        observed(sink.take(7), FinishReason::Length).0,
        [OutputEvent::Content("Hello".into())]
    );
}

#[test]
fn closing_a_sealed_epoch_prevents_retry_after_owner_exit() {
    let fixture = Fixture::synthetic();
    let pool = pool(1, None);
    let mut spec = tool_spec(PublishMode::Atomic);
    spec.tool_choice = ToolChoiceSpec::Required;
    for cancel in [false, true] {
        let (mut table, slot, sink) =
            setup(&pool, fixture.init(&spec, &[]), StreamConfig::default());
        assert!(slot.finish(0, FinishReason::Eos));
        assert!(!slot.finish(0, FinishReason::Length));
        if cancel {
            assert!(slot.abort());
        } else {
            assert!(slot.finish_final(0, FinishReason::Eos));
        }
        table.schedule();
        let feedback = drain(&mut table, &pool);
        if cancel {
            assert_eq!(feedback, [Feedback::Done { req: 7 }]);
            assert!(observed(sink.take(7), FinishReason::Abort).0.is_empty());
        } else {
            assert!(
                matches!(feedback.as_slice(), [Feedback::Fail { req: 7, error, .. }] if error.code == "tool_choice_violation")
            );
        }
        assert!(table.is_empty());
    }
}

#[test]
fn owner_cancellation_and_replacement_preempt_undelivered_retry() {
    let fixture = Fixture::synthetic();
    let pool = pool(1, None);
    for retire in [true, false] {
        let (mut table, slot, sink) = setup(
            &pool,
            fixture.init(&OutputSpec::default(), &[]),
            StreamConfig::default(),
        );
        assert!(slot.append(0, &[END_THINK]));
        table.schedule();
        wait_idle(&pool);
        assert_eq!(slot.epoch(), 1);
        if retire {
            table.retire(7);
            assert!(drain(&mut table, &pool).is_empty());
            assert!(sink.take(7).is_empty());
        } else {
            assert!(slot.abort());
            table.schedule();
            assert_eq!(drain(&mut table, &pool), [Feedback::Done { req: 7 }]);
            assert!(observed(sink.take(7), FinishReason::Abort).0.is_empty());
        }
        assert!(table.is_empty());
        assert!(!slot.append(1, &[BODY]));
    }
}

#[test]
fn retry_budget_is_cumulative_and_published_content_is_never_repeated() {
    let fixture = Fixture::synthetic();
    let pool = pool(1, None);
    for mode in MODES {
        let mut spec = tool_spec(mode);
        spec.tool_choice = ToolChoiceSpec::Required;
        let (mut table, slot, sink) = setup(
            &pool,
            fixture.init(&spec, &[]),
            StreamConfig {
                min_tokens: 1,
                max_retries: 1,
                ..StreamConfig::default()
            },
        );
        assert!(slot.append(0, &[BODY]));
        table.schedule();
        assert!(drain(&mut table, &pool).is_empty());
        assert!(slot.finish(0, FinishReason::Eos));
        table.schedule();
        assert_eq!(
            drain(&mut table, &pool),
            [Feedback::Retry {
                req: 7,
                epoch: 1,
                from: 1
            }]
        );
        assert!(slot.append(1, &[WORLD]));
        table.schedule();
        assert!(drain(&mut table, &pool).is_empty());
        assert!(slot.finish(1, FinishReason::Eos));
        table.schedule();
        let feedback = drain(&mut table, &pool);
        let [Feedback::Fail { req: 7, error, .. }] = feedback.as_slice() else {
            panic!("unexpected feedback: {feedback:?}")
        };
        assert_eq!(error.code, "tool_choice_violation");
        assert_eq!(
            sink.take(7),
            [
                StreamEvent::Output(OutputEvent::Content("Hello".into())),
                StreamEvent::Output(OutputEvent::Content(" world".into())),
                StreamEvent::Error(error.clone()),
            ]
        );
        assert!(table.is_empty());
        assert!(!slot.append(slot.epoch(), &[TRAILING]));
        assert!(!slot.finish(slot.epoch(), FinishReason::Abort));
        table.schedule();
        assert!(sink.take(7).is_empty());
    }
}

#[test]
fn mock_host_regenerates_required_output_in_both_modes() {
    let fixture = Fixture::synthetic();
    let pool = pool(4, None);
    let mut host = MockHost::new(&pool);
    let mut expected = Vec::new();
    for mode in MODES {
        let mut spec = tool_spec(mode);
        spec.tool_choice = ToolChoiceSpec::Required;
        let initial: Arc<[u32]> = vec![BODY, WORLD].into();
        let valid: Arc<[u32]> = initial
            .iter()
            .copied()
            .chain(call(INVOKE, PARAM_JSON))
            .chain([EOS])
            .collect::<Vec<_>>()
            .into();
        expected.push(once(fixture.init(&spec, &[]), &valid, FinishReason::Eos));
        host.admit(
            fixture.init(&spec, &[]),
            StreamConfig::default(),
            vec![initial, valid],
            FinishReason::Eos,
        );
    }
    host.run(359, 16);
    for (req, expected) in expected.into_iter().enumerate() {
        let req = req as u64;
        assert!(
            host.feedback.iter().any(
                |item| matches!(item, Feedback::Retry { req: id, epoch: 1, .. } if *id == req)
            )
        );
        assert_eq!(observed(host.sink.take(req), FinishReason::Eos), expected);
    }
}

#[test]
fn malformed_control_is_an_internal_failure_in_both_modes() {
    let mut fixture = Fixture::synthetic();
    fixture.reasoning_end = BODY;
    let pool = pool(1, None);
    for mode in MODES {
        let init = fixture.init(&tool_spec(mode), &[]);
        let mut host = MockHost::new(&pool);
        let req = host.admit(
            init,
            StreamConfig::default(),
            vec![vec![BODY].into()],
            FinishReason::Eos,
        );
        host.run(8, 8);
        let [Feedback::Fail { req: 0, error, .. }] = host.feedback.as_slice() else {
            panic!("unexpected feedback: {:?}", host.feedback);
        };
        assert_eq!(error.code, "token_text_mismatch");
        assert!(error.internal);
        assert_eq!(host.sink.take(req), [StreamEvent::Error(error.clone())]);
    }
}

#[derive(Clone, Copy)]
enum Panicking {
    Push,
    Snapshot,
}

impl OutputParser for Panicking {
    fn diagnostic_codes(&self) -> &'static [&'static str] {
        if matches!(self, Self::Push) {
            panic!("diagnostic hook failed");
        }
        &[]
    }

    fn push(&mut self, _: u32, _: &str, _: &mut Vec<OutputEvent>) -> Result<(), OutputError> {
        panic!("model component bug");
    }
    fn finish(&mut self, _: FinishReason, _: &mut Vec<OutputEvent>) -> Result<(), OutputError> {
        Ok(())
    }
    fn snapshot(&self) -> Box<dyn OutputParser> {
        if matches!(self, Self::Snapshot) {
            panic!("model snapshot bug");
        }
        Box::new(*self)
    }
    fn holding(&self) -> bool {
        false
    }
    fn usage(&self) -> Usage {
        Usage::default()
    }
}

#[test]
fn a_panicking_parser_fails_the_request_instead_of_stalling_it() {
    let fixture = Fixture::synthetic();
    let pool = pool(1, None);
    let mut init = fixture.init(&tool_spec(PublishMode::Incremental), &[]);
    init.parser = Box::new(Panicking::Push);
    let mut host = MockHost::new(&pool);
    let req = host.admit(
        init,
        StreamConfig::default(),
        vec![vec![BODY].into()],
        FinishReason::Eos,
    );
    host.run(9, 0);
    let [
        Feedback::Fail {
            error,
            category: "other",
            ..
        },
    ] = host.feedback.as_slice()
    else {
        panic!("unexpected feedback: {:?}", host.feedback);
    };
    assert!(error.internal);
    assert_eq!(host.sink.take(req), [StreamEvent::Error(error.clone())]);
}

#[test]
fn initial_snapshot_panic_is_isolated_from_admission_and_other_requests() {
    let fixture = Fixture::synthetic();
    let pool = pool(1, None);
    let mut init = fixture.init(&OutputSpec::default(), &[]);
    init.parser = Box::new(Panicking::Snapshot);
    let (mut table, failed, sink) = setup(&pool, init, StreamConfig::default());
    let good = table.admit(
        8,
        fixture.init(&OutputSpec::default(), &[]),
        StreamConfig::default(),
        sink.clone(),
    );
    assert!(failed.append(0, &[BODY]));
    table.schedule();
    let feedback = drain(&mut table, &pool);
    assert!(
        matches!(feedback.as_slice(), [Feedback::Fail { req: 7, error, .. }] if error.internal && error.code == "parser_panic")
    );
    assert!(table.get(7).is_none());
    assert!(Arc::ptr_eq(table.get(8).unwrap(), &good));
    assert!(good.append(0, &[WORLD]));
    assert!(good.finish(0, FinishReason::Length));
    table.schedule();
    assert_eq!(drain(&mut table, &pool), [Feedback::Done { req: 8 }]);
    assert_eq!(
        observed(sink.take(8), FinishReason::Length).0,
        [OutputEvent::Content(" world".into())]
    );
}

#[test]
fn a_panicking_sink_fails_the_request_and_keeps_the_worker_available() {
    struct PanickingSink;

    impl ChunkSink for PanickingSink {
        fn send(&self, _: RequestId, _: Vec<StreamEvent>) {
            panic!("output sink bug");
        }
    }

    let fixture = Fixture::synthetic();
    let pool = pool(1, None);
    let mut table = StreamTable::new(&pool, pool.lane("output").unwrap());
    let failed = table.admit(
        7,
        fixture.init(&tool_spec(PublishMode::Incremental), &[]),
        StreamConfig::default(),
        Arc::new(PanickingSink),
    );
    assert!(failed.append(0, &[BODY]));
    table.schedule();
    wait_idle(&pool);

    let mut feedback = Vec::new();
    table.drain_feedback(|item| feedback.push(item));
    let [Feedback::Fail { req: 7, error, .. }] = feedback.as_slice() else {
        panic!("unexpected feedback: {feedback:?}");
    };
    assert_eq!(error.code, "output_sink_panic");
    assert!(error.internal);
    assert!(table.is_empty());

    let sink = Arc::new(Collected::default());
    let next = table.admit(
        8,
        fixture.init(&tool_spec(PublishMode::Incremental), &[]),
        StreamConfig::default(),
        sink.clone(),
    );
    assert!(next.append(0, &[BODY]));
    assert!(next.finish(0, FinishReason::Length));
    table.schedule();
    assert_eq!(drain(&mut table, &pool), [Feedback::Done { req: 8 }]);
    assert_eq!(
        observed(sink.take(8), FinishReason::Length),
        once(
            fixture.init(&tool_spec(PublishMode::Incremental), &[]),
            &[BODY],
            FinishReason::Length,
        )
    );
}

#[test]
fn cancelling_pool_before_stream_worker_starts_fails_the_request() {
    let fixture = Fixture::synthetic();
    let pool = pool(1, None);
    let lane = pool.lane("output").unwrap();
    let blocker_group = pool.group(&lane);
    let (started_tx, started_rx) = mpsc::sync_channel(1);
    let (release_tx, release_rx) = mpsc::channel();
    blocker_group
        .spawn(move || {
            started_tx.send(()).unwrap();
            release_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        })
        .detach();
    started_rx.recv_timeout(Duration::from_secs(5)).unwrap();

    let sink = Arc::new(Collected::default());
    let mut table = StreamTable::new(&pool, lane.clone());
    let slot = table.admit(
        7,
        fixture.init(&tool_spec(PublishMode::Incremental), &[]),
        StreamConfig::default(),
        sink.clone(),
    );
    assert!(slot.append(0, &[BODY]));
    table.schedule();

    let shutdown_pool = pool.clone();
    let shutdown = thread::spawn(move || shutdown_pool.shutdown(Shutdown::Cancel));
    let probe = pool.group(&lane);
    let deadline = Instant::now() + Duration::from_secs(5);
    while !probe.is_cancelled() {
        assert!(Instant::now() < deadline, "pool shutdown did not begin");
        thread::yield_now();
    }
    release_tx.send(()).unwrap();
    shutdown.join().unwrap();

    let mut feedback = Vec::new();
    table.drain_feedback(|item| feedback.push(item));
    let [Feedback::Fail { req: 7, error, .. }] = feedback.as_slice() else {
        panic!("unexpected feedback: {feedback:?}");
    };
    assert_eq!(error.code, "output_worker_stopped");
    assert!(error.internal);
    assert_eq!(sink.take(7), [StreamEvent::Error(error.clone())],);
    assert!(table.is_empty());
}

#[test]
fn content_stop_ends_at_its_matching_token_across_batches() {
    let fixture = Fixture::synthetic();
    let pool = pool(2, None);
    for mode in MODES {
        let mut spec = tool_spec(mode);
        spec.starts_in_reasoning = true;
        for separate_batch in [false, true] {
            let (mut table, slot, sink) = setup(
                &pool,
                fixture.init(&spec, &["STOP"]),
                StreamConfig {
                    min_tokens: 1,
                    ..StreamConfig::default()
                },
            );
            let prefix = [STOP_START, STOP_END, END_THINK, BODY, STOP_START];
            assert!(slot.append(0, &prefix));
            if separate_batch {
                table.schedule();
                assert!(drain(&mut table, &pool).is_empty());
            }
            assert!(slot.append(0, &[STOP_END, TRAILING, EOS]));
            assert!(slot.finish(0, FinishReason::Eos));
            table.schedule();
            assert_eq!(
                drain(&mut table, &pool),
                [
                    Feedback::Stop {
                        req: 7,
                        at: prefix.len() + 1
                    },
                    Feedback::Done { req: 7 },
                ]
            );
            let (output, usage) = observed(sink.take(7), FinishReason::Stop);
            assert_eq!(
                output,
                [
                    OutputEvent::Reasoning(" before STOP ignored".into()),
                    OutputEvent::Content("Hello before ".into()),
                ]
            );
            assert_eq!(usage.completion_tokens, prefix.len() + 1);
            assert!(!slot.append(0, &[TRAILING]));
        }

        let script: Vec<_> = [STOP_START, STOP_END, END_THINK, BODY]
            .into_iter()
            .chain(call(INVOKE, PARAM))
            .chain([EOS])
            .collect();
        let mut host = MockHost::new(&pool);
        let req = host.admit(
            fixture.init(&spec, &["STOP"]),
            StreamConfig::default(),
            vec![script.clone().into()],
            FinishReason::Eos,
        );
        host.run(9, 8);
        assert_eq!(host.feedback, [Feedback::Done { req }]);
        let expected = once(fixture.init(&spec, &[]), &script, FinishReason::Eos);
        assert_eq!(observed(host.sink.take(req), FinishReason::Eos), expected);
        assert!(
            matches!(&expected.0[2], OutputEvent::ToolCall { payload: ToolPayload::Function(args), .. } if args.contains("STOP"))
        );
    }
}

#[test]
fn abort_skips_unparsed_tokens_and_finish_drops_partial_utf8() {
    let fixture = Fixture::synthetic();
    let pool = pool(2, None);
    for mode in MODES {
        let mut spec = tool_spec(mode);
        spec.tool_choice = ToolChoiceSpec::Required;
        let mut host = MockHost::new(&pool);
        let req = host.admit(
            fixture.init(&spec, &[]),
            StreamConfig {
                min_tokens: 128,
                flush: Duration::MAX,
                first_token_immediate: false,
                ..StreamConfig::default()
            },
            vec![vec![BODY, BOS].into()],
            FinishReason::Abort,
        );
        host.run(20, 0);
        assert_eq!(host.feedback, [Feedback::Done { req }]);
        assert_eq!(
            observed(host.sink.take(req), FinishReason::Abort),
            (vec![], Usage::default())
        );

        let script = vec![BODY, UTF8_START, UTF8_MIDDLE];
        let req = host.admit(
            fixture.init(&spec, &[]),
            StreamConfig {
                min_tokens: 1,
                ..StreamConfig::default()
            },
            vec![script.into()],
            FinishReason::Length,
        );
        host.run(12, 0);
        let (output, _) = observed(host.sink.take(req), FinishReason::Length);
        assert_eq!(output, [OutputEvent::Content("Hello".into())]);
    }
}

#[test]
fn admit_duplicate_req_id_replaces_residual_slot_without_panicking() {
    let fixture = Fixture::synthetic();
    let pool = pool(1, None);
    let mut table = StreamTable::new(&pool, pool.lane("output").unwrap());

    let sink_old = Arc::new(Collected::default());
    let old_slot = table.admit(
        42,
        fixture.init(&tool_spec(PublishMode::Incremental), &[]),
        StreamConfig::default(),
        sink_old.clone(),
    );
    assert!(old_slot.finish(0, FinishReason::Abort));
    table.schedule();
    wait_idle(&pool);
    // Deliberately do NOT drain feedback yet: old slot is still present in `table`
    // with pending terminal feedback queued.
    assert_eq!(table.len(), 1);

    let sink_new = Arc::new(Collected::default());
    let new_slot = table.admit(
        42,
        fixture.init(&tool_spec(PublishMode::Incremental), &[]),
        StreamConfig::default(),
        sink_new.clone(),
    );
    assert_eq!(table.len(), 1);
    assert!(!old_slot.append(0, &[BODY]));

    // Draining feedback must discard the retired slot's stale Done and preserve the new slot.
    let mut stale = Vec::new();
    table.drain_feedback(|fb| stale.push(fb));
    assert!(stale.is_empty());
    assert_eq!(table.len(), 1);

    assert!(new_slot.append(0, &[BODY, WORLD]));
    assert!(new_slot.finish(0, FinishReason::Length));
    table.schedule();
    let feedback = drain(&mut table, &pool);
    assert_eq!(feedback, vec![Feedback::Done { req: 42 }]);
    assert!(table.is_empty());
    assert_eq!(
        observed(sink_new.take(42), FinishReason::Length),
        once(
            fixture.init(&tool_spec(PublishMode::Incremental), &[]),
            &[BODY, WORLD],
            FinishReason::Length,
        )
    );
}

#[test]
fn late_logprobs_do_not_escape_a_stop_across_unscored_prefixes() {
    let fixture = Fixture::synthetic();
    let pool = pool(1, None);
    let spec = tool_spec(PublishMode::Incremental);
    // The first token is withheld by the stop matcher or the model parser, respectively.
    for (prefix, scored, stop, expected) in [
        (WORLD, WORLD, " world trailing", " world"),
        (TAG, BODY, "Hello trailing", "<"),
    ] {
        let (mut table, slot, sink) = setup(
            &pool,
            fixture.init(&spec, &[stop]),
            StreamConfig {
                min_tokens: 1,
                ..StreamConfig::default()
            },
        );
        assert!(slot.append(0, &[prefix]));
        table.schedule();
        assert!(drain(&mut table, &pool).is_empty());
        let lp = Some(keel_stream::RawTokenLogprob {
            logprob: -0.5,
            top_logprobs: vec![],
        });
        assert!(slot.append_with_logprobs(0, &[scored, TRAILING], &[lp.clone(), lp]));
        table.schedule();
        assert_eq!(
            drain(&mut table, &pool),
            [Feedback::Stop { req: 7, at: 3 }, Feedback::Done { req: 7 }]
        );
        let events = sink.take(7);
        assert_eq!(
            events[0],
            StreamEvent::Output(OutputEvent::Content(expected.into()))
        );
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, StreamEvent::Logprobs(_))),
            "stop token leaked: {events:?}"
        );
    }
}

#[test]
fn retry_preserves_sparse_scores_and_absolute_stop_position() {
    let pool = pool(1, None);
    let fixture = Fixture::synthetic();
    let spec = tool_spec(PublishMode::Atomic);
    let (mut table, slot, sink) = setup(
        &pool,
        fixture.init(&spec, &[" world trailing"]),
        StreamConfig {
            min_tokens: 1,
            ..StreamConfig::default()
        },
    );
    let lp = |logprob| {
        Some(keel_stream::RawTokenLogprob {
            logprob,
            top_logprobs: vec![],
        })
    };
    assert!(slot.append(0, &[BODY]));
    assert!(slot.append_with_logprobs(0, &[WORLD], &[lp(-0.5)]));
    table.schedule();
    assert!(drain(&mut table, &pool).is_empty());

    assert!(slot.append_with_logprobs(0, &[BODY, END_THINK], &[lp(-1.0)]));
    table.schedule();
    assert_eq!(
        drain(&mut table, &pool),
        [Feedback::Retry {
            req: 7,
            epoch: 1,
            from: 2
        }]
    );

    assert!(slot.append_with_logprobs(1, &[BODY, WORLD, TRAILING], &[lp(-1.5), lp(-2.0)]));
    table.schedule();
    assert_eq!(
        drain(&mut table, &pool),
        [Feedback::Stop { req: 7, at: 5 }, Feedback::Done { req: 7 }]
    );
    let events = sink.take(7);
    let scores: Vec<_> = events
        .iter()
        .filter_map(|event| match event {
            StreamEvent::Logprobs(items) => Some(items),
            _ => None,
        })
        .flatten()
        .map(|item| (item.token.as_str(), item.logprob))
        .collect();
    assert_eq!(scores, [(" world", -0.5), ("Hello", -1.5)]);
}

#[test]
fn logprobs_flow_tracks_text_tokens_stop_truncation_and_retry() {
    use keel_stream::RawTokenLogprob;

    let fixture = Fixture::synthetic();
    let pool = pool(2, None);
    let mut spec = tool_spec(PublishMode::Incremental);
    spec.starts_in_reasoning = true;
    let (mut table, slot, sink) = setup(
        &pool,
        fixture.init(&spec, &["STOP"]),
        StreamConfig {
            min_tokens: 1,
            ..StreamConfig::default()
        },
    );

    let lp = |v: f32, alt: u32| RawTokenLogprob {
        logprob: v,
        top_logprobs: vec![(BODY, v), (alt, v - 1.0)],
    };

    // Reasoning token + </think> + content token BODY + STOP_START + STOP_END + TRAILING.
    let toks = [WORLD, END_THINK, BODY, STOP_START, STOP_END, TRAILING];
    let lps = vec![
        Some(lp(-0.1, WORLD)),
        Some(lp(-0.2, WORLD)),
        Some(lp(-0.3, WORLD)),
        Some(lp(-0.4, WORLD)),
        Some(lp(-0.5, WORLD)),
        Some(lp(-0.6, WORLD)),
    ];
    assert!(slot.append_with_logprobs(0, &toks, &lps));
    assert!(slot.finish(0, FinishReason::Eos));
    table.schedule();
    let _ = drain(&mut table, &pool);

    let events = sink.take(7);
    let collected_lps: Vec<_> = events
        .iter()
        .filter_map(|ev| match ev {
            StreamEvent::Logprobs(v) => Some(v.as_slice()),
            _ => None,
        })
        .flatten()
        .cloned()
        .collect();
    // Only content tokens before the stop sequence ("Hello" = BODY, " before " from STOP_START)
    // emit logprobs; THINK, END_THINK, STOP_END, and TRAILING are excluded.
    assert_eq!(collected_lps.len(), 2, "got {collected_lps:?}");
    assert_eq!(collected_lps[0].token, "Hello");
    assert_eq!(collected_lps[0].bytes, b"Hello");
    assert!((collected_lps[0].logprob - (-0.3)).abs() < 1e-6);
    assert_eq!(collected_lps[0].top_logprobs.len(), 2);
    assert_eq!(collected_lps[0].top_logprobs[0].token, "Hello");
    assert_eq!(collected_lps[0].top_logprobs[1].token, " world");
    assert!((collected_lps[1].logprob - (-0.4)).abs() < 1e-6);
}

#[test]
fn replacement_character_before_stop_preserves_only_its_own_score() {
    let fixture = Fixture::synthetic();
    let pool = pool(1, None);
    let score = |logprob| {
        Some(keel_stream::RawTokenLogprob {
            logprob,
            top_logprobs: vec![],
        })
    };
    for first in [None, score(-0.1)] {
        let (mut table, slot, sink) = setup(
            &pool,
            fixture.init(&OutputSpec::default(), &["Hello"]),
            StreamConfig::default(),
        );
        assert!(slot.append_with_logprobs(0, &[UTF8_START], std::slice::from_ref(&first)));
        table.schedule();
        assert!(drain(&mut table, &pool).is_empty());
        assert!(slot.append_with_logprobs(0, &[BODY], &[score(-0.2)]));
        assert!(slot.finish(0, FinishReason::Length));
        table.schedule();
        assert_eq!(
            drain(&mut table, &pool),
            [Feedback::Stop { req: 7, at: 2 }, Feedback::Done { req: 7 }]
        );
        let events = sink.take(7);
        assert_eq!(
            events[0],
            StreamEvent::Output(OutputEvent::Content("�".into()))
        );
        let scores: Vec<_> = events
            .iter()
            .filter_map(|ev| match ev {
                StreamEvent::Logprobs(v) => Some(v.iter().map(|s| s.logprob)),
                _ => None,
            })
            .flatten()
            .collect();
        assert_eq!(scores, first.iter().map(|s| s.logprob).collect::<Vec<_>>());
    }
}

#[test]
fn logprobs_exclude_held_tool_calls_and_multi_token_stop_suffixes() {
    use keel_stream::RawTokenLogprob;

    let fixture = Fixture::synthetic();
    let pool = pool(2, None);
    let lp = |v: f32| RawTokenLogprob {
        logprob: v,
        top_logprobs: vec![(BODY, v)],
    };

    // 1. Atomic (holding) and Incremental tool calls must not leak tool markup/parameter logprobs.
    for mode in MODES {
        let spec = tool_spec(mode);
        let (mut table, slot, sink) = setup(
            &pool,
            fixture.init(&spec, &[]),
            StreamConfig {
                min_tokens: 1,
                ..StreamConfig::default()
            },
        );
        let mut toks = vec![BODY, WORLD];
        toks.extend(call(INVOKE, PARAM_JSON));
        toks.push(EOS);
        let lps: Vec<_> = (0..toks.len())
            .map(|i| Some(lp(-0.1 * (i as f32 + 1.0))))
            .collect();
        assert!(slot.append_with_logprobs(0, &toks, &lps));
        assert!(slot.finish(0, FinishReason::Eos));
        table.schedule();
        assert_eq!(drain(&mut table, &pool), [Feedback::Done { req: 7 }]);

        let events = sink.take(7);
        assert!(
            matches!(&events[..], [
            StreamEvent::Output(OutputEvent::Content(text)),
            StreamEvent::Logprobs(_),
            StreamEvent::Output(_), ..
        ] if text == "Hello world"),
            "{mode:?}: {events:?}"
        );
        let collected_lps: Vec<_> = events
            .iter()
            .filter_map(|ev| match ev {
                StreamEvent::Logprobs(v) => Some(v.as_slice()),
                _ => None,
            })
            .flatten()
            .cloned()
            .collect();
        assert_eq!(
            collected_lps
                .iter()
                .map(|l| l.token.as_str())
                .collect::<Vec<_>>(),
            vec!["Hello", " world"],
            "mode {mode:?} leaked non-content logprobs: {collected_lps:?}"
        );
    }

    // 2. Multi-token stop sequence (" world trailing"): WORLD is entirely buffered by StopMatcher
    //    and discarded when TRAILING completes the stop sequence.
    {
        let spec = tool_spec(PublishMode::Incremental);
        let (mut table, slot, sink) = setup(
            &pool,
            fixture.init(&spec, &[" world trailing"]),
            StreamConfig {
                min_tokens: 1,
                ..StreamConfig::default()
            },
        );
        let toks = [BODY, WORLD, TRAILING, EOS];
        let lps = vec![
            Some(lp(-0.1)),
            Some(lp(-0.2)),
            Some(lp(-0.3)),
            Some(lp(-0.4)),
        ];
        assert!(slot.append_with_logprobs(0, &toks, &lps));
        assert!(slot.finish(0, FinishReason::Eos));
        table.schedule();
        assert_eq!(
            drain(&mut table, &pool),
            [Feedback::Stop { req: 7, at: 3 }, Feedback::Done { req: 7 }]
        );

        let events = sink.take(7);
        let collected_lps: Vec<_> = events
            .iter()
            .filter_map(|ev| match ev {
                StreamEvent::Logprobs(v) => Some(v.as_slice()),
                _ => None,
            })
            .flatten()
            .cloned()
            .collect();
        assert_eq!(
            collected_lps
                .iter()
                .map(|l| l.token.as_str())
                .collect::<Vec<_>>(),
            vec!["Hello"],
            "multi-token stop suffix leaked logprobs: {collected_lps:?}"
        );
    }

    // 3. False-alarm stop prefix (" world trailing" vs actual " worldHello"): held WORLD logprob
    //    is released in order once the stop prefix fails to match.
    {
        let spec = tool_spec(PublishMode::Incremental);
        let (mut table, slot, sink) = setup(
            &pool,
            fixture.init(&spec, &[" world trailing"]),
            StreamConfig {
                min_tokens: 1,
                ..StreamConfig::default()
            },
        );
        let toks = [WORLD, BODY, EOS];
        let lps = vec![Some(lp(-0.2)), Some(lp(-0.3)), Some(lp(-0.4))];
        assert!(slot.append_with_logprobs(0, &toks, &lps));
        assert!(slot.finish(0, FinishReason::Eos));
        table.schedule();
        assert_eq!(drain(&mut table, &pool), [Feedback::Done { req: 7 }]);

        let events = sink.take(7);
        let collected_lps: Vec<_> = events
            .iter()
            .filter_map(|ev| match ev {
                StreamEvent::Logprobs(v) => Some(v.as_slice()),
                _ => None,
            })
            .flatten()
            .cloned()
            .collect();
        assert_eq!(
            collected_lps
                .iter()
                .map(|l| l.token.as_str())
                .collect::<Vec<_>>(),
            vec![" world", "Hello"],
            "false-alarm stop prefix lost logprobs: {collected_lps:?}"
        );
    }
}

#[test]
fn sink_panic_during_complete_does_not_emit_done_or_stop() {
    struct PanicOnFinishSink;

    impl ChunkSink for PanicOnFinishSink {
        fn send(&self, _: RequestId, events: Vec<StreamEvent>) {
            if events.iter().any(|ev| matches!(ev, StreamEvent::Finish(_))) {
                panic!("sink panicked on terminal publish");
            }
        }
    }

    let fixture = Fixture::synthetic();
    let pool = pool(1, None);
    let mut table = StreamTable::new(&pool, pool.lane("output").unwrap());
    let slot = table.admit(
        7,
        fixture.init(&tool_spec(PublishMode::Incremental), &[]),
        StreamConfig {
            min_tokens: 1,
            ..StreamConfig::default()
        },
        Arc::new(PanicOnFinishSink),
    );
    assert!(slot.append(0, &[BODY]));
    assert!(slot.finish(0, FinishReason::Eos));
    table.schedule();

    let feedback = drain(&mut table, &pool);
    assert_eq!(feedback.len(), 1, "expected only Fail, got {feedback:?}");
    let [Feedback::Fail { req: 7, error, .. }] = feedback.as_slice() else {
        panic!("unexpected feedback: {feedback:?}");
    };
    assert_eq!(error.code, "output_sink_panic");
    assert!(error.internal);
    assert!(table.is_empty());
}

/// Isolate owner-loop bookkeeping from parsing and worker scheduling costs.
#[test]
#[ignore = "release CPU microbenchmark"]
fn stream_schedule_cost() {
    let fixture = Fixture::synthetic();
    let pool = pool(1, None);
    let lane = pool.lane("output").unwrap();
    let sink = Arc::new(Collected::default());
    let config = StreamConfig {
        min_tokens: usize::MAX,
        flush: Duration::from_secs(3600),
        first_token_immediate: false,
        ..StreamConfig::default()
    };
    for n in [1, 64, 1024, 4096] {
        let mut table = StreamTable::new(&pool, lane.clone());
        let slots = (0..n)
            .map(|req| {
                table.admit(
                    req,
                    fixture.init(&OutputSpec::default(), &[]),
                    config,
                    sink.clone(),
                )
            })
            .collect::<Vec<_>>();
        for (state, pending) in [("idle", 0), ("one", 1), ("all", n)] {
            let start = Instant::now();
            for slot in slots.iter().take(pending as usize) {
                assert!(slot.append(0, &[BODY]));
            }
            table.schedule();
            assert_eq!(table.next_deadline().is_some(), pending > 0);
            let first = start.elapsed();
            let iters = (100_000 / n).max(32);
            let mut samples = Vec::new();
            for i in 0..27 {
                let start = Instant::now();
                for _ in 0..iters {
                    table.schedule();
                    std::hint::black_box(table.next_deadline());
                }
                if i >= 2 {
                    samples.push(start.elapsed().as_nanos() / iters as u128);
                }
            }
            samples.sort_unstable();
            println!(
                "streams={n} pending={state} append_and_schedule_ns={} steady_ns_p50={} steady_ns_p96={}",
                first.as_nanos(),
                samples[12],
                samples[23],
            );
        }
    }
}

#[test]
fn sparse_flush_survives_compaction_replacement_and_threshold_dispatch() {
    let fixture = Fixture::synthetic();
    let pool = pool(1, None);
    let mut table = StreamTable::new(&pool, pool.lane("output").unwrap());
    let sink = Arc::new(Collected::default());
    let config = StreamConfig {
        min_tokens: 2,
        first_token_immediate: false,
        flush: Duration::from_secs(60),
        ..StreamConfig::default()
    };
    let init = || fixture.init(&OutputSpec::default(), &[]);
    for req in 0..193 {
        table.admit(req, init(), config, sink.clone());
    }
    let old = table.get(128).unwrap().clone();
    assert!(old.append(0, &[BODY]));
    let deadline = table.next_deadline().unwrap();
    table.schedule();
    table.retire(0);
    assert_eq!(table.next_deadline(), Some(deadline));

    // Replace a slot with both a queued threshold crossing and an armed timer.
    assert!(old.append(0, &[WORLD]));
    let fresh = table.admit(128, init(), config, sink.clone());
    assert_eq!(table.next_deadline(), None);
    assert!(!old.append(0, &[BODY]));
    assert!(fresh.append(0, &[BODY]));
    table.schedule();
    assert!(table.next_deadline().is_some());
    assert!(fresh.append(0, &[WORLD]));
    table.schedule();
    wait_idle(&pool);
    assert_eq!(table.next_deadline(), None);
    assert_eq!(sink.sends(), 1);

    // A new immediate first token bypasses the otherwise distant flush time.
    let immediate = table.admit(51, init(), StreamConfig::default(), sink.clone());
    assert!(immediate.append(0, &[BODY]));
    table.schedule();
    wait_idle(&pool);
    assert_eq!(sink.sends(), 2);
    table.clear();
    assert_eq!(table.next_deadline(), None);
}

#[test]
fn sparse_flush_fires_without_further_input() {
    let fixture = Fixture::synthetic();
    let pool = pool(1, None);
    let mut table = StreamTable::new(&pool, pool.lane("output").unwrap());
    let sink = Arc::new(Collected::default());
    for req in 0..129 {
        table.admit(
            req,
            fixture.init(&OutputSpec::default(), &[]),
            StreamConfig {
                first_token_immediate: false,
                flush: Duration::from_millis(5),
                ..StreamConfig::default()
            },
            sink.clone(),
        );
    }
    assert!(table.get(128).unwrap().append(0, &[BODY]));
    table.schedule();
    if let Some(at) = table.next_deadline() {
        thread::sleep(at.saturating_duration_since(Instant::now()));
    }
    table.schedule();
    wait_idle(&pool);
    assert_eq!(sink.sends(), 1);
    assert_eq!(table.next_deadline(), None);
}

#[test]
fn rotating_sparse_batches_keep_the_minimum_across_blocks() {
    let fixture = Fixture::synthetic();
    let pool = pool(1, None);
    let mut table = StreamTable::new(&pool, pool.lane("output").unwrap());
    let sink = Arc::new(Collected::default());
    let mut admitted = Vec::new();
    for req in 0..257 {
        admitted.push(table.admit(
            req,
            fixture.init(&OutputSpec::default(), &[]),
            StreamConfig {
                first_token_immediate: false,
                flush: Duration::from_secs(600 - req),
                ..StreamConfig::default()
            },
            sink.clone(),
        ));
    }
    for _ in 0..130 {
        table.schedule();
    }
    for req in [0, 128, 256, 63, 129] {
        assert!(admitted[req].append(0, &[BODY]));
    }
    let earliest = table.next_deadline().unwrap();
    table.schedule();
    assert_eq!(table.next_deadline(), Some(earliest));
    table.retire(256);
    let later = table.next_deadline().unwrap();
    assert!(later > earliest);
    for (i, slot) in admitted.iter().take(256).enumerate() {
        if !matches!(i, 0 | 128 | 63 | 129) {
            assert!(slot.append(0, &[BODY]));
        }
    }
    let dense = table.next_deadline().unwrap();
    table.schedule();
    assert!(dense < later);
    assert_eq!(table.next_deadline(), Some(dense));
    assert_eq!(sink.sends(), 0);
}
