use std::future::{Future, pending, poll_fn};
use std::pin::Pin;
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Barrier, Mutex, mpsc};
use std::task::{Context, Poll, Wake, Waker};
use std::thread;
use std::time::{Duration, Instant};

use keel_runtime::sync::oneshot;
use keel_runtime::{
    BlockingConfig, JoinError, Local, LoopConfig, LoopId, Runtime, TaskKind, TaskOpts,
    assert_may_block, loop_handle, on_loop, spawn_blocking, spawn_local,
};

const MAIN: LoopId = LoopId(0);
const WAIT: Duration = Duration::from_secs(5);

#[test]
fn current_loop_reentry_and_local_wakeup() {
    let rt = Runtime::current_thread().unwrap();
    let h = rt.loop_handle(MAIN);
    let (send, receive) = oneshot::channel();
    h.post(move |local| {
        assert_eq!(local.id(), MAIN);
        assert!(on_loop());
        local.spawn_local(async move { send.send(25).unwrap() });
    });
    let mut value = 0;
    rt.block_on(MAIN, async { value += receive.await.unwrap() })
        .unwrap();
    rt.block_on(MAIN, async {
        value += spawn_local(async { 17 }).await.unwrap()
    })
    .unwrap();
    assert_eq!(value, 42);
    assert!(!on_loop());
    let other_rt = rt.clone();
    assert_eq!(
        thread::spawn(move || other_rt.block_on(MAIN, async {}).unwrap_err().kind())
            .join()
            .unwrap(),
        std::io::ErrorKind::InvalidInput
    );
    let stats = &rt.stats().loops[0];
    assert!(stats.rounds >= 2);
    assert!(stats.entries >= 4);
    assert!(stats.tasks["task"].entries >= 3);
}

struct TrackDrop(Arc<AtomicUsize>);

impl Drop for TrackDrop {
    fn drop(&mut self) {
        self.0.fetch_add(1, Relaxed);
    }
}

#[test]
fn abort_detach_late_wake_and_await_across_threads() {
    let rt = Runtime::builder()
        .add_loop(LoopConfig::thread("worker"))
        .add_loop(LoopConfig::current("caller"))
        .build()
        .unwrap();
    let worker = rt.loop_handle(MAIN);
    let (tx, rx) = mpsc::sync_channel(1);
    let dropped = Arc::new(AtomicUsize::new(0));
    let track = TrackDrop(dropped.clone());
    let join = worker.spawn(async move {
        let _track = track;
        let mut tx = Some(tx);
        poll_fn(move |cx| {
            if let Some(tx) = tx.take() {
                tx.send(cx.waker().clone()).unwrap();
            }
            Poll::<()>::Pending
        })
        .await;
    });
    let late = rx.recv_timeout(WAIT).unwrap();
    join.abort();
    assert_eq!(
        rt.block_on(LoopId(1), join).unwrap(),
        Err(JoinError::Cancelled)
    );
    assert_eq!(dropped.load(Relaxed), 1);
    let late_waker = thread::spawn(move || {
        for _ in 0..1024 {
            late.wake_by_ref();
        }
        late
    })
    .join()
    .unwrap();

    let (tx, rx) = oneshot::channel();
    let join = worker.spawn(async move { tx.send(123).unwrap() });
    drop(join);
    assert_eq!(rt.block_on(LoopId(1), rx).unwrap(), Ok(123));
    rt.shutdown();
    late_waker.wake();

    assert_eq!(
        rt.block_on(LoopId(1), pending::<()>()).unwrap_err().kind(),
        std::io::ErrorKind::BrokenPipe
    );
}

#[test]
fn join_completion_races_poll_replacement_detach_and_abort() {
    struct Unpark(thread::Thread);

    impl Wake for Unpark {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }
    }

    fn jitter(value: u64) {
        for _ in 0..value % 64 {
            std::hint::spin_loop();
        }
        if value & 64 != 0 {
            thread::yield_now();
        }
    }

    let rt = Runtime::builder()
        .add_loop(LoopConfig::thread("join-race"))
        .build()
        .unwrap();
    let lp = rt.loop_handle(MAIN);
    let observer = Waker::from(Arc::new(Unpark(thread::current())));
    for seed in 0_u64..256 {
        let random = (seed + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let (release, blocked) = oneshot::channel();
        let (started, entered) = mpsc::sync_channel(1);
        let drops = Arc::new(AtomicUsize::new(0));
        let payload = TrackDrop(drops.clone());
        let mut join = lp.spawn(async move {
            started.send(()).unwrap();
            blocked.await.unwrap();
            payload
        });
        entered.recv_timeout(WAIT).unwrap();
        if seed & 4 == 0 {
            assert!(
                Pin::new(&mut join)
                    .poll(&mut Context::from_waker(Waker::noop()))
                    .is_pending()
            );
        }
        let barrier = Barrier::new(2);
        thread::scope(|scope| {
            let start = &barrier;
            scope.spawn(move || {
                start.wait();
                jitter(random >> 17);
                let _ = release.send(());
            });
            barrier.wait();
            jitter(random >> 37);
            let abort = seed & 1 != 0;
            if abort {
                join.abort();
            }
            if seed & 2 != 0 {
                if seed & 8 == 0 {
                    // Race replacement of the published waiter with completion
                    // before dropping an unread result.
                    drop(Pin::new(&mut join).poll(&mut Context::from_waker(&observer)));
                }
                drop(join);
            } else {
                let deadline = Instant::now() + WAIT;
                let mut cx = Context::from_waker(&observer);
                loop {
                    match Pin::new(&mut join).poll(&mut cx) {
                        Poll::Ready(Ok(output)) => {
                            assert_eq!(drops.load(Relaxed), 0, "seed {seed}");
                            drop(output);
                            break;
                        }
                        Poll::Ready(Err(error)) => {
                            assert!(abort, "seed {seed}: {error}");
                            assert_eq!(error, JoinError::Cancelled, "seed {seed}");
                            break;
                        }
                        Poll::Pending => {
                            let left = deadline.saturating_duration_since(Instant::now());
                            assert!(!left.is_zero(), "join did not wake, seed {seed}");
                            thread::park_timeout(left);
                            assert!(Instant::now() < deadline, "join did not wake, seed {seed}");
                        }
                    }
                }
            }
        });
        let (ack, complete) = mpsc::sync_channel(1);
        lp.post(move |_| ack.send(()).unwrap());
        complete.recv_timeout(WAIT).unwrap();
        assert_eq!(drops.load(Relaxed), 1, "seed {seed}");
    }
}

#[test]
fn non_send_factory_and_destructor_run_on_target() {
    struct ThreadDrop {
        _not_send: Rc<()>,
        owner: thread::ThreadId,
        dropped: mpsc::Sender<thread::ThreadId>,
    }
    impl Drop for ThreadDrop {
        fn drop(&mut self) {
            let current = thread::current().id();
            assert_eq!(self.owner, current);
            self.dropped.send(current).unwrap();
        }
    }

    let rt = Runtime::builder()
        .add_loop(LoopConfig::thread("factory"))
        .build()
        .unwrap();
    let (made, created) = mpsc::channel();
    let (send, dropped) = mpsc::channel();
    let join = rt.loop_handle(MAIN).spawn_local(move || {
        let owner = thread::current().id();
        let track = ThreadDrop {
            _not_send: Rc::new(()),
            owner,
            dropped: send,
        };
        async move {
            let _track = track;
            made.send(owner).unwrap();
            pending::<()>().await;
        }
    });
    let owner = created.recv_timeout(WAIT).unwrap();
    assert_ne!(owner, thread::current().id());
    rt.shutdown();
    assert!(join.is_finished());
    assert_eq!(dropped.recv_timeout(WAIT).unwrap(), owner);
}

#[test]
fn final_runtime_drop_stops_threads_even_with_loop_handles() {
    let rt = Runtime::builder()
        .add_loop(LoopConfig::thread("finalize"))
        .build()
        .unwrap();
    let h = rt.loop_handle(MAIN);
    let other = rt.clone();
    drop(rt);
    let (tx, rx) = mpsc::channel();
    h.post(move |_| tx.send(()).unwrap());
    rx.recv_timeout(WAIT).unwrap();
    drop(other);
    assert!(h.spawn(async {}).is_finished());
}

#[test]
fn cross_thread_shutdown_defers_current_task_drop_to_owner() {
    let rt = Runtime::current_thread().unwrap();
    let (ready, entered) = mpsc::channel();
    let (resume, resumed) = mpsc::channel();
    let dropped = Arc::new(AtomicUsize::new(0));
    let owner = rt.clone();
    let drop_count = dropped.clone();
    let owner = thread::spawn(move || {
        let (tx, rx) = oneshot::channel();
        owner
            .block_on(MAIN, async move {
                spawn_local(async move {
                    let _rc = Rc::new(());
                    let _drop = TrackDrop(drop_count);
                    tx.send(()).unwrap();
                    pending::<()>().await;
                });
                rx.await.unwrap();
            })
            .unwrap();
        ready.send(()).unwrap();
        resumed.recv_timeout(WAIT).unwrap();
        // The bound thread's TLS destructor is responsible for this state.
    });
    entered.recv_timeout(WAIT).unwrap();
    rt.shutdown();
    assert_eq!(dropped.load(Relaxed), 0);
    assert!(rt.loop_handle(MAIN).spawn(async {}).is_finished());
    resume.send(()).unwrap();
    owner.join().unwrap();
    assert_eq!(dropped.load(Relaxed), 1);
}

#[test]
fn future_panics_and_guard_are_isolated() {
    let reports = Arc::new(Mutex::new(Vec::new()));
    let report_sink = reports.clone();
    let warnings = Arc::new(AtomicUsize::new(0));
    let warning_sink = warnings.clone();
    let rt = Runtime::builder()
        .add_loop(LoopConfig::current("guard-test"))
        .on_panic(move |report| {
            report_sink.lock().unwrap().push((
                report.kind,
                report.task.to_owned(),
                report.message.to_owned(),
            ))
        })
        .on_warning(move |warning| {
            if matches!(warning, keel_runtime::Warning::BlockingOnLoop { .. }) {
                warning_sink.fetch_add(1, Relaxed);
            }
        })
        .build()
        .unwrap();
    assert_may_block();
    rt.block_on(MAIN, async {
        let handle = Local::current().spawn_local_with(TaskOpts { name: "crash", ..TaskOpts::default() }, async {
            panic!("future payload");
        });
        assert_eq!(handle.await, Err(JoinError::Panicked("future payload".into())));
        let guard = spawn_local(async {
            for _ in 0..3 {
                assert_may_block();
            }
        }).await;
        if cfg!(debug_assertions) {
            assert!(matches!(guard, Err(JoinError::Panicked(message)) if message.contains("guard-test") && message.contains("rt_task.rs")));
        } else {
            assert_eq!(guard, Ok(()));
        }
        assert_eq!(spawn_local(async { 5 }).await, Ok(5));
    }).unwrap();
    let reports = reports.lock().unwrap();
    assert_eq!(
        reports[0],
        (TaskKind::Future, "crash".into(), "future payload".into())
    );
    assert_eq!(rt.stats().loops[0].tasks["crash"].panics, 1);
    if !cfg!(debug_assertions) {
        assert_eq!(rt.stats().blocking_on_loop, 3);
        assert_eq!(warnings.load(Relaxed), 1);
    }
}

#[test]
fn shutdown_from_owned_thread_and_blocking_runtime_context() {
    let rt = Runtime::builder()
        .add_loop(LoopConfig::current("caller"))
        .add_loop(LoopConfig::thread("owner"))
        .build()
        .unwrap();
    let worker = rt.loop_handle(LoopId(1));
    let (tx, rx) = oneshot::channel();
    let dispatch = rt.spawn_blocking(move || {
        assert!(!on_loop());
        loop_handle(MAIN).post(move |_| tx.send(()).unwrap());
        spawn_blocking(|| 42)
    });
    assert_eq!(
        rt.block_on(MAIN, async {
            rx.await.unwrap();
            dispatch.await.unwrap().await.unwrap()
        })
        .unwrap(),
        42
    );

    let (tx, rx) = mpsc::channel();
    let other = rt.clone();
    worker.post(move |_| {
        other.shutdown();
        tx.send(()).unwrap();
    });
    rx.recv_timeout(WAIT).unwrap();
    assert!(worker.spawn(async {}).is_finished());
    rt.shutdown();
}

#[test]
fn current_driver_runs_until_foreign_shutdown() {
    let rt = Runtime::current_thread().unwrap();
    let other = rt.clone();
    let (tx, rx) = mpsc::channel();
    rt.loop_handle(MAIN).post(move |_| tx.send(()).unwrap());
    let stopper = thread::spawn(move || {
        rx.recv_timeout(WAIT).unwrap();
        other.shutdown();
    });
    rt.run_on_current(MAIN).unwrap();
    stopper.join().unwrap();
}

#[test]
fn detached_blocking_worker_keeps_context_during_shutdown() {
    let rt = Runtime::builder()
        .add_loop(LoopConfig::current("caller"))
        .blocking(BlockingConfig {
            shutdown_timeout: Duration::ZERO,
            ..BlockingConfig::default()
        })
        .build()
        .unwrap();
    let (started, running) = mpsc::channel();
    let (resume, can_resume) = mpsc::channel();
    let task = rt.spawn_blocking(move || {
        started.send(()).unwrap();
        can_resume.recv_timeout(WAIT).unwrap();
        let is_closed = loop_handle(MAIN).spawn(async {}).is_finished();
        (is_closed, spawn_blocking(|| 9))
    });
    running.recv_timeout(WAIT).unwrap();
    drop(rt);
    resume.send(()).unwrap();
    let observer = Runtime::current_thread().unwrap();
    observer
        .block_on(MAIN, async {
            let (is_closed, rejected) = task.await.unwrap();
            assert!(is_closed);
            assert_eq!(rejected.await, Err(JoinError::Cancelled));
        })
        .unwrap();
}

#[test]
fn shutdown_discards_remote_submissions_even_during_concurrent_publish() {
    const THREADS: usize = 4;
    const TASKS: usize = 128;
    let rt = Runtime::current_thread().unwrap();
    let count = Arc::new(AtomicUsize::new(0));
    let race = Arc::new(Barrier::new(THREADS + 1));
    let workers = (0..THREADS)
        .map(|_| {
            let lp = rt.loop_handle(MAIN);
            let race = race.clone();
            let count = count.clone();
            thread::spawn(move || {
                (0..TASKS)
                    .map(|index| {
                        if index == TASKS / 2 {
                            race.wait();
                        }
                        let capture = TrackDrop(count.clone());
                        lp.spawn(async move {
                            drop(capture);
                            panic!("undriven current loop should never enter the future");
                        })
                    })
                    .collect::<Vec<_>>()
            })
        })
        .collect::<Vec<_>>();
    race.wait();
    rt.shutdown();
    // A racing publisher can take a whole remote batch for cancellation.
    // Join every publisher before inspecting the other publishers' handles.
    let handles: Vec<_> = workers
        .into_iter()
        .flat_map(|w| w.join().unwrap())
        .collect();
    assert!(handles.iter().all(|join| join.is_finished()));
    assert_eq!(count.load(Relaxed), THREADS * TASKS);
}

#[test]
fn future_destructor_panic_becomes_a_join_error() {
    struct DropPanic;
    impl Future for DropPanic {
        type Output = ();
        fn poll(self: std::pin::Pin<&mut Self>, _: &mut std::task::Context<'_>) -> Poll<()> {
            Poll::Ready(())
        }
    }
    impl Drop for DropPanic {
        fn drop(&mut self) {
            panic!("drop payload");
        }
    }
    let rt = Runtime::current_thread().unwrap();
    assert_eq!(
        rt.block_on(MAIN, rt.loop_handle(MAIN).spawn(DropPanic))
            .unwrap(),
        Err(JoinError::Panicked("drop payload".into()))
    );
}

#[test]
fn mutually_stopping_runtimes_do_not_join_each_others_loops() {
    let make = |name| {
        Runtime::builder()
            .add_loop(LoopConfig::thread(name))
            .build()
            .unwrap()
    };
    let a = make("a");
    let b = make("b");
    let ready = Arc::new(Barrier::new(2));
    let (tx, rx) = mpsc::channel();
    for (owner, target) in [(&a, b.clone()), (&b, a.clone())] {
        let ready = ready.clone();
        let tx = tx.clone();
        owner.loop_handle(MAIN).post(move |_| {
            ready.wait();
            target.shutdown();
            tx.send(()).unwrap();
        });
    }
    for _ in 0..2 {
        rx.recv_timeout(WAIT)
            .expect("loop blocked joining the other runtime");
    }
    a.shutdown();
    b.shutdown();
}
