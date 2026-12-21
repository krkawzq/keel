use std::collections::VecDeque;
use std::future::{Future, poll_fn};
use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::pin::pin;
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::task::Poll;
use std::time::{Duration, Instant};

use keel_runtime::sync::oneshot;
use keel_runtime::{
    AsyncFd, Budget, Clock, Cx, FdKey, FdSource, Flow, Interest, Local, LoopConfig, LoopId,
    Priority, Ready, Registrar, Runtime, Source, SourceError, Step, TaskKind, TaskOpts, Warning,
    now, sleep,
};

const MAIN: LoopId = LoopId(0);

fn pipe() -> (OwnedFd, OwnedFd) {
    let mut fds = [-1; 2];
    // SAFETY: fds has space for both pipe descriptors.
    assert_eq!(
        unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_NONBLOCK | libc::O_CLOEXEC) },
        0
    );
    // SAFETY: pipe2 returned two new owned descriptors.
    unsafe { (OwnedFd::from_raw_fd(fds[0]), OwnedFd::from_raw_fd(fds[1])) }
}

fn eventfd() -> OwnedFd {
    // SAFETY: eventfd does not take pointers.
    let fd = unsafe { libc::eventfd(0, libc::EFD_NONBLOCK | libc::EFD_CLOEXEC) };
    assert!(fd >= 0);
    // SAFETY: eventfd returned a new owned descriptor.
    unsafe { OwnedFd::from_raw_fd(fd) }
}

fn read(fd: &OwnedFd, bytes: &mut [u8]) -> io::Result<usize> {
    // SAFETY: the buffer has the requested capacity.
    let n = unsafe { libc::read(fd.as_raw_fd(), bytes.as_mut_ptr().cast(), bytes.len()) };
    if n == -1 {
        Err(io::Error::last_os_error())
    } else {
        Ok(n as usize)
    }
}

fn write(fd: &OwnedFd, bytes: &[u8]) {
    // SAFETY: the buffer is valid for the requested length.
    let n = unsafe { libc::write(fd.as_raw_fd(), bytes.as_ptr().cast(), bytes.len()) };
    assert_eq!(n, bytes.len() as isize, "{}", io::Error::last_os_error());
}

struct PipeSource {
    fd: OwnedFd,
    key: Option<FdKey>,
    bytes: Vec<u8>,
    finished: Option<oneshot::Sender<Vec<u8>>>,
}

impl Source for PipeSource {
    fn attach(&mut self, reg: &mut Registrar<'_>) -> io::Result<()> {
        let key = reg.register(self.fd.as_raw_fd(), Interest::READABLE)?;
        reg.reregister(key, Interest::READABLE)?;
        self.key = Some(key);
        Ok(())
    }

    fn drive(&mut self, cx: &mut Cx<'_>) -> Flow {
        assert_eq!(cx.ready().len(), 1);
        assert!(cx.is_ready(self.key.unwrap()).contains(Ready::READABLE));
        let mut byte = [0_u8];
        assert_eq!(read(&self.fd, &mut byte).unwrap(), 1);
        self.bytes.push(byte[0]);
        if self.bytes.len() == 4 {
            Flow::Done
        } else {
            Flow::Idle
        }
    }

    fn detach(&mut self, reg: &mut Registrar<'_>) {
        reg.deregister(self.key.unwrap()).unwrap();
        self.finished
            .take()
            .unwrap()
            .send(std::mem::take(&mut self.bytes))
            .unwrap();
    }
}

#[test]
fn level_triggered_source_keeps_reported_data_until_drained() {
    let rt = Runtime::current_thread().unwrap();
    let (read_fd, write_fd) = pipe();
    let (tx, rx) = oneshot::channel();
    let handle = rt.loop_handle(MAIN).attach(PipeSource {
        fd: read_fd,
        key: None,
        bytes: Vec::new(),
        finished: Some(tx),
    });
    write(&write_fd, b"keel");
    assert_eq!(rt.block_on(MAIN, rx).unwrap().unwrap(), b"keel");
    assert!(handle.is_finished());
}

#[test]
fn busy_loop_services_readable_fd_by_the_next_io_poll() {
    let interval = Duration::from_millis(1);
    let rt = Runtime::builder()
        .add_loop(
            LoopConfig::current("busy-io")
                .io_interval(interval)
                .budget(Budget {
                    tasks: 1,
                    ..Budget::default()
                }),
        )
        .build()
        .unwrap();
    let (reader, writer) = pipe();
    rt.block_on(MAIN, async move {
        let fd = AsyncFd::new(reader.as_raw_fd(), Interest::READABLE).unwrap();
        let busy = Local::current().spawn_local(poll_fn(|cx| {
            cx.waker().wake_by_ref();
            Poll::<()>::Pending
        }));
        let mut readable = pin!(fd.readable());
        let mut written = None;
        let mut overdue = false;
        poll_fn(|cx| {
            if let Poll::Ready(result) = readable.as_mut().poll(cx) {
                result.unwrap();
                assert!(written.is_some());
                return Poll::Ready(());
            }
            if let Some(at) = written {
                if now() >= at + interval {
                    assert!(!overdue, "readable pipe skipped after the I/O deadline");
                    overdue = true;
                }
            } else {
                write(&writer, b"x");
                written = Some(Instant::now());
            }
            cx.waker().wake_by_ref();
            Poll::Pending
        })
        .await;
        busy.abort();
    })
    .unwrap();
    let stats = &rt.stats().loops[0];
    assert!(stats.entries >= 3);
    assert_eq!(stats.sleeping, Duration::ZERO);
}

#[test]
fn attach_error_reports_failure_and_rolls_back_registrations() {
    struct DuplicateFd {
        fd: Arc<OwnedFd>,
        callbacks: Arc<AtomicUsize>,
    }

    impl Source for DuplicateFd {
        fn name(&self) -> &str {
            "duplicate-fd"
        }

        fn attach(&mut self, reg: &mut Registrar<'_>) -> io::Result<()> {
            let fd = self.fd.as_raw_fd();
            reg.register(fd, Interest::READABLE)?;
            reg.set_deadline(reg.now() + Duration::from_secs(1));
            reg.register(fd, Interest::READABLE)?;
            Ok(())
        }

        fn drive(&mut self, _: &mut Cx<'_>) -> Flow {
            self.callbacks.fetch_add(1, Relaxed);
            Flow::Done
        }

        fn detach(&mut self, _: &mut Registrar<'_>) {
            self.callbacks.fetch_add(1, Relaxed);
        }
    }

    let warnings = Arc::new(Mutex::new(Vec::new()));
    let sink = warnings.clone();
    let (clock, _) = Clock::manual();
    let rt = Runtime::builder()
        .clock(clock)
        .add_loop(LoopConfig::current("attach-error"))
        .on_warning(move |warning| {
            if let Warning::AttachFailed {
                loop_name,
                task,
                error,
            } = warning
            {
                sink.lock().unwrap().push((
                    loop_name.to_string(),
                    task.to_string(),
                    error.raw_os_error(),
                ));
            }
        })
        .build()
        .unwrap();
    let fd = Arc::new(eventfd());
    let callbacks = Arc::new(AtomicUsize::new(0));
    let lp = rt.loop_handle(MAIN);
    let handle = lp.attach(DuplicateFd {
        fd: fd.clone(),
        callbacks: callbacks.clone(),
    });
    let (tx, rx) = oneshot::channel();
    lp.post(move |_| tx.send(()).unwrap());

    rt.block_on(MAIN, async {
        rx.await.unwrap();
        assert!(handle.is_finished());
        assert_eq!(handle.error().unwrap().raw_os_error(), Some(libc::EEXIST));
        for result in [handle.attached().await, handle.finished().await] {
            assert!(matches!(result, Err(SourceError::Attach(e)) if e.raw_os_error() == Some(libc::EEXIST)));
        }
        AsyncFd::new(fd.as_raw_fd(), Interest::READABLE).unwrap();
    })
    .unwrap();
    assert_eq!(callbacks.load(Relaxed), 0);
    assert_eq!(rt.stats().loops[0].timer_count, 0);
    assert_eq!(
        *warnings.lock().unwrap(),
        [(
            "attach-error".into(),
            "duplicate-fd".into(),
            Some(libc::EEXIST)
        )]
    );
}

struct AgainSource {
    seen: Arc<AtomicUsize>,
    normal: Arc<AtomicUsize>,
    done: Option<oneshot::Sender<()>>,
    _local: Rc<()>,
}

impl Source for AgainSource {
    fn attach(&mut self, reg: &mut Registrar<'_>) -> io::Result<()> {
        reg.waker().wake();
        Ok(())
    }

    fn drive(&mut self, cx: &mut Cx<'_>) -> Flow {
        let calls = self.seen.fetch_add(1, Relaxed);
        if calls == 0 {
            let normal = self.normal.clone();
            cx.spawn_local(async move { normal.store(1, Relaxed) });
        }
        if calls == 100 {
            assert_eq!(self.normal.load(Relaxed), 1);
            self.done.take().unwrap().send(()).unwrap();
            return Flow::Done;
        }
        if calls == 1 {
            cx.wake_self();
            Flow::Idle
        } else {
            Flow::Again
        }
    }
}

#[test]
fn again_reenters_within_budget_and_does_not_starve_normal_priority() {
    let rt = Runtime::builder()
        .add_loop(LoopConfig::current("priority").budget(Budget {
            tasks: 40,
            ..Budget::default()
        }))
        .build()
        .unwrap();
    let (tx, rx) = oneshot::channel();
    let seen = Arc::new(AtomicUsize::new(0));
    let calls = seen.clone();
    rt.loop_handle(MAIN).attach_with_opts(
        TaskOpts {
            name: "again",
            priority: Priority::High,
        },
        move || AgainSource {
            seen: calls,
            normal: Arc::new(AtomicUsize::new(0)),
            done: Some(tx),
            _local: Rc::new(()),
        },
    );
    rt.block_on(MAIN, rx).unwrap().unwrap();
    let stats = &rt.stats().loops[0];
    assert_eq!(seen.load(Relaxed), 101);
    assert!(stats.rounds < 20);
    assert!(stats.tasks["again"].entries >= 101);
}

struct DeadlineSource {
    base: Instant,
    count: usize,
    hits: Option<oneshot::Sender<usize>>,
}

impl Source for DeadlineSource {
    fn name(&self) -> &str {
        "deadline-source"
    }

    fn attach(&mut self, reg: &mut Registrar<'_>) -> io::Result<()> {
        reg.set_deadline(self.base + Duration::from_millis(1));
        reg.set_deadline(self.base + Duration::from_millis(3));
        reg.waker().wake();
        Ok(())
    }

    fn drive(&mut self, cx: &mut Cx<'_>) -> Flow {
        assert!(cx.ready().is_empty());
        if cx.woken() {
            assert!(!cx.expired());
            assert_eq!(cx.now(), self.base);
            return Flow::Idle;
        }
        assert!(cx.expired());
        self.count += 1;
        assert_eq!(
            cx.now(),
            self.base + Duration::from_millis((self.count * 3) as u64)
        );
        let time = cx.now();
        if self.count == 3 {
            cx.set_deadline(time + Duration::from_millis(1));
            cx.clear_deadline();
            self.hits.take().unwrap().send(self.count).unwrap();
        } else {
            cx.set_deadline(time + Duration::from_millis(3));
        }
        Flow::Idle
    }
}

#[test]
fn deadline_replacement_removal_woken_and_manual_heartbeat() {
    let (clock, manual) = Clock::manual();
    let base = manual.now();
    manual.set_auto_advance(true);
    let rt = Runtime::builder()
        .clock(clock)
        .add_loop(LoopConfig::current("heartbeat"))
        .build()
        .unwrap();
    let (tx, rx) = oneshot::channel();
    let handle = rt.loop_handle(MAIN).attach(DeadlineSource {
        base,
        count: 0,
        hits: Some(tx),
    });
    assert_eq!(rt.block_on(MAIN, rx).unwrap().unwrap(), 3);
    rt.block_on(MAIN, async { sleep(Duration::from_millis(5)).await })
        .unwrap();
    assert_eq!(manual.now(), base + Duration::from_millis(14));
    assert!(!handle.is_finished());
    assert_eq!(rt.stats().loops[0].timers_expired, 4);
    rt.shutdown();
    assert!(handle.is_finished());
}

struct PanicSource {
    when: &'static str,
    detach: Arc<AtomicUsize>,
}

impl Source for PanicSource {
    fn name(&self) -> &str {
        self.when
    }

    fn attach(&mut self, reg: &mut Registrar<'_>) -> io::Result<()> {
        assert_ne!(self.when, "attach");
        reg.waker().wake();
        Ok(())
    }

    fn drive(&mut self, _: &mut Cx<'_>) -> Flow {
        assert_ne!(self.when, "drive");
        Flow::Done
    }

    fn detach(&mut self, _: &mut Registrar<'_>) {
        self.detach.fetch_add(1, Relaxed);
        assert_ne!(self.when, "detach");
    }
}

#[test]
fn source_lifecycle_panics_are_isolated() {
    let reported = Arc::new(Mutex::new(Vec::new()));
    let sink = reported.clone();
    let rt = Runtime::builder()
        .add_loop(LoopConfig::current("panic"))
        .on_panic(move |p| {
            assert_eq!(p.kind, TaskKind::Source);
            sink.lock().unwrap().push(p.task.to_string());
        })
        .build()
        .unwrap();
    let detach = Arc::new(AtomicUsize::new(0));
    let loop_handle = rt.loop_handle(MAIN);
    let handles = ["attach", "drive", "detach"].map(|when| {
        loop_handle.attach(PanicSource {
            when,
            detach: detach.clone(),
        })
    });
    let (tx, rx) = oneshot::channel();
    loop_handle.post(move |_| tx.send(()).unwrap());
    rt.block_on(MAIN, rx).unwrap().unwrap();
    rt.block_on(MAIN, async {
        for (idx, handle) in handles.iter().enumerate() {
            assert_eq!(handle.attached().await.is_ok(), idx != 0);
            assert!(matches!(
                handle.finished().await,
                Err(SourceError::Panicked(_))
            ));
            assert!(handle.is_finished());
        }
    })
    .unwrap();
    assert_eq!(detach.load(Relaxed), 3);
    let mut names = reported.lock().unwrap().clone();
    names.sort();
    assert_eq!(names, ["attach", "detach", "drive"]);
}

#[test]
fn fd_source_drains_a_component_and_drives_periodic_deadlines() {
    let (clock, manual) = Clock::manual();
    let rt = Runtime::builder()
        .clock(clock)
        .add_loop(LoopConfig::current("component"))
        .build()
        .unwrap();
    let fd = Arc::new(eventfd());
    let queue = Arc::new(Mutex::new(VecDeque::new()));
    let (sent, done) = oneshot::channel();
    let base = manual.now();
    let mut next = base + Duration::from_millis(2);
    let mut seen = Vec::new();
    let mut ticks = 0;
    let step_fd = fd.clone();
    let step_queue = queue.clone();
    let mut sent = Some(sent);
    let handle =
        rt.loop_handle(MAIN)
            .attach(FdSource::new("component", fd.as_raw_fd(), move |now| {
                let mut counter = [0_u8; 8];
                match read(&step_fd, &mut counter) {
                    Ok(n) => assert_eq!(n, 8),
                    Err(err) => assert_eq!(err.kind(), io::ErrorKind::WouldBlock),
                }
                let mut queue = step_queue.lock().unwrap();
                for _ in 0..3 {
                    if let Some(item) = queue.pop_front() {
                        seen.push(item);
                    }
                }
                if now >= next {
                    ticks += 1;
                    next += Duration::from_millis(2);
                }
                if ticks == 3 && seen.len() == 19 {
                    sent.take()
                        .unwrap()
                        .send(std::mem::take(&mut seen))
                        .unwrap();
                    return Step::done();
                }
                Step {
                    again: !queue.is_empty(),
                    deadline: Some(next),
                    done: false,
                }
            }));
    let writer = std::thread::spawn(move || {
        for value in 0..19 {
            queue.lock().unwrap().push_back(value);
            write(&fd, &1_u64.to_ne_bytes());
        }
    });
    writer.join().unwrap();
    manual.set_auto_advance(true);
    assert_eq!(
        rt.block_on(MAIN, done).unwrap().unwrap(),
        (0..19).collect::<Vec<_>>()
    );
    assert_eq!(manual.now(), base + Duration::from_millis(6));
    assert!(handle.is_finished());
}

#[test]
fn async_fd_read_write_and_rearm() {
    let rt = Runtime::current_thread().unwrap();
    let (read_fd, write_fd) = pipe();
    rt.block_on(MAIN, async {
        let incoming = AsyncFd::new(read_fd.as_raw_fd(), Interest::READABLE).unwrap();
        let outgoing = AsyncFd::new(write_fd.as_raw_fd(), Interest::WRITABLE).unwrap();
        for payload in [b'a', b'b', b'c'] {
            let guard = outgoing.writable().await.unwrap();
            assert!(guard.ready().contains(Ready::WRITABLE));
            write(&write_fd, &[payload]);
            let mut guard = incoming.readable().await.unwrap();
            assert!(guard.ready().contains(Ready::READABLE));
            let mut byte = [0];
            assert_eq!(read(&read_fd, &mut byte).unwrap(), 1);
            assert_eq!(byte[0], payload);
            assert_eq!(
                read(&read_fd, &mut byte).unwrap_err().kind(),
                io::ErrorKind::WouldBlock
            );
            guard.clear_ready();
        }
        drop(incoming);
        let incoming = AsyncFd::new(read_fd.as_raw_fd(), Interest::READABLE).unwrap();
        drop(write_fd);
        assert!(
            incoming
                .readable()
                .await
                .unwrap()
                .ready()
                .contains(Ready::HUP)
        );
    })
    .unwrap();
}

#[test]
fn shutdown_detaches_idle_source_on_its_owner() {
    struct Idle(Option<oneshot::Sender<()>>, Arc<AtomicUsize>);
    impl Source for Idle {
        fn attach(&mut self, _: &mut Registrar<'_>) -> io::Result<()> {
            self.0.take().unwrap().send(()).unwrap();
            Ok(())
        }
        fn drive(&mut self, _: &mut Cx<'_>) -> Flow {
            Flow::Idle
        }
        fn detach(&mut self, reg: &mut Registrar<'_>) {
            assert!(keel_runtime::on_loop());
            assert!(reg.now() <= now());
            self.1.fetch_add(1, Relaxed);
        }
    }
    let rt = Runtime::current_thread().unwrap();
    let detached = Arc::new(AtomicUsize::new(0));
    let (tx, rx) = oneshot::channel();
    let handle = rt
        .loop_handle(MAIN)
        .attach(Idle(Some(tx), detached.clone()));
    rt.block_on(MAIN, rx).unwrap().unwrap();
    rt.shutdown();
    assert!(handle.is_finished());
    assert_eq!(detached.load(Relaxed), 1);
}

#[test]
fn composed_deadlines_preserve_the_earliest_until_expiry() {
    struct Combined;
    impl Source for Combined {
        fn attach(&mut self, reg: &mut Registrar<'_>) -> io::Result<()> {
            let base = reg.now();
            reg.set_earlier_deadline(base + Duration::from_secs(2));
            reg.set_earlier_deadline(base + Duration::from_secs(1));
            reg.waker().wake();
            Ok(())
        }
        fn drive(&mut self, cx: &mut Cx<'_>) -> Flow {
            if cx.expired() {
                assert_eq!(cx.deadline(), None);
                return Flow::Done;
            }
            let base = cx.now();
            cx.set_earlier_deadline(base + Duration::from_secs(3));
            assert_eq!(cx.deadline(), Some(base + Duration::from_secs(1)));
            Flow::Idle
        }
    }
    let (clock, manual) = Clock::manual();
    let start = manual.now();
    manual.set_auto_advance(true);
    let rt = Runtime::builder()
        .clock(clock)
        .add_loop(LoopConfig::current("composed"))
        .build()
        .unwrap();
    let handle = rt.loop_handle(MAIN).attach(Combined);
    rt.block_on(MAIN, async {
        handle.attached().await.unwrap();
        handle.finished().await.unwrap();
        assert!(handle.is_finished());
    })
    .unwrap();
    assert_eq!(manual.now() - start, Duration::from_secs(1));
}

#[test]
fn lifecycle_broadcast_and_pre_attach_cancellation() {
    let rt = Runtime::current_thread().unwrap();
    let lp = rt.loop_handle(MAIN);
    let cancelled = lp.attach_with(|| -> PanicSource { panic!("cancelled factory ran") });
    cancelled.detach();
    rt.block_on(MAIN, async {
        assert!(matches!(
            cancelled.attached().await,
            Err(SourceError::Cancelled)
        ));
        assert!(matches!(
            cancelled.finished().await,
            Err(SourceError::Cancelled)
        ));
        let h = lp.attach(FdSource::with_fds("idle", &[], |_| Step::idle()));
        let other = h.clone();
        let waiter = Local::current().spawn_local(async move {
            other.attached().await.unwrap();
            other.finished().await
        });
        h.attached().await.unwrap();
        h.detach();
        assert!(matches!(h.finished().await, Err(SourceError::Cancelled)));
        assert!(matches!(waiter.await.unwrap(), Err(SourceError::Cancelled)));
    })
    .unwrap();
}

#[test]
fn callback_budget_resets_on_reentry_and_respects_time_limit() {
    struct Busy(usize);
    impl Source for Busy {
        fn attach(&mut self, reg: &mut Registrar<'_>) -> io::Result<()> {
            reg.waker().wake();
            Ok(())
        }
        fn drive(&mut self, cx: &mut Cx<'_>) -> Flow {
            assert_eq!(cx.remaining_budget(), 7);
            cx.consume(4);
            assert_eq!(cx.remaining_budget(), 3);
            assert!(cx.should_yield());
            cx.consume(8);
            assert_eq!(cx.remaining_budget(), 0);
            self.0 += 1;
            if self.0 == 4 { Flow::Done } else { Flow::Again }
        }
    }
    let rt = Runtime::builder()
        .add_loop(
            LoopConfig::current("bounded")
                .source_budget(7)
                .round_budget(Duration::from_nanos(1)),
        )
        .build()
        .unwrap();
    let handle = rt.loop_handle(MAIN).attach(Busy(0));
    rt.block_on(MAIN, handle.finished()).unwrap().unwrap();
    assert!(rt.stats().loops[0].time_yields >= 3);
}

#[test]
fn panic_during_attach_and_detach_releases_resources() {
    struct Broken(Arc<OwnedFd>);
    impl Source for Broken {
        fn attach(&mut self, reg: &mut Registrar<'_>) -> io::Result<()> {
            reg.register(self.0.as_raw_fd(), Interest::READABLE)?;
            reg.set_deadline(reg.now() + Duration::from_secs(60));
            panic!("attach");
        }
        fn drive(&mut self, _: &mut Cx<'_>) -> Flow {
            unreachable!()
        }
        fn detach(&mut self, _: &mut Registrar<'_>) {
            panic!("detach");
        }
    }
    let rt = Runtime::current_thread().unwrap();
    let fd = Arc::new(eventfd());
    let h = rt.loop_handle(MAIN).attach(Broken(fd.clone()));
    rt.block_on(MAIN, async {
        assert!(matches!(h.finished().await, Err(SourceError::Panicked(msg)) if msg == "attach"));
        AsyncFd::new(fd.as_raw_fd(), Interest::READABLE).unwrap();
    })
    .unwrap();
    assert_eq!(rt.stats().loops[0].timer_count, 0);
}

#[test]
fn histograms_separate_intake_dispatch_and_timer_precision() {
    let (clock, manual) = Clock::manual();
    let rt = Runtime::builder()
        .clock(clock)
        .add_loop(
            LoopConfig::current("metrics")
                .remote_budget(1)
                .latency_stats(true),
        )
        .build()
        .unwrap();
    let lp = rt.loop_handle(MAIN);
    let a = lp.spawn(async {
        sleep(Duration::from_millis(1)).await;
    });
    let b = lp.spawn(async {});
    let snapshot = || rt.stats().loops[0].latency.clone().unwrap();
    assert_eq!(snapshot().remote_depth, 2);
    rt.block_on(MAIN, async {}).unwrap();
    assert_eq!(snapshot().remote_depth, 2);
    rt.block_on(MAIN, async {}).unwrap();
    assert_eq!(snapshot().remote_depth, 1);
    let before = snapshot();
    manual.advance(Duration::from_millis(2));
    rt.block_on(MAIN, async {
        a.await.unwrap();
        b.await.unwrap();
    })
    .unwrap();
    let after = snapshot();
    assert_eq!(after.remote_depth, 0);
    let late = after.timer_overshoot.since(&before.timer_overshoot);
    assert_eq!(late.samples(), 1);
    let bound = late.percentile(99.9).unwrap();
    assert!((Duration::from_micros(1000)..=Duration::from_micros(1125)).contains(&bound));
    assert_eq!(after.ready.samples(), 3);
    let stats = &rt.stats().loops[0];
    assert_eq!(after.callback.samples(), stats.entries);
    assert_eq!(after.round.samples(), stats.rounds);
}

#[test]
fn dedicated_attach_acknowledges_failure_and_rejects_unstarted_local_loops() {
    let local = Runtime::current_thread().unwrap();
    let dedicated = Runtime::builder()
        .add_loop(LoopConfig::thread("attach"))
        .build()
        .unwrap();
    let fd = eventfd();
    let bad = || FdSource::new("invalid", -1, |_| Step::default());
    let good = || FdSource::new("valid", fd.as_raw_fd(), |_| Step::default());
    assert!(local.loop_handle(MAIN).attach_blocking(good()).is_err());
    let lp = dedicated.loop_handle(MAIN);
    assert!(lp.attach_blocking(bad()).is_err());
    let handle = lp.attach_blocking(good()).unwrap();
    handle.detach();
    dedicated.shutdown();
    assert!(lp.attach_blocking(good()).is_err());
}
