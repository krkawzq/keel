use std::cell::RefCell;
use std::future::{Future, poll_fn};
use std::io;
use std::pin::Pin;
use std::sync::{Arc, mpsc};
use std::task::{Context, Poll, Wake, Waker};
use std::thread;
use std::time::{Duration, Instant};

use super::{Call, fail, register};
use crate::{
    Cx, Flow, JoinError, JoinHandle, LoopConfig, LoopHandle, LoopId, Registrar, Runtime, Source,
    Warning, sleep,
};

const WAIT: Duration = Duration::from_secs(5);
const EVENTFD_STOP_WAIT: Duration = Duration::from_secs(3);

fn bounded(name: &'static str, run: impl FnOnce() + Send + 'static) {
    let (finished, result) = mpsc::channel::<()>();
    let thread = thread::Builder::new()
        .name(name.to_owned())
        .spawn(move || {
            let _finished = finished;
            run();
        })
        .unwrap();
    assert_eq!(
        result.recv_timeout(WAIT * 2),
        Err(mpsc::RecvTimeoutError::Disconnected),
        "{name} did not finish"
    );
    thread.join().unwrap();
}

#[derive(Debug, PartialEq, Eq)]
enum Report {
    LoopFailed(String, Option<libc::c_int>),
    Panic(String),
}

fn runtime(name: &'static str) -> (Runtime, LoopHandle, mpsc::Receiver<Report>) {
    let (report, reports) = mpsc::channel();
    let panics = report.clone();
    let runtime = Runtime::builder()
        .add_loop(LoopConfig::thread(name).spin(Duration::ZERO))
        .on_warning(move |warning| {
            if let Warning::LoopFailed { loop_name, error } = warning {
                let _ = report.send(Report::LoopFailed(
                    (*loop_name).into(),
                    error.raw_os_error(),
                ));
            }
        })
        .on_panic(move |panic| {
            let _ = panics.send(Report::Panic(panic.message.into()));
        })
        .build()
        .unwrap();
    let lp = runtime.loop_handle(LoopId(0));
    (runtime, lp, reports)
}

thread_local! {
    static EXIT: RefCell<Option<mpsc::Sender<()>>> = const { RefCell::new(None) };
}

fn observe_exit(lp: &LoopHandle) -> mpsc::Receiver<()> {
    let (alive, exited) = mpsc::channel();
    lp.post(move |_| {
        alive.send(()).unwrap();
        EXIT.with(|exit| *exit.borrow_mut() = Some(alive));
    });
    exited.recv_timeout(WAIT).unwrap();
    exited
}

fn assert_failed(
    runtime: &Runtime,
    name: &str,
    errno: libc::c_int,
    reports: &mpsc::Receiver<Report>,
    exited: &mpsc::Receiver<()>,
) {
    assert_loop_failed_warning(reports, name, errno);
    assert_eq!(
        exited.recv_timeout(WAIT),
        Err(mpsc::RecvTimeoutError::Disconnected)
    );
    let stats = &runtime.stats().loops[0];
    assert!(stats.failed);
    assert_eq!(stats.task_count, 0);
    assert_eq!(stats.timer_count, 0);
    assert!(reports.try_iter().next().is_none());
}

fn assert_loop_failed_warning(reports: &mpsc::Receiver<Report>, name: &str, errno: libc::c_int) {
    assert_eq!(
        reports
            .recv_timeout(WAIT)
            .expect("missing LoopFailed warning"),
        Report::LoopFailed(name.into(), Some(errno))
    );
}

fn assert_cancelled(mut join: JoinHandle<()>) {
    assert!(join.is_finished());
    assert_eq!(
        Pin::new(&mut join).poll(&mut Context::from_waker(Waker::noop())),
        Poll::Ready(Err(JoinError::Cancelled))
    );
}

struct NotifyJoin(mpsc::Sender<()>);

impl Wake for NotifyJoin {
    fn wake(self: Arc<Self>) {
        let _ = self.0.send(());
    }
}

struct ProbeSource {
    attached: mpsc::Sender<()>,
    detached: mpsc::Sender<()>,
}

impl Source for ProbeSource {
    fn attach(&mut self, _: &mut Registrar<'_>) -> io::Result<()> {
        self.attached.send(()).unwrap();
        Ok(())
    }

    fn drive(&mut self, _: &mut Cx<'_>) -> Flow {
        Flow::Idle
    }

    fn detach(&mut self, _: &mut Registrar<'_>) {
        self.detached.send(()).unwrap();
    }
}

fn assert_closed_submissions(lp: &LoopHandle) {
    let (ran, outcome) = mpsc::channel();
    let spawned = ran.clone();
    let join = lp.spawn(async move { spawned.send(()).unwrap() });
    assert_cancelled(join);
    let made = ran.clone();
    let join = lp.spawn_local(move || {
        made.send(()).unwrap();
        async {}
    });
    assert_cancelled(join);
    let source = lp.attach(ProbeSource {
        attached: ran.clone(),
        detached: ran.clone(),
    });
    assert!(source.is_finished());
    assert!(source.error().is_none());
    lp.post(move |_| ran.send(()).unwrap());
    assert_eq!(outcome.try_recv(), Err(mpsc::TryRecvError::Disconnected));
}

#[test]
fn epoll_wait_failure_cancels_work() {
    assert_epoll_wait_failure(libc::EBADF);
    assert_epoll_wait_failure(libc::EINVAL);
}

fn assert_epoll_wait_failure(errno: libc::c_int) {
    const LOOP: &str = "fault-epoll";
    const PRODUCER: &str = "fault-epoll-producer";
    bounded(PRODUCER, move || {
        let (runtime, lp, reports) = runtime(LOOP);
        let exited = observe_exit(&lp);
        let (attached, did_attach) = mpsc::channel();
        let (detached, did_detach) = mpsc::channel();
        let source = lp.attach(ProbeSource { attached, detached });
        did_attach.recv_timeout(WAIT).unwrap();

        let (started, did_start) = mpsc::channel();
        let captured = Arc::new(());
        let capture = captured.clone();
        let mut started = Some(started);
        let mut join = lp.spawn(poll_fn(move |cx| {
            let _capture = &capture;
            if let Some(started) = started.take() {
                started.send(cx.waker().clone()).unwrap();
            }
            Poll::Pending
        }));
        let stale_waker = did_start.recv_timeout(WAIT).unwrap();
        let (notify, notified) = mpsc::channel();
        let join_waker = Waker::from(Arc::new(NotifyJoin(notify)));
        assert_eq!(
            Pin::new(&mut join).poll(&mut Context::from_waker(&join_waker)),
            Poll::Pending
        );

        let fault = fail(LOOP, Call::EpollWait, 1, errno);
        // The loop may already be in a wait that started before registration.
        lp.post(|_| {});
        assert_failed(&runtime, LOOP, errno, &reports, &exited);
        assert_eq!(fault.calls(), 1);
        notified.recv_timeout(WAIT).unwrap();
        assert_cancelled(join);
        did_detach.try_recv().unwrap();
        assert!(source.is_finished());
        assert_eq!(Arc::strong_count(&captured), 1);
        assert_eq!(did_detach.try_recv(), Err(mpsc::TryRecvError::Disconnected));

        let writes = register(PRODUCER, Call::WriteEvent, |_, _| None);
        stale_waker.wake();
        assert_eq!(writes.calls(), 0);

        assert_closed_submissions(&lp);

        runtime.shutdown();
        drop(runtime);
        assert!(reports.try_iter().next().is_none());
    });
}

#[test]
fn timerfd_settime_failure_allows_drop() {
    const LOOP: &str = "fault-timerfd";
    bounded("fault-timerfd-producer", || {
        let (runtime, lp, reports) = runtime(LOOP);
        let exited = observe_exit(&lp);
        let fault = fail(LOOP, Call::TimerSet, 1, libc::EINVAL);
        let timer = lp.spawn(async { sleep(Duration::from_secs(3600)).await });
        assert_failed(&runtime, LOOP, libc::EINVAL, &reports, &exited);
        assert_eq!(fault.calls(), 1);
        assert_cancelled(timer);
        drop(runtime);
        assert!(reports.try_iter().next().is_none());
    });
}

#[test]
fn interrupted_epoll_wait_keeps_running() {
    const LOOP: &str = "fault-eintr";
    bounded("fault-eintr-producer", || {
        let (inject, injected) = mpsc::channel();
        let _fault = register(LOOP, Call::EpollWait, move |_, count| {
            if count == 1 {
                let _ = inject.send(());
                Some(libc::EINTR)
            } else {
                None
            }
        });
        let (runtime, lp, reports) = runtime(LOOP);
        injected.recv_timeout(WAIT).unwrap();
        let (done, finished) = mpsc::channel();
        lp.post(move |_| done.send(()).unwrap());
        finished.recv_timeout(WAIT).unwrap();
        runtime.shutdown();
        assert!(!runtime.stats().loops[0].failed);
        assert!(reports.try_iter().next().is_none());
    });
}

#[test]
fn epoll_ctl_failure_is_returned_by_build() {
    const LOOP: &str = "fault-epoll-ctl";
    bounded("fault-epoll-ctl-producer", || {
        let fault = fail(LOOP, Call::EpollCtl, 2, libc::EINVAL);
        let result = Runtime::builder()
            .add_loop(LoopConfig::thread(LOOP))
            .build();
        let error = result.err().expect("timerfd registration should fail");
        assert_eq!(error.raw_os_error(), Some(libc::EINVAL));
        assert_eq!(fault.calls(), 2);
    });
}

fn observe_sleep(name: &'static str) -> (super::Injection, mpsc::Receiver<()>) {
    let (ready, sleeping) = mpsc::channel();
    let probe = register(name, Call::BeforeEpollSleep, move |_, count| {
        if count == 1 {
            let _ = ready.send(());
        }
        None
    });
    (probe, sleeping)
}

#[test]
fn eventfd_eagain_drains_and_retries_once() {
    const LOOP: &str = "fault-eventfd-eagain";
    const PRODUCER: &str = "fault-eventfd-eagain-producer";
    bounded(PRODUCER, || {
        let (_probe, sleeping) = observe_sleep(LOOP);
        let drain = register(PRODUCER, Call::Drain, |_, _| None);
        let (runtime, lp, reports) = runtime(LOOP);
        sleeping.recv_timeout(WAIT).unwrap();
        let writes = register(PRODUCER, Call::WriteEvent, |fd, count| {
            if count == 1 {
                // Saturate the counter so the kernel rejects the first increment.
                let value = u64::MAX - 1;
                // SAFETY: the descriptor is borrowed and the buffer holds an eventfd value.
                let written =
                    unsafe { libc::write(fd, (&raw const value).cast(), size_of::<u64>()) };
                assert_eq!(written, size_of::<u64>() as isize);
            } else if count == 2 {
                let mut pollfd = libc::pollfd {
                    fd,
                    events: libc::POLLIN,
                    revents: 0,
                };
                // SAFETY: pollfd describes one borrowed descriptor.
                let ready = unsafe { libc::poll(&mut pollfd, 1, 0) };
                assert_eq!(ready, 0, "the counter must be clear before retrying");
            }
            None
        });
        let (done, finished) = mpsc::channel();
        lp.post(move |_| done.send(()).unwrap());
        finished.recv_timeout(WAIT).unwrap();
        assert_eq!(writes.calls(), 2);
        assert_eq!(drain.calls(), 1);
        drop(writes);
        runtime.shutdown();
        assert!(!runtime.stats().loops[0].failed);
        assert!(reports.try_iter().next().is_none());
    });
}

#[test]
fn eventfd_eio_reports_failure_and_cancels_work() {
    const LOOP: &str = "fault-eventfd-eio";
    const PRODUCER: &str = "fault-eventfd-eio-producer";
    bounded(PRODUCER, || {
        let (_probe, sleeping) = observe_sleep(LOOP);
        let (runtime, lp, reports) = runtime(LOOP);
        sleeping.recv_timeout(WAIT).unwrap();
        let fault = fail(PRODUCER, Call::WriteEvent, 1, libc::EIO);
        let (ran, outcome) = mpsc::channel();
        let mut join = lp.spawn(async move { ran.send(()).unwrap() });
        assert_eq!(fault.calls(), 1, "spawn must try to wake the sleeping loop");
        assert_loop_failed_warning(&reports, LOOP, libc::EIO);
        assert!(runtime.stats().loops[0].failed);
        assert_closed_submissions(&lp);

        let (notify, notified) = mpsc::channel();
        let waker = Waker::from(Arc::new(NotifyJoin(notify)));
        let result = Pin::new(&mut join).poll(&mut Context::from_waker(&waker));
        if result.is_pending() {
            notified
                .recv_timeout(EVENTFD_STOP_WAIT)
                .expect("queued task was not cancelled");
            assert_cancelled(join);
        } else {
            assert_eq!(result, Poll::Ready(Err(JoinError::Cancelled)));
        }
        assert_eq!(outcome.try_recv(), Err(mpsc::TryRecvError::Disconnected));

        let started = Instant::now();
        runtime.shutdown();
        assert!(started.elapsed() <= EVENTFD_STOP_WAIT);
        assert_eq!(fault.calls(), 1);
        drop(runtime);
        assert!(reports.try_iter().next().is_none());
    });
}

#[test]
fn eventfd_eio_during_shutdown_reports_failure_and_returns() {
    const LOOP: &str = "fault-eventfd-shutdown";
    const PRODUCER: &str = "fault-eventfd-shutdown-producer";
    let (_probe, sleeping) = observe_sleep(LOOP);
    let (runtime, lp, reports) = runtime(LOOP);
    sleeping.recv_timeout(WAIT).unwrap();

    let (inject, injected) = mpsc::channel();
    let fault = register(PRODUCER, Call::WriteEvent, move |_, _| {
        let _ = inject.send(());
        Some(libc::EIO)
    });
    let (done, returned) = mpsc::channel();
    let shutdown_runtime = runtime.clone();
    let worker = thread::Builder::new()
        .name(PRODUCER.into())
        .spawn(move || {
            shutdown_runtime.shutdown();
            let _ = done.send(());
        })
        .unwrap();
    injected
        .recv_timeout(WAIT)
        .expect("shutdown must try to wake the sleeping loop");
    returned
        .recv_timeout(EVENTFD_STOP_WAIT)
        .expect("shutdown did not return after the injected eventfd EIO");
    worker.join().unwrap();
    assert_eq!(fault.calls(), 1);
    assert_loop_failed_warning(&reports, LOOP, libc::EIO);
    assert!(runtime.stats().loops[0].failed);
    assert_closed_submissions(&lp);
    drop(runtime);
    assert!(reports.try_iter().next().is_none());
}
