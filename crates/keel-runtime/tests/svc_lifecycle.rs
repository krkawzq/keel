use std::future::{Future, pending, poll_fn};
use std::pin::pin;
use std::sync::{Arc, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use keel_runtime::sync::oneshot;
use keel_runtime::{
    BoxFuture, Clock, LoopConfig, LoopId, ManualClock, Outcome, Runtime, Service, ServiceError,
    ServiceReport, Services, Shutdown, Trigger, sleep, spawn_blocking, spawn_local, timeout,
};

const WAIT: Duration = Duration::from_secs(5);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Call {
    Start(&'static str),
    Stop(&'static str, Instant),
    PollStop(&'static str),
    DropStop(&'static str),
    Force(&'static str),
}

type Calls = Arc<Mutex<Vec<Call>>>;

enum Stop {
    Ok,
    Fail,
    Wait,
    Sleep(Duration),
}

struct Probe {
    name: &'static str,
    calls: Calls,
    start_fails: bool,
    stop: Stop,
}

impl Probe {
    fn new(name: &'static str, calls: &Calls) -> Self {
        Self {
            name,
            calls: calls.clone(),
            start_fails: false,
            stop: Stop::Ok,
        }
    }
}

struct DropStop<'a>(&'a Probe);

impl Drop for DropStop<'_> {
    fn drop(&mut self) {
        self.0
            .calls
            .lock()
            .unwrap()
            .push(Call::DropStop(self.0.name));
    }
}

impl Service for Probe {
    fn name(&self) -> &str {
        self.name
    }

    fn start<'a>(&'a mut self, _rt: &'a Runtime) -> BoxFuture<'a, Result<(), ServiceError>> {
        Box::pin(async move {
            self.calls.lock().unwrap().push(Call::Start(self.name));
            if self.start_fails {
                return Err("startup failed".into());
            }
            Ok(())
        })
    }

    fn stop<'a>(
        &'a mut self,
        _rt: &'a Runtime,
        deadline: Instant,
    ) -> BoxFuture<'a, Result<(), ServiceError>> {
        self.calls
            .lock()
            .unwrap()
            .push(Call::Stop(self.name, deadline));
        let probe = &*self;
        let guard = DropStop(probe);
        Box::pin(async move {
            let _guard = guard;
            probe.calls.lock().unwrap().push(Call::PollStop(probe.name));
            match probe.stop {
                Stop::Ok => Ok(()),
                Stop::Fail => Err("stop failed".into()),
                Stop::Wait => pending().await,
                Stop::Sleep(delay) => {
                    sleep(delay).await;
                    Ok(())
                }
            }
        })
    }

    fn force(&mut self) {
        self.calls.lock().unwrap().push(Call::Force(self.name));
    }
}

fn stopped(name: &str, outcome: Outcome) -> (String, Outcome) {
    (name.into(), outcome)
}

fn run(rt: &Runtime, services: Services, shutdown: Shutdown) -> ServiceReport {
    rt.block_on(LoopId(0), services.run(rt, shutdown)).unwrap()
}

fn manual_runtime() -> (Runtime, ManualClock) {
    let (clock, manual) = Clock::manual();
    manual.set_auto_advance(true);
    let rt = Runtime::builder()
        .clock(clock)
        .add_loop(LoopConfig::current("test"))
        .build()
        .unwrap();
    (rt, manual)
}

#[test]
fn starts_by_dependency_layer_and_add_order_then_stops_in_reverse() {
    let rt = Runtime::current_thread().unwrap();
    let calls = Calls::default();
    let mut services = Services::new();
    for (name, after) in [
        ("end", &["left", "right"][..]),
        ("right", &["root"]),
        ("left", &["root"]),
        ("root", &[]),
        ("independent", &[]),
    ] {
        services.add(Probe::new(name, &calls), after).unwrap();
    }
    let (shutdown, handle) = Shutdown::manual();
    handle.trigger();
    let report = run(&rt, services, shutdown);
    assert_eq!(
        report.started,
        ["root", "independent", "right", "left", "end"]
    );
    assert_eq!(
        report.stopped,
        ["end", "left", "right", "independent", "root"].map(|name| stopped(name, Outcome::Stopped))
    );
    assert_eq!(report.failure, None);
    assert_eq!(report.trigger, Trigger::Manual);
    assert_eq!(
        calls
            .lock()
            .unwrap()
            .iter()
            .filter_map(|call| match call {
                Call::Start(name) | Call::Stop(name, _) => Some(*name),
                _ => None,
            })
            .collect::<Vec<_>>(),
        [
            "root",
            "independent",
            "right",
            "left",
            "end",
            "end",
            "left",
            "right",
            "independent",
            "root"
        ],
    );
}

#[test]
fn rejects_missing_dependencies_cycles_and_duplicate_names() {
    let rt = Runtime::current_thread().unwrap();
    let calls = Calls::default();
    for (after, message) in [(&["missing"][..], "missing"), (&["b"][..], "cycle")] {
        let mut services = Services::new();
        services.add(Probe::new("a", &calls), after).unwrap();
        services.add(Probe::new("b", &calls), &["a"]).unwrap();
        services
            .add(Probe::new("independent", &calls), &[])
            .unwrap();
        let (shutdown, _) = Shutdown::manual();
        let report = run(&rt, services, shutdown);
        assert!(report.started.is_empty());
        assert!(report.stopped.is_empty());
        assert_eq!(report.trigger, Trigger::StartFailed);
        let (name, reason) = report.failure.unwrap();
        assert_eq!(name, "a");
        assert!(reason.contains(message));
        assert!(calls.lock().unwrap().is_empty());
    }

    let mut services = Services::new();
    services.add(Probe::new("a", &calls), &[]).unwrap();
    let duplicate = services
        .add(Probe::new("a", &calls), &["missing"])
        .unwrap_err();
    assert!(duplicate.to_string().contains("duplicate"));
    let (shutdown, handle) = Shutdown::manual();
    handle.trigger();
    let report = run(&rt, services, shutdown);
    assert_eq!(report.started, ["a"]);
    assert_eq!(report.stopped, [stopped("a", Outcome::Stopped)]);
}

#[test]
fn rolls_back_started_services_when_start_fails() {
    let (rt, _) = manual_runtime();
    let calls = Calls::default();
    let mut services = Services::new();
    services.add(Probe::new("a", &calls), &[]).unwrap();
    let mut slow = Probe::new("b", &calls);
    slow.stop = Stop::Wait;
    services.add(slow, &["a"]).unwrap();
    services.timeout("b", Duration::from_secs(1)).unwrap();
    let mut broken = Probe::new("broken", &calls);
    broken.start_fails = true;
    services.add(broken, &["b"]).unwrap();
    services
        .add(Probe::new("dependent", &calls), &["broken"])
        .unwrap();
    let (shutdown, _) = Shutdown::manual();
    let report = run(&rt, services, shutdown);
    assert_eq!(report.started, ["a", "b"]);
    assert_eq!(
        report.stopped,
        [
            stopped("b", Outcome::Forced),
            stopped("a", Outcome::Stopped)
        ]
    );
    assert_eq!(
        report.failure,
        Some(("broken".into(), "startup failed".into()))
    );
    assert_eq!(report.trigger, Trigger::StartFailed);
    assert_eq!(
        calls
            .lock()
            .unwrap()
            .iter()
            .filter(|call| matches!(call, Call::Start(_)))
            .copied()
            .collect::<Vec<_>>(),
        [Call::Start("a"), Call::Start("b"), Call::Start("broken")]
    );
}

#[test]
fn stop_timeout_drops_the_future_before_force_and_stop_errors_do_not_interrupt_shutdown() {
    let (rt, manual) = manual_runtime();
    let start = manual.now();
    let calls = Calls::default();
    let mut services = Services::new();
    services.add(Probe::new("a", &calls), &[]).unwrap();
    let mut broken = Probe::new("b", &calls);
    broken.stop = Stop::Fail;
    services.add(broken, &["a"]).unwrap();
    let mut slow = Probe::new("c", &calls);
    slow.stop = Stop::Sleep(Duration::from_secs(1));
    services.add(slow, &["b"]).unwrap();
    services.timeout("c", Duration::from_secs(1)).unwrap();
    let (shutdown, handle) = Shutdown::manual();
    handle.trigger();
    let report = run(&rt, services, shutdown);
    assert_eq!(
        report.stopped,
        [
            stopped("c", Outcome::Forced),
            stopped("b", Outcome::Failed("stop failed".into())),
            stopped("a", Outcome::Stopped)
        ]
    );
    let calls = calls.lock().unwrap();
    assert_eq!(
        calls[3..],
        [
            Call::Stop("c", start + Duration::from_secs(1)),
            Call::PollStop("c"),
            Call::DropStop("c"),
            Call::Force("c"),
            Call::Stop("b", start + Duration::from_secs(30)),
            Call::PollStop("b"),
            Call::DropStop("b"),
            Call::Stop("a", start + Duration::from_secs(30)),
            Call::PollStop("a"),
            Call::DropStop("a"),
        ]
    );
}

#[test]
fn total_deadline_caps_each_stop_and_forces_remaining_services() {
    let (rt, manual) = manual_runtime();
    let start = manual.now();
    let calls = Calls::default();
    let mut services = Services::new();
    for name in ["a", "b", "c"] {
        let mut service = Probe::new(name, &calls);
        service.stop = Stop::Wait;
        services.add(service, &[]).unwrap();
    }
    services.timeout("b", Duration::from_secs(15)).unwrap();
    services.timeout("c", Duration::from_secs(1)).unwrap();
    let total = Duration::from_secs(3);
    let (shutdown, handle) = Shutdown::manual();
    handle.trigger();
    let report = run(&rt, services, shutdown.timeout(total));
    assert_eq!(
        report.stopped,
        ["c", "b", "a"].map(|name| stopped(name, Outcome::Forced))
    );
    assert_eq!(manual.now(), start + total);
    let calls = calls.lock().unwrap();
    assert_eq!(
        calls[3..],
        [
            Call::Stop("c", start + Duration::from_secs(1)),
            Call::PollStop("c"),
            Call::DropStop("c"),
            Call::Force("c"),
            Call::Stop("b", start + total),
            Call::PollStop("b"),
            Call::DropStop("b"),
            Call::Force("b"),
            Call::Stop("a", start + total),
            Call::DropStop("a"),
            Call::Force("a"),
        ]
    );
}

#[test]
fn cross_thread_handle_wakes_shutdown_and_the_first_request_wins() {
    let rt = Runtime::current_thread().unwrap();
    for first in [
        Trigger::Manual,
        Trigger::Fault {
            service: "worker".into(),
            reason: "failed".into(),
        },
    ] {
        let (shutdown, handle) = Shutdown::manual();
        let fault_first = matches!(first, Trigger::Fault { .. });
        let (notify, wait) = mpsc::channel();
        let producer = thread::spawn(move || {
            wait.recv_timeout(WAIT).unwrap();
            let other_handle = handle.clone();
            if fault_first {
                handle.fault("worker", "failed");
                other_handle.trigger();
            } else {
                handle.trigger();
                other_handle.fault("worker", "failed");
            }
        });
        let report = rt
            .block_on(LoopId(0), async {
                let mut run = pin!(Services::new().run(&rt, shutdown));
                let mut notify = Some(notify);
                timeout(
                    WAIT,
                    poll_fn(|cx| {
                        let polled = run.as_mut().poll(cx);
                        if let Some(notify) = notify.take() {
                            assert!(polled.is_pending());
                            notify.send(()).unwrap();
                        }
                        polled
                    }),
                )
                .await
                .unwrap()
            })
            .unwrap();
        producer.join().unwrap();
        assert_eq!(report.trigger, first);
        assert_eq!(report.failure, None);
    }
}

struct BlockingStart {
    entered: Option<oneshot::Sender<()>>,
    wait: Option<mpsc::Receiver<()>>,
}

impl Service for BlockingStart {
    fn name(&self) -> &str {
        "blocking"
    }

    fn start<'a>(&'a mut self, _rt: &'a Runtime) -> BoxFuture<'a, Result<(), ServiceError>> {
        let entered = self.entered.take().unwrap();
        let wait = self.wait.take().unwrap();
        Box::pin(async move {
            spawn_blocking(move || {
                entered.send(()).unwrap();
                wait.recv_timeout(WAIT)
            })
            .await??;
            Ok(())
        })
    }

    fn stop<'a>(
        &'a mut self,
        _rt: &'a Runtime,
        _deadline: Instant,
    ) -> BoxFuture<'a, Result<(), ServiceError>> {
        Box::pin(async { Ok(()) })
    }
}

#[test]
fn blocking_initialization_allows_a_local_task_to_keep_running() {
    let rt = Runtime::current_thread().unwrap();
    let (entered, started) = oneshot::channel();
    let (release, wait) = mpsc::channel();
    let (shutdown, handle) = Shutdown::manual();
    let mut services = Services::new();
    services
        .add(
            BlockingStart {
                entered: Some(entered),
                wait: Some(wait),
            },
            &[],
        )
        .unwrap();
    let report = rt
        .block_on(LoopId(0), async {
            let peer = spawn_local(async move {
                started.await.unwrap();
                handle.trigger();
                release.send(()).unwrap();
            });
            let report = timeout(WAIT, services.run(&rt, shutdown)).await.unwrap();
            peer.await.unwrap();
            report
        })
        .unwrap();
    assert_eq!(report.started, ["blocking"]);
    assert_eq!(report.stopped, [stopped("blocking", Outcome::Stopped)]);
    assert_eq!(report.trigger, Trigger::Manual);
}
