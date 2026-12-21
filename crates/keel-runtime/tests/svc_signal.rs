use std::io;
use std::time::{Duration, Instant};

use keel_runtime::{
    BoxFuture, LoopId, Outcome, Runtime, Service, ServiceError, Services, Shutdown, Trigger,
    block_signals, signals, spawn_local, timeout,
};
use libc::{SIGKILL, SIGUSR1, SIGUSR2, c_int};

const WAIT: Duration = Duration::from_secs(5);
const TEST_SIGNALS: &[c_int] = &[SIGUSR1, SIGUSR2];

// Process-directed signals must be blocked before the test harness creates
// its threads. A constructor keeps this mask private to the test binary.
#[used]
#[unsafe(link_section = ".init_array")]
static INIT: extern "C" fn() = block_test_signals;

extern "C" fn block_test_signals() {
    if block_signals(TEST_SIGNALS).is_err() {
        // SAFETY: _exit terminates the process without running exit handlers.
        unsafe { libc::_exit(1) };
    }
}

fn send(signal: c_int) {
    // SAFETY: getpid targets this process, which inherited the test mask.
    assert_eq!(unsafe { libc::kill(libc::getpid(), signal) }, 0);
}

struct ListenerService;

impl Service for ListenerService {
    fn name(&self) -> &str {
        "listener"
    }

    fn start<'a>(&'a mut self, _rt: &'a Runtime) -> BoxFuture<'a, Result<(), ServiceError>> {
        Box::pin(async {
            spawn_local(async { send(SIGUSR1) });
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
fn receives_process_signals_and_shuts_services_down() {
    let rt = Runtime::current_thread().unwrap();
    let mut listener = rt
        .block_on(LoopId(0), async {
            let error = signals(&[SIGKILL]).err().unwrap();
            assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
            assert!(error.to_string().contains("must be blocked"));
            signals(TEST_SIGNALS).unwrap()
        })
        .unwrap();
    let other = Runtime::current_thread().unwrap();
    assert_eq!(other.block_on(LoopId(0), listener.recv()).unwrap(), None);

    rt.block_on(LoopId(0), async move {
        for signal in [SIGUSR1, SIGUSR2] {
            spawn_local(async move { send(signal) });
            assert_eq!(timeout(WAIT, listener.recv()).await.unwrap(), Some(signal));
        }
    })
    .unwrap();

    let mut services = Services::new();
    services.add(ListenerService, &[]).unwrap();
    let shutdown = Shutdown::signals(TEST_SIGNALS).unwrap();
    let report = rt
        .block_on(LoopId(0), async {
            timeout(WAIT, services.run(&rt, shutdown)).await.unwrap()
        })
        .unwrap();
    assert_eq!(report.trigger, Trigger::Signal(SIGUSR1));
    assert_eq!(report.started, ["listener"]);
    assert_eq!(report.stopped, [("listener".into(), Outcome::Stopped)]);
    assert_eq!(report.failure, None);

    let shutdown = Shutdown::signals(TEST_SIGNALS).unwrap();
    shutdown.handle().trigger();
    let report = rt
        .block_on(LoopId(0), Services::new().run(&rt, shutdown))
        .unwrap();
    assert_eq!(report.trigger, Trigger::Manual);
}
