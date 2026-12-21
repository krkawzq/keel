//! Release microbenchmarks for the public runtime API.
//!
//! cargo bench -p keel-runtime --bench event_loop -- wake --loop-cpu 18 --peer-cpu 20

use std::cell::RefCell;
use std::future::{Future, Ready, poll_fn, ready};
use std::io::{self, Read, Write};
use std::mem::size_of;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::net::UnixStream;
use std::pin::{Pin, pin};
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};
use std::task::{Context, Poll, Wake, Waker};
use std::thread;
use std::time::{Duration, Instant};

use keel_runtime::cpu::{Topology, set_thread_affinity};
use keel_runtime::sync::oneshot;
use keel_runtime::{
    AsyncFd, Budget, Cx, FdSource, Flow, Interest, JoinHandle, Local, LoopConfig, LoopId,
    LoopStats, Registrar, Runtime, Source, Step, now, sleep, sleep_until, spawn_local,
};

const LOOP: LoopId = LoopId(0);
const SPIN: Duration = Duration::from_micros(50);
const GAP: Duration = Duration::from_micros(200);
const WARMUP: usize = 100;
const WAIT_TIMEOUT: Duration = Duration::from_secs(5);
const FD_SAMPLES: usize = 5_000;

/// Runtime wakeups, event-loop scheduling, timers and spawning.
/// The all suite excludes gap and pressure and only runs back-to-back FD samples.
#[derive(clap::Parser)]
struct Args {
    #[arg(value_enum, default_value = "all")]
    case: Case,
    #[arg(long)]
    loop_cpu: Option<usize>,
    #[arg(long)]
    peer_cpu: Option<usize>,
    #[arg(long, default_value_t = 5000, value_parser = keel_bench::count)]
    wake_samples: usize,
    #[arg(long, default_value_t = 200_000, value_parser = keel_bench::count)]
    gap_samples: usize,
    /// At least 5,000 samples per mode.
    #[arg(long, default_value_t = FD_SAMPLES, value_parser = keel_bench::count)]
    fd_samples: usize,
}

#[derive(Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
enum Case {
    Wake,
    Gap,
    Fd,
    Timer,
    Pressure,
    Idle,
    Round,
    Timers100k,
    Spawn,
    All,
}

struct Options {
    case: Case,
    loop_cpu: usize,
    peer_cpu: usize,
    wake_samples: usize,
    gap_samples: usize,
    fd_samples: usize,
}

impl Args {
    fn resolve(self) -> Result<Options, &'static str> {
        let Self {
            case,
            loop_cpu,
            peer_cpu,
            wake_samples,
            gap_samples,
            fd_samples,
        } = self;
        if fd_samples < FD_SAMPLES
            || wake_samples.max(gap_samples).max(fd_samples) > usize::MAX - WARMUP
        {
            return Err("invalid sample count (fd requires at least 5000)");
        }
        let topology = Topology::detect().unwrap();
        let cpus = topology.cpus();
        let loop_cpu = loop_cpu.unwrap_or(cpus[0].id);
        let loop_info = cpus
            .iter()
            .find(|cpu| cpu.id == loop_cpu)
            .ok_or("loop CPU must be allowed")?;
        let siblings = topology.siblings(loop_cpu);
        let distinct = |id| id != loop_cpu && !siblings.contains(&id);
        let cross_thread = matches!(
            case,
            Case::Wake | Case::Gap | Case::Fd | Case::Spawn | Case::All
        );
        let peer_cpu = if cross_thread {
            let peer_cpu = peer_cpu
                .or_else(|| {
                    cpus.iter()
                        .filter(|cpu| distinct(cpu.id))
                        .min_by_key(|cpu| cpu.node != loop_info.node)
                        .map(|cpu| cpu.id)
                })
                .ok_or("two physical cores are required")?;
            if !distinct(peer_cpu) {
                return Err("loop and peer must use different physical cores");
            }
            peer_cpu
        } else {
            peer_cpu.unwrap_or(loop_cpu)
        };
        if !cpus.iter().any(|cpu| cpu.id == peer_cpu) {
            return Err("peer CPU must be allowed");
        }
        Ok(Options {
            case,
            loop_cpu,
            peer_cpu,
            wake_samples,
            gap_samples,
            fd_samples,
        })
    }
}

#[derive(Clone, Copy)]
enum SpinMode {
    Off,
    Fixed50,
    Default,
}

impl SpinMode {
    const ALL: [Self; 3] = [Self::Off, Self::Fixed50, Self::Default];

    fn label(self) -> &'static str {
        match self {
            Self::Off => "0",
            Self::Fixed50 => "50",
            Self::Default => "default",
        }
    }
}

fn runtime(config: LoopConfig, cpu: usize, spin: SpinMode) -> Runtime {
    let config = match spin {
        SpinMode::Off => config.spin(Duration::ZERO),
        SpinMode::Fixed50 => config.spin(SPIN),
        SpinMode::Default => config,
    };
    Runtime::builder()
        .add_loop(config.cpus([cpu]))
        .build()
        .unwrap()
}

fn loop_stats(runtime: &Runtime) -> LoopStats {
    runtime.stats().loops.pop().unwrap()
}

fn spin_details(before: &LoopStats, after: &LoopStats) -> String {
    let busy = (after.busy - before.busy).as_secs_f64();
    let sleeping = (after.sleeping - before.sleeping).as_secs_f64();
    let spins = after.spins - before.spins;
    let hits = after.spin_hits - before.spin_hits;
    let hit_rate = if spins == 0 {
        "n/a".to_string()
    } else {
        format!("{:.2}%", 100.0 * hits as f64 / spins as f64)
    };
    format!(
        "busy={:.2}% spins={spins} spin_hits={hits} hit_rate={hit_rate}",
        100.0 * busy / (busy + sleeping)
    )
}

fn ns(d: Duration) -> f64 {
    d.as_secs_f64() * 1e9
}

fn latency(unit: &'static str, mode: &str, mut samples: Vec<f64>, details: &str) {
    let stats = keel_bench::Latency::measure(unit, &mut samples);
    println!("latency mode={mode:?} {stats} {details}");
}

#[derive(Default)]
struct LocalWake {
    sender: Option<Waker>,
    receiver: Option<Waker>,
    sent: Option<Instant>,
}

fn local_wake(cpu: usize, spin: SpinMode, n: usize) -> (Vec<f64>, String) {
    let runtime = runtime(LoopConfig::current("local-wake"), cpu, spin);
    let samples = runtime
        .block_on(LOOP, async {
            let count = n + WARMUP;
            let slot = Rc::new(RefCell::new(LocalWake::default()));
            let inbound = slot.clone();
            let mut received = 0;
            let mut samples = Vec::with_capacity(n);
            let receiver = spawn_local(poll_fn(move |cx| {
                let observed = Instant::now();
                let mut slot = inbound.borrow_mut();
                if let Some(sent) = slot.sent.take() {
                    if received >= WARMUP {
                        samples.push(ns(observed.duration_since(sent)));
                    }
                    received += 1;
                    if received == count {
                        return Poll::Ready(std::mem::take(&mut samples));
                    }
                }
                slot.receiver = Some(cx.waker().clone());
                if let Some(sender) = slot.sender.take() {
                    sender.wake();
                }
                Poll::Pending
            }));
            let mut remaining = count;
            let sender = spawn_local(poll_fn(move |cx| {
                let mut slot = slot.borrow_mut();
                if let Some(receiver) = slot.receiver.take() {
                    slot.sent = Some(Instant::now());
                    receiver.wake();
                    remaining -= 1;
                    if remaining == 0 {
                        return Poll::Ready(());
                    }
                }
                slot.sender = Some(cx.waker().clone());
                Poll::Pending
            }));
            sender.await.unwrap();
            receiver.await.unwrap()
        })
        .unwrap();
    let details = spin_details(&LoopStats::default(), &loop_stats(&runtime));
    (samples, details)
}

struct ReadEpoll(OwnedFd);

impl ReadEpoll {
    fn new(fd: &impl AsRawFd) -> Self {
        // SAFETY: epoll_create1 transfers ownership of a fresh descriptor on success.
        let epoll = unsafe {
            let raw = libc::epoll_create1(libc::EPOLL_CLOEXEC);
            assert!(raw >= 0, "epoll_create1: {}", io::Error::last_os_error());
            OwnedFd::from_raw_fd(raw)
        };
        let mut event = libc::epoll_event {
            events: libc::EPOLLIN as u32,
            u64: 0,
        };
        // SAFETY: The descriptors and event registration stay live through epoll_ctl.
        let ret = unsafe {
            libc::epoll_ctl(
                epoll.as_raw_fd(),
                libc::EPOLL_CTL_ADD,
                fd.as_raw_fd(),
                &mut event,
            )
        };
        assert_eq!(ret, 0, "epoll_ctl: {}", io::Error::last_os_error());
        Self(epoll)
    }

    fn wait(&self, timeout_ms: i32) {
        let mut event = libc::epoll_event { events: 0, u64: 0 };
        loop {
            // SAFETY: epoll_wait has room for one event and the descriptor stays live.
            let ret = unsafe { libc::epoll_wait(self.0.as_raw_fd(), &mut event, 1, timeout_ms) };
            if ret == 1 {
                return;
            }
            assert_ne!(ret, 0, "epoll_wait timed out");
            let err = io::Error::last_os_error();
            assert!(
                ret == -1 && err.kind() == io::ErrorKind::Interrupted,
                "epoll_wait: {ret} {err}"
            );
        }
    }
}

struct Event {
    fd: OwnedFd,
    epoll: ReadEpoll,
}

impl Event {
    fn new() -> Self {
        // SAFETY: eventfd transfers ownership of a fresh descriptor on success.
        let fd = unsafe {
            let raw = libc::eventfd(0, libc::EFD_CLOEXEC | libc::EFD_NONBLOCK);
            assert!(raw >= 0, "eventfd: {}", io::Error::last_os_error());
            OwnedFd::from_raw_fd(raw)
        };
        let epoll = ReadEpoll::new(&fd);
        Self { fd, epoll }
    }

    fn signal(&self) {
        let one = 1_u64;
        loop {
            // SAFETY: eventfd reads exactly eight bytes from the initialized stack value.
            let ret = unsafe {
                libc::write(
                    self.fd.as_raw_fd(),
                    (&raw const one).cast(),
                    size_of::<u64>(),
                )
            };
            if ret == size_of::<u64>() as isize {
                return;
            }
            let err = io::Error::last_os_error();
            assert!(
                ret == -1 && err.kind() == io::ErrorKind::Interrupted,
                "eventfd write: {ret} {err}"
            );
        }
    }

    fn wait(&self) {
        self.epoll.wait(WAIT_TIMEOUT.as_millis() as i32);
        let mut value = 0_u64;
        loop {
            // SAFETY: value is a live eight-byte destination for eventfd read.
            let ret = unsafe {
                libc::read(
                    self.fd.as_raw_fd(),
                    (&raw mut value).cast(),
                    size_of::<u64>(),
                )
            };
            if ret == size_of::<u64>() as isize {
                assert_eq!(value, 1, "one request per acknowledgement");
                return;
            }
            let err = io::Error::last_os_error();
            assert!(
                ret == -1 && err.kind() == io::ErrorKind::Interrupted,
                "eventfd read: {ret} {err}"
            );
        }
    }
}

struct PingPong {
    epoch: Instant,
    sent_ns: AtomicU64,
    ack: Event,
}

impl PingPong {
    fn new() -> Self {
        Self {
            epoch: Instant::now(),
            sent_ns: AtomicU64::new(0),
            ack: Event::new(),
        }
    }

    fn send(&self, n: usize, gap: Duration, mut wake: impl FnMut()) {
        for _ in 0..n + WARMUP {
            if !gap.is_zero() {
                thread::sleep(gap);
            }
            self.sent_ns
                .store(self.epoch.elapsed().as_nanos() as u64, Ordering::Release);
            wake();
            self.ack.wait();
        }
    }

    fn observe(&self, seen: Instant) -> f64 {
        let sent = self.sent_ns.load(Ordering::Acquire);
        let seen = seen.duration_since(self.epoch).as_nanos() as u64;
        assert!(
            sent != 0 && seen >= sent,
            "wake arrived before the send timestamp"
        );
        (seen - sent) as f64
    }
}

struct WakeMeasurement {
    samples: Vec<f64>,
    busy_pct: f64,
}

struct WakeSamples {
    target: usize,
    warmup: usize,
    samples: Vec<f64>,
    wall_start: Instant,
    cpu_start: u64,
}

impl WakeSamples {
    fn new(target: usize) -> Self {
        Self {
            target,
            warmup: WARMUP,
            samples: Vec::with_capacity(target),
            wall_start: Instant::now(),
            cpu_start: 0,
        }
    }

    fn record(&mut self, elapsed_ns: f64) -> Option<WakeMeasurement> {
        if self.warmup != 0 {
            self.warmup -= 1;
            if self.warmup == 0 {
                // Align the receiver's CPU and wall clocks before acknowledging the last warmup.
                self.wall_start = Instant::now();
                self.cpu_start = thread_cpu_ns();
            }
            return None;
        }
        self.samples.push(elapsed_ns);
        (self.samples.len() == self.target).then(|| {
            let cpu_ns = thread_cpu_ns() - self.cpu_start;
            WakeMeasurement {
                samples: std::mem::take(&mut self.samples),
                busy_pct: 100.0 * cpu_ns as f64 / ns(self.wall_start.elapsed()),
            }
        })
    }
}

fn cross_wake(
    loop_cpu: usize,
    spin: SpinMode,
    gap: Duration,
    n: usize,
) -> (WakeMeasurement, String) {
    let runtime = runtime(LoopConfig::thread("cross-wake"), loop_cpu, spin);
    let ping = Arc::new(PingPong::new());
    let inbound = ping.clone();
    let (ready_tx, ready_rx) = mpsc::channel();
    let mut first_poll = Some(ready_tx);
    let mut samples = WakeSamples::new(n);
    let receiver = runtime.loop_handle(LOOP).spawn(poll_fn(move |cx| {
        let seen = Instant::now();
        if let Some(ready) = first_poll.take() {
            ready.send(cx.waker().clone()).unwrap();
            return Poll::Pending;
        }
        let measurement = samples.record(inbound.observe(seen));
        inbound.ack.signal();
        if let Some(measurement) = measurement {
            return Poll::Ready(measurement);
        }
        Poll::Pending
    }));
    let waker = ready_rx.recv_timeout(WAIT_TIMEOUT).unwrap();
    let before = loop_stats(&runtime);
    ping.send(n, gap, || waker.wake_by_ref());
    let samples = wait_on_thread(receiver).unwrap();
    let after = loop_stats(&runtime);
    let details = format!(
        "writes={} suppressed={} {}",
        after.eventfd_writes - before.eventfd_writes,
        after.eventfd_suppressed - before.eventfd_suppressed,
        spin_details(&before, &after)
    );
    (samples, details)
}

fn raw_wake(loop_cpu: usize, gap: Duration, n: usize) -> WakeMeasurement {
    let ping = PingPong::new();
    let request = Event::new();
    thread::scope(|scope| {
        let receiver = scope.spawn(|| {
            set_thread_affinity(&[loop_cpu]).unwrap();
            let mut samples = WakeSamples::new(n);
            loop {
                request.wait();
                let measurement = samples.record(ping.observe(Instant::now()));
                ping.ack.signal();
                if let Some(measurement) = measurement {
                    break measurement;
                }
            }
        });
        ping.send(n, gap, || request.signal());
        receiver.join().unwrap()
    })
}

fn bench_wake(options: &Options) {
    println!("wake latency, {WARMUP} warmup handoffs per mode");
    for spin in SpinMode::ALL {
        let spin_label = spin.label();
        let spin_unit = if matches!(spin, SpinMode::Default) {
            ""
        } else {
            " us"
        };
        let (samples, details) = local_wake(options.loop_cpu, spin, options.wake_samples);
        latency(
            "ns",
            &format!("local spin={spin_label}{spin_unit}"),
            samples,
            &details,
        );
        for (name, gap) in [("back-to-back", Duration::ZERO), ("sleep-gap", GAP)] {
            let (result, details) = cross_wake(options.loop_cpu, spin, gap, options.wake_samples);
            latency(
                "ns",
                &format!("cross {name} spin={spin_label}"),
                result.samples,
                &details,
            );
        }
    }
    for (name, gap) in [("back-to-back", Duration::ZERO), ("sleep-gap", GAP)] {
        latency(
            "ns",
            &format!("eventfd+epoll {name}"),
            raw_wake(options.loop_cpu, gap, options.wake_samples).samples,
            "",
        );
    }
}

fn bench_gap(options: &Options) {
    println!(
        "cross-thread wake latency, sleep gap {} us, {WARMUP} warmup handoffs per mode",
        GAP.as_micros()
    );
    println!("busy = receiver thread CPU time / wall time");
    for spin in [SpinMode::Off, SpinMode::Default] {
        let (result, _) = cross_wake(options.loop_cpu, spin, GAP, options.gap_samples);
        latency(
            "ns",
            &format!("runtime spin={}", spin.label()),
            result.samples,
            &format!("busy={:.2}%", result.busy_pct),
        );
    }
    let result = raw_wake(options.loop_cpu, GAP, options.gap_samples);
    latency(
        "ns",
        "eventfd+epoll",
        result.samples,
        &format!("busy={:.2}%", result.busy_pct),
    );
}

const FD_FRAME: [u8; 64] = [0xa5; 64];

struct FdRoundTrips {
    socket: UnixStream,
    reply: [u8; FD_FRAME.len()],
    received: usize,
    sent: Option<Instant>,
    warmup: usize,
    target: usize,
    samples: Vec<f64>,
}

impl FdRoundTrips {
    fn new(socket: UnixStream, target: usize) -> Self {
        Self {
            socket,
            reply: [0; FD_FRAME.len()],
            received: 0,
            sent: None,
            warmup: WARMUP,
            target,
            samples: Vec::with_capacity(target),
        }
    }

    fn send(&mut self) {
        assert!(self.sent.is_none(), "open request");
        self.sent = Some(Instant::now());
        // One frame is in flight, so each new write starts with an empty send buffer.
        self.socket.write_all(&FD_FRAME).unwrap();
    }

    fn receive(&mut self) -> bool {
        while self.received < self.reply.len() {
            match self.socket.read(&mut self.reply[self.received..]) {
                Ok(0) => panic!("echo socket closed with an incomplete reply"),
                Ok(n) => self.received += n,
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => return false,
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err) => panic!("reading echo: {err}"),
            }
        }
        let elapsed = self.sent.take().unwrap().elapsed();
        assert_eq!(self.reply, FD_FRAME);
        self.received = 0;
        if self.warmup == 0 {
            self.samples.push(elapsed.as_secs_f64() * 1e6);
        } else {
            self.warmup -= 1;
        }
        true
    }

    fn done(&self) -> bool {
        self.samples.len() == self.target
    }
}

async fn async_fd_round_trips(mut ping: FdRoundTrips) -> Vec<f64> {
    let fd = AsyncFd::new(ping.socket.as_raw_fd(), Interest::READABLE).unwrap();
    while !ping.done() {
        ping.send();
        loop {
            let mut ready = fd.readable().await.unwrap();
            let complete = ping.receive();
            // Rearm before sending again so every reply is delivered through readiness.
            ready.clear_ready();
            if complete {
                break;
            }
        }
    }
    ping.samples
}

async fn source_fd_round_trips(mut ping: FdRoundTrips) -> Vec<f64> {
    let (done, receiver) = oneshot::channel();
    let mut done = Some(done);
    let mut first = true;
    let source = FdSource::new("fd-echo", ping.socket.as_raw_fd(), move |_| {
        // FdSource schedules a first step after registration to start the exchange.
        if first {
            ping.send();
            first = false;
        } else if ping.receive() {
            if ping.done() {
                done.take()
                    .unwrap()
                    .send(std::mem::take(&mut ping.samples))
                    .unwrap();
                return Step::done();
            }
            ping.send();
        }
        Step::idle()
    });
    let handle = Local::current().attach(source);
    let samples = receiver.await.unwrap();
    assert!(handle.is_finished());
    samples
}

#[derive(Clone, Copy)]
enum FdDriver {
    AsyncFd,
    Source,
}

impl FdDriver {
    fn label(self) -> &'static str {
        match self {
            Self::AsyncFd => "AsyncFd",
            Self::Source => "FdSource",
        }
    }
}

fn runtime_fd(
    loop_cpu: usize,
    spin: SpinMode,
    driver: FdDriver,
    ping: FdRoundTrips,
) -> (Vec<f64>, String) {
    let runtime = runtime(LoopConfig::current(driver.label()), loop_cpu, spin);
    let samples = runtime
        .block_on(LOOP, async move {
            match driver {
                FdDriver::AsyncFd => spawn_local(async_fd_round_trips(ping)).await.unwrap(),
                FdDriver::Source => source_fd_round_trips(ping).await,
            }
        })
        .unwrap();
    let details = spin_details(&LoopStats::default(), &loop_stats(&runtime));
    (samples, details)
}

fn epoll_fd(loop_cpu: usize, mut ping: FdRoundTrips) -> (Vec<f64>, String) {
    thread::spawn(move || {
        set_thread_affinity(&[loop_cpu]).unwrap();
        let poll = ReadEpoll::new(&ping.socket);
        let start = Instant::now();
        let mut sleeping = Duration::ZERO;
        while !ping.done() {
            ping.send();
            loop {
                let wait_start = Instant::now();
                poll.wait(-1);
                sleeping += wait_start.elapsed();
                if ping.receive() {
                    break;
                }
            }
        }
        let elapsed = start.elapsed().as_secs_f64();
        let busy = 100.0 * (1.0 - sleeping.as_secs_f64() / elapsed);
        (ping.samples, format!("busy={busy:.2}%"))
    })
    .join()
    .unwrap()
}

fn fd_echo(
    options: &Options,
    gap: Duration,
    driver: impl FnOnce(FdRoundTrips) -> (Vec<f64>, String),
) -> (Vec<f64>, String) {
    let (socket, mut peer) = UnixStream::pair().unwrap();
    socket.set_nonblocking(true).unwrap();
    peer.set_read_timeout(Some(WAIT_TIMEOUT)).unwrap();
    peer.set_write_timeout(Some(WAIT_TIMEOUT)).unwrap();
    thread::scope(|scope| {
        let echo = scope.spawn(move || {
            set_thread_affinity(&[options.peer_cpu]).unwrap();
            let mut frame = [0; FD_FRAME.len()];
            for _ in 0..options.fd_samples + WARMUP {
                peer.read_exact(&mut frame).unwrap();
                if !gap.is_zero() {
                    thread::sleep(gap);
                }
                peer.write_all(&frame).unwrap();
            }
        });
        let result = driver(FdRoundTrips::new(socket, options.fd_samples));
        echo.join().unwrap();
        result
    })
}

fn bench_fd(options: &Options) {
    for (label, gap) in [
        ("back-to-back", Duration::ZERO),
        ("peer sleeps 200 us", GAP),
    ] {
        if !gap.is_zero() && options.case == Case::All {
            break;
        }
        println!(
            "fd round trip, {} B, {label}, {WARMUP} warmup round trips per mode",
            FD_FRAME.len()
        );
        for spin in SpinMode::ALL {
            if matches!(spin, SpinMode::Fixed50) {
                let (samples, details) =
                    fd_echo(options, gap, |ping| epoll_fd(options.loop_cpu, ping));
                latency("us", "epoll(-1)", samples, &details);
            }
            for driver in [FdDriver::AsyncFd, FdDriver::Source] {
                let (samples, details) = fd_echo(options, gap, |ping| {
                    runtime_fd(options.loop_cpu, spin, driver, ping)
                });
                latency(
                    "us",
                    &format!("{} spin={}", driver.label(), spin.label()),
                    samples,
                    &details,
                );
            }
        }
    }
}

fn bench_timer(options: &Options) {
    println!("sleep deadline overshoot, {WARMUP} warmup timers per mode");
    for spin in SpinMode::ALL {
        for (duration_us, n) in [(10, 2_000), (100, 2_000), (1_000, 500)] {
            let runtime = runtime(LoopConfig::current("timer"), options.loop_cpu, spin);
            let period = Duration::from_micros(duration_us);
            let timer_runtime = runtime.clone();
            let (samples, early, before) = runtime
                .block_on(LOOP, async move {
                    spawn_local(async move {
                        let mut samples = Vec::with_capacity(n);
                        for _ in 0..WARMUP {
                            sleep(period).await;
                        }
                        let before = loop_stats(&timer_runtime);
                        let mut early = 0;
                        for _ in 0..n {
                            let timer = sleep(period);
                            let deadline = timer.deadline();
                            timer.await;
                            let seen = Instant::now();
                            let us = match seen.checked_duration_since(deadline) {
                                Some(late) => ns(late) / 1_000.0,
                                None => {
                                    early += 1;
                                    -ns(deadline.duration_since(seen)) / 1_000.0
                                }
                            };
                            samples.push(us);
                        }
                        (samples, early, before)
                    })
                    .await
                    .unwrap()
                })
                .unwrap();
            let after = loop_stats(&runtime);
            let details = format!("early={early} {}", spin_details(&before, &after));
            latency(
                "us",
                &format!("sleep {duration_us} us spin={}", spin.label()),
                samples,
                &details,
            );
            assert_eq!(early, 0, "timer fired before its deadline");
        }
    }
}

/// Hold one CPU callback continuously runnable while a second task sleeps.
/// The workload intentionally excludes OS wake latency and sleeping threads.
fn bench_pressure(options: &Options) {
    println!("50 us timer overshoot during continuously runnable 2 us callbacks");
    for budget_us in [0, 50, 10] {
        let config = LoopConfig::current("pressure").round_budget(Duration::from_micros(budget_us));
        let rt = runtime(config, options.loop_cpu, SpinMode::Default);
        let samples = rt
            .block_on(LOOP, async {
                let busy = spawn_local(poll_fn(|cx| {
                    let start = Instant::now();
                    while start.elapsed() < Duration::from_micros(2) {
                        std::hint::spin_loop();
                    }
                    cx.waker().wake_by_ref();
                    Poll::<()>::Pending
                }));
                let result = spawn_local(async {
                    let mut samples = Vec::with_capacity(1000);
                    for i in 0..(1000 + WARMUP) {
                        let timer = sleep(Duration::from_micros(50));
                        let deadline = timer.deadline();
                        timer.await;
                        let elapsed = Instant::now()
                            .checked_duration_since(deadline)
                            .expect("timer fired early");
                        if i >= WARMUP {
                            samples.push(ns(elapsed) / 1000.0);
                        }
                    }
                    samples
                })
                .await
                .unwrap();
                busy.abort();
                let _ = busy.await;
                result
            })
            .unwrap();
        let after = loop_stats(&rt);
        latency(
            "us",
            &format!("round budget={budget_us} us"),
            samples,
            &format!(
                "time_yields={} {}",
                after.time_yields,
                spin_details(&LoopStats::default(), &after)
            ),
        );
    }
}

fn bench_idle(options: &Options) {
    let runtime = runtime(
        LoopConfig::current("idle"),
        options.loop_cpu,
        SpinMode::Default,
    );
    runtime
        .block_on(LOOP, async { sleep(Duration::from_secs(1)).await })
        .unwrap();
    let stats = loop_stats(&runtime);
    println!(
        "idle 1 s spin=default rounds={} {}",
        stats.rounds,
        spin_details(&LoopStats::default(), &stats)
    );
}

const REPEATS: usize = 64;
const ROUND_BATCH: usize = 4_096;
const SPAWN_BATCH: usize = 1_024;
const WARMUP_BATCHES: usize = 4;

struct Entries {
    since: Instant,
    entries: usize,
    batches: usize,
    samples: Vec<f64>,
}

impl Entries {
    fn new() -> Self {
        Self {
            since: Instant::now(),
            entries: 0,
            batches: 0,
            samples: Vec::with_capacity(REPEATS),
        }
    }

    fn enter(&mut self) -> Option<Vec<f64>> {
        if self.entries == 0 {
            self.since = Instant::now();
        }
        self.entries += 1;
        if (self.entries - 1).is_multiple_of(ROUND_BATCH) && self.entries > 1 {
            let observed = Instant::now();
            if self.batches >= WARMUP_BATCHES {
                self.samples
                    .push(ns(observed.duration_since(self.since)) / ROUND_BATCH as f64);
            }
            self.since = observed;
            self.batches += 1;
        }
        (self.samples.len() == REPEATS).then(|| std::mem::take(&mut self.samples))
    }
}

struct Again {
    entries: Entries,
    done: Option<oneshot::Sender<Vec<f64>>>,
}

impl Source for Again {
    fn attach(&mut self, _: &mut Registrar<'_>) -> io::Result<()> {
        Ok(())
    }

    fn drive(&mut self, _: &mut Cx<'_>) -> Flow {
        if let Some(samples) = self.entries.enter() {
            self.done.take().unwrap().send(samples).unwrap();
            Flow::Done
        } else {
            Flow::Again
        }
    }
}

fn bench_round(options: &Options) {
    println!("loop overhead, {ROUND_BATCH} entries per sample, {WARMUP_BATCHES} warmup batches");
    for tasks in [1, Budget::default().tasks] {
        for source in [false, true] {
            let config = LoopConfig::current("round").budget(Budget {
                tasks,
                ..Budget::default()
            });
            let runtime = runtime(config, options.loop_cpu, SpinMode::Off);
            let samples = runtime
                .block_on(LOOP, async {
                    if source {
                        let (done, receiver) = oneshot::channel();
                        let handle = Local::current().attach(Again {
                            entries: Entries::new(),
                            done: Some(done),
                        });
                        handle.wake();
                        let samples = receiver.await.unwrap();
                        assert!(handle.is_finished());
                        samples
                    } else {
                        let mut entries = Entries::new();
                        spawn_local(poll_fn(move |cx| {
                            if let Some(samples) = entries.enter() {
                                Poll::Ready(samples)
                            } else {
                                cx.waker().wake_by_ref();
                                Poll::Pending
                            }
                        }))
                        .await
                        .unwrap()
                    }
                })
                .unwrap();
            let name = if source {
                "Source Again"
            } else {
                "Future self-wake"
            };
            latency(
                "ns",
                &format!("{name} budget={tasks}"),
                samples,
                &format!(
                    "rounds={} entries={} including warmup",
                    loop_stats(&runtime).rounds,
                    (REPEATS + WARMUP_BATCHES) * ROUND_BATCH + 1
                ),
            );
        }
    }
}

struct TimerCompletions {
    remaining: AtomicUsize,
    first_cpu_ns: AtomicU64,
    task: Waker,
}

impl Wake for TimerCompletions {
    fn wake(self: Arc<Self>) {
        let previous = self.remaining.fetch_sub(1, Ordering::Relaxed);
        assert_ne!(previous, 0, "unexpected expiration after cancellation");
        if previous == TIMER_COUNT / 2 {
            self.first_cpu_ns.store(thread_cpu_ns(), Ordering::Relaxed);
        }
        if previous == 1 {
            self.task.wake_by_ref();
        }
    }
}

fn thread_cpu_ns() -> u64 {
    let mut time = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: time is writable and the kernel reads the calling thread's clock.
    let ret = unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut time) };
    assert_eq!(ret, 0, "thread CPU clock: {}", io::Error::last_os_error());
    time.tv_sec as u64 * 1_000_000_000 + time.tv_nsec as u64
}

const TIMER_COUNT: usize = 100_000;
const TIMER_BATCH: usize = 1_000;

fn bench_timers100k(options: &Options) {
    let runtime = runtime(
        LoopConfig::current("timers100k"),
        options.loop_cpu,
        SpinMode::Off,
    );
    let (insert, cancel, first, last, start, finished, cpu_ns) = runtime
        .block_on(LOOP, async {
            spawn_local(async {
                let mut timers = Vec::with_capacity(TIMER_COUNT);
                let mut insert = Vec::with_capacity(TIMER_COUNT / TIMER_BATCH);
                let mut cancel = Vec::with_capacity(TIMER_COUNT / 2 / TIMER_BATCH);
                let start = Instant::now();
                // Give registration and cancellation a head start, then use one deadline per µs.
                let base = now() + Duration::from_millis(50);
                let first = base + Duration::from_micros(1);
                let last = base + Duration::from_micros((TIMER_COUNT - 1) as u64);
                let completions = poll_fn(|cx| {
                    let completions = Arc::new(TimerCompletions {
                        remaining: AtomicUsize::new(TIMER_COUNT / 2),
                        first_cpu_ns: AtomicU64::new(0),
                        task: cx.waker().clone(),
                    });
                    // Also count expirations when multiple timers become due in the same round.
                    let waker = Waker::from(completions.clone());
                    let mut cx = Context::from_waker(&waker);
                    for chunk in 0..TIMER_COUNT / TIMER_BATCH {
                        let started = Instant::now();
                        for i in chunk * TIMER_BATCH..(chunk + 1) * TIMER_BATCH {
                            let mut timer = sleep_until(base + Duration::from_micros(i as u64));
                            assert!(Pin::new(&mut timer).poll(&mut cx).is_pending());
                            timers.push(Some(timer));
                        }
                        insert.push(ns(started.elapsed()) / TIMER_BATCH as f64);
                    }
                    for chunk in timers.chunks_mut(TIMER_BATCH * 2) {
                        let started = Instant::now();
                        for timer in chunk.iter_mut().step_by(2) {
                            drop(timer.take());
                        }
                        cancel.push(ns(started.elapsed()) / TIMER_BATCH as f64);
                    }
                    assert!(
                        Instant::now() < first,
                        "setup overlapped the deadline window"
                    );
                    Poll::Ready(completions)
                })
                .await;
                let finished = poll_fn(|_| {
                    if completions.remaining.load(Ordering::Relaxed) == 0 {
                        Poll::Ready(Instant::now())
                    } else {
                        Poll::Pending
                    }
                })
                .await;
                assert!(
                    finished >= last,
                    "timer batch finished before the last deadline"
                );
                let cpu_ns = thread_cpu_ns() - completions.first_cpu_ns.load(Ordering::Relaxed);
                (insert, cancel, first, last, start, finished, cpu_ns)
            })
            .await
            .unwrap()
        })
        .unwrap();
    let fired = loop_stats(&runtime).timers_expired as usize;
    assert_eq!(fired, TIMER_COUNT / 2);
    let total = |values: &[f64]| values.iter().sum::<f64>() * TIMER_BATCH as f64 / 1e6;
    println!(
        "{TIMER_COUNT} Sleep registrations, {} cancellations, {fired} wheel expirations",
        TIMER_COUNT / 2
    );
    let insert_total = total(&insert);
    let cancel_total = total(&cancel);
    latency(
        "ns",
        "insert",
        insert,
        &format!("total {insert_total:.3} ms"),
    );
    latency(
        "ns",
        "cancel",
        cancel,
        &format!("total {cancel_total:.3} ms"),
    );
    let expiration_ns = ns(finished.duration_since(first));
    println!(
        "expiration window {:.3} ms, {:.2} ns/timer wall time, last deadline to processed {:.2} us, total {:.3} ms",
        expiration_ns / 1e6,
        expiration_ns / fired as f64,
        ns(finished.duration_since(last)) / 1e3,
        ns(finished.duration_since(start)) / 1e6
    );
    println!(
        "loop CPU time from first expiration to completion {:.3} ms, {:.2} ns/timer",
        cpu_ns as f64 / 1e6,
        cpu_ns as f64 / fired as f64
    );
}

struct Unpark(thread::Thread);

impl Wake for Unpark {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.0.unpark();
    }
}

fn wait_on_thread<F: Future>(future: F) -> F::Output {
    let mut future = pin!(future);
    let waker = Waker::from(Arc::new(Unpark(thread::current())));
    let mut cx = Context::from_waker(&waker);
    let deadline = Instant::now() + WAIT_TIMEOUT;
    loop {
        if let Poll::Ready(value) = future.as_mut().poll(&mut cx) {
            return value;
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        assert!(!remaining.is_zero(), "task completion timed out");
        thread::park_timeout(remaining);
    }
}

async fn spawn_samples(spawn: impl Fn(Ready<()>) -> JoinHandle<()>) -> Vec<f64> {
    let mut samples = Vec::with_capacity(REPEATS);
    let mut tasks = Vec::with_capacity(SPAWN_BATCH);
    for batch in 0..REPEATS + WARMUP_BATCHES {
        let started = Instant::now();
        for _ in 0..SPAWN_BATCH {
            tasks.push(spawn(ready(())));
        }
        for task in tasks.drain(..) {
            task.await.unwrap();
        }
        if batch >= WARMUP_BATCHES {
            samples.push(ns(started.elapsed()) / SPAWN_BATCH as f64);
        }
    }
    samples
}

fn bench_spawn(options: &Options) {
    println!(
        "spawn through completion, {SPAWN_BATCH} empty tasks per batch, {WARMUP_BATCHES} warmup batches"
    );
    let local = runtime(
        LoopConfig::current("local-spawn"),
        options.loop_cpu,
        SpinMode::Off,
    );
    let samples = local.block_on(LOOP, spawn_samples(spawn_local)).unwrap();
    let throughput = |samples: &[f64]| 1e9 * samples.len() as f64 / samples.iter().sum::<f64>();
    let rate = throughput(&samples);
    latency("ns", "spawn_local", samples, &format!("{rate:.0} tasks/s"));
    let remote = runtime(
        LoopConfig::thread("remote-spawn"),
        options.loop_cpu,
        SpinMode::Off,
    );
    let handle = remote.loop_handle(LOOP);
    let samples = wait_on_thread(spawn_samples(|f| handle.spawn(f)));
    let rate = throughput(&samples);
    latency(
        "ns",
        "LoopHandle::spawn",
        samples,
        &format!("{rate:.0} tasks/s"),
    );
}

fn main() -> Result<(), &'static str> {
    let args: Args = keel_bench::parse(env!("CARGO_CRATE_NAME"));
    let options = args.resolve()?;
    set_thread_affinity(&[options.peer_cpu]).unwrap();
    println!(
        "loop CPU {}, peer CPU {}, enabled spin {} us, sleep gap {} us",
        options.loop_cpu,
        options.peer_cpu,
        SPIN.as_micros(),
        GAP.as_micros()
    );
    match options.case {
        Case::Wake => bench_wake(&options),
        Case::Gap => bench_gap(&options),
        Case::Fd => bench_fd(&options),
        Case::Timer => bench_timer(&options),
        Case::Pressure => bench_pressure(&options),
        Case::Idle => bench_idle(&options),
        Case::Round => bench_round(&options),
        Case::Timers100k => bench_timers100k(&options),
        Case::Spawn => bench_spawn(&options),
        Case::All => {
            bench_wake(&options);
            bench_fd(&options);
            bench_timer(&options);
            bench_idle(&options);
            bench_round(&options);
            bench_timers100k(&options);
            bench_spawn(&options);
        }
    }
    Ok(())
}
