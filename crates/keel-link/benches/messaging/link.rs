use std::fmt;
use std::hint::{black_box, spin_loop};
use std::marker::PhantomData;
use std::sync::Barrier;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use keel_link::{
    Addr, CallId, CallOpts, DialSpec, Endpoint, EndpointOpts, EpId, Error, Flush, Incoming, Link,
    LinkAddr, LinkConfig, Message, Method, PeerEvent, SendOpts, StreamKind, StreamOpts, WaitSet,
    Watch,
};
use serde::{Deserialize, Deserializer, Serialize, Serializer, de};

use super::support::{
    self, Allocations, Config, CpuSnapshot, Mode, PerfControl, ServerChild, ThreadCpu, Transport,
    monotonic_ns,
};
use super::{Result, TIMEOUT, fail};

const START: Method<Phase, ()> = Method::new("bench.start", 1);
const FINISH: Method<(), u64> = Method::new("bench.finish", 1);
const SERVER: &str = "bench-server";

trait PayloadStorage<const N: usize>: AsRef<[u8]> + AsMut<[u8]> + Send + 'static {
    fn filled() -> Self;
    fn copy_from(bytes: &[u8; N]) -> Self;
}

impl<const N: usize> PayloadStorage<N> for [u8; N] {
    fn filled() -> Self {
        [0x5a; N]
    }

    fn copy_from(bytes: &[u8; N]) -> Self {
        *bytes
    }
}

impl<const N: usize> PayloadStorage<N> for Vec<u8> {
    fn filled() -> Self {
        vec![0x5a; N]
    }

    fn copy_from(bytes: &[u8; N]) -> Self {
        bytes.to_vec()
    }
}

struct Body<const N: usize, T = [u8; N]>(T);

impl<const N: usize, T: PayloadStorage<N>> Body<N, T> {
    const MESSAGE: Message<Self> = Message::new("bench.message", 1);
    const RPC: Method<Self, Self> = Method::new("bench.rpc", 1);
    const STREAM: StreamKind<(), Self> = StreamKind::new("bench.stream", 1);

    fn new(sequence: usize, producer: usize, stamp: bool) -> Self {
        let mut storage = T::filled();
        let data = storage.as_mut();
        data[8..16].copy_from_slice(&(sequence as u64).to_le_bytes());
        data[16..24].copy_from_slice(&(producer as u64).to_le_bytes());
        if stamp {
            data[..8].copy_from_slice(&monotonic_ns().to_le_bytes());
        }
        Self(storage)
    }

    fn fields(&self) -> (u64, usize, usize) {
        let bytes = self.0.as_ref();
        let word = |i| u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap());
        (word(0), word(8) as usize, word(16) as usize)
    }

    fn validate(&self, expected: usize) -> Result<u64> {
        self.validate_from(expected, 0)
    }

    fn validate_from(&self, expected: usize, sender: usize) -> Result<u64> {
        let (stamp, sequence, producer) = self.fields();
        if sequence != expected || producer != sender || self.0.as_ref()[N - 1] != 0x5a {
            return Err(fail(format!(
                "invalid payload sequence {sequence}, expected {expected}"
            )));
        }
        Ok(stamp)
    }
}

impl<const N: usize, T: PayloadStorage<N>> Serialize for Body<N, T> {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_bytes(self.0.as_ref())
    }
}

impl<'de, const N: usize, T: PayloadStorage<N>> Deserialize<'de> for Body<N, T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct Bytes<const N: usize, T>(PhantomData<T>);
        impl<const N: usize, T: PayloadStorage<N>> de::Visitor<'_> for Bytes<N, T> {
            type Value = Body<N, T>;

            fn expecting(&self, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(fmt, "{N} bytes")
            }

            fn visit_bytes<E: de::Error>(
                self,
                bytes: &[u8],
            ) -> std::result::Result<Self::Value, E> {
                let data = bytes
                    .try_into()
                    .map_err(|_| E::invalid_length(bytes.len(), &self))?;
                Ok(Body(T::copy_from(data)))
            }
        }
        deserializer.deserialize_bytes(Bytes::<N, T>(PhantomData))
    }
}

// postcard prefixes the byte string with a 1-, 2-, or 3-byte varint.
macro_rules! with_body {
    ($config:expr, $function:ident($($arg:expr),* $(,)?)) => {
        match $config.body {
            64 => $function::<63, [u8; 63]>($config $(, $arg)*),
            1024 => $function::<1022, [u8; 1022]>($config $(, $arg)*),
            65536 => with_body!(@large $config, $function, 65533 $(, $arg)*),
            262144 => with_body!(@large $config, $function, 262141 $(, $arg)*),
            1048576 => with_body!(@large $config, $function, 1048573 $(, $arg)*),
            _ => unreachable!("body size was validated"),
        }
    };
    (@large $config:expr, $function:ident, $size:literal $(, $arg:expr)*) => {
        if $config.uses_byte_value() {
            $function::<$size, Vec<u8>>($config $(, $arg)*)
        } else {
            $function::<$size, [u8; $size]>($config $(, $arg)*)
        }
    };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum Phase {
    Warmup,
    Latency,
    Allocations,
}

impl Phase {
    const ALL: [Self; 3] = [Self::Warmup, Self::Latency, Self::Allocations];

    fn count(self, config: &Config) -> usize {
        if self == Self::Warmup {
            config.warmup
        } else {
            config.samples
        }
    }
}

struct Driver {
    link: Link,
    wait: Option<WaitSet>,
    busy: bool,
}

impl Driver {
    fn new(link: Link, endpoint: &Endpoint, config: &Config) -> Result<Self> {
        let wait = if config.wait_set {
            let mut wait = WaitSet::new()?;
            wait.add(link.wait_fd())?;
            wait.add(endpoint.wait_fd())?;
            Some(wait)
        } else {
            None
        };
        Ok(Self {
            link,
            wait,
            busy: config.busy,
        })
    }

    fn advance(&mut self, timeout: Option<Duration>) -> Result<()> {
        if let Some(wait) = &mut self.wait {
            wait.wait(timeout)?;
            self.link.poll();
        } else if self.busy && timeout.is_none() {
            self.link.poll();
            spin_loop();
        } else {
            self.link.poll_wait(timeout);
        }
        Ok(())
    }

    fn receive(
        &mut self,
        endpoint: &mut Endpoint,
        segments: bool,
    ) -> Result<(Incoming, Option<Instant>)> {
        let deadline = self.wait.as_ref().map(|_| Instant::now() + TIMEOUT);
        let mut after_wait = None;
        loop {
            // Drain events already queued by the preceding Link poll before sleeping.
            if let Some(event) = endpoint.poll() {
                return Ok((event, after_wait));
            }
            let remaining = deadline.map(|end| end.saturating_duration_since(Instant::now()));
            if remaining == Some(Duration::ZERO) {
                return Err(fail("waiting for a link event timed out"));
            }
            self.advance(remaining)?;
            after_wait = segments.then(Instant::now);
        }
    }
}

fn take_message<const N: usize, S: PayloadStorage<N>>(event: Incoming) -> Result<Body<N, S>> {
    match event {
        Incoming::Message(envelope) => Ok(envelope.take(&Body::MESSAGE)?),
        _ => Err(fail(format!("expected a message, got {event:?}"))),
    }
}

pub fn local(config: &Config, cpus: &[usize]) -> Result<()> {
    with_body!(config, local_body(cpus))
}

fn local_body<const N: usize, S: PayloadStorage<N>>(config: &Config, cpus: &[usize]) -> Result<()> {
    support::pin(cpus[0])?;
    let link = Link::new(LinkConfig {
        name: "bench-local".into(),
        force_encode: config.force_encode,
        ..LinkConfig::default()
    })?;
    let mut endpoint = link.endpoint(
        "receiver",
        EndpointOpts {
            spin: config.spin.resolve(EndpointOpts::default().spin),
            ..EndpointOpts::default()
        },
    )?;
    let producers = (0..config.producers)
        .map(|index| link.endpoint(&format!("producer-{index}"), EndpointOpts::default()))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let mut samples = Vec::with_capacity(config.samples);
    let (elapsed, allocations) = if config.mode == Mode::Local {
        local_same_thread::<N, S>(config, cpus, &producers[0], &mut endpoint, &mut samples)?
    } else {
        LocalThreads {
            config,
            cpus,
            producers: &producers,
        }
        .run::<N, S>(&mut endpoint, &mut samples)?
    };

    support::print_results(
        &mut samples,
        elapsed,
        config.samples,
        Some(Allocations::Local(allocations)),
    );
    Ok(())
}

fn local_same_thread<const N: usize, S: PayloadStorage<N>>(
    config: &Config,
    cpus: &[usize],
    sender: &Endpoint,
    receiver: &mut Endpoint,
    samples: &mut Vec<u64>,
) -> Result<(Duration, u64)> {
    let mut elapsed = Duration::ZERO;
    let mut allocations = 0;
    let addr = receiver.addr();
    for phase in Phase::ALL {
        let snapshot = if phase == Phase::Latency {
            CpuSnapshot::start(config, cpus)?
        } else {
            None
        };
        if phase == Phase::Allocations {
            support::start_counting();
        }
        let start = Instant::now();
        for n in 0..phase.count(config) {
            let body = Body::<N, S>::new(n, 0, false);
            let tick = (phase == Phase::Latency).then(Instant::now);
            sender.send(addr, &Body::MESSAGE, body, SendOpts::default())?;
            let event = receiver
                .poll()
                .ok_or_else(|| fail("local delivery was not immediate"))?;
            let received = take_message::<N, S>(event)?;
            if let Some(tick) = tick {
                samples.push(tick.elapsed().as_nanos() as u64);
            }
            black_box(received.validate(n)?);
        }
        if phase == Phase::Latency {
            elapsed = start.elapsed();
            CpuSnapshot::finish(snapshot)?;
        }
        if phase == Phase::Allocations {
            allocations = support::finish_counting();
        }
    }
    Ok((elapsed, allocations))
}

#[derive(Default)]
#[repr(align(64))]
struct ProducerProgress(AtomicUsize);

struct LocalThreads<'a> {
    config: &'a Config,
    cpus: &'a [usize],
    producers: &'a [Endpoint],
}

struct LocalPhase {
    ready: Barrier,
    received: Vec<ProducerProgress>,
    failed: AtomicBool,
}

impl LocalThreads<'_> {
    fn run<const N: usize, S: PayloadStorage<N>>(
        &self,
        receiver: &mut Endpoint,
        samples: &mut Vec<u64>,
    ) -> Result<(Duration, u64)> {
        let addr = receiver.addr();
        let shared = &LocalPhase {
            ready: Barrier::new(self.producers.len() + 1),
            received: (0..self.producers.len())
                .map(|_| ProducerProgress::default())
                .collect(),
            failed: AtomicBool::new(false),
        };
        thread::scope(|scope| {
            let workers = (0..self.producers.len())
                .map(|index| scope.spawn(move || self.produce::<N, S>(shared, addr, index)))
                .collect::<Vec<_>>();
            let mut work = Ok(());
            let mut elapsed = Duration::ZERO;
            let mut allocations = 0;
            let mut next = vec![0; self.producers.len()];

            for phase in Phase::ALL {
                let snapshot = if phase == Phase::Latency {
                    match CpuSnapshot::start(self.config, self.cpus) {
                        Ok(snapshot) => snapshot,
                        Err(error) => {
                            work = Err(error);
                            shared.failed.store(true, Ordering::Release);
                            None
                        }
                    }
                } else {
                    None
                };
                next.fill(0);
                for ack in &shared.received {
                    ack.0.store(0, Ordering::Relaxed);
                }
                if phase == Phase::Allocations {
                    support::start_counting();
                }
                let start = Instant::now();
                shared.ready.wait();
                if !shared.failed.load(Ordering::Acquire) {
                    work = self.consume::<N, S>(shared, phase, receiver, &mut next, samples);
                    if work.is_err() {
                        shared.failed.store(true, Ordering::Release);
                    }
                }
                if phase == Phase::Latency {
                    elapsed = start.elapsed();
                }
                shared.ready.wait();
                if let Err(error) = CpuSnapshot::finish(snapshot) {
                    work = Err(error);
                    shared.failed.store(true, Ordering::Release);
                }
                if phase == Phase::Allocations {
                    allocations = support::finish_counting();
                }
            }
            for worker in workers {
                worker
                    .join()
                    .map_err(|_| fail("local producer panicked"))??;
            }
            work.map(|()| (elapsed, allocations))
        })
    }

    fn produce<const N: usize, S: PayloadStorage<N>>(
        &self,
        shared: &LocalPhase,
        addr: Addr,
        index: usize,
    ) -> Result<()> {
        let sender = &self.producers[index];
        let seen = &shared.received[index].0;
        let handoff = self.config.mode == Mode::Handoff;
        let mut work = support::pin(self.cpus[index + 1]);
        if work.is_err() {
            shared.failed.store(true, Ordering::Release);
        }
        for phase in Phase::ALL {
            shared.ready.wait();
            if !shared.failed.load(Ordering::Acquire) {
                work = (|| {
                    let count = phase.count(self.config);
                    let total = count / self.producers.len()
                        + usize::from(index < count % self.producers.len());
                    for n in 0..total {
                        let needed = if handoff {
                            n + 1
                        } else {
                            (n + 1).saturating_sub(self.config.window)
                        };
                        while seen.load(Ordering::Acquire) < needed {
                            if shared.failed.load(Ordering::Acquire) {
                                return Err(fail("local consumer stopped"));
                            }
                            spin_loop();
                        }
                        if handoff {
                            let gap = Instant::now() + self.config.spacing;
                            while Instant::now() < gap {
                                spin_loop();
                            }
                        }
                        let body = Body::<N, S>::new(n, index, phase == Phase::Latency);
                        sender.send(addr, &Body::MESSAGE, body, SendOpts::default())?;
                    }
                    Ok(())
                })();
                if work.is_err() {
                    shared.failed.store(true, Ordering::Release);
                }
            }
            shared.ready.wait();
        }
        work
    }

    fn consume<const N: usize, S: PayloadStorage<N>>(
        &self,
        shared: &LocalPhase,
        phase: Phase,
        receiver: &mut Endpoint,
        next: &mut [usize],
        samples: &mut Vec<u64>,
    ) -> Result<()> {
        let handoff = self.config.mode == Mode::Handoff;
        for n in 0..phase.count(self.config) {
            if handoff {
                shared.received[0].0.store(n + 1, Ordering::Release);
            }
            let event = receiver
                .poll_timeout(Some(TIMEOUT))
                .ok_or_else(|| fail("local consumer timed out"))?;
            let body = take_message::<N, S>(event)?;
            let (stamp, sequence, producer) = body.fields();
            if phase == Phase::Latency {
                samples.push(
                    monotonic_ns()
                        .checked_sub(stamp)
                        .ok_or_else(|| fail("local clock moved backwards"))?,
                );
            }
            let expected = next
                .get_mut(producer)
                .ok_or_else(|| fail("invalid local producer"))?;
            if sequence != *expected || body.0.as_ref()[N - 1] != 0x5a {
                return Err(fail(format!(
                    "out-of-order local message {producer}:{sequence}"
                )));
            }
            *expected += 1;
            if !handoff {
                shared.received[producer]
                    .0
                    .store(*expected, Ordering::Release);
            }
        }
        Ok(())
    }
}

pub fn run(config: &Config, cpus: &[usize]) -> Result<()> {
    match config.driver_mode() {
        Some(mode) => driver_modes::run(config, cpus, mode),
        None if config.client_threads.is_some() => shared::run(config, cpus),
        None => with_body!(config, run_body(cpus)),
    }
}

mod driver_modes;
mod shared;

pub fn serve(config: &Config, cpus: &[usize]) -> Result<()> {
    with_body!(config, serve_body(cpus))
}

struct RemoteClient {
    endpoint: Endpoint,
    driver: Driver,
    target: Addr,
    server: ServerChild,
    backlog: std::collections::VecDeque<(CallId, Option<Instant>)>,
    cpus: Vec<usize>,
    segments: Vec<u64>,
}

struct RemoteResult {
    start: Instant,
    end: Instant,
    samples: Vec<u64>,
    client_allocs: u64,
    server_allocs: u64,
    client_segments: Vec<u64>,
    server_segments: Vec<u64>,
}

fn remote_config(config: &Config, name: String, listen: Option<LinkAddr>) -> LinkConfig {
    let mut link = LinkConfig {
        name,
        listen,
        spin: config.link_spin.resolve(LinkConfig::default().spin),
        ..LinkConfig::default()
    };
    if config.long_heartbeat || config.period_us == Some(0) {
        link.heartbeat = Duration::from_secs(3600);
        link.session_timeout = Duration::from_secs(7200);
    }
    if config.body > 65536 {
        // Allow one complete large reply, including the frame header.
        link.limits.urgent_limit = 2 << 20;
    }
    link
}

impl RemoteClient {
    fn connect(config: &Config, pair: usize, cpus: &[usize]) -> Result<Self> {
        let mut server = ServerChild::spawn(config, pair, &cpus[1..])?;
        let link = driver_modes::new_remote(
            config,
            remote_config(config, format!("bench-client-{pair}"), None),
        )?;
        let peer = link.dial(DialSpec {
            name: SERVER.to_owned(),
            addr: server.address()?.parse()?,
            retry: Default::default(),
        })?;
        let endpoint = link.endpoint(
            "client",
            EndpointOpts {
                inline: !config.wait_set,
                ..EndpointOpts::default()
            },
        )?;
        let mut driver = Driver::new(link, &endpoint, config)?;
        let deadline = Instant::now() + TIMEOUT;
        while driver.link.session(peer).is_none() {
            driver.link.poll();
            if driver.link.session(peer).is_some() {
                break;
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(fail("link handshake timed out"));
            }
            driver.advance(Some(remaining))?;
        }
        Ok(Self {
            endpoint,
            driver,
            target: Addr {
                peer,
                ep: EpId::of(SERVER),
            },
            server,
            backlog: std::collections::VecDeque::with_capacity(config.window),
            cpus: cpus.to_vec(),
            segments: Vec::with_capacity(if config.segments { config.samples } else { 0 }),
        })
    }

    fn reply(&mut self, segments: bool) -> Result<(CallId, keel_link::ReplyBody, Option<Instant>)> {
        loop {
            let (event, stamp) = self.driver.receive(&mut self.endpoint, segments)?;
            match event {
                Incoming::Reply { call, result } => return Ok((call, result?, stamp)),
                Incoming::Writable(_) => continue,
                event => return Err(fail(format!("expected a reply, got {event:?}"))),
            }
        }
    }

    fn send_with_capacity<T>(
        &mut self,
        mut send: impl FnMut(&Endpoint, Addr) -> std::result::Result<T, Error>,
    ) -> Result<T> {
        let mut deadline = None;
        loop {
            match send(&self.endpoint, self.target) {
                Ok(sent) => return Ok(sent),
                Err(Error::Full) => {
                    let end = *deadline.get_or_insert_with(|| Instant::now() + TIMEOUT);
                    self.driver.link.flush();
                    self.driver.link.poll();
                    while let Some(event) = self.endpoint.poll() {
                        if !matches!(event, Incoming::Writable(_)) {
                            return Err(fail(format!("unexpected send event {event:?}")));
                        }
                    }
                    if Instant::now() >= end {
                        return Err(fail("waiting for send capacity timed out"));
                    }
                    spin_loop();
                }
                Err(error) => return Err(error.into()),
            }
        }
    }

    fn control<Q: keel_link::Value + Copy, R: keel_link::Value>(
        &mut self,
        method: &Method<Q, R>,
        value: Q,
    ) -> Result<R> {
        let id = self.send_with_capacity(|endpoint, target| {
            endpoint.call(target, method, value, CallOpts::default())
        })?;
        let (call, body, _) = self.reply(false)?;
        if call != id {
            return Err(fail("mismatched control call ID"));
        }
        Ok(body.take(method)?)
    }

    fn rpc<const N: usize, S: PayloadStorage<N>>(
        &mut self,
        config: &Config,
        phase: Phase,
        samples: &mut Vec<u64>,
    ) -> Result<()> {
        let count = phase.count(config);
        let mut issued = 0;
        let mut completed = 0;
        let timed = phase == Phase::Latency;
        let flush = if config.window == 1 {
            Flush::Now
        } else {
            Flush::Defer
        };
        while completed < count {
            let fill = (config.window - self.backlog.len()).min(count - issued);
            for _ in 0..fill {
                let body = Body::<N, S>::new(issued, 0, false);
                let tick = timed.then(Instant::now);
                let id = self.endpoint.call(
                    self.target,
                    &Body::RPC,
                    body,
                    CallOpts {
                        flush,
                        ..CallOpts::default()
                    },
                )?;
                self.backlog.push_back((id, tick));
                issued += 1;
            }
            if fill > 0 && matches!(flush, Flush::Defer) {
                self.driver.link.flush();
            }
            let (mut call, mut reply, after_wait) = self.reply(timed && config.segments)?;
            let mut after_wait = after_wait;
            loop {
                let (expected, tick) = self
                    .backlog
                    .pop_front()
                    .ok_or_else(|| fail("unsolicited RPC reply"))?;
                if call != expected {
                    return Err(fail("out-of-order RPC reply"));
                }
                let body = reply.take(&Body::<N, S>::RPC)?;
                if let Some(tick) = tick {
                    let end = Instant::now();
                    samples.push((end - tick).as_nanos() as u64);
                    if let Some(after_wait) = after_wait.take() {
                        self.segments.push((end - after_wait).as_nanos() as u64);
                    }
                }
                black_box(body.validate(completed)?);
                completed += 1;
                if self.backlog.is_empty() || self.endpoint.pending() == 0 {
                    break;
                }
                match self.endpoint.poll() {
                    Some(Incoming::Reply { call: next, result }) => {
                        call = next;
                        reply = result?;
                    }
                    Some(event) => return Err(fail(format!("unexpected RPC event {event:?}"))),
                    None => break,
                }
            }
        }
        Ok(())
    }

    fn bulk<const N: usize, S: PayloadStorage<N>>(
        &mut self,
        config: &Config,
        phase: Phase,
    ) -> Result<()> {
        let count = phase.count(config);
        let flush = if config.window == 1 {
            Flush::Now
        } else {
            Flush::Defer
        };
        let timed = phase == Phase::Latency;
        let mut stream = if config.mode == Mode::Stream {
            // A credit group can be returned while the next send batch is in flight.
            Some(self.endpoint.open_stream(
                self.target,
                &Body::<N, S>::STREAM,
                (),
                StreamOpts {
                    flush,
                    credit: (config.window * 2).min(64) as u32,
                    ..StreamOpts::default()
                },
            )?)
        } else {
            None
        };
        for first in (0..count).step_by(config.window) {
            for n in first..(first + config.window).min(count) {
                self.send_with_capacity(|endpoint, target| {
                    let body = Body::<N, S>::new(n, 0, timed);
                    match &mut stream {
                        Some(stream) => stream.send(body),
                        None => endpoint.send(
                            target,
                            &Body::MESSAGE,
                            body,
                            SendOpts {
                                flush,
                                ..SendOpts::default()
                            },
                        ),
                    }
                })?;
            }
            if matches!(flush, Flush::Defer) {
                self.driver.link.flush();
            }
            self.driver.link.poll();
        }
        if let Some(stream) = stream {
            stream.end()?;
        }
        self.driver.link.flush();
        Ok(())
    }

    fn exercise<const N: usize, S: PayloadStorage<N>>(
        &mut self,
        config: &Config,
        phase: Phase,
        samples: &mut Vec<u64>,
    ) -> Result<()> {
        if config.mode == Mode::Rpc {
            self.rpc::<N, S>(config, phase, samples)
        } else {
            self.bulk::<N, S>(config, phase)
        }
    }

    fn run<const N: usize, S: PayloadStorage<N>>(
        mut self,
        config: &Config,
        cpu: usize,
        ready: &Barrier,
    ) -> Result<RemoteResult> {
        let mut perf = PerfControl::open(config, "client")?;
        let mut samples = Vec::with_capacity(config.samples);
        let warmup = (|| {
            support::pin(cpu)?;
            self.control(&START, Phase::Warmup)?;
            self.exercise::<N, S>(config, Phase::Warmup, &mut samples)?;
            self.control(&FINISH, ())?;
            self.control(&START, Phase::Latency)
        })();
        ready.wait();
        warmup?;

        let latency = (|| {
            let cpus = CpuSnapshot::start(config, &self.cpus)?;
            PerfControl::change(&mut perf, b"enable\n")?;
            let usage = ThreadCpu::start(config.diagnose())?;
            let start = Instant::now();
            let work = self.exercise::<N, S>(config, Phase::Latency, &mut samples);
            let drained = Instant::now();
            let usage = ThreadCpu::stop(usage)?;
            PerfControl::change(&mut perf, b"disable\n")?;
            ThreadCpu::print("client", usage);
            CpuSnapshot::finish(cpus)?;
            work?;
            self.control(&FINISH, ())?;
            let end = if config.mode == Mode::Rpc {
                drained
            } else {
                Instant::now()
            };
            Ok::<_, Box<dyn std::error::Error + Send + Sync>>((start, end))
        })();
        ready.wait();
        let (start, end) = latency?;

        self.control(&START, Phase::Allocations)?;
        support::start_thread_counting();
        let exercise = self.exercise::<N, S>(config, Phase::Allocations, &mut samples);
        let client_allocs = support::finish_thread_counting();
        exercise?;
        let server_allocs = self.control(&FINISH, ())?;
        self.driver.link.close();

        let mut server_segments = Vec::new();
        if config.mode != Mode::Rpc || config.segments {
            let received = self.server.samples(config.samples)?;
            if config.mode == Mode::Rpc {
                server_segments = received;
            } else {
                samples = received;
            }
        }
        self.server.wait()?;
        Ok(RemoteResult {
            start,
            end,
            samples,
            client_allocs,
            server_allocs,
            client_segments: self.segments,
            server_segments,
        })
    }
}

fn run_body<const N: usize, S: PayloadStorage<N>>(config: &Config, cpus: &[usize]) -> Result<()> {
    let roles = 2 + usize::from(config.threaded);
    let clients = cpus
        .chunks_exact(roles)
        .enumerate()
        .map(|(pair, pair_cpus)| {
            RemoteClient::connect(config, pair, pair_cpus).map(|client| (client, pair_cpus[0]))
        })
        .collect::<Result<Vec<_>>>()?;
    let ready = Barrier::new(clients.len());
    let mut clients = clients.into_iter();
    let first = clients.next().ok_or_else(|| fail("missing RPC client"))?;
    let mut results = thread::scope(|scope| {
        let others = clients
            .map(|(client, cpu)| {
                let ready = &ready;
                scope.spawn(move || client.run::<N, S>(config, cpu, ready))
            })
            .collect::<Vec<_>>();
        let first = first.0.run::<N, S>(config, first.1, &ready)?;
        let mut results = vec![first];
        for other in others {
            results.push(other.join().map_err(|_| fail("link client panicked"))??);
        }
        Ok::<_, Box<dyn std::error::Error + Send + Sync>>(results)
    })?;
    let left = results.iter().map(|result| result.start).min().unwrap();
    let right = results.iter().map(|result| result.end).max().unwrap();
    let client = results.iter().map(|result| result.client_allocs).sum();
    let server = results.iter().map(|result| result.server_allocs).sum();
    if config.segments {
        support::print_latency("segment role=client", &mut results[0].client_segments);
        support::print_latency("segment role=server", &mut results[0].server_segments);
    }
    let mut samples = if results.len() == 1 {
        std::mem::take(&mut results[0].samples)
    } else {
        results
            .into_iter()
            .flat_map(|result| result.samples)
            .collect()
    };
    support::print_results(
        &mut samples,
        right - left,
        config.samples * config.pairs,
        Some(Allocations::Remote { client, server }),
    );
    Ok(())
}

fn server_start(
    endpoint: &mut Endpoint,
    receive: &mut impl FnMut(&mut Endpoint, bool) -> Result<(Incoming, Option<Instant>)>,
    phase: Phase,
    perf: &mut Option<PerfControl>,
) -> Result<()> {
    loop {
        match receive(endpoint, false)?.0 {
            Incoming::Peer(PeerEvent::Up { .. }) => continue,
            Incoming::Request(request) => {
                let (next, responder) = request.take(&START)?;
                if next != phase {
                    return Err(fail(format!(
                        "server expected phase {phase:?}, got {next:?}"
                    )));
                }
                if phase == Phase::Allocations {
                    support::start_counting();
                }
                if phase == Phase::Latency {
                    PerfControl::change(perf, b"enable\n")?;
                }
                return Ok(responder.reply(())?);
            }
            event => return Err(fail(format!("expected phase start, got {event:?}"))),
        }
    }
}

fn server_work<const N: usize, S: PayloadStorage<N>>(
    config: &Config,
    phase: Phase,
    endpoint: &mut Endpoint,
    receive: &mut impl FnMut(&mut Endpoint, bool) -> Result<(Incoming, Option<Instant>)>,
    samples: &mut Vec<u64>,
) -> Result<()> {
    let stream = if config.mode == Mode::Stream {
        let Incoming::StreamOpen(mut rx) = receive(endpoint, false)?.0 else {
            return Err(fail("expected stream open"));
        };
        rx.take_head(&Body::<N, S>::STREAM)?;
        Some(rx)
    } else {
        None
    };
    let count = phase.count(config);
    let clients = config.client_threads.unwrap_or(1);
    let mut sequences = [0usize; 16];
    let segments = config.segments && phase == Phase::Latency;
    for n in 0..count * clients {
        let (event, after_wait) = receive(endpoint, segments)?;
        let body = match event {
            Incoming::Request(request) if config.mode == Mode::Rpc => {
                let (value, responder) = request.take(&Body::<N, S>::RPC)?;
                if config.client_threads.is_some() {
                    let (_, _, sender) = value.fields();
                    let next = sequences
                        .get_mut(sender)
                        .filter(|next| sender < clients && **next < count)
                        .ok_or_else(|| fail(format!("unexpected shared RPC sender {sender}")))?;
                    black_box(value.validate_from(*next, sender)?);
                    *next += 1;
                } else {
                    black_box(value.validate(n)?);
                }
                responder.reply(value)?;
                if let Some(after_wait) = after_wait {
                    samples.push(after_wait.elapsed().as_nanos() as u64);
                }
                continue;
            }
            Incoming::Message(message) if config.mode == Mode::Oneway => {
                message.take(&Body::<N, S>::MESSAGE)?
            }
            Incoming::StreamItem { stream: id, item }
                if stream.as_ref().is_some_and(|rx| rx.id() == id) =>
            {
                item.take(&Body::<N, S>::STREAM)?
            }
            _ => {
                return Err(fail(format!(
                    "unexpected {:?} server event {event:?}",
                    config.mode
                )));
            }
        };
        let stamp = body.validate(n)?;
        if phase == Phase::Latency {
            samples.push(
                monotonic_ns()
                    .checked_sub(stamp)
                    .ok_or_else(|| fail("remote clock moved backwards"))?,
            );
        }
    }
    if let Some(rx) = stream {
        match receive(endpoint, false)?.0 {
            Incoming::StreamEnd { stream, result } if stream == rx.id() => result?,
            event => return Err(fail(format!("expected stream end, got {event:?}"))),
        }
    }
    Ok(())
}

fn server_loop<const N: usize, S: PayloadStorage<N>>(
    config: &Config,
    mut endpoint: Endpoint,
    mut perf: Option<PerfControl>,
    mut receive: impl FnMut(&mut Endpoint, bool) -> Result<(Incoming, Option<Instant>)>,
) -> Result<Vec<u64>> {
    let mut samples = Vec::with_capacity(if config.mode == Mode::Rpc && !config.segments {
        0
    } else {
        config.samples
    });
    for phase in Phase::ALL {
        server_start(&mut endpoint, &mut receive, phase, &mut perf)?;
        let usage = ThreadCpu::start(config.diagnose() && phase == Phase::Latency)?;
        let work = server_work::<N, S>(config, phase, &mut endpoint, &mut receive, &mut samples);
        let usage = ThreadCpu::stop(usage)?;
        if phase == Phase::Latency {
            PerfControl::change(&mut perf, b"disable\n")?;
            ThreadCpu::print("server", usage);
        }
        let allocations = if phase == Phase::Allocations {
            support::finish_counting()
        } else {
            0
        };
        work?;
        let event = receive(&mut endpoint, false)?.0;
        let Incoming::Request(request) = event else {
            return Err(fail(format!("expected phase finish, got {event:?}")));
        };
        let ((), responder) = request.take(&FINISH)?;
        responder.reply(allocations)?;
    }

    match receive(&mut endpoint, false)?.0 {
        Incoming::Peer(PeerEvent::Down { .. }) => Ok(samples),
        event => Err(fail(format!("expected client shutdown, got {event:?}"))),
    }
}

fn serve_body<const N: usize, S: PayloadStorage<N>>(config: &Config, cpus: &[usize]) -> Result<()> {
    let perf = PerfControl::open(config, "server")?;
    let listen = match config.transport {
        Transport::Unix => LinkAddr::Unix(
            config
                .socket_path
                .clone()
                .ok_or_else(|| fail("missing Unix socket path"))?,
        ),
        Transport::Tcp => LinkAddr::Tcp("127.0.0.1:0".parse()?),
    };
    let link =
        driver_modes::new_remote(config, remote_config(config, SERVER.into(), Some(listen)))?;
    let endpoint = link.endpoint(
        SERVER,
        EndpointOpts {
            spin: config.spin.resolve(EndpointOpts::default().spin),
            inline: !config.threaded && !config.wait_set,
            ..EndpointOpts::default()
        },
    )?;
    endpoint.watch(Watch::All);
    println!(
        "{}",
        link.local_addr()
            .ok_or_else(|| fail("link did not bind a socket"))?
    );
    if let Some(mode) = config.driver_mode() {
        return driver_modes::serve(config, mode, link, endpoint);
    }
    let samples = if config.threaded {
        threaded_server::<N, S>(config, &link, endpoint, cpus[1])?
    } else {
        let mut driver = Driver::new(link, &endpoint, config)?;
        server_loop::<N, S>(config, endpoint, perf, |endpoint, timed| {
            driver.receive(endpoint, timed)
        })?
    };
    if config.mode != Mode::Rpc || config.segments {
        support::write_samples(&samples)?;
    }
    Ok(())
}

fn threaded_server<const N: usize, S: PayloadStorage<N>>(
    config: &Config,
    link: &Link,
    endpoint: Endpoint,
    cpu: usize,
) -> Result<Vec<u64>> {
    struct Stop<'a> {
        link: &'a Link,
        done: &'a AtomicBool,
    }
    impl Drop for Stop<'_> {
        fn drop(&mut self) {
            // Closing the Link wakes poll_wait even if the consumer exits with an error.
            self.done.store(true, Ordering::Release);
            self.link.close();
        }
    }
    let done = AtomicBool::new(false);
    thread::scope(|scope| {
        let stop = Stop { link, done: &done };
        let worker = scope.spawn(move || {
            let _stop = stop;
            support::pin(cpu)?;
            server_loop::<N, S>(config, endpoint, None, |endpoint, _| {
                endpoint
                    .poll_timeout(Some(TIMEOUT))
                    .map(|event| (event, None))
                    .ok_or_else(|| fail("server mailbox timed out"))
            })
        });
        while !done.load(Ordering::Acquire) {
            link.poll_wait(None);
        }
        worker.join().map_err(|_| fail("server worker panicked"))?
    })
}
