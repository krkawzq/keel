mod common;

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::thread;
use std::time::{Duration, Instant};

use common::*;
use keel_link::{
    Addr, CallId, Endpoint, EpId, Error, Flush, Incoming, Link, Prio, RejectReason, Responder,
    Retry, StreamTx,
};

const CALLERS: usize = 4;
const PAUSE: Duration = Duration::from_micros(100);
const REPLY_MASK: u64 = 0x4e2b;

struct Stop<'a>(&'a AtomicBool);

impl Drop for Stop<'_> {
    fn drop(&mut self) {
        self.0.store(true, Relaxed);
    }
}

#[derive(Debug, Default)]
struct Outcomes {
    ok: usize,
    cancelled: usize,
    timed_out: usize,
    lost: usize,
    dropped: usize,
    missing: usize,
}

struct Caller {
    endpoint: Endpoint,
    pending: BTreeMap<CallId, (u64, bool)>,
    accepted: usize,
    sync_failed: usize,
    sync_lost: usize,
    completed: usize,
    opened: usize,
    attempts: Vec<u64>,
    outcomes: Outcomes,
}

impl Caller {
    fn new(link: &Link, index: usize) -> Self {
        Self {
            endpoint: endpoint(link, &format!("caller-{index}"), 1, false),
            pending: BTreeMap::new(),
            accepted: 0,
            sync_failed: 0,
            sync_lost: 0,
            completed: 0,
            opened: 0,
            attempts: Vec::new(),
            outcomes: Outcomes::default(),
        }
    }

    fn cancel(&mut self, id: CallId) {
        self.pending.get_mut(&id).unwrap().1 = true;
        self.endpoint.cancel(id);
    }

    fn observe(&mut self, event: Incoming) {
        match event {
            Incoming::Reply { call, result } => {
                let (value, cancelled) = self.pending.remove(&call).unwrap_or_else(|| {
                    panic!(
                        "{} received a duplicate or unsolicited result for {call:?}: {result:?}",
                        self.endpoint.name()
                    )
                });
                match result {
                    Ok(reply) => {
                        assert_eq!(reply.take(&RPC).unwrap(), value ^ REPLY_MASK);
                        self.outcomes.ok += 1;
                    }
                    Err(Error::Cancelled) if cancelled => self.outcomes.cancelled += 1,
                    Err(Error::Timeout) => self.outcomes.timed_out += 1,
                    Err(Error::PeerLost) => self.outcomes.lost += 1,
                    Err(Error::Rejected(RejectReason::Dropped)) => self.outcomes.dropped += 1,
                    Err(Error::NoEndpoint) => self.outcomes.missing += 1,
                    Err(err) => panic!("unexpected result for {call:?}: {err:?}"),
                }
                self.completed += 1;
            }
            Incoming::Writable(_) | Incoming::StreamEnd { .. } => {}
            event => panic!("unexpected caller event {event:?}"),
        }
    }

    fn drain(&mut self) {
        while let Some(event) = self.endpoint.poll() {
            self.observe(event);
        }
    }

    fn run(mut self, mut rng: Random, index: usize, target: Addr, steps: usize) -> Self {
        let mut streams = Vec::<StreamTx<u64>>::new();
        for step in 1..=steps {
            let urgent = rng.index(2);
            let value = ((step as u64) << 3) | ((index as u64) << 1) | urgent as u64;
            let prio = [Prio::Normal, Prio::Urgent][urgent];
            match rng.index(100) {
                0..=29 => {
                    let mut opts = send_opts();
                    opts.prio = prio;
                    if rng.index(4) == 0 {
                        opts.flush = Flush::Defer;
                    }
                    self.attempts.push(value);
                    check_send(self.endpoint.send(target, &NOTICE, value, opts));
                }
                30..=59 => {
                    let deadline = match rng.index(4) {
                        0 => None,
                        1 => Some(Instant::now()),
                        2 => Some(Instant::now() + PAUSE),
                        _ => Some(Instant::now() + Duration::from_millis(2)),
                    };
                    let mut opts = call_opts(deadline);
                    opts.prio = prio;
                    if rng.index(4) == 0 {
                        opts.flush = Flush::Defer;
                    }
                    match self.endpoint.call(target, &RPC, value, opts) {
                        Ok(id) => {
                            assert!(self.pending.insert(id, (value, false)).is_none());
                            self.accepted += 1;
                        }
                        Err(error @ (Error::Full | Error::PeerLost | Error::NoRoute)) => {
                            self.sync_failed += 1;
                            self.sync_lost += usize::from(matches!(error, Error::PeerLost));
                        }
                        Err(error) => panic!("unexpected synchronous call error {error:?}"),
                    }
                }
                60..=69 if !self.pending.is_empty() => {
                    let index = rng.index(self.pending.len());
                    let id = *self.pending.keys().nth(index).unwrap();
                    self.cancel(id);
                }
                70..=81 if streams.len() < 32 => {
                    let mut opts = stream_opts(4);
                    opts.prio = prio;
                    match self.endpoint.open_stream(target, &STREAM, value, opts) {
                        Ok(stream) => {
                            self.opened += 1;
                            streams.push(stream);
                        }
                        Err(Error::Full | Error::PeerLost | Error::NoRoute) => {}
                        Err(error) => panic!("unexpected synchronous open error {error:?}"),
                    }
                }
                82..=94 if !streams.is_empty() => {
                    let index = rng.index(streams.len());
                    if rng.index(3) == 0 {
                        check_send(streams.swap_remove(index).end());
                    } else {
                        check_send(streams[index].send(value));
                    }
                }
                _ => thread::yield_now(),
            }
            self.drain();
            if step % 64 == 0 {
                thread::sleep(PAUSE);
            }
        }
        drop(streams);
        let ids: Vec<_> = self.pending.keys().copied().collect();
        for id in ids {
            self.cancel(id);
        }
        let until = Instant::now() + TIMEOUT;
        while !self.pending.is_empty() {
            let remaining = until.saturating_duration_since(Instant::now());
            let event = self
                .endpoint
                .poll_timeout(Some(remaining))
                .unwrap_or_else(|| {
                    panic!(
                        "{} still has pending calls: {:?}",
                        self.endpoint.name(),
                        self.pending
                    )
                });
            self.observe(event);
        }
        self.drain();
        self
    }
}

fn check_send(result: Result<(), Error>) {
    if let Err(error) = result {
        assert!(
            matches!(
                error,
                Error::Full | Error::NoRoute | Error::PeerLost | Error::Closed
            ),
            "{error:?}"
        );
    }
}

#[derive(Default)]
struct ServerTrace {
    received: Vec<(usize, u64)>,
    rebuilt: usize,
    streams: usize,
}

fn serve(link: &Link, mut ep: Endpoint, stop: &AtomicBool, mut rng: Random) -> ServerTrace {
    let source: [_; CALLERS] = std::array::from_fn(|i| EpId::of(&format!("caller-{i}")));
    let mut last = [[0; 2]; CALLERS];
    let mut trace = ServerTrace::default();
    let mut replies = Vec::<(Responder<u64>, u64)>::new();
    let mut streams = HashMap::new();
    while !stop.load(Relaxed) || ep.pending() > 0 {
        if rng.index(43) == 0 {
            streams.clear();
            drop(ep);
            thread::yield_now();
            trace.rebuilt += 1;
            ep = endpoint(link, "server", trace.rebuilt as u64 + 2, false);
        }
        if !replies.is_empty() && rng.index(3) != 0 {
            let index = rng.index(replies.len());
            let (responder, value) = replies.swap_remove(index);
            if rng.index(4) == 0 {
                drop(responder);
            } else {
                check_send(responder.reply(value ^ REPLY_MASK));
            }
        }
        let event = ep.poll_timeout(Some(PAUSE));
        match event {
            Some(Incoming::Message(message)) => {
                let from = message.from().ep;
                let value = message.take(&NOTICE).unwrap();
                let index = ((value >> 1) & 3) as usize;
                let priority = (value & 1) as usize;
                assert_eq!(from, source[index]);
                assert!(
                    value > last[index][priority],
                    "out of order or duplicate notice {value}"
                );
                last[index][priority] = value;
                trace.received.push((index, value));
            }
            Some(Incoming::Request(request)) => {
                let (value, responder) = request.take(&RPC).unwrap();
                replies.push((responder, value));
            }
            Some(Incoming::StreamOpen(mut rx)) => {
                let head = rx.take_head(&STREAM).unwrap();
                trace.streams += 1;
                if rng.index(4) != 0 {
                    assert!(streams.insert(rx.id(), (rx, head)).is_none());
                }
            }
            Some(Incoming::StreamItem { stream, item }) => {
                let (_, last) = streams.get_mut(&stream).unwrap();
                let value = item.take(&STREAM).unwrap();
                assert!(value >> 3 > *last >> 3, "out of order stream item {value}");
                *last = value;
            }
            Some(Incoming::StreamEnd { stream, .. }) => {
                streams.remove(&stream);
            }
            Some(Incoming::Cancel(_)) | None => {}
            Some(event) => panic!("unexpected server event {event:?}"),
        }
    }
    trace
}

fn churn(a: &Link, b: &Link, stop: &AtomicBool, mut rng: Random) -> (usize, usize) {
    let peer_a = b.peer(a.name());
    let peer_b = a.peer(b.name());
    let mut closed = 0;
    let mut reconnected = 0;
    let mut had_session = true;
    while !stop.load(Relaxed) {
        if a.session(peer_b).is_some() && b.session(peer_a).is_some() {
            if !had_session {
                reconnected += 1;
                had_session = true;
            }
            if rng.index(4) == 0 {
                if rng.index(2) == 0 {
                    a.close_session(peer_b);
                } else {
                    b.close_session(peer_a);
                }
                closed += 1;
                had_session = false;
            }
        } else if a.session(peer_b).is_none() {
            dial(a, b, Retry::Never);
        }
        thread::sleep(Duration::from_micros(50 + rng.index(150) as u64));
    }
    (closed, reconnected)
}

fn run(seed: u64, steps: usize) {
    let mode = WIRES[(seed % 2) as usize];
    let pair = Pair::with_config(mode, |a, _| a.limits.max_calls = 8);
    let Pair {
        a,
        b,
        caller,
        server,
        to_b,
        ..
    } = pair;
    a.undial(to_b.peer);
    drop(caller);
    let stop = AtomicBool::new(false);
    thread::scope(|scope| {
        let _stop_on_panic = Stop(&stop);
        for link in [&a, &b] {
            let stop = &stop;
            scope.spawn(move || {
                while !stop.load(Relaxed) {
                    link.poll_wait(Some(Duration::from_millis(1)));
                }
            });
        }
        let server = scope.spawn(|| serve(&b, server, &stop, Random(seed ^ 0x54cf)));
        let fault = scope.spawn(|| churn(&a, &b, &stop, Random(seed ^ 0x670a)));
        let workers: Vec<_> = (0..CALLERS)
            .map(|index| {
                let caller = Caller::new(&a, index);
                scope.spawn(move || {
                    caller.run(
                        Random(seed ^ ((index as u64 + 1) << 32)),
                        index,
                        to_b,
                        steps,
                    )
                })
            })
            .collect();
        let mut callers: Vec<_> = workers
            .into_iter()
            .map(|worker| worker.join().unwrap())
            .collect();
        stop.store(true, Relaxed);
        let (closed, reconnected) = fault.join().unwrap();
        a.close();
        let trace = server.join().unwrap();
        let mut total = (0, 0, 0, 0);
        for caller in &mut callers {
            caller.drain();
            assert_eq!(caller.accepted, caller.completed);
            assert!(caller.pending.is_empty());
            total.0 += caller.accepted;
            total.1 += caller.sync_failed;
            total.2 += caller.sync_lost;
            total.3 += caller.opened;
        }
        for (index, value) in &trace.received {
            assert!(
                callers[*index].attempts.binary_search(value).is_ok(),
                "unsent notice {value}"
            );
        }
        eprintln!(
            "seed={seed} {mode:?} steps={steps} calls={} sync_failed={} sync_peer_lost={} open={}/{} notices={} rebuilds={} disconnects={closed} reconnects={reconnected} outcomes={:?}",
            total.0,
            total.1,
            total.2,
            trace.streams,
            total.3,
            trace.received.len(),
            trace.rebuilt,
            callers
                .iter()
                .map(|caller| &caller.outcomes)
                .collect::<Vec<_>>(),
        );
    });
}

#[test]
fn random_concurrent_calls() {
    for seed in 0..4 {
        run(seed, 1200);
    }
}

#[test]
#[ignore = "multithreaded randomized soak"]
fn soak_mt() {
    let number = |key, default| std::env::var(key).map_or(default, |value| value.parse().unwrap());
    let base = number("KEEL_LINK_MT_BASE_SEED", 0);
    let seeds = number("KEEL_LINK_MT_SEEDS", 40);
    let steps = number("KEEL_LINK_MT_STEPS", 5000) as usize;
    for seed in base..base + seeds {
        run(seed, steps);
    }
}
