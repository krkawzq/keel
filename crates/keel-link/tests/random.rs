mod common;

use std::collections::HashMap;
use std::time::{Duration, Instant};

use common::*;
use keel_link::{
    Addr, CallId, Endpoint, Error, Flush, Incoming, Link, Prio, RejectReason, RequestId, Responder,
    Retry, SendOpts, SessionId, StreamId, StreamRx, StreamTx,
};

const HOSTS: [&str; 3] = ["r-a", "r-b", "r-c"];
const SLOTS: [(usize, &str); 5] = [(0, "a1"), (0, "a2"), (1, "b1"), (1, "b2"), (2, "c1")];
const EDGES: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];
const INLINE_SLOTS: [usize; 2] = [0, 3];

fn model_endpoint(link: &Link, index: usize, epoch: u64) -> Endpoint {
    let (_, name) = SLOTS[index];
    if INLINE_SLOTS.contains(&index) {
        inline_endpoint(link, name, epoch)
    } else {
        endpoint(link, name, epoch, false)
    }
}

#[derive(Clone, Copy, Debug)]
struct Path {
    src: usize,
    dst: usize,
}

impl Path {
    fn uses(self, a: usize, b: usize) -> bool {
        let (src, dst) = (SLOTS[self.src].0, SLOTS[self.dst].0);
        (src == a && dst == b) || (src == b && dst == a)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Outcome {
    Replied,
    Dropped,
    Cancelled,
    TimedOut,
    Lost,
}

#[derive(Debug, Default)]
struct Coverage {
    ok: u64,
    timed_out: u64,
    lost: u64,
    cancelled: u64,
    rejected_dropped: u64,
    sync_peer_lost: u64,
    sync_call_peer_lost: u64,
    sync_no_route: u64,
    sync_full: u64,
    notices: u64,
    stream_items: u64,
    inline_events: u64,
    disconnects: u64,
    reconnects: u64,
    rebuilds: u64,
    ok_with_deadline: u64,
    replies_after_timeout: u64,
    late_replies_discarded: u64,
}

impl Coverage {
    fn outcome(&mut self, outcome: Outcome, has_deadline: bool) {
        match outcome {
            Outcome::Replied => {
                self.ok += 1;
                self.ok_with_deadline += u64::from(has_deadline);
            }
            Outcome::TimedOut => self.timed_out += 1,
            Outcome::Lost => self.lost += 1,
            Outcome::Cancelled => self.cancelled += 1,
            Outcome::Dropped => self.rejected_dropped += 1,
        }
    }

    fn sync<T>(&mut self, result: Result<T, Error>) -> Result<T, Error> {
        result.inspect_err(|error| match error {
            Error::PeerLost => self.sync_peer_lost += 1,
            Error::NoRoute => self.sync_no_route += 1,
            Error::Full => self.sync_full += 1,
            _ => {}
        })
    }

    fn accumulate(&mut self, other: &Self) {
        self.ok += other.ok;
        self.timed_out += other.timed_out;
        self.lost += other.lost;
        self.cancelled += other.cancelled;
        self.rejected_dropped += other.rejected_dropped;
        self.sync_peer_lost += other.sync_peer_lost;
        self.sync_call_peer_lost += other.sync_call_peer_lost;
        self.sync_no_route += other.sync_no_route;
        self.sync_full += other.sync_full;
        self.notices += other.notices;
        self.stream_items += other.stream_items;
        self.inline_events += other.inline_events;
        self.disconnects += other.disconnects;
        self.reconnects += other.reconnects;
        self.rebuilds += other.rebuilds;
        self.ok_with_deadline += other.ok_with_deadline;
        self.replies_after_timeout += other.replies_after_timeout;
        self.late_replies_discarded += other.late_replies_discarded;
    }
}

#[derive(Debug)]
struct Call {
    path: Path,
    id: CallId,
    value: u64,
    deadline: Option<Instant>,
    allowed: Vec<Outcome>,
    request_seen: bool,
    cancel_seen: bool,
    outcome: Option<Outcome>,
}

struct Stream {
    path: Path,
    head: u64,
    tx: Option<StreamTx<u64>>,
    rx: Option<StreamRx>,
    opened: bool,
    queued: Vec<u64>,
    delivered: usize,
    normal_end: bool,
    aborted: bool,
    rx_closed: bool,
    rx_ended: bool,
    tx_ended: bool,
    tx_loss_possible: bool,
    disrupted: bool,
    full: bool,
}

struct Model {
    links: Vec<Link>,
    endpoints: Vec<Option<Endpoint>>,
    epochs: [u64; SLOTS.len()],
    notices: HashMap<u64, (Path, usize, u64)>,
    notice_order: HashMap<(usize, usize, usize), u64>,
    calls: Vec<Call>,
    call_index: HashMap<(usize, CallId), usize>,
    request_index: HashMap<u64, usize>,
    cancel_index: HashMap<(usize, RequestId), usize>,
    unresolved: Vec<usize>,
    responders: Vec<(usize, Responder<u64>)>,
    streams: Vec<Stream>,
    active_streams: Vec<usize>,
    tx_index: HashMap<(usize, StreamId), usize>,
    rx_index: HashMap<(usize, StreamId), usize>,
    sessions: [Option<(SessionId, SessionId)>; EDGES.len()],
    coverage: Coverage,
    _dir: SocketDir,
}

impl Model {
    fn new(mode: Mode, encode_local: bool) -> Self {
        let dir = SocketDir::new();
        let links: Vec<_> = HOSTS
            .iter()
            .map(|name| {
                let mut config = config(mode, name, &dir);
                config.force_encode = encode_local;
                config.heartbeat = Duration::from_millis(250);
                config.session_timeout = 3 * TIMEOUT;
                Link::new(config).unwrap()
            })
            .collect();
        let link_refs: Vec<_> = links.iter().collect();
        for (a, b) in EDGES {
            dial(&links[a], &links[b], Retry::Never);
        }
        drive_until(&link_refs, "initial session mesh", || {
            EDGES
                .iter()
                .all(|&(a, b)| connected(&links[a], &links[b]))
                .then_some(())
        });
        let endpoints = SLOTS
            .iter()
            .enumerate()
            .map(|(index, &(host, _))| Some(model_endpoint(&links[host], index, 1)))
            .collect();
        let sessions = EDGES.map(|edge| Self::paired_session(&links, edge));

        Self {
            links,
            endpoints,
            epochs: [1; SLOTS.len()],
            notices: HashMap::new(),
            notice_order: HashMap::new(),
            calls: Vec::new(),
            call_index: HashMap::new(),
            request_index: HashMap::new(),
            cancel_index: HashMap::new(),
            unresolved: Vec::new(),
            responders: Vec::new(),
            streams: Vec::new(),
            active_streams: Vec::new(),
            tx_index: HashMap::new(),
            rx_index: HashMap::new(),
            sessions,
            coverage: Coverage::default(),
            _dir: dir,
        }
    }

    fn ep(&self, index: usize) -> &Endpoint {
        self.endpoints[index].as_ref().unwrap()
    }

    fn addr(&self, src: usize, dst: usize) -> Addr {
        let (from, _) = SLOTS[src];
        let (to, name) = SLOTS[dst];
        if from == to {
            self.ep(dst).addr()
        } else {
            remote(&self.links[from], HOSTS[to], name)
        }
    }

    fn connection(&self, path: Path) -> (bool, bool) {
        let (src, dst) = (SLOTS[path.src].0, SLOTS[path.dst].0);
        if src == dst {
            return (true, true);
        }
        let side_is_up = |from: usize, to: usize| {
            self.links[from]
                .session(self.links[from].peer(HOSTS[to]))
                .is_some()
        };
        (side_is_up(src, dst), side_is_up(dst, src))
    }

    fn paired_session(links: &[Link], (a, b): (usize, usize)) -> Option<(SessionId, SessionId)> {
        let (ab, _) = links[a].session(links[a].peer(HOSTS[b]))?;
        let (ba, _) = links[b].session(links[b].peer(HOSTS[a]))?;
        Some((ab, ba))
    }

    fn observe_sessions(&mut self) {
        for (i, edge) in EDGES.into_iter().enumerate() {
            let current = Self::paired_session(&self.links, edge);
            if current != self.sessions[i] {
                self.coverage.disconnects += u64::from(self.sessions[i].is_some());
                self.coverage.reconnects += u64::from(current.is_some());
                self.sessions[i] = current;
            }
        }
    }

    fn notice(&mut self, path: Path, value: u64, rng: &mut Random) {
        let (src_up, dst_up) = self.connection(path);
        let prio = rng.index(2);
        let opts = SendOpts {
            prio: if prio == 0 {
                Prio::Normal
            } else {
                Prio::Urgent
            },
            flush: if rng.index(2) == 0 {
                Flush::Now
            } else {
                Flush::Defer
            },
        };
        let result = self
            .ep(path.src)
            .send(self.addr(path.src, path.dst), &NOTICE, value, opts);
        match self.coverage.sync(result) {
            Ok(()) => self.record_notice(path, value, prio),
            Err(Error::NoRoute) if !src_up => {}
            Err(Error::PeerLost) if src_up && !dst_up => {}
            Err(Error::Full) => {}
            Err(error) => panic!("unexpected notice send failure: {error:?}"),
        }
    }

    fn record_notice(&mut self, path: Path, value: u64, prio: usize) {
        let epoch = self.epochs[path.src];
        assert!(self.notices.insert(value, (path, prio, epoch)).is_none());
    }

    fn call(&mut self, path: Path, value: u64, rng: &mut Random) {
        let (src_up, dst_up) = self.connection(path);
        let deadline = (rng.index(3) == 0)
            .then(|| Instant::now() + Duration::from_micros([0, 50, 500, 3_000][rng.index(4)]));
        let opts = call_opts(deadline);
        let result = self
            .ep(path.src)
            .call(self.addr(path.src, path.dst), &RPC, value, opts);
        let id = match self.coverage.sync(result) {
            Ok(id) => id,
            Err(Error::NoRoute) if !src_up => return,
            Err(Error::PeerLost) if src_up && !dst_up => {
                self.coverage.sync_call_peer_lost += 1;
                return;
            }
            Err(Error::Full) => return,
            Err(error) => panic!("unexpected call start failure: {error:?}"),
        };
        let index = self.calls.len();
        assert!(self.call_index.insert((path.src, id), index).is_none());
        assert!(self.request_index.insert(value, index).is_none());
        let cancel = RequestId {
            peer: self.addr(path.dst, path.src).peer,
            id: id.0,
        };
        assert!(
            self.cancel_index
                .insert((path.dst, cancel), index)
                .is_none()
        );
        let mut allowed: Vec<_> = deadline.map(|_| Outcome::TimedOut).into_iter().collect();
        if !dst_up {
            allowed.push(Outcome::Lost);
        }
        self.calls.push(Call {
            path,
            id,
            value,
            deadline,
            allowed,
            request_seen: false,
            cancel_seen: false,
            outcome: None,
        });
        self.unresolved.push(index);
    }

    fn cancel(&mut self, rng: &mut Random) {
        if !self.unresolved.is_empty() {
            let index = self
                .unresolved
                .swap_remove(rng.index(self.unresolved.len()));
            let call = &mut self.calls[index];
            call.allowed.push(Outcome::Cancelled);
            let (src, id) = (call.path.src, call.id);
            self.ep(src).cancel(id);
        }
    }

    fn resolve(&mut self, rng: &mut Random) {
        if self.responders.is_empty() {
            return;
        }
        let (index, responder) = self
            .responders
            .swap_remove(rng.index(self.responders.len()));
        let call = &mut self.calls[index];
        if rng.index(3) == 0 {
            call.allowed.push(Outcome::Dropped);
            drop(responder);
        } else {
            match self.coverage.sync(responder.reply(call.value ^ 0x1234)) {
                Ok(()) => {
                    call.allowed.push(Outcome::Replied);
                    if call.outcome == Some(Outcome::TimedOut) {
                        self.coverage.replies_after_timeout += 1;
                    }
                }
                Err(Error::NoRoute | Error::PeerLost)
                    if call.outcome.is_some() || call.allowed.contains(&Outcome::Lost) => {}
                Err(error) => panic!("unexpected responder failure: {error:?}"),
            }
        }
    }

    fn open(&mut self, path: Path, head: u64, rng: &mut Random) {
        let (src_up, dst_up) = self.connection(path);
        let credit = 2 << rng.index(3);
        let result = self.ep(path.src).open_stream(
            self.addr(path.src, path.dst),
            &STREAM,
            head,
            stream_opts(credit),
        );
        let tx = match self.coverage.sync(result) {
            Ok(tx) => tx,
            Err(Error::NoRoute) if !src_up => return,
            Err(Error::PeerLost) if src_up && !dst_up => return,
            Err(Error::Full) => return,
            Err(error) => panic!("unexpected stream open failure: {error:?}"),
        };
        let tx_id = tx.id();
        let rx_id = StreamId {
            peer: self.addr(path.dst, path.src).peer,
            id: tx_id.id,
        };
        let index = self.streams.len();
        assert!(self.tx_index.insert((path.src, tx_id), index).is_none());
        assert!(self.rx_index.insert((path.dst, rx_id), index).is_none());
        self.streams.push(Stream {
            path,
            head,
            tx: Some(tx),
            rx: None,
            opened: false,
            queued: Vec::new(),
            delivered: 0,
            normal_end: false,
            aborted: false,
            rx_closed: false,
            rx_ended: false,
            tx_ended: false,
            tx_loss_possible: !dst_up,
            disrupted: !dst_up,
            full: false,
        });
        self.active_streams.push(index);
    }

    fn stream_action(&mut self, value: u64, rng: &mut Random) {
        if self.active_streams.is_empty() {
            return;
        }
        let index = self.active_streams[rng.index(self.active_streams.len())];
        let stream = &mut self.streams[index];
        match rng.index(10) {
            0 if stream.rx.is_some() => {
                stream.rx_closed = true;
                drop(stream.rx.take());
            }
            1 if stream.tx.is_some() => {
                stream.aborted = true;
                drop(stream.tx.take());
            }
            2 if stream.tx.is_some() => {
                let tx = stream.tx.take().unwrap();
                match self.coverage.sync(tx.end()) {
                    Ok(()) => stream.normal_end = true,
                    Err(Error::Closed | Error::NoRoute | Error::PeerLost)
                        if stream.disrupted || stream.rx_closed => {}
                    Err(error) => panic!("unexpected stream end failure: {error:?}"),
                }
            }
            _ => {
                if let Some(tx) = &mut stream.tx {
                    match self.coverage.sync(tx.send(value)) {
                        Ok(()) => stream.queued.push(value),
                        Err(Error::Full) => stream.full = true,
                        Err(Error::Closed | Error::NoRoute | Error::PeerLost)
                            if stream.disrupted || stream.rx_closed => {}
                        Err(error) => panic!("unexpected stream item failure: {error:?}"),
                    }
                }
            }
        }
    }

    fn disconnect_or_dial(&mut self, rng: &mut Random) {
        let (a, b) = EDGES[rng.index(EDGES.len())];
        if connected(&self.links[a], &self.links[b]) {
            for call in self.calls.iter_mut().filter(|call| call.outcome.is_none()) {
                if call.path.uses(a, b) {
                    call.allowed.push(Outcome::Lost);
                }
            }
            for &index in &self.active_streams {
                let stream = &mut self.streams[index];
                if stream.path.uses(a, b) {
                    stream.disrupted = true;
                    stream.tx_loss_possible |= stream.tx.is_some();
                }
            }
            let (from, to) = if rng.index(2) == 0 { (a, b) } else { (b, a) };
            self.links[from].close_session(self.links[from].peer(HOSTS[to]));
            self.observe_sessions();
        } else {
            dial(&self.links[a], &self.links[b], Retry::Never);
        }
    }

    fn rebuild(&mut self, index: usize) {
        self.pump_all();
        let touches = |path: Path| path.src == index || path.dst == index;
        // Rebuilding preserves the address of already-sent one-way traffic.
        let busy = self
            .calls
            .iter()
            .any(|c| touches(c.path) && c.outcome.is_none())
            || self
                .active_streams
                .iter()
                .any(|&i| touches(self.streams[i].path))
            || self
                .responders
                .iter()
                .any(|&(i, _)| touches(self.calls[i].path));
        if !busy {
            let (host, _) = SLOTS[index];
            drop(self.endpoints[index].take());
            self.epochs[index] += 1;
            let replacement = model_endpoint(&self.links[host], index, self.epochs[index]);
            assert_eq!(replacement.epoch(), self.epochs[index]);
            self.endpoints[index] = Some(replacement);
            self.coverage.rebuilds += 1;
        }
    }

    fn drain(&mut self, at: usize) {
        while let Some(event) = self.endpoints[at].as_mut().unwrap().poll() {
            self.coverage.inline_events += u64::from(INLINE_SLOTS.contains(&at));
            match event {
                Incoming::Message(envelope) => {
                    let from = envelope.from();
                    let epoch = envelope.epoch();
                    let value = envelope.take(&NOTICE).unwrap();
                    let (path, prio, expected_epoch) = self
                        .notices
                        .remove(&value)
                        .unwrap_or_else(|| panic!("invented or duplicate notice {value} at {at}"));
                    assert_eq!(at, path.dst);
                    assert_eq!(from, self.addr(at, path.src));
                    assert_eq!(epoch, expected_epoch);
                    let key = (path.src, path.dst, prio);
                    if let Some(last) = self.notice_order.insert(key, value) {
                        assert!(
                            value > last,
                            "out-of-order notice {value} after {last} on {key:?}"
                        );
                    }
                    self.coverage.notices += 1;
                }
                Incoming::Request(req) => {
                    let (from, id) = (req.from(), req.id());
                    let (value, responder) = req.take(&RPC).unwrap();
                    let index = self.request_index[&value];
                    let call = &self.calls[index];
                    assert!(!call.request_seen, "duplicate request {value}");
                    assert_eq!(at, call.path.dst);
                    assert_eq!(from, self.addr(at, call.path.src));
                    assert_eq!(id.id, call.id.0);
                    assert_eq!(id.peer, from.peer);
                    self.calls[index].request_seen = true;
                    self.responders.push((index, responder));
                }
                Incoming::Reply { call, result } => {
                    let index = self.call_index.get(&(at, call)).unwrap_or_else(|| {
                        panic!("reply for unaccepted call {call:?} at endpoint {at}: {result:?}")
                    });
                    let entry = &mut self.calls[*index];
                    let outcome = match result {
                        Ok(value) => {
                            assert_eq!(value.take(&RPC).unwrap(), entry.value ^ 0x1234);
                            Outcome::Replied
                        }
                        Err(Error::Rejected(RejectReason::Dropped)) => Outcome::Dropped,
                        Err(Error::Timeout) => {
                            assert!(
                                entry
                                    .deadline
                                    .is_some_and(|deadline| Instant::now() >= deadline)
                            );
                            Outcome::TimedOut
                        }
                        Err(Error::Cancelled) => Outcome::Cancelled,
                        Err(Error::PeerLost) => Outcome::Lost,
                        Err(error) => panic!("unexpected call result {error:?} for {entry:?}"),
                    };
                    assert!(
                        entry.outcome.is_none(),
                        "repeated call outcome for {entry:?}"
                    );
                    assert!(
                        entry.allowed.contains(&outcome),
                        "unexpected outcome {outcome:?} for {entry:?}",
                    );
                    entry.outcome = Some(outcome);
                    self.coverage.outcome(outcome, entry.deadline.is_some());
                }
                Incoming::Cancel(id) => {
                    let call = &mut self.calls[self.cancel_index[&(at, id)]];
                    assert!(
                        call.allowed.contains(&Outcome::Cancelled)
                            || (id.peer == keel_link::Peer::LOCAL
                                && call.deadline.is_some_and(|at| at <= Instant::now()))
                    );
                    assert!(call.request_seen);
                    assert!(!call.cancel_seen, "duplicate Cancel {id:?}");
                    call.cancel_seen = true;
                }
                Incoming::StreamOpen(mut rx) => {
                    let id = rx.id();
                    let index = self.rx_index[&(at, id)];
                    let from = self.addr(at, self.streams[index].path.src);
                    let stream = &mut self.streams[index];
                    assert!(!stream.opened, "duplicate stream open {id:?}");
                    assert_eq!(from, rx.from());
                    assert_eq!(rx.take_head(&STREAM).unwrap(), stream.head);
                    stream.opened = true;
                    stream.rx = Some(rx);
                }
                Incoming::StreamItem { stream: id, item } => {
                    let stream = &mut self.streams[self.rx_index[&(at, id)]];
                    assert!(stream.opened && !stream.rx_ended && !stream.rx_closed);
                    let value = item.take(&STREAM).unwrap();
                    assert_eq!(
                        stream.queued.get(stream.delivered).copied(),
                        Some(value),
                        "invented, duplicate or out-of-order item for stream {id:?}",
                    );
                    stream.delivered += 1;
                    self.coverage.stream_items += 1;
                }
                Incoming::StreamEnd { stream: id, result } => {
                    self.stream_ended(at, id, result);
                }
                Incoming::Writable(id) => {
                    let stream = &self.streams[self.tx_index[&(at, id)]];
                    assert!(stream.full);
                }
                Incoming::SendReady { .. } => panic!("unrequested capacity notification"),
                Incoming::Peer(event) => panic!("unwatched peer event: {event:?}"),
            }
        }
    }

    fn stream_ended(&mut self, at: usize, id: StreamId, result: Result<(), Error>) {
        // Independent links can choose the same correlation id for opposite directions.
        let sender_side = matches!(result, Err(Error::Closed))
            || (matches!(result, Err(Error::PeerLost))
                && self.tx_index.get(&(at, id)).is_some_and(|&i| {
                    let stream = &self.streams[i];
                    stream.tx_loss_possible && !stream.tx_ended
                }));
        if sender_side {
            let stream = &mut self.streams[self.tx_index[&(at, id)]];
            assert!(!stream.tx_ended, "duplicate sender end {id:?}");
            assert!(stream.rx_closed || stream.disrupted);
            stream.tx_ended = true;
            drop(stream.tx.take());
        } else {
            let stream = &mut self.streams[self.rx_index[&(at, id)]];
            assert!(!stream.rx_ended, "duplicate receiver end {id:?}");
            assert!(stream.opened);
            match result {
                Ok(()) => {
                    assert!(stream.normal_end);
                    if !stream.rx_closed {
                        assert_eq!(stream.delivered, stream.queued.len());
                    }
                }
                Err(Error::Aborted) => assert!(stream.aborted),
                Err(Error::PeerLost) => assert!(stream.disrupted),
                Err(error) => panic!("unexpected stream end {id:?}: {error:?}"),
            }
            stream.rx_ended = true;
            drop(stream.rx.take());
        }
    }

    fn poll_host(&mut self, host: usize) {
        self.links[host].poll();
        for at in INLINE_SLOTS {
            if SLOTS[at].0 == host {
                self.drain(at);
            }
        }
    }

    fn pump_all(&mut self) {
        for host in 0..self.links.len() {
            self.poll_host(host);
        }
        for at in 0..SLOTS.len() {
            if !INLINE_SLOTS.contains(&at) {
                self.drain(at);
            }
        }
        self.observe_sessions();
        self.unresolved.retain(|&i| self.calls[i].outcome.is_none());
        self.active_streams.retain(|&i| {
            let stream = &self.streams[i];
            stream.tx.is_some() || stream.rx.is_some()
        });
    }

    fn finish(&mut self) {
        self.pump_all();
        for index in std::mem::take(&mut self.unresolved) {
            let call = &mut self.calls[index];
            call.allowed.push(Outcome::Cancelled);
            let (src, id) = (call.path.src, call.id);
            self.ep(src).cancel(id);
        }
        self.pump_all();
        let deadline = Instant::now() + TIMEOUT;
        loop {
            self.pump_all();
            if self.calls.iter().all(|call| call.outcome.is_some()) {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "accepted call did not reach an outcome"
            );
            std::thread::sleep(Duration::from_micros(200));
        }

        self.responders.clear();

        // The final notice in each live direction follows all queued normal traffic.
        let mut final_notices = 0;
        for (src, &(from, _)) in SLOTS.iter().enumerate() {
            for (dst, &(to, _)) in SLOTS.iter().enumerate() {
                if src == dst || (from != to && !connected(&self.links[from], &self.links[to])) {
                    continue;
                }
                let opts = send_opts();
                let value = u64::MAX - (src * SLOTS.len() + dst) as u64;
                self.ep(src)
                    .send(self.addr(src, dst), &NOTICE, value, opts)
                    .unwrap();
                self.record_notice(Path { src, dst }, value, 0);
                final_notices += 1;
                let deadline = Instant::now() + TIMEOUT;
                while self.notices.contains_key(&value) {
                    self.pump_all();
                    assert!(Instant::now() < deadline, "final notice did not arrive");
                }
            }
        }
        self.coverage.notices -= final_notices;
        self.coverage.late_replies_discarded = self
            .links
            .iter()
            .map(|link| link.stats().late_replies)
            .sum();
    }
}

fn run(seed: u64, steps: usize) -> Coverage {
    let mut rng = Random(seed);
    let mode = WIRES[(seed % 2) as usize];
    let mut model = Model::new(mode, seed & 2 != 0);
    for step in 0..steps {
        let src = rng.index(SLOTS.len());
        let dst = (src + 1 + rng.index(SLOTS.len() - 1)) % SLOTS.len();
        let path = Path { src, dst };
        let value = step as u64;
        match rng.index(100) {
            0..=23 => model.notice(path, value, &mut rng),
            24..=39 => model.call(path, value, &mut rng),
            40..=51 => model.resolve(&mut rng),
            52..=56 => model.cancel(&mut rng),
            57..=62 => model.open(path, value, &mut rng),
            63..=74 => model.stream_action(value, &mut rng),
            75..=81 => {
                model.poll_host(rng.index(HOSTS.len()));
                if !INLINE_SLOTS.contains(&dst) {
                    model.drain(dst);
                }
                model.observe_sessions();
            }
            82..=84 => std::thread::sleep(Duration::from_micros([40, 100, 250][rng.index(3)])),
            85..=94 => model.pump_all(),
            95..=98 => model.disconnect_or_dial(&mut rng),
            _ => model.rebuild(dst),
        }
    }
    model.finish();
    model.coverage
}

fn checked_run(seed: u64, steps: usize) -> Coverage {
    match std::panic::catch_unwind(|| run(seed, steps)) {
        Ok(coverage) => coverage,
        Err(error) => {
            eprintln!(
                "random trace failed: KEEL_LINK_SOAK_BASE_SEED={seed} KEEL_LINK_SOAK_SEEDS=1 KEEL_LINK_SOAK_STEPS={steps}"
            );
            std::panic::resume_unwind(error);
        }
    }
}

#[test]
fn randomized_semantics() {
    for seed in 0..4 {
        checked_run(seed, 1500);
    }
}

#[test]
#[ignore = "long randomized traces"]
fn soak() {
    let read = |key, default| {
        std::env::var(key)
            .map(|value| {
                value
                    .parse()
                    .unwrap_or_else(|_| panic!("invalid {key}: {value:?}"))
            })
            .unwrap_or(default)
    };
    let base = read("KEEL_LINK_SOAK_BASE_SEED", 0);
    let seeds = read("KEEL_LINK_SOAK_SEEDS", 40);
    let steps = read("KEEL_LINK_SOAK_STEPS", 20_000).try_into().unwrap();
    let mut total = Coverage::default();
    for offset in 0..seeds {
        let seed = base + offset;
        let coverage = checked_run(seed, steps);
        eprintln!("seed {seed}: {coverage:?}");
        total.accumulate(&coverage);
    }
    eprintln!("passed {seeds} seeds from {base}, {steps} steps per seed");
    eprintln!("total: {total:?}");
}
