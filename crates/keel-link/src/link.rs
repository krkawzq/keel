use std::cell::Cell;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet, hash_map::Entry};
use std::fmt;
use std::hash::{BuildHasherDefault, Hasher};
use std::os::fd::{AsRawFd, BorrowedFd};
use std::sync::atomic::{
    AtomicBool, AtomicU8, AtomicU32, AtomicU64,
    Ordering::{Acquire, Relaxed, Release},
};
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

use parking_lot::{Mutex, RwLock};

use crate::buf::{Body, Buffers, Encoded};
use crate::conn::{Assembly, Conn, Output};
use crate::wire::Listener;

#[path = "network.rs"]
mod network;
use crate::endpoint::EndpointState;
use crate::frame::{ErrorCode, Header, Kind};
use crate::incoming::{DecodeContext, ReplyHandle, ReplyPeer, ReplyToken};
use crate::mailbox::Mailbox;
use crate::spin::SpinState;
use crate::stats::Counters;
use crate::stream::{RxFlow, TxFlow};
use crate::sys::{CounterFd, Epoll, monotonic_ns, random_u64};
use crate::*;
use network::Dial;

const WAKE: u64 = 0;
const TIMER: u64 = 1;
const LISTENER: u64 = 2;
const DIRECT_READS_PER_SCAN: u8 = 16;
const DIRECT_SCAN_NS: u64 = 20_000;
const DIRECT_CLOCK_INTERVAL: u8 = 4;

#[derive(Clone)]
pub struct Link(pub(crate) Arc<Core>);

impl fmt::Debug for Link {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Link")
            .field("name", &self.name())
            .finish_non_exhaustive()
    }
}

pub(crate) struct Core {
    pub config: LinkConfig,
    name: Arc<str>,
    incarnation: Incarnation,
    clock_base: (Instant, u64),
    local_addr: Option<LinkAddr>,
    epoll: Epoll,
    wake: Arc<CounterFd>,
    timer: CounterFd,
    poll_lock: Mutex<PollDrive>,
    external_wait: AtomicBool,
    spin: SpinState,
    dirty: Mutex<HashSet<u64>>,
    pub buffers: Arc<Buffers>,
    stats: Counters,
    closed: AtomicBool,
    next_id: AtomicU64,
    // Only the driver and network management take net. They may enter the
    // other tables or a Writer; none of those paths can acquire net.
    // Endpoint reads precede calls/streams for local publication. Per-flow
    // send gates are independent of the driver and precede both tables.
    // Net/calls -> timer_arms and Writer -> dirty are leaf lock pairs.
    net: Mutex<Net>,
    peers: RwLock<Peers>,
    endpoints: RwLock<Endpoints>,
    calls: Mutex<Calls>,
    streams: Mutex<Streams>,
    timer_arms: Mutex<TimerArms>,
    call_at: AtomicU64,
}

#[derive(Default)]
struct Net {
    assembly: Assembly,
    timers: BinaryHeap<Reverse<(u64, Timer)>>,
    listener: Option<Listener>,
    connections: IdMap<u64, Conn>,
    hot: Option<u64>,
    active: HashMap<Peer, u64>,
    dials: HashMap<Peer, Dial>,
    read_again: HashSet<u64>,
    read_ready: Vec<u64>,
    write_ready: Vec<u64>,
}

#[derive(Default)]
struct PollDrive {
    direct_reads: u8,
    unchecked_reads: u8,
    scan_by: u64,
}

impl PollDrive {
    fn reserve_direct_read(&mut self) -> bool {
        if self.direct_reads == DIRECT_READS_PER_SCAN || self.scan_by == 0 {
            self.start_scan(monotonic_ns());
            return false;
        }
        self.direct_reads += 1;
        true
    }

    fn start_scan(&mut self, now: u64) {
        self.direct_reads = 0;
        self.unchecked_reads = 0;
        self.scan_by = now.saturating_add(DIRECT_SCAN_NS);
    }

    fn empty_read_needs_scan(&mut self, clock: impl FnOnce() -> u64) -> bool {
        self.unchecked_reads += 1;
        if self.unchecked_reads < DIRECT_CLOCK_INTERVAL {
            return false;
        }
        self.unchecked_reads = 0;
        let now = clock();
        if now >= self.scan_by {
            self.start_scan(now);
            return true;
        }
        false
    }

    fn received_at(&mut self, now: u64) {
        // The batch timestamp also bounds time spent probing the socket.
        self.unchecked_reads = 0;
        if now >= self.scan_by {
            self.scan_by = 0;
        }
    }
}

#[derive(Default)]
struct Peers {
    peer_ids: HashMap<Arc<str>, Peer>,
    peers: Vec<PeerState>,
    routes: HashMap<String, Addr>,
}

struct PeerState {
    name: Arc<str>,
    session: Option<Arc<Session>>,
}

pub(crate) struct Session {
    id: SessionId,
    incarnation: Incarnation,
    output: Arc<Output>,
    live: AtomicBool,
}

impl Session {
    pub(crate) fn identity(&self) -> (SessionId, Incarnation) {
        (self.id, self.incarnation)
    }
}

#[derive(Default)]
struct Endpoints {
    fences: HashMap<EpId, u64>,
    by_id: HashMap<EpId, Arc<EndpointState>>,
    inline: HashMap<u64, EpId>,
}

#[derive(Default)]
struct Calls {
    entries: IdMap<CallId, Call>,
    owners: OwnerIndex<CallId>,
    counts: IdMap<(usize, Peer), u32>,
    deadlines: BinaryHeap<Reverse<(u64, CallId)>>,
}

type IdMap<K, V> = HashMap<K, V, BuildHasherDefault<IdHasher>>;

/// These tables insert only local sequence numbers and endpoint identities.
#[derive(Default)]
struct IdHasher(u64);

impl Hasher for IdHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.write_u64(u64::from(byte));
        }
    }

    fn write_usize(&mut self, value: usize) {
        self.write_u64(value as u64);
    }

    fn write_u64(&mut self, value: u64) {
        self.0 = (self.0.rotate_left(5) ^ value).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
}

#[derive(Default)]
struct Streams {
    tx: HashMap<StreamId, Tx>,
    rx: HashMap<StreamId, Rx>,
    tx_owners: OwnerIndex<StreamId>,
    rx_owners: OwnerIndex<StreamId>,
}

#[derive(Default)]
struct TimerArms {
    net: Option<u64>,
    calls: Option<u64>,
}

pub(crate) struct Resolved {
    pub addr: Addr,
    session: Option<Arc<Session>>,
}

impl Resolved {
    fn route(&self) -> Route {
        Route {
            addr: self.addr,
            session: self.session.as_ref().map(|session| session.id),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Route {
    pub addr: Addr,
    pub session: Option<SessionId>,
}

pub(crate) enum Prepared {
    Local(Option<Body>),
    Wire(Encoded),
}

impl Prepared {
    fn take_local(&mut self) -> Body {
        match self {
            Self::Local(body) => body.take().expect("one delivery per value"),
            Self::Wire(_) => unreachable!("local destination"),
        }
    }
}

struct Call {
    endpoint: Arc<EndpointState>,
    // An endpoint name can be reused while the old local handler is finishing.
    local_handler: Weak<EndpointState>,
    route: Route,
    header: Header,
    deadline: Option<u64>,
}

impl Call {
    fn notify_cancel(handler: &Weak<EndpointState>, id: CallId) {
        if let Some(ep) = handler.upgrade() {
            ep.push(Incoming::Cancel(RequestId {
                peer: Peer::LOCAL,
                id: id.0,
            }));
        }
    }

    fn count_key(&self) -> (usize, Peer) {
        // A rebuilt endpoint can use the same address while its predecessor
        // finishes teardown. Its in-flight limit belongs to its own mailbox.
        (Arc::as_ptr(&self.endpoint).addr(), self.route.addr.peer)
    }
}

struct Tx {
    endpoint: Arc<EndpointState>,
    flow: Arc<TxFlow>,
    initial: u32,
    blocked: bool,
}

impl Tx {
    fn add_credit(&self, n: u32) -> u32 {
        let credit = self
            .flow
            .credit
            .load(Relaxed)
            .saturating_add(n)
            .min(self.initial);
        self.flow.credit.store(credit, Release);
        credit
    }
}

struct Rx {
    endpoint: Arc<EndpointState>,
    flow: Arc<RxFlow>,
    threshold: u32,
    consumed: u32,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Timer {
    Connection(u64),
    Dial(Peer, u64),
}

fn ns(duration: Duration) -> u64 {
    duration.as_nanos().min(u64::MAX as u128) as u64
}

#[derive(Clone, Copy)]
struct PollBatch {
    link_key: usize,
    now: u64,
}

thread_local! {
    static POLL_BATCH: Cell<Option<PollBatch>> = const { Cell::new(None) };
}

pub(crate) fn in_poll(link_key: usize) -> bool {
    POLL_BATCH
        .get()
        .is_some_and(|batch| batch.link_key == link_key)
}

struct RestorePoll(Option<PollBatch>);

impl Drop for RestorePoll {
    fn drop(&mut self) {
        POLL_BATCH.set(self.0);
    }
}

impl Peers {
    fn insert_peer(&mut self, name: &str) -> Peer {
        let id = Peer(self.peers.len() as u64 + 1);
        let name = Arc::<str>::from(name);
        self.peer_ids.insert(name.clone(), id);
        self.peers.push(PeerState {
            name,
            session: None,
        });
        id
    }

    fn peer(&mut self, name: &str) -> Peer {
        if let Some(id) = self.peer_ids.get(name) {
            return *id;
        }
        self.insert_peer(name)
    }

    fn try_peer(&mut self, name: &str, max_peers: usize) -> Option<Peer> {
        if let Some(id) = self.peer_ids.get(name) {
            return Some(*id);
        }
        if max_peers > 0 && self.peers.len() >= max_peers {
            return None;
        }
        Some(self.insert_peer(name))
    }

    fn get_peer(&self, peer: Peer) -> Option<&PeerState> {
        let index = usize::try_from(peer.0.checked_sub(1)?).ok()?;
        self.peers.get(index)
    }

    fn session(&self, peer: Peer) -> Option<&Arc<Session>> {
        self.get_peer(peer)?.session.as_ref()
    }

    fn resolve(&self, addr: Addr) -> Result<Resolved, Error> {
        let session = if addr.peer == Peer::LOCAL {
            None
        } else {
            Some(self.session(addr.peer).ok_or(Error::NoRoute)?.clone())
        };
        Ok(Resolved { addr, session })
    }
}

impl Endpoints {
    fn reverse(&self, header: Header, kind: Kind) -> Header {
        let epoch = self.by_id.get(&header.dst).map_or(0, |ep| ep.opts.epoch);
        Header {
            epoch,
            send_ts: 0,
            ..header.reversed(kind)
        }
    }

    fn fenced(&self, header: Header) -> bool {
        self.fences
            .get(&header.src)
            .is_some_and(|epoch| header.epoch < *epoch)
    }
}

// Endpoint names can be reused during teardown. The primary table holds
// an Arc for the lifetime of every indexed entry, pinning the allocation.
#[derive(Clone, Copy, Eq, PartialEq, Hash)]
enum Owner {
    Endpoint(usize),
    Session(SessionId),
}

impl Owner {
    fn endpoint(ep: &Arc<EndpointState>) -> Self {
        Self::Endpoint(Arc::as_ptr(ep).addr())
    }
}

trait Owned {
    fn owners(&self) -> (Owner, Option<SessionId>);
}

impl Owned for Call {
    fn owners(&self) -> (Owner, Option<SessionId>) {
        (Owner::endpoint(&self.endpoint), self.route.session)
    }
}

impl Owned for Tx {
    fn owners(&self) -> (Owner, Option<SessionId>) {
        (Owner::endpoint(&self.endpoint), self.flow.route.session)
    }
}

impl Owned for Rx {
    fn owners(&self) -> (Owner, Option<SessionId>) {
        (Owner::endpoint(&self.endpoint), self.flow.route.session)
    }
}

// Small tables are cheap to scan. Activate the index while growing so
// the first disconnect never rebuilds a large table under the Link lock.
// Keep it active after a drain because sparse maps retain their capacity.
struct OwnerIndex<I>(Option<HashMap<Owner, HashSet<I>>>);

impl<I> Default for OwnerIndex<I> {
    fn default() -> Self {
        Self(None)
    }
}

impl<I: Copy + Eq + std::hash::Hash> OwnerIndex<I> {
    fn prepare<V: Owned, S>(&mut self, table: &HashMap<I, V, S>) {
        if self.0.is_none() && table.len() >= 128 {
            self.0 = Some(HashMap::new());
            for (&id, value) in table {
                self.insert(id, value);
            }
        }
    }

    fn insert(&mut self, id: I, value: &impl Owned) {
        if let Some(index) = &mut self.0 {
            let (endpoint, session) = value.owners();
            index.entry(endpoint).or_default().insert(id);
            if let Some(session) = session {
                index.entry(Owner::Session(session)).or_default().insert(id);
            }
        }
    }

    fn remove(&mut self, id: I, value: &impl Owned) {
        if let Some(index) = &mut self.0 {
            let (endpoint, session) = value.owners();
            for key in [Some(endpoint), session.map(Owner::Session)]
                .into_iter()
                .flatten()
            {
                let Entry::Occupied(mut entry) = index.entry(key) else {
                    unreachable!()
                };
                let removed = entry.get_mut().remove(&id);
                debug_assert!(removed);
                if entry.get().is_empty() {
                    entry.remove();
                }
            }
        }
    }

    fn matching<V: Owned, S>(&self, owner: Owner, table: &HashMap<I, V, S>) -> Vec<I> {
        if let Some(index) = &self.0 {
            return index
                .get(&owner)
                .map(|ids| ids.iter().copied().collect())
                .unwrap_or_default();
        }
        table
            .iter()
            .filter_map(|(&id, v)| {
                let (endpoint, session) = v.owners();
                (endpoint == owner || session.map(Owner::Session) == Some(owner)).then_some(id)
            })
            .collect()
    }
}

impl Streams {
    fn insert_tx(&mut self, id: StreamId, tx: Tx) {
        self.tx_owners.prepare(&self.tx);
        self.tx_owners.insert(id, &tx);
        self.tx.insert(id, tx);
    }

    fn remove_tx(&mut self, id: StreamId) -> Option<Tx> {
        let tx = self.tx.remove(&id)?;
        self.tx_owners.remove(id, &tx);
        Some(tx)
    }

    fn remove_rx(&mut self, id: StreamId) -> Option<Rx> {
        let rx = self.rx.remove(&id)?;
        self.rx_owners.remove(id, &rx);
        Some(rx)
    }

    fn matching(&self, owner: Owner) -> (Vec<StreamId>, Vec<StreamId>) {
        (
            self.tx_owners.matching(owner, &self.tx),
            self.rx_owners.matching(owner, &self.rx),
        )
    }
}

impl Calls {
    fn take_owned(&mut self, owner: Owner) -> Vec<(CallId, Call)> {
        self.owners
            .matching(owner, &self.entries)
            .into_iter()
            .map(|id| (id, self.remove_call(id).unwrap()))
            .collect()
    }

    fn register_call(&mut self, id: CallId, call: Call, limit: u32) -> Result<&mut Call, Error> {
        if limit == 0 {
            return Err(Error::Full);
        }
        let count = self.counts.entry(call.count_key()).or_default();
        if *count >= limit {
            return Err(Error::Full);
        }
        *count += 1;
        self.owners.prepare(&self.entries);
        self.owners.insert(id, &call);
        Ok(self.entries.entry(id).or_insert(call))
    }

    fn remove_call(&mut self, id: CallId) -> Option<Call> {
        self.remove_call_matching(id, |_| true)
    }

    fn remove_call_matching(
        &mut self,
        id: CallId,
        matches: impl FnOnce(&Call) -> bool,
    ) -> Option<Call> {
        let Entry::Occupied(entry) = self.entries.entry(id) else {
            return None;
        };
        if !matches(entry.get()) {
            return None;
        }
        let call = entry.remove();
        self.owners.remove(id, &call);
        let count = self.counts.entry(call.count_key());
        if let Entry::Occupied(mut count) = count {
            *count.get_mut() -= 1;
            if *count.get() == 0 {
                count.remove();
            }
        }
        Some(call)
    }
}

impl Core {
    fn observe(&self, out: &mut keel_observability::sources::Snapshot) -> bool {
        let Some(net) = self.net.try_lock() else {
            return false;
        };
        let active = net.active.len();
        let waiting = net.assembly.waiting.len();
        let reserved = net.assembly.reserved;
        let mut normal = 0usize;
        let mut urgent = 0usize;
        let mut rtt_max = 0;
        for key in net.active.values() {
            let Some((n, u, rtt)) = net.connections[key].queue_sample() else {
                return false;
            };
            normal = normal.saturating_add(n);
            urgent = urgent.saturating_add(u);
            rtt_max = rtt_max.max(rtt.unwrap_or_default());
        }
        drop(net);
        out.gauge("link_sessions", active as f64);
        out.gauge("link_receive_waiting", waiting as f64);
        out.gauge("link_assembly_reserved_bytes", reserved as f64);
        out.gauge("link_normal_queued_bytes", normal as f64);
        out.gauge("link_urgent_queued_bytes", urgent as f64);
        out.peak("link_session_rtt_max_seconds", rtt_max as f64 * 1e-9);
        true
    }

    fn observe_traffic(&self, out: &mut keel_observability::sources::Snapshot) -> bool {
        out.gauge(
            "link_receive_buffered_bytes",
            self.buffers.bytes.load(Relaxed) as f64,
        );
        out.gauge(
            "link_receive_paused",
            f64::from(self.buffers.paused.load(Relaxed)),
        );
        self.stats.observe(out)
    }
}

impl Link {
    pub fn new(config: LinkConfig) -> Result<Self, Error> {
        let epoll = Epoll::new()?;
        let wake = Arc::new(CounterFd::coalesced_event()?);
        Self::open(config, epoll, wake)
    }

    /// Whether a runtime source currently owns progress. The source can
    /// detach concurrently and may run on the caller's loop.
    pub fn has_runtime_driver(&self) -> bool {
        #[cfg(feature = "runtime")]
        {
            self.0
                .epoll
                .registrations
                .as_ref()
                .is_some_and(|r| r.is_active())
        }
        #[cfg(not(feature = "runtime"))]
        {
            false
        }
    }

    /// Create a Link whose descriptors can be driven by a runtime Source.
    #[cfg(feature = "runtime")]
    pub fn new_runtime(config: LinkConfig) -> Result<Self, Error> {
        let mut epoll = Epoll::new()?;
        let wake = Arc::new(CounterFd::coalesced_event()?);
        epoll.registrations = Some(Arc::new(crate::runtime::Registrations::new(wake.clone())));
        Self::open(config, epoll, wake)
    }

    fn open(config: LinkConfig, epoll: Epoll, wake: Arc<CounterFd>) -> Result<Self, Error> {
        let timer = CounterFd::timer()?;
        epoll.add(wake.fd().as_raw_fd(), WAKE, libc::EPOLLIN as u32)?;
        epoll.add(timer.fd().as_raw_fd(), TIMER, libc::EPOLLIN as u32)?;
        let bound = config.listen.as_ref().map(Listener::bind).transpose()?;
        let (listener, local_addr) = match bound {
            Some((listener, addr)) => {
                epoll.add(listener.fd(), LISTENER, libc::EPOLLIN as u32)?;
                (Some(listener), Some(addr))
            }
            None => (None, None),
        };
        let assembly = Assembly {
            limit: config.limits.recv_buffered.max(config.limits.max_body),
            ..Assembly::default()
        };
        let core = Arc::new(Core {
            name: Arc::from(config.name.as_str()),
            incarnation: Incarnation(random_u64()?),
            clock_base: (Instant::now(), monotonic_ns()),
            local_addr,
            buffers: Arc::new(Buffers::new(config.limits.recv_buffered, wake.clone())),
            config,
            epoll,
            wake,
            timer,
            poll_lock: Mutex::default(),
            external_wait: AtomicBool::new(false),
            spin: SpinState::default(),
            dirty: Mutex::default(),
            stats: Counters::default(),
            closed: AtomicBool::new(false),
            next_id: AtomicU64::new(0),
            net: Mutex::new(Net {
                listener,
                assembly,
                ..Net::default()
            }),
            peers: RwLock::default(),
            endpoints: RwLock::default(),
            calls: Mutex::default(),
            streams: Mutex::default(),
            timer_arms: Mutex::default(),
            call_at: AtomicU64::new(u64::MAX),
        });
        // A busy session writer must not suppress RPC and error counters.
        keel_observability::sources::register(&core, Core::observe);
        keel_observability::sources::register(&core, Core::observe_traffic);
        Ok(Self(core))
    }

    pub fn name(&self) -> &str {
        &self.0.config.name
    }
    pub fn incarnation(&self) -> Incarnation {
        self.0.incarnation
    }
    pub fn local_addr(&self) -> Option<LinkAddr> {
        self.0.local_addr.clone()
    }

    pub fn peer(&self, name: &str) -> Peer {
        if name == self.name() {
            Peer::LOCAL
        } else {
            self.0.peers.write().peer(name)
        }
    }

    pub(crate) fn try_peer(&self, name: &str) -> Option<Peer> {
        if name == self.name() {
            Some(Peer::LOCAL)
        } else {
            self.0.peers.write().try_peer(name, self.0.config.max_peers)
        }
    }

    pub fn peer_count(&self) -> usize {
        self.0.peers.read().peers.len()
    }

    pub fn peer_name(&self, peer: Peer) -> Option<String> {
        if peer == Peer::LOCAL {
            Some(self.name().to_owned())
        } else {
            self.0
                .peers
                .read()
                .get_peer(peer)
                .map(|p| p.name.to_string())
        }
    }

    pub fn session(&self, peer: Peer) -> Option<(SessionId, Incarnation)> {
        self.0
            .peers
            .read()
            .session(peer)
            .map(|s| (s.id, s.incarnation))
    }

    /// Check that a specific registration still belongs to the live session.
    /// Holding the probe does not keep a listener or a driver alive.
    pub fn session_probe(
        &self,
        peer: Peer,
        expected: Option<(SessionId, Incarnation)>,
    ) -> impl Fn() -> bool + Send + Sync + 'static + use<> {
        let weak = Arc::downgrade(&self.0);
        move || {
            weak.upgrade().is_some_and(|core| {
                let link = Link(core);
                !link.is_closed()
                    && (peer == Peer::LOCAL || expected.is_some())
                    && link.session(peer) == expected
            })
        }
    }

    pub fn set_route(&self, service: &str, to: Addr) {
        self.0.peers.write().routes.insert(service.to_owned(), to);
    }

    pub fn remove_route(&self, service: &str) {
        self.0.peers.write().routes.remove(service);
    }

    pub fn route(&self, service: &str) -> Option<Addr> {
        self.0.peers.read().routes.get(service).copied()
    }

    pub fn fence(&self, ep: EpId, min_epoch: u64) {
        let mut state = self.0.endpoints.write();
        let epoch = state.fences.entry(ep).or_default();
        *epoch = (*epoch).max(min_epoch);
    }

    pub fn endpoint(&self, name: &str, opts: EndpointOpts) -> Result<Endpoint, Error> {
        // Announced endpoints are serialized with the handshake's service list.
        let mut net = opts.announce.then(|| self.0.net.lock());
        let mut state = self.0.endpoints.write();
        self.check_open()?;
        let id = EpId::of(name);
        if state.by_id.contains_key(&id) {
            return Err(Error::Exists);
        }
        let shared = Arc::new(EndpointState {
            id,
            name: name.to_owned(),
            opts,
            mail: Mailbox::new()?,
            watch: Mutex::default(),
            inline_key: opts.inline.then(|| self.event_key(true)),
            link_key: self.key(),
        });
        if let Some(key) = shared.inline_key {
            self.0
                .epoll
                .add(shared.mail.fd().as_raw_fd(), key, libc::EPOLLIN as u32)?;
            state.inline.insert(key, id);
        }
        state.by_id.insert(id, shared.clone());
        drop(state);
        if let Some(net) = net.as_mut() {
            self.announce(net, name, opts.epoch);
        }
        Ok(Endpoint {
            link: self.clone(),
            shared,
        })
    }

    pub fn poll(&self) -> usize {
        self.poll_wait(Some(Duration::ZERO))
    }

    /// Wait on the Link's own epoll and advance any ready work.
    ///
    /// The timeout includes the optional spin and zero timeout never spins.
    /// An attached runtime Source owns progress until it detaches.
    pub fn poll_wait(&self, timeout: Option<Duration>) -> usize {
        let Some(mut drive) = self.0.poll_lock.try_lock() else {
            return 0;
        };
        #[cfg(feature = "runtime")]
        if self
            .0
            .epoll
            .registrations
            .as_ref()
            .is_some_and(|registrations| registrations.is_active())
        {
            return 0;
        }
        if timeout == Some(Duration::ZERO) {
            if !self.0.external_wait.load(Relaxed)
                && let Some(work) = self.poll_direct(&mut drive, || {})
            {
                return work;
            }
            return self.poll_epoll(&mut drive, timeout, |_| {}).unwrap_or(0);
        }
        if self.is_closed() {
            return 0;
        }
        let spin = self.0.config.spin;
        let (budget, start) = self.0.spin.start(spin);
        let Some(start) = start else {
            return self.poll_epoll(&mut drive, timeout, |_| {}).unwrap_or(0);
        };
        let observe = |ready| {
            if let Spin::Adaptive(config) = spin {
                self.0.spin.observe(config, start, ready);
            }
        };
        let budget = timeout.map_or(budget, |timeout| timeout.min(budget));
        if budget.is_zero() {
            return self.poll_epoll(&mut drive, timeout, observe).unwrap_or(0);
        }
        loop {
            let work = match self.poll_direct(&mut drive, || observe(true)) {
                Some(0) => None,
                work @ Some(_) => work,
                None => self.poll_epoll(&mut drive, Some(Duration::ZERO), |ready| {
                    if ready {
                        observe(true);
                    }
                }),
            };
            if let Some(work) = work {
                return work;
            }
            let elapsed = start.elapsed();
            if elapsed >= budget {
                return self
                    .poll_epoll(
                        &mut drive,
                        timeout.map(|d| d.saturating_sub(elapsed)),
                        observe,
                    )
                    .unwrap_or(0);
            }
            std::hint::spin_loop();
        }
    }

    fn poll_epoll(
        &self,
        drive: &mut PollDrive,
        timeout: Option<Duration>,
        observe: impl FnOnce(bool),
    ) -> Option<usize> {
        let mut events = [libc::epoll_event { events: 0, u64: 0 }; 64];
        let ready = self.0.epoll.wait_once(&mut events, timeout);
        observe(ready.as_ref().is_ok_and(|&ready| ready != 0));
        let Ok(ready) = ready else {
            // An interrupted scan has not serviced any other descriptors.
            drive.scan_by = 0;
            return Some(0);
        };
        if ready == 0 {
            return None;
        }
        Some(self.poll_events(&events[..ready]))
    }

    fn poll_events(&self, events: &[libc::epoll_event]) -> usize {
        let mut state = self.0.net.lock();
        if self.is_closed() {
            self.0.wake.drain();
            return 0;
        }
        let _batch = self.poll_batch(monotonic_ns());
        let processed = self.poll_network(&mut state, events);
        processed + self.expire(&mut state) + self.flush_dirty(&mut state)
    }

    #[cfg(feature = "runtime")]
    pub(crate) fn runtime_registrations(
        &self,
    ) -> std::io::Result<Arc<crate::runtime::Registrations>> {
        self.0.epoll.registrations.clone().ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "Link must be created with Link::new_runtime",
            )
        })
    }

    #[cfg(feature = "runtime")]
    pub(crate) fn bind_runtime(
        &self,
        registrations: &Arc<crate::runtime::Registrations>,
    ) -> std::io::Result<crate::runtime::Binding> {
        let _drive = self.0.poll_lock.try_lock().ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::WouldBlock, "Link is being polled")
        })?;
        registrations.bind(self.clone())
    }

    #[cfg(feature = "runtime")]
    pub(crate) fn runtime_dispatch(&self, events: &[libc::epoll_event]) -> bool {
        if !events.is_empty() {
            self.poll_events(events);
        }
        if self.is_closed() {
            // close() releases the network lock after completing outstanding work.
            let _net = self.0.net.lock();
            true
        } else {
            false
        }
    }

    fn poll_batch(&self, now: u64) -> RestorePoll {
        RestorePoll(POLL_BATCH.replace(Some(PollBatch {
            link_key: self.key(),
            now,
        })))
    }

    fn key(&self) -> usize {
        Arc::as_ptr(&self.0).addr()
    }

    fn now(&self) -> u64 {
        POLL_BATCH
            .get()
            .filter(|batch| batch.link_key == self.key())
            .map_or_else(monotonic_ns, |batch| batch.now)
    }

    fn deadline_ns(&self, at: Instant) -> u64 {
        let (instant, nanos) = self.0.clock_base;
        match at.checked_duration_since(instant) {
            Some(elapsed) => nanos.saturating_add(ns(elapsed)),
            None => nanos.saturating_sub(ns(instant.duration_since(at))),
        }
    }

    pub fn wait_fd(&self) -> BorrowedFd<'_> {
        // A caller driving an exported epoll fd can expect poll() to service
        // whatever made that fd readable, even if a hot socket is idle.
        self.0.external_wait.store(true, Relaxed);
        self.0.epoll.fd()
    }

    pub fn flush(&self) {
        self.flush_dirty(&mut self.0.net.lock());
    }

    pub fn stats(&self) -> LinkStats {
        let sessions = self.session_stats(&self.0.net.lock());
        self.0
            .stats
            .snapshot(self.0.buffers.bytes.load(Relaxed), sessions)
    }

    /// Inspect receive backpressure without collecting per-method histograms.
    pub fn receive_pressure(&self) -> ReceivePressure {
        let net = self.0.net.lock();
        ReceivePressure {
            buffered: self.0.buffers.bytes.load(Acquire),
            paused: self.0.buffers.paused.load(Acquire),
            assembly_reserved: net.assembly.reserved,
            assembly_limit: net.assembly.limit,
            waiting_connections: net.assembly.waiting.len(),
        }
    }

    pub fn close(&self) {
        let mut net = self.0.net.lock();
        if self.0.closed.swap(true, Release) {
            return;
        }
        {
            let mut endpoints = self.0.endpoints.write();
            for endpoint in endpoints.by_id.values().filter(|ep| ep.opts.inline) {
                self.0.epoll.delete(endpoint.mail.fd().as_raw_fd());
            }
            endpoints.inline.clear();
        }
        self.close_network(&mut net);
        let now = self.now();
        let calls = {
            let mut calls = self.0.calls.lock();
            calls.counts.clear();
            calls.owners = OwnerIndex::default();
            calls.deadlines.clear();
            self.arm_calls(None);
            std::mem::take(&mut calls.entries)
        };
        for (_, call) in calls {
            self.complete(call, Err(Error::PeerLost), now);
        }
        self.finish_streams(None);
        net.timers.clear();
        self.set_timer(|arms| arms.net = None);
    }

    pub(crate) fn drop_endpoint(&self, ep: &Arc<EndpointState>) {
        {
            let mut endpoints = self.0.endpoints.write();
            if let Some(key) = ep.inline_key {
                endpoints.inline.remove(&key);
                self.0.epoll.delete(ep.mail.fd().as_raw_fd());
            }
            endpoints.by_id.remove(&ep.id);
        }
        let pending = self.0.calls.lock().take_owned(Owner::endpoint(ep));
        // Publish only after releasing the call table. A handler can release
        // its responder immediately on receipt of the cancellation.
        for (id, call) in pending {
            Call::notify_cancel(&call.local_handler, id);
        }
        let (tx, rx) = {
            let streams = self.0.streams.lock();
            let (tx, rx) = streams.matching(Owner::endpoint(ep));
            let tx: Vec<_> = tx
                .into_iter()
                .map(|id| streams.tx[&id].flow.clone())
                .collect();
            let rx: Vec<_> = rx
                .into_iter()
                .map(|id| streams.rx[&id].flow.clone())
                .collect();
            (tx, rx)
        };
        for flow in tx {
            let _ = self.end_stream(&flow, Some(ErrorCode::Aborted));
        }
        for flow in rx {
            self.close_rx(&flow);
        }
        // A poller can still have an endpoint snapshot. Drop any queued
        // application values here, outside the registry and network locks.
        while let Some(incoming) = ep.mail.pop(false) {
            drop(incoming);
        }
    }

    fn fresh_id(&self) -> u64 {
        self.0
            .next_id
            .fetch_update(Relaxed, Relaxed, |id| id.checked_add(1))
            .expect("keel-link id exhausted")
            + 1
    }

    fn event_key(&self, inline: bool) -> u64 {
        // The low bit lets socket readiness bypass the endpoint table.
        self.fresh_id()
            .checked_mul(2)
            .and_then(|id| id.checked_add(LISTENER + u64::from(inline)))
            .expect("keel-link event key exhausted")
    }

    fn is_closed(&self) -> bool {
        self.0.closed.load(Acquire)
    }

    fn check_open(&self) -> Result<(), Error> {
        if self.is_closed() {
            Err(Error::Closed)
        } else {
            Ok(())
        }
    }

    fn check_resolved(&self, route: &Resolved) -> Result<(), Error> {
        self.check_open()?;
        if route
            .session
            .as_ref()
            .is_some_and(|session| !session.live.load(Acquire))
        {
            return Err(Error::PeerLost);
        }
        Ok(())
    }

    pub(crate) fn resolve(&self, target: Target<'_>) -> Result<Resolved, Error> {
        self.check_open()?;
        if let Target::Addr(addr) = target
            && addr.peer == Peer::LOCAL
        {
            return Ok(Resolved {
                addr,
                session: None,
            });
        }
        let peers = self.0.peers.read();
        let addr = match target {
            Target::Addr(addr) => addr,
            Target::Session(addr, id) => {
                let route = peers.resolve(addr)?;
                if route.session.as_ref().map(|s| s.id) != Some(id) {
                    return Err(Error::PeerLost);
                }
                return Ok(route);
            }
            Target::Service(name) => *peers.routes.get(name).ok_or(Error::NoRoute)?,
        };
        peers.resolve(addr)
    }

    pub(crate) fn reply_route(&self, peer: Peer, token: &ReplyToken) -> Result<Resolved, Error> {
        self.check_open()?;
        let addr = Addr { peer, ep: token.ep };
        let route = if peer == Peer::LOCAL {
            Resolved {
                addr,
                session: None,
            }
        } else if let Some(session) = token.source.session().filter(|s| s.live.load(Acquire)) {
            Resolved {
                addr,
                session: Some(session),
            }
        } else {
            self.0.peers.read().resolve(addr)?
        };
        let incarnation = route
            .session
            .as_ref()
            .map_or(self.incarnation(), |s| s.incarnation);
        if token.incarnation != incarnation {
            return Err(Error::NoRoute);
        }
        Ok(route)
    }

    pub(crate) fn prepare<T: Value>(
        &self,
        addr: Addr,
        value: T,
        prefix: usize,
    ) -> Result<Prepared, Error> {
        if addr.peer == Peer::LOCAL && !self.0.config.force_encode {
            return Ok(Prepared::Local(Some(Body::direct(value))));
        }
        self.prepare_encoded(addr, &value, prefix)
    }

    pub(crate) fn prepare_ref<T: Value + Clone>(
        &self,
        addr: Addr,
        value: &T,
        prefix: usize,
    ) -> Result<Prepared, Error> {
        if addr.peer == Peer::LOCAL && !self.0.config.force_encode {
            return Ok(Prepared::Local(Some(Body::direct(value.clone()))));
        }
        self.prepare_encoded(addr, value, prefix)
    }

    fn prepare_encoded<T: Value>(
        &self,
        addr: Addr,
        value: &T,
        prefix: usize,
    ) -> Result<Prepared, Error> {
        let max = self.0.config.limits.max_body.min(u32::MAX as usize);
        let encoded = Encoded::new(value, max.checked_sub(prefix).ok_or(Error::TooLarge)?)?;
        if addr.peer == Peer::LOCAL {
            Ok(Prepared::Local(Some(Body::Encoded(
                self.0.buffers.copy(encoded.bytes()),
            ))))
        } else {
            Ok(Prepared::Wire(encoded))
        }
    }

    fn ctx(&self, endpoint: &EndpointState) -> DecodeContext {
        DecodeContext {
            link: Arc::downgrade(&self.0),
            ep: endpoint.id,
            epoch: endpoint.opts.epoch,
        }
    }

    fn envelope(
        &self,
        endpoint: &EndpointState,
        from: Peer,
        session: Option<(SessionId, Incarnation)>,
        header: Header,
        body: Body,
    ) -> Envelope {
        Envelope {
            session,
            from: Addr {
                peer: from,
                ep: header.src,
            },
            method: header.method,
            epoch: header.epoch,
            ctx: self.ctx(endpoint),
            body,
        }
    }

    fn record_send(&self, header: Header) {
        self.0.stats.sent(header.method);
    }

    fn record_receive(&self, header: Header, offset: Option<i64>, now: u64) {
        let latency =
            offset.map(|offset| now.saturating_sub(header.send_ts.saturating_add_signed(offset)));
        self.0.stats.received(header.method, latency);
    }

    fn destination<'s>(
        &self,
        state: &'s Endpoints,
        header: Header,
    ) -> Result<&'s Arc<EndpointState>, ErrorCode> {
        if state.fenced(header) {
            self.0.stats.fenced.fetch_add(1, Relaxed);
            return Err(ErrorCode::Fenced);
        }
        state.by_id.get(&header.dst).ok_or_else(|| {
            self.0.stats.no_endpoint.fetch_add(1, Relaxed);
            ErrorCode::NoEndpoint
        })
    }

    fn reverse(&self, header: Header, kind: Kind) -> Header {
        self.0.endpoints.read().reverse(header, kind)
    }

    fn endpoint_for(&self, id: EpId) -> Option<Arc<EndpointState>> {
        self.0.endpoints.read().by_id.get(&id).cloned()
    }

    fn destination_snapshot(&self, header: Header) -> Result<Arc<EndpointState>, ErrorCode> {
        self.destination(&self.0.endpoints.read(), header).cloned()
    }

    fn push(&self, id: EpId, incoming: Incoming) {
        if let Some(ep) = self.endpoint_for(id) {
            ep.push(incoming);
        }
    }

    pub(crate) fn send_message(
        &self,
        target: Resolved,
        mut header: Header,
        body: &mut Prepared,
        flush: Flush,
        notify: Option<&Arc<EndpointState>>,
    ) -> Result<(), Error> {
        header.send_ts = self.now();
        if let Some(session) = target.session {
            self.check_open()?;
            if let Err(err) = self.queue_value(&session.output, header, body, &[], flush) {
                if matches!(err, Error::Full)
                    && let Some(endpoint) = notify
                {
                    let Prepared::Wire(bytes) = body else {
                        unreachable!("remote destination")
                    };
                    // Admission failed before ownership transfer. Recheck the
                    // queue under its lock after arming, covering any flush or
                    // disconnect racing the failed enqueue.
                    let mut writer = session.output.write.lock();
                    writer.wait_for_room(
                        endpoint,
                        target.addr.peer,
                        header.prio,
                        crate::frame::HEADER_LEN + bytes.bytes().len(),
                        self.0.config.limits,
                    )?;
                    writer.notify_senders();
                }
                return Err(err);
            }
        } else {
            let endpoints = self.0.endpoints.read();
            self.check_open()?;
            match self.destination(&endpoints, header) {
                Ok(ep) => {
                    let envelope = self.envelope(ep, Peer::LOCAL, None, header, body.take_local());
                    ep.push(Incoming::Message(envelope));
                    self.record_receive(header, Some(0), header.send_ts);
                }
                Err(ErrorCode::Fenced) => {}
                Err(err) => return Err(err.into()),
            }
        }
        self.record_send(header);
        Ok(())
    }

    pub(crate) fn start_call(
        &self,
        endpoint: &Arc<EndpointState>,
        target: Resolved,
        mut header: Header,
        body: &mut Prepared,
        opts: CallOpts,
    ) -> Result<CallId, Error> {
        header.corr = self.fresh_id();
        let id = CallId(header.corr);
        let deadline = opts.deadline.map(|at| self.deadline_ns(at));
        let endpoints = target.session.is_none().then(|| self.0.endpoints.read());
        let mut calls = self.0.calls.lock();
        self.check_resolved(&target)?;
        header.send_ts = self.now();
        let call = Call {
            endpoint: endpoint.clone(),
            local_handler: Weak::new(),
            route: target.route(),
            header,
            deadline,
        };
        let call = calls.register_call(id, call, self.0.config.limits.max_calls)?;

        let immediate = if deadline.is_some_and(|at| at <= header.send_ts) {
            Some(Error::Timeout)
        } else if let Some(endpoints) = endpoints.as_ref() {
            match self.destination(endpoints, header) {
                Ok(ep) => {
                    let Prepared::Local(Some(value)) = body else {
                        unreachable!("local destination")
                    };
                    // Build the responder only after admission. Dropping one
                    // during rollback would reenter the call table.
                    if !ep.mail.try_local_request(
                        header.prio,
                        value.encoded_charge(),
                        self.0.config.limits,
                        ep.should_notify(),
                        || {
                            self.request(
                                ep,
                                Peer::LOCAL,
                                ReplyPeer::Name(self.0.name.clone()),
                                self.incarnation(),
                                header,
                                body.take_local(),
                            )
                        },
                    ) {
                        calls.remove_call(id);
                        return Err(Error::Full);
                    }
                    call.local_handler = Arc::downgrade(ep);
                    self.record_receive(header, Some(0), header.send_ts);
                    None
                }
                Err(err) => {
                    self.record_send(header);
                    Some(err.into())
                }
            }
        } else {
            None
        };
        if let Some(error) = immediate {
            let call = calls.remove_call(id).unwrap();
            drop(calls);
            drop(endpoints);
            if let Some(session) = target.session {
                let writer = session.output.write.lock();
                if writer.closed || writer.failure.is_some() {
                    return Err(Error::PeerLost);
                }
            }
            self.complete(call, Err(error), header.send_ts);
            return Ok(id);
        }
        if let Some(at) = deadline {
            self.set_call_deadline(&mut calls, id, at);
        }
        drop(calls);
        drop(endpoints);

        // Only the thread that removes a call can publish its result. A
        // failed write reports synchronously if the record is still live.
        if let Some(session) = target.session
            && let Err(err) = self.queue_value(&session.output, header, body, &[], opts.flush)
            && self.0.calls.lock().remove_call(id).is_some()
        {
            return Err(err);
        }
        self.record_send(header);
        Ok(id)
    }

    pub(crate) fn local_call_pending(&self, id: CallId) -> bool {
        let calls = self.0.calls.lock();
        // The receiver can drain its mailbox before the timer driver runs.
        !self.is_closed()
            && calls
                .entries
                .get(&id)
                .is_some_and(|call| call.deadline.is_none_or(|at| self.now() < at))
    }

    fn request(
        &self,
        ep: &EndpointState,
        from: Peer,
        source: ReplyPeer,
        incarnation: Incarnation,
        header: Header,
        body: Body,
    ) -> Request {
        let token = ReplyToken {
            source,
            incarnation,
            ep: header.src,
            call: CallId(header.corr),
            method: header.method,
            prio: header.prio,
        };
        let reply = ReplyHandle::new(self.ctx(ep), token, from);
        Request {
            epoch: header.epoch,
            body,
            reply,
        }
    }

    fn set_timer(&self, update: impl FnOnce(&mut TimerArms)) {
        let mut arms = self.0.timer_arms.lock();
        let first = |arms: &TimerArms| arms.net.into_iter().chain(arms.calls).min();
        let old = first(&arms);
        update(&mut arms);
        let new = first(&arms);
        if old != new {
            self.0.timer.set_timer(new);
        }
    }

    fn arm(&self, net: &mut Net, at: u64, timer: Timer) {
        let previous = net.timers.peek().map(|entry| entry.0.0);
        net.timers.push(Reverse((at, timer)));
        if previous.is_none_or(|old| at < old) {
            self.set_timer(|arms| arms.net = Some(at));
        }
    }

    fn arm_calls(&self, at: Option<u64>) {
        // Publish the deadline before a newly armed timer can wake the
        // driver and make it decide whether to enter the call table.
        self.0.call_at.store(at.unwrap_or(u64::MAX), Release);
        self.set_timer(|arms| arms.calls = at);
    }

    fn set_call_deadline(&self, calls: &mut Calls, id: CallId, at: u64) {
        let previous = calls.deadlines.peek().map(|entry| entry.0.0);
        calls.deadlines.push(Reverse((at, id)));
        if calls.deadlines.len() > calls.entries.len().saturating_mul(2).saturating_add(64) {
            calls.deadlines.retain(|Reverse((at, id))| {
                calls
                    .entries
                    .get(id)
                    .is_some_and(|call| call.deadline == Some(*at))
            });
        }
        let next = calls.deadlines.peek().map(|entry| entry.0.0);
        if previous != next {
            self.arm_calls(next);
        }
    }

    fn expire_calls(&self, through: u64, now: u64) -> usize {
        if self.0.call_at.load(Acquire) > through {
            return 0;
        }
        let mut expired = 0;
        loop {
            let mut calls = self.0.calls.lock();
            let Some(&Reverse((at, id))) =
                calls.deadlines.peek().filter(|entry| entry.0.0 <= through)
            else {
                let next = calls.deadlines.peek().map(|entry| entry.0.0);
                if next.unwrap_or(u64::MAX) != self.0.call_at.load(Relaxed) {
                    self.arm_calls(next);
                }
                return expired;
            };
            calls.deadlines.pop();
            if let Some(call) = calls.remove_call_matching(id, |call| call.deadline == Some(at)) {
                drop(calls);
                Call::notify_cancel(&call.local_handler, id);
                self.complete(call, Err(Error::Timeout), now);
                expired += 1;
            }
        }
    }

    fn expire(&self, net: &mut Net) -> usize {
        let now = self.now();
        let before = net.timers.peek().map(|entry| entry.0.0);
        let mut expired = 0;
        while let Some(&Reverse((at, timer))) = net.timers.peek() {
            if at > now {
                break;
            }
            expired += self.expire_calls(at, now);
            net.timers.pop();
            match timer {
                Timer::Connection(key) => self.check_connection(net, key, at, now),
                Timer::Dial(peer, generation) => self.start_dial(net, peer, generation, now),
            }
            expired += 1;
        }
        let Net {
            connections,
            dials,
            timers,
            ..
        } = net;
        let live = |Reverse((at, timer)): &Reverse<(u64, Timer)>| match timer {
            Timer::Connection(key) => connections
                .get(key)
                .is_some_and(|conn| conn.timer_at == *at),
            Timer::Dial(peer, generation) => dials
                .get(peer)
                .is_some_and(|dial| dial.generation == *generation),
        };
        let populations = connections.len() + dials.len();
        if timers.len() > populations.saturating_mul(2).saturating_add(64) {
            timers.retain(live);
        } else {
            while timers.peek().is_some_and(|timer| !live(timer)) {
                timers.pop();
            }
        }
        let next = timers.peek().map(|entry| entry.0.0);
        if next != before {
            self.set_timer(|arms| arms.net = next);
        }
        expired + self.expire_calls(now, now)
    }

    fn complete(&self, call: Call, result: Result<ReplyBody, Error>, now: u64) {
        call.endpoint.push(Incoming::Reply {
            call: CallId(call.header.corr),
            result,
        });
        self.0
            .stats
            .round_trip(call.header.method, now.saturating_sub(call.header.send_ts));
    }

    pub(crate) fn cancel(&self, endpoint: &Arc<EndpointState>, id: CallId) {
        let call = {
            let mut calls = self.0.calls.lock();
            if self.is_closed() {
                return;
            }
            calls.remove_call_matching(id, |call| Arc::ptr_eq(&call.endpoint, endpoint))
        };
        let Some(call) = call else { return };
        let now = self.now();
        let header = Header {
            kind: Kind::Cancel,
            send_ts: now,
            ..call.header
        };
        let route = call.route;
        let local_handler = call.local_handler.clone();
        self.complete(call, Err(Error::Cancelled), now);
        if route.session.is_some() {
            if let Ok(output) = self.output(route) {
                let _ = self.queue_output(&output, header, &[], &[], Flush::Now);
            }
        } else {
            Call::notify_cancel(&local_handler, id);
        }
    }

    pub(crate) fn send_reply(
        &self,
        target: Resolved,
        mut header: Header,
        body: &mut Prepared,
    ) -> Result<(), Error> {
        self.check_open()?;
        header.send_ts = self.now();
        if let Some(session) = target.session {
            match self.queue_value(&session.output, header, body, &[], Flush::Now) {
                Err(Error::Full) if header.prio == Prio::Normal => {
                    keel_observability::count("link_bulk_reply_full_total", 1);
                    header.kind = Kind::ReplyErr;
                    header.prio = Prio::Urgent;
                    self.transmit_error(&session.output, header, ErrorCode::Full, Flush::Now)?;
                    self.record_send(header);
                    return Err(Error::Full);
                }
                result => result?,
            }
        } else {
            self.accept_reply(
                header,
                Some(body),
                None,
                header.send_ts,
                Some(&self.0.endpoints.read()),
            )?;
            self.record_receive(header, Some(0), header.send_ts);
        }
        self.record_send(header);
        Ok(())
    }

    pub(crate) fn reject_reply(
        &self,
        target: Resolved,
        mut header: Header,
        error: ErrorCode,
    ) -> Result<(), Error> {
        self.check_open()?;
        header.send_ts = self.now();
        if let Some(session) = target.session {
            self.transmit_error(&session.output, header, error, Flush::Now)?;
        } else {
            self.accept_reply(
                header,
                None,
                Some(error.into()),
                header.send_ts,
                Some(&self.0.endpoints.read()),
            )?;
            self.record_receive(header, Some(0), header.send_ts);
        }
        self.record_send(header);
        Ok(())
    }

    fn accept_reply(
        &self,
        header: Header,
        body: Option<&mut Prepared>,
        error: Option<Error>,
        now: u64,
        local: Option<&Endpoints>,
    ) -> Result<(), Error> {
        let id = CallId(header.corr);
        let call = {
            let mut calls = self.0.calls.lock();
            self.check_open()?;
            calls.remove_call_matching(id, |call| {
                call.header.src == header.dst
                    && local.is_none_or(|endpoints| {
                        endpoints
                            .by_id
                            .get(&header.dst)
                            .is_some_and(|ep| Arc::ptr_eq(ep, &call.endpoint))
                    })
            })
        };
        let Some(call) = call else {
            self.0.stats.late_replies.fetch_add(1, Relaxed);
            return Ok(());
        };
        let result = if call.deadline.is_some_and(|at| at <= now) {
            self.0.stats.late_replies.fetch_add(1, Relaxed);
            Err(Error::Timeout)
        } else if call.header.method != header.method {
            Err(Error::Codec)
        } else if let Some(error) = error {
            Err(error)
        } else {
            Ok(ReplyBody {
                method: header.method,
                body: body.unwrap().take_local(),
                ctx: self.ctx(&call.endpoint),
            })
        };
        self.complete(call, result, now);
        Ok(())
    }

    fn transmit_error(
        &self,
        output: &Output,
        header: Header,
        error: ErrorCode,
        flush: Flush,
    ) -> Result<(), Error> {
        let mut buf = [0u8; 16];
        let encoded = postcard::to_slice(&error, &mut buf).map_err(|_| Error::Codec)?;
        self.queue_output(output, header, &[], encoded, flush)
    }

    pub(crate) fn start_stream(
        &self,
        endpoint: &Arc<EndpointState>,
        target: Resolved,
        mut header: Header,
        body: &mut Prepared,
        opts: StreamOpts,
    ) -> Result<Arc<TxFlow>, Error> {
        if opts.credit == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "stream credit must be greater than zero",
            )
            .into());
        }
        header.corr = self.fresh_id();
        header.send_ts = self.now();
        let id = StreamId {
            peer: target.addr.peer,
            id: header.corr,
        };
        let flow = Arc::new(TxFlow {
            route: target.route(),
            header,
            id,
            flush: opts.flush,
            terminal: AtomicU8::new(0),
            output: target.session.as_ref().map(|s| Arc::downgrade(&s.output)),
            credit: AtomicU32::new(opts.credit),
            send: Mutex::new(()),
        });
        let tx = Tx {
            endpoint: endpoint.clone(),
            flow: flow.clone(),
            initial: opts.credit,
            blocked: false,
        };

        if let Some(session) = target.session.as_ref() {
            {
                let mut streams = self.0.streams.lock();
                self.check_resolved(&target)?;
                streams.insert_tx(id, tx);
            }
            if let Err(err) = self.queue_value(
                &session.output,
                header,
                body,
                &opts.credit.to_le_bytes(),
                opts.flush,
            ) && self.0.streams.lock().remove_tx(id).is_some()
            {
                return Err(err);
            }
        } else {
            let endpoints = self.0.endpoints.read();
            self.check_open()?;
            let ep = match self.destination(&endpoints, header) {
                Ok(ep) => ep,
                Err(ErrorCode::Fenced) => {
                    flow.close(&Error::Fenced);
                    endpoint.push(Incoming::StreamEnd {
                        stream: id,
                        result: Err(Error::Fenced),
                    });
                    return Ok(flow);
                }
                Err(error) => return Err(error.into()),
            };
            let from = Route {
                addr: Addr {
                    peer: Peer::LOCAL,
                    ep: header.src,
                },
                session: None,
            };
            let open = {
                let mut streams = self.0.streams.lock();
                let open = self.register_rx(&mut streams, ep, from, header, body, opts.credit)?;
                streams.insert_tx(id, tx);
                open
            };
            ep.push(Incoming::StreamOpen(open));
            self.record_receive(header, Some(0), header.send_ts);
        }
        self.record_send(header);
        Ok(flow)
    }

    fn register_rx(
        &self,
        streams: &mut Streams,
        endpoint: &Arc<EndpointState>,
        from: Route,
        header: Header,
        body: &mut Prepared,
        credit: u32,
    ) -> Result<StreamRx, ErrorCode> {
        if credit == 0 {
            return Err(ErrorCode::Codec);
        }
        let id = StreamId {
            peer: from.addr.peer,
            id: header.corr,
        };
        streams.rx_owners.prepare(&streams.rx);
        let Entry::Vacant(entry) = streams.rx.entry(id) else {
            return Err(ErrorCode::Codec);
        };
        let flow = Arc::new(RxFlow {
            route: from,
            header,
            id,
            discard: AtomicBool::new(false),
        });
        let rx = entry.insert(Rx {
            endpoint: endpoint.clone(),
            flow: flow.clone(),
            threshold: (credit / 2).max(1),
            consumed: 0,
        });
        streams.rx_owners.insert(id, rx);
        Ok(StreamRx {
            flow,
            link: Arc::downgrade(&self.0),
            ctx: self.ctx(endpoint),
            head: Some(body.take_local()),
        })
    }

    fn deliver_open(
        &self,
        from: Route,
        header: Header,
        body: &mut Prepared,
        credit: u32,
    ) -> Result<(), ErrorCode> {
        let (endpoint, open) = {
            let endpoints = self.0.endpoints.read();
            let mut streams = self.0.streams.lock();
            if streams.rx.contains_key(&StreamId {
                peer: from.addr.peer,
                id: header.corr,
            }) {
                return Err(ErrorCode::Codec);
            }
            let endpoint = self.destination(&endpoints, header)?;
            let open = self.register_rx(&mut streams, endpoint, from, header, body, credit)?;
            (endpoint.clone(), open)
        };
        endpoint.push(Incoming::StreamOpen(open));
        Ok(())
    }

    pub(crate) fn check_credit(&self, flow: &TxFlow) -> Result<(), Error> {
        self.check_open()?;
        if flow.credit.load(Acquire) > 0 {
            return Ok(());
        }
        let mut streams = self.0.streams.lock();
        self.check_open()?;
        let tx = streams.tx.get_mut(&flow.id).ok_or_else(|| flow.error())?;
        if flow.credit.load(Relaxed) == 0 {
            tx.blocked = true;
            return Err(Error::Full);
        }
        Ok(())
    }

    pub(crate) fn send_item(&self, flow: &TxFlow, body: &mut Prepared) -> Result<(), Error> {
        // Endpoint teardown can send End while the owning thread sends an
        // item. Serialize those writes for this flow without blocking others.
        let _send = flow.send.lock();
        // Closing takes the endpoint write lock before publishing stream
        // ends, so a local item that has reserved credit can enqueue first.
        let endpoints = flow
            .route
            .session
            .is_none()
            .then(|| self.0.endpoints.read());
        {
            let streams = self.0.streams.lock();
            self.check_open()?;
            if !streams.tx.contains_key(&flow.id) {
                return Err(flow.error());
            }
            let credit = flow.credit.load(Relaxed);
            debug_assert!(credit > 0);
            flow.credit.store(credit - 1, Release);
        }
        let header = Header {
            kind: Kind::StreamItem,
            send_ts: self.now(),
            ..flow.header
        };
        if let Some(endpoints) = endpoints {
            if let Some((endpoint, rx)) = self.item_flow(flow.id, None, header) {
                if self
                    .destination(&endpoints, header)
                    .is_ok_and(|ep| Arc::ptr_eq(ep, &endpoint))
                {
                    self.deliver_item(&endpoint, rx, body);
                }
                drop(endpoints);
            }
            self.record_receive(header, Some(0), header.send_ts);
        } else {
            let sent = self
                .stream_output(flow)
                .and_then(|output| self.queue_value(&output, header, body, &[], flow.flush));
            if let Err(error) = sent {
                if let Some(tx) = self.0.streams.lock().tx.get(&flow.id) {
                    tx.add_credit(1);
                }
                return Err(error);
            }
        }
        self.record_send(header);
        Ok(())
    }

    fn item_flow(
        &self,
        id: StreamId,
        session: Option<SessionId>,
        header: Header,
    ) -> Option<(Arc<EndpointState>, Arc<RxFlow>)> {
        let streams = self.0.streams.lock();
        let rx = streams.rx.get(&id)?;
        if rx.flow.route.session != session
            || rx.flow.header.src != header.src
            || rx.flow.header.dst != header.dst
            || rx.flow.header.method != header.method
            || rx.flow.discard.load(Relaxed)
        {
            return None;
        }
        Some((rx.endpoint.clone(), rx.flow.clone()))
    }

    fn deliver_item(&self, endpoint: &EndpointState, flow: Arc<RxFlow>, body: &mut Prepared) {
        let id = flow.id;
        let item = Item {
            flow,
            body: body.take_local(),
            ctx: self.ctx(endpoint),
        };
        endpoint.push(Incoming::StreamItem { stream: id, item });
    }

    fn stream_output(&self, flow: &TxFlow) -> Result<Arc<Output>, Error> {
        self.check_open()?;
        flow.output
            .as_ref()
            .and_then(std::sync::Weak::upgrade)
            .ok_or(Error::PeerLost)
    }

    pub(crate) fn consume_item(&self, flow: &Arc<RxFlow>) -> bool {
        let credit = {
            let mut streams = self.0.streams.lock();
            if flow.discard.load(Relaxed) {
                return false;
            }
            let Some(rx) = streams
                .rx
                .get_mut(&flow.id)
                .filter(|rx| Arc::ptr_eq(&rx.flow, flow))
            else {
                return true;
            };
            rx.consumed += 1;
            (rx.consumed >= rx.threshold)
                .then(|| (std::mem::take(&mut rx.consumed), rx.endpoint.opts.epoch))
        };
        if let Some((n, epoch)) = credit {
            if flow.route.session.is_some() {
                if let Ok(output) = self.output(flow.route) {
                    let header = Header {
                        epoch,
                        send_ts: 0,
                        ..flow.header.reversed(Kind::Credit)
                    };
                    let _ = self.queue_output(&output, header, &[], &n.to_le_bytes(), Flush::Now);
                }
            } else {
                self.credit_tx(flow.id, n, |_| true);
            }
        }
        true
    }

    fn credit_tx(&self, id: StreamId, n: u32, matches: impl FnOnce(&TxFlow) -> bool) {
        let endpoint = {
            let mut streams = self.0.streams.lock();
            if self.is_closed() {
                return;
            }
            let Some(tx) = streams.tx.get_mut(&id).filter(|tx| matches(&tx.flow)) else {
                return;
            };
            if tx.add_credit(n) == 0 || !std::mem::take(&mut tx.blocked) {
                return;
            }
            if id.peer == Peer::LOCAL {
                // Local Close can race credit returned by another thread.
                tx.endpoint.push(Incoming::Writable(id));
                return;
            }
            tx.endpoint.clone()
        };
        endpoint.push(Incoming::Writable(id));
    }

    pub(crate) fn end_stream(&self, flow: &TxFlow, error: Option<ErrorCode>) -> Result<(), Error> {
        let _send = flow.send.lock();
        let _tx = {
            let mut streams = self.0.streams.lock();
            self.check_open()?;
            let tx = streams.remove_tx(flow.id).ok_or_else(|| flow.error())?;
            flow.credit.store(0, Release);
            tx
        };
        let header = Header {
            kind: Kind::StreamEnd,
            send_ts: self.now(),
            ..flow.header
        };
        if flow.route.session.is_some() {
            let output = self.stream_output(flow)?;
            if let Some(err) = error {
                self.transmit_error(&output, header, err, flow.flush)
            } else {
                self.queue_output(&output, header, &[], &[], flow.flush)
            }
        } else {
            self.finish_rx(flow.id, error.map_or(Ok(()), |err| Err(err.into())), |_| {
                true
            });
            Ok(())
        }
    }

    pub(crate) fn close_rx(&self, flow: &Arc<RxFlow>) {
        let rx = {
            let mut streams = self.0.streams.lock();
            let Entry::Occupied(entry) = streams.rx.entry(flow.id) else {
                return;
            };
            if !Arc::ptr_eq(&entry.get().flow, flow) {
                return;
            }
            flow.discard.store(true, Relaxed);
            streams.remove_rx(flow.id).unwrap()
        };
        if flow.route.session.is_some() {
            if let Ok(output) = self.output(flow.route) {
                let header = Header {
                    epoch: rx.endpoint.opts.epoch,
                    send_ts: 0,
                    ..flow.header.reversed(Kind::StreamClose)
                };
                let _ = self.transmit_error(&output, header, ErrorCode::Closed, Flush::Now);
            }
        } else {
            self.finish_tx(flow.id, Error::Closed, |_| true);
        }
    }

    fn finish_tx(&self, id: StreamId, err: Error, matches: impl FnOnce(&TxFlow) -> bool) {
        let tx = {
            let mut streams = self.0.streams.lock();
            match streams.tx.entry(id) {
                Entry::Occupied(entry) if matches(&entry.get().flow) => {
                    entry.get().flow.close(&err);
                    streams.remove_tx(id).unwrap()
                }
                _ => return,
            }
        };
        tx.endpoint.push(Incoming::StreamEnd {
            stream: id,
            result: Err(err),
        });
    }

    fn finish_rx(
        &self,
        id: StreamId,
        result: Result<(), Error>,
        matches: impl FnOnce(&RxFlow) -> bool,
    ) {
        let rx = {
            let mut streams = self.0.streams.lock();
            match streams.rx.entry(id) {
                Entry::Occupied(entry) if matches(&entry.get().flow) => {
                    streams.remove_rx(id).unwrap()
                }
                _ => return,
            }
        };
        rx.endpoint.push(Incoming::StreamEnd { stream: id, result });
    }

    fn finish_streams(&self, session: Option<SessionId>) {
        let (tx, rx) = {
            let streams = self.0.streams.lock();
            match session {
                Some(session) => streams.matching(Owner::Session(session)),
                None => (
                    streams.tx.keys().copied().collect(),
                    streams.rx.keys().copied().collect(),
                ),
            }
        };
        let matches = |route: Route| session.is_none() || route.session == session;
        for id in tx {
            self.finish_tx(id, Error::PeerLost, |flow| matches(flow.route));
        }
        for id in rx {
            self.finish_rx(id, Err(Error::PeerLost), |flow| matches(flow.route));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RPC: Method<u32, u32> = Method::new("double", 1);

    #[test]
    fn local_round_trip() {
        for force_encode in [false, true] {
            let link = Link::new(LinkConfig {
                name: "local".into(),
                force_encode,
                ..LinkConfig::default()
            })
            .unwrap();
            let mut caller = link.endpoint("caller", EndpointOpts::default()).unwrap();
            let mut callee = link.endpoint("callee", EndpointOpts::default()).unwrap();
            let id = caller
                .call(callee.addr(), &RPC, 21, CallOpts::default())
                .unwrap();
            let Some(Incoming::Request(req)) = callee.poll() else {
                panic!("request missing")
            };
            assert!(!req.is_expired());
            let (v, responder) = req.take(&RPC).unwrap();
            responder.reply(2 * v).unwrap();
            let Some(Incoming::Reply { call, result }) = caller.poll() else {
                panic!("reply missing")
            };
            assert_eq!(call, id);
            assert_eq!(result.unwrap().take(&RPC).unwrap(), 42);
            assert!(caller.poll().is_none());
        }
    }

    #[test]
    fn local_request_expires_at_deadline_before_timer_progress() {
        let link = Link::new(LinkConfig::default()).unwrap();
        let mut caller = link.endpoint("caller", EndpointOpts::default()).unwrap();
        let mut callee = link.endpoint("callee", EndpointOpts::default()).unwrap();
        let deadline = Instant::now() + Duration::from_millis(5);
        let at = link.deadline_ns(deadline);
        let _before = link.poll_batch(at - 1);
        let id = caller
            .call(
                callee.addr(),
                &RPC,
                1,
                CallOpts {
                    deadline: Some(deadline),
                    ..CallOpts::default()
                },
            )
            .unwrap();
        let Some(Incoming::Request(req)) = callee.poll() else {
            panic!("request missing")
        };
        assert!(!req.is_expired());
        let _due = link.poll_batch(at);
        assert!(req.is_expired());
        assert!(caller.poll().is_none());
        drop(req);
        assert!(matches!(
            caller.poll(),
            Some(Incoming::Reply { call, result: Err(Error::Timeout) }) if call == id
        ));
    }

    #[test]
    fn local_backlog_only_admits_live_work_after_cancel_and_timeout_churn() {
        for force_encode in [false, true] {
            let mut config = LinkConfig {
                force_encode,
                ..LinkConfig::default()
            };
            config.limits.max_calls = 2;
            let link = Link::new(config).unwrap();
            let mut caller = link.endpoint("caller", EndpointOpts::default()).unwrap();
            let mut callee = link.endpoint("callee", EndpointOpts::default()).unwrap();
            let deadline = Instant::now() + Duration::from_secs(1);
            let at = link.deadline_ns(deadline);
            let _before = link.poll_batch(at - 1);
            let opts = CallOpts {
                deadline: Some(deadline),
                ..CallOpts::default()
            };
            let timed = caller.call(callee.addr(), &RPC, 0, opts).unwrap();
            // Keep the receiver stalled while one slot turns over. Stale timers
            // must neither hide the live deadline nor consume a reused slot.
            for value in 1..=128 {
                let id = caller.call(callee.addr(), &RPC, value, opts).unwrap();
                caller.cancel(id);
                assert!(matches!(caller.poll(), Some(Incoming::Reply {
                    call, result: Err(Error::Cancelled)
                }) if call == id));
            }
            let submit = |v| caller.call(callee.addr(), &RPC, v, CallOpts::default());
            let first = submit(129).unwrap();
            assert!(matches!(submit(130), Err(Error::Full)));
            let _due = link.poll_batch(at);
            assert_eq!(link.expire_calls(at, at), 1);
            let second = submit(130).unwrap();
            assert!(matches!(caller.poll(), Some(Incoming::Reply {
                call, result: Err(Error::Timeout)
            }) if call == timed));

            let mut admitted = Vec::new();
            while let Some(event) = callee.poll() {
                if let Incoming::Request(req) = event {
                    if req.is_expired() {
                        continue;
                    }
                    let (value, responder) = req.take(&RPC).unwrap();
                    admitted.push(value);
                    responder.reply(value).unwrap();
                }
            }
            assert_eq!(admitted, [129, 130]);
            for (expected, value) in [(first, 129), (second, 130)] {
                let Some(Incoming::Reply { call, result }) = caller.poll() else {
                    panic!("missing reply")
                };
                assert_eq!(call, expected);
                assert_eq!(result.unwrap().take(&RPC).unwrap(), value);
            }
            assert!(caller.poll().is_none());
        }
    }

    #[test]
    fn caller_teardown_racing_timer_posts_one_cancel_to_the_original_handler() {
        let link = Link::new(LinkConfig::default()).unwrap();
        let mut callee = link.endpoint("callee", EndpointOpts::default()).unwrap();
        for _ in 0..32 {
            let caller = link.endpoint("caller", EndpointOpts::default()).unwrap();
            let deadline = Instant::now() + Duration::from_secs(5);
            let at = link.deadline_ns(deadline);
            caller
                .call(
                    callee.addr(),
                    &RPC,
                    1,
                    CallOpts {
                        deadline: Some(deadline),
                        ..CallOpts::default()
                    },
                )
                .unwrap();
            let Some(Incoming::Request(req)) = callee.poll() else {
                panic!("request missing")
            };
            let (_, responder) = req.take(&RPC).unwrap();
            let start = std::sync::Barrier::new(2);
            std::thread::scope(|scope| {
                let timer = scope.spawn(|| {
                    start.wait();
                    link.expire_calls(at, at);
                });
                start.wait();
                drop(caller);
                let Some(Incoming::Cancel(id)) = callee.poll_timeout(Some(Duration::from_secs(2)))
                else {
                    panic!("handler was not notified")
                };
                assert_eq!(id, responder.request());
                drop(responder);
                timer.join().unwrap();
            });
            assert!(callee.poll().is_none());
        }
    }

    #[test]
    fn an_abandoned_call_does_not_cancel_work_on_a_replacement_handler() {
        let link = Link::new(LinkConfig::default()).unwrap();
        let caller = link.endpoint("caller", EndpointOpts::default()).unwrap();
        let mut callee = link.endpoint("callee", EndpointOpts::default()).unwrap();
        caller
            .call(callee.addr(), &RPC, 1, CallOpts::default())
            .unwrap();
        let Some(Incoming::Request(req)) = callee.poll() else {
            panic!("request missing")
        };
        drop(callee);
        let mut replacement = link.endpoint("callee", EndpointOpts::default()).unwrap();
        drop(caller);
        assert!(req.is_expired());
        drop(req);
        assert!(replacement.poll().is_none());
    }

    #[test]
    fn local_request_observes_cancellation_and_caller_drop() {
        let link = Link::new(LinkConfig::default()).unwrap();
        let caller = link.endpoint("caller", EndpointOpts::default()).unwrap();
        let mut callee = link.endpoint("callee", EndpointOpts::default()).unwrap();
        let first = caller
            .call(callee.addr(), &RPC, 1, CallOpts::default())
            .unwrap();
        caller
            .call(callee.addr(), &RPC, 2, CallOpts::default())
            .unwrap();
        let Some(Incoming::Request(cancelled)) = callee.poll() else {
            panic!("first request missing")
        };
        let Some(Incoming::Request(pending)) = callee.poll() else {
            panic!("second request missing")
        };
        caller.cancel(first);
        assert!(cancelled.is_expired());
        assert!(!pending.is_expired());
        drop(caller);
        assert!(pending.is_expired());
    }

    #[test]
    fn socket_round_trip() {
        run_socket_round_trip("tcp:127.0.0.1:0".parse().unwrap());
        let dir = std::env::temp_dir().join(format!("keel-link-{:016x}", random_u64().unwrap()));
        std::fs::create_dir(&dir).unwrap();
        run_socket_round_trip(LinkAddr::Unix(dir.join("link.sock")));
        std::fs::remove_dir(&dir).unwrap();
    }

    fn connected(listen: LinkAddr) -> (Link, Link, Peer) {
        connected_with_spin(listen, Spin::Off)
    }

    fn connected_with_spin(listen: LinkAddr, spin: Spin) -> (Link, Link, Peer) {
        let mut wait = WaitSet::new().unwrap();
        let a = Link::new(LinkConfig {
            name: "a".into(),
            ..LinkConfig::default()
        })
        .unwrap();
        let b = Link::new(LinkConfig {
            name: "b".into(),
            listen: Some(listen),
            spin,
            ..LinkConfig::default()
        })
        .unwrap();
        let peer = a
            .dial(DialSpec {
                name: "b".into(),
                addr: b.local_addr().unwrap(),
                retry: Retry::Never,
            })
            .unwrap();
        wait.add(a.0.epoll.fd()).unwrap();
        wait.add(b.0.epoll.fd()).unwrap();
        let end = Instant::now() + Duration::from_secs(3);
        while a.session(peer).is_none() {
            assert!(Instant::now() < end);
            a.poll();
            b.poll();
            wait.wait(Some(Duration::from_millis(5))).unwrap();
        }
        (a, b, peer)
    }

    #[test]
    fn direct_read_clock_sampling_bounds_consecutive_unchecked_reads() {
        let mut drive = PollDrive::default();
        assert!(!drive.reserve_direct_read());
        let deadline = drive.scan_by;
        for _ in 1..DIRECT_CLOCK_INTERVAL {
            assert!(drive.reserve_direct_read());
            assert!(!drive.empty_read_needs_scan(|| panic!("redundant clock sample")));
        }
        assert!(drive.reserve_direct_read());
        assert!(drive.empty_read_needs_scan(|| deadline));
        assert_eq!(drive.direct_reads, 0);

        let deadline = drive.scan_by;
        assert!(drive.reserve_direct_read());
        drive.received_at(deadline);
        assert!(!drive.reserve_direct_read());
    }

    #[test]
    fn direct_reads_yield_to_inline_wake_and_timer() {
        use crate::sys::wait_readable;

        const NOTICE: Message<u32> = Message::new("direct-read-wake", 1);
        let (a, b, peer) = connected("tcp:127.0.0.1:0".parse().unwrap());
        let sender = a.endpoint("wire-sender", EndpointOpts::default()).unwrap();
        let mut wire = b.endpoint("wire", EndpointOpts::default()).unwrap();
        let local = b.endpoint("local-sender", EndpointOpts::default()).unwrap();
        let mut inline = b
            .endpoint(
                "inline",
                EndpointOpts {
                    inline: true,
                    ..EndpointOpts::default()
                },
            )
            .unwrap();
        let mut caller = b.endpoint("caller", EndpointOpts::default()).unwrap();
        let callee = b.endpoint("callee", EndpointOpts::default()).unwrap();
        let remote = Addr {
            peer,
            ep: wire.id(),
        };

        for (direct_reads, expired) in [(DIRECT_READS_PER_SCAN - 1, false), (0, true)] {
            let deadline = Instant::now() + Duration::from_millis(5);
            let call = caller
                .call(
                    callee.addr(),
                    &RPC,
                    42,
                    CallOpts {
                        deadline: Some(deadline),
                        ..CallOpts::default()
                    },
                )
                .unwrap();
            let limit = Instant::now() + Duration::from_secs(1);
            assert!(wait_readable(b.0.timer.fd(), Some(limit)).unwrap());
            // Peer heartbeats and RPCs share the same timerfd. An earlier
            // network wake alone does not make this call eligible to expire.
            let remaining = b.deadline_ns(deadline).saturating_sub(monotonic_ns());
            if remaining != 0 {
                std::thread::sleep(Duration::from_nanos(remaining));
            }

            std::thread::scope(|scope| {
                scope.spawn(|| {
                    local
                        .send(inline.addr(), &NOTICE, 1, SendOpts::default())
                        .unwrap();
                });
            });
            sender
                .send(remote, &NOTICE, 2, SendOpts::default())
                .unwrap();
            assert!(wait_readable(inline.wait_fd(), Some(limit)).unwrap());
            {
                let mut drive = b.0.poll_lock.lock();
                drive.scan_by = if expired { monotonic_ns() } else { u64::MAX };
                drive.direct_reads = direct_reads;
                drive.unchecked_reads = 0;
            }
            b.poll();
            assert_eq!(b.0.poll_lock.lock().direct_reads, direct_reads + 1);
            assert!(wait_readable(inline.wait_fd(), Some(Instant::now())).unwrap());
            assert!(wait_readable(b.0.timer.fd(), Some(Instant::now())).unwrap());
            b.poll();
            assert_eq!(b.0.poll_lock.lock().direct_reads, 0);
            assert!(!wait_readable(inline.wait_fd(), Some(Instant::now())).unwrap());
            assert!(!wait_readable(b.0.timer.fd(), Some(Instant::now())).unwrap());
            assert!(matches!(
                caller.poll(), Some(Incoming::Reply { call: id, result: Err(Error::Timeout) }) if id == call
            ));
            let Some(Incoming::Message(event)) = inline.poll() else {
                panic!("inline notice missing")
            };
            assert_eq!(event.take(&NOTICE).unwrap(), 1);
            let Some(Incoming::Message(event)) = wire.poll() else {
                panic!("wire notice missing")
            };
            assert_eq!(event.take(&NOTICE).unwrap(), 2);
            assert!(inline.poll().is_none());
            assert!(wire.poll().is_none());
        }
    }

    #[test]
    fn polling_advances_both_ready_connections() {
        const NOTICE: Message<u32> = Message::new("two-connections", 1);
        let (a, b, first_peer) = connected("tcp:127.0.0.1:0".parse().unwrap());
        let c = Link::new(LinkConfig {
            name: "c".into(),
            ..LinkConfig::default()
        })
        .unwrap();
        let second_peer = c
            .dial(DialSpec {
                name: "b".into(),
                addr: b.local_addr().unwrap(),
                retry: Retry::Never,
            })
            .unwrap();
        let limit = Instant::now() + Duration::from_secs(1);
        while c.session(second_peer).is_none() {
            assert!(Instant::now() < limit);
            b.poll();
            c.poll();
        }
        assert_eq!(b.0.net.lock().active.len(), 2);
        let first = a.endpoint("first", EndpointOpts::default()).unwrap();
        let second = c.endpoint("second", EndpointOpts::default()).unwrap();
        let mut inbox = b.endpoint("inbox", EndpointOpts::default()).unwrap();
        for _ in 0..32 {
            first
                .send(
                    Addr {
                        peer: first_peer,
                        ep: inbox.id(),
                    },
                    &NOTICE,
                    0,
                    SendOpts::default(),
                )
                .unwrap();
            second
                .send(
                    Addr {
                        peer: second_peer,
                        ep: inbox.id(),
                    },
                    &NOTICE,
                    1,
                    SendOpts::default(),
                )
                .unwrap();
        }
        let mut counts = [0, 0];
        while counts != [32, 32] {
            assert!(Instant::now() < limit, "{counts:?}");
            b.poll();
            while let Some(Incoming::Message(message)) = inbox.poll() {
                counts[message.take(&NOTICE).unwrap() as usize] += 1;
            }
        }
        assert_eq!(b.0.poll_lock.lock().direct_reads, 0);
    }

    fn run_socket_round_trip(listen: LinkAddr) {
        let (a, b, peer) = connected(listen);
        let mut wait = WaitSet::new().unwrap();
        let mut caller = a.endpoint("caller", EndpointOpts::default()).unwrap();
        let mut callee = b.endpoint("callee", EndpointOpts::default()).unwrap();
        wait.add(a.wait_fd()).unwrap();
        wait.add(b.wait_fd()).unwrap();
        wait.add(caller.wait_fd()).unwrap();
        wait.add(callee.wait_fd()).unwrap();
        let end = Instant::now() + Duration::from_secs(3);
        let mut drive = || {
            assert!(Instant::now() < end);
            a.poll();
            b.poll();
            wait.wait(Some(Duration::from_millis(5))).unwrap();
        };
        let id = caller
            .call(
                Addr {
                    peer,
                    ep: callee.id(),
                },
                &RPC,
                21,
                CallOpts::default(),
            )
            .unwrap();
        let request = loop {
            drive();
            if let Some(Incoming::Request(request)) = callee.poll() {
                break request;
            }
        };
        assert!(!request.is_expired());
        let (v, responder) = request.take(&RPC).unwrap();
        responder.reply(v * 2).unwrap();
        loop {
            drive();
            if let Some(Incoming::Reply { call, result }) = caller.poll() {
                assert_eq!(call, id);
                assert_eq!(result.unwrap().take(&RPC).unwrap(), 42);
                break;
            }
        }
    }

    #[test]
    fn write_failure_respects_a_completion_already_claimed_by_the_poller() {
        const STREAM: StreamKind<u32, u32> = StreamKind::new("numbers", 1);
        let (link, _remote, peer) = connected("tcp:127.0.0.1:0".parse().unwrap());
        let mut caller = link.endpoint("caller", EndpointOpts::default()).unwrap();
        let addr = Addr {
            peer,
            ep: EpId::of("remote"),
        };
        let route = link.resolve(addr.into()).unwrap();
        let output = route.session.unwrap().output.clone();

        let (call, stream) = std::thread::scope(|scope| {
            let mut writer = output.write.lock();
            let endpoint = &caller;
            let call = scope.spawn(move || endpoint.call(addr, &RPC, 1, CallOpts::default()));
            let stream =
                scope.spawn(move || endpoint.open_stream(addr, &STREAM, 1, StreamOpts::default()));
            let end = Instant::now() + Duration::from_secs(3);
            let (call_id, stream_id) = loop {
                let call_id = link.0.calls.lock().entries.keys().next().copied();
                let stream_id = link.0.streams.lock().tx.keys().next().copied();
                if let (Some(call_id), Some(stream_id)) = (call_id, stream_id) {
                    // Both writes are blocked; the poller claims completion.
                    let call = link.0.calls.lock().remove_call(call_id).unwrap();
                    link.complete(call, Err(Error::PeerLost), link.now());
                    link.finish_tx(stream_id, Error::PeerLost, |_| true);
                    break (call_id, stream_id);
                }
                assert!(Instant::now() < end);
                std::thread::yield_now();
            };
            writer.failure = Some(DownReason::Io(libc::EPIPE));
            drop(writer);
            assert_eq!(call.join().unwrap().unwrap(), call_id);
            assert_eq!(stream.join().unwrap().unwrap().id(), stream_id);
            (call_id, stream_id)
        });
        assert!(
            matches!(caller.poll(), Some(Incoming::Reply { call: id, result: Err(Error::PeerLost) }) if id == call)
        );
        assert!(
            matches!(caller.poll(), Some(Incoming::StreamEnd { stream: id, result: Err(Error::PeerLost) }) if id == stream)
        );

        // With no competing completion, each failed write retracts its entry.
        assert!(matches!(
            caller.call(addr, &RPC, 1, CallOpts::default()),
            Err(Error::PeerLost)
        ));
        assert!(matches!(
            caller.call(
                addr,
                &RPC,
                1,
                CallOpts {
                    deadline: Some(Instant::now()),
                    ..CallOpts::default()
                }
            ),
            Err(Error::PeerLost)
        ));
        assert!(matches!(
            caller.open_stream(addr, &STREAM, 1, StreamOpts::default()),
            Err(Error::PeerLost)
        ));
        {
            let calls = link.0.calls.lock();
            assert!(calls.entries.is_empty() && calls.counts.is_empty());
        }
        assert!(link.0.streams.lock().tx.is_empty());
        assert!(caller.poll().is_none());
    }

    #[test]
    fn inline_endpoint_wakes_only_for_delivery_outside_its_poll() {
        const NOTICE: Message<u32> = Message::new("inline-notice", 1);
        let (a, b, peer) = connected_with_spin(
            "tcp:127.0.0.1:0".parse().unwrap(),
            Spin::Fixed(Duration::from_micros(50)),
        );
        let sender = a.endpoint("sender", EndpointOpts::default()).unwrap();
        let mut receiver = b
            .endpoint(
                "receiver",
                EndpointOpts {
                    inline: true,
                    ..EndpointOpts::default()
                },
            )
            .unwrap();

        sender
            .send(
                Addr {
                    peer,
                    ep: receiver.id(),
                },
                &NOTICE,
                3,
                SendOpts::default(),
            )
            .unwrap();
        let end = Instant::now() + Duration::from_secs(3);
        while receiver.pending() == 0 {
            assert!(Instant::now() < end);
            b.poll_wait(Some(Duration::from_millis(20)));
        }
        assert!(!crate::sys::wait_readable(receiver.wait_fd(), Some(Instant::now())).unwrap());
        let Some(Incoming::Message(first)) = receiver.poll() else {
            panic!("wire message missing")
        };
        assert_eq!(first.take(&NOTICE).unwrap(), 3);
        assert!(receiver.poll().is_none());

        let to = receiver.addr();
        let local_sender = b.endpoint("local", EndpointOpts::default()).unwrap();
        std::thread::scope(|scope| {
            scope.spawn(move || {
                local_sender
                    .send(to, &NOTICE, 4, SendOpts::default())
                    .unwrap()
            });
        });
        assert!(crate::sys::wait_readable(b.wait_fd(), Some(Instant::now())).unwrap());
        assert!(b.poll_wait(Some(Duration::from_millis(20))) > 0);
        assert!(!crate::sys::wait_readable(receiver.wait_fd(), Some(Instant::now())).unwrap());
        let Some(Incoming::Message(second)) = receiver.poll() else {
            panic!("local message missing")
        };
        assert_eq!(second.take(&NOTICE).unwrap(), 4);
    }

    #[test]
    fn disconnect_settles_only_the_lost_session_under_mixed_backlog() {
        let (link, remote, peer) = connected("tcp:127.0.0.1:0".parse().unwrap());
        let mut caller = link.endpoint("caller", Default::default()).unwrap();
        let mut local = link.endpoint("local", Default::default()).unwrap();
        let server = remote.endpoint("server", Default::default()).unwrap();
        let to = Addr {
            peer,
            ep: server.id(),
        };
        let kind = StreamKind::<u32, u32>::new("mixed", 1);
        let mut remote_calls = HashSet::new();
        let mut remote_streams = HashSet::new();
        let mut senders = Vec::new();
        let mut receivers = Vec::new();
        let mut live = Vec::new();
        for i in 0..256 {
            remote_calls.insert(caller.call(to, &RPC, i, Default::default()).unwrap());
            let tx = caller
                .open_stream(to, &kind, i, Default::default())
                .unwrap();
            remote_streams.insert(tx.id());
            senders.push(tx);
            let call = caller
                .call(local.addr(), &RPC, i, Default::default())
                .unwrap();
            let Some(Incoming::Request(req)) = local.poll() else {
                panic!()
            };
            let tx = caller
                .open_stream(local.addr(), &kind, i, Default::default())
                .unwrap();
            let Some(Incoming::StreamOpen(rx)) = local.poll() else {
                panic!()
            };
            live.push((call, req, tx, rx));
            link.poll();
            remote.poll();
        }
        let reverse = Addr {
            peer: remote.peer(link.name()),
            ep: caller.id(),
        };
        for i in 0..256 {
            senders.push(
                server
                    .open_stream(reverse, &kind, i, Default::default())
                    .unwrap(),
            );
        }
        let until = Instant::now() + Duration::from_secs(3);
        while receivers.len() != 256 {
            assert!(Instant::now() < until);
            remote.poll();
            link.poll();
            while let Some(ev) = caller.poll() {
                let Incoming::StreamOpen(rx) = ev else {
                    panic!()
                };
                // Both directions have independent stream number spaces.
                receivers.push(rx);
            }
        }
        link.close_session(peer);
        let mut ended_rx: HashSet<_> = receivers.iter().map(StreamRx::id).collect();
        while let Some(ev) = caller.poll() {
            match ev {
                Incoming::Reply {
                    call,
                    result: Err(Error::PeerLost),
                } => assert!(remote_calls.remove(&call)),
                Incoming::StreamEnd {
                    stream,
                    result: Err(Error::PeerLost),
                } => assert!(remote_streams.remove(&stream) || ended_rx.remove(&stream)),
                _ => panic!("unexpected event {ev:?}"),
            }
        }
        assert!(remote_calls.is_empty() && remote_streams.is_empty() && ended_rx.is_empty());
        for (id, req, mut tx, _rx) in live {
            let (i, reply) = req.take(&RPC).unwrap();
            reply.reply(i).unwrap();
            assert!(
                matches!(caller.poll(), Some(Incoming::Reply { call, result: Ok(_) }) if call == id)
            );
            tx.send(i).unwrap();
            tx.end().unwrap();
        }
        assert!(link.0.calls.lock().entries.is_empty());
        let streams = link.0.streams.lock();
        assert!(streams.tx.is_empty() && streams.rx.is_empty());
    }

    #[test]
    fn interleaved_caller_teardown_preserves_surviving_calls_and_streams() {
        let link = Link::new(LinkConfig::default()).unwrap();
        let mut server = link.endpoint("callee", Default::default()).unwrap();
        let kind = StreamKind::<u32, u32>::new("teardown", 1);
        let mut callers = Vec::new();
        let mut pending = Vec::new();
        let n = 256;
        for i in 0..n {
            let ep = link
                .endpoint(&format!("caller-{i}"), Default::default())
                .unwrap();
            ep.call(server.addr(), &RPC, i, Default::default()).unwrap();
            let Some(Incoming::Request(req)) = server.poll() else {
                panic!()
            };
            let tx = ep
                .open_stream(server.addr(), &kind, i, Default::default())
                .unwrap();
            let Some(Incoming::StreamOpen(rx)) = server.poll() else {
                panic!()
            };
            callers.push(ep);
            pending.push((req, tx, rx));
        }
        for (i, ep) in callers.into_iter().enumerate().rev() {
            drop(ep);
            assert!(pending[i].0.is_expired());
            if i > 0 {
                assert!(!pending[i - 1].0.is_expired());
            }
        }
        assert!(link.0.calls.lock().entries.is_empty());
        let streams = link.0.streams.lock();
        assert!(streams.tx.is_empty() && streams.rx.is_empty());
    }
}
