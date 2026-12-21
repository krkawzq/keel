//! In-memory distribution of immutable constraint programs.
//!
//! The trusted control plane carries only a versioned Fabric reference. A
//! local engine may request a digest already registered by its host, but
//! cannot supply a network address or a destination buffer.

use keel_transport::{
    Batch, Fabric, HostOpts, Loc, Op, PeerAddr, Region, RegionDesc, RegionKind, SubmitOpts,
    Transfer,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeSet, HashMap},
    io::{self, Read, Write},
    os::{
        fd::AsRawFd,
        linux::net::SocketAddrExt,
        unix::net::{SocketAddr, UnixListener, UnixStream},
    },
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

const MAGIC: &[u8; 4] = b"KCP1";
const MAX_PROGRAM: u64 = 128 << 20;
const MAX_REFERENCE: usize = 2048;
const MAX_ENTRIES: usize = 16384;
const WORKERS: usize = 4;
const FETCH_TIMEOUT: Duration = Duration::from_secs(5);
const WRITE_TIMEOUT: Duration = Duration::from_secs(3);
const CACHE_BYTES: usize = 256 << 20;
const LOCATOR_LIFETIME: Duration = Duration::from_secs(600);
const TICKET_GRACE: Duration = Duration::from_secs(30);
type Key = [u8; 32];

#[allow(unsafe_code)]
fn nonce() -> io::Result<[u64; 2]> {
    let mut bytes = [0u64; 2];
    let len = size_of_val(&bytes);
    // SAFETY: the writable stack array contains exactly len bytes.
    let n = unsafe { libc::getrandom(bytes.as_mut_ptr().cast(), len, 0) };
    if n != len as isize {
        return Err(io::Error::last_os_error());
    }
    Ok(bytes)
}

/// The descriptor is always a read-only, address-free Host registration.
/// Only these fields are portable. In particular, peers cannot supply an
/// address, a list of segments, or a storage kind.
#[derive(Serialize, Deserialize, PartialEq, Eq)]
struct Reference {
    digest: Key,
    nonce: [u64; 2],
    len: u64,
    id: u64,
    owner: String,
    peer: String,
}

impl Reference {
    fn encode(&self) -> Result<Vec<u8>, String> {
        let mut bytes = MAGIC.to_vec();
        bytes.extend(postcard::to_stdvec(self).map_err(|e| e.to_string())?);
        if bytes.len() > MAX_REFERENCE {
            return Err("constraint reference too large".into());
        }
        Ok(bytes)
    }

    fn decode(bytes: &[u8]) -> Option<Self> {
        if bytes.len() > MAX_REFERENCE {
            return None;
        }
        let (r, tail) = postcard::take_from_bytes::<Self>(bytes.strip_prefix(MAGIC)?).ok()?;
        (tail.is_empty()
            && (1..=MAX_PROGRAM).contains(&r.len)
            && r.id != 0
            && !r.owner.is_empty()
            && !r.peer.is_empty())
        .then_some(r)
    }

    fn descriptor(&self) -> RegionDesc {
        RegionDesc {
            owner: self.owner.clone(),
            id: self.id,
            len: self.len,
            kind: RegionKind::Host,
            gpu: None,
            align: 1,
            addr: 0,
            segment_breaks: vec![],
        }
    }
}

// A transfer may outlive its caller. Capture quota in the registration's
// read guard or the submitted batch so cancellation cannot return it early.
struct Charge {
    used: Arc<AtomicU64>,
    bytes: u64,
}

impl Charge {
    fn reserve(used: &Arc<AtomicU64>, bytes: u64, limit: u64) -> Option<Arc<Self>> {
        used.fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| {
            n.checked_add(bytes).filter(|v| *v <= limit)
        })
        .ok()?;
        Some(Arc::new(Self {
            used: used.clone(),
            bytes,
        }))
    }
}

impl Drop for Charge {
    fn drop(&mut self) {
        self.used.fetch_sub(self.bytes, Ordering::Release);
    }
}

struct Published {
    region: Region,
    reference: Vec<u8>,
    expires: Arc<Mutex<Instant>>,
    users: usize,
}

#[derive(Default)]
struct Inventory {
    items: HashMap<Key, Published>,
    // Zero-user entries are reclaimed in LRU order before expiring any
    // active orphan. Each entry occupies one position regardless of hits.
    order: BTreeSet<(bool, Instant, Key)>,
}

impl Inventory {
    fn retain(&mut self, key: Key, expected: Option<&[u8]>, ttl: Duration) -> Option<&[u8]> {
        let item = self.items.get_mut(&key)?;
        let mut expires = item.expires.lock().unwrap();
        let now = Instant::now();
        if now >= *expires
            || item.region.is_quarantined()
            || expected.is_some_and(|r| r != item.reference)
        {
            return None;
        }
        let users = item.users.checked_add(1)?;
        self.order.remove(&(item.users > 0, *expires, key));
        *expires = now + ttl;
        item.users = users;
        self.order.insert((true, *expires, key));
        Some(&item.reference)
    }

    fn remove(&mut self, key: Key) -> Option<Published> {
        let item = self.items.remove(&key)?;
        let mut expires = item.expires.lock().unwrap();
        self.order.remove(&(item.users > 0, *expires, key));
        *expires = Instant::now();
        drop(expires);
        Some(item)
    }
}

/// One preprocessing worker's bounded collection of immutable registrations.
/// For each successful publish or renewal, release once at request end.
pub struct Publisher {
    fabric: Arc<Fabric>,
    advertised: String,
    capacity: u64,
    used: Arc<AtomicU64>,
    retention: Duration,
    inventory: Mutex<Inventory>,
    // Serialize same-key materialization without making hot renewals wait on registration.
    stripes: [Mutex<()>; 64],
}

impl Publisher {
    pub fn new(
        fabric: Arc<Fabric>,
        advertised: &str,
        capacity: u64,
        retention: Duration,
    ) -> Result<Self, String> {
        if capacity == 0 || retention.is_zero() || Instant::now().checked_add(retention).is_none() {
            return Err("invalid constraint publication limits".into());
        }
        let peer = advertised.parse::<PeerAddr>().map_err(|e| e.to_string())?;
        match &peer {
            PeerAddr::Loopback(name) if name != fabric.name() => {
                return Err("wrong loopback owner".into());
            }
            PeerAddr::Unix(path) if path.as_os_str().is_empty() => {
                return Err("empty local peer".into());
            }
            PeerAddr::Tcp(addr) if addr.ip().is_unspecified() || addr.port() == 0 => {
                return Err("unroutable constraint publisher".into());
            }
            _ => {}
        }
        Ok(Self {
            fabric,
            advertised: peer.to_string(),
            capacity,
            used: Arc::default(),
            retention,
            inventory: Mutex::default(),
            stripes: std::array::from_fn(|_| Mutex::new(())),
        })
    }

    pub fn renew(&self, reference: &[u8]) -> bool {
        let Some(r) = Reference::decode(reference) else {
            return false;
        };
        self.inventory
            .lock()
            .unwrap()
            .retain(r.digest, Some(reference), self.retention)
            .is_some()
    }

    /// A stale release cannot retire a new registration for the same bytes.
    pub fn release(&self, reference: &[u8]) -> bool {
        let Some(r) = Reference::decode(reference) else {
            return false;
        };
        let mut inventory = self.inventory.lock().unwrap();
        let Some(item) = inventory.items.get_mut(&r.digest) else {
            return false;
        };
        if item.reference != reference || item.users == 0 {
            return false;
        }
        item.users -= 1;
        if item.users == 0 {
            let at = *item.expires.lock().unwrap();
            inventory.order.remove(&(true, at, r.digest));
            inventory.order.insert((false, at, r.digest));
        }
        true
    }

    pub fn publish(&self, program: Arc<[u8]>) -> Result<Vec<u8>, String> {
        let len = program.len() as u64;
        if !(1..=self.capacity.min(MAX_PROGRAM)).contains(&len) {
            return Err("invalid constraint program length".into());
        }
        let key: Key = Sha256::digest(&program).into();
        let _stripe = self.stripes[key[0] as usize % self.stripes.len()]
            .lock()
            .unwrap();
        let mut inv = self.inventory.lock().unwrap();
        if let Some(bytes) = inv.retain(key, None, self.retention) {
            return Ok(bytes.to_vec());
        }
        // Avoid deregistration under the inventory lock. An admitted
        // RemoteCopy holds the registration even after it leaves the index.
        let expired = inv.remove(key);
        drop(inv);
        drop(expired);
        let mut reservation = None;
        for _ in 0..=64 {
            let mut inv = self.inventory.lock().unwrap();
            if inv.items.len() < MAX_ENTRIES
                && let Some(claim) = Charge::reserve(&self.used, len, self.capacity)
            {
                reservation = Some(claim);
                break;
            }
            let Some(&(busy, at, victim)) = inv.order.first() else {
                break;
            };
            if busy && at > Instant::now() {
                break;
            }
            let removed = inv.remove(victim);
            drop(inv);
            drop(removed);
        }
        let claim = reservation.ok_or("constraint publication capacity exhausted")?;
        let region = self.initialized_region(&program)?;
        let salt = nonce().map_err(|e| e.to_string())?;
        let expires = Arc::new(Mutex::new(Instant::now() + self.retention));
        let guard = expires.clone();
        let desc = self
            .fabric
            .export_guarded(&region, move |off, n, epoch, generation| {
                if off != 0
                    || n != len
                    || [epoch, generation] != salt
                    || Instant::now() >= *guard.lock().unwrap()
                {
                    return None;
                }
                Some(claim.clone())
            })
            .map_err(|e| e.to_string())?;
        let reference = Reference {
            digest: key,
            nonce: salt,
            len,
            id: desc.id,
            owner: desc.owner,
            peer: self.advertised.clone(),
        }
        .encode()?;
        let mut inv = self.inventory.lock().unwrap();
        if inv.items.len() >= MAX_ENTRIES {
            return Err("constraint publication index full".into());
        }
        inv.order.insert((true, *expires.lock().unwrap(), key));
        inv.items.insert(
            key,
            Published {
                region,
                reference: reference.clone(),
                expires,
                users: 1,
            },
        );
        Ok(reference)
    }

    #[allow(unsafe_code)]
    fn initialized_region(&self, bytes: &[u8]) -> Result<Region, String> {
        let region = self
            .fabric
            .alloc_host(
                bytes.len() as u64,
                HostOpts {
                    lock: false,
                    ..Default::default()
                },
            )
            .map_err(|e| e.to_string())?;
        let dst = region.host_ptr().ok_or("missing host memory")?;
        // SAFETY: fresh private mapping exactly sized to the input.
        // No export or reader exists until initialization returns.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len()) };
        Ok(region)
    }
}

type Program = Arc<[u8]>;
type Pending = Arc<OnceLock<Option<Program>>>;

struct Sources {
    expires: Instant,
    peers: Vec<Arc<Reference>>,
}
#[derive(Default)]
struct Registry {
    entries: HashMap<Key, Sources>,
    order: BTreeSet<(Instant, Key)>,
}
impl Registry {
    fn insert(&mut self, source: Reference) -> Result<(), String> {
        let key = source.digest;
        let now = Instant::now();
        if let Some(group) = self.entries.get(&key) {
            self.order.remove(&(group.expires, key));
        } else if self.entries.len() == MAX_ENTRIES {
            let &(expires, first) = self.order.first().unwrap();
            // Reserve enough time for an issued aux ticket to reach its
            // matcher owner. A later activation refreshes its own locator.
            if expires > now + (LOCATOR_LIFETIME - TICKET_GRACE) {
                return Err("constraint broker registration limit".into());
            }
            self.order.pop_first();
            self.entries.remove(&first);
        }
        let expires = now + LOCATOR_LIFETIME;
        let group = self.entries.entry(key).or_insert_with(|| Sources {
            expires,
            peers: Vec::with_capacity(3),
        });
        group.expires = expires;
        // A recycled publisher can issue a new guard for the same content.
        // A delayed reservation must not replace that guard with a stale one.
        group.peers.retain(|peer| **peer != source);
        group.peers.truncate(2);
        group.peers.insert(0, Arc::new(source));
        self.order.insert((expires, key));
        Ok(())
    }

    fn lookup(&self, key: &Key, tried: &[Arc<Reference>]) -> Option<Arc<Reference>> {
        let group = self.entries.get(key)?;
        if group.expires <= Instant::now() {
            return None;
        }
        group.peers.iter().find(|p| !tried.contains(p)).cloned()
    }
}

#[derive(Default)]
struct Cache {
    current: HashMap<Key, (Instant, Program)>,
    order: BTreeSet<(Instant, Key)>,
    flights: HashMap<Key, Pending>,
    bytes: usize,
}

impl Cache {
    fn hit(&mut self, key: Key) -> Option<Program> {
        let (at, value) = self.current.get_mut(&key)?;
        self.order.remove(&(*at, key));
        *at = Instant::now();
        self.order.insert((*at, key));
        Some(value.clone())
    }

    fn finish(&mut self, key: Key, flight: &Pending, result: Option<&Program>) {
        if !self
            .flights
            .get(&key)
            .is_some_and(|f| Arc::ptr_eq(flight, f))
        {
            return;
        }
        self.flights.remove(&key);
        let Some(data) = result else { return };
        for _ in 0..64 {
            if self.bytes + data.len() <= CACHE_BYTES && self.current.len() < MAX_ENTRIES {
                let now = Instant::now();
                self.current.insert(key, (now, data.clone()));
                self.order.insert((now, key));
                self.bytes += data.len();
                break;
            }
            let (_, old) = self.order.pop_first().unwrap();
            self.bytes -= self.current.remove(&old).unwrap().1.len();
        }
    }
}

struct State {
    fabric: Arc<Fabric>,
    registry: Mutex<Registry>,
    cache: Mutex<Cache>,
    staging: Arc<AtomicU64>,
    stopping: AtomicBool,
    clients: Mutex<[Option<Arc<UnixStream>>; WORKERS]>,
    #[cfg(test)]
    attempts: AtomicU64,
}

impl State {
    fn program(&self, key: Key) -> Option<Program> {
        let source = self.registry.lock().unwrap().lookup(&key, &[])?;
        let flight = {
            let mut cache = self.cache.lock().unwrap();
            if let Some(data) = cache.hit(key) {
                return Some(data);
            }
            cache.flights.entry(key).or_default().clone()
        };
        let data = flight
            .get_or_init(|| {
                let mut tried = Vec::with_capacity(3);
                let mut source = source;
                let deadline = Instant::now() + FETCH_TIMEOUT;
                loop {
                    if let Some(bytes) = self.fetch(&source, deadline) {
                        return Some(bytes);
                    }
                    tried.push(source);
                    if tried.len() == 3 || Instant::now() >= deadline {
                        return None;
                    }
                    // A concurrent registration can replace a stale generation
                    // while the previous connection is still resolving.
                    source = self.registry.lock().unwrap().lookup(&key, &tried)?;
                }
            })
            .clone();
        self.cache
            .lock()
            .unwrap()
            .finish(key, &flight, data.as_ref());
        data
    }

    #[allow(unsafe_code)]
    fn fetch(&self, source: &Reference, deadline: Instant) -> Option<Program> {
        #[cfg(test)]
        self.attempts.fetch_add(1, Ordering::Relaxed);
        let remaining = || {
            if self.stopping.load(Ordering::Acquire) {
                return None;
            }
            deadline.checked_duration_since(Instant::now())
        };
        let mut addr = source.peer.parse().ok()?;
        // A default name may recur in a different PID namespace. Only
        // shortcut a self-dial when the bound endpoint matches as well.
        if source.owner == self.fabric.name()
            && match &addr {
                PeerAddr::Loopback(_) => true,
                PeerAddr::Unix(path) => self.fabric.control_path() == Some(path),
                PeerAddr::Tcp(sock) => self.fabric.capabilities().control.as_ref() == Some(sock),
            }
        {
            addr = PeerAddr::Loopback(source.owner.clone());
        }
        let peer = self
            .fabric
            .connect_timeout(&addr, remaining()?.min(Duration::from_secs(1)))
            .ok()?;
        if !peer.has_data_path() {
            return None;
        }
        let remote = self
            .fabric
            .import_timeout(
                &peer,
                &source.descriptor(),
                remaining()?.min(Duration::from_secs(1)),
            )
            .ok()?;
        let len = source.len;
        let claim = Charge::reserve(&self.staging, len, MAX_PROGRAM * WORKERS as u64)?;
        let region = self
            .fabric
            .alloc_host(
                len,
                HostOpts {
                    lock: false,
                    shareable: matches!(addr, PeerAddr::Unix(_)),
                    ..Default::default()
                },
            )
            .ok()?;
        let from = Loc::guarded_span(&remote, 0, len, source.nonce[0], source.nonce[1]);
        let transfer = Transfer::new(from, Loc::span(&region, 0, len));
        let mut batch = Batch::new(vec![Op::remote_copy(peer, vec![transfer])]);
        batch.hold(claim.clone());
        remaining()?;
        let ticket = self
            .fabric
            .try_submit(
                batch,
                SubmitOpts {
                    deadline: Some(deadline),
                    ..Default::default()
                },
            )
            .ok()?;
        let completion = loop {
            let Some(left) = remaining() else {
                ticket.cancel();
                return None;
            };
            if let Some(done) = ticket.wait_timeout(left.min(Duration::from_millis(100))) {
                break done;
            }
        };
        if !completion.is_ok() || ticket.dma_unconfirmed() || region.is_quarantined() {
            return None;
        }
        // SAFETY: this fresh private destination has exactly one writer.
        // Its successful RemoteCopy completion fences that writer. Neither
        // the registration nor a borrowed view escapes into the program cache.
        let bytes = unsafe { std::slice::from_raw_parts(region.host_ptr()?, len as usize) };
        let data = Program::from(bytes);
        let digest: Key = Sha256::digest(&data).into();
        (source.digest == digest).then_some(data)
    }

    fn serve(&self, mut socket: &UnixStream) -> io::Result<()> {
        if !same_user(socket) {
            return Err(io::ErrorKind::PermissionDenied.into());
        }
        let mut key = [0; 32];
        let deadline = Instant::now() + Duration::from_secs(1);
        let mut rest = &mut key[..];
        while !rest.is_empty() {
            socket.set_read_timeout(Some(remaining(deadline)?))?;
            let n = socket.read(rest)?;
            if n == 0 {
                return Err(io::ErrorKind::UnexpectedEof.into());
            }
            rest = &mut rest[n..];
        }
        let value = self.program(key);
        let bytes = value.as_deref().unwrap_or_default();
        let deadline = Instant::now() + WRITE_TIMEOUT;
        for mut rest in [&(bytes.len() as u32).to_le_bytes()[..], bytes] {
            while !rest.is_empty() {
                socket.set_write_timeout(Some(remaining(deadline)?))?;
                let n = socket.write(rest)?;
                if n == 0 {
                    return Err(io::ErrorKind::WriteZero.into());
                }
                rest = &rest[n..];
            }
        }
        Ok(())
    }
}

fn remaining(deadline: Instant) -> io::Result<Duration> {
    deadline
        .checked_duration_since(Instant::now())
        .ok_or(io::ErrorKind::TimedOut.into())
}

#[allow(unsafe_code)]
fn same_user(socket: &UnixStream) -> bool {
    let mut cred = libc::ucred {
        pid: 0,
        uid: 0,
        gid: 0,
    };
    let expected = size_of_val(&cred) as libc::socklen_t;
    let mut len = expected;
    // SAFETY: the kernel writes a ucred into its properly sized buffer,
    // and socket owns the connected fd throughout the call.
    unsafe {
        libc::getsockopt(
            socket.as_raw_fd(),
            libc::SOL_SOCKET,
            libc::SO_PEERCRED,
            (&raw mut cred).cast(),
            &mut len,
        ) == 0
            && len == expected
            && cred.uid == libc::geteuid()
    }
}

/// Share a broker between the ranks of a session. Its bounded workers do
/// all network I/O, program verification, and backpressured local writes.
pub struct Broker {
    name: String,
    listener: Arc<UnixListener>,
    state: Arc<State>,
    workers: Vec<JoinHandle<()>>,
}

impl Broker {
    pub fn new(fabric: Arc<Fabric>) -> Result<Self, String> {
        let [a, b] = nonce().map_err(|e| e.to_string())?;
        let name = format!("keel.program.{a:016x}{b:016x}");
        let addr = SocketAddr::from_abstract_name(&name).map_err(|e| e.to_string())?;
        let listener = Arc::new(UnixListener::bind_addr(&addr).map_err(|e| e.to_string())?);
        let state = Arc::new(State {
            fabric,
            registry: Mutex::default(),
            cache: Mutex::default(),
            staging: Arc::default(),
            stopping: AtomicBool::new(false),
            clients: Mutex::default(),
            #[cfg(test)]
            attempts: AtomicU64::new(0),
        });
        let mut broker = Self {
            name,
            listener,
            state,
            workers: Vec::new(),
        };
        for id in 0..WORKERS {
            let listener = broker.listener.clone();
            let state = broker.state.clone();
            let worker = thread::Builder::new()
                .name("keel-program".into())
                .spawn(move || {
                    while !state.stopping.load(Ordering::Acquire) {
                        match listener.accept() {
                            Ok((socket, _)) => {
                                let socket = Arc::new(socket);
                                {
                                    let mut clients = state.clients.lock().unwrap();
                                    if state.stopping.load(Ordering::Acquire) {
                                        break;
                                    }
                                    clients[id] = Some(socket.clone());
                                }
                                let _ = state.serve(&socket);
                                state.clients.lock().unwrap()[id] = None;
                            }
                            Err(e) if e.raw_os_error() == Some(libc::EINVAL) => break,
                            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                            Err(_) => thread::sleep(Duration::from_millis(50)),
                        }
                    }
                })
                .map_err(|e| e.to_string())?;
            broker.workers.push(worker);
        }
        Ok(broker)
    }

    /// Validate and index only trusted control-plane references. No dial,
    /// DNS, device work, or bulk allocation occurs on the scheduling thread.
    pub fn register(&self, reference: &[u8]) -> Result<Vec<u8>, String> {
        let source = Reference::decode(reference).ok_or("invalid program reference")?;
        if source.peer.parse::<std::net::SocketAddr>().is_err()
            && !source.peer.starts_with("unix:")
            && !source.peer.starts_with("loopback:")
        {
            return Err("invalid constraint endpoint".into());
        }
        let mut locator = MAGIC.to_vec();
        locator.extend_from_slice(&source.digest);
        locator.extend_from_slice(self.name.as_bytes());
        self.state.registry.lock().unwrap().insert(source)?;
        Ok(locator)
    }
}

impl Drop for Broker {
    #[allow(unsafe_code)]
    fn drop(&mut self) {
        self.state.stopping.store(true, Ordering::Release);
        // Wake partially received requests and slow local readers. Keep
        // the socket itself alive until its worker releases the final Arc.
        for client in self.state.clients.lock().unwrap().iter().flatten() {
            let _ = client.shutdown(std::net::Shutdown::Both);
        }
        // SAFETY: listener owns the live descriptor. Shutdown interrupts all
        // blocking accept calls without closing a possibly recycled fd.
        unsafe {
            libc::shutdown(self.listener.as_raw_fd(), libc::SHUT_RDWR);
        }
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use keel_transport::{ControlConfig, FabricConfig, RdmaConfig};
    use std::{
        net::{TcpListener, TcpStream},
        sync::Barrier,
    };

    fn fabric() -> Arc<Fabric> {
        Fabric::new(FabricConfig {
            io: None,
            cuda: None,
            ..Default::default()
        })
        .unwrap()
    }

    fn publisher(capacity: u64, retention: Duration) -> Publisher {
        let f = fabric();
        let peer = format!("loopback:{}", f.name());
        Publisher::new(f, &peer, capacity, retention).unwrap()
    }

    fn open(locator: &[u8]) -> UnixStream {
        assert_eq!(&locator[..4], MAGIC);
        let addr = SocketAddr::from_abstract_name(&locator[36..]).unwrap();
        let stream = UnixStream::connect_addr(&addr).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(12)))
            .unwrap();
        stream
    }

    fn get(locator: &[u8]) -> Vec<u8> {
        let mut stream = open(locator);
        stream.write_all(&locator[4..36]).unwrap();
        let mut n = [0; 4];
        stream.read_exact(&mut n).unwrap();
        let n = u32::from_le_bytes(n) as usize;
        assert!(n <= MAX_PROGRAM as usize);
        let mut bytes = vec![0; n];
        stream.read_exact(&mut bytes).unwrap();
        bytes
    }

    #[test]
    fn active_claims_survive_churn_and_late_release() {
        let publisher = publisher(4, Duration::from_secs(30));
        let a = publisher.publish(Arc::from(*b"abcd")).unwrap();
        assert!(publisher.renew(&a));
        assert!(publisher.release(&a));
        assert!(publisher.publish(Arc::from(*b"efgh")).is_err());
        assert!(publisher.release(&a));
        assert!(!publisher.release(&a));
        let b = publisher.publish(Arc::from(*b"efgh")).unwrap();
        assert!(!publisher.renew(&a));
        assert!(publisher.release(&b));
        let c = publisher.publish(Arc::from(*b"abcd")).unwrap();
        assert_ne!(a, c);
        assert!(!publisher.release(&a));
        assert!(publisher.publish(Arc::from(*b"efgh")).is_err());
        let broker = Broker::new(fabric()).unwrap();
        assert!(get(&broker.register(&a).unwrap()).is_empty());
        assert_eq!(get(&broker.register(&c).unwrap()), b"abcd");
        assert_eq!(publisher.used.load(Ordering::Acquire), 4);
    }

    #[test]
    fn expiration_reclaims_orphans_and_blocks_stale_import() {
        let p = publisher(4, Duration::from_millis(5));
        let source = p.publish(Arc::from(*b"abcd")).unwrap();
        thread::sleep(Duration::from_millis(12));
        assert!(!p.renew(&source));
        let broker = Broker::new(fabric()).unwrap();
        assert!(get(&broker.register(&source).unwrap()).is_empty());
        assert!(p.publish(Arc::from(*b"efgh")).is_ok());
        assert_eq!(p.used.load(Ordering::Acquire), 4);
    }

    #[test]
    fn guarded_copy_rejects_wrong_capability_digest_and_size() {
        let p = publisher(16, Duration::from_secs(10));
        let source = p.publish(Arc::from(*b"abcd")).unwrap();
        let broker = Broker::new(p.fabric.clone()).unwrap();
        let mut r = Reference::decode(&source).unwrap();
        r.nonce[0] ^= 1;
        assert!(get(&broker.register(&r.encode().unwrap()).unwrap()).is_empty());
        r.nonce[0] ^= 1;
        r.digest[5] ^= 1;
        assert!(get(&broker.register(&r.encode().unwrap()).unwrap()).is_empty());
        r.len = MAX_PROGRAM + 1;
        assert!(broker.register(&r.encode().unwrap()).is_err());
        r.len = 0;
        assert!(broker.register(&r.encode().unwrap()).is_err());
        for n in 0..source.len() {
            assert!(broker.register(&source[..n]).is_err());
        }
        let mut padded = source.clone();
        padded.push(0);
        assert!(broker.register(&padded).is_err());
        let locator = broker.register(&source).unwrap();
        assert_eq!(get(&locator), b"abcd");
        let mut unknown = locator;
        unknown[4] ^= 1;
        assert!(get(&unknown).is_empty());
        assert_eq!(broker.state.staging.load(Ordering::Acquire), 0);
    }

    #[test]
    fn concurrent_publication_and_cold_read_share_one_copy() {
        let p = publisher(1 << 20, Duration::from_secs(30));
        let broker = Broker::new(fabric()).unwrap();
        let data: Program = vec![169; 1 << 20].into();
        let barrier = Barrier::new(8);
        thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    let source = p.publish(data.clone()).unwrap();
                    let locator = broker.register(&source).unwrap();
                    barrier.wait();
                    assert!(get(&locator) == *data);
                    assert!(p.release(&source));
                });
            }
        });
        assert_eq!(p.used.load(Ordering::Acquire), data.len() as u64);
        assert_eq!(broker.state.attempts.load(Ordering::Acquire), 1);
        assert!(broker.state.cache.lock().unwrap().flights.is_empty());
        assert!(p.publish(Arc::from(*b"efgh")).is_ok());
    }

    #[test]
    fn delayed_old_reference_does_not_displace_a_live_registration() {
        let p = publisher(4, Duration::from_secs(30));
        let earlier = p.publish(Arc::from(*b"abcd")).unwrap();
        assert!(p.release(&earlier));
        let other = p.publish(Arc::from(*b"efgh")).unwrap();
        assert!(p.release(&other));
        let current = p.publish(Arc::from(*b"abcd")).unwrap();
        assert_ne!(earlier, current);

        let broker = Broker::new(fabric()).unwrap();
        let locator = broker.register(&current).unwrap();
        for _ in 0..16 {
            assert_eq!(broker.register(&earlier).unwrap(), locator);
        }
        assert_eq!(get(&locator), b"abcd");
        assert_eq!(broker.state.attempts.load(Ordering::Acquire), 2);
    }

    #[test]
    fn stale_publisher_falls_back_to_another_source_for_the_same_digest() {
        let first = publisher(16, Duration::from_secs(30));
        let second = publisher(16, Duration::from_secs(30));
        let broker = Broker::new(fabric()).unwrap();
        let a = first.publish(Arc::from(*b"abcd")).unwrap();
        let b = second.publish(Arc::from(*b"abcd")).unwrap();
        let locator = broker.register(&a).unwrap();
        for _ in 0..16 {
            assert_eq!(broker.register(&b).unwrap(), locator);
        }
        drop(second);
        assert_eq!(get(&locator), b"abcd");
        assert_eq!(broker.state.attempts.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn churn_preserves_active_program_and_does_not_grow_metadata() {
        let p = publisher(8 * 4, Duration::from_secs(30));
        let held = p.publish(Arc::from(*b"kept")).unwrap();
        for i in 0..2048_u32 {
            let r = p.publish(Arc::from(i.to_le_bytes())).unwrap();
            assert!(p.release(&r));
        }
        let inv = p.inventory.lock().unwrap();
        assert_eq!(inv.order.len(), inv.items.len());
        assert_eq!(inv.items.len(), 8);
        drop(inv);
        assert!(p.release(&held));
        assert_eq!(p.used.load(Ordering::Acquire), 32);
    }

    #[test]
    fn blocked_hello_does_not_block_independent_local_reads_or_registration() {
        let p = publisher(16, Duration::from_secs(30));
        let broker = Broker::new(fabric()).unwrap();
        let a = p.publish(Arc::from(*b"abcd")).unwrap();
        let b = p.publish(Arc::from(*b"efgh")).unwrap();
        let slow = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut stale = Reference::decode(&a).unwrap();
        stale.peer = slow.local_addr().unwrap().to_string();
        let stale = broker.register(&stale.encode().unwrap()).unwrap();
        let cold = thread::spawn(move || get(&stale));
        slow.set_nonblocking(true).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        let _held = loop {
            match slow.accept() {
                Ok((s, _)) => break s,
                Err(e) if e.kind() == io::ErrorKind::WouldBlock && Instant::now() < deadline => {
                    thread::sleep(Duration::from_millis(1))
                }
                Err(e) => panic!("timed out waiting for test handshake: {e}"),
            }
        };
        let fresh = broker.register(&a).unwrap();
        assert_eq!(get(&broker.register(&b).unwrap()), b"efgh");
        assert_eq!(cold.join().unwrap(), b"abcd");
        assert_eq!(get(&fresh), b"abcd");
        assert_eq!(broker.state.attempts.load(Ordering::Relaxed), 3);
        assert_eq!(broker.state.staging.load(Ordering::Acquire), 0);
    }

    #[test]
    fn broker_retirement_interrupts_partial_local_requests() {
        let p = publisher(4096, Duration::from_secs(30));
        let broker = Broker::new(fabric()).unwrap();
        let reference = p.publish(Arc::from(*b"abcd")).unwrap();
        let locator = broker.register(&reference).unwrap();
        let mut client = open(&locator);
        client.write_all(&locator[4..35]).unwrap();
        let deadline = Instant::now() + Duration::from_secs(2);
        while broker
            .state
            .clients
            .lock()
            .unwrap()
            .iter()
            .all(Option::is_none)
        {
            assert!(Instant::now() < deadline);
            thread::sleep(Duration::from_millis(2));
        }
        let now = Instant::now();
        drop(broker);
        assert!(now.elapsed() < Duration::from_millis(750));
        assert!(matches!(client.read(&mut [0; 4]), Ok(0) | Err(_)));
    }

    #[test]
    fn partial_clients_expire_and_hot_programs_remain_readable() {
        let p = publisher(4096, Duration::from_secs(30));
        let broker = Broker::new(fabric()).unwrap();
        let data: Program = vec![213; 4096].into();
        let r = p.publish(data.clone()).unwrap();
        let locator = broker.register(&r).unwrap();
        let mut incomplete = Vec::new();
        for _ in 0..WORKERS {
            let mut socket = open(&locator);
            socket.write_all(&locator[4..35]).unwrap();
            incomplete.push(socket);
        }
        assert!(get(&locator) == *data);
        for mut socket in incomplete {
            assert_eq!(socket.read(&mut [0; 4]).unwrap(), 0);
        }
        thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    for _ in 0..128 {
                        assert!(get(&locator) == *data);
                    }
                });
            }
        });
        assert_eq!(broker.state.attempts.load(Ordering::Acquire), 1);
        let cache = broker.state.cache.lock().unwrap();
        assert_eq!(cache.bytes, data.len());
        assert_eq!(cache.order.len(), 1);
        assert!(cache.flights.is_empty());
    }

    #[test]
    fn unix_fabric_and_disconnected_consumer() {
        let path = std::env::temp_dir().join(format!("keel-dist-{:x}", nonce().unwrap()[0]));
        let f = Fabric::new(FabricConfig {
            io: None,
            cuda: None,
            control: Some(ControlConfig {
                unix: Some(path.clone()),
                ..Default::default()
            }),
            ..Default::default()
        })
        .unwrap();
        let p = Publisher::new(
            f,
            &format!("unix:{}", path.display()),
            2 << 20,
            Duration::from_secs(30),
        )
        .unwrap();
        let broker = Broker::new(fabric()).unwrap();
        let bytes: Program = vec![11; 2 << 19].into();
        let source = p.publish(bytes.clone()).unwrap();
        let locator = broker.register(&source).unwrap();
        let mut interrupted = open(&locator);
        interrupted.write_all(&locator[4..36]).unwrap();
        drop(interrupted);
        assert!(get(&locator) == *bytes);
        drop(p);
        assert!(get(&locator) == *bytes);
    }

    #[test]
    fn control_only_tcp_peer_cannot_serve_programs() {
        let f = Fabric::new(FabricConfig {
            io: None,
            cuda: None,
            control: Some(ControlConfig {
                listen: Some("127.0.0.1:0".parse().unwrap()),
                ..Default::default()
            }),
            ..Default::default()
        })
        .unwrap();
        let addr = f.capabilities().control.unwrap().to_string();
        let p = Publisher::new(f, &addr, 16, Duration::from_secs(10)).unwrap();
        let source = p.publish(Arc::from(*b"abcd")).unwrap();
        let broker = Broker::new(fabric()).unwrap();
        assert!(get(&broker.register(&source).unwrap()).is_empty());
        assert!(broker.state.cache.lock().unwrap().current.is_empty());
    }

    #[test]
    #[ignore = "isolated two-host Fabric test using KEEL_EXCHANGE_LISTEN and KEEL_EXCHANGE_PEER"]
    fn fabric_exchange() {
        let addr = std::env::var("KEEL_EXCHANGE_LISTEN").ok();
        let mut bind: std::net::SocketAddr =
            addr.as_deref().unwrap_or("0.0.0.0:0").parse().unwrap();
        bind.set_port(0);
        let f = Fabric::new(FabricConfig {
            io: None,
            cuda: None,
            rdma: Some(RdmaConfig {
                gpudirect: false,
                ..Default::default()
            }),
            control: Some(ControlConfig {
                listen: Some(bind),
                ..Default::default()
            }),
            ..Default::default()
        })
        .unwrap();
        let caps = f.capabilities();
        let rails = caps.rdma.unwrap();
        eprintln!("provider={} nics={}", rails.provider, rails.nics.len());
        assert!(rails.enabled.contains(&true));
        let data: Program = vec![119; 10 << 20].into();
        let timeout = Duration::from_secs(60);
        if let Some(addr) = addr {
            let publisher =
                Publisher::new(f, &caps.control.unwrap().to_string(), MAX_PROGRAM, timeout)
                    .unwrap();
            let source = publisher.publish(data).unwrap();
            let listener = TcpListener::bind(addr).unwrap();
            listener.set_nonblocking(true).unwrap();
            let deadline = Instant::now() + timeout;
            let mut stream = loop {
                match listener.accept() {
                    Ok((stream, _)) => break stream,
                    Err(e)
                        if e.kind() == io::ErrorKind::WouldBlock && Instant::now() < deadline =>
                    {
                        thread::sleep(Duration::from_millis(50))
                    }
                    Err(e) => panic!("exchange accept: {e}"),
                }
            };
            stream.set_read_timeout(Some(timeout)).unwrap();
            stream
                .write_all(&(source.len() as u32).to_le_bytes())
                .unwrap();
            stream.write_all(&source).unwrap();
            let mut ack = [0];
            stream.read_exact(&mut ack).unwrap();
            assert_eq!(ack, [1]);
            let written = publisher
                .fabric
                .metrics()
                .into_iter()
                .find(|(k, _)| k == "net.write.bytes")
                .unwrap()
                .1;
            eprintln!("net.write.bytes={written}");
            assert!(written >= (10 << 20) as f64);
        } else {
            let peer = std::env::var("KEEL_EXCHANGE_PEER")
                .unwrap()
                .parse()
                .unwrap();
            let mut stream = TcpStream::connect_timeout(&peer, timeout).unwrap();
            stream.set_read_timeout(Some(timeout)).unwrap();
            let mut size = [0; 4];
            stream.read_exact(&mut size).unwrap();
            let size = u32::from_le_bytes(size) as usize;
            assert!(size <= MAX_REFERENCE);
            let mut source = vec![0; size];
            stream.read_exact(&mut source).unwrap();
            let broker = Broker::new(f).unwrap();
            let locator = broker.register(&source).unwrap();
            let start = Instant::now();
            let bytes = get(&locator);
            assert_eq!(bytes.len(), data.len());
            assert!(bytes == *data);
            eprintln!("received={} elapsed={:?}", bytes.len(), start.elapsed());
            stream.write_all(&[1]).unwrap();
        }
    }
}
