//! Control channel: TCP between nodes, Unix sockets within one, carrying
//! small messages only — the hello that exchanges RDMA metadata, region
//! lookups for `import`, `RemoteCopy` requests and notifications. Bulk data
//! moves one-sided through the RDMA rails.
//!
//! Every connection has a reader thread. Requests are handled on it without
//! blocking (a `Copy` is submitted as a batch whose completion sends the
//! reply), so one connection multiplexes any number of requests. When the
//! connection drops, every request waiting on it fails with
//! `PeerUnreachable`, batches the peer started here are cancelled, and the
//! peer's rails stop taking transfers.

pub(crate) mod frame;

use std::collections::{HashMap, HashSet};
use std::io::{Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::os::fd::{AsRawFd, OwnedFd, RawFd};
use std::os::unix::fs::{FileTypeExt, MetadataExt};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{SyncSender, TrySendError};
use std::sync::{Arc, OnceLock, Weak};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};

use crate::backend::Gate;
use crate::backend::loopback::{self, RemoteDone, split_ends};
use crate::backend::rdma::NetPeer;
use crate::batch::{Batch, Op};
use crate::completion::Completion;
use crate::config::ControlConfig;
use crate::exec::{self, Ctl, Sink, Submit};
use crate::fabric::{Core, Notification};
use crate::loc::{Loc, Source, Transfer};
use crate::metrics;
use crate::region::{
    Link, Peer, PeerAddr, PeerInner, RegionDesc, RegionKind, RegionRef, RemoteRegion,
};
use crate::threads::Threads;
use crate::timer::Timer;
use crate::wire::{
    self, Blob, CopyReq, Hello, Msg, PROTO, Reply, Resolved, WireEnd, WireError, WireLoc,
    WireSource, WireTransfer,
};
use crate::{Error, Result, fdpass};

static NEXT_CONN: AtomicU64 = AtomicU64::new(1);

/// A connected stream of either family.
enum Sock {
    Tcp(TcpStream),
    Unix(UnixStream),
}

impl Sock {
    fn try_clone(&self) -> std::io::Result<Sock> {
        Ok(match self {
            Sock::Tcp(s) => Sock::Tcp(s.try_clone()?),
            Sock::Unix(s) => Sock::Unix(s.try_clone()?),
        })
    }

    fn shutdown(&self) {
        let _ = match self {
            Sock::Tcp(s) => s.shutdown(Shutdown::Both),
            Sock::Unix(s) => s.shutdown(Shutdown::Both),
        };
    }
}

impl Read for Sock {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Sock::Tcp(s) => s.read(buf),
            Sock::Unix(s) => s.read(buf),
        }
    }
}

impl Write for Sock {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self {
            Sock::Tcp(s) => s.write(buf),
            Sock::Unix(s) => s.write(buf),
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Low latency, and a peer that vanishes without closing is noticed within
/// about 15 seconds rather than the kernel's two hours.
fn tune(s: &TcpStream) {
    let _ = s.set_nodelay(true);
    let fd = s.as_raw_fd();
    let set = |level, opt, v: libc::c_int| {
        // SAFETY: setsockopt with a live descriptor and an int option.
        unsafe {
            libc::setsockopt(
                fd,
                level,
                opt,
                (&v as *const libc::c_int).cast(),
                std::mem::size_of::<libc::c_int>() as libc::socklen_t,
            )
        };
    };
    set(libc::SOL_SOCKET, libc::SO_KEEPALIVE, 1);
    set(libc::IPPROTO_TCP, libc::TCP_KEEPIDLE, 5);
    set(libc::IPPROTO_TCP, libc::TCP_KEEPINTVL, 2);
    set(libc::IPPROTO_TCP, libc::TCP_KEEPCNT, 3);
    set(libc::IPPROTO_TCP, libc::TCP_USER_TIMEOUT, 15_000);
}

type Waiter = Box<dyn FnOnce(Result<Reply>) + Send>;

/// The writer and cancellation path arbitrate under the pending lock.
/// A sent copy can still modify remote storage even without local buffers.
struct Pending {
    reply: Waiter,
    started: bool,
    resolve: Option<u64>,
    copy: Option<Arc<CopyState>>,
    cancel_sent: bool,
}

struct CopyState {
    ctl: Arc<Ctl>,
    exposed: AtomicBool,
    /// Deadline first, then the grace timer. None seals a completed request.
    timer: Mutex<Option<u64>>,
}

impl CopyState {
    fn arm(&self, timer: &Timer, when: Instant, fire: Box<dyn FnOnce() + Send>) {
        let mut slot = self.timer.lock();
        if let Some(previous) = slot.as_mut() {
            timer.cancel(*previous);
            *previous = timer.at(when, fire);
        }
    }

    fn finish(&self, timer: &Timer) {
        if let Some(id) = self.timer.lock().take() {
            timer.cancel(id);
        }
    }
}

#[derive(Default)]
struct ResolveHealth {
    confirmed: u64,
    /// First missing resolve and its deadline. Further misses share the window.
    suspect: Option<(u64, u64, u64)>,
}

/// The byte reservation covers both queued frames and a blocked write.
struct Outbound {
    bytes: Vec<u8>,
    fds: Vec<OwnedFd>,
    /// A pending request that must still be live when transmission starts.
    request: Option<u64>,
    budget: Arc<SendBudget>,
}

struct SendBudget {
    used: AtomicUsize,
    limit: usize,
    metrics: Arc<metrics::Metrics>,
}

impl Drop for Outbound {
    fn drop(&mut self) {
        let len = self.bytes.len();
        self.budget.used.fetch_sub(len, Ordering::Relaxed);
        self.budget
            .metrics
            .control_bytes
            .fetch_sub(len as u64, Ordering::Relaxed);
    }
}

type NativeTask = Box<dyn FnOnce(Result<()>) + Send>;

/// The worker receives IDs only. Cancellation and disconnect can take back
/// unstarted copies even while a provider call occupies the worker.
#[derive(Default)]
struct NativeQueue {
    sender: Option<SyncSender<u64>>,
    waiting: HashMap<u64, (u64, NativeTask)>,
}

/// One control connection, from either side.
pub(crate) struct Conn {
    id: u64,
    addr: PeerAddr,
    core: Weak<Core>,
    /// Peer fabric name, known after the hello.
    name: OnceLock<String>,
    shutdown: Sock,
    outgoing: SyncSender<Option<Outbound>>,
    #[cfg(test)]
    writer_gate: Mutex<()>,
    budget: Arc<SendBudget>,
    max_requests: usize,
    pending: Mutex<HashMap<u64, Pending>>,
    resolves: Mutex<ResolveHealth>,
    /// Batches run here for the peer, by request id (for `Cancel`).
    serving: Mutex<HashMap<u64, Arc<Ctl>>>,
    next: AtomicU64,
    alive: AtomicBool,
    // Reader shutdown seals an unpublished slot so a late dialer owns cleanup.
    net: OnceLock<Option<Arc<NetPeer>>>,
    native: Mutex<NativeQueue>,
    /// Track live imports only. Unrelated revocations must not accumulate.
    imports: Mutex<HashSet<u64>>,
}

impl Conn {
    /// Fails fast, before any request reaches the NIC, when the peer is gone
    /// or no longer exports region `id`.
    pub fn check(&self, id: u64) -> Result<()> {
        if !self.alive() {
            return Err(self.gone());
        }
        if !self.imports.lock().contains(&id) {
            return Err(Error::RegistrationInvalid(format!(
                "region {id} of {} is no longer registered",
                self.name()
            )));
        }
        Ok(())
    }

    pub fn name(&self) -> &str {
        self.name.get().map_or("?", String::as_str)
    }

    pub fn net(&self) -> Option<Arc<NetPeer>> {
        self.net.get()?.clone()
    }

    fn attach(&self, core: &Core, hello: &Hello) -> Result<()> {
        if let (Some(net), Some(rdma)) = (&hello.net, core.rdma()) {
            let peer = rdma.attach(&hello.name, net)?;
            if let Err(Some(unpublished)) = self.net.set(Some(peer)) {
                rdma.detach(&unpublished);
                return Err(self.gone());
            }
        }
        Ok(())
    }

    /// Queue creation and descriptor export must leave the submitter and
    /// control reader free to make progress on other requests.
    fn defer_native(self: &Arc<Self>, ctl: Option<&Ctl>, task: NativeTask) {
        let Some(core) = self.core.upgrade() else {
            return task(Err(self.gone()));
        };
        let mut queue = self.native.lock();
        if !self.alive() {
            drop(queue);
            return task(Err(self.gone()));
        }
        if queue.sender.is_none() {
            // Publish this handle before shutdown takes the join list.
            let mut threads = core.control.threads.lock();
            if core.control.closed.load(Ordering::Acquire) || !self.alive() {
                drop(threads);
                drop(queue);
                return task(Err(self.gone()));
            }
            let (tx, rx) = std::sync::mpsc::sync_channel(self.max_requests);
            let weak = Arc::downgrade(self);
            let handle = core
                .control
                .spawner
                .spawn(format!("keel-net-{}", self.id), move || {
                    for id in rx {
                        let Some(conn) = weak.upgrade() else {
                            break;
                        };
                        conn.take_native(id, Ok(()));
                    }
                });
            match handle {
                Ok(handle) => threads.push(handle),
                Err(e) => {
                    drop(threads);
                    drop(queue);
                    return task(Err(Error::os("spawn peer metadata worker", e)));
                }
            }
            queue.sender = Some(tx);
        }
        let id = self.next.fetch_add(1, Ordering::Relaxed);
        // The worker synchronizes on the same lock before taking this ID.
        if let Err(e) = queue.sender.as_ref().unwrap().try_send(id) {
            drop(queue);
            return task(Err(match e {
                TrySendError::Full(_) => self.overloaded(),
                TrySendError::Disconnected(_) => self.gone(),
            }));
        }
        let timer = ctl.and_then(|c| c.deadline).map_or(0, |deadline| {
            let weak = Arc::downgrade(self);
            core.control.timer.at(
                deadline,
                Box::new(move || {
                    if let Some(conn) = weak.upgrade() {
                        conn.take_native(id, Err(Error::TimedOut));
                    }
                }),
            )
        });
        queue.waiting.insert(id, (timer, task));
        drop(queue);
        if let Some(ctl) = ctl {
            let weak = Arc::downgrade(self);
            ctl.on_cancel(Box::new(move || {
                if let Some(conn) = weak.upgrade() {
                    conn.take_native(id, Err(Error::Cancelled));
                }
            }));
        }
    }

    fn take_native(&self, id: u64, result: Result<()>) {
        let item = self.native.lock().waiting.remove(&id);
        if let Some((timer, task)) = item {
            if let Some(core) = self.core.upgrade() {
                core.control.timer.cancel(timer);
            }
            task(if self.alive() {
                result
            } else {
                Err(self.gone())
            });
        }
    }

    pub(crate) fn alive(&self) -> bool {
        self.alive.load(Ordering::Acquire)
    }

    fn gone(&self) -> Error {
        Error::PeerUnreachable(format!(
            "connection to {} ({}) is closed",
            self.name(),
            self.addr
        ))
    }

    /// A peer handle on this connection.
    fn peer(self: &Arc<Self>, fabric: u64) -> Peer {
        Peer(Arc::new(PeerInner {
            fabric,
            name: self.name().to_string(),
            addr: self.addr.clone(),
            link: Link::Net(self.clone()),
        }))
    }

    pub(crate) fn is_local(&self) -> bool {
        matches!(self.addr, PeerAddr::Unix(_))
    }

    fn overloaded(&self) -> Error {
        metrics::add(&self.budget.metrics.control_rejected, 1);
        Error::NoSpace(format!("control queue for {} is full", self.name()))
    }

    fn send(
        &self,
        flags: u32,
        id: u64,
        body: &impl serde::Serialize,
        fds: Vec<OwnedFd>,
        request: Option<u64>,
    ) -> Result<()> {
        if !self.alive() {
            return Err(self.gone());
        }
        let flags = flags | if fds.is_empty() { 0 } else { frame::FDS };
        let bytes = frame::message(flags, id, body).map_err(|e| Error::invalid(e.to_string()))?;
        let len = bytes.len();
        self.budget
            .used
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| {
                n.checked_add(len).filter(|&sum| sum <= self.budget.limit)
            })
            .map_err(|_| self.overloaded())?;
        metrics::add(&self.budget.metrics.control_bytes, len as u64);
        let frame = Outbound {
            bytes,
            fds,
            request,
            budget: self.budget.clone(),
        };
        self.outgoing.try_send(Some(frame)).map_err(|e| match e {
            TrySendError::Full(_) => self.overloaded(),
            TrySendError::Disconnected(_) => self.gone(),
        })
    }

    fn write(writer: &mut Sock, frame: &Outbound) -> std::io::Result<()> {
        writer.write_all(&frame.bytes)?;
        if !frame.fds.is_empty() {
            let Sock::Unix(sock) = writer else {
                return Err(std::io::Error::other(
                    "descriptor transfer requires a Unix socket",
                ));
            };
            let raw: Vec<_> = frame.fds.iter().map(AsRawFd::as_raw_fd).collect();
            loop {
                match fdpass::send_fds(sock, &[0], &raw) {
                    Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                    result => return result,
                }
            }
        }
        Ok(())
    }

    /// Sends a request; `w` runs once with the reply, or with the error
    /// that ended the connection. Returns the request id.
    pub(crate) fn request(&self, msg: &Msg, w: Waiter) -> u64 {
        self.request_with_fds(msg, Vec::new(), None, w)
    }

    fn request_with_fds(
        &self,
        msg: &Msg,
        fds: Vec<OwnedFd>,
        copy: Option<Arc<CopyState>>,
        w: Waiter,
    ) -> u64 {
        let id = self.next.fetch_add(1, Ordering::Relaxed);
        if !self.alive() {
            w(Err(self.gone()));
            return id;
        }
        {
            let mut pending = self.pending.lock();
            if pending.len() >= self.max_requests {
                drop(pending);
                w(Err(self.overloaded()));
                return id;
            }
            pending.insert(
                id,
                Pending {
                    reply: w,
                    started: false,
                    resolve: match msg {
                        Msg::Resolve { id } => Some(*id),
                        _ => None,
                    },
                    copy,
                    cancel_sent: false,
                },
            );
        }
        // A connection that died meanwhile already failed (or will fail)
        // every pending waiter, this one included.
        if let Err(error) = self.send(0, id, msg, fds, Some(id)) {
            // Callbacks can synchronously submit another request.
            let waiter = self.pending.lock().remove(&id);
            if let Some(w) = waiter {
                (w.reply)(Err(error));
            }
        }
        id
    }

    /// Sends a request and waits up to `timeout` for its reply.
    fn call(self: &Arc<Self>, msg: &Msg, timeout: Duration) -> Result<Reply> {
        let (tx, rx) = std::sync::mpsc::channel();
        let id = self.request(msg, Box::new(move |r| drop(tx.send(r))));
        match rx.recv_timeout(timeout) {
            Ok(r) => r,
            Err(_) => {
                // Install the probe before allowing a late reply to pass.
                let mut pending = self.pending.lock();
                if let Some(Pending {
                    started: true,
                    resolve: Some(region),
                    ..
                }) = pending.remove(&id)
                {
                    self.missed_resolve(id, region);
                }
                drop(pending);
                Err(Error::PeerUnreachable(format!(
                    "{} ({}) did not answer within {timeout:?}",
                    self.name(),
                    self.addr
                )))
            }
        }
    }

    fn missed_resolve(self: &Arc<Self>, request: u64, region: u64) {
        let Some(core) = self.core.upgrade() else {
            return;
        };
        let mut health = self.resolves.lock();
        if !self.alive() || health.suspect.is_some() || request <= health.confirmed {
            return;
        }
        let weak = Arc::downgrade(self);
        let timer = core.control.timer.at(
            Instant::now() + core.control.timeout,
            Box::new(move || {
                let Some(conn) = weak.upgrade() else { return };
                let health = conn.resolves.lock();
                if health.suspect.is_some_and(|(id, _, _)| id == request) && conn.alive() {
                    metrics::add(&conn.budget.metrics.forced_disconnects, 1);
                    conn.close();
                }
            }),
        );
        health.suspect = Some((request, region, timer));
    }

    /// A reply can prove responsiveness without publishing an expired import.
    fn resolved(&self, request: u64, region: u64, reply: &Result<Reply>) {
        if !matches!(reply, Ok(Reply::Err(_)))
            && !matches!(reply,
                Ok(Reply::Resolved(r)) if r.desc.id==region && r.desc.owner==self.name() && r.desc.validate_import().is_ok()
            )
        {
            return;
        }
        let mut health = self.resolves.lock();
        health.confirmed = health.confirmed.max(request);
        if health.suspect.is_some_and(|(id, _, _)| id <= request)
            && let Some((_, _, timer)) = health.suspect.take()
            && let Some(core) = self.core.upgrade()
        {
            core.control.timer.cancel(timer);
        }
    }

    pub(crate) fn abandon(&self, id: u64) {
        self.pending.lock().remove(&id);
    }
    fn reply(&self, id: u64, r: &Reply) {
        // A response that cannot be framed must still settle its waiter.
        if self.send(frame::REPLY, id, r, Vec::new(), None).is_err() {
            self.close();
        }
    }

    /// Sends a request that has no reply.
    fn notice(&self, msg: &Msg) {
        let id = self.next.fetch_add(1, Ordering::Relaxed);
        // Cancellation and revocation must never be silently discarded.
        if self.send(0, id, msg, Vec::new(), None).is_err() {
            self.close();
        }
    }

    fn begin_write(&self, id: u64) -> bool {
        let mut pending = self.pending.lock();
        let Some(request) = pending.get_mut(&id) else {
            return false;
        };
        if !self.alive() {
            return false;
        }
        if let Some(copy) = &request.copy {
            if let Err(e) = copy.ctl.admit() {
                let pending_request = pending.remove(&id).unwrap();
                drop(pending);
                (pending_request.reply)(Err(e));
                return false;
            }
            copy.exposed.store(true, Ordering::Release);
        }
        request.started = true;
        true
    }

    /// An unsent copy can be withdrawn. Once exposed, give the peer one
    /// bounded drain interval, regardless of how many cancellations arrive.
    fn cancel_copy(self: &Arc<Self>, req: u64, reason: Error) {
        let copy = {
            let mut pending = self.pending.lock();
            let Some(request) = pending.get_mut(&req) else {
                return;
            };
            if !request.started {
                let pending_request = pending.remove(&req).unwrap();
                drop(pending);
                (pending_request.reply)(Err(reason));
                return;
            }
            if request.cancel_sent {
                return;
            }
            request.cancel_sent = true;
            request.copy.clone().expect("cancel targets a copy")
        };
        if let Some(core) = self.core.upgrade() {
            let weak = Arc::downgrade(self);
            copy.arm(
                &core.control.timer,
                Instant::now() + core.control.timeout,
                Box::new(move || {
                    if let Some(c) = weak.upgrade() {
                        let pending = c.pending.lock();
                        if pending.contains_key(&req) && c.alive() {
                            metrics::add(&c.budget.metrics.forced_disconnects, 1);
                            c.close();
                        }
                    }
                }),
            );
        }
        // A congested writer can prevent a Cancel from being queued. The
        // drain timer still requires an acknowledgement or a disconnect.
        let id = self.next.fetch_add(1, Ordering::Relaxed);
        let _ = self.send(0, id, &Msg::Cancel { req }, Vec::new(), None);
    }

    /// Shuts the socket down; the reader thread then fails what waits on it.
    pub(crate) fn close(&self) {
        if self.alive.swap(false, Ordering::AcqRel) {
            self.shutdown.shutdown();
            // A full queue already wakes the writer, which checks alive.
            let _ = self.outgoing.try_send(None);
        }
    }

    /// Called once by the reader thread when the connection ends.
    fn ended(self: &Arc<Self>) {
        self.close();
        let queued = std::mem::take(&mut *self.native.lock());
        drop(queued.sender);
        for (timer, task) in queued.waiting.into_values() {
            if let Some(core) = self.core.upgrade() {
                core.control.timer.cancel(timer);
            }
            task(Err(self.gone()));
        }
        let waiting: Vec<Waiter> = self.pending.lock().drain().map(|(_, w)| w.reply).collect();
        if let Some((_, _, timer)) = self.resolves.lock().suspect.take()
            && let Some(core) = self.core.upgrade()
        {
            core.control.timer.cancel(timer);
        }
        for w in waiting {
            w(Err(self.gone()));
        }
        // Nobody is left to receive the results.
        let serving = std::mem::take(&mut *self.serving.lock());
        for (_, ctl) in serving {
            ctl.cancel();
        }
        if let Some(core) = self.core.upgrade() {
            if let (Some(np), Some(rdma)) = (self.net.get_or_init(|| None), core.rdma()) {
                rdma.detach(np);
            }
            core.control.forget(self);
        }
    }
}

#[derive(Default)]
struct DialState {
    conns: HashMap<PeerAddr, Arc<Conn>>,
    in_flight: HashMap<PeerAddr, Arc<DialFlight>>,
}

struct DialFlight {
    leader_timeout: Duration,
    done: Mutex<Option<Result<Arc<Conn>>>>,
    cv: Condvar,
}

impl DialFlight {
    fn new(leader_timeout: Duration) -> Self {
        Self {
            leader_timeout,
            done: Mutex::new(None),
            cv: Condvar::new(),
        }
    }

    fn finish(&self, res: Result<Arc<Conn>>) {
        let mut done = self.done.lock();
        if done.is_none() {
            *done = Some(res);
            self.cv.notify_all();
        }
    }
}

struct FlightGuard<'a> {
    control: &'a Control,
    addr: PeerAddr,
    flight: Arc<DialFlight>,
    finished: bool,
}

impl Drop for FlightGuard<'_> {
    fn drop(&mut self) {
        if !self.finished {
            let mut state = self.control.dialed.lock();
            if state
                .in_flight
                .get(&self.addr)
                .is_some_and(|f| Arc::ptr_eq(f, &self.flight))
            {
                state.in_flight.remove(&self.addr);
            }
            drop(state);
            self.flight
                .finish(Err(Error::Io("control dial aborted".into())));
        }
    }
}

/// Listeners and connections of one fabric.
pub(crate) struct Control {
    core: Weak<Core>,
    tcp: Option<SocketAddr>,
    unix: Option<BoundPath>,
    listeners: Mutex<Vec<RawFd>>,
    pending_listeners: Mutex<Vec<Listener>>,
    conns: Mutex<Vec<Arc<Conn>>>,
    /// Connections this fabric opened, by address, plus single-flight dials.
    dialed: Mutex<DialState>,
    threads: Mutex<Vec<JoinHandle<()>>>,
    /// Starts the listener and connection threads.
    spawner: Arc<Threads>,
    closed: AtomicBool,
    timeout: Duration,
    pub timer: Timer,
}

enum Listener {
    Tcp(TcpListener),
    Unix(UnixListener),
}

/// Only unlink the filesystem entry created by this listener.
struct BoundPath {
    path: PathBuf,
    dev: u64,
    ino: u64,
}

impl BoundPath {
    fn bind(path: PathBuf) -> std::io::Result<(UnixListener, Self)> {
        let listener = match UnixListener::bind(&path) {
            Ok(listener) => listener,
            Err(e) if e.kind() == std::io::ErrorKind::AddrInUse => {
                let meta = std::fs::symlink_metadata(&path)?;
                if !meta.file_type().is_socket()
                    || !UnixStream::connect(&path)
                        .is_err_and(|e| e.kind() == std::io::ErrorKind::ConnectionRefused)
                {
                    return Err(e);
                }
                // A crashed listener may have left its socket behind.
                drop(Self {
                    path: path.clone(),
                    dev: meta.dev(),
                    ino: meta.ino(),
                });
                UnixListener::bind(&path)?
            }
            Err(e) => return Err(e),
        };
        let meta = std::fs::symlink_metadata(&path)?;
        Ok((
            listener,
            Self {
                path,
                dev: meta.dev(),
                ino: meta.ino(),
            },
        ))
    }
}

impl Drop for BoundPath {
    fn drop(&mut self) {
        if std::fs::symlink_metadata(&self.path)
            .is_ok_and(|m| m.file_type().is_socket() && m.dev() == self.dev && m.ino() == self.ino)
        {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

impl Control {
    /// Binds the configured listeners; [`start`](Self::start) serves them
    /// once [`with_core`](Self::with_core) named the fabric.
    pub fn new(cfg: Option<&ControlConfig>, threads: Arc<Threads>) -> Result<Control> {
        if let Some(c) = cfg
            && (c.timeout.is_zero() || Instant::now().checked_add(c.timeout).is_none())
        {
            return Err(Error::invalid(
                "control timeout must be positive and fit the clock",
            ));
        }
        let mut pending = Vec::new();
        let (mut tcp, mut unix) = (None, None);
        if let Some(addr) = cfg.and_then(|c| c.listen) {
            let l =
                TcpListener::bind(addr).map_err(|e| Error::os(format!("listen on {addr}"), e))?;
            tcp = Some(
                l.local_addr()
                    .map_err(|e| Error::os("listener address", e))?,
            );
            pending.push(Listener::Tcp(l));
        }
        if let Some(path) = cfg.and_then(|c| c.unix.clone()) {
            let (l, bound) = BoundPath::bind(path.clone())
                .map_err(|e| Error::os(format!("listen on {}", path.display()), e))?;
            unix = Some(bound);
            pending.push(Listener::Unix(l));
        }
        Ok(Control {
            core: Weak::new(),
            tcp,
            unix,
            listeners: Mutex::new(Vec::new()),
            pending_listeners: Mutex::new(pending),
            conns: Mutex::new(Vec::new()),
            dialed: Mutex::new(DialState::default()),
            threads: Mutex::new(Vec::new()),
            closed: AtomicBool::new(false),
            timeout: cfg.map_or(ControlConfig::default().timeout, |c| c.timeout),
            timer: Timer::new(&threads)?,
            spawner: threads,
        })
    }

    pub fn with_core(mut self, core: Weak<Core>) -> Control {
        self.core = core;
        self
    }

    pub fn tcp_addr(&self) -> Option<SocketAddr> {
        self.tcp
    }

    pub fn unix_path(&self) -> Option<&PathBuf> {
        self.unix.as_ref().map(|bound| &bound.path)
    }

    /// Starts the accept threads.
    pub fn start(self: &Arc<Self>) -> Result<()> {
        for l in self.pending_listeners.lock().drain(..) {
            let me = self.clone();
            let fd = match &l {
                Listener::Tcp(t) => t.as_raw_fd(),
                Listener::Unix(u) => u.as_raw_fd(),
            };
            let h = self
                .spawner
                .spawn("keel-control".into(), move || me.accept_loop(l))
                .map_err(|e| Error::os("spawn control thread", e))?;
            self.listeners.lock().push(fd);
            self.threads.lock().push(h);
        }
        Ok(())
    }

    fn accept_loop(self: &Arc<Self>, l: Listener) {
        loop {
            let accepted = match &l {
                Listener::Tcp(t) => t.accept().map(|(s, a)| {
                    tune(&s);
                    (Sock::Tcp(s), PeerAddr::Tcp(a))
                }),
                Listener::Unix(u) => u
                    .accept()
                    .map(|(s, _)| (Sock::Unix(s), PeerAddr::Unix(PathBuf::new()))),
            };
            if self.closed.load(Ordering::Acquire) {
                return;
            }
            match accepted {
                Ok((sock, addr)) => {
                    let _ = self.open(sock, addr);
                }
                Err(e)
                    if e.kind() == std::io::ErrorKind::Interrupted
                        || e.raw_os_error() == Some(libc::ECONNABORTED) => {}
                Err(_) => std::thread::sleep(Duration::from_millis(10)),
            }
        }
    }

    /// Wraps a connected socket and starts its reader.
    fn open(self: &Arc<Self>, sock: Sock, addr: PeerAddr) -> Result<Arc<Conn>> {
        // Completed connections must not accumulate join handles forever.
        self.threads.lock().retain(|t| !t.is_finished());
        let core = self
            .core
            .upgrade()
            .ok_or_else(|| Error::invalid("fabric is closed"))?;
        let mut conns = self.conns.lock();
        if self.closed.load(Ordering::Acquire) || core.is_closed() {
            return Err(Error::invalid("fabric is closed"));
        }
        if conns.len() >= core.limits.connections {
            metrics::add(&core.metrics.control_rejected, 1);
            return Err(Error::NoSpace("control connection limit reached".into()));
        }
        match &sock {
            Sock::Unix(s) => s.set_write_timeout(Some(self.timeout)),
            Sock::Tcp(s) => s.set_write_timeout(Some(self.timeout)),
        }
        .map_err(|e| Error::os("control write timeout", e))?;
        let reader = sock
            .try_clone()
            .map_err(|e| Error::os("clone control socket", e))?;
        let shutdown = sock
            .try_clone()
            .map_err(|e| Error::os("clone control socket for shutdown", e))?;
        let max_requests = core.limits.requests_per_peer;
        let (outgoing, output) = std::sync::mpsc::sync_channel(max_requests);
        let conn = Arc::new(Conn {
            id: NEXT_CONN.fetch_add(1, Ordering::Relaxed),
            addr,
            core: self.core.clone(),
            name: OnceLock::new(),
            shutdown,
            outgoing,
            #[cfg(test)]
            writer_gate: Mutex::new(()),
            max_requests,
            budget: Arc::new(SendBudget {
                used: AtomicUsize::new(0),
                limit: core.limits.send_bytes_per_peer,
                metrics: core.metrics.clone(),
            }),
            pending: Mutex::new(HashMap::new()),
            resolves: Mutex::default(),
            serving: Mutex::new(HashMap::new()),
            next: AtomicU64::new(1),
            alive: AtomicBool::new(true),
            net: OnceLock::new(),
            native: Mutex::default(),
            imports: Mutex::new(HashSet::new()),
        });
        let writer = conn.clone();
        let handle = self
            .spawner
            .spawn(format!("keel-conn-tx-{}", conn.id), move || {
                let mut sock = sock;
                while let Ok(Some(frame)) = output.recv() {
                    #[cfg(test)]
                    let _gate = writer.writer_gate.lock();
                    if let Some(id) = frame.request
                        && !writer.begin_write(id)
                    {
                        continue;
                    }
                    if !writer.alive() || Conn::write(&mut sock, &frame).is_err() {
                        break;
                    }
                }
                writer.close();
            })
            .map_err(|e| Error::os("spawn control writer", e))?;
        self.threads.lock().push(handle);
        conns.push(conn.clone());
        let c = conn.clone();
        match self
            .spawner
            .spawn(format!("keel-conn-{}", conn.id), move || serve(&c, reader))
        {
            Ok(handle) => self.threads.lock().push(handle),
            Err(error) => {
                conn.close();
                conns.pop();
                return Err(Error::os("spawn control reader", error));
            }
        }
        drop(conns);
        let weak = Arc::downgrade(&conn);
        self.timer.at(
            Instant::now() + self.timeout,
            Box::new(move || {
                if let Some(conn) = weak.upgrade()
                    && conn.name.get().is_none()
                {
                    conn.close();
                }
            }),
        );
        Ok(conn)
    }

    fn forget(&self, conn: &Arc<Conn>) {
        self.conns.lock().retain(|c| !Arc::ptr_eq(c, conn));
        self.dialed
            .lock()
            .conns
            .retain(|_, c| !Arc::ptr_eq(c, conn));
    }

    pub fn timeout(&self) -> Duration {
        self.timeout
    }

    /// A peer at `addr`, bounding TCP dial and hello handshake by `timeout`.
    /// Concurrent callers for the same `addr` share one in-flight dial so
    /// duplicate TCP handshakes and `rdma.attach()` calls cannot race or leak.
    pub fn connect_timeout(
        self: &Arc<Self>,
        core: &Arc<Core>,
        addr: &PeerAddr,
        timeout: Duration,
    ) -> Result<Peer> {
        enum DialRole {
            Reuse(Arc<Conn>),
            Wait(Arc<DialFlight>),
            Lead(Arc<DialFlight>),
        }

        if timeout.is_zero() {
            return Err(Error::invalid("connect timeout must be positive"));
        }
        let Some(deadline) = Instant::now().checked_add(timeout) else {
            return Err(Error::invalid("connect timeout does not fit the clock"));
        };
        if matches!(addr, PeerAddr::Loopback(_)) {
            return Err(Error::invalid("loopback peers have no connection"));
        }
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(Error::PeerUnreachable(format!(
                    "connect to {addr}: timed out after {timeout:?}"
                )));
            }
            let role = {
                let mut state = self.dialed.lock();
                if self.closed.load(Ordering::Acquire) || core.is_closed() {
                    return Err(Error::invalid("fabric is closed"));
                }
                if let Some(c) = state.conns.get(addr).filter(|c| c.alive()) {
                    DialRole::Reuse(c.clone())
                } else if let Some(flight) = state.in_flight.get(addr).cloned() {
                    DialRole::Wait(flight)
                } else {
                    let flight = Arc::new(DialFlight::new(remaining));
                    state.in_flight.insert(addr.clone(), flight.clone());
                    DialRole::Lead(flight)
                }
            };
            match role {
                DialRole::Reuse(conn) => return Ok(conn.peer(core.id)),
                DialRole::Wait(flight) => {
                    let mut done = flight.done.lock();
                    while done.is_none() {
                        if flight.cv.wait_until(&mut done, deadline).timed_out() {
                            break;
                        }
                    }
                    let result = done.clone();
                    drop(done);
                    match result {
                        Some(Ok(conn)) => {
                            if conn.alive() {
                                return Ok(conn.peer(core.id));
                            }
                            if Instant::now() < deadline {
                                continue;
                            }
                            return Err(conn.gone());
                        }
                        Some(Err(err)) => {
                            if flight.leader_timeout < timeout && Instant::now() < deadline {
                                continue;
                            }
                            return Err(err);
                        }
                        None => {
                            return Err(Error::PeerUnreachable(format!(
                                "connect to {addr}: timed out after {timeout:?}"
                            )));
                        }
                    }
                }
                DialRole::Lead(flight) => {
                    let mut guard = FlightGuard {
                        control: self,
                        addr: addr.clone(),
                        flight: flight.clone(),
                        finished: false,
                    };
                    let dial_res = self.dial_once(core, addr, deadline);
                    let final_res = {
                        let mut state = self.dialed.lock();
                        if state
                            .in_flight
                            .get(addr)
                            .is_some_and(|f| Arc::ptr_eq(f, &flight))
                        {
                            state.in_flight.remove(addr);
                        }
                        match dial_res {
                            Ok(conn) => {
                                if self.closed.load(Ordering::Acquire) || core.is_closed() {
                                    conn.close();
                                    Err(Error::invalid("fabric is closed"))
                                } else if !conn.alive() {
                                    Err(conn.gone())
                                } else if let Some(existing) =
                                    state.conns.get(addr).filter(|c| c.alive()).cloned()
                                {
                                    conn.close();
                                    Ok(existing)
                                } else {
                                    state.conns.insert(addr.clone(), conn.clone());
                                    Ok(conn)
                                }
                            }
                            Err(e) => Err(e),
                        }
                    };
                    guard.finished = true;
                    flight.finish(final_res.clone());
                    return final_res.map(|c| c.peer(core.id));
                }
            }
        }
    }

    fn dial_once(
        self: &Arc<Self>,
        core: &Arc<Core>,
        addr: &PeerAddr,
        deadline: Instant,
    ) -> Result<Arc<Conn>> {
        let tcp_timeout = deadline.saturating_duration_since(Instant::now());
        if tcp_timeout.is_zero() {
            return Err(Error::PeerUnreachable(format!(
                "connect to {addr}: timed out"
            )));
        }
        let sock =
            match addr {
                PeerAddr::Tcp(a) => {
                    let s = TcpStream::connect_timeout(a, tcp_timeout)
                        .map_err(|e| Error::PeerUnreachable(format!("connect to {a}: {e}")))?;
                    tune(&s);
                    Sock::Tcp(s)
                }
                PeerAddr::Unix(p) => Sock::Unix(UnixStream::connect(p).map_err(|e| {
                    Error::PeerUnreachable(format!("connect to {}: {e}", p.display()))
                })?),
                PeerAddr::Loopback(_) => {
                    return Err(Error::invalid("loopback peers have no connection"));
                }
            };
        let hello = Msg::Hello(Hello {
            name: core.name.clone(),
            proto: PROTO,
            net: core.rdma().map(|n| n.hello()).transpose()?,
        });
        let conn = self.open(sock, addr.clone())?;
        let hello_timeout = deadline.saturating_duration_since(Instant::now());
        let setup = if hello_timeout.is_zero() {
            Err(Error::PeerUnreachable(format!(
                "{addr}: timed out before hello"
            )))
        } else {
            (|| match conn.call(&hello, hello_timeout)? {
                Reply::Hello(h) if h.proto != PROTO => Err(Error::Unsupported(format!(
                    "{addr} speaks control protocol {}, this process {PROTO}",
                    h.proto
                ))),
                Reply::Hello(h) => {
                    conn.name
                        .set(h.name.clone())
                        .map_err(|_| Error::invalid("a connection says hello once"))?;
                    conn.attach(core, &h)?;
                    if !conn.alive() {
                        return Err(conn.gone());
                    }
                    Ok(())
                }
                Reply::Err(e) => Err(e.error(&addr.to_string())),
                other => Err(Error::Io(format!(
                    "{addr}: unexpected answer to hello: {other:?}"
                ))),
            })()
        };
        if let Err(e) = setup {
            conn.close();
            return Err(e);
        }
        Ok(conn)
    }

    /// Tells every connected peer that region `id` is gone.
    pub fn revoke(&self, id: u64) {
        let conns: Vec<Arc<Conn>> = self.conns.lock().clone();
        for c in conns.iter().filter(|c| c.alive() && c.name.get().is_some()) {
            c.notice(&Msg::Revoke { id });
        }
    }

    pub fn disconnect(&self) {
        let conns = self.conns.lock().clone();
        for c in conns {
            if c.alive() && !c.pending.lock().is_empty() {
                metrics::add(&c.budget.metrics.forced_disconnects, 1);
            }
            c.close();
        }
    }

    /// Stops listening, closes every connection and joins the threads.
    pub fn close(&self) {
        self.closed.store(true, Ordering::Release);
        for fd in self.listeners.lock().drain(..) {
            // SAFETY: shutting down a listening socket wakes its accept().
            unsafe { libc::shutdown(fd, libc::SHUT_RDWR) };
        }
        self.disconnect();
        let me = std::thread::current().id();
        let threads: Vec<JoinHandle<()>> = self.threads.lock().drain(..).collect();
        for t in threads {
            if t.thread().id() != me {
                let _ = t.join();
            }
        }
        self.timer.close();
    }
}

/// Reader thread of a connection.
fn serve(conn: &Arc<Conn>, mut sock: Sock) {
    while let Ok(Some(f)) = frame::read(&mut sock) {
        // Shutdown can leave fully buffered replies readable. Once a DMA
        // fence fails, no queued reply may certify reuse of exposed memory.
        if !conn.alive() {
            break;
        }
        let fds = if f.flags & frame::FDS != 0 {
            let Sock::Unix(unix) = &sock else { break };
            let mut marker = [1];
            let descriptors = loop {
                match fdpass::recv_fds(unix, &mut marker) {
                    Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                    result => break result,
                }
            };
            let Ok((1, fds)) = descriptors else { break };
            if marker != [0] || fds.is_empty() || f.flags & frame::REPLY != 0 {
                break;
            }
            fds
        } else {
            Vec::new()
        };
        if f.flags & frame::REPLY != 0 {
            let w = {
                let mut pending = conn.pending.lock();
                if pending.get(&f.id).is_some_and(|w| !w.started) {
                    // The peer cannot have completed an unsent request.
                    break;
                }
                pending.remove(&f.id)
            };
            if let Some(w) = w {
                let reply = wire::decode::<Reply>(&f.body);
                if let Some(region) = w.resolve {
                    conn.resolved(f.id, region, &reply);
                    // Publish an import only for a matching live Resolve.
                    if let Ok(Reply::Resolved(r)) = &reply
                        && r.desc.id == region
                        && r.desc.owner == conn.name()
                    {
                        conn.imports.lock().insert(region);
                    }
                }
                (w.reply)(if conn.alive() {
                    reply
                } else {
                    Err(conn.gone())
                });
            } else {
                let suspect = conn.resolves.lock().suspect;
                if let Some((id, region, _)) = suspect
                    && id == f.id
                {
                    conn.resolved(id, region, &wire::decode::<Reply>(&f.body));
                }
            }
            continue;
        }
        let Some(core) = conn.core.upgrade() else {
            break;
        };
        match wire::decode::<Msg>(&f.body) {
            Ok(m) => handle(&core, conn, f.id, m, fds),
            Err(e) => conn.reply(f.id, &Reply::Err(WireError::from(&e))),
        }
    }
    conn.ended();
}

fn handle(core: &Arc<Core>, conn: &Arc<Conn>, id: u64, m: Msg, fds: Vec<OwnedFd>) {
    metrics::add(&core.metrics.control_requests, 1);
    let err = |e: Error| Reply::Err(WireError::from(&e));
    if conn.name.get().is_none() && !matches!(m, Msg::Hello(_)) {
        return conn.reply(
            id,
            &err(Error::invalid("the first message must be a hello")),
        );
    }
    if !fds.is_empty() && !matches!(m, Msg::Copy(_)) {
        return conn.reply(
            id,
            &err(Error::invalid("descriptors require a copy request")),
        );
    }
    match m {
        Msg::Hello(h) => {
            if h.proto != PROTO {
                let e = Error::Unsupported(format!(
                    "{} speaks control protocol {}, this process {PROTO}",
                    h.name, h.proto
                ));
                conn.reply(id, &err(e));
                return conn.close();
            }
            let r = (|| {
                if conn.name.get().is_some() {
                    return Err(Error::invalid("a connection says hello once"));
                }
                // Attach only the logical rail map. Both peers need it for
                // inbound OpenRail requests before the first reverse copy.
                conn.attach(core, &h)?;
                conn.name
                    .set(h.name)
                    .map_err(|_| Error::invalid("a connection says hello once"))?;
                Ok(Hello {
                    name: core.name.clone(),
                    proto: PROTO,
                    net: core.rdma().map(|n| n.hello()).transpose()?,
                })
            })();
            match r {
                Ok(h) => conn.reply(id, &Reply::Hello(h)),
                Err(e) => conn.reply(id, &err(e)),
            }
        }
        Msg::OpenRail {
            source,
            target,
            address,
        } => {
            let peer = conn.clone();
            conn.defer_native(
                None,
                Box::new(move |ready| {
                    let result = ready.and_then(|()| {
                        let net = peer
                            .net()
                            .ok_or_else(|| Error::Unsupported("RDMA unavailable".into()))?;
                        let accepted = net.accept(source, target, address);
                        if !net.alive() {
                            peer.close();
                            return Err(peer.gone());
                        }
                        accepted
                    });
                    peer.reply(
                        id,
                        &result.map_or_else(|e| Reply::Err(WireError::from(&e)), Reply::RailReady),
                    );
                }),
            );
        }
        #[cfg(feature = "rdma-mock")]
        Msg::MockCopy {
            id: region,
            offsets,
            write,
        } => {
            let result = crate::backend::rdma::mock::respond(core, conn, region, &offsets, write);
            conn.reply(id, &result.map_or_else(err, Reply::MockDone));
        }
        Msg::Resolve { id: rid } => {
            // Keep the export alive through enqueue. Its last drop sends a
            // Revoke that must follow this reply on the same writer queue.
            let Some(region) = core.exported(rid) else {
                return conn.reply(
                    id,
                    &err(Error::RegistrationInvalid(format!(
                        "{} does not export region {rid}",
                        core.name
                    ))),
                );
            };
            match core.region_md(&region) {
                Ok(md) => conn.reply(
                    id,
                    &Reply::Resolved(Resolved {
                        desc: core.describe(&region),
                        md,
                    }),
                ),
                Err(e) => conn.reply(id, &err(e)),
            }
        }
        Msg::Notify { payload } => {
            let result = core.deliver(Notification {
                from: conn.name().to_string(),
                payload,
            });
            conn.reply(id, &result.map_or_else(err, |()| Reply::Ack));
        }
        Msg::Revoke { id: rid } => {
            conn.imports.lock().remove(&rid);
            if let Some(np) = conn.net() {
                np.revoke_region(rid);
            }
        }
        Msg::Cancel { req } => {
            let ctl = conn.serving.lock().get(&req).cloned();
            if let Some(c) = ctl {
                c.cancel();
            }
        }
        Msg::Copy(req) => serve_copy(core, conn, id, req, fds),
    }
}

/// Runs a peer's `RemoteCopy` here as one batch and replies when it is done.
fn serve_copy(core: &Arc<Core>, conn: &Arc<Conn>, id: u64, req: CopyReq, fds: Vec<OwnedFd>) {
    if conn.serving.lock().contains_key(&id) {
        return conn.close();
    }
    if conn.serving.lock().len() >= conn.max_requests {
        return conn.reply(id, &Reply::Err(WireError::from(&conn.overloaded())));
    }
    let back = conn.peer(core.id);
    let imported =
        std::cell::RefCell::new(HashMap::<u16, (u64, Option<u16>, crate::Region)>::new());
    let translate = |l: WireLoc| -> Result<(Loc, bool)> {
        let (region, asked) = match &l.end {
            WireEnd::Local(rid) | WireEnd::GuardedLocal { id: rid, .. } => {
                let r = core.exported(*rid).ok_or_else(|| {
                    Error::RegistrationInvalid(format!(
                        "{} does not export region {rid}",
                        core.name
                    ))
                })?;
                (RegionRef::Local(r), false)
            }
            WireEnd::SharedHost { len, numa, fd } => {
                let mut imported = imported.borrow_mut();
                let region = match imported.entry(*fd) {
                    std::collections::hash_map::Entry::Occupied(entry) => {
                        let (cached_len, cached_numa, region) = entry.get();
                        if cached_len != len || cached_numa != numa {
                            return Err(Error::invalid("inconsistent shared host descriptor"));
                        }
                        region.clone()
                    }
                    std::collections::hash_map::Entry::Vacant(entry) => {
                        let descriptor = fds
                            .get(usize::from(*fd))
                            .ok_or_else(|| Error::invalid("missing shared host descriptor"))?;
                        let owned = descriptor
                            .try_clone()
                            .map_err(|e| Error::os("dup shared memory", e))?;
                        let region = core.import_shared_host(owned, *len, *numa)?;
                        entry.insert((*len, *numa, region.clone()));
                        region
                    }
                };
                (RegionRef::Local(region), true)
            }
            WireEnd::Sender { desc, md } => {
                desc.validate()?;
                if desc.owner != conn.name() {
                    return Err(Error::invalid(format!(
                        "a region of {:?} sent by {:?}",
                        desc.owner,
                        conn.name()
                    )));
                }
                if desc.kind == RegionKind::Device && md.is_empty() {
                    return Err(Error::Unsupported(format!(
                        "{} cannot expose device region {} for RDMA",
                        conn.name(),
                        desc.id
                    )));
                }
                load_md(core, conn, desc.id, md)?;
                conn.imports.lock().insert(desc.id);
                (
                    RegionRef::Remote(RemoteRegion {
                        peer: back.clone(),
                        desc: desc.clone(),
                    }),
                    true,
                )
            }
        };
        Ok((l.loc(region), asked))
    };
    let mut hold = Vec::new();
    let (mut fails, mut moved, mut index) = (Vec::new(), Vec::new(), Vec::new());
    for (i, t) in req.transfers.into_iter().enumerate() {
        let (src_loc, plain) = match t.src {
            WireSource::Loc(l) => (Some(l), None),
            WireSource::Inline(b) => (None, Some(Source::Inline(b.into()))),
            WireSource::Fill { byte, len } => (None, Some(Source::Fill { byte, len })),
        };
        let r = split_ends(src_loc.map(translate), t.dsts.into_iter().map(translate)).map(
            |(src, dsts)| Transfer {
                src: src.map(Source::Loc).or(plain).expect("a source"),
                dsts,
            },
        );
        match r.and_then(|t| t.pin_source(&mut hold)) {
            Ok(t) => {
                moved.push(t);
                index.push(i as u32);
            }
            Err(e) => fails.push((i as u32, None, WireError::from(&e))),
        }
    }
    if moved.is_empty() {
        return conn.reply(id, &Reply::Copied { failures: fails });
    }
    let deadline = req
        .deadline_us
        .map(|us| Instant::now() + Duration::from_micros(us));
    let ctl = Arc::new(Ctl::new(
        deadline,
        wire::prio_of(req.prio),
        core.cuda.batch(),
    ));
    conn.serving.lock().insert(id, ctl.clone());
    let c = conn.clone();
    let sink = Sink::Callback(Box::new(move |done: Completion| {
        c.serving.lock().remove(&id);
        fails.extend(
            done.failed
                .iter()
                .map(|f| (index[f.transfer as usize], f.dst, WireError::from(&f.error))),
        );
        c.reply(id, &Reply::Copied { failures: fails });
    }));
    exec::submit(
        core,
        Batch {
            hold,
            ..Batch::new(vec![Op::moves(moved)])
        },
        Submit {
            ctl,
            gpu_after: None,
            after: Vec::new(),
            sink,
        },
    );
}

fn load_md(core: &Core, conn: &Conn, id: u64, md: &[Blob]) -> Result<()> {
    if md.is_empty() {
        return Ok(());
    }
    let (Some(np), Some(rdma)) = (conn.net(), core.rdma()) else {
        return Err(Error::Unsupported(format!(
            "no RDMA rails between {} and {}",
            core.name,
            conn.name()
        )));
    };
    let md: Vec<Vec<u8>> = md.iter().map(|b| b.0.clone()).collect();
    rdma.load_region_md(&np, id, &md)
}

/// A peer's region from its description: the peer confirms it still exports
/// it and sends its RDMA registration.
pub(crate) fn import(
    core: &Core,
    conn: &Arc<Conn>,
    peer: &Peer,
    d: &RegionDesc,
    timeout: Duration,
) -> Result<RemoteRegion> {
    let res = match conn.call(
        &Msg::Resolve { id: d.id },
        timeout.min(core.control.timeout),
    )? {
        Reply::Resolved(r) => r,
        Reply::Err(e) => return Err(e.error(peer.name())),
        other => {
            return Err(Error::Io(format!(
                "{}: unexpected answer to resolve: {other:?}",
                peer.name()
            )));
        }
    };
    if res.desc != *d {
        return Err(Error::RegistrationInvalid(format!(
            "region {} of {} changed",
            d.id,
            peer.name()
        )));
    }
    if d.kind == RegionKind::Device && res.md.is_empty() && !conn.is_local() {
        return Err(Error::Unsupported(format!(
            "{} cannot expose device region {} for RDMA",
            peer.name(),
            d.id
        )));
    }
    conn.check(d.id)?;
    if d.kind != RegionKind::File {
        load_md(core, conn, d.id, &res.md)?;
        if let Err(error) = conn.check(d.id) {
            if let Some(np) = conn.net() {
                np.forget_region(d.id);
            }
            return Err(error);
        }
    }
    Ok(RemoteRegion {
        peer: peer.clone(),
        desc: d.clone(),
    })
}

/// Has `peer` run `transfers` (see [`loopback::remote_copy`] for the
/// semantics). Over a network the peer reaches this process's ends through
/// the rails. Even a copy between two peer-local ends requires a terminal
/// acknowledgement before its caller can safely recycle the destination.
pub(crate) fn remote_copy(
    core: &Arc<Core>,
    peer: &Peer,
    transfers: Vec<Transfer>,
    ctl: Arc<Ctl>,
    done: RemoteDone,
) {
    let conn = match &peer.0.link {
        Link::Loopback(_) => return loopback::remote_copy(core, peer, transfers, ctl, done),
        Link::Net(c) => c.clone(),
    };
    metrics::add(&core.metrics.remote_copies, 1);
    if core.rdma().is_some()
        && transfers.iter().any(|t| {
            t.src
                .loc()
                .into_iter()
                .chain(&t.dsts)
                .any(|l| matches!(l.region(), RegionRef::Local(_)))
        })
    {
        let core = core.clone();
        let peer = peer.clone();
        let connection = conn.clone();
        let admission = ctl.clone();
        return conn.defer_native(
            Some(&admission),
            Box::new(move |ready| {
                if let Err(err) = ready.and_then(|_| ctl.admit()) {
                    return done(
                        (0..transfers.len() as u32)
                            .map(|i| (i, None, err.clone()))
                            .collect(),
                    );
                }
                send_copy(&core, &peer, connection, transfers, ctl, done);
            }),
        );
    }
    send_copy(core, peer, conn, transfers, ctl, done);
}

fn send_copy(
    core: &Arc<Core>,
    peer: &Peer,
    conn: Arc<Conn>,
    transfers: Vec<Transfer>,
    ctl: Arc<Ctl>,
    done: RemoteDone,
) {
    let held = std::cell::RefCell::new(Vec::new());
    let shared = std::cell::RefCell::new(Vec::<(RawFd, u64, Option<u16>, OwnedFd)>::new());
    let end = |loc: &Loc| -> Result<(WireLoc, bool)> {
        match loc.region() {
            RegionRef::Remote(rr) => {
                if !rr.peer.same(peer) {
                    return Err(Error::invalid(
                        "a RemoteCopy end names a region of another peer",
                    ));
                }
                let end = match loc.version {
                    Some((epoch, generation)) => WireEnd::GuardedLocal {
                        id: rr.desc.id,
                        epoch,
                        generation,
                    },
                    None => WireEnd::Local(rr.desc.id),
                };
                Ok((WireLoc::new(end, loc), false))
            }
            RegionRef::Local(r) => {
                r.check_live()?;
                if r.inner().fabric != core.id {
                    return Err(Error::invalid("a copy end belongs to another Fabric"));
                }
                if conn.is_local()
                    && r.offset() == 0
                    && let Some(fd) = r.host().and_then(|host| host.mem.fd())
                {
                    r.allow_plain_export()?;
                    let mut shared = shared.borrow_mut();
                    let raw = fd.as_raw_fd();
                    let index = if let Some(index) =
                        shared.iter().position(|&(cached, len, numa, _)| {
                            cached == raw && len == r.len() && numa == r.numa()
                        }) {
                        index
                    } else {
                        if shared.len() == fdpass::MAX_FDS {
                            return Err(Error::invalid(
                                "too many shared host regions in a copy request",
                            ));
                        }
                        let owned = fd
                            .try_clone()
                            .map_err(|e| Error::os("dup shared host region", e))?;
                        shared.push((raw, r.len(), r.numa(), owned));
                        shared.len() - 1
                    };
                    held.borrow_mut().push(r.clone());
                    let end = WireEnd::SharedHost {
                        len: r.len(),
                        numa: r.numa(),
                        fd: index as u16,
                    };
                    return Ok((WireLoc::new(end, loc), true));
                }
                let desc = core.export_region(r)?;
                let md = core.region_md(r)?;
                if r.kind() == RegionKind::Device && md.is_empty() {
                    return Err(Error::Unsupported(
                        "device memory requires GPUDirect RDMA for network RemoteCopy".into(),
                    ));
                }
                held.borrow_mut().push(r.clone());
                Ok((WireLoc::new(WireEnd::Sender { desc, md }, loc), true))
            }
        }
    };
    let (mut fails, mut wire_ts, mut index) = (Vec::new(), Vec::new(), Vec::new());
    for (i, t) in transfers.iter().enumerate() {
        if let Source::Inline(b) = &t.src
            && b.len() > crate::INLINE_MAX
        {
            fails.push((
                i as u32,
                None,
                Error::invalid(format!(
                    "inline source of {} bytes exceeds {}",
                    b.len(),
                    crate::INLINE_MAX
                )),
            ));
            continue;
        }
        let fd_count = shared.borrow().len();
        let held_count = held.borrow().len();
        match split_ends(t.src.loc().map(&end), t.dsts.iter().map(&end)) {
            Ok((src, dsts)) => {
                let src = src
                    .map(WireSource::Loc)
                    .or_else(|| WireSource::plain(&t.src))
                    .expect("a source");
                wire_ts.push(WireTransfer { src, dsts });
                index.push(i as u32);
            }
            Err(e) => {
                // Do not send file descriptors of a rejected transfer.
                shared.borrow_mut().truncate(fd_count);
                held.borrow_mut().truncate(held_count);
                fails.push((i as u32, None, e));
            }
        }
    }
    let held = held.into_inner();
    if wire_ts.is_empty() {
        return done(fails);
    }
    if let Err(e) = ctl.admit() {
        fails.extend(index.iter().map(|&i| (i, None, e.clone())));
        return done(fails);
    }
    let deadline_us = ctl.deadline.map(|d| {
        d.saturating_duration_since(Instant::now())
            .as_micros()
            .min(u64::MAX as u128) as u64
    });
    let msg = Msg::Copy(CopyReq {
        transfers: wire_ts,
        deadline_us,
        prio: wire::prio_code(ctl.prio),
    });
    let dst_counts: Vec<_> = index
        .iter()
        .map(|&i| transfers[i as usize].dsts.len())
        .collect();
    let on_reply = move |r: Result<Vec<(u32, Option<u32>, Error)>>| {
        match r {
            Ok(f) => fails.extend(f.into_iter().map(|(j, d, e)| (index[j as usize], d, e))),
            Err(e) => fails.extend(index.iter().map(|&i| (i, None, e.clone()))),
        }
        done(fails)
    };
    let weak = Arc::downgrade(core);
    let name = peer.name().to_string();
    let guarded = transfers
        .iter()
        .any(|t| t.src.loc().is_some_and(|l| l.version.is_some()));
    let deadline = ctl.deadline;
    let copy = Arc::new(CopyState {
        ctl: ctl.clone(),
        exposed: AtomicBool::new(false),
        timer: Mutex::new(Some(0)),
    });
    let receipt = copy.clone();
    let req = conn.request_with_fds(
        &msg,
        shared
            .into_inner()
            .into_iter()
            .map(|(_, _, _, fd)| fd)
            .collect(),
        Some(copy.clone()),
        Box::new(move |r| {
            // A malformed completion cannot certify the transferred ranges.
            let r = match r {
                Ok(Reply::Copied { ref failures })
                    if failures.iter().any(|(j, dst, _)| {
                        dst_counts
                            .get(*j as usize)
                            .is_none_or(|&n| dst.is_some_and(|d| d as usize >= n))
                    }) =>
                {
                    Err(Error::Io("invalid failure index in copy reply".into()))
                }
                r => r,
            };
            // A lost response does not establish that the remote DMA stopped.
            // Refuse new use of the entire registration, including its slices.
            if !matches!(r, Ok(Reply::Copied { .. } | Reply::Err(_)))
                && receipt.exposed.load(Ordering::Acquire)
            {
                receipt.ctl.dma_unconfirmed.store(true, Ordering::Release);
                for region in &held {
                    if region.quarantine()
                        && let Some(core) = weak.upgrade()
                    {
                        metrics::add(&core.metrics.quarantined_regions, 1);
                    }
                }
            }
            if let Some(core) = weak.upgrade() {
                receipt.finish(&core.control.timer);
            }
            drop(held);
            if deadline.is_some_and(|d| Instant::now() >= d) && (!guarded || r.is_ok()) {
                return on_reply(Err(Error::TimedOut));
            }
            on_reply(match r {
                Ok(Reply::Copied { failures }) => Ok(failures
                    .into_iter()
                    .map(|(j, d, e)| (j, d, e.error(&name)))
                    .collect()),
                Ok(Reply::Err(e)) => Err(e.error(&name)),
                Ok(other) => Err(Error::Io(format!(
                    "{name}: unexpected answer to copy: {other:?}"
                ))),
                Err(e) => Err(e),
            });
        }),
    );
    if let Some(d) = deadline {
        let c = Arc::downgrade(&conn);
        copy.arm(
            &core.control.timer,
            d,
            Box::new(move || {
                if let Some(c) = c.upgrade() {
                    c.cancel_copy(req, Error::TimedOut);
                }
            }),
        );
    }
    let c = Arc::downgrade(&conn);
    ctl.on_cancel(Box::new(move || {
        if let Some(c) = c.upgrade() {
            c.cancel_copy(req, Error::Cancelled);
        }
    }));
}

/// Delivers a notification to `peer`, calling `done` once it is queued
/// there (or failed).
pub(crate) fn notify(
    core: &Arc<Core>,
    peer: &Peer,
    payload: Vec<u8>,
    ctl: &Ctl,
    done: Box<dyn FnOnce(Result<()>) + Send>,
) {
    let conn = match &peer.0.link {
        Link::Loopback(_) => return done(loopback::notify(core, peer, payload)),
        Link::Net(c) => c.clone(),
    };
    let once = Once::new(done);
    let timer_id = Arc::new(AtomicU64::new(0));
    let (on_reply, tid, weak, name) = (
        once.clone(),
        timer_id.clone(),
        Arc::downgrade(core),
        peer.name().to_string(),
    );
    let req = conn.request(
        &Msg::Notify { payload },
        Box::new(move |r| {
            let core = weak.upgrade();
            if let Some(core) = &core {
                core.control
                    .timer
                    .cancel(tid.swap(u64::MAX, Ordering::AcqRel));
            }
            on_reply.fire(match r {
                Ok(Reply::Ack) => {
                    if let Some(core) = &core {
                        metrics::add(&core.metrics.notifications_sent, 1);
                    }
                    Ok(())
                }
                Ok(Reply::Err(e)) => Err(e.error(&name)),
                Ok(other) => Err(Error::Io(format!(
                    "{name}: unexpected answer to notify: {other:?}"
                ))),
                Err(e) => Err(e),
            });
        }),
    );
    let weak = Arc::downgrade(&conn);
    ctl.on_cancel(Box::new(move || {
        if let Some(conn) = weak.upgrade() {
            let waiter = conn.pending.lock().remove(&req);
            if let Some(w) = waiter {
                (w.reply)(Err(Error::Cancelled));
            }
        }
    }));
    if let Some(d) = ctl.deadline {
        let t = core.control.timer.at(
            d,
            Box::new(move || {
                conn.pending.lock().remove(&req);
                once.fire(Err(Error::TimedOut));
            }),
        );
        if timer_id
            .compare_exchange(0, t, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            core.control.timer.cancel(t);
        }
    }
}

/// A callback run at most once, by whichever of several paths gets there
/// first (a reply, a deadline, a closed connection).
struct Once<T>(Mutex<Option<Callback<T>>>);

type Callback<T> = Box<dyn FnOnce(T) + Send>;

impl<T> Once<T> {
    fn new(f: Callback<T>) -> Arc<Once<T>> {
        Arc::new(Once(Mutex::new(Some(f))))
    }

    fn fire(&self, v: T) {
        let f = self.0.lock().take();
        if let Some(f) = f {
            f(v)
        }
    }
}

#[cfg(test)]
mod guarded_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Fabric, FabricConfig, HostOpts, Status, SubmitOpts};

    #[test]
    fn blocked_metadata_worker_leaves_hello_and_resolve_live() {
        let server = Fabric::new(FabricConfig {
            cuda: None,
            control: Some(ControlConfig {
                listen: Some("127.0.0.1:0".parse().unwrap()),
                ..Default::default()
            }),
            ..Default::default()
        })
        .unwrap();
        let addr = PeerAddr::Tcp(server.capabilities().control.unwrap());
        let client = Fabric::new(FabricConfig {
            cuda: None,
            ..Default::default()
        })
        .unwrap();
        let peer = client.connect(&addr).unwrap();
        let Link::Net(conn) = &peer.0.link else {
            unreachable!()
        };
        let (started, ready) = std::sync::mpsc::channel();
        let (release, wait) = std::sync::mpsc::channel();
        conn.defer_native(
            None,
            Box::new(move |r| {
                r.unwrap();
                started.send(()).unwrap();
                wait.recv_timeout(Duration::from_secs(5)).unwrap();
            }),
        );
        ready.recv_timeout(Duration::from_secs(2)).unwrap();
        let region = server.alloc_host(4096, HostOpts::default()).unwrap();
        let desc = server.export(&region).unwrap();
        client.import(&peer, &desc).unwrap();
        server
            .connect_timeout(&addr, Duration::from_secs(2))
            .unwrap();
        release.send(()).unwrap();
    }

    #[test]
    fn stalled_tcp_peer_cannot_block_submission_or_shutdown() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = PeerAddr::Tcp(listener.local_addr().unwrap());
        let (release, wait) = std::sync::mpsc::channel();
        let server = std::thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            let hello = frame::read(&mut sock).unwrap().unwrap();
            let reply = Reply::Hello(Hello {
                name: "stalled".into(),
                proto: PROTO,
                net: None,
            });
            frame::write(&mut sock, frame::REPLY, hello.id, &wire::encode(&reply)).unwrap();
            // Leave the receive window full until the client has shut down.
            wait.recv_timeout(Duration::from_secs(10)).unwrap();
        });
        let (done, finished) = std::sync::mpsc::channel();
        let client = std::thread::spawn(move || {
            let mut cfg = FabricConfig {
                cuda: None,
                ..Default::default()
            };
            cfg.staging.host_bytes_per_numa = cfg.staging.chunk_bytes;
            let limits = crate::FabricLimits {
                requests_per_peer: 2,
                shutdown_grace: Duration::from_millis(25),
                ..Default::default()
            };
            let f = Fabric::with_limits(cfg, limits).unwrap();
            let peer = f.connect(&addr).unwrap();
            let send = |size| {
                f.submit(
                    Batch::new(vec![Op::notify(peer.clone(), vec![1; size])]),
                    Default::default(),
                )
            };
            let blocked = send(8 << 20);
            let queued = send(16);
            let rejected = send(16).wait();
            assert!(matches!(rejected.failed[0].error, Error::NoSpace(_)));
            drop(f);
            for ticket in [blocked, queued] {
                assert_eq!(ticket.wait().status, Status::Cancelled);
            }
            done.send(()).unwrap();
        });
        finished.recv_timeout(Duration::from_secs(5)).unwrap();
        release.send(()).unwrap();
        client.join().unwrap();
        server.join().unwrap();
    }

    #[test]
    fn deadline_does_not_release_shared_memory_before_the_reply() {
        copy_deadline(true);
    }

    #[test]
    fn stalled_peer_quarantines_the_exposed_registration() {
        copy_deadline(false);
    }

    fn copy_deadline(reply_after_cancel: bool) {
        let path = std::env::temp_dir().join(format!(
            "keel-copy-{}-{reply_after_cancel}.sock",
            std::process::id()
        ));
        let (listener, _bound) = BoundPath::bind(path.clone()).unwrap();
        let (cancelled, observed) = std::sync::mpsc::channel();
        let (resume, wait) = std::sync::mpsc::channel();
        let timeout = Duration::from_secs(5);
        let server = std::thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            sock.set_read_timeout(Some(timeout)).unwrap();
            let hello = frame::read(&mut sock).unwrap().unwrap();
            let reply = Reply::Hello(Hello {
                name: "remote".into(),
                proto: PROTO,
                net: None,
            });
            frame::write(&mut sock, frame::REPLY, hello.id, &wire::encode(&reply)).unwrap();
            let copy = frame::read(&mut sock).unwrap().unwrap();
            assert_eq!(copy.flags, frame::FDS);
            let (_, fds) = fdpass::recv_fds(&sock, &mut [0]).unwrap();
            assert_eq!(fds.len(), 1);
            let cancel = frame::read(&mut sock).unwrap().unwrap();
            assert!(
                matches!(wire::decode(&cancel.body), Ok(Msg::Cancel { req }) if req == copy.id)
            );
            cancelled.send(()).unwrap();
            if reply_after_cancel {
                wait.recv_timeout(timeout).unwrap();
                frame::write(
                    &mut sock,
                    frame::REPLY,
                    copy.id,
                    &wire::encode(&Reply::Copied { failures: vec![] }),
                )
                .unwrap();
            } else {
                assert!(frame::read(&mut sock).unwrap().is_none());
            }
        });
        let ctrl = ControlConfig {
            timeout: Duration::from_millis(500),
            ..Default::default()
        };
        let mut cfg = FabricConfig {
            cuda: None,
            control: Some(ctrl),
            ..Default::default()
        };
        cfg.staging.host_bytes_per_numa = cfg.staging.chunk_bytes;
        let f = Fabric::new(cfg).unwrap();
        let peer = f.connect(&PeerAddr::Unix(path)).unwrap();
        let remote = RemoteRegion {
            peer: peer.clone(),
            desc: RegionDesc {
                segment_breaks: vec![],
                owner: "remote".into(),
                id: 1,
                kind: RegionKind::Host,
                len: 4096,
                addr: 4096,
                gpu: None,
                align: 1,
            },
        };
        let host = f
            .alloc_host(
                4096,
                HostOpts {
                    shareable: true,
                    ..Default::default()
                },
            )
            .unwrap();
        let view = host.slice(0, 256).unwrap();
        let copy = Transfer::new(Loc::span(remote, 0, 4096), Loc::span(&host, 0, 4096));
        let opts = SubmitOpts {
            deadline: Some(Instant::now() + Duration::from_millis(100)),
            ..Default::default()
        };
        let ticket = f.submit(Batch::new(vec![Op::remote_copy(peer, vec![copy])]), opts);
        observed.recv_timeout(timeout).unwrap();
        assert!(ticket.wait_timeout(Duration::from_millis(20)).is_none());
        if reply_after_cancel {
            resume.send(()).unwrap();
        }
        assert_eq!(
            ticket.wait_timeout(timeout).unwrap().status,
            Status::TimedOut
        );
        server.join().unwrap();
        assert_eq!(ticket.dma_unconfirmed(), !reply_after_cancel);
        assert_eq!(host.is_quarantined(), !reply_after_cancel);
        assert_eq!(view.is_quarantined(), !reply_after_cancel);
        let batch = Batch::new(vec![Op::moves(vec![Transfer::fill(
            7,
            Loc::span(view, 0, 256),
        )])]);
        let done = f.submit(batch, SubmitOpts::default()).wait();
        if reply_after_cancel {
            assert!(done.is_ok());
        } else {
            assert!(matches!(
                done.failed[0].error,
                Error::RegistrationInvalid(_)
            ));
            assert!(f.share_host(&host).is_err());
        }
    }

    #[test]
    fn concurrent_connect_deduplicates_into_single_flight_connection() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let accepted = Arc::new(AtomicUsize::new(0));
        let accepted_srv = accepted.clone();
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let (first_seen_tx, first_seen_rx) = std::sync::mpsc::channel::<()>();
        let server = std::thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            accepted_srv.fetch_add(1, Ordering::SeqCst);
            let hello = frame::read(&mut sock).unwrap().unwrap();
            let _ = first_seen_tx.send(());
            let _ = release_rx.recv_timeout(Duration::from_secs(5));
            let reply = Reply::Hello(Hello {
                name: "single-flight-peer".into(),
                proto: PROTO,
                net: None,
            });
            frame::write(&mut sock, frame::REPLY, hello.id, &wire::encode(&reply)).unwrap();
            // Keep socket open until the client fabric closes.
            let _ = frame::read(&mut sock);
        });

        let fabric = Arc::new(
            Fabric::new(FabricConfig {
                cuda: None,
                control: Some(ControlConfig {
                    timeout: Duration::from_secs(5),
                    ..Default::default()
                }),
                ..Default::default()
            })
            .unwrap(),
        );

        let peer_addr = PeerAddr::Tcp(addr);
        let mut handles = Vec::new();
        for i in 0..4 {
            let f = fabric.clone();
            let a = peer_addr.clone();
            handles.push(std::thread::spawn(move || {
                if i > 0 {
                    // Wait slightly so the leader is already inside the hello handshake.
                    std::thread::sleep(Duration::from_millis(20));
                }
                f.connect(&a)
            }));
        }
        first_seen_rx
            .recv_timeout(Duration::from_secs(3))
            .expect("leader hello arrived");
        std::thread::sleep(Duration::from_millis(80));
        let _ = release_tx.send(());

        let peers: Vec<_> = handles
            .into_iter()
            .map(|h| h.join().unwrap().unwrap())
            .collect();
        assert_eq!(accepted.load(Ordering::SeqCst), 1);
        for p in &peers {
            assert_eq!(p.name(), "single-flight-peer");
        }
        drop(peers);
        drop(fabric);
        server.join().unwrap();
    }

    #[test]
    fn connect_timeout_bounds_blackholed_handshake() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
        let server = std::thread::spawn(move || {
            let (_sock, _) = listener.accept().unwrap();
            // Accept TCP but never reply to Hello.
            let _ = done_rx.recv_timeout(Duration::from_secs(5));
        });

        let fabric = Fabric::new(FabricConfig {
            cuda: None,
            control: Some(ControlConfig {
                timeout: Duration::from_secs(20),
                ..Default::default()
            }),
            ..Default::default()
        })
        .unwrap();

        let started = Instant::now();
        let res = fabric.connect_timeout(&PeerAddr::Tcp(addr), Duration::from_millis(150));
        let elapsed = started.elapsed();
        assert!(matches!(res, Err(Error::PeerUnreachable(_))));
        assert!(
            elapsed < Duration::from_secs(2),
            "connect_timeout stalled for {elapsed:?}"
        );
        let _ = done_tx.send(());
        drop(fabric);
        server.join().unwrap();
    }
}
