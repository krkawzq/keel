//! Bounded CPU compiler sessions for pooled preprocessing.
//!
//! Each supervisor owns a single warmed process and one dispatch credit.
//! Concurrent requests for identical bytes share a single deadline and
//! immutable result. All process I/O runs on supervisors.

use crate::pool::PoolConfig;
use keel_engine_protocol::client::MemberProcess;
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, VecDeque},
    future::Future,
    io::{self, Read, Write},
    os::{fd::OwnedFd, unix::net::UnixStream},
    pin::Pin,
    process::{Command, Stdio},
    sync::{
        Arc, Condvar, Mutex, Weak,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        mpsc::{self, Receiver, SyncSender},
    },
    task::{Context, Poll, Waker},
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

/// A synchronous resource port used only on the compiler supervisor thread.
/// Return a scoped CPU permit, or None on shutdown, cancellation or expiry.
/// A supervisor and its child share one CPU slot while exchanging a frame.
pub trait CompilerHost: Send + Sync {
    /// Bind the supervisor and return the same mask for explicit child binding.
    /// Unpinned hosts may return None.
    fn bind_supervisor(&self) -> Result<Option<&[usize]>, String>;
    fn acquire(&self, deadline: Instant, cancelled: &dyn Fn() -> bool) -> Option<Box<dyn Send>>;
}

const MAX_DECLARATION: usize = 512 * 1024;
const MAX_PROGRAM: usize = 128 * 1024 * 1024;
const MAX_WAITERS: usize = 256;
const CHECK_INTERVAL: Duration = Duration::from_millis(100);
const MAX_BACKOFF: Duration = Duration::from_secs(10);

#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum CompileError {
    #[error("compiler rejected the declaration")]
    Rejected,
    #[error("compiler capacity exhausted")]
    Busy,
    #[error("compilation deadline exceeded")]
    Timeout,
    #[error("compiler session failed")]
    Failed,
}

const MAX_STAGED: u64 = 512 << 20;
const MAX_LIVE_KEYS: usize = 16_384;

#[derive(Default)]
struct Staging {
    used: AtomicU64,
    live: Mutex<HashMap<Key, Weak<Staged>>>,
}

/// Charge once per immutable result, across coalesced subscribers. A
/// supervisor may be ready for more work before publication has even begun.
pub(crate) struct Staged {
    pub(crate) bytes: Arc<[u8]>,
    staging: Arc<Staging>,
    key: Key,
}

impl Drop for Staged {
    fn drop(&mut self) {
        self.staging
            .used
            .fetch_sub(self.bytes.len() as u64, Ordering::AcqRel);
        // A new result may already own the key if this weak reference
        // became unupgradable before the destructor got the index lock.
        let mut live = self.staging.live.lock().unwrap();
        if live
            .get(&self.key)
            .is_some_and(|entry| std::ptr::eq(entry.as_ptr(), self))
        {
            live.remove(&self.key);
        }
    }
}

type Program = Result<Arc<Staged>, CompileError>;
type Key = [u8; 32];

#[derive(Default)]
struct Outcome {
    result: Option<Program>,
    next_id: u64,
    subscribers: usize,
    waiters: HashMap<u64, Option<Waker>>,
}

struct Flight {
    deadline: Instant,
    outcome: Mutex<Outcome>,
    available: Condvar,
    cancelled: AtomicBool,
}

impl Flight {
    fn subscribe(self: &Arc<Self>) -> Result<Subscription, CompileError> {
        let mut state = self.outcome.lock().unwrap();
        if state.waiters.len() >= MAX_WAITERS || self.cancelled.load(Ordering::Acquire) {
            return Err(CompileError::Busy);
        }
        let id = state.next_id;
        state.next_id += 1;
        state.subscribers += 1;
        state.waiters.insert(id, None);
        Ok(Subscription::Waiting(Waiter {
            flight: self.clone(),
            id,
        }))
    }

    fn complete(&self, result: Program) {
        let (waiters, unused) = {
            let mut state = self.outcome.lock().unwrap();
            let unused = if state.subscribers > 0 {
                state.result = Some(result);
                None
            } else {
                Some(result)
            };
            (std::mem::take(&mut state.waiters), unused)
        };
        self.available.notify_all();
        for waker in waiters.into_values().flatten() {
            waker.wake();
        }
        drop(unused);
    }
}

pub(crate) enum Subscription {
    Ready(Arc<Staged>),
    Waiting(Waiter),
}

pub(crate) struct Waiter {
    flight: Arc<Flight>,
    id: u64,
}

impl Subscription {
    pub(crate) fn wait(self) -> Program {
        let waiter = match self {
            Self::Ready(result) => return Ok(result),
            Self::Waiting(waiter) => waiter,
        };
        let mut state = waiter.flight.outcome.lock().unwrap();
        loop {
            if let Some(result) = &state.result {
                return result.clone();
            }
            let Some(left) = waiter
                .flight
                .deadline
                .checked_duration_since(Instant::now())
            else {
                return Err(CompileError::Timeout);
            };
            (state, _) = waiter.flight.available.wait_timeout(state, left).unwrap();
        }
    }
}

impl Future for Subscription {
    type Output = Program;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Program> {
        let waiter = match self.get_mut() {
            Self::Ready(result) => return Poll::Ready(Ok(result.clone())),
            Self::Waiting(waiter) => waiter,
        };
        let waker = cx.waker().clone();
        let mut state = waiter.flight.outcome.lock().unwrap();
        if let Some(result) = &state.result {
            return Poll::Ready(result.clone());
        }
        let old = state.waiters.get_mut(&waiter.id).unwrap().replace(waker);
        drop(state);
        drop(old);
        Poll::Pending
    }
}

impl Drop for Waiter {
    fn drop(&mut self) {
        // Release the cached program as soon as the last subscriber leaves so
        // staging memory and coalescing keys do not outlive callers while the
        // supervisor still holds its flight reference.
        let (old, released) = {
            let mut state = self.flight.outcome.lock().unwrap();
            let old = state.waiters.remove(&self.id);
            state.subscribers -= 1;
            let released = if state.subscribers == 0 {
                if state.result.is_none() {
                    self.flight.cancelled.store(true, Ordering::Release);
                }
                state.result.take()
            } else {
                None
            };
            (old, released)
        };
        drop(released);
        drop(old);
    }
}

struct Work {
    key: Key,
    declaration: Vec<u8>,
    flight: Arc<Flight>,
}

/// Per-pool gauges and cumulative counts. Completion counters refer to
/// compiler jobs, so coalesced subscribers do not inflate throughput.
#[derive(Debug, Default, Clone, Copy)]
pub struct CompilerStats {
    pub workers: usize,
    pub idle: usize,
    pub running: usize,
    pub queued: usize,
    pub recovering: usize,
    pub staged_bytes: u64,
    pub coalesced: u64,
    pub busy: u64,
    pub compiled: u64,
    pub rejected: u64,
    pub timed_out: u64,
    pub failed: u64,
    pub cancelled: u64,
    pub restart_attempts: u64,
}

#[derive(Default)]
struct Dispatch {
    idle: HashMap<usize, SyncSender<Work>>,
    flights: HashMap<Key, Arc<Flight>>,
    pending: VecDeque<Work>,
    counters: CompilerStats,
}

#[derive(Default)]
struct Shared {
    dispatch: Mutex<Dispatch>,
    stop: AtomicBool,
    staging: Arc<Staging>,
    waiting: AtomicUsize,
    host: Option<Arc<dyn CompilerHost>>,
}

pub struct CompilerPool {
    shared: Arc<Shared>,
    timeout: Duration,
    queue_depth: usize,
    workers: Vec<JoinHandle<()>>,
    published: bool,
}

impl CompilerPool {
    /// Start all helpers in parallel. No credit is visible to the host until
    /// every helper has acknowledged readiness within the startup budget.
    pub fn new(config: &PoolConfig) -> Result<Self, String> {
        Self::with_host(config, None)
    }

    /// Acquire CPU capacity on each launch and each distinct compilation.
    pub fn with_host(
        config: &PoolConfig,
        host: Option<Arc<dyn CompilerHost>>,
    ) -> Result<Self, String> {
        config.validate()?;
        let mut pool = Self {
            shared: Arc::new(Shared {
                host,
                ..Shared::default()
            }),
            timeout: Duration::from_millis(config.timeout_ms),
            queue_depth: config.queue_depth,
            workers: Vec::new(),
            published: false,
        };
        let deadline = Instant::now() + Duration::from_millis(config.startup_ms);
        let cancel = keel_engine_protocol::client::startup_cancel_token();
        let (tx, rx) = mpsc::channel();
        for id in 0..config.workers {
            let shared = pool.shared.clone();
            let ready = tx.clone();
            let config = config.clone();
            let worker = thread::Builder::new()
                .name(format!("keel-compile-{id}"))
                .spawn(move || supervise(id, &config, shared, deadline, ready))
                .map_err(|e| format!("spawn compiler supervisor: {e}"))?;
            pool.workers.push(worker);
        }
        drop(tx);
        for _ in &pool.workers {
            loop {
                if cancel
                    .as_ref()
                    .is_some_and(|flag| flag.load(Ordering::Acquire))
                {
                    return Err("compiler initialization cancelled".into());
                }
                let left = deadline.saturating_duration_since(Instant::now());
                if left.is_zero() {
                    return Err("compiler initialization timed out".into());
                }
                match rx.recv_timeout(left.min(CHECK_INTERVAL)) {
                    Ok(result) => {
                        result?;
                        break;
                    }
                    Err(mpsc::RecvTimeoutError::Timeout) => continue,
                    Err(e) => return Err(format!("compiler initialization failed: {e}")),
                }
            }
        }
        pool.published = true;
        Ok(pool)
    }

    pub fn stats(&self) -> CompilerStats {
        self.snapshot(&self.shared.dispatch.lock().unwrap())
    }

    /// Heartbeat sampling must never wait behind request admission.
    pub fn try_stats(&self) -> Option<CompilerStats> {
        let dispatch = self.shared.dispatch.try_lock().ok()?;
        Some(self.snapshot(&dispatch))
    }

    fn snapshot(&self, dispatch: &Dispatch) -> CompilerStats {
        let idle = dispatch.idle.len();
        let assigned = dispatch.flights.len() - dispatch.pending.len();
        let waiting = self.shared.waiting.load(Ordering::Acquire).min(assigned);
        CompilerStats {
            workers: self.workers.len(),
            idle,
            running: assigned - waiting,
            queued: dispatch.pending.len() + waiting,
            recovering: self.workers.len() - idle - assigned,
            staged_bytes: self.shared.staging.used.load(Ordering::Acquire),
            ..dispatch.counters
        }
    }

    /// Blocking entry point for a host with dedicated preprocessing threads.
    pub fn compile(&self, declaration: &[u8]) -> Result<Arc<[u8]>, CompileError> {
        self.compile_staged(declaration)
            .map(|result| result.bytes.clone())
    }

    pub(crate) fn compile_staged(&self, declaration: &[u8]) -> Program {
        self.submit(declaration)?.wait()
    }

    /// Submit eagerly on a preprocessing thread. The returned future only
    /// observes the shared result, so polling it never hashes declarations
    /// or touches the compiler socket. Dropping it removes its subscription.
    pub fn start_compile(
        &self,
        declaration: &[u8],
    ) -> impl Future<Output = Result<Arc<[u8]>, CompileError>> + Send + 'static + use<> {
        let result = self.start_staged(declaration);
        async move { result.await.map(|program| program.bytes.clone()) }
    }

    pub(crate) fn start_staged(
        &self,
        declaration: &[u8],
    ) -> impl Future<Output = Program> + Send + 'static + use<> {
        let subscription = self.submit(declaration);
        async move { subscription?.await }
    }

    fn submit(&self, declaration: &[u8]) -> Result<Subscription, CompileError> {
        if declaration.is_empty() || declaration.len() > MAX_DECLARATION {
            return Err(CompileError::Rejected);
        }
        self.submit_keyed(Sha256::digest(declaration).into(), declaration)
    }

    pub(crate) fn submit_keyed(
        &self,
        key: Key,
        declaration: &[u8],
    ) -> Result<Subscription, CompileError> {
        let mut dispatch = self.shared.dispatch.lock().unwrap();
        if let Some(flight) = dispatch.flights.get(&key) {
            let result = flight.subscribe();
            if result.is_ok() {
                dispatch.counters.coalesced += 1;
            } else {
                dispatch.counters.busy += 1;
            }
            return result;
        }
        {
            let mut live = self.shared.staging.live.lock().unwrap();
            if let Some(weak) = live.get(&key) {
                if let Some(result) = weak.upgrade() {
                    dispatch.counters.coalesced += 1;
                    return Ok(Subscription::Ready(result));
                }
                live.remove(&key);
            }
            // Reserve one index slot per new distinct key, including work in flight.
            if live.len() + dispatch.flights.len() >= MAX_LIVE_KEYS {
                dispatch.counters.busy += 1;
                return Err(CompileError::Busy);
            }
        }
        let idle = dispatch.idle.keys().next().copied();
        if idle.is_none()
            && (dispatch.pending.len() >= self.queue_depth
                || dispatch.flights.len() == dispatch.pending.len())
        {
            dispatch.counters.busy += 1;
            return Err(CompileError::Busy);
        }
        let flight = Arc::new(Flight {
            deadline: Instant::now() + self.timeout,
            outcome: Mutex::default(),
            available: Condvar::new(),
            cancelled: AtomicBool::new(false),
        });
        let waiter = flight.subscribe()?;
        let work = Work {
            key,
            declaration: declaration.to_vec(),
            flight: flight.clone(),
        };
        if let Some(id) = idle {
            dispatch
                .idle
                .remove(&id)
                .unwrap()
                .try_send(work)
                .map_err(|_| CompileError::Failed)?;
        } else {
            dispatch.pending.push_back(work);
        }
        dispatch.flights.insert(key, flight);
        Ok(waiter)
    }
}

impl Drop for CompilerPool {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        for worker in &self.workers {
            worker.thread().unpark();
        }
        // A failed constructor has no subscribers. A supervisor inside fork
        // or a host callback can only observe cancellation on return. It owns
        // its child and permit until then, independently of this handle.
        if !self.published {
            return;
        }
        for worker in self.workers.drain(..) {
            // A host executor may release the last pool handle inline
            // while processing a completion wake.
            if worker.thread().id() != thread::current().id() {
                let _ = worker.join();
            }
        }
    }
}

impl Dispatch {
    fn assign(&mut self, id: usize, tx: &SyncSender<Work>) {
        if let Some(next) = self.pending.pop_front() {
            // Only this lane's supervisor can return its dispatch credit.
            // The previous receive freed its single channel slot.
            tx.try_send(next)
                .expect("live supervisor owns an empty channel");
        } else {
            self.idle.insert(id, tx.clone());
        }
    }

    fn drain_pending(&mut self) -> VecDeque<Work> {
        let pending = std::mem::take(&mut self.pending);
        for work in &pending {
            self.flights.remove(&work.key);
            self.counters.failed += 1;
        }
        pending
    }
}

fn supervise(
    id: usize,
    config: &PoolConfig,
    shared: Arc<Shared>,
    deadline: Instant,
    ready: mpsc::Sender<Result<(), String>>,
) {
    let (tx, rx) = mpsc::sync_channel(1);
    let mut session = match Session::start(config, deadline, &shared) {
        Ok(s) => s,
        Err(e) => {
            let _ = ready.send(Err(format!("compiler worker {id} startup: {e}")));
            return;
        }
    };
    shared.dispatch.lock().unwrap().idle.insert(id, tx.clone());
    if ready.send(Ok(())).is_err() {
        return;
    }
    drop(ready);
    let mut backoff = CHECK_INTERVAL;
    loop {
        loop {
            let Some(work) = receive(id, &shared, &rx, &session) else {
                drop(session);
                break;
            };
            let (next, result) =
                session.execute(&work, &shared, config.cache_bytes.min(MAX_STAGED));
            let mut orphaned = VecDeque::new();
            {
                let mut dispatch = shared.dispatch.lock().unwrap();
                // Transfer ownership atomically with respect to admission.
                // A completed but unpublished program is shared even when
                // its original subscriber has not polled its future yet.
                if let Ok(staged) = &result {
                    shared
                        .staging
                        .live
                        .lock()
                        .unwrap()
                        .insert(work.key, Arc::downgrade(staged));
                }
                dispatch.flights.remove(&work.key);
                let counters = &mut dispatch.counters;
                match &result {
                    Ok(_) => counters.compiled += 1,
                    Err(CompileError::Rejected) => counters.rejected += 1,
                    Err(CompileError::Busy) => counters.busy += 1,
                    Err(CompileError::Timeout) => counters.timed_out += 1,
                    Err(_) if work.flight.cancelled.load(Ordering::Acquire) => {
                        counters.cancelled += 1;
                    }
                    Err(_) => counters.failed += 1,
                }
                if shared.stop.load(Ordering::Acquire)
                    || (next.is_none() && dispatch.flights.len() == dispatch.pending.len())
                {
                    // Never strand waiters behind a dead pool or a long restart.
                    orphaned = dispatch.drain_pending();
                } else if next.is_some() {
                    dispatch.assign(id, &tx);
                }
            }
            work.flight.complete(result);
            for pending in orphaned {
                pending.flight.complete(Err(CompileError::Failed));
            }
            let Some(ready) = next else { break };
            session = ready;
            backoff = CHECK_INTERVAL;
        }
        loop {
            if shared.stop.load(Ordering::Acquire) {
                return;
            }
            thread::park_timeout(backoff);
            if shared.stop.load(Ordering::Acquire) {
                return;
            }
            backoff = (backoff * 2).min(MAX_BACKOFF);
            let deadline = Instant::now() + Duration::from_millis(config.startup_ms);
            shared.dispatch.lock().unwrap().counters.restart_attempts += 1;
            if let Ok(next) = Session::start(config, deadline, &shared) {
                session = next;
                shared.dispatch.lock().unwrap().assign(id, &tx);
                break;
            }
        }
    }
}

fn receive(id: usize, shared: &Shared, rx: &Receiver<Work>, session: &Session) -> Option<Work> {
    while !shared.stop.load(Ordering::Acquire) {
        if let Ok(work) = rx.recv_timeout(CHECK_INTERVAL) {
            return Some(work);
        }
        if session.process.check().is_err() {
            // A submitter can consume our idle credit between recv_timeout
            // and the exit check. Resolve that request before replacing us.
            let mut dispatch = shared.dispatch.lock().unwrap();
            dispatch.idle.remove(&id);
            return rx.try_recv().ok();
        }
    }
    // Eager futures can outlive the pool. Resolve any request dispatched
    // before shutdown, including a job still waiting for this supervisor.
    rx.try_recv().ok()
}

struct Session {
    process: MemberProcess,
    io: UnixStream,
}

impl Session {
    fn start(config: &PoolConfig, deadline: Instant, shared: &Shared) -> Result<Self, String> {
        let budget = Budget {
            deadline,
            stop: &shared.stop,
            flight: None,
        };
        let cpus = match &shared.host {
            Some(host) => host.bind_supervisor()?,
            None => None,
        };
        // On a failed handshake, reap the process before returning its permit.
        let _permit = budget.acquire(shared).map_err(|e| e.to_string())?;
        let (io, remote) = UnixStream::pair().map_err(|e| e.to_string())?;
        let mut command = Command::new(&config.command[0]);
        command
            .args(&config.command[1..])
            .stdin(OwnedFd::from(
                remote.try_clone().map_err(|e| e.to_string())?,
            ))
            .stdout(OwnedFd::from(remote))
            // Native parser diagnostics may echo arbitrary user input.
            // The host exposes only bounded, typed outcomes.
            .stderr(Stdio::null())
            .env("CUDA_VISIBLE_DEVICES", "")
            .env("OMP_NUM_THREADS", "1")
            .env("OPENBLAS_NUM_THREADS", "1")
            .env("MKL_NUM_THREADS", "1")
            .env("TOKENIZERS_PARALLELISM", "false");
        limit_process(&mut command, config.process_bytes);
        budget.remaining().map_err(|e| e.to_string())?;
        let process = MemberProcess::spawn(command, cpus).map_err(|e| e.to_string())?;
        let mut session = Self { process, io };
        let mut magic = [0u8; 4];
        session
            .read(&mut magic, &budget)
            .map_err(|e| e.to_string())?;
        if &magic != b"KCP1" {
            return Err("invalid compiler handshake".into());
        }
        session.process.check().map_err(|e| e.to_string())?;
        budget.remaining().map_err(|e| e.to_string())?;
        Ok(session)
    }

    fn execute(mut self, work: &Work, shared: &Shared, capacity: u64) -> (Option<Self>, Program) {
        let budget = Budget {
            deadline: work.flight.deadline,
            stop: &shared.stop,
            flight: Some(&work.flight),
        };
        let _permit = match budget.acquire(shared) {
            Ok(permit) => permit,
            // No bytes reached the helper, so its frame state remains valid.
            Err(error) => return (Some(self), Err(error)),
        };
        let result = self.run(work, shared, capacity, &budget);
        if matches!(
            result,
            Ok(_) | Err(CompileError::Rejected | CompileError::Busy)
        ) {
            (Some(self), result)
        } else {
            // The old process may still be executing after a timeout or cancellation.
            drop(self);
            (None, result)
        }
    }

    fn run(&mut self, work: &Work, shared: &Shared, capacity: u64, budget: &Budget<'_>) -> Program {
        let mut header = (work.declaration.len() as u32).to_le_bytes();
        self.write(&header, budget)?;
        self.write(&work.declaration, budget)?;
        self.read(&mut header, budget)?;
        budget.remaining()?;
        let len = u32::from_le_bytes(header) as usize;
        if len == 0 {
            return Err(CompileError::Rejected);
        }
        if len > MAX_PROGRAM {
            return Err(CompileError::Failed);
        }
        let used = &shared.staging.used;
        if used
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                n.checked_add(len as u64).filter(|total| *total <= capacity)
            })
            .is_err()
        {
            // Preserve framing without allocating the discarded program or
            // restarting a warm lane. The original request deadline still applies.
            let mut scratch = [0; 16384];
            let mut left = len;
            while left != 0 {
                let n = left.min(scratch.len());
                self.read(&mut scratch[..n], budget)?;
                left -= n;
            }
            return Err(CompileError::Busy);
        }
        let mut program = Staged {
            bytes: std::iter::repeat_n(0, len).collect(),
            staging: shared.staging.clone(),
            key: work.key,
        };
        self.read(Arc::get_mut(&mut program.bytes).unwrap(), budget)?;
        budget.remaining()?;
        Ok(Arc::new(program))
    }

    fn write(&mut self, mut buf: &[u8], budget: &Budget<'_>) -> Result<(), CompileError> {
        while !buf.is_empty() {
            self.io
                .set_write_timeout(Some(budget.remaining()?))
                .map_err(|_| CompileError::Failed)?;
            let n = progress(self.io.write(buf))?;
            buf = &buf[n..];
        }
        Ok(())
    }

    fn read(&mut self, mut buf: &mut [u8], budget: &Budget<'_>) -> Result<(), CompileError> {
        while !buf.is_empty() {
            self.io
                .set_read_timeout(Some(budget.remaining()?))
                .map_err(|_| CompileError::Failed)?;
            let n = progress(self.io.read(buf))?;
            buf = &mut buf[n..];
        }
        Ok(())
    }
}

fn progress(result: io::Result<usize>) -> Result<usize, CompileError> {
    match result {
        Ok(0) => Err(CompileError::Failed),
        Ok(n) => Ok(n),
        Err(e)
            if matches!(
                e.kind(),
                io::ErrorKind::Interrupted | io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
            ) =>
        {
            Ok(0)
        }
        Err(_) => Err(CompileError::Failed),
    }
}

struct Budget<'a> {
    deadline: Instant,
    stop: &'a AtomicBool,
    flight: Option<&'a Flight>,
}

impl Budget<'_> {
    fn acquire(&self, shared: &Shared) -> Result<Option<Box<dyn Send>>, CompileError> {
        self.remaining()?;
        let Some(host) = &shared.host else {
            return Ok(None);
        };
        if self.flight.is_some() {
            shared.waiting.fetch_add(1, Ordering::AcqRel);
        }
        let permit = host.acquire(self.deadline, &|| self.remaining().is_err());
        if self.flight.is_some() {
            shared.waiting.fetch_sub(1, Ordering::AcqRel);
        }
        self.remaining()?;
        permit.map(Some).ok_or(CompileError::Failed)
    }

    fn remaining(&self) -> Result<Duration, CompileError> {
        if self.stop.load(Ordering::Acquire)
            || self
                .flight
                .is_some_and(|f| f.cancelled.load(Ordering::Acquire))
        {
            return Err(CompileError::Failed);
        }
        let left = self.deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(CompileError::Timeout);
        }
        Ok(left.min(CHECK_INTERVAL))
    }
}

#[allow(unsafe_code)]
fn limit_process(command: &mut Command, bytes: u64) {
    use std::os::unix::process::CommandExt;

    // SAFETY: after fork the child only uses setrlimit with stack values.
    // Disable core files because a compiler can hold private declarations.
    unsafe {
        command.pre_exec(move || {
            for (resource, cap) in [(libc::RLIMIT_CORE, 0), (libc::RLIMIT_AS, bytes)] {
                if resource == libc::RLIMIT_AS && cap == 0 {
                    continue;
                }
                let limit = libc::rlimit {
                    rlim_cur: cap,
                    rlim_max: cap,
                };
                if libc::setrlimit(resource, &limit) != 0 {
                    return Err(io::Error::last_os_error());
                }
            }
            Ok(())
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::task::Wake;

    // Each fixture declaration is one ASCII byte. Bash read skips the
    // three NULs in its length header, leaving the size and command.
    const HELPER: &str = r#"
        printf KCP1
        count=0
        while IFS= read -r -N 2 frame; do
            ((count+=1))
            case "${frame:1}" in
              r) printf '\0\0\0\0' ;;
              e) exit 1 ;;
              p) printf '\4\0\0\0ab'; exit 1 ;;
              x) printf '\377\377\377\377' ;;
              h) exec sleep 60 ;;
              s) sleep 0.3; printf '\1\0\0\0s' ;;
              t) printf '\100\0\0\0'; for i in {1..64}; do sleep 0.025; printf a; done ;;
              c) printf '\1\0\0\0%d' "$count" ;;
              *) printf '\1\0\0\0%s' "${frame:1}" ;;
            esac
        done
    "#;

    fn config(script: &str) -> PoolConfig {
        PoolConfig {
            command: vec![
                "/bin/bash".into(),
                "-c".into(),
                script.into(),
                "--ready".into(),
            ],
            workers: 1,
            queue_depth: 0,
            timeout_ms: 2_000,
            startup_ms: 5_000,
            cache_bytes: 256 << 20,
            retention_ms: 600_000,
            ..Default::default()
        }
    }

    fn await_idle(pool: &CompilerPool) {
        let deadline = Instant::now() + Duration::from_secs(4);
        loop {
            {
                let state = pool.shared.dispatch.lock().unwrap();
                if state.idle.len() == pool.workers.len() && state.flights.is_empty() {
                    return;
                }
            }
            assert!(Instant::now() < deadline, "capacity did not recover");
            thread::sleep(Duration::from_millis(10));
        }
    }

    #[test]
    fn heartbeat_skips_a_busy_dispatcher() {
        let pool = CompilerPool::new(&config(HELPER)).unwrap();
        let dispatch = pool.shared.dispatch.lock().unwrap();
        assert!(pool.try_stats().is_none());
        drop(dispatch);
        assert_eq!(pool.try_stats().unwrap().idle, 1);
    }

    #[test]
    fn startup_requires_ready_and_honors_deadline() {
        for script in ["printf BADC; exec sleep 60", "printf KCP; exit 1"] {
            assert!(CompilerPool::new(&config(script)).is_err());
        }
        let mut cfg = config("exec sleep 60");
        cfg.startup_ms = 250;
        let start = Instant::now();
        assert!(CompilerPool::new(&cfg).is_err());
        assert!(start.elapsed() < Duration::from_secs(4));
    }

    #[test]
    fn startup_timeout_releases_caller_while_a_supervisor_is_blocked() {
        struct BlockedHost(Mutex<Receiver<()>>, mpsc::Sender<()>);
        impl CompilerHost for BlockedHost {
            fn bind_supervisor(&self) -> Result<Option<&[usize]>, String> {
                self.0
                    .lock()
                    .unwrap()
                    .recv_timeout(Duration::from_secs(5))
                    .unwrap();
                Ok(None)
            }
            fn acquire(&self, _: Instant, _: &dyn Fn() -> bool) -> Option<Box<dyn Send>> {
                panic!("cancelled startup must not acquire a permit")
            }
        }
        impl Drop for BlockedHost {
            fn drop(&mut self) {
                let _ = self.1.send(());
            }
        }
        let (release, blocked) = mpsc::channel();
        let (done, stopped) = mpsc::channel();
        let mut cfg = config(HELPER);
        cfg.startup_ms = 150;
        let host = Arc::new(BlockedHost(Mutex::new(blocked), done));
        let start = Instant::now();
        let result = CompilerPool::with_host(&cfg, Some(host));
        assert!(result.is_err());
        assert!(start.elapsed() < Duration::from_secs(2));
        release.send(()).unwrap();
        stopped.recv_timeout(Duration::from_secs(2)).unwrap();
    }

    #[test]
    fn peer_rejection_is_local_and_does_not_reset_warm_session() {
        let pool = CompilerPool::new(&config(HELPER)).unwrap();
        assert_eq!(pool.compile(b""), Err(CompileError::Rejected));
        assert_eq!(
            pool.compile(&vec![0; MAX_DECLARATION + 1]),
            Err(CompileError::Rejected)
        );
        assert_eq!(pool.compile(b"r"), Err(CompileError::Rejected));
        assert_eq!(&*pool.compile(b"c").unwrap(), b"2");
        assert_eq!(&*pool.compile(b"c").unwrap(), b"3");
    }

    #[test]
    fn broken_session_resets_without_replaying_a_bad_declaration() {
        let pool = CompilerPool::new(&config(HELPER)).unwrap();
        for declaration in [b"e", b"p", b"x"] {
            assert_eq!(pool.compile(declaration), Err(CompileError::Failed));
            assert_eq!(pool.stats().staged_bytes, 0);
            await_idle(&pool);
            assert_eq!(&*pool.compile(b"c").unwrap(), b"1");
        }
        let stats = pool.stats();
        assert_eq!(stats.failed, 3);
        assert_eq!(stats.compiled, 3);
        assert_eq!(stats.restart_attempts, 3);
    }

    #[test]
    fn one_absolute_budget_covers_partial_reads_and_blocked_writes() {
        for (script, declaration) in [
            (HELPER, b"t".to_vec()),
            ("printf KCP1; exec sleep 60", vec![b'Z'; MAX_DECLARATION]),
        ] {
            let mut cfg = config(script);
            cfg.timeout_ms = 250;
            let pool = CompilerPool::new(&cfg).unwrap();
            let start = Instant::now();
            assert_eq!(pool.compile(&declaration), Err(CompileError::Timeout));
            assert!(start.elapsed() < Duration::from_secs(4));
            await_idle(&pool);
        }
    }

    #[test]
    fn full_duplex_handles_large_frames_and_applies_process_limits() {
        let mut cfg = config(
            r#"
            [[ $(ulimit -v) == 1048576 && $(ulimit -c) == 0 ]] || exit 1
            printf KCP1
            head -c 524292 >/dev/null
            printf '\0\0\40\0'
            head -c 2097152 /dev/zero
            exec sleep 60
        "#,
        );
        cfg.process_bytes = 1 << 30;
        let pool = CompilerPool::new(&cfg).unwrap();
        let bytes = pool.compile(&vec![7; MAX_DECLARATION]).unwrap();
        assert_eq!(bytes.len(), 2 << 20);
        assert!(bytes.iter().all(|b| *b == 0));
    }

    #[test]
    fn oversized_staging_drains_the_whole_frame_and_recovers() {
        let mut cfg = config(
            r#"
            printf KCP1
            head -c 5 >/dev/null
            printf '\0\0\40\0'
            head -c 2097152 /dev/zero
            head -c 5 >/dev/null
            printf '\4\0\0\0good'
            exec sleep 60
        "#,
        );
        cfg.cache_bytes = 1024;
        let pool = CompilerPool::new(&cfg).unwrap();
        assert_eq!(pool.compile(b"a"), Err(CompileError::Busy));
        assert_eq!(&*pool.compile(b"b").unwrap(), b"good");
        let stats = pool.stats();
        assert_eq!(stats.busy, 1);
        assert_eq!(stats.restart_attempts, 0);
        assert_eq!(stats.compiled, 1);
    }

    #[test]
    fn unpolled_result_holds_credit_and_busy_replies_leave_the_session_aligned() {
        let mut cfg = config(HELPER);
        cfg.cache_bytes = 1;
        let pool = CompilerPool::new(&cfg).unwrap();
        let held = pool.start_compile(b"a");
        await_idle(&pool);
        assert_eq!(pool.compile(b"b"), Err(CompileError::Busy));
        assert_eq!(pool.stats().restart_attempts, 0);
        drop(held);
        assert_eq!(&*pool.compile(b"c").unwrap(), b"3");
    }

    #[test]
    fn publication_slots_share_credit_until_the_final_owner_drops() {
        let mut cfg = config(HELPER);
        cfg.cache_bytes = 1;
        let pool = CompilerPool::new(&cfg).unwrap();
        let one = pool.submit(b"s").unwrap();
        let two = pool.submit(b"s").unwrap();
        let result = one.wait().unwrap();
        assert_eq!(pool.stats().staged_bytes, 1);
        let also = two.wait().unwrap();
        assert!(Arc::ptr_eq(&result, &also));
        drop(result);
        assert_eq!(pool.compile(b"a"), Err(CompileError::Busy));
        drop(also);
        assert_eq!(pool.stats().staged_bytes, 0);
        assert_eq!(&*pool.compile(b"b").unwrap(), b"b");
    }

    #[test]
    fn staged_results_are_local_and_last_cancellation_releases_the_index() {
        let first = CompilerPool::new(&config(HELPER)).unwrap();
        let other = CompilerPool::new(&config(HELPER)).unwrap();
        let unpolled = first.start_compile(b"c");
        await_idle(&first);
        let held = first.compile_staged(b"c").unwrap();
        assert_eq!(&*held.bytes, b"1");
        assert_eq!(first.stats().coalesced, 1);
        drop(unpolled);
        let queued = first.start_compile(b"c");
        drop(held);
        assert_eq!(first.stats().staged_bytes, 1);
        assert_eq!(&*other.compile(b"c").unwrap(), b"1");
        assert_eq!(other.stats().compiled, 1);
        drop(queued);
        assert!(first.shared.staging.live.lock().unwrap().is_empty());
        assert_eq!(first.stats().staged_bytes, 0);
        assert_eq!(&*first.compile(b"c").unwrap(), b"2");
        for _ in 0..2 {
            assert_eq!(first.compile(b"r"), Err(CompileError::Rejected));
        }
        assert_eq!(first.stats().rejected, 2);
        assert!(first.shared.staging.live.lock().unwrap().is_empty());
    }

    #[test]
    fn queued_keys_share_deadlines_and_do_not_displace_live_work() {
        let mut cfg = config(HELPER);
        cfg.queue_depth = 2;
        let pool = CompilerPool::new(&cfg).unwrap();
        let first = pool.submit(b"s").unwrap();
        let later = pool.submit(b"a").unwrap();
        let same = pool.submit(b"a").unwrap();
        drop(pool.submit(b"b").unwrap());
        assert!(matches!(pool.submit(b"n"), Err(CompileError::Busy)));
        assert_eq!((pool.stats().queued, pool.stats().running), (2, 1));
        first.wait().unwrap();
        assert!(Arc::ptr_eq(&later.wait().unwrap(), &same.wait().unwrap()));
        await_idle(&pool);
        assert_eq!((pool.stats().queued, pool.stats().cancelled), (0, 1));
        assert_eq!(&*pool.compile(b"c").unwrap(), b"3");
    }

    #[test]
    fn blocked_lane_fails_queued_callers_without_waiting_for_recovery() {
        let mut cfg = config(HELPER);
        cfg.queue_depth = 2;
        cfg.timeout_ms = 200;
        let pool = CompilerPool::new(&cfg).unwrap();
        let first = pool.submit(b"h").unwrap();
        let waiting = pool.submit(b"x").unwrap();
        assert!(matches!(first.wait(), Err(CompileError::Timeout)));
        assert!(matches!(
            waiting.wait(),
            Err(CompileError::Failed | CompileError::Timeout)
        ));
        await_idle(&pool);
        assert_eq!(pool.stats().queued, 0);
        assert_eq!(&*pool.compile(b"a").unwrap(), b"a");
    }

    #[test]
    fn many_waiters_share_bytes_and_new_keys_get_immediate_backpressure() {
        let pool = CompilerPool::new(&config(HELPER)).unwrap();
        let mut waits: Vec<_> = (0..MAX_WAITERS)
            .map(|_| pool.submit(b"s").unwrap())
            .collect();
        assert!(matches!(pool.submit(b"s"), Err(CompileError::Busy)));
        assert!(matches!(pool.submit(b"n"), Err(CompileError::Busy)));
        waits.truncate(MAX_WAITERS / 2);
        let shared = pool.compile(b"s").unwrap();
        assert_eq!(&*shared, b"s");
        for wait in waits {
            assert!(Arc::ptr_eq(&shared, &wait.wait().unwrap().bytes));
        }
        let stats = pool.stats();
        assert_eq!(stats.coalesced, MAX_WAITERS as u64);
        assert_eq!(stats.busy, 2);
        assert_eq!(stats.compiled, 1);
        assert_eq!(&*pool.compile(b"c").unwrap(), b"2");
    }

    #[test]
    fn last_subscriber_cancels_blocked_session_without_stalling_healthy_peer() {
        let mut cfg = config(HELPER);
        cfg.workers = 2;
        cfg.timeout_ms = 30_000;
        let pool = CompilerPool::new(&cfg).unwrap();
        let mut blocked = Box::pin(pool.start_compile(b"h"));
        let mut cx = Context::from_waker(Waker::noop());
        assert!(blocked.as_mut().poll(&mut cx).is_pending());
        let another = pool.submit(b"h").unwrap();
        drop(blocked);
        assert_eq!(&*pool.compile(b"a").unwrap(), b"a");
        assert_eq!(pool.shared.dispatch.lock().unwrap().flights.len(), 1);
        drop(another);
        await_idle(&pool);
        assert_eq!(&*pool.compile(b"b").unwrap(), b"b");
    }

    struct Notifier(mpsc::Sender<()>);
    impl Wake for Notifier {
        fn wake(self: Arc<Self>) {
            let _ = self.0.send(());
        }
    }

    #[test]
    fn async_subscribers_are_woken_and_timeout_is_shared() {
        let mut cfg = config(HELPER);
        cfg.timeout_ms = 400;
        let pool = CompilerPool::new(&cfg).unwrap();
        let (tx, rx) = mpsc::channel();
        let waker = Waker::from(Arc::new(Notifier(tx)));
        let mut cx = Context::from_waker(&waker);
        let mut first = Box::pin(pool.start_compile(b"h"));
        let mut second = Box::pin(pool.start_compile(b"h"));
        assert!(first.as_mut().poll(&mut cx).is_pending());
        assert!(second.as_mut().poll(&mut cx).is_pending());
        for _ in 0..2 {
            rx.recv_timeout(Duration::from_secs(4)).unwrap();
        }
        assert_eq!(
            first.as_mut().poll(&mut cx),
            Poll::Ready(Err(CompileError::Timeout))
        );
        assert_eq!(
            second.as_mut().poll(&mut cx),
            Poll::Ready(Err(CompileError::Timeout))
        );
        await_idle(&pool);
        assert_eq!(&*pool.compile(b"c").unwrap(), b"1");
    }

    #[test]
    fn shutdown_resolves_unpolled_work_even_when_queued() {
        let mut cfg = config(HELPER);
        cfg.timeout_ms = 30_000;
        let pool = CompilerPool::new(&cfg).unwrap();
        let mut response = Box::pin(pool.start_compile(b"h"));
        assert_eq!(pool.stats().running, 1);
        drop(pool);
        let mut cx = Context::from_waker(Waker::noop());
        assert_eq!(
            response.as_mut().poll(&mut cx),
            Poll::Ready(Err(CompileError::Failed))
        );
    }

    #[test]
    fn concurrent_distinct_jobs_keep_replies_and_credits_isolated() {
        let mut cfg = config(HELPER);
        cfg.workers = 4;
        let pool = CompilerPool::new(&cfg).unwrap();
        let barrier = std::sync::Barrier::new(cfg.workers);
        thread::scope(|scope| {
            for byte in b"ABCD" {
                let pool = &pool;
                let barrier = &barrier;
                scope.spawn(move || {
                    let declaration = [*byte];
                    barrier.wait();
                    for _ in 0..512 {
                        assert_eq!(&*pool.compile(&declaration).unwrap(), &declaration);
                    }
                });
            }
        });
        let stats = pool.stats();
        assert_eq!(stats.compiled, 2048);
        assert_eq!((stats.idle, stats.running, stats.busy), (4, 0, 0));
    }

    #[test]
    fn cancellation_churn_keeps_inflight_memory_bounded() {
        let mut cfg = config(HELPER);
        cfg.timeout_ms = 30_000;
        let pool = CompilerPool::new(&cfg).unwrap();
        let anchor = pool.submit(b"h").unwrap();
        for _ in 0..32_768 {
            drop(pool.submit(b"h").unwrap());
            assert!(matches!(pool.submit(b"k"), Err(CompileError::Busy)));
        }
        let Subscription::Waiting(ref waiter) = anchor else {
            panic!("expected blocked helper")
        };
        assert_eq!(waiter.flight.outcome.lock().unwrap().waiters.len(), 1);
        let stats = pool.stats();
        assert_eq!(stats.coalesced, 32_768);
        assert_eq!(stats.busy, 32_768);
        assert_eq!((stats.idle, stats.running, stats.recovering), (0, 1, 0));
        drop(anchor);
        await_idle(&pool);
        let stats = pool.stats();
        assert_eq!(stats.cancelled, 1);
        assert_eq!((stats.idle, stats.running, stats.recovering), (1, 0, 0));
    }
}
