//! One progress owner per NIC, with a distinct RC queue per connection.
//! New work may be cancelled up to the first doorbell. Posted work retains
//! its gate until the CQ confirms completion or destruction fences the QP.
use super::{REPAIR_AFTER, io};
use crate::control::Conn;
use crate::wire::{Msg, Reply};
use keel_rdma::{Piece, Port, Queue};
use std::hash::{BuildHasher, RandomState};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, TryRecvError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex, MutexGuard};

use crate::backend::Step;
use crate::backend::cuda::GpuGate;
use crate::metrics::{self, Meter, Metrics, PathKind};
use crate::qos::Limiter;
use crate::queue::PrioQueue;
use crate::threads::{Threads, spin_until};
use crate::{Error, Result};

/// How often a busy rail looks for queued parts that were cancelled or
/// whose deadline passed.
const EXPIRY_SCAN: Duration = Duration::from_millis(1);
/// A hint for new submissions, independent of the hard setup and CQ timeouts.
const SLOW_AFTER: Duration = Duration::from_millis(25);

/// Equal jitter keeps the first repair within REPAIR_AFTER, and spreads
/// repeated probes across connections that lost connectivity together.
fn probe_delay(failures: u32, sample: u64) -> Duration {
    let ceiling = REPAIR_AFTER * (1 << failures.saturating_sub(1).min(3));
    let half = ceiling / 2;
    half + Duration::from_nanos(sample % (half.as_nanos() as u64 + 1))
}

pub(super) struct Job {
    pub step: Step,
    pub pair: Arc<Pair>,
    pub generation: u64,
    pub order: u64,
    pub read: bool,
    pub plan: Vec<Piece>,
    pub conn: Arc<Conn>,
    pub gpu: Option<Arc<GpuGate>>,
}
impl Job {
    fn bytes(&self) -> u64 {
        self.step.len
    }

    /// Whether the request may be posted now.
    fn check_registration(&self) -> Result<()> {
        // A queued step can outlive its remote registration.
        let remote = if self.read {
            &self.step.src
        } else {
            &self.step.dst
        };
        if let crate::backend::Side::Remote(rr, _) = remote
            && let crate::region::Link::Net(conn) = &rr.peer.0.link
        {
            conn.check(rr.desc.id)?;
        }
        Ok(())
    }

    fn admissible(&self) -> Result<()> {
        self.check_registration()?;
        if !self.pair.current(self.generation) {
            return Err(Error::Io("retired RDMA generation".into()));
        }
        Ok(())
    }

    fn ready(&self) -> Result<bool> {
        self.admissible()?;
        self.gpu.as_ref().map_or(Ok(true), |g| g.reached())
    }
}

struct Opening {
    req: u64,
    response: Receiver<Result<Reply>>,
    start: Instant,
}

#[derive(Default)]
struct State {
    queue: Option<Queue>,
    opening: Option<Opening>,
    failures: u32,
    disconnected: bool,
    unfenced: bool,
}
pub(super) struct Pair {
    pub target: usize,
    // The submitter must never wait on a provider call while choosing a rail.
    epoch: Instant,
    eligible_ns: AtomicU64,
    generation: AtomicU64,
    /// The rail thread owns slot accounting. Submitters only sample the
    /// progress timestamp, never the lock that protects provider calls.
    occupied: AtomicUsize,
    proven: AtomicBool,
    progress_ns: AtomicU64,
    state: Mutex<State>,
}
impl Pair {
    pub fn new(target: usize) -> Self {
        Self {
            target,
            epoch: Instant::now(),
            eligible_ns: AtomicU64::new(0),
            generation: AtomicU64::new(0),
            occupied: AtomicUsize::new(0),
            proven: AtomicBool::new(false),
            progress_ns: AtomicU64::new(0),
            state: Mutex::default(),
        }
    }
    fn has_slot(&self, limit: usize) -> bool {
        // One job drives the shared handshake and the first data receipt.
        // A warmed connection leaves room for another peer during a CQ stall.
        let max = if self.proven.load(Ordering::Relaxed) {
            limit.saturating_sub(1).max(1)
        } else {
            1
        };
        self.occupied.load(Ordering::Relaxed) < max
    }

    fn enter(&self) {
        if self.occupied.fetch_add(1, Ordering::Relaxed) == 0 {
            self.touch();
        }
    }

    fn touch(&self) {
        self.progress_ns.store(
            (self.epoch.elapsed().as_nanos() as u64).max(1),
            Ordering::Relaxed,
        );
    }

    fn leave(&self) {
        if self.occupied.fetch_sub(1, Ordering::Relaxed) == 1 {
            self.progress_ns.store(0, Ordering::Relaxed);
        }
    }

    pub(super) fn slow(&self, now: Instant) -> bool {
        let since = self.progress_ns.load(Ordering::Relaxed);
        since != 0
            && now.saturating_duration_since(self.epoch).as_nanos()
                >= u128::from(since) + SLOW_AFTER.as_nanos()
    }

    pub(super) fn proven(&self) -> bool {
        self.proven.load(Ordering::Relaxed)
    }

    pub fn available(&self) -> bool {
        match self.eligible_ns.load(Ordering::Acquire) {
            0 => true,
            u64::MAX => false,
            ns => self.epoch.elapsed().as_nanos() >= u128::from(ns),
        }
    }
    // Snapshot before queuing. A job delayed by priority, QoS or a GPU event
    // must never migrate onto a repaired QP.
    pub fn admit_generation(&self) -> Result<u64> {
        let generation = self.generation.load(Ordering::Acquire);
        self.available()
            .then_some(generation)
            .ok_or_else(|| Error::Io("RDMA queue retired during admission".into()))
    }
    fn current(&self, generation: u64) -> bool {
        generation == self.generation.load(Ordering::Acquire) && self.available()
    }
    fn fail(&self, state: &mut State) -> Option<Duration> {
        self.eligible_ns.store(u64::MAX, Ordering::Release);
        self.generation.fetch_add(1, Ordering::AcqRel);
        self.proven.store(false, Ordering::Relaxed);
        state.failures = state.failures.saturating_add(1);
        state.fence();
        if state.unfenced {
            return None;
        }
        let delay = probe_delay(state.failures, RandomState::new().hash_one(self.target));
        self.defer_until(Instant::now() + delay);
        Some(delay)
    }
    fn defer_until(&self, deadline: Instant) {
        self.eligible_ns.store(
            deadline
                .duration_since(self.epoch)
                .as_nanos()
                .try_into()
                .unwrap_or(u64::MAX),
            Ordering::Release,
        );
    }
    fn recovered(&self) -> bool {
        self.eligible_ns.swap(0, Ordering::AcqRel) != 0
    }
    /// Returns true when this connection is known to be DMA idle.
    pub fn disconnect(&self) -> bool {
        let mut state = self.state.lock();
        self.eligible_ns.store(u64::MAX, Ordering::Release);
        state.disconnected = true;
        state.fence();
        !state.unfenced
    }
}
impl State {
    fn fence(&mut self) {
        self.opening = None;
        if let Some(mut q) = self.queue.take()
            && q.close().is_err()
        {
            self.unfenced = true;
            std::mem::forget(q);
        }
    }
    fn ensure_connected(&mut self, port: &Arc<Port>, rail: &Rail, job: &Job) -> Result<bool> {
        if self.queue.is_none() {
            let q = port.queue().map_err(io)?;
            let (tx, response) = std::sync::mpsc::channel();
            let req = job.conn.request(
                &Msg::OpenRail {
                    source: rail.index as u32,
                    target: job.pair.target as u32,
                    address: q.address(),
                },
                Box::new(move |r| drop(tx.send(r))),
            );
            self.opening = Some(Opening {
                req,
                response,
                start: Instant::now(),
            });
            self.queue = Some(q);
        }
        if let Some(opening) = &self.opening {
            let reply = match opening.response.try_recv() {
                Ok(r) => r?,
                Err(TryRecvError::Empty) if opening.start.elapsed() < Duration::from_secs(5) => {
                    return Ok(false);
                }
                Err(_) => {
                    job.conn.abandon(opening.req);
                    return Err(Error::PeerUnreachable("RDMA handshake timed out".into()));
                }
            };
            match reply {
                Reply::RailReady(address) => {
                    self.queue.as_mut().unwrap().connect(address).map_err(io)?
                }
                Reply::Err(e) => return Err(e.error(job.conn.name())),
                _ => return Err(Error::invalid("unexpected RDMA handshake reply")),
            }
            self.opening = None;
            job.pair.touch();
        }
        Ok(true)
    }
}

/// Cancellation is sticky across polls. A posted prefix still owns memory
/// until its actual token completes, even if other jobs send on the same QP.
fn drain_prefix(
    stopped: &mut Option<Error>,
    token: u64,
    completed: u64,
    admit: impl FnOnce() -> Result<()>,
) -> Option<bool> {
    if stopped.is_none() {
        *stopped = admit().err();
    }
    stopped.as_ref().map(|_| completed >= token)
}

struct Active {
    job: Job,
    sent: usize,
    token: u64,
    // The first post can fail after the provider accepted a prefix.
    may_dma: bool,
    stopped: Option<Error>,
    #[cfg(feature = "rdma-mock")]
    pending: Option<super::mock::Pending>,
}
impl Active {
    fn advance(&mut self, rail: &Rail) -> Result<bool> {
        let pair = self.job.pair.clone();
        let mut state = pair.state.lock();
        let result = if state.disconnected {
            Err(Error::PeerUnreachable(self.job.conn.name().to_string()))
        } else if !pair.current(self.job.generation) || state.unfenced {
            Err(Error::Io(format!("{} queue retired", rail.nic)))
        } else {
            let result = self.progress(rail, &mut state);
            if matches!(result, Ok(true)) && self.stopped.is_none() {
                pair.touch();
                pair.proven.store(true, Ordering::Relaxed);
                if state.failures != 0 {
                    state.failures = 0;
                    pair.recovered();
                    keel_observability::Event::new("transport", "transport.rail_repair")
                        .text("peer", self.job.conn.name())
                        .text("rail", &rail.nic)
                        .flag("restored", true)
                        .emit();
                }
            }
            if let Err(e) = &result {
                if let Some(o) = &state.opening {
                    self.job.conn.abandon(o.req);
                }
                let delay = pair.fail(&mut state);
                let mut event =
                    keel_observability::Event::new("transport", "transport.rail_failed")
                        .text("peer", self.job.conn.name())
                        .text("rail", &rail.nic)
                        .num("failures", u64::from(state.failures))
                        .text("error", &e.to_string());
                if let Some(delay) = delay {
                    event = event.num("retry_after_ms", delay.as_millis() as u64);
                }
                event.warn().emit();
            }
            result
        };
        let unfenced = state.unfenced;
        drop(state);
        // A quarantine can wake staging waiters and synchronously submit
        // follow-up work. Never run that callback under the pair lock.
        // An error may retire several in-flight writes in this generation.
        // Only an observed completion proves remote retirement. Invalidate
        // the connection before the server can issue a Copied receipt.
        if result.is_err() && self.may_dma && !self.job.read {
            self.job.step.gate.unconfirmed_write();
            self.job.conn.close();
        }
        if unfenced {
            rail.retire("QP destruction failed");
            // A Copied reply, even with failures, certifies remote reuse.
            // Closing the connection first makes the sender quarantine it.
            self.job.conn.close();
            if self.may_dma {
                if let Some(piece) = self.job.plan.first() {
                    self.job.step.gate.quarantine(piece.local_address());
                }
                std::mem::forget(self.job.step.gate.clone());
            }
        }
        result
    }
    fn progress(&mut self, rail: &Rail, state: &mut State) -> Result<bool> {
        #[cfg(all(test, feature = "rdma-mock"))]
        if rail.port.is_none() && rail.fail_fence.swap(false, Ordering::AcqRel) {
            self.may_dma = true;
            state.unfenced = true;
            return Err(Error::Io(
                "partial post with unconfirmed QP teardown".into(),
            ));
        }
        #[cfg(all(test, feature = "rdma-mock"))]
        if rail.port.is_none() && rail.fail_write.swap(false, Ordering::AcqRel) {
            self.may_dma = true;
            return Err(Error::Io("write completion lost".into()));
        }
        if rail.inject.swap(false, Ordering::AcqRel) {
            return Err(Error::Io("injected rail failure".into()));
        }
        let Some(port) = &rail.port else {
            #[cfg(feature = "rdma-mock")]
            {
                if self.pending.is_none() {
                    self.pending = Some(super::mock::start(&self.job)?);
                    self.sent = self.job.plan.len();
                }
                return super::mock::poll(&self.job, self.pending.as_ref().unwrap());
            }
            #[cfg(not(feature = "rdma-mock"))]
            return Err(Error::Unsupported("no verbs port".into()));
        };
        if !state.ensure_connected(port, rail, &self.job)? {
            return Ok(false);
        }
        let q = state.queue.as_mut().unwrap();
        let completed = q.poll().map_err(io)?;
        self.may_dma = self.token > completed;
        if self.sent < self.job.plan.len() {
            // A multi-window transfer may be revoked between doorbells.
            // Drain just the posted prefix; the other jobs on this QP can
            // continue. Do not inject cancellation as a provider failure.
            if let Some(done) = drain_prefix(&mut self.stopped, self.token, completed, || {
                if rail.retired() {
                    return Err(Error::Io(format!("rail {} is retired", rail.nic)));
                }
                self.job.step.gate.admit()?;
                self.job.check_registration()
            }) {
                return Ok(done);
            }
            self.may_dma = true;
            // SAFETY: Step.gate and its completion retain the registration
            // and relay slots. A failed post fences the whole generation.
            let (n, token) =
                unsafe { q.post(self.job.read, &self.job.plan[self.sent..]) }.map_err(io)?;
            self.sent += n;
            if n != 0 {
                self.token = token;
            }
            self.may_dma = self.token > completed;
        }
        Ok(self.sent == self.job.plan.len() && completed >= self.token)
    }
}

pub(super) struct Rail {
    pub index: usize,
    pub port: Option<Arc<Port>>,
    pub inject: AtomicBool,
    #[cfg(all(test, feature = "rdma-mock"))]
    pub fail_fence: AtomicBool,
    #[cfg(all(test, feature = "rdma-mock"))]
    pub fail_write: AtomicBool,
    pub nic: String,
    pub numa: Option<u16>,

    enabled: AtomicBool,
    retired: AtomicBool,
    queue: Mutex<RailQueue>,
    /// Jobs in `queue`, readable without the lock.
    queued: AtomicUsize,
    cv: Condvar,
    /// Bytes of parts queued or posted.
    pub queued_bytes: AtomicU64,
    inflight: usize,
    closed: AtomicBool,
    thread: Mutex<Option<JoinHandle<()>>>,
    metrics: Arc<Metrics>,
    read: Arc<Meter>,
    write: Arc<Meter>,
    /// Background limit, bytes per second.
    limit: Option<u64>,
    /// How long the thread polls before it sleeps, idle or waiting for
    /// completions.
    spin: Duration,
}

/// What every rail of a fabric shares.
pub(crate) struct RailEnv {
    pub inflight: usize,
    pub limit: Option<u64>,
    pub threads: Arc<Threads>,
    pub metrics: Arc<Metrics>,
}

impl Rail {
    pub fn new(
        index: usize,
        nic: &str,
        gid: u8,
        numa: Option<u16>,
        env: &RailEnv,
    ) -> Result<Arc<Self>> {
        let cpus = env.threads.near(numa, &format!("rail {nic}"));
        let port = if super::topo::simulated(nic) {
            None
        } else {
            Some(Port::open(nic, gid).map_err(io)?)
        };
        let rail = Arc::new(Rail {
            index,
            port,
            inject: AtomicBool::new(false),
            #[cfg(all(test, feature = "rdma-mock"))]
            fail_fence: AtomicBool::new(false),
            #[cfg(all(test, feature = "rdma-mock"))]
            fail_write: AtomicBool::new(false),
            nic: nic.to_string(),
            numa,

            enabled: AtomicBool::new(true),
            retired: AtomicBool::new(false),
            queue: Mutex::new(RailQueue::default()),
            queued: AtomicUsize::new(0),
            cv: Condvar::new(),
            queued_bytes: AtomicU64::new(0),
            inflight: env.inflight.max(1),
            closed: AtomicBool::new(false),
            thread: Mutex::new(None),
            metrics: env.metrics.clone(),
            read: env.metrics.paths.meter(PathKind::NetRead, nic),
            write: env.metrics.paths.meter(PathKind::NetWrite, nic),
            limit: env.limit,
            spin: env.threads.spin(),
        });

        let worker = rail.clone();
        let h = env
            .threads
            .spawn_on(format!("keel-rail-{index}"), cpus, move || serve(&worker))
            .map_err(io)?;
        *rail.thread.lock() = Some(h);
        Ok(rail)
    }
    pub fn retire(&self, reason: &str) {
        self.metrics.mark_dma_unconfirmed();
        if !self.retired.swap(true, Ordering::AcqRel) {
            metrics::add(&self.metrics.broken_rails, 1);
            keel_observability::Event::new("transport", "transport.rail_retired")
                .text("rail", &self.nic)
                .text("error", reason)
                .error()
                .emit();
        }
    }
    pub fn enabled(&self) -> bool {
        self.enabled.load(Ordering::Acquire) && !self.retired()
    }

    pub(super) fn retired(&self) -> bool {
        self.retired.load(Ordering::Acquire)
    }

    pub fn set_enabled(&self, on: bool) -> Result<()> {
        if on && self.retired.load(Ordering::Acquire) {
            return Err(Error::Io(format!(
                "rail {} has unreleased DMA requests",
                self.nic
            )));
        }
        self.enabled.store(on, Ordering::Release);
        Ok(())
    }

    /// Queues a transfer.
    pub fn push(&self, job: Job) {
        let mut q = self.queue.lock();
        if self.closed.load(Ordering::Acquire) {
            drop(q);
            return job.step.finish(Err(Error::invalid("fabric is closed")));
        }
        self.queued_bytes.fetch_add(job.bytes(), Ordering::Relaxed);
        q.push(job);
        self.queued.fetch_add(1, Ordering::Release);
        drop(q);
        self.cv.notify_one();
    }

    pub fn expire(&self) {
        let mut expired = Vec::new();
        {
            let mut q = self.queue.lock();
            q.retain(
                |j| j.step.gate.admit().and_then(|_| j.admissible()).is_ok(),
                &mut expired,
            );
            self.queued.fetch_sub(expired.len(), Ordering::Relaxed);
        }
        for job in expired {
            let error = job
                .step
                .gate
                .admit()
                .and_then(|_| job.admissible())
                .err()
                .unwrap_or(Error::Cancelled);
            self.done(job, Err(error));
        }
    }

    /// Finishes what is queued and posted, then stops the thread.
    pub fn close(&self) {
        self.closed.store(true, Ordering::Release);
        {
            let _q = self.queue.lock();
            self.cv.notify_all();
        }
        if let Some(h) = self.thread.lock().take() {
            let _ = h.join();
        }
    }

    fn done(&self, job: Job, r: Result<()>) {
        self.queued_bytes.fetch_sub(job.bytes(), Ordering::Relaxed);
        match &r {
            Ok(()) => {
                let c = if job.read {
                    &self.metrics.net_read_bytes
                } else {
                    &self.metrics.net_write_bytes
                };
                metrics::add(c, job.step.len);
                metrics::add(&self.metrics.net_requests, 1);
            }
            Err(_) => metrics::add(&self.metrics.net_failures, 1),
        }
        job.step.finish(r)
    }
}

fn serve(rail: &Rail) {
    // Wake-up latency matters more than timer coalescing here.
    unsafe { libc::prctl(libc::PR_SET_TIMERSLACK, 1000u64) };
    let mut active: Vec<Active> = Vec::new();
    // Jobs on GPU memory waiting for their batch's stream position; they
    // count against the in-flight limit.
    let mut held: Vec<Job> = Vec::new();
    let mut limit = Limiter::new(rail.limit, || rail.metrics.paths.qos("rail", &rail.nic));
    let mut last_scan = Instant::now();
    let mut last_progress = Instant::now();
    loop {
        let (mut start, mut expired) = (Vec::new(), Vec::new());
        let waiting = held.len();
        start.append(&mut held);
        {
            let mut q = rail.queue.lock();
            loop {
                let closed = rail.closed.load(Ordering::Acquire);
                let mut throttled = None;
                while active.len() + start.len() < rail.inflight {
                    match next(
                        &mut q,
                        &mut limit,
                        rail.inflight,
                        closed || rail.retired.load(Ordering::Acquire),
                    ) {
                        Ok(j) => {
                            rail.queued.fetch_sub(1, Ordering::Relaxed);
                            start.push(j)
                        }
                        Err(at) => {
                            throttled = at;
                            break;
                        }
                    }
                }
                if !start.is_empty() || !active.is_empty() {
                    break;
                }
                if let Some(at) = throttled {
                    // Revocation can arrive without a new queue submission.
                    rail.cv
                        .wait_until(&mut q, at.min(Instant::now() + EXPIRY_SCAN));
                    break;
                }
                if closed {
                    return;
                }
                let spun = MutexGuard::unlocked(&mut q, || {
                    spin_until(rail.spin, || {
                        rail.queued.load(Ordering::Acquire) > 0
                            || rail.closed.load(Ordering::Acquire)
                    })
                });
                if !spun && q.is_empty() && !rail.closed.load(Ordering::Acquire) {
                    rail.cv.wait(&mut q);
                }
            }
            if start.len() == waiting && last_scan.elapsed() >= EXPIRY_SCAN {
                last_scan = Instant::now();
                q.retain(
                    |j| j.step.gate.admit().and_then(|_| j.admissible()).is_ok(),
                    &mut expired,
                );
                rail.queued.fetch_sub(expired.len(), Ordering::Relaxed);
            }
        }
        for job in expired {
            let e = job
                .step
                .gate
                .admit()
                .and_then(|_| job.admissible())
                .err()
                .unwrap_or(Error::Cancelled);
            rail.done(job, Err(e));
        }
        for mut job in start {
            if rail.retired.load(Ordering::Acquire) {
                job.pair.leave();
                rail.done(job, Err(Error::Io(format!("rail {} is retired", rail.nic))));
                continue;
            }
            match job.step.gate.admit().and_then(|()| job.ready()) {
                Ok(true) => {}
                Ok(false) => {
                    held.push(job);
                    continue;
                }
                Err(e) => {
                    job.pair.leave();
                    rail.done(job, Err(e));
                    continue;
                }
            }

            job.step
                .start(if job.read { &rail.read } else { &rail.write });
            active.push(Active {
                job,
                sent: 0,
                token: 0,
                stopped: None,
                may_dma: false,
                #[cfg(feature = "rdma-mock")]
                pending: None,
            });
        }
        let mut i = 0;
        while i < active.len() {
            let result = if active[i].sent == 0 {
                active[i]
                    .job
                    .step
                    .gate
                    .admit()
                    .and_then(|()| active[i].job.ready())
                    .and_then(|ready| {
                        if ready {
                            active[i].advance(rail)
                        } else {
                            Ok(false)
                        }
                    })
            } else {
                active[i].advance(rail)
            };
            if matches!(result, Ok(false)) {
                i += 1;
                continue;
            }
            let a = active.remove(i);
            // One setup request is shared by all jobs for this peer. If
            // cancellation removes its last waiter, discard the partial QP.
            if a.sent == 0
                && result.is_err()
                && !active
                    .iter()
                    .any(|other| Arc::ptr_eq(&other.job.pair, &a.job.pair))
            {
                let mut state = a.job.pair.state.lock();
                if let Some(opening) = state.opening.take() {
                    a.job.conn.abandon(opening.req);
                    state.fence();
                    if state.unfenced {
                        drop(state);
                        rail.retire("QP destruction failed during cancelled setup");
                        a.job.conn.close();
                    }
                }
            }
            last_progress = Instant::now();
            a.job.pair.leave();
            rail.done(a.job, result.and_then(|_| a.stopped.map_or(Ok(()), Err)));
        }
        if last_progress.elapsed() < rail.spin {
            std::hint::spin_loop();
        } else if !active.is_empty() || !held.is_empty() {
            std::thread::sleep(Duration::from_micros(5));
        }
    }
}

// Search only the per-peer heads. Scanning all chunks behind a blocked
// handshake on every poll can consume the progress thread.
#[derive(Default)]
struct RailQueue {
    lanes: Vec<(Arc<Pair>, PrioQueue<Job>)>,
    sequence: u64,
    // The common one-peer burst can reuse the deque without retaining a QP.
    spare: PrioQueue<Job>,
}
impl RailQueue {
    fn push(&mut self, mut job: Job) {
        let i = self
            .lanes
            .iter()
            .position(|(p, _)| Arc::ptr_eq(p, &job.pair))
            .unwrap_or_else(|| {
                self.lanes
                    .push((job.pair.clone(), std::mem::take(&mut self.spare)));
                self.lanes.len() - 1
            });
        job.order = self.sequence;
        self.sequence = self.sequence.wrapping_add(1);
        self.lanes[i].1.push(job.step.prio, job);
    }
    fn is_empty(&self) -> bool {
        self.lanes.is_empty()
    }
    fn retain(&mut self, mut keep: impl FnMut(&Job) -> bool, out: &mut Vec<Job>) {
        self.lanes.retain_mut(|(_, q)| {
            q.retain(&mut keep, out);
            !q.is_empty()
        });
    }
}

/// Oldest runnable chunk at the highest priority. Blocked peers never
/// consume credits or the background bandwidth allowance.
fn next(
    q: &mut RailQueue,
    limit: &mut Option<Limiter>,
    inflight: usize,
    closed: bool,
) -> std::result::Result<Job, Option<Instant>> {
    for class in 0..3 {
        let head = q
            .lanes
            .iter_mut()
            .enumerate()
            .filter_map(|(i, (pair, lane))| {
                if !pair.has_slot(inflight) {
                    return None;
                }
                Some((lane.front_mut(class)?.order, i))
            })
            .min();
        if let Some((_, index)) = head {
            let lane = &mut q.lanes[index].1;
            if class == 2
                && !closed
                && let Some(l) = limit
                && !l.admit(&mut lane.front_mut(class).unwrap().step, Instant::now())
            {
                return Err(Some(l.ready_at()));
            }
            let job = lane.pop_class(class).unwrap();
            if lane.is_empty() {
                q.spare = q.lanes.swap_remove(index).1;
            }
            job.pair.enter();
            return Ok(job);
        }
    }
    Err(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn revoked_prefix_waits_for_its_own_token_without_resubmission() {
        let mut stopped = None;
        assert_eq!(drain_prefix(&mut stopped, 0, 0, || Ok(())), None);
        let revoked = Error::RegistrationInvalid("revoked".into());
        assert_eq!(
            drain_prefix(&mut stopped, 512, 128, || Err(revoked.clone())),
            Some(false)
        );
        assert_eq!(
            drain_prefix(&mut stopped, 512, 511, || unreachable!()),
            Some(false)
        );
        assert_eq!(
            drain_prefix(&mut stopped, 512, 514, || unreachable!()),
            Some(true)
        );
        assert_eq!(stopped, Some(revoked));
    }

    #[test]
    fn jitter_is_bounded_and_repeated_failures_back_off() {
        for (failures, upper) in [(1, 5), (2, 10), (3, 20), (4, 40), (u32::MAX, 40)] {
            let upper = Duration::from_secs(upper);
            for sample in [0, 1, 1 << 32, u64::MAX] {
                let delay = probe_delay(failures, sample);
                assert!((upper / 2..=upper).contains(&delay));
            }
            assert_ne!(probe_delay(failures, 0), probe_delay(failures, 1 << 32));
        }
    }
    #[test]
    fn cold_probe_and_cq_stall_leave_headroom() {
        let pair = Pair::new(0);
        assert!(pair.has_slot(16));
        pair.enter();
        assert!(!pair.has_slot(16));
        assert!(pair.slow(Instant::now() + SLOW_AFTER));
        pair.proven.store(true, Ordering::Relaxed);
        for _ in 1..15 {
            assert!(pair.has_slot(16));
            pair.enter();
        }
        assert!(!pair.has_slot(16));
        for _ in 0..15 {
            pair.leave();
        }
        assert!(pair.has_slot(1));
        assert!(!pair.slow(Instant::now() + SLOW_AFTER));
        assert!(pair.fail(&mut pair.state.lock()).is_some());
        assert!(!pair.proven());
    }

    #[test]
    fn repair_only_accepts_new_admissions() {
        let pair = Pair::new(0);
        let old = pair.admit_generation().unwrap();
        assert!(pair.fail(&mut pair.state.lock()).is_some());
        assert!(pair.admit_generation().is_err());
        pair.defer_until(Instant::now());
        let new = pair.admit_generation().unwrap();
        assert!(!pair.current(old));
        assert!(pair.current(new));
        pair.recovered();
        assert!(!pair.current(old));
        assert!(pair.current(new));
    }

    #[test]
    fn selection_does_not_wait_for_progress_or_revive_a_closed_connection() {
        let pair = Pair::new(0);
        {
            let _progress = pair.state.lock();
            assert!(pair.available());
            pair.defer_until(Instant::now() + REPAIR_AFTER);
            assert!(!pair.available());
            pair.defer_until(Instant::now());
            assert!(pair.available());
            assert!(pair.recovered());
            assert!(pair.available());
        }
        assert!(pair.disconnect());
        assert!(!pair.available());
    }
}
