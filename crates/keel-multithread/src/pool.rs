//! The execution layer: worker threads that run whatever the schedule hands them.

use std::cell::Cell;
use std::collections::VecDeque;
use std::fmt;
use std::io;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex, MutexGuard};

use crate::affinity;
use crate::batch::Keyed;
use crate::sched::{Estimate, Help, Job, JobKey, LaneConfig, LaneScheduler, Schedule};
use crate::scope::ScopeState;
use crate::stats::{PoolPressure, PoolStats};
use crate::task::{Action, JoinError, Task, catch_panic, wake};

thread_local! {
    /// The pool this thread works for and its worker index.
    static WORKER: Cell<(*const Shared, usize)> = const { Cell::new((std::ptr::null(), 0)) };
    /// The group and lane of the innermost task running on this thread.
    static CURRENT: Cell<Option<(*const GroupInner, usize)>> = const { Cell::new(None) };
}

static POOL_IDS: AtomicU64 = AtomicU64::new(0);

const OPEN: u8 = 0;
const DRAINING: u8 = 1;
const CANCELLING: u8 = 2;

#[derive(Clone, Debug)]
pub struct PoolConfig {
    /// Thread name prefix.
    pub name: String,
    pub threads: usize,
    /// The CPU mask applied to each worker. `None` inherits the creator's mask.
    pub cpus: Option<Vec<usize>>,
    pub stack_size: Option<usize>,
    /// Lanes of the built-in [`LaneScheduler`]. Leave empty with [`Pool::with_schedule`].
    pub lanes: Vec<LaneConfig>,
}

impl Default for PoolConfig {
    fn default() -> Self {
        let available = thread::available_parallelism().map_or(1, usize::from);
        Self {
            name: "keel".into(),
            threads: (available / 2).max(1),
            cpus: None,
            stack_size: None,
            lanes: Vec::new(),
        }
    }
}

#[derive(Debug)]
pub enum PoolError {
    InvalidConfig(String),
    Spawn(io::Error),
    Affinity(io::Error),
}

impl fmt::Display for PoolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(message) => write!(f, "invalid pool configuration: {message}"),
            Self::Spawn(error) => write!(f, "start pool worker: {error}"),
            Self::Affinity(error) => write!(f, "set pool worker CPU affinity: {error}"),
        }
    }
}

impl std::error::Error for PoolError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidConfig(_) => None,
            Self::Spawn(error) | Self::Affinity(error) => Some(error),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Shutdown {
    /// Refuse groups created from now on. Groups created before keep accepting tasks from any
    /// thread until all their handles are dropped; workers exit once that has happened and
    /// every accepted task has run.
    Drain,
    /// Drop queued tasks; their handles return [`JoinError::Shutdown`].
    Cancel,
}

/// A named queue class of a pool.
#[derive(Clone)]
pub struct Lane {
    pool: u64,
    index: usize,
    name: Arc<str>,
}

impl Lane {
    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn index(&self) -> usize {
        self.index
    }
}

impl PartialEq for Lane {
    fn eq(&self, other: &Self) -> bool {
        self.pool == other.pool && self.index == other.index
    }
}

impl Eq for Lane {}

impl fmt::Debug for Lane {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Lane({})", self.name)
    }
}

/// A pool of worker threads. Cheap to clone.
///
/// When the last clone is dropped, the pool shuts down with [`Shutdown::Cancel`].
/// On a runtime loop, the workers do the remaining cancellation and exit asynchronously.
#[derive(Clone)]
pub struct Pool(Arc<Owner>);

struct Owner {
    shared: Arc<Shared>,
}

impl Drop for Owner {
    fn drop(&mut self) {
        if keel_runtime::on_loop() {
            self.shared.request_shutdown(Shutdown::Cancel);
        } else {
            self.shared.shutdown(Shutdown::Cancel);
        }
    }
}

impl Pool {
    /// Starts a pool scheduled by [`LaneScheduler`] over `config.lanes`.
    pub fn new(config: PoolConfig) -> Result<Self, PoolError> {
        Self::with_lanes(config, None)
    }

    /// Start `config.threads` OS workers, allowing at most `parallelism` to
    /// compute at once. Extra workers run when others yield via [`blocking`]
    /// or sleep waiting for nested work. Lane reservations must fit the cap.
    pub fn with_parallelism(mut config: PoolConfig, parallelism: usize) -> Result<Self, PoolError> {
        if parallelism == 0 || parallelism > config.threads {
            return Err(PoolError::InvalidConfig(
                "parallelism must be in 1..=threads".into(),
            ));
        }
        let lanes = std::mem::take(&mut config.lanes);
        let schedule = LaneScheduler::new(lanes)?.with_parallelism(parallelism);
        Self::start_inner(config, Box::new(schedule), None, parallelism)
    }

    /// Starts a lane-scheduled pool with a CPU mask for each worker, in worker index order.
    ///
    /// The number of nonempty masks must equal `config.threads`. Leave `config.cpus` unset.
    pub fn with_worker_cpus(
        config: PoolConfig,
        worker_cpus: Vec<Vec<usize>>,
    ) -> Result<Self, PoolError> {
        Self::with_lanes(config, Some(worker_cpus))
    }

    fn with_lanes(
        mut config: PoolConfig,
        worker_cpus: Option<Vec<Vec<usize>>>,
    ) -> Result<Self, PoolError> {
        let lanes = std::mem::take(&mut config.lanes);
        Self::start(config, Box::new(LaneScheduler::new(lanes)?), worker_cpus)
    }

    /// Use individual affinity masks with a common compute ceiling.
    pub fn with_worker_cpus_and_parallelism(
        mut config: PoolConfig,
        worker_cpus: Vec<Vec<usize>>,
        parallelism: usize,
    ) -> Result<Self, PoolError> {
        if parallelism == 0 || parallelism > config.threads {
            return Err(PoolError::InvalidConfig(
                "parallelism must be in 1..=threads".into(),
            ));
        }
        let schedule =
            LaneScheduler::new(std::mem::take(&mut config.lanes))?.with_parallelism(parallelism);
        Self::start_inner(config, Box::new(schedule), Some(worker_cpus), parallelism)
    }

    /// Starts a pool with a custom schedule. Lanes come from [`Schedule::lanes`].
    pub fn with_schedule(
        config: PoolConfig,
        schedule: Box<dyn Schedule>,
    ) -> Result<Self, PoolError> {
        Self::start(config, schedule, None)
    }

    /// Starts a custom-scheduled pool with the CPU masks described by
    /// [`Pool::with_worker_cpus`].
    pub fn with_schedule_and_worker_cpus(
        config: PoolConfig,
        schedule: Box<dyn Schedule>,
        worker_cpus: Vec<Vec<usize>>,
    ) -> Result<Self, PoolError> {
        Self::start(config, schedule, Some(worker_cpus))
    }

    fn start(
        config: PoolConfig,
        schedule: Box<dyn Schedule>,
        worker_cpus: Option<Vec<Vec<usize>>>,
    ) -> Result<Self, PoolError> {
        let parallelism = config.threads;
        Self::start_inner(config, schedule, worker_cpus, parallelism)
    }

    fn start_inner(
        config: PoolConfig,
        mut schedule: Box<dyn Schedule>,
        worker_cpus: Option<Vec<Vec<usize>>>,
        parallelism: usize,
    ) -> Result<Self, PoolError> {
        let invalid = |message: &str| Err(PoolError::InvalidConfig(message.into()));
        if config.threads == 0 {
            return invalid("threads must be positive");
        }
        if !config.lanes.is_empty() {
            return invalid("lanes are defined by the schedule");
        }
        if config.name.contains('\0') {
            return invalid("the thread name contains NUL");
        }
        if let Some(cpus) = &config.cpus {
            affinity::validate(cpus).map_err(PoolError::Affinity)?;
        }
        if let Some(masks) = &worker_cpus {
            if config.cpus.is_some() {
                return invalid("worker CPU masks and a shared CPU mask cannot be combined");
            }
            if masks.len() != config.threads {
                return invalid("expected one CPU mask for each worker");
            }
            for cpus in masks {
                affinity::validate(cpus).map_err(PoolError::Affinity)?;
            }
        }
        schedule.init(config.threads)?;
        let id = POOL_IDS.fetch_add(1, Ordering::Relaxed);
        let lanes: Box<[Lane]> = schedule
            .lanes()
            .into_iter()
            .enumerate()
            .map(|(index, name)| Lane {
                pool: id,
                index,
                name,
            })
            .collect();
        if lanes.is_empty() {
            return invalid("the schedule has no lanes");
        }
        let cpus = worker_cpus
            .as_ref()
            .map(|masks| masks.iter().flatten().copied().collect::<Vec<_>>())
            .or_else(|| config.cpus.clone())
            .map(|mut all| {
                all.sort_unstable();
                all.dedup();
                all.into_boxed_slice()
            });
        let shared = Arc::new(Shared {
            cpus,
            id,
            state: Padded(Mutex::new(State {
                schedule,
                external: External::default(),
                parked: 0,
                paused: vec![None; config.threads],
                returning: Vec::with_capacity(config.threads),
                blocked_duration: Duration::ZERO,
                resume_duration: Duration::ZERO,
                deferred: false,
                waiters: Vec::with_capacity(config.threads),
                mode: None,
                pending_cancel: false,
                groups: 0,
                spawned: 0,
                exited: 0,
            })),
            work: Condvar::new(),
            helpers: (0..config.threads).map(|_| Condvar::new()).collect(),
            exited: Condvar::new(),
            lanes,
            threads: config.threads,
            parallelism,
            next_job: AtomicU64::new(0),
            next_group: AtomicU64::new(0),
            closing: AtomicU8::new(OPEN),
        });
        // From here on, an early return shuts down the workers already started.
        let pool = Self(Arc::new(Owner {
            shared: shared.clone(),
        }));
        let shared_cpus = config.cpus.map(Arc::<[usize]>::from);
        let mut worker_cpus = worker_cpus.map(Vec::into_iter);
        let (started, startup) = mpsc::channel();
        for index in 0..config.threads {
            let worker = shared.clone();
            let cpus = match &mut worker_cpus {
                Some(masks) => masks.next().map(Arc::<[usize]>::from),
                None => shared_cpus.clone(),
            };
            let started = started.clone();
            let mut builder = thread::Builder::new().name(format!("{}-{index}", config.name));
            if let Some(size) = config.stack_size {
                builder = builder.stack_size(size);
            }
            let spawned = builder.spawn(move || {
                let bound = cpus.as_deref().map_or(Ok(()), affinity::bind);
                let ready = bound.is_ok();
                let _ = started.send(bound);
                drop(started);
                if ready {
                    worker.worker(index);
                }
                worker.exit();
            });
            spawned.map_err(PoolError::Spawn)?;
            shared.state.lock().spawned += 1;
        }
        drop(started);
        for _ in 0..config.threads {
            startup
                .recv()
                .map_err(|error| PoolError::Spawn(io::Error::other(error)))?
                .map_err(PoolError::Affinity)?;
        }
        keel_observability::sources::register(&shared, Shared::observe);
        Ok(pool)
    }

    pub fn threads(&self) -> usize {
        self.0.shared.threads
    }

    pub fn parallelism(&self) -> usize {
        self.0.shared.parallelism
    }

    pub fn lanes(&self) -> &[Lane] {
        &self.0.shared.lanes
    }

    pub fn lane(&self, name: &str) -> Option<Lane> {
        self.lanes()
            .iter()
            .find(|lane| lane.name() == name)
            .cloned()
    }

    /// Creates a group. Each lane orders its groups by creation or by service received.
    ///
    /// A group created after [`Shutdown`] has begun rejects every submission with
    /// [`JoinError::Shutdown`]. Panics if the lane belongs to another pool.
    pub fn group(&self, lane: &Lane) -> Group {
        let shared = &self.0.shared;
        shared.check(lane);
        let admitted = {
            let mut state = shared.state.lock();
            let admitted = state.mode.is_none();
            state.groups += usize::from(admitted);
            admitted
        };
        Group {
            handle: GroupHandle {
                shared: shared.clone(),
                inner: Arc::new(GroupInner {
                    id: shared.next_group.fetch_add(1, Ordering::Relaxed),
                    created: Instant::now(),
                    admitted,
                    cancelled: AtomicBool::new(false),
                    released: AtomicBool::new(false),
                    handles: AtomicUsize::new(1),
                }),
            },
            lane: lane.clone(),
        }
    }

    pub fn stats(&self) -> PoolStats {
        let shared = &self.0.shared;
        shared.snapshot(shared.state.lock())
    }

    /// Union of the worker affinity masks or None for inherited affinity.
    pub fn worker_cpus(&self) -> Option<&[usize]> {
        self.0.shared.cpus.as_deref()
    }

    /// Whether this scheduler accepts external permit requests.
    pub fn supports_external(&self) -> bool {
        self.0.shared.state.lock().schedule.supports_external()
    }

    /// Try to read compute pressure without waiting for the scheduler lock.
    /// Returns None under contention or for an unsupported scheduler.
    pub fn try_pressure(&self) -> Option<PoolPressure> {
        let state = self.0.shared.state.try_lock()?;
        let now = Instant::now();
        let mut p = state.schedule.pressure(now)?;
        p.external_running = state.external.running;
        p.external_waiting = state.external.queue.len();
        p.external_duration = state.external.elapsed(now);
        p.compute_duration = p.compute_duration.saturating_add(p.external_duration);
        Some(p)
    }

    /// Borrow one compute permit on a dedicated supervisor thread. The
    /// operation waits until its deadline, cancellation or pool shutdown.
    /// Only an independent thread may hold this permit. Acquiring on a
    /// worker of this pool returns None, including inside a blocking wait.
    /// The cancellation callback runs outside the pool lock.
    pub fn acquire_external(
        &self,
        deadline: Instant,
        cancelled: impl Fn() -> bool,
    ) -> Option<ExternalPermit> {
        keel_runtime::assert_may_block();
        let shared = &self.0.shared;
        if shared.worker_index().is_some() || cancelled() || deadline <= Instant::now() {
            return None;
        }
        let ticket = Arc::new(ExternalWaiter::default());
        {
            let mut state = shared.state.lock();
            if state.mode.is_some() || !state.schedule.supports_external() {
                return None;
            }
            if state.external.queue.is_empty()
                && !state.schedule.runnable()
                && state.schedule.try_external()
            {
                state.external.grant(&ticket);
            } else {
                state.external.queue.push_back(ticket.clone());
            }
        }
        // The guard also removes a queued request if the callback unwinds.
        let permit = ExternalPermit {
            shared: shared.clone(),
            ticket,
        };
        loop {
            if cancelled() {
                return None;
            }
            let mut state = shared.state.lock();
            let remaining = deadline.checked_duration_since(Instant::now())?;
            if state.mode.is_some() || remaining.is_zero() {
                return None;
            }
            if permit.ticket.granted.load(Ordering::Relaxed) {
                return Some(permit);
            }
            if state
                .external
                .queue
                .front()
                .is_some_and(|w| Arc::ptr_eq(w, &permit.ticket))
                && !state.schedule.runnable()
                && state.schedule.try_external()
            {
                state.external.queue.pop_front();
                state.external.grant(&permit.ticket);
                return Some(permit);
            }
            permit
                .ticket
                .wake
                .wait_for(&mut state, remaining.min(Duration::from_millis(10)));
        }
    }

    /// Stops accepting work and waits for the workers to exit: with `Drain`, after the groups
    /// created before it are released and their tasks have run; with `Cancel`, after the
    /// running tasks finish.
    ///
    /// Called from any compute worker, it returns without waiting for worker exit. `Cancel` after `Drain`
    /// drops what is still queued; other repeated calls only wait.
    #[track_caller]
    pub fn shutdown(&self, mode: Shutdown) {
        keel_runtime::assert_may_block();
        self.0.shared.shutdown(mode);
    }

    /// Requests shutdown and waits for the workers on the runtime's blocking group.
    ///
    /// Closing persists if the returned task is dropped or the runtime is stopped.
    /// With [`Shutdown::Drain`], release the admitted groups before awaiting completion.
    pub fn shutdown_async(
        &self,
        runtime: &keel_runtime::Runtime,
        mode: Shutdown,
    ) -> keel_runtime::BlockingTask<()> {
        let shared = self.0.shared.clone();
        shared.request_shutdown(mode);
        runtime.spawn_blocking(move || shared.shutdown(mode))
    }
}

/// Aligned so the fields the submitter reads under the lock do not share a cache line with the
/// `Arc` counts that workers update.
#[repr(align(128))]
pub(crate) struct GroupInner {
    id: u64,
    created: Instant,
    /// Created before shutdown began: keeps the pool's workers until released.
    admitted: bool,
    cancelled: AtomicBool,
    /// All handles were dropped once; the release is accounted for.
    released: AtomicBool,
    /// Live `Group`, `Task` and `Batch` handles. Queued jobs do not count.
    handles: AtomicUsize,
}

impl GroupInner {
    pub(crate) fn created(&self) -> Instant {
        self.created
    }
}

/// A counted reference to a group; the last one to go cancels the group's queued tasks.
pub(crate) struct GroupHandle {
    pub(crate) shared: Arc<Shared>,
    inner: Arc<GroupInner>,
}

impl Clone for GroupHandle {
    fn clone(&self) -> Self {
        self.inner.handles.fetch_add(1, Ordering::Relaxed);
        Self {
            shared: self.shared.clone(),
            inner: self.inner.clone(),
        }
    }
}

impl Drop for GroupHandle {
    fn drop(&mut self) {
        if self.inner.handles.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.shared.release_group(&self.inner);
        }
    }
}

/// A unit of scheduling and cancellation (typically one request), viewed through one lane.
///
/// Clones and [`Group::with_lane`] views share the same group. When every `Group`, `Task` and
/// `Batch` handle of a group is dropped, its queued tasks are cancelled.
#[derive(Clone)]
pub struct Group {
    handle: GroupHandle,
    lane: Lane,
}

impl fmt::Debug for Group {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Group")
            .field("id", &self.id())
            .field("lane", &self.lane)
            .finish()
    }
}

impl Group {
    pub fn lane(&self) -> &Lane {
        &self.lane
    }

    /// The same group, submitting to another lane. Panics if the lane belongs to another pool.
    pub fn with_lane(&self, lane: &Lane) -> Self {
        self.handle.shared.check(lane);
        Self {
            handle: self.handle.clone(),
            lane: lane.clone(),
        }
    }

    pub fn spawn<F, R>(&self, f: F) -> Task<R>
    where
        F: FnOnce() -> R + Send + 'static,
        R: Send + 'static,
    {
        let key = self.key();
        let (task, action) = Task::new(self.handle.clone(), key, f);
        self.submit(key, action, None);
        task
    }

    /// Cancels the queued tasks of every lane of this group, and later submissions.
    /// Running tasks are not interrupted; they can poll [`Group::is_cancelled`].
    pub fn cancel(&self) {
        self.handle.shared.cancel_group(&self.handle.inner);
    }

    /// True after [`Group::cancel`], after all handles were dropped, or once the pool is
    /// shutting down with [`Shutdown::Cancel`].
    pub fn is_cancelled(&self) -> bool {
        self.handle.inner.cancelled.load(Ordering::Acquire)
            || self.handle.shared.closing.load(Ordering::Acquire) == CANCELLING
    }

    /// The group of the task running on this thread, viewed through that task's lane.
    pub fn current() -> Option<Self> {
        let (shared, _) = WORKER.get();
        let (inner, lane) = CURRENT.get()?;
        if shared.is_null() {
            return None;
        }
        // SAFETY: WORKER points to the Shared owned by this running worker, and CURRENT to
        // the group of the job whose execution frame is still on this thread's stack.
        let (shared, inner) = unsafe {
            Arc::increment_strong_count(shared);
            Arc::increment_strong_count(inner);
            (Arc::from_raw(shared), Arc::from_raw(inner))
        };
        inner.handles.fetch_add(1, Ordering::Relaxed);
        let lane = shared.lanes[lane].clone();
        Some(Self {
            handle: GroupHandle { shared, inner },
            lane,
        })
    }

    pub(crate) fn id(&self) -> u64 {
        self.handle.inner.id
    }

    pub(crate) fn shared(&self) -> &Arc<Shared> {
        &self.handle.shared
    }

    pub(crate) fn handle(&self) -> &GroupHandle {
        &self.handle
    }

    pub(crate) fn key(&self) -> JobKey {
        self.keys(1).next().unwrap()
    }

    /// Keys for `count` jobs with consecutive ids.
    pub(crate) fn keys(&self, count: usize) -> impl Iterator<Item = JobKey> + use<> {
        let first = self
            .handle
            .shared
            .next_job
            .fetch_add(count as u64, Ordering::Relaxed);
        let (group, lane) = (self.handle.inner.id, self.lane.index);
        (first..first + count as u64).map(move |id| JobKey { id, group, lane })
    }

    pub(crate) fn submit(
        &self,
        key: JobKey,
        action: Box<dyn Action>,
        scope: Option<Arc<ScopeState>>,
    ) {
        self.handle.shared.submit(Job {
            key,
            queued_at: Instant::now(),
            group: self.handle.inner.clone(),
            action,
            scope,
            estimate: None,
        });
    }

    /// Queues jobs under one lock acquisition, so a schedule sees them as one submission.
    /// `work` is the expected worker time of all of them together.
    pub(crate) fn submit_batch(
        &self,
        actions: Vec<Keyed<'static>>,
        scope: Option<&Arc<ScopeState>>,
        work: Option<Duration>,
    ) {
        let Some(&(first, _)) = actions.first() else {
            return;
        };
        let estimate = work.map(|work| Estimate {
            batch: first.id,
            units: actions.len(),
            work,
        });
        let queued_at = Instant::now();
        let jobs = actions
            .into_iter()
            .map(|(key, action)| Job {
                key,
                queued_at,
                group: self.handle.inner.clone(),
                action,
                scope: scope.cloned(),
                estimate,
            })
            .collect();
        self.handle.shared.submit_batch(jobs);
    }
}

/// Keeps the lock word off the cache line of the `Arc` counts, which every spawn touches.
#[repr(align(128))]
struct Padded<T>(T);

impl<T> std::ops::Deref for Padded<T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.0
    }
}

pub(crate) struct Shared {
    cpus: Option<Box<[usize]>>,
    id: u64,
    state: Padded<Mutex<State>>,
    /// Idle workers park here.
    work: Condvar,
    /// One per worker, for waits inside a running task; used with `state`.
    helpers: Box<[Condvar]>,
    exited: Condvar,
    lanes: Box<[Lane]>,
    threads: usize,
    parallelism: usize,
    next_job: AtomicU64,
    next_group: AtomicU64,
    closing: AtomicU8,
}

#[derive(Clone, Copy)]
enum Pause {
    External(Instant),
    Join,
    Returning(Instant),
}

#[derive(Default)]
struct ExternalWaiter {
    granted: AtomicBool,
    wake: Condvar,
}

#[derive(Default)]
struct External {
    queue: VecDeque<Arc<ExternalWaiter>>,
    running: usize,
    duration: Duration,
    last: Option<Instant>,
}

impl External {
    fn elapsed(&self, now: Instant) -> Duration {
        self.duration
            .saturating_add(self.last.map_or(Duration::ZERO, |last| {
                now.saturating_duration_since(last)
                    .saturating_mul(self.running as u32)
            }))
    }

    fn update(&mut self) {
        let now = Instant::now();
        self.duration = self.elapsed(now);
        self.last = Some(now);
    }

    fn grant(&mut self, ticket: &ExternalWaiter) {
        self.update();
        self.running += 1;
        ticket.granted.store(true, Ordering::Relaxed);
    }
}

/// A shared CPU credit. Keep it until the external work has actually stopped.
#[must_use]
pub struct ExternalPermit {
    shared: Arc<Shared>,
    ticket: Arc<ExternalWaiter>,
}

impl Drop for ExternalPermit {
    fn drop(&mut self) {
        let mut state = self.shared.state.lock();
        if self.ticket.granted.load(Ordering::Relaxed) {
            state.external.update();
            state.external.running -= 1;
            state.schedule.release_external();
            self.shared.handoff(&mut state, Instant::now());
        } else {
            state
                .external
                .queue
                .retain(|w| !Arc::ptr_eq(w, &self.ticket));
        }
        // Let waiting workers run between successive external grants,
        // even on a pool with only one unreserved compute permit.
        if !state.external.queue.is_empty() && !state.schedule.runnable() {
            state.grant_external();
        }
        if state.parked > 0 && state.schedule.runnable() {
            self.shared.work.notify_one();
        }
    }
}

struct State {
    external: External,
    paused: Vec<Option<Pause>>,
    /// Older eligible continuations take precedence over new jobs.
    returning: Vec<usize>,
    blocked_duration: Duration,
    resume_duration: Duration,
    schedule: Box<dyn Schedule>,
    parked: usize,
    /// Some queued job was not startable when pushed, so no worker was woken for it; a
    /// worker that takes a job then also wakes another if more work is startable.
    deferred: bool,
    waiters: Vec<Waiter>,
    mode: Option<Shutdown>,
    /// Once the pool refuses new work, one thread takes all queued jobs for disposal.
    pending_cancel: bool,
    /// Admitted groups not yet released. A draining pool keeps its workers while any remain.
    groups: usize,
    spawned: usize,
    exited: usize,
}

impl State {
    /// Hand one free permit directly to the oldest supervisor before
    /// taking another Rust job. Wakeups do not race a busy worker for it.
    fn grant_external(&mut self) {
        if self.mode.is_none() && !self.external.queue.is_empty() && self.schedule.try_external() {
            let ticket = self.external.queue.pop_front().unwrap();
            self.external.grant(&ticket);
            ticket.wake.notify_one();
        }
    }

    fn take_shutdown_jobs(&mut self) -> Vec<Job> {
        let mut jobs = Vec::new();
        if std::mem::take(&mut self.pending_cancel) {
            self.schedule.remove_all(&mut jobs);
        }
        jobs
    }
}

/// A worker blocked inside a task, waiting on work of this group and lane.
struct Waiter {
    worker: usize,
    group: u64,
    lane: usize,
}

/// Declare an external wait. A built-in pool worker yields its compute
/// permit, retaining its OS thread and lane/group admission. Calls outside
/// workers and nested calls simply run `wait`; runtime loop guards apply.
///
/// The wait must be able to complete independently of this pool. Release any
/// locks needed by workers *inside* the closure: returning to the caller can
/// wait for a permit, even on panic. Use [`Task::join`] for in-pool dependencies.
#[track_caller]
pub fn blocking<R>(wait: impl FnOnce() -> R) -> R {
    keel_runtime::assert_may_block();
    let (owner, worker) = WORKER.get();
    if owner.is_null() || CURRENT.get().is_none() {
        return wait();
    }
    // SAFETY: the worker thread owns an Arc<Shared> throughout this task;
    // the TLS pointer is used only within that thread's stack frame.
    let shared = unsafe { &*owner };
    {
        let mut state = shared.state.lock();
        if !shared.pause(&mut state, worker, Pause::External(Instant::now())) {
            drop(state);
            return wait();
        }
    }
    struct ReturnPermit<'a>(&'a Shared, usize);
    impl Drop for ReturnPermit<'_> {
        fn drop(&mut self) {
            drop(self.0.resume(self.0.state.lock(), self.1));
        }
    }
    let _permit = ReturnPermit(shared, worker);
    wait()
}

impl Shared {
    fn observe(&self, out: &mut keel_observability::sources::Snapshot) -> bool {
        let Some(state) = self.state.try_lock() else {
            return false;
        };
        let stats = self.snapshot(state);
        out.gauge("pool_external_running", stats.external_running as f64);
        out.gauge("pool_external_waiting", stats.external_waiting as f64);
        out.gauge("pool_workers", stats.threads as f64);
        out.gauge("pool_parallelism", stats.parallelism as f64);
        out.gauge("pool_busy_workers", stats.busy as f64);
        out.gauge("pool_blocked_workers", stats.blocked_workers as f64);
        out.gauge("pool_waiting_workers", stats.waiting_workers as f64);
        out.gauge("pool_queued_tasks", stats.queued_tasks as f64);
        out.gauge("pool_active_groups", stats.active_groups as f64);
        for lane in stats.lanes {
            out.peak(
                "pool_worst_lane_wait_p99_seconds",
                lane.wait_p99.as_secs_f64(),
            );
            out.counter("pool_completed_tasks_total", lane.completed);
            out.counter("pool_long_tasks_total", lane.long_tasks);
        }
        true
    }

    fn snapshot(&self, state: MutexGuard<'_, State>) -> PoolStats {
        let mut stats = PoolStats::default();
        let now = Instant::now();
        state.schedule.stats(now, &mut stats);
        stats.external_running = state.external.running;
        stats.external_waiting = state.external.queue.len();
        stats.external_duration = state.external.elapsed(now);
        stats.parked_workers = state.parked;
        stats.waiting_workers = state.waiters.len();
        stats.resuming_workers = state.returning.len();
        stats.blocked_duration = state.blocked_duration;
        stats.resume_duration = state.resume_duration;
        for pause in state.paused.iter().flatten() {
            match *pause {
                Pause::External(start) => {
                    stats.blocked_workers += 1;
                    stats.blocked_duration += now.saturating_duration_since(start);
                }
                Pause::Returning(start) => {
                    stats.resume_duration += now.saturating_duration_since(start)
                }
                Pause::Join => {}
            }
        }
        drop(state);
        stats.threads = self.threads;
        stats.parallelism = self.parallelism;
        stats.queued_tasks = stats.lanes.iter().map(|lane| lane.queued).sum();
        stats.busy_ratio = stats.busy as f64 / self.threads as f64;
        stats
    }

    /// Transfer available permits before workers pick fresh jobs. Capacity
    /// may be reserved for a later waiter's lane.
    fn handoff(&self, state: &mut State, now: Instant) {
        let mut index = 0;
        while index < state.returning.len() {
            let worker = state.returning[index];
            if state.schedule.try_resume(worker, now) {
                let Some(Pause::Returning(start)) = state.paused[worker].take() else {
                    unreachable!()
                };
                state.resume_duration += now.saturating_duration_since(start);
                state.returning.remove(index);
                self.helpers[worker].notify_one();
            } else {
                index += 1;
            }
        }
    }

    fn pause(&self, state: &mut State, worker: usize, reason: Pause) -> bool {
        if state.paused[worker].is_some() {
            return false;
        }
        let now = Instant::now();
        if !state.schedule.suspend(worker, now) {
            return false;
        }
        state.paused[worker] = Some(reason);
        self.handoff(state, now);
        state.grant_external();
        if state.parked > 0 && state.schedule.runnable() {
            self.work.notify_one();
        }
        true
    }

    fn resume<'a>(&self, mut state: MutexGuard<'a, State>, worker: usize) -> MutexGuard<'a, State> {
        let now = Instant::now();
        if let Some(Pause::External(start)) = state.paused[worker] {
            state.blocked_duration += now.saturating_duration_since(start);
        }
        if state.schedule.try_resume(worker, now) {
            state.paused[worker] = None;
        } else {
            state.paused[worker] = Some(Pause::Returning(now));
            state.returning.push(worker);
            while state.paused[worker].is_some() {
                self.helpers[worker].wait(&mut state);
            }
        }
        state
    }

    fn check(&self, lane: &Lane) {
        assert_eq!(lane.pool, self.id, "{lane:?} belongs to another pool");
    }

    pub(crate) fn worker_index(&self) -> Option<usize> {
        let (pool, index) = WORKER.get();
        std::ptr::eq(pool, self).then_some(index)
    }

    fn notify_waiters(&self, state: &State, wanted: impl Fn(&Waiter) -> bool) {
        for waiter in state.waiters.iter().filter(|waiter| wanted(waiter)) {
            self.helpers[waiter.worker].notify_one();
        }
    }

    /// Why a job of this group cannot be queued, if it cannot.
    fn refusal(state: &State, group: &GroupInner) -> Option<JoinError> {
        if group.cancelled.load(Ordering::Relaxed) {
            return Some(JoinError::Cancelled);
        }
        match state.mode {
            Some(Shutdown::Cancel) => Some(JoinError::Shutdown),
            Some(Shutdown::Drain) if !group.admitted => Some(JoinError::Shutdown),
            _ => None,
        }
    }

    fn submit(&self, job: Job) {
        let mut state = self.state.lock();
        if let Some(error) = Self::refusal(&state, &job.group) {
            drop(state);
            self.dispose(vec![job], error);
            return;
        }
        let JobKey { group, lane, .. } = job.key;
        let queued_at = job.queued_at;
        let startable = state.schedule.push(job, queued_at);
        // Only a parked worker can miss this job; busy workers look for work when they finish.
        state.deferred |= !startable && state.parked > 0;
        let wake = startable && state.parked > 0;
        self.notify_waiters(&state, |waiter| {
            waiter.group == group && waiter.lane == lane
        });
        drop(state);
        // Notify after unlocking so the woken worker does not wait for this lock.
        if wake {
            self.work.notify_one();
        }
    }

    /// Queues jobs of one group and lane together.
    fn submit_batch(&self, jobs: Vec<Job>) {
        let mut state = self.state.lock();
        if let Some(error) = Self::refusal(&state, &jobs[0].group) {
            drop(state);
            self.dispose(jobs, error);
            return;
        }
        let count = jobs.len();
        let JobKey { group, lane, .. } = jobs[0].key;
        let mut startable = false;
        for job in jobs {
            let queued_at = job.queued_at;
            startable = state.schedule.push(job, queued_at);
        }
        state.deferred |= !startable && state.parked > 0;
        let wake = if startable {
            count.min(state.parked)
        } else {
            0
        };
        self.notify_waiters(&state, |waiter| {
            waiter.group == group && waiter.lane == lane
        });
        drop(state);
        for _ in 0..wake {
            self.work.notify_one();
        }
    }

    pub(crate) fn cancel_task(&self, key: JobKey) {
        let job = {
            let mut state = self.state.lock();
            if state.mode == Some(Shutdown::Cancel) {
                return;
            }
            let now = Instant::now();
            state.schedule.remove(key, now)
        };
        if let Some(job) = job {
            self.dispose(vec![job], JoinError::Cancelled);
        }
    }

    fn cancel_group(&self, group: &GroupInner) {
        let mut jobs = Vec::new();
        {
            let mut state = self.state.lock();
            group.cancelled.store(true, Ordering::Release);
            if state.mode != Some(Shutdown::Cancel) {
                state.schedule.remove_group(group.id, &mut jobs);
            }
        }
        self.dispose(jobs, JoinError::Cancelled);
    }

    /// The last handle of a group was dropped: cancel what it queued and stop counting it.
    fn release_group(&self, group: &GroupInner) {
        let mut jobs = Vec::new();
        {
            let mut state = self.state.lock();
            group.cancelled.store(true, Ordering::Release);
            if state.mode != Some(Shutdown::Cancel) {
                state.schedule.remove_group(group.id, &mut jobs);
            }
            // `Group::current` can revive a released group's handles; count the release once.
            if group.admitted && !group.released.swap(true, Ordering::Relaxed) {
                state.groups -= 1;
                if state.groups == 0 && state.mode == Some(Shutdown::Drain) {
                    self.work.notify_all();
                }
            }
        }
        self.dispose(jobs, JoinError::Cancelled);
    }

    /// Completes jobs that will never run.
    fn dispose(&self, jobs: Vec<Job>, error: JoinError) {
        if jobs.is_empty() {
            return;
        }
        // A capture may join another cancelled task in its destructor: publish every result
        // before dropping any capture.
        let wakers: Vec<_> = jobs
            .iter()
            .filter_map(|job| job.action.cancel(error.clone()))
            .collect();
        for waker in wakers {
            wake(waker);
        }
        let scopes: Vec<_> = jobs
            .into_iter()
            .filter_map(|job| {
                let Job { action, scope, .. } = job;
                let _ = catch_panic(|| drop(action));
                scope
            })
            .collect();
        let state = self.state.lock();
        for scope in scopes {
            scope.finish(None);
        }
        self.notify_waiters(&state, |_| true);
    }

    fn request_shutdown(&self, mode: Shutdown) {
        let mut state = self.state.lock();
        if state.mode == Some(Shutdown::Cancel) || state.mode == Some(mode) {
            return;
        }
        state.mode = Some(mode);
        state.pending_cancel = mode == Shutdown::Cancel;
        let closing = match mode {
            Shutdown::Drain => DRAINING,
            Shutdown::Cancel => CANCELLING,
        };
        self.closing.store(closing, Ordering::Release);
        for waiter in &state.external.queue {
            waiter.wake.notify_one();
        }
        self.work.notify_all();
        self.notify_waiters(&state, |_| true);
    }

    fn shutdown(&self, mode: Shutdown) {
        self.request_shutdown(mode);
        let jobs = self.state.lock().take_shutdown_jobs();
        self.dispose(jobs, JoinError::Shutdown);
        // A job can own the last handle of another pool whose workers
        // are themselves dropping handles to this one.
        if WORKER.get().0.is_null() {
            let mut state = self.state.lock();
            while state.exited < state.spawned {
                self.exited.wait(&mut state);
            }
        }
    }

    fn worker(&self, index: usize) {
        WORKER.set((self, index));
        let mut state = self.state.lock();
        let mut now = Instant::now();
        loop {
            if state.mode == Some(Shutdown::Cancel) {
                let jobs = state.take_shutdown_jobs();
                drop(state);
                self.dispose(jobs, JoinError::Shutdown);
                break;
            }
            if let Some(job) = state.schedule.next(index, now) {
                // A finish can make deferred work startable beyond what this worker takes.
                let chain = state.deferred && state.parked > 0 && state.schedule.runnable();
                drop(state);
                if chain {
                    self.work.notify_one();
                }
                (state, now) = self.run(job, index);
                continue;
            }
            if state.schedule.is_empty() {
                state.deferred = false;
                if state.mode == Some(Shutdown::Drain) && state.groups == 0 {
                    drop(state);
                    break;
                }
            }
            state.parked += 1;
            self.work.wait(&mut state);
            state.parked -= 1;
            now = Instant::now();
        }
        // Let parked workers observe the empty queue and exit too.
        self.work.notify_all();
        WORKER.set((std::ptr::null(), 0));
    }

    fn exit(&self) {
        let mut state = self.state.lock();
        state.exited += 1;
        self.exited.notify_all();
    }

    /// Runs a job taken from the schedule on this worker and reports its completion.
    /// Returns the lock and the completion time.
    fn run(&self, job: Job, worker: usize) -> (MutexGuard<'_, State>, Instant) {
        let Job {
            key,
            group,
            action,
            scope,
            ..
        } = job;
        let outer = CURRENT.replace(Some((Arc::as_ptr(&group), key.lane)));
        let (waker, panic) = match catch_panic(|| action.run()) {
            Ok(outcome) => (outcome.waker, outcome.panic),
            Err(panic) => (None, Some(panic)),
        };
        CURRENT.set(outer);
        // The producer touches this count on every spawn; release it outside the lock.
        drop(group);
        if let Some(waker) = waker {
            wake(waker);
        }
        // Read the clock before locking to keep the critical section short.
        let now = Instant::now();
        let mut state = self.state.lock();
        state.schedule.finish(worker, now);
        if !state.returning.is_empty() {
            self.handoff(&mut state, Instant::now());
        }
        state.grant_external();
        if let Some(scope) = scope {
            scope.finish(panic);
        }
        self.notify_waiters(&state, |waiter| waiter.group == key.group);
        (state, now)
    }

    /// Runs queued work on this worker until `ready` yields: first the awaited job if it is
    /// still queued, then queued jobs of the same group and lane, otherwise it blocks.
    pub(crate) fn help_until<T>(
        &self,
        worker: usize,
        mut want: Help,
        mut ready: impl FnMut() -> Option<T>,
    ) -> T {
        let mut state = self.state.lock();
        // A nested join from blocking() must own a permit while executing
        // children. The enclosing wait continues once help returns.
        let from_wait = matches!(state.paused[worker], Some(Pause::External(_)));
        if from_wait {
            state = self.resume(state, worker);
        }
        loop {
            if let Some(value) = ready() {
                if from_wait {
                    self.pause(&mut state, worker, Pause::External(Instant::now()));
                }
                return value;
            }
            if state.pending_cancel {
                let jobs = state.take_shutdown_jobs();
                drop(state);
                self.dispose(jobs, JoinError::Shutdown);
                state = self.state.lock();
                continue;
            }
            let now = Instant::now();
            let job = state.schedule.help(worker, want, now);
            // A job that is no longer queued never returns to the queue.
            want.job = None;
            if let Some(job) = job {
                drop(state);
                state = self.run(job, worker).0;
                // A lent job frees lane and group slots, but this worker keeps waiting.
                if state.parked > 0 && state.schedule.runnable() {
                    self.work.notify_one();
                }
                continue;
            }
            state.waiters.push(Waiter {
                worker,
                group: want.group,
                lane: want.lane,
            });
            // A child may be waiting to reclaim this very permit.
            let paused = self.pause(&mut state, worker, Pause::Join);
            self.helpers[worker].wait(&mut state);
            let index = state
                .waiters
                .iter()
                .position(|waiter| waiter.worker == worker)
                .unwrap();
            state.waiters.swap_remove(index);
            if paused {
                state = self.resume(state, worker);
            }
        }
    }
}
