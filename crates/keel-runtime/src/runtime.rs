use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::future::Future;
use std::io;
use std::pin::pin;
use std::rc::Rc;
use std::sync::atomic::{
    AtomicBool, AtomicUsize,
    Ordering::{AcqRel, Acquire, Relaxed, Release, SeqCst},
};
use std::sync::{Arc, OnceLock, Weak, mpsc};
use std::task::{Context, Poll, Wake, Waker};
use std::thread::{self, ThreadId};
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use crate::blocking::{BlockingPool, ThreadStart};
use crate::clock::monotonic_ns;
use crate::cpu::{CpuPlan, set_thread_affinity, thread_affinity};
use crate::event_loop::{Hooks, LoopShared, LoopState, closed};
use crate::spin::SpinPolicy;
use crate::stats::{self, PanicHook, WarningHook};
use crate::sys::{self, TimerSlack};
use crate::task::{self, TaskRef};
use crate::{
    BlockingConfig, BlockingTask, Clock, JoinHandle, PanicReport, RuntimeStats, Source,
    SourceHandle, TaskOpts, Warning, source,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct LoopId(pub usize);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Budget {
    pub timers: usize,
    pub fd_events: usize,
    pub tasks: usize,
}

impl Default for Budget {
    fn default() -> Self {
        Self {
            timers: 1024,
            fd_events: 256,
            tasks: 512,
        }
    }
}

#[derive(Clone, Debug)]
pub struct LoopConfig {
    pub(crate) name: String,
    thread: bool,
    cpus: Option<Vec<usize>>,
    pub(crate) spin: SpinPolicy,
    pub(crate) io_interval: Duration,
    pub(crate) budget: Budget,
    pub(crate) remote_budget: usize,
    pub(crate) source_budget: usize,
    pub(crate) round_budget: Duration,
    pub(crate) latency_stats: bool,
    pub(crate) auto_advance_allowed: bool,
}

impl LoopConfig {
    pub fn thread(name: impl Into<String>) -> Self {
        Self {
            thread: true,
            ..Self::current(name)
        }
    }

    pub fn current(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            thread: false,
            cpus: None,
            spin: SpinPolicy::default(),
            io_interval: Duration::from_micros(10),
            budget: Budget::default(),
            remote_budget: 512,
            source_budget: 256,
            round_budget: Duration::ZERO,
            latency_stats: false,
            auto_advance_allowed: false,
        }
    }

    pub fn cpus(mut self, cpus: impl IntoIterator<Item = usize>) -> Self {
        self.cpus = Some(cpus.into_iter().collect());
        self
    }

    /// Select the idle spin policy. A duration selects a fixed window, with zero disabling spin.
    pub fn spin(mut self, spin: impl Into<SpinPolicy>) -> Self {
        self.spin = spin.into();
        self
    }

    pub fn budget(mut self, budget: Budget) -> Self {
        self.budget = budget;
        self
    }

    /// Limit each phase of remote intake (reversal and adoption) per round.
    /// The default is 512. The limit must be nonzero.
    pub fn remote_budget(mut self, count: usize) -> Self {
        self.remote_budget = count;
        self
    }

    /// Work units available to each Source::drive call (default 256).
    /// Sources select their own unit and charge it with Cx::consume.
    pub fn source_budget(mut self, count: usize) -> Self {
        self.source_budget = count;
        self
    }

    /// Soft elapsed-time budget, measured on the monotonic clock even with a
    /// manual timer clock. Zero (default) disables the time limit. At least one
    /// ready task may enter each round. Callbacks are never forcibly preempted.
    pub fn round_budget(mut self, duration: Duration) -> Self {
        self.round_budget = duration;
        self
    }

    /// Enable detailed latency histograms and remote backlog accounting for
    /// this loop. Disabled by default to avoid queue timestamps and extra atomics.
    pub fn latency_stats(mut self, enabled: bool) -> Self {
        self.latency_stats = enabled;
        self
    }

    /// Minimum interval between nonblocking I/O polls during busy rounds.
    /// A full event batch is followed by a poll on the next round.
    pub fn io_interval(mut self, interval: Duration) -> Self {
        self.io_interval = interval;
        self
    }
}

pub struct Builder {
    loops: Vec<LoopConfig>,
    clock: Clock,
    blocking: BlockingConfig,
    blocking_queue_limit: Option<usize>,
    slow: Duration,
    on_panic: PanicHook,
    on_warning: WarningHook,
    cpus: Option<CpuPlan>,
    signals: Vec<libc::c_int>,
}

impl Default for Builder {
    fn default() -> Self {
        Self {
            loops: Vec::new(),
            clock: Clock::system(),
            blocking: BlockingConfig::default(),
            blocking_queue_limit: None,
            slow: Duration::from_micros(200),
            on_panic: stats::panic_hook(),
            on_warning: stats::warning_hook(),
            cpus: None,
            signals: Vec::new(),
        }
    }
}

impl Builder {
    pub fn add_loop(mut self, lp: LoopConfig) -> Self {
        self.loops.push(lp);
        self
    }

    pub fn blocking(mut self, config: BlockingConfig) -> Self {
        self.blocking = config;
        self
    }

    /// Bound waiting jobs, independently of the number of running workers.
    /// The default is unbounded. On refusal spawn_blocking returns a cancelled task.
    pub fn blocking_queue_limit(mut self, limit: usize) -> Self {
        self.blocking_queue_limit = Some(limit);
        self
    }

    pub fn clock(mut self, clock: Clock) -> Self {
        self.clock = clock;
        self
    }

    pub fn slow_callback(mut self, threshold: Duration) -> Self {
        self.slow = threshold;
        self
    }

    pub fn on_panic(mut self, hook: impl Fn(&PanicReport<'_>) + Send + Sync + 'static) -> Self {
        self.on_panic = Arc::new(hook);
        self
    }

    pub fn on_warning(mut self, hook: impl Fn(&Warning<'_>) + Send + Sync + 'static) -> Self {
        self.on_warning = Arc::new(hook);
        self
    }

    pub fn cpu_plan(mut self, plan: CpuPlan) -> Self {
        self.cpus = Some(plan);
        self
    }

    pub fn block_signals(mut self, signals: &[libc::c_int]) -> Self {
        self.signals.extend_from_slice(signals);
        self
    }

    pub fn build(mut self) -> io::Result<Runtime> {
        let loop_count = self.loops.len();
        if loop_count == 0 {
            return Err(invalid("runtime needs at least one loop"));
        }
        if loop_count != 1 && self.clock.auto() {
            return Err(invalid("manual auto-advance requires one loop"));
        }
        if let Some(plan) = self.cpus {
            if plan.loops.len() != loop_count {
                return Err(invalid("CPU plan and runtime have different loop counts"));
            }
            for (lp, cpus) in self.loops.iter_mut().zip(plan.loops) {
                lp.cpus = Some(cpus);
            }
            self.blocking.cpus = Some(plan.blocking);
        }

        let hooks = Arc::new(Hooks {
            slow_ns: stats::nanos(self.slow),
            on_panic: self.on_panic,
            on_warning: self.on_warning,
            #[cfg(not(debug_assertions))]
            blocking_sites: Mutex::default(),
        });
        let mut loops = Vec::with_capacity(loop_count);
        for (index, mut config) in self.loops.into_iter().enumerate() {
            let Budget {
                timers,
                fd_events,
                tasks,
            } = config.budget;
            if timers == 0
                || tasks == 0
                || config.remote_budget == 0
                || config.source_budget == 0
                || fd_events == 0
                || fd_events > libc::c_int::MAX as usize
            {
                return Err(invalid(
                    "loop budgets must be positive and fd_events must fit a c_int",
                ));
            }
            if config.name.contains('\0') {
                return Err(invalid("loop name cannot contain NUL bytes"));
            }
            config.auto_advance_allowed = loop_count == 1;
            let shared = Arc::new(LoopShared::new(
                LoopId(index),
                config,
                self.clock.clone(),
                hooks.clone(),
            )?);
            loops.push(LoopControl {
                shared,
                owner: Mutex::new(None),
                thread: Mutex::new(None),
            });
        }
        let timeout = self.blocking.shutdown_timeout;
        let blocking_context = Arc::new(OnceLock::<Weak<RuntimeInner>>::new());
        let on_start: ThreadStart = {
            let context = blocking_context.clone();
            Arc::new(move || {
                BLOCKING_RUNTIME.with(|slot| {
                    slot.replace(context.get().and_then(Weak::upgrade));
                });
            })
        };
        let blocking =
            BlockingPool::with_limit(self.blocking, Some(on_start), self.blocking_queue_limit)?;
        sys::block_signals(&self.signals)?;
        let runtime = Runtime {
            inner: Arc::new(RuntimeInner {
                loops,
                clock: self.clock,
                blocking,
                shutdown_timeout: timeout,
                handles: AtomicUsize::new(1),
                stopping: AtomicBool::new(false),
                stopped: AtomicBool::new(false),
            }),
        };
        let weak = Arc::downgrade(&runtime.inner);
        let _ = blocking_context.set(weak.clone());
        for lp in &runtime.inner.loops {
            let _ = lp.shared.runtime.set(weak.clone());
            runtime.inner.clock.register(&lp.shared);
        }
        for lp in &runtime.inner.loops {
            if lp.shared.config.thread {
                lp.start()?;
            }
        }
        keel_observability::sources::register(&runtime.inner, RuntimeInner::observe_blocking);
        keel_observability::sources::register(&runtime.inner, RuntimeInner::observe_loops);
        Ok(runtime)
    }
}

pub struct Runtime {
    inner: Arc<RuntimeInner>,
}

pub(crate) struct RuntimeInner {
    loops: Vec<LoopControl>,
    clock: Clock,
    pub(crate) blocking: BlockingPool,
    shutdown_timeout: Duration,
    handles: AtomicUsize,
    stopping: AtomicBool,
    stopped: AtomicBool,
}

struct LoopControl {
    shared: Arc<LoopShared>,
    owner: Mutex<Option<ThreadId>>,
    thread: Mutex<Option<thread::JoinHandle<()>>>,
}

impl LoopControl {
    fn start(&self) -> io::Result<()> {
        let shared = self.shared.clone();
        let (tx, rx) = mpsc::sync_channel(0);
        let join = thread::Builder::new()
            .name(shared.config.name.clone())
            .spawn(move || {
                let _slack = TimerSlack::set();
                let made = (|| {
                    if let Some(cpus) = &shared.config.cpus {
                        set_thread_affinity(cpus)?;
                    }
                    LoopState::new(shared.clone())
                })();
                match made {
                    Ok(state) => {
                        let owned = OwnedLoop(Local(Rc::new(state)));
                        if tx.send(Ok(())).is_ok() {
                            owned.0.scoped(|| {
                                if let Err(error) = run(&owned.0) {
                                    shared.request_stop();
                                    owned.0.report_failure(&error);
                                }
                            });
                        }
                    }
                    Err(err) => {
                        shared.request_stop();
                        shared.close_notifier();
                        let _ = tx.send(Err(err));
                    }
                }
            })?;
        *self.thread.lock() = Some(join);
        rx.recv().map_err(io::Error::other)?
    }

    fn current(&self) -> io::Result<Local> {
        if self.shared.config.thread {
            return Err(invalid("thread loop cannot run on the calling thread"));
        }
        if Local::with_current(|_| ()).is_some() {
            return Err(invalid(
                "cannot enter a current loop from another runtime callback",
            ));
        }
        let id = self.identity();
        let mut owner = self.owner.lock();
        if owner.is_some_and(|owner| owner != thread::current().id()) {
            return Err(invalid("current loop is bound to another thread"));
        }
        if self.shared.is_closed() {
            drop(owner);
            self.cleanup_on_caller();
            return Err(closed());
        }
        if let Some(local) = OWNED.with(|owned| owned.borrow().get(&id).map(|value| value.0.copy()))
        {
            return Ok(local);
        }
        let local = Local(Rc::new(LoopState::new(self.shared.clone())?));
        *owner = Some(thread::current().id());
        OWNED.with(|owned| owned.borrow_mut().insert(id, OwnedLoop(local.copy())));
        Ok(local)
    }

    fn identity(&self) -> usize {
        Arc::as_ptr(&self.shared).addr()
    }

    fn cleanup_on_caller(&self) {
        // A current loop's !Send state may be destroyed only by its owner. An
        // idle foreign owner cleans up on its next entry or in its TLS destructor.
        if !self.shared.config.thread {
            if self.owner.lock().is_none() {
                self.shared.close_notifier();
            }
            let running = Local::with_current(|local| Arc::ptr_eq(local.shared(), &self.shared));
            if running != Some(true) {
                let _ = OWNED.try_with(|owned| {
                    let stopped = owned.borrow_mut().remove(&self.identity());
                    drop(stopped);
                });
            }
        }
    }

    fn join(&self) {
        let mut slot = self.thread.lock();
        if slot
            .as_ref()
            .is_some_and(|handle| handle.thread().id() == thread::current().id())
        {
            return;
        }
        let handle = slot.take();
        drop(slot);
        if let Some(handle) = handle {
            let _ = handle.join();
        }
    }
}

impl RuntimeInner {
    fn observe_blocking(&self, out: &mut keel_observability::sources::Snapshot) -> bool {
        let Some(blocking) = self.blocking.try_stats() else {
            return false;
        };
        out.gauge("runtime_blocking_queued", blocking.queued as f64);
        out.gauge("runtime_blocking_running", blocking.running as f64);
        out.counter("runtime_blocking_completed_total", blocking.completed);
        out.counter("runtime_blocking_rejected_total", blocking.rejected);
        out.counter("runtime_blocking_cancelled_total", blocking.cancelled);
        out.counter(
            "runtime_blocking_queue_nanoseconds_total",
            stats::nanos(blocking.queue_wait_total),
        );
        true
    }

    fn observe_loops(&self, out: &mut keel_observability::sources::Snapshot) -> bool {
        for lp in &self.loops {
            let shared = &lp.shared;
            let counters = &shared.counters;
            out.gauge(
                "runtime_loops_failed",
                f64::from(counters.failed.load(Relaxed)),
            );
            out.gauge("runtime_tasks", counters.task_count.load(Relaxed) as f64);
            out.gauge("runtime_timers", counters.timer_count.load(Relaxed) as f64);
            out.counter("runtime_loop_rounds_total", counters.rounds.load(Relaxed));
            out.counter(
                "runtime_loop_busy_nanoseconds_total",
                counters.busy.load(Relaxed),
            );
            out.counter(
                "runtime_loop_sleep_nanoseconds_total",
                counters.sleeping.load(Relaxed),
            );
            out.counter(
                "runtime_loop_wakes_total",
                counters.wake_latency_count.load(Relaxed),
            );
            out.counter(
                "runtime_loop_wake_nanoseconds_total",
                counters.wake_latency_total.load(Relaxed),
            );
            out.peak(
                "runtime_loop_wake_max_seconds",
                counters.wake_latency_max.load(Relaxed) as f64 * 1e-9,
            );
            out.counter(
                "runtime_slow_callbacks_total",
                counters.slow_callbacks.load(Relaxed),
            );
            out.counter(
                "runtime_blocking_calls_total",
                counters.blocking_on_loop.load(Relaxed),
            );
            out.counter(
                "runtime_task_yields_total",
                counters.task_yields.load(Relaxed),
            );
            out.counter(
                "runtime_time_yields_total",
                counters.time_yields.load(Relaxed),
            );
            if let Some(stats) = &shared.latency {
                let latency = stats.snapshot();
                out.gauge("runtime_remote_depth", latency.remote_depth as f64);
                for (key, histogram) in [
                    ("runtime_loop_worst_wake_p99_seconds", latency.wake),
                    ("runtime_loop_worst_ready_p99_seconds", latency.ready),
                    ("runtime_loop_worst_callback_p99_seconds", latency.callback),
                    (
                        "runtime_loop_worst_timer_p99_seconds",
                        latency.timer_overshoot,
                    ),
                ] {
                    if let Some(value) = histogram.percentile(99.) {
                        out.peak(key, value.as_secs_f64());
                    }
                }
            }
        }
        true
    }

    fn shutdown(&self) {
        // Two different runtimes may shut each other down from callbacks.
        // No loop or blocking worker may synchronously join another pool.
        let internal = crate::on_loop()
            || BLOCKING_RUNTIME
                .try_with(|slot| slot.borrow().is_some())
                .unwrap_or(false);
        let first = !self.stopping.swap(true, AcqRel);
        if first {
            for lp in &self.loops {
                lp.shared.request_stop();
            }
        }
        for lp in &self.loops {
            if lp.shared.is_closed() {
                lp.cleanup_on_caller();
            }
        }
        if first {
            self.blocking.close();
            self.stopped.store(true, Release);
        }
        if !internal && self.stopped.load(Acquire) {
            for lp in &self.loops {
                lp.join();
            }
            self.blocking.shutdown(self.shutdown_timeout);
        }
    }

    fn loop_handle(&self, id: LoopId) -> LoopHandle {
        LoopHandle(self.loops[id.0].shared.clone())
    }
}

impl Clone for Runtime {
    fn clone(&self) -> Self {
        if self.inner.handles.fetch_add(1, Relaxed) > isize::MAX as usize {
            std::process::abort();
        }
        Self {
            inner: self.inner.clone(),
        }
    }
}

impl Drop for Runtime {
    fn drop(&mut self) {
        if self.inner.handles.fetch_sub(1, AcqRel) == 1 {
            self.shutdown();
        }
    }
}

impl Runtime {
    pub fn builder() -> Builder {
        Builder::default()
    }

    pub fn current_thread() -> io::Result<Self> {
        Self::builder()
            .add_loop(LoopConfig::current("main"))
            .build()
    }

    pub fn loop_handle(&self, id: LoopId) -> LoopHandle {
        self.inner.loop_handle(id)
    }

    pub fn loops(&self) -> impl ExactSizeIterator<Item = LoopHandle> + '_ {
        self.inner
            .loops
            .iter()
            .map(|lp| LoopHandle(lp.shared.clone()))
    }

    pub fn block_on<F: Future>(&self, id: LoopId, future: F) -> io::Result<F::Output> {
        self.enter(id, |local| drive(local, future))
    }

    pub fn run_on_current(&self, id: LoopId) -> io::Result<()> {
        match self.enter(id, run) {
            Err(err) if err.kind() == io::ErrorKind::BrokenPipe => Ok(()),
            result => result,
        }
    }

    fn enter<T>(&self, id: LoopId, f: impl FnOnce(&Local) -> io::Result<T>) -> io::Result<T> {
        let lp = self
            .inner
            .loops
            .get(id.0)
            .ok_or_else(|| invalid("unknown loop id"))?;
        let _affinity = Affinity::set(lp.shared.config.cpus.as_deref())?;
        let local = lp.current()?;
        let _slack = TimerSlack::set();
        let result = local.scoped(|| f(&local));
        if lp.shared.is_closed() {
            lp.cleanup_on_caller();
        }
        result
    }

    pub fn spawn_blocking<F, R>(&self, f: F) -> BlockingTask<R>
    where
        F: FnOnce() -> R + Send + 'static,
        R: Send + 'static,
    {
        self.inner.blocking.spawn(f)
    }

    /// Apply admission control and an optional latest start time on the system
    /// clock. A queued task past its deadline is cancelled when dequeued. A job
    /// that has started runs to completion even if the caller stops waiting.
    pub fn try_spawn_blocking<F, R>(
        &self,
        deadline: Option<Instant>,
        f: F,
    ) -> Result<BlockingTask<R>, crate::BlockingError>
    where
        F: FnOnce() -> R + Send + 'static,
        R: Send + 'static,
    {
        self.inner.blocking.try_spawn(deadline, f)
    }

    pub fn stats(&self) -> RuntimeStats {
        let mut blocking_on_loop = 0;
        let loops = self
            .inner
            .loops
            .iter()
            .map(|lp| {
                let shared = &lp.shared;
                let stats = shared.counters.snapshot(
                    shared.id,
                    &shared.config.name,
                    shared.latency.as_deref(),
                );
                blocking_on_loop += stats.blocking_on_loop;
                stats
            })
            .collect();
        RuntimeStats {
            loops,
            blocking: self.inner.blocking.stats(),
            blocking_on_loop,
        }
    }

    pub fn clock(&self) -> Clock {
        self.inner.clock.clone()
    }

    /// Close every loop and cancel queued blocking jobs. Calls from runtime
    /// threads request shutdown only. An external owner can call again to join.
    pub fn shutdown(&self) {
        self.inner.shutdown();
    }
}

struct Affinity(Option<Vec<usize>>);

impl Affinity {
    fn set(cpus: Option<&[usize]>) -> io::Result<Self> {
        if let Some(cpus) = cpus {
            let previous = thread_affinity()?;
            set_thread_affinity(cpus)?;
            Ok(Self(Some(previous)))
        } else {
            Ok(Self(None))
        }
    }
}

impl Drop for Affinity {
    fn drop(&mut self) {
        if let Some(cpus) = &self.0 {
            let _ = set_thread_affinity(cpus);
        }
    }
}

#[derive(Clone)]
pub struct LoopHandle(Arc<LoopShared>);

impl LoopHandle {
    pub fn id(&self) -> LoopId {
        self.0.id
    }

    pub fn name(&self) -> &str {
        &self.0.config.name
    }

    pub fn spawn<F>(&self, future: F) -> JoinHandle<F::Output>
    where
        F: Future + Send + 'static,
        F::Output: Send,
    {
        self.spawn_with(TaskOpts::default(), future)
    }

    pub fn spawn_with<F>(&self, opts: TaskOpts, future: F) -> JoinHandle<F::Output>
    where
        F: Future + Send + 'static,
        F::Output: Send,
    {
        self.spawn_local_with(opts, move || future)
    }

    /// Builds the future on this loop. Its output can be joined from the caller.
    pub fn spawn_local<F, Make>(&self, make: Make) -> JoinHandle<F::Output>
    where
        F: Future + 'static,
        F::Output: Send,
        Make: FnOnce() -> F + Send + 'static,
    {
        self.spawn_local_with(TaskOpts::default(), make)
    }

    pub fn spawn_local_with<F, Make>(&self, opts: TaskOpts, make: Make) -> JoinHandle<F::Output>
    where
        F: Future + 'static,
        F::Output: Send,
        Make: FnOnce() -> F + Send + 'static,
    {
        self.dispatch(|local| TaskRef::future(&self.0, local.map(Local::pool), opts, make))
    }

    pub fn attach<S: Source + Send>(&self, source: S) -> SourceHandle {
        self.attach_with(move || source)
    }

    /// Wait for registration from a synchronous service owner. A current-thread
    /// loop must instead be driven by block_on and SourceHandle::attached().
    pub fn attach_blocking<S: Source + Send>(&self, source: S) -> io::Result<SourceHandle> {
        if crate::on_loop() || !self.0.config.thread {
            return Err(invalid(
                "attach_blocking requires an external caller and a dedicated loop",
            ));
        }
        let handle = self.attach(source);
        let observer = handle.clone();
        let (tx, rx) = mpsc::sync_channel(1);
        drop(self.spawn(async move {
            let _ = tx.send(observer.attached().await);
        }));
        match rx.recv() {
            Ok(Ok(())) => Ok(handle),
            Ok(Err(err)) => Err(io::Error::other(err)),
            Err(_) => Err(closed()),
        }
    }

    pub fn attach_with<S: Source>(
        &self,
        make: impl FnOnce() -> S + Send + 'static,
    ) -> SourceHandle {
        self.dispatch(|local| source::prepare(&self.0, local.map(Local::pool), None, make))
    }

    pub fn attach_with_opts<S: Source>(
        &self,
        opts: TaskOpts,
        make: impl FnOnce() -> S + Send + 'static,
    ) -> SourceHandle {
        self.dispatch(|local| source::prepare(&self.0, local.map(Local::pool), Some(opts), make))
    }

    pub fn post(&self, f: impl FnOnce(&Local) + Send + 'static) {
        // The remote task cell carries the closure until the target can run it.
        self.dispatch(|local| {
            let task = TaskRef::detached(&self.0, local.map(Local::pool), move || async move {
                f(&Local::current());
            });
            (task, ())
        });
    }

    fn dispatch<T>(&self, prepare: impl FnOnce(Option<&Local>) -> (TaskRef, T)) -> T {
        let mut prepare = Some(prepare);
        if let Some(Some(output)) = Local::with_current(|local| {
            if !Arc::ptr_eq(local.shared(), &self.0) {
                return None;
            }
            let (task, output) = prepare.take().unwrap()(Some(local));
            local.adopt(task);
            Some(output)
        }) {
            return output;
        }
        let (task, output) = prepare.unwrap()(None);
        self.0.submit(task);
        output
    }
}

/// The current loop's local operations. A Local stays on its owning thread.
pub struct Local(pub(crate) Rc<LoopState>);

struct OwnedLoop(Local);

impl Drop for OwnedLoop {
    fn drop(&mut self) {
        self.0.scoped(|| self.0.cleanup());
    }
}

thread_local! {
    static CURRENT: Cell<*const Local> = const { Cell::new(std::ptr::null()) };
    static OWNED: RefCell<HashMap<usize, OwnedLoop>> = RefCell::new(HashMap::new());
    static BLOCKING_RUNTIME: RefCell<Option<Arc<RuntimeInner>>> = const { RefCell::new(None) };
}

impl Local {
    fn copy(&self) -> Self {
        Self(self.0.clone())
    }

    pub fn current() -> Self {
        Self::with_current(Self::copy).expect("operation requires a runtime loop")
    }

    pub(crate) fn with_current<R>(f: impl FnOnce(&Local) -> R) -> Option<R> {
        let current = CURRENT.try_with(Cell::get).ok()?;
        // SAFETY: scoped keeps this Local alive until the TLS slot is restored.
        unsafe { current.as_ref() }.map(f)
    }

    fn scoped<R>(&self, f: impl FnOnce() -> R) -> R {
        struct Restore(*const Local);
        impl Drop for Restore {
            fn drop(&mut self) {
                let _ = CURRENT.try_with(|current| current.set(self.0));
            }
        }
        let _restore = Restore(
            CURRENT
                .try_with(|current| current.replace(self))
                .unwrap_or(std::ptr::null()),
        );
        f()
    }

    pub fn id(&self) -> LoopId {
        self.shared().id
    }

    pub fn loop_handle(&self) -> LoopHandle {
        LoopHandle(self.shared().clone())
    }

    pub fn spawn_local<F: Future + 'static>(&self, future: F) -> JoinHandle<F::Output> {
        self.spawn_local_with(TaskOpts::default(), future)
    }

    pub fn spawn_local_with<F: Future + 'static>(
        &self,
        opts: TaskOpts,
        future: F,
    ) -> JoinHandle<F::Output> {
        self.assert_current();
        let (task, join) = TaskRef::future(self.shared(), Some(self.pool()), opts, move || future);
        self.adopt(task);
        join
    }

    pub fn attach<S: Source>(&self, source: S) -> SourceHandle {
        self.assert_current();
        let (task, handle) =
            source::prepare(self.shared(), Some(self.pool()), None, move || source);
        self.adopt(task);
        handle
    }

    pub fn attach_with_opts<S: Source>(&self, opts: TaskOpts, source: S) -> SourceHandle {
        self.assert_current();
        let (task, handle) =
            source::prepare(self.shared(), Some(self.pool()), Some(opts), move || source);
        self.adopt(task);
        handle
    }

    fn assert_current(&self) {
        assert!(
            Self::with_current(|current| Rc::ptr_eq(&self.0, &current.0)) == Some(true),
            "operation requires its owning runtime loop"
        );
    }
}

struct RootWake {
    shared: Arc<LoopShared>,
    ready: AtomicBool,
    live: AtomicBool,
}

impl Wake for RootWake {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        if self.live.load(SeqCst)
            && !self.ready.swap(true, SeqCst)
            && Local::with_current(|local| Arc::ptr_eq(local.shared(), &self.shared)) != Some(true)
        {
            self.shared.signal();
        }
    }
}

fn run(local: &Local) -> io::Result<()> {
    while !local.shared().is_closed() {
        let round = local.round()?;
        local.idle(round, || false)?;
    }
    Ok(())
}

fn drive<F: Future>(local: &Local, future: F) -> io::Result<F::Output> {
    struct Reset(Arc<RootWake>);
    impl Drop for Reset {
        fn drop(&mut self) {
            self.0.live.store(false, SeqCst);
        }
    }
    let wake = Arc::new(RootWake {
        shared: local.shared().clone(),
        ready: AtomicBool::new(true),
        live: AtomicBool::new(true),
    });
    let _reset = Reset(wake.clone());
    let waker = Waker::from(wake.clone());
    let result = task::caught(|| {
        let mut future = pin!(future);
        loop {
            if local.shared().is_closed() {
                return Err(closed());
            }
            let round = local.round()?;
            if local.shared().is_closed() {
                return Err(closed());
            }
            if wake.ready.swap(false, SeqCst) {
                let started = monotonic_ns();
                let polled =
                    task::caught(|| future.as_mut().poll(&mut Context::from_waker(&waker)));
                local.record_root(monotonic_ns() - started);
                match polled {
                    Ok(Poll::Ready(output)) => return Ok(output),
                    Ok(Poll::Pending) => {}
                    Err(message) => {
                        local.report_root_panic(&message);
                        return Err(io::Error::other(message));
                    }
                }
            }
            local.idle(round, || wake.ready.load(SeqCst))?;
        }
    })
    .unwrap_or_else(|message| {
        local.report_root_panic(&message);
        Err(io::Error::other(message))
    });
    local.finish_drive();
    result
}

fn current_runtime() -> Arc<RuntimeInner> {
    let on_loop = Local::with_current(|local| local.0.runtime.borrow().clone()).flatten();
    on_loop
        .or_else(|| {
            BLOCKING_RUNTIME
                .try_with(|runtime| runtime.borrow().clone())
                .ok()
                .flatten()
        })
        .expect("operation requires a runtime loop or blocking worker")
}

pub fn loop_handle(id: LoopId) -> LoopHandle {
    current_runtime().loop_handle(id)
}

/// End the current poll and requeue this task behind other ready work.
pub async fn yield_now() {
    let mut yielded = false;
    std::future::poll_fn(|cx| {
        if yielded {
            Poll::Ready(())
        } else {
            yielded = true;
            cx.waker().wake_by_ref();
            Poll::Pending
        }
    })
    .await
}

pub fn spawn<F>(future: F) -> JoinHandle<F::Output>
where
    F: Future + Send + 'static,
    F::Output: Send,
{
    Local::current().spawn_local(future)
}

pub fn spawn_local<F: Future + 'static>(future: F) -> JoinHandle<F::Output> {
    Local::current().spawn_local(future)
}

pub fn spawn_blocking<F, R>(f: F) -> BlockingTask<R>
where
    F: FnOnce() -> R + Send + 'static,
    R: Send + 'static,
{
    current_runtime().blocking.spawn(f)
}

/// Returns the time sampled at the start of the current loop round.
/// Outside a loop, reads the blocking worker's clock or the system clock.
/// Relative timers such as [`crate::sleep`] read the clock at construction.
pub fn now() -> Instant {
    now_with(Local::now)
}

pub(crate) fn clock_now() -> Instant {
    now_with(|local| local.shared().clock.now())
}

fn now_with(read: impl FnOnce(&Local) -> Instant) -> Instant {
    Local::with_current(read).unwrap_or_else(|| {
        BLOCKING_RUNTIME
            .try_with(|runtime| {
                runtime
                    .borrow()
                    .as_ref()
                    .map_or_else(Instant::now, |rt| rt.clock.now())
            })
            .unwrap_or_else(|_| Instant::now())
    })
}

fn invalid(msg: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, msg)
}
