mod fd;

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
#[cfg(not(debug_assertions))]
use std::collections::HashSet;
use std::io;
use std::os::fd::{AsRawFd, OwnedFd, RawFd};
use std::ptr::NonNull;
use std::sync::atomic::{
    AtomicBool, AtomicI32, AtomicU64, AtomicUsize,
    Ordering::{AcqRel, Relaxed, SeqCst},
};
use std::sync::{Arc, OnceLock, Weak};
use std::task::{Context, Poll, Waker};
use std::time::{Duration, Instant};

use parking_lot::Mutex;

pub(crate) use self::fd::Direction;
use self::fd::{Fds, Notify};
use crate::clock::{Monotonic, monotonic_ns};
use crate::queue::{self, Fifo, Link, Stack};
use crate::runtime::RuntimeInner;
use crate::spin::{IdleEnd, SpinPolicy, Spinner};
use crate::stats::{self, Counters, PanicHook, TaskNanos, TaskSnapshot, WarningHook};
use crate::sys::{self, Epoll, TimerFd};
use crate::task::{self, CLASSES, EXPIRED, TaskPool, TaskRef};
use crate::wheel::{TimerKey, Wheel};
use crate::{
    Budget, Clock, FdKey, Interest, Local, LoopConfig, LoopId, PanicReport, Priority, Ready,
    TaskKind, Warning,
};

const EVENTFD: u64 = 0;
const TIMERFD: u64 = 1;
// Bound the time a sleeping loop needs to observe closure if eventfd cannot
// wake it. An otherwise idle loop rechecks once per second.
const NOTIFIER_FAILURE_WAIT_MS: libc::c_int = 1_000;
const DEFAULT_TASK: usize = 0;
const ROOT_TASK: usize = 1;

pub(crate) struct Hooks {
    pub(crate) slow_ns: u64,
    pub(crate) on_panic: PanicHook,
    pub(crate) on_warning: WarningHook,
    #[cfg(not(debug_assertions))]
    pub(crate) blocking_sites: Mutex<HashSet<&'static std::panic::Location<'static>>>,
}

// Keep the producer's wake and queue state together. Recording a loop's
// counters must not invalidate the cache line used to submit its next task.
#[repr(C, align(64))]
pub(crate) struct LoopShared {
    remote: Stack,
    changed: AtomicU64,
    producer_writes: AtomicU64,
    producer_suppressed: AtomicU64,
    first_write: AtomicU64,
    pub(crate) latency: Option<Box<crate::latency::LatencyCounters>>,
    notifier_error: AtomicI32,
    sleeping: AtomicBool,
    closed: AtomicBool,
    pub(crate) id: LoopId,
    pub(crate) config: LoopConfig,
    pub(crate) clock: Clock,
    pub(crate) hooks: Arc<Hooks>,
    pub(crate) runtime: OnceLock<Weak<RuntimeInner>>,
    pub(crate) counters: Counters,
    returned: [Stack; CLASSES],
    return_count: [AtomicUsize; CLASSES],
    notify: Mutex<Option<OwnedFd>>,
}

impl LoopShared {
    pub(crate) fn new(
        id: LoopId,
        config: LoopConfig,
        clock: Clock,
        hooks: Arc<Hooks>,
    ) -> io::Result<Self> {
        Ok(Self {
            latency: config.latency_stats.then(Box::default),
            id,
            config,
            clock,
            hooks,
            runtime: OnceLock::new(),
            counters: Counters::default(),
            remote: Stack::new(),
            returned: std::array::from_fn(|_| Stack::new()),
            return_count: std::array::from_fn(|_| AtomicUsize::new(0)),
            sleeping: AtomicBool::new(false),
            closed: AtomicBool::new(false),
            changed: AtomicU64::new(0),
            producer_writes: AtomicU64::new(0),
            producer_suppressed: AtomicU64::new(0),
            notify: Mutex::new(Some(sys::eventfd()?)),
            first_write: AtomicU64::new(0),
            notifier_error: AtomicI32::new(0),
        })
    }

    pub(crate) fn is_closed(&self) -> bool {
        self.closed.load(SeqCst)
    }

    pub(crate) fn submit(&self, task: TaskRef) {
        if self.is_closed() {
            discard(task);
            return;
        }
        if let Some(latency) = &self.latency {
            latency.remote_depth.fetch_add(1, Relaxed);
        }
        // SAFETY: scheduling transfers one reference and exclusive use of its link.
        unsafe { self.remote.push(task.into_link()) };
        if self.is_closed() {
            self.discard_remote();
        } else {
            self.notify_work(false);
        }
    }

    pub(crate) fn return_block(&self, class: usize, link: NonNull<Link>) {
        // Reserve before publication. Each detached chain retains its
        // reservation until recycled, even during concurrent shutdown.
        // Only Stack synchronizes ownership of the block itself.
        if self.is_closed()
            || self.return_count[class]
                .fetch_update(Relaxed, Relaxed, |n| {
                    (n < task::cache_capacity(class)).then_some(n + 1)
                })
                .is_err()
        {
            task::free_block(class, link);
            return;
        }
        // SAFETY: the block's last reference was already released.
        unsafe { self.returned[class].push(link.as_ptr()) };
        if self.is_closed() {
            self.discard_returned();
        }
    }

    fn notify_work(&self, defer_cleanup: bool) {
        if !self.sleeping.swap(false, SeqCst) {
            self.producer_suppressed.fetch_add(1, Relaxed);
            return;
        }
        // Keep the descriptor open across the write so a stale producer
        // cannot write to a descriptor number reused by another resource.
        let notify = self.notify.lock();
        let Some(fd) = &*notify else { return };
        if let Err(error) = self.write_notification(fd) {
            let errno = error.raw_os_error().unwrap_or(libc::EIO);
            // Publish the error before closure so the owner can report it.
            let _ = self
                .notifier_error
                .compare_exchange(0, errno, Relaxed, Relaxed);
            self.closed.store(true, SeqCst);
            drop(notify);
            // A manual clock can signal with its lock held. Let the owner
            // cancel queued tasks on that path because destructors can reenter.
            if !defer_cleanup {
                self.discard_queued();
            }
        }
    }

    /// Wakes the loop for a state change that has no entry in the remote queue.
    pub(crate) fn signal(&self) {
        if !self.is_closed() {
            self.changed.fetch_add(1, SeqCst);
            self.notify_work(self.clock.is_manual());
        }
    }

    fn take_signal(&self, until: u64) -> Option<u64> {
        let written = self.first_write.load(Relaxed);
        if written == 0 || written > until {
            return None;
        }
        self.first_write
            .compare_exchange(written, 0, Relaxed, Relaxed)
            .ok()
    }

    fn write_notification(&self, fd: &OwnedFd) -> io::Result<()> {
        // Publish before the syscall so a loop can account for the wake
        // without waiting for its producer.
        let started = monotonic_ns();
        let new_timestamp = self
            .first_write
            .compare_exchange(0, started, Relaxed, Relaxed)
            .is_ok();
        let result = match sys::write_event(fd) {
            // Clear the saturated counter so the retry can deliver a fresh edge.
            Ok(false) => sys::drain_event(fd).and_then(|()| sys::write_event(fd)),
            result => result,
        };
        if matches!(result, Ok(true)) {
            self.producer_writes.fetch_add(1, Relaxed);
        } else if new_timestamp {
            let _ = self
                .first_write
                .compare_exchange(started, 0, Relaxed, Relaxed);
        }
        result.map(|_| ())
    }

    pub(crate) fn request_stop(&self) {
        if !self.closed.swap(true, SeqCst) {
            self.notify_work(false);
        }
        self.discard_queued();
    }

    fn discard_queued(&self) {
        self.discard_remote();
        self.discard_returned();
    }

    fn received(&self) {
        if let Some(latency) = &self.latency {
            latency.remote_depth.fetch_sub(1, Relaxed);
        }
    }

    fn discard_remote(&self) {
        let mut head = self.remote.take();
        while !head.is_null() {
            // SAFETY: the swapped chain holds an owned task reference per link.
            let task = unsafe { TaskRef::from_link(head) };
            head = unsafe { queue::next(head) };
            self.received();
            discard(task);
        }
    }

    fn discard_returned(&self) {
        self.drain_returned(task::free_block);
    }

    pub(crate) fn drain_returned(&self, mut recycle: impl FnMut(usize, NonNull<Link>)) -> bool {
        let mut returned = false;
        for (class, stack) in self.returned.iter().enumerate() {
            if stack.is_empty() {
                continue;
            }
            let mut head = stack.take();
            let mut drained = 0;
            while let Some(node) = NonNull::new(head) {
                // SAFETY: the swapped chain owns every block until it is recycled.
                head = unsafe { queue::next(head) };
                recycle(class, node);
                drained += 1;
            }
            if drained != 0 {
                self.return_count[class].fetch_sub(drained, Relaxed);
                returned = true;
            }
        }
        returned
    }

    pub(crate) fn close_notifier(&self) {
        self.notify.lock().take();
    }
}

fn discard(task: TaskRef) {
    if !task.is_adopted() {
        task.finish(None);
    }
}

enum Timer {
    Source(TaskRef),
    Sleep(Waker),
}

pub(crate) struct LoopState {
    pub(crate) shared: Arc<LoopShared>,
    pub(crate) runtime: RefCell<Option<Arc<RuntimeInner>>>,
    epoll: RefCell<Option<Epoll>>,
    timerfd: RefCell<Option<TimerFd>>,
    armed: Cell<Option<Instant>>,
    events: RefCell<Vec<libc::epoll_event>>,
    pending_events: Cell<usize>,
    fds: RefCell<Fds>,
    last_io_poll: Cell<u64>,
    more_io: Cell<bool>,
    io_interval_ns: u64,
    round_budget_ns: u64,
    incoming: RefCell<queue::Batch>,
    // Slot-indexed so timestamping does not enlarge the normal task cell.
    ready_at: Option<RefCell<Vec<u64>>>,
    spinner: RefCell<Spinner>,
    wheel: RefCell<Option<Wheel<Timer>>>,
    due: RefCell<Vec<Timer>>,
    monotonic: Monotonic,
    manual_now: Cell<Option<Instant>>,
    round_start: Cell<u64>,
    active_since: Cell<Option<u64>>,
    resumed_at: Cell<Option<u64>>,
    entry_start: Cell<u64>,
    tasks: RefCell<Tasks>,
    ready: RefCell<ReadyQueues>,
    pool: TaskPool,
    stats: RefCell<LocalStats>,
    cleaned: Cell<bool>,
}

struct ReadyQueues {
    high: Fifo,
    normal: Fifo,
    high_streak: usize,
}

impl ReadyQueues {
    fn push(&mut self, task: TaskRef) {
        let queue = match task.priority() {
            Priority::High => &mut self.high,
            Priority::Normal => &mut self.normal,
        };
        // SAFETY: the scheduled task transfers its reference and its link.
        unsafe { queue.push(task.into_link()) };
    }

    fn pop(&mut self) -> Option<TaskRef> {
        // Bound the initial high-priority burst across rounds, including with a
        // task budget of one, so a self-rescheduling task can't starve Normal.
        if (self.high_streak < 32 || self.normal.is_empty())
            && let Some(link) = self.high.pop()
        {
            self.high_streak = (self.high_streak + 1).min(32);
            // SAFETY: the removed link carries one owned reference.
            return Some(unsafe { TaskRef::from_link(link) });
        }
        self.high_streak = 0;
        self.normal.pop().map(|link| {
            // SAFETY: the removed link carries one owned reference.
            unsafe { TaskRef::from_link(link) }
        })
    }

    fn is_empty(&self) -> bool {
        self.high.is_empty() && self.normal.is_empty()
    }
}

struct LocalStats {
    slots: HashMap<Arc<str>, usize>,
    last_static: Option<(&'static str, usize)>,
    tasks: TaskSnapshot,
    published: u64,
    entries: u64,
    slow_callbacks: u64,
    dirty: bool,
}

impl LocalStats {
    fn slot(&mut self, name: &str) -> usize {
        if let Some(&index) = self.slots.get(name) {
            return index;
        }
        let name: Arc<str> = Arc::from(name);
        let index = self.tasks.len();
        self.slots.insert(name.clone(), index);
        self.tasks.push((name, TaskNanos::default()));
        index
    }
}

enum TaskSlot {
    Occupied(TaskRef),
    Free(usize),
}

#[derive(Default)]
struct Tasks {
    slots: Vec<TaskSlot>,
    free: usize,
    len: usize,
}

impl Tasks {
    fn insert(&mut self, task: TaskRef) {
        let index = self.free;
        task.table_slot().set(index);
        if index == self.slots.len() {
            self.free += 1;
            self.slots.push(TaskSlot::Occupied(task));
        } else {
            let TaskSlot::Free(next) = self.slots[index] else {
                unreachable!("free list contains an occupied task");
            };
            self.free = next;
            self.slots[index] = TaskSlot::Occupied(task);
        }
        self.len += 1;
    }

    fn remove(&mut self, index: usize) -> TaskRef {
        let TaskSlot::Occupied(task) =
            std::mem::replace(&mut self.slots[index], TaskSlot::Free(self.free))
        else {
            unreachable!("removing an unoccupied task slot");
        };
        self.free = index;
        self.len -= 1;
        task
    }
}

impl LoopState {
    pub(crate) fn new(shared: Arc<LoopShared>) -> io::Result<Self> {
        let epoll = Epoll::new()?;
        {
            let notify = shared.notify.lock();
            let fd = notify.as_ref().ok_or_else(closed)?;
            epoll.update(
                libc::EPOLL_CTL_ADD,
                fd.as_raw_fd(),
                EVENTFD,
                Interest::READABLE.events() | libc::EPOLLET as u32,
            )?;
        }
        let timerfd = if shared.clock.is_manual() {
            None
        } else {
            let timer = TimerFd::new()?;
            epoll.update(
                libc::EPOLL_CTL_ADD,
                timer.fd.as_raw_fd(),
                TIMERFD,
                Interest::READABLE.events() | libc::EPOLLET as u32,
            )?;
            Some(timer)
        };
        let Budget {
            timers,
            fd_events,
            tasks,
        } = shared.config.budget;
        let monotonic = Monotonic::new();
        let started = monotonic_ns();
        let manual_now = shared.clock.manual_now();
        let now = manual_now.unwrap_or_else(|| monotonic.at(started));
        let mut stats = LocalStats {
            slots: HashMap::new(),
            last_static: None,
            tasks: Vec::new(),
            published: started,
            entries: 0,
            slow_callbacks: 0,
            dirty: false,
        };
        assert_eq!(stats.slot("task"), DEFAULT_TASK);
        assert_eq!(stats.slot("block_on"), ROOT_TASK);
        Ok(Self {
            io_interval_ns: stats::nanos(shared.config.io_interval),
            round_budget_ns: stats::nanos(shared.config.round_budget),
            incoming: RefCell::new(queue::Batch::default()),
            ready_at: shared.config.latency_stats.then(RefCell::default),
            spinner: RefCell::new(Spinner::new(shared.config.spin)),
            runtime: RefCell::new(shared.runtime.get().and_then(Weak::upgrade)),
            shared,
            epoll: RefCell::new(Some(epoll)),
            timerfd: RefCell::new(timerfd),
            armed: Cell::new(None),
            events: RefCell::new(vec![libc::epoll_event { events: 0, u64: 0 }; fd_events]),
            pending_events: Cell::new(0),
            fds: RefCell::new(Fds::default()),
            last_io_poll: Cell::new(0),
            more_io: Cell::new(false),
            wheel: RefCell::new(Some(Wheel::with_capacity(now, timers))),
            due: RefCell::new(Vec::with_capacity(timers)),
            monotonic,
            manual_now: Cell::new(manual_now),
            round_start: Cell::new(started),
            active_since: Cell::new(None),
            resumed_at: Cell::new(None),
            entry_start: Cell::new(started),
            tasks: RefCell::new(Tasks {
                slots: Vec::with_capacity(tasks),
                ..Tasks::default()
            }),
            ready: RefCell::new(ReadyQueues {
                high: Fifo::new(),
                normal: Fifo::new(),
                high_streak: 0,
            }),
            pool: TaskPool::new(),
            stats: RefCell::new(stats),
            cleaned: Cell::new(false),
        })
    }
}

impl Local {
    pub(crate) fn shared(&self) -> &Arc<LoopShared> {
        &self.0.shared
    }

    pub(crate) fn pool(&self) -> &TaskPool {
        &self.0.pool
    }

    pub(crate) fn enqueue(&self, task: TaskRef) {
        if let Some(ready_at) = &self.0.ready_at {
            let slot = task.table_slot().get();
            let mut times = ready_at.borrow_mut();
            if slot >= times.len() {
                times.resize(slot + 1, 0);
            }
            times[slot] = monotonic_ns();
        }
        self.0.ready.borrow_mut().push(task);
    }

    pub(crate) fn adopt(&self, task: TaskRef) {
        task.stats_slot().set(self.static_slot(task.name()));
        if self.shared().is_closed() {
            task.finish(Some(self));
        } else {
            self.0.tasks.borrow_mut().insert(task.clone());
            self.enqueue(task);
        }
    }

    pub(crate) fn remove_task(&self, task: &TaskRef) {
        let index = task.table_slot().replace(usize::MAX);
        let entry = self.0.tasks.borrow_mut().remove(index);
        drop(entry);
    }

    pub fn now(&self) -> Instant {
        self.0
            .manual_now
            .get()
            .unwrap_or_else(|| self.0.monotonic.at(self.0.round_start.get()))
    }

    fn epoll<R>(&self, f: impl FnOnce(&Epoll) -> io::Result<R>) -> io::Result<R> {
        let epoll = self.0.epoll.borrow();
        f(epoll.as_ref().ok_or_else(closed)?)
    }

    pub(crate) fn register_source_fd(
        &self,
        fd: RawFd,
        interest: Interest,
        task: TaskRef,
    ) -> io::Result<FdKey> {
        self.epoll(|epoll| {
            self.0
                .fds
                .borrow_mut()
                .register_source(epoll, fd, interest, task)
        })
    }

    pub(crate) fn register_async_fd(&self, fd: RawFd, interest: Interest) -> io::Result<FdKey> {
        self.epoll(|epoll| self.0.fds.borrow_mut().register_async(epoll, fd, interest))
    }

    pub(crate) fn reregister_fd(&self, key: FdKey, interest: Interest) -> io::Result<()> {
        self.epoll(|epoll| self.0.fds.borrow_mut().reregister(epoll, key, interest))
    }

    pub(crate) fn deregister_fd(&self, key: FdKey) -> io::Result<()> {
        let (result, entry) = self.epoll(|epoll| self.0.fds.borrow_mut().deregister(epoll, key))?;
        drop(entry);
        result
    }

    pub(crate) fn take_source_ready(&self, key: FdKey) -> Ready {
        self.0.fds.borrow_mut().take_ready(key)
    }

    pub(crate) fn poll_fd(
        &self,
        key: FdKey,
        direction: Direction,
        cx: &Context<'_>,
    ) -> Poll<io::Result<Ready>> {
        let waker = cx.waker().clone();
        let (result, unused) = self.0.fds.borrow_mut().poll(key, direction, waker);
        drop(unused);
        result
    }

    pub(crate) fn clear_fd_ready(&self, key: FdKey, direction: Direction, ready: Ready) {
        let _ = self.epoll(|epoll| {
            self.0
                .fds
                .borrow_mut()
                .clear_ready(epoll, key, direction, ready);
            Ok(())
        });
    }

    pub(crate) fn source_timer(&self, at: Instant, task: TaskRef) -> TimerKey {
        self.0
            .wheel
            .borrow_mut()
            .as_mut()
            .unwrap()
            .insert(at, Timer::Source(task))
    }

    pub(crate) fn sleep_timer(&self, at: Instant, waker: Waker) -> TimerKey {
        self.0
            .wheel
            .borrow_mut()
            .as_mut()
            .unwrap()
            .insert(at, Timer::Sleep(waker))
    }

    pub(crate) fn reset_timer(&self, key: TimerKey, at: Instant) -> bool {
        self.0
            .wheel
            .borrow_mut()
            .as_mut()
            .is_some_and(|wheel| wheel.reset(key, at))
    }

    pub(crate) fn update_sleep_waker(&self, key: TimerKey, waker: &Waker) -> bool {
        let mut wheel = self.0.wheel.borrow_mut();
        let Some(Timer::Sleep(existing)) = wheel.as_mut().and_then(|wheel| wheel.get_mut(key))
        else {
            return false;
        };
        if !existing.will_wake(waker) {
            drop(wheel);
            let candidate = waker.clone();
            let mut wheel = self.0.wheel.borrow_mut();
            let Some(Timer::Sleep(existing)) = wheel.as_mut().and_then(|wheel| wheel.get_mut(key))
            else {
                return false;
            };
            let old = std::mem::replace(existing, candidate);
            drop(wheel);
            drop(old);
        }
        true
    }

    pub(crate) fn cancel_timer(&self, key: TimerKey) {
        let value = self
            .0
            .wheel
            .borrow_mut()
            .as_mut()
            .and_then(|wheel| wheel.remove(key));
        drop(value);
    }

    fn next_deadline(&self) -> Option<Instant> {
        self.0
            .wheel
            .borrow()
            .as_ref()
            .and_then(Wheel::next_deadline)
    }

    fn counts(&self) {
        let shared = self.shared();
        let counters = &shared.counters;
        // Only the loop publishes counters. Producers count their own swap
        // results separately because the consumer cannot reconstruct them.
        counters
            .eventfd_writes
            .store(shared.producer_writes.load(Relaxed), Relaxed);
        counters
            .eventfd_suppressed
            .store(shared.producer_suppressed.load(Relaxed), Relaxed);
        counters
            .task_count
            .store(self.0.tasks.borrow().len as u64, Relaxed);
        counters.timer_count.store(
            self.0.wheel.borrow().as_ref().map_or(0, Wheel::len) as u64,
            Relaxed,
        );
        let stats = self.0.stats.borrow();
        counters.entries.store(stats.entries, Relaxed);
        counters.slow_callbacks.store(stats.slow_callbacks, Relaxed);
    }

    pub(crate) fn name_task(&self, task: &TaskRef, name: &str) {
        task.stats_slot().set(self.0.stats.borrow_mut().slot(name));
    }

    fn static_slot(&self, name: &'static str) -> usize {
        if name == "task" {
            return DEFAULT_TASK;
        }
        let mut stats = self.0.stats.borrow_mut();
        if let Some((cached, slot)) = stats.last_static
            && std::ptr::eq(cached, name)
        {
            return slot;
        }
        let slot = stats.slot(name);
        stats.last_static = Some((name, slot));
        slot
    }

    fn task_slot(&self, task: &TaskRef) -> usize {
        task.stats_slot().get()
    }

    fn task_name(&self, slot: usize) -> Arc<str> {
        self.0.stats.borrow().tasks[slot].0.clone()
    }

    pub(crate) fn record_entry(&self, task: &TaskRef) {
        let now = monotonic_ns();
        self.record(self.task_slot(task), now - self.0.entry_start.replace(now));
    }

    pub(crate) fn restart_entry_timer(&self) {
        self.0.entry_start.set(monotonic_ns());
    }

    pub(crate) fn record_root(&self, elapsed: u64) {
        self.record(ROOT_TASK, elapsed);
        let stats = self.0.stats.borrow();
        self.shared().counters.entries.store(stats.entries, Relaxed);
        self.shared()
            .counters
            .slow_callbacks
            .store(stats.slow_callbacks, Relaxed);
    }

    fn record(&self, slot: usize, elapsed: u64) {
        let shared = self.shared();
        if let Some(latency) = &shared.latency {
            latency.callback.record(elapsed);
        }
        let slow = elapsed > shared.hooks.slow_ns;
        let mut stats = self.0.stats.borrow_mut();
        stats.entries = stats.entries.saturating_add(1);
        stats.dirty = true;
        let (name, entry) = &mut stats.tasks[slot];
        entry.entries += 1;
        entry.elapsed_total = entry.elapsed_total.saturating_add(elapsed);
        entry.elapsed_max = entry.elapsed_max.max(elapsed);
        if slow {
            entry.slow_callbacks += 1;
            let name = name.clone();
            stats.slow_callbacks = stats.slow_callbacks.saturating_add(1);
            drop(stats);
            self.warn(Warning::SlowCallback {
                loop_name: &shared.config.name,
                task: &name,
                elapsed: Duration::from_nanos(elapsed),
            });
            self.restart_entry_timer();
        }
    }

    pub(crate) fn warn(&self, warning: Warning<'_>) {
        let _ = task::caught(|| (self.shared().hooks.on_warning)(&warning));
    }

    pub(crate) fn report_failure(&self, error: &io::Error) {
        let shared = self.shared();
        if !shared.counters.failed.swap(true, AcqRel) {
            self.warn(Warning::LoopFailed {
                loop_name: &shared.config.name,
                error,
            });
        }
    }

    pub(crate) fn report_attach_failure(&self, task: &TaskRef, error: &io::Error) {
        let task = self.task_name(self.task_slot(task));
        let attach_elapsed = monotonic_ns() - self.0.entry_start.get();
        self.warn(Warning::AttachFailed {
            loop_name: &self.shared().config.name,
            task: &task,
            error,
        });
        self.restart_entry_timer();
        // Keep the time spent attaching the source in this entry's sample.
        self.0
            .entry_start
            .set(self.0.entry_start.get() - attach_elapsed);
    }

    pub(crate) fn report_task_panic(&self, task: &TaskRef, kind: TaskKind, message: &str) {
        self.report_panic(self.task_slot(task), kind, message);
    }

    pub(crate) fn report_root_panic(&self, message: &str) {
        self.report_panic(ROOT_TASK, TaskKind::Future, message);
    }

    fn report_panic(&self, slot: usize, kind: TaskKind, message: &str) {
        let mut stats = self.0.stats.borrow_mut();
        stats.tasks[slot].1.panics += 1;
        stats.dirty = true;
        drop(stats);
        let task = self.task_name(slot);
        let shared = self.shared();
        keel_observability::count("runtime_task_panics_total", 1);
        let report = PanicReport {
            loop_id: shared.id,
            loop_name: &shared.config.name,
            task: &task,
            kind,
            message,
        };
        let _ = task::caught(|| (shared.hooks.on_panic)(&report));
        self.restart_entry_timer();
    }

    pub(crate) fn publish(&self, force: bool) {
        let now = self.0.round_start.get();
        let mut stats = self.0.stats.borrow_mut();
        if !stats.dirty || (!force && now - stats.published < 1_000_000) {
            return;
        }
        let Some(mut snapshot) = self.shared().counters.tasks.try_lock() else {
            return;
        };
        if let Some(current) = Arc::get_mut(&mut snapshot) {
            current.clone_from(&stats.tasks);
        } else {
            *snapshot = Arc::new(stats.tasks.clone());
        }
        stats.dirty = false;
        stats.published = now;
    }

    fn advance(&self) -> bool {
        let mut wheel = self.0.wheel.borrow_mut();
        if wheel.as_ref().unwrap().is_empty() {
            return false;
        }
        let mut due = self.0.due.borrow_mut();
        let latency = self.shared().latency.as_deref();
        let more = wheel.as_mut().unwrap().advance_with_lateness(
            self.now(),
            self.shared().config.budget.timers,
            |_, timer, ticks| {
                if let Some(latency) = latency {
                    latency.timer_overshoot.record(ticks * 1000);
                }
                due.push(timer);
            },
        );
        drop(wheel);
        stats::add(&self.shared().counters.timers_expired, due.len() as u64);
        let worked = more || !due.is_empty();
        for timer in due.drain(..) {
            match timer {
                Timer::Source(task) => task.schedule(EXPIRED),
                Timer::Sleep(waker) => {
                    let _ = task::caught(|| waker.wake());
                }
            }
        }
        worked
    }

    fn wait(&self, timeout: libc::c_int) -> io::Result<usize> {
        self.epoll(|epoll| epoll.wait(&mut self.0.events.borrow_mut(), timeout))
    }

    fn poll_events(&self, now: u64) -> io::Result<usize> {
        let count = self.wait(0)?;
        let previous = self.0.last_io_poll.replace(now);
        if previous != 0
            && let Some(latency) = &self.shared().latency
        {
            latency.io_poll_gap.record(now.saturating_sub(previous));
        }
        Ok(count)
    }

    fn handle_events(&self, round_start: u64) -> io::Result<(bool, bool, bool)> {
        let mut count = self.0.pending_events.replace(0);
        let polled = count == 0
            && !self.0.fds.borrow().is_empty()
            && (self.0.more_io.get()
                || round_start - self.0.last_io_poll.get() >= self.0.io_interval_ns);
        if polled {
            count = self.poll_events(round_start)?;
        }
        self.0
            .more_io
            .set(count == self.shared().config.budget.fd_events);
        let mut user_event = false;
        for index in 0..count {
            let event = self.0.events.borrow()[index];
            let token = event.u64;
            match token {
                EVENTFD => {}
                TIMERFD => self.0.armed.set(None),
                _ => {
                    user_event = true;
                    let notify = self.epoll(|epoll| {
                        Ok(self
                            .0
                            .fds
                            .borrow_mut()
                            .notify(epoll, FdKey(token), event.events))
                    })?;
                    match notify {
                        Some(Notify::Source(task)) => task.schedule_local(self),
                        Some(Notify::AsyncFd(read, write)) => {
                            for waker in [read, write].into_iter().flatten() {
                                let _ = task::caught(|| waker.wake());
                            }
                        }
                        None => {}
                    }
                }
            }
        }
        Ok((count != 0, polled, user_event))
    }

    pub(crate) fn should_yield(&self) -> bool {
        self.shared().is_closed()
            || (self.0.round_budget_ns != 0 && self.budget_spent(monotonic_ns()))
    }

    fn budget_spent(&self, now: u64) -> bool {
        self.0.round_budget_ns != 0 && now - self.0.round_start.get() >= self.0.round_budget_ns
    }

    fn run_tasks(&self) -> bool {
        let mut worked = false;
        for _ in 0..self.shared().config.budget.tasks {
            let task = self.0.ready.borrow_mut().pop();
            let Some(task) = task else { return worked };
            worked = true;
            if let (Some(latency), Some(ready_at)) = (&self.shared().latency, &self.0.ready_at) {
                let now = monotonic_ns();
                latency
                    .ready
                    .record(now - ready_at.borrow()[task.table_slot().get()]);
                self.0.entry_start.set(now);
            }
            task.enter(self);
            // record_entry already sampled the clock at this callback's exit.
            if self.budget_spent(self.0.entry_start.get()) {
                if !self.0.ready.borrow().is_empty() {
                    stats::add(&self.shared().counters.time_yields, 1);
                }
                return true;
            }
        }
        if !self.0.ready.borrow().is_empty() {
            stats::add(&self.shared().counters.task_yields, 1);
        }
        worked
    }

    fn take_remote(&self) -> bool {
        let shared = self.shared();
        let mut batch = self.0.incoming.borrow_mut();
        if batch.is_empty() {
            if shared.remote.is_empty() {
                return false;
            }
            batch.take(&shared.remote);
        }

        let limit = shared.config.remote_budget;
        if batch.reverse(limit) {
            for i in 1..=limit {
                let Some(link) = batch.pop() else { break };
                // SAFETY: the detached batch transferred one owned reference.
                let task = unsafe { TaskRef::from_link(link) };
                shared.received();
                if task.is_adopted() {
                    self.enqueue(task);
                } else {
                    task.adopt();
                    self.adopt(task);
                }
                if i % 32 == 0 && self.should_yield() {
                    break;
                }
            }
        }
        if !batch.is_empty() {
            stats::add(&shared.counters.remote_yields, 1);
        }
        true
    }

    pub(crate) fn round(&self) -> io::Result<Round> {
        let shared = self.shared();
        let started = self.0.resumed_at.take().unwrap_or_else(monotonic_ns);
        self.account_busy(started);
        self.0.active_since.set(Some(started));
        self.0.round_start.set(started);
        if let Some(written) = shared.take_signal(started) {
            self.record_wake_latency(started - written);
        }
        let changed = shared.changed.load(SeqCst);
        let manual_now = shared.clock.manual_now();
        self.0.manual_now.set(manual_now);
        stats::add(&shared.counters.rounds, 1);
        let timers = self.advance();
        let (events, polled_io, user_event) = self.handle_events(started)?;
        let remote = self.take_remote();
        let returned = self.pool().take_returned(shared);
        if timers || events || polled_io || remote || returned || manual_now.is_some() {
            self.restart_entry_timer();
        } else {
            self.0.entry_start.set(started);
        }
        let tasks = self.run_tasks();
        self.counts();
        self.publish(false);
        if let Some(latency) = &shared.latency {
            latency.round.record(monotonic_ns() - started);
        }
        Ok(Round {
            // The idle probe can pick up more I/O as soon as this fd's work
            // is drained, without an empty round in between.
            worked: timers || (!user_event && (events || tasks || remote)),
            changed,
        })
    }

    fn account_busy(&self, until: u64) {
        if let Some(started) = self.0.active_since.take() {
            stats::add(&self.shared().counters.busy, until - started);
        }
    }

    pub(crate) fn finish_drive(&self) {
        self.0.resumed_at.take();
        self.account_busy(monotonic_ns());
        self.publish(true);
    }

    fn record_wake_latency(&self, elapsed: u64) {
        let counters = &self.shared().counters;
        if let Some(latency) = &self.shared().latency {
            latency.wake.record(elapsed);
        }
        stats::add(&counters.wake_latency_count, 1);
        stats::add(&counters.wake_latency_total, elapsed);
        counters.wake_latency_max.store(
            counters.wake_latency_max.load(Relaxed).max(elapsed),
            Relaxed,
        );
    }

    fn has_work(&self, changed: u64, extra: &impl Fn() -> bool) -> bool {
        self.shared().is_closed()
            || !self.shared().remote.is_empty()
            || !self.0.incoming.borrow().is_empty()
            || !self.0.ready.borrow().is_empty()
            || self.shared().changed.load(SeqCst) != changed
            || extra()
    }

    fn idle_event(&self, count: usize) -> Option<IdleEnd> {
        let mut timer = false;
        for event in &self.0.events.borrow()[..count] {
            match event.u64 {
                TIMERFD => timer = true,
                // The queue or change counter identifies work from this edge.
                EVENTFD => {}
                _ => return Some(IdleEnd::External),
            }
        }
        timer.then_some(IdleEnd::Deadline)
    }

    fn spin_idle(
        &self,
        changed: u64,
        extra: &impl Fn() -> bool,
        start: u64,
        window: Duration,
        until_deadline: Option<Duration>,
        poll_io: bool,
    ) -> io::Result<bool> {
        let spin_ns = stats::nanos(window);
        let deadline_ns = until_deadline.map(stats::nanos);
        let counters = &self.shared().counters;
        let mut events = 0;
        stats::add(&counters.spins, 1);
        let (end, now) = loop {
            let now = monotonic_ns();
            if self.has_work(changed, extra) {
                break (IdleEnd::External, now);
            }
            let elapsed = now - start;
            if deadline_ns.is_some_and(|at| elapsed >= at) {
                break (IdleEnd::SpinDeadline, now);
            }
            if elapsed >= spin_ns {
                if let Some(latency) = &self.shared().latency {
                    latency.spin.record(elapsed);
                }
                return Ok(false);
            }
            if poll_io {
                events = self.poll_events(now)?;
                if events != 0
                    && let Some(end) = self.idle_event(events)
                {
                    let end = if end == IdleEnd::External {
                        end
                    } else {
                        IdleEnd::SpinDeadline
                    };
                    break (end, monotonic_ns());
                }
            } else {
                std::hint::spin_loop();
            }
        };
        self.0.pending_events.set(events);
        self.0.resumed_at.set(Some(now));
        self.0
            .spinner
            .borrow_mut()
            .observe(Duration::from_nanos(now - start), end);
        if let Some(latency) = &self.shared().latency {
            latency.spin.record(now - start);
        }
        stats::add(&counters.spin_hits, 1);
        Ok(true)
    }

    pub(crate) fn idle(&self, round: Round, extra: impl Fn() -> bool) -> io::Result<()> {
        if round.worked || self.has_work(round.changed, &extra) {
            return Ok(());
        }
        let shared = self.shared();
        let deadline = self.next_deadline();
        let auto = shared.config.auto_advance_allowed && shared.clock.auto();
        let adaptive = matches!(shared.config.spin, SpinPolicy::Adaptive(_)) && !auto;
        let can_spin = !auto && shared.config.spin != SpinPolicy::Off;
        let poll_io = !self.0.fds.borrow().is_empty();
        let idle_start = (can_spin || poll_io).then(monotonic_ns);
        if poll_io {
            let start = idle_start.unwrap();
            let events = self.poll_events(start)?;
            if events != 0 {
                let now = monotonic_ns();
                self.0.pending_events.set(events);
                self.0.resumed_at.set(Some(now));
                if adaptive && let Some(end) = self.idle_event(events) {
                    self.0
                        .spinner
                        .borrow_mut()
                        .observe(Duration::from_nanos(now - start), end);
                }
                return Ok(());
            }
        }
        let mut timeout = NOTIFIER_FAILURE_WAIT_MS;
        if let (true, Some(at)) = (auto, deadline) {
            let blocking = shared
                .runtime
                .get()
                .and_then(Weak::upgrade)
                .is_some_and(|rt| rt.blocking.in_flight() != 0);
            if !blocking {
                if !self.has_work(round.changed, &extra) {
                    shared.clock.advance_idle(at, shared);
                }
                return Ok(());
            }
            // A detached blocking job may finish without waking any task.
            timeout = 1;
        }
        let spin_start = if let Some(start) = idle_start.filter(|_| can_spin) {
            let remaining = deadline
                .filter(|_| !shared.clock.is_manual())
                .map(|at| at.saturating_duration_since(self.0.monotonic.at(start)));
            if remaining == Some(Duration::ZERO) {
                self.0.resumed_at.set(Some(start));
                return Ok(());
            }
            let window = self.0.spinner.borrow().plan(remaining);
            if !window.is_zero()
                && self.spin_idle(round.changed, &extra, start, window, remaining, poll_io)?
            {
                return Ok(());
            }
            adaptive.then_some(start)
        } else {
            None
        };
        self.publish(true);
        if let Some(timer) = &*self.0.timerfd.borrow()
            && self.0.armed.get() != deadline
        {
            timer.set(deadline)?;
            self.0.armed.set(deadline);
        }
        // A producer publishes its work before swapping sleeping to false.
        // SeqCst makes this recheck see the work or makes that swap see true.
        shared.sleeping.store(true, SeqCst);
        if self.has_work(round.changed, &extra) {
            shared.sleeping.store(false, SeqCst);
            if let Some(start) = spin_start {
                let now = monotonic_ns();
                self.0.resumed_at.set(Some(now));
                self.0
                    .spinner
                    .borrow_mut()
                    .observe(Duration::from_nanos(now - start), IdleEnd::External);
            }
            return Ok(());
        }
        let started = monotonic_ns();
        self.account_busy(started);
        let events = self.wait(timeout);
        let awake = monotonic_ns();
        stats::add(&shared.counters.sleeping, awake - started);
        self.0.resumed_at.set(Some(awake));
        self.0.last_io_poll.set(awake);
        shared.sleeping.store(false, SeqCst);
        let events = events?;
        self.0.pending_events.set(events);
        if let Some(start) = spin_start {
            let end = if self.has_work(round.changed, &extra) {
                Some(IdleEnd::External)
            } else {
                self.idle_event(events)
            };
            if let Some(end) = end {
                self.0
                    .spinner
                    .borrow_mut()
                    .observe(Duration::from_nanos(awake - start), end);
            }
        }
        Ok(())
    }

    pub(crate) fn cleanup(&self) {
        if self.0.cleaned.replace(true) {
            return;
        }
        self.shared().request_stop();
        let mut batch = self.0.incoming.take();
        batch.reverse(usize::MAX);
        while let Some(link) = batch.pop() {
            self.shared().received();
            // SAFETY: the batch owns this dispatch reference. Adopted tasks
            // still have their owning table entry for cancellation below.
            discard(unsafe { TaskRef::from_link(link) });
        }
        let tasks = std::mem::take(&mut *self.0.tasks.borrow_mut());
        for slot in tasks.slots {
            if let TaskSlot::Occupied(task) = slot {
                task.finish(Some(self));
            }
        }
        while self.0.ready.borrow_mut().pop().is_some() {}
        let wheel = self.0.wheel.borrow_mut().take();
        drop(wheel);
        let fds = std::mem::take(&mut *self.0.fds.borrow_mut());
        drop(fds);
        self.0.timerfd.borrow_mut().take();
        self.0.epoll.borrow_mut().take();
        // Closing the descriptor waits for producers recording a failure.
        self.shared().close_notifier();
        let errno = self.shared().notifier_error.load(Relaxed);
        if errno != 0 {
            self.report_failure(&io::Error::from_raw_os_error(errno));
        }
        self.counts();
        self.finish_drive();
        self.0.runtime.borrow_mut().take();
    }
}

pub(crate) struct Round {
    worked: bool,
    changed: u64,
}

pub(crate) fn closed() -> io::Error {
    io::Error::new(io::ErrorKind::BrokenPipe, "runtime loop is closed")
}
