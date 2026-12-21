//! The elastic group of blocking threads (see `docs/components/runtime.md`).
#![allow(dead_code)]

use std::collections::VecDeque;
use std::future::Future;
use std::io;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll, Waker};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex, MutexGuard};

use crate::JoinError;
use crate::cpu::set_thread_affinity;
use crate::error::panic_message;

#[derive(Clone, Debug)]
pub struct BlockingConfig {
    /// Thread name prefix.
    pub name: String,
    pub max_threads: usize,
    /// An idle thread exits after this long without work.
    pub idle_timeout: Duration,
    /// CPUs the threads run on; `None` keeps the creator's.
    pub cpus: Option<Vec<usize>>,
    pub stack_size: Option<usize>,
    /// How long shutdown waits for running jobs before detaching their threads.
    pub shutdown_timeout: Duration,
}

impl Default for BlockingConfig {
    fn default() -> Self {
        BlockingConfig {
            name: "keel-blocking".to_string(),
            max_threads: 16,
            idle_timeout: Duration::from_secs(10),
            cpus: None,
            stack_size: None,
            shutdown_timeout: Duration::from_secs(5),
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BlockingStats {
    pub threads: usize,
    pub idle: usize,
    /// Jobs running now.
    pub running: usize,
    /// Jobs waiting for a thread.
    pub queued: usize,
    pub completed: u64,
    /// Admissions refused because the configured backlog was full.
    pub rejected: u64,
    /// Jobs discarded before starting, including expired or abandoned work.
    pub cancelled: u64,
    pub queue_peak: usize,
    /// Running jobs still present when the shutdown grace period ended.
    pub unfinished_at_timeout: usize,
    pub queue_wait_total: Duration,
    pub queue_wait_max: Duration,
}

/// Immediate refusal of a blocking job. No user code has run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockingError {
    Full,
    Closed,
    Expired,
    SpawnFailed,
}

impl std::fmt::Display for BlockingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Full => "blocking queue is full",
            Self::Closed => "blocking pool is closed",
            Self::Expired => "blocking job deadline has passed",
            Self::SpawnFailed => "cannot start blocking worker",
        })
    }
}

impl std::error::Error for BlockingError {}

/// Runs on every blocking thread before its first job.
pub(crate) type ThreadStart = Arc<dyn Fn() + Send + Sync>;

#[derive(Clone)]
pub(crate) struct BlockingPool {
    shared: Arc<Shared>,
}

struct Shared {
    config: BlockingConfig,
    queue_limit: Option<usize>,
    on_start: Option<ThreadStart>,
    state: Mutex<PoolState>,
    changed: Condvar,
}

#[derive(Default)]
struct PoolState {
    closed: bool,
    next_thread: usize,
    threads: Vec<JoinHandle<()>>,
    queue: VecDeque<QueuedJob>,
    stats: BlockingStats,
}

struct QueuedJob {
    enqueued: Instant,
    deadline: Option<Instant>,
    job: Box<dyn Job>,
}

trait Job: Send {
    fn is_abandoned(&self) -> bool;
    fn run(self: Box<Self>, shared: &Shared);
    fn cancel(&self) -> Option<Waker>;
}

struct TaskJob<F, R> {
    f: F,
    slot: Arc<Slot<R>>,
}

impl<F, R> Job for TaskJob<F, R>
where
    F: FnOnce() -> R + Send,
    R: Send,
{
    fn is_abandoned(&self) -> bool {
        matches!(*self.slot.lock(), TaskState::Abandoned)
    }

    fn run(self: Box<Self>, shared: &Shared) {
        let Self { f, slot } = *self;
        let result = catch_unwind(AssertUnwindSafe(f));
        {
            let mut state = shared.state.lock();
            state.stats.running -= 1;
            state.stats.completed += 1;
        }
        match result {
            Ok(value) => complete(&slot, Ok(value)),
            Err(payload) => complete(
                &slot,
                Err(JoinError::Panicked(panic_message(payload.as_ref()))),
            ),
        }
    }

    fn cancel(&self) -> Option<Waker> {
        publish(&self.slot, Err(JoinError::Cancelled))
    }
}

/// Publish the entire batch before calling arbitrary wakers or dropping
/// captures. Both may inspect the result of a different queued task.
fn cancel_queue(queued: VecDeque<QueuedJob>) {
    let wakes: Vec<_> = queued
        .iter()
        .filter_map(|entry| entry.job.cancel())
        .collect();
    for waker in wakes {
        let _ = crate::task::caught(|| waker.wake());
    }
    for entry in queued {
        let _ = crate::task::caught(|| drop(entry));
    }
}

impl BlockingPool {
    /// Starts no thread until the first job.
    pub(crate) fn new(
        config: BlockingConfig,
        on_start: Option<ThreadStart>,
    ) -> io::Result<BlockingPool> {
        Self::with_limit(config, on_start, None)
    }

    pub(crate) fn with_limit(
        config: BlockingConfig,
        on_start: Option<ThreadStart>,
        queue_limit: Option<usize>,
    ) -> io::Result<BlockingPool> {
        if queue_limit == Some(0) || config.max_threads == 0 || config.name.contains('\0') {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "blocking pool needs a positive thread limit and a name without NUL bytes",
            ));
        }
        Ok(Self {
            shared: Arc::new(Shared {
                config,
                queue_limit,
                on_start,
                state: Mutex::new(PoolState::default()),
                changed: Condvar::new(),
            }),
        })
    }

    pub(crate) fn spawn<F, R>(&self, f: F) -> BlockingTask<R>
    where
        F: FnOnce() -> R + Send + 'static,
        R: Send + 'static,
    {
        self.try_spawn(None, f).unwrap_or_else(|_| BlockingTask {
            slot: Arc::new(Mutex::new(TaskState::Ready(Err(JoinError::Cancelled)))),
        })
    }

    pub(crate) fn try_spawn<F, R>(
        &self,
        deadline: Option<Instant>,
        f: F,
    ) -> Result<BlockingTask<R>, BlockingError>
    where
        F: FnOnce() -> R + Send + 'static,
        R: Send + 'static,
    {
        let slot = Arc::new(Mutex::new(TaskState::Waiting(None)));
        let task = BlockingTask { slot: slot.clone() };
        let job = Box::new(TaskJob { f, slot });
        let shared = &self.shared;
        let mut state = shared.state.lock();
        if state.closed {
            return Err(BlockingError::Closed);
        }

        let enqueued = Instant::now();
        if deadline.is_some_and(|at| at <= enqueued) {
            state.stats.cancelled += 1;
            return Err(BlockingError::Expired);
        }
        if shared
            .queue_limit
            .is_some_and(|limit| state.queue.len() >= limit)
        {
            state.stats.rejected += 1;
            return Err(BlockingError::Full);
        }
        // Jobs already in the queue can claim the idle workers ahead of us.
        if state.stats.idle > state.queue.len() {
            shared.changed.notify_one();
        } else if state.stats.threads < shared.config.max_threads {
            let mut builder = thread::Builder::new()
                .name(format!("{}-{}", shared.config.name, state.next_thread));
            if let Some(stack_size) = shared.config.stack_size {
                builder = builder.stack_size(stack_size);
            }
            let worker = self.shared.clone();
            match builder.spawn(move || worker.work()) {
                Ok(handle) => {
                    state.next_thread += 1;
                    state.stats.threads += 1;
                    state.threads.push(handle);
                }
                Err(_) if state.stats.threads == 0 => {
                    return Err(BlockingError::SpawnFailed);
                }
                Err(_) => {}
            }
        }
        state.queue.push_back(QueuedJob {
            enqueued,
            deadline,
            job,
        });
        state.stats.queue_peak = state.stats.queue_peak.max(state.queue.len());
        Ok(task)
    }

    /// Jobs queued or running.
    pub(crate) fn in_flight(&self) -> usize {
        let state = self.shared.state.lock();
        state.queue.len() + state.stats.running
    }

    pub(crate) fn try_stats(&self) -> Option<BlockingStats> {
        let state = self.shared.state.try_lock()?;
        Some(BlockingStats {
            queued: state.queue.len(),
            ..state.stats.clone()
        })
    }

    pub(crate) fn stats(&self) -> BlockingStats {
        let state = self.shared.state.lock();
        BlockingStats {
            queued: state.queue.len(),
            ..state.stats.clone()
        }
    }

    /// Close admission and publish cancellation without joining a worker.
    pub(crate) fn close(&self) -> bool {
        let shared = &self.shared;
        let mut state = shared.state.lock();
        state.closed = true;
        let queued = std::mem::take(&mut state.queue);
        state.stats.cancelled += queued.len() as u64;
        let current = thread::current().id();
        let on_worker = state
            .threads
            .iter()
            .any(|handle| handle.thread().id() == current);
        shared.changed.notify_all();
        drop(state);
        cancel_queue(queued);

        on_worker
    }

    /// Stops accepting jobs, cancels queued ones and waits up to `timeout`
    /// for running ones; threads still busy after that are detached.
    pub(crate) fn shutdown(&self, timeout: Duration) {
        let started = Instant::now();
        let on_worker = self.close();
        let shared = &self.shared;
        // A running job must be able to return even if other jobs also call
        // shutdown, or an external caller is already waiting for this job.
        if on_worker {
            return;
        }

        let mut state = shared.state.lock();
        while state.stats.threads != 0 && !state.threads.is_empty() {
            let remaining = timeout.saturating_sub(started.elapsed());
            if remaining.is_zero() {
                state.stats.unfinished_at_timeout = state.stats.running;
                break;
            }
            shared.changed.wait_for(&mut state, remaining);
        }
        let handles = std::mem::take(&mut state.threads);
        shared.changed.notify_all();
        drop(state);
        for handle in handles {
            // Retirement is signalled just before the thread returns. Allow
            // it to finish without a join that can overrun the deadline.
            while !handle.is_finished() {
                let remaining = timeout.saturating_sub(started.elapsed());
                if remaining.is_zero() {
                    break;
                }
                thread::sleep(remaining.min(Duration::from_millis(1)));
            }
            if handle.is_finished() {
                let _ = handle.join();
            }
        }
    }
}

impl Shared {
    fn start_thread(&self) -> io::Result<()> {
        if let Some(cpus) = &self.config.cpus {
            set_thread_affinity(cpus)?;
        }
        if let Some(on_start) = &self.on_start {
            on_start();
        }
        Ok(())
    }

    fn work(&self) {
        let started = catch_unwind(AssertUnwindSafe(|| self.start_thread()));
        let mut state = self.state.lock();
        if !matches!(started, Ok(Ok(()))) {
            self.retire(state);
            return;
        }

        loop {
            if state.closed {
                break;
            }
            let Some(QueuedJob {
                enqueued,
                deadline,
                job,
            }) = state.queue.pop_front()
            else {
                state.stats.idle += 1;
                let wait = self.changed.wait_while_for(
                    &mut state,
                    |state| !state.closed && state.queue.is_empty(),
                    self.config.idle_timeout,
                );
                state.stats.idle -= 1;
                if wait.timed_out() && state.queue.is_empty() {
                    break;
                }
                continue;
            };
            // Taking a non-abandoned job is the start of its execution.
            let run = !job.is_abandoned() && deadline.is_none_or(|at| Instant::now() < at);
            if run {
                let waited = enqueued.elapsed();
                state.stats.running += 1;
                state.stats.queue_wait_total += waited;
                state.stats.queue_wait_max = state.stats.queue_wait_max.max(waited);
            } else {
                state.stats.cancelled += 1;
            }
            drop(state);
            let _ = catch_unwind(AssertUnwindSafe(|| {
                if run {
                    job.run(self);
                } else if let Some(waker) = job.cancel() {
                    waker.wake();
                }
            }));
            state = self.state.lock();
        }
        self.retire(state);
    }

    fn retire(&self, mut state: MutexGuard<'_, PoolState>) {
        state.stats.threads -= 1;
        if !state.closed {
            let current = thread::current().id();
            state
                .threads
                .retain(|handle| handle.thread().id() != current);
        }
        let queued = if state.stats.threads == 0 {
            std::mem::take(&mut state.queue)
        } else {
            VecDeque::new()
        };
        state.stats.cancelled += queued.len() as u64;
        self.changed.notify_all();
        drop(state);
        cancel_queue(queued);
    }
}

type Slot<R> = Mutex<TaskState<R>>;

enum TaskState<R> {
    Waiting(Option<Waker>),
    Ready(Result<R, JoinError>),
    Abandoned,
}

fn publish<R>(slot: &Slot<R>, result: Result<R, JoinError>) -> Option<Waker> {
    let mut state = slot.lock();
    let TaskState::Waiting(waker) = &mut *state else {
        return None;
    };
    let waker = waker.take();
    *state = TaskState::Ready(result);
    waker
}

fn complete<R>(slot: &Slot<R>, result: Result<R, JoinError>) {
    if let Some(waker) = publish(slot, result) {
        waker.wake();
    }
}

/// The result of a blocking job. Dropping it before the job starts skips the
/// job; dropping it later discards the result.
pub struct BlockingTask<R> {
    slot: Arc<Slot<R>>,
}

impl<R> Future for BlockingTask<R> {
    type Output = Result<R, JoinError>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        // Waker vtables may re-enter this pool, including its admission lock.
        let candidate = cx.waker().clone();
        let mut state = self.slot.lock();
        match &mut *state {
            TaskState::Waiting(waker) => {
                if waker
                    .as_ref()
                    .is_none_or(|waker| !waker.will_wake(cx.waker()))
                {
                    let previous = waker.replace(candidate);
                    drop(state);
                    drop(previous);
                }
                Poll::Pending
            }
            TaskState::Ready(_) => {
                let TaskState::Ready(result) = std::mem::replace(&mut *state, TaskState::Abandoned)
                else {
                    unreachable!();
                };
                Poll::Ready(result)
            }
            TaskState::Abandoned => panic!("blocking task polled after completion"),
        }
    }
}

impl<R> Drop for BlockingTask<R> {
    fn drop(&mut self) {
        let previous = std::mem::replace(&mut *self.slot.lock(), TaskState::Abandoned);
        drop(previous);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;
    use std::task::Wake;

    const WAIT: Duration = Duration::from_secs(5);

    struct Unpark(thread::Thread);

    impl Wake for Unpark {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }
    }

    fn block_on<R>(task: BlockingTask<R>) -> Result<R, JoinError> {
        let waker = Waker::from(Arc::new(Unpark(thread::current())));
        let mut cx = Context::from_waker(&waker);
        let mut task = std::pin::pin!(task);
        let deadline = Instant::now() + WAIT;
        loop {
            if let Poll::Ready(result) = task.as_mut().poll(&mut cx) {
                return result;
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            assert!(!remaining.is_zero(), "blocking task did not wake");
            thread::park_timeout(remaining);
        }
    }

    fn wait_until(mut condition: impl FnMut() -> bool) {
        let deadline = Instant::now() + WAIT;
        while !condition() {
            assert!(Instant::now() < deadline, "condition did not become true");
            thread::sleep(Duration::from_millis(1));
        }
    }

    fn pool(max_threads: usize) -> BlockingPool {
        BlockingPool::new(
            BlockingConfig {
                max_threads,
                ..BlockingConfig::default()
            },
            None,
        )
        .unwrap()
    }

    fn held_job(pool: &BlockingPool) -> (BlockingTask<()>, mpsc::Sender<()>) {
        let (started, running) = mpsc::channel();
        let (release, held) = mpsc::channel();
        let task = pool.spawn(move || {
            started.send(()).unwrap();
            held.recv_timeout(WAIT).unwrap();
        });
        running.recv_timeout(WAIT).unwrap();
        (task, release)
    }

    #[test]
    fn returns_values_and_isolates_panics() {
        let pool = pool(1);
        assert_eq!(pool.stats().threads, 0);
        assert_eq!(block_on(pool.spawn(|| Box::new(7))), Ok(Box::new(7)));
        assert_eq!(
            block_on(pool.spawn(|| panic!("blocking panic"))),
            Err(JoinError::Panicked("blocking panic".into())),
        );
        assert_eq!(block_on(pool.spawn(|| 8)), Ok(8));
        assert_eq!(pool.stats().completed, 3);
        pool.shutdown(WAIT);
    }

    #[test]
    fn grows_to_the_limit_and_drains_in_fifo_order() {
        let pool = pool(2);
        let (first, release_first) = held_job(&pool);
        let (second, release_second) = held_job(&pool);
        let (ran, order) = mpsc::channel();
        let third = pool.spawn({
            let ran = ran.clone();
            move || ran.send(3).unwrap()
        });
        let fourth = pool.spawn(move || ran.send(4).unwrap());
        let stats = pool.stats();
        assert_eq!(
            (stats.threads, stats.idle, stats.running, stats.queued),
            (2, 0, 2, 2)
        );
        assert_eq!(pool.in_flight(), 4);
        release_first.send(()).unwrap();
        assert_eq!(order.recv_timeout(WAIT).unwrap(), 3);
        assert_eq!(order.recv_timeout(WAIT).unwrap(), 4);
        for task in [first, third, fourth] {
            block_on(task).unwrap();
        }
        let stats = pool.stats();
        assert_eq!((stats.running, stats.queued, stats.completed), (1, 0, 3));
        assert!(stats.queue_wait_total >= stats.queue_wait_max);
        assert!(!stats.queue_wait_max.is_zero());
        release_second.send(()).unwrap();
        block_on(second).unwrap();
        pool.shutdown(WAIT);
    }

    #[test]
    fn reclaims_idle_threads_after_timeout() {
        let config = BlockingConfig {
            max_threads: 1,
            idle_timeout: Duration::from_millis(50),
            ..BlockingConfig::default()
        };
        let pool = BlockingPool::new(config, None).unwrap();
        let first = block_on(pool.spawn(|| thread::current().id())).unwrap();
        wait_until(|| pool.stats().threads == 0);
        assert_eq!(pool.stats().idle, 0);
        let second = block_on(pool.spawn(|| thread::current().id())).unwrap();
        assert_ne!(first, second);
        pool.shutdown(WAIT);
    }

    #[test]
    fn reuses_idle_threads() {
        let pool = pool(1);
        let first = block_on(pool.spawn(|| thread::current().id())).unwrap();
        wait_until(|| pool.stats().idle == 1);
        let second = block_on(pool.spawn(|| thread::current().id())).unwrap();
        assert_eq!(first, second);
        pool.shutdown(WAIT);
    }

    #[test]
    fn dropping_queued_and_running_tasks_discards_the_work_or_result() {
        struct ReportDrop(mpsc::Sender<()>);

        impl Drop for ReportDrop {
            fn drop(&mut self) {
                self.0.send(()).unwrap();
            }
        }

        let pool = pool(1);
        let (started, running) = mpsc::channel();
        let (release, held) = mpsc::channel();
        let (report, dropped) = mpsc::channel();
        let task = pool.spawn(move || {
            started.send(()).unwrap();
            held.recv_timeout(WAIT).unwrap();
            ReportDrop(report)
        });
        running.recv_timeout(WAIT).unwrap();

        let (ran, outcome) = mpsc::channel();
        drop(pool.spawn(move || ran.send(()).unwrap()));
        drop(task);
        release.send(()).unwrap();
        dropped.recv_timeout(WAIT).unwrap();
        block_on(pool.spawn(|| ())).unwrap();
        assert_eq!(outcome.try_recv(), Err(mpsc::TryRecvError::Disconnected));
        assert_eq!(pool.stats().completed, 2);
        pool.shutdown(WAIT);
    }

    #[test]
    fn shutdown_cancels_the_queue_and_waits_for_running_work() {
        let pool = pool(1);
        let (running, release) = held_job(&pool);
        let queued = pool.spawn(|| unreachable!());
        let shutdown = thread::spawn({
            let pool = pool.clone();
            move || pool.shutdown(WAIT)
        });
        assert_eq!(block_on(queued), Err(JoinError::Cancelled));
        assert_eq!(block_on(pool.spawn(|| ())), Err(JoinError::Cancelled));
        assert!(!shutdown.is_finished());
        release.send(()).unwrap();
        shutdown.join().unwrap();
        assert_eq!(pool.stats().threads, 0);
        assert_eq!(block_on(running), Ok(()));
        pool.shutdown(WAIT);
    }

    #[test]
    fn panicking_waiter_does_not_abandon_the_rest_of_the_queue() {
        struct PanicWake;
        impl Wake for PanicWake {
            fn wake(self: Arc<Self>) {
                panic!("waiter failure");
            }
        }
        let pool = pool(1);
        let (running, release) = held_job(&pool);
        let mut first = pool.spawn(|| ());
        let second = pool.spawn(|| ());
        let waker = Waker::from(Arc::new(PanicWake));
        assert!(
            Pin::new(&mut first)
                .poll(&mut Context::from_waker(&waker))
                .is_pending()
        );
        pool.shutdown(Duration::ZERO);
        assert_eq!(block_on(first), Err(JoinError::Cancelled));
        assert_eq!(block_on(second), Err(JoinError::Cancelled));
        release.send(()).unwrap();
        assert_eq!(block_on(running), Ok(()));
    }

    #[test]
    fn shutdown_detaches_at_the_deadline() {
        let pool = pool(1);
        let (running, release) = held_job(&pool);
        pool.shutdown(Duration::ZERO);
        assert_eq!(pool.stats().running, 1);
        assert!(pool.shared.state.lock().threads.is_empty());
        release.send(()).unwrap();
        assert_eq!(block_on(running), Ok(()));
        wait_until(|| pool.stats().threads == 0);
    }

    #[test]
    fn workers_can_call_shutdown() {
        let pool = pool(2);
        let ready = Arc::new(std::sync::Barrier::new(2));
        let spawn = || {
            let pool = pool.clone();
            let ready = ready.clone();
            pool.clone().spawn(move || {
                ready.wait();
                pool.shutdown(WAIT);
            })
        };
        let first = spawn();
        let second = spawn();
        assert_eq!(block_on(first), Ok(()));
        assert_eq!(block_on(second), Ok(()));
        pool.shutdown(WAIT);
        assert_eq!(pool.stats().threads, 0);
    }

    #[test]
    fn applies_affinity_before_the_start_hook_and_job() {
        let cpu = crate::cpu::thread_affinity().unwrap()[0];
        let (report, observed) = mpsc::channel();
        let pool = BlockingPool::new(
            BlockingConfig {
                name: "test-worker".into(),
                cpus: Some(vec![cpu]),
                ..BlockingConfig::default()
            },
            Some(Arc::new(move || {
                report.send(crate::cpu::thread_affinity().unwrap()).unwrap()
            })),
        )
        .unwrap();
        let task = pool.spawn(|| {
            assert_eq!(thread::current().name(), Some("test-worker-0"));
            crate::cpu::thread_affinity().unwrap()
        });
        assert_eq!(observed.recv_timeout(WAIT).unwrap(), [cpu]);
        assert_eq!(block_on(task), Ok(vec![cpu]));
        pool.shutdown(WAIT);
    }

    #[test]
    fn bounded_queue_rejects_and_expires_without_running_user_code() {
        let pool = BlockingPool::with_limit(
            BlockingConfig {
                max_threads: 1,
                ..Default::default()
            },
            None,
            Some(1),
        )
        .unwrap();
        let (held, release) = held_job(&pool);
        let at = Instant::now() + Duration::from_millis(20);
        let queued = pool.try_spawn(Some(at), || panic!("expired")).unwrap();
        assert!(matches!(
            pool.try_spawn(None, || ()),
            Err(BlockingError::Full)
        ));
        thread::sleep(at.saturating_duration_since(Instant::now()));
        release.send(()).unwrap();
        block_on(held).unwrap();
        assert_eq!(block_on(queued), Err(JoinError::Cancelled));
        assert_eq!(pool.stats().rejected, 1);
        assert_eq!(pool.stats().cancelled, 1);
        assert_eq!(block_on(pool.spawn(|| 7)), Ok(7));
        pool.shutdown(WAIT);
        assert!(matches!(
            pool.try_spawn(None, || ()),
            Err(BlockingError::Closed)
        ));
    }
}
