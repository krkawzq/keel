//! Short synchronous batches on dedicated workers.
use std::{
    cell::Cell,
    collections::VecDeque,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    thread::{self, JoinHandle},
};
thread_local! { static HELPER: Cell<bool> = const {Cell::new(false)}; }

struct TaskLatch {
    remaining: AtomicUsize,
    finished: AtomicBool,
    panicked: AtomicBool,
    mu: Mutex<bool>,
    cv: Condvar,
}

impl TaskLatch {
    fn new(count: usize) -> Self {
        let done = count == 0;
        Self {
            remaining: AtomicUsize::new(count),
            finished: AtomicBool::new(done),
            panicked: AtomicBool::new(false),
            mu: Mutex::new(done),
            cv: Condvar::new(),
        }
    }

    fn finish_one(&self, did_panic: bool) {
        if did_panic {
            self.panicked.store(true, Ordering::Release);
        }
        if self.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
            {
                let mut done = self.mu.lock().unwrap_or_else(|e| e.into_inner());
                *done = true;
                self.cv.notify_one();
            }
            // Final access to `self`: `wait()` does not return until it observes
            // `finished == true` (Acquire), preventing stack-frame UAF while the
            // last worker is still holding or releasing `mu`/`cv`.
            self.finished.store(true, Ordering::Release);
        }
    }

    fn wait(&self) {
        for _ in 0..64 {
            if self.finished.load(Ordering::Acquire) {
                return;
            }
            std::hint::spin_loop();
        }
        {
            let mut done = self.mu.lock().unwrap_or_else(|e| e.into_inner());
            while !*done {
                done = self.cv.wait(done).unwrap_or_else(|e| e.into_inner());
            }
        }
        while !self.finished.load(Ordering::Acquire) {
            std::hint::spin_loop();
        }
    }
}

struct LatchGuard<'a>(&'a TaskLatch);

impl Drop for LatchGuard<'_> {
    fn drop(&mut self) {
        self.0.wait();
    }
}

struct PoolTask {
    func: fn(*const (), usize),
    ctx: *const (),
    indices: std::ops::Range<usize>,
    latch: *const TaskLatch,
}

// SAFETY: Caller's `IndexedPool::execute` guarantees `ctx` and `latch` point to `Sync` stack data
// that remains alive until `LatchGuard` observes all worker tasks have completed.
unsafe impl Send for PoolTask {}

struct PoolState {
    tasks: VecDeque<PoolTask>,
    shutdown: bool,
}

struct PoolShared {
    state: Mutex<PoolState>,
    cv: Condvar,
}

/// Fixed helpers for synchronous, short, indexed batches. Each caller participates
/// and waits for its own borrowed tasks. Use Group for cancellation and scheduling.
pub struct IndexedPool {
    shared: Arc<PoolShared>,
    workers: Vec<JoinHandle<()>>,
}

impl IndexedPool {
    /// The budget includes the caller. With no available helpers, batches run serially.
    pub fn new(name: &str, num_threads: usize) -> Self {
        let helper_count = num_threads.saturating_sub(1);
        let shared = Arc::new(PoolShared {
            state: Mutex::new(PoolState {
                tasks: VecDeque::new(),
                shutdown: false,
            }),
            cv: Condvar::new(),
        });
        let mut workers = Vec::with_capacity(helper_count);
        for idx in 0..helper_count {
            let s = shared.clone();
            if let Ok(handle) = thread::Builder::new()
                .name(format!("{name}-{idx}"))
                .spawn(move || worker_loop(&s))
            {
                workers.push(handle);
            }
        }
        Self { shared, workers }
    }

    /// Run each index once. On panic all published work drains before unwinding.
    /// Nested batches on helper threads run inline so a saturated pool makes progress.
    pub fn execute<F>(&self, total_tasks: usize, task_fn: F)
    where
        F: Fn(usize) + Sync,
    {
        if total_tasks == 0 {
            return;
        }
        if total_tasks == 1 || self.workers.is_empty() || HELPER.get() {
            for idx in 0..total_tasks {
                task_fn(idx);
            }
            return;
        }

        fn trampoline<F: Fn(usize) + Sync>(ctx: *const (), idx: usize) {
            // SAFETY: `ctx` is a valid `&F` alive until `LatchGuard::drop` completes.
            let f = unsafe { &*ctx.cast::<F>() };
            f(idx);
        }

        let remote_tasks = total_tasks - 1;
        // Keep a few ranges per helper to balance uneven work without a queue
        // entry, lock acquisition and latch update for every individual index.
        let limit = self.workers.len().saturating_mul(4);
        let chunk = if remote_tasks <= limit {
            1
        } else {
            remote_tasks.div_ceil(limit)
        };
        let ranges = remote_tasks.div_ceil(chunk);
        let latch = TaskLatch::new(ranges);
        let ctx_ptr = (&raw const task_fn).cast::<()>();
        let latch_ptr = &raw const latch;

        {
            let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            state.tasks.reserve(ranges);
            for start in (1..total_tasks).step_by(chunk) {
                state.tasks.push_back(PoolTask {
                    func: trampoline::<F>,
                    ctx: ctx_ptr,
                    indices: start..start.saturating_add(chunk).min(total_tasks),
                    latch: latch_ptr,
                });
            }
        }
        if ranges == 1 {
            self.shared.cv.notify_one();
        } else {
            self.shared.cv.notify_all();
        }

        // Guard ensures all worker threads finish reading `task_fn` and `latch` even if task 0 panics.
        let guard = LatchGuard(&latch);
        task_fn(0);
        drop(guard);

        if latch.panicked.load(Ordering::Acquire) {
            panic!("indexed worker panicked");
        }
    }
}

impl Drop for IndexedPool {
    fn drop(&mut self) {
        {
            let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            state.shutdown = true;
        }
        self.shared.cv.notify_all();
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

fn worker_loop(shared: &PoolShared) {
    HELPER.set(true);
    loop {
        let task = {
            let mut state = shared.state.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(t) = state.tasks.pop_front() {
                    break Some(t);
                }
                if state.shutdown {
                    break None;
                }
                state = shared.cv.wait(state).unwrap_or_else(|e| e.into_inner());
            }
        };
        let Some(task) = task else {
            return;
        };
        let mut panicked = false;
        for index in task.indices {
            panicked |= crate::task::catch_panic(|| (task.func)(task.ctx, index)).is_err();
        }
        // SAFETY: `task.latch` stays live on the submitter's stack until `finish_one` completes.
        unsafe { (*task.latch).finish_one(panicked) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    #[test]
    fn concurrent_borrowed_batches() {
        let pool = Arc::new(IndexedPool::new("batch", 8));
        let mut handles = Vec::new();
        for tid in 0..4usize {
            let p = pool.clone();
            handles.push(thread::spawn(move || {
                for iter in 0..3_000usize {
                    let n = (iter % 16) + 1;
                    let sum = AtomicUsize::new(0);
                    p.execute(n, |idx| {
                        sum.fetch_add(idx + 1, Ordering::Relaxed);
                    });
                    assert_eq!(
                        sum.load(Ordering::Acquire),
                        n * (n + 1) / 2,
                        "mismatch at thread {tid} iter {iter}"
                    );
                }
            }));
        }
        for h in handles {
            h.join().expect("stress caller thread panicked");
        }
    }

    #[test]
    fn uneven_batches_drain_after_a_worker_panics() {
        let pool = IndexedPool::new("chunks", 4);
        let counts: Vec<_> = (0..8195).map(|_| AtomicUsize::new(0)).collect();
        let result = catch_unwind(AssertUnwindSafe(|| {
            pool.execute(counts.len(), |i| {
                counts[i].fetch_add(1, Ordering::Relaxed);
                assert_ne!(i, 271);
            })
        }));
        assert!(result.is_err());
        assert!(counts.iter().all(|n| n.load(Ordering::Relaxed) == 1));
        assert!(pool.shared.state.lock().unwrap().tasks.capacity() < 128);
    }

    #[test]
    fn nested_batches_and_panics_drain_borrowed_tasks() {
        let pool = IndexedPool::new("nested", 2);
        let done = AtomicUsize::new(0);
        pool.execute(3, |_| {
            pool.execute(2, |_| {
                done.fetch_add(1, Ordering::Relaxed);
            })
        });
        assert_eq!(done.load(Ordering::Relaxed), 6);
        for failing in [0, 1] {
            let done = AtomicUsize::new(0);
            let result = catch_unwind(AssertUnwindSafe(|| {
                pool.execute(4, |i| {
                    assert_ne!(i, failing);
                    done.fetch_add(1, Ordering::Relaxed);
                })
            }));
            assert!(result.is_err());
            assert_eq!(done.load(Ordering::Relaxed), 3);
        }
    }
}
