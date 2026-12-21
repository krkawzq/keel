//! Reusable low-latency fork-join pool for read-only parallel directory queries.
//!
//! Preserves single-writer ownership of `Router` and `Directory` by lending
//! immutable `Sync` views during bounded batch-query phases and joining every
//! participating worker before returning control to the writer loop.
//!
//! Workers join an open generation atomically via a packed `(epoch, active)`
//! word. Once the caller finishes claiming work and closes the generation, it
//! waits only for workers that actually joined—never for sleeping threads that
//! have not yet woken up.

use parking_lot::{Condvar, Mutex};
use std::any::Any;
use std::mem::{ManuallyDrop, MaybeUninit};
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::thread::{self, JoinHandle};

const MIN_PARALLEL_ITEMS: usize = 4;
/// Minimum off-critical-path work (`total_work - max_item_work`, in page-lookup
/// units) required before waking background threads beats inline execution.
const MIN_PARALLEL_WORK: usize = 256;
/// Target work units per background worker used to avoid waking extra threads
/// for medium batches.
const WORK_PER_WORKER: usize = 256;

const MAX_THREADS: usize = 64;
const ACTIVE_MASK: u64 = 0xFFFF;
const GEN_SHIFT: u32 = 16;
const GEN_ONE: u64 = 1 << GEN_SHIFT;
const WORKER_SPIN_ITERS: u32 = 512;
const OWNER_SPIN_ITERS: u32 = 512;

#[repr(align(64))]
struct Padded<T>(T);

#[repr(align(64))]
struct WorkerPark {
    sleeping: AtomicBool,
    lock: Mutex<bool>,
    cv: Condvar,
}

impl WorkerPark {
    fn new() -> Self {
        Self {
            sleeping: AtomicBool::new(false),
            lock: Mutex::new(false),
            cv: Condvar::new(),
        }
    }

    #[inline]
    fn wake(&self) {
        // SeqCst pairs with the worker's SeqCst store of `sleeping = true`
        // followed by its SeqCst load of `state` to prevent lost wakeups.
        if self.sleeping.load(Ordering::SeqCst) {
            let mut parked = self.lock.lock();
            if *parked {
                *parked = false;
                self.sleeping.store(false, Ordering::Release);
                self.cv.notify_one();
            }
        }
    }
}

struct Job {
    run_range: unsafe fn(*const (), usize, usize),
    ctx: *const (),
    len: usize,
    chunk: usize,
    next: Padded<AtomicUsize>,
    panicked: AtomicBool,
    panic: Mutex<Option<Box<dyn Any + Send + 'static>>>,
}

// SAFETY: `ctx` points to a stack-resident `Sync` context guarded by
// `BarrierGuard`, which joins every participating worker before `Job` or `ctx`
// can be dropped.
unsafe impl Send for Job {}
unsafe impl Sync for Job {}

struct Shared {
    /// High 48 bits: monotonic generation (odd = open for joining, even = closed).
    /// Low 16 bits: count of background workers currently executing this job.
    state: Padded<AtomicU64>,
    job: AtomicPtr<Job>,
    shutdown: AtomicBool,
    parks: Vec<WorkerPark>,
    done_lock: Mutex<()>,
    done_cv: Condvar,
}

/// Single-allocation parallel output buffer.
///
/// Each index in `0..len` is claimed exclusively by at most one thread via
/// `Job::next` and written once. `Drop` cleans up only initialized slots on
/// panic, while `into_vec` reinterprets the buffer in place with zero copy.
struct OutputBuf<T> {
    ptr: *mut MaybeUninit<T>,
    len: usize,
    cap: usize,
    init: Vec<AtomicBool>,
}

// SAFETY: Disjoint indices are written by distinct threads; `T: Send` allows
// transferring written values back to the owning thread after the `Acquire`
// completion barrier.
unsafe impl<T: Send> Sync for OutputBuf<T> {}

impl<T> OutputBuf<T> {
    fn new(len: usize) -> Self {
        let mut raw = ManuallyDrop::new(Vec::<MaybeUninit<T>>::with_capacity(len));
        let ptr = raw.as_mut_ptr();
        let cap = raw.capacity();
        let init = (0..len).map(|_| AtomicBool::new(false)).collect();
        Self {
            ptr,
            len,
            cap,
            init,
        }
    }

    #[inline]
    unsafe fn write_range(&self, start: usize, end: usize, f: &(impl Fn(usize) -> T + Sync)) {
        for i in start..end {
            let val = f(i);
            // SAFETY: `[start..end)` is uniquely claimed by this thread and
            // `i < self.len <= self.cap`.
            unsafe { (*self.ptr.add(i)).write(val) };
            self.init[i].store(true, Ordering::Relaxed);
        }
    }

    fn into_vec(mut self) -> Vec<T> {
        debug_assert!(self.init.iter_mut().all(|f| *f.get_mut()));
        let ptr = self.ptr as *mut T;
        let len = self.len;
        let cap = self.cap;
        // Disarm `Drop` so ownership of the backing allocation transfers cleanly.
        self.len = 0;
        self.cap = 0;
        self.init.clear();
        // SAFETY: Every slot `0..len` was initialized and synchronized by the
        // completion barrier, and `MaybeUninit<T>` has the same layout as `T`.
        unsafe { Vec::from_raw_parts(ptr, len, cap) }
    }
}

impl<T> Drop for OutputBuf<T> {
    fn drop(&mut self) {
        if self.cap == 0 {
            return;
        }
        // SAFETY: Called only after `BarrierGuard` has joined all workers.
        for (i, flag) in self.init.iter_mut().enumerate() {
            if *flag.get_mut() {
                unsafe { (*self.ptr.add(i)).assume_init_drop() };
            }
        }
        // SAFETY: Reconstructs the uninitialized backing Vec to free memory
        // without double-dropping elements.
        let _ = unsafe { Vec::from_raw_parts(self.ptr, 0, self.cap) };
    }
}

pub(crate) struct QueryPool {
    workers: usize,
    shared: Option<Arc<Shared>>,
    handles: Vec<JoinHandle<()>>,
}

impl QueryPool {
    pub(crate) fn new(threads: usize) -> Self {
        Self {
            workers: threads.min(MAX_THREADS).saturating_sub(1),
            shared: None,
            handles: Vec::new(),
        }
    }

    fn start(&mut self) {
        let shared = Arc::new(Shared {
            state: Padded(AtomicU64::new(0)),
            job: AtomicPtr::new(std::ptr::null_mut()),
            shutdown: AtomicBool::new(false),
            parks: (0..self.workers).map(|_| WorkerPark::new()).collect(),
            done_lock: Mutex::new(()),
            done_cv: Condvar::new(),
        });
        let mut handles = Vec::with_capacity(self.workers);
        for wid in 0..self.workers {
            let s = Arc::clone(&shared);
            match thread::Builder::new()
                .name(format!("router-query-{wid}"))
                .spawn(move || worker_loop(wid, s))
            {
                Ok(handle) => handles.push(handle),
                Err(_) => {
                    // Shut down any partially started workers and fall back to inline execution.
                    self.shared = Some(shared);
                    self.handles = handles;
                    self.workers = 0;
                    self.join();
                    return;
                }
            }
        }
        self.shared = Some(shared);
        self.handles = handles;
    }

    fn join(&mut self) {
        if let Some(shared) = self.shared.take() {
            shared.shutdown.store(true, Ordering::SeqCst);
            shared.state.0.fetch_add(GEN_ONE * 2, Ordering::SeqCst);
            for park in &shared.parks {
                let mut parked = park.lock.lock();
                *parked = false;
                park.sleeping.store(false, Ordering::Release);
                park.cv.notify_one();
            }
        }
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }

    #[cfg(test)]
    pub(crate) fn map<T: Send>(&mut self, len: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
        self.map_weighted(len, usize::MAX, f)
    }

    /// Evaluates `f(0..len)` in parallel when both item count and off-critical-path
    /// `parallel_work` justify thread dispatch; otherwise runs inline on the caller.
    pub(crate) fn map_weighted<T: Send, F: Fn(usize) -> T + Sync>(
        &mut self,
        len: usize,
        parallel_work: usize,
        f: F,
    ) -> Vec<T> {
        if len < MIN_PARALLEL_ITEMS || self.workers == 0 || parallel_work < MIN_PARALLEL_WORK {
            return (0..len).map(f).collect();
        }
        if self.shared.is_none() {
            self.start();
        }
        let Some(shared) = self.shared.as_ref() else {
            return (0..len).map(f).collect();
        };

        let want_workers = self
            .workers
            .min(len - 1)
            .min((parallel_work / WORK_PER_WORKER).max(1));
        let participants = want_workers + 1;
        let chunk = (len / (participants * 4)).clamp(1, 8);

        struct Ctx<'a, T, F> {
            out: &'a OutputBuf<T>,
            f: &'a F,
        }
        unsafe fn trampoline<T: Send, F: Fn(usize) -> T + Sync>(
            ctx: *const (),
            start: usize,
            end: usize,
        ) {
            // SAFETY: `ctx` points to a live stack `Ctx<T, F>` guarded by
            // `BarrierGuard`, and `[start..end)` is uniquely claimed.
            let ctx = unsafe { &*(ctx as *const Ctx<'_, T, F>) };
            unsafe { ctx.out.write_range(start, end, ctx.f) };
        }

        // Declaration order matters: `barrier` drops first (joining workers),
        // then `job`, then `ctx`, then `out`.
        let out = OutputBuf::<T>::new(len);
        let ctx = Ctx { out: &out, f: &f };
        let job = Job {
            run_range: trampoline::<T, F>,
            ctx: (&ctx as *const Ctx<'_, T, F>).cast(),
            len,
            chunk,
            next: Padded(AtomicUsize::new(0)),
            panicked: AtomicBool::new(false),
            panic: Mutex::new(None),
        };

        struct BarrierGuard<'a> {
            shared: &'a Shared,
            job: &'a Job,
        }
        impl Drop for BarrierGuard<'_> {
            fn drop(&mut self) {
                // Prevent further index claims when unwinding, then close the
                // open generation so no additional workers can join.
                self.job.next.0.store(self.job.len, Ordering::Relaxed);
                let prev = self.shared.state.0.fetch_add(GEN_ONE, Ordering::AcqRel);
                debug_assert!(((prev >> GEN_SHIFT) & 1) == 1);
                if (prev & ACTIVE_MASK) != 0 {
                    let mut spins = 0u32;
                    while (self.shared.state.0.load(Ordering::Acquire) & ACTIVE_MASK) != 0 {
                        if spins < OWNER_SPIN_ITERS {
                            spins += 1;
                            std::hint::spin_loop();
                        } else {
                            let mut g = self.shared.done_lock.lock();
                            while (self.shared.state.0.load(Ordering::Acquire) & ACTIVE_MASK) != 0 {
                                self.shared.done_cv.wait(&mut g);
                            }
                        }
                    }
                }
                self.shared
                    .job
                    .store(std::ptr::null_mut(), Ordering::Relaxed);
            }
        }

        shared
            .job
            .store(&job as *const Job as *mut Job, Ordering::Relaxed);
        let prev = shared.state.0.fetch_add(GEN_ONE, Ordering::SeqCst);
        debug_assert_eq!(prev & ACTIVE_MASK, 0);
        debug_assert!(((prev >> GEN_SHIFT) & 1) == 0);

        let barrier = BarrierGuard { shared, job: &job };

        for park in &shared.parks[..want_workers] {
            park.wake();
        }

        run_job(&job);
        drop(barrier);

        if let Some(p) = job.panic.into_inner() {
            resume_unwind(p);
        }
        out.into_vec()
    }
}

impl Drop for QueryPool {
    fn drop(&mut self) {
        self.join();
    }
}

fn run_job(job: &Job) {
    let chunk = job.chunk;
    let len = job.len;
    loop {
        if job.panicked.load(Ordering::Relaxed) {
            break;
        }
        let start = job.next.0.fetch_add(chunk, Ordering::Relaxed);
        if start >= len {
            break;
        }
        let end = (start + chunk).min(len);
        // SAFETY: `[start..end)` is exclusively claimed by this thread and
        // `job.ctx` remains valid until all active workers exit.
        unsafe { (job.run_range)(job.ctx, start, end) };
    }
}

fn worker_loop(wid: usize, shared: Arc<Shared>) {
    let park = &shared.parks[wid];
    let mut last_epoch = 0u64;
    loop {
        let mut spins = 0u32;
        let joined_epoch = loop {
            let st = shared.state.0.load(Ordering::Acquire);
            if shared.shutdown.load(Ordering::Acquire) {
                return;
            }
            let epoch = st >> GEN_SHIFT;
            if (epoch & 1) == 1 && epoch > last_epoch {
                if shared
                    .state
                    .0
                    .compare_exchange_weak(st, st + 1, Ordering::AcqRel, Ordering::Relaxed)
                    .is_ok()
                {
                    break epoch;
                }
                continue;
            }
            if spins < WORKER_SPIN_ITERS {
                spins += 1;
                std::hint::spin_loop();
            } else {
                let mut parked = park.lock.lock();
                *parked = true;
                park.sleeping.store(true, Ordering::SeqCst);
                let st = shared.state.0.load(Ordering::SeqCst);
                if shared.shutdown.load(Ordering::Acquire) {
                    *parked = false;
                    park.sleeping.store(false, Ordering::Release);
                    return;
                }
                let epoch = st >> GEN_SHIFT;
                if (epoch & 1) == 1 && epoch > last_epoch {
                    *parked = false;
                    park.sleeping.store(false, Ordering::Release);
                    spins = 0;
                    continue;
                }
                while *parked {
                    park.cv.wait(&mut parked);
                }
                spins = 0;
            }
        };
        last_epoch = joined_epoch;

        struct WorkerGuard<'a>(&'a Shared);
        impl Drop for WorkerGuard<'_> {
            fn drop(&mut self) {
                let prev = self.0.state.0.fetch_sub(1, Ordering::AcqRel);
                if (prev & ACTIVE_MASK) == 1 && (((prev >> GEN_SHIFT) & 1) == 0) {
                    let _g = self.0.done_lock.lock();
                    self.0.done_cv.notify_one();
                }
            }
        }
        let _guard = WorkerGuard(&shared);

        let ptr = shared.job.load(Ordering::Acquire);
        // SAFETY: `WorkerGuard` holds an active worker slot in `state`, so
        // `BarrierGuard` cannot return or drop `Job` until `_guard` drops.
        let job = unsafe { &*ptr };
        if let Err(p) = catch_unwind(AssertUnwindSafe(|| run_job(job))) {
            job.panicked.store(true, Ordering::Relaxed);
            let mut slot = job.panic.lock();
            if slot.is_none() {
                *slot = Some(p);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU32;
    use std::time::Duration;

    #[test]
    fn parallel_and_inline_batches_execute_every_index_once() {
        for threads in [0, 1, 2, 4, 6] {
            let mut pool = QueryPool::new(threads);
            for len in [0, 1, 3, 4, 17, 64, 256] {
                let hits: Vec<AtomicU32> = (0..len).map(|_| AtomicU32::new(0)).collect();
                let order = pool.map(len, |i| {
                    hits[i].fetch_add(1, Ordering::Relaxed);
                    i
                });
                assert_eq!(order, (0..len).collect::<Vec<_>>());
                for (i, h) in hits.iter().enumerate() {
                    assert_eq!(
                        h.load(Ordering::Relaxed),
                        1,
                        "threads={threads} len={len} i={i}"
                    );
                }
            }
        }
    }

    #[test]
    fn panic_joins_borrowers_drops_initialized_values_and_reuses_pool() {
        struct TrackDrop<'a>(&'a AtomicUsize);
        impl Drop for TrackDrop<'_> {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }

        let mut pool = QueryPool::new(4);
        pool.start();
        assert!(pool.shared.is_some());
        let owner = thread::current().id();
        for panic_on_owner in [false, true] {
            let created = AtomicUsize::new(0);
            let dropped = AtomicUsize::new(0);
            let barrier = std::sync::Barrier::new(2);
            let result = catch_unwind(AssertUnwindSafe(|| {
                pool.map(16, |i| {
                    if i < 2 {
                        barrier.wait();
                        if (thread::current().id() == owner) == panic_on_owner {
                            panic!("query failed");
                        }
                    }
                    created.fetch_add(1, Ordering::Relaxed);
                    TrackDrop(&dropped)
                })
            }));
            assert!(result.is_err());
            assert_eq!(
                created.load(Ordering::Relaxed),
                dropped.load(Ordering::Relaxed),
                "initialized values must be dropped exactly once on panic"
            );
            assert_eq!(pool.map(8, |i| i * 2), [0, 2, 4, 6, 8, 10, 12, 14]);
        }
    }

    #[test]
    fn work_threshold_keeps_small_and_skewed_batches_inline() {
        let mut pool = QueryPool::new(4);
        let owner = thread::current().id();
        let out = pool.map_weighted(8, MIN_PARALLEL_WORK - 1, |i| {
            assert_eq!(thread::current().id(), owner);
            i
        });
        assert_eq!(out, (0..8).collect::<Vec<_>>());
        assert!(
            pool.shared.is_none(),
            "inline batches must not start background workers"
        );
    }

    #[test]
    fn cold_sleep_and_wake_completes_every_item() {
        let mut pool = QueryPool::new(4);
        for round in 0..4 {
            let len = 8 + round * 16;
            let out = pool.map(len, |i| i + round * 1000);
            let expected: Vec<_> = (0..len).map(|i| i + round * 1000).collect();
            assert_eq!(out, expected);
            // Allow background workers to park before the next round.
            thread::sleep(Duration::from_millis(5));
        }
    }
}
