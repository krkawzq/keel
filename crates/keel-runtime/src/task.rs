use std::alloc::{Layout, alloc, dealloc, handle_alloc_error};
use std::cell::{Cell, RefCell, UnsafeCell};
use std::future::Future;
use std::marker::PhantomData;
use std::mem::ManuallyDrop;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::pin::Pin;
use std::ptr::{self, NonNull};
use std::sync::Arc;
use std::sync::atomic::{
    AtomicUsize,
    Ordering::{AcqRel, Acquire, Relaxed, Release},
};
use std::task::{Context, Poll, RawWaker, RawWakerVTable, Waker};

use crate::event_loop::LoopShared;
use crate::queue::{Fifo, Link};
use crate::{JoinError, Local, TaskKind};

const SCHEDULED: usize = 1 << 0;
const RUNNING: usize = 1 << 1;
const COMPLETE: usize = 1 << 2;
const CANCELLED: usize = 1 << 3;
pub(crate) const WOKEN: usize = 1 << 4;
pub(crate) const EXPIRED: usize = 1 << 5;
const ADOPTED: usize = 1 << 6;
const FINISHING: usize = 1 << 7;
const JOIN_INTEREST: usize = 1 << 8;
const JOIN_WAKER: usize = 1 << 9;
const TERMINAL: usize = COMPLETE | FINISHING;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Priority {
    High,
    #[default]
    Normal,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TaskOpts {
    pub name: &'static str,
    pub priority: Priority,
}

impl Default for TaskOpts {
    fn default() -> Self {
        Self {
            name: "task",
            priority: Priority::Normal,
        }
    }
}

/// Dropping the handle detaches the task. Use [Self::abort] to cancel it.
pub struct JoinHandle<T> {
    task: TaskRef,
    join: NonNull<Join<T>>,
    _output: PhantomData<T>,
}

// SAFETY: the state bits synchronize slot ownership, and the handle owns a task reference.
unsafe impl<T: Send> Send for JoinHandle<T> {}

struct Join<T> {
    result: UnsafeCell<Option<Result<T, JoinError>>>,
    waker: UnsafeCell<Option<Waker>>,
}

impl<T> JoinHandle<T> {
    pub fn abort(&self) {
        self.task.cancel();
    }

    pub fn is_finished(&self) -> bool {
        self.task.is_finished()
    }

    fn slot(&self) -> &Join<T> {
        // SAFETY: the handle's task reference keeps the join slot alive.
        unsafe { self.join.as_ref() }
    }
}

impl<T> Future for JoinHandle<T> {
    type Output = Result<T, JoinError>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let state = &self.task.header().state;
        let join = self.slot();
        let mut old = state.load(Acquire);
        while old & COMPLETE == 0 {
            if old & JOIN_WAKER == 0 {
                // SAFETY: before COMPLETE, a clear JOIN_WAKER gives this
                // handle exclusive access to the waker slot.
                let waker = unsafe { &mut *join.waker.get() };
                if waker.as_ref().is_none_or(|w| !w.will_wake(cx.waker())) {
                    drop(waker.take());
                    *waker = Some(cx.waker().clone());
                }
                loop {
                    match state.compare_exchange_weak(old, old | JOIN_WAKER, AcqRel, Acquire) {
                        Ok(_) => return Poll::Pending,
                        Err(actual) if actual & COMPLETE != 0 => {
                            // SAFETY: COMPLETE won before we published this waker.
                            drop(unsafe { &mut *join.waker.get() }.take());
                            break;
                        }
                        Err(actual) => old = actual,
                    }
                }
                break;
            }
            match state.compare_exchange_weak(old, old & !JOIN_WAKER, AcqRel, Acquire) {
                Ok(_) => old &= !JOIN_WAKER,
                Err(actual) => old = actual,
            }
        }
        // SAFETY: the acquire observed COMPLETE, transferring the result to
        // the interested handle. Future::poll serializes accesses to the slot.
        let result = unsafe { &mut *join.result.get() }.take();
        Poll::Ready(result.expect("JoinHandle polled after completion"))
    }
}

impl<T> Drop for JoinHandle<T> {
    fn drop(&mut self) {
        let state = &self.task.header().state;
        let join = self.slot();
        let mut old = state.load(Acquire);
        loop {
            if old & COMPLETE != 0 {
                // SAFETY: COMPLETE gave the result to this handle. The
                // completing task still owns any published waker.
                drop(unsafe { &mut *join.result.get() }.take());
                return;
            }
            match state.compare_exchange_weak(
                old,
                old & !(JOIN_INTEREST | JOIN_WAKER),
                AcqRel,
                Acquire,
            ) {
                Ok(_) => {
                    // SAFETY: the detach won before completion and revoked
                    // the task's access to the waker slot.
                    drop(unsafe { &mut *join.waker.get() }.take());
                    return;
                }
                Err(actual) => old = actual,
            }
        }
    }
}

#[repr(C)]
struct Header {
    link: Link,
    refs: AtomicUsize,
    state: AtomicUsize,
    shared: Arc<LoopShared>,
    vtable: &'static Vtable,
    name: &'static str,
    stats: Cell<usize>,
    slot: Cell<usize>,
    class: Option<u8>,
    priority: Priority,
}

#[repr(C)]
struct TaskCell<W: Work> {
    header: Header,
    live: Cell<bool>,
    work: UnsafeCell<ManuallyDrop<W>>,
    join: Join<W::Output>,
}

struct Vtable {
    layout: Layout,
    kind: TaskKind,
    run: unsafe fn(&TaskRef, &Local, usize) -> AfterRun,
    cancel: unsafe fn(&TaskRef, Option<&Local>),
    destroy: unsafe fn(NonNull<Header>),
}

pub(crate) struct TaskRef(NonNull<Header>);

// SAFETY: remote operations only touch synchronized header/Join fields or
// transfer the intrusive link. Only the loop accesses the bound work and stats.
unsafe impl Send for TaskRef {}
// SAFETY: synchronized fields allow shared access from multiple Wakers.
unsafe impl Sync for TaskRef {}

pub(crate) trait Work {
    type Output;
    const KIND: TaskKind;

    /// The cell stays pinned until finish drops the work in place.
    fn poll(
        self: Pin<&mut Self>,
        task: &TaskRef,
        local: &Local,
        flags: usize,
    ) -> WorkPoll<Self::Output>;

    fn lifecycle(&self) -> Option<Arc<crate::source::Lifecycle>> {
        None
    }

    fn detach(self: Pin<&mut Self>, _task: &TaskRef, _local: &Local) {}
}

pub(crate) enum WorkPoll<T> {
    Pending,
    Again,
    Ready(T),
}

enum AfterRun {
    Pending,
    Again,
    Complete,
}

enum FutureWork<F, Make> {
    Init(Make),
    Running(F),
    Empty,
}

impl<F: Future, Make: FnOnce() -> F> Work for FutureWork<F, Make> {
    type Output = F::Output;
    const KIND: TaskKind = TaskKind::Future;

    fn poll(
        self: Pin<&mut Self>,
        task: &TaskRef,
        _local: &Local,
        _flags: usize,
    ) -> WorkPoll<Self::Output> {
        // SAFETY: the factory is unpinned and the future is installed once, before its first poll.
        let this = unsafe { self.get_unchecked_mut() };
        if matches!(this, Self::Init(_)) {
            let Self::Init(make) = std::mem::replace(this, Self::Empty) else {
                unreachable!()
            };
            *this = Self::Running(make());
        }
        let Self::Running(future) = this else {
            unreachable!()
        };
        // SAFETY: this Waker only borrows the active dispatch reference.
        // The poll cannot consume it, and clones acquire their own references.
        let waker = ManuallyDrop::new(unsafe {
            Waker::from_raw(RawWaker::new(task.0.as_ptr().cast(), &WAKER))
        });
        // SAFETY: the future remains in this pinned cell until it is dropped.
        match unsafe { Pin::new_unchecked(future) }.poll(&mut Context::from_waker(&waker)) {
            Poll::Pending => WorkPoll::Pending,
            Poll::Ready(value) => WorkPoll::Ready(value),
        }
    }
}

impl TaskRef {
    pub(crate) fn future<F, Make>(
        shared: &Arc<LoopShared>,
        pool: Option<&TaskPool>,
        opts: TaskOpts,
        make: Make,
    ) -> (Self, JoinHandle<F::Output>)
    where
        F: Future,
        Make: FnOnce() -> F,
    {
        let (task, join) =
            Self::allocate(shared, pool, opts, FutureWork::<F, Make>::Init(make), true);
        let handle = JoinHandle {
            task: Self(task.0),
            join,
            _output: PhantomData,
        };
        (task, handle)
    }

    pub(crate) fn source<W: Work<Output = ()>>(
        shared: &Arc<LoopShared>,
        pool: Option<&TaskPool>,
        opts: TaskOpts,
        work: W,
    ) -> Self {
        Self::allocate(shared, pool, opts, work, false).0
    }

    pub(crate) fn detached<F, Make>(
        shared: &Arc<LoopShared>,
        pool: Option<&TaskPool>,
        make: Make,
    ) -> Self
    where
        F: Future<Output = ()>,
        Make: FnOnce() -> F,
    {
        Self::allocate(
            shared,
            pool,
            TaskOpts::default(),
            FutureWork::<F, Make>::Init(make),
            false,
        )
        .0
    }

    fn allocate<W: Work>(
        shared: &Arc<LoopShared>,
        pool: Option<&TaskPool>,
        opts: TaskOpts,
        work: W,
        interested: bool,
    ) -> (Self, NonNull<Join<W::Output>>) {
        let vtable = &TaskCell::<W>::VTABLE;
        let class = pool.and_then(|_| pool_class(vtable.layout));
        let memory = if let (Some(pool), Some(class)) = (pool, class) {
            pool.allocate(class)
        } else {
            // Remote submissions can outlive the loop that would own a cache.
            // Oversized or over-aligned cells also use the global allocator.
            allocate(vtable.layout)
        };
        let cell: NonNull<TaskCell<W>> = memory.cast();
        // SAFETY: memory fits the cell and is exclusively owned until initialized.
        unsafe {
            cell.as_ptr().write(TaskCell {
                header: Header {
                    link: Link::new(),
                    refs: AtomicUsize::new(1 + usize::from(interested)),
                    state: AtomicUsize::new(
                        SCHEDULED
                            | if interested { JOIN_INTEREST } else { 0 }
                            | if pool.is_some() { ADOPTED } else { 0 },
                    ),
                    shared: shared.clone(),
                    vtable,
                    class: class.map(|class| class as u8),
                    name: opts.name,
                    priority: opts.priority,
                    stats: Cell::new(0),
                    slot: Cell::new(usize::MAX),
                },
                live: Cell::new(true),
                work: UnsafeCell::new(ManuallyDrop::new(work)),
                join: Join {
                    result: UnsafeCell::new(None),
                    waker: UnsafeCell::new(None),
                },
            });
            (Self(cell.cast()), NonNull::from(&(*cell.as_ptr()).join))
        }
    }

    fn header(&self) -> &Header {
        // SAFETY: a TaskRef owns a live counted reference to this header.
        unsafe { self.0.as_ref() }
    }

    pub(crate) fn into_link(self) -> *mut Link {
        ManuallyDrop::new(self).0.cast().as_ptr()
    }

    pub(crate) unsafe fn from_link(link: *mut Link) -> Self {
        // SAFETY: the caller took ownership of a previously transferred reference.
        Self(unsafe { NonNull::new_unchecked(link.cast()) })
    }

    pub(crate) fn table_slot(&self) -> &Cell<usize> {
        &self.header().slot
    }

    pub(crate) fn priority(&self) -> Priority {
        self.header().priority
    }

    pub(crate) fn name(&self) -> &'static str {
        self.header().name
    }

    pub(crate) fn stats_slot(&self) -> &Cell<usize> {
        &self.header().stats
    }

    pub(crate) fn is_finished(&self) -> bool {
        self.header().state.load(Acquire) & COMPLETE != 0
    }

    pub(crate) fn adopt(&self) {
        self.header().state.fetch_or(ADOPTED, Relaxed);
    }

    pub(crate) fn is_adopted(&self) -> bool {
        self.header().state.load(Acquire) & ADOPTED != 0
    }

    pub(crate) fn waker(&self) -> Waker {
        // SAFETY: this RawWaker holds one task reference, consumed by wake or drop.
        unsafe { Waker::from_raw(RawWaker::new(self.clone().into_link().cast(), &WAKER)) }
    }

    pub(crate) fn cancel(&self) {
        self.schedule(CANCELLED);
    }

    fn mark_scheduled(&self, flags: usize) -> bool {
        let header = self.header();
        let mut old = header.state.load(Acquire);
        loop {
            if old & TERMINAL != 0 || header.shared.is_closed() {
                return false;
            }
            let new = old | SCHEDULED | flags;
            if new == old {
                return false;
            }
            match header
                .state
                .compare_exchange_weak(old, new, AcqRel, Acquire)
            {
                // A running task already owns the dispatch reference.
                Ok(_) => return old & (SCHEDULED | RUNNING) == 0,
                Err(actual) => old = actual,
            }
        }
    }

    pub(crate) fn schedule(&self, flags: usize) {
        if !self.mark_scheduled(flags) {
            return;
        }
        let shared = &self.header().shared;
        let local = Local::with_current(|local| {
            if Arc::ptr_eq(local.shared(), shared) {
                local.enqueue(self.clone());
                true
            } else {
                false
            }
        });
        if local != Some(true) {
            shared.submit(self.clone());
        }
    }

    /// Reuse the reference supplied by a readiness event on the owning loop.
    pub(crate) fn schedule_local(self, local: &Local) {
        debug_assert!(Arc::ptr_eq(local.shared(), &self.header().shared));
        if self.mark_scheduled(0) {
            local.enqueue(self);
        }
    }

    pub(crate) fn enter(self, local: &Local) {
        let state = &self.header().state;
        let mut old = state.load(Acquire);
        loop {
            if old & TERMINAL != 0 {
                return;
            }
            let next = (old & !(SCHEDULED | WOKEN | EXPIRED)) | RUNNING;
            match state.compare_exchange_weak(old, next, AcqRel, Acquire) {
                Ok(_) => break,
                Err(actual) => old = actual,
            }
        }
        let after = if old & CANCELLED != 0 {
            self.finish(Some(local));
            AfterRun::Complete
        } else {
            // SAFETY: only the owner enters work, and RUNNING is held through the callback.
            unsafe { (self.header().vtable.run)(&self, local, old) }
        };
        match after {
            AfterRun::Complete => local.remove_task(&self),
            AfterRun::Again if !self.header().shared.is_closed() => {
                // Mark the task scheduled before relinquishing RUNNING so a
                // concurrent wake cannot enqueue its intrusive link twice.
                let mut old = state.load(Relaxed);
                loop {
                    let next = (old | SCHEDULED) & !RUNNING;
                    match state.compare_exchange_weak(old, next, AcqRel, Relaxed) {
                        Ok(_) => break,
                        Err(actual) => old = actual,
                    }
                }
                local.enqueue(self);
            }
            _ => {
                if state.fetch_and(!RUNNING, AcqRel) & SCHEDULED != 0 {
                    local.enqueue(self);
                }
            }
        }
    }

    pub(crate) fn finish(&self, local: Option<&Local>) {
        if self.header().state.fetch_or(FINISHING, AcqRel) & TERMINAL == 0 {
            // SAFETY: the owner may finish bound work. Without a Local, the
            // remote queue can only discard a never-adopted, Send factory.
            unsafe { (self.header().vtable.cancel)(self, local) };
        }
    }
}

impl Clone for TaskRef {
    fn clone(&self) -> Self {
        if self.header().refs.fetch_add(1, Relaxed) > isize::MAX as usize {
            std::process::abort();
        }
        Self(self.0)
    }
}

impl Drop for TaskRef {
    fn drop(&mut self) {
        let header = self.header();
        if header.refs.fetch_sub(1, Release) != 1 {
            return;
        }
        // Acquire the release sequence on the last drop. An explicit load
        // also makes the handoff visible to thread sanitizers.
        header.refs.load(Acquire);
        let vtable = header.vtable;
        let class = header.class;
        // SAFETY: the last reference exclusively owns the header. Move the
        // Arc out before destroying the remaining fields.
        let shared = unsafe { ptr::read(&raw const (*self.0.as_ptr()).shared) };
        unsafe { (vtable.destroy)(self.0) };
        if let Some(class) = class.map(usize::from) {
            let link = self.0.cast::<Link>();
            // SAFETY: the cell has been dropped and the block still belongs to us.
            unsafe { link.as_ptr().write(Link::new()) };
            let returned = Local::with_current(|local| {
                if Arc::ptr_eq(local.shared(), &shared) && !shared.is_closed() {
                    local.pool().release(class, link);
                    true
                } else {
                    false
                }
            });
            if returned != Some(true) {
                shared.return_block(class, link);
            }
        } else {
            // SAFETY: this memory was allocated with the same layout.
            unsafe { dealloc(self.0.cast().as_ptr(), vtable.layout) };
        }
    }
}

impl<W: Work> TaskCell<W> {
    const VTABLE: Vtable = Vtable {
        layout: Layout::new::<Self>(),
        kind: W::KIND,
        run: Self::run,
        cancel: Self::cancel,
        destroy: Self::destroy,
    };

    unsafe fn run(task: &TaskRef, local: &Local, flags: usize) -> AfterRun {
        // SAFETY: the vtable is generated for the exact type and the loop owns the work.
        let cell = unsafe { task.0.cast::<Self>().as_ref() };
        let result = caught(|| {
            // SAFETY: the work remains pinned and access is exclusive on the loop.
            unsafe { Pin::new_unchecked(&mut **cell.work.get()) }.poll(task, local, flags)
        });
        local.record_entry(task);
        let outcome = match result {
            Ok(WorkPoll::Pending) => return AfterRun::Pending,
            Ok(WorkPoll::Again) => return AfterRun::Again,
            Ok(WorkPoll::Ready(value)) => Ok(value),
            Err(message) => Err(JoinError::Panicked(message)),
        };
        // Claim terminal ownership before detach or drop can run user code.
        task.header().state.fetch_or(FINISHING, AcqRel);
        cell.finish(task, Some(local), outcome);
        AfterRun::Complete
    }

    unsafe fn cancel(task: &TaskRef, local: Option<&Local>) {
        // SAFETY: cancellation has exclusive access to this task's live work.
        let cell = unsafe { task.0.cast::<Self>().as_ref() };
        cell.finish(task, local, Err(JoinError::Cancelled));
    }

    fn finish(
        &self,
        task: &TaskRef,
        local: Option<&Local>,
        mut outcome: Result<W::Output, JoinError>,
    ) {
        if let Some(local) = local
            && let Err(message) = caught(|| {
                // SAFETY: the owner holds exclusive access to the pinned work.
                unsafe { Pin::new_unchecked(&mut **self.work.get()) }.detach(task, local);
            })
        {
            report_if_secondary(local, task, &mut outcome, message);
        }
        // SAFETY: terminal ownership keeps live work pinned and inaccessible to
        // other threads. Retain only its signal until drop and COMPLETE publish.
        let lifecycle = unsafe { &**self.work.get() }.lifecycle();
        self.live.set(false);
        if let Err(message) = caught(|| {
            // SAFETY: work is dropped exactly once and stays at its pinned address.
            unsafe { ManuallyDrop::drop(&mut *self.work.get()) };
        }) && let Some(local) = local
        {
            report_if_secondary(local, task, &mut outcome, message);
        }

        if let (Some(local), Err(JoinError::Panicked(message))) = (local, &outcome) {
            local.report_task_panic(task, self.header.vtable.kind, message);
        }

        let state = &self.header.state;
        let (discarded, waker) = if state.load(Relaxed) & JOIN_INTEREST != 0 {
            // SAFETY: while COMPLETE is clear only the task can write the result.
            unsafe { *self.join.result.get() = Some(outcome) };
            let previous = state.fetch_or(COMPLETE, AcqRel);
            if previous & JOIN_INTEREST == 0 {
                // SAFETY: detach transferred no result to the handle.
                (unsafe { &mut *self.join.result.get() }.take(), None)
            } else {
                let waker = if previous & JOIN_WAKER != 0 {
                    // SAFETY: publishing COMPLETE won against handle-side
                    // revocation; the task exclusively owns the published waker.
                    unsafe { &mut *self.join.waker.get() }.take()
                } else {
                    None
                };
                (None, waker)
            }
        } else {
            state.fetch_or(COMPLETE, Release);
            (Some(outcome), None)
        };
        if let Some(lifecycle) = lifecycle {
            lifecycle.finish(discarded.as_ref().and_then(|result| result.as_ref().err()));
        }
        let may_call_user = W::KIND == TaskKind::Source
            || std::mem::needs_drop::<W>()
            || (discarded.is_some() && std::mem::needs_drop::<W::Output>())
            || waker.is_some();
        if let Err(message) = caught(|| drop(discarded))
            && let Some(local) = local
        {
            local.report_task_panic(task, self.header.vtable.kind, &message);
        }
        if let Some(waker) = waker {
            let _ = caught(|| waker.wake());
        }
        if may_call_user && let Some(local) = local {
            local.restart_entry_timer();
        }
    }

    unsafe fn destroy(ptr: NonNull<Header>) {
        let cell = ptr.cast::<Self>().as_ptr();
        // SAFETY: the final reference has been released. Work was dropped
        // in place and the caller moved out the header's Arc.
        unsafe {
            debug_assert!(!(*cell).live.get());
            ptr::drop_in_place(&raw mut (*cell).join);
        }
    }
}

fn report_if_secondary<T>(
    local: &Local,
    task: &TaskRef,
    result: &mut Result<T, JoinError>,
    message: String,
) {
    if matches!(result, Err(JoinError::Panicked(_))) {
        local.report_task_panic(task, task.header().vtable.kind, &message);
    } else {
        let previous = std::mem::replace(result, Err(JoinError::Panicked(message)));
        let _ = caught(|| drop(previous));
    }
}

pub(crate) fn caught<T>(f: impl FnOnce() -> T) -> Result<T, String> {
    catch_unwind(AssertUnwindSafe(f)).map_err(|payload| {
        let message = crate::error::panic_message(&*payload);
        if let Err(payload) = catch_unwind(AssertUnwindSafe(|| drop(payload))) {
            // A panicking panic-payload destructor must not unwind through the loop.
            std::mem::forget(payload);
        }
        message
    })
}

static WAKER: RawWakerVTable =
    RawWakerVTable::new(waker_clone, waker_wake, waker_wake_ref, waker_drop);

unsafe fn waker_clone(data: *const ()) -> RawWaker {
    // SAFETY: the original raw waker retains its reference.
    let task = ManuallyDrop::new(unsafe { TaskRef::from_link(data.cast_mut().cast()) });
    RawWaker::new(TaskRef::clone(&task).into_link().cast(), &WAKER)
}

unsafe fn waker_wake(data: *const ()) {
    // SAFETY: wake consumes the reference held by the raw waker.
    let task = unsafe { TaskRef::from_link(data.cast_mut().cast()) };
    task.schedule(WOKEN);
}

unsafe fn waker_wake_ref(data: *const ()) {
    // SAFETY: the raw waker keeps its reference.
    let task = ManuallyDrop::new(unsafe { TaskRef::from_link(data.cast_mut().cast()) });
    task.schedule(WOKEN);
}

unsafe fn waker_drop(data: *const ()) {
    // SAFETY: drop consumes the reference held by the raw waker.
    drop(unsafe { TaskRef::from_link(data.cast_mut().cast()) });
}

pub(crate) const CLASSES: usize = 7;

fn pool_class(layout: Layout) -> Option<usize> {
    let size = layout.size().max(layout.align()).max(64);
    if size > 4096 {
        return None;
    }
    Some(size.next_power_of_two().trailing_zeros() as usize - 6)
}

pub(crate) fn cache_capacity(class: usize) -> usize {
    if class <= 1 { 1024 } else { 256 }
}

fn class_layout(class: usize) -> Layout {
    let size = 64 << class;
    Layout::from_size_align(size, size).unwrap()
}

fn allocate(layout: Layout) -> NonNull<u8> {
    // SAFETY: task and pool block layouts are nonzero.
    NonNull::new(unsafe { alloc(layout) }).unwrap_or_else(|| handle_alloc_error(layout))
}

pub(crate) fn free_block(class: usize, link: NonNull<Link>) {
    // SAFETY: the free block was allocated with its class layout.
    unsafe { dealloc(link.cast().as_ptr(), class_layout(class)) };
}

struct FreeList {
    blocks: Fifo,
    len: usize,
}

pub(crate) struct TaskPool([RefCell<FreeList>; CLASSES]);

impl TaskPool {
    pub(crate) fn new() -> Self {
        Self(std::array::from_fn(|_| {
            RefCell::new(FreeList {
                blocks: Fifo::new(),
                len: 0,
            })
        }))
    }

    fn allocate(&self, class: usize) -> NonNull<u8> {
        let mut list = self.0[class].borrow_mut();
        if let Some(link) = list.blocks.pop() {
            list.len -= 1;
            return NonNull::new(link).unwrap().cast();
        }
        allocate(class_layout(class))
    }

    pub(crate) fn release(&self, class: usize, link: NonNull<Link>) {
        let mut list = self.0[class].borrow_mut();
        if list.len < cache_capacity(class) {
            // SAFETY: this free block is exclusively owned.
            unsafe { list.blocks.push(link.as_ptr()) };
            list.len += 1;
        } else {
            free_block(class, link);
        }
    }

    pub(crate) fn take_returned(&self, shared: &LoopShared) -> bool {
        shared.drain_returned(|class, link| self.release(class, link))
    }
}

impl Drop for TaskPool {
    fn drop(&mut self) {
        for (class, list) in self.0.iter_mut().enumerate() {
            while let Some(link) = list.get_mut().blocks.pop() {
                free_block(class, NonNull::new(link).unwrap());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{LoopId, Runtime, spawn_local};

    #[test]
    fn remote_join_drop_storm_limits_owner_recycling_and_restores_capacity() {
        let rt = Runtime::current_thread().unwrap();
        for _ in 0..2 {
            let (mut handles, owner, class) = rt
                .block_on(LoopId(0), async {
                    let mut handles: Vec<_> =
                        (0..8192).map(|_| spawn_local(async { 1u32 })).collect();
                    for handle in &mut handles {
                        assert_eq!(handle.await.unwrap(), 1);
                    }
                    let task = &handles[0].task;
                    let class = usize::from(task.header().class.unwrap());
                    let owner = task.header().shared.clone();
                    (handles, owner, class)
                })
                .unwrap();
            std::thread::scope(|scope| {
                for _ in 0..8 {
                    let batch = handles.split_off(handles.len() - 1024);
                    scope.spawn(move || drop(batch));
                }
            });
            let mut recycled = 0;
            assert!(owner.drain_returned(|index, link| {
                assert_eq!(index, class);
                free_block(index, link);
                recycled += 1;
            }));
            assert_eq!(recycled, cache_capacity(class));
            assert!(!owner.drain_returned(free_block));
        }
    }

    #[test]
    fn shutdown_racing_remote_join_drops_leaves_no_deferred_recycling() {
        let rt = Runtime::current_thread().unwrap();
        let (mut handles, owner) = rt
            .block_on(LoopId(0), async {
                let mut handles: Vec<_> = (0..8192).map(|_| spawn_local(async { 1u32 })).collect();
                for handle in &mut handles {
                    assert_eq!(handle.await.unwrap(), 1);
                }
                let owner = handles[0].task.header().shared.clone();
                (handles, owner)
            })
            .unwrap();
        let barrier = std::sync::Barrier::new(5);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                let mut batch = handles.split_off(handles.len() - 2048);
                let ready = &barrier;
                scope.spawn(move || {
                    drop(batch.split_off(1024));
                    ready.wait();
                    drop(batch);
                });
            }
            barrier.wait();
            rt.shutdown();
        });
        assert!(owner.is_closed());
        assert!(!owner.drain_returned(free_block));
    }
}
