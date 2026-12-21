//! Tickets, completions, and the eventfd-backed completion queue.
use std::sync::atomic::Ordering;

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::sync::{Arc, Weak};
use std::task::{Context, Poll, Waker};
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};

use crate::exec::Ctl;
use crate::{Error, Result};

/// Overall outcome of a batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Status {
    Ok,
    /// Some transfers failed, others succeeded.
    Partial,
    /// Every transfer failed.
    Failed,
    /// Cancelled before every part ran.
    Cancelled,
    /// The deadline passed before every part ran.
    TimedOut,
}

impl Status {
    pub fn as_str(&self) -> &'static str {
        match self {
            Status::Ok => "ok",
            Status::Partial => "partial",
            Status::Failed => "failed",
            Status::Cancelled => "cancelled",
            Status::TimedOut => "timed_out",
        }
    }
}

/// One failed part of a batch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Failure {
    /// Operation index.
    pub op: u32,
    /// Transfer index within the operation (0 for a `Notify`, and for an
    /// operation without transfers that failed or was skipped).
    pub transfer: u32,
    /// `Some(i)`: only destination `i` of the transfer failed. `None`: the
    /// whole transfer failed (source side, validation, skipped).
    pub dst: Option<u32>,
    pub error: Error,
}

/// Result of a batch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Completion {
    /// Id of the ticket, unique within the process.
    pub id: u64,
    pub tag: u64,
    pub status: Status,
    /// Sorted by `(op, transfer, dst)`; empty when `status` is `Ok`.
    pub failed: Vec<Failure>,
}

impl Completion {
    pub fn is_ok(&self) -> bool {
        self.status == Status::Ok
    }
}

/// How far a batch's GPU work has come, for a caller stream that needs its
/// results (see [`Ticket::gpu_state`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GpuState {
    /// Some GPU work is not yet enqueued.
    Pending,
    /// Every GPU step is enqueued on the transport's streams.
    Enqueued,
    /// The batch has completed.
    Done,
}

/// Handle of a submitted batch.
#[derive(Clone)]
pub struct Ticket {
    pub(crate) shared: Arc<TicketShared>,
}

impl std::fmt::Debug for Ticket {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Ticket({}, tag {})", self.shared.id, self.shared.tag)
    }
}

type OnDone = Box<dyn FnOnce(&Completion) + Send>;

#[derive(Default)]
struct Waiters {
    callbacks: Vec<OnDone>,
    next: u64,
    tasks: Vec<(u64, Waker)>,
}

pub(crate) struct TicketShared {
    pub id: u64,
    pub tag: u64,
    /// Id of the fabric that ran the batch.
    pub fabric: u64,
    pub ctl: Arc<Ctl>,
    result: Mutex<Option<Completion>>,
    /// Per operation, once it has finished: whether it succeeded.
    ops: Mutex<Vec<Option<bool>>>,
    /// Run once with the completion (batches that depend on this one).
    waiters: Mutex<Waiters>,
    cv: Condvar,
    queue: Option<Weak<CompletionQueue>>,
}

impl TicketShared {
    pub fn new(
        id: u64,
        tag: u64,
        fabric: u64,
        ops: usize,
        ctl: Arc<Ctl>,
        queue: Option<Weak<CompletionQueue>>,
    ) -> TicketShared {
        TicketShared {
            id,
            tag,
            fabric,
            ctl,
            result: Mutex::new(None),
            ops: Mutex::new(vec![None; ops]),
            waiters: Mutex::default(),
            cv: Condvar::new(),
            queue,
        }
    }

    pub fn op_finished(&self, op: usize, ok: bool) {
        if let Some(s) = self.ops.lock().get_mut(op) {
            *s = Some(ok);
        }
    }

    pub fn set(&self, c: Completion, notify: Option<Notifier>, published: impl FnOnce()) {
        self.ctl.gpu.complete();
        let waiters = {
            let mut r = self.result.lock();
            *r = Some(c.clone());
            std::mem::take(&mut *self.waiters.lock())
        };
        self.cv.notify_all();
        if let Some(notify) = notify {
            notify.0.signal();
        }
        // A waker can own the final Fabric handle. Its destructor drains
        // admission, so it must observe this result as fully published.
        published();
        if !waiters.callbacks.is_empty() {
            deliver_waiters(c, waiters.callbacks);
        }
        // An executor can re-enter the fabric or panic while waking. Publish
        // the result and release the locks before calling out to user code.
        for (_, waker) in waiters.tasks {
            if let Err(payload) =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| waker.wake()))
            {
                // A panic payload may itself panic on drop.
                if let Err(secondary) =
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(payload)))
                {
                    std::mem::forget(secondary);
                }
            }
        }
    }

    /// Runs `f` with the completion, now if the batch already completed.
    pub fn on_done(&self, f: OnDone) {
        let r = self.result.lock();
        match &*r {
            Some(c) => {
                let c = c.clone();
                drop(r);
                f(&c)
            }
            None => self.waiters.lock().callbacks.push(f),
        }
    }
}

struct Ready<'a> {
    ticket: &'a Ticket,
    registration: Option<u64>,
}

impl Future for Ready<'_> {
    type Output = ();

    fn poll(mut self: std::pin::Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        // Cloning and dropping arbitrary RawWakers may call back into the ticket.
        let waker = cx.waker().clone();
        let shared = &self.ticket.shared;
        let result = shared.result.lock();
        if result.is_some() {
            self.registration = None;
            return Poll::Ready(());
        }
        // Lock order matches set(): the completion cannot slip between
        // observing the empty result and publishing the waiter.
        let mut waiters = shared.waiters.lock();
        let old = match self.registration {
            Some(id) => {
                let (_, slot) = waiters
                    .tasks
                    .iter_mut()
                    .find(|(key, _)| *key == id)
                    .unwrap();
                Some(std::mem::replace(slot, waker))
            }
            None => {
                let id = waiters.next;
                waiters.next = id.checked_add(1).expect("ticket waiter ID exhausted");
                waiters.tasks.push((id, waker));
                self.registration = Some(id);
                None
            }
        };
        drop(waiters);
        drop(result);
        drop(old);
        Poll::Pending
    }
}

impl Drop for Ready<'_> {
    fn drop(&mut self) {
        let Some(id) = self.registration else { return };
        let mut waiters = self.ticket.shared.waiters.lock();
        if let Some(index) = waiters.tasks.iter().position(|(key, _)| *key == id) {
            let removed = waiters.tasks.swap_remove(index);
            drop(waiters);
            drop(removed);
        }
    }
}

/// A failed dependency can synchronously complete a whole chain of
/// batches. Drain their callbacks iteratively on the completing thread.
fn deliver_waiters(c: Completion, waiters: Vec<OnDone>) {
    type Ready = VecDeque<(Completion, Vec<OnDone>)>;
    thread_local! {
        static READY: RefCell<Option<Ready>> = const { RefCell::new(None) };
    }
    READY.with(|ready| {
        {
            let mut state = ready.borrow_mut();
            if let Some(queue) = state.as_mut() {
                queue.push_back((c, waiters));
                return;
            }
            *state = Some(VecDeque::new());
        }
        let mut current = Some((c, waiters));
        while let Some((completion, callbacks)) = current {
            for w in callbacks {
                w(&completion);
            }
            current = ready.borrow_mut().as_mut().unwrap().pop_front();
        }
        ready.replace(None);
    });
}

impl Ticket {
    /// After completion, true means that releasing the associated lease is
    /// unsafe even if the operation timed out or the batch was cancelled.
    pub fn dma_unconfirmed(&self) -> bool {
        self.shared.ctl.dma_unconfirmed.load(Ordering::Acquire)
    }

    /// Wait for readiness without cloning the completion or removing it
    /// from the queue. Dropping the future unregisters this waiter only.
    pub fn ready(&self) -> impl Future<Output = ()> + Send + '_ {
        Ready {
            ticket: self,
            registration: None,
        }
    }

    /// Asynchronous equivalent of [`Ticket::wait`]. The result is shared
    /// across clones of a ticket. Dropping the future leaves the batch running.
    pub async fn wait_async(&self) -> Completion {
        self.ready().await;
        self.try_get()
            .expect("a published completion stays available")
    }

    /// Process-unique id, also carried by the [`Completion`].
    pub fn id(&self) -> u64 {
        self.shared.id
    }

    pub fn tag(&self) -> u64 {
        self.shared.tag
    }

    /// Blocks until the batch completes.
    pub fn wait(&self) -> Completion {
        let mut r = self.shared.result.lock();
        while r.is_none() {
            self.shared.cv.wait(&mut r);
        }
        let c = r.clone().unwrap();
        drop(r);
        self.taken();
        c
    }

    /// Blocks until the batch completes or `timeout` passes.
    pub fn wait_timeout(&self, timeout: Duration) -> Option<Completion> {
        let Some(until) = Instant::now().checked_add(timeout) else {
            return Some(self.wait());
        };
        let mut r = self.shared.result.lock();
        while r.is_none() {
            if self.shared.cv.wait_until(&mut r, until).timed_out() {
                break;
            }
        }
        let c = r.clone()?;
        drop(r);
        self.taken();
        Some(c)
    }

    pub fn try_get(&self) -> Option<Completion> {
        let c = self.shared.result.lock().clone()?;
        self.taken();
        Some(c)
    }

    /// Whether operation `op` has finished (`None` while it runs or waits),
    /// and if so whether it succeeded: `Some(true)` exactly when the final
    /// completion lists no failure of `op`.
    pub fn op_done(&self, op: u32) -> Option<bool> {
        self.shared.ops.lock().get(op as usize).copied().flatten()
    }

    /// Best effort: parts not started yet fail with [`Error::Cancelled`],
    /// and a peer running a `RemoteCopy` of the batch is told to stop.
    pub fn cancel(&self) {
        self.shared.ctl.cancel();
    }

    /// How far the GPU work of `scope` has come, without blocking. `scope`
    /// is `None` for the whole batch, or operation indices (indices beyond
    /// the batch are ignored). [`GpuState::Done`] once the batch has
    /// completed or every operation of the scope has finished.
    ///
    /// The work of an operation is enqueued once each of its GPU steps is on
    /// the transport's streams: a path through host staging counts once its
    /// GPU hop is enqueued, a GPUDirect network request (and a `RemoteCopy`
    /// touching this process's GPU memory) once it has finished.
    pub fn gpu_state(&self, scope: Option<&[u32]>) -> GpuState {
        self.shared.ctl.gpu.state(scope)
    }

    /// Makes CUDA stream `stream` wait for the GPU work of `scope` once it is
    /// enqueued: returns `true` after inserting the waits (or when the scope
    /// has finished, without inserting any), `false` while work is still to
    /// be enqueued. Never blocks. The stream waits on events of enqueued
    /// work only, never on the host. Indices beyond the batch are
    /// [`Error::Invalid`].
    pub fn try_enqueue_wait(&self, stream: u64, scope: Option<&[u32]>) -> Result<bool> {
        self.check_scope(scope)?;
        self.shared.ctl.gpu.try_enqueue_wait(stream, scope)
    }

    /// [`try_enqueue_wait`](Self::try_enqueue_wait), blocking until the work
    /// is enqueued.
    pub fn enqueue_wait(&self, stream: u64, scope: Option<&[u32]>) -> Result<()> {
        self.check_scope(scope)?;
        self.shared.ctl.gpu.enqueue_wait(stream, scope)
    }

    fn check_scope(&self, scope: Option<&[u32]>) -> Result<()> {
        let n = self.shared.ops.lock().len();
        match scope.and_then(|s| s.iter().find(|&&o| o as usize >= n)) {
            Some(o) => Err(Error::invalid(format!(
                "operation {o} is not in the batch ({n} operations)"
            ))),
            None => Ok(()),
        }
    }

    /// A completion observed through its ticket leaves the queue, so callers
    /// that only wait on tickets do not accumulate completions.
    fn taken(&self) {
        if let Some(q) = self.shared.queue.as_ref().and_then(Weak::upgrade) {
            q.remove(self.shared.id);
        }
    }
}

/// A level-triggered eventfd shared by one or more batch submissions.
///
/// Each batch that names this notifier signals it once after its result is
/// accessible from its ticket. To consume readiness, clear the descriptor
/// before checking outstanding tickets so concurrent completions can re-arm it.
#[derive(Clone, Debug)]
pub struct Notifier(Arc<EventFd>);

impl Notifier {
    /// Creates an initially unreadable, nonblocking descriptor.
    pub fn new() -> Result<Self> {
        Ok(Self(Arc::new(EventFd::new()?)))
    }

    /// The borrowed descriptor for polling. Keep a clone alive while using it.
    pub fn fd(&self) -> RawFd {
        self.0.raw()
    }

    /// Wake a poller after publishing a result from a custom transfer backend.
    pub fn signal(&self) {
        self.0.signal()
    }

    /// Clears pending signals and returns their coalesced count, or zero if clear.
    pub fn clear(&self) -> u64 {
        self.0.reset()
    }
}

/// Level-triggered wakeup descriptor.
#[derive(Debug)]
pub(crate) struct EventFd(OwnedFd);

impl EventFd {
    pub fn new() -> Result<EventFd> {
        // SAFETY: plain syscall; the descriptor is owned right away.
        let fd = unsafe { libc::eventfd(0, libc::EFD_CLOEXEC | libc::EFD_NONBLOCK) };
        if fd < 0 {
            return Err(Error::last_os("eventfd"));
        }
        Ok(EventFd(unsafe { OwnedFd::from_raw_fd(fd) }))
    }

    pub fn signal(&self) {
        let one: u64 = 1;
        loop {
            // SAFETY: writes 8 bytes from a live u64. EAGAIN means the fd is still readable.
            let n = unsafe { libc::write(self.raw(), (&one as *const u64).cast(), 8) };
            if n >= 0 || std::io::Error::last_os_error().raw_os_error() != Some(libc::EINTR) {
                return;
            }
        }
    }

    pub fn reset(&self) -> u64 {
        let mut v: u64 = 0;
        loop {
            // SAFETY: reads 8 bytes into a live u64. EAGAIN means the counter is already clear.
            let n = unsafe { libc::read(self.raw(), (&mut v as *mut u64).cast(), 8) };
            if n >= 0 || std::io::Error::last_os_error().raw_os_error() != Some(libc::EINTR) {
                return v;
            }
        }
    }

    pub fn raw(&self) -> RawFd {
        self.0.as_raw_fd()
    }
}

/// Completions of public batches, in completion order.
pub(crate) struct CompletionQueue {
    inner: Mutex<QueueInner>,
    fd: EventFd,
}

#[derive(Default)]
struct QueueInner {
    by_seq: BTreeMap<u64, Completion>,
    seq_of: HashMap<u64, u64>,
    next: u64,
}

impl CompletionQueue {
    pub fn new() -> Result<CompletionQueue> {
        Ok(CompletionQueue {
            inner: Mutex::new(QueueInner::default()),
            fd: EventFd::new()?,
        })
    }

    pub fn push(&self, c: Completion) {
        let mut q = self.inner.lock();
        let seq = q.next;
        q.next += 1;
        q.seq_of.insert(c.id, seq);
        q.by_seq.insert(seq, c);
        if q.by_seq.len() == 1 {
            self.fd.signal();
        }
    }

    fn remove(&self, id: u64) {
        let mut q = self.inner.lock();
        if let Some(seq) = q.seq_of.remove(&id) {
            q.by_seq.remove(&seq);
        }
    }

    pub fn drain(&self) -> Vec<Completion> {
        // Clear the wakeup first: a completion pushed after this re-arms it.
        self.fd.reset();
        let mut q = self.inner.lock();
        q.seq_of.clear();
        std::mem::take(&mut q.by_seq).into_values().collect()
    }

    pub fn fd(&self) -> RawFd {
        self.fd.raw()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Batch, Fabric, FabricConfig};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::task::Wake;

    #[derive(Default)]
    struct Count(AtomicUsize);

    impl Wake for Count {
        fn wake(self: Arc<Self>) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn ticket_waiters_replace_unregister_and_observe_one_completion() {
        let fabric = Fabric::new(FabricConfig::default()).unwrap();
        let completed = fabric.submit(Batch::default(), Default::default());
        let done = completed.wait();
        let queue = Arc::new(CompletionQueue::new().unwrap());
        // Reuse the idle control state so the producer can publish at a
        // deterministic point without timing a copy or touching a GPU.
        let ticket = Ticket {
            shared: Arc::new(TicketShared::new(
                done.id,
                done.tag,
                completed.shared.fabric,
                0,
                completed.shared.ctl.clone(),
                Some(Arc::downgrade(&queue)),
            )),
        };
        let removed = Arc::new(Count::default());
        let active = Arc::new(Count::default());
        let a = Waker::from(removed.clone());
        let b = Waker::from(active.clone());
        let mut first = Box::pin(ticket.wait_async());
        let mut second = Box::pin(ticket.ready());
        let mut dropped = Box::pin(ticket.ready());
        assert!(
            first
                .as_mut()
                .poll(&mut Context::from_waker(&a))
                .is_pending()
        );
        assert!(
            first
                .as_mut()
                .poll(&mut Context::from_waker(&b))
                .is_pending()
        );
        assert!(
            second
                .as_mut()
                .poll(&mut Context::from_waker(&b))
                .is_pending()
        );
        assert!(
            dropped
                .as_mut()
                .poll(&mut Context::from_waker(&a))
                .is_pending()
        );
        drop(dropped);
        assert_eq!(Arc::strong_count(&removed), 2);

        queue.push(done.clone());
        ticket.shared.set(done.clone(), None, || {});
        assert_eq!(active.0.load(Ordering::SeqCst), 2);
        assert_eq!(removed.0.load(Ordering::SeqCst), 0);
        let mut cx = Context::from_waker(&b);
        assert!(second.as_mut().poll(&mut cx).is_ready());
        assert!(queue.inner.lock().seq_of.contains_key(&done.id));
        assert_eq!(first.as_mut().poll(&mut cx), Poll::Ready(done.clone()));
        assert!(queue.drain().is_empty());
        assert_eq!(
            Box::pin(ticket.wait_async()).as_mut().poll(&mut cx),
            Poll::Ready(done)
        );
    }
}
