//! Task handles and the type-erased work they wrap.

use std::fmt;
use std::future::Future;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::task::{Context, Poll, Waker};

use parking_lot::{Condvar, Mutex};

use crate::pool::GroupHandle;
use crate::sched::{Help, JobKey};

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum JoinError {
    /// The task's group was cancelled, or its handle was dropped, before the task started.
    Cancelled,
    Panicked(String),
    /// The pool was shut down before the task started.
    Shutdown,
}

impl fmt::Display for JoinError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cancelled => f.write_str("task was cancelled"),
            Self::Panicked(message) => write!(f, "task panicked: {message}"),
            Self::Shutdown => f.write_str("the pool was shut down"),
        }
    }
}

impl std::error::Error for JoinError {}

/// The result of a spawned task. Await it from async code; `join` it from blocking code.
///
/// Dropping the handle cancels the task if it has not started; a started task runs to
/// completion and its result is discarded.
#[must_use = "dropping a task cancels it if queued; use detach to leave it running"]
pub struct Task<R> {
    handle: GroupHandle,
    key: Option<JobKey>,
    result: Arc<ResultCell<R>>,
}

impl<R> Task<R> {
    pub(crate) fn new<'a, F>(handle: GroupHandle, key: JobKey, f: F) -> (Self, Box<dyn Action + 'a>)
    where
        F: FnOnce() -> R + Send + 'a,
        R: Send + 'a,
    {
        let result = Arc::new(ResultCell {
            state: Mutex::new(ResultState {
                result: None,
                waker: None,
            }),
            ready: Condvar::new(),
            started: AtomicBool::new(false),
            done: AtomicBool::new(false),
        });
        let action = Box::new(TaskAction {
            f,
            result: result.clone(),
        });
        let task = Self {
            handle,
            key: Some(key),
            result,
        };
        (task, action)
    }

    /// Blocks until the result is available.
    ///
    /// On a worker of the same pool this does not idle: it runs the task itself if it has not
    /// started, otherwise other queued tasks of the same group and lane. Do not call it from
    /// async code; await the task instead.
    #[track_caller]
    pub fn join(mut self) -> Result<R, JoinError> {
        keel_runtime::assert_may_block();
        let key = self.key.take().expect("task result already consumed");
        if let Some(result) = self.result.take() {
            return result;
        }
        let shared = &self.handle.shared;
        match shared.worker_index() {
            Some(worker) => {
                let job = (!self.result.started.load(Ordering::Acquire)).then_some(key);
                let want = Help {
                    job,
                    group: key.group,
                    lane: key.lane,
                };
                shared.help_until(worker, want, || self.result.take())
            }
            None => self.result.wait(),
        }
    }

    /// Discards the handle and leaves the task queued.
    ///
    /// The task still belongs to its group: if every handle of the group is dropped before
    /// the task starts, it is cancelled with the rest of the group.
    pub fn detach(mut self) {
        self.key = None;
    }

    /// Whether the result (including a cancellation or panic) is available.
    pub fn is_finished(&self) -> bool {
        self.result.done.load(Ordering::Acquire)
    }
}

impl<R> Future for Task<R> {
    type Output = Result<R, JoinError>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let task = self.get_mut();
        assert!(task.key.is_some(), "task result already consumed");
        // RawWaker callbacks may re-enter the pool.
        let waker = cx.waker().clone();
        let mut state = task.result.state.lock();
        if let Some(result) = state.result.take() {
            task.key = None;
            Poll::Ready(result)
        } else {
            let old = state.waker.replace(waker);
            drop(state);
            drop(old);
            Poll::Pending
        }
    }
}

impl<R> Drop for Task<R> {
    fn drop(&mut self) {
        if let Some(key) = self.key.take()
            && !self.result.started.load(Ordering::Acquire)
        {
            self.handle.shared.cancel_task(key);
        }
    }
}

struct ResultCell<R> {
    state: Mutex<ResultState<R>>,
    ready: Condvar,
    started: AtomicBool,
    done: AtomicBool,
}

struct ResultState<R> {
    result: Option<Result<R, JoinError>>,
    waker: Option<Waker>,
}

impl<R> ResultCell<R> {
    fn complete(&self, result: Result<R, JoinError>) -> Option<Waker> {
        let mut state = self.state.lock();
        state.result = Some(result);
        self.done.store(true, Ordering::Release);
        let waker = state.waker.take();
        drop(state);
        self.ready.notify_one();
        waker
    }

    fn take(&self) -> Option<Result<R, JoinError>> {
        self.state.lock().result.take()
    }

    fn wait(&self) -> Result<R, JoinError> {
        let mut state = self.state.lock();
        loop {
            if let Some(result) = state.result.take() {
                return result;
            }
            self.ready.wait(&mut state);
        }
    }
}

#[derive(Default)]
pub(crate) struct Outcome {
    pub(crate) waker: Option<Waker>,
    pub(crate) panic: Option<String>,
}

/// Work queued in the pool. Running or dropping it consumes its captures.
pub(crate) trait Action: Send {
    fn run(self: Box<Self>) -> Outcome;
    /// Publishes a result for work that will never run; the captures are dropped separately.
    fn cancel(&self, error: JoinError) -> Option<Waker>;
}

struct TaskAction<F, R> {
    f: F,
    result: Arc<ResultCell<R>>,
}

impl<F, R> Action for TaskAction<F, R>
where
    F: FnOnce() -> R + Send,
    R: Send,
{
    fn run(self: Box<Self>) -> Outcome {
        let Self { f, result } = *self;
        result.started.store(true, Ordering::Release);
        let output = catch_panic(f).map_err(JoinError::Panicked);
        Outcome {
            waker: result.complete(output),
            panic: None,
        }
    }

    fn cancel(&self, error: JoinError) -> Option<Waker> {
        self.result.complete(Err(error))
    }
}

pub(crate) fn catch_panic<R>(f: impl FnOnce() -> R) -> Result<R, String> {
    catch_unwind(AssertUnwindSafe(f)).map_err(|payload| {
        if keel_observability::enabled() {
            keel_observability::count("pool_panics_total", 1);
            keel_observability::Event::new("pool", "pool.panic")
                .error()
                .emit();
        }
        let message = if let Some(message) = payload.downcast_ref::<String>() {
            message.clone()
        } else if let Some(message) = payload.downcast_ref::<&str>() {
            (*message).to_owned()
        } else {
            "non-string panic payload".to_owned()
        };
        // A user-defined panic payload can panic in its destructor too.
        if let Err(secondary) = catch_unwind(AssertUnwindSafe(|| drop(payload))) {
            std::mem::forget(secondary);
        }
        message
    })
}

pub(crate) fn wake(waker: Waker) {
    let _ = catch_panic(|| waker.wake());
}
