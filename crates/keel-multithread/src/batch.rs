//! Batches: many tasks of one group and lane, submitted together and awaited as one.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::task::{Context, Poll, Waker};
use std::time::Duration;

use parking_lot::{Condvar, Mutex};

use crate::pool::{Group, GroupHandle};
use crate::sched::{Help, JobKey};
use crate::task::{Action, JoinError, Outcome, catch_panic};

impl Group {
    /// Queues one task per item, all at once, and returns a handle to their results.
    ///
    /// The tasks are one submission: a lane ordered by service gives them one key, so they
    /// run back to back unless a group with a smaller key arrives. Submitting does not block.
    /// Results come in item order. If a task panics or is cancelled, the batch fails with the
    /// first such error and its tasks that have not started are skipped.
    pub fn spawn_batch<I, F, R>(&self, items: I, f: F) -> Batch<R>
    where
        I: IntoIterator,
        I::Item: Send + 'static,
        F: Fn(I::Item) -> R + Send + Sync + 'static,
        R: Send + 'static,
    {
        let (batch, actions) = Batch::new(self, items, f);
        self.submit_batch(actions, None, None);
        batch
    }

    /// [`spawn_batch`](Self::spawn_batch) with the expected worker time of all its tasks
    /// together.
    ///
    /// A lane ordered by service charges the estimate to the group when the batch is
    /// submitted, so the batch's key already counts the work it brings: groups that arrive
    /// while it waits, up to that key, go first. Its tasks still share one key. As they run,
    /// their measured time replaces the estimate; when the last one ends, whatever the
    /// measured time did not cover is dropped, so the group keeps only the time it used.
    pub fn spawn_batch_estimated<I, F, R>(&self, items: I, work: Duration, f: F) -> Batch<R>
    where
        I: IntoIterator,
        I::Item: Send + 'static,
        F: Fn(I::Item) -> R + Send + Sync + 'static,
        R: Send + 'static,
    {
        let (batch, actions) = Batch::new(self, items, f);
        self.submit_batch(actions, None, Some(work));
        batch
    }
}

/// The results of a [`Group::spawn_batch`]. Await it from async code; `join` it from blocking
/// code. Waiting holds no worker.
///
/// Dropping the handle before the batch completes skips its tasks that have not started.
#[must_use = "dropping a batch skips its tasks that have not started"]
pub struct Batch<R> {
    handle: GroupHandle,
    group: u64,
    lane: usize,
    state: Option<Arc<BatchState<R>>>,
}

/// A queued action and its job key.
pub(crate) type Keyed<'a> = (JobKey, Box<dyn Action + 'a>);

impl<R> Batch<R> {
    pub(crate) fn new<'a, I, F>(group: &Group, items: I, f: F) -> (Self, Vec<Keyed<'a>>)
    where
        I: IntoIterator,
        I::Item: Send + 'a,
        F: Fn(I::Item) -> R + Send + Sync + 'a,
        R: Send + 'a,
    {
        let items: Vec<_> = items.into_iter().collect();
        let state = Arc::new(BatchState::new(items.len()));
        let f = Arc::new(f);
        let actions = group
            .keys(items.len())
            .zip(items)
            .enumerate()
            .map(|(index, (key, item))| {
                let unit: Box<dyn Action + 'a> = Box::new(Unit {
                    index,
                    item,
                    f: f.clone(),
                    state: state.clone(),
                });
                (key, unit)
            })
            .collect();
        let batch = Self {
            handle: group.handle().clone(),
            group: group.id(),
            lane: group.lane().index(),
            state: Some(state),
        };
        (batch, actions)
    }

    /// Blocks until every task has finished.
    ///
    /// On a worker of the same pool this does not idle: it runs queued tasks of the same
    /// group and lane, the batch's own first. Do not call it from async code; await instead.
    #[track_caller]
    pub fn join(mut self) -> Result<Vec<R>, JoinError> {
        keel_runtime::assert_may_block();
        let state = self.state.take().expect("batch result already consumed");
        let shared = &self.handle.shared;
        match shared.worker_index() {
            Some(worker) => {
                let want = Help {
                    job: None,
                    group: self.group,
                    lane: self.lane,
                };
                shared.help_until(worker, want, || state.take())
            }
            None => state.wait(),
        }
    }

    /// Whether every task has finished, been skipped or been cancelled.
    pub fn is_finished(&self) -> bool {
        self.state
            .as_ref()
            .is_none_or(|state| state.done.load(Ordering::Acquire))
    }
}

impl<R> Future for Batch<R> {
    type Output = Result<Vec<R>, JoinError>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let batch = self.get_mut();
        let state = batch.state.as_ref().expect("batch result already consumed");
        // RawWaker callbacks may re-enter the pool.
        let waker = cx.waker().clone();
        let mut inner = state.inner.lock();
        if inner.remaining == 0 {
            let result = inner.result();
            drop(inner);
            batch.state = None;
            Poll::Ready(result)
        } else {
            let old = inner.waker.replace(waker);
            drop(inner);
            drop(old);
            Poll::Pending
        }
    }
}

impl<R> Drop for Batch<R> {
    fn drop(&mut self) {
        if let Some(state) = &self.state {
            state.abandoned.store(true, Ordering::Release);
        }
    }
}

struct BatchState<R> {
    inner: Mutex<Inner<R>>,
    ready: Condvar,
    /// Failed or dropped: tasks that start from now on skip their work.
    abandoned: AtomicBool,
    done: AtomicBool,
}

struct Inner<R> {
    results: Vec<Option<R>>,
    remaining: usize,
    error: Option<JoinError>,
    waker: Option<Waker>,
}

impl<R> Inner<R> {
    fn result(&mut self) -> Result<Vec<R>, JoinError> {
        if let Some(error) = self.error.take() {
            return Err(error);
        }
        Ok(self
            .results
            .drain(..)
            .map(|result| result.expect("a finished batch has every result"))
            .collect())
    }
}

impl<R> BatchState<R> {
    fn new(count: usize) -> Self {
        Self {
            inner: Mutex::new(Inner {
                results: (0..count).map(|_| None).collect(),
                remaining: count,
                error: None,
                waker: None,
            }),
            ready: Condvar::new(),
            abandoned: AtomicBool::new(false),
            done: AtomicBool::new(count == 0),
        }
    }

    /// Records one task's outcome; returns the waker to wake when it was the last.
    fn complete(&self, index: usize, output: Result<R, JoinError>) -> Option<Waker> {
        let mut inner = self.inner.lock();
        match output {
            Ok(value) => inner.results[index] = Some(value),
            Err(error) => {
                // The first failure is the cause; later ones are the skips it triggered.
                if inner.error.is_none() {
                    inner.error = Some(error);
                }
                self.abandoned.store(true, Ordering::Release);
            }
        }
        inner.remaining -= 1;
        if inner.remaining > 0 {
            return None;
        }
        self.done.store(true, Ordering::Release);
        let waker = inner.waker.take();
        drop(inner);
        self.ready.notify_one();
        waker
    }

    fn take(&self) -> Option<Result<Vec<R>, JoinError>> {
        let mut inner = self.inner.lock();
        (inner.remaining == 0).then(|| inner.result())
    }

    fn wait(&self) -> Result<Vec<R>, JoinError> {
        let mut inner = self.inner.lock();
        while inner.remaining != 0 {
            self.ready.wait(&mut inner);
        }
        inner.result()
    }
}

struct Unit<T, F, R> {
    index: usize,
    item: T,
    f: Arc<F>,
    state: Arc<BatchState<R>>,
}

impl<T, F, R> Action for Unit<T, F, R>
where
    T: Send,
    F: Fn(T) -> R + Send + Sync,
    R: Send,
{
    fn run(self: Box<Self>) -> Outcome {
        let Self {
            index,
            item,
            f,
            state,
        } = *self;
        let output = if state.abandoned.load(Ordering::Acquire) {
            let _ = catch_panic(|| drop(item));
            Err(JoinError::Cancelled)
        } else {
            catch_panic(|| (*f)(item)).map_err(JoinError::Panicked)
        };
        // Release the shared function before the batch can complete, so a caller that
        // shares state with it through an `Arc` holds the only reference afterwards.
        let _ = catch_panic(|| drop(f));
        Outcome {
            waker: state.complete(index, output),
            panic: None,
        }
    }

    fn cancel(&self, error: JoinError) -> Option<Waker> {
        self.state.complete(self.index, Err(error))
    }
}
