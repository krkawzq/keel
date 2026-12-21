//! Structured parallelism: tasks that may borrow from the caller's stack.

use std::marker::PhantomData;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::Arc;
use std::task::Waker;
use std::time::Duration;

use parking_lot::{Condvar, Mutex};

use crate::pool::Group;
use crate::sched::Help;
use crate::task::{Action, JoinError, Outcome, catch_panic};
use crate::{Batch, Task};

/// A structured region whose tasks may borrow from the surrounding environment.
///
/// Tasks are submitted to the group and lane of the [`Group`] that opened the scope.
pub struct Scope<'scope, 'env: 'scope> {
    group: &'env Group,
    state: Arc<ScopeState>,
    // Invariance prevents a child from shortening the scope to submit shorter-lived borrows.
    scope: PhantomData<&'scope mut &'scope ()>,
    env: PhantomData<&'env mut &'env ()>,
}

impl Group {
    /// Runs `f` and waits for every task it spawned in the scope, even if `f` panics.
    ///
    /// On a worker of the pool the wait helps: it runs queued tasks of this group and lane
    /// instead of idling. A panic from a task without a handle is propagated after the scope
    /// drains. Tasks cancelled before they start (group cancellation, shutdown) are skipped
    /// silently; check [`Group::is_cancelled`] when partial results matter.
    #[track_caller]
    pub fn scope<'env, F, R>(&'env self, f: F) -> R
    where
        F: for<'scope> FnOnce(&'scope Scope<'scope, 'env>) -> R,
    {
        keel_runtime::assert_may_block();
        let scope = Scope {
            group: self,
            state: Arc::new(ScopeState::default()),
            scope: PhantomData,
            env: PhantomData,
        };
        let body = catch_unwind(AssertUnwindSafe(|| f(&scope)));
        let shared = self.shared();
        let panic = match shared.worker_index() {
            Some(worker) => {
                let want = Help {
                    job: None,
                    group: self.id(),
                    lane: self.lane().index(),
                };
                // A custom scheduler may unwind while borrowed captures are still
                // running. Keep the scope alive until every action acknowledges it.
                match catch_unwind(AssertUnwindSafe(|| {
                    shared.help_until(worker, want, || scope.state.take_if_done())
                })) {
                    Ok(panic) => panic,
                    Err(payload) => {
                        scope.state.wait();
                        resume_unwind(payload)
                    }
                }
            }
            None => scope.state.wait(),
        };
        match (body, panic) {
            (Err(payload), _) => resume_unwind(payload),
            (Ok(_), Some(message)) => resume_unwind(Box::new(message)),
            (Ok(value), None) => value,
        }
    }
}

impl<'scope, 'env> Scope<'scope, 'env> {
    /// Queues a task whose completion the scope waits for.
    pub fn spawn<F>(&'scope self, f: F)
    where
        F: FnOnce() + Send + 'scope,
    {
        self.submit(self.group.key(), Box::new(ScopedAction(f)));
    }

    /// Queues a task and returns a handle for its result.
    pub fn spawn_task<F, R>(&'scope self, f: F) -> Task<R>
    where
        F: FnOnce() -> R + Send + 'scope,
        R: Send + 'scope,
    {
        let key = self.group.key();
        let (task, action) = Task::new(self.group.handle().clone(), key, f);
        self.submit(key, action);
        task
    }

    /// Queues one task per item as one submission, like [`Group::spawn_batch`], with tasks
    /// that may borrow from the environment. The scope also waits for them.
    pub fn spawn_batch<I, F, R>(&'scope self, items: I, f: F) -> Batch<R>
    where
        I: IntoIterator,
        I::Item: Send + 'scope,
        F: Fn(I::Item) -> R + Send + Sync + 'scope,
        R: Send + 'scope,
    {
        self.batch(items, None, f)
    }

    /// [`Group::spawn_batch_estimated`] with tasks that may borrow from the environment.
    pub fn spawn_batch_estimated<I, F, R>(&'scope self, items: I, work: Duration, f: F) -> Batch<R>
    where
        I: IntoIterator,
        I::Item: Send + 'scope,
        F: Fn(I::Item) -> R + Send + Sync + 'scope,
        R: Send + 'scope,
    {
        self.batch(items, Some(work), f)
    }

    fn batch<I, F, R>(&'scope self, items: I, work: Option<Duration>, f: F) -> Batch<R>
    where
        I: IntoIterator,
        I::Item: Send + 'scope,
        F: Fn(I::Item) -> R + Send + Sync + 'scope,
        R: Send + 'scope,
    {
        let (batch, actions) = Batch::new(self.group, items, f);
        self.state.add(actions.len());
        let actions = actions
            .into_iter()
            .map(|(key, action)| (key, extend(action)))
            .collect();
        self.group.submit_batch(actions, Some(&self.state), work);
        batch
    }

    fn submit(&self, key: crate::JobKey, action: Box<dyn Action + 'scope>) {
        self.state.add(1);
        self.group
            .submit(key, extend(action), Some(self.state.clone()));
    }
}

/// Erases the lifetime of a scoped action.
fn extend<'scope>(action: Box<dyn Action + 'scope>) -> Box<dyn Action> {
    // SAFETY: every execution and cancellation path consumes the action and its captures
    // before acknowledging it to the scope. Group::scope waits for all acknowledgements,
    // including on unwind and when task or batch handles are detached or forgotten.
    unsafe { std::mem::transmute::<Box<dyn Action + 'scope>, Box<dyn Action + 'static>>(action) }
}

struct ScopedAction<F>(F);

impl<F: FnOnce() + Send> Action for ScopedAction<F> {
    fn run(self: Box<Self>) -> Outcome {
        Outcome {
            waker: None,
            panic: catch_panic(self.0).err(),
        }
    }

    fn cancel(&self, _: JoinError) -> Option<Waker> {
        None
    }
}

#[derive(Default)]
pub(crate) struct ScopeState {
    pending: Mutex<Pending>,
    ready: Condvar,
}

#[derive(Default)]
struct Pending {
    jobs: usize,
    panic: Option<String>,
}

impl ScopeState {
    fn add(&self, jobs: usize) {
        self.pending.lock().jobs += jobs;
    }

    pub(crate) fn finish(&self, panic: Option<String>) {
        let mut pending = self.pending.lock();
        if pending.panic.is_none() {
            pending.panic = panic;
        }
        pending.jobs -= 1;
        if pending.jobs == 0 {
            self.ready.notify_one();
        }
    }

    fn take_if_done(&self) -> Option<Option<String>> {
        let mut pending = self.pending.lock();
        (pending.jobs == 0).then(|| pending.panic.take())
    }

    fn wait(&self) -> Option<String> {
        let mut pending = self.pending.lock();
        while pending.jobs != 0 {
            self.ready.wait(&mut pending);
        }
        pending.panic.take()
    }
}
