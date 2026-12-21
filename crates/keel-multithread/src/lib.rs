//! A general CPU thread pool in two layers.
//!
//! **Execution** ([`Pool`]): a fixed set of worker threads that run arbitrary closures. Idle
//! workers ask the schedule for the next task and park when there is none. Panics are caught
//! and returned as [`JoinError::Panicked`].
//!
//! **Scheduling** ([`Schedule`], built-in [`LaneScheduler`]): tasks are submitted through a
//! [`Group`] (one per request, typically) into a [`Lane`] (a class of work). An idle worker
//! picks, under one lock:
//! 1. among lanes with queued work that are below `max_threads` and whose start keeps every
//!    other lane's reservation satisfiable, the highest tier;
//! 2. within that tier, the lane with the least virtual time (worker time divided by weight,
//!    counting the elapsed part of running tasks);
//! 3. within the lane, a group below `group_parallel`: the oldest-created
//!    ([`GroupOrder::Fifo`]) or the one whose oldest task has the least service-order key
//!    ([`GroupOrder::Service`]: creation time plus a delay proportional to the worker time the
//!    group has used), except that groups whose oldest task waited longer than `aging` go first;
//! 4. within the group, the oldest task.
//!
//! [`Group::spawn_batch`] submits many tasks at once without blocking and returns a [`Batch`]
//! that can be awaited or joined; a multi-stage request submits each stage as tasks and
//! holds no worker in between.
//!
//! **Waiting helps.** [`Task::join`], [`Batch::join`] and [`Group::scope`] on a worker run the awaited task if it
//! has not started, otherwise queued tasks of the same group and lane, and only then block.
//! Helped tasks ignore `max_threads`, `group_parallel` and reservations; this is what keeps
//! nested joins and scopes deadlock-free even on one worker. Optionally
//! ([`LaneScheduler::lend_waiting_workers`]) a waiting worker with nothing to help runs other
//! groups' tasks of the same lane instead of blocking.
//!
//! Async code awaits a [`Task`] (it is a `Future`) instead of calling `join`. For unavoidable
//! external waits on a worker, [`blocking`] yields a compute permit. [`Pool::with_parallelism`]
//! lets the pool keep spare OS threads without increasing the number of simultaneous computations.

mod affinity;
mod batch;
mod budget;
mod indexed;
pub use indexed::IndexedPool;
mod pool;
mod sched;
mod scope;
mod stats;
mod task;

pub use batch::Batch;
pub use budget::{Budget, BudgetError, BudgetPermit};
pub use pool::{ExternalPermit, Group, Lane, Pool, PoolConfig, PoolError, Shutdown, blocking};
pub use sched::{Estimate, GroupOrder, Help, Job, JobKey, LaneConfig, LaneScheduler, Schedule};
pub use scope::Scope;
pub use stats::{LaneStats, PoolPressure, PoolStats};
pub use task::{JoinError, Task};
