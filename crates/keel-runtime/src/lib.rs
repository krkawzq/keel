//! Event loops that give threads passive driving: a loop sleeps in epoll
//! until an fd is ready, a timer expires or another thread wakes it, enters
//! the component that is due for a bounded slice of work, and goes back to
//! sleep.
//!
//! Components are either [`Source`]s (poll/fd style: `attach`, `drive`,
//! `detach`) or futures. Both live in the same per-loop task table and share
//! wakers, ready queues, statistics and panic isolation. Around the loops the
//! runtime offers timers, channels, an elastic group of blocking threads, CPU
//! planning, a blocking guard for loop threads and ordered service lifecycle.
//!
//! The design is described in `docs/components/runtime.md`.

pub mod affinity;
mod blocking;
mod clock;
pub mod cpu;
mod error;
mod event_loop;
#[cfg(test)]
mod fault;
mod guard;
mod io;
mod latency;
mod queue;
mod runtime;
mod service;
mod signal;
mod source;
pub mod spin;
mod stats;
pub mod sync;
mod sys;
mod task;
mod time;
mod wheel;

pub use blocking::{BlockingConfig, BlockingError, BlockingStats, BlockingTask};
pub use clock::{Clock, ManualClock};
pub use error::JoinError;
pub use guard::{assert_may_block, on_loop};
pub use io::{AsyncFd, ReadyGuard};
pub use latency::{LatencyHistogram, LoopLatency};
pub use runtime::{
    Budget, Builder, Local, LoopConfig, LoopHandle, LoopId, Runtime, loop_handle, now, spawn,
    spawn_blocking, spawn_local, yield_now,
};
pub use service::{
    BoxFuture, Outcome, Service, ServiceError, ServiceReport, Services, Shutdown, ShutdownHandle,
    Trigger,
};
pub use signal::{Signals, signals};
pub use source::{
    Cx, FdKey, FdSource, Flow, Interest, Ready, Registrar, Source, SourceError, SourceHandle, Step,
};
pub use stats::{LoopStats, PanicReport, RuntimeStats, TaskKind, TaskStats, Warning};
pub use sys::block_signals;
pub use task::{JoinHandle, Priority, TaskOpts};
pub use time::{
    Deadline, Elapsed, Interval, Sleep, Timeout, interval, interval_at, sleep, sleep_until,
    timeout, timeout_at,
};
