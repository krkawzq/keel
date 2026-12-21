use std::collections::{HashMap, HashSet};
use std::io;
use std::panic::Location;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::Duration;

use keel_observability as obs;
use parking_lot::Mutex;

use crate::latency::LatencyCounters;
use crate::{BlockingStats, LoopId, LoopLatency};

#[derive(Clone, Debug, Default)]
pub struct RuntimeStats {
    pub loops: Vec<LoopStats>,
    pub blocking: BlockingStats,
    pub blocking_on_loop: u64,
}

#[derive(Clone, Debug, Default)]
pub struct LoopStats {
    pub id: LoopId,
    pub name: String,
    /// Whether this dedicated loop exited with an I/O error.
    pub failed: bool,
    pub rounds: u64,
    pub latency: Option<LoopLatency>,
    /// Rounds with remote intake still pending in the current batch.
    pub remote_yields: u64,
    /// Rounds yielding ready tasks at the count or elapsed-time limit.
    pub task_yields: u64,
    pub time_yields: u64,
    pub busy: Duration,
    pub sleeping: Duration,
    pub wake_latency_count: u64,
    pub wake_latency_total: Duration,
    pub wake_latency_max: Duration,
    pub timers_expired: u64,
    pub entries: u64,
    pub eventfd_writes: u64,
    pub eventfd_suppressed: u64,
    pub spins: u64,
    pub spin_hits: u64,
    pub slow_callbacks: u64,
    pub blocking_on_loop: u64,
    pub task_count: usize,
    pub timer_count: usize,
    pub tasks: HashMap<String, TaskStats>,
}

#[derive(Clone, Debug, Default)]
pub struct TaskStats {
    pub entries: u64,
    pub elapsed_total: Duration,
    pub elapsed_max: Duration,
    pub slow_callbacks: u64,
    pub panics: u64,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum TaskKind {
    Future,
    Source,
}

#[derive(Clone, Copy, Debug)]
pub enum Warning<'a> {
    SlowCallback {
        loop_name: &'a str,
        task: &'a str,
        elapsed: Duration,
    },
    BlockingOnLoop {
        loop_name: &'a str,
        location: &'static Location<'static>,
    },
    AttachFailed {
        loop_name: &'a str,
        task: &'a str,
        error: &'a io::Error,
    },
    LoopFailed {
        loop_name: &'a str,
        error: &'a io::Error,
    },
}

#[derive(Clone, Copy, Debug)]
pub struct PanicReport<'a> {
    pub loop_id: LoopId,
    pub loop_name: &'a str,
    pub task: &'a str,
    pub kind: TaskKind,
    pub message: &'a str,
}

pub(crate) type WarningHook = Arc<dyn Fn(&Warning<'_>) + Send + Sync>;
pub(crate) type PanicHook = Arc<dyn Fn(&PanicReport<'_>) + Send + Sync>;

pub(crate) fn warning_hook() -> WarningHook {
    let seen = Mutex::new(HashSet::new());
    Arc::new(move |warning| match warning {
        Warning::SlowCallback {
            loop_name,
            task,
            elapsed,
        } => {
            let first = {
                let mut seen = seen.lock();
                seen.len() < 256 && !seen.contains(*task) && seen.insert((*task).to_owned())
            };
            if first && obs::enabled() {
                obs::Event::new("runtime", "runtime.slow_callback")
                    .text("loop", loop_name)
                    .text("task", task)
                    .duration("duration_us", *elapsed)
                    .warn()
                    .emit();
            } else if first {
                eprintln!("keel-runtime: slow callback {task} on {loop_name} ({elapsed:?})");
            }
        }
        Warning::BlockingOnLoop {
            loop_name,
            location,
        } => {
            if obs::enabled() {
                obs::Event::new("runtime", "runtime.blocking_call")
                    .text("loop", loop_name)
                    .text("file", location.file())
                    .num("line", location.line() as u64)
                    .warn()
                    .emit();
            } else {
                eprintln!("keel-runtime: blocking call on {loop_name} at {location}");
            }
        }
        Warning::AttachFailed {
            loop_name,
            task,
            error,
        } => {
            if obs::enabled() {
                obs::Event::new("runtime", "runtime.attach_failed")
                    .text("loop", loop_name)
                    .text("task", task)
                    .num(
                        "errno",
                        error.raw_os_error().unwrap_or_default().unsigned_abs() as u64,
                    )
                    .error()
                    .emit();
            } else {
                eprintln!("keel-runtime: failed to attach {task} on {loop_name}: {error}");
            }
        }
        Warning::LoopFailed { loop_name, error } => {
            if obs::enabled() {
                obs::Event::new("runtime", "runtime.loop_failed")
                    .text("loop", loop_name)
                    .num(
                        "errno",
                        error.raw_os_error().unwrap_or_default().unsigned_abs() as u64,
                    )
                    .error()
                    .emit();
            } else {
                eprintln!("keel-runtime: loop {loop_name} failed: {error}");
            }
        }
    })
}

pub(crate) fn panic_hook() -> PanicHook {
    let seen = Mutex::new(HashMap::<TaskKind, HashSet<String>>::new());
    Arc::new(move |report| {
        if obs::enabled() {
            obs::Event::new("runtime", "runtime.task_panicked")
                .text("loop", report.loop_name)
                .text("task", report.task)
                .label(
                    "kind",
                    match report.kind {
                        TaskKind::Future => "future",
                        TaskKind::Source => "source",
                    },
                )
                .error()
                .emit();
            return;
        }
        let first = {
            let mut seen = seen.lock();
            let kind = seen.entry(report.kind).or_default();
            kind.len() < 256 && !kind.contains(report.task) && kind.insert(report.task.to_string())
        };
        if first {
            eprintln!(
                "keel-runtime: {:?} {} panicked on {}: {}",
                report.kind, report.task, report.loop_name, report.message
            );
        }
    })
}

#[derive(Default)]
pub(crate) struct Counters {
    pub(crate) failed: AtomicBool,
    pub(crate) rounds: AtomicU64,
    pub(crate) remote_yields: AtomicU64,
    pub(crate) task_yields: AtomicU64,
    pub(crate) time_yields: AtomicU64,
    pub(crate) busy: AtomicU64,
    pub(crate) sleeping: AtomicU64,
    pub(crate) wake_latency_count: AtomicU64,
    pub(crate) wake_latency_total: AtomicU64,
    pub(crate) wake_latency_max: AtomicU64,
    pub(crate) timers_expired: AtomicU64,
    pub(crate) entries: AtomicU64,
    pub(crate) eventfd_writes: AtomicU64,
    pub(crate) eventfd_suppressed: AtomicU64,
    pub(crate) spins: AtomicU64,
    pub(crate) spin_hits: AtomicU64,
    pub(crate) slow_callbacks: AtomicU64,
    pub(crate) blocking_on_loop: AtomicU64,
    pub(crate) task_count: AtomicU64,
    pub(crate) timer_count: AtomicU64,
    pub(crate) tasks: Mutex<Arc<TaskSnapshot>>,
}

#[derive(Clone, Default)]
pub(crate) struct TaskNanos {
    pub(crate) entries: u64,
    pub(crate) elapsed_total: u64,
    pub(crate) elapsed_max: u64,
    pub(crate) slow_callbacks: u64,
    pub(crate) panics: u64,
}

pub(crate) type TaskSnapshot = Vec<(Arc<str>, TaskNanos)>;

pub(crate) fn add(counter: &AtomicU64, amount: u64) {
    counter.store(counter.load(Relaxed).saturating_add(amount), Relaxed);
}

pub(crate) fn nanos(duration: Duration) -> u64 {
    duration.as_nanos().min(u64::MAX as u128) as u64
}

impl Counters {
    pub(crate) fn snapshot(
        &self,
        id: LoopId,
        name: &str,
        latency: Option<&LatencyCounters>,
    ) -> LoopStats {
        let duration = |field: &AtomicU64| Duration::from_nanos(field.load(Relaxed));
        let tasks = Arc::clone(&self.tasks.lock());
        LoopStats {
            id,
            name: name.to_string(),
            failed: self.failed.load(Relaxed),
            rounds: self.rounds.load(Relaxed),
            latency: latency.map(LatencyCounters::snapshot),
            remote_yields: self.remote_yields.load(Relaxed),
            task_yields: self.task_yields.load(Relaxed),
            time_yields: self.time_yields.load(Relaxed),
            busy: duration(&self.busy),
            sleeping: duration(&self.sleeping),
            wake_latency_count: self.wake_latency_count.load(Relaxed),
            wake_latency_total: duration(&self.wake_latency_total),
            wake_latency_max: duration(&self.wake_latency_max),
            timers_expired: self.timers_expired.load(Relaxed),
            entries: self.entries.load(Relaxed),
            eventfd_writes: self.eventfd_writes.load(Relaxed),
            eventfd_suppressed: self.eventfd_suppressed.load(Relaxed),
            spins: self.spins.load(Relaxed),
            spin_hits: self.spin_hits.load(Relaxed),
            slow_callbacks: self.slow_callbacks.load(Relaxed),
            blocking_on_loop: self.blocking_on_loop.load(Relaxed),
            task_count: self.task_count.load(Relaxed) as usize,
            timer_count: self.timer_count.load(Relaxed) as usize,
            tasks: tasks
                .iter()
                .filter(|(_, value)| value.entries != 0 || value.panics != 0)
                .map(|(name, value)| {
                    (
                        name.to_string(),
                        TaskStats {
                            entries: value.entries,
                            elapsed_total: Duration::from_nanos(value.elapsed_total),
                            elapsed_max: Duration::from_nanos(value.elapsed_max),
                            slow_callbacks: value.slow_callbacks,
                            panics: value.panics,
                        },
                    )
                })
                .collect(),
        }
    }
}
