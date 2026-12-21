//! Cluster subscriptions and local lifecycle handlers share the same bounded attempt executor.
mod exec;
#[cfg(test)]
mod tests;

pub use keel_router::{ClusterEvent, ClusterEventKind, EventNode, EventNotification, EventReplica};
use keel_router::{Router, RouterPolicy};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, VecDeque};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
    mpsc,
};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

mod agent;
mod config;
mod event;
mod executor;
mod local;
pub(crate) use config::validate_role;
pub use config::{HookConfig, HookType, validate};
pub use event::*;
use executor::deliver;
pub(crate) use local::LocalHooks;

/// The delivery ID stays constant across attempts. Use it to deduplicate effects.
#[derive(Debug, Serialize)]
pub struct HookRequest<'a> {
    pub hook: &'a str,
    pub event: &'a str,
    pub delivery_id: &'a str,
    pub attempt: u32,
    pub timeout_secs: u64,
    pub record: &'a ClusterEvent,
    pub node: Option<&'a EventNode>,
}

/// Embedded handlers cooperate with shutdown and deadlines. Use exec for
/// handlers which require a hard execution limit.
pub struct HookContext<'a> {
    pub deadline: Instant,
    stop: &'a AtomicBool,
}
impl HookContext<'_> {
    pub fn cancelled(&self) -> bool {
        self.stop.load(Ordering::Acquire) || Instant::now() >= self.deadline
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum HookOutcome {
    Success,
    Retry,
    Reject,
}

pub trait Hook: Send + 'static {
    fn handle(&mut self, request: &HookRequest<'_>, context: &HookContext<'_>) -> HookOutcome;
}

impl<F> Hook for F
where
    F: FnMut(&HookRequest<'_>, &HookContext<'_>) -> HookOutcome + Send + 'static,
{
    fn handle(&mut self, r: &HookRequest<'_>, c: &HookContext<'_>) -> HookOutcome {
        self(r, c)
    }
}

enum Handler {
    Exec,
    Embedded(Box<dyn Hook>),
}

#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum ResultCode {
    Success,
    Retry,
    Reject,
    Timeout,
    SpawnError,
    IoError,
    ExitFailure,
    InvalidResponse,
    OutputLimit,
    Panic,
    Cancelled,
}
impl From<HookOutcome> for ResultCode {
    fn from(outcome: HookOutcome) -> Self {
        match outcome {
            HookOutcome::Success => Self::Success,
            HookOutcome::Retry => Self::Retry,
            HookOutcome::Reject => Self::Reject,
        }
    }
}
impl ResultCode {
    fn retryable(self) -> bool {
        matches!(
            self,
            Self::Retry | Self::Timeout | Self::SpawnError | Self::IoError | Self::ExitFailure
        )
    }
}

#[derive(Debug, Clone, Serialize)]
struct Attempt {
    pub delivery_id: String,
    pub node_id: Option<keel_router::NodeId>,
    pub attempt: u32,
    pub started_ms: u64,
    pub elapsed_ms: u64,
    pub result: Option<ResultCode>,
}

#[derive(Default, Clone, Serialize)]
struct State {
    active: Option<Attempt>,
    succeeded: u64,
    failed: u64,
    retries: u64,
    skipped: u64,
    timeouts: u64,
    recent: VecDeque<Attempt>,
}

struct Worker {
    config: Arc<HookConfig>,
    counts: Arc<keel_router::EventCounters>,
    state: Arc<Mutex<State>>,
    thread: thread::JoinHandle<()>,
}

#[derive(Default)]
pub struct HookManager {
    stop: Arc<AtomicBool>,
    workers: Vec<Worker>,
}

impl HookManager {
    pub fn attach<P: RouterPolicy>(
        router: &mut Router<P>,
        configs: &[HookConfig],
        mut embedded: impl FnMut(&str) -> Result<Box<dyn Hook>, String>,
    ) -> Result<Self, String> {
        validate(configs)?;
        let mut manager = Self::default();
        for cfg in configs.iter().filter(|c| c.event.starts_with("cluster.")) {
            let handler = match cfg.kind {
                HookType::Exec => Handler::Exec,
                HookType::Embedded => Handler::Embedded(embedded(&cfg.name)?),
            };
            let (sender, rx) = mpsc::sync_channel(cfg.queue_capacity);
            let config = Arc::new(cfg.clone());
            let state = Arc::new(Mutex::new(State::default()));
            let thread = {
                let (config, state, stop) = (config.clone(), state.clone(), manager.stop.clone());
                thread::Builder::new()
                    .name(format!("hook-{}", cfg.name))
                    .spawn(move || run(&config, handler, rx, &stop, &state))
                    .map_err(|e| format!("start hook {}: {e}", cfg.name))?
            };
            let counts = router.subscribe_events(
                ClusterEventKind::from_event_name(&cfg.event).unwrap(),
                cfg.labels.clone(),
                sender,
            );
            manager.workers.push(Worker {
                config,
                counts,
                state,
                thread,
            });
        }
        Ok(manager)
    }

    /// Admin output deliberately excludes argv, environment, node metadata and process output.
    pub fn status(&self) -> serde_json::Value {
        let hooks: Vec<_> = self
            .workers
            .iter()
            .map(|w| {
                let state = w.state.lock().clone();
                let accepted = w.counts.accepted();
                let pending = accepted.saturating_sub(state.succeeded + state.failed + state.skipped);
                serde_json::json!({
                    "role":"master","mode":"async","name": w.config.name, "event": w.config.event, "type": w.config.kind,
                    "running": !w.thread.is_finished(), "dropped": w.counts.dropped(),
                    "accepted": accepted, "pending": pending,
                    "queue_capacity": w.config.queue_capacity, "state": state,
                })
            })
            .collect();
        serde_json::json!({"ok": true, "hooks": hooks})
    }

    pub fn cancel(&self) {
        self.stop.store(true, Ordering::Release);
        for worker in &self.workers {
            worker.thread.thread().unpark();
        }
    }
}

impl Drop for HookManager {
    fn drop(&mut self) {
        self.cancel();
        let deadline = Instant::now() + Duration::from_secs(2);
        while self.workers.iter().any(|w| !w.thread.is_finished()) && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(5));
        }
        for worker in self.workers.drain(..) {
            if worker.thread.is_finished() {
                let _ = worker.thread.join();
            }
        }
    }
}

fn pause(stop: &AtomicBool, secs: u64) {
    let until = Instant::now() + Duration::from_secs(secs);
    while !stop.load(Ordering::Acquire) && Instant::now() < until {
        thread::park_timeout(
            until
                .saturating_duration_since(Instant::now())
                .min(Duration::from_millis(50)),
        );
    }
}

fn run(
    cfg: &HookConfig,
    mut handler: Handler,
    rx: mpsc::Receiver<EventNotification>,
    stop: &AtomicBool,
    state: &Mutex<State>,
) {
    while !stop.load(Ordering::Acquire) {
        let item = match rx.recv_timeout(Duration::from_millis(50)) {
            Ok(item) => item,
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        };
        let record = &item.event;
        let id = format!("{}:{}:{}", cfg.name, record.epoch, record.sequence);
        deliver(
            cfg,
            &id,
            Some(record.node_id),
            stop,
            None,
            state,
            |attempt, context| {
                let request = HookRequest {
                    hook: &cfg.name,
                    event: &cfg.event,
                    delivery_id: &id,
                    attempt,
                    timeout_secs: cfg.timeout_secs,
                    record,
                    node: item.node.as_ref(),
                };
                match &mut handler {
                    Handler::Exec => exec::invoke(cfg, &request, context),
                    Handler::Embedded(h) => h.handle(&request, context).into(),
                }
            },
        );
        pause(stop, cfg.cooldown_secs);
    }
}
