//! One registry per serving instance. Reactor notifications only use try_send.
//! Blocking callbacks run on lifecycle owners, outside the state locks.
use super::*;
use LifecycleEvent::*;
use std::sync::{OnceLock, atomic::AtomicU64};

struct Delivery {
    id: String,
    role: ServiceRole,
    service_id: Arc<str>,
    timestamp_ms: u64,
    payload: LifecycleData,
    deadline: Option<Instant>,
}

type Embedded = Option<Box<dyn LifecycleHook>>;

struct Subscription {
    event: LifecycleEvent,
    cfg: HookConfig,
    state: Mutex<State>,
    accepted: AtomicU64,
    dropped: AtomicU64,
}
impl Subscription {
    fn execute(&self, handler: &mut Embedded, d: Delivery, stop: &AtomicBool) -> bool {
        let cfg = &self.cfg;
        let ok = deliver(
            cfg,
            &d.id,
            d.payload.node_id,
            stop,
            d.deadline,
            &self.state,
            |attempt, context| {
                let request = LifecycleRequest {
                    hook: &cfg.name,
                    event: self.event,
                    delivery_id: &d.id,
                    attempt,
                    role: d.role,
                    service_id: &d.service_id,
                    timestamp_ms: d.timestamp_ms,
                    remaining_ms: context
                        .deadline
                        .saturating_duration_since(Instant::now())
                        .as_millis() as u64,
                    payload: &d.payload,
                };
                match handler {
                    Some(h) => h.handle(&request, context).into(),
                    None => exec::invoke(cfg, &request, context),
                }
            },
        );
        if !ok || d.deadline.is_some() {
            // The service recorder may already be detached during finalization.
            eprintln!(
                "{}",
                serde_json::json!({"event":"hook.delivery","hook":cfg.name,"trigger":self.event,
                "id":d.id,"success":ok,"role":d.role,"reason":d.payload.reason,"outcome":d.payload.outcome})
            );
        }
        ok
    }
}
enum Dispatch {
    Queue(mpsc::SyncSender<Delivery>, thread::JoinHandle<()>),
    Ordered(Mutex<Embedded>),
}

type FileProbe = Box<dyn Fn() -> bool + Send + Sync>;
pub(crate) struct LocalHooks {
    role: ServiceRole,
    id: Arc<str>,
    sequence: AtomicU64,
    subscriptions: Vec<(Arc<Subscription>, Dispatch)>,
    cancel: Arc<AtomicBool>,
    shutdown: Arc<AtomicBool>,
    stop_started: OnceLock<()>,
    timeout: Duration,
    reserve: Duration,
    deadline: OnceLock<Instant>,
    pub(crate) data: Mutex<LifecycleData>,
    probes: Mutex<Vec<FileProbe>>,
    pub(super) stopping: AtomicBool,
    pub(super) confirmed: AtomicBool,
    ready: AtomicBool,
    next_report: Mutex<Instant>,
    pub(crate) bound: AtomicBool,
}

impl LocalHooks {
    pub(crate) fn new(
        role: ServiceRole,
        cfgs: &[HookConfig],
        timeout: Duration,
        reserve: Duration,
        shutdown: Arc<AtomicBool>,
        mut factory: impl FnMut(&str) -> Result<Box<dyn LifecycleHook>, String>,
    ) -> Result<Self, String> {
        validate_role(cfgs, role)?;
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let mut hooks = Self {
            role,
            id: format!(
                "{}-{}-{}",
                std::process::id(),
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_nanos(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            )
            .into(),
            sequence: AtomicU64::new(0),
            subscriptions: Vec::new(),
            cancel: Arc::default(),
            shutdown,
            stop_started: OnceLock::new(),
            timeout,
            reserve,
            deadline: OnceLock::new(),
            data: Mutex::default(),
            probes: Mutex::default(),
            next_report: Mutex::new(Instant::now()),
            stopping: AtomicBool::new(false),
            confirmed: AtomicBool::new(false),
            ready: AtomicBool::new(false),
            bound: AtomicBool::new(false),
        };
        for cfg in cfgs {
            let Some(event) = LifecycleEvent::parse(&cfg.event) else {
                continue;
            };
            let mut handler = (cfg.kind == HookType::Embedded)
                .then(|| factory(&cfg.name))
                .transpose()?;
            let sub = Arc::new(Subscription {
                event,
                cfg: cfg.clone(),
                state: Mutex::default(),
                accepted: AtomicU64::new(0),
                dropped: AtomicU64::new(0),
            });
            let dispatch = if cfg.mode == HookMode::Async {
                let (sender, rx) = mpsc::sync_channel(cfg.queue_capacity);
                let worker = sub.clone();
                let stop = hooks.cancel.clone();
                let thread = thread::Builder::new()
                    .name(format!("hook-{}", cfg.name))
                    .spawn(move || {
                        while !stop.load(Ordering::Acquire) {
                            match rx.recv_timeout(Duration::from_millis(20)) {
                                Ok(d) => {
                                    worker.execute(&mut handler, d, &stop);
                                    pause(&stop, worker.cfg.cooldown_secs);
                                }
                                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                                Err(_) => break,
                            }
                        }
                    })
                    .map_err(|e| format!("start hook {}: {e}", cfg.name))?;
                Dispatch::Queue(sender, thread)
            } else {
                Dispatch::Ordered(Mutex::new(handler))
            };
            hooks.subscriptions.push((sub, dispatch));
        }
        Ok(hooks)
    }

    pub(crate) fn enabled(&self) -> bool {
        !self.subscriptions.is_empty()
    }
    pub(crate) fn summary(&self) -> Option<Vec<keel_router::wire::HookSummary>> {
        let mut next = self.next_report.try_lock()?;
        let now = Instant::now();
        if *next > now {
            return None;
        }
        *next = now + Duration::from_secs(1);
        self.subscriptions
            .iter()
            .map(|(s, _)| {
                let state = s.state.try_lock()?;
                let recent = state.recent.back();
                Some(keel_router::wire::HookSummary {
                    name: s.cfg.name.clone(),
                    event: s.cfg.event.clone(),
                    mode: format!("{:?}", s.cfg.mode).to_ascii_lowercase(),
                    accepted: s.accepted.load(Ordering::Relaxed),
                    dropped: s.dropped.load(Ordering::Relaxed),
                    succeeded: state.succeeded,
                    failed: state.failed,
                    retries: state.retries,
                    skipped: state.skipped,
                    timeouts: state.timeouts,
                    active: state.active.is_some(),
                    last_elapsed_ms: recent.map(|a| a.elapsed_ms),
                    last_result: recent.and_then(|a| a.result).map(|r| {
                        serde_json::to_value(r)
                            .unwrap()
                            .as_str()
                            .unwrap()
                            .to_owned()
                    }),
                })
            })
            .collect()
    }

    pub(crate) fn status(&self) -> Vec<serde_json::Value> {
        self.subscriptions.iter().map(|(s,d)|{
            let state = s.state.lock().clone();
            let accepted=s.accepted.load(Ordering::Relaxed);
            serde_json::json!({"name":s.cfg.name,"event":s.event,"type":s.cfg.kind,"mode":s.cfg.mode,
                "role":self.role,"service_id":self.id.as_ref(),"state":state,"accepted":accepted,
                "dropped":s.dropped.load(Ordering::Relaxed),
                "pending":accepted.saturating_sub(state.succeeded+state.failed+state.skipped),
                "running":match d {Dispatch::Queue(_,t)=>!t.is_finished(),_=>true},
                "queue_capacity":if s.cfg.mode==HookMode::Async{s.cfg.queue_capacity}else{0}})
        }).collect()
    }

    pub(crate) fn emit(&self, event: LifecycleEvent) -> Result<(), String> {
        self.emit_with_cancel(event, &self.shutdown)
    }
    pub(super) fn emit_with_cancel(
        &self,
        event: LifecycleEvent,
        cancel: &AtomicBool,
    ) -> Result<(), String> {
        if self.subscriptions.iter().all(|(s, _)| s.event != event) {
            return Ok(());
        }
        let data = self.data.lock().clone();
        self.dispatch(event, &data, cancel)
    }
    pub(crate) fn notify(&self, event: LifecycleEvent) {
        let _ = self.emit(event);
    }

    fn dispatch(
        &self,
        event: LifecycleEvent,
        data: &LifecycleData,
        cancel: &AtomicBool,
    ) -> Result<(), String> {
        for (sub, dispatch) in &self.subscriptions {
            let cfg = &sub.cfg;
            if event != sub.event || !cfg.filter.matches(self.role, data) {
                continue;
            }
            let deadline = self.deadline.get().copied().map(|end| {
                if event == ServiceStopping {
                    end.checked_sub(self.reserve).unwrap_or(end)
                } else {
                    end
                }
            });
            let d = Delivery {
                id: format!(
                    "{}:{}:{}",
                    cfg.name,
                    self.id,
                    self.sequence.fetch_add(1, Ordering::Relaxed)
                ),
                role: self.role,
                service_id: self.id.clone(),
                timestamp_ms: SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_millis() as u64,
                payload: data.clone(),
                deadline,
            };
            match dispatch {
                Dispatch::Queue(tx, _) => {
                    if tx.try_send(d).is_err() {
                        sub.dropped.fetch_add(1, Ordering::Relaxed);
                    } else {
                        sub.accepted.fetch_add(1, Ordering::Relaxed);
                    }
                }
                Dispatch::Ordered(handler) => {
                    sub.accepted.fetch_add(1, Ordering::Relaxed);
                    let cancel = if d.deadline.is_none() || event == WorkloadStarting {
                        cancel
                    } else {
                        &self.cancel
                    };
                    if !sub.execute(&mut handler.lock(), d, cancel) && cfg.mode == HookMode::Gate {
                        return Err(format!("startup rejected by hook {}", cfg.name));
                    }
                }
            }
        }
        Ok(())
    }

    pub(crate) fn ready(&self) {
        if !self.stopping.load(Ordering::Acquire) && !self.ready.swap(true, Ordering::AcqRel) {
            self.notify(ServiceReady);
        }
    }

    pub(crate) fn remaining(&self, configured: Duration) -> Duration {
        if !self.enabled() {
            return configured;
        }
        self.deadline.get().map_or(configured, |d| {
            configured.min(d.saturating_duration_since(Instant::now()))
        })
    }
    pub(crate) fn stop_deadline(&self) -> Instant {
        *self.deadline.get_or_init(|| {
            let now = Instant::now();
            now.checked_add(self.timeout).unwrap_or(now)
        })
    }

    pub(crate) fn begin_stop(&self, reason: Reason) {
        if !self.enabled() {
            return;
        }
        // An administrative stop can race a local signal. Both owners must
        // wait for the same ordered callbacks before starting teardown.
        self.stop_started.get_or_init(|| {
            self.stopping.store(true, Ordering::Release);
            self.stop_deadline();
            self.data.lock().reason = Some(reason);
            if self.role == ServiceRole::Node {
                self.notify(ShutdownRequested);
            }
            self.notify(ServiceStopping);
        });
    }

    pub(crate) fn track_storage(&self, info: StorageData, probe: Option<FileProbe>) {
        let mut data = self.data.lock().clone();
        data.storage = vec![info.clone()];
        if let Some(probe) = probe {
            self.probes.lock().push(probe);
            self.data.lock().storage.push(info);
            let _ = self.dispatch(StorageOpened, &data, &self.cancel);
        } else {
            data.outcome = Some(Outcome::Failed);
            let _ = self.dispatch(StorageFailed, &data, &self.cancel);
        }
    }
    pub(crate) fn release_storage(&self) {
        let probes = std::mem::take(&mut *self.probes.lock());
        if probes.is_empty() {
            return;
        }
        let mut data = self.data.lock().clone();
        let mut storage = std::mem::take(&mut data.storage);
        for (entry, probe) in storage.iter_mut().zip(probes) {
            entry.released = probe() && !data.quarantined;
            if !entry.released {
                data.quarantined = true;
            }
            data.storage = vec![entry.clone()];
            let _ = self.dispatch(
                if entry.released {
                    StorageReleased
                } else {
                    StorageFailed
                },
                &data,
                &self.shutdown,
            );
        }
        let mut current = self.data.lock();
        current.storage = storage;
        current.quarantined |= data.quarantined;
    }

    pub(crate) fn finish(&self, reason: Reason, failed: bool) {
        if !self.enabled() {
            return;
        }
        let reason = match self.data.lock().reason {
            Some(cause @ (Reason::Disconnect | Reason::Fenced)) if !failed => cause,
            _ => reason,
        };
        self.begin_stop(reason);
        self.release_storage();
        {
            let mut data = self.data.lock();
            if failed {
                data.outcome = Some(Outcome::Failed);
            } else if (data.quarantined
                || (self.role == ServiceRole::Node && !self.confirmed.load(Ordering::Acquire)))
                && data.outcome == Some(Outcome::Graceful)
            {
                data.outcome = Some(Outcome::Interrupted);
            } else if data.outcome.is_none() {
                data.outcome = Some(if data.quarantined || self.role == ServiceRole::Node {
                    Outcome::Interrupted
                } else if self.deadline.get().is_some_and(|d| Instant::now() >= *d) {
                    Outcome::Timeout
                } else {
                    Outcome::Graceful
                });
            }
        }
        if failed {
            self.notify(ServiceFailed);
        }
        self.notify(ServiceStopped);
        let until =
            (Instant::now() + Duration::from_millis(250)).min(*self.deadline.get().unwrap());
        while Instant::now() < until
            && self.subscriptions.iter().any(|(s, _)| {
                let state = s.state.lock();
                s.accepted.load(Ordering::Relaxed) > state.succeeded + state.failed + state.skipped
            })
        {
            thread::sleep(Duration::from_millis(2));
        }
        self.cancel.store(true, Ordering::Release);
        for (_, d) in &self.subscriptions {
            if let Dispatch::Queue(_, thread) = d {
                thread.thread().unpark();
            }
        }
        // Give exec workers time to reap their child groups even when the CLI is about to exit.
        let until = (Instant::now() + Duration::from_millis(100)).min(self.stop_deadline());
        while Instant::now() < until
            && self
                .subscriptions
                .iter()
                .any(|(_, d)| matches!(d,Dispatch::Queue(_,t) if !t.is_finished()))
        {
            thread::sleep(Duration::from_millis(2));
        }
    }
}

impl Drop for LocalHooks {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Release);
        for (_, d) in self.subscriptions.drain(..) {
            if let Dispatch::Queue(tx, t) = d {
                drop(tx);
                t.thread().unpark();
                if t.is_finished() {
                    let _ = t.join();
                }
            }
        }
    }
}
