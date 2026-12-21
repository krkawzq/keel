use std::collections::HashMap;
use std::error::Error;
use std::future::{Future, poll_fn};
use std::io;
use std::os::fd::OwnedFd;
use std::pin::Pin;
use std::sync::Arc;
use std::task::Poll;
use std::time::{Duration, Instant};

use libc::c_int;
use parking_lot::Mutex;

use crate::signal::{self, Signals};
use crate::sync::oneshot;
use crate::{Runtime, now, timeout_at};

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;
pub type ServiceError = Box<dyn Error + Send + Sync>;

pub trait Service: Send + 'static {
    fn name(&self) -> &str;
    fn start<'a>(&'a mut self, rt: &'a Runtime) -> BoxFuture<'a, Result<(), ServiceError>>;
    fn stop<'a>(
        &'a mut self,
        rt: &'a Runtime,
        deadline: Instant,
    ) -> BoxFuture<'a, Result<(), ServiceError>>;

    /// Releases resources synchronously after the stop future has timed out.
    /// This method must not block.
    fn force(&mut self) {}
}

#[derive(Default)]
pub struct Services {
    entries: Vec<Entry>,
}

struct Entry {
    name: String,
    service: Box<dyn Service>,
    after: Vec<String>,
    timeout: Option<Duration>,
}

#[derive(Debug, PartialEq, Eq)]
pub struct ServiceReport {
    pub started: Vec<String>,
    pub stopped: Vec<(String, Outcome)>,
    /// A configuration or startup error, with the name of the affected service
    /// or subsystem.
    pub failure: Option<(String, String)>,
    pub trigger: Trigger,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Outcome {
    Stopped,
    Failed(String),
    Forced,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Trigger {
    Signal(c_int),
    Manual,
    Fault { service: String, reason: String },
    StartFailed,
}

impl ServiceReport {
    fn rejected(failure: (String, String)) -> Self {
        Self {
            started: Vec::new(),
            stopped: Vec::new(),
            failure: Some(failure),
            trigger: Trigger::StartFailed,
        }
    }
}

impl Services {
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a service. Dependencies can be added in any order before `run`.
    pub fn add(&mut self, svc: impl Service, after: &[&str]) -> Result<(), ServiceError> {
        let name = svc.name().to_owned();
        if self.entries.iter().any(|entry| entry.name == name) {
            return Err(format!("duplicate service name {name:?}").into());
        }
        self.entries.push(Entry {
            name,
            service: Box::new(svc),
            after: after.iter().map(|name| (*name).to_owned()).collect(),
            timeout: None,
        });
        Ok(())
    }

    /// Sets the stop timeout for an already added service.
    pub fn timeout(&mut self, name: &str, duration: Duration) -> Result<(), ServiceError> {
        let entry = self
            .entries
            .iter_mut()
            .find(|entry| entry.name == name)
            .ok_or_else(|| format!("unknown service {name:?}"))?;
        entry.timeout = Some(duration);
        Ok(())
    }

    /// Starts services on the current loop, then stops them in reverse order.
    pub async fn run(mut self, rt: &Runtime, mut shutdown: Shutdown) -> ServiceReport {
        let order = match self.start_order() {
            Ok(order) => order,
            Err(failure) => return ServiceReport::rejected(failure),
        };
        let signals = match shutdown.register_signals() {
            Ok(signals) => signals,
            Err(err) => return ServiceReport::rejected(("signalfd".into(), err.to_string())),
        };

        let mut started = Vec::with_capacity(order.len());
        let mut failure = None;
        for &index in &order {
            let entry = &mut self.entries[index];
            if let Err(err) = entry.service.start(rt).await {
                failure = Some((entry.name.clone(), err.to_string()));
                break;
            }
            started.push(entry.name.clone());
        }

        let total_timeout = shutdown.timeout;
        let trigger = if failure.is_some() {
            drop((shutdown, signals));
            Trigger::StartFailed
        } else {
            shutdown.wait(signals).await
        };
        let end = now() + total_timeout;
        let mut stopped = Vec::with_capacity(started.len());
        for &index in order[..started.len()].iter().rev() {
            let entry = &mut self.entries[index];
            let deadline = entry
                .timeout
                .and_then(|budget| now().checked_add(budget))
                .map_or(end, |at| at.min(end));
            let outcome = entry.stop(rt, deadline).await;
            stopped.push((entry.name.clone(), outcome));
        }
        ServiceReport {
            started,
            stopped,
            failure,
            trigger,
        }
    }

    fn start_order(&self) -> Result<Vec<usize>, (String, String)> {
        let indices: HashMap<_, _> = self
            .entries
            .iter()
            .enumerate()
            .map(|(i, entry)| (entry.name.as_str(), i))
            .collect();
        let mut dependents = vec![Vec::new(); indices.len()];
        let mut remaining = Vec::with_capacity(indices.len());
        for (index, entry) in self.entries.iter().enumerate() {
            remaining.push(entry.after.len());
            for name in &entry.after {
                let Some(&dependency) = indices.get(name.as_str()) else {
                    return Err((entry.name.clone(), format!("missing dependency {name:?}")));
                };
                dependents[dependency].push(index);
            }
        }

        let mut layer: Vec<_> = (0..remaining.len())
            .filter(|&i| remaining[i] == 0)
            .collect();
        let mut next_layer = Vec::new();
        let mut order = Vec::with_capacity(indices.len());
        while !layer.is_empty() {
            layer.sort_unstable();
            for index in layer.drain(..) {
                order.push(index);
                for &dependent in &dependents[index] {
                    remaining[dependent] -= 1;
                    if remaining[dependent] == 0 {
                        next_layer.push(dependent);
                    }
                }
            }
            std::mem::swap(&mut layer, &mut next_layer);
        }

        if let Some(index) = remaining.iter().position(|&count| count != 0) {
            return Err((
                self.entries[index].name.clone(),
                "dependency cycle prevents startup".into(),
            ));
        }
        Ok(order)
    }
}

impl Entry {
    async fn stop(&mut self, rt: &Runtime, deadline: Instant) -> Outcome {
        let result = {
            let mut stop = self.service.stop(rt, deadline);
            timeout_at(
                deadline,
                poll_fn(|cx| {
                    // The generic timeout polls its future first. Honor the service's
                    // cutoff even if completion and the timer wake in the same round.
                    if now() < deadline {
                        stop.as_mut().poll(cx)
                    } else {
                        Poll::Pending
                    }
                }),
            )
            .await
        };
        match result {
            Ok(Ok(())) => Outcome::Stopped,
            Ok(Err(err)) => Outcome::Failed(err.to_string()),
            Err(_) => {
                self.service.force();
                Outcome::Forced
            }
        }
    }
}

/// Shutdown input for one run, with a default total stop budget of 30 seconds.
pub struct Shutdown {
    handle: ShutdownHandle,
    incoming: oneshot::Receiver<Trigger>,
    signals: Option<(OwnedFd, Box<[c_int]>)>,
    timeout: Duration,
}

/// A clonable sender for the first shutdown request. Signals compete with
/// these requests when read by the lifecycle loop.
#[derive(Clone)]
pub struct ShutdownHandle(Arc<Mutex<Option<oneshot::Sender<Trigger>>>>);

impl Shutdown {
    /// Opens a signalfd. Its registration is created on the loop that runs the
    /// services, so this can also be constructed before entering the loop.
    /// Block these signals as described in [`crate::signals`].
    /// Use [`Self::handle`] to submit manual or fault requests to the same run.
    pub fn signals(signals: &[c_int]) -> io::Result<Self> {
        let fd = signal::open(signals)?;
        let (mut shutdown, _) = Self::manual();
        shutdown.signals = Some((fd, signals.into()));
        Ok(shutdown)
    }

    pub fn manual() -> (Self, ShutdownHandle) {
        let (sender, incoming) = oneshot::channel();
        let handle = ShutdownHandle(Arc::new(Mutex::new(Some(sender))));
        let shutdown = Self {
            handle: handle.clone(),
            incoming,
            signals: None,
            timeout: Duration::from_secs(30),
        };
        (shutdown, handle)
    }

    pub fn handle(&self) -> ShutdownHandle {
        self.handle.clone()
    }

    pub fn timeout(mut self, duration: Duration) -> Self {
        self.timeout = duration;
        self
    }

    fn register_signals(&mut self) -> io::Result<Option<Signals>> {
        self.signals
            .take()
            .map(|(fd, numbers)| {
                signal::ensure_blocked(&numbers)?;
                Signals::register(fd)
            })
            .transpose()
    }

    async fn wait(mut self, mut signals: Option<Signals>) -> Trigger {
        poll_fn(|cx| {
            if let Ok(trigger) = self.incoming.try_recv() {
                return Poll::Ready(trigger);
            }
            if let Some(signals) = &mut signals
                && let Poll::Ready(result) = signals.poll_signal(cx)
            {
                let trigger = match result {
                    Ok(signal) => Trigger::Signal(signal),
                    Err(err) => Trigger::Fault {
                        service: "signalfd".into(),
                        reason: err.to_string(),
                    },
                };
                self.handle.send(trigger);
            }
            Pin::new(&mut self.incoming)
                .poll(cx)
                .map(|trigger| trigger.expect("shutdown owns a sender until it fires"))
        })
        .await
    }
}

impl ShutdownHandle {
    pub fn trigger(&self) {
        self.send(Trigger::Manual);
    }

    pub fn fault(&self, name: impl Into<String>, reason: impl Into<String>) {
        self.send(Trigger::Fault {
            service: name.into(),
            reason: reason.into(),
        });
    }

    fn send(&self, trigger: Trigger) {
        let sender = self.0.lock().take();
        if let Some(sender) = sender {
            let _ = sender.send(trigger);
        }
    }
}
