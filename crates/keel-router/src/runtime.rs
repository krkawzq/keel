//! `keel-runtime::Source` adapter for driving `RouterEndpoint` natively on a `keel-runtime` loop.

use std::io;
use std::os::fd::AsRawFd;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
    mpsc,
};
use std::time::{Duration, Instant};

use keel_runtime::{Cx, FdKey, Flow, Interest, Registrar, Source};

use crate::policy::RouterPolicy;
use crate::router::{RouterBudget, RouterEndpoint};

type Policy = Box<dyn crate::UsagePolicy>;

/// One-way transfer of a quiescent usage policy to the maintenance thread.
pub struct UsageDrain {
    requested: Arc<AtomicBool>,
    result: mpsc::Receiver<Option<Policy>>,
}

impl UsageDrain {
    /// Stop accepting jobs, finish outstanding requests and take ownership
    /// before doing any potentially slow filesystem operations.
    pub fn drain(
        self,
        handle: &keel_runtime::SourceHandle,
        timeout: Duration,
    ) -> io::Result<Policy> {
        self.requested.store(true, Ordering::Release);
        handle.wake();
        self.result
            .recv_timeout(timeout)
            .map_err(|e| match e {
                mpsc::RecvTimeoutError::Timeout => {
                    io::Error::new(io::ErrorKind::TimedOut, "router did not drain in time")
                }
                mpsc::RecvTimeoutError::Disconnected => {
                    io::Error::other("router stopped before draining")
                }
            })?
            .ok_or_else(|| io::Error::other("no usage policy installed"))
    }
}

struct DrainRequest {
    requested: Arc<AtomicBool>,
    reply: mpsc::Sender<Option<Policy>>,
}

/// Poll-driven `keel-runtime::Source` wrapping a `RouterEndpoint<P>`.
pub struct RouterSource<P: RouterPolicy + 'static> {
    endpoint: RouterEndpoint<P>,
    fd_key: Option<FdKey>,
    tick_interval: Duration,
    budget: RouterBudget,
    next_tick: Option<Instant>,
    drain: Option<DrainRequest>,
}

impl<P: RouterPolicy + 'static> RouterSource<P> {
    pub fn new(endpoint: RouterEndpoint<P>, tick_interval: Duration) -> Self {
        Self {
            endpoint,
            fd_key: None,
            tick_interval,
            budget: RouterBudget::default(),
            next_tick: None,
            drain: None,
        }
    }

    pub fn with_usage_drain(mut self) -> (Self, UsageDrain) {
        let requested = Arc::new(AtomicBool::new(false));
        let (reply, result) = mpsc::channel();
        self.drain = Some(DrainRequest {
            requested: requested.clone(),
            reply,
        });
        (self, UsageDrain { requested, result })
    }

    pub fn with_budget(mut self, budget: RouterBudget) -> Self {
        self.budget = budget;
        self
    }

    pub fn tune_polling(&mut self, budget: RouterBudget, interval: Duration) {
        self.budget = budget;
        self.tick_interval = interval;
        self.next_tick = None;
    }

    pub fn inner(&self) -> &RouterEndpoint<P> {
        &self.endpoint
    }

    pub fn inner_mut(&mut self) -> &mut RouterEndpoint<P> {
        &mut self.endpoint
    }
}

impl<P: RouterPolicy + 'static> Source for RouterSource<P> {
    fn name(&self) -> &str {
        "keel-router"
    }

    fn attach(&mut self, reg: &mut Registrar<'_>) -> io::Result<()> {
        let fd = self.endpoint.endpoint().wait_fd().as_raw_fd();
        let key = reg.register(fd, Interest::READABLE)?;
        self.fd_key = Some(key);
        reg.waker().wake();
        Ok(())
    }

    fn drive(&mut self, cx: &mut Cx<'_>) -> Flow {
        if self
            .drain
            .as_ref()
            .is_some_and(|d| d.requested.load(Ordering::Acquire))
        {
            self.endpoint.begin_usage_drain();
        }
        let progress = self.endpoint.poll_with_yield(self.budget, || {
            cx.consume(1);
            cx.should_yield()
        });
        if self.endpoint.usage_drained()
            && let Some(drain) = self.drain.take()
        {
            let _ = drain.reply.send(self.endpoint.take_usage_policy());
            return Flow::Done;
        }
        let now = Instant::now();
        // A burst of unrelated events must not push the existing timer back.
        if !self.tick_interval.is_zero() && self.next_tick.is_none_or(|at| now >= at) {
            self.next_tick = now.checked_add(self.tick_interval);
        }
        if let Some(deadline) = [progress.deadline, self.next_tick]
            .into_iter()
            .flatten()
            .min()
        {
            cx.set_deadline(deadline);
        } else {
            cx.clear_deadline();
        }
        if progress.more {
            Flow::Again
        } else {
            Flow::Idle
        }
    }

    fn detach(&mut self, reg: &mut Registrar<'_>) {
        if let Some(key) = self.fd_key.take() {
            let _ = reg.deregister(key);
        }
    }
}
