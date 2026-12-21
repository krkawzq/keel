//! Bridge the model-neutral agent port to local serving subscriptions.
use super::local::LocalHooks;
use super::*;
use LifecycleEvent::*;

impl keel_node::AgentObserver for LocalHooks {
    fn summary(&self) -> Option<Vec<keel_router::wire::HookSummary>> {
        self.summary()
    }

    fn starting(&self, generation: u64, cancel: &AtomicBool) -> Result<(), String> {
        {
            let mut data = self.data.lock();
            data.generation = Some(generation);
            data.storage.clear();
            data.drain_completed = false;
            data.outcome = None;
            if !self.stopping.load(Ordering::Acquire) {
                data.reason = None;
            }
        }
        self.emit_with_cancel(WorkloadStarting, cancel)
    }

    fn event(&self, event: keel_node::AgentEvent) {
        use keel_node::AgentEvent as A;
        let kind = match event {
            A::Connected(id, incarnation) => {
                let mut data = self.data.lock();
                data.node_id = Some(id);
                data.incarnation = Some(incarnation.0);
                data.generation = None;
                data.storage.clear();
                data.drain_completed = false;
                if !self.stopping.load(Ordering::Acquire) {
                    data.reason = None;
                }
                data.outcome = None;
                Connected
            }
            A::Registered => {
                self.notify(Registered);
                self.ready();
                return;
            }
            A::SessionLost | A::Disconnected => {
                let mut data = self.data.lock();
                if !self.stopping.load(Ordering::Acquire) && data.reason != Some(Reason::Fenced) {
                    data.reason = Some(Reason::Disconnect);
                }
                data.outcome = Some(Outcome::Interrupted);
                if matches!(event, A::SessionLost) {
                    return;
                }
                Disconnected
            }
            A::Rejoining => Rejoining,
            A::Fenced => {
                let mut data = self.data.lock();
                if !self.stopping.load(Ordering::Acquire) {
                    data.reason = Some(Reason::Fenced);
                }
                data.outcome = Some(Outcome::Interrupted);
                Fenced
            }
            A::Standby => {
                if self.stopping.load(Ordering::Acquire) {
                    return;
                }
                Standby
            }
            A::Built => Built,
            A::Ready => Ready,
            A::Draining => {
                self.data.lock().drain_completed = false;
                Draining
            }
            A::Resumed => {
                self.data.lock().drain_completed = false;
                return;
            }
            A::Drained => {
                self.data.lock().drain_completed = true;
                Drained
            }
            A::ExitPending => {
                self.begin_stop(Reason::AdminShutdown);
                return;
            }
            A::Reassigning => {
                if !self.stopping.load(Ordering::Acquire) {
                    self.data.lock().reason = Some(Reason::Reassign);
                }
                return;
            }
            A::Stopping {
                forced,
                quarantined,
            } => {
                let mut data = self.data.lock();
                data.quarantined |= quarantined;
                if forced {
                    data.outcome = Some(Outcome::Forced);
                    data.reason.get_or_insert(Reason::DrainTimeout);
                }
                if quarantined {
                    data.outcome = Some(Outcome::Interrupted);
                }
                if !self.stopping.load(Ordering::Acquire) {
                    data.reason.get_or_insert(Reason::WorkloadStop);
                }
                Stopping
            }
            A::Failed => {
                self.data.lock().outcome = Some(Outcome::Failed);
                Failed
            }
            A::Stopped => {
                self.release_storage();
                let mut data = self.data.lock();
                if data.outcome.is_none() {
                    data.outcome = Some(if data.drain_completed && !data.quarantined {
                        Outcome::Graceful
                    } else {
                        Outcome::Interrupted
                    });
                }
                Stopped
            }
            A::Shutdown { timed_out } => {
                self.confirmed.store(!timed_out, Ordering::Release);
                self.begin_stop(Reason::AdminShutdown);
                let mut data = self.data.lock();
                if timed_out {
                    data.outcome = Some(Outcome::Timeout);
                } else if data.outcome.is_none() {
                    data.outcome = Some(
                        if data.quarantined || (data.generation.is_some() && !data.drain_completed)
                        {
                            Outcome::Interrupted
                        } else {
                            Outcome::Graceful
                        },
                    );
                }
                return;
            }
            A::Expired => {
                let mut data = self.data.lock();
                if data.outcome != Some(Outcome::Forced) {
                    data.outcome = Some(Outcome::Timeout);
                }
                return;
            }
        };
        self.notify(kind);
    }
}
