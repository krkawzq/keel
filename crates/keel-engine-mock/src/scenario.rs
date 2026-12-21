//! Opt-in controls for latency, queue pressure and failure tests.

use std::collections::VecDeque;
use std::io;
use std::time::{Duration, Instant};

use keel_engine_protocol::{
    EngineClient, ExtensionDirection, ExtensionScope, OpenError, RingEvent, SlaveConn,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::MockSlave;

/// Configure a connected mock before submitting test batches. Timings only
/// model IPC behavior and have no relationship to GPU execution speed.
///
/// The mock continues servicing control commands while withholding completions.
/// A draining shutdown releases held replies and preserves their due times.
/// An immediate shutdown or disconnect discards staged replies.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MockScenario {
    /// Minimum time from executing a batch to publishing its completion.
    pub completion_delay: Duration,
    /// Accumulate a FIFO burst up to the configured queue depth. Step batches
    /// still consume the client's queue-depth credits until it polls them.
    pub hold_completions: bool,
    /// Artificial delay before acknowledging the shutdown command.
    pub shutdown_delay: Duration,
    pub profile_delay: Duration,
    pub fail_next_profile: bool,
    pub reject_profiles: bool,
    /// Commit the next mutation but return a stale generation.
    pub stale_profile_reply: bool,
    /// Report an uncertain outcome after committing a profile.
    pub indeterminate_profile: bool,
    pub disconnect_on_profile: bool,
    /// Fault every member of the next step, preserving committed positions.
    pub fault_next_step: Option<u32>,
    /// Close the mock session without replying to the Nth upcoming batch.
    pub crash_after: Option<u32>,
    /// Reject the next freeze without mutating its slot.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub fail_next_freeze: bool,
    pub fail_next_export: bool,
    pub drop_next_export: bool,
    pub fail_next_import: bool,
    pub fail_next_abort: bool,
    pub corrupt_next_abort_receipt: bool,
}

impl MockScenario {
    /// Replace the current scenario. Previously staged replies retain their
    /// original delay, and the new hold flag applies to the entire FIFO.
    pub fn apply(&self, client: &mut EngineClient) -> Result<(), OpenError> {
        let params = serde_json::to_value(self).map_err(|e| OpenError::Invalid(e.to_string()))?;
        client.ext_call(
            client
                .extensions()
                .lookup(
                    "vendor.mock",
                    "mock_scenario",
                    ExtensionScope::Control,
                    ExtensionDirection::NodeToEngine,
                )
                .ok_or_else(|| OpenError::Invalid("missing mock schema".into()))?,
            params,
            &[],
        )?;
        Ok(())
    }

    /// Open the gate. Each completion still honors its own minimum delay.
    pub fn release(client: &mut EngineClient) -> Result<(), OpenError> {
        client.ext_call(
            client
                .extensions()
                .lookup(
                    "vendor.mock",
                    "release_completions",
                    ExtensionScope::Control,
                    ExtensionDirection::NodeToEngine,
                )
                .ok_or_else(|| OpenError::Invalid("missing mock schema".into()))?,
            Value::Null,
            &[],
        )?;
        Ok(())
    }
}

#[derive(Default)]
pub(super) struct Pending(VecDeque<(Instant, RingEvent)>);

impl Pending {
    pub(super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub(super) fn drive(
        &mut self,
        slave: &mut MockSlave,
        conn: &mut SlaveConn,
        before_step: &mut dyn FnMut(),
    ) -> io::Result<Duration> {
        slave.check_distributed_worker()?;
        let delay = slave
            .scenario
            .as_ref()
            .map_or(Duration::ZERO, |s| s.completion_delay);
        let hold = slave.scenario.as_ref().is_some_and(|s| s.hold_completions);
        let cap = slave.cfg.max_queue_depth.max(1) as usize;
        // Leave room for control RPCs even with a continuous command stream.
        let target = cap.min(self.0.len() + 64);
        let mut commands = 0;
        while self.0.len() < target && commands < 64 {
            let Some(batch) = slave.next_command(conn)? else {
                break;
            };
            commands += 1;
            if matches!(&batch, keel_engine_protocol::RingCommand::StepSubmit(s) if s.step.is_some())
            {
                before_step();
            }
            if let keel_engine_protocol::RingCommand::AuxCancel(c) = &batch {
                for (_, event) in &mut self.0 {
                    if let RingEvent::AuxDone(d) = event
                        && d.ticket == c.ticket
                    {
                        for item in &mut d.items {
                            item.status = keel_engine_protocol::AuxItemStatus::Cancelled;
                        }
                    }
                }
            }
            let Some(completion) = slave.command(batch)? else {
                continue;
            };
            let due = Instant::now()
                .checked_add(delay)
                .ok_or_else(|| io::Error::other("mock completion deadline overflow"))?;
            if slave.cfg.reverse_aux && matches!(completion, RingEvent::AuxDone(_)) {
                if let Some((prior, RingEvent::AuxDone(_))) = self.0.front_mut() {
                    *prior = due;
                    self.0.push_front((due, completion));
                } else {
                    self.0
                        .push_back((due + Duration::from_millis(25), completion));
                }
            } else {
                self.0.push_back((due, completion));
            }
        }

        let mut generated = false;
        if self.0.len() < target {
            for evt in slave.generate(target - self.0.len()) {
                self.0.push_back((Instant::now() + delay, evt));
                generated = true;
            }
        }
        let filled = self.0.len() >= target || generated || commands == 64;
        let mut wait = Duration::from_millis(if slave.waiting() { 1 } else { 50 });
        if !hold {
            while let Some((due, completion)) = self.0.front() {
                let remaining = due.saturating_duration_since(Instant::now());
                if !remaining.is_zero() {
                    wait = wait.min(remaining);
                    break;
                }
                if !conn.try_push_event(completion)? {
                    // A space wake shares the command eventfd. Control and
                    // disconnect remain observable while the consumer stalls.
                    return Ok(wait);
                }
                self.0.pop_front();
            }
        }
        if filled && self.0.len() < cap {
            // The command signal may have been drained before we hit the cap.
            return Ok(Duration::ZERO);
        }
        Ok(wait)
    }
}
