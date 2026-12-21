use super::*;
use keel_scheduling::BatchTuning;

/// Per-replica launch values used when a runtime override is cleared.
#[derive(Clone, Copy)]
pub struct ReplicaDefaults {
    pub timeouts: ProgressTimeouts,
    pub load: Duration,
    pub recovery: RecoveryPolicy,
    batch: Option<crate::sched::BatchLimits>,
}

impl ReplicaDefaults {
    /// A role restart replaces the batch policy, while the current timeout
    /// and recovery values may already include live overrides.
    pub fn refresh_batch(&mut self, replica: &Replica) {
        self.batch = replica.policy.runtime_limits();
    }

    pub fn accepts(&self, batch: BatchTuning) -> bool {
        batch == BatchTuning::default() || self.batch.is_some()
    }
}

impl Replica {
    pub fn runtime_defaults(&mut self) -> ReplicaDefaults {
        ReplicaDefaults {
            timeouts: self.timeouts,
            load: self.load_timeout,
            recovery: self.recovery.policy,
            batch: self.policy.runtime_limits(),
        }
    }
    pub fn tune_batch(&mut self, defaults: &ReplicaDefaults, change: BatchTuning) {
        if let Some(base) = defaults.batch {
            self.policy.apply_runtime_limits(crate::sched::BatchLimits {
                prefill_chunk: change.prefill_chunk.unwrap_or(base.prefill_chunk),
                max_batch_members: change.max_batch_members.unwrap_or(base.max_batch_members),
                allow_mixed: base.allow_mixed && !change.disable_mixed,
                lookahead: base.lookahead && !change.disable_lookahead,
            });
        }
    }
}
