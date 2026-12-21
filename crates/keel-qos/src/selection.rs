//! Application decisions over physical work. Hooks see neither accounting
//! identity nor usage credits. All units are explicit at this boundary.

use crate::QosPolicy;
use keel_protocol::ApiError;
use keel_router::{NodeId, ReplicaId, TierId};
use keel_scheduling::matching::match_claims;
use serde::{Deserialize, Serialize};
use std::{fmt, sync::Arc, time::Duration};

/// Scheduling limits apply even in a deployment with no service groups.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SelectionConfig {
    pub decode_window: usize,
    pub prefill_batch: usize,
    pub offload_wait_ms: u64,
    pub prefill_extra_pages: u32,
    pub decode_extra_pages: u32,
}

impl Default for SelectionConfig {
    fn default() -> Self {
        Self {
            decode_window: 16,
            prefill_batch: 16,
            offload_wait_ms: 200,
            prefill_extra_pages: 1,
            decode_extra_pages: 4,
        }
    }
}

impl SelectionConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.prefill_batch == 0
            || !(1..=keel_router::policy::MAX_DECODE_BATCH).contains(&self.decode_window)
        {
            return Err(format!(
                "prefill_batch must be positive and decode_window must be in 1..={}",
                keel_router::policy::MAX_DECODE_BATCH
            ));
        }
        Ok(())
    }
}

/// An admission hook may reject before queueing. Standard validation,
/// reservations and final lease checks remain authoritative.
#[derive(Clone, Copy, Debug)]
pub struct Admission<'a> {
    pub model: &'a str,
    pub tier: &'a TierId,
    pub prompt_tokens: usize,
    pub max_new_tokens: u32,
    pub has_media: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Prefill,
    Decode,
}

/// Service-level request order within a bounded scheduling pass.
#[derive(Clone, Copy, Debug)]
pub struct QueueEntry<'a> {
    pub model: &'a str,
    pub tier: &'a TierId,
    pub phase: Phase,
    pub prompt_tokens: u32,
    pub remaining_tokens: u32,
    pub waited: Duration,
    pub wait_budget_left: Option<Duration>,
}

/// One competing group in a Prefill pool.
#[derive(Clone, Copy, Debug)]
pub struct TierService<'a> {
    pub tier: &'a str,
    pub priority: i32,
    pub weighted_work: f64,
    pub queued: usize,
}

/// Score one feasible worker, using the projected load for the current round.
/// Lower scores win within the same feasibility and headroom class.
#[derive(Clone, Copy, Debug)]
pub struct Candidate<'a> {
    pub model: &'a str,
    pub tier: &'a TierId,
    pub phase: Phase,
    pub replica: ReplicaId,
    pub node: NodeId,
    pub prompt_tokens: u32,
    pub resident_pages: u32,
    pub active_sequences: u32,
    pub free_pages: u32,
    pub service_us: u64,
}

type Check = dyn Fn(Admission<'_>) -> Result<(), ApiError> + Send + Sync;
type Rank = dyn Fn(QueueEntry<'_>) -> u64 + Send + Sync;
type Fairness = dyn Fn(TierService<'_>) -> u64 + Send + Sync;
type Placement = dyn Fn(Candidate<'_>) -> u64 + Send + Sync;
type Assignment = dyn Fn(usize, &[Vec<usize>]) -> Vec<Option<usize>> + Send + Sync;

/// Stateless closures or shared, application-owned state. Registered hooks run
/// synchronously on the scheduling thread, so avoid blocking or doing I/O.
#[derive(Default, Clone)]
pub struct SelectionRules {
    pub(crate) admission: Option<Arc<Check>>,
    pub(crate) queue: Option<Arc<Rank>>,
    pub(crate) fairness: Option<Arc<Fairness>>,
    pub(crate) placement: Option<Arc<Placement>>,
    assignment: Option<Arc<Assignment>>,
}

impl fmt::Debug for SelectionRules {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SelectionRules")
            .field("admission", &self.admission.is_some())
            .field("queue", &self.queue.is_some())
            .field("fairness", &self.fairness.is_some())
            .field("placement", &self.placement.is_some())
            .field("assignment", &self.assignment.is_some())
            .finish()
    }
}

impl QosPolicy {
    pub fn with_admission(
        mut self,
        check: impl Fn(Admission<'_>) -> Result<(), ApiError> + Send + Sync + 'static,
    ) -> Self {
        self.rules.admission = Some(Arc::new(check));
        self
    }

    /// Smaller keys rank first. Equal keys use cumulative wait and stable queue order.
    pub fn with_queue_rank(
        mut self,
        rank: impl Fn(QueueEntry<'_>) -> u64 + Send + Sync + 'static,
    ) -> Self {
        self.rules.queue = Some(Arc::new(rank));
        self
    }

    /// Rank competing Prefill groups without changing the measured service.
    pub fn with_tier_rank(
        mut self,
        rank: impl Fn(TierService<'_>) -> u64 + Send + Sync + 'static,
    ) -> Self {
        self.rules.fairness = Some(Arc::new(rank));
        self
    }

    pub fn with_placement_score(
        mut self,
        score: impl Fn(Candidate<'_>) -> u64 + Send + Sync + 'static,
    ) -> Self {
        self.rules.placement = Some(Arc::new(score));
        self
    }

    /// Assign unique seats to priority-ordered Decode claims. Each input row
    /// lists feasible seats in score order. Unmatched requests enter backfill.
    pub fn with_decode_matcher(
        mut self,
        assign: impl Fn(usize, &[Vec<usize>]) -> Vec<Option<usize>> + Send + Sync + 'static,
    ) -> Self {
        self.rules.assignment = Some(Arc::new(assign));
        self
    }
}

impl SelectionRules {
    pub(crate) fn assign(&self, seats: usize, choices: &[Vec<usize>]) -> Vec<Option<usize>> {
        if let Some(rule) = &self.assignment {
            let proposal = rule(seats, choices);
            if proposal.len() == choices.len()
                && proposal.iter().enumerate().all(|(i, seat)| {
                    seat.is_none_or(|s| {
                        s < seats && choices[i].contains(&s) && !proposal[..i].contains(seat)
                    })
                })
            {
                return proposal;
            }
        }
        match_claims(seats, choices)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn custom_matches_cannot_reuse_or_invent_slots() {
        let rows = [vec![0, 1], vec![0]];
        for bad in [
            vec![Some(0), Some(0)],
            vec![Some(0), Some(1)],
            vec![Some(99)],
            vec![],
        ] {
            let policy = QosPolicy::default().with_decode_matcher(move |_, _| bad.clone());
            assert_eq!(policy.rules.assign(2, &rows), [Some(1), Some(0)]);
        }
        let policy = QosPolicy::default().with_decode_matcher(|_, _| vec![Some(0), None]);
        assert_eq!(policy.rules.assign(2, &rows), [Some(0), None]);
    }
}

impl SelectionRules {
    pub(crate) fn has_hooks(&self) -> bool {
        self.admission.is_some()
            || self.queue.is_some()
            || self.fairness.is_some()
            || self.placement.is_some()
            || self.assignment.is_some()
    }
}
