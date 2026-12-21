//! Application hooks affect limits and the ordering of eligible moves.
//! Command generation, role fences and physical headroom stay in the planner.
use super::{Capacity, GroupConfig, Worker};
use crate::cost::ComputeProfile;
use keel_router::{ReplicaRole, TierId};
use std::{collections::BTreeSet, fmt, sync::Arc};

/// Select the models which use the same tier definitions. Each model
/// retains its own demand, capacity, donors and clocks.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize)]
pub enum ModelScope {
    #[default]
    All,
    Only(String),
    Selected(BTreeSet<String>),
}

impl ModelScope {
    pub fn contains(&self, model: &str) -> bool {
        match self {
            Self::All => true,
            Self::Only(name) => name == model,
            Self::Selected(names) => names.contains(model),
        }
    }

    pub(crate) fn validate(&self) -> Result<(), String> {
        let valid = |name: &str| !name.is_empty() && name.trim() == name;
        match self {
            Self::All => Ok(()),
            Self::Only(name) if valid(name) => Ok(()),
            Self::Selected(names) if !names.is_empty() && names.iter().all(|n| valid(n)) => Ok(()),
            _ => Err("QoS model scope requires nonempty model names".into()),
        }
    }
}

impl From<String> for ModelScope {
    fn from(name: String) -> Self {
        Self::Only(name)
    }
}

impl From<&str> for ModelScope {
    fn from(name: &str) -> Self {
        Self::Only(name.into())
    }
}

impl From<&String> for ModelScope {
    fn from(name: &String) -> Self {
        Self::Only(name.clone())
    }
}

/// Estimate normal and overload Decode slots for one worker and target tier.
/// The current role can differ from the proposed one during a loan.
/// Implementations should be deterministic for the duration of a planning pass.
pub trait CapacityModel: Send + Sync {
    /// Request the engine width schedule when this estimator uses it.
    fn uses_spec_schedule(&self) -> bool {
        false
    }

    fn estimate(&self, worker: &Worker, group: &GroupConfig, profile: ComputeProfile) -> Capacity;
}

impl<F> CapacityModel for F
where
    F: Fn(&Worker, &GroupConfig, ComputeProfile) -> Capacity + Send + Sync,
{
    fn estimate(&self, worker: &Worker, group: &GroupConfig, profile: ComputeProfile) -> Capacity {
        self(worker, group, profile)
    }
}

/// A capability-checked role transition. An absent destination tier
/// represents a Prefill destination. A standby check uses the same
/// source and target as the corresponding emergency loan.
#[derive(Clone, Copy, Debug)]
pub struct MoveCandidate<'a> {
    pub worker: &'a Worker,
    pub target: Option<&'a TierId>,
}

impl MoveCandidate<'_> {
    pub fn target_role(&self) -> ReplicaRole {
        if self.target.is_some() {
            ReplicaRole::Decode
        } else {
            ReplicaRole::Prefill
        }
    }

    pub fn returning_home(&self) -> bool {
        self.target_role() == self.worker.home_role && self.target == self.worker.home_tier.as_ref()
    }
}

/// Return None to veto a candidate, or a higher value to prefer it among
/// otherwise equivalent safe donors. A hook cannot manufacture a move.
pub trait RebalancePolicy: Send + Sync {
    fn priority(&self, candidate: MoveCandidate<'_>) -> Option<i32>;
}

impl<F> RebalancePolicy for F
where
    F: Fn(MoveCandidate<'_>) -> Option<i32> + Send + Sync,
{
    fn priority(&self, candidate: MoveCandidate<'_>) -> Option<i32> {
        self(candidate)
    }
}

/// Router construction copies these hooks into the live planner. With
/// the built-in policies both optional handles are empty.
#[derive(Clone, Default)]
pub struct PlanningPolicy {
    pub models: ModelScope,
    pub capacity: Option<Arc<dyn CapacityModel>>,
    pub rebalance: Option<Arc<dyn RebalancePolicy>>,
}

impl fmt::Debug for PlanningPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PlanningPolicy")
            .field("models", &self.models)
            .field("custom_capacity", &self.capacity.is_some())
            .field("custom_rebalance", &self.rebalance.is_some())
            .finish()
    }
}

impl PlanningPolicy {
    pub(crate) fn request_capacity(&self, group: &GroupConfig, offered: u32) -> u32 {
        let max = group.running.max_requests.unwrap_or(offered).min(offered);
        let normal = group.decode.preempt_batch;
        if normal > 0 { max.min(normal) } else { max }
    }

    pub(super) fn priority(&self, worker: &Worker, target: Option<&TierId>) -> Option<i32> {
        self.rebalance.as_ref().map_or(Some(0), |policy| {
            policy.priority(MoveCandidate { worker, target })
        })
    }
}
