//! Read-only planning inputs and generation-fenced decisions for optional resource policies.
use crate::{
    ClusterCache, ClusterState, DecodeQueue, PrefillQueue, ReplicaId, ReplicaRole, TierId,
    wire::AdminReplicaRoleReq,
};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, HashMap},
    time::{Duration, Instant},
};

/// None inherits the physical limit, zero pauses new admissions.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdmissionLimits {
    pub prefill: Option<u32>,
    pub decode: Option<u32>,
    pub prefill_pages: Option<u32>,
}

/// Incremental workspace page charges survive waiting for overlapping cache loads.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActivePrefills {
    pub requests: u32,
    pub pages: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplicaResource {
    pub home_role: ReplicaRole,
    pub home_tier: Option<TierId>,
    /// Registration identity stays fixed. The base is the target for automatic returns.
    pub base_role: ReplicaRole,
    pub base_tier: Option<TierId>,
    pub tier_slot: Option<usize>,
    pub node_slot: usize,
    pub role_locked: bool,
    pub tier_locked: bool,
    pub preemptible: bool,
    /// True when both automatic move types are locked.
    pub locked: bool,
    /// An operator replaced the planner's soft limits for this generation.
    pub manual: bool,
    pub limits: AdmissionLimits,
    /// Current policy target before optional overload expansion.
    pub normal_decode_limit: Option<u32>,
    pub last_role_reason: Option<String>,
    pub applied_role_changes: u64,
    /// Indexed by the group ID carried by the lease's directive.
    #[serde(serialize_with = "crate::router::migrate_work::sorted_map")]
    pub active_by_group: HashMap<u32, ActivePrefills>,
    pub active_prefills: u32,
    pub active_prefill_pages: u32,
    pub active_decodes: u32,
    /// Active Decode allocations keyed by each request's originating tier.
    /// Includes shared seats and work draining after a tier switch. Both
    /// consume physical capacity while retaining their original accounting.
    #[serde(default)]
    pub active_decodes_by_tier: BTreeMap<TierId, u32>,
    pub usage: Vec<keel_scheduling::GroupUsage>,
}

impl ReplicaResource {
    pub fn allows_move(&self, from: ReplicaRole, to: ReplicaRole) -> bool {
        !self.manual
            && if from == to {
                !self.tier_locked
            } else {
                !self.role_locked
            }
    }

    pub(crate) fn lock_both(&mut self, locked: bool) {
        self.role_locked = locked;
        self.tier_locked = locked;
        self.locked = locked;
    }

    /// Off-tier leases, including guests and work draining after a tier switch.
    pub fn draining_other_tier_decodes(&self, serving_tier: Option<&TierId>) -> u32 {
        self.active_decodes_by_tier
            .iter()
            .filter(|(tier, _)| serving_tier != Some(*tier))
            .map(|(_, &count)| count)
            .fold(0u32, u32::saturating_add)
    }
}

/// Remote producer ownership, keyed by the producer lease.
pub struct RemotePrefill<'a> {
    pub producer: ReplicaId,
    pub lease: crate::LeaseId,
    pub job: &'a crate::PreprocessedJob,
    pub bound: bool,
    /// A parked prompt has a target lease but no live progress until import commits.
    pub importing_remaining: Option<u32>,
}

pub struct ResourceView<'a> {
    pub now: Instant,
    pub cluster: &'a ClusterState,
    pub cache: &'a ClusterCache,
    pub prefill: &'a PrefillQueue,
    pub inflight: crate::router::InflightView<'a>,
    pub decode: &'a DecodeQueue,
    pub replicas: &'a HashMap<ReplicaId, ReplicaResource>,
}

#[derive(Debug, Clone)]
pub enum ResourceAction {
    SetLimits {
        replica_id: ReplicaId,
        expected_generation: u64,
        limits: AdmissionLimits,
    },
    ChangeRole(AdminReplicaRoleReq),
}

#[derive(Debug, Default)]
pub struct ResourcePlan {
    pub actions: Vec<ResourceAction>,
}

#[derive(Clone, Copy, Debug)]
pub struct MoveLimits {
    pub pause: Duration,
    pub requests: u32,
    pub bytes: u64,
    pub progress: u32,
}

impl Default for MoveLimits {
    fn default() -> Self {
        Self {
            pause: Duration::from_secs(15),
            requests: 32,
            bytes: 1 << 30,
            progress: 16,
        }
    }
}

pub trait ResourcePolicy: Send + std::any::Any {
    /// Export the planner state relative to the cut's monotonic reference.
    fn migration_export(&self, _now: Instant) -> Result<Vec<u8>, String> {
        Err("resource policy does not support migration".into())
    }

    /// Restore a planner on the passive router without invoking planning.
    fn migration_import(&mut self, _data: &[u8], _now: Instant) -> Result<(), String> {
        Err("resource policy does not support migration".into())
    }

    fn operator_move_limits(&self) -> MoveLimits {
        self.move_limits().unwrap_or_default()
    }

    fn move_limits(&self) -> Option<MoveLimits> {
        None
    }

    fn donor_floors(&self, _tier: Option<&TierId>) -> (u32, u32) {
        (0, 0)
    }

    /// Only tier-aware planners can report borrowing rules.
    fn tier_policy(&self) -> Option<crate::wire::fleet::TierPolicyStatus> {
        None
    }

    /// Validate a live edit against the slot identities reserved by this policy.
    fn validate_idle_decode_order(&self, _next: &[String]) -> Result<(), String> {
        Ok(())
    }

    /// Check a successor before handing off any planner state.
    fn validate_replacement(&self, _next: &Self) -> Result<(), String>
    where
        Self: Sized,
    {
        Ok(())
    }

    /// Transfer committed timing state when replacing a policy on the router thread.
    fn inherit_history(&mut self, _previous: &mut Self)
    where
        Self: Sized,
    {
    }

    /// Restrict routes to the models whose capacity this policy controls.
    fn manages_model(&self, _model: &str) -> bool {
        true
    }

    /// A borrowed worker can advertise a route back home while its owner
    /// waits for capacity. Planners that restrict recalls must also restrict
    /// this readiness hint.
    fn permits_recall(&self, _view: &ResourceView<'_>, _replica: &crate::ReplicaState) -> bool {
        true
    }

    /// Optional diagnostics for the most recent planning pass.
    fn decode_target(&self, _id: ReplicaId) -> Option<u32> {
        None
    }

    fn role_reason(&self, _id: ReplicaId) -> Option<&'static str> {
        None
    }

    /// Check an operator move against the latest available capacity, including pending drains.
    fn validate_manual_move(
        &self,
        _view: &ResourceView<'_>,
        _req: &AdminReplicaRoleReq,
    ) -> Result<(), String> {
        Ok(())
    }

    /// A rejected proposal spends no cooldown. Confirmed transitions
    /// begin their cooldown after the new generation is usable.
    fn role_outcome(&mut self, _replica: &crate::ReplicaState, _applied_at: Option<Instant>) {}

    /// Cumulative queue age at which the planner can grant more capacity.
    /// The router arms the first wakeup when a request enters either queue.
    fn wait_threshold(&self, _tier: &TierId) -> Option<Duration> {
        None
    }

    /// A policy may request a review before the periodic sampling tick.
    fn next_wakeup(&self) -> Option<Instant> {
        None
    }

    /// Additional (potential donor, destination) routes that may queue while the
    /// destination has no ready decoder. This never grants a lease or changes a role.
    fn standby_routes(&self, _view: &ResourceView<'_>) -> Vec<(ReplicaId, TierId)> {
        Vec::new()
    }

    fn plan(&mut self, view: &ResourceView<'_>) -> ResourcePlan;
}
