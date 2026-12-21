//! Service tiers. Share and priority govern different resources:
//! a persistent Prefill entitlement and the order of Decode capacity claims.
mod active;
mod settings;
pub use active::{ActiveQuota, RunningPool};
pub use settings::*;
mod capacity;
mod live;
mod planner;
mod policy;
pub use capacity::CalibratedCapacity;
pub use policy::{CapacityModel, ModelScope, MoveCandidate, PlanningPolicy, RebalancePolicy};
#[cfg(test)]
mod tests;

use keel_scheduling::GroupBudget;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

pub use planner::{Capacity, Demand, PrefillBacklog, PrefillEligibility, QosPlanner, Worker};

/// Parsed entry from `BorrowingConfig::preempt_order`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PreemptSelector<'a> {
    /// Decode replicas assigned to this base tier.
    Tier(&'a str),
    /// Zero-based slot allocated by the router for this model and base tier.
    TierSlot { tier: &'a str, index: usize },
    /// Zero-based registration index on this node.
    NodeSlot { node: &'a str, index: usize },
    /// Decode replica on `node` matching `ep_name` (explicit slot).
    NodeEndpoint { node: &'a str, ep_name: &'a str },
    /// Explicit numeric `ReplicaId(id)`.
    Replica(u32),
}

impl<'a> PreemptSelector<'a> {
    pub fn parse(raw: &'a str, cfg: &QosConfig) -> Result<Self, String> {
        if raw.is_empty() || raw.trim() != raw {
            return Err(format!("invalid preempt_order selector {raw:?}"));
        }
        let Some((left, right)) = raw.split_once(':') else {
            if cfg.group(raw).is_none() {
                return Err(format!("unknown tier {raw:?} in preempt_order"));
            }
            return Ok(Self::Tier(raw));
        };
        if left.is_empty()
            || right.is_empty()
            || left.trim() != left
            || right.trim() != right
            || right.contains(':')
        {
            return Err(format!("invalid preempt_order selector {raw:?}"));
        }
        if left == "replica" {
            let id = right
                .parse::<u32>()
                .map_err(|_| format!("invalid replica id in preempt_order selector {raw:?}"))?;
            return Ok(Self::Replica(id));
        }
        if cfg.group(left).is_some() {
            let index = right.parse::<usize>().map_err(|_| {
                format!("invalid tier slot index in preempt_order selector {raw:?}")
            })?;
            return Ok(Self::TierSlot { tier: left, index });
        }
        if let Ok(index) = right.parse::<usize>() {
            Ok(Self::NodeSlot { node: left, index })
        } else {
            Ok(Self::NodeEndpoint {
                node: left,
                ep_name: right,
            })
        }
    }

    pub fn is_explicit(&self) -> bool {
        !matches!(self, Self::Tier(_))
    }
}

/// Measured per-replica concurrency at the tier's target and minimum rates.
/// Context is the mean active KV length per sequence, in tokens.
#[derive(Default, Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CapacityProfile {
    pub tp: u32,
    pub pp: Option<u32>,
    pub dcp: Option<u32>,
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub axes: std::collections::BTreeMap<String, u32>,
    pub device: Option<String>,
    pub engine: Option<String>,
    pub spec_width: u16,
    pub max_context_tokens: u64,
    pub preempt_batch: u32,
    #[serde(default)]
    pub queue_batch: Option<u32>,
    /// Per-replica measurements [concurrency, single-stream tokens/s].
    #[serde(default)]
    pub curve: Vec<[u32; 2]>,
}
impl CapacityProfile {
    pub(crate) fn selector(&self) -> crate::cost::Selector<'_> {
        crate::cost::Selector {
            tp: Some(self.tp),
            pp: self.pp,
            dcp: self.dcp,
            axes: &self.axes,
            device: self.device.as_deref(),
            engine: self.engine.as_deref(),
        }
    }
}

#[derive(Default, Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct GroupConfig {
    pub tier: String,
    pub queue: keel_router::queue::QueueQuota,
    pub running: ActiveQuota,
    /// Larger values get first claim to spare Decode capacity.
    pub priority: i32,
    pub max_queue_wait_ms: Option<u64>,
    pub prefill: PrefillConfig,
    pub decode: DecodeConfig,
    pub borrowing: BorrowingConfig,
}

impl GroupConfig {
    pub fn prefill_window(&self, pressure: keel_router::policy::HandoffPressure) -> u32 {
        pressure
            .free_slots
            .saturating_add(
                pressure
                    .decoders
                    .saturating_mul(self.decode.handoff_backlog_per_replica),
            )
            .saturating_sub(pressure.queued)
            .saturating_sub(pressure.unbound_prefills)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct QosConfig {
    pub selection: crate::SelectionConfig,
    /// Record every Nth proposal per tier. Zero retains counters only.
    pub trace_every: u64,
    /// The one-based array position is the worker's compact group ID.
    pub groups: Vec<GroupConfig>,
    pub max_active_prefills: Option<u32>,
    /// Prompt pages missing from the producer workspace, including gathered pages.
    pub max_admitted_kv_pages: Option<u32>,
    /// Projected remote prefix bytes per planning round. Zero allows local hits only.
    pub max_gather_bytes_per_round: Option<u64>,
    /// Enforce inter-tier Prefill share ratios and region partitioning across all groups.
    /// Setting this to false removes Prefill share barriers globally across every tier.
    pub prefill_share_barrier: bool,
    pub rebalance: RebalanceConfig,
}

impl Default for QosConfig {
    fn default() -> Self {
        Self {
            selection: crate::SelectionConfig::default(),
            trace_every: 0,
            groups: Vec::new(),
            max_active_prefills: None,
            max_admitted_kv_pages: None,
            max_gather_bytes_per_round: None,
            prefill_share_barrier: true,
            rebalance: RebalanceConfig::default(),
        }
    }
}

impl QosConfig {
    pub fn validate_queue(&self, config: &keel_router::RouterConfig) -> Result<(), String> {
        if config.queue_timeout.is_zero()
            && self.groups.iter().any(|g| g.borrowing.queue_on_failover)
        {
            return Err("queue_on_failover requires a positive queue timeout".into());
        }
        keel_router::queue::QueueQuota::validate_pool(self.groups.iter().map(|g| &g.queue), config)
    }

    pub fn validate(&self) -> Result<(), String> {
        self.selection.validate()?;
        if self.max_active_prefills == Some(0)
            || self.max_admitted_kv_pages == Some(0)
            || self.rebalance.min_prefill_replicas == 0
        {
            return Err("qos Prefill admission and reserve limits must be positive".into());
        }
        if self.groups.is_empty()
            && (self.max_active_prefills.is_some()
                || self.max_admitted_kv_pages.is_some()
                || self.trace_every > 0
                || self.max_gather_bytes_per_round.is_some()
                || !self.prefill_share_barrier)
        {
            return Err("Prefill limits require at least one QoS group".into());
        }
        if self.rebalance.enabled && self.groups.is_empty() {
            return Err("qos.rebalance.enabled requires configured groups".into());
        }
        let elastic = &self.rebalance.elastic;
        if !(1..=30_000).contains(&elastic.max_pause_ms)
            || !(1..=4096).contains(&elastic.max_parked_requests)
            || !(1..=1 << 48).contains(&elastic.max_parked_bytes)
            || elastic.min_progress_between_moves == 0
        {
            return Err("invalid elastic pause, parking or progress limit".into());
        }
        if elastic.enabled && self.rebalance.restart_on_pd_change {
            return Err("elastic P/D requires restart_on_pd_change = false".into());
        }
        if elastic.enabled && elastic.idle_backlog_ms >= elastic.min_prefill_backlog_ms {
            return Err("elastic idle_backlog_ms must be below min_prefill_backlog_ms".into());
        }
        if elastic.enabled && elastic.min_prefill_backlog_ms.checked_mul(1000).is_none() {
            return Err("elastic backlog exceeds the microsecond work counter".into());
        }
        for tier in elastic
            .idle_decode_order
            .iter()
            .chain(&elastic.protect_order)
        {
            if self.group(tier).is_none() {
                return Err(format!("unknown elastic tier {tier:?}"));
            }
        }
        let mut protected = HashSet::new();
        if elastic.protect_order.iter().any(|t| !protected.insert(t)) {
            return Err("duplicate tier in elastic protect_order".into());
        }
        self.validate_running()?;
        let mut tiers = HashSet::new();
        let mut priorities = HashSet::new();
        for g in &self.groups {
            g.queue.validate()?;

            if g.tier.trim().is_empty() || g.tier.trim() != g.tier || !tiers.insert(&g.tier) {
                return Err(format!("invalid or duplicate qos tier {:?}", g.tier));
            }
            if self.groups.len() > 1 && !priorities.insert(g.priority) {
                return Err(format!(
                    "duplicate qos tier priority {} for {:?}: multiple tiers must have strictly distinct priorities",
                    g.priority, g.tier
                ));
            }
            if g.prefill.share == 0 {
                return Err(format!("Prefill share must be positive for {}", g.tier));
            }
            let normal = g.decode.preempt_batch;
            if let Some(share) = &g.decode.share_slots {
                if share.tier == g.tier || self.group(&share.tier).is_none() {
                    return Err(format!("invalid Decode guest tier for {}", g.tier));
                }
                if share.reserve == 0
                    || share.max_slots == 0
                    || share.max_slots > normal.saturating_sub(share.reserve)
                {
                    return Err(format!(
                        "Decode share_slots for {} needs positive reserve and max_slots fitting preempt_batch",
                        g.tier
                    ));
                }
                if g.borrowing.allow_lend {
                    return Err(format!(
                        "Decode share_slots requires borrowing.allow_lend = false for {}",
                        g.tier
                    ));
                }
            }
            if g.decode
                .pd_lend_below_batch
                .is_some_and(|n| n == 0 || n > normal)
            {
                return Err(format!("invalid pd_lend_below_batch for {}", g.tier));
            }
            let peak = g.decode.effective_queue_batch();
            if g.decode.return_batch == Some(0)
                || normal == 0
                || peak < normal
                || g.decode.return_batch.is_some_and(|rb| rb > normal)
                || g.decode.target_tps == Some(0)
                || g.decode
                    .min_tps
                    .is_some_and(|min| min == 0 || g.decode.target_tps.is_none_or(|t| min > t))
            {
                return Err(format!(
                    "invalid qos Decode capacity or TPS bounds for {}",
                    g.tier
                ));
            }
            let valid_names = |names: &[String]| {
                let mut seen = HashSet::new();
                names
                    .iter()
                    .all(|n| !n.is_empty() && n.trim() == n && seen.insert(n))
            };
            if g.max_queue_wait_ms
                .is_some_and(|t| t == 0 || t <= g.decode.degrade_after_ms)
                || !(1..=100).contains(&g.borrowing.borrow_at_percent)
                || g.borrowing.return_below_percent > g.borrowing.borrow_at_percent
                || (g.borrowing.borrow_at_percent < 100
                    && g.borrowing.return_below_percent == g.borrowing.borrow_at_percent)
                || !valid_names(&g.borrowing.overflow_nodes)
                || !valid_names(&g.borrowing.borrow_from)
                || !valid_names(&g.borrowing.preempt_order)
                || g.borrowing
                    .borrow_from
                    .iter()
                    .any(|name| name == &g.tier || self.group(name).is_none())
                || (g.borrowing.queue_on_failover
                    && (!self.rebalance.enabled
                        || !g.borrowing.allow_borrow
                        || g.borrowing.max_borrowed_replicas == Some(0)))
            {
                return Err(format!(
                    "invalid QoS borrowing thresholds, donor set or failover for {}",
                    g.tier
                ));
            }
            for entry in &g.borrowing.preempt_order {
                let selector = PreemptSelector::parse(entry, self)?;
                match selector {
                    PreemptSelector::Tier(name) | PreemptSelector::TierSlot { tier: name, .. } => {
                        if name == g.tier {
                            return Err(format!(
                                "qos tier {} cannot preempt itself in preempt_order",
                                g.tier
                            ));
                        }
                        if self
                            .group(name)
                            .is_some_and(|target| target.priority >= g.priority)
                        {
                            return Err(format!(
                                "qos tier {} cannot preempt equal-or-higher priority tier {} in preempt_order",
                                g.tier, name
                            ));
                        }
                    }
                    PreemptSelector::NodeSlot { .. }
                    | PreemptSelector::NodeEndpoint { .. }
                    | PreemptSelector::Replica(_) => {}
                }
            }
            let mut buckets = HashSet::new();
            for p in &g.decode.profiles {
                if !p.selector().valid()
                    || p.max_context_tokens == 0
                    || p.preempt_batch == 0
                    || p.queue_batch.is_some_and(|peak| peak < p.preempt_batch)
                    || (!p.curve.is_empty() && g.decode.target_tps.is_none())
                    || p.curve.iter().any(|[n, tps]| *n == 0 || *tps == 0)
                    || p.curve
                        .windows(2)
                        .any(|w| w[0][0] >= w[1][0] || w[0][1] < w[1][1])
                    || !buckets.insert((p.selector(), p.spec_width, p.max_context_tokens))
                {
                    return Err(format!(
                        "invalid or duplicate qos capacity profile for {}",
                        g.tier
                    ));
                }
            }
        }
        Ok(())
    }

    pub fn group(&self, tier: &str) -> Option<&GroupConfig> {
        self.groups.iter().find(|g| g.tier == tier)
    }

    pub fn budget(&self, tier: &str) -> Option<GroupBudget> {
        let (idx, g) = self
            .groups
            .iter()
            .enumerate()
            .find(|(_, g)| g.tier == tier)?;
        Some(GroupBudget {
            id: u32::try_from(idx + 1).ok()?,
            share: g.prefill.share,
        })
    }
}
