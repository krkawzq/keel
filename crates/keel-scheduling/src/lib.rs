//! Rust-side contracts shared by the global router and replica-local batch policy.
//! Only a worker translates these settings into executable engine steps.
pub mod cost;
pub use cost::PrefillCost;

/// Telemetry only: bucket ready cursors for the Link load histogram.
/// Cursor buckets never constrain placement, pricing or batch membership.
pub fn deep_context(position: u64) -> Option<bool> {
    match position {
        0..=32_768 => Some(false),
        131_073.. => Some(true),
        _ => None,
    }
}

pub mod allocation;
pub mod kv;
pub mod matching;
pub mod metrics;
pub mod prefix;
pub mod regions;
pub mod service;
pub mod speculative;
pub mod turns;
use keel_engine_protocol::{Capabilities, ExecMode};
use serde::{Deserialize, Serialize};
pub use speculative::{SpecSchedule, validate_spec_widths};
/// Role of a registered inference replica.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ReplicaRole {
    /// Member of the shared Prefill pool.
    Prefill,
    /// Member of a `TierId`-scoped Decode replica group.
    Decode,
    /// A single workspace can serve an entire request, or either side of a remote handoff.
    Hybrid,
}

impl ReplicaRole {
    /// Every active sequence needs a private slot while exporting state.
    pub fn reserves_handoff_per_sequence(self, capture_frontier: bool) -> bool {
        self == Self::Prefill || (self == Self::Hybrid && capture_frontier)
    }

    pub fn supported_by(self, caps: &Capabilities) -> bool {
        (!self.can_prefill() || caps.supports_mode(ExecMode::Prefill))
            && (!self.can_decode() || caps.supports_mode(ExecMode::Decode))
    }

    pub fn can_prefill(self) -> bool {
        matches!(self, Self::Prefill | Self::Hybrid)
    }

    pub fn can_decode(self) -> bool {
        matches!(self, Self::Decode | Self::Hybrid)
    }
}

/// Optional limits relative to the policy prepared by the backend.
/// Disabling pipelining or mixed steps never enables an unprepared mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct BatchTuning {
    pub prefill_chunk: Option<u32>,
    pub max_batch_members: Option<u32>,
    pub disable_mixed: bool,
    pub disable_lookahead: bool,
}

/// Scheduling targets shared by placement and step assembly.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PrefillAssemblyConfig {
    pub cost_exponent: f64,
    pub planning_horizon_steps: u32,
    pub min_chunk_tokens: u32,
    pub max_concurrent_prefills: u32,
}

impl Default for PrefillAssemblyConfig {
    fn default() -> Self {
        Self {
            cost_exponent: 0.5,
            planning_horizon_steps: 4,
            min_chunk_tokens: 0,
            max_concurrent_prefills: 0,
        }
    }
}

impl PrefillAssemblyConfig {
    pub fn validate(&self) -> Result<(), String> {
        if !(-1.0..=1.0).contains(&self.cost_exponent)
            || !(1..=64).contains(&self.planning_horizon_steps)
        {
            return Err(
                "prefill cost_exponent must be in [-1,1] and planning_horizon_steps in [1,64]"
                    .into(),
            );
        }
        Ok(())
    }
}

/// Placement supplies the calibrated cost curve and any hard member constraints.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct PrefillRequestDirective {
    pub group: Option<GroupBudget>,
    pub min_chunk_tokens: Option<u32>,
    pub max_chunk_tokens: Option<u32>,
    pub handoff_lead_steps: u32,
    pub cost: PrefillCost,
    /// Calibration already applied to the curve. Zero denotes the nominal rate.
    pub cost_permille: u32,
    pub prefill_setup_us: u32,
}
impl PrefillRequestDirective {
    pub fn chunk_limit(self) -> u32 {
        self.max_chunk_tokens.filter(|&n| n > 0).unwrap_or(u32::MAX)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GroupBudget {
    pub id: u32,
    pub share: u32,
}

/// Cumulative counters local to a worker. Repeated samples are idempotent.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GroupUsage {
    pub id: u32,
    pub submitted: u64,
    pub submitted_ns: u64,
    pub completed: u64,
    pub aborted: u64,
}
pub mod placement;
