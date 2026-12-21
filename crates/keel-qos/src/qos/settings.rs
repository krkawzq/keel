//! Independent Prefill, Decode and replica sharing controls.
use super::CapacityProfile;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PrefillConfig {
    pub share: u32,
}

impl Default for PrefillConfig {
    fn default() -> Self {
        Self { share: 1 }
    }
}

/// Per-decoder permission to serve one additional request tier.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SlotSharing {
    pub tier: String,
    pub reserve: u32,
    pub max_slots: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DecodeConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub share_slots: Option<SlotSharing>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pd_lend_below_batch: Option<u32>,
    /// Normal per-replica Decode batch ceiling.
    pub preempt_batch: u32,
    /// Expanded ceiling when extra replicas are unavailable.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub queue_batch: Option<u32>,
    /// Optional per-replica hysteresis ceiling for returning a borrowed replica.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub return_batch: Option<u32>,
    pub target_tps: Option<u32>,
    pub min_tps: Option<u32>,
    pub profiles: Vec<CapacityProfile>,
    /// Remote requests allowed ahead of free Decode slots per serving decoder.
    pub handoff_backlog_per_replica: u32,
    /// Hold the target concurrency until the oldest queued request reaches this age.
    pub degrade_after_ms: u64,
}

impl DecodeConfig {
    pub fn effective_queue_batch(&self) -> u32 {
        self.queue_batch.unwrap_or(self.preempt_batch)
    }
}

impl Default for DecodeConfig {
    fn default() -> Self {
        Self {
            pd_lend_below_batch: None,
            share_slots: None,
            preempt_batch: 16,
            queue_batch: None,
            return_batch: None,
            target_tps: None,
            min_tps: None,
            profiles: Vec::new(),
            handoff_backlog_per_replica: 1,
            degrade_after_ms: 0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct BorrowingConfig {
    pub min_replicas: u32,
    /// Concurrent non-home decoders per compatible domain.
    pub max_borrowed_replicas: Option<u32>,
    #[serde(default)]
    pub accept_idle_prefill: bool,
    pub allow_borrow: bool,
    pub allow_lend: bool,
    /// Empty lists leave that dimension unrestricted. A tier list excludes P donors.
    pub borrow_from: Vec<String>,
    /// Ordered preemption preference list (highest preference first).
    /// Supports tier selectors (`"standard"`), explicit tier slots (`"standard:1"`),
    /// explicit node slots/endpoints (`"node-w1:1"`, `"node-w1:d1"`), and `"replica:<id>"`.
    /// All selectors respect the serving tier floor and replica locks.
    #[serde(default)]
    pub preempt_order: Vec<String>,
    pub overflow_nodes: Vec<String>,
    /// Trigger an idle loan early, then avoid returning it into a hot base pool.
    pub borrow_at_percent: u32,
    pub return_below_percent: u32,
    pub return_hold_ms: u64,
    /// Allow bounded queueing when no serving D exists but an eligible donor can take over.
    pub queue_on_failover: bool,
}

impl Default for BorrowingConfig {
    fn default() -> Self {
        Self {
            min_replicas: 1,
            max_borrowed_replicas: None,
            accept_idle_prefill: false,
            allow_borrow: true,
            allow_lend: true,
            borrow_from: Vec::new(),
            preempt_order: Vec::new(),
            overflow_nodes: Vec::new(),
            borrow_at_percent: 100,
            return_below_percent: 100,
            return_hold_ms: 0,
            queue_on_failover: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RebalanceConfig {
    /// Allow automatic whole-replica moves. Static limits apply independently.
    pub enabled: bool,
    #[serde(default)]
    pub elastic: ElasticPdConfig,
    pub pd_balance: bool,
    pub min_prefill_replicas: u32,
    pub backlog_us: u64,
    pub switch_cost_us: u64,
    pub sustain_ms: u64,
    pub cooldown_ms: u64,
    /// In-place Decode tier moves inherit the role timings when unset.
    pub tier_sustain_ms: Option<u64>,
    pub tier_cooldown_ms: Option<u64>,
    pub restart_on_pd_change: bool,
}

impl Default for RebalanceConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            elastic: Default::default(),
            pd_balance: true,
            min_prefill_replicas: 1,
            backlog_us: 100_000,
            switch_cost_us: 1_000,
            sustain_ms: 2_000,
            cooldown_ms: 30_000,
            tier_sustain_ms: None,
            tier_cooldown_ms: None,
            restart_on_pd_change: false,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ElasticMode {
    Off,
    #[default]
    Observe,
    Enforce,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ElasticPdConfig {
    pub enabled: bool,
    pub mode: ElasticMode,
    pub idle_decode_order: Vec<String>,
    pub protect_order: Vec<String>,
    pub max_decode_to_prefill: u32,
    pub max_pause_ms: u64,
    pub max_parked_requests: u32,
    pub max_parked_bytes: u64,
    pub min_progress_between_moves: u32,
    pub min_prefill_backlog_ms: u64,
    pub idle_backlog_ms: u64,
    pub idle_hold_ms: u64,
    pub min_loan_ms: u64,
    pub return_cooldown_ms: u64,
}

impl Default for ElasticPdConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            mode: ElasticMode::Observe,
            idle_decode_order: Vec::new(),
            protect_order: Vec::new(),
            max_decode_to_prefill: 1,
            max_pause_ms: 15_000,
            max_parked_requests: 32,
            max_parked_bytes: 1 << 30,
            min_progress_between_moves: 16,
            min_prefill_backlog_ms: 500,
            idle_backlog_ms: 50,
            idle_hold_ms: 60_000,
            min_loan_ms: 120_000,
            return_cooldown_ms: 180_000,
        }
    }
}

impl RebalanceConfig {
    pub fn elastic_mode(&self) -> ElasticMode {
        if self.enabled && self.pd_balance && self.elastic.enabled {
            self.elastic.mode
        } else {
            ElasticMode::Off
        }
    }
}
