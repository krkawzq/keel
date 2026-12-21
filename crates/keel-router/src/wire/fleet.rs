//! Operator-facing placement and registration facts. Transport descriptors and
//! runtime template bodies must stay private to the participating processes.
use super::*;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClusterSummary {
    pub status: AdminClusterStatusReply,
    pub fleet: FleetStatus,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FleetStatus {
    pub hosts: Vec<HostStatus>,
    pub placements: Vec<PlacementStatus>,
    pub regions: Vec<RegionStatus>,
    pub frontiers: Vec<FrontierStatus>,
    pub policy: Option<TierPolicyStatus>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HostStatus {
    pub node: NodeId,
    pub heartbeat_age_ms: u64,
    pub cpu_cores: Option<u32>,
    pub host_bytes: u64,
    pub host_kv_budget_bytes: Option<u64>,
    pub gpu_names: Vec<String>,
    pub gpu_bytes: Vec<u64>,
    pub rdma_nics: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlacementStatus {
    pub replica: ReplicaId,
    pub workspace: PoolId,
    pub target_tier: Option<TierId>,
    pub pending_reason: Option<String>,
    pub managed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegionStatus {
    pub node: NodeId,
    pub region: RegionId,
    pub tier: CacheTier,
    pub scope: StorageScope,
    pub kind: KindId,
    pub name: Option<String>,
    pub slots: u32,
    pub exports: usize,
    pub draining: bool,
    pub shares: Vec<RegionShare>,
    /// Logical bytes covered by fixed slot parts across the exported ranks.
    pub slot_bytes: Option<u64>,
    pub arena_capacity_bytes: Option<u64>,
    pub arena_reserved_bytes: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegionShare {
    pub pool: PoolId,
    pub used: Option<u32>,
    pub free: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrontierStatus {
    pub node: NodeId,
    pub tier: CacheTier,
    pub regions: Vec<RegionId>,
    pub groups: u32,
    pub free_groups: Option<u32>,
    pub writable: bool,
    pub allocated_bytes: u64,
    pub group_bytes: u64,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TierPolicyStatus {
    pub enabled: bool,
    pub pd_balance: bool,
    pub min_prefill_replicas: u32,
    pub tier_sustain_ms: u64,
    pub tier_cooldown_ms: u64,
    pub max_active_prefills: Option<u32>,
    pub max_admitted_kv_pages: Option<u32>,
    #[serde(default = "default_true")]
    pub prefill_share_barrier: bool,
    pub groups: Vec<TierRule>,
    #[serde(default)]
    pub elastic: ElasticStatus,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TierRule {
    pub tier: String,
    pub priority: i32,
    pub prefill_share: u32,
    pub max_requests: Option<u32>,
    pub min_replicas: u32,
    pub allow_borrow: bool,
    pub allow_lend: bool,
    pub max_borrowed_replicas: Option<u32>,
    pub preempt_order: Vec<String>,
    pub borrow_from: Vec<String>,
    pub overflow_nodes: Vec<String>,
    pub borrow_at_percent: u32,
    pub return_below_percent: u32,
    pub return_hold_ms: u64,
    pub preempt_batch: u32,
    pub queue_batch: u32,
    pub return_batch: Option<u32>,
    pub degrade_after_ms: u64,
    #[serde(default)]
    pub pd_lend_below_batch: Option<u32>,
    #[serde(default)]
    pub accept_idle_prefill: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ElasticStatus {
    pub mode: String,
    pub idle_decode_order: Vec<String>,
    pub protect_order: Vec<String>,
    pub pools: Vec<ElasticPoolStatus>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ElasticPoolStatus {
    pub members: Vec<ReplicaId>,
    pub occupied_slots: std::collections::BTreeMap<usize, ReplicaId>,
    pub loans: Vec<ElasticLoanStatus>,
    pub pending: Option<ReplicaId>,
    pub last_elastic_decision: String,
    pub candidate: Option<ReplicaId>,
    pub projected_slot: Option<usize>,
    pub veto_reasons: Vec<String>,
    pub last_return_ms: Option<u64>,
    pub last_loan_ack_ms: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ElasticLoanStatus {
    pub replica: ReplicaId,
    pub home_role: ReplicaRole,
    pub home_tier: Option<TierId>,
    pub tier: Option<TierId>,
    pub lent_at_ms: u64,
}
