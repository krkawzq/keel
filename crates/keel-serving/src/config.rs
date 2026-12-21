//! Shared deployment schemas and validation.
mod assignment;
mod groups;
mod node;
mod size;
pub use super::management::ManagementConfig;
pub use assignment::{
    AssignedModelConfig, AssignedPreprocessExtra, AssignedReplicaExtra, TemplateAssigner,
};
use assignment::{SelectedRoleKind, parse_role_hint_kind};
pub use groups::{GroupConfig, MemberConfig};
pub use node::{
    FileLifetime, NodeConfig, NodeHardwareConfig, NodeIdentityConfig, NodeLifecycleConfig,
    NodeStorageConfig, TerminationMode,
};
pub use size::ByteSize;
use std::{
    collections::{BTreeMap, HashMap},
    fs,
    path::{Path, PathBuf},
    time::Duration,
};

use keel_router::{
    CacheTier, HardwareInventory, KvMigrationSpec, LeadStepHandoffPolicy, MigrationTargetPolicy,
    PrefillAssemblyConfig, RouterConfig, StorageScope,
};
pub use keel_runtime::affinity::{AffinityMode, CpuAffinityConfig, CpuAffinityOverrides};
use serde::{Deserialize, Deserializer, Serialize, Serializer, de};

/// Typed deployment options occupy the same TOML and assignment JSON sections
/// as their common settings. Keep local hardware options out of assignments.
pub trait Profile: Clone + std::fmt::Debug + Default + Send + Sync + 'static {
    const MODEL_ID: &'static str;
    const PAGE_TOKENS: u32 = 64;

    /// Host-only backends can opt out of CUDA device slicing on all launch paths.
    fn uses_cuda(_model: &Self::ModelOptions) -> bool {
        true
    }

    /// Stable cache-history namespace, independent of operator-supplied model aliases.
    const NAMESPACE: &'static str = Self::MODEL_ID;
    /// Minimum byte budget required for one fixed host Frontier Group across `tp`
    /// ranks when validating non-mock serving configs. Returns `None` to defer
    /// sizing validation to engine capabilities at node startup.
    fn min_frontier_group_bytes(_tp: u32) -> Option<u64> {
        None
    }
    /// Serialized model keys editable for future workload assignments. Each key
    /// must remain present even for default and null values, and must not
    /// overlap a common configuration or assignment field.
    const ASSIGNMENT_OPTIONS: &'static [&'static str] = &[];
    type ModelOptions: Options;
    type ReplicaOptions: Options;
    type Hardware: Options;
    fn describe(_local: &Self::Hardware, _inventory: &mut HardwareInventory) {}
}

pub trait Options:
    Clone
    + std::fmt::Debug
    + Default
    + PartialEq
    + Serialize
    + de::DeserializeOwned
    + Send
    + Sync
    + 'static
{
}
impl<T> Options for T where
    T: Clone
        + std::fmt::Debug
        + Default
        + PartialEq
        + Serialize
        + de::DeserializeOwned
        + Send
        + Sync
        + 'static
{
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Empty {}
pub use keel_router::tier::{
    format_cache_tier, format_migration_target_policy, parse_cache_tier,
    parse_migration_target_policy, parse_required_cache_tier,
};

/// Validates an optional expected idle GPU utilization ratio in `[0.0, 1.0]`.
/// `None` inherits from a broader scope (or disables at the root), `Some(0.0)`
/// explicitly disables keepalive, and `(0.0, 1.0]` sets the target ratio of
/// peak GPU power while idle.
pub fn validate_idle_gpu_utilization(label: &str, value: Option<f64>) -> Result<(), String> {
    if let Some(v) = value
        && (!v.is_finite() || !(0.0..=1.0).contains(&v))
    {
        return Err(format!(
            "{label} must be a finite number in [0.0, 1.0] (got {v})"
        ));
    }
    Ok(())
}

fn deserialize_idle_gpu_utilization<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<f64>, D::Error> {
    let value = Option::<f64>::deserialize(deserializer)?;
    validate_idle_gpu_utilization("idle_gpu_utilization", value).map_err(de::Error::custom)?;
    Ok(value)
}

/// Resolves the effective expected idle GPU utilization ratio using
/// `node hardware > role template > cluster model` precedence.
/// `Some(0.0)` explicitly disables keepalive; returns `Some(v)` only when `v > 0.0`.
pub fn resolve_idle_gpu_utilization(
    hardware: Option<f64>,
    role: Option<f64>,
    model: Option<f64>,
) -> Option<f64> {
    hardware.or(role).or(model).filter(|&v| v > 0.0)
}

/// Parses a storage persistence scope (`"local"` or `"shared"`).
pub fn parse_storage_scope(raw: &str) -> Result<StorageScope, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "local" => Ok(StorageScope::Local),
        "shared" => Ok(StorageScope::Shared),
        other => Err(format!(
            "unknown storage scope '{other}' (expected local or shared)"
        )),
    }
}

mod serde_opt_cache_tier {
    use super::*;

    pub fn serialize<S: Serializer>(
        tier: &Option<CacheTier>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&format_cache_tier(*tier))
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<CacheTier>, D::Error> {
        let raw = Option::<String>::deserialize(deserializer)?;
        match raw {
            None => Ok(None),
            Some(s) => parse_cache_tier(&s).map_err(de::Error::custom),
        }
    }
}

mod serde_migration_target_policy {
    use super::*;
    use std::fmt;

    pub fn serialize<S: Serializer>(
        policy: &MigrationTargetPolicy,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&format_migration_target_policy(*policy))
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<MigrationTargetPolicy, D::Error> {
        struct PolicyVisitor;

        impl<'de> de::Visitor<'de> for PolicyVisitor {
            type Value = MigrationTargetPolicy;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(
                    "\"auto_fallback\", \"explicit:<tier>\", or table { explicit_tier = \"<tier>\" }",
                )
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                parse_migration_target_policy(v).map_err(E::custom)
            }

            fn visit_map<A: de::MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut explicit: Option<String> = None;
                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "explicit_tier" | "explicit" => {
                            explicit = Some(map.next_value()?);
                        }
                        other => {
                            return Err(de::Error::unknown_field(
                                other,
                                &["explicit_tier", "explicit"],
                            ));
                        }
                    }
                }
                let tier_str = explicit.ok_or_else(|| de::Error::missing_field("explicit_tier"))?;
                let tier = parse_required_cache_tier(&tier_str).map_err(de::Error::custom)?;
                Ok(MigrationTargetPolicy::ExplicitTier(tier))
            }
        }

        deserializer.deserialize_any(PolicyVisitor)
    }
}

// ---------------------------------------------------------------------------
// TOML Config Schemas: MasterConfig<D>, NodeConfig<D>, GatewayConfig<D>
// ---------------------------------------------------------------------------

/// Cluster control-plane settings for `master.toml` (`[cluster]`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct MasterClusterConfig {
    /// Require a program reference even when all preprocessing runs remotely.
    pub require_compiled_constraints: bool,
    pub proc_name: String,
    pub link_session_timeout_secs: std::num::NonZeroU32,
    pub link_listen: String,
    pub link_advertise: Option<String>,
    pub router_ep: String,
    pub admin_bind: String,
    /// Separate GET-only HTTP listener. Disabled unless explicitly bound.
    pub webui_bind: Option<std::net::SocketAddr>,
    pub transport_addr: Option<String>,
    pub enable_rdma: bool,
    pub rdma_nics: Vec<String>,
    pub worker_threads: usize,
    pub drain_timeout_secs: u64,
}

impl Default for MasterClusterConfig {
    fn default() -> Self {
        Self {
            require_compiled_constraints: false,
            proc_name: "master".into(),
            link_session_timeout_secs: std::num::NonZeroU32::new(15).unwrap(),
            link_listen: "tcp:0.0.0.0:19000".into(),
            link_advertise: None,
            router_ep: "router".into(),
            admin_bind: "127.0.0.1:19080".into(),
            webui_bind: None,
            transport_addr: None,
            enable_rdma: false,
            rdma_nics: Vec::new(),
            worker_threads: 4,
            drain_timeout_secs: 300,
        }
    }
}

/// Shared between the embedded gateway, standalone gateways and assigned preprocess workers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ChunkCacheConfig {
    pub sync: keel_gateway::chunk::ChunkSyncConfig,
    pub max_staging_bytes: ByteSize,
    pub max_inflight_bytes: ByteSize,
    pub max_peer_inflight_bytes: ByteSize,
    pub max_gather_bytes: ByteSize,
    pub max_gather_chunks: usize,
    pub max_spill_bytes: ByteSize,
    pub max_pending_report_bytes: ByteSize,
    pub min_remote_gather_bytes: usize,
}

impl Default for ChunkCacheConfig {
    fn default() -> Self {
        let limits = keel_tokenize::RemoteCacheLimits::default();
        Self {
            sync: Default::default(),
            max_staging_bytes: ByteSize(limits.max_staging_bytes),
            max_inflight_bytes: ByteSize(limits.max_inflight_bytes),
            max_peer_inflight_bytes: ByteSize(limits.max_peer_inflight_bytes),
            max_gather_bytes: ByteSize(limits.max_gather_bytes),
            max_gather_chunks: limits.max_gather_chunks,
            max_spill_bytes: ByteSize(limits.max_spill_bytes),
            max_pending_report_bytes: ByteSize(limits.max_pending_report_bytes as u64),
            min_remote_gather_bytes: keel_tokenize::DEFAULT_MIN_REMOTE_GATHER_BYTES,
        }
    }
}

impl ChunkCacheConfig {
    pub fn configure(
        self,
        store: keel_tokenize::SharedChunkStore,
    ) -> keel_tokenize::SharedChunkStore {
        store
            .with_min_remote_gather_bytes(self.min_remote_gather_bytes)
            .with_limits(self.remote_limits())
    }

    pub fn remote_limits(self) -> keel_tokenize::RemoteCacheLimits {
        keel_tokenize::RemoteCacheLimits {
            max_staging_bytes: self.max_staging_bytes.0,
            max_inflight_bytes: self.max_inflight_bytes.0,
            max_peer_inflight_bytes: self.max_peer_inflight_bytes.0,
            max_gather_bytes: self.max_gather_bytes.0,
            max_gather_chunks: self.max_gather_chunks,
            max_spill_bytes: self.max_spill_bytes.0,
            max_pending_report_bytes: self.max_pending_report_bytes.0 as usize,
        }
    }
}

/// Embedded or standalone Gateway settings (`[gateway]`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct MasterGatewayConfig {
    pub trust_traceparent: bool,
    pub admission: keel_gateway::AdmissionConfig,
    pub chunk_cache: ChunkCacheConfig,
    pub enabled: bool,
    pub bind: String,
    pub gateway_id: u16,
    pub http_workers: Option<usize>,
    pub with_preprocess: bool,
    pub preprocess_ep: String,
    pub chunk_cache_bytes: ByteSize,
    pub chunk_fetch_timeout_ms: u64,
    pub stash_bytes: ByteSize,
    pub media_buffer_bytes: ByteSize,
    pub media_fetch_timeout_ms: u64,
    pub media_url_text_fallback: bool,
    pub media_max_images: Option<usize>,
    pub media_max_bytes: Option<usize>,
    pub default_tier: String,
}

impl MasterGatewayConfig {
    /// Default HTTP worker count when `[gateway].http_workers` is omitted.
    pub fn default_http_workers() -> usize {
        std::thread::available_parallelism()
            .map(|n| (n.get() / 2).clamp(2, 8))
            .unwrap_or(2)
    }

    /// Resolved HTTP worker count (`http_workers` if explicitly set, otherwise [`Self::default_http_workers`]).
    pub fn effective_http_workers(&self) -> usize {
        self.http_workers.unwrap_or_else(Self::default_http_workers)
    }
}

impl Default for MasterGatewayConfig {
    fn default() -> Self {
        Self {
            trust_traceparent: false,
            admission: Default::default(),
            chunk_cache: Default::default(),
            enabled: true,
            bind: "0.0.0.0:8080".into(),
            gateway_id: 1,
            http_workers: None,
            with_preprocess: true,
            preprocess_ep: "preprocess".into(),
            chunk_cache_bytes: ByteSize(256 << 20),
            chunk_fetch_timeout_ms: 50,
            stash_bytes: ByteSize(128 << 20),
            media_buffer_bytes: ByteSize(16 << 20),
            media_fetch_timeout_ms: 15_000,
            media_url_text_fallback: false,
            media_max_images: None,
            media_max_bytes: None,
            default_tier: "default".into(),
        }
    }
}

/// Shared model settings (`[model]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, bound = "")]
pub struct ModelConfig<D: Profile> {
    pub model_id: String,
    pub model_path: Option<PathBuf>,
    pub page_tokens: u32,
    #[serde(flatten)]
    pub backend: D::ModelOptions,
    pub startup_timeout_secs: u64,
    /// Expected idle GPU utilization ratio relative to peak power in `(0.0, 1.0]`
    /// (`0.0` or omitted disables in-process GPU keepalive).
    #[serde(default, deserialize_with = "deserialize_idle_gpu_utilization")]
    pub idle_gpu_utilization: Option<f64>,
    pub dry_run: bool,
    pub mock: bool,
}

impl<D: Profile> Default for ModelConfig<D> {
    fn default() -> Self {
        Self {
            model_id: D::MODEL_ID.into(),
            model_path: None,
            page_tokens: D::PAGE_TOKENS,
            backend: Default::default(),
            startup_timeout_secs: 600,
            idle_gpu_utilization: None,
            dry_run: false,
            mock: false,
        }
    }
}

/// TOML mirror of [`KvMigrationSpec`] (`[management.migration]`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct KvMigrationToml {
    #[serde(with = "serde_opt_cache_tier")]
    pub default_max_tier: Option<CacheTier>,
    #[serde(with = "serde_migration_target_policy")]
    pub target_policy: MigrationTargetPolicy,
    pub skip_shared_storage: bool,
    pub max_in_flight_batches: usize,
    pub max_slots_per_batch: u32,
    pub max_in_flight_bytes: Option<u64>,
    pub max_batch_bytes: Option<u64>,
    pub bandwidth_bytes_per_sec: Option<u64>,
}

impl Default for KvMigrationToml {
    fn default() -> Self {
        let d = KvMigrationSpec::default();
        Self {
            default_max_tier: d.max_tier,
            target_policy: d.target_policy,
            skip_shared_storage: d.skip_shared_storage,
            max_in_flight_batches: d.max_in_flight_batches,
            max_slots_per_batch: d.max_slots_per_batch,
            max_in_flight_bytes: d.max_in_flight_bytes,
            max_batch_bytes: d.max_batch_bytes,
            bandwidth_bytes_per_sec: d.bandwidth_bytes_per_sec,
        }
    }
}

impl KvMigrationToml {
    pub fn to_migration_spec(&self) -> KvMigrationSpec {
        KvMigrationSpec {
            max_tier: self.default_max_tier,
            target_policy: self.target_policy,
            skip_shared_storage: self.skip_shared_storage,
            max_in_flight_batches: self.max_in_flight_batches,
            max_slots_per_batch: self.max_slots_per_batch,
            max_in_flight_bytes: self.max_in_flight_bytes,
            max_batch_bytes: self.max_batch_bytes,
            bandwidth_bytes_per_sec: self.bandwidth_bytes_per_sec,
            ..Default::default()
        }
    }
}

/// Pressure-driven prefix discard is opt-in and requires a positive idle limit.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(
    rename_all = "snake_case",
    expecting = "router.reclaim_max_idle_secs must be \"disabled\" or a positive integer in seconds"
)]
pub enum ReclaimIdleLimit {
    #[default]
    Disabled,
    #[serde(untagged)]
    Seconds(std::num::NonZeroU64),
}

/// Router scheduling settings (`[router]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MasterRouterConfig {
    pub qos: super::qos::ServiceConfig,
    pub cost: keel_qos::cost::CostConfig,
    pub overlap_vision_gather: bool,
    pub queue_timeout_secs: u64,
    pub role_balance: keel_qos::balance::RoleBalanceConfig,
    pub min_gather_tokens: u32,
    pub min_frontier_branch_tokens: u32,
    pub handoff_select_lead_steps: u32,
    pub handoff_transfer_lead_steps: u32,
    pub reclaim_interval_ms: u64,
    /// Soft idle limit on prefix write-back.
    pub reclaim_max_idle_secs: ReclaimIdleLimit,
    pub max_inflight_reclaim_moves_per_pool: u32,
    pub max_prefill_queue_requests: usize,
    pub max_prefill_queue_bytes: usize,
    pub max_pinned_queue_pages: u64,
    pub queue_pin_ttl_secs: u64,
    pub reject_when_no_healthy_replicas: bool,
    /// Allow bounded waiting for a compatible decoder already restarting on a live node.
    pub queue_during_decode_recovery: bool,
    /// Minimum prompt page count before Prefill admission reserves only the first chunk
    /// and allocates remaining pages incrementally via `GROW_LEASE` (`0` disables).
    pub incremental_prefill_min_pages: u32,
    /// Optional thread count (including the router loop) for parallel read-only
    /// batch directory queries (`Some(0)` or `Some(1)` runs inline; `None` scales
    /// automatically with host CPUs). The router uses at most 64 threads.
    pub query_threads: Option<usize>,
    pub prefill: PrefillAssemblyConfig,
}

impl Default for MasterRouterConfig {
    fn default() -> Self {
        Self {
            qos: Default::default(),
            cost: keel_qos::cost::CostConfig::default(),
            overlap_vision_gather: true,
            queue_timeout_secs: 120,
            role_balance: keel_qos::balance::RoleBalanceConfig::default(),
            min_gather_tokens: 512,
            min_frontier_branch_tokens: 512,
            handoff_select_lead_steps: 2,
            handoff_transfer_lead_steps: 1,
            reclaim_interval_ms: 50,
            reclaim_max_idle_secs: ReclaimIdleLimit::Disabled,
            max_inflight_reclaim_moves_per_pool: RouterConfig::default()
                .max_inflight_reclaim_moves_per_pool,
            max_prefill_queue_requests: RouterConfig::default().max_prefill_queue_requests,
            max_prefill_queue_bytes: RouterConfig::default().max_prefill_queue_bytes,
            max_pinned_queue_pages: 16384,
            queue_pin_ttl_secs: 10,
            reject_when_no_healthy_replicas: true,
            queue_during_decode_recovery: false,
            incremental_prefill_min_pages: 512,
            query_threads: None,
            prefill: Default::default(),
        }
    }
}

impl MasterRouterConfig {
    pub(crate) fn validate_reclaim_window(&self) -> Result<(), String> {
        if self.max_inflight_reclaim_moves_per_pool == 0 {
            return Err("router.max_inflight_reclaim_moves_per_pool must be positive".into());
        }
        Ok(())
    }

    pub fn to_router_config(&self, management: &ManagementConfig) -> RouterConfig {
        RouterConfig {
            physical: self.qos.physical,
            overlap_vision_gather: self.overlap_vision_gather,
            queue_timeout: Duration::from_secs(self.queue_timeout_secs),
            reclaim_interval: Duration::from_millis(self.reclaim_interval_ms.max(1)),
            eviction: match self.reclaim_max_idle_secs {
                ReclaimIdleLimit::Disabled => None,
                ReclaimIdleLimit::Seconds(secs) => {
                    keel_router::EvictionFactory::idle(Duration::from_secs(secs.get()))
                }
            },
            max_inflight_reclaim_moves_per_pool: self.max_inflight_reclaim_moves_per_pool,
            heartbeat_timeout: (management.heartbeat_timeout_secs > 0)
                .then(|| Duration::from_secs(management.heartbeat_timeout_secs)),
            max_prefill_queue_requests: self.max_prefill_queue_requests,
            max_prefill_queue_bytes: self.max_prefill_queue_bytes,
            max_pinned_queue_pages: self.max_pinned_queue_pages,
            queue_pin_ttl: Duration::from_secs(self.queue_pin_ttl_secs),
            min_gather_tokens: self.min_gather_tokens,
            min_frontier_branch_tokens: self.min_frontier_branch_tokens,
            max_prefill_retries: management.recovery.max_prefill_retries,
            max_replica_crash_retries: management.recovery.max_replica_crash_retries,
            default_kv_migration: management.migration.to_migration_spec(),
            default_drain_timeout: Duration::from_secs(management.drain.timeout_secs),
            reject_when_no_healthy_replicas: self.reject_when_no_healthy_replicas,
            queue_during_decode_recovery: self.queue_during_decode_recovery,
            incremental_prefill_min_pages: self.incremental_prefill_min_pages,
            query_threads: self.query_threads.unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(|n| (n.get() / 8).clamp(2, 6))
                    .unwrap_or(2)
            }),
        }
    }

    pub fn to_handoff_lead(&self) -> Result<LeadStepHandoffPolicy, String> {
        if self.handoff_select_lead_steps < self.handoff_transfer_lead_steps {
            return Err(format!(
                "router.handoff_select_lead_steps ({}) must be >= router.handoff_transfer_lead_steps ({})",
                self.handoff_select_lead_steps, self.handoff_transfer_lead_steps
            ));
        }
        Ok(LeadStepHandoffPolicy::new(
            self.handoff_select_lead_steps,
            self.handoff_transfer_lead_steps,
        ))
    }
}

/// Role template controlling how a managed node materializes replicas, KV pools, and optional
/// local preprocessing (`[roles.prefill]`, `[roles.decode]`, `[roles.nodes.<name>]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, bound = "", deny_unknown_fields)]
pub struct RoleTemplateConfig<D: Profile> {
    pub role: Option<String>,
    pub parallelism: keel_router::Parallelism,
    pub replicas_per_node: u32,
    pub tier: String,
    /// Per-index home tiers for Decode and Hybrid replicas in this template.
    pub replica_tiers: Vec<String>,
    pub max_seqs: u32,
    pub max_batch_tokens: u32,
    pub available_kv_bytes: Option<ByteSize>,
    pub prefill_available_kv_bytes: Option<ByteSize>,
    pub decode_available_kv_bytes: Option<ByteSize>,
    pub kv_backing: String,
    pub gpu_direct_rdma: bool,
    /// Optional per-role override for expected idle GPU utilization ratio in `[0.0, 1.0]`
    /// (`None` inherits `model.idle_gpu_utilization`, `Some(0.0)` explicitly disables).
    #[serde(default, deserialize_with = "deserialize_idle_gpu_utilization")]
    pub idle_gpu_utilization: Option<f64>,
    pub no_draft: bool,
    pub spec_width: u16,
    /// Sorted inclusive batch-size bounds and speculative widths. Larger batches use Decode.
    pub adaptive_spec_widths: Vec<(usize, u16)>,
    #[serde(flatten)]
    pub backend: D::ReplicaOptions,
    pub prefill_chunk: u32,
    pub prefill_coalesce_ms: u32,
    pub max_prefill_late_rows: u32,
    pub lookahead: bool,
    pub enable_vision: bool,
    pub vision_batch: VisionBatchConfig,
    pub host_local_slots: u32,
    pub host_local_bytes: Option<ByteSize>,
    pub host_pool_slots: u32,
    pub host_pool_bytes: Option<ByteSize>,
    /// Node-wide host-local RAM budget for request frontiers (`0`/omitted disables).
    pub host_local_frontier_bytes: Option<ByteSize>,
    /// Node-wide host-pool RAM budget for request frontiers (`0`/omitted disables).
    pub host_pool_frontier_bytes: Option<ByteSize>,
    pub handoff_slots: u32,
    pub handoff_staging_slots: u32,
    pub with_preprocess: bool,
    pub chunk_cache_bytes: ByteSize,
    pub stash_bytes: ByteSize,
    pub max_outbound_pending_frames: usize,
    pub max_outbound_pending_bytes: ByteSize,
    pub attach_storages: bool,
}

impl<D: Profile> Default for RoleTemplateConfig<D> {
    fn default() -> Self {
        Self {
            role: None,
            parallelism: Default::default(),
            replicas_per_node: 1,
            tier: "default".into(),
            replica_tiers: Vec::new(),
            max_seqs: 16,
            max_batch_tokens: 4096,
            available_kv_bytes: None,
            prefill_available_kv_bytes: None,
            decode_available_kv_bytes: None,
            kv_backing: "auto".into(),
            gpu_direct_rdma: false,
            idle_gpu_utilization: None,
            no_draft: false,
            spec_width: 0,
            adaptive_spec_widths: Vec::new(),
            backend: Default::default(),
            prefill_chunk: 0,
            prefill_coalesce_ms: 2,
            max_prefill_late_rows: keel_engine::sched::DEFAULT_MAX_PREFILL_LATE_ROWS,
            lookahead: true,
            enable_vision: false,
            vision_batch: VisionBatchConfig::default(),
            host_local_slots: 0,
            host_local_bytes: None,
            host_pool_slots: 0,
            host_pool_bytes: None,
            host_local_frontier_bytes: None,
            host_pool_frontier_bytes: None,
            handoff_slots: 16,
            handoff_staging_slots: 0,
            with_preprocess: false,
            chunk_cache_bytes: ByteSize(256 << 20),
            stash_bytes: ByteSize(128 << 20),
            max_outbound_pending_frames: 256,
            max_outbound_pending_bytes: ByteSize(16 << 20),
            attach_storages: true,
        }
    }
}

/// Role templates and per-node overrides (`[roles]`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, bound = "", deny_unknown_fields)]
pub struct RolesConfig<D: Profile> {
    pub hybrid: Option<RoleTemplateConfig<D>>,
    pub prefill: Option<RoleTemplateConfig<D>>,
    pub decode: Option<RoleTemplateConfig<D>>,
    pub nodes: HashMap<String, RoleTemplateConfig<D>>,
    pub groups: Vec<GroupConfig<D>>,
}

/// History and OTLP destinations are local to the cluster master.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MasterObservability {
    #[serde(flatten)]
    pub recording: keel_observability::Config,
    pub history: keel_history::Options,
    pub clickhouse: Option<keel_history::ClickHouseConfig>,
    pub otlp_endpoint: Option<String>,
}

/// Root configuration loaded from `master.toml`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, bound = "")]
pub struct MasterConfig<D: Profile> {
    /// Local command and limits for the preprocessing worker.
    pub constraint_pool: Option<keel_preprocess::PoolConfig>,
    pub observability: MasterObservability,
    pub cluster: MasterClusterConfig,
    pub gateway: MasterGatewayConfig,
    pub model: ModelConfig<D>,
    pub router: MasterRouterConfig,
    pub management: ManagementConfig,
    pub hooks: Vec<crate::hooks::HookConfig>,
    pub roles: RolesConfig<D>,
    pub affinity: CpuAffinityConfig,
}

// Both wire and TOML models flatten the backend into their own fields.
fn validate_assignment_options<O: Options>(options: &O, keys: &[&str]) -> Result<(), String> {
    let as_object = |value: &O| match serde_json::to_value(value).map_err(|e| e.to_string())? {
        serde_json::Value::Object(map) => Ok(map),
        _ => Err("ModelOptions must serialize to a JSON object".to_owned()),
    };
    let defaults = as_object(&O::default())?;
    let current = as_object(options)?;
    // Derive reserved keys from the same serializers used by the launcher.
    #[derive(Clone, Debug, Default)]
    struct Common;
    impl Profile for Common {
        const MODEL_ID: &'static str = "";
        type ModelOptions = Empty;
        type Hardware = Empty;
        type ReplicaOptions = Empty;
    }
    let model =
        serde_json::to_value(ModelConfig::<Common>::default()).map_err(|e| e.to_string())?;
    let wire = serde_json::to_value(AssignedModelConfig::<Common>::default())
        .map_err(|e| e.to_string())?;
    for key in defaults.keys().chain(current.keys()) {
        if model.get(key).is_some() || wire.get(key).is_some() {
            return Err(format!(
                "ModelOptions conflicts with reserved field model.{key}"
            ));
        }
    }
    for (index, &key) in keys.iter().enumerate() {
        if keys[..index].contains(&key) {
            return Err(format!("duplicate ASSIGNMENT_OPTIONS key model.{key}"));
        }
        if key.is_empty() || !defaults.contains_key(key) || !current.contains_key(key) {
            return Err(format!(
                "ASSIGNMENT_OPTIONS key model.{key} must always serialize in ModelOptions, including defaults"
            ));
        }
    }
    Ok(())
}

impl<D: Profile> MasterConfig<D> {
    pub fn requires_compiled_constraints(&self) -> bool {
        self.cluster.require_compiled_constraints || self.constraint_pool.is_some()
    }

    pub fn from_toml_str(input: &str) -> Result<Self, String> {
        let cfg: Self = toml::from_str(input).map_err(|e| format!("parse master.toml: {e}"))?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let raw = fs::read_to_string(path)
            .map_err(|e| format!("read master config '{}': {e}", path.display()))?;
        Self::from_toml_str(&raw)
    }

    pub fn validate(&self) -> Result<(), String> {
        self.validate_for(keel_gateway::HttpConfig::default().max_concurrent_requests)
    }
    pub(crate) fn validate_for(&self, http_slots: usize) -> Result<(), String> {
        validate_assignment_options(&self.model.backend, D::ASSIGNMENT_OPTIONS)?;
        if let Some(pool) = &self.constraint_pool {
            pool.validate()?;
        } else if self.cluster.require_compiled_constraints
            && self.gateway.enabled
            && self.gateway.with_preprocess
        {
            return Err("embedded preprocessing requires [constraint_pool] when cluster.require_compiled_constraints is enabled".into());
        }
        let workers = if self.gateway.enabled {
            self.gateway.effective_http_workers()
        } else {
            self.gateway.http_workers.unwrap_or(1)
        };
        if workers == 0 || workers > usize::from(u16::MAX - self.gateway.gateway_id) + 1 {
            return Err("gateway.http_workers requires a positive count and a contiguous u16 gateway_id range".into());
        }
        self.affinity.validate()?;
        self.observability.recording.validate()?;
        self.observability.history.validate()?;
        if let Some(db) = &self.observability.clickhouse {
            db.validate()?;
        }
        if self.model.mock && self.model.dry_run {
            return Err("model.mock and model.dry_run are mutually exclusive".into());
        }
        if self.model.page_tokens == 0 || self.model.startup_timeout_secs == 0 {
            return Err("model.page_tokens and model.startup_timeout_secs must be positive".into());
        }
        let now = std::time::Instant::now();
        for (field, secs) in [
            (
                "model.startup_timeout_secs",
                self.model.startup_timeout_secs,
            ),
            (
                "cluster.drain_timeout_secs",
                self.cluster.drain_timeout_secs,
            ),
            ("router.queue_timeout_secs", self.router.queue_timeout_secs),
            ("router.queue_pin_ttl_secs", self.router.queue_pin_ttl_secs),
        ] {
            if now.checked_add(Duration::from_secs(secs)).is_none() {
                return Err(format!("{field} exceeds monotonic clock range"));
            }
        }
        validate_idle_gpu_utilization(
            "model.idle_gpu_utilization",
            self.model.idle_gpu_utilization,
        )?;
        let _ = self.router.to_handoff_lead()?;
        self.management.validate()?;
        crate::hooks::validate(&self.hooks)?;
        self.router.validate_reclaim_window()?;
        self.router.cost.validate()?;
        self.router.prefill.validate()?;
        self.router.role_balance.validate()?;
        let stash_bytes = if self.gateway.enabled && self.gateway.with_preprocess {
            self.gateway.stash_bytes.as_u64()
        } else {
            u64::MAX
        };
        self.gateway.admission.validate(http_slots, stash_bytes)?;
        let qos = &self.router.qos;
        qos.validate()?;
        qos.scheduling
            .validate_queue(&self.router.to_router_config(&self.management))?;
        if !qos.scheduling.groups.is_empty() {
            if self.router.role_balance.enabled {
                return Err("choose router.qos or router.role_balance, not both".into());
            }
            if let Some(tier) = self
                .gateway
                .admission
                .tiers()
                .find(|t| qos.scheduling.group(t).is_none())
            {
                return Err(format!(
                    "gateway.admission references unknown service tier {tier:?}"
                ));
            }
            if qos.scheduling.group(&self.gateway.default_tier).is_none() {
                return Err("gateway.default_tier must belong to router.qos.groups".into());
            }
        }
        self.roles
            .validate_groups(self.management.membership.allow_dynamic_join)?;
        for (label, tpl) in self
            .roles
            .prefill
            .iter()
            .map(|t| ("roles.prefill", t))
            .chain(self.roles.decode.iter().map(|t| ("roles.decode", t)))
            .chain(self.roles.hybrid.iter().map(|t| ("roles.hybrid", t)))
            .chain(self.roles.nodes.iter().map(|(k, t)| (k.as_str(), t)))
            .chain(
                self.roles
                    .groups
                    .iter()
                    .map(|g| (g.name.as_str(), &g.template)),
            )
        {
            validate_role_template(label, tpl, !self.model.mock)?;
            if tpl.prefill_available_kv_bytes.is_some() || tpl.decode_available_kv_bytes.is_some() {
                let (base, total) = self.roles.kv_budgets(tpl);
                if base == Some(0) || total == Some(0) || base > total {
                    return Err(format!(
                        "{label}: explicit elastic KV budgets require 0 < Prefill <= Decode"
                    ));
                }
            }
            if tpl.with_preprocess {
                self.gateway
                    .admission
                    .validate(http_slots, tpl.stash_bytes.as_u64())
                    .map_err(|e| format!("{label}: {e}"))?;
            }
            let decode = match label {
                "roles.prefill" => false,
                "roles.decode" | "roles.hybrid" => true,
                _ => tpl
                    .role
                    .as_deref()
                    .and_then(parse_role_hint_kind)
                    .is_some_and(|k| k != SelectedRoleKind::Prefill),
            };
            if !tpl.replica_tiers.is_empty()
                && (tpl.replica_tiers.len() != tpl.replicas_per_node as usize
                    || tpl.replica_tiers.iter().any(|t| t.trim().is_empty()))
            {
                return Err(format!("{label}.replica_tiers needs one tier per replica"));
            }
            if !qos.scheduling.groups.is_empty() {
                let tier = if tpl.tier.is_empty() {
                    &self.gateway.default_tier
                } else {
                    &tpl.tier
                };
                let single = (decode && tpl.replica_tiers.is_empty()).then_some(tier);
                for t in tpl.replica_tiers.iter().chain(single) {
                    if qos.scheduling.group(t).is_none() {
                        return Err(format!("{label}: undeclared QoS tier '{t}'"));
                    }
                }
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct VisionBatchConfig {
    pub target_images: usize,
    pub max_images: usize,
    pub max_pixels: u64,
    pub max_wait_rounds: u32,
    pub max_wait_ms: u64,
}

impl Default for VisionBatchConfig {
    fn default() -> Self {
        let p = keel_engine::VisionBatchPolicy::default();
        Self {
            target_images: p.target_images,
            max_images: p.max_images,
            max_pixels: p.max_pixels,
            max_wait_rounds: p.max_wait_rounds,
            max_wait_ms: p.max_wait_time.as_millis() as u64,
        }
    }
}

impl VisionBatchConfig {
    pub fn policy(self) -> Result<keel_engine::VisionBatchPolicy, String> {
        if self.target_images == 0 || self.max_images < self.target_images || self.max_pixels == 0 {
            return Err("invalid Vision image count or pixel budget".into());
        }
        Ok(keel_engine::VisionBatchPolicy {
            target_images: self.target_images,
            max_images: self.max_images,
            max_pixels: self.max_pixels,
            max_wait_rounds: self.max_wait_rounds,
            max_wait_time: Duration::from_millis(self.max_wait_ms),
        })
    }
}

fn validate_role_template<D: Profile>(
    label: &str,
    tpl: &RoleTemplateConfig<D>,
    enforce_static_frontier_min: bool,
) -> Result<(), String> {
    if !tpl.no_draft {
        keel_scheduling::validate_spec_widths(
            tpl.spec_width,
            &tpl.adaptive_spec_widths,
            tpl.max_batch_tokens,
        )
        .map_err(|e| format!("{label}: {e}"))?;
    }
    tpl.vision_batch.policy()?;
    validate_idle_gpu_utilization(
        &format!("{label}.idle_gpu_utilization"),
        tpl.idle_gpu_utilization,
    )?;
    if tpl.max_seqs == 0 || tpl.max_batch_tokens == 0 {
        return Err(format!(
            "{label}: max_seqs and max_batch_tokens must be positive"
        ));
    }
    tpl.parallelism
        .validate()
        .map_err(|e| format!("{label}: {e}"))?;
    if !(1..=65536).contains(&tpl.replicas_per_node) {
        return Err(format!("{label}: replicas_per_node must be in 1..=65536"));
    }
    if tpl.host_local_slots > 0 && tpl.host_local_bytes.is_some_and(|b| b.as_u64() > 0) {
        return Err(format!(
            "{label}: host_local_slots and host_local_bytes are mutually exclusive"
        ));
    }
    if tpl.host_pool_slots > 0 && tpl.host_pool_bytes.is_some_and(|b| b.as_u64() > 0) {
        return Err(format!(
            "{label}: host_pool_slots and host_pool_bytes are mutually exclusive"
        ));
    }
    if enforce_static_frontier_min
        && let Some(min_group_bytes) = D::min_frontier_group_bytes(tpl.parallelism.tp)
    {
        for (field, limit) in [
            ("host_local_frontier_bytes", tpl.host_local_frontier_bytes),
            ("host_pool_frontier_bytes", tpl.host_pool_frontier_bytes),
        ] {
            if let Some(bytes) = limit
                && bytes.as_u64() > 0
                && bytes.as_u64() < min_group_bytes
            {
                return Err(format!(
                    "{label}.{field} ({} B) must be 0 or at least one frontier group ({min_group_bytes} B for tp={})",
                    bytes.as_u64(),
                    tpl.parallelism.tp
                ));
            }
        }
    }
    if !matches!(
        tpl.kv_backing.trim().to_ascii_lowercase().as_str(),
        "auto" | "host" | "cuda"
    ) {
        return Err(format!(
            "{label}: invalid kv_backing '{}' (expected auto, host, or cuda)",
            tpl.kv_backing
        ));
    }
    if let Some(ref role) = tpl.role
        && !matches!(
            role.trim().to_ascii_lowercase().as_str(),
            "prefill" | "p" | "decode" | "d" | "both" | "pd" | "hybrid"
        )
    {
        return Err(format!(
            "{label}: invalid role '{role}' (expected prefill, decode, both, or hybrid)"
        ));
    }
    let role_kind = match label {
        "roles.prefill" => Some(SelectedRoleKind::Prefill),
        "roles.decode" => Some(SelectedRoleKind::Decode),
        "roles.hybrid" => Some(SelectedRoleKind::Hybrid),
        _ => tpl.role.as_deref().and_then(parse_role_hint_kind),
    };
    let frontier_enabled = tpl
        .host_local_frontier_bytes
        .is_some_and(|b| b.as_u64() > 0)
        || tpl.host_pool_frontier_bytes.is_some_and(|b| b.as_u64() > 0);
    let requires_handoff_per_seq = matches!(
        role_kind,
        Some(SelectedRoleKind::Prefill | SelectedRoleKind::Both)
    ) || (matches!(role_kind, Some(SelectedRoleKind::Hybrid))
        && frontier_enabled);
    if requires_handoff_per_seq && tpl.handoff_slots < tpl.max_seqs {
        return Err(format!(
            "{label}: handoff_slots ({}) must be >= max_seqs ({}) because each admitted prefill sequence reserves a private handoff slot until handoff/frontier completion",
            tpl.handoff_slots, tpl.max_seqs
        ));
    }
    Ok(())
}

/// Standalone Gateway cluster connection settings (`[cluster]` in `gateway.toml`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct GatewayClusterConfig {
    pub proc_name: String,
    pub master: String,
    pub router_ep: String,
    pub link_listen: Option<String>,
    pub link_advertise: Option<String>,
    pub transport_addr: Option<String>,
    pub enable_rdma: bool,
    pub rdma_nics: Vec<String>,
    pub worker_threads: usize,
    pub drain_timeout_secs: u64,
    pub fixed_preprocess: bool,
}

impl Default for GatewayClusterConfig {
    fn default() -> Self {
        Self {
            proc_name: "gateway".into(),
            master: "master@tcp:127.0.0.1:19000".into(),
            router_ep: "router".into(),
            link_listen: None,
            link_advertise: None,
            transport_addr: None,
            enable_rdma: false,
            rdma_nics: Vec::new(),
            worker_threads: 4,
            drain_timeout_secs: 30,
            fixed_preprocess: false,
        }
    }
}

/// Root configuration loaded from `gateway.toml` for a standalone stateless Gateway process.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, bound = "")]
pub struct GatewayConfig<D: Profile> {
    /// Local command and limits for the preprocessing worker.
    pub constraint_pool: Option<keel_preprocess::PoolConfig>,
    pub hooks: Vec<crate::hooks::HookConfig>,
    pub observability: keel_observability::Config,
    pub cluster: GatewayClusterConfig,
    pub gateway: MasterGatewayConfig,
    pub model: ModelConfig<D>,
    pub affinity: CpuAffinityConfig,
}

pub(crate) fn validate_drain_timeout(timeout: std::time::Duration) -> Result<(), String> {
    timeout
        .checked_add(std::time::Duration::from_secs(2))
        .and_then(|d| std::time::Instant::now().checked_add(d))
        .map(|_| ())
        .ok_or_else(|| "drain timeout exceeds monotonic clock range".to_owned())
}

impl<D: Profile> GatewayConfig<D> {
    pub fn from_toml_str(input: &str) -> Result<Self, String> {
        let cfg: Self = toml::from_str(input).map_err(|e| format!("parse gateway.toml: {e}"))?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<(), String> {
        self.affinity.validate()?;
        self.observability.validate()?;
        validate_drain_timeout(std::time::Duration::from_secs(
            self.cluster.drain_timeout_secs,
        ))?;
        crate::hooks::validate_role(&self.hooks, crate::hooks::ServiceRole::Gateway)?;
        if let Some(pool) = &self.constraint_pool {
            if !self.gateway.with_preprocess {
                return Err("[constraint_pool] requires gateway.with_preprocess".into());
            }
            pool.validate()?;
        }
        if self.cluster.fixed_preprocess && !self.gateway.with_preprocess {
            return Err("fixed_preprocess requires an embedded preprocessing worker".into());
        }
        self.gateway.admission.validate(
            keel_gateway::HttpConfig::default().max_concurrent_requests,
            if self.gateway.with_preprocess {
                self.gateway.stash_bytes.as_u64()
            } else {
                u64::MAX
            },
        )?;
        if self.model.mock && self.model.dry_run {
            return Err("model.mock and model.dry_run are mutually exclusive".into());
        }
        validate_idle_gpu_utilization(
            "model.idle_gpu_utilization",
            self.model.idle_gpu_utilization,
        )?;
        Ok(())
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let raw = fs::read_to_string(path)
            .map_err(|e| format!("read gateway config '{}': {e}", path.display()))?;
        Self::from_toml_str(&raw)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_discard_requires_a_positive_idle_limit() {
        for (input, enabled) in [
            ("", false),
            (r#"reclaim_max_idle_secs = "disabled""#, false),
            ("reclaim_max_idle_secs = 90", true),
        ] {
            let settings: MasterRouterConfig = toml::from_str(input).unwrap();
            let router = settings.to_router_config(&ManagementConfig::default());
            assert_eq!(router.eviction.is_some(), enabled);
        }
        let err = toml::from_str::<MasterRouterConfig>("reclaim_max_idle_secs = 0")
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("disabled") && err.contains("positive integer"),
            "{err}"
        );
    }

    #[test]
    fn assignment_options_are_stable_flattened_json_keys() {
        #[derive(Clone, Default, Debug, PartialEq, Serialize, Deserialize)]
        struct OptionsFixture {
            #[serde(rename = "capacity")]
            bytes: Option<u64>,
            #[serde(skip_serializing_if = "Option::is_none")]
            optional: Option<u32>,
        }
        let options = OptionsFixture {
            bytes: None,
            optional: Some(1),
        };
        validate_assignment_options(&options, &["capacity"]).unwrap();
        for keys in [&["capacity", "capacity"][..], &["bytes"], &["optional"]] {
            assert!(validate_assignment_options(&options, keys).is_err());
        }
        for field in ["mock", "model_path", "media_buffer_bytes"] {
            let options = BTreeMap::from([(field.to_string(), 1)]);
            assert!(
                validate_assignment_options(&options, &[])
                    .unwrap_err()
                    .contains(field)
            );
        }
    }

    #[test]
    fn default_http_workers_scales_within_bounds_and_respects_explicit_override() {
        let default_workers = MasterGatewayConfig::default_http_workers();
        assert!(
            (2..=8).contains(&default_workers),
            "default http_workers must clamp to 2..=8, got {default_workers}"
        );
        let mut gw = MasterGatewayConfig::default();
        assert_eq!(gw.http_workers, None);
        assert_eq!(gw.effective_http_workers(), default_workers);
        gw.http_workers = Some(1);
        assert_eq!(gw.effective_http_workers(), 1);
        gw.http_workers = Some(12);
        assert_eq!(gw.effective_http_workers(), 12);
    }
}
