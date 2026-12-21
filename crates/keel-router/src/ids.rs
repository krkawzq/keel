//! Core identifiers and transferable descriptors used across the cluster router.

use keel_engine_protocol::{KindId, SamplingParams};
use keel_link::ProcName;
use keel_protocol::Envelope;
use serde::{Deserialize, Serialize};

/// Unique identifier for a participating node (Node Master / Host Worker).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct NodeId(pub u32);

/// Monotonic process incarnation identifier used to fence stale nodes and heartbeats.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(transparent)]
pub struct IncarnationId(pub u64);

/// Unique identifier for a registered Prefill or Decode replica.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(transparent)]
pub struct ReplicaId(pub u32);

/// Speed/SLA group identifier. Determines which Decode replica group serves a request.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize)]
#[serde(transparent)]
pub struct TierId(pub String);

impl TierId {
    pub fn new(name: impl Into<String>) -> Self {
        Self(name.into())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Cluster-wide unique request identifier allocated at Gateway ingress.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ReqId(pub u64);

/// Cluster-wide physical KV region identifier mapped 1:1 with `keel_pages::RegionId`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct RegionId(pub u32);

/// Cluster-wide eviction pool identifier mapped 1:1 with `keel_pages::PoolId`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct PoolId(pub u32);

/// Cluster-wide active lease identifier issued by `ClusterCache`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct LeaseId(pub u64);

/// Cluster-wide lightweight prefix pin identifier issued by `ClusterCache`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct PinId(pub u64);

/// Cluster-wide cache transfer ticket identifier (load or eviction migration).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct TicketId(pub u64);

pub use keel_pages::PageKey;

/// Logical billing salt identifier (128-bit).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct BillSalt(pub u128);

/// A body-provided ID is untrusted unless the reporting policy opts in.
/// Invalid IDs never silently become the default shared partition.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BillingIdentity {
    #[default]
    Missing,
    Explicit(BillSalt),
    Body(BillSalt),
    Invalid,
    InvalidBody,
}

/// The authoritative namespace for physical prefix matching.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PhysicalNamespace {
    #[default]
    Request,
    Shared,
}

/// Independent hints for physical keys and optional reporting keys.
/// The receiving router validates both against its current configuration.
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeyHints {
    pub physical: PhysicalNamespace,
    pub usage: Vec<u8>,
}

/// Physical slot reference `(region, index)` valid across all ranks of `region`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SlotRef {
    pub span: Option<keel_pages::pool::Span>,
    pub region: RegionId,
    pub index: u32,
}

pub use keel_scheduling::{PrefillAssemblyConfig, PrefillRequestDirective, ReplicaRole};

/// Ordered KV cache hierarchy tier from fastest/closest (L1 GPU) to deepest (L3 Storage).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum CacheTier {
    /// L1 GPU workspace (replica-local HBM).
    GpuWorkspace,
    /// L2 node-local warm persistent Host RAM pool.
    HostLocal,
    /// L2 cluster-wide pooled Host RAM.
    HostPool,
    /// L3 persistent storage pool, chained in ascending `priority` order (0 = highest priority).
    Storage { priority: u16 },
}

impl CacheTier {
    /// Returns `true` for persistent tiers (`HostLocal`, `HostPool`, `Storage`).
    pub const fn is_persistent(self) -> bool {
        !matches!(self, Self::GpuWorkspace)
    }
}

/// Physical persistence scope of a registered storage volume or KV region.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StorageScope {
    /// Node-local volatile or local disk storage (evacuated on node drain when within `max_tier`).
    #[default]
    Local,
    /// Cluster-shared storage (e.g. CFS/GPFS/Lustre) that remains accessible across node replacement.
    Shared,
}

/// Authoritative node lifecycle state owned by the cluster router.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NodeLifecycle {
    Starting,
    #[default]
    Active,
    Cordoned,
    Draining,
    Paused,
    Stopping,
    Stopped,
    Failed,
    Deregistered,
}

/// Destination pool selection strategy for selective-tier KV evacuation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MigrationTargetPolicy {
    /// Prefer same-tier shared pool on surviving nodes, else fall back across `HostPool`, `Storage(0)`, ...
    #[default]
    AutoFallback,
    /// Evacuate strictly into surviving regions at the specified persistent tier.
    ExplicitTier(CacheTier),
}

/// Destination publication and source retention for an explicit cache operation.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MigrationMode {
    Copy,
    Move,
    #[default]
    Evacuate,
}

/// Selectors intersect within the source node. Byte limits apply to payload
/// submitted by this task and exclude unrelated demand loads and reclaim.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct KvMigrationSpec {
    pub mode: MigrationMode,
    pub source_region: Option<RegionId>,
    pub source_replica: Option<ReplicaId>,
    pub source_pool: Option<PoolId>,
    pub target_node: Option<NodeId>,
    pub target_pool: Option<PoolId>,
    pub max_in_flight_bytes: Option<u64>,
    pub max_batch_bytes: Option<u64>,
    pub bandwidth_bytes_per_sec: Option<u64>,
    /// Migrate all regions with `tier <= max_tier`; `None` skips KV migration.
    pub max_tier: Option<CacheTier>,
    pub target_policy: MigrationTargetPolicy,
    pub skip_shared_storage: bool,
    pub max_in_flight_batches: usize,
    pub max_slots_per_batch: u32,
}

impl Default for KvMigrationSpec {
    fn default() -> Self {
        Self {
            mode: MigrationMode::Evacuate,
            source_region: None,
            source_replica: None,
            source_pool: None,
            target_node: None,
            target_pool: None,
            max_in_flight_bytes: None,
            max_batch_bytes: None,
            bandwidth_bytes_per_sec: None,
            max_tier: Some(CacheTier::HostPool),
            target_policy: MigrationTargetPolicy::AutoFallback,
            skip_shared_storage: true,
            max_in_flight_batches: 4,
            max_slots_per_batch: 64,
        }
    }
}

/// Serializable KV evacuation progress snapshot exposed via Admin RPCs.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvMigrationProgress {
    pub mode: MigrationMode,
    pub target_node: Option<NodeId>,
    pub target_pool: Option<PoolId>,
    pub cancelled: bool,
    pub blocked_reason: Option<String>,
    pub bytes_known: bool,
    pub bytes_scheduled: u64,
    pub bytes_completed: u64,
    pub in_flight_bytes: u64,
    pub elapsed_ms: u64,
    pub already_present: u64,
    pub skipped_unsupported: u64,
    pub active: bool,
    pub max_tier: Option<CacheTier>,
    pub target_policy: MigrationTargetPolicy,
    pub regions_total: u32,
    pub regions_done: u32,
    pub moves_scheduled: u64,
    pub moves_completed: u64,
    pub moves_failed: u64,
    pub dropped_dedup: u64,
    pub skipped_pinned: u64,
    pub skipped_no_target: u64,
    pub in_flight_batches: usize,
}

/// GPU device inventory reported by a managed node daemon during `NODE_HELLO`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuInfo {
    pub ordinal: u32,
    pub device_id: String,
    pub name: String,
    pub vram_bytes: u64,
}

/// Storage volume advertised by a managed node daemon during `NODE_HELLO`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StorageVolumeSpec {
    pub path: String,
    pub priority: u16,
    pub scope: StorageScope,
    pub max_bytes: u64,
}

/// Model-agnostic hardware inventory reported by a managed node daemon during `NODE_HELLO`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HardwareInventory {
    pub gpus: Vec<GpuInfo>,
    pub cpu_cores: u32,
    pub host_mem_bytes: u64,
    pub host_kv_budget_bytes: u64,
    pub storage_volumes: Vec<StorageVolumeSpec>,
    pub rdma_nics: Vec<String>,
    /// Namespaced attributes explicitly advertised by the deployment to its assigner.
    pub extensions: std::collections::BTreeMap<String, String>,
    pub has_preprocess_cap: bool,
}

/// Assigned inference replica specification pushed to a managed node daemon.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AssignedReplicaSpec {
    pub role: ReplicaRole,
    pub tier: Option<TierId>,
    pub execution: crate::MemberAssignment,
    pub ep_name: String,
    pub extra_config_json: String,
}

/// Assigned storage tier volume pushed to a managed node daemon.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AssignedStorageSpec {
    pub path: String,
    pub priority: u16,
    pub scope: StorageScope,
    pub max_bytes: u64,
}

/// Assigned Host preprocessing worker specification pushed to a managed node daemon.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AssignedPreprocessSpec {
    pub ep_name: String,
    pub chunk_cache_bytes: u64,
    pub stash_bytes: u64,
    pub extra_config_json: String,
}

/// Model-agnostic full workload assignment pushed from Router to a managed node daemon.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct NodeAssignment {
    /// Local output queues are independent of the shared model contract.
    pub max_outbound_pending_frames: Option<usize>,
    pub max_outbound_pending_bytes: Option<usize>,
    pub generation: u64,
    pub replicas: Vec<AssignedReplicaSpec>,
    pub host_local_slots: u32,
    pub host_local_bytes: u64,
    pub host_pool_slots: u32,
    pub host_pool_bytes: u64,
    /// Aggregate node host-local Frontier Group byte budget (`0` disables).
    #[serde(default)]
    pub host_local_frontier_bytes: u64,
    /// Aggregate node host-pool Frontier Group byte budget (`0` disables).
    #[serde(default)]
    pub host_pool_frontier_bytes: u64,
    pub handoff_staging_slots: u32,
    pub storages: Vec<AssignedStorageSpec>,
    pub preprocess: Option<AssignedPreprocessSpec>,
    pub model_config_json: String,
}

pub use keel_scheduling::prefix::CacheDomain;

/// Reference to a compressed media blob staged in a `PreprocessWorker`'s `MediaStash`.
/// Deferred decoding keeps queued requests small until Prefill dispatch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaBlobRef {
    /// `keel-link` process name of the worker holding the compressed media bytes.
    pub worker_proc: ProcName,
    /// `keel-link` endpoint name of the `PreprocessWorker` (empty falls back to default config).
    #[serde(default)]
    pub worker_ep: String,
    /// Optional `keel-link` dial address (`tcp:ip:port` / `unix:path`) of `worker_proc` for
    /// cross-process direct media fetching.
    #[serde(default)]
    pub worker_link_addr: Option<String>,
    /// Worker-local blob handle.
    pub blob_id: u64,
    /// Content digest (`keel_media::MediaId`).
    pub media_id: [u8; 16],
    /// Compressed byte size (used for queue memory accounting).
    pub compressed_bytes: u64,
    /// Target decoded dimensions `(width, height)` and grid `(grid_h, grid_w)`.
    pub target_width: u32,
    pub target_height: u32,
    pub grid_h: u16,
    pub grid_w: u16,
}

/// Token span covered by one media item in the tokenized prompt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaSpanInput {
    pub start_token: u32,
    pub end_token: u32,
    pub media_id: [u8; 16],
}

/// Gateway return address for streaming encoded response chunks directly from Decode Node Master.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct IngressReturn {
    pub proc_name: ProcName,
    pub ep_id: u64,
    /// Optional `keel-link` dial address (`tcp:ip:port` / `unix:path`) of the Gateway process
    /// so remote Decode nodes can establish a direct link before opening `RESPONSE_STREAM`.
    #[serde(default)]
    pub link_addr: Option<String>,
}

/// Seed for additional complete blocks in a model-selected key space.
/// For a prompt shorter than one block, previous is the chain seed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct UsageContinuation {
    pub previous: PageKey,
    pub block_tokens: u32,
}

/// Compact prompt and cache usage counters forwarded to Decode Node Master for response usage fields.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptUsage {
    pub prompt_tokens: u32,
    pub cached_tokens: u32,
    /// Longest eligible hit in the scheduler snapshot.
    pub best_candidate_tokens: u32,
    pub physical_hit_pages: u32,
    pub history_tokens: Option<u32>,
    /// Return complete continuation keys to the request owner.
    pub continuation: Option<UsageContinuation>,
}

/// Immutable wire bytes and their locally validated placement requirements.
/// Replacing the bytes rebuilds the summary, including after deserialization.
#[derive(Debug, Clone, Serialize)]
#[serde(transparent)]
pub struct EngineExtra {
    bytes: Vec<u8>,
    #[serde(skip)]
    pub(crate) requirements: Option<keel_engine_protocol::generation::GenerationRequirements>,
}

impl From<Vec<u8>> for EngineExtra {
    fn from(bytes: Vec<u8>) -> Self {
        let requirements = keel_engine_protocol::generation::GenerationOptions::decode(&bytes)
            .ok()
            .map(|options| options.requirements());
        Self {
            bytes,
            requirements,
        }
    }
}

impl Default for EngineExtra {
    fn default() -> Self {
        Vec::new().into()
    }
}

impl<'de> Deserialize<'de> for EngineExtra {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Vec::deserialize(deserializer).map(Self::from)
    }
}

impl std::ops::Deref for EngineExtra {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.bytes
    }
}

impl EngineExtra {
    pub fn has_constraint(&self) -> bool {
        self.requirements
            .as_ref()
            .is_some_and(|r| r.has_constraint())
    }

    pub fn has_compiled_constraint(&self) -> bool {
        self.requirements
            .as_ref()
            .is_some_and(|r| r.has_compiled_constraint())
    }

    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }
}

/// Lightweight, fully preprocessed job submitted by Gateway to `keel-router` before Prefill queueing.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PreprocessedJob {
    pub trace_id: u128,
    pub tokenizer_id: Option<String>,
    /// Namespace of page_keys, independent of model eligibility.
    pub cache_domain: Option<CacheDomain>,
    pub req_id: ReqId,
    pub model_id: String,
    pub tier: TierId,
    pub priority: i32,
    pub tenant: Vec<u8>,
    pub billing: BillingIdentity,
    #[serde(with = "crate::packed::tokens")]
    pub tokens: Vec<u32>,
    #[serde(with = "crate::packed::keys")]
    pub page_keys: Vec<PageKey>,
    /// Optional policy-owned keys produced on the preprocessing worker.
    /// The router consumes them before forwarding the job to a replica.
    #[serde(with = "crate::packed::keys")]
    pub usage_keys: Vec<PageKey>,
    pub usage_seed: Option<PageKey>,
    /// The worker used an empty physical tenant but preserved the original
    /// identity for the router to authorize or correct a stale hint.
    pub shared_page_keys: bool,
    pub media_spans: Vec<MediaSpanInput>,
    pub media_blobs: Vec<MediaBlobRef>,
    pub sampling: SamplingParams,
    pub max_new_tokens: u32,
    pub stop_strings: Vec<String>,
    pub stream: bool,
    pub include_usage: bool,
    pub logprobs: Option<u8>,
    pub envelope: Envelope,
    /// Portable generation options resolved against session-specific schema IDs.
    pub engine_extra: EngineExtra,
    /// Opaque model-defined bytes for instantiating `OutputParser` on the Decode Node Master.
    pub output_init: Vec<u8>,
    /// Opaque model-defined metadata inspected by model-specific `RouterPolicy`.
    pub policy_meta: Vec<u8>,
    /// Direct return endpoint on Gateway for Decode Node Master response streaming.
    pub ingress: IngressReturn,
}

impl PreprocessedJob {
    /// Finalize the physical key namespace before queue lookup. A worker
    /// may have used a stale sharing hint from another router incarnation.
    pub fn resolve_page_keys(&mut self, shared: bool) -> Result<(), keel_protocol::ApiError> {
        let prepared_shared = std::mem::take(&mut self.shared_page_keys);
        if self.tenant.is_empty() {
            return Ok(());
        }
        if shared {
            self.tenant = Vec::new();
        }
        if self.page_keys.is_empty() || shared == prepared_shared {
            return Ok(());
        }
        self.derive_page_keys()
    }
    pub fn derive_page_keys(&mut self) -> Result<(), keel_protocol::ApiError> {
        let domain = self
            .cache_domain
            .as_ref()
            .filter(|d| d.page_tokens > 0)
            .ok_or_else(|| {
                keel_protocol::ApiError::bad_request(
                    "missing_cache_domain",
                    "changing the physical namespace requires a known page size",
                )
            })?;
        let mut keys = std::mem::take(&mut self.page_keys);
        self.keys_for(domain, &mut keys);
        self.page_keys = keys;
        Ok(())
    }

    pub(crate) fn keys_for(&self, domain: &CacheDomain, keys: &mut Vec<PageKey>) {
        use keel_scheduling::prefix::{KeySalt, MediaInput, page_keys};
        let media: Vec<_> = self
            .media_spans
            .iter()
            .map(|m| MediaInput {
                span: (m.start_token, m.end_token),
                digest: m.media_id,
            })
            .collect();
        page_keys(
            &KeySalt::new(domain, &self.tenant),
            &self.tokens,
            &media,
            keys,
        );
    }

    pub fn compatible(&self, replica: &crate::ReplicaState) -> bool {
        self.model_id == replica.model_id()
            && self
                .cache_domain
                .as_ref()
                .is_none_or(|d| d == &replica.domain)
    }

    /// Queue admission charge. Remote compressed media and disposable
    /// accounting keys use independent memory budgets.
    pub fn approx_bytes(&self) -> usize {
        let strings = |values: &[String]| {
            std::mem::size_of_val(values) + values.iter().map(String::len).sum::<usize>()
        };
        let optional = |v: &Option<String>| v.as_ref().map_or(0, String::len);
        self.tokens.capacity() * std::mem::size_of::<u32>()
            + self.page_keys.capacity() * std::mem::size_of::<PageKey>()
            + self.engine_extra.len()
            + self.output_init.len()
            + self.policy_meta.len()
            + self.tenant.len()
            + strings(&self.stop_strings)
            + strings(self.envelope.include.as_deref().unwrap_or_default())
            + optional(&self.envelope.anthropic_version)
            + optional(&self.envelope.anthropic_beta)
            + optional(&self.envelope.reasoning_summary)
            + optional(&self.envelope.thinking_display)
            + self.ingress.proc_name.len()
            + optional(&self.ingress.link_addr)
            + self.cache_domain.as_ref().map_or(0, |d| {
                std::mem::size_of_val(d.kinds.as_slice())
                    + d.kinds.iter().map(|k| k.0.len()).sum::<usize>()
            })
            + self.sampling.stop_token_ids.len() * std::mem::size_of::<u32>()
            + std::mem::size_of_val(self.media_spans.as_slice())
            + std::mem::size_of_val(self.media_blobs.as_slice())
            + self
                .media_blobs
                .iter()
                .map(|m| m.worker_proc.len() + m.worker_ep.len() + optional(&m.worker_link_addr))
                .sum::<usize>()
            + self.model_id.len()
            + self.tier.as_str().len()
            + std::mem::size_of::<Self>()
    }
}

/// Cross-node transferable Prefill handoff descriptor sent from P -> Router -> D.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HandoffDesc {
    pub req_id: ReqId,
    pub prefill_node: NodeId,
    pub prefill_replica: ReplicaId,
    pub prefill_lease: LeaseId,
    pub first_token: u32,
    /// Optional encoded `KLP1` logprob payload for `first_token` when `logprobs` is requested.
    pub first_token_logprob: Option<Vec<u8>>,
    /// Number of full prompt pages already sealed into global `ClusterCache`.
    pub sealed_pages: u32,
    /// Unsealed tail page slots (one per `EveryPage` kind) holding partial last page KV.
    pub tail_pages: Vec<(KindId, SlotRef)>,
    /// Handoff / Boundary state slots (e.g. SWA/recurrent state) produced at end of Prefill.
    pub state_slots: Vec<(KindId, SlotRef)>,
    pub prompt_usage: PromptUsage,
}

/// One physical KV copy instruction referencing cluster-global `RegionId`s.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlotCopy {
    pub anchor: keel_scheduling::kv::LogicalAnchor,
    pub kind: KindId,
    pub src_node: NodeId,
    pub src: SlotRef,
    pub dst: SlotRef,
}

/// Serialized geometry part describing one contiguous slice per slot (`base + slot * stride, len`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PartWire {
    pub base: u64,
    pub stride: u64,
    pub len: u64,
}

/// Serialized `RegionDesc` and slot geometry exported by a Node Master's `keel-transport::Fabric`
/// for lazy remote RDMA import on peer nodes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegionExport {
    #[serde(default)]
    pub mapping_generation: u64,
    pub incarnation: u64,
    pub generation: u32,
    pub region: RegionId,
    pub node: NodeId,
    pub kind: KindId,
    pub rank: u32,
    pub slots: u32,
    pub parts: Vec<PartWire>,
    /// Encoded model partition and directed transfer capabilities.
    pub sharding: Vec<u8>,
    /// Opaque serialized `keel_transport::RegionDesc::to_bytes()` bytes.
    pub transport_desc: Vec<u8>,
}

/// Encoded response chunk streamed directly from Decode Node Master to Gateway.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EncodedChunk {
    pub seq: u64,
    pub payload: Vec<u8>,
    pub is_final: bool,
    /// Exact visible text tokens, zero for control frames, None for unaligned output.
    pub output_tokens: Option<u32>,
    /// Cumulative generated tokens at this frame, including non-text output.
    pub generated_tokens: u32,
    /// Includes terminal SSE errors delivered after a successful HTTP header.
    pub failed: bool,
}

/// Stream header sent when Decode Node Master opens `RESPONSE_STREAM` to Gateway.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResponseHead {
    pub req_id: ReqId,
    pub status_code: u16,
    pub content_type: String,
    pub is_stream: bool,
}

/// Boundary snapshot reservation parameters mirroring `keel-pages` periodic/final snapshots.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoundaryGrant {
    pub every: u32,
    pub last: bool,
    pub max_full: u32,
}

impl BoundaryGrant {
    pub fn slots(self, prefix: u32, pages: u32) -> u32 {
        let end = pages.min(self.max_full);
        let periodic = end
            .checked_div(self.every)
            .unwrap_or(0)
            .saturating_sub(prefix.checked_div(self.every).unwrap_or(0));
        periodic + u32::from(self.last && periodic < end.saturating_sub(prefix))
    }
}

#[cfg(test)]
mod tests {
    use super::EngineExtra;
    use keel_engine_protocol::{
        GenerationCapabilities, StdTokenFilter, generation::GenerationOptions,
    };

    #[test]
    fn engine_extra_rebuilds_validated_limits_from_wire_bytes() {
        let bytes = GenerationOptions {
            filter: Some(StdTokenFilter {
                banned_ids: vec![1, 3],
                logit_biases: vec![(9, 0.5), (2, -1.0)],
            }),
            ..Default::default()
        }
        .encode()
        .unwrap();
        let encoded = postcard::to_stdvec(&bytes).unwrap();
        let extra: EngineExtra = postcard::from_bytes(&encoded).unwrap();
        assert_eq!(postcard::to_stdvec(&extra).unwrap(), encoded);
        let requirements = extra.requirements.as_ref().unwrap();
        let mut caps = GenerationCapabilities {
            supports_token_filter: true,
            supports_penalties: false,
            supports_min_p: false,
            supports_control_gate: false,
            supports_constraints: vec![],
            max_top_logprobs: 0,
            exact_resume: false,
            rng_algo: String::new(),
        };
        assert!(requirements.check_capabilities(&caps, 9).is_err());
        requirements.check_capabilities(&caps, 10).unwrap();
        caps.supports_token_filter = false;
        assert!(requirements.check_capabilities(&caps, 10).is_err());
        let mut malformed = extra.into_bytes();
        malformed.push(1);
        assert!(EngineExtra::from(malformed).requirements.is_none());
    }
}
