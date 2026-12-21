//! Control-plane RPC and stream descriptors over `keel-link`.

pub use crate::chunk_wire::*;
pub use crate::runtime_tuning::*;
use std::collections::BTreeMap;
pub mod elastic;
pub mod fleet;
pub mod handoff;
pub use elastic::*;

use keel_engine_protocol::{Capabilities, KindId};
use keel_link::{Message, Method, ProcName, StreamKind};
use keel_protocol::ApiError;
use serde::{Deserialize, Serialize};

use crate::ids::{
    BillSalt, CacheTier, EncodedChunk, HandoffDesc, HardwareInventory, IncarnationId,
    KvMigrationProgress, LeaseId, NodeAssignment, NodeId, NodeLifecycle, PageKey, PoolId,
    PrefillAssemblyConfig, PrefillRequestDirective, PreprocessedJob, PromptUsage, RegionExport,
    RegionId, ReplicaId, ReplicaRole, ReqId, ResponseHead, SlotCopy, SlotRef, StorageScope,
    TicketId, TierId,
};

// ---------------------------------------------------------------------------
// Gateway <-> Router
// ---------------------------------------------------------------------------

/// Registered generations reserve bit 47 of the request ID. The upper
/// sixteen bits remain the deployment's gateway ID.
pub const REGISTERED_REQUEST: u64 = 1 << 47;
pub const REQUEST_BLOCK_BITS: u32 = 24;

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct GatewayClaim {
    pub gateway_id: u16,
    pub instance: u64,
    /// A retry of the same renewal must return the already issued block.
    pub previous: Option<u64>,
}

pub const CLAIM_GATEWAY: Method<GatewayClaim, Result<u64, ApiError>> =
    Method::new("router.claim_gateway", 1);

/// Request from Gateway asking Router to choose a Host `PreprocessWorker` for an incoming request.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocatePreprocessReq {
    pub tier: TierId,
    pub model_id: Option<String>,
    pub body_bytes: u64,
    pub has_media_hint: bool,
    pub affinity_key: Option<u64>,
    pub gateway_proc: ProcName,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocatePreprocessReply {
    pub worker_node: NodeId,
    pub worker_proc: ProcName,
    pub worker_ep: String,
    /// Optional `keel-link` dial address (`tcp:ip:port` / `unix:path`) of `worker_proc`.
    #[serde(default)]
    pub worker_link_addr: Option<String>,
}

/// Cluster health and cache compatibility snapshot queried by Gateways for readiness and
/// local preprocessing alignment.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClusterInfoReq {}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClusterInfoReply {
    pub local_routes: Vec<(String, TierId, bool)>,
    /// Key preparation hints forwarded by gateways to preprocessing workers.
    pub key_hints: crate::KeyHints,
    /// Compatible pairs of available Prefill and Decode resources per model and tier.
    pub routes: Vec<(String, TierId, crate::CacheDomain, bool)>,
    pub healthy_prefill_replicas: u32,
    pub healthy_decode_replicas: u32,
    pub healthy_preprocess_workers: u32,
    /// Registered `(model_id, CacheDomain)` pairs observed from healthy inference replicas.
    #[serde(default)]
    pub cache_domains: Vec<(String, crate::ids::CacheDomain)>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SubmitJobReply {
    pub req_id: ReqId,
    pub accepted: bool,
    pub queue_depth: u32,
    pub reject_error: Option<ApiError>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CancelJobMsg {
    pub req_id: ReqId,
}

/// Terminal failure notification sent from Router directly to Gateway when a job fails
/// before a Decode Node Master opens `RESPONSE_STREAM`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JobFailedMsg {
    pub req_id: ReqId,
    pub error: ApiError,
}

pub const LOCATE_PREPROCESS: Method<LocatePreprocessReq, LocatePreprocessReply> =
    Method::new("router.locate_preprocess", 1);

/// Best-effort avoidance for one retry or an overloaded gateway-local worker.
pub const LOCATE_PREPROCESS_AWAY: Method<(LocatePreprocessReq, ProcName), LocatePreprocessReply> =
    Method::new("router.locate_preprocess_away", 1);

pub const SUBMIT_JOB: Method<PreprocessedJob, SubmitJobReply> = Method::new("router.submit_job", 1);

pub const CANCEL_JOB: Message<CancelJobMsg> = Message::new("router.cancel_job", 1);

pub const JOB_FAILED: Message<JobFailedMsg> = Message::new("gateway.job_failed", 1);

pub const CLUSTER_INFO: Method<ClusterInfoReq, ClusterInfoReply> =
    Method::new("router.cluster_info", 1);

// ---------------------------------------------------------------------------
// Decode Node Master -> Gateway (direct response stream, bypassing Router)
// ---------------------------------------------------------------------------

pub const RESPONSE_STREAM: StreamKind<ResponseHead, EncodedChunk> =
    StreamKind::new("gateway.response_stream", 1);

// ---------------------------------------------------------------------------
// Node Master <-> Router: Registration, Heartbeat, and Pooling
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreprocessWorkerInfo {
    pub ep_name: String,
    pub models: Vec<String>,
    pub cpu_cores: u32,
    pub stash_capacity_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrontierPoolRegistration {
    /// Target host tier (`CacheTier::HostLocal` or `CacheTier::HostPool`;
    /// `GpuWorkspace` and `Storage` are rejected).
    pub tier: CacheTier,
    pub domain: crate::ids::CacheDomain,
    /// Published rounded fixed Frontier Group capacity.
    pub groups: u32,
    /// Aligned bytes per fixed Frontier Group across all ranks.
    pub group_bytes: u64,
    /// Published actual allocated host bytes (`groups * group_bytes`).
    pub actual_bytes: u64,
    /// Requested byte budget before rounding.
    pub requested_bytes: u64,
    /// Lockstep `(KindId, is_tail)` regions exported by this arena.
    pub kinds: Vec<KindId>,
    pub exports: Vec<RegionExport>,
    #[serde(default)]
    pub scope: StorageScope,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostPoolRegistration {
    pub tier: CacheTier,
    pub domain: crate::ids::CacheDomain,
    pub slots_per_kind: Vec<(KindId, u32)>,
    pub exports: Vec<RegionExport>,
    /// Optional independent `HostHandoffStaging` slots on this node (outside LRU pools).
    #[serde(default)]
    pub handoff_staging_slots: u32,
    /// Exports for the node's `HostHandoffStaging` regions (matching `EveryPage` and `Handoff` kinds).
    #[serde(default)]
    pub staging_exports: Vec<RegionExport>,
    /// Physical persistence scope of this pool's backing storage.
    #[serde(default)]
    pub scope: StorageScope,
}

// Named fields preserve optional receipt members and internally tagged execution
// variants inside the positional Link envelope.
pub(crate) mod named {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    pub fn serialize<S: Serializer, T: Serialize>(v: &T, s: S) -> Result<S::Ok, S::Error> {
        if s.is_human_readable() {
            return v.serialize(s);
        }
        let bytes = rmp_serde::to_vec_named(v).map_err(serde::ser::Error::custom)?;
        s.serialize_bytes(&bytes)
    }
    pub fn deserialize<'de, D: Deserializer<'de>, T: serde::de::DeserializeOwned>(
        d: D,
    ) -> Result<T, D::Error> {
        if d.is_human_readable() {
            return T::deserialize(d);
        }
        let bytes = Vec::<u8>::deserialize(d)?;
        rmp_serde::from_slice(&bytes).map_err(serde::de::Error::custom)
    }
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeRegistration {
    pub role: ReplicaRole,
    pub tier: Option<TierId>,
    pub ep_name: String,
    #[serde(with = "named")]
    pub receipt: keel_engine_protocol::Registration,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[expect(
    clippy::large_enum_variant,
    reason = "Cold registration messages keep the public typed payloads inline"
)]
pub enum ReplicaRegistration {
    Private(NativeRegistration),
    Leased(NativeRegistration),
    Managed(ManagedRegistration),
}
impl ReplicaRegistration {
    pub fn managed(&self) -> Option<&ManagedRegistration> {
        if let Self::Managed(r) = self {
            Some(r)
        } else {
            None
        }
    }
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManagedRegistration {
    #[serde(with = "named")]
    pub receipt: Option<keel_engine_protocol::Registration>,
    pub role: ReplicaRole,
    pub tier: Option<TierId>,
    pub ep_name: String,
    #[serde(with = "named")]
    pub capabilities: Capabilities,
    pub slots_per_kind: Vec<u32>,
    pub exports: Vec<RegionExport>,
    #[serde(default)]
    pub base_slots_per_kind: Vec<u32>,
    #[serde(default)]
    pub active_slots_per_kind: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegisterNodeReq {
    pub proc_name: ProcName,
    pub control_ep: String,
    /// Optional `keel-link` dial address (`tcp:ip:port` / `unix:path`) advertised by this node
    /// so peers (Gateways and other Nodes) can dial it directly.
    #[serde(default)]
    pub link_addr: Option<String>,
    pub transport_peer_addr: String,
    pub host_mem_bytes: u64,
    pub preprocess: Option<PreprocessWorkerInfo>,
    pub host_pools: Vec<HostPoolRegistration>,
    /// Dedicated host Frontier Group arenas (`HostLocal` / `HostPool`).
    /// Supported even when `host_pools` is empty (host-only frontier cache).
    pub frontier_pools: Vec<FrontierPoolRegistration>,
    pub replicas: Vec<ReplicaRegistration>,
    /// Optional `NodeId` previously allocated during `NODE_HELLO` for managed node registration.
    #[serde(default)]
    pub node_id: Option<NodeId>,
    /// Process incarnation identifier matching `NODE_HELLO` (0 when registering standalone).
    #[serde(default)]
    pub incarnation: IncarnationId,
    /// Assignment generation materialized by this workload registration.
    #[serde(default)]
    pub assignment_generation: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegisteredReplica {
    pub replica_id: ReplicaId,
    pub resources: RegisteredResources,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum RegisteredResources {
    Private,
    Leased,
    Managed(RegisteredWorkspace),
}
impl RegisteredReplica {
    pub fn workspace(&self) -> Option<&RegisteredWorkspace> {
        if let RegisteredResources::Managed(w) = &self.resources {
            Some(w)
        } else {
            None
        }
    }
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegisteredWorkspace {
    pub workspace_pool: PoolId,
    pub workspace_regions: Vec<RegionId>,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegisterNodeReply {
    pub node_id: NodeId,
    pub host_pools: Vec<(PoolId, Vec<(KindId, RegionId)>)>,
    pub replicas: Vec<RegisteredReplica>,
    #[serde(default)]
    pub prefill_assembly: Option<PrefillAssemblyConfig>,
    #[serde(default)]
    pub staging_regions: Vec<(KindId, RegionId)>,
    /// Registered `(frontier_pool_id, [(KindId, global RegionId)])` aligned with `req.frontier_pools`.
    pub frontier_pools: Vec<(u32, Vec<(KindId, RegionId)>)>,
    #[serde(default = "default_true")]
    pub prefill_share_barrier: bool,
}

/// Advisory capacity for one tier. The empty name covers unlisted tiers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PreprocessHeadroom {
    pub tier: String,
    pub requests: u64,
    pub body_bytes: u64,
    pub pixels: u64,
    pub media_bytes: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PreprocessLoadReport {
    pub headroom: Vec<PreprocessHeadroom>,
    pub inflight: u32,
    pub queued_bytes: u64,
    pub stash_used_bytes: u64,
    #[serde(default)]
    pub pressure: PreprocessPressure,
}

/// Advisory short-window measurements. Zero means idle or not reported.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct PreprocessPressure {
    pub cpu_busy_permille: u32,
    pub queued_tasks: u32,
    pub queue_wait_us: u32,
    pub service_us: u32,
    pub compiler_workers: u32,
    pub compiler_running: u32,
    pub compiler_queued: u32,
    pub compiler_recovering: u32,
}

/// Replica-local speculative pipelining, coalescing, and ops-batching telemetry.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ReplicaSchedTelemetry {
    pub prefill_timing: keel_scheduling::turns::StepTiming,
    pub prefill_in_flight_elapsed_us: u32,
    pub prefill_ready_shallow: u32,
    pub prefill_ready_deep: u32,
    pub prefill_ready_intermediate: u32,
    pub prefill_oldest_ready_ms: u32,
    pub prefill_next_rows: u32,
    pub prefill_remaining_tokens: u64,
    pub prefill_in_flight_tokens: u64,
    pub prefill_loading: u32,
    pub host_draft_required: bool,
    pub spec_pipeline_depth_max: u32,
    pub gap_d2v_ema_us: u32,
    pub handoff_coalesce_waits: u64,
    pub ops_only_batches: u64,
    pub piggybacked_ops_batches: u64,
    pub prefill_coalesce_waits: u64,
    /// Time since the current ordered Decode, Draft or Verify became head.
    pub decode_head_elapsed_us: u32,
}

/// Recovery strategy used by `NodeMaster` to restore a failed engine replica.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ReplicaRecoveryMode {
    HotReattach,
    ColdRebuild,
}

/// Explicit health and self-healing lifecycle state of a single replica.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ReplicaHealthState {
    Online {
        epoch: u64,
    },
    Recovering {
        epoch: u64,
        mode: ReplicaRecoveryMode,
        attempt: u8,
        reason: String,
    },
    Quarantined {
        epoch: u64,
        reason: String,
        failures_in_window: u32,
        hardware_fault: bool,
    },
}

impl Default for ReplicaHealthState {
    fn default() -> Self {
        Self::Online { epoch: 0 }
    }
}

/// Progress on one live producer. Remaining includes rows already submitted.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct PrefillProgress {
    pub service_age: Option<keel_scheduling::turns::ServiceAge>,
    pub lease: LeaseId,
    pub remaining: u32,
    pub submitted: u32,
    pub loading: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ReplicaLoadReport {
    pub replica_id: ReplicaId,
    pub active_seqs: u32,
    pub queued_tokens: u64,
    pub progress_sequence: u64,
    pub prefill_progress: Vec<PrefillProgress>,
    pub active_kv_tokens: u64,
    /// Maximum committed KV context length across unreleased active sequences.
    #[serde(default)]
    pub max_kv_tokens: u64,
    /// Live smoothed speculative draft acceptance rate in permille (`0..=1000`, `0` = unobserved).
    #[serde(default)]
    pub accept_rate_permille: u16,
    /// Live effective speculative draft width (`0` = disabled or unobserved).
    #[serde(default)]
    pub effective_spec_width: u16,
    pub free_kv_slots: u32,
    /// Backend generation time per token, averaged over sampled running streams.
    /// Zero means no active stream has a complete interval in this epoch.
    pub tpot_us: u32,
    /// Cumulative tokens emitted by Decode and SpecVerify batches on this replica.
    #[serde(default)]
    pub decoded_tokens: u64,
    pub healthy: bool,
    #[serde(default)]
    pub draining: bool,
    #[serde(default)]
    pub sched: ReplicaSchedTelemetry,
    #[serde(default)]
    pub replica_epoch: u64,
    #[serde(default)]
    pub health_state: ReplicaHealthState,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeHeartbeatMsg {
    pub generation: u64,
    /// Per-replica cumulative meters. Empty for workers without group scheduling.
    #[serde(default)]
    pub group_usage: Vec<(ReplicaId, Vec<keel_scheduling::GroupUsage>)>,
    pub node_id: NodeId,
    pub preprocess: Option<PreprocessLoadReport>,
    pub replicas: Vec<ReplicaLoadReport>,
    /// Process incarnation bound to this workload.
    #[serde(default)]
    pub incarnation: IncarnationId,
    /// Monotonic node-local transfer lane counters (`MandatoryPd` vs `OptionalFrontier`).
    #[serde(default)]
    pub transfer_lanes: keel_pages::TransferLaneCounters,
}

pub const REGISTER_NODE: Method<RegisterNodeReq, RegisterNodeReply> =
    Method::new("router.register_node", 2);

/// The workload ended or was superseded within the same managed session.
pub const OBSOLETE_ASSIGNMENT: keel_link::RejectReason = keel_link::RejectReason::App(2);

/// Transport lost the ability to prove completion for registered KV memory.
pub const KV_ACCESS_LOST: Message<(NodeId, IncarnationId)> =
    Message::new("router.kv_access_lost", 1);

/// Bounded lifecycle counters. Commands and event payloads never cross this interface.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HookSummary {
    pub name: String,
    pub event: String,
    pub mode: String,
    pub accepted: u64,
    pub dropped: u64,
    pub succeeded: u64,
    pub failed: u64,
    pub retries: u64,
    pub skipped: u64,
    pub timeouts: u64,
    pub active: bool,
    pub last_elapsed_ms: Option<u64>,
    pub last_result: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NodeHookReport {
    pub node_id: NodeId,
    pub incarnation: IncarnationId,
    pub generation: u64,
    pub hooks: Vec<HookSummary>,
}

pub const NODE_HOOK_REPORT: Message<NodeHookReport> = Message::new("router.node_hook_report", 1);

pub const NODE_HEARTBEAT: Message<NodeHeartbeatMsg> = Message::new("router.node_heartbeat", 2);

// Postcard is positional. Keep v1 on its own method ID so the replica
// vector following the nested worker report can never be read as CPU data.
pub(crate) const NODE_HEARTBEAT_V1: Message<HeartbeatV1> = Message::new("router.node_heartbeat", 1);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct HeartbeatV1 {
    generation: u64,
    group_usage: Vec<(ReplicaId, Vec<keel_scheduling::GroupUsage>)>,
    node_id: NodeId,
    preprocess: Option<(Vec<PreprocessHeadroom>, u32, u64, u64)>,
    replicas: Vec<ReplicaLoadReport>,
    incarnation: IncarnationId,
    transfer_lanes: keel_pages::TransferLaneCounters,
}

impl From<HeartbeatV1> for NodeHeartbeatMsg {
    fn from(old: HeartbeatV1) -> Self {
        Self {
            generation: old.generation,
            group_usage: old.group_usage,
            node_id: old.node_id,
            preprocess: old.preprocess.map(
                |(headroom, inflight, queued_bytes, stash_used_bytes)| PreprocessLoadReport {
                    headroom,
                    inflight,
                    queued_bytes,
                    stash_used_bytes,
                    pressure: PreprocessPressure::default(),
                },
            ),
            replicas: old.replicas,
            incarnation: old.incarnation,
            transfer_lanes: old.transfer_lanes,
        }
    }
}

#[test]
fn heartbeat_preserves_speculation_and_replica_boundaries() {
    let heartbeat = NodeHeartbeatMsg {
        generation: 4,
        group_usage: vec![],
        node_id: NodeId(42),
        preprocess: None,
        replicas: vec![
            ReplicaLoadReport {
                replica_id: ReplicaId(5),
                max_kv_tokens: 131072,
                accept_rate_permille: 380,
                effective_spec_width: 5,
                free_kv_slots: 70000,
                healthy: true,
                ..Default::default()
            },
            ReplicaLoadReport {
                replica_id: ReplicaId(7),
                tpot_us: 9100,
                decoded_tokens: 4200,
                draining: true,
                ..Default::default()
            },
        ],
        incarnation: IncarnationId(17),
        transfer_lanes: Default::default(),
    };
    let bytes = postcard::to_stdvec(&heartbeat).unwrap();
    let decoded: NodeHeartbeatMsg = postcard::from_bytes(&bytes).unwrap();
    let [first, second] = &decoded.replicas[..] else {
        panic!("expected both replica reports")
    };
    assert_eq!(first.max_kv_tokens, 131072);
    assert_eq!(first.accept_rate_permille, 380);
    assert_eq!(first.effective_spec_width, 5);
    assert_eq!(first.free_kv_slots, 70000);
    assert!(first.healthy);
    assert_eq!(second.replica_id, ReplicaId(7));
    assert_eq!(second.tpot_us, 9100);
    assert_eq!(second.decoded_tokens, 4200);
    assert!(second.draining);
    assert_eq!(decoded.incarnation, heartbeat.incarnation);
}

/// Best-effort TCP handshake hints. Neither message publishes regions or capacity.
pub const FABRIC_LISTENING: Message<(NodeId, IncarnationId, u64)> =
    Message::new("router.fabric_listening", 1);
pub const PRECONNECT_FABRIC: Message<(NodeId, IncarnationId, u64, std::net::SocketAddr)> =
    Message::new("node.preconnect_fabric", 1);

// ---------------------------------------------------------------------------
// Managed Node Lifecycle (Node Daemon <-> Router)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeHelloReq {
    /// The agent requests standby until a controller assigns its workload.
    pub await_controller: bool,
    pub node_name: String,
    pub proc_name: ProcName,
    pub control_ep: String,
    #[serde(default)]
    pub link_addr: Option<String>,
    pub transport_peer_addr: String,
    pub incarnation: IncarnationId,
    #[serde(default)]
    pub labels: BTreeMap<String, String>,
    #[serde(default)]
    pub role_hint: Option<String>,
    pub inventory: HardwareInventory,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeHelloReply {
    pub node_id: NodeId,
    pub incarnation: IncarnationId,
    pub lifecycle: NodeLifecycle,
    pub assignment: Option<NodeAssignment>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AssignNodeSpecCmd {
    pub node_id: NodeId,
    pub incarnation: IncarnationId,
    pub assignment: NodeAssignment,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SetNodeDrainMsg {
    pub node_id: NodeId,
    pub incarnation: IncarnationId,
    pub generation: u64,
    pub revision: u64,
    pub draining: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct StopWorkloadMsg {
    pub node_id: NodeId,
    pub incarnation: IncarnationId,
    pub generation: u64,
    pub reason: String,
}

impl StopWorkloadMsg {
    pub const DRAIN_TIMEOUT: &'static str = "drain timeout";
    pub const SHUTDOWN: &'static str = "node shutdown";
    pub const FORCED_SHUTDOWN: &'static str = "node shutdown after drain timeout";

    pub fn requests_exit(reason: &str) -> bool {
        matches!(reason, Self::SHUTDOWN | Self::FORCED_SHUTDOWN)
    }
    pub fn forced(reason: &str) -> bool {
        matches!(reason, Self::DRAIN_TIMEOUT | Self::FORCED_SHUTDOWN)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkloadStoppedMsg {
    pub node_id: NodeId,
    #[serde(default)]
    pub incarnation: IncarnationId,
    pub generation: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShutdownNodeMsg {
    pub node_id: NodeId,
    pub incarnation: IncarnationId,
    pub generation: u64,
    pub reason: String,
}

impl ShutdownNodeMsg {
    pub const STOP_TIMEOUT: &'static str = "shutdown after stop timeout";
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FenceNodeMsg {
    pub node_id: NodeId,
    pub incarnation: IncarnationId,
    pub reason: String,
}

/// The router closes admission before sending this barrier. The node echoes
/// the entire identity only when all required local users have drained.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DrainBarrier {
    pub node_id: NodeId,
    pub incarnation: IncarnationId,
    pub generation: u64,
    pub operation: u64,
    pub all: bool,
}

/// A terminating managed worker requests evacuation while still serving
/// accepted requests. The remaining local grace period bounds the operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DrainRequestMsg {
    pub node_id: NodeId,
    pub incarnation: IncarnationId,
    pub generation: u64,
    pub timeout_ms: u64,
}

/// The bound decoder never started execution and retired its preparation
/// before publication. Only this receipt permits replay after an uncertain push.
pub const PREPARATION_CANCELLED: Message<(ReqId, LeaseId)> =
    Message::new("router.preparation_cancelled", 1);
pub const PREPARE_STOP: Message<DrainBarrier> = Message::new("node.prepare_stop", 1);
pub const STOP_READY: Message<DrainBarrier> = Message::new("router.stop_ready", 1);
pub const DRAIN_REQUEST: Message<DrainRequestMsg> = Message::new("router.drain_request", 1);

/// Admission policy rejected this agent permanently. Busy is retryable.
pub const NODE_ADMISSION_REJECTED: keel_link::RejectReason = keel_link::RejectReason::App(3);
pub const NODE_HELLO: Method<NodeHelloReq, NodeHelloReply> = Method::new("router.node_hello", 1);
pub const ASSIGN_NODE_SPEC: Message<AssignNodeSpecCmd> = Message::new("node.assign_node_spec", 1);
pub const SET_NODE_DRAIN: Message<SetNodeDrainMsg> = Message::new("node.set_drain", 1);
pub const STOP_WORKLOAD: Message<StopWorkloadMsg> = Message::new("node.stop_workload", 1);
pub const WORKLOAD_STOPPED: Message<WorkloadStoppedMsg> =
    Message::new("router.workload_stopped", 1);
pub const SHUTDOWN_NODE: Message<ShutdownNodeMsg> = Message::new("node.shutdown", 1);
pub const FENCE_NODE: Message<FenceNodeMsg> = Message::new("node.fence", 1);

// ---------------------------------------------------------------------------
// Admin Control Plane (Gateway Admin API <-> Router)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdminClusterStatusReq {}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArenaStatus {
    pub kind: KindId,
    pub capacity_bytes: u64,
    pub reserved_bytes: u64,
    pub valid_bytes: u64,
    pub largest_free: u64,
    pub evacuating_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdminMemberStatus {
    pub group: String,
    pub epoch: u64,
    pub endpoint: String,
    pub member: u32,
    pub coordinator: NodeId,
    pub parallelism: crate::Parallelism,
    pub ranks: Vec<u32>,
    pub devices: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdminReplicaStatus {
    pub retained_checkpoints: u64,
    pub arenas: Vec<ArenaStatus>,
    pub resource: crate::resource::ReplicaResource,
    #[serde(with = "named")]
    pub execution: Option<keel_engine_protocol::Registration>,
    pub role_generation: u64,
    pub pending_role: Option<ReplicaRole>,
    pub restart_supported: bool,
    pub restart_pending: bool,
    pub replica_id: ReplicaId,
    pub role: ReplicaRole,
    pub tier: Option<TierId>,
    pub model_id: String,
    pub healthy: bool,
    pub draining: bool,
    pub admin_draining: bool,
    pub active_seqs: u32,
    pub reserved_seqs: u32,
    pub max_seqs: u32,
    pub free_kv_slots: u32,
    #[serde(default)]
    pub free_handoff_slots: u32,
    #[serde(default)]
    pub sched: ReplicaSchedTelemetry,
    /// Initial Decode tier assigned when this replica registered.
    #[serde(default)]
    pub home_tier: Option<TierId>,
    /// True when this Decode replica currently serves a tier other than its assigned `base_tier`.
    #[serde(default)]
    pub preempted: bool,
    /// Effective per-replica Decode admission limit (`preempt_batch`, expanded `queue_batch`,
    /// manual cap, or physical `max_seqs` when no soft limit is active).
    #[serde(default)]
    pub decode_batch_limit: Option<u32>,
    /// Decode allocations from other tiers, including shared seats and draining work.
    #[serde(default)]
    pub draining_other_tier_seqs: u32,
    /// Cumulative tokens emitted by Decode and SpecVerify batches on this replica.
    #[serde(default)]
    pub decoded_tokens: u64,
    #[serde(default)]
    pub replica_epoch: u64,
    #[serde(default)]
    pub health_state: ReplicaHealthState,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdminNodeStatus {
    /// Local execution placements, including workers with no independent endpoint.
    pub members: Vec<AdminMemberStatus>,
    pub runtime_resources: Vec<ResourceSnapshot>,
    pub state: crate::router::NodeRuntimeState,
    pub unfenced_operations: u64,
    pub node_id: NodeId,
    pub name: String,
    pub proc_name: ProcName,
    pub incarnation: IncarnationId,
    pub lifecycle: NodeLifecycle,
    pub healthy: bool,
    pub labels: BTreeMap<String, String>,
    pub role_hint: Option<String>,
    pub assignment_generation: u64,
    pub has_preprocess: bool,
    pub preprocess_draining: bool,
    /// Whether this registration shares the master/router process (`Peer::LOCAL`).
    #[serde(default)]
    pub local: bool,
    pub replicas: Vec<AdminReplicaStatus>,
    pub region_count: u32,
    pub active_requests: u32,
    pub kv_migration: Option<KvMigrationProgress>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdminGroupLoad {
    #[serde(default)]
    pub prefill_awaiting_first: u32,
    #[serde(default)]
    pub prefill_oldest_ready_ms: u32,
    pub local_generation_capacity: u32,
    pub active_local_generations: u32,
    pub degraded_decode_admissions: u64,
    pub prefill_queue_rejected: u64,
    pub prefill_queue_bytes: u64,
    pub prefill_queue_pinned_pages: u64,
    pub unbound_prefills: u32,
    /// Accumulated wait of the oldest queued request, excluding active Prefill execution.
    pub oldest_queue_wait_ms: u64,
    pub prefill_timeouts: u64,
    pub decode_timeouts: u64,
    pub prefill_queue_cancels: u64,
    pub decode_queue_cancels: u64,
    /// Last ten complete seconds, shortened during startup. Zero means no completed sample.
    pub window_seconds: u64,
    /// Measured on arrival of execution counters from worker heartbeats.
    pub window_prefill_submitted_tokens: u64,
    /// All tokens of successful requests retiring within the window, including first tokens.
    pub window_finished_tokens: u64,
    pub model_id: String,
    pub tier: TierId,
    pub prefill_queued: u32,
    pub decode_queued: u32,
    pub prefill_wait_ms: u64,
    pub decode_wait_ms: u64,
    /// Approximate uncached work from the queue's most recent prefix snapshot.
    pub prefill_queued_tokens: u64,
    pub active_prefills: u32,
    pub active_decodes: u32,
    pub active_prefill_pages: u64,
    pub decode_capacity: u32,
    pub prefill_submitted_tokens: u64,
    pub prefill_completed_tokens: u64,
    pub prefill_aborted_tokens: u64,
    pub completed_generations: u64,
    pub generated_tokens: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HistoryStats {
    pub model: String,
    pub domain: Option<String>,
    pub partitions: u64,
    pub records: u64,
    pub pages: u64,
    pub active_bytes: u64,
    pub allocated_bytes: u64,
    pub pending_bytes: u64,
    pub pending_requests: u64,
    pub max_pages: u64,
    pub max_records: u64,
    pub max_bytes: Option<u64>,
    pub expired_pages: u64,
    pub expired_records: u64,
    pub evicted_pages: u64,
    pub evicted_records: u64,
    pub trimmed_pages: u64,
    pub pressure_skips: u64,
    pub reclaim_pending: bool,
    pub global_pressure: bool,
    pub max_pending_bytes: u64,
    pub global_max_bytes: Option<u64>,
    pub continuation_skips: u64,
    pub prepared_chains: u64,
    pub local_chains: u64,
    pub restored_pages: u64,
    pub restored_bytes: u64,
    pub restore_ms: u64,
}

/// Counts planning attempts, including reconsiderations after a yield.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefillPlanning {
    pub tier: TierId,
    pub no_route: u64,
    pub handoff_blocked: u64,
    pub prefill_full: u64,
    pub quota_blocked: u64,
    pub proposed: u64,
    pub last_sample: Option<PlacementSample>,
}

/// A proposal is advisory until the router acquires the physical lease.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlacementSample {
    pub request: ReqId,
    pub replica: ReplicaId,
    pub decode: Option<ReplicaId>,
    pub wait_us: u64,
    pub queued_work_us: u64,
    pub insertion_us: u64,
    pub in_flight_us: u64,
    pub prefill_us: u64,
    pub gather_us: u64,
    pub downstream_us: u64,
    pub waits_for_decode: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdminClusterStatusReply {
    #[serde(default)]
    pub qos: Option<fleet::TierPolicyStatus>,
    pub epoch: String,
    pub sequence: u64,
    pub prefill_planning: Vec<PrefillPlanning>,
    pub cache_usage: Vec<crate::usage::CacheUsageGroup>,
    #[serde(default)]
    pub cache_pools: Vec<crate::cache::CachePoolStatus>,
    pub history: Vec<HistoryStats>,
    pub group_load: Vec<AdminGroupLoad>,
    pub nodes: Vec<AdminNodeStatus>,
    pub prefill_queue_len: u32,
    pub decode_queue_len: u32,
    pub active_requests: u32,
    /// Aggregated KV page & host Request Frontier observability metrics across domains.
    #[serde(default)]
    pub frontier_metrics: keel_scheduling::metrics::FrontierObservabilityMetrics,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdminOpReply {
    pub ok: bool,
    pub node_id: Option<NodeId>,
    pub lifecycle: Option<NodeLifecycle>,
    pub message: String,
    pub kv_migration: Option<KvMigrationProgress>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManagementReq {
    pub method: String,
    pub path: String,
    pub body: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManagementReply {
    pub status: u16,
    pub body: String,
}

/// Compare-and-set against the role generation from cluster status. A
/// supervised reload preserves the same workspace layout and weight identity.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdminReplicaRoleReq {
    /// Recreate the supervised slave while retaining the master-owned KV allocation.
    #[serde(default)]
    pub restart: bool,
    pub replica_id: ReplicaId,
    pub expected_generation: u64,
    pub role: ReplicaRole,
    pub tier: Option<TierId>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum KvExtentAction {
    Shrink { base_slots: u32, mapping_gen: u64 },
    Expand { total_slots: u32, mapping_gen: u64 },
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SetReplicaRoleCmd {
    pub restart: bool,
    pub node_id: NodeId,
    pub incarnation: IncarnationId,
    pub replica_id: ReplicaId,
    pub generation: u64,
    pub role: ReplicaRole,
    pub tier: Option<TierId>,
    /// Target role template (`AssignedReplicaExtra` JSON) supplied by Router when `restart == true`.
    #[serde(default)]
    pub extra_config_json: Option<String>,
    /// Updated `Capabilities` reported by NodeMaster in `REPLICA_ROLE_APPLIED` after a restart or profile activation.
    #[serde(default, with = "named")]
    pub capabilities: Option<Capabilities>,
    /// Updated engine `Registration` receipt reported in `REPLICA_ROLE_APPLIED` after a restart or profile activation.
    #[serde(default, with = "named")]
    pub receipt: Option<keel_engine_protocol::Registration>,
    #[serde(default)]
    pub kv_extent_action: Option<KvExtentAction>,
    #[serde(default)]
    pub updated_region_exports: Vec<RegionExport>,
    #[serde(default)]
    pub active_slots_per_kind: Vec<u32>,
}

impl SetReplicaRoleCmd {
    /// True when two commands refer to the same role-switch instruction, ignoring
    /// post-restart reply metadata (`capabilities`, `receipt`).
    pub fn matches_command(&self, other: &Self) -> bool {
        self.kv_extent_action == other.kv_extent_action
            && self.restart == other.restart
            && self.node_id == other.node_id
            && self.incarnation == other.incarnation
            && self.replica_id == other.replica_id
            && self.generation == other.generation
            && self.role == other.role
            && self.tier == other.tier
            && self.extra_config_json == other.extra_config_json
    }
}

/// Ask the owner to resend the exports of an already installed mapping.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvExtentQuery {
    pub node_id: NodeId,
    pub incarnation: IncarnationId,
    pub replica_id: ReplicaId,
    pub replica_epoch: u64,
    pub role_generation: u64,
    pub mapping_gen: u64,
}

pub const KV_EXTENT_QUERY: Message<KvExtentQuery> = Message::new("node.kv_extent_query", 1);

/// Full capacity receipt for a previously acknowledged base-only Decode role.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KvExtentExpanded {
    pub node_id: NodeId,
    pub incarnation: IncarnationId,
    pub replica_id: ReplicaId,
    pub replica_epoch: u64,
    pub role_generation: u64,
    pub mapping_gen: u64,
    pub active_slots_per_kind: Vec<u32>,
    pub updated_region_exports: Vec<RegionExport>,
}

pub const KV_EXTENT_EXPANDED: Message<KvExtentExpanded> =
    Message::new("router.kv_extent_expanded", 1);

pub const SET_REPLICA_ROLE: Message<SetReplicaRoleCmd> = Message::new("node.set_replica_role", 1);
pub const REPLICA_ROLE_APPLIED: Message<SetReplicaRoleCmd> =
    Message::new("router.replica_role_applied", 1);
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdminReplicaResourceReq {
    pub replica_id: ReplicaId,
    pub expected_generation: u64,
    pub locked: Option<bool>,
    pub role_locked: Option<bool>,
    pub tier_locked: Option<bool>,
    pub preemptible: Option<bool>,
    #[serde(default)]
    pub adopt_current: bool,
    pub limits: Option<crate::resource::AdmissionLimits>,
    #[serde(default)]
    pub clear_limits: bool,
}

pub const ADMIN_REPLICA_RESOURCE: Method<AdminReplicaResourceReq, AdminOpReply> =
    Method::new("router.admin.replica_resource", 1);

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct HybridPrefillDone {
    pub replica_id: ReplicaId,
    pub req_id: ReqId,
    pub lease: LeaseId,
}

pub const HYBRID_PREFILL_DONE: Message<HybridPrefillDone> =
    Message::new("router.hybrid_prefill_done", 1);

pub const ADMIN_REPLICA_ROLE: Method<AdminReplicaRoleReq, AdminOpReply> =
    Method::new("router.admin.replica_role", 1);

/// Operator request to clear quarantine and trigger recovery of a single replica.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdminReplicaRecoverReq {
    pub replica_id: ReplicaId,
    #[serde(default)]
    pub force_cold: bool,
}

pub const ADMIN_REPLICA_RECOVER: Method<AdminReplicaRecoverReq, AdminOpReply> =
    Method::new("router.admin.replica_recover", 1);

/// Router command instructing a live `NodeMaster` to reset the replica's circuit breaker
/// and trigger Tier-1 or Tier-2 recovery.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecoverReplicaCmd {
    pub node_id: NodeId,
    pub incarnation: IncarnationId,
    pub generation: u64,
    pub replica_id: ReplicaId,
    #[serde(default)]
    pub force_cold: bool,
}

pub const RECOVER_REPLICA: Message<RecoverReplicaCmd> = Message::new("node.recover_replica", 1);

/// Immediate invalidation of a single replica's GPU KV regions during Tier-2 cold rebuild
/// while preserving the node's Host KV, Host Frontier, L3 Storage, and sibling replicas.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplicaRegionsInvalidatedMsg {
    pub node_id: NodeId,
    pub incarnation: IncarnationId,
    pub assignment_generation: u64,
    pub replica_id: ReplicaId,
    pub replica_epoch: u64,
    pub retired_region_ids: Vec<RegionId>,
    pub reason: String,
}

pub const REPLICA_REGIONS_INVALIDATED: Message<ReplicaRegionsInvalidatedMsg> =
    Message::new("router.replica_regions_invalidated", 1);

/// Explicit Master reconnection handshake after single-replica Tier-1 hot reattach or
/// Tier-2 cold rebuild completes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplicaReattachedReq {
    pub node_id: NodeId,
    pub incarnation: IncarnationId,
    pub assignment_generation: u64,
    pub replica_id: ReplicaId,
    pub replica_epoch: u64,
    pub mode: ReplicaRecoveryMode,
    #[serde(default)]
    pub retired_region_ids: Vec<RegionId>,
    #[serde(default)]
    pub new_region_exports: Vec<RegionExport>,
    #[serde(default)]
    pub slots_per_kind: Vec<u32>,
    #[serde(with = "named")]
    pub capabilities: Capabilities,
    #[serde(default, with = "named")]
    pub receipt: Option<keel_engine_protocol::Registration>,
    #[serde(default)]
    pub base_slots_per_kind: Vec<u32>,
    #[serde(default)]
    pub active_slots_per_kind: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplicaReattachedReply {
    pub replica_id: ReplicaId,
    pub replica_epoch: u64,
    pub new_global_region_ids: Vec<RegionId>,
}

pub const REPLICA_REATTACHED: Method<ReplicaReattachedReq, ReplicaReattachedReply> =
    Method::new("router.replica_reattached", 1);

pub const ADMIN_CLUSTER_STATUS: Method<AdminClusterStatusReq, AdminClusterStatusReply> =
    Method::new("router.admin.cluster_status", 2);
/// Frequent dashboard polls omit the per-replica engine registration.
pub const ADMIN_CLUSTER_SUMMARY: Method<AdminClusterStatusReq, fleet::ClusterSummary> =
    Method::new("router.admin.cluster_summary", 2);
pub const MANAGEMENT: Method<ManagementReq, ManagementReply> = Method::new("router.management", 1);

// ---------------------------------------------------------------------------
// Router <-> Node Master: Prefill, Decode, KV Lifecycle, Eviction, Cancel
// ---------------------------------------------------------------------------

/// Instruction from Router to Prefill Node Master to execute Prefill for one job.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunPrefillCmd {
    pub snapshots: Option<crate::BoundaryGrant>,
    pub restore_pos: Option<u64>,
    pub restore_plan: Option<keel_scheduling::kv::RestorePlan>,
    pub role_generation: u64,
    /// Local generation owns one lease from the first prompt chunk through the final output.
    pub local: Option<PromptUsage>,
    pub replica_id: ReplicaId,
    pub job: PreprocessedJob,
    pub lease: LeaseId,
    pub matched_pages: u32,
    /// Allocated physical page tables per `EveryPage` kind.
    pub page_tables: Vec<(KindId, Vec<SlotRef>)>,
    /// Prefix boundary slots (e.g. SWA state at matched prefix end).
    pub boundary_slots: Vec<(KindId, SlotRef)>,
    /// Private slots (Boundary snapshots + Handoff slots).
    pub private_slots: Vec<(KindId, SlotRef)>,
    /// Owned prefix copies this node must pull via `Fabric` (local or RDMA).
    pub loads: Vec<SlotCopy>,
    /// Optional host frontier snapshot and partial-page tail/fork copies.
    /// If any optional load fails, the node fences, discards partial writes,
    /// replans from surviving full pages (`K = R`), and notifies `FRONTIER_READ_DONE(ok = false)`.
    pub optional_frontier_loads: Vec<SlotCopy>,
    /// Host tier of the selected optional frontier candidate, if any.
    pub optional_frontier_tier: Option<keel_pages::FrontierTier>,
    /// True when host frontier retention is currently active in this cache domain
    /// and the node may capture optional prompt/output frontiers.
    pub frontier_capture: bool,
    /// Shared load tickets already in flight on the same workspace to wait on.
    pub shared_tickets: Vec<TicketId>,
    /// Own load ticket to acknowledge via `KV_LOADED` once `loads` complete.
    pub load_ticket: Option<TicketId>,
    /// Incremental remote region descriptors not yet known to the target node.
    #[serde(default)]
    pub region_exports: Vec<RegionExport>,
    /// Transport peer addresses for remote nodes referenced in `region_exports`.
    #[serde(default)]
    pub peer_addrs: Vec<(NodeId, String)>,
    /// Per-request Prefill scheduling hint supplied by `PrefillPolicy`.
    pub directive: PrefillRequestDirective,
}

/// Low-frequency parameter update pushing dynamic Prefill scheduling settings to a replica.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct UpdateReplicaSchedParamsCmd {
    pub replica_id: ReplicaId,
    pub prefill_assembly: Option<PrefillAssemblyConfig>,
    #[serde(default)]
    pub prefill_share_barrier: Option<bool>,
}

/// Report from Prefill Node Master once Prefill finishes and first token is sampled.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PrefillDoneMsg {
    pub handoff: HandoffDesc,
    pub sealed: Vec<(PageKey, Vec<SlotRef>)>,
    pub error: Option<ApiError>,
}

/// Lead-time trigger sent from Prefill Node Master to Router when remaining Prefill steps
/// fall within the configured lead threshold, enabling early Decode binding and P-Push KV transfer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefillLeadTriggerMsg {
    pub prefill_lease: LeaseId,
    pub req_id: ReqId,
    pub replica_id: ReplicaId,
    pub computed_tokens: u32,
    pub remaining_tokens: u32,
    pub ready_full_pages: u32,
    pub remaining_steps_est: u32,
}

/// Advertised by the node on its managed replicas, including after recovery.
pub const STRIPED_PUSH_V1: &str = "keel.node.striped_push.v1";

/// Instruction from Router to Decode Node Master to allocate its workspace, pre-warm its
/// output stream, and pull any pre-existing cached prefix pages ahead of direct P->D commit.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PrepareDecodeCmd {
    pub striped_kinds: Vec<KindId>,
    pub role_generation: u64,
    pub replica_id: ReplicaId,
    pub job: PreprocessedJob,
    pub lease: LeaseId,
    pub prefill_node: NodeId,
    pub prefill_replica: ReplicaId,
    pub prefill_lease: LeaseId,
    pub prompt_pages: u32,
    pub matched_pages: u32,
    pub prompt_usage: PromptUsage,
    pub page_tables: Vec<(KindId, Vec<SlotRef>)>,
    pub boundary_slots: Vec<(KindId, SlotRef)>,
    pub private_slots: Vec<(KindId, SlotRef)>,
    pub loads: Vec<SlotCopy>,
    pub shared_tickets: Vec<TicketId>,
    pub load_ticket: Option<TicketId>,
    pub region_exports: Vec<RegionExport>,
    pub peer_addrs: Vec<(NodeId, String)>,
    pub frontier_capture: bool,
}

/// Instruction from Router to Prefill Node Master binding a pre-allocated Decode target for
/// P-Push KV pre-transfer, final-delta push, and direct P->D `HANDOFF_COMMIT`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BindDecodeTargetCmd {
    pub striped_kinds: Vec<KindId>,
    pub prefill_lease: LeaseId,
    pub req_id: ReqId,
    pub replica_id: ReplicaId,
    pub decode_node: NodeId,
    pub decode_replica: ReplicaId,
    pub decode_proc: ProcName,
    pub decode_ep: String,
    pub decode_link_addr: Option<String>,
    pub decode_lease: LeaseId,
    pub skip_pages: u32,
    pub pre_transfer_up_to: u32,
    pub page_tables: Vec<(KindId, Vec<SlotRef>)>,
    pub tail_slots: Vec<(KindId, SlotRef)>,
    pub state_slots: Vec<(KindId, SlotRef)>,
    pub region_exports: Vec<RegionExport>,
    pub peer_addrs: Vec<(NodeId, String)>,
}

/// Direct P->D commit sent once all P-Push RDMA WRITEs for a bound Prefill request complete.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HandoffCommitMsg {
    /// Committed lengths for pushed byte pages in table order, then private
    /// states in KindId order. Each destination independently checks its grant.
    pub span_lengths: Vec<u64>,
    pub decode_lease: LeaseId,
    pub req_id: ReqId,
    pub replica_id: ReplicaId,
    pub first_token: u32,
    pub first_token_logprob: Option<Vec<u8>>,
    pub sealed_pages: u32,
    pub prompt_usage: PromptUsage,
    pub ok: bool,
    pub error: Option<String>,
}

/// Direct P->D notification that a striped pre-transfer wave `[start_page, end_page)`
/// has completed RDMA WRITE to D so D can begin asynchronous NVLink fanout early.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreTransferWaveDoneMsg {
    pub req_id: ReqId,
    pub decode_lease: LeaseId,
    pub replica_id: ReplicaId,
    pub start_page: u32,
    pub end_page: u32,
}

/// The producer's terminal report fences its P-Push DMA. The router joins this
/// report with the decoder's activation before promoting a receipt-aware binding.
/// A remote enqueue does not prove delivery. P can attach `relay_commit` for the
/// router to forward over its control channel until D attests activation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefillHandoffSentMsg {
    pub manifest: [u8; 32],
    pub req_id: ReqId,
    pub prefill_lease: LeaseId,
    pub decode_lease: LeaseId,
    pub sealed: Vec<(PageKey, Vec<SlotRef>)>,
    pub sealed_pages: u32,
    pub ok: bool,
    pub error: Option<String>,
    pub relay_commit: Option<HandoffCommitMsg>,
}

/// The producer could not import the target and has not authorized execution.
/// Router still needs a cancellation receipt from the prepared decoder.
pub const HANDOFF_IMPORT_FAILED: &str = "import decode target regions failed: ";

impl PrefillHandoffSentMsg {
    pub fn target_import_failed(&self) -> bool {
        !self.ok
            && self.relay_commit.is_none()
            && self
                .error
                .as_deref()
                .is_some_and(|e| e.starts_with(HANDOFF_IMPORT_FAILED))
    }
}

/// Instruction from Router to Decode Node Master to pull KV/Handoff and start decoding.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StartDecodeCmd {
    pub role_generation: u64,
    pub replica_id: ReplicaId,
    pub job: PreprocessedJob,
    pub handoff: HandoffDesc,
    pub lease: LeaseId,
    pub page_tables: Vec<(KindId, Vec<SlotRef>)>,
    pub boundary_slots: Vec<(KindId, SlotRef)>,
    pub private_slots: Vec<(KindId, SlotRef)>,
    /// Full-page prefix loads (from P GPU or pooled Host KV).
    pub loads: Vec<SlotCopy>,
    /// Tail-page and Handoff state loads (from P GPU or offloaded HostHandoffStaging).
    pub handoff_loads: Vec<SlotCopy>,
    pub shared_tickets: Vec<TicketId>,
    pub load_ticket: Option<TicketId>,
    /// Incremental remote region descriptors not yet known to the target node.
    #[serde(default)]
    pub region_exports: Vec<RegionExport>,
    /// Transport peer addresses for remote nodes referenced in `region_exports`.
    #[serde(default)]
    pub peer_addrs: Vec<(NodeId, String)>,
    pub frontier_capture: bool,
}

/// Acknowledgment from Node Master once a KV load ticket (or Decode handoff pull) finishes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvLoadedMsg {
    pub req_id: ReqId,
    pub ticket: Option<TicketId>,
    pub handoff: Option<keel_engine_protocol::TransferId>,
    pub ok: bool,
    #[serde(default)]
    pub error: Option<String>,
}

/// Notification from Decode Node Master once `SlotOp::LoadState` has finished executing on the
/// GPU so Router can release the lease's `Coverage::Handoff` private slot immediately.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct HandoffStateLoadedMsg {
    pub req_id: ReqId,
    pub lease: LeaseId,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GrowLeaseReq {
    pub req_id: ReqId,
    pub lease: LeaseId,
    /// First logical page absent from the replica table, including cached pages.
    pub first_page: u32,
    pub additional_pages: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GrowLeaseReply {
    pub granted: Vec<(KindId, Vec<SlotRef>)>,
    pub exhausted: bool,
}

/// Maximum physical pages per `SealRangeMsg` control frame so long outputs
/// always paginate cleanly without overflowing `keel-link`'s frame limit.
pub const MAX_SEAL_RANGE_PAGES: usize = 64;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SealPagesMsg {
    pub lease: LeaseId,
    pub pages: Vec<(PageKey, Vec<SlotRef>)>,
}

/// Bounded, idempotent physical page sealing batch from Node Master to Router.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SealRangeMsg {
    pub req_id: ReqId,
    pub lease: LeaseId,
    /// Attempt epoch for stale-message rejection.
    pub epoch: u32,
    /// 0-based index of the first page in `pages`.
    pub start_depth: u32,
    /// Physical key of page `start_depth - 1`, or `None` when `start_depth == 0`.
    pub predecessor: Option<PageKey>,
    /// Optional known canonical incarnation of `predecessor`.
    #[serde(default)]
    pub predecessor_incarnation: Option<u64>,
    /// Consecutive full-page keys and any attached `Boundary` snapshot slots.
    pub pages: Vec<(PageKey, Vec<SlotRef>)>,
    /// Confirmed consumed token extent `F` backing this batch.
    pub confirmed_tokens: u64,
    /// True if this batch is the final generated-page batch from terminal publication.
    #[serde(default)]
    pub terminal: bool,
}

/// Rejection reason reported in [`SealProgressMsg`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SealRejectReason {
    UnknownLease,
    Broken,
    Gap,
    PredecessorMismatch,
    ReplayConflict,
    NoEntry,
    CanonicalConflict,
    ChainMismatch,
    InvalidSlot,
    StaleEpoch,
}

/// Contiguous physical seal acknowledgement from Router (directory owner) to Node Master.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SealProgressMsg {
    pub req_id: ReqId,
    pub lease: LeaseId,
    pub epoch: u32,
    /// Highest contiguous sealed depth (in full pages) on `lease`.
    pub sealed_depth: u32,
    /// Physical key at `sealed_depth`, or `None` when `sealed_depth == 0`.
    pub sealed_key: Option<PageKey>,
    /// Canonical incarnation at `sealed_depth`, or `0` when `sealed_depth == 0`.
    pub sealed_incarnation: u64,
    /// First rejected 0-based page index and reason, if any.
    pub rejected: Option<(u32, SealRejectReason)>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FinishLeaseMsg {
    /// Actual successful sequence output, including a transferred first token.
    #[serde(default)]
    pub outputs: u32,
    pub req_id: ReqId,
    pub lease: LeaseId,
    pub error: Option<String>,
    /// Terminal physical sealed depth expected before closing the lease
    /// (independent of optional accounting `output_keys`).
    #[serde(default)]
    pub physical_depth: u32,
    /// Confirmed consumed token extent `F` at terminal publication (`0` if unpublished/failed).
    #[serde(default)]
    pub confirmed_tokens: u64,
    /// Chained output keys for billing/accounting only, never physical page registrations.
    #[serde(with = "crate::packed::keys")]
    pub output_keys: Vec<PageKey>,
}

/// Instruction from Router to source Node Master to execute eviction migration copies (D2H / H2H RDMA WRITE).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReclaimMoveCmd {
    pub ticket: TicketId,
    pub copies: Vec<SlotCopy>,
    #[serde(default)]
    pub region_exports: Vec<RegionExport>,
    #[serde(default)]
    pub peer_addrs: Vec<(NodeId, String)>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReclaimDoneMsg {
    pub ticket: TicketId,
    pub ok: bool,
}

/// Instruction from Router to Prefill Node Master to offload unsealed tail pages and Handoff state
/// from P GPU to the node's independent `HostHandoffStaging` region when Decode is saturated.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OffloadHandoffCmd {
    pub req_id: ReqId,
    pub ticket: keel_engine_protocol::TransferId,
    pub copies: Vec<SlotCopy>,
    #[serde(default)]
    pub region_exports: Vec<RegionExport>,
    #[serde(default)]
    pub peer_addrs: Vec<(NodeId, String)>,
}

/// Report from Prefill Node Master once a `HostHandoffStaging` offload transfer finishes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HandoffOffloadedMsg {
    pub req_id: ReqId,
    pub ticket: keel_engine_protocol::TransferId,
    pub ok: bool,
}

/// Notification broadcast by Router to surviving nodes when a peer node fails (or a single
/// replica's GPU regions are invalidated during cold rebuild).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegionFailedMsg {
    pub dead_node: NodeId,
    pub regions: Vec<RegionId>,
    /// A full stop retires the peer through this (incarnation, assignment generation).
    /// A single-replica replacement invalidates only the named regions.
    pub retired_through: Option<(u64, u32)>,
}

/// Notification sent from Router to a Node Master when a shared prefix load ticket finishes,
/// allowing waiting replicas to call `Replica::notify_shared_load`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SharedLoadDoneMsg {
    pub replica_id: ReplicaId,
    pub ticket: TicketId,
    pub ok: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CancelOnNodeMsg {
    pub req_id: ReqId,
    pub replica_id: Option<ReplicaId>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DropMediaMsg {
    pub req_id: ReqId,
    pub blob_ids: Vec<u64>,
}

/// Retire this request's hold on an immutable program, independently of media lifetime.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReleaseProgramMsg {
    pub req_id: ReqId,
    pub trace_id: u128,
}

/// Phase-B deferred pixel decode request issued just-in-time before Prefill execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecodeMediaReq {
    pub req_id: ReqId,
    pub blob_id: u64,
    pub target_width: u32,
    pub target_height: u32,
    pub grid_h: u16,
    pub grid_w: u16,
}

/// Decoded RGB8 image payload returned for Prefill Vision staging.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecodeMediaReply {
    pub media_id: [u8; 16],
    pub width: u32,
    pub height: u32,
    pub grid_h: u16,
    pub grid_w: u16,
    pub rgb8: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrimSaltReq {
    pub salt: BillSalt,
    pub max_records: u32,
    pub max_pages: u64,
    pub ttl_ms: Option<u64>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrimSaltReply {
    pub records: u32,
    pub pages: u64,
}

pub const RUN_PREFILL: Message<RunPrefillCmd> = Message::new("node.run_prefill", 1);
pub const UPDATE_REPLICA_SCHED_PARAMS: Message<UpdateReplicaSchedParamsCmd> =
    Message::new("node.update_replica_sched_params", 2);
pub const PREFILL_DONE: Message<PrefillDoneMsg> = Message::new("router.prefill_done", 1);

/// A P/D report with a second, independent reader of the producer lease.
/// The final reader sends Drained on the same ordered control stream.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum FrontierProducer {
    Done(PrefillDoneMsg),
    Sent(PrefillHandoffSentMsg),
    Drained { req_id: ReqId, lease: LeaseId },
}

pub const FRONTIER_PRODUCER: Message<FrontierProducer> =
    Message::new("router.frontier_producer", 1);
pub const PREFILL_LEAD_TRIGGER: Message<PrefillLeadTriggerMsg> =
    Message::new("router.prefill_lead_trigger", 1);
pub const PREPARE_DECODE: Message<PrepareDecodeCmd> = Message::new("node.prepare_decode", 1);
/// Both leases name one attempt. The producer acknowledges only after
/// closing the old destination to all subsequent writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReleaseDecodeTarget {
    pub req_id: ReqId,
    pub prefill_lease: LeaseId,
    pub decode_lease: LeaseId,
}

pub const RELEASE_DECODE_TARGET: Message<ReleaseDecodeTarget> =
    Message::new("node.release_decode_target", 1);
pub const DECODE_TARGET_RELEASED: Message<ReleaseDecodeTarget> =
    Message::new("router.decode_target_released", 1);

pub const BIND_DECODE_TARGET: Message<BindDecodeTargetCmd> =
    Message::new("node.bind_decode_target", 1);
pub const HANDOFF_COMMIT: Message<HandoffCommitMsg> = Message::new("node.handoff_commit", 1);
pub const PRE_TRANSFER_WAVE_DONE: Message<PreTransferWaveDoneMsg> =
    Message::new("node.pre_transfer_wave_done", 1);
pub const PREFILL_HANDOFF_SENT: Message<PrefillHandoffSentMsg> =
    Message::new("router.prefill_handoff_sent", 1);
pub const START_DECODE: Message<StartDecodeCmd> = Message::new("node.start_decode", 1);
pub const KV_LOADED: Message<KvLoadedMsg> = Message::new("router.kv_loaded", 1);
pub const HANDOFF_STATE_LOADED: Message<HandoffStateLoadedMsg> =
    Message::new("router.handoff_state_loaded", 1);
pub const GROW_LEASE: Method<GrowLeaseReq, GrowLeaseReply> = Method::new("router.grow_lease", 1);
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct SpanWrittenMsg {
    pub lease: LeaseId,
    pub slot: SlotRef,
}

pub const SPAN_WRITTEN: Message<SpanWrittenMsg> = Message::new("router.span_written", 1);
pub const CHECKPOINT_READY: Message<LeaseId> = Message::new("router.checkpoint_ready", 1);
/// Request from Node Master to Router (directory owner) to reserve one fixed
/// host Frontier Group slot (`ReserveFrontier`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReserveFrontierWireReq {
    pub req_id: ReqId,
    pub lease: LeaseId,
    pub domain: crate::ids::CacheDomain,
    pub point: keel_pages::FrontierPoint,
    pub format: u128,
    pub tp_layout: keel_pages::TpLayout,
    pub position: u64,
    pub epoch: u64,
    pub preferred_tier: keel_pages::FrontierRouteTier,
    pub allow_host_pool_fallback: bool,
    /// When `true` (e.g. Decode terminal capture after inbound handoff slot release),
    /// also acquire one fresh outbound `Coverage::Handoff` state slot on `lease`.
    pub need_src_state_slot: bool,
}

/// Destination host allocation returned when `RESERVE_FRONTIER` succeeds.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReservedFrontierTarget {
    /// Tenant scope retained by the router before physical namespace sharing.
    pub scope: u128,
    pub reservation: keel_pages::FrontierReservation,
    pub group_bytes: u64,
    pub dst_node: NodeId,
    pub dst_regions: Vec<(KindId, RegionId)>,
    pub region_exports: Vec<RegionExport>,
    pub peer_addr: Option<String>,
    /// Fresh outbound `Coverage::Handoff` source slots granted on `lease` when
    /// `need_src_state_slot` was requested.
    pub src_state_slots: Vec<(KindId, SlotRef)>,
}

/// Outcome of `RESERVE_FRONTIER`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ReserveFrontierWireOutcome {
    Reserved(Box<ReservedFrontierTarget>),
    Skipped(keel_pages::SkipReason),
    Rejected(String),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReserveFrontierWireReply {
    pub outcome: ReserveFrontierWireOutcome,
}

/// Publication or abort report from Node Master to Router (`FrontierWritten`).
///
/// The router joins this report with confirmed physical seal progress on `lease`
/// before making the group searchable.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrontierWrittenMsg {
    pub req_id: ReqId,
    pub lease: LeaseId,
    pub domain: crate::ids::CacheDomain,
    pub reservation: keel_pages::FrontierReservation,
    /// Publication metadata (omitted when `aborted == true`).
    pub commit: Option<keel_pages::FrontierCommit>,
    /// Physical full-page depth required before committing this frontier.
    pub required_sealed_depth: u32,
    /// `true` if the optional frontier write failed or was cancelled.
    pub aborted: bool,
    /// `true` once all writer DMAs / RDMA writes have fenced.
    pub writer_fenced: bool,
}

/// Completion or failure report for an optional frontier/tail read attached to
/// `RunPrefillCmd` (`FRONTIER_READ_DONE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrontierReadDoneMsg {
    pub req_id: ReqId,
    pub lease: LeaseId,
    /// `true` iff the optional frontier snapshot + tail copies executed cleanly;
    /// `false` if optional load failed and the replica replanned from `R`.
    pub ok: bool,
    /// Actual transferred payload bytes (0 on failure).
    #[serde(default)]
    pub payload_bytes: u64,
}

pub const RESERVE_FRONTIER: Method<ReserveFrontierWireReq, ReserveFrontierWireReply> =
    Method::new("router.reserve_frontier", 1);
pub const FRONTIER_WRITTEN: Message<FrontierWrittenMsg> =
    Message::new("router.frontier_written", 1);
pub const FRONTIER_READ_DONE: Message<FrontierReadDoneMsg> =
    Message::new("router.frontier_read_done", 1);

pub const SEAL_PAGES: Message<SealPagesMsg> = Message::new("router.seal_pages", 1);
pub const SEAL_RANGE: Message<SealRangeMsg> = Message::new("router.seal_range", 1);
pub const SEAL_PROGRESS: Message<SealProgressMsg> = Message::new("node.seal_progress", 1);
pub const FINISH_LEASE: Message<FinishLeaseMsg> = Message::new("router.finish_lease", 1);
pub const RECLAIM_MOVE: Message<ReclaimMoveCmd> = Message::new("node.reclaim_move", 1);
pub const RECLAIM_DONE: Message<ReclaimDoneMsg> = Message::new("router.reclaim_done", 1);
pub const OFFLOAD_HANDOFF: Message<OffloadHandoffCmd> = Message::new("node.offload_handoff", 1);
pub const HANDOFF_OFFLOADED: Message<HandoffOffloadedMsg> =
    Message::new("router.handoff_offloaded", 1);
pub const REGION_FAILED: Message<RegionFailedMsg> = Message::new("node.region_failed", 1);
pub const SHARED_LOAD_DONE: Message<SharedLoadDoneMsg> = Message::new("node.shared_load_done", 1);
pub const CANCEL_ON_NODE: Message<CancelOnNodeMsg> = Message::new("node.cancel", 1);
pub const DROP_MEDIA: Message<DropMediaMsg> = Message::new("preprocess.drop_media", 1);
pub const RELEASE_PROGRAM: Message<ReleaseProgramMsg> =
    Message::new("preprocess.release_program", 1);
pub const DECODE_MEDIA: Method<DecodeMediaReq, Result<DecodeMediaReply, ApiError>> =
    Method::new("preprocess.decode_media", 1);
pub const TRIM_SALT: Method<TrimSaltReq, TrimSaltReply> = Method::new("router.trim_salt", 1);

// Cluster chunk token cache: preprocess workers <-> Router
// ---------------------------------------------------------------------------

/// A preprocess worker's arena as its peers see it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkPeerWire {
    pub proc_name: String,
    /// `keel-link` endpoint name of the peer's `PreprocessWorker` for direct `CHUNK_SPILL`.
    pub ep_name: String,
    /// Optional `keel-link` dial address (`tcp:ip:port` / `unix:path`) of `proc_name`.
    pub link_addr: Option<String>,
    /// `PeerAddr` string of the worker's transport control channel.
    pub fabric_addr: String,
    /// Encoded `RegionDesc` of the worker's arena.
    pub arena_desc: Vec<u8>,
    pub capacity_bytes: u64,
    /// Latest reported free arena bytes available for local or spilled chunks.
    pub free_bytes: u64,
}

/// Worker -> Worker. Spills an encoded token chunk directly to a peer with spare arena capacity.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkSpillMsg {
    pub key: [u8; 16],
    pub ids: Vec<u32>,
    pub media: Vec<u32>,
    pub class: u8,
    pub bytes: u64,
}

/// A placement owns input buffers only. No sequence slot or KV lease exists yet.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PrepareVisionCmd {
    pub attempt: u64,
    pub trace_id: u128,
    pub role_generation: u64,
    /// Allow KV admission after submission of the final required image batch.
    pub overlap_gather: bool,
    pub req_id: ReqId,
    pub replica_id: ReplicaId,
    pub media_blobs: Vec<crate::MediaBlobRef>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VisionResult {
    pub attempt: u64,
    pub req_id: ReqId,
    pub replica_id: ReplicaId,
    pub error: Option<ApiError>,
}

pub const PREPARE_VISION: Message<PrepareVisionCmd> = Message::new("node.prepare_vision", 2);
pub const VISION_RESULT: Message<VisionResult> = Message::new("router.vision_result", 2);

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum RequestGrant {
    Produce(keel_engine_protocol::TransferReservation),
    Consume(
        keel_engine_protocol::TransferReservation,
        Box<keel_engine_protocol::Continuation>,
    ),
    Private,
    Leased(Option<keel_engine_protocol::TransferReservation>),
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StartRequest {
    pub replica: ReplicaId,
    pub permit: u64,
    pub grant: RequestGrant,
    pub usage: PromptUsage,
    pub job: PreprocessedJob,
    pub remaining_ms: u64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum RuntimeReport {
    Cut {
        permit: u64,
        cut: keel_engine_protocol::Continuation,
    },
    Transfer(keel_engine_protocol::TransferResult),
    Activated {
        req: ReqId,
        transfer: keel_engine_protocol::TransferId,
        manifest: [u8; 32],
    },
    Rejected {
        req: ReqId,
        permit: u64,
    },
    Terminal {
        req: ReqId,
        permit: u64,
        outcome: keel_engine_protocol::RequestOutcome,
        usage: keel_engine_protocol::RequestUsage,
    },
    Retired {
        req: ReqId,
        permit: u64,
    },
    Pressure(keel_engine_protocol::PressureSample),
    Cache(keel_engine_protocol::CacheEvent),
    Lost,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ReplicaReport {
    pub replica: ReplicaId,
    pub event: RuntimeReport,
}
pub const START_REQUEST: Message<StartRequest> = Message::new("node.start_request", 1);
pub const REPLICA_REPORT: Message<ReplicaReport> = Message::new("router.replica_report", 1);

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ResourceSnapshot {
    Private(RequestSnapshot),
    Leased(RequestSnapshot),
    Managed {
        replica: ReplicaId,
        workspace: PoolId,
        permits: u32,
        step: Option<ReplicaSchedTelemetry>,
    },
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RequestSnapshot {
    pub replica: ReplicaId,
    pub model_id: String,
    pub tier: Option<TierId>,
    pub permits: u32,
    pub reserved: u32,
    pub pressure: Option<keel_engine_protocol::PressureSample>,
    pub step: Option<ReplicaSchedTelemetry>,
    pub last_usage: Option<keel_engine_protocol::RequestUsage>,
    pub predicted_tokens: Option<u32>,
}

impl HandoffCommitMsg {
    /// The exclusive destination lease is unique for the lifetime of router
    /// authority. It identifies one activation, even across incremental pushes.
    pub fn transfer(&self) -> keel_engine_protocol::TransferId {
        keel_engine_protocol::TransferId(self.decode_lease.0)
    }
    pub fn manifest(&self, source: LeaseId) -> [u8; 32] {
        keel_engine_protocol::sha256(&rmp_serde::to_vec(&(source, self)).expect("handoff manifest"))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransferDispatch {
    pub replica: ReplicaId,
    pub role: keel_engine_protocol::ExecutionRole,
    pub command: keel_engine_protocol::TransferCommand,
}
pub const TRANSFER: Message<TransferDispatch> = Message::new("node.transfer", 1);

#[test]
fn pressure_heartbeat_has_a_distinct_method_and_reads_legacy_reports() {
    // Tuple field order mirrors a pre-pressure postcard heartbeat.
    let old = HeartbeatV1 {
        generation: 3,
        group_usage: vec![],
        node_id: NodeId(45),
        preprocess: Some((
            vec![PreprocessHeadroom {
                tier: "fast".into(),
                requests: 4,
                body_bytes: 4096,
                pixels: 0,
                media_bytes: 0,
            }],
            3,
            888,
            999,
        )),
        replicas: vec![ReplicaLoadReport {
            replica_id: ReplicaId(45),
            decoded_tokens: 42,
            ..Default::default()
        }],
        incarnation: IncarnationId(8),
        transfer_lanes: Default::default(),
    };
    assert_ne!(NODE_HEARTBEAT.id(), NODE_HEARTBEAT_V1.id());
    assert_ne!(LOCATE_PREPROCESS.id(), LOCATE_PREPROCESS_AWAY.id());
    let bytes = postcard::to_stdvec(&old).unwrap();
    let mut decoded = NodeHeartbeatMsg::from(postcard::from_bytes::<HeartbeatV1>(&bytes).unwrap());
    let worker = decoded.preprocess.as_mut().unwrap();
    assert_eq!(worker.pressure, PreprocessPressure::default());
    assert_eq!(worker.headroom[0].requests, 4);
    assert_eq!(
        (
            worker.inflight,
            worker.queued_bytes,
            worker.stash_used_bytes
        ),
        (3, 888, 999)
    );
    let signal = PreprocessPressure {
        cpu_busy_permille: 750,
        queued_tasks: 19,
        queue_wait_us: 900,
        service_us: 1300,
        compiler_workers: 4,
        compiler_running: 2,
        compiler_queued: 8,
        compiler_recovering: 1,
    };
    worker.pressure = signal;
    let data = postcard::to_stdvec(&decoded).unwrap();
    let fresh: NodeHeartbeatMsg = postcard::from_bytes(&data).unwrap();
    assert_eq!(fresh.preprocess.unwrap().pressure, signal);
    assert_eq!(fresh.incarnation, IncarnationId(8));
    assert_eq!(fresh.replicas[0].decoded_tokens, 42);
}
