//! Cluster-wide PD scheduling, global KV directory orchestration, and `keel-link` driver.

mod admin;
mod migrate_check;
#[cfg(test)]
mod migrate_load_tests;
mod migrate_ops;
mod migrate_peers;
mod migrate_topology;
pub(crate) mod migrate_work;
mod migration;
pub use migrate_peers::*;
mod assignment;
mod incoming;
mod lifecycle;
mod maintenance;
mod membership;
mod movement;
mod moves;
mod observation;
mod snapshot;
mod workspace;
use crate::queue::QueueBlock;
use keel_observability as obs;
pub use lifecycle::*;
mod accounting;
mod policies;
pub use policies::*;
mod admission;
use accounting::{Accounting, Terminal};
mod capacity;
use crate::resource::{ReplicaResource, ResourcePolicy};
use crate::wire::{ADMIN_REPLICA_RESOURCE, CHECKPOINT_READY, HYBRID_PREFILL_DONE, SPAN_WRITTEN};
pub use capacity::InflightView;
use keel_scheduling::kv::LogicalAnchor;
mod gateways;
mod outbox;
mod session;
use crate::wire::{CLAIM_GATEWAY, REGISTERED_REQUEST, REQUEST_BLOCK_BITS};
use outbox::Outbox;
mod completion;
mod decode;
mod failure;
mod fleet;
#[cfg(test)]
mod handoff_tests;
#[cfg(test)]
mod lead_tests;
pub use failure::{
    DefaultRequestRecovery, RecoveryAction, RecoveryStage, RequestFailureView,
    RequestRecoveryPolicy,
};
mod io_fence;
mod retirement;
pub use io_fence::{FenceStatus, FenceTarget, TransportFenceProvider};
pub use retirement::{NodeLossReason, RetirementReport};
mod recovery;
mod request;
mod resources;
mod roles;
mod tuning;
use request::{Binding, Generation, Prefill, RequestState};
use resources::{Ack, Allocation, Charge, Fence, PullSource};

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::time::{Duration, Instant};

use keel_engine_protocol::{Coverage, KindId};
use keel_link::{
    Addr, Endpoint, EpId, Flush, Incoming, Peer, PeerEvent, Prio, ProcName, RejectReason, SendOpts,
    Watch,
};
use keel_protocol::ApiError;

mod placement;
use crate::chunk_dir::ChunkDirectory;
use crate::chunk_service::ChunkService;
use crate::chunk_wire::ChunkMode;
use crate::wire::{ADMIN_REPLICA_ROLE, REPLICA_ROLE_APPLIED, SET_REPLICA_ROLE, SetReplicaRoleCmd};
use crate::wire::{PREPARE_VISION, PrepareVisionCmd, VISION_RESULT};
use placement::{Placement, PlacementDecision};

use crate::cache::{AdmitParams, ClusterCache, ClusterCacheError, ReclaimOutcome, ReclaimPlan};
use crate::cluster::{
    ClusterState, HeartbeatOutcome, HostPoolState, NodeState, RegionMeta, ReplicaState,
    StagingGrant,
};
use crate::ids::{
    CacheDomain, CacheTier, IncarnationId, IngressReturn, KvMigrationProgress, KvMigrationSpec,
    LeaseId, NodeAssignment, NodeId, NodeLifecycle, PageKey, PoolId, PrefillAssemblyConfig,
    PreprocessedJob, PromptUsage, RegionExport, RegionId, ReplicaId, ReplicaRole, ReqId, SlotCopy,
    SlotRef, StorageScope, TicketId, TierId,
};
use crate::migration::KvMigrationManager;
use crate::policy::{
    CachePoolView, DecodeDecision, DecodeJobView, DecodeSelectAction, DecodeTierPressure,
    DecodeTierView, NodeAssigner, PreTransferAction, PrefillProgressView, PrefillSchedView,
    PreprocessClusterView, PreprocessDecision, PreprocessHint, QueuedPrefillView, RouterPolicy,
};
use crate::queue::{
    DecodeQueue, DecodeQueueEntry, HandoffLocation, PrefillQueue, PrefillQueueError,
};
use crate::wire::{
    ADMIN_CLUSTER_STATUS, ASSIGN_NODE_SPEC, AdminClusterStatusReply, AdminNodeStatus, AdminOpReply,
    AdminReplicaStatus, AssignNodeSpecCmd, BIND_DECODE_TARGET, BindDecodeTargetCmd, CANCEL_JOB,
    CANCEL_ON_NODE, CLUSTER_INFO, CancelOnNodeMsg, ClusterInfoReply, DROP_MEDIA, DropMediaMsg,
    FENCE_NODE, FINISH_LEASE, FRONTIER_READ_DONE, FRONTIER_WRITTEN, FenceNodeMsg, FinishLeaseMsg,
    FrontierReadDoneMsg, FrontierWrittenMsg, GROW_LEASE, GrowLeaseReply, GrowLeaseReq,
    HANDOFF_COMMIT, HANDOFF_OFFLOADED, HANDOFF_STATE_LOADED, HandoffCommitMsg, HandoffOffloadedMsg,
    HandoffStateLoadedMsg, HostPoolRegistration, JOB_FAILED, JobFailedMsg, KV_LOADED, KvLoadedMsg,
    LOCATE_PREPROCESS, LocatePreprocessReply, LocatePreprocessReq, NODE_HEARTBEAT, NODE_HELLO,
    NodeHelloReply, NodeHelloReq, OFFLOAD_HANDOFF, OffloadHandoffCmd, PREFILL_DONE,
    PREFILL_HANDOFF_SENT, PREFILL_LEAD_TRIGGER, PREPARE_DECODE, PrefillDoneMsg,
    PrefillHandoffSentMsg, PrefillLeadTriggerMsg, PrepareDecodeCmd, RECLAIM_DONE, RECLAIM_MOVE,
    REGION_FAILED, REGISTER_NODE, RESERVE_FRONTIER, RUN_PREFILL, ReclaimDoneMsg, ReclaimMoveCmd,
    RegionFailedMsg, RegisterNodeReply, RegisterNodeReq, RegisteredReplica,
    ReserveFrontierWireOutcome, ReserveFrontierWireReply, ReserveFrontierWireReq,
    ReservedFrontierTarget, RunPrefillCmd, SEAL_PAGES, SEAL_PROGRESS, SEAL_RANGE, SET_NODE_DRAIN,
    SHARED_LOAD_DONE, SHUTDOWN_NODE, START_DECODE, STOP_WORKLOAD, SUBMIT_JOB, SealPagesMsg,
    SealProgressMsg, SealRangeMsg, SealRejectReason, SetNodeDrainMsg, SharedLoadDoneMsg,
    ShutdownNodeMsg, StartDecodeCmd, StopWorkloadMsg, SubmitJobReply, TRIM_SALT, TrimSaltReply,
    TrimSaltReq, UPDATE_REPLICA_SCHED_PARAMS, UpdateReplicaSchedParamsCmd, WORKLOAD_STOPPED,
    WorkloadStoppedMsg,
};

/// Maximum safety depth when cascading reclaim down a multi-tier eviction chain.
const MAX_RECLAIM_CHAIN_DEPTH: u8 = 16;

/// Longest pause of reclaim for a source pool whose moves keep aborting.
const RECLAIM_BACKOFF_CAP: Duration = Duration::from_secs(5);
/// Saturation of the abort score. Each committed ticket halves it.
const RECLAIM_BACKOFF_MAX_SCORE: u8 = 8;

/// Aborted moves leave their pages at the pool's LRU tail, so the next pass
/// would plan the same copies again. A rejected destination fails within
/// microseconds, which turns an unthrottled retry into a transfer storm that
/// also exhausts the admission budget of foreground loads.
#[derive(Debug, Default, Clone, Copy)]
struct ReclaimBackoff {
    score: u8,
    until: Option<Instant>,
}

impl ReclaimBackoff {
    /// A rejected wave may produce many callbacks, including late successes.
    /// Count one failure until the wave drains and a retry can actually run.
    fn record(&mut self, ok: bool, base: Duration, now: Instant) {
        if self.until.is_some() {
            return;
        }
        if ok {
            self.score /= 2;
            return;
        }
        self.score = (self.score + 1).min(RECLAIM_BACKOFF_MAX_SCORE);
        let delay = base
            .saturating_mul(1u32 << self.score)
            .min(RECLAIM_BACKOFF_CAP);
        self.until = Some(now + delay);
    }

    fn window(&mut self, now: Instant, pending: u32, limit: u32) -> Option<u32> {
        if let Some(until) = self.until {
            if now < until || pending > 0 {
                return None;
            }
            self.until = None;
        }
        Some((limit >> self.score).max(1))
    }
}

/// Configuration for the cluster `Router`.
#[derive(Debug, Clone)]
pub struct RouterConfig {
    /// The router owns the namespace even with response accounting disabled.
    pub physical: crate::PhysicalNamespace,
    /// Bounds stalled admission separately from running generation.
    pub queue_timeout: Duration,
    pub overlap_vision_gather: bool,
    pub max_prefill_queue_requests: usize,
    pub max_prefill_queue_bytes: usize,
    pub reclaim_interval: Duration,
    /// Optional per-domain policy for early discard on chained reclaim.
    pub eviction: Option<crate::EvictionFactory>,
    /// Per-source-pool component copies outstanding across all reclaim triggers.
    pub max_inflight_reclaim_moves_per_pool: u32,
    /// Optional heartbeat timeout after which silent nodes are marked down automatically.
    pub heartbeat_timeout: Option<Duration>,
    /// Maximum cumulative cached pages held frozen across queued Prefill requests (`0` disables).
    pub max_pinned_queue_pages: u64,
    /// Maximum lifetime of a Prefill queue soft pin before expiration during `step()`.
    pub queue_pin_ttl: Duration,
    /// Prefer an idle warm placement for smaller gathers. Never truncate a writable path.
    pub min_gather_tokens: u32,
    /// Minimum restored cursor (in tokens) required for host frontier or partial-page branch reuse (`0` disables).
    pub min_frontier_branch_tokens: u32,
    /// Maximum transparent Prefill retries when a Prefill node crashes before Decode starts.
    pub max_prefill_retries: u8,
    /// Poison-pill guard: maximum times a single request may be retried after an in-flight
    /// replica crashes before aborting with `replica_crash_poison_guard`.
    pub max_replica_crash_retries: u8,
    /// Default selective-tier KV evacuation configuration used by graceful node drains.
    pub default_kv_migration: KvMigrationSpec,
    /// Default graceful drain deadline. Only forced drains detach on timeout.
    pub default_drain_timeout: Duration,
    /// When `true`, reject `submit_job` immediately with `503 Service Unavailable` if no healthy,
    /// non-draining Prefill or target-tier Decode replica is available for the requested model.
    pub reject_when_no_healthy_replicas: bool,
    /// Allow bounded waiting for a compatible decoder already restarting on a live node.
    pub queue_during_decode_recovery: bool,
    /// Minimum prompt page count before Prefill admission reserves only the first chunk
    /// and allocates remaining pages incrementally via `GROW_LEASE` (`0` disables).
    pub incremental_prefill_min_pages: u32,
    /// Total threads (including the router loop) for read-only parallel batch
    /// directory queries (at most 64, `0` or `1` runs inline).
    pub query_threads: usize,
}

impl Default for RouterConfig {
    fn default() -> Self {
        Self {
            physical: Default::default(),
            queue_timeout: Duration::from_secs(120),
            overlap_vision_gather: false,
            max_prefill_queue_requests: 4096,
            max_prefill_queue_bytes: 512 << 20, // 512 MiB for lightweight preprocessed jobs
            reclaim_interval: Duration::from_millis(50),
            eviction: None,
            max_inflight_reclaim_moves_per_pool: 4096,
            heartbeat_timeout: Some(Duration::from_secs(30)),
            max_pinned_queue_pages: 16384,
            queue_pin_ttl: Duration::from_secs(10),
            min_gather_tokens: 512,
            min_frontier_branch_tokens: 512,
            max_prefill_retries: 1,
            max_replica_crash_retries: 1,
            default_kv_migration: KvMigrationSpec::default(),
            default_drain_timeout: Duration::from_secs(300),
            reject_when_no_healthy_replicas: false,
            queue_during_decode_recovery: false,
            incremental_prefill_min_pages: 512,
            query_threads: 0,
        }
    }
}

/// Outbound cluster actions emitted by `Router` for transport over `keel-link` (or inspection in tests).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub enum RouterAction {
    Transfer {
        node_id: NodeId,
        cmd: crate::wire::TransferDispatch,
    },
    StartRequest {
        node_id: NodeId,
        cmd: crate::wire::StartRequest,
    },
    PrepareVision {
        node_id: NodeId,
        cmd: PrepareVisionCmd,
    },
    Elastic(Box<crate::wire::MoveCommand>),
    GrantWriter {
        ingress: IngressReturn,
        grant: crate::wire::WriterGrant,
    },
    SetReplicaRole(SetReplicaRoleCmd),
    RecoverReplica {
        node_id: NodeId,
        cmd: crate::wire::RecoverReplicaCmd,
    },
    RunPrefill {
        node_id: NodeId,
        cmd: RunPrefillCmd,
    },
    UpdateReplicaSchedParams {
        node_id: NodeId,
        cmd: UpdateReplicaSchedParamsCmd,
    },
    StartDecode {
        node_id: NodeId,
        cmd: StartDecodeCmd,
    },
    PrepareDecode {
        node_id: NodeId,
        cmd: PrepareDecodeCmd,
    },
    ReleaseDecodeTarget {
        node_id: NodeId,
        cmd: crate::wire::ReleaseDecodeTarget,
    },
    BindDecodeTarget {
        node_id: NodeId,
        cmd: BindDecodeTargetCmd,
    },
    RelayHandoffCommit {
        node_id: NodeId,
        msg: HandoffCommitMsg,
    },
    ReclaimMove {
        node_id: NodeId,
        cmd: ReclaimMoveCmd,
    },
    OffloadHandoff {
        node_id: NodeId,
        cmd: OffloadHandoffCmd,
    },
    RegionFailed {
        node_id: NodeId,
        msg: RegionFailedMsg,
    },
    SharedLoadDone {
        node_id: NodeId,
        msg: SharedLoadDoneMsg,
    },
    SealProgress {
        node_id: NodeId,
        msg: SealProgressMsg,
    },
    JobFailed {
        ingress: IngressReturn,
        msg: JobFailedMsg,
    },
    CancelOnNode {
        node_id: NodeId,
        msg: CancelOnNodeMsg,
    },
    DropMedia {
        worker_proc: ProcName,
        worker_ep: String,
        msg: DropMediaMsg,
    },
    AssignNodeSpec {
        node_id: NodeId,
        cmd: AssignNodeSpecCmd,
    },
    PrepareStop {
        node_id: NodeId,
        msg: crate::wire::DrainBarrier,
    },
    SetNodeDrain {
        node_id: NodeId,
        msg: SetNodeDrainMsg,
    },
    StopWorkload {
        node_id: NodeId,
        msg: StopWorkloadMsg,
    },
    ShutdownNode {
        target_addr: Addr,
        msg: ShutdownNodeMsg,
    },
    FenceNode {
        target_addr: Addr,
        msg: FenceNodeMsg,
    },
}

/// Model-agnostic cluster scheduling engine driven by a model-supplied `RouterPolicy`.
pub struct Router<P: RouterPolicy> {
    migration_frozen: bool,
    pub(super) migration_usage_started: bool,
    require_compiled_constraints: bool,
    config: RouterConfig,
    cluster: ClusterState,
    cache: ClusterCache,
    query_pool: crate::query_pool::QueryPool,
    io_fences: io_fence::IoFences,
    fleet: fleet::Fleet,
    executions: assignment::ExecutionRegistry,
    vision: HashMap<ReqId, Placement>,
    next_vision_attempt: u64,
    vision_budget: crate::vision::VisionLedger,
    deferred_prefills: HashSet<ReqId>,
    prefill_cutoff: Option<u64>,
    prefill_expiry_cutoff: Option<Instant>,
    prefix_retry_at: Option<Instant>,
    prefix_waiters: HashMap<LeaseId, Vec<ReqId>>,
    prefill_changed: bool,
    prefill_queue: PrefillQueue,
    decode_queue: DecodeQueue,
    active: HashMap<ReqId, RequestState>,
    bound_decode_leases: request::BoundDecodes,
    // Input ordinals let a lead wait for the FIFO tail seen on arrival,
    // even when the endpoint yields between that lead and its completion.
    received_events: u64,
    lead_tail: u64,
    pending_lead_binds: BTreeSet<ReqId>,
    lead_cursor: Option<(ReqId, ReqId)>,
    lead_changed: bool,
    workspace: workspace::Workspace,
    next_seal_expiry: Option<Instant>,
    checkpoint_scopes: HashMap<ReqId, u128>,
    retiring: HashMap<ReqId, Allocation>,
    blocked_waiters: HashMap<crate::ids::PoolId, Vec<(ReclaimPlan, Option<u64>)>>,
    reclaim_backoff: HashMap<crate::ids::PoolId, ReclaimBackoff>,
    shared_waiters: HashMap<TicketId, Vec<(NodeId, ReplicaId)>>,
    node_known_regions: HashMap<NodeId, HashSet<RegionId>>,
    node_transfer_lanes: HashMap<NodeId, (IncarnationId, keel_pages::TransferLaneCounters)>,
    retired_transfer_lanes: keel_pages::TransferLaneCounters,
    next_offload_ticket: u64,
    next_offload: Option<Instant>,
    policy: P,
    usage_policy: Option<Box<dyn crate::UsagePolicy>>,
    accounting: Accounting,
    node_assigner: Option<Box<dyn NodeAssigner>>,
    management_policies: policies::ManagementPolicies,
    chunks: ChunkService,
    migrations: KvMigrationManager,
    management: lifecycle::Management,
    initial_assembly: Option<PrefillAssemblyConfig>,
    managed_worker_tuning: bool,
    movement: movement::Movement,
    loans: admin::Loans,
    role_changes: HashMap<ReplicaId, roles::RoleChange>,
    /// Reserve a mapping generation even while the published exports are base-only.
    extent_reservations: HashMap<ReplicaId, crate::wire::KvExtentQuery>,
    changed_extents: HashSet<RegionId>,
    resources: HashMap<ReplicaId, ReplicaResource>,
    next_tier_slot: HashMap<(String, TierId), usize>,
    group_tiers: HashMap<(String, u32), TierId>,
    accounting_start: Instant,
    group_history: HashMap<(String, TierId), capacity::GroupHistory>,
    resource_policy: Option<Box<dyn ResourcePolicy>>,
    role_policy: Option<Box<dyn crate::policy::ReplicaRolePolicy>>,
    next_role_sample: Option<Instant>,
    prefill_retries: HashMap<ReqId, u8>,
    replica_crash_retries: HashMap<ReqId, u8>,
    request_recovery: Box<dyn RequestRecoveryPolicy>,
    actions: Vec<RouterAction>,
    last_reclaim: Instant,
    last_queue_sample: Instant,
    last_pool_sample: Instant,
    heartbeat_check: Option<Instant>,
    decode_sweep: VecDeque<crate::queue::DecodeLane>,
    decode_changed: bool,
}

/// Per-decoder compatible handoffs in a scheduling phase with a stable
/// Decode queue, topology and retirement set. Slot counts can still change.
#[derive(Default)]
struct DecodeDemand {
    // (scan limit, matches). Reaching the limit proves only a lower bound.
    counts: HashMap<ReplicaId, (usize, usize)>,
}

impl<P: RouterPolicy> Router<P> {
    pub fn new(policy: P, config: RouterConfig) -> Self {
        let mut prefill_queue = PrefillQueue::new(
            config.max_prefill_queue_requests,
            config.max_prefill_queue_bytes,
        );
        prefill_queue.quotas = policy.queue_quotas().into_iter().collect();
        let mut cache = ClusterCache::new();
        cache.set_eviction_factory(config.eviction.clone());
        cache.set_min_frontier_branch_tokens(config.min_frontier_branch_tokens);
        let query_pool = crate::query_pool::QueryPool::new(config.query_threads);
        Self {
            config,
            migration_frozen: false,
            migration_usage_started: false,
            require_compiled_constraints: false,
            cluster: ClusterState::new(),
            cache,
            query_pool,
            io_fences: Default::default(),
            fleet: Default::default(),
            executions: Default::default(),
            vision: HashMap::new(),
            next_vision_attempt: 0,
            vision_budget: Default::default(),
            deferred_prefills: HashSet::new(),
            prefill_cutoff: None,
            prefill_expiry_cutoff: None,
            prefix_retry_at: None,
            prefix_waiters: HashMap::new(),
            prefill_changed: false,
            prefill_queue,
            decode_queue: DecodeQueue::new(),
            next_offload: None,
            active: HashMap::new(),
            bound_decode_leases: request::BoundDecodes::default(),
            received_events: 0,
            lead_tail: 0,
            pending_lead_binds: BTreeSet::new(),
            lead_cursor: None,
            lead_changed: false,
            workspace: workspace::Workspace::default(),
            next_seal_expiry: None,
            checkpoint_scopes: HashMap::new(),
            retiring: HashMap::new(),
            blocked_waiters: HashMap::new(),
            reclaim_backoff: HashMap::new(),
            shared_waiters: HashMap::new(),
            node_known_regions: HashMap::new(),
            node_transfer_lanes: HashMap::new(),
            retired_transfer_lanes: keel_pages::TransferLaneCounters::default(),
            next_offload_ticket: 1,
            policy,
            usage_policy: None,
            accounting: Accounting::default(),
            node_assigner: None,
            management_policies: Default::default(),
            chunks: ChunkService::default(),
            migrations: KvMigrationManager::new(),
            management: lifecycle::Management::default(),
            initial_assembly: None,
            managed_worker_tuning: false,
            movement: Default::default(),
            loans: Default::default(),
            role_changes: HashMap::new(),
            extent_reservations: HashMap::new(),
            changed_extents: HashSet::new(),
            role_policy: None,
            resources: HashMap::new(),
            next_tier_slot: HashMap::new(),
            group_tiers: HashMap::new(),
            accounting_start: Instant::now(),
            group_history: HashMap::new(),
            resource_policy: None,
            next_role_sample: None,
            prefill_retries: HashMap::new(),
            replica_crash_retries: HashMap::new(),
            request_recovery: Box::new(DefaultRequestRecovery),
            actions: Vec::new(),
            last_reclaim: Instant::now(),
            last_queue_sample: Instant::now(),
            last_pool_sample: Instant::now(),
            heartbeat_check: None,
            decode_sweep: VecDeque::new(),
            decode_changed: false,
        }
    }

    /// Supply the local batch policy defaults atomically with node registration.
    pub fn with_prefill_assembly(mut self, config: Option<PrefillAssemblyConfig>) -> Self {
        self.initial_assembly = config;
        self
    }

    /// Defer worker delivery of policy-derived settings to versioned `TuneNode` updates.
    pub fn with_managed_worker_tuning(mut self, enabled: bool) -> Self {
        self.managed_worker_tuning = enabled;
        self
    }

    pub fn config(&self) -> &RouterConfig {
        &self.config
    }

    pub fn set_node_assigner(&mut self, assigner: Box<dyn NodeAssigner>) {
        self.node_assigner = Some(assigner);
    }

    pub fn with_node_assigner(mut self, assigner: impl NodeAssigner + 'static) -> Self {
        self.node_assigner = Some(Box::new(assigner));
        self
    }

    pub fn cluster(&self) -> &ClusterState {
        &self.cluster
    }

    pub fn cluster_mut(&mut self) -> &mut ClusterState {
        self.heartbeat_check = None;
        &mut self.cluster
    }

    pub fn cache(&self) -> &ClusterCache {
        &self.cache
    }

    pub fn cache_mut(&mut self) -> &mut ClusterCache {
        &mut self.cache
    }

    pub fn cluster_and_cache_mut(&mut self) -> (&ClusterState, &mut ClusterCache) {
        (&self.cluster, &mut self.cache)
    }

    pub fn policy(&self) -> &P {
        &self.policy
    }

    pub fn policy_mut(&mut self) -> &mut P {
        &mut self.policy
    }

    pub fn prefill_queue_len(&self) -> usize {
        self.prefill_queue.len()
    }

    pub fn prefill_queue_pinned_pages(&self) -> u64 {
        self.prefill_queue.pinned_pages()
    }

    pub fn decode_queue_len(&self) -> usize {
        self.decode_queue.len()
    }

    fn requests_in_range(&self, first: u64, last: u64, seed: u64) -> Vec<ReqId> {
        let queued = self.prefill_queue.iter_fifo().map(|e| e.job.req_id);
        let decodes = self
            .decode_queue
            .tiers()
            .flat_map(|t| self.decode_queue.iter_tier(t).map(|e| e.job.req_id));
        self.active
            .keys()
            .chain(
                self.movement
                    .owners
                    .keys()
                    .filter(|id| !self.active.contains_key(*id)),
            )
            .chain(self.fleet.requests.keys())
            .copied()
            .chain(queued)
            .chain(decodes)
            .filter(|id| (first..=last).contains(&((id.0 >> REQUEST_BLOCK_BITS) ^ seed)))
            .collect()
    }

    pub fn active_count(&self) -> usize {
        self.active.len() + self.fleet.requests.len() + self.movement.parked
    }

    /// An embedded consumer accepts delivery by taking the actions. The
    /// Link endpoint instead commits each dispatch only when its send succeeds.
    pub fn take_actions(&mut self) -> Vec<RouterAction> {
        self.refresh_queued_extents(std::iter::empty());
        let mut actions = std::mem::take(&mut self.actions);
        actions.retain_mut(|action| {
            if !self.valid_action(action) {
                self.rollback_failed_action(action);
                return false;
            }
            if self.expire_unsent(action) {
                return false;
            }
            if let RouterAction::StartRequest { cmd, .. } = action {
                if !self.ready_native(cmd) {
                    return false;
                }
                self.fleet.publish(cmd);
                self.commit_dispatch(cmd.job.req_id);
            }
            if let RouterAction::RunPrefill { node_id, cmd } = action {
                if !self.ready_dispatch(cmd) {
                    return false;
                }
                self.accept_dispatch(*node_id, cmd);
            }
            if let RouterAction::SetReplicaRole(cmd) = action {
                self.role_command_sent(cmd);
            }
            self.io_fences.delivered(action);
            if obs::enabled() {
                action.observe_delivery();
            }
            true
        });
        // Send-time expiry can produce JOB_FAILED and release notifications.
        actions.append(&mut self.actions);
        actions
    }

    /// Re-wires every healthy pool in `domain` along the strict top-down tier hierarchy:
    /// `GpuWorkspace -> HostLocal (same node) -> HostPool -> Storage(0) -> Storage(1) -> ...`.
    /// Missing tiers are skipped automatically; strict tier ordering prevents cycles.
    fn rechain_domain(&mut self, domain: &CacheDomain) {
        let persistent_pools = self.cluster.healthy_persistent_pools_in_domain(domain);
        for (tier, pool_id) in persistent_pools {
            let target = self.cluster.next_persistent_pool_after(domain, tier);
            self.rechain_pool(pool_id, target);
        }
        let cluster_fallback = self
            .cluster
            .next_persistent_pool_after(domain, CacheTier::HostLocal);
        for (ws_node, ws_pool) in self.cluster.workspace_pools_in_domain(domain) {
            let target = self
                .cluster
                .local_host_pool(ws_node, domain)
                .or(cluster_fallback);
            self.rechain_pool(ws_pool, target);
        }
    }

    fn rechain_pool(&mut self, pool: PoolId, target: Option<PoolId>) {
        if self.cache.pool_next(pool) != target && self.cache.set_pool_next(pool, target).is_ok() {
            self.reclaim_backoff.remove(&pool);
        }
    }

    pub(super) fn refresh_replica_slots(&mut self, id: ReplicaId) {
        if let Some(rep) = self.cluster.replica_mut(id) {
            Self::refresh_slots(&self.cache, rep);
        }
    }

    fn refresh_slots(cache: &ClusterCache, rep: &mut ReplicaState) {
        if rep.healthy
            && let Some(avail) = cache.pool_available_min(rep.workspace_pool)
        {
            rep.load.free_kv_slots = avail;
            rep.free_handoff_slots = cache
                .handoff_capacity(rep.workspace_pool)
                .unwrap_or(u32::MAX);
        }
    }

    pub(super) fn refresh_replica_free_kv_slots(&mut self) {
        for rep in self.cluster.all_replicas_mut() {
            Self::refresh_slots(&self.cache, rep);
        }
    }

    fn has_free_handoff_slot(&self, rep: &ReplicaState) -> bool {
        self.cache
            .handoff_capacity(rep.workspace_pool)
            .is_none_or(|avail| avail > 0)
    }

    pub(super) fn fold_retired_transfer_lanes(
        acc: &mut keel_pages::TransferLaneCounters,
        retired: keel_pages::TransferLaneCounters,
    ) {
        acc.mandatory_enqueued = acc
            .mandatory_enqueued
            .saturating_add(retired.mandatory_enqueued);
        acc.mandatory_completed = acc
            .mandatory_completed
            .saturating_add(retired.mandatory_completed);
        acc.mandatory_queue_time_us_total = acc
            .mandatory_queue_time_us_total
            .saturating_add(retired.mandatory_queue_time_us_total);
        acc.optional_enqueued = acc
            .optional_enqueued
            .saturating_add(retired.optional_enqueued);
        acc.optional_completed = acc
            .optional_completed
            .saturating_add(retired.optional_completed);
        acc.optional_queue_time_us_total = acc
            .optional_queue_time_us_total
            .saturating_add(retired.optional_queue_time_us_total);
        acc.optional_skipped_backpressure = acc
            .optional_skipped_backpressure
            .saturating_add(retired.optional_skipped_backpressure);
    }

    /// Returns cluster-wide frontier observability metrics, merging router-owned
    /// directory/restore counters with node-reported dual-lane transfer counters.
    pub fn frontier_metrics(&self) -> keel_scheduling::metrics::FrontierObservabilityMetrics {
        let mut metrics = self.cache.frontier_metrics();
        let mut lanes = self.retired_transfer_lanes;
        lanes.mandatory_in_flight = 0;
        lanes.optional_in_flight = 0;
        for (_, c) in self.node_transfer_lanes.values() {
            lanes.mandatory_enqueued = lanes
                .mandatory_enqueued
                .saturating_add(c.mandatory_enqueued);
            lanes.mandatory_in_flight = lanes
                .mandatory_in_flight
                .saturating_add(c.mandatory_in_flight);
            lanes.mandatory_completed = lanes
                .mandatory_completed
                .saturating_add(c.mandatory_completed);
            lanes.mandatory_queue_time_us_total = lanes
                .mandatory_queue_time_us_total
                .saturating_add(c.mandatory_queue_time_us_total);
            lanes.optional_enqueued = lanes.optional_enqueued.saturating_add(c.optional_enqueued);
            lanes.optional_in_flight = lanes
                .optional_in_flight
                .saturating_add(c.optional_in_flight);
            lanes.optional_completed = lanes
                .optional_completed
                .saturating_add(c.optional_completed);
            lanes.optional_queue_time_us_total = lanes
                .optional_queue_time_us_total
                .saturating_add(c.optional_queue_time_us_total);
            lanes.optional_skipped_backpressure = lanes
                .optional_skipped_backpressure
                .saturating_add(c.optional_skipped_backpressure);
        }
        metrics.sync_transfer_lanes(lanes);
        metrics
    }

    pub fn apply_heartbeat(&mut self, hb: &crate::wire::NodeHeartbeatMsg) -> HeartbeatOutcome {
        let pending = self.cluster.awaiting_online.len();
        let outcome = self.cluster.apply_heartbeat(hb);
        if outcome == HeartbeatOutcome::Accepted {
            if self.cluster.awaiting_online.len() != pending {
                self.invalidate_limits();
                self.prefill_changed = true;
                self.decode_changed = true;
            }
            self.restore_heartbeat(hb.node_id);
            if let Some((prev_inc, prev)) = self
                .node_transfer_lanes
                .insert(hb.node_id, (hb.incarnation, hb.transfer_lanes))
                && prev_inc != hb.incarnation
            {
                Self::fold_retired_transfer_lanes(&mut self.retired_transfer_lanes, prev);
            }
            let now = Instant::now();
            for (id, usage) in &hb.group_usage {
                if let Some(rep) = self
                    .cluster
                    .replica(*id)
                    .filter(|r| r.node_id == hb.node_id)
                    && let Some(resource) = self.resources.get_mut(id)
                {
                    for sample in usage {
                        let (delta, cost_ns) = if let Some(c) =
                            resource.usage.iter_mut().find(|c| c.id == sample.id)
                        {
                            let delta = sample.submitted.saturating_sub(c.submitted);
                            let cost_ns = sample.submitted_ns.saturating_sub(c.submitted_ns);
                            c.submitted_ns = c.submitted_ns.max(sample.submitted_ns);
                            c.submitted = c.submitted.max(sample.submitted);
                            c.completed = c.completed.max(sample.completed);
                            c.aborted = c.aborted.max(sample.aborted);
                            (delta, cost_ns)
                        } else {
                            resource.usage.push(*sample);
                            (sample.submitted, sample.submitted_ns)
                        };
                        // Each registration gets a fresh ReplicaId. A role change
                        // keeps this baseline, including during drain and recovery.
                        if delta == 0 {
                            continue;
                        }
                        self.policy.on_prefill_service(*id, sample.id, cost_ns);
                        if let Some(tier) = self
                            .group_tiers
                            .get(&(rep.model_id().to_owned(), sample.id))
                        {
                            self.group_history
                                .entry((rep.model_id().to_owned(), tier.clone()))
                                .or_insert_with(|| {
                                    capacity::GroupHistory::new(self.accounting_start)
                                })
                                .prefill
                                .add(now, delta);
                        }
                    }
                }
            }
            let unhealthy_replicas: Vec<ReplicaId> = hb
                .replicas
                .iter()
                .filter(|r| {
                    self.cluster.replica(r.replica_id).is_some_and(|rep| {
                        rep.node_id == hb.node_id
                                && r.replica_epoch >= rep.replica_epoch.max(rep.load.replica_epoch)
                                // An unhealthy worker still draining local DMA cannot
                                // acknowledge completion on behalf of its old owner.
                                && !r.draining
                                && !r.healthy
                                && !rep.healthy
                    })
                })
                .map(|r| r.replica_id)
                .collect();
            for rid in unhealthy_replicas {
                if self.execution_group(rid).is_some() {
                    self.retire_nodes(&[hb.node_id], NodeLossReason::WorkloadExited);
                    return outcome;
                }
                self.fail_unhealthy_replica_requests(rid);
            }
            self.refresh_replica_free_kv_slots();
        }
        outcome
    }

    /// Applies an inbound heartbeat and emits [`RouterAction::FenceNode`] back to `from` when the
    /// sender's `(node_id, incarnation)` is dead, deregistered, unknown, or mismatched.
    pub fn on_heartbeat(
        &mut self,
        hb: &crate::wire::NodeHeartbeatMsg,
        from: Option<Addr>,
    ) -> HeartbeatOutcome {
        let outcome = self.apply_heartbeat(hb);
        if let HeartbeatOutcome::Fence { ref reason } = outcome
            && let Some(target_addr) = from
        {
            self.actions.push(RouterAction::FenceNode {
                target_addr,
                msg: FenceNodeMsg {
                    node_id: hb.node_id,
                    incarnation: hb.incarnation,
                    reason: reason.clone(),
                },
            });
        }
        outcome
    }

    /// Enqueues a low-frequency dynamic Prefill assembly configuration update for `replica_id`.
    /// Returns `false` for invalid parameters or an unavailable replica.
    pub fn update_replica_prefill_assembly(
        &mut self,
        replica_id: ReplicaId,
        cfg: PrefillAssemblyConfig,
    ) -> bool {
        if cfg.validate().is_err() {
            return false;
        }
        let Some(rep) = self.cluster.replica(replica_id) else {
            return false;
        };
        if !rep.healthy {
            return false;
        }
        self.actions.push(RouterAction::UpdateReplicaSchedParams {
            node_id: rep.node_id,
            cmd: UpdateReplicaSchedParamsCmd {
                replica_id,
                prefill_assembly: Some(cfg),
                prefill_share_barrier: None,
            },
        });
        true
    }

    fn accepts_model(&self, model: &str) -> bool {
        self.policy.accepts_model(model)
            && self
                .resource_policy
                .as_ref()
                .is_none_or(|p| p.manages_model(model))
    }

    /// Selects a pooled Host `PreprocessWorker` for an incoming request at Gateway.
    pub fn locate_preprocess(
        &mut self,
        req: &LocatePreprocessReq,
    ) -> Option<LocatePreprocessReply> {
        self.locate_preprocess_away(req, None)
    }

    /// Prefer another worker after a failed attempt. The hint never removes
    /// the only healthy route or overrides per-tier admission headroom.
    pub fn locate_preprocess_away(
        &mut self,
        req: &LocatePreprocessReq,
        avoid: Option<&str>,
    ) -> Option<LocatePreprocessReply> {
        if req
            .model_id
            .as_deref()
            .is_some_and(|model| !self.accepts_model(model))
        {
            return None;
        }
        let mut workers: Vec<_> = self
            .cluster
            .preprocess_workers()
            .filter(|w| w.supports_model(req.model_id.as_deref()))
            .collect();
        // Prefer reported headroom before locality. A stale heartbeat must
        // never block a whole pool when a worker has already released work.
        let fits = |w: &&crate::PreprocessWorkerState| {
            let rows = &w.load.headroom;
            rows.binary_search_by(|row| row.tier.as_str().cmp(req.tier.as_str()))
                .ok()
                .and_then(|i| rows.get(i))
                .or_else(|| rows.first().filter(|r| r.tier.is_empty()))
                .is_none_or(|r| {
                    r.requests > 0
                        && r.body_bytes >= req.body_bytes
                        && (!req.has_media_hint || (r.pixels > 0 && r.media_bytes > 0))
                })
        };
        if workers.iter().any(fits) {
            workers.retain(fits);
        }
        if let Some(proc_name) = avoid
            && workers.iter().any(|w| w.proc_name != proc_name)
        {
            workers.retain(|w| w.proc_name != proc_name);
        }
        let view = PreprocessClusterView { workers: &workers };
        let hint = PreprocessHint {
            tier: &req.tier,
            model_id: req.model_id.as_deref(),
            body_bytes: req.body_bytes,
            has_media_hint: req.has_media_hint,
            affinity_key: req.affinity_key,
            gateway_proc: &req.gateway_proc,
        };
        match self.policy.pick_preprocess(&hint, &view) {
            PreprocessDecision::UseWorker(node_id) => {
                let w = workers.into_iter().find(|w| w.node_id == node_id)?;
                let worker_node = w.node_id;
                let worker_proc = w.proc_name.clone();
                let worker_ep = w.ep_name.clone();
                let worker_link_addr = self
                    .cluster
                    .node(worker_node)
                    .and_then(|n| n.link_addr.clone());
                let reply = LocatePreprocessReply {
                    worker_node,
                    worker_proc,
                    worker_ep,
                    worker_link_addr,
                };
                self.cluster
                    .preprocess_worker_mut(worker_node)?
                    .dispatch
                    .charge(Instant::now(), hint.work_units());
                Some(reply)
            }
            PreprocessDecision::Unavailable => None,
        }
    }

    /// Returns a snapshot of healthy cluster capacity and registered cache compatibility domains.
    pub fn cluster_info(&self) -> ClusterInfoReply {
        self.cluster_info_without(&[], &[])
    }

    fn cluster_info_without(
        &self,
        excluded: &[NodeId],
        replicas: &[ReplicaId],
    ) -> ClusterInfoReply {
        let retained =
            |r: &ReplicaState| !excluded.contains(&r.node_id) && !replicas.contains(&r.id);
        let mut healthy_prefill_replicas = 0u32;
        let mut healthy_decode_replicas = 0u32;
        let mut seen_domains: HashSet<(String, CacheDomain)> = HashSet::new();
        let mut cache_domains = Vec::new();
        for rep in self.cluster.all_replicas() {
            if !retained(rep) || !rep.healthy || !self.accepts_model(rep.model_id()) {
                continue;
            }
            if !rep.is_draining() {
                healthy_prefill_replicas += u32::from(rep.role.can_prefill());
                healthy_decode_replicas += u32::from(rep.role.can_decode());
            }
            let key = (rep.model_id().to_string(), rep.domain.clone());
            if seen_domains.insert(key.clone()) {
                cache_domains.push(key);
            }
        }
        let mut routes = Vec::new();
        let standby = self.standby_routes();
        for p in self
            .cluster
            .prefill_replicas()
            .filter(|r| retained(r) && self.accepts_model(r.model_id()))
        {
            let worker = self
                .cluster
                .preprocess_workers()
                .any(|w| !excluded.contains(&w.node_id) && w.supports_model(Some(p.model_id())));
            for d in self.cluster.all_replicas() {
                if !retained(d) || !self.execution_edge(p, d) {
                    continue;
                }
                let current = d
                    .tier
                    .as_ref()
                    .filter(|_| d.role.can_decode() && d.healthy && !d.is_draining());
                let fallback = standby
                    .iter()
                    .filter_map(|(id, t)| (*id == d.id).then_some(t));
                for tier in current
                    .into_iter()
                    .chain(self.returnable_tier(d))
                    .chain(fallback)
                {
                    let route = (
                        p.model_id().to_owned(),
                        tier.clone(),
                        p.domain.clone(),
                        worker,
                    );
                    if !routes.contains(&route) {
                        routes.push(route);
                    }
                }
            }
        }
        routes.sort_by_key(|r| r.2.cache_compat);
        ClusterInfoReply {
            local_routes: self.local_routes(excluded, replicas),
            key_hints: crate::KeyHints {
                physical: self.config.physical,
                usage: self
                    .usage_policy
                    .as_ref()
                    .map(|p| p.preprocess_hint())
                    .unwrap_or_default(),
            },
            routes,
            healthy_prefill_replicas,
            healthy_decode_replicas,
            healthy_preprocess_workers: self
                .cluster
                .preprocess_workers()
                .filter(|w| !excluded.contains(&w.node_id))
                .count() as u32,
            cache_domains,
        }
    }

    /// Handles `HandoffOffloadedMsg` from a Prefill Node Master once D2H transfer into
    /// `HostHandoffStaging` completes, immediately releasing the Prefill GPU lease.
    pub fn on_handoff_offloaded(&mut self, msg: HandoffOffloadedMsg) {
        if let Some(entry) = self.decode_queue.get_mut(msg.req_id) {
            if entry.location != HandoffLocation::Offloading
                || entry.offload_ticket != Some(msg.ticket)
            {
                return;
            }
            entry.offload_ticket = None;
            if msg.ok {
                let p_lease = entry.handoff.prefill_lease;
                if entry.handoff.sealed_pages > 0 {
                    let domain = self
                        .cluster
                        .replica(entry.handoff.prefill_replica)
                        .map(|r| &r.domain)
                        .or(entry.job.cache_domain.as_ref());
                    let pin = domain.and_then(|d| {
                        self.cache
                            .pin_prefix(d, &entry.job.page_keys, entry.handoff.sealed_pages)
                            .ok()
                    });
                    if pin.is_none() {
                        // The source lease remains the only complete cut.
                        if let Some(grant) = entry.staging_grant.take() {
                            self.cluster.free_handoff_staging(&grant);
                        }
                        entry.location = HandoffLocation::OnPrefillGpu;
                        return;
                    }
                    entry.pin = pin;
                }
                if let Some(ref grant) = entry.staging_grant {
                    entry.handoff.tail_pages = grant.tail_slots.clone();
                    entry.handoff.state_slots = grant.state_slots.clone();
                }
                entry.location = HandoffLocation::OffloadedToHost;
                self.release_observed(msg.req_id, p_lease);
            } else {
                if let Some(grant) = entry.staging_grant.take() {
                    self.cluster.free_handoff_staging(&grant);
                }
                entry.location = HandoffLocation::OnPrefillGpu;
            }
            return;
        }
        self.acknowledge(msg.req_id, Ack::Offloaded(msg.ticket));
    }

    pub fn on_grow_lease(&mut self, req: GrowLeaseReq) -> GrowLeaseReply {
        if req.additional_pages == 0
            || !self
                .active
                .get(&req.req_id)
                .is_some_and(|state| state.owns_lease(req.lease))
        {
            return GrowLeaseReply {
                granted: Vec::new(),
                exhausted: true,
            };
        }
        let owner_replica = match self.active.get(&req.req_id) {
            Some(RequestState::Prefill(p)) if p.p.lease == req.lease => Some(p.p.replica),
            Some(RequestState::Prefill(p)) => p
                .binding
                .as_ref()
                .and_then(|b| b.d.as_ref())
                .filter(|d| d.lease == req.lease)
                .map(|d| d.replica),
            Some(RequestState::Generation(g)) if g.d.lease == req.lease => Some(g.d.replica),
            _ => None,
        };
        // Admission is closed during a finish drain, but an existing Decode
        // still needs page grants to reach its normal end of sequence.
        let finishing = matches!(self.active.get(&req.req_id),
            Some(RequestState::Generation(g)) if self.finishing_requests(g.d.node));
        if !finishing
            && self.workspace.under_pressure()
            && let Some(replica) = owner_replica
            && let Some(rep) = self.cluster.replica(replica)
            && let Some(held) = self.cache.lease_capacity(req.lease)
            && req.first_page <= held
            && let Some(end) = req.first_page.checked_add(req.additional_pages)
            && let Some((plan, available)) =
                self.workspace
                    .known_deficit(&self.cache, rep, end.saturating_sub(held))
        {
            self.note_shortage("grow", req.req_id, replica, plan, available, false);
            self.request_reclaim(plan);
            return GrowLeaseReply {
                granted: Vec::new(),
                exhausted: true,
            };
        }
        let reply = match self.cache.grow_owned(
            req.lease,
            Some(req.first_page),
            req.additional_pages,
            finishing,
        ) {
            Ok(granted) => GrowLeaseReply {
                granted,
                exhausted: false,
            },
            Err(ClusterCacheError::Exhausted {
                pool,
                kind,
                requested,
                available,
            }) if !finishing => {
                let plan = ReclaimPlan {
                    pool,
                    kind,
                    target_free: requested,
                    max_nodes: 64,
                };
                if let Some(replica) = owner_replica {
                    self.note_shortage("grow", req.req_id, replica, plan, available, false);
                }
                let retry = self.request_reclaim(plan);
                match retry.then(|| {
                    self.cache.grow_owned(
                        req.lease,
                        Some(req.first_page),
                        req.additional_pages,
                        false,
                    )
                }) {
                    Some(Ok(granted)) => GrowLeaseReply {
                        granted,
                        exhausted: false,
                    },
                    _ => GrowLeaseReply {
                        granted: Vec::new(),
                        exhausted: true,
                    },
                }
            }
            Err(_) => GrowLeaseReply {
                granted: Vec::new(),
                exhausted: true,
            },
        };
        if let Some(replica_id) = owner_replica {
            self.refresh_replica_slots(replica_id);
        }
        reply
    }

    /// Completes one Source-Push eviction or KV-migration ticket, wakes any upstream pools that
    /// were blocked waiting for space in `freed_pool`, and advances active KV migration tasks.
    pub fn on_reclaim_done(&mut self, msg: ReclaimDoneMsg) {
        let (ok, executor) = self.io_fences.finish_move(msg.ticket, msg.ok);
        // Delivery only establishes ordering. A negative receipt can mean
        // import failed, even if this move reused a previous announcement.
        if !ok && let Some(node) = executor {
            self.node_known_regions.remove(&node);
        }
        let result = self.cache.finish_move_report(msg.ticket, ok);
        if let Ok(Some(m)) = &result
            && m.reclaim
            && (m.committed || !m.transport_ok)
        {
            self.record_reclaim_result(m.pool, m.committed);
        }
        self.migrations
            .on_ticket_done(msg.ticket, matches!(&result, Ok(Some(m)) if m.committed));
        if let Ok(Some(m)) = result
            && m.committed
            && let Some(waiters) = self.blocked_waiters.remove(&m.pool)
        {
            for (plan, bytes) in waiters {
                self.workspace.wake(plan.pool, plan.kind);
                let _ = self.drive_reclaim_chain_inner(plan, 0, &mut HashSet::new(), bytes);
            }
        }
        self.drive_migrations();
        self.drive_operations(Instant::now(), &mut || false);
    }

    /// Install the model's accounting policy before accepting any requests.
    pub fn with_usage_policy(mut self, policy: impl crate::UsagePolicy + 'static) -> Self {
        assert!(self.accounting.is_empty());
        self.usage_policy = Some(Box::new(policy));
        self
    }

    pub fn on_trim_salt(&mut self, req: &TrimSaltReq) -> TrimSaltReply {
        self.usage_policy
            .as_mut()
            .map(|p| p.trim(req))
            .unwrap_or_default()
    }

    /// Drives one full scheduling tick: heartbeat timeout scan, Decode tier dispatch,
    /// Prefill shared-pool dispatch, selective-tier KV evacuation, drain completion checks,
    /// and periodic multi-level KV eviction & accounting maintenance.
    pub fn step(&mut self) {
        self.decode_sweep.clear();
        self.decode_changed = false;
        self.step_budgeted(usize::MAX, usize::MAX, &mut || false);
    }

    /// Earliest clock-driven work. Pending policy decisions are also revisited
    /// by the Source's periodic tick, independently of maintenance deadlines.
    pub fn next_deadline(&self) -> Option<Instant> {
        let reclaim = (!self.config.reclaim_interval.is_zero())
            .then(|| self.last_reclaim.checked_add(self.config.reclaim_interval))
            .flatten();
        let heartbeat = self
            .config
            .heartbeat_timeout
            .filter(|d| !d.is_zero())
            .and(self.heartbeat_check);
        let pin = self
            .prefill_queue
            .next_pin_expiry(self.config.queue_pin_ttl);
        [
            reclaim,
            heartbeat,
            pin,
            self.queue_deadline(),
            self.next_role_sample.filter(|_| !self.migration_frozen()),
        ]
        .into_iter()
        .flatten()
        .chain(
            self.role_changes
                .values()
                .filter_map(roles::RoleChange::deadline),
        )
        .chain(self.workspace.next_retry())
        .chain(self.next_offload)
        .chain(self.prefix_retry_at)
        .chain(self.next_seal_expiry)
        .chain(self.bound_decode_leases.next_deadline())
        .chain(self.movement.deadline())
        .chain(self.management_deadline())
        .chain(
            self.cluster_policy_deadline()
                .filter(|_| !self.migration_frozen()),
        )
        .chain(self.migrations.next_deadline())
        .min()
    }

    fn step_budgeted(
        &mut self,
        decode: usize,
        prefill: usize,
        charge: &mut impl FnMut() -> bool,
    ) -> bool {
        let now = Instant::now();
        let standalone = !self.workspace.collecting;
        if standalone {
            self.begin_workspace(now);
        }
        if obs::enabled() {
            self.observe_queues(now);
        }
        self.expire_handoff_receipts(now);
        self.expire_seal_finishes(now);
        self.check_health(now);
        if !self.migration_frozen() {
            self.drive_cluster_policy(now);
        }
        let more_expiry = self.expire_placements(now, prefill, decode, charge);
        let more_pins = self.expire_prefill_queue_pins(now, standalone, charge);
        self.refresh_replica_free_kv_slots();
        self.sample_resource_policy(now);
        self.check_moves(now);
        let more_roles = self.drive_role_changes(now);
        let more_decode = self.drive_decode(decode, charge);
        let more_leads = self.drive_pending_lead_binds(charge);
        let more_prefill = self.drive_prefill(prefill, charge);
        if !self.migration_frozen() {
            self.sample_role_policy(now);
        }
        self.drive_migrations();
        let more_operations = self.drive_operations(now, charge);
        let freed = self.flush_reclaim();
        self.workspace.collecting = !standalone;
        more_expiry
            || more_pins
            || more_roles
            || more_operations
            || more_decode
            || more_prefill
            || more_leads
            || freed
    }

    fn expire_prefill_queue_pins(
        &mut self,
        now: Instant,
        standalone: bool,
        charge: &mut impl FnMut() -> bool,
    ) -> bool {
        // A synchronized TTL can expire the whole queue. Unpinning a long
        // prefix may itself be expensive, so honor the shared loop budget.
        const LIMIT: usize = 64;
        let ttl = self.config.queue_pin_ttl;
        let mut released = 0;
        while let Some(pin) = self.prefill_queue.pop_expired_pin(now, ttl) {
            let _ = self.cache.unpin_prefix(pin);
            released += 1;
            if !standalone && (charge() || released == LIMIT) {
                return self
                    .prefill_queue
                    .next_pin_expiry(ttl)
                    .is_some_and(|at| at <= now);
            }
        }
        false
    }

    /// Forces one cache maintenance pass (reclaim and accounting), useful in tests and backpressure.
    pub fn drive_cache_maintenance(&mut self) {
        let pools = self.cache.pool_occupancies();
        // Reuse the maintenance snapshot. Scraping must not scan live page directories.
        if obs::enabled() && self.last_pool_sample.elapsed() >= Duration::from_secs(1) {
            self.last_pool_sample = Instant::now();
            let (mut quota, mut used) = (0u64, 0u64);
            for pool in &pools {
                quota += u64::from(pool.quota);
                used += u64::from(pool.used);
            }
            obs::gauge("kv_pool_capacity_slots", quota as f64);
            obs::gauge("kv_pool_used_slots", used as f64);
        }
        let plans = self.policy.plan_reclaim(&CachePoolView { pools: &pools });
        for plan in plans {
            let _ = self.drive_reclaim_chain(plan, 0);
        }
        if let Some(policy) = self.usage_policy.as_mut() {
            policy.maintain();
        }
    }

    /// Runs one reclaim plan and cascades down `blocked` downstream pools (synchronously retrying
    /// when a leaf pool frees space immediately, or registering event-driven `blocked_waiters`
    /// when an intermediate pool executes asynchronous migrations).
    pub fn drive_reclaim_chain(&mut self, plan: ReclaimPlan, depth: u8) -> ReclaimOutcome {
        let mut visited = HashSet::new();
        self.drive_reclaim_chain_inner(plan, depth, &mut visited, None)
    }

    fn drive_reclaim_chain_inner(
        &mut self,
        plan: ReclaimPlan,
        depth: u8,
        visited: &mut HashSet<PoolId>,
        bytes: Option<u64>,
    ) -> ReclaimOutcome {
        if depth >= MAX_RECLAIM_CHAIN_DEPTH || !visited.insert(plan.pool) {
            return ReclaimOutcome::default();
        }
        if self.workspace.collecting {
            self.workspace.enqueue(plan, bytes);
            return ReclaimOutcome::default();
        }
        let (plan, bytes) = if self.workspace.draining {
            let Some(demand) = self.workspace.take(plan, bytes) else {
                return ReclaimOutcome::default();
            };
            demand
        } else {
            (plan, bytes)
        };
        if let Some(out) = self.workspace.paused(&self.cache, plan.pool, plan.kind) {
            let out = out.clone();
            self.report_pressure(plan, &out);
            return out;
        }
        let mut out = self.reclaim_pass(plan, bytes);
        self.report_pressure(plan, &out);
        self.workspace.record(&self.cache, plan, &out);

        if let Some(next_pool) = out.blocked {
            let kind = out.blocked_kind.unwrap_or(plan.kind);
            let next_target = self
                .cache
                .pool_kind_quota(next_pool, kind)
                .map(|q| (q / 4).max(1))
                .unwrap_or(plan.target_free)
                .max(plan.target_free);
            let sub_plan = ReclaimPlan {
                pool: next_pool,
                kind,
                target_free: if out.blocked_bytes.is_some() {
                    1
                } else {
                    next_target
                },
                max_nodes: plan.max_nodes,
            };
            let sub =
                self.drive_reclaim_chain_inner(sub_plan, depth + 1, visited, out.blocked_bytes);
            if sub.freed > 0 {
                self.workspace.wake(plan.pool, plan.kind);
            }
            if sub.freed > 0 && !self.workspace.draining {
                // Embedded callers can consume synchronous downstream relief immediately.
                let retry = self.reclaim_pass(plan, bytes);
                self.workspace.record(&self.cache, plan, &retry);
                out.progress = retry.progress;
                out.nodes_scanned += retry.nodes_scanned;
                out.downstream_nodes += retry.downstream_nodes;
                out.pages_removed += retry.pages_removed;
                out.pressure_pages_removed += retry.pressure_pages_removed;
                out.moves += retry.moves;
                out.tickets += retry.tickets;
                out.freed += retry.freed;
                out.batches.extend(retry.batches);
                out.blocked = retry.blocked;
                out.blocked_kind = retry.blocked_kind;
                out.blocked_bytes = retry.blocked_bytes;
            }
            if out.blocked == Some(next_pool)
                && (sub.blocked.is_some()
                    || self.cache.reclaim_stats(next_pool).moves_in_flight > 0)
            {
                let waiters = self.blocked_waiters.entry(next_pool).or_default();
                if let Some((waiting, _)) = waiters
                    .iter_mut()
                    .find(|(w, b)| w.pool == plan.pool && w.kind == plan.kind && *b == bytes)
                {
                    waiting.target_free = waiting.target_free.max(plan.target_free);
                    waiting.max_nodes = waiting.max_nodes.max(plan.max_nodes);
                } else {
                    waiters.push((plan, bytes));
                }
            }
        }
        out
    }

    /// Periodic, demand-driven and cascading retries share the same reservations.
    fn reclaim_pass(&mut self, mut plan: ReclaimPlan, bytes: Option<u64>) -> ReclaimOutcome {
        let stats = self.cache.reclaim_stats(plan.pool);
        let pending = stats.moves_in_flight;
        let mut limit = self.config.max_inflight_reclaim_moves_per_pool.max(1);
        if let Some(backoff) = self.reclaim_backoff.get_mut(&plan.pool) {
            let Some(window) = backoff.window(Instant::now(), pending, limit) else {
                obs::count("kv_reclaim_paused_total", 1);
                return ReclaimOutcome {
                    progress: crate::ReclaimProgress::Pending,
                    ..Default::default()
                };
            };
            limit = window;
        }
        // One scanned radix node creates at most one native ticket. Bound
        // small independent transfers as well as long compressed branches.
        let tickets = stats.tickets_started - stats.tickets_committed - stats.tickets_aborted;
        plan.max_nodes = plan.max_nodes.saturating_sub(tickets as u32);
        if pending >= limit || plan.max_nodes == 0 {
            obs::count("kv_reclaim_window_full_total", 1);
            return ReclaimOutcome {
                progress: crate::ReclaimProgress::Pending,
                ..Default::default()
            };
        }
        let out = self
            .cache
            .reclaim_sized(&self.cluster, plan, bytes, limit - pending);
        for batch in &out.batches {
            let (region_exports, peer_addrs) =
                self.collect_missing_exports(batch.exec_node, &batch.copies);
            self.actions.push(RouterAction::ReclaimMove {
                node_id: batch.exec_node,
                cmd: ReclaimMoveCmd {
                    ticket: batch.ticket,
                    copies: batch.copies.clone(),
                    region_exports,
                    peer_addrs,
                },
            });
        }
        out
    }

    fn record_reclaim_result(&mut self, pool: crate::ids::PoolId, committed: bool) {
        if committed && !self.reclaim_backoff.contains_key(&pool) {
            return;
        }
        let base = self.config.reclaim_interval.max(Duration::from_millis(10));
        let entry = self.reclaim_backoff.entry(pool).or_default();
        if !committed && entry.until.is_none() {
            obs::count("kv_reclaim_backoffs_total", 1);
        }
        entry.record(committed, base, Instant::now());
        if entry.score == 0 {
            self.reclaim_backoff.remove(&pool);
        }
    }

    fn collect_missing_region_exports(
        &mut self,
        target_node: NodeId,
        region_ids: impl IntoIterator<Item = RegionId>,
    ) -> (Vec<RegionExport>, Vec<(NodeId, String)>) {
        let mut exports = Vec::new();
        let mut peer_addrs = Vec::new();
        let mut seen_peers = HashSet::new();
        let known = self.node_known_regions.entry(target_node).or_default();

        for rid in region_ids {
            let Some(meta) = self.cluster.region(rid) else {
                continue;
            };
            if meta.node == target_node || meta.exports.is_empty() {
                continue;
            }
            if known.insert(rid) {
                exports.extend(meta.exports.iter().cloned());
                for shard in &meta.exports {
                    if seen_peers.insert(shard.node)
                        && let Some(owner) = self.cluster.node(shard.node)
                    {
                        peer_addrs.push((shard.node, owner.transport_peer_addr.clone()));
                    }
                }
            }
        }
        (exports, peer_addrs)
    }

    fn collect_missing_exports(
        &mut self,
        target_node: NodeId,
        copies: &[SlotCopy],
    ) -> (Vec<RegionExport>, Vec<(NodeId, String)>) {
        let region_ids = copies.iter().flat_map(|c| [c.src.region, c.dst.region]);
        self.collect_missing_region_exports(target_node, region_ids)
    }

    /// Rolls back `node_known_regions` for `exports` whose control message failed to deliver
    /// so a subsequent dispatch re-includes those descriptors.
    pub fn unmark_known_regions(&mut self, node_id: NodeId, exports: &[RegionExport]) {
        if exports.is_empty() {
            return;
        }
        if let Some(known) = self.node_known_regions.get_mut(&node_id) {
            for e in exports {
                known.remove(&e.region);
            }
        }
    }

    /// Rolls back every region owned by `owner_node` from `target_node`'s known-region cache
    /// so subsequent dispatches re-export them after a transient remote import or push failure.
    pub(super) fn unmark_peer_known_regions(&mut self, target_node: NodeId, owner_node: NodeId) {
        if target_node == owner_node {
            return;
        }
        let Some(known) = self.node_known_regions.get_mut(&target_node) else {
            return;
        };
        known.retain(|rid| {
            self.cluster
                .region(*rid)
                .is_none_or(|meta| meta.node != owner_node)
        });
    }

    fn matches_handoff(&self, entry: &crate::DecodeQueueEntry, rep: &ReplicaState) -> bool {
        let producer = entry.handoff.prefill_replica;
        entry.job.compatible(rep)
            && self.eligible(&entry.job, rep)
            && self.prompt_fits(rep, &entry.job)
            && producer != rep.id
            && (entry.location != HandoffLocation::OffloadedToHost
                || entry
                    .handoff
                    .tail_pages
                    .iter()
                    .chain(&entry.handoff.state_slots)
                    .all(|(kind, src)| {
                        rep.workspace_regions
                            .get(usize::from(kind.0))
                            .is_some_and(|&dst| self.cluster.can_transfer(src.region, dst))
                    }))
            && self
                .cluster
                .replica(producer)
                .is_some_and(|p| self.execution_edge(p, rep))
    }

    /// A release and a lead trigger can arrive in the same poll before the next
    /// Decode sweep. Keep just enough capacity for already runnable transfers.
    fn can_reserve_decode(&self, rep: &ReplicaState, demand: &mut DecodeDemand) -> bool {
        if !self.can_admit_decode(rep) {
            return false;
        }
        let Some(tier) = rep.tier.as_ref() else {
            return false;
        };
        let slots = ReplicaResource::free_decode_slots(self.resources.get(&rep.id), rep) as usize;
        if self.decode_queue.tier_len(tier) < slots {
            return true;
        }
        if let Some(&(limit, matches)) = demand.counts.get(&rep.id)
            && (matches < limit || slots <= limit)
        {
            return matches < slots;
        }
        let matches = self
            .decode_queue
            .iter_tier(tier)
            .filter(|entry| {
                entry.location != HandoffLocation::Offloading
                    && !self.retiring.contains_key(&entry.job.req_id)
                    && self.matches_handoff(entry, rep)
            })
            .take(slots)
            .count();
        demand.counts.insert(rep.id, (slots, matches));
        matches < slots
    }

    fn drive_pending_lead_binds(&mut self, charge: &mut impl FnMut() -> bool) -> bool {
        use std::ops::Bound::{Excluded, Included, Unbounded};
        // A fixed slice also bounds work for callers without a shared loop budget.
        const LIMIT: usize = 8;
        let Some(&last) = self.pending_lead_binds.last() else {
            self.lead_cursor = None;
            self.lead_changed = false;
            return false;
        };
        // Freeze the tail so new arrivals cannot indefinitely postpone wraparound.
        let (start, end) = self
            .lead_cursor
            .take()
            .map_or((Unbounded, last), |(id, end)| (Excluded(id), end));
        let ids: Vec<_> = self
            .pending_lead_binds
            .range((start, Included(end)))
            .take(LIMIT)
            .copied()
            .collect();
        let mut demand = DecodeDemand::default();
        for req_id in ids {
            self.lead_cursor = Some((req_id, end));
            let trigger = match self.active.get(&req_id) {
                Some(RequestState::Prefill(p)) if p.binding.is_none() => p.pending_lead,
                _ => None,
            };
            match trigger {
                Some(t) if t.after_receive <= self.received_events => self.try_lead_bind_decode(
                    req_id,
                    t.computed_tokens,
                    t.remaining_tokens,
                    t.ready_full_pages,
                    t.remaining_steps_est,
                    &mut demand,
                ),
                Some(_) => {}
                None => {
                    self.pending_lead_binds.remove(&req_id);
                }
            }
            if charge() {
                break;
            }
        }
        if self.lead_cursor.is_some_and(|(id, end)| id < end) {
            return true;
        }
        self.lead_cursor = None;
        std::mem::take(&mut self.lead_changed) && !self.pending_lead_binds.is_empty()
    }

    /// Bind a Decode target only after the producing worker reports its local progress.
    fn try_lead_bind_decode(
        &mut self,
        req_id: ReqId,
        computed_tokens: u32,
        remaining_tokens: u32,
        ready_full_pages: u32,
        remaining_steps_est: u32,
        demand: &mut DecodeDemand,
    ) {
        // Hold the producer's route while it waits for a movement credit.
        // A new target would recreate the very dependency blocking its cut.
        if self.movement.owners.contains_key(&req_id)
            || self.retiring.contains_key(&req_id)
            || matches!(self.active.get(&req_id), Some(RequestState::Prefill(p))
                if p.binding.is_none() && self.role_changes.get(&p.p.replica).is_some_and(|op|
                    op.evacuation.is_some() && op.command.role == ReplicaRole::Decode)
                    && self.can_redirect_producer(p.p.replica, p))
        {
            if let Some(RequestState::Prefill(p)) = self.active.get_mut(&req_id) {
                p.pending_lead = None;
            }
            self.pending_lead_binds.remove(&req_id);
            return;
        }
        if let Some(RequestState::Prefill(state)) = self.active.get_mut(&req_id)
            && let Some(binding) = state.binding.as_mut()
        {
            if !binding.may_extend() {
                return;
            }
            let Some(d) = &binding.d else { return };
            let job = &state.job;
            let prefill_node = &state.p.node;
            let prefill_replica = &state.p.replica;
            let decode_node = &d.node;
            let decode_replica = &d.replica;
            let decode_lease = &d.lease;
            let transferred_pages = &mut binding.transferred;
            let view = PrefillProgressView {
                req_id,
                model_id: &job.model_id,
                tier: &job.tier,
                prompt_tokens: job.tokens.len() as u32,
                computed_tokens,
                remaining_tokens,
                ready_full_pages,
                transferred_pages: *transferred_pages,
                remaining_steps_est,
                selected_decode: Some(*decode_replica),
            };
            if let PreTransferAction::TransferUpTo { full_pages } =
                self.policy.plan_pre_transfer(&view)
                && full_pages > *transferred_pages
            {
                let prev_transferred = *transferred_pages;
                *transferred_pages = full_pages;
                let p_node = *prefill_node;
                let p_rep = *prefill_replica;
                let d_node_id = *decode_node;
                let d_rep_id = *decode_replica;
                let d_lease = *decode_lease;
                if let Some(d_node) = self.cluster.node(d_node_id) {
                    self.actions.push(RouterAction::BindDecodeTarget {
                        node_id: p_node,
                        cmd: BindDecodeTargetCmd {
                            striped_kinds: Vec::new(),
                            prefill_lease: state.p.lease,
                            req_id,
                            replica_id: p_rep,
                            decode_node: d_node_id,
                            decode_replica: d_rep_id,
                            decode_proc: d_node.proc_name.clone(),
                            decode_ep: d_node.control_ep.clone(),
                            decode_link_addr: d_node.link_addr.clone(),
                            decode_lease: d_lease,
                            skip_pages: prev_transferred,
                            pre_transfer_up_to: full_pages,
                            page_tables: Vec::new(),
                            tail_slots: Vec::new(),
                            state_slots: Vec::new(),
                            region_exports: Vec::new(),
                            peer_addrs: Vec::new(),
                        },
                    });
                }
            }
            return;
        }

        let (decode_replica, decode_pages) = {
            let Some(RequestState::Prefill(state)) = self.active.get(&req_id) else {
                return;
            };
            let job = &state.job;
            let prefill_node = &state.p.node;
            let prefill_replica = &state.p.replica;
            let prompt_tokens = job.tokens.len() as u32;
            let progress_view = PrefillProgressView {
                req_id,
                model_id: &job.model_id,
                tier: &job.tier,
                prompt_tokens,
                computed_tokens,
                remaining_tokens,
                ready_full_pages,
                transferred_pages: 0,
                remaining_steps_est,
                selected_decode: None,
            };
            if self.policy.should_select_decode(&progress_view) == DecodeSelectAction::Defer {
                self.pending_lead_binds.remove(&req_id);
                return;
            }
            let trigger = request::PendingLeadTrigger {
                after_receive: 0,
                computed_tokens,
                remaining_tokens,
                ready_full_pages,
                remaining_steps_est,
            };
            // A short remaining prompt can still be waiting for a large
            // gather. Only tie up a recallable producer on evidence that
            // its peer has reached the last chunk or submitted the tail.
            let near_commit = remaining_steps_est <= 1
                && (ready_full_pages > 0
                    || self
                        .cluster
                        .replica(*prefill_replica)
                        .and_then(|p| p.prefill_work.get(&state.p.lease))
                        .is_some_and(|w| {
                            !w.loading && w.submitted > 0 && w.submitted == w.remaining
                        }));
            let replicas: Vec<&ReplicaState> =
                self.cluster
                    .decode_candidates(&job.tier, self.policy.decode_slot_sources(&job.tier))
                    .filter(|r| {
                        if !near_commit
                            && self.resources.get(&r.id).is_some_and(|b| {
                                b.base_role == ReplicaRole::Prefill
                                    && b.allows_move(r.role, b.base_role)
                            })
                        {
                            return false;
                        }
                        (!self.workspace.pool_paused(&self.cache, r)
                            || self.cache.pool_available_min(r.workspace_pool).is_some_and(
                                |free| free >= prompt_tokens.div_ceil(r.domain.page_tokens.max(1)),
                            ))
                            && self.permits_early_decode(r, &job.tier)
                            && self.can_reserve_decode(r, demand)
                            && self.has_free_handoff_slot(r)
                            && job.compatible(r)
                            && self.eligible(job, r)
                            && self.prompt_fits(r, job)
                            && r.id != *prefill_replica
                            && self
                                .cluster
                                .replica(*prefill_replica)
                                .is_some_and(|p| self.execution_edge(p, r))
                    })
                    .collect();
            if replicas.is_empty() {
                if let Some(RequestState::Prefill(state)) = self.active.get_mut(&req_id) {
                    state.pending_lead = Some(trigger);
                    self.pending_lead_binds.insert(req_id);
                }
                return;
            }
            let replica_local_prefix_pages = self
                .cache
                .workspace_chain_prefixes(&job.page_keys, &replicas);
            let tier_view = DecodeTierView {
                tier: &job.tier,
                replicas: &replicas,
                replica_local_prefix_pages: &replica_local_prefix_pages,
            };
            let job_view = DecodeJobView {
                req_id,
                model_id: &job.model_id,
                tier: &job.tier,
                priority: job.priority,
                prompt_tokens,
                max_new_tokens: job.max_new_tokens,
                prefill_node: *prefill_node,
                prefill_replica: self.cluster.replica(*prefill_replica),
                location: HandoffLocation::OnPrefillGpu,
                wait_time: Duration::ZERO,
                policy_meta: &job.policy_meta,
            };
            match self
                .policy
                .schedule_with_resources(&job_view, &tier_view, &self.resources)
            {
                DecodeDecision::Dispatch {
                    replica_id,
                    decode_pages,
                } if replicas.iter().any(|r| r.id == replica_id) => (replica_id, decode_pages),
                _ => {
                    if let Some(RequestState::Prefill(state)) = self.active.get_mut(&req_id) {
                        state.pending_lead = Some(trigger);
                        self.pending_lead_binds.insert(req_id);
                    }
                    return;
                }
            }
        };

        if let Some(RequestState::Prefill(state)) = self.active.get_mut(&req_id) {
            state.pending_lead = Some(request::PendingLeadTrigger {
                after_receive: 0,
                computed_tokens,
                remaining_tokens,
                ready_full_pages,
                remaining_steps_est,
            });
            self.pending_lead_binds.insert(req_id);
        }

        let mut retried = false;
        let (admitted_d, prompt_pages, pt) = loop {
            let Some(d_rep) = self.cluster.replica(decode_replica) else {
                return;
            };
            if self.cluster.node(d_rep.node_id).is_none() {
                return;
            }
            let admit_outcome = {
                let Some(RequestState::Prefill(state)) = self.active.get(&req_id) else {
                    return;
                };
                let job = &state.job;
                let prefill_matched_pages = &state.matched;
                let pt = d_rep.capabilities.page_tokens.max(1) as usize;
                let prompt_pages = job.tokens.len().div_ceil(pt) as u32;
                let total_pages = self
                    .workspace_capacity(d_rep)
                    .min(prompt_pages.saturating_add(decode_pages));
                let private_handoff: Vec<(KindId, u32)> = d_rep
                    .domain
                    .kinds_with(Coverage::Handoff)
                    .map(|k| (k, 1))
                    .collect();
                let local_on_d = if job.page_keys.is_empty() {
                    0
                } else {
                    self.cache
                        .chain_local_contiguous(
                            &d_rep.domain,
                            d_rep.workspace_pool,
                            &job.page_keys,
                            job.page_keys.len() as u32,
                            &[],
                        )
                        .1
                };
                // Reuse pages already resident locally on D or matched before Prefill began; newly
                // computed Prefill pages are pushed directly by P via P-Push RDMA WRITE.
                let max_use_pages = (*prefill_matched_pages)
                    .max(local_on_d)
                    .min(job.page_keys.len() as u32);
                let params = AdmitParams {
                    domain: &d_rep.domain,
                    workspace: d_rep.workspace_pool,
                    dst_node: d_rep.node_id,
                    keys: &job.page_keys,
                    max_use_pages,
                    need_boundary: &[],
                    total_pages,
                    private_slots: &private_handoff,
                    snapshots: None,
                    accounted_pages: job.page_keys.len() as u32,
                };
                let policy = &self.policy;
                self.cache
                    .admit(&self.cluster, &params, |dst_node, cands| {
                        policy.select_load_source(dst_node, cands)
                    })
                    .map(|admitted| (admitted, prompt_pages, pt))
            };

            match admit_outcome {
                Ok(v) => break v,
                Err(ClusterCacheError::Exhausted {
                    pool,
                    kind,
                    requested,
                    available,
                }) => {
                    let plan = ReclaimPlan {
                        pool,
                        kind,
                        target_free: requested,
                        max_nodes: 64,
                    };
                    if retried {
                        return;
                    }
                    self.note_shortage("lead_bind", req_id, decode_replica, plan, available, false);
                    if self.request_reclaim(plan) {
                        retried = true;
                        continue;
                    }
                    return;
                }
                Err(_) => return,
            }
        };
        let Some(d_rep) = self.cluster.replica(decode_replica) else {
            return;
        };
        let Some(d_node_info) = self.cluster.node(d_rep.node_id) else {
            return;
        };

        let Some(RequestState::Prefill(mut state)) = self.active.remove(&req_id) else {
            unreachable!()
        };
        let job = &state.job;
        let prefill_node = state.p.node;
        let prefill_replica = state.p.replica;
        let prefill_lease = state.p.lease;
        let prompt_tokens_u32 = state.usage.prompt_tokens;
        let decode_node = d_rep.node_id;
        // Only receipt-aware targets fence publication on successful D activation.
        let striped_kinds = if prompt_pages > 256
            && prefill_node != decode_node
            && self.registration(decode_replica).is_some()
            && let Some(p) = self.cluster.replica(prefill_replica)
            && p.capabilities.has_feature(crate::wire::STRIPED_PUSH_V1)
            && d_rep.capabilities.has_feature(crate::wire::STRIPED_PUSH_V1)
        {
            d_rep
                .domain
                .kinds_with(Coverage::EveryPage)
                .filter(|&kind| {
                    let i = usize::from(kind.0);
                    let src = &p.capabilities.kv_kinds[i];
                    let dst = &d_rep.capabilities.kv_kinds[i];
                    src.is_replicated()
                        && dst.is_replicated()
                        && src.schema.storage == keel_engine_protocol::CacheStorage::Fixed
                        && dst.schema.storage == keel_engine_protocol::CacheStorage::Fixed
                        && src.schema.layout == dst.schema.layout
                        && src.schema.rank_groups.is_empty()
                        && dst.schema.rank_groups.is_empty()
                        && src.ranks.len() > 1
                        && src.can_direct_copy_to(dst)
                        && [p, d_rep].iter().all(|rep| {
                            rep.workspace_regions
                                .get(i)
                                .and_then(|id| self.cluster.region(*id))
                                .is_some_and(|region| {
                                    region.exports.iter().all(|e| e.node == rep.node_id)
                                })
                        })
                })
                .collect()
        } else {
            Vec::new()
        };
        let role_generation = d_rep.role_generation;
        let decode_proc = d_node_info.proc_name.clone();
        let decode_ep = d_node_info.control_ep.clone();
        let decode_link_addr = d_node_info.link_addr.clone();

        // Enforce SelectDecode <= PreTransfer: plan_pre_transfer is only called after D is selected
        // and admitted.
        let bound_view = PrefillProgressView {
            req_id,
            model_id: &job.model_id,
            tier: &job.tier,
            prompt_tokens: prompt_tokens_u32,
            computed_tokens,
            remaining_tokens,
            ready_full_pages,
            transferred_pages: admitted_d.matched_pages,
            remaining_steps_est,
            selected_decode: Some(decode_replica),
        };
        let pre_transfer_up_to = match self.policy.plan_pre_transfer(&bound_view) {
            PreTransferAction::TransferUpTo { full_pages } => {
                full_pages.max(admitted_d.matched_pages)
            }
            PreTransferAction::Defer => admitted_d.matched_pages,
        };

        let full_count = job.tokens.len() / pt;
        self.cache
            .set_lease_prompt_full_pages(admitted_d.lease, full_count as u32);
        let tail_slots: Vec<(KindId, SlotRef)> = admitted_d
            .page_tables
            .iter()
            .filter_map(|(kind, tbl)| tbl.get(full_count).map(|&slot| (*kind, slot)))
            .collect();
        let state_slots: Vec<(KindId, SlotRef)> = admitted_d
            .private_slots
            .iter()
            .copied()
            .filter(|(kind, _)| {
                d_rep
                    .domain
                    .kinds_with(Coverage::Handoff)
                    .any(|k| k == *kind)
            })
            .collect();

        // A producer can finish without accepting the binding. Other requests
        // must not depend on a prefix load that this alone would cancel.
        if let Some(ticket) = admitted_d.load_ticket {
            self.cache.close_load_to_joiners(ticket);
        }
        let allocation = Allocation::acquire(
            self,
            req_id,
            job.tier.clone(),
            decode_node,
            decode_replica,
            &admitted_d,
            Charge::Reserved(u64::from(prompt_tokens_u32)),
        );
        let prompt_usage = state.usage;

        let (d_region_exports, d_peer_addrs) =
            self.collect_missing_exports(decode_node, &admitted_d.owned_loads);

        let target_d_regions = admitted_d
            .page_tables
            .iter()
            .flat_map(|(_, tbl)| tbl.iter().map(|s| s.region))
            .chain(tail_slots.iter().map(|(_, s)| s.region))
            .chain(state_slots.iter().map(|(_, s)| s.region));
        let (p_region_exports, p_peer_addrs) =
            self.collect_missing_region_exports(prefill_node, target_d_regions);

        let d_frontier_capture = !state.gather_clamped
            && !self.cache.lease_conflicted(prefill_lease)
            && self
                .cluster
                .replica(decode_replica)
                .is_some_and(|r| self.cache.has_frontier_pools(&r.domain));
        let prepare_cmd = PrepareDecodeCmd {
            striped_kinds: striped_kinds.clone(),
            role_generation,
            replica_id: decode_replica,
            job: (**job).clone(),
            lease: admitted_d.lease,
            prefill_node,
            prefill_replica,
            prefill_lease,
            prompt_pages,
            matched_pages: admitted_d.matched_pages,
            prompt_usage,
            page_tables: admitted_d.page_tables.clone(),
            boundary_slots: admitted_d.boundary_slots,
            private_slots: admitted_d.private_slots,
            loads: admitted_d.owned_loads,
            shared_tickets: admitted_d.shared_tickets,
            load_ticket: admitted_d.load_ticket,
            region_exports: d_region_exports,
            peer_addrs: d_peer_addrs,
            frontier_capture: d_frontier_capture,
        };
        let bind_cmd = BindDecodeTargetCmd {
            striped_kinds,
            prefill_lease,
            req_id,
            replica_id: prefill_replica,
            decode_node,
            decode_replica,
            decode_proc,
            decode_ep,
            decode_link_addr,
            decode_lease: admitted_d.lease,
            skip_pages: admitted_d.matched_pages,
            pre_transfer_up_to,
            page_tables: admitted_d.page_tables,
            tail_slots,
            state_slots,
            region_exports: p_region_exports,
            peer_addrs: p_peer_addrs,
        };

        self.bound_decode_leases.insert(admitted_d.lease, req_id);
        obs::count("router_decode_reservations_total", 1);
        self.pending_lead_binds.remove(&req_id);
        state.pending_lead = None;
        state.binding = Some(Box::new(Binding {
            require_receipt: self.registration(decode_replica).is_some(),
            preparation_cancelled: false,
            activation: None,
            producer: None,
            finish: None,
            lease: admitted_d.lease,
            d: Some(allocation),
            matched: admitted_d.matched_pages,
            seals: Vec::new(),
            seal_ranges: Vec::new(),
            frontier_writes: Vec::new(),
            transferred: pre_transfer_up_to,
        }));
        self.active.insert(req_id, RequestState::Prefill(state));
        self.actions.push(RouterAction::PrepareDecode {
            node_id: decode_node,
            cmd: prepare_cmd,
        });
        self.actions.push(RouterAction::BindDecodeTarget {
            node_id: prefill_node,
            cmd: bind_cmd,
        });
    }

    /// Returns `true` if staging allocation failed and cache reclaim should run.
    fn try_offload_handoff(&mut self, req_id: ReqId) -> bool {
        if self.movement.owners.contains_key(&req_id)
            || self.retiring.contains_key(&req_id)
            || self.active.contains_key(&req_id)
        {
            return false;
        }
        let Some((prefill_node, domain)) = self
            .decode_queue
            .get(req_id)
            .filter(|e| e.location == HandoffLocation::OnPrefillGpu)
            .and_then(|e| {
                let dom = self
                    .cluster
                    .replica(e.handoff.prefill_replica)
                    .map(|r| r.domain.clone())
                    .or_else(|| e.job.cache_domain.clone())?;
                Some((e.handoff.prefill_node, dom))
            })
        else {
            return false;
        };
        // Staging holds a partial tail and state only. A private full-page
        // suffix must remain on P until D can pull the original bytes.
        if domain.kinds_with(Coverage::EveryPage).next().is_some()
            && self.decode_queue.get(req_id).is_some_and(|e| {
                (e.handoff.sealed_pages as usize)
                    < e.job.tokens.len() / domain.page_tokens.max(1) as usize
            })
        {
            return false;
        }
        let Some(mut grant) = self.cluster.alloc_handoff_staging(prefill_node, &domain) else {
            return true;
        };
        let Some(entry) = self.decode_queue.get_mut(req_id) else {
            self.cluster.free_handoff_staging(&grant);
            return false;
        };
        let mut copies = Vec::new();
        let position = entry.job.tokens.len() as u64;
        let pt = u64::from(domain.page_tokens.max(1));
        // Publish only components that are actually copied into staging.
        grant
            .tail_slots
            .retain(|(k, _)| entry.handoff.tail_pages.iter().any(|(src, _)| src == k));
        grant
            .state_slots
            .retain(|(k, _)| entry.handoff.state_slots.iter().any(|(src, _)| src == k));
        if grant.tail_slots.len() != entry.handoff.tail_pages.len()
            || grant.state_slots.len() != entry.handoff.state_slots.len()
        {
            self.cluster.free_handoff_staging(&grant);
            return false;
        }
        if let Some(rep) = self.cluster.replica(entry.handoff.prefill_replica) {
            for (kind, slot) in grant.tail_slots.iter_mut().chain(&mut grant.state_slots) {
                if let Some(cfg) =
                    keel_scheduling::kv::ArenaConfig::from_caps(&rep.capabilities, *kind)
                {
                    let len = entry
                        .handoff
                        .state_slots
                        .iter()
                        .find(|(k, _)| k == kind)
                        .and_then(|(_, s)| s.span)
                        .map_or(0, |s| s.len);
                    slot.span = Some(keel_pages::pool::Span {
                        generation: 0,
                        offset: u64::from(slot.index) * cfg.stride,
                        capacity: cfg.max,
                        len,
                    });
                }
            }
        }
        for &(kind, src_tail) in &entry.handoff.tail_pages {
            if let Some(&(_, dst_tail)) = grant.tail_slots.iter().find(|(k, _)| *k == kind) {
                copies.push(SlotCopy {
                    anchor: LogicalAnchor::Tail {
                        index: (position / pt) as u32,
                        valid_tokens: (position % pt) as u32,
                    },
                    kind,
                    src_node: prefill_node,
                    src: src_tail,
                    dst: dst_tail,
                });
            }
        }
        for &(kind, src_state) in &entry.handoff.state_slots {
            if let Some(&(_, dst_state)) = grant.state_slots.iter().find(|(k, _)| *k == kind) {
                copies.push(SlotCopy {
                    anchor: LogicalAnchor::State { position },
                    kind,
                    src_node: prefill_node,
                    src: src_state,
                    dst: dst_state,
                });
            }
        }
        if copies.len() != entry.handoff.tail_pages.len() + entry.handoff.state_slots.len()
            || copies
                .iter()
                .any(|c| !self.cluster.can_transfer(c.src.region, c.dst.region))
        {
            self.cluster.free_handoff_staging(&grant);
            return false;
        }
        let Some(next) = self.next_offload_ticket.checked_add(1) else {
            self.cluster.free_handoff_staging(&grant);
            return false;
        };
        let ticket = keel_engine_protocol::TransferId(self.next_offload_ticket);
        self.next_offload_ticket = next;
        entry.location = HandoffLocation::Offloading;
        entry.offload_ticket = Some(ticket);
        entry.staging_grant = Some(grant);

        let (region_exports, peer_addrs) = self.collect_missing_exports(prefill_node, &copies);
        self.actions.push(RouterAction::OffloadHandoff {
            node_id: prefill_node,
            cmd: OffloadHandoffCmd {
                req_id,
                ticket,
                copies,
                region_exports,
                peer_addrs,
            },
        });
        false
    }

    /// Returns the physical deficit from a known shortage or an allocation failure.
    fn try_dispatch_decode(
        &mut self,
        req_id: ReqId,
        replica_id: ReplicaId,
        decode_pages: u32,
    ) -> Option<(ReclaimPlan, u32)> {
        let rep = self.cluster.replica(replica_id)?;
        let node = rep.node_id;
        let role_generation = rep.role_generation;
        let entry = self.decode_queue.get(req_id)?;
        if !self.can_admit_decode(rep)
            || !self.accepts_decode_tier(rep, &entry.job.tier)
            || !self.matches_handoff(entry, rep)
            || self.retiring.contains_key(&req_id)
            || entry.location == HandoffLocation::Offloading
        {
            return None;
        }
        let pt = rep.capabilities.page_tokens.max(1) as usize;
        let prompt_pages = entry.job.tokens.len().div_ceil(pt) as u32;
        let total_pages = self
            .workspace_capacity(rep)
            .min(prompt_pages.saturating_add(decode_pages));
        if let Some(deficit) = self.workspace.known_deficit(
            &self.cache,
            rep,
            total_pages.saturating_sub(entry.handoff.sealed_pages),
        ) {
            return Some(deficit);
        }
        let private_handoff: Vec<(KindId, u32)> = rep
            .domain
            .kinds_with(Coverage::Handoff)
            .map(|k| (k, 1))
            .collect();

        let params = AdmitParams {
            domain: &rep.domain,
            workspace: rep.workspace_pool,
            dst_node: rep.node_id,
            keys: &entry.job.page_keys,
            max_use_pages: entry.handoff.sealed_pages,
            need_boundary: &[],
            total_pages,
            private_slots: &private_handoff,
            snapshots: None,
            accounted_pages: entry.handoff.sealed_pages,
        };

        let policy = &self.policy;
        let mut admitted = match self.cache.admit(&self.cluster, &params, |dst_node, cands| {
            policy.select_load_source(dst_node, cands)
        }) {
            Ok(a) => a,
            Err(ClusterCacheError::Exhausted {
                pool,
                kind,
                requested,
                available,
            }) => {
                return Some((
                    ReclaimPlan {
                        pool,
                        kind,
                        target_free: requested,
                        max_nodes: 64,
                    },
                    available,
                ));
            }
            Err(_) => return None,
        };

        let full_count = entry.job.tokens.len() / pt;
        let sealed = entry.handoff.sealed_pages as usize;
        let private = if sealed < full_count && rep.capabilities.has_page_cache() {
            self.cache.mark_lease_conflicted(admitted.lease);
            self.cache.private_handoff_pages(
                entry.handoff.prefill_lease,
                entry.handoff.prefill_node,
                sealed..full_count,
                &mut admitted.page_tables,
            )
        } else {
            Some(Vec::new())
        };

        // Sealed prefix pages must all remain resident; if any were evicted after offload released
        // prefill_lease, abort rather than letting Decode read uninitialized KV slots.
        if admitted.matched_pages < entry.handoff.sealed_pages || private.is_none() {
            let sealed_pages = entry.handoff.sealed_pages;
            if let Some(t) = admitted.load_ticket {
                self.finish_load_ticket(t, false);
            }
            let _ = self.cache.release(admitted.lease);
            let error = ApiError::upstream(
                "kv_evicted_before_decode",
                format!(
                    "cached prefix pages evicted before decode dispatch (matched {} of {} sealed pages)",
                    admitted.matched_pages, sealed_pages
                ),
            );
            let removed = self
                .decode_queue
                .remove(req_id)
                .expect("checked decode entry");
            let job = self.drop_queued_handoff(removed);
            self.emit_drop_media(req_id, &job.media_blobs);
            self.fail_request(req_id, job.ingress, error);
            return None;
        }
        if let Some((_, spent)) = self.decode_queue.waits.elapsed(req_id, Instant::now()) {
            self.accounting.record_wait(req_id, spent);
        }
        let entry = self
            .decode_queue
            .remove(req_id)
            .expect("checked decode entry");
        if let Some(pin) = entry.pin {
            let _ = self.cache.unpin_prefix(pin);
        }
        self.emit_drop_media(req_id, &entry.job.media_blobs);

        if obs::progress(req_id.0) {
            let waited = entry.enqueued_at.elapsed();
            obs::observe("router_decode_queue_duration_seconds", waited.as_secs_f64());
            obs::Event::new("router", "router.decode_admitted")
                .req(req_id.0)
                .trace(entry.job.trace_id)
                .num("replica", replica_id.0.into())
                .duration("decode_queue_us", waited)
                .emit();
        }
        // Plan RDMA/local copies for unsealed tail pages and Handoff state slots.
        let mut handoff_loads = private.expect("validated producer pages");
        for &(kind, src_tail) in &entry.handoff.tail_pages {
            if let Some((_, tbl)) = admitted.page_tables.iter().find(|(k, _)| *k == kind)
                && let Some(&dst_tail) = tbl.get(full_count)
            {
                let src_node = self
                    .cluster
                    .region(src_tail.region)
                    .map(|m| m.node)
                    .unwrap_or(entry.handoff.prefill_node);
                handoff_loads.push(SlotCopy {
                    anchor: LogicalAnchor::Tail {
                        index: full_count as u32,
                        valid_tokens: (entry.job.tokens.len() % pt) as u32,
                    },
                    kind,
                    src_node,
                    src: src_tail,
                    dst: dst_tail,
                });
            }
        }
        for &(kind, src_state) in &entry.handoff.state_slots {
            if let Some((_, grant)) = admitted.private_slots.iter_mut().find(|(k, _)| *k == kind) {
                if let (Some(src), Some(dst)) = (src_state.span, &mut grant.span) {
                    dst.len = src.len;
                }
                let dst_state = *grant;
                let src_node = self
                    .cluster
                    .region(src_state.region)
                    .map(|m| m.node)
                    .unwrap_or(entry.handoff.prefill_node);
                handoff_loads.push(SlotCopy {
                    anchor: LogicalAnchor::State {
                        position: entry.job.tokens.len() as u64,
                    },
                    kind,
                    src_node,
                    src: src_state,
                    dst: dst_state,
                });
            }
        }

        let allocation = Allocation::acquire(
            self,
            req_id,
            entry.job.tier.clone(),
            node,
            replica_id,
            &admitted,
            Charge::Pulling(entry.job.tokens.len() as u64),
        );
        let all_copies: Vec<SlotCopy> = admitted
            .owned_loads
            .iter()
            .chain(handoff_loads.iter())
            .copied()
            .collect();
        let (region_exports, peer_addrs) = self.collect_missing_exports(node, &all_copies);

        let source = if entry.location == HandoffLocation::OffloadedToHost {
            PullSource::Staging(
                entry.handoff.prefill_node,
                entry.staging_grant.expect("staging grant"),
            )
        } else {
            PullSource::Workspace(
                entry.handoff.prefill_node,
                entry.handoff.prefill_replica,
                entry.handoff.prefill_lease,
                req_id,
            )
        };
        let ingress = entry.job.ingress.clone();
        let load_ticket = admitted.load_ticket;
        let prompt_full_pages = (entry.job.tokens.len() / pt) as u32;
        self.cache
            .set_lease_prompt_full_pages(admitted.lease, prompt_full_pages);
        let d_frontier_capture = !self.cache.lease_conflicted(entry.handoff.prefill_lease)
            && self
                .cluster
                .replica(replica_id)
                .is_some_and(|r| self.cache.has_frontier_pools(&r.domain));
        let cmd = StartDecodeCmd {
            role_generation,
            replica_id,
            job: entry.job,
            handoff: entry.handoff,
            lease: admitted.lease,
            page_tables: admitted.page_tables,
            boundary_slots: admitted.boundary_slots,
            private_slots: admitted.private_slots,
            loads: admitted.owned_loads,
            handoff_loads,
            shared_tickets: admitted.shared_tickets,
            load_ticket,
            region_exports,
            peer_addrs,
            frontier_capture: d_frontier_capture,
        };
        self.active.insert(
            req_id,
            RequestState::Generation(Generation {
                ingress,
                media: Vec::new(),
                d: allocation,
                source: Some(source),
                push_activated: false,
                pending_job: None,
                pending_finish: None,
                frontier_writes: Vec::new(),
            }),
        );
        self.actions
            .push(RouterAction::StartDecode { node_id: node, cmd });
        None
    }

    fn rollback_reclaim_move(&mut self, ticket: TicketId) {
        self.on_reclaim_done(ReclaimDoneMsg { ticket, ok: false });
    }

    fn rollback_offload_handoff(
        &mut self,
        req_id: ReqId,
        ticket: keel_engine_protocol::TransferId,
    ) {
        self.on_handoff_offloaded(HandoffOffloadedMsg {
            req_id,
            ticket,
            ok: false,
        });
    }

    fn emit_drop_media(&mut self, req_id: ReqId, blobs: &[crate::ids::MediaBlobRef]) {
        if blobs.is_empty() {
            return;
        }
        let mut by_worker: BTreeMap<(ProcName, String), Vec<u64>> = BTreeMap::new();
        for b in blobs {
            by_worker
                .entry((b.worker_proc.clone(), b.worker_ep.clone()))
                .or_default()
                .push(b.blob_id);
        }
        for ((worker_proc, worker_ep), blob_ids) in by_worker {
            self.actions.push(RouterAction::DropMedia {
                worker_proc,
                worker_ep,
                msg: DropMediaMsg { req_id, blob_ids },
            });
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum ActionTarget {
    Node(NodeId),
    Proc(ProcName),
    Addr(Addr),
}

fn action_target(action: &RouterAction) -> ActionTarget {
    match action {
        RouterAction::Elastic(cmd) => ActionTarget::Node(cmd.key().node),
        RouterAction::GrantWriter { ingress, .. } => ActionTarget::Proc(ingress.proc_name.clone()),
        RouterAction::SetReplicaRole(cmd) => ActionTarget::Node(cmd.node_id),
        RouterAction::RecoverReplica { node_id, .. }
        | RouterAction::Transfer { node_id, .. }
        | RouterAction::StartRequest { node_id, .. }
        | RouterAction::PrepareVision { node_id, .. }
        | RouterAction::RunPrefill { node_id, .. }
        | RouterAction::UpdateReplicaSchedParams { node_id, .. }
        | RouterAction::StartDecode { node_id, .. }
        | RouterAction::PrepareDecode { node_id, .. }
        | RouterAction::ReleaseDecodeTarget { node_id, .. }
        | RouterAction::BindDecodeTarget { node_id, .. }
        | RouterAction::RelayHandoffCommit { node_id, .. }
        | RouterAction::ReclaimMove { node_id, .. }
        | RouterAction::OffloadHandoff { node_id, .. }
        | RouterAction::RegionFailed { node_id, .. }
        | RouterAction::SharedLoadDone { node_id, .. }
        | RouterAction::SealProgress { node_id, .. }
        | RouterAction::CancelOnNode { node_id, .. }
        | RouterAction::AssignNodeSpec { node_id, .. }
        | RouterAction::PrepareStop { node_id, .. }
        | RouterAction::SetNodeDrain { node_id, .. }
        | RouterAction::StopWorkload { node_id, .. } => ActionTarget::Node(*node_id),
        RouterAction::JobFailed { ingress, .. } => ActionTarget::Proc(ingress.proc_name.clone()),
        RouterAction::DropMedia { worker_proc, .. } => ActionTarget::Proc(worker_proc.clone()),
        RouterAction::ShutdownNode { target_addr, .. }
        | RouterAction::FenceNode { target_addr, .. } => ActionTarget::Addr(*target_addr),
    }
}

/// Per-turn limits. Counts of zero are treated as one so a lane cannot
/// starve. Policy evaluation sees a complete queue snapshot.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
#[serde(default, deny_unknown_fields)]
pub struct RouterBudget {
    pub incoming: usize,
    pub decode_candidates: usize,
    pub prefill_admissions: usize,
    pub outbound: usize,
}

impl Default for RouterBudget {
    fn default() -> Self {
        Self {
            incoming: 64,
            decode_candidates: 32,
            prefill_admissions: 16,
            outbound: 64,
        }
    }
}

/// Continuations indicate runnable work. Blocked sends wait for a Link
/// notification or the Source's fallback timer.
#[derive(Clone, Copy, Debug)]
pub struct RouterProgress {
    pub received: usize,
    pub more: bool,
    pub deadline: Option<Instant>,
}

/// Binds a `Router<P>` to a `keel-link::Endpoint`, handling all inbound RPCs/messages and
/// dispatching outbound `RouterAction`s over `keel-link`.
pub struct RouterEndpoint<P: RouterPolicy> {
    hook_reports:
        std::collections::HashMap<NodeId, (std::time::Instant, crate::wire::NodeHookReport)>,
    tuning: tuning::Fanout,
    gateways: gateways::Gateways,
    sessions: session::NodeSessions,
    router: Router<P>,
    endpoint: Endpoint,
    link: keel_link::Link,
    outbox: Outbox,
    worker_handoff: Option<migrate_peers::WorkerHandoff>,
    pending_poll: bool,
    draining_usage: bool,
}

impl<P: RouterPolicy> RouterEndpoint<P> {
    pub fn new(router: Router<P>, link: keel_link::Link, endpoint: Endpoint) -> Self {
        endpoint.watch(Watch::All);
        Self {
            gateways: gateways::Gateways::new(&link),
            sessions: session::NodeSessions::new(&router.cluster, &link),
            hook_reports: Default::default(),
            tuning: Default::default(),
            router,
            endpoint,
            link,
            outbox: Outbox::default(),
            worker_handoff: None,
            pending_poll: false,
            draining_usage: false,
        }
    }

    pub fn hook_reports(&self) -> Vec<(u64, crate::wire::NodeHookReport)> {
        self.hook_reports
            .values()
            .filter(|(_, report)| {
                self.router.cluster.node(report.node_id).is_some_and(|n| {
                    n.incarnation == report.incarnation
                        && n.assignment_generation == report.generation
                })
            })
            .map(|(at, report)| (at.elapsed().as_millis() as u64, report.clone()))
            .collect()
    }

    pub(crate) fn begin_usage_drain(&mut self) {
        self.draining_usage = true;
    }

    pub(crate) fn usage_drained(&self) -> bool {
        self.draining_usage
            && self.router.active.is_empty()
            && self.router.prefill_queue.is_empty()
            && self.router.decode_queue.is_empty()
            && self.router.accounting.is_empty()
            && self.router.retiring.is_empty()
    }

    pub(crate) fn take_usage_policy(&mut self) -> Option<Box<dyn crate::UsagePolicy>> {
        debug_assert!(self.usage_drained());
        self.router.usage_policy.take()
    }

    pub fn chunk_directory(&self) -> &ChunkDirectory {
        &self.router.chunks.directory
    }

    pub fn router(&self) -> &Router<P> {
        &self.router
    }

    pub fn router_mut(&mut self) -> &mut Router<P> {
        &mut self.router
    }

    pub fn endpoint(&self) -> &Endpoint {
        &self.endpoint
    }

    /// Number of outbound control-plane actions queued awaiting transport capacity.
    pub fn pending_actions_len(&self) -> usize {
        self.outbox.pending.len() + self.outbox.deferred.len() + self.router.actions.len()
    }

    /// Whether outbound control-plane actions remain queued for retry.
    pub fn has_pending_actions(&self) -> bool {
        self.pending_actions_len() != 0 || self.pending_poll || self.router.chunks.pending()
    }

    /// Processes a bounded slice of `keel-link` events, steps the scheduler, and flushes
    /// outbound cluster actions. Returns number of events processed.
    pub fn poll(&mut self) -> usize {
        let budget = RouterBudget {
            incoming: 256,
            decode_candidates: 256,
            prefill_admissions: 256,
            outbound: 256,
        };
        self.outbox.retry_ready = true;
        self.poll_budgeted(budget).received
    }

    /// Drive all phases once, including scheduling and outbound work during
    /// sustained input. Request another pass on a full receive slice so the
    /// endpoint can observe empty and re-arm its descriptor.
    pub fn poll_budgeted(&mut self, budget: RouterBudget) -> RouterProgress {
        self.poll_with_yield(budget, || false)
    }

    pub(crate) fn poll_with_yield(
        &mut self,
        budget: RouterBudget,
        mut charge: impl FnMut() -> bool,
    ) -> RouterProgress {
        if self
            .worker_handoff
            .as_ref()
            .is_some_and(migrate_peers::WorkerHandoff::blocks_dispatch)
        {
            return RouterProgress {
                received: 0,
                more: false,
                deadline: None,
            };
        }
        // Always make progress in each nonempty phase, even when a previous
        // phase used the last unit in the shared loop budget.
        let mut received = 0;
        let mut resume_input = false;
        let start = Instant::now();
        self.router.begin_workspace(start);
        while let Some(ev) = self.endpoint.poll() {
            self.router.received_events += 1;
            self.handle_incoming(ev);
            received += 1;
            if charge()
                || received == budget.incoming.clamp(1, 256)
                || start.elapsed() >= Duration::from_millis(2)
            {
                resume_input = true;
                break;
            }
        }
        if !resume_input && self.router.received_events < self.router.lead_tail {
            // Endpoint::poll can consume invalidated stream items without
            // delivering them. Observing empty settles every observed tail.
            self.router.received_events = self.router.lead_tail;
            self.router.lead_changed |= self.router.lead_cursor.is_some();
        }
        // New events may release capacity for entries already visited in
        // this sweep. Request one fresh pass after reaching its tail.
        if received != 0 {
            self.router.mark_partial_sweeps_changed();
        }
        let scheduling = self.router.step_budgeted(
            budget.decode_candidates.max(1),
            budget.prefill_admissions.max(1),
            &mut charge,
        );
        self.router.chunks.tick(&self.endpoint);
        self.tuning
            .drive(&self.router.cluster, &self.sessions, &self.endpoint, start);
        let sending = self.flush_actions(budget.outbound.max(1), &mut charge);
        if self.router.actions.is_empty() {
            self.sessions.collect(&self.router, start);
        }
        // Rollbacks during send can wake a blocked chain. Carry it to the next slice.
        self.router.workspace.collecting = false;
        self.pending_poll = resume_input
            || scheduling
            || sending
            || self.router.decode_changed
            || self.router.chunks.pending()
            || !self.router.workspace.plans.is_empty();
        RouterProgress {
            received,
            more: self.pending_poll,
            deadline: self
                .router
                .next_deadline()
                .into_iter()
                .chain(self.router.chunks.next_expiry_scan())
                .chain(self.tuning.next)
                .chain(self.outbox.retry_at)
                .min(),
        }
    }

    fn node_control_addr(&self, node_id: NodeId) -> Option<Addr> {
        self.router.cluster().node(node_id)?.control_addr
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ids::ReplicaId;
    use crate::policy::defaults::default_policy;
    use keel_link::{EndpointOpts, Link, LinkConfig};

    #[test]
    fn pin_expiry_burst_yields_to_control_and_drains_without_new_input() {
        use handoff_tests::{fixtures, register};
        let mut router = Router::new(
            default_policy(),
            RouterConfig {
                queue_pin_ttl: Duration::ZERO,
                ..Default::default()
            },
        );
        let p = register(&mut router, "p", ReplicaRole::Prefill);
        register(&mut router, "d", ReplicaRole::Decode);
        let rep = router.cluster.replica_mut(p).unwrap();
        rep.load.active_seqs = rep.capabilities.max_seqs;
        let rep = router.cluster.replica(p).unwrap();
        let keys = [PageKey(17)];
        let warm = router
            .cache
            .admit(
                &router.cluster,
                &AdmitParams {
                    domain: &rep.domain,
                    workspace: rep.workspace_pool,
                    dst_node: rep.node_id,
                    keys: &keys,
                    max_use_pages: 0,
                    need_boundary: &[],
                    total_pages: 1,
                    private_slots: &[],
                    snapshots: None,
                    accounted_pages: 0,
                },
                |_, _| None,
            )
            .unwrap();
        router.cache.seal(warm.lease, keys[0], &[]).unwrap();
        router.cache.release(warm.lease).unwrap();
        for id in 1..=130 {
            assert!(
                router
                    .submit_job(fixtures::make_job(id, "model", vec![1; 17], vec![17]))
                    .accepted
            );
        }
        assert_eq!(router.prefill_queue_pinned_pages(), 130);

        let link = Link::new(LinkConfig::default()).unwrap();
        let endpoint = link.endpoint("router", Default::default()).unwrap();
        let addr = endpoint.addr();
        let mut client = link.endpoint("gateway", Default::default()).unwrap();
        let mut service = RouterEndpoint::new(router, link, endpoint);
        let first = service.poll_with_yield(RouterBudget::default(), || true);
        assert!(first.more);
        assert_eq!(service.router().prefill_queue_pinned_pages(), 129);
        let id = client
            .call(
                addr,
                &CLUSTER_INFO,
                crate::wire::ClusterInfoReq {},
                Default::default(),
            )
            .unwrap();
        let second = service.poll_budgeted(RouterBudget::default());
        assert_eq!(second.received, 1);
        assert!(second.more);
        assert_eq!(service.router().prefill_queue_pinned_pages(), 65);
        let Some(Incoming::Reply { call, result }) = client.poll() else {
            panic!("cluster read stalled behind expired pins");
        };
        assert_eq!(call, id);
        assert_eq!(
            result
                .unwrap()
                .take(&CLUSTER_INFO)
                .unwrap()
                .healthy_decode_replicas,
            1
        );
        assert!(service.poll_budgeted(RouterBudget::default()).more);
        assert_eq!(service.router().prefill_queue_pinned_pages(), 1);
        service.poll_budgeted(RouterBudget::default());
        assert_eq!(service.router().prefill_queue_pinned_pages(), 0);
        assert_eq!(service.router().prefill_queue_len(), 130);
    }

    #[test]
    fn reclaim_backoff_grows_on_aborts_and_relaxes_on_commits() {
        let base = Duration::from_millis(50);
        let now = Instant::now();
        let mut b = ReclaimBackoff::default();
        assert_eq!(b.window(now, 0, 64), Some(64));
        for _ in 0..64 {
            b.record(false, base, now);
        }
        let mut next = now + Duration::from_millis(100);
        assert_eq!(b.window(now, 0, 64), None);
        assert_eq!(b.window(next, 1, 64), None);
        b.record(true, base, next);
        assert_eq!(b.window(next, 0, 64), Some(32));
        for _ in 0..16 {
            b.record(false, base, next);
            next += RECLAIM_BACKOFF_CAP;
            assert!(b.window(next, 0, 64).is_some());
        }
        assert_eq!(b.score, RECLAIM_BACKOFF_MAX_SCORE);
        b.record(false, base, next);
        assert_eq!(b.window(next + Duration::from_millis(4900), 0, 64), None);
        next += RECLAIM_BACKOFF_CAP;
        assert_eq!(b.window(next, 0, 64), Some(1));
        for _ in 0..4 {
            b.record(true, base, next);
        }
        assert_eq!(b.window(next, 0, 64), Some(64));
    }

    #[test]
    fn shared_load_and_cancel_cannot_overtake_admission_on_tcp() {
        let link = Link::new(LinkConfig {
            name: "router-fifo-test".into(),
            ..Default::default()
        })
        .unwrap();
        let remote = Link::new(LinkConfig {
            name: "node-fifo-test".into(),
            listen: Some(keel_link::LinkAddr::Tcp("127.0.0.1:0".parse().unwrap())),
            ..Default::default()
        })
        .unwrap();
        let peer = link
            .dial(keel_link::DialSpec {
                name: remote.name().into(),
                addr: remote.local_addr().unwrap(),
                retry: keel_link::Retry::Never,
            })
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while link.session(peer).is_none() {
            link.poll();
            remote.poll();
            assert!(Instant::now() < deadline);
        }
        let router_ep = link
            .endpoint("router-ctrl", EndpointOpts::default())
            .expect("router ep");
        let mut node_ep = remote
            .endpoint("node-ctrl", EndpointOpts::default())
            .expect("node ep");
        let node_addr = Addr {
            peer,
            ep: node_ep.id(),
        };

        let mut router = Router::new(default_policy(), RouterConfig::default());
        let reg = router
            .register_node(
                RegisterNodeReq {
                    proc_name: remote.name().into(),
                    control_ep: "node-ctrl".into(),
                    link_addr: None,
                    transport_peer_addr: "loopback:fifo".into(),
                    host_mem_bytes: 0,
                    preprocess: None,
                    host_pools: Vec::new(),
                    frontier_pools: Vec::new(),
                    replicas: Vec::new(),
                    node_id: None,
                    incarnation: crate::ids::IncarnationId::default(),
                    assignment_generation: 0,
                },
                Some(node_addr.peer),
                Some(node_addr),
            )
            .expect("register node");
        let node_id = reg.node_id;

        let service = RouterEndpoint::new(router, link.clone(), router_ep);
        let run_cmd = RunPrefillCmd {
            snapshots: None,
            restore_pos: None,
            restore_plan: None,
            optional_frontier_loads: Vec::new(),
            optional_frontier_tier: None,
            frontier_capture: false,
            role_generation: 1,
            local: None,
            replica_id: ReplicaId(1),
            job: crate::ids::PreprocessedJob {
                trace_id: 0,
                tokenizer_id: None,
                req_id: ReqId(1),
                model_id: "m".into(),
                tier: crate::ids::TierId("default".into()),
                cache_domain: None,
                priority: 0,
                tokens: vec![1, 2, 3],
                page_keys: Vec::new(),
                media_spans: Vec::new(),
                media_blobs: Vec::new(),
                sampling: keel_engine_protocol::SamplingParams::default(),
                stop_strings: Vec::new(),
                max_new_tokens: 4,
                stream: false,
                include_usage: false,
                logprobs: None,
                envelope: keel_protocol::Envelope {
                    surface: keel_protocol::Surface::Chat,
                    anthropic_version: None,
                    anthropic_beta: None,
                    include: None,
                    reasoning_summary: None,
                    reasoning_exclude: None,
                    thinking_display: None,
                    context_window_capped: false,
                },
                tenant: Vec::new(),
                billing: Default::default(),
                usage_keys: Vec::new(),
                usage_seed: None,
                shared_page_keys: false,
                engine_extra: Default::default(),
                output_init: Vec::new(),
                policy_meta: Vec::new(),
                ingress: crate::ids::IngressReturn {
                    proc_name: "gw".into(),
                    ep_id: 1,
                    link_addr: None,
                },
            },
            lease: LeaseId(10),
            matched_pages: 0,
            page_tables: Vec::new(),
            boundary_slots: Vec::new(),
            private_slots: Vec::new(),
            loads: Vec::new(),
            shared_tickets: vec![TicketId(55)],
            load_ticket: None,
            region_exports: Vec::new(),
            peer_addrs: Vec::new(),
            directive: crate::ids::PrefillRequestDirective::default(),
        };
        let done_msg = SharedLoadDoneMsg {
            replica_id: ReplicaId(1),
            ticket: TicketId(55),
            ok: true,
        };

        // Dispatch via RouterEndpoint::try_send_action directly so this tests the real
        // send priority of both RouterAction::RunPrefill and RouterAction::SharedLoadDone!
        assert!(
            service
                .try_send_action(&RouterAction::RunPrefill {
                    node_id,
                    cmd: run_cmd,
                })
                .expect("dispatch RUN_PREFILL")
        );
        assert!(
            service
                .try_send_action(&RouterAction::SharedLoadDone {
                    node_id,
                    msg: done_msg,
                })
                .expect("dispatch SHARED_LOAD_DONE")
        );

        // Simulate a normal-priority frame still buffered when cancellation arrives.
        service
            .endpoint()
            .send(
                node_addr,
                &SHARED_LOAD_DONE,
                SharedLoadDoneMsg {
                    replica_id: ReplicaId(1),
                    ticket: TicketId(56),
                    ok: true,
                },
                SendOpts {
                    prio: Prio::Normal,
                    flush: Flush::Defer,
                },
            )
            .unwrap();
        assert!(
            service
                .try_send_action(&RouterAction::CancelOnNode {
                    node_id,
                    msg: CancelOnNodeMsg {
                        req_id: ReqId(1),
                        replica_id: Some(ReplicaId(1))
                    },
                })
                .unwrap()
        );
        let mut received = Vec::new();
        while received.len() < 4 {
            link.poll();
            remote.poll();
            while let Some(ev) = node_ep.poll() {
                if let Incoming::Message(env) = ev {
                    received.push(env.method());
                }
            }
            assert!(Instant::now() < deadline);
        }
        assert_eq!(
            received,
            [
                RUN_PREFILL.id(),
                SHARED_LOAD_DONE.id(),
                SHARED_LOAD_DONE.id(),
                CANCEL_ON_NODE.id()
            ]
        );
    }
}
