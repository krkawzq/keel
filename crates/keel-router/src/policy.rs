//! Pluggable scheduling policy traits implemented by models in `keel-models`,
//! plus ready-to-use default implementations for rapid assembly.

use std::time::{Duration, Instant};

use keel_engine_protocol::KindId;

use crate::cache::{PoolOccupancy, PrefixQueryResult, ReclaimPlan, SlotLocation};
use crate::cluster::{ClusterState, NodeState, PreprocessWorkerState, ReplicaState};
use crate::ids::{
    BoundaryGrant, NodeAssignment, NodeId, PrefillRequestDirective, ReplicaId, ReqId, SlotRef,
    TierId,
};
use crate::queue::HandoffLocation;

// ---------------------------------------------------------------------------
// 1. Pooled Preprocess Policy
// ---------------------------------------------------------------------------

/// Request hints provided to `PreprocessPolicy::pick_preprocess`.
#[derive(Debug, Clone)]
pub struct PreprocessHint<'a> {
    pub tier: &'a TierId,
    pub model_id: Option<&'a str>,
    pub body_bytes: u64,
    pub has_media_hint: bool,
    pub affinity_key: Option<u64>,
    pub gateway_proc: &'a str,
}

impl PreprocessHint<'_> {
    /// The router sees the encoded body but never parses the prompt. Charge
    /// bounded units so one large upload cannot starve an otherwise idle host.
    pub(crate) fn work_units(&self) -> u64 {
        self.body_bytes.div_ceil(64 * 1024).clamp(1, 16) + if self.has_media_hint { 4 } else { 0 }
    }
}

/// Snapshot of healthy Host preprocess workers across the cluster.
pub struct PreprocessClusterView<'a> {
    pub workers: &'a [&'a PreprocessWorkerState],
}

/// Decision for which node executes preprocessing for an incoming request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreprocessDecision {
    UseWorker(NodeId),
    Unavailable,
}

pub trait PreprocessPolicy: Send {
    /// Whole-policy adapter for the blanket RouterPolicy implementation.
    /// Stateful policies must implement both halves, including their binding.
    fn export_router_state(&self, _now: Instant) -> Result<Vec<u8>, String>
    where
        Self: RouterPolicy + Sized,
    {
        stateless_binding(self)
    }

    fn import_router_state(&mut self, data: &[u8], _now: Instant) -> Result<(), String>
    where
        Self: RouterPolicy + Sized,
    {
        if data != stateless_binding(self)? {
            return Err("router policy configuration mismatch".into());
        }
        Ok(())
    }

    /// Opt a stateless component into migration with a versioned configuration.
    fn stateless_preprocess_binding(&self) -> Result<Vec<u8>, String> {
        Err("preprocess policy does not support migration".into())
    }

    fn pick_preprocess(
        &mut self,
        hint: &PreprocessHint<'_>,
        view: &PreprocessClusterView<'_>,
    ) -> PreprocessDecision;
}

// ---------------------------------------------------------------------------
// 2. Shared Prefill Pool Policy
// ---------------------------------------------------------------------------

/// Optional model-specific role policy sampled after scheduling. A proposed
/// switch goes through the same admission fence and acknowledgement as admin.
pub trait ReplicaRolePolicy: Send {
    fn migration_export(&self, _now: Instant) -> Result<Vec<u8>, String> {
        Err("role policy does not support migration".into())
    }

    fn migration_import(&mut self, _data: &[u8], _now: Instant) -> Result<(), String> {
        Err("role policy does not support migration".into())
    }

    fn propose(
        &mut self,
        now: std::time::Instant,
        cluster: &ClusterState,
        prefill: &crate::queue::PrefillQueue,
        decode: &crate::queue::DecodeQueue,
    ) -> Option<crate::wire::AdminReplicaRoleReq>;
}

/// Read-only view of one queued request waiting for Prefill.
pub struct QueuedPrefillView<'a> {
    pub domain: Option<&'a crate::CacheDomain>,
    /// A prepared input is resident on this replica until admission or cancellation.
    pub placed: Option<ReplicaId>,
    pub req_id: ReqId,
    pub model_id: &'a str,
    pub tier: &'a TierId,
    pub priority: i32,
    pub prompt_tokens: u32,
    pub page_count: u32,
    pub has_media: bool,
    pub prefix_hit: PrefixQueryResult,
    pub wait_time: Duration,
    pub policy_meta: &'a [u8],
}

impl QueuedPrefillView<'_> {
    pub fn accepts(&self, replica: &ReplicaState) -> bool {
        self.model_id == replica.model_id()
            && self.prompt_tokens <= replica.capabilities.max_context_tokens()
            && self.placed.is_none_or(|id| id == replica.id)
            && self
                .domain
                .is_none_or(|d| std::ptr::eq(d, &replica.domain) || d == &replica.domain)
            && (!self.has_media
                || replica
                    .capabilities
                    .has_feature(keel_engine_protocol::VISION_BATCH_V1))
    }
}

/// Aggregated downstream backpressure snapshot for one Decode `TierId`, exposed to
/// `PrefillPolicy` so Prefill admission can throttle or prioritize across speed tiers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodeTierPressure {
    pub tier: TierId,
    pub queued_jobs: u32,
    pub healthy_replicas: u32,
    pub active_seqs: u32,
    pub reserved_seqs: u32,
    pub max_seqs: u32,
    pub active_kv_tokens: u64,
    pub reserved_kv_tokens: u64,
    pub total_free_kv_slots: u32,
}

/// Snapshot passed to `PrefillPolicy::schedule_prefill`.
pub struct PrefillSchedView<'a> {
    pub queued: &'a [QueuedPrefillView<'a>],
    pub replicas: &'a [&'a ReplicaState],
    pub decode_tiers: &'a [DecodeTierPressure],
}

/// One Prefill dispatch decision produced by `PrefillPolicy`.
#[derive(Debug, Clone)]
pub struct PrefillDispatch {
    pub req_id: ReqId,
    pub replica_id: ReplicaId,
    /// Upper bound on cached prefix pages to consume (`u32::MAX` = use all available).
    pub max_use_pages: u32,
    /// Boundary/SWA kinds required at the selected prefix truncation point.
    pub need_boundary: Vec<KindId>,
    /// Optional periodic/final Boundary snapshot reservation during Prefill.
    pub snapshots: Option<BoundaryGrant>,
    /// Extra pages beyond prompt pages to reserve on the Prefill workspace.
    pub extra_pages: u32,
    /// Per-request Prefill scheduling hint forwarded to the Prefill replica.
    pub directive: PrefillRequestDirective,
}

/// Per-domain handoff pressure. Free slots exclude physical and policy
/// reservations. Remote prefills move out of the forecast on early binding.
#[derive(Debug, Default, Clone, Copy)]
pub struct HandoffPressure {
    pub decoders: u32,
    pub free_slots: u32,
    pub unbound_prefills: u32,
    pub queued: u32,
}

/// A projection groups interchangeable producers. Each decoder can
/// contribute to several groups through distinct, directional routes.
#[derive(Default)]
pub struct HandoffTopology {
    by_replica: std::collections::HashMap<ReplicaId, ReplicaId>,
    producers: std::collections::HashMap<ReplicaId, Vec<ReplicaId>>,
}

impl HandoffTopology {
    pub fn new<'a>(replicas: impl IntoIterator<Item = &'a ReplicaState>) -> Self {
        let mut classes = std::collections::HashMap::new();
        let mut topology = Self::default();
        for r in replicas {
            let key = (r.model_id(), &r.domain, r.capabilities.handoff_tag());
            let candidates = classes.entry(key).or_insert_with(Vec::<&ReplicaState>::new);
            // A matching tag alone does not establish rank and private-slot geometry.
            let representative = candidates
                .iter()
                .find(|other| other.same_handoff_class(r))
                .map(|other| other.id)
                .unwrap_or_else(|| {
                    candidates.push(r);
                    r.id
                });
            topology.by_replica.insert(r.id, representative);
        }
        for members in classes.values() {
            for d in members {
                let producers = members
                    .iter()
                    .filter(|p| p.id == d.id || p.execution_edge(d))
                    .map(|p| p.id)
                    .collect();
                topology.producers.insert(d.id, producers);
            }
        }
        topology
    }

    /// Representative IDs have no meaning outside this planning call.
    pub fn pool(&self, id: ReplicaId) -> Option<ReplicaId> {
        self.by_replica.get(&id).copied()
    }
}

#[derive(Clone, Copy)]
pub struct HandoffDemand {
    pub producer: ReplicaId,
    pub pages: u32,
}

#[derive(Default)]
pub struct HandoffPool {
    pub pressure: HandoffPressure,
    /// Serving decoders paired with available sequence slots. A different
    /// serving tier indicates a guest allowance within that decoder's budget.
    pub decoders: Vec<(ReplicaId, u32)>,
    /// Unbound and queued handoffs in descending workspace demand order.
    pub pending: Vec<HandoffDemand>,
}

pub struct HandoffView<'a> {
    pub topology: HandoffTopology,
    pub pools: std::collections::HashMap<(ReplicaId, &'a TierId), HandoffPool>,
}

impl<'a> HandoffView<'a> {
    pub(crate) fn new(cluster: &ClusterState) -> Self {
        Self {
            topology: HandoffTopology::new(cluster.all_replicas()),
            pools: Default::default(),
        }
    }

    pub(crate) fn add_pending(
        &mut self,
        producer: ReplicaId,
        job: &'a crate::PreprocessedJob,
        queued: bool,
    ) {
        let Some(key) = self.topology.pool(producer) else {
            return;
        };
        let Some(domain) = &job.cache_domain else {
            return;
        };
        let pool = self.pools.entry((key, &job.tier)).or_default();
        if queued {
            pool.pressure.queued += 1;
        } else {
            pool.pressure.unbound_prefills += 1;
        }
        pool.pending.push(HandoffDemand {
            producer,
            pages: (job.tokens.len() as u32).div_ceil(domain.page_tokens.max(1)),
        });
    }

    /// Spare seats supplement an existing route. They create neither a
    /// failover dependency nor additional per-decoder backlog allowances.
    pub(crate) fn add_guest_slots(&mut self, id: ReplicaId, tier: &'a TierId, free: u32) {
        let Some(keys) = self
            .topology
            .pool(id)
            .and_then(|class| self.topology.producers.get(&class))
        else {
            return;
        };
        for &key in keys {
            if let Some(pool) = self.pools.get_mut(&(key, tier))
                && pool.pressure.decoders > 0
            {
                pool.pressure.free_slots = pool.pressure.free_slots.saturating_add(free);
                pool.decoders.push((id, free));
            }
        }
    }

    pub(crate) fn add_decoder(&mut self, id: ReplicaId, tier: &'a TierId, free: u32) {
        let Some(keys) = self
            .topology
            .pool(id)
            .and_then(|class| self.topology.producers.get(&class))
        else {
            return;
        };
        for &key in keys {
            let pool = self.pools.entry((key, tier)).or_default();
            pool.pressure.decoders += 1;
            pool.pressure.free_slots = pool.pressure.free_slots.saturating_add(free);
            pool.decoders.push((id, free));
        }
    }
}

/// Initial allocation and eventual footprint of one managed Prefill lease.
pub struct PrefillPages {
    pub initial: u32,
    pub committed: u32,
}

impl PrefillPages {
    pub fn plan(
        replica: &ReplicaState,
        capacity: u32,
        prompt: u32,
        matched: u32,
        extra: u32,
        chunk_limit: u32,
        incremental_min: u32,
    ) -> Self {
        let caps = &replica.capabilities;
        let pt = caps.page_tokens.max(1);
        let chunk = caps.max_batch_tokens.min(chunk_limit).max(pt).div_ceil(pt);
        let full = capacity.min(prompt.saturating_add(extra));
        let initial = if incremental_min > 0
            && prompt >= incremental_min
            && prompt <= capacity
            && caps.has_page_cache()
            && caps.supports_mode(keel_engine_protocol::ExecMode::ChunkedPrefill)
            && prompt.saturating_sub(matched) > chunk
        {
            full.min(matched.saturating_add(chunk).saturating_add(extra.max(2)))
        } else {
            full
        };
        Self {
            initial,
            committed: initial.max(prompt),
        }
    }
}

/// A page budget denial cannot be resolved by evicting physical cache entries.
#[derive(Debug, Copy, Clone)]
pub enum PrefillShortage {
    Quota { requested: u32, available: u32 },
    Workspace { required: u32 },
}

/// Read-only resources for policies comparing local continuation with remote decode.
/// Only a bounded set of selected jobs needs to query their actual prefix locality.
pub struct PrefillResources<'a> {
    pub handoffs: &'a HandoffView<'a>,
    pub replicas: &'a std::collections::HashMap<ReplicaId, crate::resource::ReplicaResource>,
    pub cluster: &'a ClusterState,
    pub cache: &'a crate::ClusterCache,
    pub queue: &'a crate::PrefillQueue,
    pub min_gather_tokens: u32,
    pub incremental_prefill_min_pages: u32,
    /// Ask the router to reclaim space when no producer can fit a proposal.
    pub request_workspace: &'a dyn Fn(ReplicaId, u32),
    /// Attribute the shortage to the proposal that set the watermark.
    pub report_shortage: &'a dyn Fn(ReqId, ReplicaId, PrefillShortage),
    pub pending_vision: &'a dyn Fn(ReplicaId) -> usize,
    pub vision: &'a crate::vision::VisionLedger,
}

impl PrefillResources<'_> {
    pub fn capacity_pages(&self, replica: &ReplicaState) -> u32 {
        self.cache.workspace_capacity(replica)
    }
}

/// Local continuation is allowed only for a Hybrid in the requested tier.
/// A remote decision remains advisory until the handoff can acquire a Decode lease.
pub struct PrefillPlacement {
    /// Longest eligible prefix in the policy snapshot, before load balancing.
    pub best_candidate_tokens: u32,
    pub dispatch: PrefillDispatch,
    pub allow_local: bool,
}

/// Input for pricing an execution path across schedulers and cache domains.
pub struct PathWork<'a> {
    pub path: ExecutionPath<'a>,
    pub prompt_tokens: u32,
    pub max_new_tokens: u32,
    /// Includes work already waiting on the producer.
    pub prefill_tokens: u64,
    pub active: u32,
}

pub enum ExecutionPath<'a> {
    Managed {
        source: &'a ReplicaState,
        destination: &'a ReplicaState,
        gather_pages: u32,
        tier: &'a TierId,
        suffix_rows: u32,
        projected: &'a [(TierId, u64, u32)],
    },
    Native {
        source: NativeStage<'a>,
        destination: NativeStage<'a>,
    },
}

#[derive(Clone, Copy)]
pub struct NativeStage<'a> {
    pub replica: ReplicaId,
    pub role: crate::ReplicaRole,
    pub identity: &'a keel_engine_protocol::ModelIdentity,
    pub parallelism: &'a crate::Parallelism,
    pub device: Option<&'a str>,
    pub active: u32,
}

pub trait PrefillPolicy: Send {
    /// Opt a stateless component into migration with a versioned configuration.
    fn stateless_prefill_binding(&self) -> Result<Vec<u8>, String> {
        Err("prefill policy does not support migration".into())
    }

    /// A lower score wins among complete, eligible paths. This estimate
    /// reserves no memory and cannot authorize a cache hit or handoff.
    fn path_cost(&self, work: &PathWork<'_>) -> u64 {
        work.prefill_tokens.saturating_add(u64::from(work.active))
    }

    /// Hard per-endpoint concurrency. Native priorities convey no step timing guarantee.
    fn request_capacity(&self, _tier: &TierId, offered: u32) -> u32 {
        offered
    }

    /// Used both for discovery and queue admission.
    fn accepts_model(&self, _model: &str) -> bool {
        true
    }

    fn prefill_planning(&self) -> &[crate::wire::PrefillPlanning] {
        &[]
    }

    /// Per-tier limits installed before the first queue admission.
    fn queue_quotas(&self) -> Vec<(TierId, crate::queue::QueueQuota)> {
        Vec::new()
    }

    /// Reject model-specific unsupported groups and impossible requests before pinning KV.
    fn prepare_job(
        &self,
        _job: &mut crate::PreprocessedJob,
    ) -> Result<(), keel_protocol::ApiError> {
        Ok(())
    }

    /// Hard single-request bound, evaluated after resolving the cache namespace.
    fn prefill_page_ceiling(&self, _job: &crate::PreprocessedJob) -> Option<u32> {
        None
    }

    /// Optional total waiting time across both queues and transparent retries.
    fn queue_budget(&self, _job: &crate::PreprocessedJob) -> Option<Duration> {
        None
    }

    /// Whether Prefill placement, queueing and worker step assembly enforce
    /// inter-tier share ratios and region partitioning across all groups.
    fn prefill_share_barrier(&self) -> bool {
        true
    }

    /// Transport accepted this attempt. A lease is unique across retries.
    fn on_prefill_dispatched(&mut self, _cmd: &crate::wire::RunPrefillCmd) {}

    /// Reprice only the unfinished prompt under its inherited group.
    fn on_prefill_resumed(
        &mut self,
        _worker: ReplicaId,
        _lease: crate::LeaseId,
        _prompt: u64,
        _cursor: u64,
        _directive: crate::PrefillRequestDirective,
    ) {
    }

    /// Estimated nanoseconds of submitted prompt work since the last accepted sample for this replica and group.
    fn on_prefill_service(&mut self, _worker: ReplicaId, _group: u32, _delta: u64) {}

    /// The attempt no longer occupies a Prefill slot. This also covers rollback
    /// of an allocation whose command never reached the transport.
    fn on_prefill_released(&mut self, _worker: ReplicaId, _lease: crate::LeaseId) {}

    fn plan_prefill(
        &mut self,
        view: &PrefillSchedView<'_>,
        resources: &PrefillResources<'_>,
    ) -> Vec<PrefillPlacement> {
        self.schedule_prefill(view)
            .into_iter()
            .map(|dispatch| {
                let allow_local = resources
                    .queue
                    .get(dispatch.req_id)
                    .zip(resources.cluster.replica(dispatch.replica_id))
                    .is_some_and(|(entry, replica)| self.continue_locally(&entry.job, replica));
                PrefillPlacement {
                    best_candidate_tokens: 0,
                    dispatch,
                    allow_local,
                }
            })
            .collect()
    }

    fn schedule_prefill(&mut self, view: &PrefillSchedView<'_>) -> Vec<PrefillDispatch>;

    /// Opt in only if restoring this exact prefix avoids replaying the image spans.
    fn can_skip_vision(
        &self,
        _job: &crate::PreprocessedJob,
        _replica: &ReplicaState,
        _matched_tokens: u32,
    ) -> bool {
        false
    }

    /// A same-tier Hybrid may keep the request on its current workspace.
    /// Policies may opt for a separate decode target when one is available.
    fn continue_locally(&self, _job: &crate::PreprocessedJob, _replica: &ReplicaState) -> bool {
        true
    }
}

// ---------------------------------------------------------------------------
// 3. Tier-Grouped Decode Policy
// ---------------------------------------------------------------------------

/// Read-only view of a Prefill-completed request ready for Decode scheduling.
pub struct DecodeJobView<'a> {
    pub req_id: ReqId,
    pub model_id: &'a str,
    pub tier: &'a TierId,
    pub priority: i32,
    pub prompt_tokens: u32,
    pub max_new_tokens: u32,
    pub prefill_node: NodeId,
    /// The registered producer when known. A host checkpoint may outlive it.
    pub prefill_replica: Option<&'a ReplicaState>,
    pub location: HandoffLocation,
    pub wait_time: Duration,
    pub policy_meta: &'a [u8],
}

impl DecodeJobView<'_> {
    /// Project the prompt and initial growth reserve. Only prompt pages
    /// can be resident. The router clamps the lease to its live workspace.
    pub fn workspace_demand(&self, rep: &ReplicaState, local: u32, extra: u32) -> u32 {
        if !rep.capabilities.has_page_cache() {
            return 1;
        }
        let pt = rep.domain.page_tokens.max(1);
        let prompt = self.prompt_tokens.div_ceil(pt);
        prompt
            .saturating_add(extra)
            .min(rep.capabilities.max_context_tokens().div_ceil(pt))
            .saturating_sub(local.min(prompt))
    }
}

/// A managed Decode pool offering a bounded subset of each replica's seats.
#[derive(Debug, Clone)]
pub struct DecodeSlotSource {
    pub owner: TierId,
    pub reserve: u32,
    pub max_slots: u32,
}

impl DecodeSlotSource {
    /// A guest cannot expand the owner's normal batch or consume its reserve.
    /// Outstanding leases from a previous policy or tier count against the
    /// same ceiling, including prepared handoffs that have yet to activate.
    pub fn available(
        &self,
        rep: &ReplicaState,
        resource: &crate::resource::ReplicaResource,
        permits: Option<u32>,
    ) -> u32 {
        if rep.role != crate::ReplicaRole::Decode
            || rep.tier.as_ref() != Some(&self.owner)
            || resource.base_role != rep.role
            || resource.base_tier != rep.tier
            || resource.manual
            || !rep.is_transfer_available()
            || rep.is_draining()
            || self.reserve == 0
        {
            return 0;
        }
        let Some(normal) = resource.normal_decode_limit else {
            return 0;
        };
        let own = resource
            .active_decodes_by_tier
            .get(&self.owner)
            .copied()
            .unwrap_or(0);
        let guests = resource.active_decodes.saturating_sub(own);
        let unused = self.reserve.saturating_sub(own);
        let cap = normal
            .min(resource.limits.decode.unwrap_or(normal))
            .min(rep.capabilities.max_seqs);
        let free = cap
            .saturating_sub(resource.active_decodes.max(rep.effective_seqs()))
            .min(permits.unwrap_or(u32::MAX))
            .min(rep.free_handoff_slots);
        self.max_slots
            .saturating_sub(guests)
            .min(free.saturating_sub(unused))
    }
}

/// Healthy Decode replicas offered for this request, including authorized shared seats.
pub struct DecodeTierView<'a> {
    pub tier: &'a TierId,
    pub replicas: &'a [&'a ReplicaState],
    /// Number of prompt prefix pages already cached locally on each candidate Decode replica.
    pub replica_local_prefix_pages: &'a [(ReplicaId, u32)],
}

impl DecodeTierView<'_> {
    /// Returns the number of prompt prefix pages already resident on `id`'s GPU workspace.
    pub fn local_prefix_pages(&self, id: ReplicaId) -> u32 {
        self.replica_local_prefix_pages
            .iter()
            .find(|&&(rid, _)| rid == id)
            .map_or(0, |&(_, pages)| pages)
    }
}

/// Decode scheduling decision for one request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeDecision {
    /// Dispatch immediately to the chosen Decode replica in the request's tier.
    Dispatch {
        replica_id: ReplicaId,
        /// Initial decode pages to reserve ahead of the prompt on the Decode workspace.
        decode_pages: u32,
    },
    /// Keep waiting in the tier's Decode queue.
    Wait {
        /// Whether to offload Prefill GPU KV to pooled Host KV while waiting.
        offload_p_to_host: bool,
    },
}

/// A queued handoff and its admissible destinations at the start of a planning pass.
pub struct QueuedDecodeView<'a> {
    pub job: DecodeJobView<'a>,
    /// Prior queue stages plus this handoff's wait. Offload uses only job.wait_time.
    pub cumulative_wait: Duration,
    pub remaining_wait: Option<Duration>,
    pub replicas: Vec<&'a ReplicaState>,
    /// Aligned with replicas, limited to the source's sealed prefix.
    pub local_pages: Vec<(ReplicaId, u32)>,
}

impl QueuedDecodeView<'_> {
    pub fn tier_view(&self) -> DecodeTierView<'_> {
        DecodeTierView {
            tier: self.job.tier,
            replicas: &self.replicas,
            replica_local_prefix_pages: &self.local_pages,
        }
    }
}

/// A bounded, synchronous snapshot. Each request has its own compatible set,
/// even when several requests share a tier and a prefix domain.
pub struct DecodeSchedView<'a> {
    pub queued: &'a [QueuedDecodeView<'a>],
    pub resources: &'a std::collections::HashMap<ReplicaId, crate::resource::ReplicaResource>,
}

impl DecodeSchedView<'_> {
    /// Free physical sequence slots intersected with remaining Decode quota.
    pub fn slots(&self, rep: &ReplicaState) -> u32 {
        crate::resource::ReplicaResource::free_decode_slots(self.resources.get(&rep.id), rep)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodePlacement {
    pub req_id: ReqId,
    pub decision: DecodeDecision,
}

pub const MAX_DECODE_BATCH: usize = 32;

pub trait DecodePolicy: Send {
    /// Opt a stateless component into migration with a versioned configuration.
    fn stateless_decode_binding(&self) -> Result<Vec<u8>, String> {
        Err("decode policy does not support migration".into())
    }

    /// Additional managed Decode pools authorized for this origin tier.
    /// Extras do not advertise a standalone failover route.
    fn decode_slot_sources(&self, _tier: &TierId) -> &[DecodeSlotSource] {
        &[]
    }

    /// Earliest handoff age that requires a new offload decision without input.
    fn offload_delay(&self) -> Option<Duration> {
        None
    }

    /// Applies to the current handoff wait, including a rejected workspace allocation.
    fn offload_after_wait(&self, location: HandoffLocation, wait: Duration) -> bool {
        location == HandoffLocation::OnPrefillGpu
            && self.offload_delay().is_some_and(|delay| wait >= delay)
    }

    /// The router caps this lookahead at 32 and at the remaining poll budget.
    /// A window of one lets a policy observe every intervening lease.
    fn max_decode_batch(&self) -> usize {
        1
    }

    /// Return proposals in admission order. The router checks each against live
    /// resources. Only the first proposal per candidate can take effect.
    fn plan_decode(&mut self, view: &DecodeSchedView<'_>) -> Vec<DecodePlacement> {
        view.queued
            .iter()
            .map(|q| DecodePlacement {
                req_id: q.job.req_id,
                decision: self.schedule_with_resources(&q.job, &q.tier_view(), view.resources),
            })
            .collect()
    }

    /// Resource-aware selection is optional. Both early binding and queued
    /// handoff pass the same authoritative home and admission state.
    fn schedule_with_resources(
        &mut self,
        job: &DecodeJobView<'_>,
        tier_view: &DecodeTierView<'_>,
        _resources: &std::collections::HashMap<ReplicaId, crate::resource::ReplicaResource>,
    ) -> DecodeDecision {
        self.schedule_decode(job, tier_view)
    }

    fn schedule_decode(
        &mut self,
        job: &DecodeJobView<'_>,
        tier_view: &DecodeTierView<'_>,
    ) -> DecodeDecision;
}

// ---------------------------------------------------------------------------
// 4. Global KV Cache & Multi-Level Eviction Policy
// ---------------------------------------------------------------------------

pub struct CachePoolView<'a> {
    pub pools: &'a [PoolOccupancy],
}

pub trait CachePolicy: Send {
    /// Opt a stateless component into migration with a versioned configuration.
    fn stateless_cache_binding(&self) -> Result<Vec<u8>, String> {
        Err("cache policy does not support migration".into())
    }

    /// Selects the preferred physical copy to pull from when loading a cached page into `dst_node`.
    fn select_load_source(&self, dst_node: NodeId, candidates: &[SlotLocation]) -> Option<SlotRef>;

    /// Decides which pools need background eviction/migration down the multi-level LRU chain.
    fn plan_reclaim(&mut self, view: &CachePoolView<'_>) -> Vec<ReclaimPlan>;
}

// ---------------------------------------------------------------------------
// 5. Asynchronous P->D Handoff Lead Policy
// ---------------------------------------------------------------------------

/// Read-only snapshot of an active Prefill sequence's progress used by [`HandoffLeadPolicy`]
/// to decide when to pre-select a Decode replica and initiate asynchronous P->D KV pre-transfer.
pub struct PrefillProgressView<'a> {
    pub req_id: ReqId,
    pub model_id: &'a str,
    pub tier: &'a TierId,
    pub prompt_tokens: u32,
    pub computed_tokens: u32,
    pub remaining_tokens: u32,
    pub ready_full_pages: u32,
    pub transferred_pages: u32,
    pub remaining_steps_est: u32,
    pub selected_decode: Option<ReplicaId>,
}

/// Decision on whether to bind a Decode replica for an in-flight Prefill request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeSelectAction {
    Defer,
    SelectNow,
}

/// Decision on how many ready full KV pages to pre-transfer from P to a bound Decode workspace.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreTransferAction {
    Defer,
    TransferUpTo { full_pages: u32 },
}

pub trait HandoffLeadPolicy: Send {
    /// Opt a stateless component into migration with a versioned configuration.
    fn stateless_handoff_lead_binding(&self) -> Result<Vec<u8>, String> {
        Err("handoff_lead policy does not support migration".into())
    }

    /// Called by `Router` only when `view.selected_decode.is_none()`.
    fn should_select_decode(&self, view: &PrefillProgressView<'_>) -> DecodeSelectAction;
    /// Called by `Router` only when `view.selected_decode.is_some()` and D workspace admission succeeded.
    fn plan_pre_transfer(&self, view: &PrefillProgressView<'_>) -> PreTransferAction;
    /// Remaining-step threshold sent to Prefill replicas for emitting `PREFILL_LEAD_TRIGGER` (`0` disables).
    fn select_lead_steps(&self) -> u32 {
        0
    }

    fn select_lead_for_prompt(&self, _tokens: u32) -> u32 {
        self.select_lead_steps()
    }
}

// ---------------------------------------------------------------------------
// Unified Policy Supertrait & Composable Wrapper
// ---------------------------------------------------------------------------

/// Full scheduling policy contract injected by a model in `keel-models` into `Router`.
pub trait RouterPolicy:
    PreprocessPolicy + PrefillPolicy + DecodePolicy + CachePolicy + HandoffLeadPolicy
{
    /// Export at the shared monotonic reference. Reject unsupported components.
    fn migration_export(&self, now: Instant) -> Result<Vec<u8>, String>;
    /// Install an entire validated state using the rebased reference on this host.
    fn migration_import(&mut self, data: &[u8], now: Instant) -> Result<(), String>;
}

/// Optional pluggable hook used by `Router::on_node_hello` to compute an initial
/// model-agnostic [`NodeAssignment`] from reported hardware inventory and current cluster state.
pub trait NodeAssigner: Send {
    /// Plan one atomic batch. Filter physical candidates through `eligible`
    /// before matching, while retaining the full cluster for conflict checks.
    fn plan_assignments(
        &mut self,
        node: &NodeState,
        cluster: &ClusterState,
        eligible: &dyn Fn(&NodeState) -> bool,
    ) -> Result<Vec<(NodeId, NodeAssignment)>, String> {
        if !eligible(node) {
            return Ok(Vec::new());
        }
        Ok(self
            .plan_node_assignment(node, cluster)
            .map(|a| (node.id, a))
            .into_iter()
            .collect())
    }
    fn plan_node_assignment(
        &mut self,
        node: &NodeState,
        cluster: &ClusterState,
    ) -> Option<NodeAssignment>;

    /// Optional target-role template (`AssignedReplicaExtra` JSON) used when restarting
    /// a replica into `role` via `AdminReplicaRoleReq { restart: true, .. }`.
    fn role_extra_config(&self, _node: &NodeState, _role: crate::ReplicaRole) -> Option<String> {
        None
    }
}

impl<F> NodeAssigner for F
where
    F: FnMut(&NodeState, &ClusterState) -> Option<NodeAssignment> + Send,
{
    fn plan_node_assignment(
        &mut self,
        node: &NodeState,
        cluster: &ClusterState,
    ) -> Option<NodeAssignment> {
        self(node, cluster)
    }
}

fn stateless_binding(policy: &impl RouterPolicy) -> Result<Vec<u8>, String> {
    postcard::to_stdvec(&(
        "composite/1",
        policy.stateless_preprocess_binding()?,
        policy.stateless_prefill_binding()?,
        policy.stateless_decode_binding()?,
        policy.stateless_cache_binding()?,
        policy.stateless_handoff_lead_binding()?,
    ))
    .map_err(|e| e.to_string())
}

impl<T> RouterPolicy for T
where
    T: PreprocessPolicy + PrefillPolicy + DecodePolicy + CachePolicy + HandoffLeadPolicy,
{
    fn migration_export(&self, now: Instant) -> Result<Vec<u8>, String> {
        self.export_router_state(now)
    }

    fn migration_import(&mut self, data: &[u8], now: Instant) -> Result<(), String> {
        self.import_router_state(data, now)
    }
}

/// Composes five independent policy components so models can override only what they need.
pub struct CompositePolicy<PR, PF, DC, CA, HL = defaults::LeadStepHandoffPolicy> {
    pub preprocess: PR,
    pub prefill: PF,
    pub decode: DC,
    pub cache: CA,
    pub handoff_lead: HL,
}

impl<PR, PF, DC, CA> CompositePolicy<PR, PF, DC, CA, defaults::LeadStepHandoffPolicy> {
    pub fn with_handoff_lead<HL>(self, handoff_lead: HL) -> CompositePolicy<PR, PF, DC, CA, HL> {
        CompositePolicy {
            preprocess: self.preprocess,
            prefill: self.prefill,
            decode: self.decode,
            cache: self.cache,
            handoff_lead,
        }
    }
}

impl<PR, PF, DC, CA, HL> PreprocessPolicy for CompositePolicy<PR, PF, DC, CA, HL>
where
    PR: PreprocessPolicy,
    PF: Send,
    DC: Send,
    CA: Send,
    HL: Send,
{
    fn stateless_preprocess_binding(&self) -> Result<Vec<u8>, String> {
        self.preprocess.stateless_preprocess_binding()
    }

    fn pick_preprocess(
        &mut self,
        hint: &PreprocessHint<'_>,
        view: &PreprocessClusterView<'_>,
    ) -> PreprocessDecision {
        self.preprocess.pick_preprocess(hint, view)
    }
}

impl<PR, PF, DC, CA, HL> PrefillPolicy for CompositePolicy<PR, PF, DC, CA, HL>
where
    PR: Send,
    PF: PrefillPolicy,
    DC: Send,
    CA: Send,
    HL: Send,
{
    fn stateless_prefill_binding(&self) -> Result<Vec<u8>, String> {
        self.prefill.stateless_prefill_binding()
    }

    fn path_cost(&self, work: &PathWork<'_>) -> u64 {
        self.prefill.path_cost(work)
    }
    fn request_capacity(&self, tier: &TierId, offered: u32) -> u32 {
        self.prefill.request_capacity(tier, offered)
    }
    fn accepts_model(&self, model: &str) -> bool {
        self.prefill.accepts_model(model)
    }

    fn prepare_job(&self, job: &mut crate::PreprocessedJob) -> Result<(), keel_protocol::ApiError> {
        self.prefill.prepare_job(job)
    }

    fn queue_quotas(&self) -> Vec<(TierId, crate::queue::QueueQuota)> {
        self.prefill.queue_quotas()
    }

    fn prefill_planning(&self) -> &[crate::wire::PrefillPlanning] {
        self.prefill.prefill_planning()
    }

    fn prefill_page_ceiling(&self, job: &crate::PreprocessedJob) -> Option<u32> {
        self.prefill.prefill_page_ceiling(job)
    }

    fn queue_budget(&self, job: &crate::PreprocessedJob) -> Option<Duration> {
        self.prefill.queue_budget(job)
    }

    fn prefill_share_barrier(&self) -> bool {
        self.prefill.prefill_share_barrier()
    }

    fn on_prefill_dispatched(&mut self, cmd: &crate::wire::RunPrefillCmd) {
        self.prefill.on_prefill_dispatched(cmd);
    }

    fn on_prefill_resumed(
        &mut self,
        worker: ReplicaId,
        lease: crate::LeaseId,
        prompt: u64,
        cursor: u64,
        directive: crate::PrefillRequestDirective,
    ) {
        self.prefill
            .on_prefill_resumed(worker, lease, prompt, cursor, directive);
    }

    fn on_prefill_service(&mut self, worker: ReplicaId, group: u32, delta: u64) {
        self.prefill.on_prefill_service(worker, group, delta);
    }

    fn on_prefill_released(&mut self, worker: ReplicaId, lease: crate::LeaseId) {
        self.prefill.on_prefill_released(worker, lease);
    }

    fn schedule_prefill(&mut self, view: &PrefillSchedView<'_>) -> Vec<PrefillDispatch> {
        self.prefill.schedule_prefill(view)
    }

    fn can_skip_vision(
        &self,
        job: &crate::PreprocessedJob,
        replica: &ReplicaState,
        matched_tokens: u32,
    ) -> bool {
        self.prefill.can_skip_vision(job, replica, matched_tokens)
    }

    fn plan_prefill(
        &mut self,
        view: &PrefillSchedView<'_>,
        resources: &PrefillResources<'_>,
    ) -> Vec<PrefillPlacement> {
        self.prefill.plan_prefill(view, resources)
    }

    fn continue_locally(&self, job: &crate::PreprocessedJob, replica: &ReplicaState) -> bool {
        self.prefill.continue_locally(job, replica)
    }
}

impl<PR, PF, DC, CA, HL> DecodePolicy for CompositePolicy<PR, PF, DC, CA, HL>
where
    PR: Send,
    PF: Send,
    DC: DecodePolicy,
    CA: Send,
    HL: Send,
{
    fn stateless_decode_binding(&self) -> Result<Vec<u8>, String> {
        self.decode.stateless_decode_binding()
    }

    fn decode_slot_sources(&self, tier: &TierId) -> &[DecodeSlotSource] {
        self.decode.decode_slot_sources(tier)
    }

    fn offload_delay(&self) -> Option<Duration> {
        self.decode.offload_delay()
    }

    fn offload_after_wait(&self, location: HandoffLocation, wait: Duration) -> bool {
        self.decode.offload_after_wait(location, wait)
    }

    fn max_decode_batch(&self) -> usize {
        self.decode.max_decode_batch()
    }

    fn plan_decode(&mut self, view: &DecodeSchedView<'_>) -> Vec<DecodePlacement> {
        self.decode.plan_decode(view)
    }

    fn schedule_with_resources(
        &mut self,
        job: &DecodeJobView<'_>,
        tier_view: &DecodeTierView<'_>,
        resources: &std::collections::HashMap<ReplicaId, crate::resource::ReplicaResource>,
    ) -> DecodeDecision {
        self.decode
            .schedule_with_resources(job, tier_view, resources)
    }

    fn schedule_decode(
        &mut self,
        job: &DecodeJobView<'_>,
        tier_view: &DecodeTierView<'_>,
    ) -> DecodeDecision {
        self.decode.schedule_decode(job, tier_view)
    }
}

impl<PR, PF, DC, CA, HL> CachePolicy for CompositePolicy<PR, PF, DC, CA, HL>
where
    PR: Send,
    PF: Send,
    DC: Send,
    CA: CachePolicy,
    HL: Send,
{
    fn stateless_cache_binding(&self) -> Result<Vec<u8>, String> {
        self.cache.stateless_cache_binding()
    }

    fn select_load_source(&self, dst_node: NodeId, candidates: &[SlotLocation]) -> Option<SlotRef> {
        self.cache.select_load_source(dst_node, candidates)
    }

    fn plan_reclaim(&mut self, view: &CachePoolView<'_>) -> Vec<ReclaimPlan> {
        self.cache.plan_reclaim(view)
    }
}

impl<PR, PF, DC, CA, HL> HandoffLeadPolicy for CompositePolicy<PR, PF, DC, CA, HL>
where
    PR: Send,
    PF: Send,
    DC: Send,
    CA: Send,
    HL: HandoffLeadPolicy,
{
    fn stateless_handoff_lead_binding(&self) -> Result<Vec<u8>, String> {
        self.handoff_lead.stateless_handoff_lead_binding()
    }

    fn should_select_decode(&self, view: &PrefillProgressView<'_>) -> DecodeSelectAction {
        self.handoff_lead.should_select_decode(view)
    }

    fn plan_pre_transfer(&self, view: &PrefillProgressView<'_>) -> PreTransferAction {
        self.handoff_lead.plan_pre_transfer(view)
    }

    fn select_lead_steps(&self) -> u32 {
        self.handoff_lead.select_lead_steps()
    }

    fn select_lead_for_prompt(&self, tokens: u32) -> u32 {
        self.handoff_lead.select_lead_for_prompt(tokens)
    }
}

// ---------------------------------------------------------------------------
// Default Baseline Policies (building blocks for rapid assembly)
// ---------------------------------------------------------------------------

pub mod defaults {
    use super::*;

    /// Routes small local requests to the gateway-local worker when idle; uses deterministic
    /// rendezvous hashing for `affinity_key` (improving local chunk cache hit rate) with smooth
    /// fallback to the least-loaded healthy Host worker when the preferred worker is overloaded.
    #[derive(Debug, Clone, serde::Serialize)]
    pub struct LeastLoadedPreprocess {
        pub local_fast_path_max_bytes: u64,
        pub local_fast_path_max_inflight: u32,
        /// Hard normalized load cap above which an
        /// affinity-preferred worker is treated as overloaded regardless of peer load.
        pub affinity_max_normalized_inflight: u64,
        /// Relative normalized load multiplier over the least-loaded peer before falling back.
        pub affinity_overload_factor: u64,
        /// Baseline normalized load headroom allowed when the least-loaded peer is idle so
        /// small concurrent bursts for the same affinity key stay local.
        pub affinity_idle_headroom: u64,
    }

    impl Default for LeastLoadedPreprocess {
        fn default() -> Self {
            Self {
                local_fast_path_max_bytes: 64 * 1024,
                local_fast_path_max_inflight: 8,
                affinity_max_normalized_inflight: 1000,
                affinity_overload_factor: 2,
                affinity_idle_headroom: 250,
            }
        }
    }

    // One unconfirmed dispatch unit counts as half an ordinary in-flight
    // request. A heartbeat reconciles all provisional work at once.
    fn load_score(w: &PreprocessWorkerState, now: std::time::Instant) -> u64 {
        let width = u64::from(w.cpu_cores.max(1));
        let pending = w.dispatch.pending(now).saturating_mul(500) / width;
        if w.dispatch.stale(now) {
            return pending;
        }
        let p = &w.load.pressure;
        let inflight = u64::from(w.load.inflight) * 1000 / width;
        let busy = u64::from(p.cpu_busy_permille.min(1000));
        let queued = u64::from(p.queued_tasks) * 1000 / width;
        let delay = u64::from(p.queue_wait_us.min(100_000)) * 1000
            / u64::from(p.service_us.clamp(1_000, 100_000));
        let mut score = inflight.max(busy + queued).max(delay);
        if p.compiler_workers > 0 {
            let compiling = u64::from(p.compiler_running)
                + u64::from(p.compiler_queued)
                + u64::from(p.compiler_recovering);
            // A body may be ordinary text. Saturated compilers discourage
            // selection but cannot veto an otherwise usable worker.
            let pressure = compiling * 500 / u64::from(p.compiler_workers);
            score = score.saturating_add(pressure.min(2000));
        }
        score.saturating_add(pending)
    }

    fn rendezvous_score(affinity_key: u64, node_id: NodeId) -> u64 {
        let mut x = affinity_key.wrapping_add(0x9e37_79b9_7f4a_7c15)
            ^ u64::from(node_id.0).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    }

    impl PreprocessPolicy for LeastLoadedPreprocess {
        fn stateless_preprocess_binding(&self) -> Result<Vec<u8>, String> {
            postcard::to_stdvec(&("LeastLoadedPreprocess/1", self)).map_err(|e| e.to_string())
        }

        fn pick_preprocess(
            &mut self,
            hint: &PreprocessHint<'_>,
            view: &PreprocessClusterView<'_>,
        ) -> PreprocessDecision {
            let now = std::time::Instant::now();
            let units = hint.work_units();
            let local = hint.affinity_key.is_none()
                && !hint.has_media_hint
                && hint.body_bytes <= self.local_fast_path_max_bytes;
            let eligible = |w: &PreprocessWorkerState| {
                w.healthy && !w.draining && w.supports_model(hint.model_id)
            };
            let needs_stash = hint.has_media_hint
                && view
                    .workers
                    .iter()
                    .any(|w| eligible(w) && w.stash_free_bytes() >= hint.body_bytes);
            let mut best = None;
            let mut preferred = None;
            for &worker in view.workers {
                if !eligible(worker) || (needs_stash && worker.stash_free_bytes() < hint.body_bytes)
                {
                    continue;
                }
                let load = load_score(worker, now);
                let stale = worker.dispatch.stale(now);
                let width = u64::from(worker.cpu_cores.max(1));
                let cost = units * 500 / width;
                let rank = (
                    stale,
                    load.saturating_add(cost),
                    if stale { 0 } else { worker.load.queued_bytes },
                    worker.dispatch.last_pick,
                    worker.node_id,
                );
                if best.is_none_or(|(prior, _)| rank < prior) {
                    best = Some((rank, load));
                }
                let preference = if let Some(key) = hint.affinity_key {
                    rendezvous_score(key, worker.node_id)
                } else if local
                    && worker.proc_name == hint.gateway_proc
                    && worker.load.inflight < self.local_fast_path_max_inflight
                {
                    0
                } else {
                    continue;
                };
                let affinity = (preference, worker.node_id);
                if preferred.is_none_or(|(prior, _, _)| affinity > prior) {
                    preferred = Some((affinity, stale, load));
                }
            }
            let Some((rank, min_load)) = best else {
                return PreprocessDecision::Unavailable;
            };
            if let Some(((_, id), stale, load)) = preferred
                && stale == rank.0
                && load < self.affinity_max_normalized_inflight
                && load
                    <= min_load
                        .saturating_mul(self.affinity_overload_factor)
                        .max(self.affinity_idle_headroom)
            {
                return PreprocessDecision::UseWorker(id);
            }
            PreprocessDecision::UseWorker(rank.4)
        }
    }

    /// Baseline shared-Prefill scheduler: respects priority, picks least-loaded matching
    /// Prefill replica that has sequence headroom.
    #[derive(Debug, Clone, serde::Serialize)]
    pub struct BaselinePrefillPolicy {
        pub max_dispatch_per_tick: usize,
        pub extra_pages: u32,
    }

    impl Default for BaselinePrefillPolicy {
        fn default() -> Self {
            Self {
                max_dispatch_per_tick: 16,
                extra_pages: 1,
            }
        }
    }

    impl PrefillPolicy for BaselinePrefillPolicy {
        fn stateless_prefill_binding(&self) -> Result<Vec<u8>, String> {
            postcard::to_stdvec(&("BaselinePrefillPolicy/1", self)).map_err(|e| e.to_string())
        }

        fn schedule_prefill(&mut self, view: &PrefillSchedView<'_>) -> Vec<PrefillDispatch> {
            self.dispatch(view, None)
        }

        fn plan_prefill(
            &mut self,
            view: &PrefillSchedView<'_>,
            resources: &PrefillResources<'_>,
        ) -> Vec<PrefillPlacement> {
            self.dispatch(view, Some(resources))
                .into_iter()
                .map(|dispatch| PrefillPlacement {
                    best_candidate_tokens: 0,
                    dispatch,
                    allow_local: true,
                })
                .collect()
        }
    }

    fn projected_prefill_tokens(queued: u64, prompt: u32, hit: u32, width: u32) -> u64 {
        let cached = u64::from(hit) * u64::from(width);
        queued.saturating_add(u64::from(prompt).saturating_sub(cached).max(1))
    }

    #[test]
    fn projected_work_keeps_large_prefixes_and_full_queues_bounded() {
        assert_eq!(projected_prefill_tokens(10, 1 << 20, 1 << 20, 4096), 11);
        assert_eq!(projected_prefill_tokens(10, 1024, 8, 64), 522);
        assert_eq!(projected_prefill_tokens(u64::MAX, 1, 0, 64), u64::MAX);
    }

    impl BaselinePrefillPolicy {
        fn can_continue(
            resources: &PrefillResources<'_>,
            job: &QueuedPrefillView<'_>,
            producer: &ReplicaState,
        ) -> bool {
            let Some(pool) = resources.handoffs.topology.pool(producer.id) else {
                return false;
            };
            let Some(routes) = resources.handoffs.pools.get(&(pool, job.tier)) else {
                return false;
            };
            let pages = job
                .prompt_tokens
                .div_ceil(producer.domain.page_tokens.max(1));
            let output = resources
                .queue
                .get(job.req_id)
                .map_or(0, |e| e.job.max_new_tokens);
            let Some(context) = job.prompt_tokens.checked_add(output) else {
                return false;
            };
            routes.decoders.iter().any(|&(id, free)| {
                // A remote decoder may free a seat while Prefill runs. A local
                // continuation has to reserve its seat at admission.
                (if id == producer.id {
                    free > 0
                } else {
                    producer.free_handoff_slots > 0
                }) && resources.cluster.replica(id).is_some_and(|d| {
                    pages <= resources.capacity_pages(d)
                        && context <= d.capabilities.max_context_tokens()
                        && resources
                            .queue
                            .get(job.req_id)
                            .is_none_or(|e| e.job.meets_generation_limits(d))
                })
            })
        }

        fn dispatch(
            &self,
            view: &PrefillSchedView<'_>,
            resources: Option<&PrefillResources<'_>>,
        ) -> Vec<PrefillDispatch> {
            if view.queued.is_empty() || view.replicas.is_empty() {
                return Vec::new();
            }
            let mut order: Vec<usize> = (0..view.queued.len()).collect();
            order.sort_by(|&a, &b| {
                view.queued[b]
                    .priority
                    .cmp(&view.queued[a].priority)
                    .then_with(|| view.queued[b].wait_time.cmp(&view.queued[a].wait_time))
            });

            let mut projected_seqs: Vec<u32> =
                view.replicas.iter().map(|r| r.effective_seqs()).collect();
            let mut available: Vec<_> = view
                .replicas
                .iter()
                .map(|rep| {
                    let Some(b) = resources.and_then(|s| s.replicas.get(&rep.id)) else {
                        return (u32::MAX, u32::MAX);
                    };
                    let slots = if !b.allows_prefill(0) {
                        0
                    } else {
                        b.limits
                            .prefill
                            .unwrap_or(u32::MAX)
                            .saturating_sub(b.active_prefills)
                    };
                    let pages = b
                        .limits
                        .prefill_pages
                        .unwrap_or(u32::MAX)
                        .saturating_sub(b.active_prefill_pages);
                    (slots, pages)
                })
                .collect();
            let mut projected_tokens: Vec<u64> = view
                .replicas
                .iter()
                .map(|r| r.effective_queued_tokens())
                .collect();

            let mut dispatches = Vec::new();
            for idx in order {
                if dispatches.len() >= self.max_dispatch_per_tick {
                    break;
                }
                let job = &view.queued[idx];
                let charge = |r: &ReplicaState| {
                    if !r.capabilities.has_page_cache() {
                        return 1;
                    }
                    let resident = resources
                        .and_then(|s| {
                            let e = s.queue.get(job.req_id)?;
                            Some(
                                s.cache
                                    .chain_local_contiguous(
                                        &r.domain,
                                        r.workspace_pool,
                                        &e.job.page_keys,
                                        u32::MAX,
                                        &[],
                                    )
                                    .1,
                            )
                        })
                        .unwrap_or_default();
                    job.prompt_tokens
                        .div_ceil(r.capabilities.page_tokens.max(1))
                        .saturating_sub(resident)
                };
                // With no live decoder the router can allow delayed binding.
                // Once this tier is serving, an idle producer with no outgoing
                // route must not win placement over a busy, reachable one.
                let serving = view
                    .decode_tiers
                    .iter()
                    .any(|t| &t.tier == job.tier && t.healthy_replicas != 0);
                let mut shortage = None;
                let best = view
                    .replicas
                    .iter()
                    .enumerate()
                    .filter(|(ri, r)| {
                        job.accepts(r)
                            && (r.free_handoff_slots > 0 || r.tier.as_ref() == Some(job.tier))
                            && resources.is_none_or(|s| {
                                let pages = job
                                    .prompt_tokens
                                    .div_ceil(r.capabilities.page_tokens.max(1));
                                pages <= s.capacity_pages(r)
                                    && s.queue.get(job.req_id).is_none_or(|e| {
                                        e.job.meets_generation_limits(r)
                                            && job
                                                .prompt_tokens
                                                .checked_add(e.job.max_new_tokens)
                                                .is_some_and(|n| {
                                                    n <= r.capabilities.max_context_tokens()
                                                })
                                    })
                                    && (!serving || Self::can_continue(s, job, r))
                            })
                            && projected_seqs[*ri] < r.capabilities.max_seqs
                            && available[*ri].0 > 0
                    })
                    .filter_map(|(ri, &r)| {
                        let requested = charge(r);
                        let free = available[ri].1;
                        if requested > free {
                            shortage = Some((r.id, requested, free));
                            return None;
                        }
                        let pressure = resources.is_some_and(|s| {
                            let pages = job.prompt_tokens.div_ceil(r.domain.page_tokens.max(1));
                            let margin = self
                                .extra_pages
                                .min(s.capacity_pages(r).saturating_sub(pages));
                            r.capabilities.has_page_cache()
                                && requested.saturating_add(margin)
                                    > r.load
                                        .free_kv_slots
                                        .saturating_sub(s.cache.prefill_growth_debt(r))
                        });
                        Some((
                            (pressure, projected_tokens[ri], projected_seqs[ri], r.id),
                            ri,
                            r,
                            requested,
                        ))
                    })
                    .min_by_key(|&(rank, ..)| rank);

                let Some((_, ri, rep, requested)) = best else {
                    if let (Some(s), Some((replica, requested, available))) = (resources, shortage)
                    {
                        (s.report_shortage)(
                            job.req_id,
                            replica,
                            PrefillShortage::Quota {
                                requested,
                                available,
                            },
                        );
                    }
                    continue;
                };
                projected_seqs[ri] += 1;
                available[ri].0 -= 1;
                available[ri].1 -= requested;
                projected_tokens[ri] = projected_prefill_tokens(
                    projected_tokens[ri],
                    job.prompt_tokens,
                    job.prefix_hit.usable_pages,
                    rep.capabilities.page_tokens,
                );

                dispatches.push(PrefillDispatch {
                    req_id: job.req_id,
                    replica_id: rep.id,
                    max_use_pages: u32::MAX,
                    need_boundary: Vec::new(),
                    snapshots: None,
                    extra_pages: self.extra_pages,
                    directive: PrefillRequestDirective::default(),
                });
            }
            dispatches
        }
    }

    /// Baseline tier-scoped Decode scheduler: enforces `max_seqs` per replica and balances
    /// within the request's `TierId` by total KV token load, inflight sequences, local prefix
    /// residency, and same-node locality.
    #[derive(Debug, Clone, serde::Serialize)]
    pub struct BaselineDecodePolicy {
        pub default_decode_pages: u32,
        pub offload_wait_threshold: Duration,
    }

    impl Default for BaselineDecodePolicy {
        fn default() -> Self {
            Self {
                default_decode_pages: 4,
                offload_wait_threshold: Duration::from_millis(200),
            }
        }
    }

    impl DecodePolicy for BaselineDecodePolicy {
        fn stateless_decode_binding(&self) -> Result<Vec<u8>, String> {
            postcard::to_stdvec(&("BaselineDecodePolicy/1", self)).map_err(|e| e.to_string())
        }

        fn offload_delay(&self) -> Option<Duration> {
            Some(self.offload_wait_threshold)
        }

        fn schedule_decode(
            &mut self,
            job: &DecodeJobView<'_>,
            tier_view: &DecodeTierView<'_>,
        ) -> DecodeDecision {
            let best = tier_view
                .replicas
                .iter()
                .copied()
                .filter(|r| {
                    r.model_id() == job.model_id && r.effective_seqs() < r.capabilities.max_seqs
                })
                .min_by_key(|r| {
                    let remote_penalty = u8::from(r.node_id != job.prefill_node);
                    let local_prefix_pages = tier_view.local_prefix_pages(r.id);
                    let local_prefix_tokens = u64::from(local_prefix_pages)
                        .saturating_mul(u64::from(r.capabilities.page_tokens));
                    let delta_prompt_tokens =
                        u64::from(job.prompt_tokens).saturating_sub(local_prefix_tokens);
                    let projected_cost =
                        r.effective_kv_tokens().saturating_add(delta_prompt_tokens);
                    (
                        r.load.free_kv_slots
                            < job.workspace_demand(
                                r,
                                local_prefix_pages,
                                self.default_decode_pages,
                            ),
                        projected_cost,
                        r.effective_seqs(),
                        std::cmp::Reverse(local_prefix_pages),
                        remote_penalty,
                        r.id,
                    )
                });
            if let Some(rep) = best {
                DecodeDecision::Dispatch {
                    replica_id: rep.id,
                    decode_pages: self.default_decode_pages,
                }
            } else {
                DecodeDecision::Wait {
                    offload_p_to_host: self.offload_after_wait(job.location, job.wait_time),
                }
            }
        }
    }

    /// Locality-aware source selector and watermark-based multi-level eviction policy:
    /// prefers local GPU, then local HostLocal DRAM ahead of remote GPU, then local HostPool,
    /// then remote Host DRAM, then local/remote Storage in ascending priority order.
    #[derive(Debug, Clone, serde::Serialize)]
    pub struct LocalityCachePolicy {
        /// Trigger reclaim when a pool's free fraction drops below this percentage (0..100).
        pub low_free_percent: u32,
        /// Target free percentage after reclaim.
        pub target_free_percent: u32,
        pub max_nodes_per_reclaim: u32,
    }

    impl Default for LocalityCachePolicy {
        fn default() -> Self {
            Self {
                low_free_percent: 15,
                target_free_percent: 25,
                max_nodes_per_reclaim: 64,
            }
        }
    }

    impl CachePolicy for LocalityCachePolicy {
        fn stateless_cache_binding(&self) -> Result<Vec<u8>, String> {
            postcard::to_stdvec(&("LocalityCachePolicy/1", self)).map_err(|e| e.to_string())
        }

        fn select_load_source(
            &self,
            _dst_node: NodeId,
            candidates: &[SlotLocation],
        ) -> Option<SlotRef> {
            candidates
                .iter()
                .min_by_key(|c| match (c.tier, c.same_node_as_dst) {
                    (crate::ids::CacheTier::GpuWorkspace, true) => (0u8, 0u16),
                    (crate::ids::CacheTier::HostLocal, true) => (1, 0),
                    (crate::ids::CacheTier::GpuWorkspace, false) => (2, 0),
                    (crate::ids::CacheTier::HostPool, true) => (3, 0),
                    (crate::ids::CacheTier::HostLocal, false) => (4, 0),
                    (crate::ids::CacheTier::HostPool, false) => (4, 1),
                    (crate::ids::CacheTier::Storage { priority }, true) => (5, priority),
                    (crate::ids::CacheTier::Storage { priority }, false) => (6, priority),
                })
                .map(|c| c.slot)
        }

        fn plan_reclaim(&mut self, view: &CachePoolView<'_>) -> Vec<ReclaimPlan> {
            let mut plans = Vec::new();
            for p in view.pools {
                if p.quota == 0 || p.nodes == 0 {
                    continue;
                }
                let low = (u64::from(p.quota) * u64::from(self.low_free_percent) / 100) as u32;
                let target =
                    (u64::from(p.quota) * u64::from(self.target_free_percent) / 100).max(1) as u32;
                if p.available < low {
                    plans.push(ReclaimPlan {
                        pool: p.pool,
                        kind: p.kind,
                        target_free: target,
                        max_nodes: self.max_nodes_per_reclaim,
                    });
                }
            }
            plans
        }
    }

    /// Step-based lead-time handoff policy enforcing `select_lead_steps >= transfer_lead_steps`.
    /// Defaults to `(1, 1)` for 1-step RDMA pre-selection and pre-transfer; `(0, 0)` disables
    /// lead-time binding and degrades to post-Prefill handoff.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
    pub struct LeadStepHandoffPolicy {
        pub select_lead_steps: u32,
        pub transfer_lead_steps: u32,
    }

    impl LeadStepHandoffPolicy {
        pub fn new(select_lead_steps: u32, transfer_lead_steps: u32) -> Self {
            assert!(
                select_lead_steps >= transfer_lead_steps,
                "select_lead_steps must be >= transfer_lead_steps"
            );
            Self {
                select_lead_steps,
                transfer_lead_steps,
            }
        }

        pub fn post_prefill() -> Self {
            Self {
                select_lead_steps: 0,
                transfer_lead_steps: 0,
            }
        }

        fn transfer_lead(&self, tokens: u32) -> u32 {
            if self.transfer_lead_steps == 0 {
                return 0;
            }
            // For prompts >= 64K tokens, widen the pre-transfer lead window across
            // chunk seals so each sealed 16K chunk streams over RDMA and fans out
            // incrementally on D instead of bursting near the end of prefill.
            let adaptive = if tokens >= 65_536 {
                (tokens / 16_384).saturating_sub(1).clamp(2, 16)
            } else {
                1
            };
            self.transfer_lead_steps.max(adaptive)
        }
    }

    impl Default for LeadStepHandoffPolicy {
        fn default() -> Self {
            Self::new(1, 1)
        }
    }

    impl HandoffLeadPolicy for LeadStepHandoffPolicy {
        fn stateless_handoff_lead_binding(&self) -> Result<Vec<u8>, String> {
            postcard::to_stdvec(&("LeadStepHandoffPolicy/1", self)).map_err(|e| e.to_string())
        }

        fn should_select_decode(&self, view: &PrefillProgressView<'_>) -> DecodeSelectAction {
            let lead = self.select_lead_for_prompt(view.prompt_tokens);
            if lead > 0 && view.remaining_steps_est <= lead {
                DecodeSelectAction::SelectNow
            } else {
                DecodeSelectAction::Defer
            }
        }

        fn plan_pre_transfer(&self, view: &PrefillProgressView<'_>) -> PreTransferAction {
            if view.selected_decode.is_some()
                && self.transfer_lead_steps > 0
                && view.remaining_steps_est <= self.transfer_lead(view.prompt_tokens)
                && view.ready_full_pages > view.transferred_pages
            {
                PreTransferAction::TransferUpTo {
                    full_pages: view.ready_full_pages,
                }
            } else {
                PreTransferAction::Defer
            }
        }

        fn select_lead_steps(&self) -> u32 {
            self.select_lead_steps
        }

        fn select_lead_for_prompt(&self, tokens: u32) -> u32 {
            self.select_lead_steps.max(self.transfer_lead(tokens))
        }
    }

    #[test]
    fn lead_window_scales_and_preserves_disabled_modes() {
        let policy = LeadStepHandoffPolicy::new(2, 1);
        for (tokens, select, transfer) in [
            (0, 2, 1),
            (32_768, 2, 1),
            (65_535, 2, 1),
            (65_536, 3, 3),
            (131_072, 7, 7),
            (196_608, 11, 11),
            (262_144, 15, 15),
            (1_048_576, 16, 16),
            (u32::MAX, 16, 16),
        ] {
            assert_eq!(policy.select_lead_for_prompt(tokens), select);
            assert_eq!(policy.transfer_lead(tokens), transfer);
        }
        assert_eq!(
            LeadStepHandoffPolicy::post_prefill().select_lead_for_prompt(1_048_576),
            0
        );
        assert_eq!(LeadStepHandoffPolicy::new(2, 0).transfer_lead(1_048_576), 0);
    }

    pub type DefaultRouterPolicy = CompositePolicy<
        LeastLoadedPreprocess,
        BaselinePrefillPolicy,
        BaselineDecodePolicy,
        LocalityCachePolicy,
        LeadStepHandoffPolicy,
    >;

    pub fn default_policy() -> DefaultRouterPolicy {
        CompositePolicy {
            preprocess: LeastLoadedPreprocess::default(),
            prefill: BaselinePrefillPolicy::default(),
            decode: BaselineDecodePolicy::default(),
            cache: LocalityCachePolicy::default(),
            handoff_lead: LeadStepHandoffPolicy::default(),
        }
    }
}

#[cfg(test)]
mod migration_tests {
    use super::*;

    #[test]
    fn stateless_migration_requires_each_component_and_matching_configuration() {
        let now = Instant::now();
        let mut policy = defaults::default_policy();
        let data = policy.migration_export(now).unwrap();
        policy.migration_import(&data, now).unwrap();
        policy.decode.default_decode_pages += 1;
        assert!(policy.migration_import(&data, now).is_err());

        struct Custom;
        impl HandoffLeadPolicy for Custom {
            fn should_select_decode(&self, _: &PrefillProgressView<'_>) -> DecodeSelectAction {
                DecodeSelectAction::Defer
            }
            fn plan_pre_transfer(&self, _: &PrefillProgressView<'_>) -> PreTransferAction {
                PreTransferAction::Defer
            }
        }
        let mut unknown = defaults::default_policy().with_handoff_lead(Custom);
        assert!(unknown.migration_export(now).is_err());
        assert!(unknown.migration_import(&data, now).is_err());
    }
}
