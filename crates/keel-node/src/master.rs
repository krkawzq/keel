//! Model-agnostic Node Master orchestrating local `Replica`s, `HostPool`s, `KvMover`,
//! `RegionCatalog`, `StreamTable`, and `keel-link` control/response streams.

mod control;
mod drivers;
mod elastic;
#[cfg(test)]
mod handoff_tests;
mod imports;
mod lifecycle;
mod moves;
mod observe;
mod recovery;
mod registration;
mod tuning;
mod vision;

use control::{ControlQueue, OutboundCtrl};
use imports::{Command, Imports, PreconnectWorker};

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::os::fd::{AsRawFd, RawFd};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::str::FromStr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::task::Waker;
use std::time::{Duration, Instant};

use keel_engine::{
    CatalogError, ExternalAdmit, HostPool, KvMover, Layouts, LeaseId as EngineLeaseId,
    LogicalAnchor, LogicalCopy, MediaInput, MediaPixels, Notice, Output, RankPlace, RegionCatalog,
    RegionId as EngineRegionId, RemoteRegionSpec, Replica, ReplicaError, Request as EngineRequest,
    SlotRef as EngineSlotRef, TicketId as EngineTicketId,
};
use keel_engine_protocol::{Coverage, KindId};
use keel_link::{
    Addr, CallId, CallOpts, DialSpec, Endpoint, EpId, Flush, Incoming, Link, LinkAddr, Peer,
    PeerEvent, Prio, ProcName, Retry, SendOpts, StreamOpts, Watch,
};
use keel_multithread::{Budget, BudgetPermit, Lane, Pool, Task};
use keel_pages::Part;
use keel_protocol::ApiError;
use keel_render::FinishReason as StreamFinish;
use keel_response::{
    CONTENT_TYPE_JSON, PromptUsage as ResponsePromptUsage, ResponseTarget, output_error_to_api,
};
use keel_router::wire::{
    ASSIGN_NODE_SPEC, BIND_DECODE_TARGET, BindDecodeTargetCmd, CANCEL_ON_NODE, CHECKPOINT_READY,
    CancelOnNodeMsg, DECODE_MEDIA, DecodeMediaReply, DecodeMediaReq, FENCE_NODE, FINISH_LEASE,
    FRONTIER_READ_DONE, FRONTIER_WRITTEN, FinishLeaseMsg, FrontierPoolRegistration,
    FrontierReadDoneMsg, FrontierWrittenMsg, GROW_LEASE, GrowLeaseReq, HANDOFF_COMMIT,
    HANDOFF_OFFLOADED, HANDOFF_STATE_LOADED, HandoffCommitMsg, HandoffOffloadedMsg,
    HandoffStateLoadedMsg, HostPoolRegistration, KV_LOADED, KvLoadedMsg, MAX_SEAL_RANGE_PAGES,
    NODE_HEARTBEAT, NodeHeartbeatMsg, OFFLOAD_HANDOFF, OffloadHandoffCmd, PRE_TRANSFER_WAVE_DONE,
    PREFILL_DONE, PREFILL_HANDOFF_SENT, PREFILL_LEAD_TRIGGER, PREPARE_DECODE, PREPARE_VISION,
    PreTransferWaveDoneMsg, PrefillDoneMsg, PrefillHandoffSentMsg, PrefillLeadTriggerMsg,
    PrepareDecodeCmd, PrepareVisionCmd, PreprocessLoadReport, RECLAIM_DONE, RECLAIM_MOVE,
    REGION_FAILED, REGISTER_NODE, REPLICA_ROLE_APPLIED, RESERVE_FRONTIER, RESPONSE_STREAM,
    RUN_PREFILL, ReclaimDoneMsg, ReclaimMoveCmd, RegionFailedMsg, RegisterNodeReply,
    RegisterNodeReq, ReplicaLoadReport, ReplicaRegistration, ReserveFrontierWireOutcome,
    ReserveFrontierWireReq, RunPrefillCmd, SEAL_PROGRESS, SEAL_RANGE, SET_NODE_DRAIN,
    SET_REPLICA_ROLE, SHARED_LOAD_DONE, SHUTDOWN_NODE, SPAN_WRITTEN, START_DECODE, STOP_WORKLOAD,
    SealProgressMsg, SealRangeMsg, SetNodeDrainMsg, SetReplicaRoleCmd, SharedLoadDoneMsg,
    SpanWrittenMsg, StartDecodeCmd, UPDATE_REPLICA_SCHED_PARAMS, UpdateReplicaSchedParamsCmd,
    VISION_RESULT, VisionResult,
};
use keel_router::{
    CacheDomain, CacheTier, HandoffDesc, IncarnationId, IngressReturn, LeaseId as RouterLeaseId,
    NodeAssignment, NodeId, PartWire, PrefillRequestDirective, PreprocessedJob, PromptUsage,
    RegionExport, RegionId as RouterRegionId, ReplicaId, ReplicaRole, ReqId, ResponseHead,
    SlotCopy, SlotRef as RouterSlotRef, StorageScope, TicketId as RouterTicketId, TierId,
};
use keel_stream::{Feedback, StreamInit, StreamSlot, StreamTable};
use keel_transport::{Fabric, Priority};

use crate::StreamOutputFactory;
use crate::config::{
    FrontierPoolAttachment, HostPoolAttachment, ManagedReplicaSpec, NodeMasterConfig,
    ReplicaColdRebuilder, RoleRestartRebuilder, StoragePoolAttachment,
};
use crate::stream_bridge::{
    BuiltDecodeStream, ChunkQueue, DirtyStreams, EncodingChunkSink, FRAME_LIMIT, NoopOutput,
    OutboundStream, ReadyStreamQueue,
};

const PEER_DIAL_TIMEOUT: Duration = Duration::from_secs(5);
const PEER_RETRY_POLL_INTERVAL: Duration = Duration::from_millis(20);
const REREGISTER_RETRY_BACKOFF: Duration = Duration::from_millis(100);
const STALE_HANDOFF_TTL: Duration = Duration::from_secs(60);
/// Bounded window during which an out-of-order `HandoffCommitMsg` (arriving before
/// `PrepareDecodeCmd`) signals an imminent handoff for Decode micro-coalescing.
const IMMINENT_HANDOFF_COMMIT_WINDOW: Duration = Duration::from_millis(50);
/// Maximum pages per striped pre-transfer wave that triggers asynchronous D-side NVLink fanout.
const STRIPED_FANOUT_WAVE_PAGES: u32 = 256;

/// Errors returned by [`NodeMaster`] construction and registration.
#[derive(Debug, thiserror::Error)]
pub enum NodeError {
    #[error(transparent)]
    Transport(#[from] keel_transport::Error),
    #[error(transparent)]
    Catalog(#[from] CatalogError),
    #[error(transparent)]
    Link(#[from] keel_link::Error),
    #[error("node is already registered")]
    AlreadyRegistered,
    #[error("router registration failed: {0}")]
    Registration(String),
    #[error("router registration timed out")]
    RegistrationTimeout,
}

/// Control-plane lifecycle transition signalled by `keel-router` while [`NodeMaster`] is active.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NodeLifecycleSignal {
    /// Router instructed this node to stop its active workload and return to standby.
    StopWorkload { generation: u64, reason: String },
    /// Router pushed a newer workload assignment while a previous generation was active.
    Reassign(NodeAssignment),
    /// Router fenced this `(node_id, incarnation)` and the daemon must re-handshake.
    Fenced { reason: String },
    /// Router instructed the node daemon to shut down permanently.
    Shutdown { reason: String },
    /// Router `keel-link` peer disconnected while operating under a managed incarnation.
    RouterDisconnected,
}

impl NodeLifecycleSignal {
    fn priority(&self) -> u8 {
        match self {
            Self::StopWorkload { .. } => 1,
            Self::Reassign(_) => 2,
            Self::RouterDisconnected => 3,
            Self::Fenced { .. } => 4,
            Self::Shutdown { .. } => 5,
        }
    }
}

struct ManagedReplica {
    tuning: keel_router::wire::NodeTuning,
    assembly: Option<keel_router::PrefillAssemblyConfig>,
    prefill_share_barrier: bool,
    defaults: keel_engine::ReplicaDefaults,
    media_defaults: Option<keel_engine::VisionBatchPolicy>,
    role_generation: u64,
    /// One pending restart or in-session profile activation per replica.
    restart_target: Option<SetReplicaRoleCmd>,
    home: keel_router::wire::RegistrationHome,
    profile_retried: bool,
    after_expansion: Option<(u64, SetReplicaRoleCmd)>,
    last_role_ack: Option<SetReplicaRoleCmd>,
    role_rebuilder: Option<RoleRestartRebuilder>,
    cold_rebuilder: Option<ReplicaColdRebuilder>,
    /// Global `RegionId`s indexed by `KindId.0`.
    global_workspace_regions: Vec<RouterRegionId>,
    /// Node-unique registry IDs preserved across re-registration and rebuild.
    registration_regions: Vec<EngineRegionId>,
    /// Local `KvPool` `RegionId` -> `(KindId, Router global RegionId)`.
    local_region_map: HashMap<EngineRegionId, (KindId, RouterRegionId)>,
    boundary_kinds: Vec<KindId>,
    replica: drivers::ManagedDriver,
    role: ReplicaRole,
    tier: Option<TierId>,
    ep_name: String,
    slots_per_kind: Vec<u32>,
    healthy: bool,
    stalled_moves: usize,
    draining: bool,
    replica_epoch: u64,
    health_state: keel_router::wire::ReplicaHealthState,
    circuit_breaker: recovery::ReplicaCircuitBreaker,
    cold_rebuild: Option<recovery::ColdRebuildState>,
    pending_reattach: Option<recovery::PendingReattach>,
    fence_worker: Option<std::thread::JoinHandle<()>>,
}

impl ManagedReplica {
    fn accepting(&self) -> bool {
        self.healthy
            && self.stalled_moves == 0
            && self.restart_target.is_none()
            && self.cold_rebuild.is_none()
            && self.pending_reattach.is_none()
            && matches!(
                self.health_state,
                keel_router::wire::ReplicaHealthState::Online { .. }
            )
            && matches!(
                self.replica.recovery_status(),
                keel_engine::RecoveryStatus::Online
            )
            && !self.replica.stalled()
    }

    fn translate_tail_pages(&self, tail_pages: &[EngineSlotRef]) -> Vec<(KindId, RouterSlotRef)> {
        tail_pages
            .iter()
            .filter_map(|s| {
                if let Some((kind_idx, &global_rid)) = self
                    .global_workspace_regions
                    .iter()
                    .enumerate()
                    .find(|&(_, &g)| EngineRegionId(g.0) == s.region)
                {
                    return Some((
                        KindId(kind_idx as u16),
                        RouterSlotRef {
                            region: global_rid,
                            span: s.span,
                            index: s.index,
                        },
                    ));
                }
                let &(kind, global_rid) = self.local_region_map.get(&s.region)?;
                Some((
                    kind,
                    RouterSlotRef {
                        region: global_rid,
                        span: s.span,
                        index: s.index,
                    },
                ))
            })
            .collect()
    }

    fn translate_state_slots(
        &self,
        state_slots: &[(KindId, EngineSlotRef)],
    ) -> Vec<(KindId, RouterSlotRef)> {
        state_slots
            .iter()
            .map(|&(kind, s)| {
                let global_rid = self
                    .global_workspace_regions
                    .get(usize::from(kind.0))
                    .copied()
                    .unwrap_or(RouterRegionId(s.region.0));
                (
                    kind,
                    RouterSlotRef {
                        region: global_rid,
                        span: s.span,
                        index: s.index,
                    },
                )
            })
            .collect()
    }

    fn translate_boundary_slots(&self, boundary: &[EngineSlotRef]) -> Vec<RouterSlotRef> {
        boundary
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let global_rid = self
                    .boundary_kinds
                    .get(i)
                    .and_then(|bk| {
                        self.global_workspace_regions
                            .get(usize::from(bk.0))
                            .copied()
                    })
                    .or_else(|| self.local_region_map.get(&s.region).map(|&(_, g)| g))
                    .unwrap_or(RouterRegionId(s.region.0));
                RouterSlotRef {
                    region: global_rid,
                    span: s.span,
                    index: s.index,
                }
            })
            .collect()
    }
}

enum PoolBacking {
    Host(HostPool),
    Storage(Vec<(KindId, EngineRegionId)>),
}

impl PoolBacking {
    fn regions(&self) -> &[(KindId, EngineRegionId)] {
        match self {
            Self::Host(pool) => pool.regions(),
            Self::Storage(regions) => regions,
        }
    }

    fn staging_regions(&self) -> &[(KindId, EngineRegionId)] {
        match self {
            Self::Host(pool) => pool.staging_regions(),
            Self::Storage(_) => &[],
        }
    }
}

struct PendingPersistentPool {
    backing: PoolBacking,
    tier: CacheTier,
    domain: CacheDomain,
    slots_per_kind: Vec<(KindId, u32)>,
    handoff_staging_slots: u32,
    scope: StorageScope,
}

struct RegisteredHostPool {
    backing: PoolBacking,
    tier: CacheTier,
    domain: CacheDomain,
    slots_per_kind: Vec<(KindId, u32)>,
    handoff_staging_slots: u32,
    scope: StorageScope,
    global_regions: Vec<(KindId, RouterRegionId)>,
    global_staging_regions: Vec<(KindId, RouterRegionId)>,
}

struct PendingBoundHandoff {
    span_lengths: Vec<u64>,
    first_token: u32,
    first_token_logprob: Option<Vec<u8>>,
    sealed_pages: u32,
    prompt_usage: PromptUsage,
}

struct BoundDecodeTarget {
    striped_kinds: Vec<KindId>,
    decode_replica: ReplicaId,
    decode_proc: ProcName,
    decode_ep: String,
    decode_lease: RouterLeaseId,
    skip_pages: u32,
    transferred_pages: u32,
    pre_transfer_up_to: u32,
    page_tables: Vec<(KindId, Vec<RouterSlotRef>)>,
    tail_slots: Vec<(KindId, RouterSlotRef)>,
    state_slots: Vec<(KindId, RouterSlotRef)>,
    in_flight_push_tickets: usize,
    push_failed: bool,
    push_error: Option<String>,
    handoff_ready: Option<PendingBoundHandoff>,
    cancelled: bool,
}

struct ActivePrefill {
    replica_id: ReplicaId,
    lease: RouterLeaseId,
    prompt_tokens: u32,
    matched_pages: u32,
    page_tokens: u32,
    sealed_pages: u32,
    page_tables: Vec<(KindId, Vec<RouterSlotRef>)>,
    /// Set once the local `Replica` has exited this request (`Handoff`/`Finished`/`Failed`/`Dead`).
    replica_done: bool,
    /// A recall stays latched through prefix completion and late bind imports.
    release_target: Option<RouterLeaseId>,
    bound: Option<BoundDecodeTarget>,
}

/// Only the partial prompt tail is needed to extend the chained keys.
/// A generated final token has not been consumed by the model.
struct OutputPrefix {
    previous: keel_pages::PageKey,
    page: usize,
    tail: Vec<u32>,
    digest: Option<[u8; 16]>,
}

impl OutputPrefix {
    fn for_job(
        job: &PreprocessedJob,
        continuation: Option<keel_router::UsageContinuation>,
    ) -> Option<Box<Self>> {
        let continuation = continuation?;
        let page = continuation.block_tokens as usize;
        if page == 0 {
            return None;
        }
        let start = job.tokens.len() / page * page;
        let media: Vec<_> = job
            .media_spans
            .iter()
            .filter(|m| m.end_token as usize > start)
            .map(|m| MediaInput {
                span: (m.start_token, m.end_token),
                digest: m.media_id,
            })
            .collect();
        Some(Box::new(Self {
            previous: continuation.previous,
            page,
            tail: job.tokens[start..].to_vec(),
            digest: keel_scheduling::prefix::media_digest(start, start + page, &media),
        }))
    }

    fn complete(mut self, tokens: &[u32]) -> Vec<keel_pages::PageKey> {
        let mut consumed = &tokens[..tokens.len().saturating_sub(1)];
        let pages = (self.tail.len() + consumed.len()) / self.page;
        if pages == 0 {
            return Vec::new();
        }
        let mut keys = Vec::with_capacity(pages);
        // Only the first mixed page needs staging. Full output pages can be
        // hashed directly from the accepted sequence, including after retry.
        if !self.tail.is_empty() {
            let (head, rest) = consumed.split_at(self.page - self.tail.len());
            self.tail.extend_from_slice(head);
            let key = self.previous.next(&self.tail, self.digest.as_ref());
            self.previous = key;
            keys.push(key);
            consumed = rest;
        }
        for chunk in consumed.chunks_exact(self.page) {
            let key = self.previous.next(chunk, None);
            self.previous = key;
            keys.push(key);
        }
        keys
    }
}

struct ActiveDecode {
    output_prefix: Option<Box<OutputPrefix>>,
    replica_id: ReplicaId,
    lease: RouterLeaseId,
    backpressure_aborted: bool,
    handoff_pull_started: Option<Instant>,
}

/// Per-lease physical sealing progress and release barrier owned by `NodeMaster`.
struct LeaseSealState {
    req_id: ReqId,
    epoch: u32,
    queued_depth: u32,
    confirmed_depth: u32,
    confirmed_key: Option<keel_pages::PageKey>,
    confirmed_incarnation: u64,
    abandoned: bool,
    pending_finish: Option<(FinishLeaseMsg, Instant)>,
}

struct PreparedDecode {
    striped_kinds: Vec<KindId>,
    /// Logical page indices already submitted for asynchronous wave fanout on D.
    fanned_pages: HashSet<u32>,
    /// In-flight background wave NVLink fanout tickets for this prepared decode.
    in_flight_wave_fanouts: usize,
    received_at: Instant,
    source_lease: RouterLeaseId,
    continuation: Option<keel_router::UsageContinuation>,
    replica_id: ReplicaId,
    lease: RouterLeaseId,
    job: PreprocessedJob,
    matched_pages: u32,
    page_tables: Vec<(KindId, Vec<RouterSlotRef>)>,
    boundary_slots: Vec<(KindId, RouterSlotRef)>,
    private_slots: Vec<(KindId, RouterSlotRef)>,
    deferred: Arc<DeferredDecodeOutput>,
    prefix_load_done: bool,
    pending_shared_tickets: HashSet<RouterTicketId>,
    shared_deadline: Option<Instant>,
    load_failed: bool,
    fail_error: Option<String>,
    cancelled: bool,
    commit: Option<HandoffCommitMsg>,
    commit_received_at: Option<Instant>,
    frontier_capture: bool,
}

enum PendingFrontierReserve {
    Capture(Box<PendingFrontierCapture>),
    OutputGrant {
        epoch: u32,
        replica_id: ReplicaId,
        req_id: ReqId,
        lease: RouterLeaseId,
        domain: CacheDomain,
    },
}

impl PreparedDecode {
    /// Returns `true` only when Prefill has finished and committed a successful handoff
    /// (`commit.ok == true`) within `IMMINENT_HANDOFF_COMMIT_WINDOW`, so pre-reserved
    /// preparations still waiting on Prefill—and slow/stalled shared prefix loads—never
    /// trigger unbounded repeated `coalesce_hold` stalls on Decode.
    fn is_imminent_handoff(&self, rid: ReplicaId, now: Instant) -> bool {
        self.replica_id == rid
            && !self.cancelled
            && !self.load_failed
            && self.commit.as_ref().is_some_and(|c| c.ok)
            && self.commit_received_at.is_some_and(|ts| {
                now.saturating_duration_since(ts) <= IMMINENT_HANDOFF_COMMIT_WINDOW
            })
    }

    fn install_span_lengths(&mut self) -> Result<(), String> {
        let commit = self.commit.as_ref().ok_or("missing handoff commit")?;
        let mut lengths = commit.span_lengths.iter().copied();
        let mut install = |slot: &mut RouterSlotRef| -> Result<(), String> {
            if let Some(span) = &mut slot.span {
                let len = lengths
                    .next()
                    .filter(|&n| n > 0 && n <= span.capacity)
                    .ok_or("missing or invalid handoff span length")?;
                span.len = len;
                span.capacity = len;
            }
            Ok(())
        };
        for (_, table) in &mut self.page_tables {
            if table.first().is_some_and(|s| s.span.is_some()) {
                let range = self.matched_pages as usize..commit.sealed_pages as usize;
                for slot in table
                    .get_mut(range)
                    .ok_or("handoff outside reserved table")?
                {
                    install(slot)?;
                }
            }
        }
        for (_, slot) in &mut self.private_slots {
            install(slot)?;
        }
        if lengths.next().is_some() {
            return Err("excess handoff span lengths".into());
        }
        Ok(())
    }
}

enum DeferredOutputEvent {
    Append(u32, Vec<u32>, Vec<Option<keel_stream::RawTokenLogprob>>),
    Finish(u32, StreamFinish),
    Validate(
        u32,
        Vec<u32>,
        Vec<Option<keel_stream::RawTokenLogprob>>,
        StreamFinish,
    ),
}

enum DeferredOutputState {
    Buffering(Vec<DeferredOutputEvent>),
    Attached(Arc<StreamSlot>),
    Aborted,
}

/// Output adapter passed to `Replica::submit_admitted` while `StreamInit` builds asynchronously
/// on `keel-multithread`, allowing Fabric KV DMA (and early decoding) to overlap with stream setup.
struct DeferredDecodeOutput {
    retries: u8,
    state: parking_lot::Mutex<DeferredOutputState>,
}

impl DeferredDecodeOutput {
    fn new(max_retries: u8, sampling: &keel_engine_protocol::SamplingParams) -> Self {
        // A new RNG stream cannot change a greedy choice.
        let retries = if sampling.temperature > 0.0 && sampling.top_k != 1 && sampling.top_p > 0.0 {
            max_retries
        } else {
            0
        };
        Self {
            retries,
            state: parking_lot::Mutex::new(DeferredOutputState::Buffering(Vec::new())),
        }
    }

    fn attach(&self, target: Arc<StreamSlot>) {
        let buffered = {
            let mut st = self.state.lock();
            match std::mem::replace(&mut *st, DeferredOutputState::Attached(target.clone())) {
                DeferredOutputState::Buffering(events) => events,
                DeferredOutputState::Aborted => {
                    *st = DeferredOutputState::Aborted;
                    return;
                }
                DeferredOutputState::Attached(_) => return,
            }
        };
        for ev in buffered {
            match ev {
                DeferredOutputEvent::Append(epoch, tokens, logprobs) => {
                    if logprobs.is_empty() {
                        let _ = target.append(epoch, &tokens);
                    } else {
                        let _ = target.append_with_logprobs(epoch, &tokens, &logprobs);
                    }
                }
                DeferredOutputEvent::Finish(epoch, reason) => {
                    let _ = target.finish_final(epoch, reason);
                }
                DeferredOutputEvent::Validate(epoch, tokens, scores, reason) => {
                    let _ = target.finish_batch(epoch, &tokens, &scores, reason);
                }
            }
        }
    }

    fn abort(&self) {
        *self.state.lock() = DeferredOutputState::Aborted;
    }
}

impl Output for DeferredDecodeOutput {
    fn append(&self, epoch: u32, tokens: &[u32]) -> bool {
        self.append_with_logprobs(epoch, tokens, &[])
    }

    fn append_with_logprobs(
        &self,
        epoch: u32,
        tokens: &[u32],
        logprobs: &[Option<keel_stream::RawTokenLogprob>],
    ) -> bool {
        let mut st = self.state.lock();
        match &mut *st {
            DeferredOutputState::Buffering(events) => {
                events.push(DeferredOutputEvent::Append(
                    epoch,
                    tokens.to_vec(),
                    logprobs.to_vec(),
                ));
                true
            }
            DeferredOutputState::Attached(target) => {
                let target = target.clone();
                drop(st);
                target.append_from_replica(epoch, tokens, logprobs)
            }
            DeferredOutputState::Aborted => false,
        }
    }

    fn waits_for_feedback(&self) -> bool {
        self.retries != 0
    }

    fn finish_batch(
        &self,
        epoch: u32,
        tokens: &[u32],
        scores: &[Option<keel_stream::RawTokenLogprob>],
        reason: StreamFinish,
    ) -> bool {
        let mut st = self.state.lock();
        match &mut *st {
            DeferredOutputState::Buffering(events) => {
                events.push(DeferredOutputEvent::Validate(
                    epoch,
                    tokens.to_vec(),
                    scores.to_vec(),
                    reason,
                ));
                true
            }
            DeferredOutputState::Attached(target) => {
                let target = target.clone();
                drop(st);
                target.finish_batch(epoch, tokens, scores, reason)
            }
            DeferredOutputState::Aborted => false,
        }
    }

    fn finish(&self, epoch: u32, reason: StreamFinish) -> bool {
        let mut st = self.state.lock();
        match &mut *st {
            DeferredOutputState::Buffering(events) => {
                events.push(DeferredOutputEvent::Finish(epoch, reason));
                true
            }
            DeferredOutputState::Attached(target) => {
                let target = target.clone();
                drop(st);
                target.finish_final(epoch, reason)
            }
            DeferredOutputState::Aborted => false,
        }
    }
}

struct PendingDecodeBuild {
    replica_id: ReplicaId,
    tier: TierId,
    sink: Arc<EncodingChunkSink>,
    deferred: Arc<DeferredDecodeOutput>,
    cancelled: Arc<AtomicBool>,
    _task: Task<()>,
}

// Charge the entire fan-out before sending any calls. A slow last image
// must not leave the other decoded rasters outside the process budget.
static PREFILL_PIXELS: std::sync::LazyLock<Budget> =
    std::sync::LazyLock::new(|| Budget::new(1 << 30));

fn rgb_bytes(blob: &keel_router::MediaBlobRef) -> Option<usize> {
    if blob.grid_h == 0 || blob.grid_w == 0 {
        return None;
    }
    (blob.target_width as usize)
        .checked_mul(blob.target_height as usize)?
        .checked_mul(3)
        .filter(|&bytes| bytes != 0)
}

fn reserve_pixels(
    blobs: &[keel_router::MediaBlobRef],
    budget: &Budget,
) -> Result<BudgetPermit, ApiError> {
    let bytes = blobs
        .iter()
        .try_fold(0usize, |sum, blob| sum.checked_add(rgb_bytes(blob)?))
        .ok_or_else(|| ApiError::bad_request("invalid_media_plan", "invalid RGB dimensions"))?;
    budget
        .try_acquire(bytes)
        .map_err(|_| ApiError::payload_too_large("images exceed prefill pixel budget"))?
        .ok_or_else(|| ApiError::overloaded("media_prefill_busy", "prefill pixel budget exhausted"))
}

fn check_pixels(
    blob: &keel_router::MediaBlobRef,
    reply: DecodeMediaReply,
) -> Result<DecodeMediaReply, ApiError> {
    if reply.media_id != blob.media_id
        || (reply.width, reply.height) != (blob.target_width, blob.target_height)
        || (reply.grid_h, reply.grid_w) != (blob.grid_h, blob.grid_w)
        || rgb_bytes(blob) != Some(reply.rgb8.len())
    {
        return Err(ApiError::upstream(
            "invalid_media_reply",
            "decoded image does not match requested blob",
        ));
    }
    Ok(reply)
}

struct VisionReservation {
    attempt: u64,
    overlap_gather: bool,
    ready: bool,
    replica: ReplicaId,
    /// CPU payload stays charged until all images have entered the staging ring.
    pixels: Option<BudgetPermit>,
}

struct PendingMediaDecode {
    pixel_permit: BudgetPermit,
    cmd: PrepareVisionCmd,
    remaining_calls: HashSet<CallId>,
    next_blob: usize,
    dial_deadline: Option<Instant>,
    decoded: Vec<MediaPixels>,
    reservation_retry: Option<(Instant, Instant)>,
}

struct PendingMediaRetry {
    cmd: PrepareVisionCmd,
    deadline: Instant,
}

enum MoveKind {
    Reclaim {
        ticket: RouterTicketId,
    },
    Offload {
        req_id: ReqId,
        ticket: keel_engine_protocol::TransferId,
    },
    PreTransfer {
        req_id: ReqId,
        wave: Option<(u32, u32)>,
    },
    FinalDelta {
        req_id: ReqId,
    },
    DecodePrefix {
        req_id: ReqId,
        ticket: Option<RouterTicketId>,
        fanout: bool,
    },
    DecodeFanoutWave {
        req_id: ReqId,
    },
    FrontierCapture {
        req_id: ReqId,
        lease: RouterLeaseId,
        domain: CacheDomain,
        reservation: keel_pages::FrontierReservation,
        commit: Box<keel_pages::FrontierCommit>,
        required_sealed_depth: u32,
    },
}

impl MoveKind {
    fn mandatory(&self) -> bool {
        matches!(
            self,
            Self::Offload { .. }
                | Self::PreTransfer { .. }
                | Self::FinalDelta { .. }
                | Self::DecodePrefix { .. }
                | Self::DecodeFanoutWave { .. }
        )
    }
}

struct PendingFrontierPool {
    _arena: keel_engine::HostFrontierArena,
    tier: CacheTier,
    domain: CacheDomain,
    groups: u32,
    group_bytes: u64,
    actual_bytes: u64,
    requested_bytes: u64,
    regions: Vec<(KindId, EngineRegionId)>,
    scope: StorageScope,
}

struct RegisteredFrontierPool {
    _arena: keel_engine::HostFrontierArena,
    tier: CacheTier,
    domain: CacheDomain,
    groups: u32,
    group_bytes: u64,
    actual_bytes: u64,
    requested_bytes: u64,
    local_regions: Vec<(KindId, EngineRegionId)>,
    global_regions: Vec<(KindId, RouterRegionId)>,
    scope: StorageScope,
}

#[derive(Debug, Clone)]
struct PendingFrontierCapture {
    replica_id: ReplicaId,
    req_id: ReqId,
    lease: RouterLeaseId,
    epoch: u32,
    domain: CacheDomain,
    point: keel_pages::FrontierPoint,
    position: u64,
    required_sealed_depth: u32,
    tail_len: u32,
    tail_slots: Vec<(KindId, EngineSlotRef)>,
    state_slots: Vec<(KindId, EngineSlotRef)>,
    page_keys: Vec<keel_pages::PageKey>,
    tokens: Vec<u32>,
    media: Vec<MediaInput>,
    tenant: Vec<u8>,
    intervals: keel_pages::GroupIntervals,
    residual: keel_pages::ResidualValidity,
    enqueued_at: Instant,
}

pub type PreprocessTuning = Box<dyn FnMut(&[u8]) -> Result<(), String> + Send>;
type PreprocessLoadProvider = Box<dyn Fn() -> PreprocessLoadReport + Send>;

/// Model-agnostic Node Master runtime orchestrating local `Replica`s, persistent `HostPool`s,
/// `KvMover`, `RegionCatalog`, `StreamTable`, and direct `RESPONSE_STREAM` delivery to Gateway.
pub struct NodeMaster {
    elastic: elastic::Transfers,
    observed_load: Arc<parking_lot::Mutex<observe::Load>>,
    preprocess_tuning: Option<PreprocessTuning>,
    runtime_ack: Option<keel_router::wire::TuningAck>,
    defaults: NodeMasterConfig,
    config: NodeMasterConfig,
    stream_min_tokens_overridden: bool,
    stream_flush_overridden: bool,
    link: Link,
    endpoint: Endpoint,
    fabric: Arc<Fabric>,
    layouts: Arc<Layouts>,
    catalog: Arc<RegionCatalog>,
    imports: Imports,
    preconnect: PreconnectWorker,
    mover: KvMover,
    pool: Pool,
    stream_lane: Lane,
    streams: StreamTable,
    output_factory: Arc<dyn StreamOutputFactory>,
    chunk_queue: Arc<ChunkQueue>,
    ready_decode_builds: Arc<ReadyStreamQueue>,
    noop_output: Arc<dyn Output>,

    node_id: Option<NodeId>,
    register_call: Option<(CallId, registration::RegistrationShape)>,
    // Once an unmanaged registration may have reached the router, local
    // mover quiescence cannot prove that remote writers have lost their keys.
    published_network_kv: bool,
    needs_reregister: bool,
    reregister_retry_after: Option<Instant>,
    reregister_replica_order: Vec<ReplicaId>,
    registration_error: Option<String>,
    pending_host_pools: Vec<PendingPersistentPool>,
    pending_frontier_pools: Vec<PendingFrontierPool>,
    pending_replicas: Vec<drivers::PendingManaged>,
    native: drivers::NativeSet,

    host_pools: Vec<RegisteredHostPool>,
    frontier_pools: Vec<RegisteredFrontierPool>,
    replicas: HashMap<ReplicaId, ManagedReplica>,
    replica_polls: drivers::ReplicaPolls,
    local_to_global_region: HashMap<EngineRegionId, RouterRegionId>,
    imported_peers: HashSet<u32>,
    dialed_peers: HashMap<ProcName, String>,

    active_prefills: HashMap<ReqId, ActivePrefill>,
    pending_bind_targets: HashMap<ReqId, BindDecodeTargetCmd>,
    hybrid_prefills: HashMap<ReqId, (ReplicaId, RouterLeaseId)>,
    active_decodes: HashMap<ReqId, ActiveDecode>,
    lease_seals: HashMap<RouterLeaseId, LeaseSealState>,
    seal_deadlines: BTreeSet<(Instant, RouterLeaseId)>,
    prepared_decodes: HashMap<ReqId, PreparedDecode>,
    shared_deadlines: BTreeSet<(Instant, ReqId)>,
    // P may deliver a retry's commit before the corresponding router
    // prepare. Only reject commits through the retired decode lease.
    cancelled_prepared: HashMap<ReqId, (RouterLeaseId, Instant)>,
    last_handoff_sweep: Instant,
    pending_handoff_commits: HashMap<ReqId, (HandoffCommitMsg, Instant)>,
    pending_decode_builds: HashMap<ReqId, PendingDecodeBuild>,
    outbound_streams: HashMap<ReqId, OutboundStream>,
    /// Streams with newly enqueued or backpressured pending frames to visit on the next flush.
    dirty_outbound_streams: DirtyStreams,
    outbound_ctrl: ControlQueue,

    vision: HashMap<ReqId, VisionReservation>,
    pending_media_decodes: HashMap<ReqId, PendingMediaDecode>,
    pending_media_retries: HashMap<ReqId, PendingMediaRetry>,
    pending_decode_calls: HashMap<CallId, (ReqId, usize, BudgetPermit)>,
    decode_window: Budget,
    decode_waiters: VecDeque<ReqId>,
    decode_window_blocked: bool,
    reservation_wakes: BTreeSet<(Instant, ReqId)>,
    pending_grow_calls: HashMap<CallId, (ReplicaId, GrowLeaseReq)>,
    grow_exhaustion: observe::GrowExhaustion,
    pending_frontier_reserves: HashMap<CallId, PendingFrontierReserve>,
    pending_reattach_calls: HashMap<CallId, ReplicaId>,
    recovery_waker: Arc<parking_lot::Mutex<Option<Waker>>>,
    replica_fds_generation: u64,
    prereserved_output_frontiers: HashMap<
        (ReqId, RouterLeaseId),
        (CacheDomain, Box<keel_router::wire::ReservedFrontierTarget>),
    >,
    lease_frontier_refs: HashMap<RouterLeaseId, usize>,
    deferred_retirements: HashMap<RouterLeaseId, OutboundCtrl>,
    frontier_queues: keel_pages::FrontierTransferQueues<(), PendingFrontierCapture>,

    next_mover_ticket: u64,
    pending_moves: HashMap<u64, moves::PendingMove>,
    move_deadlines: BTreeSet<(Instant, u64)>,

    pre_transfer_pushes: u64,
    final_delta_pushes: u64,
    handoff_commits_received: u64,

    last_heartbeat: Instant,
    progress_sequence: u64,
    preprocess_load: Option<PreprocessLoadProvider>,
    pub(crate) preprocess_drain: Option<Box<dyn Fn(bool, bool) -> bool + Send>>,
    pub(crate) observer: Option<Arc<dyn crate::AgentObserver>>,
    node_draining: bool,
    drain: lifecycle::Drain,
    pub(crate) router_session: Option<crate::handoff::Session>,
    pub(crate) handoff: crate::handoff::Handoff,
    pub(crate) chunk_migration: Option<Box<crate::handoff::ChunkControl>>,
    deferred_grows: Vec<(ReplicaId, Notice)>,
    kv_fence: KvFence,
    lifecycle_signal: Option<NodeLifecycleSignal>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum KvFence {
    Open,
    Reporting,
    Closed,
}

impl NodeMaster {
    /// Creates an unregistered `NodeMaster` owning the node's control endpoint, transport
    /// `RegionCatalog`, `KvMover`, `StreamTable`, and local `HostPool` / `Replica` attachments.
    ///
    /// Call [`Self::start_register`] (non-blocking) or [`Self::register_blocking`] to register
    /// with `keel-router` and re-bind local KV regions under Router-assigned global `RegionId`s.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        config: NodeMasterConfig,
        link: Link,
        endpoint: Endpoint,
        fabric: Arc<Fabric>,
        layouts: Arc<Layouts>,
        pool: &Pool,
        stream_lane: Lane,
        output_factory: Arc<dyn StreamOutputFactory>,
        host_pools: Vec<HostPoolAttachment>,
        replicas: Vec<ManagedReplicaSpec>,
    ) -> Result<Self, NodeError> {
        let catalog = RegionCatalog::new(fabric.clone(), layouts.clone());
        let mover = KvMover::new(fabric.clone(), layouts.clone())?;
        let streams = StreamTable::new(pool, stream_lane.clone());
        let mut elastic = elastic::Transfers::default();
        if replicas
            .iter()
            .any(|spec| spec.replica.registration().generation.exact_resume)
            && fabric.capabilities().rdma.is_some()
        {
            elastic.prewarm(&fabric, pool, &stream_lane);
        }

        endpoint.watch(Watch::All);

        // Mirror Router::register_node's descending CacheTier ordering (deepest tier first).
        let mut pending_host_pools: Vec<PendingPersistentPool> = host_pools
            .into_iter()
            .map(|h| PendingPersistentPool {
                backing: PoolBacking::Host(h.pool),
                tier: h.tier,
                domain: h.domain,
                slots_per_kind: h.slots_per_kind,
                handoff_staging_slots: h.handoff_staging_slots,
                scope: h.scope,
            })
            .collect();
        pending_host_pools.sort_by_key(|h| std::cmp::Reverse(h.tier));

        Ok(Self {
            observed_load: observe::Load::register(),
            preprocess_tuning: None,
            runtime_ack: None,
            defaults: config.clone(),
            router_session: link.session(config.router_addr.peer),
            handoff: Default::default(),
            chunk_migration: None,
            deferred_grows: Vec::new(),
            config,
            stream_min_tokens_overridden: false,
            stream_flush_overridden: false,
            link,
            endpoint,
            fabric,
            layouts,
            catalog: Arc::new(catalog),
            imports: Imports::default(),
            preconnect: PreconnectWorker::default(),
            mover,
            pool: pool.clone(),
            stream_lane,
            streams,
            output_factory,
            chunk_queue: Arc::new(ChunkQueue::new()),
            ready_decode_builds: Arc::new(ReadyStreamQueue::new()),
            noop_output: Arc::new(NoopOutput),
            node_id: None,
            register_call: None,
            published_network_kv: false,
            needs_reregister: false,
            reregister_retry_after: None,
            reregister_replica_order: Vec::new(),
            registration_error: None,
            pending_host_pools,
            pending_frontier_pools: Vec::new(),
            replica_polls: drivers::ReplicaPolls::new(replicas.len())?,
            pending_replicas: replicas
                .into_iter()
                .map(drivers::PendingManaged::try_from)
                .collect::<Result<_, _>>()?,
            native: Default::default(),
            host_pools: Vec::new(),
            frontier_pools: Vec::new(),
            replicas: HashMap::new(),
            local_to_global_region: HashMap::new(),
            imported_peers: HashSet::new(),
            dialed_peers: HashMap::new(),
            active_prefills: HashMap::new(),
            pending_bind_targets: HashMap::new(),
            hybrid_prefills: HashMap::new(),
            elastic,
            active_decodes: HashMap::new(),
            lease_seals: HashMap::new(),
            seal_deadlines: BTreeSet::new(),
            prepared_decodes: HashMap::new(),
            shared_deadlines: BTreeSet::new(),
            cancelled_prepared: HashMap::new(),
            last_handoff_sweep: Instant::now(),
            pending_handoff_commits: HashMap::new(),
            pending_decode_builds: HashMap::new(),
            outbound_streams: HashMap::new(),
            dirty_outbound_streams: DirtyStreams::default(),
            outbound_ctrl: ControlQueue::default(),
            vision: HashMap::new(),
            pending_media_decodes: HashMap::new(),
            pending_media_retries: HashMap::new(),
            pending_decode_calls: HashMap::new(),
            decode_window: Budget::new(64 << 20),
            decode_waiters: VecDeque::new(),
            decode_window_blocked: false,
            reservation_wakes: BTreeSet::new(),
            pending_grow_calls: HashMap::new(),
            grow_exhaustion: Default::default(),
            pending_frontier_reserves: HashMap::new(),
            pending_reattach_calls: HashMap::new(),
            recovery_waker: Arc::new(parking_lot::Mutex::new(None)),
            replica_fds_generation: 0,
            prereserved_output_frontiers: HashMap::new(),
            lease_frontier_refs: HashMap::new(),
            deferred_retirements: HashMap::new(),
            frontier_queues: keel_pages::FrontierTransferQueues::new(64, 64, 16, 4),
            next_mover_ticket: 1,
            pending_moves: HashMap::new(),
            move_deadlines: BTreeSet::new(),
            pre_transfer_pushes: 0,
            final_delta_pushes: 0,
            handoff_commits_received: 0,
            last_heartbeat: Instant::now(),
            progress_sequence: 0,
            preprocess_load: None,
            preprocess_drain: None,
            observer: None,
            node_draining: false,
            drain: lifecycle::Drain::default(),
            kv_fence: KvFence::Open,
            lifecycle_signal: None,
        })
    }

    /// Configures chunked streaming prefix restore on every managed replica
    /// owned by this node (both pending registration and already registered).
    pub fn set_chunked_restore_config(&mut self, config: keel_engine::ChunkedRestoreConfig) {
        for pending in &mut self.pending_replicas {
            pending.replica.set_chunked_restore_config(config);
        }
        for managed in self.replicas.values_mut() {
            managed.replica.set_chunked_restore_config(config);
        }
    }

    /// Attaches a file-backed L3 [`StoragePoolAttachment`] before node registration so it is
    /// exported and chained alongside local Host pools during `REGISTER_NODE`.
    pub fn attach_storage_pool(&mut self, storage: StoragePoolAttachment) -> Result<(), NodeError> {
        if self.node_id.is_some() || self.register_call.is_some() {
            return Err(NodeError::AlreadyRegistered);
        }
        self.pending_host_pools.push(PendingPersistentPool {
            backing: PoolBacking::Storage(storage.regions),
            tier: storage.tier,
            domain: storage.domain,
            slots_per_kind: storage.slots_per_kind,
            handoff_staging_slots: 0,
            scope: storage.scope,
        });
        self.pending_host_pools
            .sort_by_key(|h| std::cmp::Reverse(h.tier));
        Ok(())
    }

    /// Attaches a dedicated host Frontier Group arena (`HostLocal` or `HostPool`)
    /// before node registration so it is exported alongside (or independently of)
    /// regular host KV pools. Works cleanly even with zero regular host page slots.
    pub fn attach_frontier_pool(
        &mut self,
        frontier: FrontierPoolAttachment,
    ) -> Result<(), NodeError> {
        if self.node_id.is_some() || self.register_call.is_some() {
            return Err(NodeError::AlreadyRegistered);
        }
        crate::validate_frontier_tier(frontier.tier)?;
        self.pending_frontier_pools.push(PendingFrontierPool {
            _arena: frontier.arena,
            tier: frontier.tier,
            domain: frontier.domain,
            groups: frontier.groups,
            group_bytes: frontier.group_bytes,
            actual_bytes: frontier.actual_bytes,
            requested_bytes: frontier.requested_bytes,
            regions: frontier.regions,
            scope: frontier.scope,
        });
        Ok(())
    }

    /// Builder-style helper to attach host Frontier Group arenas prior to registration.
    pub fn with_frontier_pools(
        mut self,
        frontiers: Vec<FrontierPoolAttachment>,
    ) -> Result<Self, NodeError> {
        for f in frontiers {
            self.attach_frontier_pool(f)?;
        }
        Ok(self)
    }

    /// Snapshot of this node's dual-lane transfer scheduler counters
    /// (`MandatoryPd` vs `OptionalFrontier`).
    pub fn frontier_transfer_counters(&self) -> keel_pages::TransferLaneCounters {
        self.frontier_queues.counters()
    }

    /// Attaches an optional load reporter for a co-located Host `PreprocessWorker` included in
    /// periodic `NODE_HEARTBEAT` messages.
    pub fn set_preprocess_load_provider(&mut self, provider: PreprocessLoadProvider) {
        self.preprocess_load = Some(provider);
    }

    /// Attaches an optional drain callback for a co-located Host `PreprocessWorker` so node
    /// cordon and maintenance barriers close local preprocessing admission immediately.
    pub fn set_preprocess_drain(&mut self, drain: Box<dyn Fn(bool, bool) -> bool + Send>) {
        self.preprocess_drain = Some(drain);
    }

    pub fn config(&self) -> &NodeMasterConfig {
        &self.config
    }

    pub fn node_id(&self) -> Option<NodeId> {
        self.node_id
    }

    pub fn is_registered(&self) -> bool {
        self.registered_id().is_some()
    }

    fn registered_id(&self) -> Option<NodeId> {
        self.node_id.filter(|_| {
            self.kv_fence == KvFence::Open
                && !self.mover.access_lost()
                && !self.needs_reregister
                && self.lifecycle_signal.is_none()
        })
    }

    pub fn registration_error(&self) -> Option<&str> {
        self.registration_error.as_deref()
    }

    pub fn link(&self) -> &Link {
        &self.link
    }

    pub fn endpoint(&self) -> &Endpoint {
        &self.endpoint
    }

    pub fn fabric(&self) -> &Arc<Fabric> {
        &self.fabric
    }

    pub fn layouts(&self) -> &Arc<Layouts> {
        &self.layouts
    }

    pub fn catalog(&self) -> &RegionCatalog {
        &self.catalog
    }

    pub fn mover(&self) -> &KvMover {
        &self.mover
    }

    pub fn replica_ids(&self) -> Vec<ReplicaId> {
        self.replicas
            .keys()
            .copied()
            .chain(self.native.ids())
            .collect()
    }

    pub fn replica(&self, id: ReplicaId) -> Option<&Replica> {
        self.replicas.get(&id).map(|m| &*m.replica)
    }

    pub fn replica_mut(&mut self, id: ReplicaId) -> Option<&mut Replica> {
        self.replicas.get_mut(&id).map(|m| &mut *m.replica)
    }

    /// Resolve a pre-registration layout ID, unique across node-local caches.
    pub fn local_to_global_region(&self, local: EngineRegionId) -> Option<RouterRegionId> {
        self.local_to_global_region.get(&local).copied()
    }

    pub fn active_prefill_count(&self) -> usize {
        self.active_prefills.len()
    }

    pub fn pre_transfer_push_count(&self) -> u64 {
        self.pre_transfer_pushes
    }

    pub fn final_delta_push_count(&self) -> u64 {
        self.final_delta_pushes
    }

    pub fn handoff_commit_received_count(&self) -> u64 {
        self.handoff_commits_received
    }

    pub fn active_decode_count(&self) -> usize {
        self.active_decodes.len()
            + self
                .prepared_decodes
                .keys()
                .filter(|id| !self.active_decodes.contains_key(*id))
                .count()
            + self
                .pending_decode_builds
                .keys()
                .filter(|id| {
                    !self.active_decodes.contains_key(*id)
                        && !self.prepared_decodes.contains_key(*id)
                })
                .count()
    }

    /// Returns `true` when the Router peer went down after registration and the node should
    /// invoke [`Self::reregister`] once connectivity recovers.
    pub fn needs_reregister(&self) -> bool {
        self.needs_reregister
    }

    /// Returns `true` when the node has been placed into draining mode via `SET_NODE_DRAIN`
    /// or [`Self::drain_all`].
    pub fn is_node_draining(&self) -> bool {
        self.node_draining
    }

    /// Returns the highest-priority lifecycle control signal received from `keel-router`.
    pub fn lifecycle_signal(&self) -> Option<&NodeLifecycleSignal> {
        self.lifecycle_signal.as_ref()
    }

    /// Consumes the pending lifecycle control signal, if any.
    pub(crate) fn notify_fabric_listening(
        &self,
        node_id: NodeId,
        incarnation: IncarnationId,
        generation: u64,
    ) {
        if self
            .config
            .transport_peer_addr
            .parse::<std::net::SocketAddr>()
            .is_ok()
        {
            let _ = self.endpoint.send(
                self.config.router_addr,
                &keel_router::wire::FABRIC_LISTENING,
                (node_id, incarnation, generation),
                SendOpts::default(),
            );
        }
    }

    pub fn take_lifecycle_signal(&mut self) -> Option<NodeLifecycleSignal> {
        self.lifecycle_signal.take()
    }

    /// Tears down all owned workloads, clears `Layouts` and `RegionCatalog` entries for this
    /// workload, and returns the bound `keel-link::Endpoint` without unbinding `control_ep`.
    pub fn into_endpoint(mut self) -> Endpoint {
        if let Some((call, _)) = self.register_call.take() {
            self.endpoint.cancel(call);
        }
        self.clear_inflight_state();
        self.shutdown(false);
        for peer_node in std::mem::take(&mut self.imported_peers) {
            self.catalog.remove_peer(peer_node);
        }
        for hp in &self.pending_host_pools {
            for &(_, local_rid) in hp
                .backing
                .regions()
                .iter()
                .chain(hp.backing.staging_regions())
            {
                self.layouts.remove(local_rid);
            }
        }
        for fp in &self.pending_frontier_pools {
            for &(_, local_rid) in &fp.regions {
                self.layouts.remove(local_rid);
            }
        }
        for spec in &self.pending_replicas {
            for &local_rid in spec.replica.kv_pool().layout_regions() {
                self.layouts.remove(local_rid);
            }
        }
        for hp in &self.host_pools {
            for &(_, global_rid) in hp
                .global_regions
                .iter()
                .chain(hp.global_staging_regions.iter())
            {
                self.layouts.remove(EngineRegionId(global_rid.0));
            }
        }
        for fp in &self.frontier_pools {
            for &(_, global_rid) in &fp.global_regions {
                self.layouts.remove(EngineRegionId(global_rid.0));
            }
        }
        for managed in self.replicas.values() {
            for &global_rid in &managed.global_workspace_regions {
                self.layouts.remove(EngineRegionId(global_rid.0));
            }
        }
        self.endpoint
    }

    /// Terminates engine subprocesses and abandons quarantined transport/region
    /// handles without calling `deregisterMem()` or joining `preconnect`.
    ///
    /// Used only on fatal `TransportLost` exit (`exit_on_kv_loss = true`) so a
    /// wedged RDMA rail cannot deadlock teardown before the OS reaps the
    /// process, RDMA QPs, and GPU allocations atomically.
    pub fn abandon_for_exit(mut self) {
        if let Some((call, _)) = self.register_call.take() {
            self.endpoint.cancel(call);
        }
        self.abandon_all_recovery_tasks();
        self.native.stop(false);
        for spec in &mut self.pending_replicas {
            spec.replica.shutdown(false);
        }
        for managed in self.replicas.values_mut() {
            managed.draining = true;
            managed.replica.shutdown(false);
        }
        std::mem::forget(self);
    }

    /// Initiates graceful shutdown on all owned replicas, stopping new admission while allowing
    /// in-flight work to finish, and immediately notifies `keel-router` via heartbeat so new work
    /// is routed away from draining replicas.
    pub fn drain_all(&mut self) {
        self.native.stop(true);
        self.node_draining = true;
        for spec in &mut self.pending_replicas {
            spec.replica.drain();
        }
        for managed in self.replicas.values_mut() {
            managed.draining = true;
            managed.replica.drain();
        }
        self.send_heartbeat_now();
    }

    /// Gracefully shuts down all owned `Replica`s (both registered and pending), sending an
    /// orderly shutdown to underlying engine processes instead of relying on abrupt drop.
    pub fn shutdown(&mut self, drain: bool) {
        self.elastic.discard_resolvers();
        self.preconnect.shutdown();
        self.imports.shutdown();
        self.stop_all_cold_rebuilds();
        self.native.stop(false);
        for spec in &mut self.pending_replicas {
            spec.replica.shutdown(drain);
        }
        for managed in self.replicas.values_mut() {
            managed.draining = true;
            managed.replica.shutdown(drain);
        }
    }

    fn workspace_idle(&self) -> bool {
        self.elastic.idle()
            && self.native.idle()
            && self.mover.in_flight() == 0
            && self.replicas.values().all(|r| {
                r.restart_target.is_none()
                    && r.pending_reattach.is_none()
                    && r.cold_rebuild.is_none()
                    && !r.replica.engine_fence_pending()
                    && !r.replica.kv_pool().expansion_pending()
                    && r.replica.quiescent()
            })
    }

    /// Returns `true` once no active prefills, decodes, media decodes, async stream builds,
    /// outbound response streams, KV moves, or queued control messages remain.
    pub fn is_drained(&self) -> bool {
        self.quiescent(true)
    }

    fn quiescent(&self, all: bool) -> bool {
        self.imports.is_empty()
            && self.active_prefills.is_empty()
            && self.native.idle()
            && self.replicas.values().all(|r| {
                // A failed cold bind has no replacement to resume. It can
                // satisfy a stop barrier only after the old registration is
                // released. Reregistration still requires live workspaces.
                r.restart_target.is_none()
                    && r.cold_rebuild.is_none()
                    && r.pending_reattach.is_none()
                    && !r.circuit_breaker.pending_failure
                    && !r.replica.engine_fence_pending()
                    && !r.replica.kv_pool().expansion_pending()
                    && (r.replica.quiescent()
                        || (matches!(
                            r.health_state,
                            keel_router::wire::ReplicaHealthState::Quarantined { .. }
                        ) && r.global_workspace_regions.is_empty()
                            && !r.replica.has_pending_loads()
                            && r.replica.kv_pool().retirement_complete()))
            })
            && if all {
                self.mover.in_flight() == 0 && self.pending_moves.is_empty()
            } else {
                self.pending_moves
                    .values()
                    .all(|m| matches!(m.kind, MoveKind::Reclaim { .. }))
            }
            && self.pending_bind_targets.is_empty()
            && self.elastic.idle()
            && self.active_decodes.is_empty()
            && self.prepared_decodes.is_empty()
            && self.pending_handoff_commits.is_empty()
            && self.vision.is_empty()
            && self.pending_media_decodes.is_empty()
            && self.pending_media_retries.is_empty()
            && self.pending_decode_builds.is_empty()
            && self.streams.is_empty()
            && self.outbound_streams.is_empty()
            && self.pending_decode_calls.is_empty()
            && self.pending_grow_calls.is_empty()
            && self.deferred_grows.is_empty()
            && self.ready_decode_builds.is_empty()
            && self.chunk_queue.is_empty()
            && self.pending_frontier_reserves.is_empty()
            && self.prereserved_output_frontiers.is_empty()
            && self.lease_frontier_refs.is_empty()
            && self.deferred_retirements.is_empty()
            && self.seal_deadlines.is_empty()
            && self.outbound_ctrl.is_empty()
    }

    /// Monotonic generation incremented whenever a replica is replaced via cold rebuild so
    /// [`crate::NodeMasterSource`] can sync its epoll wait descriptors.
    pub fn replica_fds_generation(&self) -> u64 {
        self.replica_fds_generation
    }

    /// Returns wait file descriptors for every owned `Replica` (registered or pending).
    pub fn replica_wait_fds(&self) -> Vec<RawFd> {
        let mut fds: Vec<_> = self.native.fds().collect();
        for spec in &self.pending_replicas {
            fds.push(spec.replica.wait_fd().as_raw_fd());
        }
        for managed in self.replicas.values() {
            fds.push(managed.replica.wait_fd().as_raw_fd());
        }
        fds
    }

    /// Installs or clears the loop waker used by `StreamTable`, `ChunkQueue`, and async decode
    /// stream builders.
    pub fn set_waker(&mut self, waker: Option<Waker>) {
        *self.recovery_waker.lock() = waker.clone();
        self.streams.set_waker(waker.clone());
        self.chunk_queue.set_waker(waker.clone());
        self.ready_decode_builds.set_waker(waker);
    }

    /// Earliest upcoming timer deadline for stream flushes, periodic heartbeats,
    /// auto-reregistration, peer-dial retries, and backpressured outbound queues.
    pub fn next_deadline(&self) -> Option<Instant> {
        match self.kv_fence {
            KvFence::Reporting => return Some(Instant::now() + Duration::from_millis(1)),
            KvFence::Closed => return None,
            KvFence::Open => {}
        }
        let mut dl = self
            .streams
            .next_deadline()
            .into_iter()
            .chain(self.elastic.deadline())
            .chain(self.imports.deadline())
            .chain(self.native.deadline())
            .chain(self.move_deadlines.first().map(|&(at, _)| at))
            .chain(self.move_fence_deadline().map(|(at, _)| at))
            .chain(self.seal_deadlines.first().map(|&(at, _)| at))
            .min();
        if !self.imports.is_empty() && self.recovery_waker.lock().is_none() {
            let retry = Instant::now() + Duration::from_millis(2);
            dl = Some(dl.map_or(retry, |cur| cur.min(retry)));
        }
        if self.drain.pending() {
            // Preprocessing may run on another loop without a node waker.
            let retry = Instant::now() + Duration::from_millis(25);
            dl = Some(dl.map_or(retry, |cur| cur.min(retry)));
        }
        if let Some(&(at, _)) = self.shared_deadlines.first() {
            dl = Some(dl.map_or(at, |cur| cur.min(at)));
        }
        for managed in self.replicas.values() {
            if let Some(at) = managed.transfer_fence_deadline(self.config.kv_cancel_fence_timeout())
            {
                dl = Some(dl.map_or(at, |cur| cur.min(at)));
            }
            if let Some(at) = managed.replica.next_deadline() {
                dl = Some(dl.map_or(at, |cur| cur.min(at)));
            }
        }
        if let Some(at) = self.recovery_next_deadline() {
            dl = Some(dl.map_or(at, |cur| cur.min(at)));
        }
        if !self.pending_handoff_commits.is_empty() {
            let sweep = self.last_handoff_sweep + Duration::from_secs(1);
            dl = Some(dl.map_or(sweep, |cur| cur.min(sweep)));
        }
        if self.node_id.is_some() && !self.config.heartbeat_interval.is_zero() {
            let hb_dl = self.last_heartbeat + self.config.heartbeat_interval;
            dl = Some(dl.map_or(hb_dl, |cur| cur.min(hb_dl)));
        }
        if self.needs_reregister && self.register_call.is_none() {
            let rereg_dl = self.reregister_retry_after.unwrap_or_else(Instant::now);
            dl = Some(dl.map_or(rereg_dl, |cur| cur.min(rereg_dl)));
        }
        if !self.pending_media_retries.is_empty() {
            let soon = Instant::now() + PEER_RETRY_POLL_INTERVAL;
            for entry in self.pending_media_retries.values() {
                let retry_dl = soon.min(entry.deadline);
                dl = Some(dl.map_or(retry_dl, |cur| cur.min(retry_dl)));
            }
        }
        if let Some(&(retry_at, _)) = self.reservation_wakes.first() {
            dl = Some(dl.map_or(retry_at, |cur| cur.min(retry_at)));
        }
        if !self.decode_window_blocked
            && !self.decode_waiters.is_empty()
            && self.pending_decode_calls.len() < vision::MAX_DECODE_CALLS
        {
            return Some(Instant::now());
        }
        if self.dirty_outbound_streams.more() {
            return Some(Instant::now());
        }
        let mut has_immediate_stream_flush = false;
        for req_id in &self.dirty_outbound_streams.order {
            let Some(s) = self.outbound_streams.get(req_id) else {
                continue;
            };
            if s.closed || s.pending_frames.is_empty() {
                continue;
            }
            if let Some(open_dl) = s.open_deadline {
                let retry_dl = (Instant::now() + PEER_RETRY_POLL_INTERVAL).min(open_dl);
                dl = Some(dl.map_or(retry_dl, |cur| cur.min(retry_dl)));
            } else if s.tx.as_ref().is_none_or(|tx| tx.credit() > 0) {
                // A zero-credit try_send arms Writable or StreamEnd on the endpoint.
                has_immediate_stream_flush = true;
            }
        }
        if let Some(deadline) = self.outbound_ctrl.deadline() {
            dl = Some(dl.map_or(deadline, |cur| cur.min(deadline)));
        }
        let has_pending_flush = !self.chunk_queue.is_empty()
            || !self.ready_decode_builds.is_empty()
            || has_immediate_stream_flush;
        if has_pending_flush {
            let retry_dl = Instant::now() + Duration::from_millis(1);
            dl = Some(dl.map_or(retry_dl, |cur| cur.min(retry_dl)));
        }
        dl
    }

    /// Sends an asynchronous `REGISTER_NODE` RPC to `keel-router` exporting all local `HostPool`,
    /// `HostHandoffStaging`, and `Replica` workspace regions.
    pub fn start_register(&mut self) -> Result<CallId, NodeError> {
        if self.kv_fence != KvFence::Open || self.mover.access_lost() {
            return Err(NodeError::Registration("KV backing is quarantined".into()));
        }
        if self.node_id.is_some() {
            return Err(NodeError::AlreadyRegistered);
        }
        if let Some((call, _)) = self.register_call {
            return Ok(call);
        }

        self.check_network_rebind()?;
        let mut host_regs = Vec::with_capacity(self.pending_host_pools.len());
        for hp in &self.pending_host_pools {
            let mut exports = Vec::new();
            for &(kind, local_rid) in hp.backing.regions() {
                let slots = hp
                    .slots_per_kind
                    .iter()
                    .find(|(k, _)| *k == kind)
                    .map(|&(_, s)| s)
                    .unwrap_or(0);
                exports.extend(self.export_local_region(kind, local_rid, slots)?);
            }
            let mut staging_exports = Vec::new();
            if hp.handoff_staging_slots > 0 {
                for &(kind, local_rid) in hp.backing.staging_regions() {
                    staging_exports.extend(self.export_local_region(
                        kind,
                        local_rid,
                        hp.handoff_staging_slots,
                    )?);
                }
            }
            host_regs.push(HostPoolRegistration {
                tier: hp.tier,
                domain: hp.domain.clone(),
                slots_per_kind: hp.slots_per_kind.clone(),
                exports,
                handoff_staging_slots: hp.handoff_staging_slots,
                staging_exports,
                scope: hp.scope,
            });
        }

        let mut frontier_regs = Vec::with_capacity(self.pending_frontier_pools.len());
        for fp in &self.pending_frontier_pools {
            let mut exports = Vec::new();
            let mut kinds = Vec::with_capacity(fp.regions.len());
            for &(kind, local_rid) in &fp.regions {
                kinds.push(kind);
                exports.extend(self.export_local_region(kind, local_rid, fp.groups)?);
            }
            frontier_regs.push(FrontierPoolRegistration {
                tier: fp.tier,
                domain: fp.domain.clone(),
                groups: fp.groups,
                group_bytes: fp.group_bytes,
                actual_bytes: fp.actual_bytes,
                requested_bytes: fp.requested_bytes,
                kinds,
                exports,
                scope: fp.scope,
            });
        }

        for spec in &mut self.pending_replicas {
            let pool = spec.replica.kv_pool();
            if spec.role == ReplicaRole::Decode && pool.segmented() && pool.extent_generation() == 0
            {
                spec.replica
                    .expand_kv_extent(1)
                    .map_err(|e| NodeError::Registration(e.to_string()))?;
            }
        }
        let mut replica_regs = Vec::with_capacity(self.pending_replicas.len());
        for spec in &self.pending_replicas {
            let mut exports = Vec::new();
            for (kind_idx, &local_rid) in spec.replica.kv_pool().layout_regions().iter().enumerate()
            {
                let kind = KindId(kind_idx as u16);
                let slots = spec.slots_per_kind.get(kind_idx).copied().unwrap_or(0);
                exports.extend(self.export_local_region(kind, local_rid, slots)?);
            }
            let pool = spec.replica.kv_pool();
            let bases = pool.extent_slots(true);
            for e in &mut exports {
                if bases
                    .get(e.kind.0 as usize)
                    .is_some_and(|&base| base < e.slots)
                {
                    e.mapping_generation = pool.extent_generation();
                }
            }
            replica_regs.push(ReplicaRegistration::Managed(
                keel_router::wire::ManagedRegistration {
                    base_slots_per_kind: bases,
                    active_slots_per_kind: pool.extent_slots(false),
                    receipt: Some(spec.replica.registration().clone()),
                    role: spec.role,
                    tier: spec.tier.clone(),
                    ep_name: spec.ep_name.clone(),
                    capabilities: node_capabilities(spec.replica.registration_capabilities()),
                    slots_per_kind: spec.slots_per_kind.clone(),
                    exports,
                },
            ));
        }

        replica_regs.extend(self.native.registrations());
        let req = RegisterNodeReq {
            proc_name: self.link.name().to_string(),
            control_ep: self.config.control_ep.clone(),
            link_addr: self.config.link_addr.clone(),
            transport_peer_addr: self.config.transport_peer_addr.clone(),
            host_mem_bytes: self.config.host_mem_bytes,
            preprocess: self.config.preprocess_info.clone(),
            host_pools: host_regs,
            frontier_pools: frontier_regs,
            replicas: replica_regs,
            node_id: self.config.node_id,
            incarnation: self.config.incarnation,
            assignment_generation: self.config.assignment_generation,
        };

        let exposes_kv = !self.is_managed_mode()
            && self.fabric.capabilities().rdma.is_some()
            && (req
                .host_pools
                .iter()
                .any(|p| !p.exports.is_empty() || !p.staging_exports.is_empty())
                || req.frontier_pools.iter().any(|p| !p.exports.is_empty())
                || req
                    .replicas
                    .iter()
                    .any(|r| r.managed().is_some_and(|m| !m.exports.is_empty())));
        let shape = registration::RegistrationShape::capture(&req);
        let call_id = self.endpoint.call(
            self.config.router_addr,
            &REGISTER_NODE,
            req,
            CallOpts {
                prio: Prio::Normal,
                flush: Flush::Now,
                deadline: Some(Instant::now() + self.config.rpc_timeout),
            },
        )?;
        // Receipt loss is ambiguous. The request can already have granted
        // access before the caller observes a timeout or a disconnect.
        self.published_network_kv |= exposes_kv;
        self.register_call = Some((call_id, shape));
        self.registration_error = None;
        Ok(call_id)
    }

    fn check_network_rebind(&mut self) -> Result<(), NodeError> {
        if self.published_network_kv {
            if self.needs_reregister {
                self.fence_kv_access();
            }
            return Err(NodeError::Registration(
                "cannot reuse published network KV without retiring the old workload".into(),
            ));
        }
        Ok(())
    }

    /// Initiates asynchronous `REGISTER_NODE` registration, deferring automatically via
    /// `needs_reregister` if the Router peer is not yet reachable so the event loop completes
    /// registration once the Router link comes up.
    pub fn start_register_or_defer(&mut self) -> Result<(), NodeError> {
        match self.start_register() {
            Ok(_) => {
                self.reregister_retry_after = None;
                Ok(())
            }
            Err(e @ NodeError::Link(keel_link::Error::NoRoute | keel_link::Error::PeerLost))
                if self.is_managed_mode() =>
            {
                Err(e)
            }
            Err(NodeError::Link(
                keel_link::Error::NoRoute | keel_link::Error::PeerLost | keel_link::Error::Full,
            )) => {
                self.needs_reregister = true;
                self.reregister_retry_after = Some(Instant::now() + REREGISTER_RETRY_BACKOFF);
                Ok(())
            }
            Err(e) => Err(e),
        }
    }

    /// Retire the old registration before advertising reusable workspace.
    /// Returns None while execution or transfer fences are outstanding. Keep
    /// polling the node to submit the registration once those fences clear.
    pub fn reregister(&mut self) -> Result<Option<CallId>, NodeError> {
        if self.kv_fence != KvFence::Open || self.mover.access_lost() {
            return Err(NodeError::Registration("KV backing is quarantined".into()));
        }
        if self.node_id.is_none() {
            return self.start_register().map(Some);
        }
        if let Some((call, _)) = self.register_call {
            return Ok(Some(call));
        }
        self.check_network_rebind()?;
        if !self.native.can_rebind() {
            // A lost router cannot retire an outstanding native connector
            // transaction. Its buffers must stay isolated from a new session.
            if self.needs_reregister {
                self.fence_kv_access();
            }
            return Err(NodeError::Registration(
                "native session cannot safely rebind".into(),
            ));
        }
        if !self.elastic.idle() {
            if self.needs_reregister && !self.elastic.needs_reader_fence() {
                self.reregister_retry_after = Some(Instant::now() + Duration::from_millis(2));
                return Ok(None);
            }
            if self.needs_reregister {
                self.fence_kv_access();
            }
            return Err(NodeError::Registration(
                "elastic ownership is still live".into(),
            ));
        }
        self.needs_reregister = true;
        self.elastic = Default::default();
        self.native.cancel_all();
        // The old session can no longer accept reports. Physical tickets
        // and the first cancellation timestamp stay owned by the mover.
        self.mover.cancel_all();
        self.clear_inflight_state();
        self.adopt_pending_reattachments();
        if !self.workspace_idle() {
            self.reregister_retry_after = Some(Instant::now() + Duration::from_millis(1));
            return Ok(None);
        }

        let mut host_regs = Vec::with_capacity(self.host_pools.len());
        for hp in &self.host_pools {
            let mut exports = Vec::new();
            for &(kind, global_rid) in &hp.global_regions {
                let slots = hp
                    .slots_per_kind
                    .iter()
                    .find(|(k, _)| *k == kind)
                    .map(|&(_, s)| s)
                    .unwrap_or(0);
                exports.extend(self.export_local_region(
                    kind,
                    EngineRegionId(global_rid.0),
                    slots,
                )?);
            }
            let mut staging_exports = Vec::new();
            if hp.handoff_staging_slots > 0 {
                for &(kind, global_rid) in &hp.global_staging_regions {
                    staging_exports.extend(self.export_local_region(
                        kind,
                        EngineRegionId(global_rid.0),
                        hp.handoff_staging_slots,
                    )?);
                }
            }
            host_regs.push(HostPoolRegistration {
                tier: hp.tier,
                domain: hp.domain.clone(),
                slots_per_kind: hp.slots_per_kind.clone(),
                exports,
                handoff_staging_slots: hp.handoff_staging_slots,
                staging_exports,
                scope: hp.scope,
            });
        }

        let mut frontier_regs = Vec::with_capacity(self.frontier_pools.len());
        for fp in &self.frontier_pools {
            let mut exports = Vec::new();
            let mut kinds = Vec::with_capacity(fp.global_regions.len());
            for &(kind, global_rid) in &fp.global_regions {
                kinds.push(kind);
                exports.extend(self.export_local_region(
                    kind,
                    EngineRegionId(global_rid.0),
                    fp.groups,
                )?);
            }
            frontier_regs.push(FrontierPoolRegistration {
                tier: fp.tier,
                domain: fp.domain.clone(),
                groups: fp.groups,
                group_bytes: fp.group_bytes,
                actual_bytes: fp.actual_bytes,
                requested_bytes: fp.requested_bytes,
                kinds,
                exports,
                scope: fp.scope,
            });
        }

        let mut old_replica_ids: Vec<ReplicaId> = self.replicas.keys().copied().collect();
        old_replica_ids.sort_by_key(|id| id.0);

        let mut replica_regs = Vec::with_capacity(old_replica_ids.len());
        for &old_rid in &old_replica_ids {
            let managed = &self.replicas[&old_rid];
            let mut exports = Vec::new();
            for (kind_idx, &global_rid) in managed.global_workspace_regions.iter().enumerate() {
                let kind = KindId(kind_idx as u16);
                let slots = managed.slots_per_kind.get(kind_idx).copied().unwrap_or(0);
                exports.extend(self.export_local_region(
                    kind,
                    EngineRegionId(global_rid.0),
                    slots,
                )?);
            }
            let pool = managed.replica.kv_pool();
            let bases = pool.extent_slots(true);
            for e in &mut exports {
                if bases
                    .get(e.kind.0 as usize)
                    .is_some_and(|&base| base < e.slots)
                {
                    e.mapping_generation = pool.extent_generation();
                }
            }
            let mut capabilities = node_capabilities(managed.replica.registration_capabilities());
            if self.config.node_id.is_none()
                && (managed.home.role != managed.role || managed.home.tier != managed.tier)
            {
                managed
                    .home
                    .attach(&mut capabilities)
                    .map_err(NodeError::Registration)?;
            }
            replica_regs.push(ReplicaRegistration::Managed(
                keel_router::wire::ManagedRegistration {
                    base_slots_per_kind: bases,
                    active_slots_per_kind: pool.extent_slots(false),
                    receipt: Some(managed.replica.runtime.registration().clone()),
                    role: managed.role,
                    tier: managed.tier.clone(),
                    ep_name: managed.ep_name.clone(),
                    capabilities,
                    slots_per_kind: managed.slots_per_kind.clone(),
                    exports,
                },
            ));
        }

        self.native.prepare_rebind();
        replica_regs.extend(self.native.registrations());
        let req = RegisterNodeReq {
            proc_name: self.link.name().to_string(),
            control_ep: self.config.control_ep.clone(),
            link_addr: self.config.link_addr.clone(),
            transport_peer_addr: self.config.transport_peer_addr.clone(),
            host_mem_bytes: self.config.host_mem_bytes,
            preprocess: self.config.preprocess_info.clone(),
            host_pools: host_regs,
            frontier_pools: frontier_regs,
            replicas: replica_regs,
            node_id: self.config.node_id,
            incarnation: self.config.incarnation,
            assignment_generation: self.config.assignment_generation,
        };

        let shape = registration::RegistrationShape::capture(&req);
        let call_id = self.endpoint.call(
            self.config.router_addr,
            &REGISTER_NODE,
            req,
            CallOpts {
                prio: Prio::Normal,
                flush: Flush::Now,
                deadline: Some(Instant::now() + self.config.rpc_timeout),
            },
        )?;
        self.register_call = Some((call_id, shape));
        self.reregister_replica_order = old_replica_ids;
        self.registration_error = None;
        Ok(Some(call_id))
    }

    /// Synchronously registers this node with `keel-router`, driving `link.poll()` and `poll()`
    /// until `RegisterNodeReply` is applied or `timeout` expires.
    pub fn register_blocking(&mut self, timeout: Duration) -> Result<NodeId, NodeError> {
        if let Some(id) = self.registered_id() {
            return Ok(id);
        }
        let deadline = Instant::now() + timeout;
        loop {
            self.link.poll();
            if self.node_id.is_none() && self.register_call.is_none() && !self.needs_reregister {
                match self.start_register() {
                    Ok(_) => {}
                    Err(NodeError::Link(
                        keel_link::Error::NoRoute
                        | keel_link::Error::PeerLost
                        | keel_link::Error::Full,
                    )) => {}
                    Err(e) => return Err(e),
                }
            }
            let _ = self.poll();
            if let Some(id) = self.registered_id() {
                return Ok(id);
            }
            if let Some(err) = self.registration_error.take() {
                return Err(NodeError::Registration(err));
            }
            if Instant::now() >= deadline {
                if let Some((call, _)) = self.register_call.take() {
                    self.endpoint.cancel(call);
                }
                return Err(NodeError::RegistrationTimeout);
            }
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    /// Drives one non-blocking progress pass:
    /// 1. Flush any backpressured outbound control messages to `keel-router`.
    /// 2. Drain `endpoint.poll()` incoming commands, peer events, and RPC replies.
    /// 3. Finalize asynchronously built decode streams from `keel-multithread`.
    /// 4. Poll `KvMover` completions and acknowledge `RECLAIM_DONE` / `HANDOFF_OFFLOADED`.
    /// 5. Schedule `StreamTable`, forward stream feedback to `Replica`s, and flush `EncodedChunk`s.
    /// 6. Poll every `Replica` and dispatch emitted `Notice`s to `keel-router`.
    /// 7. Re-schedule `StreamTable` and flush any newly produced chunks.
    /// 8. Emit periodic `NODE_HEARTBEAT` when `heartbeat_interval` elapses and flush control queue.
    pub fn poll(&mut self) -> usize {
        self.poll_until(usize::MAX, || false).0
    }

    /// Cut the input batch short without skipping completion processing,
    /// output delivery or control messages during sustained ingress.
    pub(crate) fn poll_until(
        &mut self,
        phase_limit: usize,
        mut exhausted: impl FnMut() -> bool,
    ) -> (usize, bool) {
        let mut work = 0usize;

        if self.kv_fence != KvFence::Open || self.mover.access_lost() {
            self.fence_kv_access();
            while let Some(ev) = self.endpoint.poll() {
                if matches!(&ev, Incoming::Message(env) if env.method() == SHUTDOWN_NODE.id()) {
                    self.handle_incoming(ev);
                }
                work += 1;
                if exhausted() {
                    return (work, true);
                }
            }
            return (work, false);
        }
        work += self.flush_outbound_ctrl(phase_limit).0;

        let mut yielded = false;
        while let Some(ev) = self.endpoint.poll() {
            self.handle_incoming(ev);
            work += 1;
            if self.mover.access_lost() {
                self.fence_kv_access();
                return (work, false);
            }
            if exhausted() {
                // One final empty poll re-arms the endpoint even if the last
                // message in this slice happened to empty the queue.
                yielded = true;
                break;
            }
        }

        if !self.needs_reregister && self.lifecycle_signal.is_none() {
            let (completed, more) = self.drive_imports(phase_limit.max(1));
            work += completed;
            yielded |= more;
        }
        if self.maybe_drive_reregister() {
            work += 1;
        }

        if !self.shared_deadlines.is_empty() {
            let now = Instant::now();
            while let Some(&(at, id)) = self.shared_deadlines.first() {
                if at > now {
                    break;
                }
                self.shared_deadlines.pop_first();
                if let Some(prep) = self.prepared_decodes.get_mut(&id)
                    && prep.shared_deadline == Some(at)
                {
                    prep.shared_deadline = None;
                    prep.load_failed = true;
                    keel_observability::Event::new("node", "node.shared_load_timeout")
                        .req(id.0)
                        .num("lease", prep.lease.0)
                        .num("pending", prep.pending_shared_tickets.len() as u64)
                        .label("error_stage", "kv_load")
                        .error()
                        .emit();
                    prep.fail_error
                        .get_or_insert_with(|| "shared prefix load timed out".into());
                    self.try_activate_prepared_decode(id);
                    work += 1;
                }
            }
        }
        work += self.retry_pending_media_decodes();
        work += self.sweep_pending_seal_finishes();

        for built in self.ready_decode_builds.drain() {
            if built.cancelled.load(Ordering::Acquire) {
                continue;
            }
            if let Some(pending) = self.pending_decode_builds.remove(&built.req_id) {
                if let Some(out) = self.outbound_streams.get_mut(&built.req_id) {
                    out.factory = built.factory;
                }
                self.finish_start_decode(built.req_id, pending, built.result);
                work += 1;
            }
        }

        let completed = self.mover.poll_status();
        if self.mover.access_lost() {
            self.fence_kv_access();
            return (work + 1, false);
        }
        for (local_tid, status) in completed {
            self.handle_move_done(local_tid, status);
            work += 1;
        }

        if self.mover.in_flight() != 0 {
            work += self.expire_moves(Instant::now());
            if self.kv_fence != KvFence::Open {
                return (work, false);
            }
        }
        work += self.drive_stream_feedback();

        yielded |= self.poll_native(phase_limit);
        let handoff_now = (!self.prepared_decodes.is_empty()
            || !self.pending_handoff_commits.is_empty())
        .then(Instant::now);
        let jobs: Vec<_> = self
            .replicas
            .iter_mut()
            .map(|(&rid, managed)| {
                let pending_handoffs = count_imminent_pending_handoffs(
                    &self.prepared_decodes,
                    &self.pending_handoff_commits,
                    rid,
                    handoff_now,
                );
                managed.replica.set_pending_handoffs(pending_handoffs);
                (rid, &mut managed.replica, managed.role.can_prefill())
            })
            .collect();
        let results = self.replica_polls.run(jobs, |(rid, driver, prefill)| {
            let online = matches!(
                driver.recovery_status(),
                keel_engine::RecoveryStatus::Online
            );
            let mut notices = Vec::new();
            let state = driver.runtime.poll(
                keel_engine::PollBudget {
                    records: phase_limit.min(64),
                    ..Default::default()
                },
                &mut notices,
            );
            let began_recovery = online
                && !matches!(
                    driver.recovery_status(),
                    keel_engine::RecoveryStatus::Online
                );
            let triggers = if prefill {
                driver.poll_prefill_lead_triggers()
            } else {
                Vec::new()
            };
            (rid, state, notices, triggers, began_recovery)
        });
        for (rid, state, notices, lead_triggers, began_recovery) in results {
            yielded |= state == keel_engine::PollState::ReadyAgain;
            if self.mover.access_lost() {
                self.fence_kv_access();
                return (work + 1, false);
            }
            // Engine-owned prefix copies use a separate ticket set. A replica
            // can stop producing engine events while its DMA remains pending.
            if self
                .replicas
                .get(&rid)
                .and_then(|r| r.transfer_fence_deadline(self.config.kv_cancel_fence_timeout()))
                .is_some_and(|deadline| deadline <= Instant::now())
            {
                self.event("node.replica_transfer_unconfirmed")
                    .num("replica", rid.0.into())
                    .error()
                    .emit();
                self.fence_kv_access();
                return (work + 1, false);
            }
            if began_recovery {
                self.on_replica_began_hot_recovery(rid);
            }
            for notice in notices {
                self.handle_replica_notice(rid, notice);
                work += 1;
            }
            work += self.poll_kv_expansion(rid);
            if let Some(managed) = self.replicas.get_mut(&rid)
                && managed.replica.profile_change_pending()
            {
                match managed.replica.poll_profile_change() {
                    Ok(false) => {}
                    Ok(true) => {
                        self.on_replica_hot_recovery_result(rid, Ok(()));
                        work += 1;
                    }
                    Err(keel_engine_protocol::OpenError::Remote(_))
                        if !managed.replica.needs_profile_restore()
                            && !managed.profile_retried
                            && managed.restart_target.is_some() =>
                    {
                        // A confirmed Unapplied mutation may retry on the same
                        // session. Keep admission closed across the retry.
                        let decode = managed.restart_target.as_ref().unwrap().role.can_decode();
                        managed.profile_retried = true;
                        match managed.replica.start_profile_change(decode) {
                            Ok(true) => {}
                            Ok(false) => self.transition_replica_quarantined(
                                rid,
                                "profile retry lost its component fence".into(),
                                false,
                            ),
                            Err(e) => {
                                self.transition_replica_quarantined(rid, e.to_string(), false)
                            }
                        }
                        work += 1;
                    }
                    Err(e) => self.transition_replica_quarantined(rid, e.to_string(), false),
                }
            }
            if let Some(result) = self
                .replicas
                .get_mut(&rid)
                .filter(|managed| !managed.replica.kv_pool().expansion_pending())
                .and_then(|managed| managed.replica.take_recovery_result())
            {
                if result.is_ok()
                    && let Some(managed) = self.replicas.get_mut(&rid)
                    && managed.replica.needs_profile_restore()
                {
                    // A replacement starts a new session, possibly in its base role.
                    // Keep it fenced until the assigned role has its own receipt.
                    let role = managed
                        .restart_target
                        .as_ref()
                        .map_or(managed.role, |c| c.role);
                    match managed.replica.start_profile_change(role.can_decode()) {
                        Ok(true) => {}
                        Ok(false) => self.transition_replica_quarantined(
                            rid,
                            "replacement has outstanding component state".into(),
                            false,
                        ),
                        Err(e) => self.transition_replica_quarantined(rid, e.to_string(), false),
                    }
                } else {
                    self.on_replica_hot_recovery_result(rid, result);
                }
                work += 1;
            }
            for progress in lead_triggers {
                work += usize::from(self.report_prefill_progress(rid, progress));
            }
        }

        work += self.poll_replica_recovery();

        work += self.complete_hybrid_prefills();
        work += self.poll_vision();

        // Immediately schedule any tokens/finishes appended during Replica::poll().
        work += self.drive_stream_feedback();
        work += self.drive_elastic();
        work += self.flush_outbound_streams();
        yielded |= self.dirty_outbound_streams.more() || !self.chunk_queue.is_empty();

        if self.maybe_send_heartbeat() {
            work += 1;
        }

        self.sweep_stale_handoff_state();

        let (sent, more) = self.flush_outbound_ctrl(phase_limit);
        work += usize::from(self.drive_barrier());
        (work + sent, more || yielded)
    }

    /// Local continuation keeps one lease but the P budget ends after the last prompt row.
    fn complete_hybrid_prefills(&mut self) -> usize {
        let mut ready = Vec::new();
        self.hybrid_prefills
            .retain(|&req_id, &mut (replica_id, lease)| {
                if self
                    .active_decodes
                    .get(&req_id)
                    .is_none_or(|d| d.lease != lease)
                {
                    return false;
                }
                if self
                    .replicas
                    .get(&replica_id)
                    .and_then(|managed| managed.replica.prefill_seq_progress(req_id.0))
                    .is_some_and(|p| p.remaining_tokens == 0)
                {
                    ready.push(keel_router::wire::HybridPrefillDone {
                        req_id,
                        replica_id,
                        lease,
                    });
                    return false;
                }
                true
            });
        let count = ready.len();
        for done in ready {
            self.enqueue_ctrl(OutboundCtrl::HybridPrefillDone(done));
        }
        count
    }

    fn sweep_stale_handoff_state(&mut self) {
        if self.cancelled_prepared.is_empty() && self.pending_handoff_commits.is_empty() {
            return;
        }
        let now = Instant::now();
        if now.duration_since(self.last_handoff_sweep) < Duration::from_secs(1) {
            return;
        }
        self.last_handoff_sweep = now;
        self.cancelled_prepared
            .retain(|_, (_, ts)| now.saturating_duration_since(*ts) < STALE_HANDOFF_TTL);
        self.pending_handoff_commits
            .retain(|_, (_, ts)| now.saturating_duration_since(*ts) < STALE_HANDOFF_TTL);
    }

    // -----------------------------------------------------------------------
    // Registration & Local-to-Global Region Re-binding
    // -----------------------------------------------------------------------

    fn export_local_region(
        &self,
        kind: KindId,
        local_rid: EngineRegionId,
        slots: u32,
    ) -> Result<Vec<RegionExport>, NodeError> {
        let specs = self.catalog.export_versioned(
            0,
            local_rid,
            self.config.incarnation.0.max(1),
            u32::try_from(self.config.assignment_generation.max(1))
                .map_err(|_| CatalogError::InvalidRegion(local_rid))?,
        )?;
        Ok(specs
            .into_iter()
            .map(|spec| RegionExport {
                mapping_generation: spec.mapping_generation,
                incarnation: spec.incarnation,
                generation: spec.generation,
                region: RouterRegionId(local_rid.0),
                node: NodeId(spec.node_id),
                kind,
                rank: spec.rank,
                slots,
                parts: spec
                    .parts
                    .into_iter()
                    .map(|p| PartWire {
                        base: p.base,
                        stride: p.stride,
                        len: p.len,
                    })
                    .collect(),
                sharding: spec.sharding,
                transport_desc: spec.transport_desc,
            })
            .collect())
    }

    fn apply_registration(&mut self, reply: RegisterNodeReply) {
        // Snapshot every local region's RankPlaces before modifying Layouts so overlapping
        // local and Router-assigned global RegionIds never clobber one another or collide
        // with lazily imported remote peer regions.
        let mut saved: HashMap<EngineRegionId, Vec<RankPlace>> = HashMap::new();
        for hp in &self.pending_host_pools {
            for &(_, local_rid) in hp
                .backing
                .regions()
                .iter()
                .chain(hp.backing.staging_regions())
            {
                if let Some(ranks) = self.layouts.ranks(local_rid) {
                    saved.insert(local_rid, ranks);
                }
            }
        }
        for fp in &self.pending_frontier_pools {
            for &(_, local_rid) in &fp.regions {
                if let Some(ranks) = self.layouts.ranks(local_rid) {
                    saved.insert(local_rid, ranks);
                }
            }
        }
        for spec in &self.pending_replicas {
            for &local_rid in spec.replica.kv_pool().layout_regions() {
                if let Some(ranks) = self.layouts.ranks(local_rid) {
                    saved.insert(local_rid, ranks);
                }
            }
        }
        for &old_rid in saved.keys() {
            self.layouts.remove(old_rid);
        }

        let pending_hps = std::mem::take(&mut self.pending_host_pools);
        let mut staging_iter = reply.staging_regions.into_iter();
        for (hp, (_pool_id, global_regions)) in pending_hps.into_iter().zip(reply.host_pools) {
            for &(kind, global_rid) in &global_regions {
                if let Some(&(_, local_rid)) = hp.backing.regions().iter().find(|(k, _)| *k == kind)
                {
                    if let Some(ranks) = saved.get(&local_rid) {
                        self.layouts
                            .insert(EngineRegionId(global_rid.0), ranks.clone());
                    }
                    self.local_to_global_region.insert(local_rid, global_rid);
                }
            }

            let mut global_staging_regions = Vec::new();
            if hp.handoff_staging_slots > 0 {
                for cov in [Coverage::EveryPage, Coverage::Handoff] {
                    for kind in hp.domain.kinds_with(cov) {
                        if let Some((reply_kind, global_rid)) = staging_iter.next() {
                            debug_assert_eq!(reply_kind, kind);
                            if let Some(&(_, local_rid)) = hp
                                .backing
                                .staging_regions()
                                .iter()
                                .find(|(k, _)| *k == kind)
                            {
                                if let Some(ranks) = saved.get(&local_rid) {
                                    self.layouts
                                        .insert(EngineRegionId(global_rid.0), ranks.clone());
                                }
                                self.local_to_global_region.insert(local_rid, global_rid);
                            }
                            global_staging_regions.push((kind, global_rid));
                        }
                    }
                }
            }

            self.host_pools.push(RegisteredHostPool {
                backing: hp.backing,
                tier: hp.tier,
                domain: hp.domain,
                slots_per_kind: hp.slots_per_kind,
                handoff_staging_slots: hp.handoff_staging_slots,
                scope: hp.scope,
                global_regions,
                global_staging_regions,
            });
        }

        let pending_fps = std::mem::take(&mut self.pending_frontier_pools);
        for (fp, (_fpool_id, global_regions)) in pending_fps.into_iter().zip(reply.frontier_pools) {
            for &(kind, global_rid) in &global_regions {
                if let Some(&(_, local_rid)) = fp.regions.iter().find(|(k, _)| *k == kind) {
                    if let Some(ranks) = saved.get(&local_rid) {
                        self.layouts
                            .insert(EngineRegionId(global_rid.0), ranks.clone());
                    }
                    self.local_to_global_region.insert(local_rid, global_rid);
                }
            }
            self.frontier_pools.push(RegisteredFrontierPool {
                _arena: fp._arena,
                tier: fp.tier,
                domain: fp.domain,
                groups: fp.groups,
                group_bytes: fp.group_bytes,
                actual_bytes: fp.actual_bytes,
                requested_bytes: fp.requested_bytes,
                local_regions: fp.regions,
                global_regions,
                scope: fp.scope,
            });
        }

        self.native
            .register(&reply.replicas[self.pending_replicas.len()..]);
        let pending_reps = std::mem::take(&mut self.pending_replicas);
        for (mut spec, reg) in pending_reps.into_iter().zip(reply.replicas) {
            let keel_router::wire::RegisteredResources::Managed(workspace) = reg.resources else {
                continue;
            };
            let mut local_region_map = HashMap::new();
            let registration_regions = spec.replica.kv_pool().layout_regions().to_vec();
            for (kind_idx, (&local_rid, &global_rid)) in spec
                .replica
                .kv_pool()
                .workspace()
                .regions
                .iter()
                .zip(workspace.workspace_regions.iter())
                .enumerate()
            {
                let kind = KindId(kind_idx as u16);
                let registry_id = registration_regions[kind_idx];
                if let Some(ranks) = saved.get(&registry_id) {
                    self.layouts
                        .insert(EngineRegionId(global_rid.0), ranks.clone());
                }
                local_region_map.insert(local_rid, (kind, global_rid));
                self.local_to_global_region.insert(registry_id, global_rid);
            }

            if let Some(cfg) = reply.prefill_assembly {
                spec.replica.set_prefill_assembly_config(cfg);
            }
            spec.replica
                .set_prefill_share_barrier(reply.prefill_share_barrier);
            spec.replica.rebind_global_regions(
                workspace
                    .workspace_regions
                    .iter()
                    .map(|r| EngineRegionId(r.0))
                    .collect(),
            );

            let boundary_kinds = spec
                .replica
                .capabilities()
                .kv_kinds
                .iter()
                .filter(|k| k.coverage == Coverage::Boundary)
                .map(|k| k.id)
                .collect();

            let defaults = spec.replica.runtime_defaults();
            let media_defaults = spec
                .replica
                .port_mut::<dyn keel_engine::MediaPort>()
                .map(|port| port.batch_policy());
            let circuit_breaker = recovery::ReplicaCircuitBreaker::from_policy(defaults.recovery);
            self.replicas.insert(
                reg.replica_id,
                ManagedReplica {
                    tuning: Default::default(),
                    assembly: reply.prefill_assembly,
                    prefill_share_barrier: reply.prefill_share_barrier,
                    defaults,
                    media_defaults,
                    role_generation: 0,
                    restart_target: None,
                    home: keel_router::wire::RegistrationHome {
                        role: spec.role,
                        tier: spec.tier.clone(),
                    },
                    profile_retried: false,
                    after_expansion: None,
                    last_role_ack: None,
                    role_rebuilder: spec.role_rebuilder,
                    cold_rebuilder: spec.cold_rebuilder,
                    global_workspace_regions: workspace.workspace_regions,
                    local_region_map,
                    registration_regions,
                    boundary_kinds,
                    replica: spec.replica,
                    role: spec.role,
                    tier: spec.tier,
                    ep_name: spec.ep_name,
                    slots_per_kind: spec.slots_per_kind,
                    healthy: true,
                    stalled_moves: 0,
                    draining: self.node_draining,
                    replica_epoch: 0,
                    health_state: keel_router::wire::ReplicaHealthState::Online { epoch: 0 },
                    circuit_breaker,
                    cold_rebuild: None,
                    pending_reattach: None,
                    fence_worker: None,
                },
            );
        }

        self.node_id = Some(reply.node_id);
        self.event("node.registered")
            .num("replicas", self.replicas.len() as u64)
            .num("native_replicas", self.native.ids().count() as u64)
            .emit();
        self.needs_reregister = false;
        self.reregister_retry_after = None;
        self.registration_error = None;
        self.last_heartbeat = Instant::now();
        if let Some(observer) = &self.observer {
            observer.event(crate::AgentEvent::Ready);
        }
    }

    fn clear_inflight_state(&mut self) {
        self.imports.clear();
        for (req_id, prefill) in std::mem::take(&mut self.active_prefills) {
            if let Some(managed) = self.replicas.get_mut(&prefill.replica_id) {
                managed.replica.cancel(req_id.0);
            }
        }
        self.pending_bind_targets.clear();
        self.hybrid_prefills.clear();
        self.streams.clear();
        for (req_id, dec) in std::mem::take(&mut self.active_decodes) {
            if let Some(managed) = self.replicas.get_mut(&dec.replica_id) {
                managed.replica.cancel(req_id.0);
            }
        }
        for (req_id, prep) in std::mem::take(&mut self.prepared_decodes) {
            if let Some(managed) = self.replicas.get_mut(&prep.replica_id) {
                managed.replica.cancel_precompile_constraint(req_id.0);
            }
            prep.deferred.abort();
        }
        self.shared_deadlines.clear();
        self.lease_seals.clear();
        self.seal_deadlines.clear();
        self.cancelled_prepared.clear();
        self.pending_handoff_commits.clear();
        for (_, pending) in std::mem::take(&mut self.pending_decode_builds) {
            pending.cancelled.store(true, Ordering::Release);
            pending.deferred.abort();
        }
        let _ = self.ready_decode_builds.drain();

        self.outbound_streams.clear();
        self.dirty_outbound_streams = DirtyStreams::default();
        let _ = self.chunk_queue.drain();

        for (_, pending) in std::mem::take(&mut self.pending_media_decodes) {
            for call_id in pending.remaining_calls {
                self.endpoint.cancel(call_id);
            }
        }
        self.pending_decode_calls.clear();
        self.decode_waiters.clear();
        self.decode_window_blocked = false;
        self.reservation_wakes.clear();
        self.pending_media_retries.clear();
        for (req, v) in std::mem::take(&mut self.vision) {
            if let Some(media) = self
                .replicas
                .get_mut(&v.replica)
                .and_then(|r| r.replica.port_mut::<dyn keel_engine::MediaPort>())
            {
                media.release(req.0);
            }
        }

        self.deferred_grows.clear();
        for (call_id, _) in std::mem::take(&mut self.pending_grow_calls) {
            self.endpoint.cancel(call_id);
        }
        for (call_id, _) in std::mem::take(&mut self.pending_frontier_reserves) {
            self.endpoint.cancel(call_id);
        }
        for (call_id, rid) in std::mem::take(&mut self.pending_reattach_calls) {
            self.endpoint.cancel(call_id);
            if let Some(pending) = self
                .replicas
                .get_mut(&rid)
                .and_then(|m| m.pending_reattach.as_mut())
            {
                pending.in_flight_call = None;
            }
        }
        self.prereserved_output_frontiers.clear();
        self.lease_frontier_refs.clear();
        self.deferred_retirements.clear();
        self.frontier_queues = keel_pages::FrontierTransferQueues::new(64, 64, 16, 4);
        self.pending_moves.clear();
        self.move_deadlines.clear();
        for managed in self.replicas.values_mut() {
            managed.stalled_moves = 0;
        }
        self.outbound_ctrl = ControlQueue::default();
    }

    fn apply_reregistration(&mut self, reply: RegisterNodeReply) {
        self.drain = lifecycle::Drain::default();
        self.node_draining = false;
        if self.runtime_ack.take().is_some() {
            let _ = self.apply_tuning(Default::default(), &[]);
        }
        // Drop remote regions imported under the previous Router epoch so fresh global RegionIds
        // assigned by the restarted Router cannot collide with stale catalog entries.
        for peer_node in std::mem::take(&mut self.imported_peers) {
            self.catalog.remove_peer(peer_node);
        }
        self.catalog = Arc::new(RegionCatalog::new(
            self.fabric.clone(),
            self.layouts.clone(),
        ));

        let mut saved: HashMap<EngineRegionId, Vec<RankPlace>> = HashMap::new();
        for hp in &self.host_pools {
            for &(_, global_rid) in hp
                .global_regions
                .iter()
                .chain(hp.global_staging_regions.iter())
            {
                let erid = EngineRegionId(global_rid.0);
                if let Some(ranks) = self.layouts.ranks(erid) {
                    saved.insert(erid, ranks);
                }
            }
        }
        for fp in &self.frontier_pools {
            for &(_, global_rid) in &fp.global_regions {
                let erid = EngineRegionId(global_rid.0);
                if let Some(ranks) = self.layouts.ranks(erid) {
                    saved.insert(erid, ranks);
                }
            }
        }
        for managed in self.replicas.values() {
            for &global_rid in &managed.global_workspace_regions {
                let erid = EngineRegionId(global_rid.0);
                if let Some(ranks) = self.layouts.ranks(erid) {
                    saved.insert(erid, ranks);
                }
            }
        }
        for &old_rid in saved.keys() {
            self.layouts.remove(old_rid);
        }
        self.local_to_global_region.clear();

        let mut staging_iter = reply.staging_regions.into_iter();
        for (hp, (_pool_id, new_global_regions)) in self.host_pools.iter_mut().zip(reply.host_pools)
        {
            for &(kind, new_global_rid) in &new_global_regions {
                if let Some(&(_, old_global_rid)) =
                    hp.global_regions.iter().find(|(k, _)| *k == kind)
                    && let Some(ranks) = saved.get(&EngineRegionId(old_global_rid.0))
                {
                    self.layouts
                        .insert(EngineRegionId(new_global_rid.0), ranks.clone());
                }
                if let Some(&(_, local_rid)) = hp.backing.regions().iter().find(|(k, _)| *k == kind)
                {
                    self.local_to_global_region
                        .insert(local_rid, new_global_rid);
                }
            }
            hp.global_regions = new_global_regions;

            let mut new_staging_regions = Vec::new();
            if hp.handoff_staging_slots > 0 {
                for cov in [Coverage::EveryPage, Coverage::Handoff] {
                    for kind in hp.domain.kinds_with(cov) {
                        if let Some((reply_kind, new_global_rid)) = staging_iter.next() {
                            debug_assert_eq!(reply_kind, kind);
                            if let Some(&(_, old_global_rid)) =
                                hp.global_staging_regions.iter().find(|(k, _)| *k == kind)
                                && let Some(ranks) = saved.get(&EngineRegionId(old_global_rid.0))
                            {
                                self.layouts
                                    .insert(EngineRegionId(new_global_rid.0), ranks.clone());
                            }
                            if let Some(&(_, local_rid)) = hp
                                .backing
                                .staging_regions()
                                .iter()
                                .find(|(k, _)| *k == kind)
                            {
                                self.local_to_global_region
                                    .insert(local_rid, new_global_rid);
                            }
                            new_staging_regions.push((kind, new_global_rid));
                        }
                    }
                }
            }
            hp.global_staging_regions = new_staging_regions;
        }

        for (fp, (_fpool_id, new_global_regions)) in
            self.frontier_pools.iter_mut().zip(reply.frontier_pools)
        {
            for &(kind, new_global_rid) in &new_global_regions {
                if let Some(&(_, old_global_rid)) =
                    fp.global_regions.iter().find(|(k, _)| *k == kind)
                    && let Some(ranks) = saved.get(&EngineRegionId(old_global_rid.0))
                {
                    self.layouts
                        .insert(EngineRegionId(new_global_rid.0), ranks.clone());
                }
                if let Some(&(_, local_rid)) = fp.local_regions.iter().find(|(k, _)| *k == kind) {
                    self.local_to_global_region
                        .insert(local_rid, new_global_rid);
                }
            }
            fp.global_regions = new_global_regions;
        }

        let old_order = std::mem::take(&mut self.reregister_replica_order);
        self.native.register(&reply.replicas[old_order.len()..]);
        let mut old_replicas = std::mem::take(&mut self.replicas);
        for (old_rid, reg) in old_order.into_iter().zip(reply.replicas) {
            let Some(mut managed) = old_replicas.remove(&old_rid) else {
                continue;
            };
            managed.draining = false;
            managed.role_generation = 0;
            managed.replica.cancel_kv_expansion();
            managed.last_role_ack = None;
            managed.profile_retried = false;
            managed.after_expansion = None;
            managed.restart_target = None;
            managed.replica_epoch = 0;
            managed.pending_reattach = None;
            if managed.healthy {
                managed.health_state = keel_router::wire::ReplicaHealthState::Online { epoch: 0 };
            }
            let keel_router::wire::RegisteredResources::Managed(workspace) = reg.resources else {
                continue;
            };
            let mut local_region_map = HashMap::new();
            for (kind_idx, (&local_rid, &new_global_rid)) in managed
                .replica
                .kv_pool()
                .workspace()
                .regions
                .iter()
                .zip(workspace.workspace_regions.iter())
                .enumerate()
            {
                let kind = KindId(kind_idx as u16);
                if let Some(&old_global_rid) = managed.global_workspace_regions.get(kind_idx)
                    && let Some(ranks) = saved.get(&EngineRegionId(old_global_rid.0))
                {
                    self.layouts
                        .insert(EngineRegionId(new_global_rid.0), ranks.clone());
                }
                local_region_map.insert(local_rid, (kind, new_global_rid));
                self.local_to_global_region
                    .insert(managed.registration_regions[kind_idx], new_global_rid);
            }

            if let Some(cfg) = reply.prefill_assembly {
                managed.assembly = Some(cfg);
                managed.replica.set_prefill_assembly_config(cfg);
            }
            managed.prefill_share_barrier = reply.prefill_share_barrier;
            managed
                .replica
                .set_prefill_share_barrier(reply.prefill_share_barrier);
            managed.replica.rebind_global_regions(
                workspace
                    .workspace_regions
                    .iter()
                    .map(|r| EngineRegionId(r.0))
                    .collect(),
            );
            managed.global_workspace_regions = workspace.workspace_regions;
            managed.local_region_map = local_region_map;
            self.replicas.insert(reg.replica_id, managed);
        }

        self.node_id = Some(reply.node_id);
        self.event("node.registered")
            .num("replicas", self.replicas.len() as u64)
            .num("native_replicas", self.native.ids().count() as u64)
            .emit();
        self.needs_reregister = false;
        self.reregister_retry_after = None;
        self.registration_error = None;
        self.last_heartbeat = Instant::now();
        if let Some(observer) = &self.observer {
            observer.event(crate::AgentEvent::Ready);
        }
    }

    fn maybe_drive_reregister(&mut self) -> bool {
        if !self.needs_reregister || self.register_call.is_some() {
            return false;
        }
        let now = Instant::now();
        if let Some(after) = self.reregister_retry_after
            && now < after
        {
            return false;
        }
        match self.reregister() {
            Ok(None) => false,
            Ok(Some(_)) => {
                self.reregister_retry_after = None;
                true
            }
            Err(NodeError::Link(keel_link::Error::NoRoute | keel_link::Error::PeerLost))
                if self.is_managed_mode() =>
            {
                self.mark_router_peer_lost();
                true
            }
            Err(NodeError::Link(
                keel_link::Error::NoRoute | keel_link::Error::Full | keel_link::Error::PeerLost,
            )) => {
                self.reregister_retry_after = Some(now + REREGISTER_RETRY_BACKOFF);
                false
            }
            Err(e) => {
                self.registration_error = Some(e.to_string());
                self.reregister_retry_after = Some(now + REREGISTER_RETRY_BACKOFF);
                false
            }
        }
    }

    fn ensure_peer_dialed(&mut self, proc_name: &ProcName, link_addr: Option<&str>) {
        if proc_name == self.link.name() {
            return;
        }
        let Some(addr_str) = link_addr.filter(|s| !s.is_empty()) else {
            return;
        };
        let peer = self.link.peer(proc_name);
        if self.link.session(peer).is_some() {
            return;
        }
        if self
            .dialed_peers
            .get(proc_name)
            .is_some_and(|existing| existing == addr_str)
        {
            return;
        }
        let Ok(addr) = LinkAddr::from_str(addr_str) else {
            return;
        };
        if self
            .link
            .dial(DialSpec {
                name: proc_name.as_str().to_string(),
                addr,
                retry: Retry::Backoff {
                    initial: Duration::from_millis(50),
                    max: Duration::from_secs(2),
                    attempts: None,
                },
            })
            .is_ok()
        {
            self.dialed_peers
                .insert(proc_name.clone(), addr_str.to_string());
        }
    }

    // -----------------------------------------------------------------------
    // Inbound keel-link Dispatch
    // -----------------------------------------------------------------------

    fn handle_incoming(&mut self, ev: Incoming) {
        match ev {
            Incoming::Message(env) => {
                let method = env.method();
                if self.needs_reregister && self.node_id.is_some() {
                    return;
                }
                if method == crate::stream_bridge::WRITER_ATTACHED.id() {
                    let from = env.from();
                    if (from.peer == Peer::LOCAL
                        || (env.source_session().is_some()
                            && env.source_session() == self.link.session(from.peer)))
                        && let Ok(ack) = env.take(&crate::stream_bridge::WRITER_ATTACHED)
                    {
                        self.writer_attached(from, ack);
                    }
                    return;
                }
                if crate::handoff::Handoff::handles(&env) {
                    if let Some(id) = self.registered_id()
                        && self.is_managed_mode()
                    {
                        let settled = self.register_call.is_none()
                            && self.pending_frontier_reserves.is_empty()
                            && self.pending_grow_calls.is_empty()
                            && self.pending_reattach_calls.is_empty()
                            && self.outbound_ctrl.is_empty();
                        let ready = self
                            .replicas
                            .values()
                            .all(|m| m.accepting() && m.after_expansion.is_none())
                            && !self.drain.has_barrier()
                            && self.native.idle()
                            && self.elastic.idle();
                        let held = self.handoff.sealing();
                        self.handoff.handle(
                            env,
                            crate::handoff::Lane {
                                link: &self.link,
                                endpoint: &self.endpoint,
                                router: &mut self.config.router_addr,
                                session: &mut self.router_session,
                                workload: (
                                    id,
                                    self.config.incarnation,
                                    self.config.assignment_generation,
                                ),
                                chunk_migration: self.chunk_migration.as_deref(),
                                ready,
                                settled,
                            },
                        );
                        if let Some(marker) = self.handoff.marker.take() {
                            self.enqueue_ctrl(OutboundCtrl::HandoffMarker(marker));
                        }
                        if held && !self.handoff.sealing() {
                            self.drive_optional_frontier_captures();
                        }
                    }
                    return;
                }
                if self.handoff.fenced(env.from())
                    || (env.from() == self.config.router_addr && self.handoff.sealed())
                {
                    return;
                }
                // A handoff or striped wave notification can arrive directly from the producer or via the router.
                if method != HANDOFF_COMMIT.id()
                    && method != PRE_TRANSFER_WAVE_DONE.id()
                    && (env.from() != self.config.router_addr
                        || (self.is_managed_mode() && env.source_session() != self.router_session))
                {
                    return;
                }
                if method == keel_router::wire::MOVE_COMMAND.id() {
                    if let Ok(cmd) = env.take(&keel_router::wire::MOVE_COMMAND) {
                        self.handle_move(cmd);
                    }
                } else if method == keel_router::wire::PRECONNECT_FABRIC.id() {
                    if let Ok((node, incarnation, generation, addr)) =
                        env.take(&keel_router::wire::PRECONNECT_FABRIC)
                        && self.matches_workload(node, incarnation, generation)
                        && !self.node_draining
                    {
                        self.preconnect.enqueue(&self.fabric, addr);
                    }
                } else if method == keel_router::wire::TUNE_NODE.id() {
                    if let Ok(cmd) = env.take(&keel_router::wire::TUNE_NODE) {
                        self.on_tune_node(cmd);
                    }
                } else if method == PREPARE_VISION.id() {
                    if let Ok(cmd) = env.take(&PREPARE_VISION) {
                        keel_observability::bind(cmd.req_id.0, cmd.trace_id);
                        self.event("node.vision_started")
                            .req(cmd.req_id.0)
                            .trace(cmd.trace_id)
                            .num("replica", cmd.replica_id.0.into())
                            .label("stage", "vision")
                            .emit();
                        self.dispatch_media_decodes(cmd, None);
                    }
                } else if method == keel_router::wire::KV_EXTENT_QUERY.id() {
                    if let Ok(query) = env.take(&keel_router::wire::KV_EXTENT_QUERY) {
                        self.on_kv_extent_query(query);
                    }
                } else if method == SET_REPLICA_ROLE.id() {
                    if let Ok(cmd) = env.take(&SET_REPLICA_ROLE) {
                        self.on_set_replica_role(cmd);
                    }
                } else if method == keel_router::wire::RECOVER_REPLICA.id() {
                    if let Ok(cmd) = env.take(&keel_router::wire::RECOVER_REPLICA) {
                        self.on_recover_replica(cmd);
                    }
                } else if method == keel_router::wire::TRANSFER.id() {
                    if let Ok(cmd) = env.take(&keel_router::wire::TRANSFER) {
                        self.transfer(cmd)
                    }
                } else if method == keel_router::wire::START_REQUEST.id() {
                    if let Ok(cmd) = env.take(&keel_router::wire::START_REQUEST) {
                        self.start_request(cmd)
                    }
                } else if method == RUN_PREFILL.id() {
                    if let Ok(cmd) = env.take(&RUN_PREFILL) {
                        if keel_observability::progress(cmd.job.req_id.0) {
                            self.received(&cmd.job, cmd.replica_id, "prefill")
                                .num("lease", cmd.lease.0)
                                .num("role_generation", cmd.role_generation)
                                .num("loads", cmd.loads.len() as u64)
                                .num("shared_loads", cmd.shared_tickets.len() as u64)
                                .flag("hybrid", cmd.local.is_some())
                                .emit();
                        }
                        self.submit_import(Command::Prefill(Box::new(cmd)));
                    }
                } else if method == UPDATE_REPLICA_SCHED_PARAMS.id() {
                    if let Ok(cmd) = env.take(&UPDATE_REPLICA_SCHED_PARAMS) {
                        self.on_update_replica_sched_params(cmd);
                    }
                } else if method == START_DECODE.id() {
                    if let Ok(cmd) = env.take(&START_DECODE) {
                        if keel_observability::progress(cmd.job.req_id.0) {
                            self.received(&cmd.job, cmd.replica_id, "decode")
                                .num("lease", cmd.lease.0)
                                .num("role_generation", cmd.role_generation)
                                .num("loads", cmd.loads.len() as u64)
                                .num("shared_loads", cmd.shared_tickets.len() as u64)
                                .num("handoff_loads", cmd.handoff_loads.len() as u64)
                                .emit();
                        }
                        self.submit_import(Command::Decode(Box::new(cmd)));
                    }
                } else if method == PREPARE_DECODE.id() {
                    if let Ok(cmd) = env.take(&PREPARE_DECODE) {
                        if keel_observability::progress(cmd.job.req_id.0) {
                            self.received(&cmd.job, cmd.replica_id, "handoff")
                                .num("lease", cmd.lease.0)
                                .num("role_generation", cmd.role_generation)
                                .num("loads", cmd.loads.len() as u64)
                                .num("shared_loads", cmd.shared_tickets.len() as u64)
                                .num("prefill_lease", cmd.prefill_lease.0)
                                .emit();
                        }
                        self.submit_import(Command::Prepare(Box::new(cmd), Instant::now()));
                    }
                } else if method == keel_router::wire::RELEASE_DECODE_TARGET.id() {
                    if let Ok(cmd) = env.take(&keel_router::wire::RELEASE_DECODE_TARGET) {
                        self.on_release_decode_target(cmd);
                    }
                } else if method == BIND_DECODE_TARGET.id() {
                    if let Ok(cmd) = env.take(&BIND_DECODE_TARGET) {
                        self.submit_import(Command::Bind(Box::new(cmd)));
                    }
                } else if method == HANDOFF_COMMIT.id() {
                    if let Ok(msg) = env.take(&HANDOFF_COMMIT) {
                        self.on_handoff_commit(msg);
                    }
                } else if method == PRE_TRANSFER_WAVE_DONE.id() {
                    if let Ok(msg) = env.take(&PRE_TRANSFER_WAVE_DONE) {
                        self.on_pre_transfer_wave_done(msg);
                    }
                } else if method == RECLAIM_MOVE.id() {
                    if let Ok(cmd) = env.take(&RECLAIM_MOVE) {
                        self.submit_import(Command::Reclaim(Box::new(cmd)));
                    }
                } else if method == OFFLOAD_HANDOFF.id() {
                    if let Ok(cmd) = env.take(&OFFLOAD_HANDOFF) {
                        self.submit_import(Command::Offload(Box::new(cmd)));
                    }
                } else if method == SHARED_LOAD_DONE.id() {
                    if let Ok(msg) = env.take(&SHARED_LOAD_DONE) {
                        self.on_shared_load_done(msg);
                    }
                } else if method == SEAL_PROGRESS.id() {
                    if let Ok(msg) = env.take(&SEAL_PROGRESS) {
                        self.on_seal_progress(msg);
                    }
                } else if method == REGION_FAILED.id() {
                    if let Ok(msg) = env.take(&REGION_FAILED) {
                        self.on_region_failed(msg);
                    }
                } else if method == CANCEL_ON_NODE.id() {
                    if let Ok(msg) = env.take(&CANCEL_ON_NODE) {
                        self.on_cancel(msg);
                    }
                } else if method == SET_NODE_DRAIN.id() {
                    if let Ok(msg) = env.take(&SET_NODE_DRAIN) {
                        self.on_set_node_drain(msg);
                    }
                } else if method == keel_router::wire::PREPARE_STOP.id() {
                    if let Ok(barrier) = env.take(&keel_router::wire::PREPARE_STOP) {
                        self.on_prepare_stop(barrier);
                    }
                } else if method == STOP_WORKLOAD.id() {
                    if let Ok(msg) = env.take(&STOP_WORKLOAD)
                        && self.matches_workload(msg.node_id, msg.incarnation, msg.generation)
                    {
                        self.record_lifecycle_signal(NodeLifecycleSignal::StopWorkload {
                            generation: msg.generation,
                            reason: msg.reason,
                        });
                    }
                } else if method == SHUTDOWN_NODE.id() {
                    if let Ok(msg) = env.take(&SHUTDOWN_NODE)
                        && self.matches_workload(msg.node_id, msg.incarnation, msg.generation)
                    {
                        self.record_lifecycle_signal(NodeLifecycleSignal::Shutdown {
                            reason: msg.reason,
                        });
                    }
                } else if method == FENCE_NODE.id() {
                    if let Ok(msg) = env.take(&FENCE_NODE)
                        && self.matches_instance(msg.node_id, msg.incarnation)
                    {
                        self.record_lifecycle_signal(NodeLifecycleSignal::Fenced {
                            reason: msg.reason,
                        });
                    }
                } else if method == ASSIGN_NODE_SPEC.id()
                    && let Ok(cmd) = env.take(&ASSIGN_NODE_SPEC)
                    && self.matches_instance(cmd.node_id, cmd.incarnation)
                    && cmd.assignment.generation > self.config.assignment_generation
                    && !matches!(&self.lifecycle_signal, Some(NodeLifecycleSignal::Reassign(pending))
                        if pending.generation >= cmd.assignment.generation)
                {
                    self.record_lifecycle_signal(NodeLifecycleSignal::Reassign(cmd.assignment));
                }
            }
            Incoming::Reply { call, result } => {
                if let Some(key) = self.elastic.seals.remove(&call) {
                    let receipt = result
                        .ok()
                        .and_then(|body| {
                            if body.method() == crate::stream_bridge::SEAL_PENDING_WRITER.id() {
                                body.take(&crate::stream_bridge::SEAL_PENDING_WRITER).ok()
                            } else {
                                body.take(&crate::stream_bridge::SEAL_WRITER).ok()
                            }
                        })
                        .and_then(Result::ok);
                    self.seal_reply(key, receipt);
                    return;
                }
                if let Some((_, shape)) = self.register_call.take_if(|(id, _)| *id == call) {
                    match result.and_then(|body| body.take(&REGISTER_NODE)) {
                        Ok(reply) if !shape.accepts(&reply) => {
                            self.reregister_replica_order.clear();
                            let reason = "inconsistent node registration receipt";
                            self.registration_error = Some(reason.into());
                            self.record_lifecycle_signal(NodeLifecycleSignal::Fenced {
                                reason: reason.into(),
                            });
                            self.needs_reregister = false;
                            self.native.stop(false);
                            self.node_draining = true;
                        }
                        Ok(reply) => {
                            if self.node_id.is_some() {
                                self.apply_reregistration(reply);
                            } else {
                                self.apply_registration(reply);
                            }
                        }
                        Err(keel_link::Error::Rejected(keel_router::wire::OBSOLETE_ASSIGNMENT))
                            if self.is_managed_mode() =>
                        {
                            self.record_lifecycle_signal(NodeLifecycleSignal::StopWorkload {
                                generation: self.config.assignment_generation,
                                reason: "obsolete assignment".into(),
                            });
                        }
                        Err(e) => {
                            self.reregister_replica_order.clear();
                            self.registration_error = Some(e.to_string());
                            if !self.is_managed_mode()
                                && matches!(
                                    e,
                                    keel_link::Error::Timeout
                                        | keel_link::Error::PeerLost
                                        | keel_link::Error::NoRoute
                                )
                            {
                                self.needs_reregister = true;
                            }
                            if self.needs_reregister {
                                self.reregister_retry_after =
                                    Some(Instant::now() + REREGISTER_RETRY_BACKOFF);
                            }
                        }
                    }
                } else if let Some((req_id, index, permit)) =
                    self.pending_decode_calls.remove(&call)
                {
                    drop(permit);
                    self.decode_window_blocked = false;
                    self.on_decode_media_reply(call, req_id, index, result);
                } else if let Some((replica_id, request)) = self.pending_grow_calls.remove(&call) {
                    self.on_grow_lease_reply(replica_id, request, result);
                } else if let Some(cap) = self.pending_frontier_reserves.remove(&call) {
                    self.on_reserve_frontier_reply(cap, result);
                } else if let Some(rid) = self.pending_reattach_calls.remove(&call) {
                    self.on_replica_reattached_reply(rid, result);
                }
            }
            Incoming::SendReady {
                peer,
                prio: Prio::Normal,
            } if peer == self.config.router_addr.peer => {
                self.outbound_ctrl.writable();
            }
            // Credit may belong to a writer already visited in this sweep.
            Incoming::Writable(_) => self.dirty_outbound_streams.rearm(),
            Incoming::StreamEnd {
                stream,
                result: Err(_),
            } => {
                // A gateway can disconnect before another output frame is produced.
                if let Some(outbound) = self
                    .outbound_streams
                    .values()
                    .find(|s| s.tx.as_ref().is_some_and(|tx| tx.id() == stream))
                {
                    self.on_cancel(CancelOnNodeMsg {
                        req_id: outbound.req_id,
                        replica_id: Some(outbound.replica_id),
                    });
                }
            }
            Incoming::Peer(PeerEvent::Up { peer, .. }) if peer == self.config.router_addr.peer => {
                self.reregister_retry_after = None;
            }
            Incoming::Peer(PeerEvent::Up { .. }) => {
                self.handoff.bind(&self.link, &self.endpoint);
            }
            Incoming::Peer(PeerEvent::Down { peer, session, .. })
                if peer == self.config.router_addr.peer
                    && (!self.is_managed_mode()
                        || self.router_session.is_some_and(|s| s.0 == session)) =>
            {
                let had_inflight_register = self.register_call.is_some();
                if let Some((call, _)) = self.register_call.take() {
                    self.endpoint.cancel(call);
                    self.reregister_replica_order.clear();
                }
                if self.is_managed_mode()
                    || self.node_id.is_some()
                    || had_inflight_register
                    || self.needs_reregister
                {
                    self.mark_router_peer_lost();
                }
            }
            _ => {}
        }
    }

    fn on_set_replica_role(&mut self, cmd: SetReplicaRoleCmd) {
        if self.registered_id() != Some(cmd.node_id) || self.config.incarnation != cmd.incarnation {
            return;
        }
        let id = cmd.replica_id;
        let Some(rep) = self.replicas.get(&id) else {
            return;
        };
        if !cmd.active_slots_per_kind.is_empty()
            || !cmd.updated_region_exports.is_empty()
            || cmd.capabilities.is_some()
            || cmd.receipt.is_some()
            || (!cmd.restart && cmd.extra_config_json.is_some())
            || cmd.role.can_decode() != cmd.tier.is_some()
            || cmd
                .tier
                .as_ref()
                .is_some_and(|t| t.as_str().trim().is_empty())
            || rep.restart_target.is_some()
            || rep.replica.profile_change_pending()
        {
            return;
        }
        if !rep.healthy
            || matches!(
                rep.replica.recovery_status(),
                keel_engine::RecoveryStatus::Quarantined(_)
            )
        {
            // Refresh health if the final failure heartbeat met Link backpressure.
            self.send_heartbeat_now();
            return;
        }
        if rep.role_generation.checked_add(1) == Some(cmd.generation) {
            let activate = !cmd.restart
                && cmd.role != rep.role
                && !matches!(cmd.role, ReplicaRole::Hybrid)
                && !matches!(rep.role, ReplicaRole::Hybrid)
                && rep.replica.supports_profiles();
            if self.drain.has_barrier()
                || (!cmd.restart && !activate && !cmd.role.supported_by(rep.replica.capabilities()))
            {
                return;
            }
            let in_place_decode_tier_switch =
                !cmd.restart && rep.role == ReplicaRole::Decode && cmd.role == ReplicaRole::Decode;
            // Changing a tier also increments the generation used to validate
            // Activate and Abort. Let the router retry after those settle.
            if !rep.accepting()
                || rep.after_expansion.is_some()
                || self.elastic.activation_pending(id)
            {
                return;
            }
            if rep.replica.kv_pool().expansion_pending() && !in_place_decode_tier_switch {
                // Recheck the complete command after the last unpublished
                // registration retires, without waiting for a router retry.
                if let Some(managed) = self.replicas.get_mut(&id) {
                    managed.replica.cancel_kv_expansion();
                    managed.after_expansion = Some((managed.replica_epoch, cmd));
                }
                return;
            }
            // A cancelled lease can outlive its router-side scheduling charge.
            // Require a quiescent engine for restarts or role transitions (P <-> D <-> Hybrid),
            // while allowing same-engine Decode <-> Decode tier switches in place so active
            // sequences from the previous tier finish uninterrupted.
            if ((cmd.restart || activate)
                && (self.node_draining
                    || rep.draining
                    || self.replica_moves_pending(id)
                    || self
                        .pending_decode_builds
                        .values()
                        .any(|p| p.replica_id == id)))
                || (!in_place_decode_tier_switch
                    && (!rep.replica.runtime.is_quiescent()
                        || rep.replica.free_seq_slots() != rep.replica.capabilities().max_seqs
                        || self.vision.values().any(|v| v.replica == id)
                        || self
                            .pending_media_retries
                            .values()
                            .any(|v| v.cmd.replica_id == id)
                        || self
                            .pending_media_decodes
                            .values()
                            .any(|v| v.cmd.replica_id == id)
                        || self.active_prefills.values().any(|p| p.replica_id == id)
                        || self.active_decodes.values().any(|d| d.replica_id == id)
                        || self.prepared_decodes.values().any(|d| d.replica_id == id)))
            {
                return;
            }
            let rep = self.replicas.get_mut(&id).expect("checked replica");
            if cmd.restart {
                let start_res = if let Some(rebuilder) = rep.role_rebuilder.as_ref() {
                    match rebuilder(
                        cmd.role,
                        cmd.tier.as_ref(),
                        cmd.extra_config_json.as_deref(),
                    ) {
                        Ok(plan) => rep
                            .replica
                            .restart_with_plan(plan)
                            .map_err(|e| e.to_string()),
                        Err(reason) => Err(reason),
                    }
                } else {
                    let mode = match cmd.role {
                        ReplicaRole::Prefill => keel_engine_protocol::ExecMode::Prefill,
                        ReplicaRole::Decode => keel_engine_protocol::ExecMode::Decode,
                        ReplicaRole::Hybrid => keel_engine_protocol::ExecMode::Mixed,
                    };
                    rep.replica.restart(mode).map_err(|e| e.to_string())
                };
                match start_res {
                    Ok(()) => {
                        rep.restart_target = Some(cmd);
                    }
                    Err(reason) => {
                        // All transient drain conditions were checked before starting.
                        self.transition_replica_quarantined(id, reason, false);
                    }
                }
                return;
            }
            if activate {
                use keel_router::wire::KvExtentAction;
                let pool = rep.replica.kv_pool();
                if pool.segmented() {
                    if !self.mover.quiescent(pool.layout_regions()) {
                        return;
                    }
                    match cmd.kv_extent_action.as_ref() {
                        Some(KvExtentAction::Shrink {
                            base_slots,
                            mapping_gen,
                        }) if !cmd.role.can_decode()
                            && *base_slots == pool.base_every_page_slots() =>
                        {
                            match rep.replica.begin_kv_contraction(
                                &self.mover,
                                *mapping_gen,
                                rep.role_generation,
                                rep.replica_epoch,
                            ) {
                                Ok(true) => {
                                    rep.after_expansion = Some((rep.replica_epoch, cmd));
                                    return;
                                }
                                Ok(false) => {}
                                Err(e) => {
                                    self.transition_replica_quarantined(id, e.to_string(), false);
                                    return;
                                }
                            }
                        }
                        Some(KvExtentAction::Expand {
                            total_slots,
                            mapping_gen,
                        }) if cmd.role.can_decode()
                            && *total_slots == pool.total_every_page_slots()
                            && *mapping_gen > pool.extent_generation() => {}
                        _ => return,
                    }
                } else if cmd.kv_extent_action.is_some() {
                    return;
                }
                match rep.replica.start_profile_change(cmd.role.can_decode()) {
                    Ok(true) => {
                        rep.profile_retried = false;
                        rep.restart_target = Some(cmd);
                    }
                    Ok(false) => {} // Router retries while component tickets drain.
                    Err(e) => self.transition_replica_quarantined(id, e.to_string(), false),
                }
                return;
            }
            if in_place_decode_tier_switch {
                rep.replica.retarget_decode_expansion(
                    rep.role_generation,
                    cmd.generation,
                    rep.replica_epoch,
                );
            }
            if cmd.role != rep.role {
                rep.replica.on_hot_role_change(cmd.role.can_decode());
            }
            rep.role_generation = cmd.generation;
            rep.role = cmd.role;
            rep.tier = cmd.tier.clone();
            rep.last_role_ack = Some(cmd.clone());
        }
        // A delayed retry can arrive while the client belongs to a recovery worker.
        if let Some(ack) = self
            .replicas
            .get(&id)
            .and_then(|r| r.last_role_ack.as_ref())
            && ack.matches_command(&cmd)
        {
            let ack = ack.clone();
            self.enqueue_ctrl(OutboundCtrl::RoleApplied(Box::new(ack)));
        }
    }

    fn on_run_prefill(
        &mut self,
        mut cmd: RunPrefillCmd,
        imported: Result<(), CatalogError>,
        optional_failed: bool,
    ) {
        let Some(rep) = self.replicas.get(&cmd.replica_id).filter(|rep| {
            rep.accepting()
                && rep.role_generation == cmd.role_generation
                && (!rep.draining || self.vision.contains_key(&cmd.job.req_id))
                && rep.role.can_prefill()
                && (cmd.local.is_none() || rep.role == ReplicaRole::Hybrid)
        }) else {
            self.release_vision(cmd.job.req_id);
            self.send_prefill_error(
                cmd.job.req_id,
                cmd.replica_id,
                cmd.lease,
                ApiError::unavailable(
                    "replica_not_found",
                    format!("unknown prefill replica {:?}", cmd.replica_id),
                ),
            );
            return;
        };
        let page_tokens = rep.replica.capabilities().page_tokens;
        if optional_failed {
            cmd.optional_frontier_loads.clear();
            cmd.optional_frontier_tier = None;
            cmd.restore_plan = None;
            cmd.restore_pos = None;
            self.enqueue_ctrl(OutboundCtrl::FrontierReadDone(FrontierReadDoneMsg {
                req_id: cmd.job.req_id,
                lease: cmd.lease,
                ok: false,
                payload_bytes: 0,
            }));
        }
        if let Err(e) = imported {
            self.release_vision(cmd.job.req_id);
            self.send_prefill_error(
                cmd.job.req_id,
                cmd.replica_id,
                cmd.lease,
                ApiError::upstream(
                    "region_import_failed",
                    format!("import remote regions failed: {e}"),
                ),
            );
            return;
        }

        let covered = cmd
            .matched_pages
            .saturating_mul(page_tokens)
            .min((cmd.job.tokens.len() as u32).saturating_sub(1));
        let need_media = !cmd.job.media_spans.is_empty()
            && (!cmd.job.media_blobs.is_empty()
                || cmd.job.media_spans.iter().any(|m| m.end_token > covered));
        if need_media
            && !self
                .vision
                .get(&cmd.job.req_id)
                .is_some_and(|v| v.replica == cmd.replica_id && v.pixels.is_none())
        {
            if self
                .vision
                .get(&cmd.job.req_id)
                .is_some_and(|v| v.replica == cmd.replica_id)
            {
                self.release_vision(cmd.job.req_id);
            }
            self.send_prefill_error(
                cmd.job.req_id,
                cmd.replica_id,
                cmd.lease,
                ApiError::upstream("vision_not_ready", "missing prepared vision input"),
            );
            return;
        }
        let req_id = cmd.job.req_id;
        self.submit_prefill_to_replica(cmd);
        self.release_vision(req_id);
    }

    fn report_prefill_progress(
        &mut self,
        rid: ReplicaId,
        progress: keel_engine::PrefillSeqProgress,
    ) -> bool {
        let req_id = ReqId(progress.req_id);
        if let Some(p) = self.active_prefills.get(&req_id)
            && p.replica_id == rid
            && p.bound
                .as_ref()
                .is_none_or(|b| progress.ready_full_pages > b.transferred_pages)
        {
            self.enqueue_ctrl(OutboundCtrl::PrefillLeadTrigger(PrefillLeadTriggerMsg {
                prefill_lease: p.lease,
                req_id,
                replica_id: rid,
                computed_tokens: progress.computed_tokens,
                remaining_tokens: progress.remaining_tokens,
                ready_full_pages: progress.ready_full_pages,
                remaining_steps_est: progress.remaining_steps_est,
            }));
            return true;
        }
        false
    }

    fn submit_prefill_to_replica(&mut self, mut cmd: RunPrefillCmd) {
        let req_id = cmd.job.req_id;
        let replica_id = cmd.replica_id;
        let lease = cmd.lease;
        let prompt_tokens = cmd.job.tokens.len() as u32;
        let matched_pages = cmd.matched_pages;

        let Some(managed) = self.replicas.get_mut(&replica_id) else {
            self.send_prefill_error(
                req_id,
                replica_id,
                lease,
                ApiError::unavailable(
                    "replica_not_found",
                    format!("missing or stale prefill replica {replica_id:?}"),
                ),
            );
            return;
        };
        let page_tokens = managed.replica.capabilities().page_tokens;

        let admit = ExternalAdmit {
            restore_pos: cmd.restore_pos,
            restore_plan: cmd.restore_plan,
            lease: EngineLeaseId(lease.0),
            matched_pages,
            page_tables: convert_page_tables(&cmd.page_tables),
            boundary_slots: convert_kind_slots(&cmd.boundary_slots),
            private_slots: convert_kind_slots(&cmd.private_slots),
            loads: convert_slot_copies(&cmd.loads),
            handoff_loads: Vec::new(),
            load_ticket: cmd.load_ticket.map(|t| EngineTicketId(t.0)),
            shared_tickets: cmd
                .shared_tickets
                .into_iter()
                .map(|t| EngineTicketId(t.0))
                .collect(),
            first_token: None,
            first_token_logprob: None,
            snapshots: cmd.snapshots.map(|grant| keel_engine::BoundaryGrant {
                every: grant.every,
                last: grant.last,
                max_full: grant.max_full,
            }),
        };

        let optional_frontier_loads = convert_slot_copies(&cmd.optional_frontier_loads);
        if let Some(usage) = cmd.local {
            self.submit_generation_with_frontier(
                replica_id,
                cmd.job,
                usage,
                admit,
                Some(cmd.directive),
                (optional_frontier_loads, cmd.frontier_capture),
            );
            return;
        }

        let req = execution_request(&mut cmd.job, self.noop_output.clone());

        let prefill_page_tables = cmd.page_tables;
        if let Err(e) = managed.replica.submit_admitted_with_frontier(
            req,
            &mut cmd.job,
            true,
            admit,
            optional_frontier_loads,
            cmd.frontier_capture,
        ) {
            self.send_prefill_error(req_id, replica_id, lease, replica_error_to_api(&e));
            return;
        }
        managed
            .replica
            .set_prefill_directive(req_id.0, cmd.directive);

        self.active_prefills.insert(
            req_id,
            ActivePrefill {
                replica_id,
                lease,
                prompt_tokens,
                matched_pages,
                page_tokens,
                sealed_pages: matched_pages,
                page_tables: prefill_page_tables,
                replica_done: false,
                release_target: None,
                bound: None,
            },
        );
        // Queue the worker estimate before reporting a completed gather. This lets D
        // keep a reader on a local prefix while ownership moves to P.
        if let Some(progress) = managed.replica.take_prefill_lead_trigger(req_id.0) {
            self.report_prefill_progress(replica_id, progress);
        }
        if let Some(bind_cmd) = self.pending_bind_targets.remove(&req_id) {
            self.apply_bind_decode_target(bind_cmd);
        }
    }

    fn on_release_decode_target(&mut self, cmd: keel_router::wire::ReleaseDecodeTarget) {
        let Some(p) = self.active_prefills.get_mut(&cmd.req_id) else {
            return;
        };
        if p.lease != cmd.prefill_lease
            || p.replica_done
            || p.release_target
                .is_some_and(|lease| lease != cmd.decode_lease)
            || p.bound.as_ref().is_some_and(|b| {
                b.decode_lease != cmd.decode_lease
                    || b.push_failed
                    || b.cancelled
                    || b.handoff_ready.is_some()
            })
        {
            return;
        }
        // The original grant may still be importing. The owner loop latches
        // pull-only mode before any delayed completion can install it.
        p.release_target = Some(cmd.decode_lease);
        self.try_release_decode_target(cmd.req_id);
    }

    fn try_release_decode_target(&mut self, req_id: ReqId) {
        let Some(p) = self.active_prefills.get_mut(&req_id) else {
            return;
        };
        let Some(decode_lease) = p.release_target else {
            return;
        };
        if p.replica_done
            || p.bound.as_ref().is_some_and(|b| {
                b.decode_lease != decode_lease
                    || b.in_flight_push_tickets != 0
                    || b.cancelled
                    || b.push_failed
                    || b.handoff_ready.is_some()
            })
        {
            return;
        }
        let prefill_lease = p.lease;
        p.bound = None;
        self.enqueue_ctrl(OutboundCtrl::DecodeTargetReleased(
            keel_router::wire::ReleaseDecodeTarget {
                req_id,
                prefill_lease,
                decode_lease,
            },
        ));
        for (replica, notice) in self.imports.release_binding(req_id, prefill_lease) {
            self.handle_replica_notice(replica, notice);
        }
    }

    fn on_bind_decode_target(
        &mut self,
        cmd: BindDecodeTargetCmd,
        imported: Result<(), CatalogError>,
    ) {
        if self.active_prefills.contains_key(&cmd.req_id) {
            self.finish_bind(cmd, imported);
        } else if self.pending_media_decodes.contains_key(&cmd.req_id)
            || self.pending_media_retries.contains_key(&cmd.req_id)
        {
            if let Err(err) = imported {
                self.abort_pending_bind(
                    cmd.req_id,
                    cmd.prefill_lease,
                    cmd,
                    format!("{}{err}", keel_router::wire::HANDOFF_IMPORT_FAILED),
                );
                return;
            }
            self.ensure_peer_dialed(&cmd.decode_proc, cmd.decode_link_addr.as_deref());
            if let Some(existing) = self.pending_bind_targets.get_mut(&cmd.req_id) {
                if existing.prefill_lease != cmd.prefill_lease
                    || existing.decode_lease != cmd.decode_lease
                {
                    return;
                }
                if cmd.page_tables.is_empty()
                    && cmd.tail_slots.is_empty()
                    && cmd.state_slots.is_empty()
                {
                    existing.pre_transfer_up_to =
                        existing.pre_transfer_up_to.max(cmd.pre_transfer_up_to);
                } else if existing.page_tables.is_empty() {
                    let watermark = existing.pre_transfer_up_to.max(cmd.pre_transfer_up_to);
                    *existing = cmd;
                    existing.pre_transfer_up_to = watermark;
                } else if existing.page_tables == cmd.page_tables
                    && existing.tail_slots == cmd.tail_slots
                    && existing.state_slots == cmd.state_slots
                {
                    existing.pre_transfer_up_to =
                        existing.pre_transfer_up_to.max(cmd.pre_transfer_up_to);
                }
            } else {
                self.pending_bind_targets.insert(cmd.req_id, cmd);
            }
        }
    }

    fn apply_bind_decode_target(&mut self, cmd: BindDecodeTargetCmd) {
        self.finish_bind(cmd, Ok(()));
    }

    fn finish_bind(&mut self, cmd: BindDecodeTargetCmd, import_res: Result<(), CatalogError>) {
        let req_id = cmd.req_id;
        let Some(prefill) = self.active_prefills.get(&req_id).filter(|p| {
            p.replica_id == cmd.replica_id
                && p.lease == cmd.prefill_lease
                && p.release_target.is_none()
                && p.bound
                    .as_ref()
                    .is_none_or(|b| b.decode_lease == cmd.decode_lease)
        }) else {
            return;
        };
        // A watermark without the original destination tables cannot grant a write.
        if prefill.bound.is_none()
            && cmd.page_tables.is_empty()
            && cmd.tail_slots.is_empty()
            && cmd.state_slots.is_empty()
            && !prefill.page_tables.is_empty()
        {
            return;
        }
        let prefill_replica_id = prefill.replica_id;
        self.ensure_peer_dialed(&cmd.decode_proc, cmd.decode_link_addr.as_deref());

        let mut cancel_replica = false;
        if let Some(prefill) = self.active_prefills.get_mut(&req_id) {
            if prefill.bound.is_none() {
                prefill.bound = Some(BoundDecodeTarget {
                    striped_kinds: cmd.striped_kinds,
                    decode_replica: cmd.decode_replica,
                    decode_proc: cmd.decode_proc,
                    decode_ep: cmd.decode_ep,
                    decode_lease: cmd.decode_lease,
                    skip_pages: cmd.skip_pages,
                    transferred_pages: cmd.skip_pages,
                    pre_transfer_up_to: cmd.pre_transfer_up_to.max(cmd.skip_pages),
                    page_tables: cmd.page_tables,
                    tail_slots: cmd.tail_slots,
                    state_slots: cmd.state_slots,
                    in_flight_push_tickets: 0,
                    push_failed: false,
                    push_error: None,
                    handoff_ready: None,
                    cancelled: false,
                });
            }
            if let Some(bound) = prefill.bound.as_mut() {
                bound.pre_transfer_up_to = bound.pre_transfer_up_to.max(cmd.pre_transfer_up_to);
                if let Err(e) = import_res {
                    bound.push_failed = true;
                    bound.push_error =
                        Some(format!("{}{e}", keel_router::wire::HANDOFF_IMPORT_FAILED));
                    cancel_replica = true;
                }
            }
        }

        if cancel_replica {
            if let Some(managed) = self.replicas.get_mut(&prefill_replica_id) {
                managed.replica.cancel(req_id.0);
            } else if let Some(prefill) = self.active_prefills.get_mut(&req_id) {
                prefill.replica_done = true;
            }
            self.maybe_complete_bound_prefill(req_id);
            return;
        }

        self.drive_bound_pre_transfer(req_id);
    }

    /// Pushes any sealed, ready full pages up to the granted `pre_transfer_up_to` watermark.
    fn drive_bound_pre_transfer(&mut self, req_id: ReqId) {
        let Some(prefill_replica_id) = self.active_prefills.get(&req_id).map(|p| p.replica_id)
        else {
            return;
        };
        let ready_full_pages = self
            .replicas
            .get(&prefill_replica_id)
            .and_then(|m| m.replica.prefill_seq_progress(req_id.0))
            .map_or(0, |p| p.ready_full_pages);

        let mut waves_to_push = Vec::new();
        let mut cancel_replica = false;
        if let Some(prefill) = self.active_prefills.get_mut(&req_id)
            && !prefill.replica_done
            && prefill.release_target.is_none()
            && let Some(bound) = prefill.bound.as_mut()
            && !bound.push_failed
            && !bound.cancelled
        {
            let start = bound.transferred_pages.max(bound.skip_pages);
            let up_to = bound
                .pre_transfer_up_to
                .min(ready_full_pages)
                .min(prefill.sealed_pages);
            if up_to > start {
                if !complete_tables(&prefill.page_tables, &bound.page_tables, up_to as usize) {
                    bound.push_failed = true;
                    bound.push_error = Some("incomplete early range grant".into());
                    cancel_replica = true;
                } else {
                    let striped = !bound.striped_kinds.is_empty();
                    let wave_size = if striped {
                        STRIPED_FANOUT_WAVE_PAGES
                    } else {
                        up_to - start
                    };
                    let mut w_start = start;
                    while w_start < up_to {
                        let w_end = (w_start + wave_size).min(up_to);
                        let mut pairs = Vec::new();
                        for (kind, p_tbl) in &prefill.page_tables {
                            let (_, d_tbl) = bound
                                .page_tables
                                .iter()
                                .find(|(k, slots)| k == kind && slots.len() >= up_to as usize)
                                .expect("validated early grant");
                            for index in w_start..w_end {
                                pairs.push(logical_copy(
                                    *kind,
                                    LogicalAnchor::Page { index },
                                    p_tbl[index as usize],
                                    d_tbl[index as usize],
                                ));
                            }
                        }
                        waves_to_push.push((striped.then_some((w_start, w_end)), pairs));
                        w_start = w_end;
                    }
                    bound.transferred_pages = up_to;
                }
            }
        }

        for (wave, pairs_to_push) in waves_to_push {
            if pairs_to_push.is_empty() {
                continue;
            }
            let local_tid = self.alloc_mover_ticket();
            self.frontier_queues.record_direct_mandatory_start();
            match self.submit_push(req_id, local_tid, &pairs_to_push) {
                Ok(true) => {
                    self.frontier_queues.complete_mandatory();
                    self.pre_transfer_pushes += 1;
                    if let Some((start_page, end_page)) = wave {
                        self.notify_pre_transfer_wave_done(req_id, start_page, end_page);
                    }
                }
                Ok(false) => {
                    self.pre_transfer_pushes += 1;
                    if let Some(prefill) = self.active_prefills.get_mut(&req_id)
                        && let Some(bound) = prefill.bound.as_mut()
                    {
                        bound.in_flight_push_tickets += 1;
                    }
                    self.track_move(
                        local_tid,
                        MoveKind::PreTransfer { req_id, wave },
                        Some(prefill_replica_id),
                    );
                }
                Err(e) => {
                    self.frontier_queues.abort_mandatory();
                    if let Some(prefill) = self.active_prefills.get_mut(&req_id)
                        && let Some(bound) = prefill.bound.as_mut()
                    {
                        bound.push_failed = true;
                        bound.push_error = Some(format!("pre-transfer push submit failed: {e}"));
                    }
                    cancel_replica = true;
                    break;
                }
            }
        }

        if cancel_replica {
            if let Some(managed) = self.replicas.get_mut(&prefill_replica_id) {
                managed.replica.cancel(req_id.0);
            } else if let Some(prefill) = self.active_prefills.get_mut(&req_id) {
                prefill.replica_done = true;
            }
            self.maybe_complete_bound_prefill(req_id);
        }
    }

    fn submit_push(
        &mut self,
        req_id: ReqId,
        ticket: u64,
        copies: &[LogicalCopy],
    ) -> Result<bool, keel_engine::LayoutError> {
        let bound = self
            .active_prefills
            .get(&req_id)
            .and_then(|p| p.bound.as_ref())
            .ok_or(keel_engine::LayoutError::InvalidPlan(
                "missing prefill binding",
            ))?;
        let plan = self.layouts.plan_push(copies, &bound.striped_kinds)?;
        self.mover.submit_plan(ticket, plan, Priority::Expedited)
    }

    fn notify_pre_transfer_wave_done(&self, req_id: ReqId, start_page: u32, end_page: u32) {
        let Some(bound) = self
            .active_prefills
            .get(&req_id)
            .and_then(|p| p.bound.as_ref())
        else {
            return;
        };
        if bound.striped_kinds.is_empty()
            || bound.cancelled
            || bound.push_failed
            || start_page >= end_page
        {
            return;
        }
        let addr = resolve_proc_ep(&self.link, &bound.decode_proc, &bound.decode_ep);
        let msg = PreTransferWaveDoneMsg {
            req_id,
            decode_lease: bound.decode_lease,
            replica_id: bound.decode_replica,
            start_page,
            end_page,
        };
        let _ = self.endpoint.send_notify(
            addr,
            &PRE_TRANSFER_WAVE_DONE,
            msg,
            SendOpts {
                prio: Prio::Normal,
                flush: Flush::Now,
            },
        );
    }

    fn maybe_complete_bound_prefill(&mut self, req_id: ReqId) {
        let ready_to_finish = self.active_prefills.get(&req_id).is_some_and(|p| {
            p.replica_done
                && p.bound.as_ref().is_some_and(|b| {
                    b.in_flight_push_tickets == 0
                        && (b.handoff_ready.is_some() || b.cancelled || b.push_failed)
                })
        });
        if !ready_to_finish {
            return;
        }
        let Some(prefill) = self.active_prefills.remove(&req_id) else {
            return;
        };
        self.lease_seals.remove(&prefill.lease);
        let Some(bound) = prefill.bound else {
            return;
        };
        let ok = !bound.cancelled && !bound.push_failed && bound.handoff_ready.is_some();
        let error = if ok {
            None
        } else if bound.cancelled {
            Some("cancelled".into())
        } else {
            bound
                .push_error
                .or_else(|| Some("prefill handoff push failed".into()))
        };
        let (first_token, first_token_logprob, sealed_pages, prompt_usage, span_lengths) =
            if let Some(ready) = bound.handoff_ready {
                (
                    ready.first_token,
                    ready.first_token_logprob,
                    ready.sealed_pages,
                    ready.prompt_usage,
                    ready.span_lengths,
                )
            } else {
                (
                    0,
                    None,
                    prefill.sealed_pages,
                    PromptUsage::default(),
                    Vec::new(),
                )
            };

        let commit = HandoffCommitMsg {
            span_lengths,
            req_id,
            decode_lease: bound.decode_lease,
            replica_id: bound.decode_replica,
            first_token,
            first_token_logprob,
            sealed_pages,
            prompt_usage,
            ok,
            error: error.clone(),
        };
        let handoff_sent = PrefillHandoffSentMsg {
            manifest: commit.manifest(prefill.lease),
            req_id,
            prefill_lease: prefill.lease,
            decode_lease: bound.decode_lease,
            sealed: Vec::new(),
            sealed_pages,
            ok,
            error,
            relay_commit: None,
        };
        self.send_handoff_commit(bound.decode_proc, bound.decode_ep, commit, handoff_sent);
    }

    fn send_handoff_commit(
        &mut self,
        decode_proc: ProcName,
        decode_ep: String,
        commit: HandoffCommitMsg,
        mut handoff_sent: PrefillHandoffSentMsg,
    ) {
        if handoff_sent.target_import_failed() {
            // Let the router cancel D. A direct negative commit would race
            // that cancellation and turn an unused reservation into a finish.
            self.enqueue_ctrl(OutboundCtrl::PrefillHandoffSent(handoff_sent));
            return;
        }
        let addr = resolve_proc_ep(&self.link, &decode_proc, &decode_ep);
        let sent = self.endpoint.send_notify(
            addr,
            &HANDOFF_COMMIT,
            commit.clone(),
            SendOpts {
                prio: Prio::Urgent,
                flush: Flush::Now,
            },
        );
        // A remote send acknowledges queue admission only. Carry the same
        // commit on the router's fenced path in case P loses its direct link
        // after enqueue. A failed push is already cancelled by the router.
        if commit.ok && (addr.peer != Peer::LOCAL || sent.is_err()) {
            handoff_sent.relay_commit = Some(commit);
        }
        self.enqueue_ctrl(OutboundCtrl::PrefillHandoffSent(handoff_sent));
    }

    fn retire_preparation(&mut self, id: ReqId, lease: RouterLeaseId) {
        if self
            .pending_handoff_commits
            .get(&id)
            .is_some_and(|(m, _)| m.decode_lease <= lease)
        {
            self.pending_handoff_commits.remove(&id);
        }
        self.cancelled_prepared
            .entry(id)
            .and_modify(|entry| {
                if entry.0 < lease {
                    *entry = (lease, Instant::now());
                }
            })
            .or_insert_with(|| (lease, Instant::now()));
    }

    fn on_prepare_decode(
        &mut self,
        mut cmd: PrepareDecodeCmd,
        received_at: Instant,
        imported: Result<(), CatalogError>,
    ) {
        let req_id = cmd.job.req_id;
        let replica_id = cmd.replica_id;
        let lease = cmd.lease;
        let load_ticket = cmd.load_ticket;

        // An outstanding local DMA owns its preparation until completion.
        // A duplicate prepare must never replace that completion gate.
        if self.prepared_decodes.contains_key(&req_id)
            || self.active_decodes.contains_key(&req_id)
            || self
                .cancelled_prepared
                .get(&req_id)
                .is_some_and(|&(last, _)| last >= lease)
        {
            return;
        }

        if !self.replicas.get(&replica_id).is_some_and(|rep| {
            rep.accepting()
                && !rep.draining
                && rep.role_generation == cmd.role_generation
                && rep.role.can_decode()
        }) {
            if let Some(t) = load_ticket {
                self.enqueue_ctrl(OutboundCtrl::KvLoaded(KvLoadedMsg {
                    req_id,
                    ticket: Some(t),
                    handoff: None,
                    ok: false,
                    error: Some(format!("unknown decode replica {replica_id:?}")),
                }));
            }
            self.retire_preparation(req_id, lease);
            self.decode_failure(req_id, lease, "replica_not_found");
            self.send_finish_lease(
                req_id,
                lease,
                Some(format!("unknown decode replica {replica_id:?}")),
            );
            return;
        }
        if let Err(e) = imported {
            let err = format!("import remote regions failed: {e}");
            if let Some(t) = load_ticket {
                self.enqueue_ctrl(OutboundCtrl::KvLoaded(KvLoadedMsg {
                    req_id,
                    ticket: Some(t),
                    handoff: None,
                    ok: false,
                    error: Some(err.clone()),
                }));
            }
            self.retire_preparation(req_id, lease);
            self.decode_failure(req_id, lease, "region_import_failed");
            self.send_finish_lease(req_id, lease, Some(err));
            return;
        }

        // Dial Gateway early so link setup overlaps with Prefill's final step and stream pre-warm.
        self.ensure_peer_dialed(
            &cmd.job.ingress.proc_name,
            cmd.job.ingress.link_addr.as_deref(),
        );

        if let Some(prev) = self.pending_decode_builds.remove(&req_id) {
            prev.cancelled.store(true, Ordering::Release);
            prev.deferred.abort();
        }

        let deferred = Arc::new(DeferredDecodeOutput::new(
            self.config.stream_config.max_retries,
            &cmd.job.sampling,
        ));

        let mut prefix_load_done = true;
        if !cmd.loads.is_empty() {
            let pairs = convert_slot_copies(&cmd.loads);
            let local_tid = self.alloc_mover_ticket();
            self.frontier_queues.record_direct_mandatory_start();
            match self.mover.submit(local_tid, &pairs, Priority::Expedited) {
                Ok(true) => {
                    self.frontier_queues.complete_mandatory();
                    if let Some(t) = load_ticket {
                        self.enqueue_ctrl(OutboundCtrl::KvLoaded(KvLoadedMsg {
                            req_id,
                            ticket: Some(t),
                            handoff: None,
                            ok: true,
                            error: None,
                        }));
                    }
                }
                Ok(false) => {
                    prefix_load_done = false;
                    self.track_move(
                        local_tid,
                        MoveKind::DecodePrefix {
                            req_id,
                            ticket: load_ticket,
                            fanout: false,
                        },
                        Some(replica_id),
                    );
                }
                Err(e) => {
                    self.frontier_queues.abort_mandatory();
                    let err = format!("prepare_decode prefix load failed: {e}");
                    if let Some(t) = load_ticket {
                        self.enqueue_ctrl(OutboundCtrl::KvLoaded(KvLoadedMsg {
                            req_id,
                            ticket: Some(t),
                            handoff: None,
                            ok: false,
                            error: Some(err.clone()),
                        }));
                    }
                    self.retire_preparation(req_id, lease);
                    self.decode_failure(req_id, lease, "prefix_load_failed");
                    self.send_finish_lease(req_id, lease, Some(err));
                    return;
                }
            }
        } else if let Some(t) = load_ticket {
            self.enqueue_ctrl(OutboundCtrl::KvLoaded(KvLoadedMsg {
                req_id,
                ticket: Some(t),
                handoff: None,
                ok: true,
                error: None,
            }));
        }

        self.launch_stream(replica_id, &mut cmd.job, cmd.prompt_usage, deferred.clone());

        // Trigger async constraint compilation (`replay_tokens = []`) immediately on
        // Decode reservation so cold schema compilation overlaps with Prefill on P.
        if let Some(managed) = self.replicas.get_mut(&replica_id) {
            managed
                .replica
                .precompile_constraint(req_id.0, &cmd.job.engine_extra);
        }

        let early_commit = if self
            .pending_handoff_commits
            .get(&req_id)
            .is_some_and(|(msg, _)| msg.decode_lease == lease && msg.replica_id == replica_id)
        {
            self.pending_handoff_commits.remove(&req_id)
        } else {
            None
        };
        let (early_commit_msg, early_commit_ts) = match early_commit {
            Some((msg, ts)) => (Some(msg), Some(ts)),
            None => (None, None),
        };
        let replica = &self.replicas[&replica_id].replica;
        let mut pending_shared_tickets = HashSet::new();
        let mut load_failed = false;
        let mut fail_error = None;
        for t in cmd.shared_tickets {
            if let Some(ok) = replica.shared_load_result(EngineTicketId(t.0)) {
                if !ok {
                    load_failed = true;
                    fail_error
                        .get_or_insert_with(|| "prepared decode shared prefix load failed".into());
                }
            } else {
                pending_shared_tickets.insert(t);
            }
        }
        let shared_deadline = if pending_shared_tickets.is_empty() || load_failed {
            None
        } else {
            replica.load_deadline(Instant::now())
        };
        if let Some(at) = shared_deadline {
            self.shared_deadlines.insert((at, req_id));
        }
        self.prepared_decodes.insert(
            req_id,
            PreparedDecode {
                striped_kinds: cmd.striped_kinds,
                fanned_pages: HashSet::new(),
                in_flight_wave_fanouts: 0,
                received_at,
                source_lease: cmd.prefill_lease,
                continuation: cmd.prompt_usage.continuation,
                replica_id,
                lease,
                job: cmd.job,
                matched_pages: cmd.matched_pages,
                page_tables: cmd.page_tables,
                boundary_slots: cmd.boundary_slots,
                private_slots: cmd.private_slots,
                deferred,
                prefix_load_done,
                pending_shared_tickets,
                shared_deadline,
                load_failed,
                fail_error,
                cancelled: false,
                commit: early_commit_msg,
                commit_received_at: early_commit_ts,
                frontier_capture: cmd.frontier_capture,
            },
        );
        self.try_activate_prepared_decode(req_id);
    }

    fn on_handoff_commit(&mut self, msg: HandoffCommitMsg) {
        self.handoff_commits_received += 1;
        let req_id = msg.req_id;
        if let Some(prep) = self.prepared_decodes.get_mut(&req_id)
            && prep.lease >= msg.decode_lease
        {
            if prep.lease == msg.decode_lease
                && prep.replica_id == msg.replica_id
                && prep.commit.is_none()
            {
                prep.commit = Some(msg);
                prep.commit_received_at = Some(Instant::now());
                self.try_activate_prepared_decode(req_id);
            }
            return;
        }
        if self.drain.has_barrier()
            || self
                .active_decodes
                .get(&req_id)
                .is_some_and(|d| d.lease >= msg.decode_lease)
            || self
                .cancelled_prepared
                .get(&req_id)
                .is_some_and(|&(lease, _)| msg.decode_lease <= lease)
        {
            // Ignore trailing commit for a prepared decode that was already cancelled or activated.
        } else {
            // Router allocates increasing lease IDs. An older attempt cannot replace
            // a newer commit while the matching PrepareDecode is in transit.
            if self
                .pending_handoff_commits
                .get(&req_id)
                .is_none_or(|(known, _)| known.decode_lease < msg.decode_lease)
            {
                self.pending_handoff_commits
                    .insert(req_id, (msg, Instant::now()));
            }
        }
    }

    fn on_pre_transfer_wave_done(&mut self, msg: PreTransferWaveDoneMsg) {
        if msg.start_page >= msg.end_page
            || msg.end_page - msg.start_page > STRIPED_FANOUT_WAVE_PAGES
        {
            return;
        }
        let req_id = msg.req_id;
        let (owner, pages, newly_fanned) = {
            let Some(prep) = self.prepared_decodes.get(&req_id) else {
                return;
            };
            if prep.lease != msg.decode_lease
                || prep.replica_id != msg.replica_id
                || prep.cancelled
                || prep.load_failed
                || prep.striped_kinds.is_empty()
            {
                return;
            }
            let start = msg.start_page.max(prep.matched_pages);
            let end = msg.end_page;
            if start >= end {
                return;
            }
            let mut newly_fanned = Vec::new();
            for i in start..end {
                if !prep.fanned_pages.contains(&i) {
                    newly_fanned.push(i);
                }
            }
            if newly_fanned.is_empty() {
                return;
            }
            let mut pages = Vec::with_capacity(newly_fanned.len() * prep.striped_kinds.len());
            for &kind in &prep.striped_kinds {
                let Some((_, table)) = prep
                    .page_tables
                    .iter()
                    .find(|(k, _)| *k == kind)
                    .filter(|(_, table)| end as usize <= table.len())
                else {
                    return;
                };
                for &i in &newly_fanned {
                    pages.push((i, to_engine_slot(table[i as usize])));
                }
            }
            (prep.replica_id, pages, newly_fanned)
        };
        if pages.is_empty() {
            return;
        }
        let ticket = self.alloc_mover_ticket();
        self.frontier_queues.record_direct_mandatory_start();
        // Background waves run at Priority::Normal so NVLink fanout does not preempt
        // high-priority decode CUDA graphs while prefill is still streaming.
        match self
            .layouts
            .plan_fanout(&pages)
            .and_then(|plan| self.mover.submit_plan(ticket, plan, Priority::Normal))
        {
            Ok(false) => {
                if let Some(prep) = self.prepared_decodes.get_mut(&req_id) {
                    prep.fanned_pages.extend(newly_fanned);
                    prep.in_flight_wave_fanouts += 1;
                }
                self.track_move(ticket, MoveKind::DecodeFanoutWave { req_id }, Some(owner));
            }
            Ok(true) => {
                self.frontier_queues.complete_mandatory();
                if let Some(prep) = self.prepared_decodes.get_mut(&req_id) {
                    prep.fanned_pages.extend(newly_fanned);
                }
            }
            Err(e) => {
                self.frontier_queues.abort_mandatory();
                if let Some(prep) = self.prepared_decodes.get_mut(&req_id) {
                    prep.load_failed = true;
                    prep.fail_error
                        .get_or_insert_with(|| format!("handoff wave fanout failed: {e}"));
                }
                self.try_activate_prepared_decode(req_id);
            }
        }
    }

    fn try_activate_prepared_decode(&mut self, req_id: ReqId) {
        let action = {
            let Some(prep) = self.prepared_decodes.get(&req_id) else {
                return;
            };
            if prep.cancelled {
                if !prep.prefix_load_done || prep.in_flight_wave_fanouts > 0 {
                    return;
                }
                Some(Err("cancelled".to_string()))
            } else if prep.load_failed {
                if !prep.prefix_load_done || prep.in_flight_wave_fanouts > 0 {
                    return;
                }
                Some(Err(prep.fail_error.clone().unwrap_or_else(|| {
                    "prepared decode prefix load failed".to_string()
                })))
            } else if let Some(ref commit) = prep.commit {
                if !commit.ok {
                    if !prep.prefix_load_done || prep.in_flight_wave_fanouts > 0 {
                        return;
                    }
                    let err = commit
                        .error
                        .clone()
                        .unwrap_or_else(|| "prefill handoff failed".to_string());
                    Some(Err(err))
                } else if prep.prefix_load_done
                    && prep.pending_shared_tickets.is_empty()
                    && !self.pending_decode_builds.contains_key(&req_id)
                {
                    Some(Ok(()))
                } else {
                    None
                }
            } else {
                None
            }
        };

        let Some(action) = action else {
            return;
        };
        // A successful commit fences every remote writer. Reuse the drained
        // prefix ticket gate so cancellation and timeouts also fence local DMA.
        let mut action = action;
        if action.is_ok()
            && self
                .prepared_decodes
                .get(&req_id)
                .is_some_and(|p| !p.striped_kinds.is_empty())
        {
            let ticket = self.alloc_mover_ticket();
            let prep = self.prepared_decodes.get_mut(&req_id).expect("prepared");
            let end = prep.commit.as_ref().expect("committed").sealed_pages;
            let mut pages = Vec::new();
            let expected = self.replicas.get(&prep.replica_id).map(|managed| {
                prep.job.tokens.len() / managed.replica.capabilities().page_tokens.max(1) as usize
            });
            if expected != Some(end as usize) || end < prep.matched_pages {
                action = Err("invalid striped handoff page count".into());
            }
            for kind in std::mem::take(&mut prep.striped_kinds) {
                let Some((_, table)) = prep
                    .page_tables
                    .iter()
                    .find(|(k, _)| *k == kind)
                    .filter(|(_, table)| end as usize <= table.len())
                else {
                    action = Err("incomplete striped handoff table".into());
                    break;
                };
                for i in prep.matched_pages..end {
                    if !prep.fanned_pages.contains(&i) {
                        pages.push((i, to_engine_slot(table[i as usize])));
                    }
                }
            }
            if action.is_ok() && !pages.is_empty() {
                self.frontier_queues.record_direct_mandatory_start();
                match self
                    .layouts
                    .plan_fanout(&pages)
                    .and_then(|plan| self.mover.submit_plan(ticket, plan, Priority::Expedited))
                {
                    Ok(false) => {
                        prep.prefix_load_done = false;
                        let owner = prep.replica_id;
                        self.track_move(
                            ticket,
                            MoveKind::DecodePrefix {
                                req_id,
                                ticket: None,
                                fanout: true,
                            },
                            Some(owner),
                        );
                        return;
                    }
                    Ok(true) => self.frontier_queues.complete_mandatory(),
                    Err(e) => {
                        self.frontier_queues.abort_mandatory();
                        action = Err(format!("handoff fanout failed: {e}"));
                    }
                }
            }
        }
        if let Some(prep) = self.prepared_decodes.get_mut(&req_id)
            && prep.in_flight_wave_fanouts > 0
        {
            if let Err(err) = action {
                prep.load_failed = true;
                prep.fail_error.get_or_insert(err);
            }
            return;
        }
        let Some(mut prep) = self.prepared_decodes.remove(&req_id) else {
            return;
        };

        if let Some(at) = prep.shared_deadline {
            self.shared_deadlines.remove(&(at, req_id));
        }
        // Retire a successful commit too. A relay arriving after decode
        // completion must not become an orphan waiting for another prepare.
        self.retire_preparation(req_id, prep.lease);
        let action = action.and_then(|()| prep.install_span_lengths());
        if let Err(err) = action {
            if let Some(managed) = self.replicas.get_mut(&prep.replica_id) {
                managed.replica.cancel_precompile_constraint(req_id.0);
            }
            let event = self
                .event("node.preparation_ended")
                .req(req_id.0)
                .num("lease", prep.lease.0)
                .num("replica", prep.replica_id.0.into())
                .duration("duration_us", prep.received_at.elapsed());
            if prep.cancelled && !prep.load_failed {
                event.label("outcome", "cancelled").emit();
            } else {
                event
                    .label("error_stage", "handoff")
                    .label(
                        "error_code",
                        if prep.load_failed {
                            "prefix_load_failed"
                        } else {
                            "commit_failed"
                        },
                    )
                    .warn()
                    .emit();
            }
            if let Some(pending) = self.pending_decode_builds.remove(&req_id) {
                pending.cancelled.store(true, Ordering::Release);
                pending.deferred.abort();
            }
            prep.deferred.abort();
            if let Some(slot) = self.streams.get(req_id.0) {
                let _ = slot.abort();
            }
            self.outbound_streams.remove(&req_id);
            if prep.cancelled && !prep.load_failed {
                // An ordinary lease failure may have already opened a stream.
                // Only a cancelled, unactivated preparation can prove otherwise.
                self.enqueue_ctrl(OutboundCtrl::PreparationCancelled(req_id, prep.lease));
            } else {
                self.send_finish_lease(req_id, prep.lease, Some(err));
            }
            return;
        }

        let Some(commit) = prep.commit else {
            return;
        };
        let replica_id = prep.replica_id;
        let lease = prep.lease;

        let output_prefix = OutputPrefix::for_job(&prep.job, prep.continuation);
        let req = execution_request(&mut prep.job, prep.deferred.clone());

        let first_token_logprob = commit
            .first_token_logprob
            .as_deref()
            .and_then(|raw| keel_engine_protocol::StdScoresRes::decode(raw).ok())
            .and_then(|v| v.entries.into_iter().next())
            .map(|s| keel_engine::planning::TokenLogprob {
                logprob: s.chosen_logprob,
                top_logprobs: s.top_scores,
            });

        // P has already pushed all newly computed prompt KV, tail, and Handoff state directly into
        // D's GPU workspace, and any cached prefix loads completed via KvMover above.
        let admit = ExternalAdmit {
            restore_pos: None,
            restore_plan: None,
            lease: EngineLeaseId(lease.0),
            matched_pages: commit.sealed_pages.max(prep.matched_pages),
            page_tables: convert_page_tables(&prep.page_tables),
            boundary_slots: convert_kind_slots(&prep.boundary_slots),
            private_slots: convert_kind_slots(&prep.private_slots),
            loads: Vec::new(),
            handoff_loads: Vec::new(),
            load_ticket: None,
            shared_tickets: Vec::new(),
            first_token: Some(commit.first_token),
            first_token_logprob,
            snapshots: None,
        };

        let submit_res = match self.replicas.get_mut(&replica_id) {
            Some(managed) => managed.replica.submit_admitted_with_frontier(
                req,
                &mut prep.job,
                false,
                admit,
                Vec::new(),
                prep.frontier_capture,
            ),
            None => Err(ReplicaError::Invalid("unknown decode replica")),
        };
        if let Err(e) = submit_res {
            if let Some(managed) = self.replicas.get_mut(&replica_id) {
                managed.replica.cancel_precompile_constraint(req_id.0);
            }
            if let Some(pending) = self.pending_decode_builds.remove(&req_id) {
                pending.cancelled.store(true, Ordering::Release);
                pending.deferred.abort();
            }
            prep.deferred.abort();
            if let Some(slot) = self.streams.get(req_id.0) {
                let _ = slot.abort();
            }
            let unopened = self
                .outbound_streams
                .remove(&req_id)
                .is_some_and(|stream| stream.tx.is_none() && !stream.closed);
            self.decode_failure(req_id, lease, observe::failure_code(&e));
            // The producer committed and all input copies settled, but the
            // runtime declined admission. No output may escape this attempt.
            if unopened && matches!(e, ReplicaError::Draining | ReplicaError::Busy(_)) {
                self.streams.retire(req_id.0);
                self.lease_seals.remove(&lease);
                self.enqueue_ctrl(OutboundCtrl::PreparationCancelled(req_id, lease));
            } else {
                self.send_finish_lease(req_id, lease, Some(e.to_string()));
            }
            return;
        }

        self.active_decodes.insert(
            req_id,
            ActiveDecode {
                output_prefix,
                replica_id,
                lease,
                backpressure_aborted: false,
                handoff_pull_started: None,
            },
        );
        if keel_observability::progress(req_id.0) {
            self.event("node.decode_activated")
                .req(req_id.0)
                .num("lease", lease.0)
                .num("replica", replica_id.0.into())
                .num("prefill_lease", prep.source_lease.0)
                .duration("preparation_us", prep.received_at.elapsed())
                .label("stage", "decode")
                .emit();
        }
        self.enqueue_ctrl(OutboundCtrl::Runtime(keel_router::wire::ReplicaReport {
            replica: replica_id,
            event: keel_router::wire::RuntimeReport::Activated {
                req: req_id,
                transfer: commit.transfer(),
                manifest: commit.manifest(prep.source_lease),
            },
        }));
    }

    fn on_start_decode(&mut self, cmd: StartDecodeCmd, imported: Result<(), CatalogError>) {
        let req_id = cmd.job.req_id;
        let replica_id = cmd.replica_id;
        let lease = cmd.lease;
        let load_ticket = cmd.load_ticket;

        if !self.replicas.get(&replica_id).is_some_and(|rep| {
            rep.accepting()
                && !rep.draining
                && rep.role_generation == cmd.role_generation
                && rep.role.can_decode()
        }) {
            self.decode_failure(req_id, lease, "replica_not_found");
            self.fail_decode_admission(
                req_id,
                lease,
                load_ticket,
                format!("unknown decode replica {replica_id:?}"),
            );
            return;
        }
        if let Err(e) = imported {
            self.decode_failure(req_id, lease, "region_import_failed");
            self.fail_decode_admission(
                req_id,
                lease,
                load_ticket,
                format!("import remote regions failed: {e}"),
            );
            return;
        }

        let first_token_logprob = cmd
            .handoff
            .first_token_logprob
            .as_deref()
            .and_then(|raw| keel_engine_protocol::StdScoresRes::decode(raw).ok())
            .and_then(|v| v.entries.into_iter().next())
            .map(|s| keel_engine::planning::TokenLogprob {
                logprob: s.chosen_logprob,
                top_logprobs: s.top_scores,
            });

        let admit = ExternalAdmit {
            restore_pos: None,
            restore_plan: None,
            lease: EngineLeaseId(lease.0),
            // Full private copies are protected inputs, even though they are
            // deliberately excluded from the canonical directory.
            matched_pages: cmd.handoff_loads.iter().fold(
                cmd.handoff.sealed_pages,
                |depth, copy| match copy.anchor {
                    LogicalAnchor::Page { index } => depth.max(index.saturating_add(1)),
                    _ => depth,
                },
            ),
            page_tables: convert_page_tables(&cmd.page_tables),
            boundary_slots: convert_kind_slots(&cmd.boundary_slots),
            private_slots: convert_kind_slots(&cmd.private_slots),
            loads: convert_slot_copies(&cmd.loads),
            handoff_loads: convert_slot_copies(&cmd.handoff_loads),
            load_ticket: load_ticket.map(|t| EngineTicketId(t.0)),
            shared_tickets: cmd
                .shared_tickets
                .into_iter()
                .map(|t| EngineTicketId(t.0))
                .collect(),
            first_token: Some(cmd.handoff.first_token),
            first_token_logprob,
            snapshots: None,
        };

        self.submit_generation_with_frontier(
            replica_id,
            cmd.job,
            cmd.handoff.prompt_usage,
            admit,
            None,
            (Vec::new(), cmd.frontier_capture),
        );
    }

    fn submit_generation_with_frontier(
        &mut self,
        replica_id: ReplicaId,
        mut job: PreprocessedJob,
        usage: PromptUsage,
        admit: ExternalAdmit,
        directive: Option<PrefillRequestDirective>,
        frontier: (Vec<LogicalCopy>, bool),
    ) {
        let (optional_frontier_loads, frontier_capture) = frontier;
        let req_id = job.req_id;
        let lease = RouterLeaseId(admit.lease.0);
        let load_ticket = admit.load_ticket.map(|t| RouterTicketId(t.0));
        // Initiate direct peer dial to Gateway early so the link handshake overlaps with
        // background StreamInit construction and KV transfer.
        self.ensure_peer_dialed(&job.ingress.proc_name, job.ingress.link_addr.as_deref());

        // Start Fabric KV DMA via `Replica::submit_admitted` immediately in parallel with
        // asynchronous `StreamInit` construction on `keel-multithread` so KV fetch overlaps with
        // parser/schema compilation.
        if let Some(prev) = self.pending_decode_builds.remove(&req_id) {
            prev.cancelled.store(true, Ordering::Release);
            prev.deferred.abort();
        }

        let deferred = Arc::new(DeferredDecodeOutput::new(
            self.config.stream_config.max_retries,
            &job.sampling,
        ));

        let output_prefix = OutputPrefix::for_job(&job, usage.continuation);
        let req = execution_request(&mut job, deferred.clone());

        let has_handoff_pull = !admit.handoff_loads.is_empty();
        let submit_res = self
            .replicas
            .get_mut(&replica_id)
            .expect("checked replica")
            .replica
            .submit_admitted_with_frontier(
                req,
                &mut job,
                false,
                admit,
                optional_frontier_loads,
                frontier_capture,
            );
        if let Err(e) = submit_res {
            deferred.abort();
            self.decode_failure(req_id, lease, observe::failure_code(&e));
            self.fail_decode_admission(req_id, lease, load_ticket, e.to_string());
            return;
        }
        let handoff_pull_started = if has_handoff_pull {
            self.frontier_queues.record_direct_mandatory_start();
            Some(Instant::now())
        } else {
            None
        };

        if let Some(hint) = directive {
            let replica = &mut self
                .replicas
                .get_mut(&replica_id)
                .expect("checked replica")
                .replica;
            replica.set_prefill_directive(req_id.0, hint);
            self.hybrid_prefills.insert(req_id, (replica_id, lease));
        }
        self.active_decodes.insert(
            req_id,
            ActiveDecode {
                output_prefix,
                replica_id,
                lease,
                backpressure_aborted: false,
                handoff_pull_started,
            },
        );
        self.launch_stream(replica_id, &mut job, usage, deferred);
    }

    fn launch_stream(
        &mut self,
        replica_id: ReplicaId,
        job: &mut PreprocessedJob,
        usage: PromptUsage,
        deferred: Arc<DeferredDecodeOutput>,
    ) {
        let req_id = job.req_id;
        let model_id = job.model_id.clone();
        let output_init = std::mem::take(&mut job.output_init);
        let stop_strings = std::mem::take(&mut job.stop_strings);

        let target = ResponseTarget {
            req_id: req_id.0,
            model: std::mem::take(&mut job.model_id),
            envelope: job.envelope.clone(),
            stream: job.stream,
            include_usage: job.include_usage,
            prompt_usage: ResponsePromptUsage {
                prompt_tokens: if usage.prompt_tokens == 0 {
                    job.tokens.len() as u32
                } else {
                    usage.prompt_tokens
                },
                cached_tokens: usage.cached_tokens,
            },
            created_at: None,
        };
        let sink = Arc::new(EncodingChunkSink::new(target, self.chunk_queue.clone()));
        self.streams.retire(req_id.0);
        self.outbound_streams.insert(
            req_id,
            OutboundStream {
                factory: None,
                delivery: Default::default(),
                req_id,
                replica_id,
                ingress: job.ingress.clone(),
                encoder: sink.clone(),
                tx: None,
                pending_frames: VecDeque::new(),
                pending_bytes: 0,
                open_deadline: None,
                closed: false,
            },
        );

        let cancelled = Arc::new(AtomicBool::new(false));
        let cancelled_bg = cancelled.clone();
        let factory = self.output_factory.clone();
        let queue = self.ready_decode_builds.clone();
        let group = self.pool.group(&self.stream_lane);
        let retryable = deferred.waits_for_feedback();
        let streaming = job.stream;
        let task = group.spawn(move || {
            if cancelled_bg.load(Ordering::Acquire) {
                return;
            }
            let result = match catch_unwind(AssertUnwindSafe(|| {
                factory.build_stream_for_delivery(
                    &model_id,
                    &output_init,
                    stop_strings,
                    retryable,
                    streaming,
                )
            })) {
                Ok(res) => res,
                Err(_) => Err("output factory build_stream panicked".into()),
            };
            if !cancelled_bg.load(Ordering::Acquire) {
                queue.push(BuiltDecodeStream {
                    factory: Some((model_id, output_init)),
                    req_id,
                    cancelled: cancelled_bg.clone(),
                    result,
                });
            }
        });

        self.pending_decode_builds.insert(
            req_id,
            PendingDecodeBuild {
                replica_id,
                tier: job.tier.clone(),
                sink,
                deferred,
                cancelled,
                _task: task,
            },
        );
    }

    fn effective_stream_config(&self, tier: &str, max_retries: u8) -> keel_stream::StreamConfig {
        let mut cfg = self.config.stream_config;
        if self.config.tier_aware_stream {
            let tier_cfg = self
                .config
                .tier_stream_configs
                .get(tier)
                .copied()
                .unwrap_or_else(|| keel_stream::StreamConfig::for_tier(tier));
            if !self.stream_min_tokens_overridden {
                cfg.min_tokens = tier_cfg.min_tokens;
            }
            if !self.stream_flush_overridden {
                cfg.flush = tier_cfg.flush;
            }
        }
        cfg.max_retries = max_retries;
        cfg
    }

    fn finish_start_decode(
        &mut self,
        req_id: ReqId,
        pending: PendingDecodeBuild,
        stream_init: Result<StreamInit, String>,
    ) {
        let stream_init = match stream_init {
            Ok(init) => init,
            Err(err) => {
                pending.deferred.abort();
                self.native.cancel(req_id, None);
                self.event("node.stream_init_failed")
                    .req(req_id.0)
                    .num("replica", pending.replica_id.0.into())
                    .label("error_stage", "output_parse")
                    .label("error_code", "stream_init_failed")
                    .error()
                    .emit();
                // A preparation can be recalled while reads drain. Only the
                // router may decide whether this failure ends the request.
                if let Some(prep) = self.prepared_decodes.get_mut(&req_id) {
                    self.outbound_streams.remove(&req_id);
                    prep.load_failed = true;
                    prep.fail_error = Some(err);
                    self.try_activate_prepared_decode(req_id);
                    return;
                }
                let api_err = ApiError::internal("stream_init_failed", err.clone());
                if let Some(outbound) = self.outbound_streams.get(&req_id) {
                    outbound.encoder.fail(req_id, &api_err);
                }
                if let Some(dec) = self.active_decodes.get(&req_id) {
                    if let Some(managed) = self.replicas.get_mut(&dec.replica_id) {
                        // Keep the lease fenced until old GPU writes have drained.
                        managed.replica.cancel(req_id.0);
                    } else if let Some(dec) = self.active_decodes.remove(&req_id) {
                        self.send_finish_lease(req_id, dec.lease, Some(err));
                    }
                }
                return;
            }
        };

        if !self.outbound_streams.contains_key(&req_id) {
            pending.deferred.abort();
            return;
        }

        let stream_cfg =
            self.effective_stream_config(pending.tier.as_str(), pending.deferred.retries);
        let slot = self
            .streams
            .admit(req_id.0, stream_init, stream_cfg, pending.sink);
        pending.deferred.attach(slot);
        self.try_activate_prepared_decode(req_id);
    }

    fn on_update_replica_sched_params(&mut self, cmd: UpdateReplicaSchedParamsCmd) {
        if let Some(managed) = self.replicas.get_mut(&cmd.replica_id) {
            if let Some(cfg) = cmd.prefill_assembly {
                managed.assembly = Some(cfg);
                managed.replica.set_prefill_assembly_config(cfg);
            }
            if let Some(enabled) = cmd.prefill_share_barrier {
                managed.prefill_share_barrier = enabled;
                managed.replica.set_prefill_share_barrier(enabled);
            }
        }
    }

    fn on_reclaim_move(&mut self, cmd: ReclaimMoveCmd, imported: Result<(), CatalogError>) {
        if self.drain.cache_closed() || imported.is_err() {
            self.send_reclaim_done(cmd.ticket, false);
            return;
        }
        let pairs = convert_slot_copies(&cmd.copies);
        let local_tid = self.alloc_mover_ticket();
        match self.mover.submit(local_tid, &pairs, Priority::Background) {
            Ok(true) => self.send_reclaim_done(cmd.ticket, true),
            Ok(false) => {
                let owner = self.replicas.iter().find_map(|(&rid, managed)| {
                    let pool = managed.replica.kv_pool();
                    (pool.segmented()
                        && pairs.iter().any(|pair| {
                            pair.src.index >= pool.base_every_page_slots()
                                && pool.layout_regions().contains(&pair.src.region)
                        }))
                    .then_some(rid)
                });
                self.track_move(local_tid, MoveKind::Reclaim { ticket: cmd.ticket }, owner);
            }
            Err(_) => self.send_reclaim_done(cmd.ticket, false),
        }
    }

    fn on_offload_handoff(&mut self, cmd: OffloadHandoffCmd, imported: Result<(), CatalogError>) {
        if self.drain.cache_closed() || imported.is_err() {
            self.send_handoff_offloaded(cmd.req_id, cmd.ticket, false);
            return;
        }
        let pairs = convert_slot_copies(&cmd.copies);
        let local_tid = self.alloc_mover_ticket();
        self.frontier_queues.record_direct_mandatory_start();
        match self.mover.submit(local_tid, &pairs, Priority::Expedited) {
            Ok(true) => {
                self.frontier_queues.complete_mandatory();
                self.send_handoff_offloaded(cmd.req_id, cmd.ticket, true);
            }
            Ok(false) => {
                let owner = self.replicas.iter().find_map(|(&rid, rep)| {
                    let regions = rep.replica.kv_pool().layout_regions();
                    pairs
                        .iter()
                        .any(|copy| regions.contains(&copy.src.region))
                        .then_some(rid)
                });
                self.track_move(
                    local_tid,
                    MoveKind::Offload {
                        req_id: cmd.req_id,
                        ticket: cmd.ticket,
                    },
                    owner,
                );
            }
            Err(_) => {
                self.frontier_queues.abort_mandatory();
                self.send_handoff_offloaded(cmd.req_id, cmd.ticket, false);
            }
        }
    }

    fn on_shared_load_done(&mut self, msg: SharedLoadDoneMsg) {
        self.imports.shared_done(&msg);
        if let Some(managed) = self.replicas.get_mut(&msg.replica_id) {
            managed
                .replica
                .notify_shared_load(EngineTicketId(msg.ticket.0), msg.ok);
        }
        let mut ready_prepared = Vec::new();
        for (&req_id, prep) in self.prepared_decodes.iter_mut() {
            if prep.replica_id == msg.replica_id && prep.pending_shared_tickets.remove(&msg.ticket)
            {
                if !msg.ok {
                    prep.load_failed = true;
                    prep.fail_error
                        .get_or_insert_with(|| "prepared decode shared prefix load failed".into());
                }
                if (prep.pending_shared_tickets.is_empty() || prep.load_failed)
                    && let Some(at) = prep.shared_deadline.take()
                {
                    self.shared_deadlines.remove(&(at, req_id));
                }
                ready_prepared.push(req_id);
            }
        }
        for req_id in ready_prepared {
            self.try_activate_prepared_decode(req_id);
        }
    }

    // A failed copy normally frees its destination. Unconfirmed DMA must
    // enter the router's node-loss fence before any such acknowledgement.
    fn fence_kv_access(&mut self) {
        if self.kv_fence == KvFence::Open {
            self.kv_fence = KvFence::Reporting;
            self.event("node.kv_fenced")
                .label("error_code", "unconfirmed_dma")
                .error()
                .emit();
            self.node_draining = true;
            if let Some(close) = &self.preprocess_drain {
                close(true, true);
            }
            self.registration_error = None;
            if !matches!(
                self.lifecycle_signal,
                Some(NodeLifecycleSignal::Shutdown { .. })
            ) {
                self.lifecycle_signal = None;
            }
            self.needs_reregister = false;
            self.reregister_retry_after = None;
            if let Some((call, _)) = self.register_call.take() {
                self.endpoint.cancel(call);
            }
            self.mover.cancel_all();
            self.clear_inflight_state();
            for managed in self.replicas.values_mut() {
                managed.healthy = false;
                managed.draining = true;
                managed.replica.drain();
            }
        }
        if self.kv_fence == KvFence::Closed {
            return;
        }
        if let Some(id) = self.node_id {
            let target = self.config.router_addr;
            let result = self.endpoint.send_notify(
                target,
                &keel_router::wire::KV_ACCESS_LOST,
                (id, self.config.incarnation),
                SendOpts {
                    prio: Prio::Urgent,
                    flush: Flush::Now,
                },
            );
            if let Err(error) = result {
                if target.peer != Peer::LOCAL {
                    self.link.close_session(target.peer);
                } else if matches!(error, keel_link::Error::Full) {
                    // The colocated router has no socket whose loss can
                    // fence the registration. Retry on the next wakeup.
                    return;
                }
            }
        }
        self.kv_fence = KvFence::Closed;
        // A managed rehandshake would tear down the very registrations
        // which may still be in use. Keep them until explicit shutdown.
        if !self.is_managed_mode() {
            self.record_lifecycle_signal(NodeLifecycleSignal::Fenced {
                reason: "transport could not confirm completion of KV accesses".into(),
            });
        }
    }

    /// Unconfirmed device or remote access permanently fenced this workload.
    pub fn kv_access_lost(&self) -> bool {
        self.kv_fence != KvFence::Open || self.mover.access_lost()
    }

    pub(crate) fn terminate_fenced_worker(&self, exit_on_kv_loss: bool) -> bool {
        // A full local mailbox still needs the reactor to retry KV_ACCESS_LOST.
        exit_on_kv_loss && self.kv_fence == KvFence::Closed && self.lifecycle_signal.is_none()
    }

    fn is_managed_mode(&self) -> bool {
        self.config.node_id.is_some() || self.config.incarnation != IncarnationId(0)
    }

    fn record_lifecycle_signal(&mut self, next: NodeLifecycleSignal) {
        let should_replace = self
            .lifecycle_signal
            .as_ref()
            .is_none_or(|cur| next.priority() >= cur.priority());
        if should_replace {
            self.lifecycle_signal = Some(next);
        }
    }

    fn on_region_failed(&mut self, msg: RegionFailedMsg) {
        self.imports.invalidate(&msg);
        let rids: Vec<EngineRegionId> = msg.regions.iter().map(|r| EngineRegionId(r.0)).collect();
        self.mover.cancel_regions(&rids);
        self.catalog.remove_regions(&rids);
        if let Some((incarnation, generation)) = msg.retired_through {
            self.catalog
                .retire_workload(msg.dead_node.0, incarnation, generation);
            self.imported_peers.remove(&msg.dead_node.0);
        }
    }

    fn on_cancel(&mut self, msg: CancelOnNodeMsg) {
        if self.defer_move_cancel(&msg) {
            return;
        }
        let mut event = self
            .event("node.cancel_received")
            .req(msg.req_id.0)
            .label("stage", "cancellation");
        if let Some(rid) = msg.replica_id {
            event = event.num("replica", rid.0.into());
        }
        event.emit();
        self.cancel_imports(&msg);
        self.cancel_elastic_writer(msg.req_id, msg.replica_id);
        self.cancel_request_moves(msg.req_id, msg.replica_id);
        self.native.cancel(msg.req_id, msg.replica_id);
        // A private engine can retire before its asynchronous parser or
        // outbound stream. Match the response owner independently of execution.
        if let Some(rid) = self.outbound_streams.get(&msg.req_id).map(|s| s.replica_id)
            && self.native.contains(rid)
            && msg.replica_id.is_none_or(|id| id == rid)
        {
            self.streams.retire(msg.req_id.0);
        }
        let (targets_prefill, targets_decode) = match msg.replica_id {
            None => (true, true),
            Some(rid) => match self.replicas.get(&rid).map(|m| m.role) {
                Some(ReplicaRole::Hybrid) => {
                    // One Hybrid replica can host both sides of distinct
                    // requests. Cancel the phase owning this request only.
                    let generating = self
                        .active_decodes
                        .get(&msg.req_id)
                        .is_some_and(|d| d.replica_id == rid)
                        || self
                            .prepared_decodes
                            .get(&msg.req_id)
                            .is_some_and(|d| d.replica_id == rid)
                        || self
                            .outbound_streams
                            .get(&msg.req_id)
                            .is_some_and(|s| s.replica_id == rid);
                    (!generating, generating)
                }
                Some(ReplicaRole::Prefill) => (true, false),
                Some(ReplicaRole::Decode) => (false, true),
                None => (false, self.native.contains(rid)),
            },
        };

        let mut cancelled_any_replica = false;

        if targets_prefill {
            if self
                .vision
                .get(&msg.req_id)
                .is_some_and(|v| msg.replica_id.is_none_or(|id| id == v.replica))
            {
                self.release_vision(msg.req_id);
            }
            let media_replica = self
                .pending_media_retries
                .get(&msg.req_id)
                .map(|p| p.cmd.replica_id)
                .or_else(|| {
                    self.pending_media_decodes
                        .get(&msg.req_id)
                        .map(|p| p.cmd.replica_id)
                });
            if media_replica.is_some_and(|rid| msg.replica_id.is_none_or(|id| id == rid)) {
                self.cancel_pending_media_for_req(msg.req_id);
            }

            if self
                .pending_bind_targets
                .get(&msg.req_id)
                .is_some_and(|b| msg.replica_id.is_none_or(|rid| rid == b.replica_id))
            {
                self.pending_bind_targets.remove(&msg.req_id);
            }

            if let Some(prefill) = self.active_prefills.get_mut(&msg.req_id)
                && msg.replica_id.is_none_or(|rid| rid == prefill.replica_id)
            {
                let prefill_rid = prefill.replica_id;
                let is_bound = if let Some(bound) = prefill.bound.as_mut() {
                    bound.cancelled = true;
                    true
                } else {
                    false
                };
                if let Some(managed) = self.replicas.get_mut(&prefill_rid) {
                    managed.replica.cancel(msg.req_id.0);
                } else if is_bound && let Some(prefill) = self.active_prefills.get_mut(&msg.req_id)
                {
                    prefill.replica_done = true;
                }
                if is_bound {
                    self.maybe_complete_bound_prefill(msg.req_id);
                }
                cancelled_any_replica = true;
            } else if let Some(rid) = msg.replica_id
                && let Some(managed) = self.replicas.get_mut(&rid)
            {
                managed.replica.cancel(msg.req_id.0);
                cancelled_any_replica = true;
            }
        }

        if targets_decode {
            if self
                .outbound_streams
                .get(&msg.req_id)
                .is_some_and(|s| msg.replica_id.is_none_or(|rid| rid == s.replica_id))
            {
                // Dropping an open StreamTx aborts the response stream cleanly.
                self.outbound_streams.remove(&msg.req_id);
            }
            if self
                .pending_handoff_commits
                .get(&msg.req_id)
                .is_some_and(|(m, _)| msg.replica_id.is_none_or(|rid| rid == m.replica_id))
            {
                let (commit, _) = self.pending_handoff_commits.remove(&msg.req_id).unwrap();
                self.retire_preparation(msg.req_id, commit.decode_lease);
            }
            if self
                .pending_decode_builds
                .get(&msg.req_id)
                .is_some_and(|p| msg.replica_id.is_none_or(|rid| rid == p.replica_id))
                && let Some(pending) = self.pending_decode_builds.remove(&msg.req_id)
            {
                pending.cancelled.store(true, Ordering::Release);
                pending.deferred.abort();
            }

            if let Some(prep) = self.prepared_decodes.get_mut(&msg.req_id)
                && msg.replica_id.is_none_or(|rid| rid == prep.replica_id)
            {
                prep.cancelled = true;
                prep.deferred.abort();
                if prep.commit.is_none() {
                    // A recalled reservation has no output authority. Its
                    // parser must never emit an abort into a future attempt.
                    self.streams.retire(msg.req_id.0);
                    self.outbound_streams.remove(&msg.req_id);
                } else if let Some(slot) = self.streams.get(msg.req_id.0) {
                    let _ = slot.abort();
                }
                self.try_activate_prepared_decode(msg.req_id);
                cancelled_any_replica = true;
            } else if let Some(dec) = self.active_decodes.get(&msg.req_id)
                && msg.replica_id.is_none_or(|rid| rid == dec.replica_id)
            {
                let decode_rid = dec.replica_id;
                if let Some(slot) = self.streams.get(msg.req_id.0) {
                    let _ = slot.abort();
                }
                if let Some(managed) = self.replicas.get_mut(&decode_rid) {
                    managed.replica.cancel(msg.req_id.0);
                }
                cancelled_any_replica = true;
            } else if let Some(rid) = msg.replica_id
                && let Some(managed) = self.replicas.get_mut(&rid)
            {
                managed.replica.cancel(msg.req_id.0);
                cancelled_any_replica = true;
            }
        }

        if msg.replica_id.is_none() && !cancelled_any_replica {
            for managed in self.replicas.values_mut() {
                managed.replica.cancel(msg.req_id.0);
            }
        }
    }

    fn abort_pending_bind(
        &mut self,
        req_id: ReqId,
        prefill_lease: RouterLeaseId,
        bind: BindDecodeTargetCmd,
        error: String,
    ) {
        let commit = HandoffCommitMsg {
            span_lengths: Vec::new(),
            req_id,
            decode_lease: bind.decode_lease,
            replica_id: bind.decode_replica,
            first_token: 0,
            first_token_logprob: None,
            sealed_pages: 0,
            prompt_usage: PromptUsage::default(),
            ok: false,
            error: Some(error.clone()),
        };
        let handoff_sent = PrefillHandoffSentMsg {
            manifest: commit.manifest(prefill_lease),
            req_id,
            prefill_lease,
            decode_lease: bind.decode_lease,
            sealed: Vec::new(),
            sealed_pages: 0,
            ok: false,
            error: Some(error),
            relay_commit: None,
        };
        self.send_handoff_commit(bind.decode_proc, bind.decode_ep, commit, handoff_sent);
    }

    fn on_grow_lease_reply(
        &mut self,
        replica_id: ReplicaId,
        request: GrowLeaseReq,
        result: Result<keel_link::ReplyBody, keel_link::Error>,
    ) {
        let GrowLeaseReq { req_id, lease, .. } = request;
        // A retry can reuse the request and replica while the first RPC is in flight.
        let current = self
            .active_decodes
            .get(&req_id)
            .is_some_and(|d| d.replica_id == replica_id && d.lease == lease)
            || self
                .active_prefills
                .get(&req_id)
                .is_some_and(|p| p.replica_id == replica_id && p.lease == lease);
        let result = result.and_then(|body| body.take(&GROW_LEASE));
        if let Some(total) =
            self.grow_exhaustion
                .record(lease, result.as_ref().ok(), Instant::now())
        {
            self.event("node.grow_lease_exhausted")
                .req(req_id.0)
                .num("replica", replica_id.0.into())
                .num("lease", lease.0)
                .num("first_page", request.first_page.into())
                .num("requested_pages", request.additional_pages.into())
                .num("exhausted_total", total)
                .flag("current", current)
                .warn()
                .emit();
        }
        if !current {
            return;
        }
        let Some(managed) = self.replicas.get_mut(&replica_id) else {
            return;
        };
        match result {
            Ok(reply) => {
                if !reply.exhausted
                    && !reply.granted.is_empty()
                    && let Some(prefill) = self
                        .active_prefills
                        .get_mut(&req_id)
                        .filter(|p| p.replica_id == replica_id && p.lease == lease)
                {
                    for (kind, slots) in &reply.granted {
                        if let Some((_, table)) =
                            prefill.page_tables.iter_mut().find(|(k, _)| k == kind)
                        {
                            table.extend_from_slice(slots);
                        } else {
                            prefill.page_tables.push((*kind, slots.clone()));
                        }
                    }
                }
                let granted = convert_page_tables(&reply.granted);
                managed
                    .replica
                    .apply_grow(req_id.0, granted, reply.exhausted);
            }
            Err(_) => {
                managed.replica.grow_rpc_failed(req_id.0);
                self.event("node.grow_lease_rpc_failed")
                    .req(req_id.0)
                    .num("replica", replica_id.0.into())
                    .num("lease", lease.0)
                    .label("stage", "reply")
                    .warn()
                    .emit();
            }
        }
    }

    // -----------------------------------------------------------------------
    // KvMover Completions
    // -----------------------------------------------------------------------

    fn alloc_mover_ticket(&mut self) -> u64 {
        let tid = self.next_mover_ticket;
        self.next_mover_ticket = self.next_mover_ticket.wrapping_add(1).max(1);
        tid
    }

    fn handle_move_done(&mut self, local_tid: u64, status: keel_transport::Status) {
        let Some(moves::PendingMove {
            kind,
            start,
            deadline,
            owner,
            expired,
            bytes,
        }) = self.pending_moves.remove(&local_tid)
        else {
            return;
        };
        if let Some(at) = deadline {
            self.move_deadlines.remove(&(at, local_tid));
        }
        let resume = if expired && let Some(rep) = owner.and_then(|id| self.replicas.get_mut(&id)) {
            rep.stalled_moves -= 1;
            rep.stalled_moves == 0
        } else {
            false
        };
        let ok = status == keel_transport::Status::Ok && !expired;
        let cancelled = status == keel_transport::Status::Cancelled && !expired;
        let outcome = if ok {
            observe::MoveOutcome::Ok
        } else if cancelled {
            observe::MoveOutcome::Cancelled
        } else {
            observe::MoveOutcome::Failed
        };
        self.observe_move(&kind, local_tid, start.elapsed(), outcome, bytes);
        match kind {
            MoveKind::Reclaim { ticket } => self.send_reclaim_done(ticket, ok),
            MoveKind::Offload { req_id, ticket } => {
                if ok {
                    self.frontier_queues
                        .complete_mandatory_with_wait(start.elapsed().as_micros() as u64);
                } else {
                    self.frontier_queues.abort_mandatory();
                }
                self.send_handoff_offloaded(req_id, ticket, ok);
            }
            MoveKind::PreTransfer { req_id, wave } => {
                if ok {
                    self.frontier_queues
                        .complete_mandatory_with_wait(start.elapsed().as_micros() as u64);
                } else {
                    self.frontier_queues.abort_mandatory();
                }
                let mut cancel_replica: Option<ReplicaId> = None;
                let mut notify_wave = None;
                if let Some(prefill) = self.active_prefills.get_mut(&req_id)
                    && let Some(bound) = prefill.bound.as_mut()
                {
                    bound.in_flight_push_tickets = bound.in_flight_push_tickets.saturating_sub(1);
                    if !ok {
                        bound.push_failed = true;
                        bound
                            .push_error
                            .get_or_insert_with(|| "p_push_kv_transfer_failed".into());
                        if !prefill.replica_done {
                            cancel_replica = Some(prefill.replica_id);
                        }
                    } else if let Some((start_page, end_page)) = wave
                        && !bound.striped_kinds.is_empty()
                        && !bound.cancelled
                        && !bound.push_failed
                    {
                        notify_wave = Some((start_page, end_page));
                    }
                }
                if let Some((start_page, end_page)) = notify_wave {
                    self.notify_pre_transfer_wave_done(req_id, start_page, end_page);
                }
                if let Some(rid) = cancel_replica {
                    if let Some(managed) = self.replicas.get_mut(&rid) {
                        managed.replica.cancel(req_id.0);
                    } else if let Some(prefill) = self.active_prefills.get_mut(&req_id) {
                        prefill.replica_done = true;
                    }
                }
                self.try_release_decode_target(req_id);
                self.maybe_complete_bound_prefill(req_id);
            }
            MoveKind::FinalDelta { req_id } => {
                if ok {
                    self.frontier_queues
                        .complete_mandatory_with_wait(start.elapsed().as_micros() as u64);
                } else {
                    self.frontier_queues.abort_mandatory();
                }
                let mut cancel_replica: Option<ReplicaId> = None;
                if let Some(prefill) = self.active_prefills.get_mut(&req_id)
                    && let Some(bound) = prefill.bound.as_mut()
                {
                    bound.in_flight_push_tickets = bound.in_flight_push_tickets.saturating_sub(1);
                    if !ok {
                        bound.push_failed = true;
                        bound
                            .push_error
                            .get_or_insert_with(|| "p_push_kv_transfer_failed".into());
                        if !prefill.replica_done {
                            cancel_replica = Some(prefill.replica_id);
                        }
                    }
                }
                if let Some(rid) = cancel_replica {
                    if let Some(managed) = self.replicas.get_mut(&rid) {
                        managed.replica.cancel(req_id.0);
                    } else if let Some(prefill) = self.active_prefills.get_mut(&req_id) {
                        prefill.replica_done = true;
                    }
                }
                self.maybe_complete_bound_prefill(req_id);
            }
            MoveKind::DecodeFanoutWave { req_id } => {
                if ok {
                    self.frontier_queues
                        .complete_mandatory_with_wait(start.elapsed().as_micros() as u64);
                } else {
                    self.frontier_queues.abort_mandatory();
                }
                if let Some(prep) = self.prepared_decodes.get_mut(&req_id) {
                    prep.in_flight_wave_fanouts = prep.in_flight_wave_fanouts.saturating_sub(1);
                    if !(ok || (cancelled && prep.cancelled)) {
                        prep.load_failed = true;
                        prep.fail_error
                            .get_or_insert_with(|| "prepared decode wave fanout failed".into());
                    }
                }
                self.try_activate_prepared_decode(req_id);
            }
            MoveKind::DecodePrefix {
                req_id,
                ticket,
                fanout,
            } => {
                if ok {
                    self.frontier_queues
                        .complete_mandatory_with_wait(start.elapsed().as_micros() as u64);
                } else {
                    self.frontier_queues.abort_mandatory();
                }
                if let Some(t) = ticket {
                    self.enqueue_ctrl(OutboundCtrl::KvLoaded(KvLoadedMsg {
                        req_id,
                        ticket: Some(t),
                        handoff: None,
                        ok,
                        error: (!ok).then(|| {
                            if cancelled {
                                "cancelled".into()
                            } else {
                                "prepared decode prefix transfer failed".into()
                            }
                        }),
                    }));
                }
                if let Some(prep) = self.prepared_decodes.get_mut(&req_id) {
                    prep.prefix_load_done = true;
                    if !(ok || (cancelled && prep.cancelled)) {
                        prep.load_failed = true;
                        let reason = if fanout {
                            "prepared decode fanout failed"
                        } else {
                            "prepared decode prefix transfer failed"
                        };
                        prep.fail_error.get_or_insert_with(|| reason.into());
                    }
                }
                self.try_activate_prepared_decode(req_id);
            }
            MoveKind::FrontierCapture {
                req_id,
                lease,
                domain,
                reservation,
                mut commit,
                required_sealed_depth,
            } => {
                self.frontier_queues.complete_optional();
                commit.writer_fenced = true;
                self.enqueue_ctrl(OutboundCtrl::FrontierWritten(FrontierWrittenMsg {
                    req_id,
                    lease,
                    domain,
                    reservation,
                    commit: ok.then_some(*commit),
                    required_sealed_depth,
                    aborted: !ok,
                    writer_fenced: true,
                }));
                self.release_frontier_lease_ref(lease);
                self.drive_optional_frontier_captures();
            }
        }
        if resume {
            self.send_heartbeat_now();
        }
    }

    fn acquire_frontier_lease_ref(&mut self, lease: RouterLeaseId) {
        *self.lease_frontier_refs.entry(lease).or_insert(0) += 1;
    }

    fn release_frontier_lease_ref(&mut self, lease: RouterLeaseId) {
        let flush = match self.lease_frontier_refs.get_mut(&lease) {
            Some(c) if *c > 1 => {
                *c -= 1;
                false
            }
            Some(_) => {
                self.lease_frontier_refs.remove(&lease);
                true
            }
            None => false,
        };
        if flush && let Some(report) = self.deferred_retirements.remove(&lease) {
            self.enqueue_ctrl(report);
        }
    }

    fn discard_unused_output_grant(&mut self, req_id: ReqId, lease: RouterLeaseId) {
        if let Some((domain, target)) = self.prereserved_output_frontiers.remove(&(req_id, lease)) {
            self.enqueue_ctrl(OutboundCtrl::FrontierWritten(FrontierWrittenMsg {
                req_id,
                lease,
                domain,
                reservation: target.reservation,
                commit: None,
                required_sealed_depth: 0,
                aborted: true,
                writer_fenced: true,
            }));
            self.release_frontier_lease_ref(lease);
            self.frontier_queues.complete_optional();
            self.drive_optional_frontier_captures();
        }
    }

    /// Drives queued optional frontier captures strictly when no mandatory P/D
    /// transfer is waiting and the optional lane has concurrency headroom.
    fn drive_optional_frontier_captures(&mut self) {
        if self.node_id.is_none() || self.needs_reregister || self.handoff.sealing() {
            return;
        }
        while let Some(cap) = self.frontier_queues.pop_optional() {
            self.frontier_queues
                .record_optional_queue_wait(cap.enqueued_at.elapsed().as_micros() as u64);
            let Some(managed) = self.replicas.get(&cap.replica_id) else {
                self.release_frontier_lease_ref(cap.lease);
                self.frontier_queues.complete_optional();
                continue;
            };
            let caps = managed.replica.capabilities();
            let resume = keel_scheduling::kv::ResumeInput::new(
                caps,
                &cap.tenant,
                &cap.tokens,
                &cap.page_keys,
                &cap.media,
            );
            let tp_layout = keel_scheduling::kv::frontier_tp_layout(caps);
            let req = ReserveFrontierWireReq {
                req_id: cap.req_id,
                lease: cap.lease,
                domain: cap.domain.clone(),
                point: cap.point,
                format: resume.format,
                tp_layout,
                position: cap.position,
                epoch: u64::from(cap.epoch),
                preferred_tier: keel_pages::FrontierRouteTier::HostLocal,
                allow_host_pool_fallback: true,
                need_src_state_slot: false,
            };
            match self.endpoint.call(
                self.config.router_addr,
                &RESERVE_FRONTIER,
                req,
                CallOpts {
                    prio: Prio::Normal,
                    flush: Flush::Now,
                    deadline: Some(Instant::now() + self.config.rpc_timeout),
                },
            ) {
                Ok(call_id) => {
                    self.pending_frontier_reserves
                        .insert(call_id, PendingFrontierReserve::Capture(Box::new(cap)));
                }
                Err(_) => {
                    self.release_frontier_lease_ref(cap.lease);
                    self.frontier_queues.complete_optional();
                }
            }
        }
    }

    fn on_reserve_frontier_reply(
        &mut self,
        pending: PendingFrontierReserve,
        result: Result<keel_link::ReplyBody, keel_link::Error>,
    ) {
        match pending {
            PendingFrontierReserve::OutputGrant {
                epoch,
                replica_id,
                req_id,
                lease,
                domain,
            } => {
                let target = result
                    .and_then(|r| r.take(&RESERVE_FRONTIER))
                    .ok()
                    .and_then(|reply| match reply.outcome {
                        ReserveFrontierWireOutcome::Reserved(t) => Some(t),
                        ReserveFrontierWireOutcome::Skipped(_)
                        | ReserveFrontierWireOutcome::Rejected(_) => None,
                    });
                let waiting = self.replicas.get(&replica_id).is_some_and(|m| {
                    m.replica
                        .waiting_for_output_frontier(req_id.0, EngineLeaseId(lease.0), epoch)
                });
                match target {
                    Some(t)
                        if waiting
                            && !t.src_state_slots.is_empty()
                            && self.frontier_queues.try_start_direct_optional() =>
                    {
                        let slots = t
                            .src_state_slots
                            .iter()
                            .map(|&(k, s)| (k, to_engine_slot(s)))
                            .collect();
                        self.acquire_frontier_lease_ref(lease);
                        self.prereserved_output_frontiers
                            .insert((req_id, lease), (domain, t));
                        if let Some(managed) = self.replicas.get_mut(&replica_id) {
                            managed.replica.grant_output_frontier(req_id.0, Some(slots));
                        }
                    }
                    Some(t) => {
                        if waiting && let Some(managed) = self.replicas.get_mut(&replica_id) {
                            managed.replica.grant_output_frontier(req_id.0, None);
                        }
                        self.enqueue_ctrl(OutboundCtrl::FrontierWritten(FrontierWrittenMsg {
                            req_id,
                            lease,
                            domain,
                            reservation: t.reservation,
                            commit: None,
                            required_sealed_depth: 0,
                            aborted: true,
                            writer_fenced: true,
                        }));
                    }
                    None => {
                        if waiting && let Some(managed) = self.replicas.get_mut(&replica_id) {
                            managed.replica.grant_output_frontier(req_id.0, None);
                        }
                    }
                }
            }
            PendingFrontierReserve::Capture(cap) => {
                let reply = match result.and_then(|r| r.take(&RESERVE_FRONTIER)) {
                    Ok(reply) => reply,
                    Err(_) => {
                        self.release_frontier_lease_ref(cap.lease);
                        self.frontier_queues.complete_optional();
                        self.drive_optional_frontier_captures();
                        return;
                    }
                };
                let target = match reply.outcome {
                    ReserveFrontierWireOutcome::Reserved(t) => t,
                    ReserveFrontierWireOutcome::Skipped(_)
                    | ReserveFrontierWireOutcome::Rejected(_) => {
                        self.release_frontier_lease_ref(cap.lease);
                        self.frontier_queues.complete_optional();
                        self.drive_optional_frontier_captures();
                        return;
                    }
                };
                self.submit_import(Command::Capture(cap, target));
            }
        }
    }

    fn start_frontier_capture_transfer(
        &mut self,
        mut cap: PendingFrontierCapture,
        target: keel_router::wire::ReservedFrontierTarget,
    ) {
        let Some(managed) = self.replicas.get(&cap.replica_id) else {
            self.abort_optional_frontier(cap, target.reservation);
            return;
        };
        let caps = managed.replica.capabilities().clone();
        let policy = keel_scheduling::kv::RestorePolicy::from_caps(&caps);
        let resume = keel_scheduling::kv::ResumeInput::new(
            &caps,
            &cap.tenant,
            &cap.tokens,
            &cap.page_keys,
            &cap.media,
        );
        // Use incarnation=0 placeholder so Router resolves exact live canonical incarnations
        // when joining with confirmed physical seal progress on the lease.
        let Some((primary_anchor, anchors_vec, witnesses)) =
            keel_scheduling::kv::build_frontier_anchors_and_witnesses(
                |_| Some(0),
                target.scope,
                resume.format,
                caps.page_tokens,
                policy.max_window(),
                &cap.tokens,
                &cap.page_keys,
                &cap.media,
                cap.position,
            )
        else {
            self.abort_optional_frontier(cap, target.reservation);
            return;
        };

        let dst_slot_idx = target.reservation.alloc.slot;
        let mut copies = Vec::with_capacity(cap.state_slots.len() + cap.tail_slots.len());
        for &(kind, src) in &cap.state_slots {
            let Some(&(_, dst_region)) = target.dst_regions.iter().find(|&&(k, _)| k == kind)
            else {
                self.abort_optional_frontier(cap, target.reservation);
                return;
            };
            copies.push(LogicalCopy {
                kind,
                anchor: LogicalAnchor::State {
                    position: cap.position,
                },
                src,
                dst: EngineSlotRef {
                    region: EngineRegionId(dst_region.0),
                    index: dst_slot_idx,
                    span: None,
                },
            });
        }
        if cap.tail_len > 0 {
            for &(kind, src) in &cap.tail_slots {
                let Some(&(_, dst_region)) = target.dst_regions.iter().find(|&&(k, _)| k == kind)
                else {
                    self.abort_optional_frontier(cap, target.reservation);
                    return;
                };
                copies.push(LogicalCopy {
                    kind,
                    anchor: LogicalAnchor::Tail {
                        index: cap.required_sealed_depth,
                        valid_tokens: cap.tail_len,
                    },
                    src,
                    dst: EngineSlotRef {
                        region: EngineRegionId(dst_region.0),
                        index: dst_slot_idx,
                        span: None,
                    },
                });
            }
        }
        if copies.is_empty() {
            self.abort_optional_frontier(cap, target.reservation);
            return;
        }
        let Ok(payload_bytes) = self.layouts.plan(&copies).map(|p| p.payload_bytes()) else {
            self.abort_optional_frontier(cap, target.reservation);
            return;
        };
        if payload_bytes == 0 || payload_bytes > target.group_bytes {
            self.abort_optional_frontier(cap, target.reservation);
            return;
        }
        let expected_ranks = keel_scheduling::kv::frontier_rank_count(&caps);
        let commit = keel_pages::FrontierCommit {
            position: cap.position,
            page_tokens: caps.page_tokens,
            tail_len: cap.tail_len,
            primary_anchor,
            indexed_anchors: anchors_vec.into_iter().collect(),
            intervals: std::mem::take(&mut cap.intervals),
            residual: cap.residual,
            witnesses,
            expected_ranks,
            completed_ranks: expected_ranks,
            component_receipts_complete: true,
            writer_fenced: true,
            payload_bytes,
        };
        let local_tid = self.alloc_mover_ticket();
        match self.mover.submit(local_tid, &copies, Priority::Background) {
            Ok(true) => {
                self.frontier_queues.complete_optional();
                self.enqueue_ctrl(OutboundCtrl::FrontierWritten(FrontierWrittenMsg {
                    req_id: cap.req_id,
                    lease: cap.lease,
                    domain: cap.domain,
                    reservation: target.reservation,
                    commit: Some(commit),
                    required_sealed_depth: cap.required_sealed_depth,
                    aborted: false,
                    writer_fenced: true,
                }));
                self.release_frontier_lease_ref(cap.lease);
                self.drive_optional_frontier_captures();
            }
            Ok(false) => {
                self.track_move(
                    local_tid,
                    MoveKind::FrontierCapture {
                        req_id: cap.req_id,
                        lease: cap.lease,
                        domain: cap.domain,
                        reservation: target.reservation,
                        commit: Box::new(commit),
                        required_sealed_depth: cap.required_sealed_depth,
                    },
                    None,
                );
            }
            Err(_) => {
                self.abort_optional_frontier(cap, target.reservation);
            }
        }
    }

    fn abort_optional_frontier(
        &mut self,
        cap: PendingFrontierCapture,
        reservation: keel_pages::FrontierReservation,
    ) {
        self.frontier_queues.complete_optional();
        self.enqueue_ctrl(OutboundCtrl::FrontierWritten(FrontierWrittenMsg {
            req_id: cap.req_id,
            lease: cap.lease,
            domain: cap.domain,
            reservation,
            commit: None,
            required_sealed_depth: cap.required_sealed_depth,
            aborted: true,
            writer_fenced: true,
        }));
        self.release_frontier_lease_ref(cap.lease);
        self.drive_optional_frontier_captures();
    }

    // -----------------------------------------------------------------------
    // StreamTable & Outbound RESPONSE_STREAM Delivery
    // -----------------------------------------------------------------------

    fn drive_stream_feedback(&mut self) -> usize {
        let mut work = 0usize;

        self.streams.schedule();

        let mut feedbacks = Vec::new();
        self.streams.drain_feedback(|fb| feedbacks.push(fb));
        for fb in feedbacks {
            let req_id = match &fb {
                Feedback::Retry { req, .. }
                | Feedback::Stop { req, .. }
                | Feedback::Fail { req, .. }
                | Feedback::Done { req } => *req,
            };
            if let Feedback::Retry { epoch, from, .. } = &fb
                && let Some(dec) = self.active_decodes.get(&ReqId(req_id))
                && let Some(managed) = self.replicas.get(&dec.replica_id)
                && !managed.replica.supports_output_retry(req_id, *from)
                && let Some(previous) = epoch.checked_sub(1)
                && let Some(slot) = self.streams.get(req_id)
                && slot.finish_final(previous, StreamFinish::Eos)
            {
                self.event("stream.retry_unavailable")
                    .req(req_id)
                    .num("output_epoch", previous.into())
                    .num("retained_tokens", *from as u64)
                    .label("error_code", "output_retry_boundary")
                    .emit();
                work += 1;
                continue;
            }
            match &fb {
                Feedback::Retry { epoch, from, .. } => self
                    .event("stream.retry_requested")
                    .req(req_id)
                    .num("output_epoch", (*epoch).into())
                    .num("retained_tokens", *from as u64)
                    .emit(),
                Feedback::Fail {
                    error, category, ..
                } => {
                    let mut event = self
                        .event("stream.failed")
                        .req(req_id)
                        .label("error_stage", "output_parse")
                        .label(
                            "error_code",
                            match error.code {
                                "output_worker_panic"
                                | "output_worker_stopped"
                                | "parser_panic"
                                | "output_sink_panic"
                                | "output_feedback_timeout" => error.code,
                                _ if error.internal => "output_internal_error",
                                _ => "output_invalid",
                            },
                        )
                        .label("parser_code", category)
                        .flag("internal", error.internal);
                    let id = ReqId(req_id);
                    if let Some(dec) = self.active_decodes.get(&id) {
                        event = event
                            .num("replica", dec.replica_id.0.into())
                            .num("lease", dec.lease.0);
                    } else if let Some(stream) = self.outbound_streams.get(&id) {
                        event = event.num("replica", stream.replica_id.0.into());
                    }
                    event.error().emit();
                }
                _ => {}
            }
            if let Some(dec) = self.active_decodes.get(&ReqId(req_id))
                && let Some(managed) = self.replicas.get_mut(&dec.replica_id)
            {
                managed.replica.feedback(req_id, fb);
                work += 1;
            } else {
                self.native.feedback(ReqId(req_id), fb);
            }
        }

        work
    }

    fn fail_decode_stream(&self, req_id: ReqId, error: &ApiError) {
        // An already queued parser may publish Abort as soon as it sees the flag.
        // Commit the actual failure before requesting that cleanup.
        if let Some(outbound) = self.outbound_streams.get(&req_id) {
            outbound.encoder.fail(req_id, error);
        } else {
            self.fail_elastic_writer(req_id, error);
        }
        if let Some(slot) = self.streams.get(req_id.0) {
            let _ = slot.abort();
        }
    }

    fn flush_outbound_streams(&mut self) -> usize {
        let mut sent = 0usize;

        self.chunk_queue
            .drain_into(&mut self.outbound_streams, &mut self.dirty_outbound_streams);
        if self.dirty_outbound_streams.order.is_empty() {
            return 0;
        }

        let max_pending_frames = self.config.max_outbound_pending_frames;
        let max_pending_bytes = self.config.max_outbound_pending_bytes;
        let mut to_cancel: Vec<(ReplicaId, ReqId)> = Vec::new();
        let mut to_remove: Vec<ReqId> = Vec::new();
        let mut to_dial: Vec<(ProcName, Option<String>)> = Vec::new();
        let dirty = self.dirty_outbound_streams.turn();
        let now = Instant::now();

        for req_id in dirty {
            let Some(stream) = self.outbound_streams.get_mut(&req_id) else {
                continue;
            };
            if stream.closed {
                to_remove.push(stream.req_id);
                continue;
            }
            if stream.pending_frames.is_empty() {
                continue;
            }

            let mut exhausted = false;
            let mut open_blocked = false;
            if stream.tx.is_none() {
                let first_head = stream.pending_frames.front().and_then(|f| f.head);
                let head = match first_head {
                    Some(meta) => ResponseHead {
                        req_id: stream.req_id,
                        status_code: meta.status,
                        content_type: meta.content_type.to_string(),
                        is_stream: meta.is_stream,
                    },
                    None => ResponseHead {
                        req_id: stream.req_id,
                        status_code: 200,
                        content_type: CONTENT_TYPE_JSON.to_string(),
                        is_stream: false,
                    },
                };
                let addr = resolve_ingress(&self.link, &stream.ingress);
                match self
                    .endpoint
                    .open_stream(addr, &RESPONSE_STREAM, head, StreamOpts::default())
                {
                    Ok(tx) => {
                        stream.tx = Some(tx);
                        stream.open_deadline = None;
                        if keel_observability::progress(req_id.0) {
                            keel_observability::Event::new("node", "node.response_opened")
                                .req(req_id.0)
                                .num("replica", stream.replica_id.0.into())
                                .label("stage", "response_transport")
                                .emit();
                        }
                    }
                    Err(keel_link::Error::Full) => {
                        let deadline = *stream.open_deadline.get_or_insert(now + PEER_DIAL_TIMEOUT);
                        if now >= deadline {
                            stream.note_delivery(now, Some("stream_open_timeout"));
                            to_cancel.push((stream.replica_id, req_id));
                            continue;
                        }
                        open_blocked = true;
                    }
                    Err(keel_link::Error::NoRoute)
                        if stream
                            .ingress
                            .link_addr
                            .as_deref()
                            .is_some_and(|s| !s.is_empty()) =>
                    {
                        let deadline = *stream
                            .open_deadline
                            .get_or_insert_with(|| now + PEER_DIAL_TIMEOUT);
                        if now < deadline {
                            to_dial.push((
                                stream.ingress.proc_name.clone(),
                                stream.ingress.link_addr.clone(),
                            ));
                            open_blocked = true;
                        } else {
                            stream.note_delivery(now, Some("stream_route_timeout"));
                            to_cancel.push((stream.replica_id, req_id));
                            continue;
                        }
                    }
                    Err(err) => {
                        stream.note_delivery(now, Some(observe::link_code(&err)));
                        to_cancel.push((stream.replica_id, req_id));
                        continue;
                    }
                }
            }

            if !open_blocked {
                match stream.flush_pending() {
                    Ok(n) => {
                        sent += n;
                        exhausted = n == FRAME_LIMIT;
                    }
                    Err(err) => {
                        stream.note_delivery(now, Some(observe::link_code(&err)));
                        to_cancel.push((stream.replica_id, req_id));
                        continue;
                    }
                }
                if stream.closed {
                    stream.note_delivery(now, None);
                    to_remove.push(req_id);
                    continue;
                }
            }

            if stream.exceeds_backpressure(max_pending_frames, max_pending_bytes) {
                stream.note_delivery(now, Some("outbound_backpressure_exceeded"));
                if let Some(dec) = self.active_decodes.get_mut(&req_id) {
                    dec.backpressure_aborted = true;
                }
                to_cancel.push((stream.replica_id, req_id));
            } else {
                stream.note_delivery(now, None);
                if !stream.pending_frames.is_empty() {
                    self.dirty_outbound_streams
                        .requeue(stream.req_id, exhausted);
                }
            }
        }

        for (proc_name, link_addr) in to_dial {
            self.ensure_peer_dialed(&proc_name, link_addr.as_deref());
        }
        for req_id in to_remove {
            self.outbound_streams.remove(&req_id);
        }
        for (replica_id, req_id) in to_cancel {
            // Keep the lease fenced until Replica reports the end of execution.
            self.on_cancel(CancelOnNodeMsg {
                req_id,
                replica_id: Some(replica_id),
            });
        }

        sent
    }

    // -----------------------------------------------------------------------
    // Replica Notice Handling
    // -----------------------------------------------------------------------

    fn handle_replica_notice(&mut self, replica_id: ReplicaId, notice: Notice) {
        if let Notice::Handoff { id, .. } | Notice::Failed { id, .. } | Notice::Finished { id, .. } =
            &notice
            && let Some(prefill) = self.active_prefills.get(&ReqId(*id))
            && prefill.replica_id == replica_id
            && (prefill.release_target.is_none() || prefill.bound.is_some())
            && let Some(notices) = self.imports.binding(ReqId(*id), prefill.lease)
        {
            notices.push((replica_id, notice));
            return;
        }
        // NeedGrow leaves one sequence waiting for a grant. Retain its
        // single outstanding request until the report lane can drain.
        if self.handoff.sealing() && matches!(notice, Notice::NeedGrow { .. }) {
            self.deferred_grows.push((replica_id, notice));
            return;
        }
        match notice {
            Notice::KvLoaded {
                req_id,
                ticket,
                handoff_pulled,
                ok,
            } => {
                let handoff = self
                    .active_decodes
                    .get_mut(&ReqId(req_id))
                    .filter(|d| handoff_pulled && d.replica_id == replica_id)
                    .map(|d| {
                        if let Some(started) = d.handoff_pull_started.take() {
                            if ok {
                                self.frontier_queues.complete_mandatory_with_wait(
                                    started.elapsed().as_micros() as u64,
                                );
                            } else {
                                self.frontier_queues.abort_mandatory();
                            }
                        }
                        keel_engine_protocol::TransferId(d.lease.0)
                    });
                self.enqueue_ctrl(OutboundCtrl::KvLoaded(KvLoadedMsg {
                    req_id: ReqId(req_id),
                    ticket: ticket.map(|t| RouterTicketId(t.0)),
                    handoff,
                    ok,
                    error: None,
                }));
            }
            Notice::HandoffStateLoaded { req_id, lease } => {
                self.enqueue_ctrl(OutboundCtrl::HandoffStateLoaded(HandoffStateLoadedMsg {
                    req_id: ReqId(req_id),
                    lease: RouterLeaseId(lease.0),
                }));
            }
            Notice::SpanWritten { lease, slot, page } => {
                let slot = RouterSlotRef {
                    region: RouterRegionId(slot.region.0),
                    index: slot.index,
                    span: slot.span,
                };
                if let Some((kind, index)) = page
                    && let Some(p) = self
                        .active_prefills
                        .values_mut()
                        .find(|p| p.lease.0 == lease.0)
                    && let Some((_, table)) = p.page_tables.iter_mut().find(|(k, _)| *k == kind)
                    && let Some(grant) = table.get_mut(index)
                {
                    grant.span = slot.span;
                }
                self.enqueue_ctrl(OutboundCtrl::SpanWritten(SpanWrittenMsg {
                    lease: RouterLeaseId(lease.0),
                    slot,
                }));
            }
            Notice::CheckpointReady { lease } => {
                self.enqueue_ctrl(OutboundCtrl::CheckpointReady(RouterLeaseId(lease.0)));
            }
            Notice::FrontierReadDone {
                req_id,
                lease,
                ok,
                payload_bytes,
            } => {
                self.enqueue_ctrl(OutboundCtrl::FrontierReadDone(FrontierReadDoneMsg {
                    req_id: ReqId(req_id),
                    lease: RouterLeaseId(lease.0),
                    ok,
                    payload_bytes,
                }));
            }
            Notice::OutputFrontierGrantNeeded {
                req_id,
                lease,
                epoch,
                position,
                required_sealed_depth: _,
                page_keys,
                tokens,
                media,
                tenant,
            } => {
                if self.node_id.is_none()
                    || self.needs_reregister
                    || self.handoff.sealing()
                    || self.frontier_queues.optional_saturated()
                {
                    if let Some(managed) = self.replicas.get_mut(&replica_id) {
                        managed.replica.grant_output_frontier(req_id, None);
                    }
                    return;
                }
                let Some(managed) = self.replicas.get(&replica_id) else {
                    return;
                };
                let caps = managed.replica.capabilities();
                let domain = CacheDomain::from_capabilities(caps);
                let resume = keel_scheduling::kv::ResumeInput::new(
                    caps, &tenant, &tokens, &page_keys, &media,
                );
                let tp_layout = keel_scheduling::kv::frontier_tp_layout(caps);
                let req = ReserveFrontierWireReq {
                    req_id: ReqId(req_id),
                    lease: RouterLeaseId(lease.0),
                    domain: domain.clone(),
                    point: keel_pages::FrontierPoint::Output,
                    format: resume.format,
                    tp_layout,
                    position,
                    epoch: u64::from(epoch),
                    preferred_tier: keel_pages::FrontierRouteTier::HostLocal,
                    allow_host_pool_fallback: true,
                    need_src_state_slot: true,
                };
                match self.endpoint.call(
                    self.config.router_addr,
                    &RESERVE_FRONTIER,
                    req,
                    CallOpts {
                        prio: Prio::Normal,
                        flush: Flush::Now,
                        deadline: Some(Instant::now() + self.config.rpc_timeout),
                    },
                ) {
                    Ok(call_id) => {
                        self.pending_frontier_reserves.insert(
                            call_id,
                            PendingFrontierReserve::OutputGrant {
                                epoch,
                                replica_id,
                                req_id: ReqId(req_id),
                                lease: RouterLeaseId(lease.0),
                                domain,
                            },
                        );
                    }
                    Err(_) => {
                        if let Some(managed) = self.replicas.get_mut(&replica_id) {
                            managed.replica.grant_output_frontier(req_id, None);
                        }
                    }
                }
            }
            Notice::FrontierCaptureReady {
                req_id,
                lease,
                epoch,
                point,
                position,
                required_sealed_depth,
                tail_len,
                tail_slots,
                state_slots,
                page_keys,
                tokens,
                media,
                tenant,
                intervals,
                residual,
                trim_mismatch,
            } => {
                let router_req = ReqId(req_id);
                let router_lease = RouterLeaseId(lease.0);
                let output = point == keel_pages::FrontierPoint::Output;
                let Some(managed) = self.replicas.get(&replica_id).filter(|m| {
                    !trim_mismatch
                        && self.node_id.is_some()
                        && state_slots.len()
                            == m.replica
                                .capabilities()
                                .kv_kinds
                                .iter()
                                .filter(|k| k.coverage == keel_engine_protocol::Coverage::Handoff)
                                .count()
                        && !state_slots.is_empty()
                        && (tail_len == 0
                            || tail_slots.len()
                                == m.replica
                                    .capabilities()
                                    .kv_kinds
                                    .iter()
                                    .filter(|k| {
                                        k.coverage == keel_engine_protocol::Coverage::EveryPage
                                    })
                                    .count())
                }) else {
                    if output {
                        self.discard_unused_output_grant(router_req, router_lease);
                    }
                    return;
                };
                let prereserved = if output {
                    self.prereserved_output_frontiers
                        .remove(&(router_req, router_lease))
                } else {
                    None
                };
                let domain = CacheDomain::from_capabilities(managed.replica.capabilities());
                let cap = PendingFrontierCapture {
                    replica_id,
                    req_id: router_req,
                    lease: router_lease,
                    epoch,
                    domain,
                    point,
                    position,
                    required_sealed_depth,
                    tail_len,
                    tail_slots,
                    state_slots,
                    page_keys,
                    tokens,
                    media,
                    tenant,
                    intervals,
                    residual,
                    enqueued_at: Instant::now(),
                };
                if let Some((_, target)) = prereserved {
                    // A pre-reserved output holds its lane and source lease, but a remote
                    // host arena still needs its grant descriptors imported before planning.
                    self.submit_import(Command::Capture(Box::new(cap), target));
                } else {
                    self.acquire_frontier_lease_ref(router_lease);
                    if self.frontier_queues.try_enqueue_optional(cap) {
                        self.drive_optional_frontier_captures();
                    } else {
                        self.release_frontier_lease_ref(router_lease);
                    }
                }
            }
            Notice::SealRange {
                req_id,
                lease,
                epoch,
                start_depth,
                predecessor,
                pages,
                confirmed_tokens,
                terminal,
            } => {
                let r_lease = RouterLeaseId(lease.0);
                let id = ReqId(req_id);
                if !self
                    .active_prefills
                    .get(&id)
                    .is_some_and(|p| p.lease == r_lease && p.replica_id == replica_id)
                    && !self
                        .active_decodes
                        .get(&id)
                        .is_some_and(|d| d.lease == r_lease && d.replica_id == replica_id)
                {
                    return;
                }
                let total_pages = pages.len() as u32;
                let state = self
                    .lease_seals
                    .entry(r_lease)
                    .or_insert_with(|| LeaseSealState {
                        req_id: id,
                        epoch,
                        queued_depth: start_depth,
                        confirmed_depth: start_depth,
                        confirmed_key: predecessor,
                        confirmed_incarnation: 0,
                        abandoned: false,
                        pending_finish: None,
                    });
                if state.req_id != id
                    || epoch < state.epoch
                    || state.pending_finish.is_some()
                    || state.abandoned
                {
                    return;
                }
                state.epoch = epoch;
                let translated_pages: Vec<(keel_pages::PageKey, Vec<RouterSlotRef>)> = {
                    let managed = self.replicas.get(&replica_id);
                    pages
                        .into_iter()
                        .map(|(key, boundary)| {
                            let b = managed
                                .map(|m| m.translate_boundary_slots(&boundary))
                                .unwrap_or_default();
                            (key, b)
                        })
                        .collect()
                };
                let mut drive_pre_transfer = false;
                if let Some(prefill) = self.active_prefills.get_mut(&id)
                    && prefill.lease == r_lease
                {
                    let next_sealed = prefill
                        .sealed_pages
                        .max(start_depth.saturating_add(total_pages));
                    if next_sealed > prefill.sealed_pages {
                        prefill.sealed_pages = next_sealed;
                        drive_pre_transfer = prefill.bound.is_some();
                    }
                }
                let confirmed_depth = state.confirmed_depth;
                let confirmed_key = state.confirmed_key;
                let confirmed_inc = state.confirmed_incarnation;
                state.queued_depth = state
                    .queued_depth
                    .max(start_depth.saturating_add(total_pages));

                let mut chunk_start = start_depth;
                let mut chunk_prev = predecessor;
                let mut iter = translated_pages.into_iter().peekable();
                while iter.peek().is_some() {
                    let mut batch = Vec::with_capacity(MAX_SEAL_RANGE_PAGES);
                    for _ in 0..MAX_SEAL_RANGE_PAGES {
                        let Some(entry) = iter.next() else {
                            break;
                        };
                        batch.push(entry);
                    }
                    let is_last = iter.peek().is_none();
                    let count = batch.len() as u32;
                    let next_prev = batch.last().map(|(k, _)| *k);
                    let predecessor_incarnation = (confirmed_inc != 0
                        && confirmed_depth == chunk_start
                        && confirmed_key == chunk_prev)
                        .then_some(confirmed_inc);
                    self.enqueue_ctrl(OutboundCtrl::SealRange(SealRangeMsg {
                        req_id: ReqId(req_id),
                        lease: r_lease,
                        epoch,
                        start_depth: chunk_start,
                        predecessor: chunk_prev,
                        predecessor_incarnation,
                        pages: batch,
                        confirmed_tokens,
                        terminal: terminal && is_last,
                    }));
                    chunk_start += count;
                    chunk_prev = next_prev;
                }
                if drive_pre_transfer {
                    self.drive_bound_pre_transfer(id);
                }
            }
            Notice::NeedGrow {
                req_id,
                lease,
                first_page,
                additional_pages,
            } => {
                let request = GrowLeaseReq {
                    req_id: ReqId(req_id),
                    lease: RouterLeaseId(lease.0),
                    first_page,
                    additional_pages,
                };
                match self.endpoint.call(
                    self.config.router_addr,
                    &GROW_LEASE,
                    request.clone(),
                    CallOpts {
                        prio: Prio::Normal,
                        flush: Flush::Now,
                        deadline: Some(Instant::now() + self.config.rpc_timeout),
                    },
                ) {
                    Ok(call_id) => {
                        self.pending_grow_calls
                            .insert(call_id, (replica_id, request));
                    }
                    Err(_) => {
                        if let Some(managed) = self.replicas.get_mut(&replica_id) {
                            managed.replica.grow_rpc_failed(req_id);
                        }
                        self.event("node.grow_lease_rpc_failed")
                            .req(req_id)
                            .num("replica", replica_id.0.into())
                            .num("lease", lease.0)
                            .label("stage", "send")
                            .warn()
                            .emit();
                    }
                }
            }
            Notice::Handoff { id, handoff } => {
                if keel_observability::progress(id) {
                    self.event("node.handoff_ready")
                        .req(id)
                        .num("replica", replica_id.0.into())
                        .label("stage", "handoff")
                        .emit();
                }
                let req_id = ReqId(id);
                let is_bound = self
                    .active_prefills
                    .get(&req_id)
                    .is_some_and(|p| p.replica_id == replica_id && p.bound.is_some());

                let (tail_pages, state_slots) = match self.replicas.get(&replica_id) {
                    Some(managed) => (
                        managed.translate_tail_pages(&handoff.tail_pages),
                        managed.translate_state_slots(&handoff.state_slots),
                    ),
                    None => (Vec::new(), Vec::new()),
                };
                let first_token_logprob = handoff.first_token_logprob.as_ref().and_then(|lp| {
                    keel_engine_protocol::StdScoresRes {
                        top_count: lp.top_logprobs.len() as u16,
                        semantics: keel_engine_protocol::ScoreSemantics::LogProb,
                        entries: vec![keel_engine_protocol::ScoreEntry {
                            chosen_logprob: lp.logprob,
                            top_scores: lp.top_logprobs.clone(),
                        }],
                    }
                    .encode()
                    .ok()
                });

                if !is_bound {
                    if self
                        .active_prefills
                        .get(&req_id)
                        .is_none_or(|p| p.replica_id != replica_id)
                    {
                        return;
                    }
                    let Some(prefill) = self.active_prefills.remove(&req_id) else {
                        return;
                    };
                    self.lease_seals.remove(&prefill.lease);
                    let desc = HandoffDesc {
                        req_id,
                        prefill_node: self.node_id.unwrap_or(NodeId(0)),
                        prefill_replica: replica_id,
                        prefill_lease: prefill.lease,
                        first_token: handoff.first_token,
                        first_token_logprob,
                        sealed_pages: prefill.sealed_pages,
                        tail_pages,
                        state_slots,
                        prompt_usage: PromptUsage {
                            prompt_tokens: prefill.prompt_tokens,
                            cached_tokens: prefill
                                .matched_pages
                                .saturating_mul(prefill.page_tokens),
                            best_candidate_tokens: 0,
                            physical_hit_pages: prefill.matched_pages,
                            history_tokens: None,
                            continuation: None,
                        },
                    };
                    self.enqueue_ctrl(OutboundCtrl::PrefillDone(PrefillDoneMsg {
                        handoff: desc,
                        sealed: Vec::new(),
                        error: None,
                    }));
                    return;
                }

                // Bound P->D async handoff: push remaining full pages, partial tail, and state
                // slots directly into D's pre-allocated GPU workspace, then emit direct
                // HANDOFF_COMMIT (P->D) and PREFILL_HANDOFF_SENT (P->Router) once DMA completes.
                let Some(prefill) = self.active_prefills.get(&req_id) else {
                    return;
                };
                let full_count = prefill
                    .prompt_tokens
                    .checked_div(prefill.page_tokens)
                    .unwrap_or(0) as usize;
                let valid_source = self.replicas.get(&replica_id).is_some_and(|managed| {
                    tail_pages.len() == handoff.tail_pages.len()
                        && tail_pages.iter().all(|(kind, slot)| {
                            managed
                                .slots_per_kind
                                .get(usize::from(kind.0))
                                .is_some_and(|&count| slot.index < count)
                        })
                });
                let mut delta_pairs: Vec<LogicalCopy> = Vec::new();
                if let Some(prefill) = self.active_prefills.get_mut(&req_id) {
                    prefill.replica_done = true;
                    if let Some(bound) = prefill.bound.as_mut() {
                        if !bound.push_failed && !bound.cancelled {
                            let start = bound.transferred_pages.max(bound.skip_pages) as usize;
                            if !complete_tables(
                                &prefill.page_tables,
                                &bound.page_tables,
                                full_count,
                            ) || !valid_source
                                || start > full_count
                                || prefill.page_tokens == 0
                                || handoff.full_pages.len() != prefill.page_tables.len()
                                || handoff
                                    .full_pages
                                    .iter()
                                    .any(|table| table.len() != full_count)
                                || !valid_tail(
                                    &prefill.page_tables,
                                    &bound.page_tables,
                                    &tail_pages,
                                    &bound.tail_slots,
                                    full_count,
                                    !prefill.prompt_tokens.is_multiple_of(prefill.page_tokens),
                                )
                                || state_slots.len() != bound.state_slots.len()
                                || !state_slots.iter().all(|(kind, _)| {
                                    bound.state_slots.iter().any(|(k, _)| k == kind)
                                })
                            {
                                bound.push_failed = true;
                                bound.push_error = Some("incomplete handoff manifest".into());
                                self.maybe_complete_bound_prefill(req_id);
                                return;
                            }
                            if full_count > start {
                                for (kind, p_tbl) in &prefill.page_tables {
                                    if let Some((_, d_tbl)) =
                                        bound.page_tables.iter().find(|(k, _)| k == kind)
                                    {
                                        for page_idx in start..full_count {
                                            if let (Some(&p_slot), Some(&d_slot)) =
                                                (p_tbl.get(page_idx), d_tbl.get(page_idx))
                                            {
                                                delta_pairs.push(logical_copy(
                                                    *kind,
                                                    LogicalAnchor::Page {
                                                        index: page_idx as u32,
                                                    },
                                                    p_slot,
                                                    d_slot,
                                                ));
                                            }
                                        }
                                    }
                                }
                                bound.transferred_pages =
                                    bound.transferred_pages.max(full_count as u32);
                            }
                            for &(kind, p_tail) in &tail_pages {
                                if let Some(&(_, d_tail)) =
                                    bound.tail_slots.iter().find(|(k, _)| *k == kind)
                                {
                                    delta_pairs.push(logical_copy(
                                        kind,
                                        LogicalAnchor::Tail {
                                            index: full_count as u32,
                                            valid_tokens: prefill.prompt_tokens
                                                % prefill.page_tokens,
                                        },
                                        p_tail,
                                        d_tail,
                                    ));
                                }
                            }
                            for &(kind, p_state) in &state_slots {
                                if let Some(&(_, d_state)) =
                                    bound.state_slots.iter().find(|(k, _)| *k == kind)
                                {
                                    delta_pairs.push(logical_copy(
                                        kind,
                                        LogicalAnchor::State {
                                            position: prefill.prompt_tokens as u64,
                                        },
                                        p_state,
                                        d_state,
                                    ));
                                }
                            }
                        }

                        let mut span_lengths = Vec::new();
                        for (_, table) in &prefill.page_tables {
                            if table.first().is_some_and(|s| s.span.is_some()) {
                                span_lengths.extend(
                                    table
                                        .iter()
                                        .take(full_count)
                                        .skip(bound.skip_pages as usize)
                                        .filter_map(|slot| slot.span.map(|s| s.len)),
                                );
                            }
                        }
                        for (kind, _) in &bound.state_slots {
                            if let Some(span) = state_slots
                                .iter()
                                .find(|(k, _)| k == kind)
                                .and_then(|(_, s)| s.span)
                            {
                                span_lengths.push(span.len);
                            }
                        }
                        bound.handoff_ready = Some(PendingBoundHandoff {
                            span_lengths,
                            first_token: handoff.first_token,
                            first_token_logprob,
                            sealed_pages: full_count as u32,
                            prompt_usage: PromptUsage {
                                prompt_tokens: prefill.prompt_tokens,
                                cached_tokens: prefill
                                    .matched_pages
                                    .saturating_mul(prefill.page_tokens),
                                best_candidate_tokens: 0,
                                physical_hit_pages: prefill.matched_pages,
                                history_tokens: None,
                                continuation: None,
                            },
                        });
                    }
                }

                if !delta_pairs.is_empty() {
                    let local_tid = self.alloc_mover_ticket();
                    self.frontier_queues.record_direct_mandatory_start();
                    match self.submit_push(req_id, local_tid, &delta_pairs) {
                        Ok(true) => {
                            self.frontier_queues.complete_mandatory();
                            self.final_delta_pushes += 1;
                        }
                        Ok(false) => {
                            self.final_delta_pushes += 1;
                            if let Some(prefill) = self.active_prefills.get_mut(&req_id)
                                && let Some(bound) = prefill.bound.as_mut()
                            {
                                bound.in_flight_push_tickets += 1;
                            }
                            self.track_move(
                                local_tid,
                                MoveKind::FinalDelta { req_id },
                                Some(replica_id),
                            );
                        }
                        Err(e) => {
                            self.frontier_queues.abort_mandatory();
                            if let Some(prefill) = self.active_prefills.get_mut(&req_id)
                                && let Some(bound) = prefill.bound.as_mut()
                            {
                                bound.push_failed = true;
                                bound.push_error =
                                    Some(format!("final delta push submit failed: {e}"));
                            }
                        }
                    }
                }

                self.maybe_complete_bound_prefill(req_id);
            }
            Notice::Finished {
                id,
                reason,
                outputs,
                tokens,
                physical_depth,
                confirmed_tokens,
                ..
            } => {
                let req_id = ReqId(id);
                if self
                    .active_decodes
                    .get(&req_id)
                    .is_some_and(|d| d.replica_id == replica_id)
                {
                    let dec = self.active_decodes.remove(&req_id).unwrap();
                    self.event("node.generation_ended")
                        .req(id)
                        .num("replica", replica_id.0.into())
                        .num("lease", dec.lease.0)
                        .num("generated_tokens", outputs.into())
                        .flag("backpressure_aborted", dec.backpressure_aborted)
                        .label(
                            "finish_reason",
                            match reason {
                                StreamFinish::Eos => "eos",
                                StreamFinish::Stop => "stop",
                                StreamFinish::Length => "length",
                                StreamFinish::Abort => "abort",
                            },
                        )
                        .emit();
                    let err = if dec.backpressure_aborted {
                        Some("outbound_backpressure_exceeded".into())
                    } else {
                        (reason == StreamFinish::Abort).then(|| "aborted".into())
                    };
                    let mut finish = FinishLeaseMsg {
                        output_keys: dec
                            .output_prefix
                            .filter(|_| err.is_none())
                            .map(|p| p.complete(&tokens[..tokens.len().min(outputs as usize)]))
                            .unwrap_or_default(),
                        req_id,
                        lease: dec.lease,
                        outputs,
                        error: err,
                        physical_depth,
                        confirmed_tokens,
                    };
                    if finish.error.is_some() {
                        self.lease_seals.remove(&dec.lease);
                        self.enqueue_ctrl(OutboundCtrl::FinishLease(finish));
                    } else if let Some(state) = self.lease_seals.get_mut(&dec.lease) {
                        if state.queued_depth > state.confirmed_depth && !state.abandoned {
                            let deadline = Instant::now() + self.config.rpc_timeout;
                            state.pending_finish = Some((finish, deadline));
                            self.seal_deadlines.insert((deadline, dec.lease));
                        } else {
                            if state.abandoned {
                                finish.physical_depth = state.confirmed_depth;
                            }
                            self.lease_seals.remove(&dec.lease);
                            self.enqueue_ctrl(OutboundCtrl::FinishLease(finish));
                        }
                    } else {
                        self.enqueue_ctrl(OutboundCtrl::FinishLease(finish));
                    }
                } else if self
                    .active_prefills
                    .get(&req_id)
                    .is_some_and(|p| p.replica_id == replica_id && p.bound.is_some())
                {
                    if let Some(prefill) = self.active_prefills.get_mut(&req_id) {
                        prefill.replica_done = true;
                        if let Some(bound) = prefill.bound.as_mut()
                            && !bound.cancelled
                            && !bound.push_failed
                        {
                            bound.cancelled = true;
                        }
                    }
                    self.maybe_complete_bound_prefill(req_id);
                } else if self
                    .active_prefills
                    .get(&req_id)
                    .is_some_and(|p| p.replica_id == replica_id)
                    && let Some(pref) = self.active_prefills.remove(&req_id)
                {
                    let err = (reason == StreamFinish::Abort).then(|| "aborted".into());
                    self.send_finish_lease(req_id, pref.lease, err);
                }
            }
            Notice::Failed { id, error, .. } => {
                let event = self
                    .event("node.execution_failed")
                    .req(id)
                    .num("replica", replica_id.0.into())
                    .label("error_code", observe::failure_code(&error));
                match &error {
                    ReplicaError::OpFault {
                        op_index,
                        slot,
                        code,
                    } => event
                        .num("op_index", (*op_index).into())
                        .num("slot", (*slot).into())
                        .num("fault_code", (*code).into()),
                    ReplicaError::StepFault { slot, code } => event
                        .num("slot", (*slot).into())
                        .num("fault_code", (*code).into()),
                    _ => event,
                }
                .error()
                .emit();
                let req_id = ReqId(id);
                let api_err = replica_error_to_api(&error);
                if self
                    .active_prefills
                    .get(&req_id)
                    .is_some_and(|p| p.replica_id == replica_id && p.bound.is_some())
                {
                    if let Some(prefill) = self.active_prefills.get_mut(&req_id) {
                        prefill.replica_done = true;
                        if let Some(bound) = prefill.bound.as_mut() {
                            bound.push_failed = true;
                            bound.push_error.get_or_insert_with(|| error.to_string());
                        }
                    }
                    self.maybe_complete_bound_prefill(req_id);
                } else if self
                    .active_prefills
                    .get(&req_id)
                    .is_some_and(|p| p.replica_id == replica_id)
                    && let Some(pref) = self.active_prefills.remove(&req_id)
                {
                    self.send_prefill_error(req_id, replica_id, pref.lease, api_err);
                } else if self
                    .active_decodes
                    .get(&req_id)
                    .is_some_and(|d| d.replica_id == replica_id)
                    && let Some(dec) = self.active_decodes.remove(&req_id)
                {
                    if let Some(pending) = self.pending_decode_builds.remove(&req_id) {
                        pending.cancelled.store(true, Ordering::Release);
                        pending.deferred.abort();
                    }
                    if dec.handoff_pull_started.is_some() {
                        self.frontier_queues.abort_mandatory();
                    }
                    self.discard_unused_output_grant(req_id, dec.lease);
                    self.fail_decode_stream(req_id, &api_err);
                    let err = if dec.backpressure_aborted {
                        "outbound_backpressure_exceeded".into()
                    } else {
                        error.to_string()
                    };
                    self.send_finish_lease(req_id, dec.lease, Some(err));
                }
            }
            Notice::Dead { reason, .. } => {
                self.event("replica.lost")
                    .num("replica", replica_id.0.into())
                    .text("error", &reason.reason)
                    .text("reason", &reason.reason)
                    .error()
                    .emit();
                self.on_replica_death(replica_id, reason.reason);
            }
            Notice::Cache(e) => {
                self.enqueue_ctrl(OutboundCtrl::Runtime(keel_router::wire::ReplicaReport {
                    replica: replica_id,
                    event: keel_router::wire::RuntimeReport::Cache(e),
                }))
            }
            Notice::Pressure(s) => {
                self.enqueue_ctrl(OutboundCtrl::Runtime(keel_router::wire::ReplicaReport {
                    replica: replica_id,
                    event: keel_router::wire::RuntimeReport::Pressure(s),
                }))
            }
            Notice::WorkspacePressure
            | Notice::Drained
            | Notice::Progress { .. }
            | Notice::Retired(_)
            | Notice::Terminal { .. }
            | Notice::Lifecycle(_)
            | Notice::Aux(_)
            | Notice::Cut(_)
            | Notice::Move(_)
            | Notice::Transfer(_) => {}
        }
    }

    fn fail_replica_inflight(
        &mut self,
        replica_id: ReplicaId,
        code: &'static str,
        err_msg: String,
    ) {
        let api_err = ApiError::unavailable(code, err_msg.clone());

        let dead_prefills: Vec<ReqId> = self
            .active_prefills
            .iter()
            .filter(|(_, p)| p.replica_id == replica_id)
            .map(|(&id, _)| id)
            .collect();
        for req_id in dead_prefills {
            self.cancel_request_moves(req_id, Some(replica_id));
            if self
                .active_prefills
                .get(&req_id)
                .is_some_and(|p| p.bound.is_some())
            {
                if let Some(prefill) = self.active_prefills.get_mut(&req_id) {
                    prefill.replica_done = true;
                    if let Some(bound) = prefill.bound.as_mut() {
                        bound.push_failed = true;
                        bound.push_error.get_or_insert_with(|| err_msg.clone());
                    }
                }
                self.maybe_complete_bound_prefill(req_id);
            } else if let Some(pref) = self.active_prefills.remove(&req_id) {
                self.send_prefill_error(req_id, replica_id, pref.lease, api_err.clone());
            }
        }

        let dead_prepared: Vec<ReqId> = self
            .prepared_decodes
            .iter()
            .filter(|(_, p)| p.replica_id == replica_id)
            .map(|(&id, _)| id)
            .collect();
        for req_id in dead_prepared {
            self.cancel_request_moves(req_id, Some(replica_id));
            if let Some(prep) = self.prepared_decodes.get_mut(&req_id) {
                prep.load_failed = true;
                prep.fail_error = Some(err_msg.clone());
            }
            // An unactivated preparation cannot terminate a request that
            // may move to another decoder after the producer releases it.
            self.outbound_streams.remove(&req_id);
            self.streams.retire(req_id.0);
            self.try_activate_prepared_decode(req_id);
        }

        let dead_decodes: Vec<ReqId> = self
            .active_decodes
            .iter()
            .filter(|(_, d)| d.replica_id == replica_id)
            .map(|(&id, _)| id)
            .collect();
        for req_id in dead_decodes {
            if let Some(dec) = self.active_decodes.remove(&req_id) {
                if dec.handoff_pull_started.is_some() {
                    self.frontier_queues.abort_mandatory();
                }
                self.discard_unused_output_grant(req_id, dec.lease);
                self.fail_decode_stream(req_id, &api_err);
                let err = if dec.backpressure_aborted {
                    "outbound_backpressure_exceeded".into()
                } else {
                    err_msg.clone()
                };
                self.send_finish_lease(req_id, dec.lease, Some(err));
            }
        }

        let dead_pending_builds: Vec<ReqId> = self
            .pending_decode_builds
            .iter()
            .filter(|(_, p)| p.replica_id == replica_id)
            .map(|(&id, _)| id)
            .collect();
        for req_id in dead_pending_builds {
            if let Some(pending) = self.pending_decode_builds.remove(&req_id) {
                pending.cancelled.store(true, Ordering::Release);
                pending.deferred.abort();
                if let Some(outbound) = self.outbound_streams.get(&req_id) {
                    outbound.encoder.fail(req_id, &api_err);
                }
            }
        }

        let failed: Vec<_> = self
            .pending_media_decodes
            .values()
            .map(|p| &p.cmd)
            .chain(self.pending_media_retries.values().map(|p| &p.cmd))
            .filter(|cmd| cmd.replica_id == replica_id)
            .map(|cmd| (cmd.req_id, cmd.attempt))
            .chain(
                self.vision
                    .iter()
                    .filter_map(|(&id, v)| (v.replica == replica_id).then_some((id, v.attempt))),
            )
            .collect();
        for (req_id, attempt) in failed {
            self.cancel_pending_media_for_req(req_id);
            self.release_vision(req_id);
            self.vision_error(req_id, replica_id, attempt, api_err.clone());
        }
    }

    fn send_prefill_error(
        &mut self,
        req_id: ReqId,
        replica_id: ReplicaId,
        lease: RouterLeaseId,
        error: ApiError,
    ) {
        self.lease_seals.remove(&lease);
        self.event("node.prefill_failed")
            .req(req_id.0)
            .num("replica", replica_id.0.into())
            .num("lease", lease.0)
            .label("error_stage", "prefill")
            .label(
                "error_code",
                match error.code.as_str() {
                    "replica_not_found" => "replica_not_found",
                    "region_import_failed" => "region_import_failed",
                    "vision_not_ready" => "vision_not_ready",
                    "replica_busy" => "replica_busy",
                    "replica_unavailable" => "replica_unavailable",
                    _ => error.kind.default_code(),
                },
            )
            .text("reason", &error.message)
            .warn()
            .emit();
        if self
            .pending_bind_targets
            .get(&req_id)
            .is_some_and(|bind| bind.prefill_lease == lease && bind.replica_id == replica_id)
            && let Some(bind) = self.pending_bind_targets.remove(&req_id)
        {
            self.abort_pending_bind(req_id, lease, bind, error.message);
            return;
        }
        self.enqueue_ctrl(OutboundCtrl::PrefillDone(PrefillDoneMsg {
            handoff: HandoffDesc {
                req_id,
                prefill_node: self.node_id.unwrap_or(NodeId(0)),
                prefill_replica: replica_id,
                prefill_lease: lease,
                first_token: 0,
                first_token_logprob: None,
                sealed_pages: 0,
                tail_pages: Vec::new(),
                state_slots: Vec::new(),
                prompt_usage: PromptUsage::default(),
            },
            sealed: Vec::new(),
            error: Some(error),
        }));
    }

    fn fail_decode_admission(
        &mut self,
        req_id: ReqId,
        lease: RouterLeaseId,
        load_ticket: Option<RouterTicketId>,
        error: String,
    ) {
        self.enqueue_ctrl(OutboundCtrl::KvLoaded(KvLoadedMsg {
            req_id,
            ticket: load_ticket,
            handoff: Some(keel_engine_protocol::TransferId(lease.0)),
            ok: false,
            error: Some(error.clone()),
        }));
        self.send_finish_lease(req_id, lease, Some(error));
    }

    fn on_seal_progress(&mut self, msg: SealProgressMsg) {
        let mut ready_finish = None;
        if let Some(state) = self.lease_seals.get_mut(&msg.lease) {
            if state.req_id != msg.req_id
                || state.epoch != msg.epoch
                || msg.sealed_depth > state.queued_depth
            {
                return;
            }
            if msg.sealed_depth >= state.confirmed_depth {
                state.confirmed_depth = msg.sealed_depth;
                state.confirmed_key = msg.sealed_key;
                state.confirmed_incarnation = msg.sealed_incarnation;
            }
            if msg.rejected.is_some() {
                state.abandoned = true;
            }
            if state.pending_finish.is_some()
                && (state.confirmed_depth >= state.queued_depth || state.abandoned)
            {
                let (mut finish, deadline) = state.pending_finish.take().unwrap();
                self.seal_deadlines.remove(&(deadline, msg.lease));
                if state.abandoned {
                    finish.physical_depth = state.confirmed_depth;
                }
                ready_finish = Some(finish);
            }
        }
        if let Some(finish) = ready_finish {
            self.lease_seals.remove(&msg.lease);
            self.enqueue_ctrl(OutboundCtrl::FinishLease(finish));
        }
    }

    fn sweep_pending_seal_finishes(&mut self) -> usize {
        let now = Instant::now();
        let mut count = 0;
        while let Some(&(deadline, lease)) = self.seal_deadlines.first() {
            if deadline > now {
                break;
            }
            self.seal_deadlines.pop_first();
            if let Some(mut st) = self.lease_seals.remove(&lease)
                && let Some((mut finish, _)) = st.pending_finish.take()
            {
                count += 1;
                self.event("node.seal_timeout")
                    .req(finish.req_id.0)
                    .num("lease", lease.0)
                    .num("confirmed_depth", st.confirmed_depth.into())
                    .warn()
                    .emit();
                finish.physical_depth = st.confirmed_depth;
                self.enqueue_ctrl(OutboundCtrl::FinishLease(finish));
            }
        }
        count
    }

    fn send_finish_lease(&mut self, req_id: ReqId, lease: RouterLeaseId, error: Option<String>) {
        self.event("node.lease_finish_requested")
            .req(req_id.0)
            .num("lease", lease.0)
            .flag("failed", error.is_some())
            .detail()
            .emit();
        self.lease_seals.remove(&lease);
        self.enqueue_ctrl(OutboundCtrl::FinishLease(FinishLeaseMsg {
            output_keys: Vec::new(),
            outputs: 0,
            req_id,
            lease,
            error,
            physical_depth: 0,
            confirmed_tokens: 0,
        }));
    }

    fn send_reclaim_done(&mut self, ticket: RouterTicketId, ok: bool) {
        self.enqueue_ctrl(OutboundCtrl::ReclaimDone(ReclaimDoneMsg { ticket, ok }));
    }

    fn send_handoff_offloaded(
        &mut self,
        req_id: ReqId,
        ticket: keel_engine_protocol::TransferId,
        ok: bool,
    ) {
        self.enqueue_ctrl(OutboundCtrl::HandoffOffloaded(HandoffOffloadedMsg {
            req_id,
            ticket,
            ok,
        }));
    }
}

/// Output keys are optional. The terminal acknowledgment must fit the
/// control queue so the router can release the lease even on long outputs.
fn notify_finish<'a>(
    endpoint: &Endpoint,
    router: impl Into<keel_link::Target<'a>> + Copy,
    message: &FinishLeaseMsg,
    opts: SendOpts,
) -> Result<(), keel_link::Error> {
    match endpoint.send_notify(router, &FINISH_LEASE, message.clone(), opts) {
        Err(keel_link::Error::TooLarge) if !message.output_keys.is_empty() => endpoint.send_notify(
            router,
            &FINISH_LEASE,
            FinishLeaseMsg {
                output_keys: Vec::new(),
                error: message.error.clone(),
                ..*message
            },
            opts,
        ),
        result => result,
    }
}

fn node_capabilities(
    mut caps: keel_engine_protocol::Capabilities,
) -> keel_engine_protocol::Capabilities {
    caps.features
        .push(keel_router::wire::STRIPED_PUSH_V1.into());
    caps.features
        .push(keel_router::wire::ELASTIC_MOVE_V2.into());
    caps
}

/// A decode reservation may include a spare page at an exact boundary.
/// A partial prompt needs one owned source and destination per page kind.
fn valid_tail(
    src: &[(KindId, Vec<RouterSlotRef>)],
    dst: &[(KindId, Vec<RouterSlotRef>)],
    tails: &[(KindId, RouterSlotRef)],
    reserved: &[(KindId, RouterSlotRef)],
    index: usize,
    partial: bool,
) -> bool {
    if !partial {
        return tails.is_empty();
    }
    let matches_slot = |slot: &RouterSlotRef, expected: &RouterSlotRef| {
        // A writable tail can have zero committed bytes. The transfer
        // planner then requires equal capacities and copies the reservation.
        slot == expected
            && slot.span.is_none_or(|s| {
                s.capacity != 0 && s.len <= s.capacity && s.offset.checked_add(s.capacity).is_some()
            })
    };
    tails.len() == src.len()
        && reserved.len() == src.len()
        && src.len() == dst.len()
        && src.iter().enumerate().all(|(i, (kind, table))| {
            !src[..i].iter().any(|(k, _)| k == kind)
                && table
                    .get(index)
                    .is_some_and(|s| tails.iter().any(|(k, t)| k == kind && matches_slot(t, s)))
                && dst
                    .iter()
                    .find(|(k, _)| k == kind)
                    .and_then(|(_, t)| t.get(index))
                    .is_some_and(|s| {
                        reserved
                            .iter()
                            .any(|(k, t)| k == kind && matches_slot(t, s))
                    })
        })
}

fn complete_tables(
    src: &[(KindId, Vec<RouterSlotRef>)],
    dst: &[(KindId, Vec<RouterSlotRef>)],
    end: usize,
) -> bool {
    src.len() == dst.len()
        && src.iter().enumerate().all(|(i, (k, slots))| {
            !src[..i].iter().any(|(kind, _)| kind == k)
                && slots.len() >= end
                && dst
                    .iter()
                    .any(|(key, table)| key == k && table.len() >= end)
        })
}

fn execution_request(job: &mut PreprocessedJob, output: Arc<dyn Output>) -> EngineRequest {
    EngineRequest {
        id: job.req_id.0,
        tokens: std::mem::take(&mut job.tokens),
        media: job
            .media_spans
            .drain(..)
            .map(|m| MediaInput {
                span: (m.start_token, m.end_token),
                digest: m.media_id,
            })
            .collect(),
        sampling: std::mem::take(&mut job.sampling),
        max_new_tokens: job.max_new_tokens.max(1),
        priority: job.priority,
        tenant: std::mem::take(&mut job.tenant),
        top_logprobs: job.logprobs,
        extra: std::mem::take(&mut job.engine_extra).into_bytes(),
        output,
    }
}

fn resolve_ingress(link: &Link, ingress: &IngressReturn) -> Addr {
    let peer = if ingress.proc_name == link.name() {
        Peer::LOCAL
    } else {
        link.peer(&ingress.proc_name)
    };
    Addr {
        peer,
        ep: EpId(ingress.ep_id),
    }
}

fn resolve_proc_ep(link: &Link, proc_name: &str, ep_name: &str) -> Addr {
    let peer = if proc_name == link.name() {
        Peer::LOCAL
    } else {
        link.peer(proc_name)
    };
    Addr {
        peer,
        ep: EpId::of(ep_name),
    }
}

fn replica_error_to_api(err: &ReplicaError) -> ApiError {
    match err {
        ReplicaError::Draining | ReplicaError::Dead(_) => {
            ApiError::unavailable("replica_unavailable", err.to_string())
        }
        ReplicaError::Busy(_) => ApiError::unavailable("replica_busy", err.to_string()),
        ReplicaError::Invalid(_) => ApiError::bad_request("invalid_request", err.to_string()),
        ReplicaError::Duplicate(_) => {
            ApiError::bad_request("duplicate_request_id", err.to_string())
        }
        ReplicaError::OpFault { .. } | ReplicaError::StepFault { .. } => {
            ApiError::upstream("engine_fault", err.to_string())
        }
        ReplicaError::Load => ApiError::upstream("kv_load_failed", err.to_string()),
        ReplicaError::Output(out_err) => output_error_to_api(out_err),
        ReplicaError::Cache(_) => ApiError::overloaded("kv_cache_error", err.to_string()),
        ReplicaError::Submit(_)
        | ReplicaError::Layout(_)
        | ReplicaError::Wake(_)
        | ReplicaError::Notify(_)
        | ReplicaError::Aux(_) => ApiError::internal("replica_error", err.to_string()),
    }
}

fn link_err_to_api(op: &str, err: keel_link::Error) -> ApiError {
    match err {
        keel_link::Error::Timeout => {
            ApiError::timeout(format!("{op}_timeout"), format!("{op} timed out"))
        }
        keel_link::Error::Cancelled => ApiError::cancelled(format!("{op} cancelled")),
        keel_link::Error::Full => {
            ApiError::overloaded(format!("{op}_overloaded"), format!("{op}: {err}"))
        }
        keel_link::Error::NoRoute
        | keel_link::Error::NoEndpoint
        | keel_link::Error::PeerLost
        | keel_link::Error::Closed
        | keel_link::Error::Aborted => {
            ApiError::unavailable(format!("{op}_unavailable"), format!("{op}: {err}"))
        }
        other => ApiError::upstream(format!("{op}_failed"), format!("{op}: {other}")),
    }
}

fn to_engine_slot(slot: RouterSlotRef) -> EngineSlotRef {
    EngineSlotRef {
        region: EngineRegionId(slot.region.0),
        span: slot.span,
        index: slot.index,
    }
}

fn convert_page_tables(
    tables: &[(KindId, Vec<RouterSlotRef>)],
) -> Vec<(KindId, Vec<EngineSlotRef>)> {
    tables
        .iter()
        .map(|(k, slots)| (*k, slots.iter().copied().map(to_engine_slot).collect()))
        .collect()
}

fn convert_kind_slots(slots: &[(KindId, RouterSlotRef)]) -> Vec<(KindId, EngineSlotRef)> {
    slots.iter().map(|&(k, s)| (k, to_engine_slot(s))).collect()
}

fn logical_copy(
    kind: KindId,
    anchor: LogicalAnchor,
    src: RouterSlotRef,
    dst: RouterSlotRef,
) -> LogicalCopy {
    LogicalCopy {
        kind,
        anchor,
        src: to_engine_slot(src),
        dst: to_engine_slot(dst),
    }
}

fn convert_slot_copies(copies: &[SlotCopy]) -> Vec<LogicalCopy> {
    copies
        .iter()
        .map(|c| logical_copy(c.kind, c.anchor, c.src, c.dst))
        .collect()
}

fn count_imminent_pending_handoffs(
    prepared: &HashMap<ReqId, PreparedDecode>,
    early_commits: &HashMap<ReqId, (HandoffCommitMsg, Instant)>,
    rid: ReplicaId,
    now: Option<Instant>,
) -> usize {
    let Some(now) = now else {
        return 0;
    };
    let committed_prepared = prepared
        .values()
        .filter(|p| p.is_imminent_handoff(rid, now))
        .count();
    let fresh_early_commits = early_commits
        .values()
        .filter(|(msg, ts)| {
            msg.replica_id == rid
                && msg.ok
                && now.saturating_duration_since(*ts) <= IMMINENT_HANDOFF_COMMIT_WINDOW
        })
        .count();
    committed_prepared.saturating_add(fresh_early_commits)
}

#[cfg(test)]
mod media_budget_tests {
    use super::*;
    use keel_router::MediaBlobRef;

    #[test]
    fn reserves_full_request_and_checks_each_reply() {
        let blob = MediaBlobRef {
            worker_proc: "test".into(),
            worker_ep: "media".into(),
            worker_link_addr: None,
            blob_id: 1,
            media_id: [2; 16],
            compressed_bytes: 5,
            target_width: 2,
            target_height: 3,
            grid_h: 1,
            grid_w: 1,
        };
        let budget = Budget::new(36);
        let blobs = [blob.clone(), blob.clone()];
        let held = reserve_pixels(&blobs, &budget).unwrap();
        assert_eq!(held.bytes(), 36);
        assert_eq!(
            reserve_pixels(&blobs, &budget).unwrap_err().http_status(),
            503
        );
        drop(held);
        assert_eq!(budget.available(), 36);
        assert_eq!(
            reserve_pixels(&blobs, &Budget::new(35))
                .unwrap_err()
                .http_status(),
            413
        );
        let mut reply = DecodeMediaReply {
            media_id: blob.media_id,
            width: 2,
            height: 3,
            grid_h: 1,
            grid_w: 1,
            rgb8: vec![0; 18],
        };
        assert!(check_pixels(&blob, reply.clone()).is_ok());
        reply.media_id = [3; 16];
        assert!(check_pixels(&blob, reply.clone()).is_err());
        reply.media_id = blob.media_id;
        reply.rgb8.pop();
        assert!(check_pixels(&blob, reply).is_err());
        let mut huge = blob;
        huge.target_height = u32::MAX;
        huge.target_width = u32::MAX;
        assert!(reserve_pixels(&[huge], &budget).is_err());
    }
}

#[cfg(test)]
mod output_prefix_tests {
    use super::OutputPrefix;
    use keel_scheduling::prefix::{CacheDomain, KeySalt, MediaInput, media_digest, page_keys};

    #[test]
    fn oversized_continuation_still_acknowledges_the_lease() {
        use super::{FINISH_LEASE, FinishLeaseMsg, ReqId, RouterLeaseId, notify_finish};
        use keel_link::{Incoming, Limits, Link, LinkConfig, SendOpts};
        let link = Link::new(LinkConfig {
            name: "finish".into(),
            force_encode: true,
            limits: Limits {
                max_body: 64,
                ..Default::default()
            },
            ..Default::default()
        })
        .unwrap();
        let node = link.endpoint("node", Default::default()).unwrap();
        let mut router = link.endpoint("router", Default::default()).unwrap();
        for pages in [1, 128] {
            let message = FinishLeaseMsg {
                outputs: 512,
                output_keys: vec![keel_pages::PageKey(1); pages],
                req_id: ReqId(4),
                lease: RouterLeaseId(13),
                error: None,
                physical_depth: 12,
                confirmed_tokens: 768,
            };
            notify_finish(&node, router.addr(), &message, SendOpts::default()).unwrap();
            link.poll();
            let Some(Incoming::Message(env)) = router.poll() else {
                panic!("missing completion")
            };
            let received = env.take(&FINISH_LEASE).unwrap();
            assert_eq!(received.lease, message.lease);
            assert_eq!(received.req_id, message.req_id);
            assert_eq!(received.outputs, message.outputs);
            assert_eq!(received.physical_depth, message.physical_depth);
            assert_eq!(received.confirmed_tokens, message.confirmed_tokens);
            assert_eq!(received.output_keys.len(), usize::from(pages == 1));
        }
    }

    #[test]
    fn output_keys_include_partial_prompt_media_and_exclude_the_last_sample() {
        let salt = KeySalt::new(
            &CacheDomain {
                page_tokens: 4,
                cache_compat: 1,
                kinds: vec![],
            },
            b"one",
        );
        let media = [MediaInput {
            span: (4, 6),
            digest: [3; 16],
        }];
        let mut expected = Vec::new();
        page_keys(&salt, &(0..16).collect::<Vec<_>>(), &media, &mut expected);
        let continuation = OutputPrefix {
            page: 4,
            previous: expected[0],
            digest: media_digest(4, 8, &media),
            tail: vec![4, 5],
        };
        assert_eq!(
            continuation.complete(&(6..16).collect::<Vec<_>>()),
            expected[1..3]
        );
    }

    #[test]
    fn partial_tail_requires_the_reserved_page_on_both_sides() {
        use super::{KindId, RouterRegionId, RouterSlotRef, valid_tail};
        let slot = |index| RouterSlotRef {
            region: RouterRegionId(1),
            index,
            span: None,
        };
        let k = KindId(0);
        let src = [(k, vec![slot(0), slot(1)])];
        let dst = [(k, vec![slot(2), slot(3)])];
        let check = |tails: &[_], reserved: &[_], index, partial| {
            valid_tail(&src, &dst, tails, reserved, index, partial)
        };
        assert!(check(&[(k, slot(1))], &[(k, slot(3))], 1, true));
        assert!(!check(&[], &[(k, slot(3))], 1, true));
        assert!(!check(&[(k, slot(0))], &[(k, slot(3))], 1, true));
        assert!(!check(&[(k, slot(1))], &[(k, slot(2))], 1, true));
        assert!(!check(&[(k, slot(1))], &[(k, slot(3))], 2, true));
        assert!(check(&[], &[(k, slot(3))], 1, false));
        let mut span_slot = slot(1);
        span_slot.span = Some(keel_pages::pool::Span {
            generation: 9,
            offset: 512,
            capacity: 128,
            len: 0,
        });
        let variable = [(k, vec![slot(0), span_slot])];
        let dest = RouterSlotRef {
            region: RouterRegionId(2),
            ..span_slot
        };
        let target = [(k, vec![slot(2), dest])];
        let check_span = |s| valid_tail(&variable, &target, &[(k, s)], &[(k, dest)], 1, true);
        assert!(check_span(span_slot));
        span_slot.span.as_mut().unwrap().len = 89;
        assert!(!check_span(span_slot));
        span_slot.span.as_mut().unwrap().len = 0;
        span_slot.span.as_mut().unwrap().generation += 1;
        assert!(!check_span(span_slot));
    }

    #[test]
    fn replica_busy_maps_to_retryable_service_unavailable_not_bad_request() {
        let busy = super::ReplicaError::Busy("KV workspace has unconfirmed DMA");
        let api = super::replica_error_to_api(&busy);
        assert_eq!(api.kind, keel_protocol::ErrorKind::ServiceUnavailable);
        assert_eq!(api.code, "replica_busy");
        assert!(api.message.contains("KV workspace has unconfirmed DMA"));
        assert_eq!(super::observe::failure_code(&busy), "replica_busy");

        let invalid = super::ReplicaError::Invalid("request prompt cannot be empty");
        let api_inv = super::replica_error_to_api(&invalid);
        assert_eq!(api_inv.kind, keel_protocol::ErrorKind::InvalidRequest);
        assert_eq!(api_inv.code, "invalid_request");
    }

    #[test]
    fn pending_handoffs_counts_only_committed_or_fresh_early_commits() {
        use super::{
            DeferredDecodeOutput, HandoffCommitMsg, IMMINENT_HANDOFF_COMMIT_WINDOW, IngressReturn,
            PreparedDecode, PreprocessedJob, PromptUsage, ReplicaId, ReqId, RouterLeaseId,
            count_imminent_pending_handoffs,
        };
        use std::collections::{HashMap, HashSet};
        use std::sync::Arc;
        use std::time::{Duration, Instant};

        let now = Instant::now();
        let make_job = |req_id: ReqId| PreprocessedJob {
            req_id,
            trace_id: 0,
            tokenizer_id: None,
            cache_domain: None,
            model_id: "test-model".into(),
            tier: keel_router::TierId::new("default"),
            priority: 0,
            tenant: Vec::new(),
            billing: keel_router::BillingIdentity::default(),
            ingress: IngressReturn {
                proc_name: "gw".into(),
                ep_id: 1,
                link_addr: None,
            },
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
            stream: true,
            include_usage: false,
            logprobs: None,
            tokens: vec![1, 2, 3],
            media_spans: Vec::new(),
            media_blobs: Vec::new(),
            max_new_tokens: 16,
            sampling: Default::default(),
            output_init: Vec::new(),
            stop_strings: Vec::new(),
            engine_extra: Default::default(),
            policy_meta: Vec::new(),
            page_keys: Vec::new(),
            usage_keys: Vec::new(),
            usage_seed: None,
            shared_page_keys: false,
        };
        let make_commit = |req_id: ReqId, replica_id: ReplicaId, ok: bool| HandoffCommitMsg {
            req_id,
            decode_lease: RouterLeaseId(req_id.0),
            replica_id,
            sealed_pages: 0,
            first_token: 42,
            first_token_logprob: None,
            span_lengths: Vec::new(),
            ok,
            error: (!ok).then(|| "failed".into()),
            prompt_usage: PromptUsage::default(),
        };
        let make_prep = |req_id: ReqId, replica_id: ReplicaId, commit: Option<HandoffCommitMsg>| {
            let job = make_job(req_id);
            let deferred = Arc::new(DeferredDecodeOutput::new(0, &job.sampling));
            let commit_received_at = commit.as_ref().map(|_| now);
            PreparedDecode {
                striped_kinds: Vec::new(),
                fanned_pages: HashSet::new(),
                in_flight_wave_fanouts: 0,
                received_at: now,
                source_lease: RouterLeaseId(req_id.0 + 100),
                continuation: None,
                replica_id,
                lease: RouterLeaseId(req_id.0),
                job,
                matched_pages: 0,
                page_tables: Vec::new(),
                boundary_slots: Vec::new(),
                private_slots: Vec::new(),
                deferred,
                prefix_load_done: false,
                pending_shared_tickets: HashSet::new(),
                shared_deadline: None,
                load_failed: false,
                fail_error: None,
                cancelled: false,
                commit,
                commit_received_at,
                frontier_capture: false,
            }
        };

        let rid = ReplicaId(1);
        let other_rid = ReplicaId(2);
        let mut prepared = HashMap::new();
        let mut early_commits = HashMap::new();

        // 1. Pre-reserved decode while Prefill is still running (commit=None): must NOT stall Decode.
        prepared.insert(ReqId(1), make_prep(ReqId(1), rid, None));
        assert_eq!(
            count_imminent_pending_handoffs(&prepared, &early_commits, rid, Some(now)),
            0
        );

        // 2. Committed decode awaiting local prefix/shared/stream init: MUST count for micro-coalesce.
        prepared.insert(
            ReqId(2),
            make_prep(ReqId(2), rid, Some(make_commit(ReqId(2), rid, true))),
        );
        assert_eq!(
            count_imminent_pending_handoffs(&prepared, &early_commits, rid, Some(now)),
            1
        );

        // 3. Failed commit, cancelled, load_failed, and other-replica preparations are excluded.
        prepared.insert(
            ReqId(3),
            make_prep(ReqId(3), rid, Some(make_commit(ReqId(3), rid, false))),
        );
        let mut cancelled = make_prep(ReqId(4), rid, Some(make_commit(ReqId(4), rid, true)));
        cancelled.cancelled = true;
        prepared.insert(ReqId(4), cancelled);
        let mut failed_load = make_prep(ReqId(5), rid, Some(make_commit(ReqId(5), rid, true)));
        failed_load.load_failed = true;
        prepared.insert(ReqId(5), failed_load);
        prepared.insert(
            ReqId(6),
            make_prep(
                ReqId(6),
                other_rid,
                Some(make_commit(ReqId(6), other_rid, true)),
            ),
        );
        assert_eq!(
            count_imminent_pending_handoffs(&prepared, &early_commits, rid, Some(now)),
            1
        );

        // 4. Fresh out-of-order HandoffCommit (ok=true) counts; stale or failed early commits do not.
        early_commits.insert(ReqId(7), (make_commit(ReqId(7), rid, true), now));
        early_commits.insert(ReqId(8), (make_commit(ReqId(8), rid, false), now));
        early_commits.insert(
            ReqId(9),
            (
                make_commit(ReqId(9), rid, true),
                now.checked_sub(IMMINENT_HANDOFF_COMMIT_WINDOW + Duration::from_millis(5))
                    .unwrap_or(now),
            ),
        );
        let expected_stale = usize::from(
            now.checked_sub(IMMINENT_HANDOFF_COMMIT_WINDOW + Duration::from_millis(5))
                .is_none(),
        );
        assert_eq!(
            count_imminent_pending_handoffs(&prepared, &early_commits, rid, Some(now)),
            2 + expected_stale
        );
        // 5. Committed preparation older than IMMINENT_HANDOFF_COMMIT_WINDOW stops stalling Decode.
        if let Some(stale_ts) =
            now.checked_sub(IMMINENT_HANDOFF_COMMIT_WINDOW + Duration::from_millis(5))
        {
            let mut stale_prep = make_prep(ReqId(10), rid, Some(make_commit(ReqId(10), rid, true)));
            stale_prep.commit_received_at = Some(stale_ts);
            prepared.insert(ReqId(10), stale_prep);
            assert_eq!(
                count_imminent_pending_handoffs(&prepared, &early_commits, rid, Some(now)),
                2
            );
        }
        assert_eq!(
            count_imminent_pending_handoffs(&prepared, &early_commits, rid, None),
            0
        );
    }
}
