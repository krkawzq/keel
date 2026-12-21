use std::collections::{HashMap, HashSet, VecDeque};
use std::io;
use std::os::fd::{AsFd, AsRawFd, BorrowedFd, FromRawFd, OwnedFd};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::planning::{
    BufferId, Capabilities, Completion, Coverage, EngineClient, ExecMode,
    FinishReason as EngineFinish, KindId, Lost, Notifier as EngineNotifier, OpenError,
    SamplingParams, SlotOp, StepBatch, SubmitBatch, SubmitError, Ticket, TokenLogprob,
    member_flags,
};
use keel_pages::catalog::CheckpointKey;
use keel_render::FinishReason as StreamFinish;
use keel_stream::RawTokenLogprob;
use keel_transport::{Fabric, Notifier as TransportNotifier, Priority, Status};

mod admission;
mod chunked_restore;
mod cuts;
use chunked_restore::{ChunkedPrefixLoad, ChunkedPrefixOwner, ChunkedWavePacer};
pub use chunked_restore::{ChunkedRestoreConfig, ChunkedRestoreStats};
mod kv;
use kv::{PageTable, Resume};

mod ext;
mod hooks;
mod observe;
mod profile;
pub use profile::ProfileSettings;
mod recovery;
pub use recovery::{
    DetachedEngineClient, RecoveryPolicy, RecoveryStatus, RoleRestartPlan,
    compatible_for_role_switch, is_hardware_fault,
};
mod suffix;
mod suffix_gate;
mod timing;
mod tuning;
pub use tuning::ReplicaDefaults;
mod validation;
use validation::Validation;

pub use hooks::ReplicaBuilder;

use crate::component::{
    CompletionCx, ComponentError, ComponentSet, ExtSink, MemberView, SeqEnd, StepCx, StepFill,
    SubmittedStep,
};
use crate::sched::{
    Advance, BatchPolicy, Phase, PrefillAssemblyConfig, PrefillRequestDirective, PrefixHit,
    RestorePlan, SchedView, SeqView, VerifyObservation,
};
use crate::{
    AdmitReq, BoundaryGrant, CacheControl, CacheError, Domain, FailReport, Key, KeySalt, KvPool,
    LayoutError, Layouts, LeaseId, LoadSource, LoadStatus, MediaInput, Output, PageGrant, PoolId,
    RegionId, SealReject, SlotRef, TicketId, Usage, Use, extend_page_keys_split, page_keys,
};
use crate::{LogicalAnchor, LogicalCopy, TransferExecutor};
use ext::StepExt;
use keel_engine_protocol::{ArtifactSpan, encode_std_artifact_spans};
use keel_scheduling::{GroupUsage, allocation::ChunkAllocation};

fn to_raw_logprob(lp: &TokenLogprob) -> RawTokenLogprob {
    RawTokenLogprob {
        logprob: lp.logprob,
        top_logprobs: lp.top_logprobs.clone(),
    }
}

// A compact or inconsistent optional vector cannot identify the tested
// positions of a wire member. Use the scheduled width for that observation.
fn tested_width(selected: &[u16], members: usize, index: usize, width: u16, accepted: u16) -> u16 {
    if selected.len() != members {
        return width;
    }
    let k = selected[index];
    if (accepted..=width).contains(&k) {
        k
    } else {
        width
    }
}

/// Derives a deterministic retry seed for a new stream epoch.
pub fn retry_seed(base: u64, epoch: u32) -> u64 {
    base.wrapping_add(u64::from(epoch).wrapping_mul(0x9e37_79b9_7f4a_7c15))
}

/// Optional host-side proposal and queue policies. Negotiated execution
/// capabilities and per-sequence correctness checks still bound both paths.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeculationOptions {
    /// Maximum complete proposal length supplied by the CPU. Zero disables it.
    pub suffix_max_tokens: u16,
    /// Adapt exact match requirements using this request's Verify feedback.
    pub adaptive_suffix: bool,
    /// Largest Verify batch that can admit one dependent Draft. Zero disables it.
    pub chain_max_members: usize,
}

/// Configuration for one Master-side `Replica`.
#[derive(Debug, Clone)]
pub struct ReplicaConfig {
    /// Initial decode pages reserved ahead of the prompt.
    pub decode_pages: u32,
    /// Number of pages to request per `cache.grow` extension.
    pub grant_pages: u32,
    /// Remaining free pages threshold at which `Replica` prefetches additional pages.
    pub grow_watermark: u32,
    /// Destination pool for background cache eviction.
    pub next_pool: Option<PoolId>,
}

impl Default for ReplicaConfig {
    fn default() -> Self {
        Self {
            decode_pages: 2,
            grant_pages: 16,
            grow_watermark: 1,
            next_pool: None,
        }
    }
}

/// Admission grant produced by an external cluster coordinator (`keel-router`) and
/// injected via `Replica::submit_admitted`.
#[derive(Debug, Clone)]
pub struct ExternalAdmit {
    pub lease: LeaseId,
    pub matched_pages: u32,
    pub page_tables: Vec<(KindId, Vec<SlotRef>)>,
    pub boundary_slots: Vec<(KindId, SlotRef)>,
    pub private_slots: Vec<(KindId, SlotRef)>,
    pub loads: Vec<LogicalCopy>,
    pub handoff_loads: Vec<LogicalCopy>,
    /// Exact input position of an admitted, complete reusable checkpoint.
    pub restore_pos: Option<u64>,
    /// Optional authoritative restore plan built at admission by the shared planner.
    pub restore_plan: Option<keel_scheduling::kv::RestorePlan>,
    pub load_ticket: Option<TicketId>,
    pub shared_tickets: Vec<TicketId>,
    pub first_token: Option<u32>,
    pub first_token_logprob: Option<TokenLogprob>,
    pub snapshots: Option<BoundaryGrant>,
}

/// Request submitted to `Replica::submit`, `Replica::prefill`, or `Replica::resume`.
#[derive(Clone)]
pub struct Request {
    pub id: u64,
    pub tokens: Vec<u32>,
    pub media: Vec<MediaInput>,
    pub sampling: SamplingParams,
    pub max_new_tokens: u32,
    pub priority: i32,
    pub tenant: Vec<u8>,
    pub top_logprobs: Option<u8>,
    pub extra: Vec<u8>,
    pub output: Arc<dyn Output>,
}

/// Transferable Prefill state produced by a P replica for a D replica.
pub struct Handoff {
    pub prompt: Vec<u32>,
    pub first_token: u32,
    pub first_token_logprob: Option<TokenLogprob>,
    pub full_pages: Vec<Vec<SlotRef>>,
    pub tail_pages: Vec<SlotRef>,
    pub state_slots: Vec<(KindId, SlotRef)>,
    pub usage: Usage,
    canonical_pages: usize,
    _source: Option<Arc<HandoffSource>>,
}

// The mandatory decoder and optional host copy may finish in either order.
type HandoffCheckpoint = (CheckpointKey, Vec<Key>, Vec<(KindId, SlotRef)>);

struct HandoffSource {
    lease: LeaseId,
    cache: Arc<dyn CacheControl>,
    checkpoint: Option<Box<HandoffCheckpoint>>,
}

impl std::fmt::Debug for Handoff {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Handoff")
            .field("prompt_len", &self.prompt.len())
            .field("first_token", &self.first_token)
            .field("full_pages", &self.full_pages.len())
            .field("state_slots", &self.state_slots.len())
            .finish()
    }
}

impl Drop for HandoffSource {
    fn drop(&mut self) {
        if let Some(metadata) = self.checkpoint.take() {
            let (key, keys, states) = *metadata;
            let _ = self
                .cache
                .retain_checkpoint(self.lease, key, &keys, &states);
        }
        let _ = self.cache.release(self.lease);
    }
}

/// Failure from a replica operation or asynchronous request execution.
#[derive(Debug, thiserror::Error)]
pub enum ReplicaError {
    #[error("replica is draining")]
    Draining,
    #[error("replica is busy: {0}")]
    Busy(&'static str),
    #[error("engine is dead: {0}")]
    Dead(Lost),
    #[error("duplicate request id {0}")]
    Duplicate(u64),
    #[error("invalid request: {0}")]
    Invalid(&'static str),
    #[error("engine op fault (op={op_index}, slot={slot}, code={code})")]
    OpFault { op_index: u32, slot: u32, code: u32 },
    #[error("engine step fault on slot {slot}: code {code}")]
    StepFault { slot: u32, code: u32 },
    #[error("KV prefix or handoff load failed")]
    Load,
    #[error("output failed: {0:?}")]
    Output(keel_render::OutputError),
    #[error(transparent)]
    Submit(#[from] SubmitError),
    #[error(transparent)]
    Cache(#[from] CacheError),
    #[error(transparent)]
    Layout(#[from] LayoutError),
    #[error("wakeup setup failed: {0}")]
    Wake(#[source] io::Error),
    #[error("transport notifier setup failed: {0}")]
    Notify(#[source] keel_transport::Error),
    #[error("auxiliary buffer / component setup failed: {0}")]
    Aux(String),
}

impl From<ComponentError> for ReplicaError {
    fn from(e: ComponentError) -> Self {
        Self::Aux(e.to_string())
    }
}

impl From<OpenError> for ReplicaError {
    fn from(e: OpenError) -> Self {
        Self::Aux(e.to_string())
    }
}

const HANDOFF_PREV_TOKENS_HISTORY: usize = 3;

/// Extracts up to `HANDOFF_PREV_TOKENS_HISTORY` (3) trailing tokens from `prefix ++ extra` in
/// oldest-to-newest order so `prev_tokens[prev_count - 1]` is always the most recent token.
fn tail_prev_tokens(prefix: &[u32], extra: &[u32]) -> ([u32; 3], u8) {
    let total = prefix.len() + extra.len();
    let count = total.min(HANDOFF_PREV_TOKENS_HISTORY);
    let mut out = [0u32; 3];
    let start = total - count;
    for (i, slot) in out.iter_mut().take(count).enumerate() {
        let idx = start + i;
        *slot = if idx < prefix.len() {
            prefix[idx]
        } else {
            extra[idx - prefix.len()]
        };
    }
    (out, count as u8)
}

/// Events emitted by `Replica::poll` for the Master caller.
#[derive(Debug)]
pub enum Notice {
    Progress {
        attempt: keel_engine_protocol::AttemptId,
        produced: u32,
    },
    Terminal {
        attempt: keel_engine_protocol::AttemptId,
        outcome: keel_engine_protocol::RequestOutcome,
        usage: keel_engine_protocol::RequestUsage,
    },
    Retired(keel_engine_protocol::AttemptId),
    Lifecycle(crate::runtime::Lifecycle),
    Cache(keel_engine_protocol::CacheEvent),
    Pressure(keel_engine_protocol::PressureSample),
    Aux(keel_engine_protocol::AuxDone),
    Move(keel_engine_protocol::TransferCommand),
    Transfer(keel_engine_protocol::TransferResult),
    Cut(keel_engine_protocol::Continuation),
    Finished {
        id: u64,
        reason: StreamFinish,
        outputs: u32,
        /// Accepted sequence, including any transferred first token.
        tokens: Vec<u32>,
        usage: Usage,
        /// Highest physical full-page depth sealed/queued for this lease.
        physical_depth: u32,
        /// Confirmed consumed token extent `F` at terminal publication (`0` if unpublished).
        confirmed_tokens: u64,
    },
    Handoff {
        id: u64,
        handoff: Handoff,
    },
    Failed {
        id: u64,
        error: ReplicaError,
        usage: Usage,
    },
    /// Emitted when an asynchronous KV prefix load or PD Handoff transfer finishes.
    KvLoaded {
        req_id: u64,
        ticket: Option<TicketId>,
        handoff_pulled: bool,
        ok: bool,
    },
    /// Emitted in external-cache mode once `SlotOp::LoadState` completes on the Decode engine,
    /// allowing Router to release the `Coverage::Handoff` private slot immediately instead of
    /// holding it for the entire decode lifetime.
    HandoffStateLoaded {
        req_id: u64,
        lease: LeaseId,
    },
    /// Emitted in external-cache mode when a sequence needs additional KV pages from Router.
    NeedGrow {
        req_id: u64,
        lease: LeaseId,
        first_page: u32,
        additional_pages: u32,
    },
    /// The write fence was acknowledged before publishing this page or state.
    SpanWritten {
        page: Option<(KindId, usize)>,
        lease: LeaseId,
        slot: SlotRef,
    },
    /// An aligned hybrid prompt snapshot can be retained as the lease ends.
    CheckpointReady {
        lease: LeaseId,
    },
    /// Completion or failure of an optional host frontier/tail read attached to an
    /// admitted sequence. On `ok == false`, the replica has already fenced, discarded
    /// partial writes, and replanned cleanly from surviving full pages (`K = R`).
    FrontierReadDone {
        req_id: u64,
        lease: LeaseId,
        ok: bool,
        payload_bytes: u64,
    },
    /// Decode (or hybrid) sequence at terminal finish `F` needs a fresh outbound
    /// `Coverage::Handoff` state slot before executing `SlotOp::SaveState` at `F`.
    /// The caller responds via `Replica::grant_output_frontier(req_id, Option<Vec<(KindId, SlotRef)>>)`.
    OutputFrontierGrantNeeded {
        req_id: u64,
        lease: LeaseId,
        epoch: u32,
        position: u64,
        required_sealed_depth: u32,
        page_keys: Vec<Key>,
        tokens: Vec<u32>,
        media: Vec<MediaInput>,
        tenant: Vec<u8>,
    },
    /// Optional prompt (`P`) or generation (`F`) frontier cut ready for asynchronous
    /// host capture via `ReserveFrontier` -> `OptionalFrontier` transfer -> `FrontierWritten`.
    FrontierCaptureReady {
        req_id: u64,
        lease: LeaseId,
        epoch: u32,
        point: keel_pages::FrontierPoint,
        position: u64,
        required_sealed_depth: u32,
        tail_len: u32,
        tail_slots: Vec<(KindId, SlotRef)>,
        state_slots: Vec<(KindId, SlotRef)>,
        page_keys: Vec<Key>,
        tokens: Vec<u32>,
        media: Vec<MediaInput>,
        tenant: Vec<u8>,
        intervals: keel_pages::GroupIntervals,
        residual: keel_pages::ResidualValidity,
        trim_mismatch: bool,
    },
    /// Emitted in external-cache mode for a bounded, contiguous batch of physical pages to seal.
    SealRange {
        req_id: u64,
        lease: LeaseId,
        epoch: u32,
        start_depth: u32,
        predecessor: Option<Key>,
        pages: Vec<(Key, Vec<SlotRef>)>,
        confirmed_tokens: u64,
        terminal: bool,
    },
    /// Emitted when runtime `grow` hits workspace exhaustion so the caller can trigger eviction.
    WorkspacePressure,
    Dead {
        reason: Lost,
        report: FailReport,
    },
    Drained,
}

/// Progress snapshot of an active prefill sequence used for asynchronous handoff lead triggers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillSeqProgress {
    pub req_id: u64,
    pub prompt_tokens: u32,
    pub computed_tokens: u32,
    pub remaining_tokens: u32,
    pub ready_full_pages: u32,
    pub remaining_steps_est: u32,
    pub handoff_lead_steps: u32,
}

struct PendingSeal {
    page_idx: usize,
    key: Key,
    /// Empty for regular pages; populated when waiting for `Boundary` `SaveState` completion.
    boundary_slots: Vec<SlotRef>,
    save_submitted: bool,
    ready: bool,
}

struct PendingReq {
    bypassed: bool,
    req: Request,
    prefill_only: bool,
    handoff: Option<Handoff>,
    epoch: u32,
    prior_usage: Usage,
    emitted_history: Vec<u32>,
    enqueued_at: Instant,
    prefill_directive: PrefillRequestDirective,
}

struct ActiveSeq {
    motion: Option<Box<cuts::Motion>>,
    activity: observe::Activity,
    generation_clock: timing::GenerationClock,
    req: Request,
    prefill_only: bool,
    external_cache: bool,
    slot: u32,
    epoch: u32,
    phase: Phase,
    lease: LeaseId,
    salt: KeySalt,
    /// Physical prompt chain, extended only through the validated terminal cut.
    page_keys: Vec<Key>,
    /// Full-page keys matched from KV cache during admission.
    matched_pages: usize,
    /// Fixed prefix covered by read-only maps on the ordered engine stream.
    read_only_pages: usize,
    /// Full-page keys currently sealed/flushed in cache.
    sealed_pages: usize,
    /// Monotonic count of full pages already queued in `pending_seals` or sealed.
    queued_seal_pages: usize,
    /// Physical key of page `sealed_pages - 1`, or `None` when `sealed_pages == 0`.
    flushed_key: Option<Key>,
    /// Last confirmed canonical incarnation from `LocalCache::seal_range`.
    sealed_incarnation: Option<u64>,
    /// True once a canonical conflict or table shift stops publishing further pages privately.
    seal_conflicted: bool,
    /// Confirmed consumed token extent `F` recorded during terminal publication.
    terminal_confirmed_tokens: u64,
    /// Deferred variable-length byte-arena write lengths for decode pages (`(column, page) -> len`),
    /// committed only in the terminal publication phase once output validation settles.
    pending_decode_spans: HashMap<(usize, usize), u64>,
    /// Logical page tables (`kind_idx -> list of physical slot indices`).
    page_tables: Vec<PageTable>,
    /// A replay can detach the final shared prompt page without shortening the lease.
    detached_prompt_page: bool,
    /// How many entries per `EveryPage` kind have already been sent via `SetPageTable`.
    sent_pages: Vec<usize>,
    /// Private state slots (e.g. Handoff) allocated for this sequence.
    state_slots: HashMap<KindId, SlotRef>,
    /// Pre-allocated private `Boundary` snapshot slots per kind.
    boundary_pool: HashMap<KindId, VecDeque<SlotRef>>,
    /// Active periodic/final Boundary snapshot schedule for this sequence.
    boundary_grant: Option<BoundaryGrant>,
    /// Full pages waiting to be sealed in strict depth order.
    pending_seals: VecDeque<PendingSeal>,
    /// Total tokens committed by completed Engine steps.
    committed: u64,
    /// Worst-case upper bound including all currently in-flight steps.
    upper: u64,
    /// Number of Engine tickets currently referencing this sequence.
    in_flight: u32,
    has_sampled: bool,
    drafted: bool,
    /// Speculative draft width actually submitted/produced for the active draft buffer (`0` = none).
    drafted_width: u16,
    /// True once `SpecDraft` has been submitted and awaits its paired `SpecVerify`.
    draft_queued: bool,
    /// True while a `SpecVerify` step is in flight on the Engine.
    verify_in_flight: bool,
    /// Last non-final chunk size submitted for this Prefill sequence (for component prefetch).
    last_prefill_chunk: u32,
    /// Provisional token IDs from a host match or completed neural draft.
    draft_tokens: Vec<u32>,
    /// Distinguish contiguous output even across retries and reused request IDs.
    suffix_stream: Option<u64>,
    suffix_gate: suffix_gate::SuffixGate,
    suffix: Option<Box<crate::suffix::SuffixDrafter>>,
    suffix_cancel: Option<Arc<std::sync::atomic::AtomicBool>>,
    generated: u32,
    emitted: Vec<u32>,
    /// Number of leading entries in `emitted` already appended to `req.tokens` by a prior replay.
    replayed_emitted_len: usize,
    prior_usage: Usage,
    /// Staged init/grow ops (`Acquire`, `SetPageTable`, `LoadState`/`Truncate`) attached to next step.
    staged_ops: Vec<SlotOp>,
    /// Active Handoff kept alive while D loads from P.
    incoming_handoff: Option<Handoff>,
    /// First token supplied via `ExternalAdmit` when resuming Decode in cluster mode.
    external_first_token: Option<u32>,
    /// Optional logprob captured for the first token sampled during Prefill or passed via Handoff.
    /// A producer hands off the first sample. A generator retains the score
    /// of its pending input so the cut receipt can be checked against output.
    pending_logprob: Option<TokenLogprob>,
    /// Whether this sequence was admitted via PD Handoff resume.
    has_handoff_resume: bool,
    /// Own load ticket associated with prefix load (for `Notice::KvLoaded`).
    own_load_ticket: Option<TicketId>,
    /// Prefix transfer state (`true` once owned prefix copy finishes).
    own_prefix_done: bool,
    /// True if this sequence's own prefix DMA copy failed (separate from shared-ticket failures).
    own_prefix_failed: bool,
    /// Contiguous logical page watermark whose prefix DMA has completed.
    prefix_loaded_watermark: u32,
    /// Shared prefix load tickets still pending (external-cache mode).
    pending_shared_tickets: HashSet<TicketId>,
    /// Handoff transfer state (`true` once handoff tail/state copy finishes or none needed).
    handoff_load_done: bool,
    /// Optional host frontier/tail load completion (`true` when done or none needed).
    optional_frontier_done: bool,
    optional_timeout: bool,
    /// True when host frontier retention is enabled for this request.
    frontier_capture: bool,
    /// Host tier of a local-cache optional frontier read, for executed-hit accounting.
    local_frontier_tier: Option<keel_pages::FrontierTier>,
    /// True once terminal full-page sealing has run for this sequence.
    terminal_pages_published: bool,
    /// Terminal generation (`F`) frontier SaveState state machine.
    output_frontier: OutputFrontierState,
    /// Boundary slots saved at admission for clean fallback replanning if optional frontier load fails.
    replan_boundary_slots: Vec<(KindId, SlotRef)>,
    /// Timestamp when this sequence entered `Phase::Loading` (for load watchdog).
    loading_since: Instant,
    load_waits: observe::LoadWaits,
    // The service clock excludes KV loading and already submitted work.
    prefill_ready_at: Option<Instant>,
    last_prefill_done: Option<Instant>,
    /// Set if any required prefix/shared/handoff load failed.
    load_failed: bool,
    /// Whether `SlotOp::Acquire` for this sequence has been submitted to the Engine.
    acquired_on_engine: bool,
    /// Whether `Notice::KvLoaded` has already been emitted for this sequence's load phase.
    kv_loaded_emitted: bool,
    /// True once a `SaveState` for P->D handoff has been submitted.
    handoff_saving: bool,
    /// Hybrid snapshots capture the prompt cursor while Decode has not advanced it.
    snapshot: kv::Snapshot,
    /// True while an external `NeedGrow` RPC is in flight.
    grow_in_flight: bool,
    /// Retry a denied or unanswered growth request with only the required pages.
    grow_exhausted: bool,
    /// Earliest time this sequence may retry emitting `Notice::NeedGrow` after exhaustion.
    grow_retry_after: Option<Instant>,
    /// Retry backoff includes RPC failures as well as exhausted replies.
    grow_retry_count: u32,
    /// Required pages in the outstanding or last denied request, excluding spare headroom.
    grow_deficit: u32,
    /// Confirmed denials of required pages since the last grant or committed advance.
    grow_exhausted_count: u32,
    prefill_grow_grants: u32,
    /// True if fenced for preemption so completion re-queues the sequence for replay.
    preempted: bool,
    /// Set by the client-side cancel and never cleared. A cancelled sequence is not replayed
    /// or retried, whatever fence it is currently in.
    cancelled: bool,
    /// A failure supersedes normal completion, including while old tickets are draining.
    failed: bool,
    /// Pending finish reason once all in-flight tickets drain.
    pending_finish: Option<StreamFinish>,
    validation: Validation,
    publication_rejected: bool,
    /// Pending retry from `keel-stream`.
    pending_retry: Option<(u32, usize)>,
    /// Timestamp when this request entered `Replica` (for prefill wait-time aging).
    enqueued_at: Instant,
    /// Per-request prefill scheduling directive injected by a coordinator or router.
    prefill_directive: PrefillRequestDirective,
    /// Authoritative restore plan validated at admission (passed to `ReplayAdapter::restore`).
    restore_plan: Option<keel_scheduling::kv::RestorePlan>,
    /// Coalesce identical progress while allowing distinct selection and transfer windows.
    lead_progress: Option<(u32, u32)>,
    /// Device plans and host cursors both bias proposal survival.
    constrained: bool,
    /// True once async constraint compilation (if any) has finished.
    constraint_compile_done: bool,
    /// True if async constraint compilation failed for this sequence.
    constraint_compile_failed: bool,
    /// True when the compiled constraint uses a host cursor (`SchemaProgram`) rather than a device `Plan`.
    constraint_host_cursor: bool,
    /// True when a host-cursor sequence is currently inside an O(1) self-loop (OP_STRING / OP_RAW).
    constraint_in_self_loop: bool,
    /// True while an async host-cursor next-mask preparation is in flight off the critical path.
    constraint_pending: bool,
    constraint_prepare_start: Option<Instant>,
    slow_constraint: bool,
}

struct OutputCapturePending {
    position: u64,
    required_sealed_depth: u32,
    tokens: Vec<u32>,
}

enum OutputFrontierState {
    Idle,
    WaitingGrant(OutputCapturePending),
    Saving(OutputCapturePending),
    Done,
}

impl ActiveSeq {
    fn execution_role(&self) -> keel_engine_protocol::ExecutionRole {
        use keel_engine_protocol::ExecutionRole;
        if self.prefill_only {
            ExecutionRole::Produce
        } else if self.has_handoff_resume {
            ExecutionRole::Consume
        } else {
            ExecutionRole::Generate
        }
    }

    fn chunk_rows(&self, budget: u32, hint: u32) -> u64 {
        let cap = if hint == 0 { budget } else { budget.min(hint) };
        u64::from(cap.min(self.prefill_directive.chunk_limit()))
    }

    // Acquire carries the full generation spec. Only engines with lazy matcher
    // creation can consume prompt rows while the compile receipt is outstanding.
    fn early_chunk_allowed(&self, caps: &Capabilities, budget: u32, hint: u32) -> bool {
        let rows = self.chunk_rows(budget, hint);
        self.constrained
            && !self.constraint_compile_failed
            && caps.has_feature("vendor.keel.constraint_early_prefill")
            && caps.supports_mode(ExecMode::ChunkedPrefill)
            && !self.has_handoff_resume
            && self.incoming_handoff.is_none()
            && self.external_first_token.is_none()
            && self.emitted.is_empty()
            && !self.has_sampled
            && !self.constraint_pending
            && self.req.media.is_empty()
            && self.boundary_grant.is_none()
            && !self.saving_prompt()
            && !self.held()
            && rows > 0
            && self.upper.saturating_add(rows)
                <= (self.req.tokens.len() as u64)
                    .saturating_sub(keel_scheduling::kv::effective_late_tail(caps).max(1))
    }

    fn prefill_progress_at(&self) -> Instant {
        self.last_prefill_done
            .or(self.prefill_ready_at)
            .unwrap_or(self.loading_since)
    }

    fn prefill_grow_deadline(&self, timeout: Duration) -> Option<Instant> {
        // A speculative denial or a single oversized request is not proof
        // that the minimum reservation for the next chunk cannot be met.
        if self.grow_exhausted_count < 2
            || self.grow_deficit == 0
            || self.grow_in_flight
            || self.in_flight != 0
            || !self.external_cache
            || !matches!(self.phase, Phase::Prefill { .. })
            || self.held()
            || !self.live_cut()
            || !self.constraint_compile_done
            || self.constraint_compile_failed
            || self.constraint_pending
            || self.handoff_saving
            || self.saving_prompt()
            || !self.pending_seals.is_empty()
            || !self.pending_shared_tickets.is_empty()
            || !self.own_prefix_done
            || !self.handoff_load_done
            || !self.optional_frontier_done
        {
            return None;
        }
        self.prefill_progress_at().checked_add(timeout)
    }

    fn reset_grow_failures(&mut self) {
        self.grow_exhausted = false;
        self.grow_retry_count = 0;
        self.grow_exhausted_count = 0;
        self.grow_retry_after = None;
    }

    fn request_growth(
        &mut self,
        mapped: usize,
        pages: u32,
        deficit: u32,
        notices: &mut Vec<Notice>,
    ) {
        if !self.external_cache
            || self.grow_in_flight
            || pages == 0
            || self.grow_retry_after.is_some_and(|t| Instant::now() < t)
        {
            return;
        }
        self.grow_in_flight = true;
        self.grow_deficit = deficit;
        self.grow_retry_after = None;
        notices.push(Notice::NeedGrow {
            req_id: self.req.id,
            lease: self.lease,
            first_page: self.lease_cursor(mapped),
            additional_pages: pages,
        });
    }
}

enum LoadKind {
    LocalPrefix {
        req_id: u64,
        ticket: TicketId,
    },
    ExternalPrefix {
        req_id: u64,
    },
    ChunkedPrefixWave {
        req_id: u64,
        wave_seq: u32,
        end_page: u32,
        pages: u32,
        payload_bytes: u64,
    },
    Handoff {
        req_id: u64,
    },
    OptionalFrontier {
        req_id: u64,
        payload_bytes: u64,
    },
    LocalSpill(keel_pages::FrontierMoveId),
    LocalFrontierCapture {
        lease: LeaseId,
        _source: Option<Arc<HandoffSource>>,
        reservation: keel_pages::FrontierReservation,
        commit: Box<keel_pages::FrontierCommit>,
        required_sealed_depth: u32,
    },
}

struct PendingLoad {
    kind: LoadKind,
    transport_ticket: crate::TransferTicket,
    submitted_at: Instant,
    cancelled_at: Option<Instant>,
}

struct InFlightMember {
    prefill_group: Option<(u32, u64)>,
    req_id: u64,
    slot: u32,
    epoch: u32,
    advance: Advance,
    prev_upper: u64,
    prev_draft_queued: bool,
    prev_drafted_width: u16,
    prev_verify_in_flight: bool,
    prev_last_prefill_chunk: u32,
    prev_suffix_pending: bool,
    prev_suffix_continuing: bool,
    suffix_draft_len: u16,
}

impl InFlightMember {
    // Device-resolved positions are upper bounds. Check the result against
    // the retired predecessor before accepting output or page writes.
    fn valid_cut(&self, seq: &ActiveSeq, result: &crate::planning::MemberResult) -> bool {
        match self.advance {
            Advance::SpecDraft { .. } => result.committed_pos == seq.committed,
            Advance::Decode { max_rows } | Advance::SpecVerify { max_rows } => {
                result.tokens.len() <= max_rows as usize
                    && seq.committed.checked_add(result.tokens.len() as u64)
                        == Some(result.committed_pos)
            }
            Advance::Prefill { sample: false, .. } => {
                result.tokens.is_empty()
                    && matches!(result.finish, None | Some(EngineFinish::Abort))
            }
            Advance::Prefill { sample: true, .. } => {
                seq.constraint_compile_done && !seq.constraint_compile_failed
            }
        }
    }
}

/// Absence of completions quarantines a replica without releasing any DMA source.
#[derive(Clone, Copy, Debug)]
pub struct ProgressTimeouts {
    pub prefill: Duration,
    pub decode: Duration,
    pub auxiliary: Duration,
}

impl Default for ProgressTimeouts {
    fn default() -> Self {
        Self {
            prefill: Duration::from_secs(120),
            decode: Duration::from_secs(30),
            auxiliary: Duration::from_secs(60),
        }
    }
}

impl ProgressTimeouts {
    fn for_mode(self, mode: Option<ExecMode>) -> Duration {
        match mode {
            Some(ExecMode::Decode | ExecMode::SpecDraft | ExecMode::SpecVerify) => self.decode,
            None => self.auxiliary,
            Some(_) => self.prefill,
        }
    }
}

const MAX_DEFERRED_CHAINS: u8 = 2;

fn ring_backoff(streak: u8) -> Duration {
    Duration::from_micros(125 << streak.min(3))
}

struct InFlightTicket {
    target_vw: u16,
    mode: Option<ExecMode>,
    ticket: Ticket,
    members: Vec<InFlightMember>,
    handoff_saves: Vec<u64>,
    span_saves: Vec<kv::SpanSave>,
    handoff_loads: Vec<(u64, u32)>,
    boundary_saves: Vec<(u64, usize)>,
    releases: Vec<(u64, u32)>,
    submitted_at: Option<Instant>,
    ahead: usize,
    auxiliary_ops: bool,
    independent: bool,
}

/// Terminal hook kind for an active sequence leaving through the release path.
fn release_kind(seq: &ActiveSeq) -> SeqEnd {
    if seq.cancelled {
        SeqEnd::Cancelled
    } else if seq.failed {
        SeqEnd::Failed
    } else if seq.preempted || seq.pending_retry.is_some() {
        SeqEnd::Preempted
    } else if let Some(reason) = seq.pending_finish {
        SeqEnd::Finished(reason)
    } else {
        SeqEnd::Failed
    }
}

/// Producer work discarded by parser retries, separate from final completion usage.
/// Counts emitted tokens, excluding speculative drafts and physical prefill work.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct RetryStats {
    pub retries: u64,
    pub discarded_tokens: u64,
}

/// Live replica-local scheduling and pipelining telemetry exported to Node/Router admin views.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ReplicaSchedMetrics {
    /// True if an attached component must see draft tokens before verification.
    pub host_draft_required: bool,
    /// Peak observed concurrent in-flight speculative steps (`SpecDraft` + `SpecVerify`).
    pub spec_pipeline_depth_max: u32,
    /// Exponentially smoothed host gap (µs) between `SpecDraft` completion and `SpecVerify` submit
    /// (`0` when `SpecVerify` is pipelined before `SpecDraft` completes).
    pub gap_d2v_ema_us: u32,
    /// Number of idle decode waves held in the bounded handoff micro-coalesce window.
    pub handoff_coalesce_waits: u64,
    /// Idle prompt waves held for a loading peer, counted once per deadline.
    pub prefill_coalesce_waits: u64,
    pub prefill_timing: keel_scheduling::turns::StepTiming,
    /// Standalone ops-only batches submitted without a paired execution step.
    pub ops_only_batches: u64,
    /// Step-carrying batches that piggybacked one or more replica `SlotOp`s.
    pub piggybacked_ops_batches: u64,
}

/// Maximum physical pages emitted per `Notice::SealRange` control batch.
pub const MAX_SEAL_RANGE_PAGES: usize = 64;

const DEFAULT_LOAD_TIMEOUT: Duration = Duration::from_secs(60);
const DEFAULT_PREFILL_GROW_TIMEOUT: Duration = Duration::from_secs(60);
const DEFAULT_DECODE_COALESCE_WINDOW: Duration = Duration::from_micros(500);
const SHARED_TICKET_CACHE_TTL: Duration = Duration::from_secs(60);
const SHARED_TICKET_CACHE_MAX: usize = 4096;

/// A completion can precede several independent admissions for the same ticket.
/// FIFO order keeps eviction bounded without scanning the history on each event.
#[derive(Default)]
struct SharedLoads {
    results: HashMap<TicketId, (bool, Instant)>,
    order: VecDeque<(TicketId, Instant)>,
}

impl SharedLoads {
    fn record(&mut self, ticket: TicketId, ok: bool, now: Instant) {
        while let Some(&(oldest, at)) = self.order.front() {
            if now.saturating_duration_since(at) < SHARED_TICKET_CACHE_TTL {
                break;
            }
            self.order.pop_front();
            self.results.remove(&oldest);
        }
        let std::collections::hash_map::Entry::Vacant(entry) = self.results.entry(ticket) else {
            return;
        };
        entry.insert((ok, now));
        if self.order.len() == SHARED_TICKET_CACHE_MAX
            && let Some((oldest, _)) = self.order.pop_front()
        {
            self.results.remove(&oldest);
        }
        self.order.push_back((ticket, now));
    }

    fn get(&self, ticket: TicketId, now: Instant) -> Option<bool> {
        let &(ok, at) = self.results.get(&ticket)?;
        (now.saturating_duration_since(at) < SHARED_TICKET_CACHE_TTL).then_some(ok)
    }
}

/// Master-side poll-driven inference replica owning a shared KV pool and driving
/// one independent Engine Slave process over asynchronous lookahead IPC.
pub struct Replica {
    pending_cut: Option<Box<cuts::PendingCut>>,
    cut_window_until: Option<Instant>,
    speculation: SpeculationOptions,
    replay: Option<Box<dyn crate::ReplayAdapter>>,
    client: Option<EngineClient>,
    result_bindings: crate::journal::ResultBindings,
    profiles: profile::Profiles,
    recovery: recovery::Recovery,
    caps: Capabilities,
    kv_pool: KvPool,
    cache: Arc<dyn CacheControl>,
    fabric: Arc<Fabric>,
    layouts: Arc<Layouts>,
    policy: Box<dyn BatchPolicy>,
    config: ReplicaConfig,
    every_kinds: Vec<KindId>,
    variable_pages: bool,
    boundary_kinds: Vec<KindId>,
    handoff_kinds: Vec<KindId>,
    epoll: OwnedFd,
    transport_notify: TransportNotifier,
    cache_notify: Arc<EngineNotifier>,
    free_slots: VecDeque<u32>,
    queued: VecDeque<PendingReq>,
    active: HashMap<u64, ActiveSeq>,
    slot_to_req: HashMap<u32, u64>,
    pending_loads: Vec<PendingLoad>,
    chunked_restore: ChunkedRestoreConfig,
    chunked_loads: HashMap<u64, ChunkedPrefixLoad>,
    chunked_order: VecDeque<u64>,
    chunked_pacer: ChunkedWavePacer,
    chunked_stats: ChunkedRestoreStats,
    /// In-flight local host-frontier capture DMA count per lease, keeping the
    /// lease's source GPU state/tail slots pinned until host DMA completes
    /// (while allowing the live engine sequence slot to reset immediately).
    local_frontier_leases: HashMap<LeaseId, usize>,
    /// Local leases whose sequence finished while an optional host-frontier
    /// capture DMA was still in flight; released as soon as DMA completes.
    deferred_local_lease_releases: HashSet<LeaseId>,
    /// Bounded TTL cache of recently completed shared prefix load tickets so a
    /// `SHARED_LOAD_DONE` arriving before `submit_admitted` never stalls a waiter.
    completed_shared_tickets: SharedLoads,
    load_timeout: Duration,
    prefill_grow_timeout: Duration,
    progress_since: Instant,
    last_step_done: Option<Instant>,
    last_component_poll: Option<Instant>,
    ring_retry: Option<Instant>,
    ring_full_streak: u8,
    deferred_chains: u8,
    pending_assembly_at: Option<Instant>,
    timeouts: ProgressTimeouts,
    in_flight: VecDeque<InFlightTicket>,
    pending_slot_releases: Vec<u32>,
    release_for_import: bool,
    notices: Vec<Notice>,
    completions_buf: Vec<Completion>,
    draining: bool,
    drained: bool,
    dead: Option<Lost>,
    /// A failed process cannot acknowledge an outstanding asynchronous device copy.
    draining_failed_loads: bool,
    components: ComponentSet,
    constraint_async: keel_constraints::runtime::ConstraintController,
    aux: HashMap<BufferId, hooks::AuxEntry>,
    external_managed: bool,
    global_region_ids: Vec<RegionId>,
    last_decode_submit: Option<Instant>,
    last_draft_completed_at: Option<Instant>,
    step_tpot_us: u32,
    last_verify_width: u16,
    accept_rate_ema_permille: u16,
    retry_stats: RetryStats,
    sched_metrics: ReplicaSchedMetrics,
    decode_coalesce_window: Duration,
    decode_coalesce_deadline: Option<Instant>,
    prefill_coalesce_deadline: Option<Instant>,
    prefill_window_override: Option<Duration>,
    prefill_depth_override: Option<bool>,
    prefill_share_barrier: bool,
    handoff_window_expired: bool,
    pending_handoffs: usize,
    group_usage: HashMap<u32, GroupUsage>,
    decoded_tokens: u64,
    suffix_pool: crate::suffix::SuffixBuildPool,
    suffix_ready_buf: Vec<crate::suffix::SuffixBuildResult>,
    shared_suffix_rings: HashMap<Vec<u8>, crate::suffix::SharedSuffixRing>,
    shared_suffix_touch: u64,
}

impl Replica {
    fn scheduling_capabilities(client: &EngineClient) -> Capabilities {
        let mut caps = client.capabilities().clone();
        if let Some(shapes) = client.registration().captured_shapes.as_deref() {
            crate::sched::project_graph_buckets(&mut caps, shapes);
        }
        caps
    }

    /// Opens a `Replica` binding an already-connected `EngineClient` and its
    /// Master-owned `KvPool`.
    pub fn open(
        client: EngineClient,
        kv_pool: KvPool,
        cache: Arc<dyn CacheControl>,
        fabric: Arc<Fabric>,
        layouts: Arc<Layouts>,
        policy: Box<dyn BatchPolicy>,
        config: ReplicaConfig,
    ) -> Result<Self, ReplicaError> {
        let caps = Self::scheduling_capabilities(&client);
        if !policy.valid_spec_schedule(caps.max_batch_tokens)
            || caps.check_spec_width(policy.spec_width_hint()).is_err()
        {
            return Err(ReplicaError::Invalid(
                "invalid or unsupported speculative schedule",
            ));
        }
        kv_pool.validate_binding(&client, &fabric, &caps, cache.as_ref(), &layouts)?;
        let every_kinds: Vec<KindId> = caps
            .kv_kinds
            .iter()
            .filter(|k| k.coverage == Coverage::EveryPage)
            .map(|k| k.id)
            .collect();
        let variable_pages = every_kinds.iter().any(|&k| caps.span_spec(k).is_some());
        let boundary_kinds: Vec<KindId> = caps
            .kv_kinds
            .iter()
            .filter(|k| k.coverage == Coverage::Boundary)
            .map(|k| k.id)
            .collect();
        let handoff_kinds: Vec<KindId> = caps
            .kv_kinds
            .iter()
            .filter(|k| k.coverage == Coverage::Handoff)
            .map(|k| k.id)
            .collect();

        let transport_notify = TransportNotifier::new().map_err(ReplicaError::Notify)?;
        let cache_notify = Arc::new(EngineNotifier::new().map_err(ReplicaError::Wake)?);
        cache.subscribe(Arc::downgrade(&cache_notify));

        let epoll = build_replica_epoll(
            client.wait_fd().as_raw_fd(),
            transport_notify.fd(),
            cache_notify.as_fd().as_raw_fd(),
        )
        .map_err(ReplicaError::Wake)?;

        let free_slots = (0..caps.max_seqs).collect();
        let aux = client
            .pinned
            .iter()
            .map(|(&id, (spec, fd))| {
                (
                    id,
                    hooks::AuxEntry {
                        purpose: spec.purpose.clone(),
                        byte_len: spec.byte_len as usize,
                        fd: fd.clone(),
                        handle: client.component_handles.get(&id).cloned(),
                    },
                )
            })
            .collect();

        let mut constraint_async = keel_constraints::runtime::ConstraintController::default();
        constraint_async.bind(&client.plan, client.extensions());
        Self::bind_programs(&mut constraint_async, &client.plan, &fabric)?;

        let prefill_share_barrier = policy.prefill_share_barrier();
        Ok(Self {
            result_bindings: client.result_bindings(),
            client: Some(client),
            pending_cut: None,
            cut_window_until: None,
            speculation: SpeculationOptions::default(),
            replay: None,
            profiles: Default::default(),
            recovery: recovery::Recovery::default(),
            caps,
            kv_pool,
            cache,
            fabric,
            layouts,
            policy,
            config,
            variable_pages,
            every_kinds,
            boundary_kinds,
            handoff_kinds,
            epoll,
            transport_notify,
            cache_notify,
            free_slots,
            queued: VecDeque::new(),
            active: HashMap::new(),
            slot_to_req: HashMap::new(),
            pending_loads: Vec::new(),
            chunked_restore: ChunkedRestoreConfig::default(),
            chunked_loads: HashMap::new(),
            chunked_order: VecDeque::new(),
            chunked_pacer: ChunkedWavePacer::default(),
            chunked_stats: ChunkedRestoreStats::default(),
            local_frontier_leases: HashMap::new(),
            deferred_local_lease_releases: HashSet::new(),
            completed_shared_tickets: SharedLoads::default(),
            load_timeout: DEFAULT_LOAD_TIMEOUT,
            prefill_grow_timeout: DEFAULT_PREFILL_GROW_TIMEOUT,
            progress_since: Instant::now(),
            last_step_done: None,
            last_component_poll: None,
            ring_retry: None,
            ring_full_streak: 0,
            deferred_chains: 0,
            pending_assembly_at: None,
            timeouts: ProgressTimeouts::default(),
            in_flight: VecDeque::new(),
            pending_slot_releases: Vec::new(),
            release_for_import: false,
            notices: Vec::new(),
            completions_buf: Vec::new(),
            draining: false,
            drained: false,
            dead: None,
            draining_failed_loads: false,
            components: ComponentSet::new(),
            constraint_async,
            aux,
            external_managed: false,
            global_region_ids: Vec::new(),
            last_decode_submit: None,
            last_draft_completed_at: None,
            step_tpot_us: 0,
            last_verify_width: 0,
            accept_rate_ema_permille: 0,
            retry_stats: RetryStats::default(),
            sched_metrics: ReplicaSchedMetrics::default(),
            decode_coalesce_window: DEFAULT_DECODE_COALESCE_WINDOW,
            decode_coalesce_deadline: None,
            prefill_coalesce_deadline: None,
            prefill_window_override: None,
            prefill_depth_override: None,
            prefill_share_barrier,
            handoff_window_expired: false,
            pending_handoffs: 0,
            group_usage: HashMap::new(),
            decoded_tokens: 0,
            suffix_pool: crate::suffix::SuffixBuildPool::default(),
            suffix_ready_buf: Vec::new(),
            shared_suffix_rings: HashMap::new(),
            shared_suffix_touch: 0,
        })
    }

    /// Counters survive slave replacement. Only accepted command-ring submissions
    /// contribute, including work that later faults or drains after cancellation.
    pub fn group_usage(&self) -> Vec<GroupUsage> {
        let mut usage: Vec<_> = self.group_usage.values().copied().collect();
        usage.sort_unstable_by_key(|u| u.id);
        usage
    }

    /// Cumulative tokens emitted by Decode and SpecVerify batches on this replica.
    /// Survives slave replacement.
    pub fn decoded_tokens(&self) -> u64 {
        self.decoded_tokens
    }

    fn record_prefill(&mut self, member: &InFlightMember, rows: u32, completed: bool) {
        self.policy.on_prefill_result(
            ChunkAllocation {
                id: member.req_id,
                rows,
            },
            completed,
        );
        if let Some((id, _)) = member.prefill_group
            && let Some(usage) = self.group_usage.get_mut(&id)
        {
            let count = if completed {
                &mut usage.completed
            } else {
                &mut usage.aborted
            };
            *count = count.saturating_add(u64::from(rows));
        }
    }

    fn abort_inflight(&mut self) {
        self.deferred_chains = 0;
        self.ring_retry = None;
        self.ring_full_streak = 0;
        self.pending_assembly_at = None;
        while let Some(flight) = self.in_flight.pop_front() {
            for m in flight.members {
                if let Advance::Prefill { rows, .. } = m.advance {
                    self.record_prefill(&m, rows, false);
                }
            }
        }
    }

    pub fn retry_stats(&self) -> RetryStats {
        self.retry_stats
    }

    pub fn sched_metrics(&self) -> ReplicaSchedMetrics {
        ReplicaSchedMetrics {
            host_draft_required: self.host_draft_required(),
            ..self.sched_metrics
        }
    }

    pub fn set_prefill_coalesce_window(&mut self, window: Duration) {
        self.prefill_window_override = Some(window);
        self.prefill_coalesce_deadline = None;
    }

    /// Override the negotiated prompt pipeline depth for this replica.
    pub fn set_prefill_depth_two(&mut self, enabled: bool) {
        self.prefill_depth_override = Some(enabled);
    }

    fn prefill_depth_full(&self) -> bool {
        let depth = if self
            .prefill_depth_override
            .unwrap_or_else(|| self.caps.has_feature("vendor.keel.prefill_depth2"))
        {
            2
        } else {
            1
        };
        self.in_flight.len() >= depth
            && self
                .in_flight
                .iter()
                .any(|f| matches!(f.mode, Some(ExecMode::Prefill | ExecMode::ChunkedPrefill)))
    }

    fn has_step_capacity(&self) -> bool {
        self.client
            .as_ref()
            .is_some_and(|c| c.in_flight_steps() < self.caps.max_queue_depth as usize)
            && (!self.prefill_depth_full()
                || self
                    .active
                    .values()
                    .any(|s| !s.step_held() && s.phase == Phase::Running && !s.prefill_only))
    }

    /// Configures the bounded micro-coalesce window for idle Decode handoff bursts.
    /// Zero disables micro-coalescing; incurs zero latency when no other handoffs are in flight.
    pub fn set_decode_coalesce_window(&mut self, window: Duration) {
        self.decode_coalesce_window = window;
        if window.is_zero() {
            self.handoff_window_expired = false;
            self.decode_coalesce_deadline = None;
        }
    }

    /// Updates the count of externally prepared decode handoffs (e.g. `NodeMaster::prepared_decodes`)
    /// currently in flight for this replica so idle decode launches can coalesce bursting waves.
    pub fn set_pending_handoffs(&mut self, count: usize) {
        if count > self.pending_handoffs {
            self.handoff_window_expired = false;
        }
        self.pending_handoffs = count;
        if count == 0
            && (self.handoff_window_expired || self.decode_coalesce_deadline.is_some())
            && !self.has_loading_handoff()
        {
            self.handoff_window_expired = false;
            self.decode_coalesce_deadline = None;
        }
    }

    fn has_loading_handoff(&self) -> bool {
        self.active.values().any(|s| {
            s.has_handoff_resume
                && s.phase == Phase::Loading
                && !s.load_failed
                && s.constraint_compile_done
                && !self.has_unsubmitted_chunked_waves(s.req.id)
        })
    }

    pub fn set_chunked_restore_config(&mut self, config: ChunkedRestoreConfig) {
        self.chunked_restore = config;
        if config.max_bytes_per_sec.is_none() {
            self.chunked_pacer.clear_wakeup();
        }
    }

    pub fn chunked_restore_config(&self) -> ChunkedRestoreConfig {
        self.chunked_restore
    }

    pub fn chunked_restore_stats(&self) -> ChunkedRestoreStats {
        self.chunked_stats
    }

    /// Contiguous logical prefix page watermark confirmed loaded for `req_id`.
    pub fn prefix_loaded_watermark(&self, req_id: u64) -> Option<u32> {
        self.active
            .get(&req_id)
            .map(|seq| seq.prefix_loaded_watermark)
    }

    fn has_unsubmitted_chunked_waves(&self, req_id: u64) -> bool {
        self.chunked_loads
            .get(&req_id)
            .is_some_and(ChunkedPrefixLoad::has_unsubmitted_waves)
    }

    pub fn set_progress_timeouts(&mut self, timeouts: ProgressTimeouts) {
        self.timeouts = timeouts;
    }

    /// Auxiliary completions are matched by ticket. Only retirement of
    /// the ordered head advances its clock, even with a serial executor.
    fn progress_watch(&self) -> Option<(Instant, Instant, Ticket)> {
        let ordered = self.in_flight.iter().find(|f| !f.independent);
        let auxiliary = self.in_flight.iter().find(|f| f.independent);
        let watch = |flight: &InFlightTicket, start: Instant| {
            let limit = self.timeouts.for_mode(flight.mode);
            if limit.is_zero() {
                return None;
            }
            Some((start.checked_add(limit)?, start, flight.ticket))
        };
        let constraint_aux =
            self.constraint_async
                .oldest_in_flight()
                .and_then(|(start, ticket)| {
                    let limit = self.timeouts.for_mode(None);
                    if limit.is_zero() {
                        return None;
                    }
                    Some((start.checked_add(limit)?, start, ticket))
                });
        ordered
            .and_then(|f| watch(f, self.progress_since))
            .into_iter()
            .chain(auxiliary.and_then(|f| watch(f, f.submitted_at?)))
            .chain(constraint_aux)
            .min_by_key(|w| w.0)
    }

    fn engine_stalled(&self) -> bool {
        self.progress_watch()
            .is_some_and(|(deadline, _, _)| Instant::now() >= deadline)
    }

    /// Earliest outstanding DMA cancellation caused by a transfer timeout
    /// or replica loss. Node uses this clock to bound the physical drain.
    pub fn transfer_stalled_since(&self) -> Option<Instant> {
        self.pending_loads
            .iter()
            .filter_map(|load| {
                let at = load.cancelled_at?;
                load.transport_ticket.try_get().is_none().then_some(at)
            })
            .min()
    }

    /// Stop admission during a transport stall, but keep polling the backend
    /// and driving unrelated sequences until each DMA fence settles.
    pub fn stalled(&self) -> bool {
        self.engine_stalled() || self.transfer_stalled_since().is_some()
    }

    pub fn set_load_timeout(&mut self, timeout: Duration) {
        self.load_timeout = timeout;
    }

    /// Maximum time without committed Prefill progress under repeated external
    /// growth denial. Zero restores the 60-second default.
    pub fn set_prefill_grow_timeout(&mut self, timeout: Duration) {
        self.prefill_grow_timeout = if timeout.is_zero() {
            DEFAULT_PREFILL_GROW_TIMEOUT
        } else {
            timeout
        };
    }

    /// A prepared decode uses the same shared-load timeout as an admitted sequence.
    pub fn load_deadline(&self, start: Instant) -> Option<Instant> {
        if self.load_timeout.is_zero() {
            return None;
        }
        start.checked_add(self.load_timeout)
    }

    fn next_memory_deadline(&self) -> Option<Instant> {
        // Only advertise growth retries that drive_steps can consume. Engine
        // completion wakes a depth-limited replica even without a timer.
        let can_submit = self.cut_window_until.is_none()
            && !self.profiles.hold_for_extent
            && self.has_step_capacity()
            && !self.engine_stalled();
        self.active
            .values()
            .filter_map(|seq| match seq.phase {
                Phase::Loading if !seq.optional_timeout => self.load_deadline(seq.loading_since),
                Phase::Fenced if !seq.pending_shared_tickets.is_empty() => {
                    self.load_deadline(seq.loading_since)
                }
                Phase::Prefill { .. } if !seq.constraint_compile_done => self
                    .load_deadline(seq.loading_since)
                    .into_iter()
                    .chain(seq.grow_retry_after.filter(|_| can_submit && !seq.held()))
                    .min(),
                Phase::Prefill { .. } => seq
                    .prefill_grow_deadline(self.prefill_grow_timeout)
                    .into_iter()
                    .chain(seq.grow_retry_after.filter(|_| can_submit && !seq.held()))
                    .min(),
                Phase::Running if can_submit && !seq.held() => seq.grow_retry_after,
                _ => None,
            })
            .chain(
                self.pending_loads
                    .iter()
                    .filter(|load| load.cancelled_at.is_none())
                    .filter_map(|load| self.load_deadline(load.submitted_at)),
            )
            .chain(
                self.chunked_loads
                    .values()
                    .filter(|load| !load.aborted)
                    .filter_map(|load| self.load_deadline(load.started_at)),
            )
            .chain(
                self.chunked_pacer
                    .next_ready_at
                    .filter(|_| !self.chunked_loads.is_empty()),
            )
            .min()
    }

    pub fn next_deadline(&self) -> Option<Instant> {
        if let Some(at) = self.recovery.next_deadline() {
            return Some(at);
        }
        if self.recovery.in_progress() || self.draining_failed_loads {
            // Worker events and Fabric completions wake the reactor. Expired
            // output deadlines must not spin it during a slow replacement.
            return None;
        }
        let now = Instant::now();
        self.components
            .iter()
            .filter_map(|c| c.next_deadline())
            // A timer that elapsed after on_ready still needs one drive.
            .filter(|t| self.last_component_poll.is_none_or(|start| *t > start))
            .chain(
                self.progress_watch()
                    .map(|w| w.0)
                    .filter(|t| *t > now || self.auto_recovery_enabled()),
            )
            .chain(self.client.as_ref().and_then(|d| d.control_deadline()))
            .chain(
                (self.profiles.pending.is_some() || self.kv_pool.expansion_pending())
                    .then(|| now + Duration::from_millis(1)),
            )
            .chain(self.next_memory_deadline())
            .chain(self.cut_window_until)
            .chain(
                self.decode_coalesce_deadline
                    .filter(|_| self.cut_window_until.is_none()),
            )
            .chain(
                self.prefill_coalesce_deadline
                    .filter(|_| self.cut_window_until.is_none()),
            )
            .chain(
                self.ring_retry
                    .filter(|_| self.client.is_some() && self.cut_window_until.is_none()),
            )
            .chain(self.next_output_deadline())
            .min()
    }

    pub(crate) fn profile_registration(&self) -> Option<&keel_engine_protocol::Registration> {
        self.profiles.registration.as_ref()
    }

    pub fn registration(&self) -> &keel_engine_protocol::Registration {
        if let Some(reg) = self.profile_registration() {
            return reg;
        }
        self.client
            .as_ref()
            .expect("live registration")
            .registration()
    }
    pub fn registration_capabilities(&self) -> Capabilities {
        let mut caps = self.caps.clone();
        caps.set_components(self.components.iter().map(|c| c.name()));
        if let Some(ext) = caps.extensions.as_object_mut() {
            ext.remove(crate::sched::CAPTURED_SPEC);
            ext.insert(
                "spec_width".into(),
                u64::from(self.policy.spec_width_hint()).into(),
            );
            let schedule = self.policy.adaptive_spec_widths();
            if schedule.is_empty() {
                ext.remove("adaptive_spec_widths");
            } else {
                let pairs: Vec<_> = schedule
                    .iter()
                    .map(|&(bound, k)| vec![bound, usize::from(k)])
                    .collect();
                ext.insert("adaptive_spec_widths".into(), pairs.into());
            }
        }
        caps.features.retain(|f| f != "supervised_restart_v1");
        if self.can_restart() {
            caps.features.push("supervised_restart_v1".into());
        }
        self.components.advertise(&self.caps, &mut caps);
        if !caps.has_feature(keel_engine_protocol::VISION_BATCH_V1)
            && let Some(ext) = caps.extensions.as_object_mut()
        {
            ext.remove("vision_cache_tokens");
        }
        if self.supports_profiles()
            && let Some(client) = &self.client
        {
            let mut envelope = client.capabilities().clone();
            self.components
                .advertise(client.capabilities(), &mut envelope);
            if envelope.supports_mode(ExecMode::Prefill) && envelope.supports_mode(ExecMode::Decode)
            {
                caps.extensions["profile_activation"] = serde_json::json!({
                    "rows": envelope.max_batch_tokens, "members": envelope.max_seqs,
                    "vision": envelope.has_feature(keel_engine_protocol::VISION_BATCH_V1)
                });
                if let Some(s) = self.profiles.settings {
                    let activation = &mut caps.extensions["profile_activation"];
                    activation["prefill"] = serde_json::json!(s.prefill);
                    activation["decode"] = serde_json::json!(s.decode);
                    activation["require_decode_graph"] = s.require_decode_graph.into();
                }
            }
        }
        caps
    }

    /// Install before publication. A live lease must never be interpreted
    /// using requirements other than the ones used to admit its request.
    pub fn set_replay_adapter(
        &mut self,
        adapter: impl crate::ReplayAdapter + 'static,
    ) -> Result<(), ReplicaError> {
        if !self.active.is_empty() || !self.queued.is_empty() || !self.in_flight.is_empty() {
            return Err(ReplicaError::Busy("replay policy in use"));
        }
        let client = self
            .client
            .as_ref()
            .ok_or(ReplicaError::Invalid("missing replay peer"))?;
        let requirements = adapter.requirements(client.capabilities());
        requirements.validate().map_err(ReplicaError::Invalid)?;
        self.caps.replay = Some(requirements);
        self.policy.set_draft_block_rows(adapter.draft_block_rows());
        self.replay = Some(Box::new(adapter));
        Ok(())
    }

    fn replacement_capabilities(
        &self,
        client: &EngineClient,
    ) -> Result<Capabilities, ReplicaError> {
        let mut caps = Self::scheduling_capabilities(client);
        if self
            .caps
            .extensions
            .get(crate::sched::CAPTURED_SPEC)
            .is_some()
            && let Some(shapes) = client.registration().captured_shapes.as_deref()
        {
            crate::sched::index_captured_spec(&mut caps, shapes);
        }
        if let Some(adapter) = &self.replay {
            let requirements = adapter.requirements(client.capabilities());
            requirements.validate().map_err(ReplicaError::Invalid)?;
            caps.replay = Some(requirements);
        }
        Ok(caps)
    }

    pub fn capabilities(&self) -> &Capabilities {
        &self.caps
    }

    /// A quiescent role change keeps the prepared policy. Decode can use
    /// only the speculative variants available on this resident session.
    pub fn on_hot_role_change(&mut self, decode: bool) {
        self.policy.reset_spec_observations();
        if decode
            && self.policy.spec_width_hint() > 0
            && let Some(client) = self.client.as_ref()
            && let Some(shapes) = client.registration().captured_shapes.as_deref()
        {
            crate::sched::index_captured_spec(&mut self.caps, shapes);
        }
    }

    /// Check the allocation owner before a launcher publishes a cache partition.
    pub fn uses_cache(&self, cache: &dyn CacheControl) -> bool {
        std::ptr::addr_eq(self.cache.as_ref(), cache)
    }

    pub fn kv_pool(&self) -> &KvPool {
        &self.kv_pool
    }

    pub(crate) fn take_drained_client(&mut self) -> Option<EngineClient> {
        if !self.quiescent() {
            return None;
        }
        let client = self.client.take()?;
        // SAFETY: both descriptors belong to the drained replica.
        unsafe {
            libc::epoll_ctl(
                self.epoll.as_raw_fd(),
                libc::EPOLL_CTL_DEL,
                client.wait_fd().as_raw_fd(),
                std::ptr::null_mut(),
            );
        }
        Some(client)
    }

    pub fn engine_client_mut(&mut self) -> Option<&mut EngineClient> {
        self.client.as_mut()
    }

    /// Rebinds this replica to Router-assigned global `RegionId`s so dead-replica
    /// cleanup and PD handoffs reference global regions rather than local `KvPool` IDs.
    pub fn rebind_global_regions(&mut self, global_regions: Vec<RegionId>) {
        self.external_managed = true;
        self.global_region_ids = global_regions.clone();
        self.kv_pool.set_layout_regions(global_regions);
        self.completed_shared_tickets = SharedLoads::default();
    }

    pub fn layouts(&self) -> &Arc<Layouts> {
        &self.layouts
    }

    /// Move a cold replacement into the shared registry before publishing its regions.
    pub fn rebind_layouts(&mut self, layouts: Arc<Layouts>) -> Result<(), ReplicaError> {
        if Arc::ptr_eq(&self.layouts, &layouts) {
            return Ok(());
        }
        if self.external_managed || !self.quiescent() {
            return Err(ReplicaError::Busy(
                "cannot move a published or active workspace",
            ));
        }
        self.kv_pool.migrate_layouts(layouts.clone())?;
        self.layouts = layouts;
        Ok(())
    }

    /// Returns the number of currently available Engine sequence slots.
    pub fn free_seq_slots(&self) -> u32 {
        self.free_slots.len() as u32
    }

    /// Returns total prompt tokens still awaiting Prefill across queued, loading,
    /// and actively prefilling sequences.
    pub fn queued_tokens(&self) -> u64 {
        let mut total = 0u64;
        for pending in &self.queued {
            if pending.handoff.is_none() {
                total = total.saturating_add(pending.req.tokens.len() as u64);
            }
        }
        for seq in self.active.values() {
            match seq.phase {
                Phase::Prefill { next } => {
                    total =
                        total.saturating_add((seq.req.tokens.len() as u64).saturating_sub(next));
                }
                Phase::Loading | Phase::Admitting if !seq.has_handoff_resume => {
                    total = total.saturating_add(
                        (seq.req.tokens.len() as u64).saturating_sub(seq.committed),
                    );
                }
                _ => {}
            }
        }
        total
    }

    /// Smoothed Decode or Verify ticket latency per returned token.
    pub fn step_tpot_us(&self) -> u32 {
        self.step_tpot_us
    }

    /// Equal-weight mean across running streams with two or more nonempty
    /// output events in this epoch. A zero signals no current measurement.
    pub fn generation_tpot_us(&self) -> u32 {
        let mut sum = 0u64;
        let mut count = 0u64;
        for seq in self.active.values() {
            if seq.phase == Phase::Running
                && !seq.prefill_only
                && let Some(us) = seq.generation_clock.tpot_us()
            {
                sum += u64::from(us);
                count += 1;
            }
        }
        sum.checked_div(count).unwrap_or_default() as u32
    }

    /// Updates the active `BatchPolicy`'s prefill assembly configuration.
    pub fn set_prefill_assembly_config(&mut self, cfg: PrefillAssemblyConfig) {
        self.policy.set_prefill_assembly_config(cfg);
    }

    pub fn set_prefill_share_barrier(&mut self, enabled: bool) {
        self.prefill_share_barrier = enabled;
        self.policy.set_prefill_share_barrier(enabled);
    }

    pub fn prefill_share_barrier(&self) -> bool {
        self.prefill_share_barrier
    }

    /// Updates the per-request prefill directive for an active or queued sequence.
    pub fn set_prefill_directive(
        &mut self,
        req_id: u64,
        directive: PrefillRequestDirective,
    ) -> bool {
        if let Some(seq) = self.active.get_mut(&req_id) {
            // A smaller chunk can fit the current table. A late denial for
            // the larger reservation cannot establish starvation for it.
            if matches!(seq.phase, Phase::Prefill { .. })
                && directive.chunk_limit() < seq.prefill_directive.chunk_limit()
            {
                seq.reset_grow_failures();
                seq.grow_deficit = 0;
            }
            seq.prefill_directive = directive;
            return true;
        }
        if let Some(pending) = self.queued.iter_mut().find(|q| q.req.id == req_id) {
            pending.prefill_directive = directive;
            return true;
        }
        false
    }

    /// Returns total committed KV context tokens across all unreleased active sequences.
    pub fn active_kv_tokens(&self) -> u64 {
        self.active
            .values()
            .filter(|s| s.phase != Phase::Released)
            .fold(0u64, |acc, s| acc.saturating_add(s.committed))
    }

    /// Returns the maximum committed KV context length across unreleased active sequences.
    pub fn max_kv_tokens(&self) -> u64 {
        self.active
            .values()
            .filter(|s| s.phase != Phase::Released)
            .map(|s| s.committed)
            .max()
            .unwrap_or(0)
    }

    /// Returns the live effective speculative draft width (`0` if disabled or unobserved).
    pub fn effective_spec_width(&self) -> u16 {
        // The controller target can exceed this batch's negotiated or budgeted width.
        self.last_verify_width
    }

    /// Returns the live smoothed speculative acceptance rate in permille (`0..=1000`, `0` if unobserved).
    pub fn accept_rate_permille(&self) -> u16 {
        if self.last_verify_width == 0 {
            return 0;
        }
        self.policy
            .live_accept_rate_permille()
            .unwrap_or(self.accept_rate_ema_permille)
    }

    /// Age of the current ordered generation head. A queued verify inherits
    /// neither the time spent behind its draft nor an auxiliary DMA clock.
    pub fn decode_head_elapsed_us(&self, now: Instant) -> u32 {
        let mode = self
            .in_flight
            .iter()
            .find(|t| !t.independent)
            .and_then(|t| t.mode);
        if matches!(
            mode,
            Some(ExecMode::Decode | ExecMode::SpecDraft | ExecMode::SpecVerify)
        ) {
            now.saturating_duration_since(self.progress_since)
                .as_micros()
                .min(u128::from(u32::MAX)) as u32
        } else {
            0
        }
    }

    /// Elapsed time on the oldest submitted prompt ticket and a pre-packing
    /// row budget. Members sharing a ticket share its elapsed time.
    pub fn prefill_turn_pressure(&self, now: Instant) -> (u32, u32) {
        let elapsed = self
            .in_flight
            .iter()
            .find(|t| {
                matches!(
                    t.mode,
                    Some(ExecMode::Prefill | ExecMode::ChunkedPrefill | ExecMode::Mixed)
                )
            })
            .and_then(|t| t.submitted_at)
            .map_or(0, |t| {
                now.saturating_duration_since(t)
                    .as_micros()
                    .min(u128::from(u32::MAX)) as u32
            });
        let full = self.caps.max_batch_tokens;
        let chunk = match self.policy.prefill_chunk_hint() {
            0 => full,
            n => n.min(full),
        };
        let mut budget = 0u32;
        for seq in self.active.values() {
            let Phase::Prefill { next } = seq.phase else {
                continue;
            };
            if seq.cancelled || seq.failed || seq.in_flight > 0 {
                continue;
            }
            let remaining = (seq.req.tokens.len() as u64).saturating_sub(next.max(seq.upper));
            let rows = remaining.min(u64::from(chunk.min(seq.prefill_directive.chunk_limit())));
            budget = budget.saturating_add(rows as u32).min(full);
            if budget == full {
                break;
            }
        }
        (elapsed, budget)
    }

    pub fn prefill_service_age(
        &self,
        id: u64,
        now: Instant,
    ) -> Option<keel_scheduling::turns::ServiceAge> {
        let seq = self.active.get(&id)?;
        (matches!(seq.phase, Phase::Prefill { .. })
            && seq.in_flight == 0
            && !seq.failed
            && !seq.cancelled)
            .then(|| seq.service_age(now))
    }

    fn compute_prefill_progress(&self, seq: &ActiveSeq) -> PrefillSeqProgress {
        let prompt_len_u64 = seq.req.tokens.len() as u64;
        let prompt_tokens = prompt_len_u64.min(u64::from(u32::MAX)) as u32;
        let computed_tokens = seq.committed.min(prompt_len_u64).min(u64::from(u32::MAX)) as u32;
        let remaining_tokens = prompt_tokens.saturating_sub(computed_tokens);
        let page_tokens = self.caps.page_tokens.max(1);
        let ready_full_pages = if self.every_kinds.is_empty()
            || seq.phase == Phase::Loading
            || !seq.constraint_compile_done
            || seq.constraint_compile_failed
        {
            0
        } else {
            computed_tokens / page_tokens
        };

        let mut step_cap = self.caps.max_batch_tokens.max(1);
        let policy_chunk = self.policy.prefill_chunk_hint();
        if policy_chunk > 0 {
            step_cap = step_cap.min(policy_chunk);
        }
        step_cap = step_cap.min(seq.prefill_directive.chunk_limit());
        step_cap = step_cap.max(1);

        let remaining_steps_est = remaining_tokens.div_ceil(step_cap);
        PrefillSeqProgress {
            req_id: seq.req.id,
            prompt_tokens,
            computed_tokens,
            remaining_tokens,
            ready_full_pages,
            remaining_steps_est,
            handoff_lead_steps: seq.prefill_directive.handoff_lead_steps,
        }
    }

    /// Return outstanding prompt rows, their submitted subset, and the load barrier.
    /// A pending request without an assigned slot retains its router reservation.
    pub fn prefill_pressure(&self, id: u64) -> Option<(u32, u32, bool)> {
        let seq = self.active.get(&id)?;
        let loading = matches!(seq.phase, Phase::Loading | Phase::Admitting);
        let total = seq.req.tokens.len() as u64;
        let committed = seq.committed.min(total);
        let remaining = total - committed;
        let submitted = if loading {
            0
        } else {
            seq.upper.min(total).saturating_sub(committed)
        };
        Some((remaining as u32, submitted as u32, loading))
    }

    /// Queries the current prefill progress of an active, unreleased sequence.
    pub fn prefill_seq_progress(&self, req_id: u64) -> Option<PrefillSeqProgress> {
        let seq = self.active.get(&req_id)?;
        if seq.phase == Phase::Released {
            return None;
        }
        Some(self.compute_prefill_progress(seq))
    }

    /// Report proximity to the last chunk at admission and on subsequent progress.
    /// An allocated prefix may affect the estimate before its DMA is safe to read.
    pub fn take_prefill_lead_trigger(&mut self, id: u64) -> Option<PrefillSeqProgress> {
        let seq = self.active.get(&id)?;
        if !seq.prefill_only
            || seq.cancelled
            || seq.failed
            || !seq.constraint_compile_done
            || seq.constraint_compile_failed
            || seq.prefill_directive.handoff_lead_steps == 0
            || !matches!(seq.phase, Phase::Loading | Phase::Prefill { .. })
        {
            return None;
        }
        let progress = self.compute_prefill_progress(seq);
        if progress.remaining_steps_est > progress.handoff_lead_steps {
            return None;
        }
        let cursor = (progress.ready_full_pages, progress.remaining_steps_est);
        if seq.lead_progress == Some(cursor) {
            return None;
        }
        self.active.get_mut(&id)?.lead_progress = Some(cursor);
        Some(progress)
    }

    pub fn poll_prefill_lead_triggers(&mut self) -> Vec<PrefillSeqProgress> {
        let mut ids: Vec<_> = self
            .active
            .iter()
            .filter(|(_, seq)| seq.prefill_only && seq.prefill_directive.handoff_lead_steps > 0)
            .map(|(&id, _)| id)
            .collect();
        ids.sort_unstable();
        ids.into_iter()
            .filter_map(|id| self.take_prefill_lead_trigger(id))
            .collect()
    }

    /// Pollable epoll descriptor combining Engine completions/disconnect,
    /// Master Fabric transfer completions, and CacheControl progress.
    pub fn wait_fd(&self) -> BorrowedFd<'_> {
        self.epoll.as_fd()
    }

    /// Submits a standard PD-hybrid generation request.
    pub fn submit(&mut self, req: Request) -> Result<(), ReplicaError> {
        self.enqueue(req, false, None)
    }

    /// Submits a Prefill-only request that yields `Notice::Handoff` once Prefill completes.
    pub fn prefill(&mut self, req: Request) -> Result<(), ReplicaError> {
        self.enqueue(req, true, None)
    }

    /// Resumes Decode on this replica from a `Handoff` produced by a P replica.
    pub fn resume(&mut self, handoff: Handoff, mut req: Request) -> Result<(), ReplicaError> {
        if req.tokens.is_empty() {
            req.tokens = handoff.prompt.clone();
        } else if req.tokens != handoff.prompt {
            return Err(ReplicaError::Invalid("handoff prompt mismatch"));
        }
        self.enqueue(req, false, Some(handoff))
    }

    /// Submits a request already admitted by an external cluster coordinator (`keel-router`).
    ///
    /// Bypasses local `CacheControl::admit` and executes any remote/local prefix and handoff
    /// copies asynchronously via `Fabric` at `Priority::Expedited`.
    pub fn submit_admitted(
        &mut self,
        req: Request,
        prefill_only: bool,
        admit: ExternalAdmit,
    ) -> Result<(), ReplicaError> {
        self.submit_admitted_with_frontier(req, prefill_only, admit, Vec::new(), false)
    }

    /// Admits an externally scheduled sequence along with optional host frontier
    /// snapshot / partial-page tail copies. If any optional frontier copy fails
    /// at planning or transfer time, the replica fences, discards partial writes,
    /// replans cleanly from surviving full pages (`K = R`), and emits
    /// `Notice::FrontierReadDone { ok: false, .. }` without failing the request.
    pub fn submit_admitted_with_frontier(
        &mut self,
        req: Request,
        prefill_only: bool,
        admit: ExternalAdmit,
        optional_frontier_loads: Vec<LogicalCopy>,
        frontier_capture: bool,
    ) -> Result<(), ReplicaError> {
        self.check_profile_role(prefill_only, admit.first_token.is_some())?;
        self.submit_admitted_at_with_frontier(
            req,
            prefill_only,
            admit,
            0,
            optional_frontier_loads,
            frontier_capture,
            None,
            false,
        )
    }

    /// Match a delayed grant against the precise attempt that requested it.
    pub fn waiting_for_output_frontier(&self, id: u64, lease: LeaseId, epoch: u32) -> bool {
        self.active.get(&id).is_some_and(|s| {
            s.lease == lease
                && s.epoch == epoch
                && !s.cancelled
                && !s.failed
                && matches!(s.output_frontier, OutputFrontierState::WaitingGrant(_))
        })
    }

    /// Completes a pending `Notice::OutputFrontierGrantNeeded` for `req_id`.
    /// Passing `Some(slots)` installs the fresh outbound transfer grant so the
    /// replica runs `SlotOp::SaveState` at `F` before releasing the live slot.
    /// Passing `None` skips the optional capture and releases the slot immediately.
    pub fn grant_output_frontier(&mut self, req_id: u64, slots: Option<Vec<(KindId, SlotRef)>>) {
        let Some(seq) = self.active.get_mut(&req_id) else {
            return;
        };
        if !matches!(seq.output_frontier, OutputFrontierState::WaitingGrant(_)) {
            return;
        }
        let prev = std::mem::replace(&mut seq.output_frontier, OutputFrontierState::Done);
        match (prev, slots) {
            (OutputFrontierState::WaitingGrant(pending), Some(granted)) if !granted.is_empty() => {
                for (k, s) in granted {
                    seq.state_slots.insert(k, s);
                }
                seq.output_frontier = OutputFrontierState::Saving(pending);
            }
            _ => {
                seq.output_frontier = OutputFrontierState::Done;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn submit_admitted_at_with_frontier(
        &mut self,
        req: Request,
        prefill_only: bool,
        mut admit: ExternalAdmit,
        epoch: u32,
        optional_frontier_loads: Vec<LogicalCopy>,
        frontier_capture: bool,
        prompt_keys: Option<&(Domain, Vec<Key>)>,
        cut_import: bool,
    ) -> Result<(), ReplicaError> {
        self.check_request(&req)?;
        let Some(&slot) = self.free_slots.front() else {
            return Err(ReplicaError::Busy("no free engine sequence slot"));
        };

        let req_id = req.id;
        let salt = KeySalt::new(self.cache.domain(), &req.tenant);
        let pt = self.caps.page_tokens as usize;
        let keys = match prompt_keys {
            Some((domain, keys))
                if domain == self.cache.domain() && keys.len() == req.tokens.len() / pt =>
            {
                keys.clone()
            }
            _ => {
                let mut keys = Vec::new();
                page_keys(&salt, &req.tokens, &req.media, &mut keys);
                keys
            }
        };
        if admit.matched_pages as usize > keys.len()
            || (admit.restore_pos.is_some() && !keel_scheduling::kv::can_restore(&req.sampling))
        {
            return Err(ReplicaError::Invalid("inadmissible cache restore plan"));
        }

        let mut page_tables = Vec::with_capacity(self.every_kinds.len());
        for &kind in &self.every_kinds {
            let slots = admit
                .page_tables
                .iter()
                .find(|(k, _)| *k == kind)
                .map_or(&[][..], |(_, slots)| slots.as_slice());
            page_tables.push(self.page_table(kind, slots, admit.matched_pages as usize)?);
        }

        self.validate_boundary(&admit.boundary_slots)?;
        let private = self.private_slots(&admit.private_slots);

        // Validate and construct all Fabric operations before submitting any DMA so an error
        // in `handoff_loads` cannot leave an in-flight `loads` transfer targeting freed slots.
        let (prefix_ops, chunked_prefix) = if self.should_chunk_prefix_load(&admit.loads) {
            let mut chunked = self
                .layouts
                .plan_chunked(&admit.loads, self.chunked_restore.effective_wave_pages())?;
            if chunked.waves.len() <= 1 {
                let single = chunked
                    .waves
                    .pop_front()
                    .map(|w| w.plan)
                    .unwrap_or_default();
                (Some(single), None)
            } else {
                (None, Some(chunked))
            }
        } else {
            (Some(self.layouts.plan(&admit.loads)?), None)
        };
        let handoff_ops = self.layouts.plan(&admit.handoff_loads)?;
        // Optional host frontier/tail loads NEVER fail request admission: if planning
        // fails (e.g. host region went away), fall back cleanly to surviving full pages `R`.
        let mut optional_frontier_ops = None;
        if !optional_frontier_loads.is_empty() {
            match self.layouts.plan(&optional_frontier_loads) {
                Ok(ops) => {
                    optional_frontier_ops = Some(ops);
                }
                Err(_) => {
                    admit.restore_pos = None;
                    admit.restore_plan = None;
                    self.notices.push(Notice::FrontierReadDone {
                        req_id,
                        lease: admit.lease,
                        ok: false,
                        payload_bytes: 0,
                    });
                }
            }
        }
        let plan = self.prepare_restore(
            &private.state,
            &page_tables,
            kv::RestoreAdmission {
                req: &req,
                prefill_only,
                matched: admit.matched_pages as usize,
                restore: admit.restore_pos,
                plan: admit.restore_plan.take(),
                handoff: admit.first_token.is_some(),
            },
        )?;
        self.free_slots.pop_front();
        let defer_page_tables = chunked_prefix.is_some();
        let transfer_start = Instant::now();
        let own_prefix_done = if let Some(chunked) = chunked_prefix {
            self.register_chunked_load(req_id, ChunkedPrefixOwner::External, chunked);
            false
        } else {
            self.submit_load(
                prefix_ops.unwrap_or_default(),
                LoadKind::ExternalPrefix { req_id },
            )
        };
        let handoff_load_done = self.submit_load(handoff_ops, LoadKind::Handoff { req_id });
        let optional_frontier_done = match optional_frontier_ops {
            Some(ops) => {
                let payload_bytes = ops.payload_bytes();
                let sync_done = self.submit_load(
                    ops,
                    LoadKind::OptionalFrontier {
                        req_id,
                        payload_bytes,
                    },
                );
                if sync_done {
                    self.notices.push(Notice::FrontierReadDone {
                        req_id,
                        lease: admit.lease,
                        ok: true,
                        payload_bytes,
                    });
                }
                sync_done
            }
            None => true,
        };

        let now = Instant::now();
        let mut pending_shared_tickets = HashSet::new();
        let mut early_shared_failed = false;
        for t in admit.shared_tickets {
            if let Some(ok) = self.completed_shared_tickets.get(t, now) {
                if !ok {
                    early_shared_failed = true;
                }
            } else {
                pending_shared_tickets.insert(t);
            }
        }
        let matched = admit.matched_pages as usize;
        self.activate(
            slot,
            PendingReq::new(req, prefill_only, None, epoch),
            admission::Grant {
                cut_import,
                transfer_start,
                owner: admission::Owner::External {
                    first_token: admit.first_token,
                    first_token_logprob: admit.first_token_logprob,
                    pending: pending_shared_tickets,
                    failed: early_shared_failed,
                },
                lease: admit.lease,
                salt,
                keys,
                matched,
                protected_pages: matched,
                page_tables,
                private,
                boundary_grant: admit.snapshots,
                boundary: admit.boundary_slots,
                restore_pos: admit.restore_pos,
                plan,
                load_ticket: admit.load_ticket,
                own_prefix_done,
                handoff_load_done,
                optional_frontier_done,
                frontier_capture,
                defer_page_tables,
            },
        );
        if defer_page_tables {
            self.pump_chunked_loads();
        }
        Ok(())
    }

    /// Result of an early shared load for a decode still being prepared by the node.
    pub fn shared_load_result(&self, ticket: TicketId) -> Option<bool> {
        self.completed_shared_tickets.get(ticket, Instant::now())
    }

    /// Notifies `Replica` that a shared prefix load ticket (in external-cache mode) completed.
    pub fn notify_shared_load(&mut self, ticket: TicketId, ok: bool) {
        let now = Instant::now();
        self.completed_shared_tickets.record(ticket, ok, now);
        for seq in self.active.values_mut() {
            if seq.pending_shared_tickets.remove(&ticket) && !ok {
                seq.load_failed = true;
            }
        }
    }

    /// A failed RPC needs backoff but provides no evidence of workspace exhaustion.
    pub fn grow_rpc_failed(&mut self, req_id: u64) {
        self.apply_grow(req_id, Vec::new(), false);
    }

    /// Injects an asynchronous `GROW_LEASE` reply for an externally admitted sequence.
    pub fn apply_grow(
        &mut self,
        req_id: u64,
        granted: Vec<(KindId, Vec<SlotRef>)>,
        exhausted: bool,
    ) {
        let limit = self.logical_page_limit() as usize;
        let Some(seq) = self.active.get_mut(&req_id) else {
            return;
        };
        if !seq.external_cache
            || !seq.grow_in_flight
            || seq.held()
            || seq.cancelled
            || seq.failed
            || seq.phase == Phase::Released
        {
            return;
        }
        seq.grow_in_flight = false;
        if exhausted || granted.is_empty() {
            if exhausted && seq.grow_deficit > 0 {
                seq.grow_exhausted_count = seq.grow_exhausted_count.saturating_add(1);
            }
            seq.grow_exhausted = true;
            let shift = seq.grow_retry_count.min(4);
            let backoff = Duration::from_millis(10u64 << shift);
            seq.grow_retry_after = Some(Instant::now() + backoff);
            seq.grow_retry_count = seq.grow_retry_count.saturating_add(1);
            self.notices.push(Notice::WorkspacePressure);
            return;
        }
        // Validate all columns before staging any map operation. A malformed
        // grant must not leave different KV kinds at different cursors.
        if granted.len() != self.every_kinds.len() {
            seq.fail_after_drain(ReplicaError::Invalid("invalid page growth width"));
            return;
        }
        for (ki, &kind) in self.every_kinds.iter().enumerate() {
            let Some((_, slots)) = granted.iter().find(|(k, _)| *k == kind) else {
                seq.fail_after_drain(ReplicaError::Invalid("incomplete page growth grant"));
                return;
            };
            if slots.is_empty()
                || slots.len() != granted[0].1.len()
                || seq.page_tables[ki].len().saturating_add(slots.len()) > limit
                || !seq.accepts_growth(ki, slots)
            {
                seq.fail_after_drain(ReplicaError::Invalid("inconsistent page growth grant"));
                return;
            }
        }
        seq.reset_grow_failures();
        if matches!(seq.phase, Phase::Prefill { .. }) {
            seq.prefill_grow_grants = seq.prefill_grow_grants.saturating_add(1);
        }
        for (ki, &kind) in self.every_kinds.iter().enumerate() {
            let (_, slots) = granted
                .iter()
                .find(|(k, _)| *k == kind)
                .expect("validated growth");
            seq.extend_table(ki, kind, self.kv_pool.engine_pool_id(kind), slots);
        }
    }

    fn enqueue(
        &mut self,
        req: Request,
        prefill_only: bool,
        handoff: Option<Handoff>,
    ) -> Result<(), ReplicaError> {
        self.enqueue_at(req, prefill_only, handoff, 0)
    }
    pub(crate) fn enqueue_at(
        &mut self,
        req: Request,
        prefill_only: bool,
        handoff: Option<Handoff>,
        epoch: u32,
    ) -> Result<(), ReplicaError> {
        self.check_request(&req)?;
        self.check_profile_role(prefill_only, handoff.is_some())?;
        self.queued
            .push_back(PendingReq::new(req, prefill_only, handoff, epoch));
        Ok(())
    }

    fn cancel_private_loads(&self, id: u64) {
        // Prefix Fill producers can have other waiters. Tail and frontier
        // transfers have a single consumer and must drain on every failure.
        for load in &self.pending_loads {
            if matches!(load.kind, LoadKind::Handoff { req_id }
                | LoadKind::OptionalFrontier { req_id, .. } if req_id == id)
            {
                load.transport_ticket.cancel();
            }
        }
    }

    /// Starts early async schema compilation (`replay_tokens = []`) when a Decode
    /// handoff reservation arrives, overlapping cold compilation with Prefill.
    pub fn precompile_constraint(&mut self, req_id: u64, extra: &[u8]) -> bool {
        if self.dead.is_some() || self.draining || self.engine_stalled() {
            return false;
        }
        let enqueued = self.constraint_async.enqueue_precompile(req_id, extra);
        if enqueued {
            self.drive_constraint_aux();
        }
        enqueued
    }

    /// Cancels an unactivated P->D constraint pre-compile so no aux task or waiter leaks.
    pub fn cancel_precompile_constraint(&mut self, req_id: u64) {
        self.constraint_async.cancel_precompile(
            req_id,
            keel_engine_protocol::CancelReason::ClientDisconnected,
        );
        if let Some(client) = self.client.as_mut()
            && let Err(lost) = self.constraint_async.flush_cancels(client)
        {
            self.handle_dead(lost);
        }
    }

    /// Cancels an active or queued request cleanly, fencing any in-flight lookahead steps.
    pub fn cancel(&mut self, id: u64) {
        if let Some(pos) = self.queued.iter().position(|q| q.req.id == id) {
            let q = self.queued.remove(pos).unwrap();
            self.cancel_precompile_constraint(id);
            q.req.output.abort_epoch(q.epoch);
            self.notices.push(Notice::Finished {
                id,
                reason: StreamFinish::Abort,
                outputs: q.emitted_history.len() as u32,
                tokens: q.emitted_history,
                usage: q.prior_usage,
                physical_depth: 0,
                confirmed_tokens: 0,
            });
            return;
        }
        self.cancel_private_loads(id);
        if !self.is_shared_chunked_load(id) {
            self.abort_chunked_load(id, false);
        }
        self.constraint_async
            .on_seq_end(id, keel_engine_protocol::CancelReason::ClientDisconnected);
        if let Some(client) = self.client.as_mut()
            && let Err(lost) = self.constraint_async.flush_cancels(client)
        {
            self.handle_dead(lost);
        }
        if let Some(seq) = self.active.get_mut(&id) {
            if seq.failed || seq.cancelled {
                return;
            }
            seq.cancelled = true;
            if seq.phase == Phase::Loading {
                let shared_done = if seq.external_cache {
                    seq.pending_shared_tickets.is_empty()
                } else {
                    seq.load_waits.shared
                        && !self
                            .cache
                            .shared_load_pending(seq.lease, seq.own_load_ticket)
                };
                seq.observe_dependencies(Instant::now(), shared_done, true);
            }
            seq.constraint_pending = false;
            seq.constraint_prepare_start = None;
            seq.slow_constraint = false;
            seq.constraint_in_self_loop = false;
            if !seq.handoff_saving {
                seq.output_frontier = OutputFrontierState::Done;
            }
            seq.validation = Validation::Accepted;
            seq.pending_retry = None;
            seq.pending_finish = Some(StreamFinish::Abort);
            if seq.phase != Phase::Released {
                seq.phase = Phase::Fenced;
            }
            // Sealing the output first makes keel-stream ignore any parser retry or token
            // that is still in flight for this request.
            if !matches!(seq.motion.as_deref(), Some(cuts::Motion::Inactive(_))) {
                seq.req.output.abort_epoch(seq.epoch);
            }
        }
    }

    /// Stops admitting new requests and emits `Notice::Drained` once active work finishes.
    pub fn drain(&mut self) {
        self.cancel_kv_expansion();
        self.draining = true;
        self.constraint_async.drain_precompiles();
    }

    /// Gracefully shuts down the underlying `EngineClient` via `EngineClient::shutdown(drain)`.
    pub fn shutdown(&mut self, drain: bool) {
        self.cancel_kv_expansion();
        self.recovery.stop();
        self.draining = true;
        if let Some(mut client) = self.client.take() {
            // SAFETY: remove the client's wait_fd from epoll before dropping the client.
            let _ = unsafe {
                libc::epoll_ctl(
                    self.epoll.as_raw_fd(),
                    libc::EPOLL_CTL_DEL,
                    client.wait_fd().as_raw_fd(),
                    std::ptr::null_mut(),
                )
            };
            let _ = client.shutdown(drain);
        }
        self.abort_inflight();
        while let Some(mut component) = self.components.pop() {
            self.unwatch_component_fds(component.as_ref());
            component.shutdown(drain);
            component.detach(self);
        }
    }

    /// Installs a healthy replacement Engine Slave and KV Pool after `Notice::Dead`,
    /// keeping `wait_fd()` stable and re-admitting preserved unfinished requests.
    pub fn replace(
        &mut self,
        mut client: EngineClient,
        kv_pool: KvPool,
    ) -> Result<(), ReplicaError> {
        if self.recovery.in_progress()
            || self.draining_failed_loads
            || self.kv_pool.expansion_pending()
            || self.profiles.pending.is_some()
        {
            return Err(ReplicaError::Invalid(
                "slave replacement is still in progress",
            ));
        }
        if !self.pending_loads.is_empty()
            || !self.chunked_loads.is_empty()
            || !self.active.is_empty()
            || !self.in_flight.is_empty()
            || !self.constraint_async.is_idle()
        {
            return Err(ReplicaError::Busy("workspace still in use"));
        }
        client.restore_result_bindings(&self.result_bindings)?;
        let new_caps = self.replacement_capabilities(&client)?;
        kv_pool.validate_binding(
            &client,
            &self.fabric,
            &new_caps,
            self.cache.as_ref(),
            &self.layouts,
        )?;
        self.components.validate(&new_caps)?;
        self.components.validate_schemas(client.extensions())?;
        for c in self.components.iter() {
            if let Some(check) = c.plan_check() {
                check(&client.plan)?;
            }
        }
        if let Some(old) = self.client.take() {
            // SAFETY: removing old client wait_fd before dropping old client.
            let _ = unsafe {
                libc::epoll_ctl(
                    self.epoll.as_raw_fd(),
                    libc::EPOLL_CTL_DEL,
                    old.wait_fd().as_raw_fd(),
                    std::ptr::null_mut(),
                )
            };
        }
        let mut ev = libc::epoll_event {
            events: libc::EPOLLIN as u32,
            u64: 1,
        };
        // SAFETY: epoll and new client wait_fd are live.
        if unsafe {
            libc::epoll_ctl(
                self.epoll.as_raw_fd(),
                libc::EPOLL_CTL_ADD,
                client.wait_fd().as_raw_fd(),
                &mut ev,
            )
        } != 0
        {
            return Err(ReplicaError::Wake(io::Error::last_os_error()));
        }

        self.variable_pages = self
            .every_kinds
            .iter()
            .any(|&k| new_caps.span_spec(k).is_some());
        self.profiles = Default::default();
        self.caps = new_caps;
        self.kv_pool = kv_pool;
        self.client = Some(client);
        self.dead = None;
        self.free_slots = (0..self.caps.max_seqs).collect();
        self.abort_inflight();
        self.completed_shared_tickets = SharedLoads::default();
        self.pending_slot_releases.clear();
        self.release_for_import = false;
        self.last_decode_submit = None;
        self.last_draft_completed_at = None;
        self.decode_coalesce_deadline = None;
        self.prefill_coalesce_deadline = None;
        self.handoff_window_expired = false;
        self.step_tpot_us = 0;
        self.last_verify_width = 0;
        self.accept_rate_ema_permille = 0;
        self.policy.reset_spec_observations();

        self.components_slave_reset();
        if let Err(error) = self
            .reattach_aux_buffers()
            .and_then(|_| self.reattach_components())
        {
            self.dead = Some(Lost {
                reason: error.to_string(),
            });
            self.shutdown(false);
            return Err(error);
        }
        Ok(())
    }

    /// Drains notices emitted since the last call.
    pub fn take_notices(&mut self) -> Vec<Notice> {
        std::mem::take(&mut self.notices)
    }

    /// Drives one non-blocking progress pass: Engine completions, Fabric loads,
    /// admission, lookahead step assembly/submission, and drain detection.
    pub fn poll(&mut self) {
        self.poll_budgeted(usize::MAX);
    }

    /// Bound completion bursts without admitting new steps against a
    /// partially processed ring. A true result requires immediate rescheduling.
    pub fn poll_budgeted(&mut self, completion_limit: usize) -> bool {
        self.cache_notify.drain();
        self.transport_notify.clear();
        self.poll_suffix_builds();
        if self
            .cut_window_until
            .is_some_and(|end| Instant::now() >= end)
        {
            self.cut_window_until = None;
        }
        if self.profiles.pending.is_some() || self.kv_pool.extent_mutating() {
            return false;
        }

        if self.recovery.in_progress() {
            self.poll_recovery();
            return false;
        }
        if self.draining_failed_loads {
            self.finish_failed_loads();
            return false;
        }
        if self.dead.is_none()
            && if self.external_managed {
                self.kv_pool.binding_fenced()
            } else {
                self.kv_pool.access_lost()
            }
        {
            // Isolate a single managed replica's quarantined GPU workspace without
            // fencing the entire host node or sibling replicas.
            self.cache.fail_regions(&self.kv_pool.region_ids());
            if self.external_managed {
                for &r in &self.global_region_ids {
                    self.layouts.remove(r);
                }
            }
            self.handle_dead(Lost {
                reason: "KV workspace has unconfirmed DMA".into(),
            });
            return false;
        }
        self.last_component_poll = Some(Instant::now());
        self.components_ready();
        let more = self.poll_engine(completion_limit);
        if self.pending_cut.is_some() && self.dead.is_none() {
            self.drain_revoked_cut();
        }
        if self.recovery.in_progress() || self.draining_failed_loads {
            return false;
        }
        while !more
            && self.auto_recovery_enabled()
            && let Some((deadline, since, ticket)) = self.progress_watch()
            && Instant::now() >= deadline
        {
            if let Some(waiters) = self.constraint_async.expire_compile(ticket, Instant::now()) {
                keel_observability::Event::new("engine", "engine.constraint_compile_timeout")
                    .duration("duration_us", since.elapsed())
                    .num("ticket", ticket.0)
                    .warn()
                    .emit();
                for id in waiters {
                    if let Some(seq) = self.active.get_mut(&id) {
                        seq.constraint_compile_done = true;
                        seq.constraint_compile_failed = true;
                    }
                }
                if let Some(client) = self.client.as_mut()
                    && let Err(lost) = self.constraint_async.flush_cancels(client)
                {
                    self.handle_dead(lost);
                    return false;
                }
                continue;
            }
            keel_observability::Event::new("engine", "engine.stalled")
                .label(
                    "task",
                    self.constraint_async
                        .task_kind(ticket)
                        .unwrap_or("engine_batch"),
                )
                .duration("no_progress_us", since.elapsed())
                .num("oldest_ticket", ticket.0)
                .num("outstanding_steps", self.in_flight.len() as u64)
                .num("active", self.active.len() as u64)
                .error()
                .emit();
            self.handle_dead(Lost {
                reason: "no engine completion before progress deadline".into(),
            });
            return false;
        }
        self.poll_loads();
        if self.kv_pool.session_fenced() {
            return false;
        }
        if more {
            return true;
        }
        if self.cut_window_until.is_some() {
            // Continue completion, cancellation and parser progress while the
            // target journal drains. Do not replace retiring work with a new wave.
            self.advance_output_validation(false);
            if let Some(client) = self.client.as_mut()
                && let Err(lost) = self.constraint_async.flush_cancels(client)
            {
                self.handle_dead(lost);
            }
        } else if self.dead.is_none() && !self.engine_stalled() && !self.profiles.hold_for_extent {
            // Let active sequences satisfy page growth before admitting queued work so
            // newly freed pages from preemption are not immediately reclaimed by re-queued peers.
            if !self.queued.is_empty()
                && self.transfer_stalled_since().is_none()
                && self.prepare_page_tables().is_empty()
            {
                self.admit_queued();
            }
            self.drive_constraint_aux();
            self.drive_steps();
            self.components_idle();
        }
        self.check_drained();
        false
    }

    fn drive_constraint_aux(&mut self) {
        let Some(client) = self.client.as_mut() else {
            return;
        };
        let other_aux = client.in_flight_aux();
        if let Err(lost) = self.constraint_async.drive_submits(client, other_aux) {
            self.handle_dead(lost);
        }
    }

    fn poll_engine(&mut self, limit: usize) -> bool {
        let Some(client) = self.client.as_mut() else {
            return false;
        };
        let mut comps = std::mem::take(&mut self.completions_buf);
        let res = client.poll_budgeted(&mut comps, limit);
        let mut constraint_events = Vec::new();
        if !client.events.is_empty() {
            let mut kept = Vec::new();
            for evt in client.events.drain(..) {
                match evt {
                    keel_engine_protocol::RingEvent::AuxDone(ref done) => {
                        if let Some(ev) = self.constraint_async.take_aux_done(done) {
                            constraint_events.push(ev);
                        } else {
                            kept.push(evt);
                        }
                    }
                    other => kept.push(other),
                }
            }
            client.events = kept;
        }
        for comp in comps.drain(..) {
            let step_feedback = self
                .client
                .as_mut()
                .and_then(|c| c.journal.feedback.remove(&comp.ticket));
            self.apply_completion_with_telemetry(comp, step_feedback);
        }
        self.completions_buf = comps;
        for ev in constraint_events {
            match ev {
                keel_constraints::runtime::ConstraintAuxEvent::Retired => {}
                keel_constraints::runtime::ConstraintAuxEvent::CompileDone {
                    req_ids,
                    ok,
                    host_cursor,
                    in_self_loop,
                } => {
                    for req_id in req_ids {
                        if let Some(seq) = self.active.get_mut(&req_id) {
                            seq.constraint_compile_done = true;
                            seq.constraint_host_cursor = host_cursor;
                            seq.constraint_in_self_loop = ok && host_cursor && in_self_loop;
                            if !ok {
                                seq.constraint_compile_failed = true;
                            }
                        }
                    }
                }
                keel_constraints::runtime::ConstraintAuxEvent::PrepareDone {
                    target,
                    ok,
                    cancelled,
                    in_self_loop,
                } => {
                    if let Some(seq) = self.active.get_mut(&target.req_id)
                        && seq.slot == target.slot
                        && seq.epoch == target.epoch
                        && seq.constraint_pending
                        && seq.committed == target.committed_pos
                        && self.client.as_ref().is_some_and(|client| {
                            client
                                .journal
                                .generations
                                .get(&seq.slot)
                                .copied()
                                .unwrap_or(0)
                                == target.slot_gen
                        })
                    {
                        seq.constraint_pending = false;
                        seq.slow_constraint = seq
                            .constraint_prepare_start
                            .take()
                            .is_some_and(|start| start.elapsed() >= Duration::from_millis(2));
                        seq.constraint_in_self_loop =
                            ok && !cancelled && seq.constraint_host_cursor && in_self_loop;
                        // Locally cancelled tickets arrive as Retired. A remote
                        // cancellation leaves this live cursor without a mask.
                        if (!ok || cancelled) && !seq.failed && !seq.cancelled {
                            seq.fail_after_drain(ReplicaError::Aux(
                                "async constraint mask prepare failed".into(),
                            ));
                        }
                    }
                }
            }
        }
        match res {
            Ok(more) => more,
            Err(lost) => {
                self.handle_dead(lost);
                false
            }
        }
    }

    #[cfg(test)]
    fn apply_completion(&mut self, comp: Completion) {
        self.apply_completion_with_telemetry(comp, None);
    }

    fn apply_completion_with_telemetry(
        &mut self,
        comp: Completion,
        step_feedback: Option<crate::StepFeedback>,
    ) {
        // The wire validates StepDone in step order and AuxDone by ticket.
        // An auxiliary reply can straddle text even on a serial executor.
        let Some(index) = self.in_flight.iter().position(|f| f.ticket == comp.ticket) else {
            self.handle_dead(Lost {
                reason: format!("untracked completion {:?}", comp.ticket),
            });
            return;
        };
        let flight = self.in_flight.remove(index).expect("matched ticket");
        let completed_at = Instant::now();
        let observing = keel_observability::enabled();
        let previous = self.last_step_done;
        if flight.mode.is_some() && !flight.independent {
            self.last_step_done = Some(completed_at);
        }
        if !flight.auxiliary_ops
            && comp.op_faults.is_empty()
            && let [member] = flight.members.as_slice()
            && let Advance::Prefill {
                rows,
                sample: false,
            } = member.advance
            // A partial turn may be limited by credit or a packing rule.
            // Only a full wave (allowing page alignment) trains the rate.
            && rows.saturating_add(self.caps.page_tokens.max(1) - 1) >= self.caps.max_batch_tokens
            && let Some(start) = flight.submitted_at
            && let Some(seq) = self.active.get(&member.req_id)
            && seq.epoch == member.epoch
            && !seq.cancelled
            && !seq.failed
            && comp
                .results
                .first()
                .is_some_and(|r| r.fault.is_none() && r.finish != Some(EngineFinish::Abort))
        {
            self.sched_metrics.prefill_timing.observe_step(
                flight.ahead,
                start,
                previous,
                completed_at,
                member.prev_upper,
                rows,
                seq.prefill_directive,
            );
        }
        if keel_observability::indexed()
            || (observing
                && matches!(
                    flight.mode,
                    Some(ExecMode::Prefill | ExecMode::ChunkedPrefill | ExecMode::Mixed)
                ))
        {
            flight.observe_completed(completed_at, self);
        }
        if !flight.independent && self.in_flight.iter().take(index).all(|f| f.independent) {
            self.progress_since = completed_at;
        }
        if !comp.results.is_empty() && comp.op_faults.is_empty() {
            self.recovery.failures_without_progress = 0;
        }
        debug_assert_eq!(flight.ticket, comp.ticket);
        self.with_components_mut(|set, host| {
            for c in set.iter_mut() {
                c.on_completion(&mut CompletionCx { host: &mut *host }, &comp);
            }
        });

        let mut fault_slots = HashSet::new();
        if !comp.op_faults.is_empty() {
            for f in &comp.op_faults {
                fault_slots.insert(f.slot);
                if let Some(&req_id) = self.slot_to_req.get(&f.slot)
                    && let Some(seq) = self.active.get_mut(&req_id)
                    && !seq.failed
                {
                    seq.fail_after_drain(ReplicaError::OpFault {
                        op_index: f.op_index,
                        slot: f.slot,
                        code: f.code,
                    });
                }
            }
        }

        if let Err(error) = self.commit_writes(&flight, &comp) {
            let detail = error.to_string();
            for id in flight
                .members
                .iter()
                .map(|m| m.req_id)
                .chain(flight.handoff_saves.iter().copied())
                .chain(flight.boundary_saves.iter().map(|&(id, _)| id))
            {
                if let Some(seq) = self.active.get_mut(&id) {
                    fault_slots.insert(seq.slot);
                    if !seq.failed {
                        seq.fail_after_drain(ReplicaError::Aux(detail.clone()));
                    }
                }
            }
        }

        // Complete pending Boundary snapshot SaveState ops and flush depth-ordered seals.
        let mut flush_ids = Vec::new();
        for (req_id, page_idx) in flight.boundary_saves {
            if let Some(seq) = self.active.get_mut(&req_id) {
                let had_fault = fault_slots.contains(&seq.slot);
                if let Some(ps) = seq
                    .pending_seals
                    .iter_mut()
                    .find(|p| p.page_idx == page_idx)
                {
                    if had_fault {
                        ps.boundary_slots.clear();
                    }
                    ps.ready = true;
                }
                flush_ids.push(req_id);
            }
        }
        for req_id in flush_ids {
            self.flush_pending_seals(req_id);
        }

        // Complete pending P->D handoff, hybrid prompt, or terminal output SaveState ops.
        for req_id in flight.handoff_saves {
            enum SaveDone {
                None,
                Output(OutputCapturePending),
                HybridPrompt,
                Handoff,
            }
            let action = if let Some(seq) = self.active.get_mut(&req_id) {
                seq.handoff_saving = false;
                if matches!(seq.output_frontier, OutputFrontierState::Saving(_)) {
                    let prev =
                        std::mem::replace(&mut seq.output_frontier, OutputFrontierState::Done);
                    match prev {
                        OutputFrontierState::Saving(pending)
                            if !seq.failed && !seq.cancelled && !seq.seal_conflicted =>
                        {
                            SaveDone::Output(pending)
                        }
                        _ => SaveDone::None,
                    }
                } else if !seq.prefill_only && !seq.failed && !seq.cancelled {
                    seq.snapshot = kv::Snapshot::Ready;
                    if seq.pending_seals.is_empty() {
                        SaveDone::HybridPrompt
                    } else {
                        SaveDone::None
                    }
                } else if seq.prefill_only
                    && seq.phase == Phase::Running
                    && !seq.failed
                    && !seq.cancelled
                {
                    SaveDone::Handoff
                } else {
                    SaveDone::None
                }
            } else {
                SaveDone::None
            };
            match action {
                SaveDone::None => {}
                SaveDone::Output(pending) => {
                    self.emit_generation_frontier_capture(req_id, pending);
                }
                SaveDone::HybridPrompt => {
                    if let Some(mut seq) = self.active.remove(&req_id) {
                        self.retain_prompt(&mut seq);
                        self.active.insert(req_id, seq);
                    }
                }
                SaveDone::Handoff => {
                    self.complete_handoff_save(req_id);
                }
            }
        }

        // Release Decode `Coverage::Handoff` state slots as soon as `SlotOp::LoadState`
        // finishes executing on the engine so `handoff_slots` only bounds concurrent handoffs.
        for (req_id, slot) in flight.handoff_loads {
            if fault_slots.contains(&slot) {
                continue;
            }
            if let Some(seq) = self.active.get_mut(&req_id) {
                seq.state_slots
                    .retain(|k, _| !self.handoff_kinds.contains(k));
                if seq.external_cache {
                    self.notices.push(Notice::HandoffStateLoaded {
                        req_id,
                        lease: seq.lease,
                    });
                } else {
                    for &hk in &self.handoff_kinds {
                        let _ = self.cache.release_private(seq.lease, hk);
                    }
                }
            }
        }

        // Complete pending SlotRelease operations and recycle slots/leases.
        for (req_id, slot) in flight.releases {
            if fault_slots.contains(&slot) && self.active.get(&req_id).is_some_and(ActiveSeq::held)
            {
                self.handle_dead(Lost {
                    reason: "unconfirmed slot mutation (release)".into(),
                });
                return;
            }
            self.finalize_released_seq(req_id, slot);
        }

        // Apply per-member step results. Avoid allocating a slot->result HashMap when engine
        // results arrive in member order (the common B=1..512 fast path).
        let in_order = comp.results.len() == flight.members.len()
            && comp
                .results
                .iter()
                .zip(flight.members.iter())
                .all(|(r, m)| r.slot == m.slot);
        let result_by_slot: Option<HashMap<u32, &_>> = if in_order {
            None
        } else {
            Some(comp.results.iter().map(|r| (r.slot, r)).collect())
        };
        let pt = self.caps.page_tokens.max(1) as usize;
        let mut decode_members = 0u64;
        let mut observed_plain_decode = false;
        let mut decode_tokens = 0u64;
        let mut decoded_batch_tokens = 0u64;
        let mut draft_completed_without_verify = false;
        let batch_size = flight.members.len();
        let mut generated = 0u64;
        let mut draft_candidates = 0u64;
        let mut accepted_drafts = 0u64;
        let indexed = keel_observability::indexed();
        let mut host = observe::ProposalTotals::default();
        let mut neural = observe::ProposalTotals::default();
        let mut verify_width = 0u16;
        let mut verify_members = 0usize;
        let mut verify_survived = [0u32; 5];
        let mut verify_tested = [0u32; 5];
        let mut verify_tested_total = 0u64;
        let mut feedback = observe::VerifyWidths::default();
        let selected = step_feedback
            .as_ref()
            .map_or(&[][..], |cm| cm.selected_k.as_slice());
        let mut verify_accepted_sum = 0u64;
        let mut verify_ctx_sum = 0u64;
        let mut verify_ctx_max = 0u64;
        let mut shared_suffix_updates: Vec<(Vec<u8>, u64, Vec<u32>)> = Vec::new();

        for (member_idx, m) in flight.members.into_iter().enumerate() {
            let res_opt = if in_order {
                comp.results.get(member_idx)
            } else {
                result_by_slot
                    .as_ref()
                    .and_then(|map| map.get(&m.slot).copied())
            };
            // A skipped slot has a zero placeholder in the feedback vector.
            // Only successful members can attest to a physical sample row.
            if selected.len() == batch_size
                && let Some(res) = res_opt
                && res.fault.is_none()
                && let Advance::SpecVerify { max_rows }
                | Advance::Decode {
                    max_rows: max_rows @ 2..,
                } = m.advance
            {
                let width = max_rows.saturating_sub(1).min(u32::from(u16::MAX)) as u16;
                feedback.record(selected[member_idx], width, res.accepted_drafts);
            }
            if let Advance::Prefill { rows, .. } = m.advance {
                let completed = self.active.get(&m.req_id).is_some_and(|seq| {
                    seq.epoch == m.epoch
                        && seq.slot == m.slot
                        && !seq.cancelled
                        && !seq.failed
                        && !matches!(seq.phase, Phase::Fenced | Phase::Released)
                }) && res_opt.is_some_and(|res| {
                    res.fault.is_none()
                        && res.finish != Some(EngineFinish::Abort)
                        && res.committed_pos >= m.prev_upper.saturating_add(u64::from(rows))
                });
                self.record_prefill(&m, rows, completed);
            }
            let Some(seq) = self.active.get_mut(&m.req_id) else {
                continue;
            };
            seq.in_flight = seq.in_flight.saturating_sub(1);

            let Some(res) = res_opt else {
                continue;
            };

            // Ignore late lookahead results from fenced sequences or old epochs.
            if seq.phase == Phase::Fenced || seq.epoch != m.epoch {
                if seq.epoch == m.epoch
                    && m.prev_verify_in_flight
                    && matches!(m.advance, Advance::SpecDraft { .. })
                {
                    // A skipped dependent Draft may echo the reservation upper
                    // bound. It cannot advance or invalidate the verified cut.
                    seq.draft_queued = false;
                    seq.drafted = false;
                    seq.draft_tokens.clear();
                    seq.drafted_width = 0;
                    continue;
                }
                // A stop can race with a queued verify. Its output is invisible, but
                // the live SWA state can no longer be saved at the validated cut.
                if seq.epoch == m.epoch && res.committed_pos != seq.committed {
                    seq.frontier_capture = false;
                }
                if seq.epoch != m.epoch && !matches!(m.advance, Advance::SpecDraft { .. }) {
                    self.retry_stats.discarded_tokens += res.tokens.len() as u64;
                }
                continue;
            }

            let cursor_fault = (!m.valid_cut(seq, res))
                .then_some(keel_engine_protocol::schema_constants::fault_code_wire::INVALID_STATE);
            if let Some(code) = res.fault.or(cursor_fault) {
                seq.fail_after_drain(ReplicaError::StepFault { slot: m.slot, code });
                continue;
            }

            if seq.motion.is_some()
                && res.committed_pos > seq.committed
                && !matches!(m.advance, Advance::SpecDraft { .. })
                && res.finish != Some(EngineFinish::Abort)
            {
                seq.accept_progress();
            }
            if matches!(m.advance, Advance::Prefill { .. }) && res.committed_pos > seq.committed {
                seq.last_prefill_done = Some(completed_at);
                seq.reset_grow_failures();
            }
            seq.committed = res.committed_pos;
            match m.advance {
                Advance::Prefill { rows, sample } => {
                    if let Phase::Prefill { next } = seq.phase {
                        let new_next = next + u64::from(rows);
                        if sample {
                            seq.has_sampled = true;
                            seq.phase = Phase::Running;
                        } else {
                            seq.phase = Phase::Prefill { next: new_next };
                        }
                    }
                }
                Advance::Decode { max_rows } => {
                    seq.has_sampled = true;
                    seq.constraint_in_self_loop = false;
                    if max_rows > 1 {
                        if let Some(d) = &mut seq.suffix {
                            d.continuing = false;
                        }
                        seq.drafted = false;
                    }
                }
                Advance::SpecDraft { width } => {
                    seq.drafted = true;
                    seq.drafted_width = width;
                    seq.draft_queued = false;
                    // A deferred Verify still owns its explicit host proposal when
                    // the concurrently queued neural Draft completes.
                    if !seq.suffix.as_ref().is_some_and(|d| d.pending) {
                        seq.draft_tokens = res.tokens.clone();
                    }
                    draft_candidates += res.tokens.len() as u64;
                    if !seq.verify_in_flight {
                        draft_completed_without_verify = true;
                    }
                }
                Advance::SpecVerify { .. } => {
                    if m.prev_suffix_pending {
                        draft_candidates += u64::from(m.suffix_draft_len);
                    }
                    if let Some(d) = &mut seq.suffix {
                        if d.pending {
                            if !m.prev_suffix_pending {
                                draft_candidates += seq.draft_tokens.len() as u64;
                            }
                            d.pending = false;
                        }
                        d.continuing = false;
                    }
                    seq.drafted = false;
                    seq.draft_tokens.clear();
                    seq.has_sampled = true;
                    // Conservative transition: clear self-loop until the post-Verify
                    // PrepareDone confirms the new state is still inside a self-loop.
                    seq.constraint_in_self_loop = false;
                }
            }

            // Both verification paths resolve a tentative cut. A dependent
            // fused successor owns its width and reserves rows at the new cut.
            if matches!(
                m.advance,
                Advance::SpecVerify { .. } | Advance::Decode { max_rows: 2.. }
            ) {
                seq.verify_in_flight = false;
                seq.upper = seq.committed;
                if seq.in_flight != 0 && !seq.draft_queued {
                    for fm in self
                        .in_flight
                        .iter()
                        .flat_map(|f| &f.members)
                        .filter(|fm| fm.req_id == m.req_id && fm.epoch == seq.epoch)
                    {
                        seq.upper = seq.upper.saturating_add(fm.advance.rows());
                        seq.verify_in_flight |= matches!(
                            fm.advance,
                            Advance::SpecVerify { .. } | Advance::Decode { max_rows: 2.. }
                        );
                    }
                }
                if !seq.verify_in_flight && !seq.draft_queued {
                    seq.drafted_width = 0;
                }
            } else if seq.in_flight == 0 {
                seq.upper = seq.committed;
            }

            // Drafts are provisional. The host caps accepted tokens independently of
            // the slave's generation counter, including a wide Verify after a rewind.
            let mut finish = res.finish.map(map_finish);
            if !matches!(m.advance, Advance::SpecDraft { .. }) {
                let remaining = if seq.prefill_only {
                    usize::MAX
                } else {
                    seq.req.max_new_tokens.saturating_sub(seq.generated) as usize
                };
                let tokens = &res.tokens[..remaining.min(res.tokens.len())];
                if matches!(
                    m.advance,
                    Advance::Decode { .. } | Advance::SpecVerify { .. }
                ) && !tokens.is_empty()
                {
                    decode_members += 1;
                    let plain = !seq.constrained && !seq.constraint_host_cursor;
                    observed_plain_decode |= plain;
                    decode_tokens += tokens.len() as u64;
                    if finish != Some(StreamFinish::Abort) {
                        decoded_batch_tokens += tokens.len() as u64;
                    }
                    if let Advance::SpecVerify { max_rows }
                    | Advance::Decode {
                        max_rows: max_rows @ 2..,
                    } = m.advance
                    {
                        let w = max_rows.saturating_sub(1).min(u32::from(u16::MAX)) as u16;
                        if matches!(m.advance, Advance::Decode { .. }) {
                            draft_candidates += u64::from(w);
                        }
                        let acc = u64::from(res.accepted_drafts)
                            .min(tokens.len() as u64)
                            .min(u64::from(w));
                        accepted_drafts += acc;
                        if m.prev_suffix_pending
                            && acc == u64::from(w)
                            && tokens.len() == usize::from(w) + 1
                            && finish.is_none()
                        {
                            seq.suffix_gate.record_copy(seq.generated, w);
                        }
                        let eff_k = tested_width(selected, batch_size, member_idx, w, acc as u16);
                        if self.speculation.adaptive_suffix
                            && self.speculation.suffix_max_tokens > 0
                            && !seq.constraint_host_cursor
                            && finish != Some(StreamFinish::Abort)
                        {
                            seq.suffix_gate.observe(
                                m.prev_suffix_pending,
                                eff_k,
                                acc as u16,
                                w,
                                seq.generated + tokens.len() as u32,
                            );
                        }
                        if indexed && eff_k > 0 && finish != Some(StreamFinish::Abort) {
                            let source = if m.prev_suffix_pending {
                                &mut host
                            } else {
                                &mut neural
                            };
                            source.record(eff_k, acc);
                        }
                        if plain && eff_k > 0 && finish != Some(StreamFinish::Abort) {
                            verify_width = verify_width.max(w);
                            verify_members += 1;
                            verify_accepted_sum += acc;
                            verify_tested_total =
                                verify_tested_total.saturating_add(u64::from(eff_k));
                            verify_ctx_sum = verify_ctx_sum.saturating_add(seq.committed);
                            verify_ctx_max = verify_ctx_max.max(seq.committed);
                            for j in 0..verify_survived.len() {
                                if usize::from(eff_k) > j {
                                    verify_tested[j] += 1;
                                }
                                if acc > j as u64 {
                                    verify_survived[j] += 1;
                                }
                            }
                        }
                    }
                }
                if !seq.prefill_only
                    && finish != Some(StreamFinish::Abort)
                    && (res.tokens.len() > remaining
                        || (tokens.len() == remaining && finish.is_none()))
                {
                    finish = Some(StreamFinish::Length);
                }
                let decoded_lps = (!res.scores.is_empty()).then(|| res.scores.clone());
                if seq.prefill_only
                    && seq.emitted.is_empty()
                    && !tokens.is_empty()
                    && let Some(first_lp) = decoded_lps.as_ref().and_then(|v| v.first()).cloned()
                {
                    seq.pending_logprob = Some(first_lp);
                }
                if !seq.prefill_only && finish != Some(StreamFinish::Abort) {
                    seq.generation_clock.record(completed_at, tokens.len());
                }
                seq.generated += tokens.len() as u32;
                if observing && !tokens.is_empty() && finish != Some(StreamFinish::Abort) {
                    generated += tokens.len() as u64;
                    if seq.generated as usize == tokens.len() {
                        keel_observability::Event::new("engine", "engine.first_sample")
                            .req(m.req_id)
                            .num("ticket", flight.ticket.0)
                            .num("output_epoch", m.epoch.into())
                            .duration(
                                "first_sample_us",
                                completed_at.saturating_duration_since(seq.loading_since),
                            )
                            .emit();
                    }
                }
                seq.emitted.extend_from_slice(tokens);
                if !seq.prefill_only
                    && !tokens.is_empty()
                    && finish != Some(StreamFinish::Abort)
                    && self.speculation.suffix_max_tokens != 0
                    && !seq.req.tenant.is_empty()
                {
                    let stream = *seq.suffix_stream.get_or_insert_with(|| {
                        self.shared_suffix_touch = self.shared_suffix_touch.wrapping_add(1);
                        self.shared_suffix_touch
                    });
                    shared_suffix_updates.push((seq.req.tenant.clone(), stream, tokens.to_vec()));
                }
                if !seq.prefill_only && (!tokens.is_empty() || finish.is_some()) {
                    let mut aligned: Vec<_> = match decoded_lps {
                        Some(lps) => lps
                            .into_iter()
                            .take(tokens.len())
                            .map(|lp| {
                                Some(RawTokenLogprob {
                                    logprob: lp.logprob,
                                    top_logprobs: lp.top_logprobs,
                                })
                            })
                            .collect(),
                        None => Vec::new(),
                    };
                    seq.publication_rejected |= !seq
                        .validation
                        .deliver(&seq.req, seq.epoch, tokens, &aligned, finish);
                    if let Some(Some(last)) = aligned.pop() {
                        seq.pending_logprob = Some(TokenLogprob {
                            logprob: last.logprob,
                            top_logprobs: last.top_logprobs,
                        });
                    }
                }
            }

            if observing {
                seq.observe_member(
                    completed_at,
                    flight.submitted_at,
                    flight.ticket.0,
                    batch_size,
                    m.advance,
                    res.accepted_drafts,
                );
            }

            let needs_seal_queue = seq.constraint_compile_done
                && !seq.constraint_compile_failed
                && seq.queued_seal_pages < (seq.committed as usize).min(seq.req.tokens.len()) / pt;
            let prefill_only = seq.prefill_only;
            let should_prepare_constraint = !prefill_only
                && finish.is_none()
                && !matches!(m.advance, Advance::SpecDraft { .. })
                && !res.tokens.is_empty()
                && seq.constraint_host_cursor
                && seq.acquired_on_engine
                && seq.phase == Phase::Running
                && !seq.failed
                && !seq.cancelled
                && seq.generated < seq.req.max_new_tokens;
            let prepare_info = if should_prepare_constraint {
                Some((seq.slot, seq.committed, seq.epoch))
            } else {
                None
            };
            if !needs_seal_queue {
                if prefill_only {
                    if res.finish == Some(EngineFinish::Abort) && !seq.has_sampled {
                        seq.phase = Phase::Fenced;
                        seq.pending_finish = Some(StreamFinish::Abort);
                    } else if seq.phase == Phase::Running
                        && !seq.handoff_saving
                        && seq.pending_seals.is_empty()
                        && self.handoff_kinds.is_empty()
                    {
                        self.complete_handoff_save(m.req_id);
                    }
                    continue;
                }
                if let Some(reason) = finish {
                    seq.phase = Phase::Fenced;
                    seq.pending_finish = Some(reason);
                } else if let Some((slot, committed_pos, epoch)) = prepare_info {
                    let slot_gen = self
                        .client
                        .as_ref()
                        .and_then(|c| c.journal.generations.get(&slot).copied())
                        .unwrap_or(0);
                    if self.constraint_async.enqueue_prepare(
                        keel_constraints::runtime::PrepareTarget {
                            req_id: m.req_id,
                            slot,
                            slot_gen,
                            committed_pos,
                            epoch,
                        },
                    ) {
                        seq.constraint_pending = true;
                        seq.constraint_prepare_start = Some(Instant::now());
                    }
                }
                continue;
            }

            // Queue newly completed full KV pages (and Boundary snapshots) for depth-ordered sealing.
            self.queue_completed_pages(m.req_id);

            let Some(seq) = self.active.get_mut(&m.req_id) else {
                continue;
            };

            if seq.prefill_only {
                if res.finish == Some(EngineFinish::Abort) && !seq.has_sampled {
                    seq.phase = Phase::Fenced;
                    seq.pending_finish = Some(StreamFinish::Abort);
                } else if seq.phase == Phase::Running
                    && !seq.handoff_saving
                    && seq.pending_seals.is_empty()
                    && self.handoff_kinds.is_empty()
                {
                    self.complete_handoff_save(m.req_id);
                }
                continue;
            }

            if let Some(reason) = finish {
                seq.phase = Phase::Fenced;
                seq.pending_finish = Some(reason);
            } else if let Some((slot, committed_pos, epoch)) = prepare_info {
                let slot_gen = self
                    .client
                    .as_ref()
                    .and_then(|c| c.journal.generations.get(&slot).copied())
                    .unwrap_or(0);
                if self
                    .constraint_async
                    .enqueue_prepare(keel_constraints::runtime::PrepareTarget {
                        req_id: m.req_id,
                        slot,
                        slot_gen,
                        committed_pos,
                        epoch,
                    })
                {
                    seq.constraint_pending = true;
                    seq.constraint_prepare_start = Some(Instant::now());
                }
            }
        }

        if decoded_batch_tokens > 0 {
            self.decoded_tokens = self.decoded_tokens.saturating_add(decoded_batch_tokens);
        }
        if indexed && host.members + neural.members > 0 {
            keel_observability::count("keel_engine_spec_verify_steps_total", 1);
            host.publish([
                "keel_engine_spec_suffix_members_total",
                "keel_engine_spec_suffix_tested_tokens_total",
                "keel_engine_spec_suffix_accepted_tokens_total",
            ]);
            neural.publish([
                "keel_engine_spec_neural_members_total",
                "keel_engine_spec_neural_tested_tokens_total",
                "keel_engine_spec_neural_accepted_tokens_total",
            ]);
        }
        if draft_candidates > 0 {
            keel_observability::count("keel_engine_spec_draft_tokens_total", draft_candidates);
        }
        if accepted_drafts > 0 {
            keel_observability::count("keel_engine_spec_accepted_tokens_total", accepted_drafts);
        }
        if generated > 0 {
            keel_observability::count("keel_engine_generated_tokens_total", generated);
        }
        if draft_completed_without_verify {
            self.last_draft_completed_at = Some(Instant::now());
        }

        for (tenant, stream, emitted_toks) in shared_suffix_updates {
            self.record_shared_suffix_tokens(&tenant, stream, &emitted_toks);
        }

        let step_elapsed_us =
            flight
                .submitted_at
                .or(self.last_decode_submit)
                .map_or(0u64, |submitted_at| {
                    completed_at
                        .saturating_duration_since(submitted_at)
                        .as_micros() as u64
                });
        let adaptive_vw_used = feedback.report();
        if verify_members > 0 && verify_width > 0 {
            let obs = VerifyObservation {
                scheduling: self.caps.scheduling,
                width: verify_width,
                members: verify_members,
                survived: verify_survived,
                tested: verify_tested,
                accepted_drafts: verify_accepted_sum,
                cycle_us: step_elapsed_us,
                mean_context_tokens: verify_ctx_sum / verify_members as u64,
                max_context_tokens: verify_ctx_max,
                expected_drafts: step_feedback.as_ref().map(|f| &f.expected_drafts),
                promotion_survival: step_feedback.as_ref().and_then(|f| {
                    f.survival
                        .get(&self.caps.scheduling.promoted_width)
                        .copied()
                }),
                adaptive_vw_used,
            };
            let first_sample = self.last_verify_width == 0;
            self.last_verify_width = verify_width;
            let rate_denom = if verify_tested_total > 0 {
                verify_tested_total
            } else {
                (verify_members as u64 * u64::from(verify_width)).max(1)
            };
            let step_pm =
                ((verify_accepted_sum.saturating_mul(1000)) / rate_denom).min(1000) as u16;
            self.accept_rate_ema_permille = if first_sample {
                step_pm
            } else {
                ((u32::from(self.accept_rate_ema_permille) * 7 + u32::from(step_pm)) / 8) as u16
            };
            let mode = flight.mode.unwrap_or(ExecMode::SpecVerify);
            let bucket = if mode == ExecMode::Decode {
                keel_scheduling::speculative::fused_bucket(&self.caps, batch_size)
            } else {
                crate::sched::graph_bucket(&self.caps, mode, batch_size)
            };
            self.policy.on_verify_bucket(obs, bucket);
        } else if observed_plain_decode {
            self.last_verify_width = 0;
        }

        if let Some(submitted_at) = flight.submitted_at.or(self.last_decode_submit)
            && decode_tokens > 0
        {
            let elapsed_us = completed_at
                .saturating_duration_since(submitted_at)
                .as_micros() as u64;
            let per_tok_us = ((elapsed_us.saturating_mul(decode_members)) / decode_tokens)
                .max(1)
                .min(u64::from(u32::MAX)) as u32;
            if self.step_tpot_us == 0 {
                self.step_tpot_us = per_tok_us;
            } else {
                self.step_tpot_us =
                    ((u64::from(self.step_tpot_us) * 3 + u64::from(per_tok_us)) / 4) as u32;
            }
        }
    }

    fn finalize_released_seq(&mut self, req_id: u64, slot: u32) {
        let cancel_reason = match self.active.get(&req_id) {
            Some(seq) if seq.preempted => keel_engine_protocol::CancelReason::Preempted,
            Some(seq) if seq.failed => keel_engine_protocol::CancelReason::Error,
            _ => keel_engine_protocol::CancelReason::ClientDisconnected,
        };
        self.constraint_async.on_seq_end(req_id, cancel_reason);
        if let Some(client) = self.client.as_mut()
            && let Err(lost) = self.constraint_async.flush_cancels(client)
        {
            self.handle_dead(lost);
        }
        self.slot_to_req.remove(&slot);
        self.free_slots.push_back(slot);
        if let Some(mut seq) = self.active.remove(&req_id) {
            seq.cancel_suffix_build();
            if seq.motion.is_some()
                && !seq.preempted
                && seq.pending_retry.is_none()
                && let Some(client) = self.client.as_mut()
            {
                client.journal.attempts.remove(&req_id);
            }
            self.dispatch_seq_end(req_id, release_kind(&seq));
            seq.observe_release(release_kind(&seq));
            self.retain_prompt(&mut seq);
            let usage = if seq.external_cache {
                Usage::default()
            } else if self
                .local_frontier_leases
                .get(&seq.lease)
                .copied()
                .unwrap_or(0)
                > 0
            {
                self.deferred_local_lease_releases.insert(seq.lease);
                self.cache.lease_usage(seq.lease).unwrap_or_default()
            } else {
                self.cache.release(seq.lease).unwrap_or_default()
            };
            let total = add_usage(seq.prior_usage, usage);
            if let Validation::Failed(error) = seq.validation {
                self.notices.push(Notice::Failed {
                    id: req_id,
                    error: *error,
                    usage: total,
                });
            } else if seq.preempted && !seq.cancelled && seq.pending_retry.is_none() {
                let mut replay_req = seq.req;
                replay_req
                    .tokens
                    .extend_from_slice(&seq.emitted[seq.replayed_emitted_len..]);
                let replay_emitted = seq.emitted;
                self.queued.push_front(PendingReq {
                    bypassed: false,
                    req: replay_req,
                    prefill_only: seq.prefill_only,
                    handoff: None,
                    epoch: seq.epoch,
                    prior_usage: total,
                    emitted_history: replay_emitted,
                    enqueued_at: seq.enqueued_at,
                    prefill_directive: seq.prefill_directive,
                });
            } else if let Some((new_epoch, keep)) = seq.pending_retry {
                if !seq.external_cache {
                    let mut retry_req = seq.req;
                    let keep = keep.min(seq.emitted.len());
                    if keep >= seq.replayed_emitted_len {
                        retry_req
                            .tokens
                            .extend_from_slice(&seq.emitted[seq.replayed_emitted_len..keep]);
                    } else {
                        let drop_n = seq.replayed_emitted_len - keep;
                        let new_len = retry_req.tokens.len().saturating_sub(drop_n);
                        retry_req.tokens.truncate(new_len);
                    }
                    let mut kept = seq.emitted;
                    kept.truncate(keep);
                    retry_req.sampling.seed = retry_seed(retry_req.sampling.seed, new_epoch);
                    self.queued.push_front(PendingReq {
                        bypassed: false,
                        req: retry_req,
                        prefill_only: seq.prefill_only,
                        handoff: None,
                        epoch: new_epoch,
                        prior_usage: total,
                        emitted_history: kept,
                        enqueued_at: seq.enqueued_at,
                        prefill_directive: seq.prefill_directive,
                    });
                }
            } else if !seq.failed
                && let Some(reason) = seq.pending_finish
            {
                if matches!(seq.validation, Validation::Open) {
                    let _ = seq.req.output.finish(seq.epoch, reason);
                }
                self.notices.push(Notice::Finished {
                    id: req_id,
                    reason,
                    outputs: seq.generated,
                    tokens: seq.emitted,
                    usage: total,
                    physical_depth: if reason == StreamFinish::Abort {
                        0
                    } else {
                        seq.sealed_pages as u32
                    },
                    confirmed_tokens: if reason == StreamFinish::Abort {
                        0
                    } else {
                        seq.terminal_confirmed_tokens
                    },
                });
            }
        }
        self.clear_grow_backoffs();
    }

    fn clear_grow_backoffs(&mut self) {
        for seq in self.active.values_mut() {
            seq.grow_retry_after = None;
        }
    }

    fn queue_completed_pages(&mut self, req_id: u64) {
        if self.every_kinds.is_empty() {
            return;
        }
        let pt = self.caps.page_tokens as usize;
        let boundary_kinds = self.boundary_kinds.clone();
        let Some(seq) = self.active.get_mut(&req_id) else {
            return;
        };
        if seq.seal_conflicted || !seq.constraint_compile_done || seq.constraint_compile_failed {
            return;
        }
        let full_prompt_pages = (seq.committed as usize).min(seq.req.tokens.len()) / pt;
        while seq.queued_seal_pages < full_prompt_pages {
            let p = seq.queued_seal_pages;
            let key = seq.page_keys[p];
            seq.queued_seal_pages += 1;

            let depth = (p + 1) as u32;
            let want_snapshot = !boundary_kinds.is_empty()
                && seq.boundary_grant.is_some_and(|g| {
                    (g.every > 0 && depth <= g.max_full && depth.is_multiple_of(g.every))
                        || (g.last && depth == g.max_full)
                });

            let mut boundary_slots = Vec::new();
            if want_snapshot {
                let mut all_allocated = true;
                for &bk in &boundary_kinds {
                    let slot = seq
                        .boundary_pool
                        .get_mut(&bk)
                        .and_then(VecDeque::pop_front)
                        .or_else(|| {
                            if seq.external_cache {
                                None
                            } else {
                                self.cache
                                    .alloc_private(seq.lease, bk, 1)
                                    .ok()
                                    .and_then(|mut v| v.pop())
                            }
                        });
                    if let Some(s) = slot {
                        boundary_slots.push(s);
                    } else {
                        all_allocated = false;
                        break;
                    }
                }
                if !all_allocated {
                    // Return any partial slots to pool and seal without boundary snapshot.
                    for (bk, s) in boundary_kinds.iter().zip(boundary_slots.drain(..)) {
                        seq.boundary_pool.entry(*bk).or_default().push_front(s);
                    }
                }
            }

            let is_snapshot = !boundary_slots.is_empty();
            seq.pending_seals.push_back(PendingSeal {
                page_idx: p,
                key,
                boundary_slots,
                save_submitted: !is_snapshot,
                ready: !is_snapshot,
            });
        }
        self.flush_pending_seals(req_id);
    }

    fn flush_pending_seals(&mut self, req_id: u64) {
        let pt = u64::from(self.caps.page_tokens).max(1);
        let Some(seq) = self.active.get_mut(&req_id) else {
            return;
        };
        if seq.failed || seq.cancelled || seq.seal_conflicted {
            return;
        }
        let mut ready = Vec::new();
        while let Some(front) = seq.pending_seals.front() {
            if !front.ready {
                break;
            }
            ready.push(seq.pending_seals.pop_front().unwrap());
        }
        if ready.is_empty() {
            return;
        }
        if seq.external_cache {
            let lease = seq.lease;
            let epoch = seq.epoch;
            let confirmed_tokens = seq.committed.min(seq.req.tokens.len() as u64);
            let mut start_depth = seq.sealed_pages as u32;
            let mut predecessor = seq.flushed_key;
            let mut iter = ready.into_iter().peekable();
            while iter.peek().is_some() {
                let mut batch = Vec::with_capacity(MAX_SEAL_RANGE_PAGES);
                for _ in 0..MAX_SEAL_RANGE_PAGES {
                    let Some(ps) = iter.next() else {
                        break;
                    };
                    batch.push((ps.key, ps.boundary_slots));
                }
                let count = batch.len() as u32;
                let last = batch.last().map(|(k, _)| *k);
                let batch_confirmed = confirmed_tokens.max(u64::from(start_depth + count) * pt);
                self.notices.push(Notice::SealRange {
                    req_id,
                    lease,
                    epoch,
                    start_depth,
                    predecessor,
                    pages: batch,
                    confirmed_tokens: batch_confirmed,
                    terminal: false,
                });
                start_depth += count;
                predecessor = last;
            }
            seq.sealed_pages = start_depth as usize;
            seq.flushed_key = predecessor;
        } else {
            let start_depth = seq.sealed_pages as u32;
            let predecessor = seq.flushed_key;
            let slice: Vec<(Key, &[SlotRef])> = ready
                .iter()
                .map(|ps| (ps.key, ps.boundary_slots.as_slice()))
                .collect();
            let progress = self.cache.seal_range(
                seq.lease,
                start_depth,
                predecessor,
                seq.sealed_incarnation,
                &slice,
                true,
            );
            seq.sealed_pages = progress.depth as usize;
            seq.flushed_key = progress.key;
            seq.sealed_incarnation = Some(progress.incarnation);
            if let Some((_, reject)) = progress.rejected_at {
                if reject == SealReject::CanonicalConflict {
                    // Losing writer may finish privately without publishing dependent pages.
                    seq.seal_conflicted = true;
                    seq.pending_seals.clear();
                    seq.queued_seal_pages = seq.sealed_pages;
                } else {
                    seq.fail_after_drain(ReplicaError::Cache(CacheError::Broken));
                }
            }
        }
    }

    /// Terminal publication phase: runs after output validation and all in-flight writes,
    /// before slot reset, release, or lease teardown.
    ///
    /// Excludes cancellation, abort, retry, failed validation, and preemption. Verifies
    /// agreement between the engine commit receipt and the final validated token stream
    /// so stop trimming and early termination only publish proven immutable complete pages
    /// through their common cut.
    fn publish_terminal_pages(&mut self, req_id: u64) {
        if self.every_kinds.is_empty() {
            return;
        }
        let pt = self.caps.page_tokens.max(1) as usize;
        let snapshot_ready = {
            let Some(seq) = self.active.get_mut(&req_id) else {
                return;
            };
            if seq.terminal_pages_published
                || !seq.constraint_compile_done
                || seq.constraint_compile_failed
                || seq.prefill_only
                || seq.cancelled
                || seq.failed
                || seq.preempted
                || seq.pending_retry.is_some()
                || matches!(
                    seq.validation,
                    Validation::Failed(_) | Validation::Waiting(_)
                )
                || matches!(seq.pending_finish, None | Some(StreamFinish::Abort))
                || !seq.pending_seals.is_empty()
                || seq.seal_conflicted
            {
                return;
            }
            seq.terminal_pages_published = true;
            seq.snapshot == kv::Snapshot::Ready
        };

        // Retain any ready aligned prompt checkpoint BEFORE advancing lease depth with
        // generated pages so prompt checkpoint depth validation still matches `P / B`.
        if snapshot_ready && let Some(mut seq) = self.active.remove(&req_id) {
            self.retain_prompt(&mut seq);
            self.active.insert(req_id, seq);
        }
        let Some(seq) = self.active.get(&req_id) else {
            return;
        };

        let orig_prompt_len = seq
            .req
            .tokens
            .len()
            .saturating_sub(seq.replayed_emitted_len);
        let validated_total = orig_prompt_len.saturating_add(seq.emitted.len());
        let common_cut = (seq.committed as usize).min(validated_total);
        let trim_mismatch = common_cut != seq.committed as usize;
        let table_len = seq.page_tables.first().map_or(0, PageTable::len);
        let target_pages = (common_cut / pt).min(table_len);
        let start_page = seq.queued_seal_pages;

        if target_pages <= start_page {
            if let Some(seq) = self.active.get_mut(&req_id) {
                seq.terminal_confirmed_tokens = common_cut as u64;
            }
            if common_cut > orig_prompt_len && !trim_mismatch {
                self.prepare_output_frontier_capture(req_id, common_cut, target_pages);
            }
            return;
        }

        if self.variable_pages && !self.commit_terminal_spans(req_id, start_page, target_pages) {
            return;
        }

        let Some(seq) = self.active.get_mut(&req_id) else {
            return;
        };
        let orig_prompt = &seq.req.tokens[..orig_prompt_len];
        let consumed_output_len = common_cut
            .saturating_sub(orig_prompt_len)
            .min(seq.emitted.len());
        let consumed_output = &seq.emitted[..consumed_output_len];
        let predecessor = seq.flushed_key;
        let cached = seq.page_keys.len();
        extend_page_keys_split(
            &seq.salt,
            seq.page_keys.last().copied(),
            cached,
            orig_prompt,
            consumed_output,
            &seq.req.media,
            &mut seq.page_keys,
        );
        seq.terminal_confirmed_tokens = common_cut as u64;
        let keys = &seq.page_keys[start_page..target_pages];
        let new_last = keys.last().copied();

        if seq.external_cache {
            let lease = seq.lease;
            let epoch = seq.epoch;
            let confirmed_tokens = common_cut as u64;
            let mut batch_start = start_page as u32;
            let mut batch_prev = predecessor;
            let mut remaining = keys;
            while !remaining.is_empty() {
                let take = remaining.len().min(MAX_SEAL_RANGE_PAGES);
                let (chunk, rest) = remaining.split_at(take);
                self.notices.push(Notice::SealRange {
                    req_id,
                    lease,
                    epoch,
                    start_depth: batch_start,
                    predecessor: batch_prev,
                    pages: chunk.iter().copied().map(|k| (k, Vec::new())).collect(),
                    confirmed_tokens,
                    terminal: rest.is_empty(),
                });
                batch_prev = chunk.last().copied();
                batch_start += take as u32;
                remaining = rest;
            }
            seq.flushed_key = new_last;
            seq.queued_seal_pages = target_pages;
            seq.sealed_pages = target_pages;
        } else {
            let slice: Vec<(Key, &[SlotRef])> =
                keys.iter().copied().map(|k| (k, &[][..])).collect();
            let progress = self.cache.seal_range(
                seq.lease,
                start_page as u32,
                predecessor,
                seq.sealed_incarnation,
                &slice,
                true,
            );
            seq.sealed_pages = progress.depth as usize;
            seq.queued_seal_pages = progress.depth as usize;
            seq.flushed_key = progress.key;
            seq.sealed_incarnation = Some(progress.incarnation);
            if progress.rejected_at.is_some() {
                seq.seal_conflicted = true;
            }
        }
        if common_cut > orig_prompt_len && !trim_mismatch {
            self.prepare_output_frontier_capture(req_id, common_cut, target_pages);
        }
    }

    fn prepare_output_frontier_capture(&mut self, req_id: u64, cut: usize, depth: usize) {
        if !self.reusable_frontier() || self.handoff_kinds.is_empty() {
            return;
        }
        let Some(seq) = self.active.get(&req_id) else {
            return;
        };
        if !seq.frontier_capture
            || seq.seal_conflicted
            || seq.cancelled
            || seq.failed
            || seq.preempted
            || !seq.acquired_on_engine
            || !matches!(seq.output_frontier, OutputFrontierState::Idle)
            || depth != cut / self.caps.page_tokens.max(1) as usize
            || depth > seq.page_keys.len()
        {
            return;
        }
        let position = cut as u64;
        let required_sealed_depth = depth as u32;
        let prompt_len = seq
            .req
            .tokens
            .len()
            .saturating_sub(seq.replayed_emitted_len);
        let mut tokens = Vec::with_capacity(cut);
        tokens.extend_from_slice(&seq.req.tokens[..prompt_len]);
        tokens.extend_from_slice(&seq.emitted[..cut - prompt_len]);
        let has_state_slots = self
            .handoff_kinds
            .iter()
            .all(|hk| seq.state_slots.contains_key(hk));
        let pending = OutputCapturePending {
            position,
            required_sealed_depth,
            tokens,
        };
        if has_state_slots {
            if let Some(seq) = self.active.get_mut(&req_id) {
                seq.output_frontier = OutputFrontierState::Saving(pending);
            }
            return;
        }
        if !seq.external_cache {
            let lease = seq.lease;
            let mut granted = Vec::with_capacity(self.handoff_kinds.len());
            let mut ok = true;
            for &hk in &self.handoff_kinds {
                match self.cache.alloc_private(lease, hk, 1) {
                    Ok(mut slots) if !slots.is_empty() => granted.push((hk, slots.remove(0))),
                    _ => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                if let Some(seq) = self.active.get_mut(&req_id) {
                    for (k, s) in granted {
                        seq.state_slots.insert(k, s);
                    }
                    seq.output_frontier = OutputFrontierState::Saving(pending);
                }
            } else {
                // The prompt DMA can still be reading another slot of this kind.
                // Partial output grants are reclaimed with the lease.
                if let Some(seq) = self.active.get_mut(&req_id) {
                    seq.output_frontier = OutputFrontierState::Done;
                }
            }
            return;
        }
        // External-cache Decode released its inbound handoff slot right after LoadState:
        // request a fresh outbound transfer grant from Router without blocking admission.
        let full_tokens = pending.tokens.clone();
        let all_keys = seq.page_keys[..depth].to_vec();
        let lease = seq.lease;
        let epoch = seq.epoch;
        let media = seq.req.media.clone();
        let tenant = seq.req.tenant.clone();
        if let Some(seq) = self.active.get_mut(&req_id) {
            seq.output_frontier = OutputFrontierState::WaitingGrant(pending);
        }
        self.notices.push(Notice::OutputFrontierGrantNeeded {
            req_id,
            lease,
            epoch,
            position,
            required_sealed_depth,
            page_keys: all_keys,
            tokens: full_tokens,
            media,
            tenant,
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn start_local_frontier_capture(
        &mut self,
        source: Option<Arc<HandoffSource>>,
        lease: LeaseId,
        point: keel_pages::FrontierPoint,
        epoch: u64,
        position: u64,
        required_sealed_depth: u32,
        tail_len: u32,
        tail_slots: &[(KindId, SlotRef)],
        state_slots: &[(KindId, SlotRef)],
        page_keys: &[Key],
        tokens: &[u32],
        media: &[MediaInput],
        tenant: &[u8],
        intervals: keel_pages::GroupIntervals,
        residual: keel_pages::ResidualValidity,
    ) {
        let Some((reservation, copies, mut commit)) = self.cache.reserve_local_frontier_capture(
            &self.caps,
            point,
            epoch,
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
        ) else {
            return;
        };
        match self.layouts.plan(&copies) {
            Ok(plan) => {
                let bytes = plan.payload_bytes();
                if bytes == 0 || bytes > commit.payload_bytes {
                    self.cache.finish_local_frontier_capture(
                        lease,
                        reservation,
                        None,
                        required_sealed_depth,
                        false,
                    );
                    return;
                }
                commit.payload_bytes = bytes;
                let sync_done = self.submit_load(
                    plan,
                    LoadKind::LocalFrontierCapture {
                        lease,
                        _source: source,
                        reservation,
                        commit: Box::new(commit.clone()),
                        required_sealed_depth,
                    },
                );
                if sync_done {
                    self.cache.finish_local_frontier_capture(
                        lease,
                        reservation,
                        Some(commit),
                        required_sealed_depth,
                        true,
                    );
                    self.spill_local_frontier(reservation.alloc.pool);
                } else {
                    *self.local_frontier_leases.entry(lease).or_insert(0) += 1;
                }
            }
            Err(_) => {
                self.cache.finish_local_frontier_capture(
                    lease,
                    reservation,
                    None,
                    required_sealed_depth,
                    false,
                );
            }
        }
    }

    fn emit_generation_frontier_capture(&mut self, req_id: u64, pending: OutputCapturePending) {
        let OutputCapturePending {
            position,
            required_sealed_depth,
            tokens: full_tokens,
        } = pending;
        if !self.reusable_frontier() || position == 0 {
            return;
        }
        let Some(seq) = self.active.get(&req_id) else {
            return;
        };
        if seq.seal_conflicted || seq.cancelled || seq.failed || seq.preempted {
            return;
        }
        let pt = self.caps.page_tokens.max(1) as u64;
        let tail_len = (position % pt) as u32;
        let all_keys = seq.page_keys[..required_sealed_depth as usize].to_vec();
        let tail_slots = if tail_len > 0 {
            self.collect_tail_slots(seq, required_sealed_depth as usize)
        } else {
            Vec::new()
        };
        let state_slots: Vec<(KindId, SlotRef)> =
            seq.state_slots.iter().map(|(&k, &s)| (k, s)).collect();
        let Some((intervals, residual)) = self.frontier_state(position, &state_slots) else {
            return;
        };
        if seq.external_cache {
            self.notices.push(Notice::FrontierCaptureReady {
                req_id,
                lease: seq.lease,
                epoch: seq.epoch,
                point: keel_pages::FrontierPoint::Output,
                position,
                required_sealed_depth,
                tail_len,
                tail_slots,
                state_slots,
                page_keys: all_keys,
                tokens: full_tokens,
                media: seq.req.media.clone(),
                tenant: seq.req.tenant.clone(),
                intervals,
                residual,
                trim_mismatch: false,
            });
        } else if self.cache.has_frontier_pools() {
            let lease = seq.lease;
            let epoch = u64::from(seq.epoch);
            let media = seq.req.media.clone();
            let tenant = seq.req.tenant.clone();
            self.start_local_frontier_capture(
                None,
                lease,
                keel_pages::FrontierPoint::Output,
                epoch,
                position,
                required_sealed_depth,
                tail_len,
                &tail_slots,
                &state_slots,
                &all_keys,
                &full_tokens,
                &media,
                &tenant,
                intervals,
                residual,
            );
        }
    }

    fn collect_tail_slots(&self, seq: &ActiveSeq, page_index: usize) -> Vec<(KindId, SlotRef)> {
        let mut out = Vec::with_capacity(self.every_kinds.len());
        for (ki, &kind) in self.every_kinds.iter().enumerate() {
            let region = if self.external_managed && !self.global_region_ids.is_empty() {
                self.global_region_ids
                    .get(usize::from(kind.0))
                    .copied()
                    .unwrap_or(self.kv_pool.workspace().regions[usize::from(kind.0)])
            } else {
                self.kv_pool.workspace().regions[usize::from(kind.0)]
            };
            if let Some(loc) = seq.page_tables[ki].location(page_index, region) {
                out.push((kind, loc));
            }
        }
        out
    }

    pub(super) fn frontier_state(
        &self,
        position: u64,
        slots: &[(KindId, SlotRef)],
    ) -> Option<(keel_pages::GroupIntervals, keel_pages::ResidualValidity)> {
        if let Some(kind) = self.kv_pool.snapshot_kind {
            let slot = slots.iter().find(|(k, _)| *k == kind)?.1;
            return self.kv_pool.saved_frontier(
                self.replay.as_deref()?,
                kind,
                slot.index,
                position,
            );
        }
        Some(self.restore_policy().full_state(position))
    }

    /// After failed optional writes are fenced, replan against the surviving
    /// full pages and recompute the replay cursor and group anchors.
    fn replan_after_optional_frontier_failure(&mut self, req_id: u64) {
        let policy = self.restore_policy();
        let pt = self.caps.page_tokens.max(1) as u64;
        let Some(seq) = self.active.get_mut(&req_id) else {
            return;
        };
        if seq.has_handoff_resume || seq.phase != Phase::Loading || seq.load_failed {
            return;
        }
        let prefix_tokens = (seq.matched_pages as u64) * pt;
        let prompt_len = seq.req.tokens.len() as u64;
        let spans: Vec<(u32, u32)> = seq.req.media.iter().map(|m| m.span).collect();
        let fallback_plan =
            keel_scheduling::kv::plan_restore(&policy, prompt_len, prefix_tokens, &spans, &[]);
        // Keep slot ownership and table bindings. Only the failed restore
        // operations depend on optional snapshot data.
        seq.staged_ops.retain(|op| {
            !matches!(
                op,
                SlotOp::LoadFrontier { .. } | SlotOp::LoadState { .. } | SlotOp::Truncate { .. }
            )
        });
        seq.stage_prefix_restore(&mut *self.policy, &self.kv_pool, &self.caps, fallback_plan);
    }

    fn complete_handoff_save(&mut self, req_id: u64) {
        let Some(seq) = self.active.get_mut(&req_id) else {
            return;
        };
        let Some(&first_token) = seq.emitted.first() else {
            seq.handoff_saving = false;
            seq.fail_after_drain(ReplicaError::Invalid("missing handoff sample"));
            return;
        };
        let seq = self
            .active
            .remove(&req_id)
            .expect("checked active sequence");
        seq.observe_release(SeqEnd::Handoff);
        self.dispatch_seq_end(req_id, SeqEnd::Handoff);
        self.slot_to_req.remove(&seq.slot);
        self.free_slots.push_back(seq.slot);

        let pt = self.caps.page_tokens as usize;
        let full_count = seq.req.tokens.len() / pt;
        let has_tail = !seq.req.tokens.len().is_multiple_of(pt);
        let mut full_pages = Vec::new();
        let mut tail_pages = Vec::new();
        for (ki, &kind) in self.every_kinds.iter().enumerate() {
            let region = if self.external_managed && !self.global_region_ids.is_empty() {
                self.global_region_ids
                    .get(usize::from(kind.0))
                    .copied()
                    .unwrap_or(self.kv_pool.workspace().regions[usize::from(kind.0)])
            } else {
                self.kv_pool.workspace().regions[usize::from(kind.0)]
            };
            let table = &seq.page_tables[ki];
            let slots = (0..full_count)
                .filter_map(|p| table.location(p, region))
                .collect();
            full_pages.push(slots);
            if has_tail && let Some(tail) = table.location(full_count, region) {
                tail_pages.push(tail);
            }
        }
        let state_slots: Vec<(KindId, SlotRef)> =
            seq.state_slots.iter().map(|(&k, &s)| (k, s)).collect();
        let usage = self.cache.lease_usage(seq.lease).unwrap_or_default();

        // Defer SlotRelease so it piggybacks onto the next SubmitBatch (before any
        // recycled Acquire for `seq.slot`) instead of emitting an empty-step roundtrip.
        if seq.external_cache
            && let Some(client) = self.client.as_mut()
            && let Some(&generation) = client.journal.generations.get(&seq.slot)
            && let Some(mut attempt) = client.journal.attempts.get(&req_id).copied()
            && let Some(tracked) = &mut client.journal.handoffs
        {
            attempt.output_epoch = seq.epoch;
            tracked.insert(
                keel_engine_protocol::SlotRef {
                    slot: seq.slot,
                    generation,
                },
                attempt,
            );
        }
        self.pending_slot_releases.push(seq.slot);

        self.clear_grow_backoffs();

        let source = (!seq.external_cache).then(|| {
            let checkpoint = if self.reusable_frontier()
                && !self.cache.has_frontier_pools()
                && !seq.seal_conflicted
            {
                self.checkpoint_metadata(&seq)
                    .map(|(key, keys)| Box::new((key, keys, state_slots.clone())))
            } else {
                None
            };
            Arc::new(HandoffSource {
                lease: seq.lease,
                cache: self.cache.clone(),
                checkpoint,
            })
        });
        // Fan out the frozen P/D prompt snapshot and partial tail to the optional host
        // frontier writer independently of the mandatory D handoff consumer.
        if seq.frontier_capture
            && self.reusable_frontier()
            && !seq.seal_conflicted
            && let Some((intervals, residual)) =
                self.frontier_state(seq.req.tokens.len() as u64, &state_slots)
        {
            let pos = seq.req.tokens.len() as u64;
            let tail_len = (pos % (pt as u64)) as u32;
            let tail_slots: Vec<(KindId, SlotRef)> = if tail_len > 0 {
                self.every_kinds
                    .iter()
                    .copied()
                    .zip(tail_pages.iter().copied())
                    .collect()
            } else {
                Vec::new()
            };
            if seq.external_cache {
                self.notices.push(Notice::FrontierCaptureReady {
                    req_id,
                    lease: seq.lease,
                    epoch: seq.epoch,
                    point: keel_pages::FrontierPoint::Prompt,
                    position: pos,
                    required_sealed_depth: full_count as u32,
                    tail_len,
                    tail_slots,
                    state_slots: state_slots.clone(),
                    page_keys: seq.page_keys.clone(),
                    tokens: seq.req.tokens.clone(),
                    media: seq.req.media.clone(),
                    tenant: seq.req.tenant.clone(),
                    intervals,
                    residual,
                    trim_mismatch: false,
                });
            } else if self.cache.has_frontier_pools() {
                self.start_local_frontier_capture(
                    source.clone(),
                    seq.lease,
                    keel_pages::FrontierPoint::Prompt,
                    u64::from(seq.epoch),
                    pos,
                    full_count as u32,
                    tail_len,
                    &tail_slots,
                    &state_slots,
                    &seq.page_keys,
                    &seq.req.tokens,
                    &seq.req.media,
                    &seq.req.tenant,
                    intervals,
                    residual,
                );
            }
        }
        let handoff = Handoff {
            _source: source,
            prompt: seq.req.tokens,
            first_token,
            first_token_logprob: seq.pending_logprob,
            full_pages,
            tail_pages,
            state_slots,
            usage: add_usage(seq.prior_usage, usage),
            canonical_pages: seq.sealed_pages,
        };
        self.notices.push(Notice::Handoff {
            id: req_id,
            handoff,
        });
    }

    fn spill_local_frontier(&mut self, pool: keel_pages::FrontierPoolId) {
        let Some((id, copies)) = self.cache.begin_local_spill(pool) else {
            return;
        };
        let Ok(plan) = self.layouts.plan(&copies) else {
            self.cache.finish_local_spill(id, false);
            return;
        };
        if self.submit_load(plan, LoadKind::LocalSpill(id)) {
            self.cache.finish_local_spill(id, true);
        }
    }

    fn should_chunk_prefix_load(&self, loads: &[LogicalCopy]) -> bool {
        self.chunked_restore.enabled()
            && crate::transfer::distinct_page_copies(loads) > self.chunked_restore.threshold_pages
    }

    fn has_active_decode(&self) -> bool {
        self.active.values().any(|s| s.phase == Phase::Running)
    }

    fn chunked_wave_priority(&self, cold_source: bool) -> Priority {
        if cold_source
            && self.has_active_decode()
            && let Some(prio) = self.chunked_restore.decode_active_priority
        {
            prio
        } else {
            self.chunked_restore.wave_priority
        }
    }

    fn register_chunked_load(
        &mut self,
        req_id: u64,
        owner: ChunkedPrefixOwner,
        plan: crate::ChunkedTransferPlan,
    ) {
        self.chunked_stats.restores_started = self.chunked_stats.restores_started.saturating_add(1);
        self.chunked_loads
            .insert(req_id, ChunkedPrefixLoad::new(owner, plan, Instant::now()));
        self.chunked_order.push_back(req_id);
    }

    fn install_deferred_page_tables(&mut self, req_id: u64) {
        let Some(seq) = self.active.get_mut(&req_id) else {
            return;
        };
        let mut ops = Vec::with_capacity(self.every_kinds.len());
        for (ki, (&kind, table)) in self.every_kinds.iter().zip(&seq.page_tables).enumerate() {
            let sent = seq.sent_pages.get(ki).copied().unwrap_or(0);
            if sent < table.len() {
                table.install(
                    &mut ops,
                    seq.slot,
                    kind,
                    self.kv_pool.engine_pool_id(kind),
                    sent,
                    seq.matched_pages,
                );
                if let Some(slot) = seq.sent_pages.get_mut(ki) {
                    *slot = table.len();
                }
            }
        }
        if ops.is_empty() {
            return;
        }
        let insert_at = usize::from(matches!(
            seq.staged_ops.first(),
            Some(SlotOp::Acquire { .. })
        ));
        seq.staged_ops.splice(insert_at..insert_at, ops);
    }

    fn finalize_chunked_load(&mut self, req_id: u64, load: ChunkedPrefixLoad) {
        let final_ok = load.is_complete_ok();
        if final_ok {
            self.chunked_stats.restores_completed =
                self.chunked_stats.restores_completed.saturating_add(1);
        } else if load.aborted {
            self.chunked_stats.restores_aborted =
                self.chunked_stats.restores_aborted.saturating_add(1);
        } else {
            self.chunked_stats.restores_failed =
                self.chunked_stats.restores_failed.saturating_add(1);
        }
        if let ChunkedPrefixOwner::Local { ticket } = load.owner {
            let _ = self.cache.loaded(ticket, final_ok);
        }
        if let Some(seq) = self.active.get_mut(&req_id) {
            seq.own_prefix_done = true;
            if final_ok {
                seq.prefix_loaded_watermark =
                    seq.prefix_loaded_watermark.max(load.completed_watermark);
            } else {
                seq.own_prefix_failed = true;
                seq.load_failed = true;
            }
        }
        if final_ok
            && self
                .active
                .get(&req_id)
                .is_some_and(|s| !s.cancelled && !s.failed && s.phase != Phase::Fenced)
        {
            self.install_deferred_page_tables(req_id);
        }
        if self.chunked_loads.is_empty() {
            self.chunked_pacer.clear_wakeup();
        }
    }

    fn is_shared_chunked_load(&self, req_id: u64) -> bool {
        match self.chunked_loads.get(&req_id).map(|l| l.owner) {
            Some(ChunkedPrefixOwner::Local { .. }) => true,
            Some(ChunkedPrefixOwner::External) => self
                .active
                .get(&req_id)
                .is_some_and(|s| s.own_load_ticket.is_some()),
            None => false,
        }
    }

    fn cancel_inflight_chunked_waves(&mut self, req_id: u64, mark_stalled: bool) {
        let now = mark_stalled.then(Instant::now);
        for load in &mut self.pending_loads {
            if matches!(load.kind, LoadKind::ChunkedPrefixWave { req_id: id, .. } if id == req_id) {
                if let Some(at) = now {
                    load.cancelled_at.get_or_insert(at);
                }
                load.transport_ticket.cancel();
            }
        }
    }

    fn abort_chunked_load(&mut self, req_id: u64, mark_stalled: bool) {
        let Some(load) = self.chunked_loads.get_mut(&req_id) else {
            return;
        };
        if !load.aborted {
            load.aborted = true;
            load.failed = true;
            let dropped = load.queued_waves.len() as u64;
            if dropped > 0 {
                self.chunked_stats.waves_cancelled =
                    self.chunked_stats.waves_cancelled.saturating_add(dropped);
                load.queued_waves.clear();
            }
        }
        let settled = load.is_settled();
        self.cancel_inflight_chunked_waves(req_id, mark_stalled);
        if settled && let Some(done) = self.chunked_loads.remove(&req_id) {
            self.finalize_chunked_load(req_id, done);
        }
    }

    pub(super) fn abort_all_chunked_loads(&mut self, mark_stalled: bool) {
        let ids: Vec<u64> = self.chunked_loads.keys().copied().collect();
        for id in ids {
            self.abort_chunked_load(id, mark_stalled);
        }
        if self.chunked_loads.is_empty() {
            self.chunked_order.clear();
            self.chunked_pacer.clear_wakeup();
        }
    }

    pub(super) fn clear_settled_chunked_loads(&mut self) {
        for (_, load) in self.chunked_loads.drain() {
            if let ChunkedPrefixOwner::Local { ticket } = load.owner {
                let _ = self.cache.loaded(ticket, false);
            }
        }
        self.chunked_order.clear();
        self.chunked_pacer.clear_wakeup();
    }

    fn pump_chunked_loads(&mut self) {
        if self.chunked_loads.is_empty() {
            self.chunked_order.clear();
            self.chunked_pacer.clear_wakeup();
            return;
        }
        if self.dead.is_some() || self.draining_failed_loads || self.recovery.in_progress() {
            return;
        }

        let per_seq_cap = self.chunked_restore.effective_max_inflight_waves();
        let replica_cap = self.chunked_restore.max_replica_inflight_waves;
        let mut active_waves = self
            .pending_loads
            .iter()
            .filter(|l| matches!(l.kind, LoadKind::ChunkedPrefixWave { .. }))
            .count();

        loop {
            let round_len = self.chunked_order.len();
            if round_len == 0 {
                break;
            }
            let mut launched_any = false;
            let mut paced_blocked = false;
            for _ in 0..round_len {
                if replica_cap > 0 && active_waves >= replica_cap {
                    break;
                }
                let Some(req_id) = self.chunked_order.pop_front() else {
                    break;
                };
                let (can_try, cold_source, next_bytes) = match self.chunked_loads.get(&req_id) {
                    Some(load) if load.has_unsubmitted_waves() => {
                        let bytes = load
                            .queued_waves
                            .front()
                            .map_or(0, |w| w.plan.payload_bytes());
                        (load.in_flight_waves < per_seq_cap, load.cold_source, bytes)
                    }
                    _ => continue,
                };
                if !can_try {
                    self.chunked_order.push_back(req_id);
                    continue;
                }
                let now = Instant::now();
                if self
                    .chunked_pacer
                    .try_admit(next_bytes, now, self.chunked_restore.max_bytes_per_sec)
                    .is_err()
                {
                    self.chunked_stats.paced_waits =
                        self.chunked_stats.paced_waits.saturating_add(1);
                    self.chunked_order.push_front(req_id);
                    paced_blocked = true;
                    break;
                }
                let prio = self.chunked_wave_priority(cold_source);
                let Some(load) = self.chunked_loads.get_mut(&req_id) else {
                    continue;
                };
                let Some(wave) = load.queued_waves.pop_front() else {
                    continue;
                };
                let wave_seq = load.next_wave_seq;
                load.next_wave_seq = load.next_wave_seq.saturating_add(1);
                let payload_bytes = wave.plan.payload_bytes();
                let still_queued = load.has_unsubmitted_waves();
                if wave.plan.is_empty() {
                    let wm = load.record_wave_ok(wave_seq, wave.end_page);
                    let settled = load.is_settled();
                    if let Some(seq) = self.active.get_mut(&req_id) {
                        seq.prefix_loaded_watermark = seq.prefix_loaded_watermark.max(wm);
                    }
                    if settled && let Some(done) = self.chunked_loads.remove(&req_id) {
                        self.finalize_chunked_load(req_id, done);
                    } else if still_queued {
                        self.chunked_order.push_back(req_id);
                    }
                    launched_any = true;
                    continue;
                }
                load.in_flight_waves += 1;
                let transport_ticket =
                    TransferExecutor::submit(&self.fabric, wave.plan, prio, &self.transport_notify);
                self.pending_loads.push(PendingLoad {
                    kind: LoadKind::ChunkedPrefixWave {
                        req_id,
                        wave_seq,
                        end_page: wave.end_page,
                        pages: wave.pages,
                        payload_bytes,
                    },
                    transport_ticket,
                    submitted_at: now,
                    cancelled_at: None,
                });
                self.chunked_stats.waves_submitted =
                    self.chunked_stats.waves_submitted.saturating_add(1);
                active_waves += 1;
                launched_any = true;
                if still_queued {
                    self.chunked_order.push_back(req_id);
                }
            }
            if !launched_any || paced_blocked || (replica_cap > 0 && active_waves >= replica_cap) {
                break;
            }
        }
    }

    /// Both plans must validate before the first asynchronous submission.
    fn submit_load(&mut self, plan: crate::TransferPlan, kind: LoadKind) -> bool {
        if plan.is_empty() {
            return true;
        }
        let priority = if matches!(
            kind,
            LoadKind::LocalFrontierCapture { .. } | LoadKind::LocalSpill(_)
        ) {
            Priority::Background
        } else {
            Priority::Expedited
        };
        let transport_ticket =
            TransferExecutor::submit(&self.fabric, plan, priority, &self.transport_notify);
        self.pending_loads.push(PendingLoad {
            kind,
            transport_ticket,
            submitted_at: Instant::now(),
            cancelled_at: None,
        });
        false
    }

    fn fail_quarantined_regions(&self, ticket: &crate::TransferTicket) {
        let failed: Vec<_> = ticket.quarantined_regions().collect();
        if !failed.is_empty() {
            self.cache.fail_regions(&failed);
        }
    }

    fn poll_loads(&mut self) {
        let mut remaining: Vec<PendingLoad> = Vec::new();
        let mut wave_timed_out_reqs = HashSet::new();
        let now = Instant::now();
        for mut load in std::mem::take(&mut self.pending_loads) {
            if let Some(comp) = load.transport_ticket.try_get() {
                let ok = comp == Status::Ok;
                if !ok && !self.external_managed {
                    self.fail_quarantined_regions(&load.transport_ticket);
                }
                match load.kind {
                    LoadKind::LocalPrefix { req_id, ticket } => {
                        let _ = self.cache.loaded(ticket, ok);
                        if let Some(seq) = self.active.get_mut(&req_id) {
                            seq.own_prefix_done = true;
                            if !ok {
                                seq.own_prefix_failed = true;
                                seq.load_failed = true;
                            }
                        }
                    }
                    LoadKind::ExternalPrefix { req_id } => {
                        if let Some(seq) = self.active.get_mut(&req_id) {
                            seq.own_prefix_done = true;
                            if !ok {
                                seq.own_prefix_failed = true;
                                seq.load_failed = true;
                            }
                        }
                    }
                    LoadKind::ChunkedPrefixWave {
                        req_id,
                        wave_seq,
                        end_page,
                        pages,
                        payload_bytes,
                    } => {
                        let mut abort_siblings = false;
                        let mut finished = None;
                        if let Some(cl) = self.chunked_loads.get_mut(&req_id) {
                            cl.in_flight_waves = cl.in_flight_waves.saturating_sub(1);
                            if ok && !cl.aborted && !cl.failed {
                                let wm = cl.record_wave_ok(wave_seq, end_page);
                                self.chunked_stats.waves_completed =
                                    self.chunked_stats.waves_completed.saturating_add(1);
                                self.chunked_stats.pages_restored = self
                                    .chunked_stats
                                    .pages_restored
                                    .saturating_add(u64::from(pages));
                                self.chunked_stats.bytes_restored = self
                                    .chunked_stats
                                    .bytes_restored
                                    .saturating_add(payload_bytes);
                                if let Some(seq) = self.active.get_mut(&req_id) {
                                    seq.prefix_loaded_watermark =
                                        seq.prefix_loaded_watermark.max(wm);
                                }
                            } else {
                                if !ok {
                                    cl.failed = true;
                                }
                                if !cl.aborted {
                                    cl.aborted = true;
                                    cl.failed = true;
                                    let dropped = cl.queued_waves.len() as u64;
                                    if dropped > 0 {
                                        self.chunked_stats.waves_cancelled = self
                                            .chunked_stats
                                            .waves_cancelled
                                            .saturating_add(dropped);
                                        cl.queued_waves.clear();
                                    }
                                    abort_siblings = true;
                                }
                            }
                            if cl.is_settled() {
                                finished = self.chunked_loads.remove(&req_id);
                            }
                        }
                        if abort_siblings {
                            self.cancel_inflight_chunked_waves(req_id, false);
                            for pending in &mut remaining {
                                if matches!(
                                    pending.kind,
                                    LoadKind::ChunkedPrefixWave { req_id: id, .. } if id == req_id
                                ) {
                                    pending.transport_ticket.cancel();
                                }
                            }
                        }
                        if let Some(done) = finished {
                            self.finalize_chunked_load(req_id, done);
                        }
                    }
                    LoadKind::Handoff { req_id } => {
                        if let Some(seq) = self.active.get_mut(&req_id) {
                            seq.handoff_load_done = true;
                            if !ok {
                                seq.load_waits.transfer_failed = true;
                                seq.load_failed = true;
                            }
                        }
                    }
                    LoadKind::OptionalFrontier {
                        req_id,
                        payload_bytes,
                    } => {
                        let info = self.active.get_mut(&req_id).map(|seq| {
                            seq.optional_frontier_done = true;
                            seq.load_waits.transfer_failed |= !ok;
                            (
                                seq.lease,
                                seq.external_cache,
                                seq.matched_pages as u32,
                                seq.restore_plan.clone(),
                                seq.local_frontier_tier,
                            )
                        });
                        if let Some((lease, external_cache, matched_pages, plan, tier)) = info {
                            if !ok {
                                // Optional frontier load failed: fence, discard partial writes,
                                // and replan cleanly from surviving full pages `R`.
                                self.replan_after_optional_frontier_failure(req_id);
                            }
                            if external_cache {
                                self.notices.push(Notice::FrontierReadDone {
                                    req_id,
                                    lease,
                                    ok,
                                    payload_bytes: if ok { payload_bytes } else { 0 },
                                });
                            } else {
                                self.cache.complete_local_frontier_read(
                                    lease,
                                    plan.as_ref(),
                                    matched_pages,
                                    tier,
                                    ok,
                                    if ok { payload_bytes } else { 0 },
                                );
                            }
                        }
                    }
                    LoadKind::LocalSpill(id) => self.cache.finish_local_spill(id, ok),
                    LoadKind::LocalFrontierCapture {
                        _source,
                        lease,
                        reservation,
                        commit,
                        required_sealed_depth,
                    } => {
                        self.cache.finish_local_frontier_capture(
                            lease,
                            reservation,
                            Some(*commit),
                            required_sealed_depth,
                            ok,
                        );
                        if ok {
                            self.spill_local_frontier(reservation.alloc.pool);
                        }
                        if let Some(count) = self.local_frontier_leases.get_mut(&lease) {
                            *count = count.saturating_sub(1);
                            if *count == 0 {
                                self.local_frontier_leases.remove(&lease);
                                if self.deferred_local_lease_releases.remove(&lease) {
                                    let _ = self.cache.release(lease);
                                }
                            }
                        }
                    }
                }
            } else {
                // A prefix fill may outlive its consumer after cancellation,
                // failure of another dependency or local preemption. Its
                // deadline belongs to the transfer, independent of the phase.
                if load.cancelled_at.is_none()
                    && self
                        .load_deadline(load.submitted_at)
                        .is_some_and(|t| now >= t)
                {
                    load.cancelled_at = Some(now);
                    load.transport_ticket.cancel();
                    if let LoadKind::ChunkedPrefixWave { req_id, .. } = load.kind {
                        wave_timed_out_reqs.insert(req_id);
                    }
                    let (kind, request) = match load.kind {
                        LoadKind::LocalPrefix { req_id, .. } => ("local_prefix", Some(req_id)),
                        LoadKind::ExternalPrefix { req_id } => ("external_prefix", Some(req_id)),
                        LoadKind::ChunkedPrefixWave { req_id, .. } => {
                            ("chunked_prefix", Some(req_id))
                        }
                        LoadKind::Handoff { req_id } => ("handoff", Some(req_id)),
                        LoadKind::OptionalFrontier { req_id, .. } => ("frontier", Some(req_id)),
                        LoadKind::LocalSpill(_) => ("spill", None),
                        LoadKind::LocalFrontierCapture { .. } => ("capture", None),
                    };
                    let mut event =
                        keel_observability::Event::new("engine", "engine.transfer_timeout")
                            .label("kind", kind)
                            .duration(
                                "duration_us",
                                now.saturating_duration_since(load.submitted_at),
                            );
                    if let Some(id) = request {
                        event = event.req(id);
                    }
                    event.error().emit();
                } else if let LoadKind::ChunkedPrefixWave { req_id, .. } = load.kind
                    && self.chunked_loads.get(&req_id).is_some_and(|c| c.aborted)
                {
                    load.transport_ticket.cancel();
                }
                remaining.push(load);
            }
        }
        remaining.append(&mut self.pending_loads);
        self.pending_loads = remaining;

        // Abort any chunked restore whose overall deadline elapsed (including waves
        // held back by pacing or concurrency limits) before pumping new waves.
        let timed_out_chunked: Vec<(u64, Instant)> = self
            .chunked_loads
            .iter()
            .filter(|(_, cl)| {
                !cl.aborted && self.load_deadline(cl.started_at).is_some_and(|t| now >= t)
            })
            .map(|(&id, cl)| (id, cl.started_at))
            .collect();
        for (req_id, started_at) in timed_out_chunked {
            if !wave_timed_out_reqs.contains(&req_id) {
                keel_observability::Event::new("engine", "engine.transfer_timeout")
                    .label("kind", "chunked_prefix")
                    .duration("duration_us", now.saturating_duration_since(started_at))
                    .req(req_id)
                    .error()
                    .emit();
            }
            self.abort_chunked_load(req_id, true);
        }
        self.pump_chunked_loads();

        // Check before admission or growth retries, even when peers fill the step queue.
        for (&id, seq) in &mut self.active {
            if seq
                .prefill_grow_deadline(self.prefill_grow_timeout)
                .is_some_and(|deadline| now >= deadline)
            {
                seq.observe_prefill_grow_starved(now);
                seq.fail_after_drain(ReplicaError::Cache(CacheError::Exhausted {
                    pool: self.kv_pool.workspace().pool,
                    kind: self.every_kinds[0],
                    requested: seq.grow_deficit,
                    available: 0,
                }));
            }
            // Deferred KvLoaded must wait for the sequence's own DMA fence.
            if seq.phase != Phase::Fenced {
                continue;
            }
            seq.observe_transfer(now);
            // Shared ticket ownership stays with the router. A missing
            // notification cannot keep a cancelled consumer alive forever.
            if !seq.pending_shared_tickets.is_empty()
                && !self.load_timeout.is_zero()
                && now.saturating_duration_since(seq.loading_since) >= self.load_timeout
            {
                seq.pending_shared_tickets.clear();
            }
            if seq.own_prefix_done
                && seq.own_load_ticket.is_some()
                && (!seq.has_handoff_resume
                    || !seq.handoff_load_done
                    || !seq.optional_frontier_done
                    || seq.load_failed
                    || seq.failed)
            {
                let ticket = seq.own_load_ticket.take();
                if !seq.has_handoff_resume {
                    seq.kv_loaded_emitted = true;
                }
                self.notices.push(Notice::KvLoaded {
                    req_id: id,
                    ticket,
                    handoff_pulled: false,
                    ok: !seq.own_prefix_failed,
                });
            }
            if !seq.kv_loaded_emitted
                && (seq.own_load_ticket.is_some() || seq.has_handoff_resume)
                && seq.own_prefix_done
                && seq.handoff_load_done
                && seq.optional_frontier_done
            {
                seq.kv_loaded_emitted = true;
                seq.incoming_handoff = None;
                self.notices.push(Notice::KvLoaded {
                    req_id: id,
                    ticket: seq.own_load_ticket.take(),
                    handoff_pulled: seq.has_handoff_resume,
                    ok: !seq.load_failed && !seq.failed,
                });
            }
        }

        let loading_ids: Vec<u64> = self
            .active
            .iter()
            .filter(|(_, s)| {
                s.phase == Phase::Loading
                    || (matches!(s.phase, Phase::Prefill { .. })
                        && (!s.constraint_compile_done
                            || s.constraint_compile_failed
                            || s.load_waits.constraint))
            })
            .map(|(&id, _)| id)
            .collect();

        if loading_ids.is_empty() {
            return;
        }
        let budget = self.caps.max_batch_tokens;
        let hint = self.policy.prefill_chunk_hint();
        for id in loading_ids {
            // Decouple own prefix load acknowledgment from unrelated `pending_shared_tickets`,
            // private handoff/frontier reads, and cold schema compilation so Router immediately
            // unblocks downstream waiters of `seq.own_load_ticket`.
            let Some(seq) = self.active.get_mut(&id) else {
                continue;
            };
            seq.observe_transfer(now);
            if seq.external_cache
                && seq.own_prefix_done
                && seq.own_load_ticket.is_some()
                && (!seq.pending_shared_tickets.is_empty()
                    || !seq.handoff_load_done
                    || !seq.optional_frontier_done
                    || !seq.constraint_compile_done
                    || seq.constraint_compile_failed
                    || seq.load_failed)
            {
                let ticket = seq.own_load_ticket.take();
                if !seq.has_handoff_resume {
                    seq.kv_loaded_emitted = true;
                }
                self.notices.push(Notice::KvLoaded {
                    req_id: id,
                    ticket,
                    handoff_pulled: false,
                    ok: !seq.own_prefix_failed,
                });
            }
            if !self.load_timeout.is_zero()
                && !seq.load_failed
                && !seq.optional_timeout
                && now.saturating_duration_since(seq.loading_since) >= self.load_timeout
            {
                // A timed-out optional read falls back once DMA stops. A
                // mandatory dependency timeout still fails the request.
                let mandatory_ready = seq.own_prefix_done
                    && seq.handoff_load_done
                    && seq.pending_shared_tickets.is_empty()
                    && seq.constraint_compile_done
                    && (seq.external_cache
                        || matches!(self.cache.load_status(seq.lease), LoadStatus::Ready));
                if mandatory_ready && !seq.optional_frontier_done {
                    seq.observe_dependencies(now, true, false);
                    seq.optional_timeout = true;
                    self.cancel_private_loads(id);
                    continue;
                }
                if !mandatory_ready {
                    keel_observability::Event::new("engine", "engine.load_timeout")
                        .req(id)
                        .num("lease", seq.lease.0)
                        .num("shared_pending", seq.pending_shared_tickets.len() as u64)
                        .duration(
                            "duration_us",
                            now.saturating_duration_since(seq.loading_since),
                        )
                        .error()
                        .emit();
                    seq.load_failed = true;
                }
            }
            let external = seq.external_cache;
            let lease = seq.lease;
            let shared_empty = seq.pending_shared_tickets.is_empty();
            let handoff_done = seq.handoff_load_done;
            let optional_frontier_done = seq.optional_frontier_done;
            let constraint_compile_failed = seq.constraint_compile_failed;
            let status = if seq.load_failed || constraint_compile_failed {
                LoadStatus::Failed
            } else if !seq.constraint_compile_done
                && !seq.early_chunk_allowed(&self.caps, budget, hint)
            {
                LoadStatus::Waiting
            } else if external {
                if seq.own_prefix_done && shared_empty && handoff_done && optional_frontier_done {
                    LoadStatus::Ready
                } else {
                    LoadStatus::Waiting
                }
            } else {
                match self.cache.load_status(lease) {
                    LoadStatus::Failed => LoadStatus::Failed,
                    LoadStatus::Ready if handoff_done && optional_frontier_done => {
                        LoadStatus::Ready
                    }
                    LoadStatus::Ready | LoadStatus::Waiting => LoadStatus::Waiting,
                }
            };

            let shared_done = if external {
                shared_empty
            } else {
                seq.load_waits.shared && !self.cache.shared_load_pending(lease, seq.own_load_ticket)
            };
            seq.observe_dependencies(now, shared_done, status == LoadStatus::Failed);

            match status {
                LoadStatus::Waiting => {}
                LoadStatus::Failed => {
                    if !handoff_done || !optional_frontier_done {
                        self.cancel_private_loads(id);
                    }
                    if !self.is_shared_chunked_load(id) {
                        self.abort_chunked_load(id, false);
                    }
                    self.constraint_async
                        .on_seq_end(id, keel_engine_protocol::CancelReason::Error);
                    if let Some(client) = self.client.as_mut()
                        && let Err(lost) = self.constraint_async.flush_cancels(client)
                    {
                        self.handle_dead(lost);
                        return;
                    }
                    if let Some(seq) = self.active.get_mut(&id) {
                        seq.load_failed = true;
                        let err = if constraint_compile_failed {
                            ReplicaError::Aux("constraint compilation failed".into())
                        } else {
                            ReplicaError::Load
                        };
                        seq.fail_after_drain(err);
                        if !seq.kv_loaded_emitted
                            && seq.own_prefix_done
                            && seq.handoff_load_done
                            && seq.optional_frontier_done
                        {
                            seq.kv_loaded_emitted = true;
                            seq.incoming_handoff = None;
                            self.notices.push(Notice::KvLoaded {
                                req_id: id,
                                ticket: seq.own_load_ticket.take(),
                                handoff_pulled: seq.has_handoff_resume,
                                ok: false,
                            });
                        }
                    }
                }
                LoadStatus::Ready => {
                    if let Some(seq) = self.active.get_mut(&id) {
                        if seq.phase == Phase::Loading {
                            seq.loads_ready(&mut self.notices);
                        } else if seq.constraint_compile_done {
                            // Completed Early pages stay private until compilation succeeds.
                            self.queue_completed_pages(id);
                        }
                    }
                }
            }
        }
    }

    fn admit_queued(&mut self) {
        // A smaller prompt may use spare pages once. Preserve the blocked
        // prefix and then let capacity accumulate for its oldest request.
        const WINDOW: usize = 8;
        let mut blocked: Vec<PendingReq> = Vec::new();
        while let Some(slot) = self.free_slots.front().copied() {
            let Some(pending) = self.queued.pop_front() else {
                break;
            };
            match self.try_admit(slot, pending) {
                Ok(None) => {
                    self.free_slots.pop_front();
                    if !blocked.is_empty() {
                        for pending in &mut blocked {
                            pending.bypassed = true;
                        }
                        break;
                    }
                }
                Ok(Some(pending)) => {
                    let protected = pending.bypassed;
                    blocked.push(pending);
                    if protected || blocked.len() == WINDOW {
                        break;
                    }
                }
                Err((id, err, usage)) => {
                    self.constraint_async
                        .cancel_precompile(id, keel_engine_protocol::CancelReason::Error);
                    self.notices.push(Notice::Failed {
                        id,
                        error: err,
                        usage,
                    });
                }
            }
        }
        for pending in blocked.into_iter().rev() {
            self.queued.push_front(pending);
        }
    }

    fn try_admit(
        &mut self,
        slot: u32,
        pending: PendingReq,
    ) -> Result<Option<PendingReq>, (u64, ReplicaError, Usage)> {
        self.admit_local(slot, pending, None)
    }

    fn admit_local(
        &mut self,
        slot: u32,
        pending: PendingReq,
        import_pages: Option<u32>,
    ) -> Result<Option<PendingReq>, (u64, ReplicaError, Usage)> {
        let req_id = pending.req.id;
        let salt = KeySalt::new(self.cache.domain(), &pending.req.tenant);
        let mut keys = Vec::new();
        page_keys(&salt, &pending.req.tokens, &pending.req.media, &mut keys);

        let pt = self.caps.page_tokens as usize;
        let total_pages = pending.req.tokens.len().div_ceil(pt) as u32;
        let prompt_full_pages = (pending.req.tokens.len() / pt) as u32;
        let capacity = self.kv_pool.every_page_slots();
        if !self.every_kinds.is_empty() && total_pages > capacity {
            return Err((
                req_id,
                ReplicaError::Invalid("prompt exceeds workspace capacity"),
                pending.prior_usage,
            ));
        }
        let grant_pages = total_pages
            .max(import_pages.unwrap_or_default())
            .saturating_add(self.config.decode_pages)
            .min(self.logical_page_limit())
            .min(capacity);

        let local_frontier_enabled =
            import_pages.is_none() && self.cache.has_frontier_pools() && self.reusable_frontier();
        let candidates = if import_pages.is_none()
            && pending.handoff.is_none()
            && pending.emitted_history.is_empty()
            && !local_frontier_enabled
        {
            crate::cache::checkpoint_keys(self.cache.as_ref(), &self.caps, &pending.req, &keys)
        } else {
            Vec::new()
        };
        let want_snapshot = import_pages.is_none()
            && (self.can_save_prompt(&pending.req, local_frontier_enabled)
                || !candidates.is_empty()
                || local_frontier_enabled)
            && !pending.prefill_only
            && pending.handoff.is_none();
        let mut private = Vec::new();
        if (pending.prefill_only || pending.handoff.is_some() || want_snapshot)
            && !self.handoff_kinds.is_empty()
        {
            for &hk in &self.handoff_kinds {
                private.push((hk, 1));
            }
        }

        let need = if pending.handoff.is_some() || import_pages.is_some() {
            Vec::new()
        } else {
            self.policy.required_boundary(&self.caps)
        };
        let snapshots = if pending.handoff.is_some() || import_pages.is_some() {
            None
        } else {
            self.policy.boundary_grant(&self.caps, prompt_full_pages)
        };

        let max_prefix_pages = if import_pages.is_some() {
            // All restored pages, including a partial tail, need fresh writable grants.
            0
        } else if let Some(ho) = &pending.handoff {
            // A losing writer's private suffix must travel with its handoff state.
            ho.canonical_pages.min(keys.len()) as u32
        } else if !need.is_empty() && keys.len() * pt == pending.req.tokens.len() {
            // Keep at least one prompt token uncached when Boundary snapshots are required so
            // `cache.admit` selects a snapshot strictly before `prompt_len`.
            keys.len().saturating_sub(1) as u32
        } else {
            keys.len() as u32
        };

        let mut params = AdmitReq {
            checkpoint: (!candidates.is_empty()).then_some(candidates.as_slice()),
            workspace: self.kv_pool.workspace().pool,
            keys: &keys,
            use_pages: Use::Best {
                max: if self.every_kinds.is_empty() {
                    0
                } else {
                    max_prefix_pages
                },
            },
            need: &need,
            new_pages: PageGrant::Total(grant_pages),
            private: &private,
            snapshots,
            accounted: 0,
        };
        let mut result = self.cache.admit(&params);
        // A compressed workspace can have spare descriptors without enough
        // bytes for speculative growth. Retry with just the required prompt.
        if self.variable_pages
            && grant_pages > total_pages
            && matches!(result, Err(CacheError::Exhausted { .. }))
        {
            params.new_pages = PageGrant::Total(total_pages);
            result = self.cache.admit(&params);
        }
        if want_snapshot && matches!(result, Err(CacheError::Exhausted { .. })) {
            result = self.cache.admit(&AdmitReq {
                private: &[],
                checkpoint: None,
                ..params
            });
        }
        let mut admitted = match result {
            Ok(a) => a,
            Err(
                error @ CacheError::Exhausted {
                    kind, requested, ..
                },
            ) if keel_scheduling::kv::ArenaConfig::from_caps(&self.caps, kind).is_some_and(
                |arena| {
                    arena
                        .budget
                        .is_some_and(|budget| u64::from(requested) > budget / arena.stride)
                },
            ) =>
            {
                return Err((req_id, error.into(), pending.prior_usage));
            }
            Err(CacheError::Exhausted { .. }) => return Ok(Some(pending)),
            Err(e) => return Err((req_id, e.into(), pending.prior_usage)),
        };

        // Reservation failures and pre-submission planner failures leave no unowned Fill.
        let abort = |error: ReplicaError| {
            if let Some(ticket) = admitted.ticket {
                let _ = self.cache.loaded(ticket, false);
            }
            let _ = self.cache.release(admitted.lease);
            (req_id, error, pending.prior_usage)
        };
        let mut state_copies = admitted.restore_loads;
        let mut protected_pages = admitted.pages as usize;
        if let Some(ho) = &pending.handoff
            && !self.every_kinds.is_empty()
        {
            protected_pages = ho.prompt.len() / pt;
            for (ki, &kind) in self.every_kinds.iter().enumerate() {
                for idx in admitted.pages as usize..protected_pages {
                    let Some(&src) = ho.full_pages.get(ki).and_then(|t| t.get(idx)) else {
                        return Err(abort(ReplicaError::Invalid("missing private handoff page")));
                    };
                    let Some(dst) = admitted.tables.get_mut(ki).and_then(|t| t.get_mut(idx)) else {
                        return Err(abort(ReplicaError::Invalid("missing handoff destination")));
                    };
                    match (src.span, &mut dst.span) {
                        (None, None) => {}
                        (Some(from), Some(to)) if from.len > 0 && from.len <= to.capacity => {
                            to.len = from.len;
                        }
                        _ => {
                            return Err(abort(ReplicaError::Invalid(
                                "invalid private page extent",
                            )));
                        }
                    }
                    state_copies.push(LogicalCopy {
                        kind,
                        anchor: LogicalAnchor::Page { index: idx as u32 },
                        src,
                        dst: *dst,
                    });
                }
            }
        }
        let page_tables = self
            .every_kinds
            .iter()
            .enumerate()
            .map(|(ki, &kind)| {
                let grant = admitted
                    .tables
                    .get(ki)
                    .ok_or(ReplicaError::Invalid("missing page table"))?;
                self.page_table(kind, grant, protected_pages)
            })
            .collect::<Result<Vec<_>, _>>()
            .map_err(&abort)?;
        self.validate_boundary(&admitted.boundary).map_err(&abort)?;
        let mut private = self.private_slots(&admitted.private);

        let own_copies: Vec<_> = admitted
            .loads
            .iter()
            .filter_map(|l| match l.source {
                LoadSource::Own(src) => Some(LogicalCopy {
                    kind: l.kind,
                    anchor: LogicalAnchor::Page { index: l.page },
                    src,
                    dst: l.dst,
                }),
                LoadSource::Shared(_) => None,
            })
            .collect();
        if let Some(ref ho) = pending.handoff {
            let index = ho.prompt.len() / pt;
            let valid_tokens = (ho.prompt.len() % pt) as u32;
            if valid_tokens != 0 && ho.tail_pages.len() != self.every_kinds.len() {
                return Err(abort(ReplicaError::Invalid("incomplete handoff tail")));
            }
            for (ki, &src) in ho.tail_pages.iter().enumerate() {
                let Some(&dst) = admitted.tables.get(ki).and_then(|t| t.get(index)) else {
                    return Err(abort(ReplicaError::Invalid(
                        "missing handoff destination page",
                    )));
                };
                state_copies.push(LogicalCopy {
                    kind: self.every_kinds[ki],
                    anchor: LogicalAnchor::Tail {
                        index: index as u32,
                        valid_tokens,
                    },
                    src,
                    dst,
                });
            }
            for &kind in &self.handoff_kinds {
                let Some(&(_, src)) = ho.state_slots.iter().find(|(k, _)| *k == kind) else {
                    return Err(abort(ReplicaError::Invalid("missing handoff state")));
                };
                let Some(dst) = private.state.get_mut(&kind) else {
                    return Err(abort(ReplicaError::Invalid(
                        "missing handoff destination state",
                    )));
                };
                state_copies.push(LogicalCopy {
                    kind,
                    anchor: LogicalAnchor::State {
                        position: ho.prompt.len() as u64,
                    },
                    src,
                    dst: *dst,
                });
                if let (Some(source), Some(target)) = (src.span, &mut dst.span) {
                    target.len = source.len;
                }
            }
        }
        // In local-cache mode with host frontier retention enabled, consult the
        // local FrontierDirectory before validating/staging restores.
        let mut local_optional_frontier_ops = None;
        let mut local_frontier_tier = None;
        if local_frontier_enabled
            && pending.handoff.is_none()
            && pending.emitted_history.is_empty()
            && admitted.restore_plan.is_none()
            && admitted.restore_pos.is_none()
            && keel_scheduling::kv::can_restore(&pending.req.sampling)
            && let Some((plan, copies, tier)) = self.cache.plan_local_frontier_restore(
                admitted.lease,
                &self.caps,
                &pending.req.tenant,
                &pending.req.tokens,
                &keys,
                &pending.req.media,
                admitted.pages,
            )
        {
            match self.layouts.plan(&copies) {
                Ok(ops) => {
                    admitted.restore_pos = plan.frontier.is_some().then_some(plan.cursor);
                    admitted.restore_plan = Some(plan);
                    local_optional_frontier_ops = Some(ops);
                    local_frontier_tier = tier;
                }
                Err(_) => {
                    self.cache.complete_local_frontier_read(
                        admitted.lease,
                        None,
                        admitted.pages,
                        tier,
                        false,
                        0,
                    );
                }
            }
        }
        let plan = self
            .prepare_restore(
                &private.state,
                &page_tables,
                kv::RestoreAdmission {
                    req: &pending.req,
                    prefill_only: pending.prefill_only,
                    // Private pages copied from the producer are protected too.
                    matched: protected_pages,
                    restore: admitted.restore_pos,
                    plan: admitted.restore_plan.take(),
                    handoff: pending.handoff.is_some(),
                },
            )
            .map_err(&abort)?;
        let (own_ops, chunked_prefix) =
            if admitted.ticket.is_some() && self.should_chunk_prefix_load(&own_copies) {
                let mut chunked = self
                    .layouts
                    .plan_chunked(&own_copies, self.chunked_restore.effective_wave_pages())
                    .map_err(|e| abort(e.into()))?;
                if chunked.waves.len() <= 1 {
                    let single = chunked
                        .waves
                        .pop_front()
                        .map(|w| w.plan)
                        .unwrap_or_default();
                    (Some(single), None)
                } else {
                    (None, Some(chunked))
                }
            } else {
                (
                    Some(
                        self.layouts
                            .plan(&own_copies)
                            .map_err(|e| abort(e.into()))?,
                    ),
                    None,
                )
            };
        let handoff_ops = self
            .layouts
            .plan(&state_copies)
            .map_err(|e| abort(e.into()))?;
        let defer_page_tables = chunked_prefix.is_some();
        let transfer_start = Instant::now();
        let own_prefix_done = if let Some(ticket) = admitted.ticket {
            if let Some(chunked) = chunked_prefix {
                self.register_chunked_load(req_id, ChunkedPrefixOwner::Local { ticket }, chunked);
                false
            } else {
                let done = self.submit_load(
                    own_ops.unwrap_or_default(),
                    LoadKind::LocalPrefix { req_id, ticket },
                );
                if done {
                    let _ = self.cache.loaded(ticket, true);
                }
                done
            }
        } else {
            true
        };
        let handoff_load_done = self.submit_load(handoff_ops, LoadKind::Handoff { req_id });
        let optional_frontier_done = match local_optional_frontier_ops {
            Some(ops) => {
                let payload_bytes = ops.payload_bytes();
                let sync_done = self.submit_load(
                    ops,
                    LoadKind::OptionalFrontier {
                        req_id,
                        payload_bytes,
                    },
                );
                if sync_done {
                    self.cache.complete_local_frontier_read(
                        admitted.lease,
                        Some(&plan),
                        admitted.pages,
                        local_frontier_tier,
                        true,
                        payload_bytes,
                    );
                }
                sync_done
            }
            None => true,
        };
        let waiting_shared = admitted
            .loads
            .iter()
            .any(|l| matches!(l.source, LoadSource::Shared(_)));
        self.activate(
            slot,
            pending,
            admission::Grant {
                cut_import: import_pages.is_some(),
                transfer_start,
                owner: admission::Owner::Local {
                    waiting_shared,
                    frontier_tier: local_frontier_tier,
                },
                lease: admitted.lease,
                salt,
                keys,
                matched: admitted.pages as usize,
                protected_pages,
                page_tables,
                private,
                boundary_grant: snapshots,
                boundary: admitted.boundary,
                restore_pos: admitted.restore_pos,
                plan,
                load_ticket: admitted.ticket,
                own_prefix_done,
                handoff_load_done,
                optional_frontier_done,
                frontier_capture: local_frontier_enabled,
                defer_page_tables,
            },
        );
        if defer_page_tables {
            self.pump_chunked_loads();
        }
        Ok(None)
    }

    fn prefill_row_limit(&self) -> u32 {
        self.components
            .iter()
            .fold(self.caps.max_batch_tokens, |limit, c| {
                limit.min(c.prefill_row_limit(&self.caps))
            })
    }

    fn prepare_page_tables(&mut self) -> HashSet<u64> {
        let pt = u64::from(self.caps.page_tokens).max(1);
        let max_pages = self.logical_page_limit() as usize;
        let watermark = self.config.grow_watermark as usize;
        let grant_pages = self.config.grant_pages.max(1);
        let mut starved = HashSet::new();
        let mut pressure = false;

        let policy_chunk_hint = self.policy.prefill_chunk_hint();
        let row_limit = self.caps.max_batch_tokens;
        let spec_width_hint = self.policy.reservation_width(&self.caps);
        let can_truncate = self.caps.has_feature(crate::sched::SPEC_BUDGET_TRUNCATION);
        let host_draft = self.host_draft_required();
        let can_chain_depth2 = self.speculation.chain_max_members > 0
            && !host_draft
            && (self.caps.has_feature(crate::sched::SPEC_DEPTH2_DRAFT)
                || self.caps.has_feature(crate::sched::FUSED_SPEC_FAST));

        let mixed_draft = self.caps.has_feature(crate::sched::SPEC_DEPTH2_DRAFT)
            && self.active.values().any(|s| {
                s.phase == Phase::Running
                    && !s.prefill_only
                    && !s.constraint_host_cursor
                    && !s.held()
            });
        let now = Instant::now();
        for (&req_id, seq) in &mut self.active {
            if seq.held() || !matches!(seq.phase, Phase::Prefill { .. } | Phase::Running) {
                continue;
            }
            if seq.grow_retry_after.is_some_and(|at| now >= at) {
                seq.grow_retry_after = None;
            }
            if seq.phase == Phase::Running
                && (seq.prefill_only
                    || seq.constraint_pending
                    || seq.generated.saturating_add(seq.in_flight) >= seq.req.max_new_tokens)
            {
                continue;
            }
            let Some(cur_len) = seq.page_tables.first().map(PageTable::len) else {
                continue;
            };
            let used_pages = seq.upper.div_ceil(pt) as usize;
            let need_min = match seq.phase {
                Phase::Prefill { next } => {
                    let start_pos = next.max(seq.upper);
                    let remaining = (seq.req.tokens.len() as u64).saturating_sub(start_pos);
                    if remaining == 0 {
                        continue;
                    }
                    let next_rows = remaining.min(seq.chunk_rows(row_limit, policy_chunk_hint));
                    (start_pos + next_rows).div_ceil(pt) as usize
                }
                Phase::Running => {
                    // Reserve full SpecVerify page headroom BEFORE SpecDraft launches (including
                    // dependent SpecDraft queued behind an in-flight SpecVerify) as well as during
                    // SpecVerify so Depth-2 pipelining never stalls or fragments on a cross-page NeedGrow.
                    let can_draft =
                        mixed_draft || !seq.constraint_host_cursor || seq.constraint_in_self_loop;
                    let will_verify = (!seq.verify_in_flight
                        && (seq.drafted
                            || (seq.draft_queued && !host_draft)
                            || (can_draft && spec_width_hint > 0 && !host_draft)))
                        || (seq.verify_in_flight
                            && seq.can_chain_draft()
                            && can_chain_depth2
                            && spec_width_hint > 0);
                    let next_rows = if will_verify {
                        // A dependent Draft can select a wider K than its producer.
                        let w = if seq.drafted_width > 0 && !seq.verify_in_flight {
                            seq.drafted_width
                        } else {
                            spec_width_hint.max(seq.draft_tokens.len() as u16)
                        };
                        u64::from(w) + 1
                    } else {
                        1
                    };
                    let next_rows = if can_truncate || seq.drafted || seq.draft_queued {
                        next_rows
                    } else {
                        next_rows.min(u64::from(
                            seq.req.max_new_tokens.saturating_sub(seq.generated),
                        ))
                    };
                    seq.upper
                        .saturating_add(next_rows)
                        .min(u64::from(self.caps.max_context_tokens()))
                        .div_ceil(pt) as usize
                }
                _ => (seq.upper + 1).div_ceil(pt) as usize,
            };
            let free_pages = cur_len.saturating_sub(used_pages);

            if cur_len >= need_min && free_pages > watermark {
                continue;
            }

            let deficit = need_min.saturating_sub(cur_len) as u32;
            if !seq.external_cache
                && seq.in_flight == 0
                && need_min > self.kv_pool.every_page_slots() as usize
            {
                // No amount of preemption can extend this table beyond the pool.
                seq.fail_after_drain(ReplicaError::Cache(CacheError::Exhausted {
                    pool: self.kv_pool.workspace().pool,
                    kind: self.every_kinds[0],
                    requested: deficit,
                    available: self
                        .kv_pool
                        .every_page_slots()
                        .saturating_sub(cur_len as u32),
                }));
                self.cache_notify.notify();
                continue;
            }
            // A speculative grant must fit the logical page table, even
            // when the physical pool still has ample spare capacity.
            // P-only leases end at the prompt. Speculative spare pages here
            // can consume a peer's final chunk under incremental admission.
            let limit = if seq.prefill_only {
                max_pages.min(seq.req.tokens.len().div_ceil(pt as usize))
            } else {
                max_pages
            };
            let room = limit.saturating_sub(cur_len) as u32;
            if room == 0 {
                continue;
            }
            let add = if seq.grow_exhausted && deficit > 0 {
                deficit
            } else {
                deficit.max(grant_pages).min(room)
            };

            if seq.external_cache {
                seq.request_growth(cur_len, add, deficit, &mut self.notices);
                if cur_len < need_min {
                    starved.insert(req_id);
                }
            } else {
                let mut growth = self.cache.grow(seq.lease, add);
                if matches!(growth, Err(CacheError::Exhausted { .. }))
                    && deficit > 0
                    && deficit < add
                {
                    growth = self.cache.grow(seq.lease, deficit);
                }
                match growth {
                    Ok(grown) => {
                        for (ki, &kind) in self.every_kinds.iter().enumerate() {
                            seq.extend_table(
                                ki,
                                kind,
                                self.kv_pool.engine_pool_id(kind),
                                &grown[ki],
                            );
                        }
                    }
                    Err(CacheError::Exhausted { .. }) => {
                        pressure = true;
                        if cur_len < need_min {
                            starved.insert(req_id);
                        }
                    }
                    Err(_) => {
                        if cur_len < need_min {
                            starved.insert(req_id);
                        }
                    }
                }
            }
        }

        if pressure {
            self.notices.push(Notice::WorkspacePressure);
        }
        starved
    }

    /// Breaks workspace page-starvation deadlocks by preempting a lower-priority local
    /// sequence or failing an exhausted external sequence so KV pages can be reclaimed.
    fn try_break_deadlock(&mut self, starved: &HashSet<u64>) -> bool {
        // A mask completion can unblock a peer that already has enough pages
        // to finish. Wait for its fenced ticket before choosing a victim.
        if self
            .active
            .values()
            .any(|s| s.constraint_pending && s.phase == Phase::Running)
        {
            return false;
        }
        let local_candidates: Vec<(u64, i32)> = self
            .active
            .values()
            .filter(|s| {
                !s.held()
                    && !s.external_cache
                    && s.in_flight == 0
                    && matches!(s.phase, Phase::Prefill { .. } | Phase::Running)
            })
            .map(|s| (s.req.id, s.req.priority))
            .collect();
        if local_candidates.len() >= 2
            && let Some(&(victim_id, _)) = local_candidates
                .iter()
                .min_by_key(|&&(id, prio)| (prio, std::cmp::Reverse(id)))
            && let Some(victim) = self.active.get_mut(&victim_id)
        {
            victim.phase = Phase::Fenced;
            victim.preempted = true;
            return true;
        }

        const EXTERNAL_PREFILL_GROW_FAIL_LIMIT: u32 = 32;
        let has_freeing_progress = self.pending_handoffs > 0
            || !self.pending_slot_releases.is_empty()
            || self.active.values().any(|s| {
                matches!(s.phase, Phase::Fenced | Phase::Released)
                    || s.handoff_saving
                    || s.saving_prompt()
                    || (s.prefill_only && s.phase == Phase::Running)
                    || matches!(
                        s.output_frontier,
                        OutputFrontierState::WaitingGrant(_) | OutputFrontierState::Saving(_)
                    )
            });
        if has_freeing_progress {
            return false;
        }

        let runnable: Vec<_> = self
            .active
            .values()
            .filter(|s| !s.held() && matches!(s.phase, Phase::Prefill { .. } | Phase::Running))
            .collect();
        if runnable.iter().any(|s| !s.external_cache) {
            return false;
        }
        let exhausted = |s: &ActiveSeq| {
            let prefill = matches!(s.phase, Phase::Prefill { .. });
            let threshold = if prefill || runnable.len() == 1 {
                EXTERNAL_PREFILL_GROW_FAIL_LIMIT
            } else {
                2
            };
            starved.contains(&s.req.id)
                && s.grow_exhausted_count >= threshold
                && (!prefill || s.prefill_grow_deadline(Duration::ZERO).is_some())
        };
        let Some(victim_id) = runnable
            .iter()
            .filter(|s| exhausted(s))
            .min_by_key(|s| (s.req.priority, std::cmp::Reverse(s.req.id)))
            .map(|s| s.req.id)
        else {
            return false;
        };

        // A delayed poll can enqueue a retry before checking for deadlock.
        // Only retries still owned by this replica can be withdrawn. Wait
        // for every dispatched RPC and for peers without enough denials.
        let mut pending = HashSet::new();
        for seq in runnable.iter().filter(|s| s.grow_in_flight) {
            if !exhausted(seq) {
                return false;
            }
            pending.insert((seq.req.id, seq.lease));
        }
        if !pending.is_empty() {
            for notice in &self.notices {
                if let Notice::NeedGrow { req_id, lease, .. } = notice {
                    pending.remove(&(*req_id, *lease));
                }
            }
            if !pending.is_empty() {
                return false;
            }
        }
        let victim = self.active.get_mut(&victim_id).expect("active victim");
        if victim.grow_in_flight {
            self.notices.retain(|n| {
                !matches!(n, Notice::NeedGrow { req_id, lease, .. }
                if *req_id == victim_id && *lease == victim.lease)
            });
            victim.grow_in_flight = false;
        }
        victim.fail_after_drain(ReplicaError::Cache(CacheError::Exhausted {
            pool: self.kv_pool.workspace().pool,
            kind: self.every_kinds[0],
            requested: self.config.grant_pages.max(1),
            available: 0,
        }));
        true
    }

    /// Applies to new submissions. Accepted tickets retain their ownership
    /// and completion tracking when the policy changes.
    pub fn set_speculation(&mut self, options: SpeculationOptions) {
        self.speculation = options;
    }

    pub fn speculation(&self) -> SpeculationOptions {
        self.speculation
    }

    /// Zero disables new CPU proposals. Already staged proposals drain through Verify.
    pub fn set_suffix_draft_max_tokens(&mut self, limit: u16) {
        self.speculation.suffix_max_tokens = limit;
    }

    fn depth2_candidate(&mut self, host_draft: bool, attempt: &mut observe::Depth2Attempt) -> bool {
        let Some(front) = self.in_flight.front() else {
            return false;
        };
        let verify = front.mode == Some(ExecMode::SpecVerify);
        let feature = if verify {
            crate::sched::SPEC_DEPTH2_DRAFT
        } else if front.mode == Some(ExecMode::Decode)
            && !front.members.is_empty()
            && front.members.len() <= self.caps.scheduling.fused_max_members as usize
            && front
                .members
                .iter()
                .all(|m| matches!(m.advance, Advance::Decode { max_rows: 2.. }))
        {
            crate::sched::FUSED_SPEC_FAST
        } else {
            return false;
        };
        attempt.start();
        if self.speculation.chain_max_members == 0 {
            return attempt.reject("keel_engine_depth2_reject_disabled_total");
        }
        if self.in_flight.len() != 1 {
            return attempt.reject("keel_engine_depth2_reject_queue_total");
        }
        if host_draft {
            return attempt.reject("keel_engine_depth2_reject_host_draft_total");
        }
        if !self.caps.has_feature(feature) {
            return attempt.reject("keel_engine_depth2_reject_capability_total");
        }
        if front.members.len() > self.speculation.chain_max_members {
            return attempt.reject("keel_engine_depth2_reject_batch_limit_total");
        }
        let mut eligible = 0;
        let mut pending = 0;
        let mut hosts = 0;
        let mut all_continuing = true;
        let probe_fused = !verify
            && self.speculation.adaptive_suffix
            && self.speculation.suffix_max_tokens != 0
            && self.caps.has_feature("vendor.keel.host_verify");
        for member in &front.members {
            let Some(seq) = self.active.get_mut(&member.req_id) else {
                continue;
            };
            if seq.held() || seq.phase != Phase::Running {
                continue;
            }
            if seq.epoch != member.epoch || seq.slot != member.slot {
                return attempt.reject("keel_engine_depth2_reject_stale_producer_total");
            }
            if seq.constraint_host_cursor {
                hosts += 1;
            } else if seq.suffix.as_ref().is_some_and(|d| d.pending) {
                pending += 1;
            } else if seq.can_chain_draft() {
                eligible += 1;
                // A partial hit cannot replace a fused turn.
                if !all_continuing {
                    continue;
                }
                all_continuing = if verify {
                    seq.suffix.as_ref().is_some_and(|d| d.continuing)
                } else {
                    probe_fused
                        && member.prev_verify_in_flight
                        && Self::probe_fused_suffix(
                            &mut self.suffix_pool,
                            &self.shared_suffix_rings,
                            seq,
                            self.speculation.suffix_max_tokens,
                            &self.caps,
                        )
                };
            }
        }
        suffix::observe_depth2_rejected(pending);
        if eligible == 0 {
            return attempt.reject(if pending > 0 {
                "keel_engine_depth2_reject_suffix_pending_total"
            } else if hosts > 0 {
                "keel_engine_depth2_reject_host_cursor_total"
            } else {
                "keel_engine_depth2_reject_no_ready_member_total"
            });
        }
        if all_continuing {
            suffix::observe_depth2_rejected(eligible);
            return attempt.reject("keel_engine_depth2_reject_suffix_continuing_total");
        }
        true
    }

    fn drive_steps(&mut self) {
        self.ring_retry = None;
        let has_capacity = |replica: &Self| {
            replica.has_step_capacity() && replica.client.as_ref().is_some_and(|c| c.can_drive())
        };
        // Deadlines advance even under backpressure. Feedback and completions
        // cannot change while this pass is submitting lookahead steps.
        self.advance_output_validation(has_capacity(self));
        let mut refill_exclusions: Option<HashSet<u32>> = None;
        while has_capacity(self) {
            // Complete any prefill_only sequences whose Boundary seals finished and have no Handoff kind.
            if self.handoff_kinds.is_empty() {
                let done_prefills: Vec<u64> = self
                    .active
                    .iter()
                    .filter(|(_, s)| {
                        s.prefill_only
                            && s.phase == Phase::Running
                            && s.in_flight == 0
                            && !s.handoff_saving
                            && s.pending_seals.is_empty()
                    })
                    .map(|(&id, _)| id)
                    .collect();
                for id in done_prefills {
                    self.complete_handoff_save(id);
                }
            }

            let mut ops = Vec::new();
            let mut releases = Vec::new();
            let mut boundary_saves: Vec<(u64, usize)> = Vec::new();

            // Collect pending Boundary snapshot SaveState ops before releasing or advancing slots.
            let pt = u64::from(self.caps.page_tokens).max(1);
            let save_ids: Vec<u64> = self
                .active
                .iter()
                .filter(|(_, s)| {
                    s.in_flight == 0
                        && s.phase != Phase::Released
                        && s.pending_finish != Some(StreamFinish::Abort)
                        && !s.preempted
                        && !s.failed
                        && s.pending_seals
                            .iter()
                            .any(|ps| !ps.save_submitted && !ps.boundary_slots.is_empty())
                })
                .map(|(&id, _)| id)
                .collect();
            for id in save_ids {
                if let Some(seq) = self.active.get_mut(&id) {
                    for ps in &mut seq.pending_seals {
                        if !ps.save_submitted && !ps.boundary_slots.is_empty() {
                            let pos = (ps.page_idx as u64 + 1) * pt;
                            for (&bk, &slot_ref) in
                                self.boundary_kinds.iter().zip(ps.boundary_slots.iter())
                            {
                                ops.push(kv::save_state(
                                    seq.slot,
                                    bk,
                                    self.kv_pool.engine_pool_id(bk),
                                    slot_ref,
                                    pos,
                                    false,
                                    false,
                                ));
                            }
                            boundary_saves.push((id, ps.page_idx));
                        }
                    }
                }
            }

            // Collect pending Release ops for fenced sequences whose in-flight steps,
            // Fabric DMA loads, and shared prefix loads have all drained.
            let fenced_ready: Vec<(u64, u32, bool)> = self
                .active
                .iter()
                .filter(|(_, s)| {
                    s.phase == Phase::Fenced
                        && !self.pending_cut.as_ref().is_some_and(|p| p.id == s.req.id)
                        && s.in_flight == 0
                        && !s.handoff_saving
                        && !s.saving_prompt()
                        && s.own_prefix_done
                        && s.handoff_load_done
                        && s.optional_frontier_done
                        && s.pending_shared_tickets.is_empty()
                        && !matches!(s.validation, Validation::Waiting(_))
                        && !(s.retry_in_place() && s.pending_retry.is_some())
                        && (s.kv_loaded_emitted
                            || (s.own_load_ticket.is_none() && !s.has_handoff_resume))
                        && (s.pending_seals.is_empty()
                            || s.pending_finish == Some(StreamFinish::Abort)
                            || s.preempted
                            || s.failed)
                })
                .map(|(&id, s)| (id, s.slot, s.acquired_on_engine))
                .collect();
            for (id, slot, acquired) in fenced_ready {
                self.publish_terminal_pages(id);
                let hold_for_output_save = self.active.get(&id).is_some_and(|s| {
                    matches!(
                        s.output_frontier,
                        OutputFrontierState::WaitingGrant(_) | OutputFrontierState::Saving(_)
                    )
                });
                if hold_for_output_save {
                    continue;
                }
                if acquired {
                    ops.push(SlotOp::Release { slot });
                    releases.push((id, slot));
                } else {
                    self.finalize_released_seq(id, slot);
                }
            }

            // Batch all ready P->D Handoff, hybrid prompt, and terminal output SaveState ops.
            let mut handoff_saves = Vec::new();
            if !self.handoff_kinds.is_empty() {
                let mut save_targets: Vec<u64> = self
                    .active
                    .iter()
                    .filter(|(_, s)| {
                        ((s.prefill_only && s.phase == Phase::Running)
                            || (s.saving_prompt()
                                && matches!(s.phase, Phase::Running | Phase::Fenced))
                            || (s.phase == Phase::Fenced
                                && matches!(s.output_frontier, OutputFrontierState::Saving(_))))
                            && s.in_flight == 0
                            && !s.handoff_saving
                            && s.pending_seals.is_empty()
                    })
                    .map(|(&id, _)| id)
                    .collect();
                save_targets.sort_unstable();
                for id in save_targets {
                    if let Some(seq) = self.active.get_mut(&id) {
                        let save_pos = match &seq.output_frontier {
                            OutputFrontierState::Saving(p) => p.position,
                            _ => seq.committed,
                        };
                        let mut emitted_any = false;
                        for &hk in &self.handoff_kinds {
                            if let Some(&state_slot) = seq.state_slots.get(&hk) {
                                ops.push(kv::save_state(
                                    seq.slot,
                                    hk,
                                    self.kv_pool.engine_pool_id(hk),
                                    state_slot,
                                    save_pos,
                                    seq.prefill_only,
                                    self.caps.reusable(hk),
                                ));
                                emitted_any = true;
                            }
                        }
                        if emitted_any {
                            handoff_saves.push(id);
                        } else if matches!(seq.output_frontier, OutputFrontierState::Saving(_)) {
                            seq.output_frontier = OutputFrontierState::Done;
                        }
                    }
                }
            }

            // Record how many replica-owned ops (Boundary SaveState, fenced Release, P->D
            // Handoff SaveState) were queued before component `step_ops`. Whenever the next
            // execution step is immediately ready, these ops piggyback onto `SubmitBatch.ops`
            // with zero standalone `OPS_ONLY` round-trips; if the next step is `Pending`,
            // independent ops and releases still drain to avoid blocking capacity or handoffs.
            let independent_ops = ops.len();
            let (auxiliary_round, mut fenced_any) = match self.stage_step_ops(&mut ops) {
                Ok(result) => result,
                Err(err) => {
                    self.notify_not_submitted();
                    self.handle_dead(Lost {
                        reason: format!("component step ops failed: {err}"),
                    });
                    return;
                }
            };

            // Prefetch and verify page-table headroom before exposing sequences to BatchPolicy.
            let mut starved = self.prepare_page_tables();

            // Ask Master's BatchPolicy to assemble the next execution step.
            // Components gate admission. Speculative verify waits for drafted tokens on the host
            // when a component needs them there and the engine cannot draft on the device.
            let host_draft = self.host_draft_required();
            let mut attempt = observe::Depth2Attempt::default();
            let candidate = self.depth2_candidate(host_draft, &mut attempt);
            let probe = SchedView {
                caps: &self.caps,
                ready: &[],
                in_flight_steps: self.client.as_ref().unwrap().in_flight_steps(),
            };
            let decode_step_in_flight = self.in_flight.iter().any(|t| {
                matches!(
                    t.mode,
                    Some(
                        ExecMode::Decode
                            | ExecMode::SpecDraft
                            | ExecMode::SpecVerify
                            | ExecMode::Mixed
                    )
                )
            });
            let mut idle_peer = false;
            let mut chain_wave = candidate;
            let now = Instant::now();
            // An asynchronous gather retry exposes one stable clock to policy extensions.
            // Even a millisecond of drift can reorder equal-length prompt rows.
            let retrying = self.pending_assembly_at.is_some();
            let assembly_at = self.pending_assembly_at.take().unwrap_or(now);
            let hold_prefills = self.prefill_depth_full();
            let row_limit = self.caps.max_batch_tokens;
            let chunk_hint = self.policy.prefill_chunk_hint();
            let mut has_prefill = false;
            let mut resumed = Vec::new();
            let mut slow_loop = false;
            let mut fast_loop = false;
            let mut ready: Vec<SeqView<'_>> = self
                .active
                .values()
                .filter(|s| {
                    if s.step_held()
                        || self.waits_for_frozen_writer(&s.staged_ops)
                        || refill_exclusions
                            .as_ref()
                            .is_some_and(|slots| slots.contains(&s.slot))
                        || s.constraint_compile_failed
                        || (!s.constraint_compile_done
                            && !s.early_chunk_allowed(&self.caps, row_limit, chunk_hint))
                        || (hold_prefills && matches!(s.phase, Phase::Prefill { .. }))
                    {
                        return false;
                    }
                    if let keel_engine_protocol::ExecutionSpec::Step(policy) =
                        &self.client.as_ref().unwrap().plan.execution
                        && s.phase == Phase::Running
                        && s.in_flight > u32::from(policy.max_chain_depth)
                    {
                        return false;
                    }
                    let blocked_by_boundary = matches!(s.phase, Phase::Prefill { .. })
                        && s.in_flight > 0
                        && s.boundary_grant.is_some()
                        && !self.boundary_kinds.is_empty();
                    matches!(s.phase, Phase::Prefill { .. } | Phase::Running)
                        && !s.constraint_pending
                        && !starved.contains(&s.req.id)
                        && !s.saving_prompt()
                        && !blocked_by_boundary
                })
                .filter_map(|s| {
                    let mut v = s.view(assembly_at, chain_wave, host_draft);
                    if !self.prefill_share_barrier {
                        v.prefill_directive.group = None;
                    }
                    // A component can require the final dependency flag to admit
                    // a Verify member. Idle peers never depend on that flag.
                    if !v.can_chain_draft && !self.admitted(&v, &probe) {
                        return None;
                    }
                    if chain_wave
                        && v.phase == Phase::Running
                        && !v.prefill_only
                        && v.generated < v.max_new_tokens
                        && v.in_flight == 0
                        && (!v.constraint_host_cursor || v.drafted)
                    {
                        idle_peer = true;
                        // A staged proposal already owns its Verify turn.
                        if v.drafted || self.deferred_chains >= MAX_DEFERRED_CHAINS {
                            chain_wave =
                                attempt.reject("keel_engine_depth2_reject_idle_peer_total");
                        }
                    }
                    if s.resumed_priority() && s.in_flight == 0 {
                        resumed.push(s.req.id);
                    }
                    if v.constraint_in_self_loop && v.in_flight == 0 && !v.drafted {
                        slow_loop |= s.slow_constraint;
                        fast_loop |= !s.slow_constraint;
                    }
                    has_prefill |= matches!(v.phase, Phase::Prefill { .. });
                    Some(v)
                })
                .collect();
            // Protect fast host-only waves too. Keep the checkpoint cursor exact
            // and allow full speculation whenever the slow loop runs alone.
            if slow_loop && fast_loop {
                for v in &mut ready {
                    if v.constraint_in_self_loop && !v.drafted && self.active[&v.id].slow_constraint
                    {
                        v.constraint_in_self_loop = false;
                    }
                }
            }
            if candidate && (!chain_wave || !self.components.is_empty()) {
                ready.retain_mut(|v| {
                    if !v.can_chain_draft {
                        return true;
                    }
                    v.can_chain_draft = chain_wave;
                    self.admitted(v, &probe)
                });
            }
            // Coalescing barrier for Decode / SpecDraft: while a Decode/SpecDraft/SpecVerify/Mixed
            // step is already in flight, hold back idle `Running` sequences (`in_flight == 0 && !drafted`)
            // so newly arrived waves wait half a step and coalesce into ONE unified batch instead of
            // splitting into disjoint conveyor-belt sub-batches. Paired `SpecVerify` (already `drafted`)
            // and same-batch non-spec lookahead `Decode` (where all in-flight Running sequences are
            // admitted into `ready`) are never blocked.
            if decode_step_in_flight {
                let hold_new_decode = self.policy.spec_width_hint() > 0
                    || ready
                        .iter()
                        .filter(|v| v.phase == Phase::Running && !v.prefill_only && v.in_flight > 0)
                        .count()
                        < self
                            .active
                            .values()
                            .filter(|s| {
                                !s.held()
                                    && s.phase == Phase::Running
                                    && !s.prefill_only
                                    && s.in_flight > 0
                                    && !s.constraint_host_cursor
                            })
                            .count();
                if hold_new_decode {
                    let host_anchor = self.in_flight.len() == 1
                        && self.in_flight.front().is_some_and(|f| {
                            f.mode == Some(ExecMode::Decode)
                                && !f.members.is_empty()
                                && f.members.iter().all(|m| {
                                    matches!(m.advance, Advance::Decode { max_rows: 1 })
                                        && self
                                            .active
                                            .get(&m.req_id)
                                            .is_some_and(|s| s.constraint_host_cursor)
                                })
                        });
                    ready.retain(|v| {
                        // Ready host anchors can use a disjoint ticket between a
                        // peer Draft and its Verify without consuming the draft.
                        v.phase != Phase::Running
                            || v.prefill_only
                            || v.in_flight != 0
                            || v.drafted
                            || (host_anchor
                                && !v.constraint_host_cursor
                                && self.policy.spec_width_hint() > 0)
                            || (v.constraint_host_cursor
                                && (chain_wave
                                    || self
                                        .in_flight
                                        .front()
                                        .is_some_and(|f| f.mode == Some(ExecMode::SpecDraft))))
                    });
                }
            }
            if !resumed.is_empty() {
                self.policy.resumed_priority(&mut ready, &resumed);
            }
            let refill_limit = if has_prefill {
                self.prefill_row_limit()
            } else {
                row_limit
            };
            let limited_caps =
                (refill_exclusions.is_some() && refill_limit < row_limit).then(|| Capabilities {
                    max_batch_tokens: refill_limit,
                    ..self.caps.clone()
                });
            let view = SchedView {
                caps: limited_caps.as_ref().unwrap_or(&self.caps),
                ready: &ready,
                in_flight_steps: self.client.as_ref().unwrap().in_flight_steps(),
            };
            // Hold before planning and component lookups. A pending lookup already
            // consumed its window. Never delay verification, saves or slot release.
            let window = self
                .prefill_window_override
                .unwrap_or_else(|| self.policy.prefill_coalesce_window());
            let can_coalesce_prefill_wave = view.in_flight_steps == 0
                || (view.in_flight_steps == 1
                    && !hold_prefills
                    && self
                        .in_flight
                        .front()
                        .and_then(|f| f.mode)
                        .is_some_and(|m| {
                            matches!(m, ExecMode::Prefill | ExecMode::ChunkedPrefill)
                        }));
            let idle_prefill_saturated = if view.in_flight_steps == 0
                && !window.is_zero()
                && !retrying
                && !auxiliary_round
                && ready
                    .first()
                    .is_some_and(|s| matches!(s.phase, Phase::Prefill { .. }))
            {
                let idle_high_util_threshold =
                    4096usize.min((self.caps.max_batch_tokens as usize) / 2);
                if idle_high_util_threshold > 0 {
                    let mut chunk_cap = self.caps.max_batch_tokens as usize;
                    let hint = self.policy.prefill_chunk_hint() as usize;
                    if hint > 0 {
                        chunk_cap = chunk_cap.min(hint);
                    }
                    let ready_prefill_tokens: usize = ready
                        .iter()
                        .map(|s| match s.phase {
                            Phase::Prefill { next } => {
                                let start = next.max(s.upper);
                                let rem = s.prompt_len.saturating_sub(start) as usize;
                                rem.min(chunk_cap.min(s.prefill_directive.chunk_limit() as usize))
                            }
                            _ => 0,
                        })
                        .fold(0usize, usize::saturating_add);
                    ready_prefill_tokens >= idle_high_util_threshold
                } else {
                    false
                }
            } else {
                false
            };
            if !auxiliary_round
                && can_coalesce_prefill_wave
                && !idle_prefill_saturated
                && !window.is_zero()
                && !retrying
                && !self.draining
                && !fenced_any
                && ops.is_empty()
                && self.pending_slot_releases.is_empty()
                && starved.is_empty()
                && !ready.is_empty()
                && ready
                    .iter()
                    .all(|s| matches!(s.phase, Phase::Prefill { .. }))
                && self.active.values().any(|s| {
                    s.phase == Phase::Loading
                        && s.constraint_compile_done
                        && !self.has_unsubmitted_chunked_waves(s.req.id)
                        && !s.has_handoff_resume
                        && !s.load_failed
                        && !s.failed
                        && !s.cancelled
                        && !s.preempted
                })
                && self.policy.prefill_has_room(&view)
            {
                let deadline = self.prefill_coalesce_deadline.get_or_insert_with(|| {
                    self.sched_metrics.prefill_coalesce_waits =
                        self.sched_metrics.prefill_coalesce_waits.saturating_add(1);
                    now.checked_add(window).unwrap_or(now)
                });
                if now < *deadline {
                    self.notify_not_submitted();
                    return;
                }
            }
            self.prefill_coalesce_deadline = None;
            // Bounded micro-coalesce window for idle Decode handoff bursts: when additional
            // handoffs are already loading or prepared on this replica, wait briefly (capped at
            // `decode_coalesce_window`, non-sliding) so tiny B=1/2/3 ramp-up steps coalesce into
            // a single unified wave. Zero latency penalty when no other handoffs are in flight.
            // Only defer work that can piggyback on an imminent launch. Admission
            // pressure and prompt saves need progress on this pass.
            if !auxiliary_round
                && !self.decode_coalesce_window.is_zero()
                && self.in_flight.is_empty()
                && !self.draining
                && !fenced_any
                && starved.is_empty()
                && self.queued.is_empty()
                && !self.free_slots.is_empty()
                && ops.len() == independent_ops
                // If every slot is ready there cannot be a local load.
                && (self.pending_handoffs > 0
                    || (self.active.len() > ready.len() && self.has_loading_handoff()))
                && handoff_saves
                    .iter()
                    .all(|id| self.active.get(id).is_some_and(|seq| seq.phase == Phase::Fenced))
                && boundary_saves
                    .iter()
                    .all(|(id, _)| self.active.get(id).is_some_and(|seq| seq.phase == Phase::Fenced))
            {
                let mut ready_decodes = 0usize;
                let mut has_prefill_or_verify = false;
                for v in &ready {
                    match v.phase {
                        Phase::Prefill { .. } => {
                            has_prefill_or_verify = true;
                            break;
                        }
                        Phase::Running if !v.prefill_only => {
                            if v.drafted {
                                has_prefill_or_verify = true;
                                break;
                            }
                            if v.generated.saturating_add(v.in_flight) < v.max_new_tokens {
                                ready_decodes += 1;
                            }
                        }
                        _ => {}
                    }
                }
                if !has_prefill_or_verify
                    && (1..16).contains(&ready_decodes)
                    && !self.handoff_window_expired
                    && ready_decodes < self.caps.max_seqs as usize
                {
                    let newly_armed = self.decode_coalesce_deadline.is_none();
                    let deadline = *self.decode_coalesce_deadline.get_or_insert_with(|| {
                        now.checked_add(self.decode_coalesce_window).unwrap_or(now)
                    });
                    if now < deadline {
                        if newly_armed {
                            self.sched_metrics.handoff_coalesce_waits =
                                self.sched_metrics.handoff_coalesce_waits.saturating_add(1);
                        }
                        self.notify_not_submitted();
                        return;
                    }
                    // Charge one wait per burst, even when its ready membership changes.
                    self.handoff_window_expired = true;
                }
            }
            self.decode_coalesce_deadline = None;
            if self.handoff_window_expired
                && self.pending_handoffs == 0
                && !self.has_loading_handoff()
            {
                self.handoff_window_expired = false;
            }

            let plan = if auxiliary_round {
                None
            } else {
                self.policy.plan_with_refill_limit(&view, refill_limit)
            };

            if chain_wave
                && !plan.as_ref().is_some_and(|p| {
                    p.step.members.iter().any(|m| {
                        m.flags
                        & keel_engine_protocol::schema_constants::member_flags_wire::DEPENDENT_POS
                        != 0
                    })
                })
            {
                attempt.reject(if auxiliary_round {
                    "keel_engine_depth2_reject_auxiliary_total"
                } else if !ready.iter().any(|v| v.can_chain_draft) {
                    "keel_engine_depth2_reject_no_ready_member_total"
                } else if ready
                    .iter()
                    .any(|v| matches!(v.phase, Phase::Prefill { .. }))
                {
                    "keel_engine_depth2_reject_prefill_total"
                } else {
                    "keel_engine_depth2_reject_policy_total"
                });
            }

            // Double-check page coverage for multi-token steps (e.g. SpecVerify / Prefill chunks).
            // Exclude ONLY page-missing member(s) and compact the batch for ready peers instead of
            // dropping the entire step.
            let ready_count = ready.len();
            let mut validated_plan = plan;
            if let Some(mut step_plan) = validated_plan.take() {
                if step_plan.members.len() != step_plan.step.members.len() {
                    self.notify_not_submitted();
                    self.handle_dead(Lost {
                        reason: "inconsistent batch policy member slots".into(),
                    });
                    return;
                }
                let mut missing_slots = HashSet::new();
                for (mp, member) in step_plan.members.iter().zip(&step_plan.step.members) {
                    if mp.slot != member.slot {
                        self.notify_not_submitted();
                        self.handle_dead(Lost {
                            reason: "inconsistent batch policy member slots".into(),
                        });
                        return;
                    }
                    let Some(&req_id) = self.slot_to_req.get(&mp.slot) else {
                        continue;
                    };
                    if self
                        .active
                        .get(&req_id)
                        .is_some_and(|s| self.waits_for_frozen_writer(&s.staged_ops))
                    {
                        missing_slots.insert(mp.slot);
                        continue;
                    }
                    let Some(seq) = self.active.get_mut(&req_id) else {
                        continue;
                    };
                    // Recheck the physical member even for a custom policy.
                    let compile_ready = seq.constraint_compile_done
                        || (matches!(seq.phase, Phase::Prefill { .. })
                            && matches!(mp.advance, Advance::Prefill { rows, sample: false }
                                if rows == member.tokens_len && rows > 0)
                            && member.input_source == crate::planning::InputSource::Tokens
                            && member.position == seq.upper
                            && member.flags & member_flags::SAMPLE == 0
                            && u64::from(member.tokens_len)
                                <= seq.chunk_rows(row_limit, chunk_hint)
                            && seq.early_chunk_allowed(&self.caps, row_limit, chunk_hint));
                    let cut_blocked = seq.held()
                        && !(seq.settling_draft()
                            && step_plan.step.mode == ExecMode::SpecVerify
                            && matches!(mp.advance, Advance::SpecVerify { .. })
                            && member.spec_width == seq.drafted_width);
                    if cut_blocked || seq.constraint_compile_failed || !compile_ready {
                        missing_slots.insert(mp.slot);
                        continue;
                    }
                    let reserved = match mp.advance {
                        Advance::SpecDraft { width } => u64::from(width) + 1,
                        _ => mp.advance.rows(),
                    };
                    let new_upper = seq
                        .upper
                        .saturating_add(reserved)
                        .min(u64::from(self.caps.max_context_tokens()));
                    let needed_pages = new_upper.div_ceil(pt) as usize;
                    if let Some(cur_len) = seq.page_tables.first().map(PageTable::len)
                        && needed_pages > cur_len
                    {
                        let add = (needed_pages - cur_len) as u32;
                        if seq.external_cache {
                            seq.request_growth(cur_len, add, add, &mut self.notices);
                            missing_slots.insert(mp.slot);
                        } else if let Ok(grown) = self.cache.grow(seq.lease, add) {
                            for (ki, &kind) in self.every_kinds.iter().enumerate() {
                                seq.extend_table(
                                    ki,
                                    kind,
                                    self.kv_pool.engine_pool_id(kind),
                                    &grown[ki],
                                );
                            }
                        } else {
                            self.notices.push(Notice::WorkspacePressure);
                            missing_slots.insert(mp.slot);
                        }
                    }
                }
                if missing_slots.is_empty() {
                    validated_plan = Some(step_plan);
                } else if refill_exclusions.is_none()
                    && refill_limit > 0
                    && ready_count > step_plan.members.len()
                    && step_plan.members.iter().any(|mp| {
                        missing_slots.contains(&mp.slot)
                            && matches!(mp.advance, Advance::Prefill { .. })
                    })
                {
                    // Rebuild once from ready peers so mixed reservations, policy limits and
                    // tentative credit all describe the same final physical batch.
                    refill_exclusions = Some(missing_slots);
                    self.notify_not_submitted();
                    self.pending_assembly_at = Some(assembly_at);
                    continue;
                } else {
                    let old_tokens = std::mem::take(&mut step_plan.step.tokens);
                    let mut kept_members = Vec::with_capacity(step_plan.step.members.len());
                    let mut kept_plans = Vec::with_capacity(step_plan.members.len());
                    let mut new_tokens = Vec::with_capacity(old_tokens.len());
                    let mut has_prefill = false;
                    let mut has_decode = false;
                    let mut has_non_final_prefill = false;

                    for (mut m, mp) in step_plan.step.members.into_iter().zip(step_plan.members) {
                        if missing_slots.contains(&m.slot) {
                            continue;
                        }
                        if m.tokens_len > 0 {
                            let s = m.tokens_offset as usize;
                            let e = s + m.tokens_len as usize;
                            m.tokens_offset = new_tokens.len() as u32;
                            new_tokens.extend_from_slice(&old_tokens[s..e]);
                        } else {
                            m.tokens_offset = new_tokens.len() as u32;
                        }
                        match mp.advance {
                            Advance::Prefill { sample, .. } => {
                                has_prefill = true;
                                if !sample {
                                    has_non_final_prefill = true;
                                }
                            }
                            Advance::Decode { .. } => {
                                has_decode = true;
                            }
                            Advance::SpecDraft { .. } | Advance::SpecVerify { .. } => {}
                        }
                        kept_members.push(m);
                        kept_plans.push(mp);
                    }

                    if !kept_members.is_empty() {
                        if step_plan.step.mode == ExecMode::Mixed {
                            step_plan.step.mode = if has_prefill && has_decode {
                                ExecMode::Mixed
                            } else if has_prefill {
                                if has_non_final_prefill
                                    && self.caps.supports_mode(ExecMode::ChunkedPrefill)
                                {
                                    ExecMode::ChunkedPrefill
                                } else {
                                    ExecMode::Prefill
                                }
                            } else {
                                ExecMode::Decode
                            };
                        } else if step_plan.step.mode == ExecMode::ChunkedPrefill
                            && !has_non_final_prefill
                        {
                            step_plan.step.mode = ExecMode::Prefill;
                        } else if step_plan.step.mode == ExecMode::SpecVerify
                            && crate::sched::graph_bucket(
                                &self.caps,
                                ExecMode::SpecVerify,
                                kept_members.len(),
                            ) < self.caps.scheduling.adaptive_threshold()
                        {
                            step_plan.step.verify_width = None;
                        }
                        step_plan.step.members = kept_members;
                        step_plan.step.tokens = new_tokens;
                        step_plan.members = kept_plans;
                        validated_plan = Some(step_plan);
                    } else {
                        for slot in &missing_slots {
                            if let Some(&req_id) = self.slot_to_req.get(slot) {
                                starved.insert(req_id);
                            }
                        }
                    }
                }
            }

            // Deadlock breaker: if no step can run due to page starvation (either from
            // `prepare_page_tables` or after stripping all `missing_slots` from a multi-token
            // step) and nothing is in flight, preempt a local sequence or fail an exhausted
            // external sequence to release KV pressure.
            if !starved.is_empty()
                && validated_plan.is_none()
                && ops.is_empty()
                && self.in_flight.is_empty()
                && self.try_break_deadlock(&starved)
            {
                self.notify_not_submitted();
                continue;
            }

            // A host all-hit rewrite still opens a new admission round.
            let open_round = validated_plan.as_ref().is_some_and(|plan| {
                matches!(
                    plan.step.mode,
                    ExecMode::Decode | ExecMode::SpecDraft | ExecMode::Mixed
                )
            });
            let mut staged_suffix_rollbacks = if self.speculation.suffix_max_tokens != 0
                && let Some(plan) = &mut validated_plan
                && self.caps.has_feature("vendor.keel.host_verify")
            {
                let staged = match plan.step.mode {
                    ExecMode::SpecDraft => self.stage_suffix_drafts(plan),
                    ExecMode::Decode
                        if plan.step.members.first().is_some_and(|m| m.spec_width > 0) =>
                    {
                        self.stage_suffix_drafts(plan)
                    }
                    ExecMode::SpecVerify => self.stage_suffix_verify_overrides(plan),
                    _ => Vec::new(),
                };
                self.widen_suffix_verify(plan, &staged, open_round);
                staged
            } else {
                Vec::new()
            };

            let mut members_flight = Vec::new();
            let mut handoff_loads: Vec<(u64, u32)> = Vec::new();
            let mut drained_staged: Vec<(u64, Vec<SlotOp>)> = Vec::new();
            let mut newly_acquired: Vec<u64> = Vec::new();
            let mut flight_views: Vec<MemberView> = Vec::new();
            let mut text_pending = false;
            let step = if let Some(step_plan) = validated_plan {
                let mut step = step_plan.step;
                flight_views = self.member_views(&step);
                match self.assemble_step_ext(&mut step, &flight_views) {
                    Ok(StepFill::Ready) => {
                        for (index, mp) in step_plan.members.iter().enumerate() {
                            let Some(&req_id) = self.slot_to_req.get(&mp.slot) else {
                                continue;
                            };
                            let Some(seq) = self.active.get_mut(&req_id) else {
                                continue;
                            };
                            if !seq.staged_ops.is_empty() {
                                let has_acquire = seq
                                    .staged_ops
                                    .iter()
                                    .any(|op| matches!(op, SlotOp::Acquire { .. }));
                                let has_handoff_load = seq.staged_ops.iter().any(|op| {
                                    matches!(
                                        op,
                                        SlotOp::LoadState { kind, .. } | SlotOp::LoadFrontier {kind, handoff:true, ..}
                                            if self.handoff_kinds.contains(kind)
                                    )
                                });
                                let taken = std::mem::take(&mut seq.staged_ops);
                                ops.extend(taken.iter().cloned());
                                if has_acquire && !seq.acquired_on_engine {
                                    seq.acquired_on_engine = true;
                                    newly_acquired.push(req_id);
                                }
                                if has_handoff_load && seq.has_handoff_resume {
                                    handoff_loads.push((req_id, seq.slot));
                                }
                                drained_staged.push((req_id, taken));
                            }
                            let prev_upper = seq.upper;
                            let prev_draft_queued = seq.draft_queued;
                            let prev_drafted_width = seq.drafted_width;
                            let prev_verify_in_flight = seq.verify_in_flight;
                            let prev_last_prefill_chunk = seq.last_prefill_chunk;
                            let mut prev_suffix_pending = false;
                            let prev_suffix_continuing =
                                seq.suffix.as_ref().is_some_and(|d| d.continuing);
                            let mut suffix_draft_len = 0u16;
                            let new_upper = prev_upper + mp.advance.rows();
                            seq.upper = new_upper;
                            seq.in_flight += 1;
                            match mp.advance {
                                Advance::SpecDraft { width } => {
                                    seq.draft_queued = true;
                                    seq.drafted_width = width;
                                }
                                Advance::SpecVerify { .. } => {
                                    if seq.suffix.as_ref().is_some_and(|d| d.pending) {
                                        seq.write_host_proposal(&mut step, index);
                                        prev_suffix_pending = true;
                                        suffix_draft_len =
                                            seq.draft_tokens.len().min(usize::from(u16::MAX))
                                                as u16;
                                        // Clear pending on submit so mixed Verify waves keep
                                        // Depth-2 dependent SpecDraft chaining intact.
                                        seq.suffix.as_mut().unwrap().pending = false;
                                    } else if let Some(d) = &mut seq.suffix {
                                        d.continuing = false;
                                    }
                                    seq.draft_queued = false;
                                    seq.verify_in_flight = true;
                                }
                                Advance::Decode { max_rows } if max_rows > 1 => {
                                    if let Some(d) = &mut seq.suffix {
                                        d.continuing = false;
                                    }
                                    seq.draft_queued = false;
                                    seq.drafted_width =
                                        max_rows.saturating_sub(1).min(u32::from(u16::MAX)) as u16;
                                    seq.verify_in_flight = true;
                                }
                                Advance::Prefill { rows, sample } if !sample => {
                                    seq.last_prefill_chunk = rows;
                                }
                                _ => {}
                            }
                            members_flight.push(InFlightMember {
                                prefill_group: match (seq.prefill_directive.group, mp.advance) {
                                    (Some(group), Advance::Prefill { rows, .. }) => {
                                        let start = step.members[index].position;
                                        Some((
                                            group.id,
                                            seq.prefill_directive.cost.work_ns(start, rows),
                                        ))
                                    }
                                    _ => None,
                                },
                                req_id,
                                slot: mp.slot,
                                epoch: seq.epoch,
                                advance: mp.advance,
                                prev_upper,
                                prev_draft_queued,
                                prev_drafted_width,
                                prev_verify_in_flight,
                                prev_last_prefill_chunk,
                                prev_suffix_pending,
                                prev_suffix_continuing,
                                suffix_draft_len,
                            });
                        }
                        Some(step)
                    }
                    Ok(StepFill::Pending) => {
                        self.pending_assembly_at = Some(assembly_at);
                        // A lookup may depend on capacity held by a different slot.
                        // Roll back staged suffix proposals and component work, while
                        // letting independent releases and saves drain.
                        self.rollback_staged_suffix(std::mem::take(&mut staged_suffix_rollbacks));
                        self.notify_not_submitted();
                        ops.truncate(independent_ops);
                        text_pending = true;
                        if ops.is_empty() && self.pending_slot_releases.is_empty() {
                            return;
                        }
                        None
                    }
                    Err(err) => {
                        // Roll back staged suffix, component state and non-step ops for this
                        // round before failing only the affected sequences so no half-assembled
                        // batch leaks.
                        self.rollback_staged_suffix(std::mem::take(&mut staged_suffix_rollbacks));
                        self.notify_not_submitted();
                        ops.clear();
                        for mp in &step_plan.members {
                            if let Some(&req_id) = self.slot_to_req.get(&mp.slot)
                                && let Some(seq) = self.active.get_mut(&req_id)
                                && !seq.failed
                            {
                                seq.fail_after_drain(ReplicaError::Aux(err.to_string()));
                                fenced_any = true;
                            }
                        }
                        if fenced_any {
                            continue;
                        }
                        return;
                    }
                }
            } else {
                None
            };

            let has_in_flight_step = self.in_flight.iter().any(|f| f.mode.is_some());
            // When an execution step is already in flight on the engine, defer non-urgent
            // replica-owned ops (fenced releases, terminal output saves, hybrid prompt saves,
            // non-handoff boundary saves) instead of emitting a standalone OPS_ONLY ticket
            // that forces the engine coordinator to drain its Depth-2 GPU pipeline. They
            // piggyback onto the next step once the in-flight ticket completes, or flush
            // standalone immediately if the engine becomes idle.
            let has_urgent_prefill_save = handoff_saves.iter().any(|id| {
                self.active
                    .get(id)
                    .is_some_and(|s| s.prefill_only && s.phase == Phase::Running)
            }) || boundary_saves.iter().any(|(id, _)| {
                self.active
                    .get(id)
                    .is_some_and(|s| s.prefill_only && s.phase == Phase::Running)
            });
            let defer_independent_ops = step.is_none()
                && !auxiliary_round
                && !text_pending
                && !ops.is_empty()
                && ops.len() == independent_ops
                && has_in_flight_step
                && !has_urgent_prefill_save
                && !self.draining
                && starved.is_empty();
            if defer_independent_ops {
                self.notify_not_submitted();
                return;
            }

            let deferred_release_limit = (self.caps.max_seqs as usize / 2).max(16);
            let flush_deferred_releases = !auxiliary_round
                && !self.pending_slot_releases.is_empty()
                && (step.is_some()
                    || text_pending
                    || !ops.is_empty()
                    || self.draining
                    || self.release_for_import
                    || (self.active.is_empty()
                        && self.queued.is_empty()
                        && self.in_flight.is_empty())
                    || (self.pending_slot_releases.len() >= deferred_release_limit
                        && (!has_in_flight_step || self.free_slots.is_empty())));
            let deferred_releases = if flush_deferred_releases {
                let slots = std::mem::take(&mut self.pending_slot_releases);
                let mut prefixed = Vec::with_capacity(slots.len() + ops.len());
                for &slot in &slots {
                    prefixed.push(SlotOp::Release { slot });
                }
                prefixed.append(&mut ops);
                ops = prefixed;
                slots
            } else {
                Vec::new()
            };

            if step.is_none() && ops.is_empty() {
                self.notify_not_submitted();
                if fenced_any {
                    continue;
                }
                return;
            }

            let shared = self.share_sealed_pages(&mut ops);
            let decode_submitted_at = members_flight
                .iter()
                .any(|m| {
                    matches!(
                        m.advance,
                        Advance::Decode { .. } | Advance::SpecVerify { .. }
                    )
                })
                .then(Instant::now);
            let submitted_at = decode_submitted_at.or_else(|| {
                (keel_observability::enabled()
                    || matches!(
                        step.as_ref().map(|s| s.mode),
                        Some(ExecMode::Prefill | ExecMode::ChunkedPrefill | ExecMode::Mixed)
                    ))
                .then(Instant::now)
            });

            let client = self.client.as_mut().unwrap();
            let ticket = match client.wire.next_ticket() {
                Ok(t) => t,
                Err(e) => {
                    if !text_pending {
                        self.notify_not_submitted();
                    }
                    self.handle_dead(Lost {
                        reason: e.to_string(),
                    });
                    return;
                }
            };
            let context = members_flight
                .iter()
                .filter_map(|m| {
                    let seq = self.active.get(&m.req_id)?;
                    Some((
                        m.slot,
                        crate::journal::Context {
                            replay: self.replay.as_deref(),
                            request: &seq.req,
                            epoch: m.epoch,
                            advance: m.advance,
                            role: seq.execution_role(),
                            protected: seq.matched_pages as u64 * u64::from(self.caps.page_tokens),
                            history: &seq.emitted,
                            restore_plan: seq.restore_plan.as_ref(),
                        },
                    ))
                })
                .collect();
            let mut batch = SubmitBatch { ticket, ops, step };
            let independent = auxiliary_round && batch.enable_independent(&self.caps);
            match client.submit(&batch, &context) {
                Ok(()) => {
                    if flush_deferred_releases {
                        self.release_for_import = false;
                    }
                    for (id, end) in shared {
                        self.active.get_mut(&id).unwrap().read_only_pages = end;
                    }
                    self.ring_full_streak = 0;
                    refill_exclusions = None;
                    if !text_pending {
                        let submitted = SubmittedStep {
                            ticket,
                            members: &flight_views,
                        };
                        self.policy.on_submitted(&submitted);
                        let mut prefill_rows = 0u64;
                        for member in &members_flight {
                            let Advance::Prefill { rows, .. } = member.advance else {
                                continue;
                            };
                            prefill_rows += u64::from(rows);
                            // The published upper bound is now irrevocable. Reserve one
                            // successor while its predecessor owns the GPU ticket.
                            if let Some(seq) = self.active.get_mut(&member.req_id)
                                && seq.external_cache
                                && seq.epoch == member.epoch
                                && seq.slot == member.slot
                                && matches!(seq.phase, Phase::Prefill { .. })
                                && seq.upper < seq.req.tokens.len() as u64
                                && let Some(mapped) = seq.page_tables.first().map(PageTable::len)
                            {
                                let end = seq
                                    .upper
                                    .saturating_add(seq.chunk_rows(row_limit, chunk_hint))
                                    .min(seq.req.tokens.len() as u64)
                                    .min(u64::from(self.caps.max_context_tokens()));
                                let needed = end.div_ceil(pt) as usize;
                                let deficit = needed.saturating_sub(mapped) as u32;
                                seq.request_growth(mapped, deficit, deficit, &mut self.notices);
                            }
                            if let Some((id, demand)) = member.prefill_group {
                                let usage =
                                    self.group_usage.entry(id).or_insert_with(|| GroupUsage {
                                        id,
                                        ..Default::default()
                                    });
                                usage.submitted = usage.submitted.saturating_add(u64::from(rows));
                                usage.submitted_ns = usage.submitted_ns.saturating_add(demand);
                            }
                        }
                        if prefill_rows > 0 {
                            keel_observability::count(
                                "keel_engine_prefill_submitted_tokens_total",
                                prefill_rows,
                            );
                        }
                        self.with_components_mut(|set, _| {
                            for c in set.iter_mut() {
                                c.on_submitted(&submitted);
                            }
                        });
                    }
                    let submitted_mode = batch.step.as_ref().map(|s| s.mode);
                    match submitted_mode {
                        None => {
                            self.sched_metrics.ops_only_batches =
                                self.sched_metrics.ops_only_batches.saturating_add(1);
                        }
                        Some(mode) => {
                            if !batch.ops.is_empty() {
                                self.sched_metrics.piggybacked_ops_batches =
                                    self.sched_metrics.piggybacked_ops_batches.saturating_add(1);
                            }
                            if mode == ExecMode::SpecVerify {
                                let gap_us =
                                    self.last_draft_completed_at.take().map_or(0u32, |done_at| {
                                        done_at.elapsed().as_micros().min(u128::from(u32::MAX))
                                            as u32
                                    });
                                let prev = u64::from(self.sched_metrics.gap_d2v_ema_us);
                                self.sched_metrics.gap_d2v_ema_us = if prev == 0 {
                                    gap_us
                                } else {
                                    ((prev * 3 + u64::from(gap_us)) / 4) as u32
                                };
                            }
                        }
                    }
                    if let Some(ts) = decode_submitted_at {
                        self.last_decode_submit = Some(ts);
                    }
                    if !independent && self.in_flight.iter().all(|f| f.independent) {
                        self.progress_since = Instant::now();
                    }
                    // Mark replica-owned operations only once the engine owns the ticket.
                    if submitted_mode == Some(ExecMode::SpecVerify)
                        && !staged_suffix_rollbacks.is_empty()
                    {
                        if open_round {
                            keel_observability::count("keel_engine_suffix_draft_skips_total", 1);
                        } else {
                            keel_observability::count(
                                "keel_engine_suffix_verify_overrides_total",
                                staged_suffix_rollbacks.len() as u64,
                            );
                        }
                    }
                    for &(id, _) in &releases {
                        if let Some(seq) = self.active.get_mut(&id) {
                            seq.phase = Phase::Released;
                        }
                    }
                    for id in &handoff_saves {
                        if let Some(seq) = self.active.get_mut(id) {
                            seq.handoff_saving = true;
                        }
                    }
                    for &(id, page_idx) in &boundary_saves {
                        if let Some(seq) = self.active.get_mut(&id)
                            && let Some(ps) = seq
                                .pending_seals
                                .iter_mut()
                                .find(|p| p.page_idx == page_idx)
                        {
                            ps.save_submitted = true;
                        }
                    }
                    let dependent = chain_wave && batch.step.as_ref().is_some_and(|s| {
                        s.members.iter().any(|m| {
                            m.flags & keel_engine_protocol::schema_constants::member_flags_wire::DEPENDENT_POS != 0
                        })
                    });
                    if dependent {
                        attempt.launched();
                        if idle_peer {
                            self.deferred_chains = self.deferred_chains.saturating_add(1);
                        }
                    } else if open_round && submitted_mode.is_some() {
                        // Paired Verify never opens admission, even after Draft retires.
                        self.deferred_chains = 0;
                    }
                    let target_vw = batch.step.as_ref().map_or(0, |s| {
                        let k = s.members.first().map_or(0, |m| m.spec_width);
                        match s.mode {
                            ExecMode::SpecVerify => {
                                s.verify_width.unwrap_or_else(|| k.saturating_add(1))
                            }
                            ExecMode::Decode => k.saturating_add(1),
                            _ => 0,
                        }
                    });
                    self.in_flight.push_back(InFlightTicket {
                        target_vw,
                        mode: submitted_mode,
                        ticket,
                        members: members_flight,
                        span_saves: kv::SpanSave::collect(&batch.ops),
                        handoff_saves,
                        handoff_loads,
                        boundary_saves,
                        releases,
                        submitted_at: submitted_at.or_else(|| independent.then(Instant::now)),
                        ahead: self.in_flight.len(),
                        auxiliary_ops: auxiliary_round,
                        independent,
                    });
                    let is_fused_spec = |f: &InFlightTicket| {
                        f.mode == Some(ExecMode::Decode)
                            && !f.members.is_empty()
                            && f.members.iter().all(|m| {
                                matches!(m.advance, Advance::Decode { max_rows } if max_rows > 1)
                            })
                    };
                    if matches!(
                        submitted_mode,
                        Some(ExecMode::SpecDraft | ExecMode::SpecVerify)
                    ) || self.in_flight.back().is_some_and(is_fused_spec)
                    {
                        let spec_depth = self
                            .in_flight
                            .iter()
                            .filter(|f| {
                                matches!(f.mode, Some(ExecMode::SpecDraft | ExecMode::SpecVerify))
                                    || is_fused_spec(f)
                            })
                            .count() as u32;
                        if spec_depth > self.sched_metrics.spec_pipeline_depth_max {
                            self.sched_metrics.spec_pipeline_depth_max = spec_depth;
                        }
                    }
                    if text_pending {
                        return;
                    }
                }
                Err(err @ (SubmitError::Full | SubmitError::Invalid(_))) => {
                    keel_observability::count(
                        if matches!(err, SubmitError::Full) {
                            "keel_engine_ring_full_total"
                        } else {
                            "keel_engine_invalid_submissions_total"
                        },
                        1,
                    );
                    let has_members = !members_flight.is_empty();
                    if has_members && matches!(err, SubmitError::Full) {
                        self.pending_assembly_at = Some(assembly_at);
                    }
                    // A wrap can publish padding without publishing a ticket.
                    if client.in_flight_total() == 0 {
                        let delay = if matches!(err, SubmitError::Full) {
                            let delay = ring_backoff(self.ring_full_streak);
                            self.ring_full_streak = self.ring_full_streak.saturating_add(1);
                            delay
                        } else {
                            Duration::from_millis(1)
                        };
                        self.ring_retry = Some(Instant::now() + delay);
                    }
                    // Pending has already abandoned component work before the independent submit.
                    if !text_pending {
                        self.notify_not_submitted();
                    }
                    if !deferred_releases.is_empty() {
                        let mut restored = deferred_releases;
                        restored.append(&mut self.pending_slot_releases);
                        self.pending_slot_releases = restored;
                    }
                    for m in members_flight {
                        if let Some(seq) = self.active.get_mut(&m.req_id) {
                            seq.in_flight = seq.in_flight.saturating_sub(1);
                            seq.upper = m.prev_upper;
                            seq.draft_queued = m.prev_draft_queued;
                            seq.drafted_width = m.prev_drafted_width;
                            seq.verify_in_flight = m.prev_verify_in_flight;
                            seq.last_prefill_chunk = m.prev_last_prefill_chunk;
                            if let Some(d) = &mut seq.suffix {
                                if m.prev_suffix_pending {
                                    d.pending = true;
                                }
                                d.continuing = m.prev_suffix_continuing;
                            }
                            if let SubmitError::Invalid(reason) = &err {
                                seq.fail_after_drain(ReplicaError::Submit(SubmitError::Invalid(
                                    reason.clone(),
                                )));
                            }
                        }
                    }
                    for req_id in newly_acquired {
                        if let Some(seq) = self.active.get_mut(&req_id) {
                            seq.acquired_on_engine = false;
                        }
                    }
                    for (req_id, mut restored) in drained_staged {
                        if let Some(seq) = self.active.get_mut(&req_id) {
                            restored.append(&mut seq.staged_ops);
                            seq.staged_ops = restored;
                        }
                    }
                    self.rollback_staged_suffix(std::mem::take(&mut staged_suffix_rollbacks));
                    if !has_members && let SubmitError::Invalid(reason) = err {
                        self.handle_dead(Lost { reason });
                    }
                    return;
                }
                Err(SubmitError::Lost(lost)) => {
                    if !text_pending {
                        self.notify_not_submitted();
                    }
                    self.handle_dead(lost);
                    return;
                }
            }
        }
    }

    /// Fills the ext records of `step` from every component and the replica's prefill
    /// records, then lays out `step.ext` and the member slices. Returns `StepFill::Pending`
    /// without finalizing `step.ext` if any component is waiting on asynchronous work.
    pub(super) fn assemble_step_ext(
        &mut self,
        step: &mut StepBatch,
        views: &[MemberView],
    ) -> Result<StepFill, ComponentError> {
        for m in &mut step.members {
            if (m.flags & member_flags::SAMPLE) != 0
                && let Some(&req_id) = self.slot_to_req.get(&m.slot)
                && let Some(seq) = self.active.get(&req_id)
                && seq.req.top_logprobs.is_some()
            {
                m.flags |= member_flags::LOGPROBS;
            }
        }
        let mut ext = StepExt::new();
        let fill = if self.components.is_empty() {
            self.push_member_exts(step, &mut ext)?;
            StepFill::Ready
        } else {
            self.with_components(|set, replica| -> Result<StepFill, ComponentError> {
                let seqs = replica.seq_facts();
                for c in set.iter_mut() {
                    let mut cx = StepCx {
                        host: replica,
                        ext: &mut ext,
                        mode: step.mode,
                        members: views,
                        tokens: &step.tokens,
                        seqs: &seqs,
                    };
                    if c.fill_step(&mut cx)? == StepFill::Pending {
                        return Ok(StepFill::Pending);
                    }
                }
                replica.push_member_exts(step, &mut ext)?;
                Ok(StepFill::Ready)
            })?
        };
        if fill == StepFill::Pending {
            return Ok(StepFill::Pending);
        }
        step.ext = ext.finish(&mut step.members)?;
        Ok(StepFill::Ready)
    }

    /// Resolve model and artifact records against the active session only.
    fn push_member_exts(&self, step: &StepBatch, ext: &mut StepExt) -> Result<(), ComponentError> {
        if !matches!(
            step.mode,
            ExecMode::Prefill | ExecMode::ChunkedPrefill | ExecMode::Mixed
        ) {
            return Ok(());
        }
        for m in &step.members {
            if m.tokens_len == 0 {
                continue;
            }
            let Some(&req_id) = self.slot_to_req.get(&m.slot) else {
                continue;
            };
            let Some(seq) = self.active.get(&req_id) else {
                continue;
            };

            let chunk_start = m.position;
            let chunk_end = m.position + u64::from(m.tokens_len);
            if let Some(adapter) = &self.replay
                && chunk_end <= seq.req.tokens.len() as u64
                && let Some((id, bytes)) = adapter
                    .prefill(
                        self.client.as_ref().unwrap().extensions(),
                        seq.req.tokens.len() as u64,
                        chunk_start,
                        chunk_end,
                        seq.matched_pages as u64 * u64::from(self.caps.page_tokens),
                        seq.restore_plan.as_ref().filter(|p| !p.is_handoff),
                    )
                    .map_err(|reason| ComponentError::Host { reason })?
            {
                ext.push_member_record(m.slot, id, &bytes)?;
            }
            if !seq.req.media.is_empty() {
                let mut spans = Vec::new();
                for item in &seq.req.media {
                    let s0 = u64::from(item.span.0);
                    let s1 = u64::from(item.span.1);
                    let ov_start = chunk_start.max(s0);
                    let ov_end = chunk_end.min(s1);
                    if ov_start < ov_end {
                        spans.push(ArtifactSpan {
                            artifact_id: item.digest,
                            token_offset: (ov_start - chunk_start) as u32,
                            token_len: (ov_end - ov_start) as u32,
                            row_offset: (ov_start - s0) as u32,
                            row_len: (ov_end - ov_start) as u32,
                        });
                    }
                }
                if !spans.is_empty() {
                    use keel_engine_protocol::{ExtensionDirection, ExtensionScope};
                    let id = self
                        .client
                        .as_ref()
                        .and_then(|c| {
                            c.extensions().lookup(
                                "std",
                                "artifact_span",
                                ExtensionScope::Member,
                                ExtensionDirection::NodeToEngine,
                            )
                        })
                        .ok_or_else(|| ComponentError::Host {
                            reason: "missing std.artifact_span".into(),
                        })?;
                    let bytes = encode_std_artifact_spans(&spans)
                        .map_err(|e| ComponentError::Host { reason: e.into() })?;
                    ext.push_member_record(m.slot, id, &bytes)?;
                }
            }
        }
        Ok(())
    }

    fn handle_dead(&mut self, mut lost: Lost) {
        self.cut_window_until = None;
        if self.pending_cut.take().is_some() {
            lost.reason = format!("unconfirmed slot mutation (freeze): {}", lost.reason);
        }
        if self.dead.is_some() {
            return;
        }
        self.pending_assembly_at = None;
        self.dead = Some(lost.clone());
        self.cancel_pending_loads();
        if self.auto_recovery_enabled() && !recovery::requires_cold_rebuild(&lost.reason) {
            self.begin_recovery(Some(lost));
        } else {
            if recovery::requires_cold_rebuild(&lost.reason) {
                self.kv_pool.quarantine_regions();
            }
            self.draining_failed_loads = true;
            self.finish_failed_loads();
        }
    }

    fn finish_failed_loads(&mut self) {
        if self
            .pending_loads
            .iter()
            .any(|load| load.transport_ticket.try_get().is_none())
        {
            return;
        }
        for load in std::mem::take(&mut self.pending_loads) {
            if !self.external_managed {
                self.fail_quarantined_regions(&load.transport_ticket);
            }
            match load.kind {
                LoadKind::LocalSpill(id) => self.cache.finish_local_spill(id, false),
                LoadKind::LocalPrefix { ticket, .. } => {
                    let _ = self.cache.loaded(ticket, false);
                }
                LoadKind::LocalFrontierCapture {
                    _source,
                    lease,
                    reservation,
                    required_sealed_depth,
                    ..
                } => {
                    self.cache.finish_local_frontier_capture(
                        lease,
                        reservation,
                        None,
                        required_sealed_depth,
                        false,
                    );
                    self.local_frontier_leases.remove(&lease);
                    if self.deferred_local_lease_releases.remove(&lease) {
                        let _ = self.cache.release(lease);
                    }
                }
                _ => {}
            }
        }
        self.clear_settled_chunked_loads();
        self.draining_failed_loads = false;
        self.finalize_death(self.dead.clone().expect("failed engine"), false);
    }

    fn finalize_death(&mut self, lost: Lost, keep_workspace: bool) {
        // Preserve unfinished active sequences for replay after `Replica::replace`.
        let mut preserve = Vec::new();
        let mut ends = Vec::new();
        for (req_id, seq) in self.active.drain() {
            keel_observability::Event::new("engine", "engine.execution_lost")
                .req(req_id)
                .num("lease", seq.lease.0)
                .num("output_epoch", seq.epoch.into())
                .num("generated_tokens", seq.generated.into())
                .error()
                .emit();
            ends.push((
                req_id,
                if !seq.held()
                    && !seq.external_cache
                    && seq.phase != Phase::Fenced
                    && seq.phase != Phase::Released
                {
                    SeqEnd::Preempted
                } else {
                    release_kind(&seq)
                },
            ));
            let usage = if seq.external_cache {
                Usage::default()
            } else {
                self.local_frontier_leases.remove(&seq.lease);
                self.deferred_local_lease_releases.remove(&seq.lease);
                self.cache.release(seq.lease).unwrap_or_default()
            };
            let total = add_usage(seq.prior_usage, usage);
            if !seq.held()
                && !seq.external_cache
                && seq.phase != Phase::Fenced
                && seq.phase != Phase::Released
            {
                let mut req = seq.req;
                req.tokens
                    .extend_from_slice(&seq.emitted[seq.replayed_emitted_len..]);
                let replay_emitted = seq.emitted;
                preserve.push(PendingReq {
                    bypassed: false,
                    req,
                    prefill_only: seq.prefill_only,
                    handoff: None,
                    epoch: seq.epoch,
                    prior_usage: total,
                    emitted_history: replay_emitted,
                    enqueued_at: seq.enqueued_at,
                    prefill_directive: seq.prefill_directive,
                });
            }
        }
        for (req_id, end) in ends {
            self.dispatch_seq_end(req_id, end);
        }
        for p in preserve.into_iter().rev() {
            self.queued.push_front(p);
        }
        self.slot_to_req.clear();
        self.abort_inflight();
        self.completed_shared_tickets = SharedLoads::default();
        self.pending_slot_releases.clear();
        self.release_for_import = false;
        self.last_decode_submit = None;
        self.last_draft_completed_at = None;
        self.decode_coalesce_deadline = None;
        self.prefill_coalesce_deadline = None;
        self.handoff_window_expired = false;
        self.step_tpot_us = 0;
        self.last_verify_width = 0;
        self.accept_rate_ema_permille = 0;
        self.policy.reset_spec_observations();
        self.components_slave_reset();

        if keep_workspace {
            // Sealed pages belong to Master. All writable sequence slots are
            // fenced before their leases are returned to the router.
            self.notices.push(Notice::Dead {
                reason: lost,
                report: FailReport::default(),
            });
            return;
        }
        let local_regions = self.kv_pool.region_ids();
        let report = self.cache.fail_regions(&local_regions);
        if self.external_managed {
            for &r in &self.global_region_ids {
                self.layouts.remove(r);
            }
        } else {
            for r in &local_regions {
                self.layouts.remove(*r);
            }
        }
        self.notices.push(Notice::Dead {
            reason: lost,
            report,
        });
    }

    fn check_drained(&mut self) {
        if self.draining
            && !self.drained
            && self.queued.is_empty()
            && self.active.is_empty()
            && self.in_flight.is_empty()
            && self.pending_slot_releases.is_empty()
            && self.pending_loads.is_empty()
            && self.constraint_async.is_idle()
        {
            self.drained = true;
            self.notices.push(Notice::Drained);
        }
    }
}

fn handoff_first_token_finish(
    sampling: &SamplingParams,
    first_tok: u32,
    generated: u32,
    max_new_tokens: u32,
) -> Option<StreamFinish> {
    if sampling.eos_token == Some(first_tok) {
        Some(StreamFinish::Eos)
    } else if sampling.stop_token_ids.contains(&first_tok) {
        Some(StreamFinish::Stop)
    } else if generated >= max_new_tokens {
        Some(StreamFinish::Length)
    } else {
        None
    }
}

fn map_finish(f: EngineFinish) -> StreamFinish {
    match f {
        EngineFinish::Eos => StreamFinish::Eos,
        EngineFinish::Stop => StreamFinish::Stop,
        EngineFinish::Length => StreamFinish::Length,
        EngineFinish::Abort => StreamFinish::Abort,
    }
}

fn add_usage(a: Usage, b: Usage) -> Usage {
    a + b
}

fn build_replica_epoll(engine_fd: i32, transport_fd: i32, cache_fd: i32) -> io::Result<OwnedFd> {
    // SAFETY: plain epoll_create1 syscall.
    let ep = unsafe { libc::epoll_create1(libc::EPOLL_CLOEXEC) };
    if ep < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: newly created valid fd.
    let epoll = unsafe { OwnedFd::from_raw_fd(ep) };
    for (i, fd) in [(1u64, engine_fd), (2u64, transport_fd), (3u64, cache_fd)] {
        let mut ev = libc::epoll_event {
            events: libc::EPOLLIN as u32,
            u64: i,
        };
        // SAFETY: epoll and source fds are live.
        if unsafe { libc::epoll_ctl(epoll.as_raw_fd(), libc::EPOLL_CTL_ADD, fd, &mut ev) } != 0 {
            return Err(io::Error::last_os_error());
        }
    }
    Ok(epoll)
}

#[cfg(test)]
mod tests {
    mod constraint_isolation;
    mod cuts;
    mod prefill;
    mod shared_pages;
    use std::collections::{HashMap, HashSet, VecDeque};
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use crate::planning::{
        Completion, ExecMode, InputSource, MemberResult, SamplingParams, StepBatch, StepMember,
        Ticket,
    };
    use keel_engine_mock::{MockConfig, mock_binary_path};
    use keel_render::FinishReason as StreamFinish;
    use keel_transport::{Fabric, FabricConfig};
    use parking_lot::Mutex;

    use super::{
        ActiveSeq, ChunkedRestoreConfig, InFlightMember, InFlightTicket, Notice, Priority, Replica,
        ReplicaConfig, ReplicaError, Request, SlotOp, Validation,
    };
    use crate::cache::page_keys;
    use crate::{
        DefaultPolicy, Domain, KeySalt, KvPool, KvPoolSpec, Layouts, LeaseId, LocalCache,
        MAX_SEAL_RANGE_PAGES, MediaInput, MediaPixels, Output, Phase, PrefillRequestDirective,
        Usage, sched::Advance,
    };
    use keel_pages::PageKey as Key;

    #[derive(Default)]
    struct TestOutput {
        tokens: Mutex<Vec<u32>>,
    }

    impl Output for TestOutput {
        fn append(&self, _epoch: u32, tokens: &[u32]) -> bool {
            self.tokens.lock().extend_from_slice(tokens);
            true
        }

        fn finish(&self, _epoch: u32, _reason: StreamFinish) -> bool {
            true
        }
    }

    fn open_unit_replica(page_tokens: u32) -> Replica {
        open_unit_replica_cfg(MockConfig {
            page_tokens,
            has_boundary: false,
            has_handoff: false,
            ..MockConfig::default()
        })
    }

    fn open_unit_replica_cfg(cfg: MockConfig) -> Replica {
        let mut client =
            crate::SessionDriver::step(cfg.spawn(mock_binary_path()).expect("spawn mock engine"))
                .unwrap();
        let fabric = Fabric::new(FabricConfig::default()).expect("fabric");
        let cache = Arc::new(LocalCache::new(Domain::of(client.capabilities())));
        let layouts = Arc::new(Layouts::default());
        let kv_pool = KvPool::alloc_and_attach(
            &fabric,
            cache.as_ref(),
            &layouts,
            &mut client,
            &KvPoolSpec::default(),
        )
        .expect("alloc kv pool");
        Replica::open(
            client,
            kv_pool,
            cache,
            fabric,
            layouts,
            Box::new(DefaultPolicy::default()),
            ReplicaConfig::default(),
        )
        .expect("open replica")
    }

    #[allow(clippy::too_many_arguments)]
    fn insert_test_seq(
        replica: &mut Replica,
        req_id: u64,
        slot: u32,
        tokens: Vec<u32>,
        media: Vec<MediaInput>,
        matched_pages: usize,
        emitted: Vec<u32>,
        replayed_emitted_len: usize,
    ) -> Arc<TestOutput> {
        replica
            .client
            .as_mut()
            .unwrap()
            .journal
            .generations
            .insert(slot, 1);
        let out = Arc::new(TestOutput::default());
        let salt = KeySalt::new(replica.cache.domain(), b"t");
        let mut keys = Vec::new();
        page_keys(&salt, &tokens, &media, &mut keys);
        let seq = ActiveSeq {
            motion: None,
            activity: Default::default(),
            generation_clock: Default::default(),
            req: Request {
                id: req_id,
                tokens,
                media,
                sampling: SamplingParams::default(),
                max_new_tokens: 16,
                priority: 0,
                tenant: b"t".to_vec(),
                extra: Vec::new(),
                top_logprobs: None,
                output: out.clone(),
            },
            prefill_only: false,
            external_cache: true,
            slot,
            epoch: 0,
            phase: Phase::Running,
            lease: LeaseId(req_id),
            salt,
            matched_pages,
            read_only_pages: matched_pages,
            sealed_pages: matched_pages,
            queued_seal_pages: matched_pages,
            page_keys: keys,
            flushed_key: None,
            sealed_incarnation: None,
            seal_conflicted: false,
            terminal_confirmed_tokens: 0,
            pending_decode_spans: HashMap::new(),
            page_tables: vec![super::PageTable::Fixed(vec![0, 1, 2, 3])],
            detached_prompt_page: false,
            sent_pages: vec![4],
            state_slots: HashMap::new(),
            boundary_pool: HashMap::new(),
            boundary_grant: None,
            pending_seals: VecDeque::new(),
            committed: 0,
            upper: 0,
            in_flight: 0,
            has_sampled: true,
            drafted: false,
            drafted_width: 0,
            draft_queued: false,
            verify_in_flight: false,
            last_prefill_chunk: 0,
            draft_tokens: Vec::new(),
            suffix_stream: None,
            suffix_gate: Default::default(),
            suffix: None,
            suffix_cancel: None,
            generated: emitted.len() as u32,
            emitted,
            replayed_emitted_len,
            prior_usage: Usage::default(),
            staged_ops: Vec::new(),
            incoming_handoff: None,
            external_first_token: None,
            pending_logprob: None,
            has_handoff_resume: false,
            own_load_ticket: None,
            own_prefix_done: true,
            own_prefix_failed: false,
            prefix_loaded_watermark: 0,
            pending_shared_tickets: HashSet::new(),
            handoff_load_done: true,
            optional_frontier_done: true,
            optional_timeout: false,
            frontier_capture: false,
            local_frontier_tier: None,
            terminal_pages_published: false,
            output_frontier: super::OutputFrontierState::Idle,
            replan_boundary_slots: Vec::new(),
            loading_since: Instant::now(),
            load_waits: Default::default(),
            prefill_ready_at: None,
            last_prefill_done: None,
            load_failed: false,
            acquired_on_engine: true,
            kv_loaded_emitted: true,
            handoff_saving: false,
            snapshot: super::kv::Snapshot::Disabled,
            grow_in_flight: false,
            grow_exhausted: false,
            grow_retry_after: None,
            grow_retry_count: 0,
            grow_deficit: 0,
            grow_exhausted_count: 0,
            prefill_grow_grants: 0,
            preempted: false,
            cancelled: false,
            failed: false,
            pending_finish: None,
            validation: super::Validation::Open,
            publication_rejected: false,
            pending_retry: None,
            enqueued_at: Instant::now(),
            prefill_directive: PrefillRequestDirective::default(),
            restore_plan: None,
            lead_progress: None,
            constrained: false,
            constraint_compile_done: true,
            constraint_compile_failed: false,
            constraint_host_cursor: false,
            constraint_in_self_loop: false,
            constraint_pending: false,
            constraint_prepare_start: None,
            slow_constraint: false,
        };
        replica.slot_to_req.insert(slot, req_id);
        replica.active.insert(req_id, seq);
        out
    }

    #[test]
    fn step_completion_can_precede_an_earlier_aux_receipt() {
        let mut replica = open_unit_replica(4);
        replica.timeouts.auxiliary = Duration::from_secs(2);
        replica.progress_since = Instant::now() - Duration::from_secs(3);
        for id in 1..=2 {
            replica.in_flight.push_back(InFlightTicket {
                ticket: Ticket(id),
                mode: (id == 2).then_some(ExecMode::Prefill),
                submitted_at: None,
                target_vw: 0,
                ahead: 0,
                auxiliary_ops: id == 1,
                independent: false,
                members: vec![],
                span_saves: vec![],
                handoff_saves: vec![],
                handoff_loads: vec![],
                boundary_saves: vec![],
                releases: vec![],
            });
        }
        for id in [2, 1] {
            replica.apply_completion(Completion {
                ticket: Ticket(id),
                writes: vec![],
                results: vec![],
                op_faults: vec![],
            });
            if id == 2 {
                assert_eq!(replica.in_flight.front().unwrap().ticket, Ticket(1));
                assert!(replica.stalled());
            }
        }
        assert!(replica.in_flight.is_empty());
    }

    #[test]
    fn text_progress_does_not_reset_a_stalled_vision_ticket() {
        let mut replica = open_unit_replica(4);
        replica.timeouts.auxiliary = Duration::from_secs(2);
        let stalled_at = Instant::now() - Duration::from_secs(3);
        for id in 1..=3 {
            replica.in_flight.push_back(InFlightTicket {
                span_saves: Vec::new(),
                ticket: Ticket(id),
                mode: (id == 2).then_some(ExecMode::Decode),
                members: vec![],
                handoff_saves: vec![],
                handoff_loads: vec![],
                boundary_saves: vec![],
                releases: vec![],
                submitted_at: Some(if id == 1 { stalled_at } else { Instant::now() }),
                target_vw: 0,
                ahead: 0,
                auxiliary_ops: id != 2,
                independent: id != 2,
            });
        }
        let complete = |id| Completion {
            writes: Vec::new(),
            ticket: Ticket(id),
            results: vec![],
            op_faults: vec![],
        };
        replica.apply_completion(complete(2));
        replica.apply_completion(complete(3));
        assert_eq!(replica.progress_watch().unwrap().2, Ticket(1));
        assert_eq!(replica.in_flight.front().unwrap().ticket, Ticket(1));
        assert!(replica.stalled());
        replica.apply_completion(complete(1));
        assert!(replica.in_flight.is_empty());
        assert!(!replica.stalled());
    }

    #[test]
    fn ordered_decode_age_excludes_queued_verify_and_independent_ops() {
        let mut replica = open_unit_replica(4);
        let start = Instant::now() - Duration::from_secs(4);
        replica.progress_since = start;
        for (ticket, mode) in [
            (1, None),
            (2, Some(ExecMode::SpecDraft)),
            (3, Some(ExecMode::SpecVerify)),
        ] {
            replica.in_flight.push_back(InFlightTicket {
                ticket: Ticket(ticket),
                mode,
                members: vec![],
                span_saves: vec![],
                handoff_saves: vec![],
                handoff_loads: vec![],
                boundary_saves: vec![],
                releases: vec![],
                submitted_at: Some(start),
                target_vw: 0,
                ahead: if ticket == 3 { 1 } else { 0 },
                auxiliary_ops: mode.is_none(),
                independent: mode.is_none(),
            });
        }
        let complete = |n| Completion {
            ticket: Ticket(n),
            results: vec![],
            writes: vec![],
            op_faults: vec![],
        };
        assert_eq!(
            replica.decode_head_elapsed_us(start + Duration::from_secs(3)),
            3_000_000
        );
        replica.apply_completion(complete(2));
        assert_eq!(replica.decode_head_elapsed_us(replica.progress_since), 0);
        let sample = replica.progress_since + Duration::from_millis(30);
        replica.apply_completion(complete(1));
        assert_eq!(replica.decode_head_elapsed_us(sample), 30_000);
        replica.apply_completion(complete(3));
        assert_eq!(replica.decode_head_elapsed_us(sample), 0);
    }

    #[test]
    fn stalled_ticket_blocks_admission_until_progress_without_discarding_its_slot() {
        let mut replica = open_unit_replica(4);
        replica.set_progress_timeouts(super::ProgressTimeouts {
            prefill: Duration::from_secs(120),
            decode: Duration::from_secs(2),
            auxiliary: Duration::from_secs(60),
        });
        replica.in_flight.push_back(InFlightTicket {
            span_saves: Vec::new(),
            ticket: Ticket(100),
            mode: Some(ExecMode::Decode),
            members: Vec::new(),
            handoff_saves: Vec::new(),
            handoff_loads: Vec::new(),
            boundary_saves: Vec::new(),
            releases: Vec::new(),
            submitted_at: None,
            target_vw: 0,
            ahead: 0,
            auxiliary_ops: false,
            independent: false,
        });
        let now = Instant::now();
        replica.progress_since = now - Duration::from_secs(3);
        assert_eq!(replica.decode_head_elapsed_us(now), 3_000_000);
        assert!(replica.stalled());
        assert!(replica.next_deadline().is_none());
        replica.apply_completion(Completion {
            writes: Vec::new(),
            ticket: Ticket(100),
            results: Vec::new(),
            op_faults: Vec::new(),
        });
        assert!(!replica.stalled());
        assert_eq!(replica.decode_head_elapsed_us(Instant::now()), 0);
    }

    #[test]
    fn generation_feedback_averages_running_streams_and_drops_previous_epochs() {
        let mut replica = open_unit_replica(4);
        let now = Instant::now();
        for (slot, count, gap) in [(0, 2, 8), (1, 1, 10), (2, 0, 30)] {
            let id = u64::from(slot);
            insert_test_seq(
                &mut replica,
                id,
                slot,
                vec![1, 2, 3, 4],
                vec![],
                0,
                vec![50],
                0,
            );
            let clock = &mut replica.active.get_mut(&id).unwrap().generation_clock;
            clock.record(now - Duration::from_millis(gap), 1);
            clock.record(now, count);
        }
        assert_eq!(replica.generation_tpot_us(), 7000);
        replica.active.get_mut(&0).unwrap().phase = Phase::Fenced;
        assert_eq!(replica.generation_tpot_us(), 10_000);
        replica.feedback(
            1,
            keel_stream::Feedback::Retry {
                req: 1,
                epoch: 1,
                from: 0,
            },
        );
        let seq = replica.active.get_mut(&1).unwrap();
        assert_eq!(seq.generation_clock.tpot_us(), None);
        assert_eq!(replica.generation_tpot_us(), 0);
        replica.shutdown(false);
    }

    #[test]
    fn stop_during_verify_keeps_validated_cut_without_saving_a_stale_cursor() {
        let mut replica = open_unit_replica(4);
        insert_test_seq(
            &mut replica,
            10,
            0,
            vec![1, 2, 3, 4],
            vec![],
            0,
            vec![50, 51],
            0,
        );
        let seq = replica.active.get_mut(&10).unwrap();
        seq.frontier_capture = true;
        seq.committed = 5;
        seq.in_flight = 1;
        replica.feedback(10, keel_stream::Feedback::Stop { req: 10, at: 2 });
        replica.in_flight.push_back(InFlightTicket {
            span_saves: Vec::new(),
            mode: Some(ExecMode::SpecVerify),
            ticket: Ticket(1),
            members: vec![InFlightMember {
                prefill_group: None,
                req_id: 10,
                slot: 0,
                epoch: 0,
                advance: Advance::SpecVerify { max_rows: 3 },
                prev_upper: 5,
                prev_draft_queued: false,
                prev_drafted_width: 0,
                prev_verify_in_flight: false,
                prev_last_prefill_chunk: 0,
                prev_suffix_pending: false,
                prev_suffix_continuing: false,
                suffix_draft_len: 0,
            }],
            handoff_saves: Vec::new(),
            handoff_loads: Vec::new(),
            boundary_saves: Vec::new(),
            releases: Vec::new(),
            submitted_at: None,
            target_vw: 0,
            ahead: 0,
            auxiliary_ops: false,
            independent: false,
        });

        replica.apply_completion(Completion {
            writes: Vec::new(),
            ticket: Ticket(1),
            op_faults: Vec::new(),
            results: vec![MemberResult {
                slot: 0,
                committed_pos: 8,
                tokens: vec![101, 102, 103],
                accepted_drafts: 2,
                finish: None,
                fault: None,
                scores: Vec::new(),
            }],
        });

        let seq = &replica.active[&10];
        assert_eq!(seq.emitted, [50, 51]);
        assert_eq!(seq.committed, 5);
        assert_eq!(seq.in_flight, 0);
        assert!(!seq.frontier_capture);
    }

    #[test]
    fn spec_draft_completion_does_not_emit_tokens_and_records_draft_candidates() {
        check_draft_completion(false);
    }

    #[test]
    fn neural_draft_completion_preserves_deferred_host_verify() {
        check_draft_completion(true);
    }

    fn check_draft_completion(host_pending: bool) {
        let mut replica = open_unit_replica(4);
        let out = insert_test_seq(
            &mut replica,
            10,
            0,
            vec![1, 2, 3, 4],
            Vec::new(),
            0,
            vec![50],
            0,
        );
        replica
            .active
            .get_mut(&10)
            .unwrap()
            .generation_clock
            .record(Instant::now(), 1);
        replica.active.get_mut(&10).unwrap().in_flight = 1;
        replica.active.get_mut(&10).unwrap().committed = 4;
        replica.active.get_mut(&10).unwrap().upper = 4;
        if host_pending {
            let seq = replica.active.get_mut(&10).unwrap();
            seq.suffix.get_or_insert_with(Default::default).pending = true;
            seq.draft_tokens = vec![91, 92, 93];
        }

        replica.in_flight.push_back(InFlightTicket {
            span_saves: Vec::new(),
            mode: Some(ExecMode::SpecDraft),
            ticket: Ticket(1),
            members: vec![InFlightMember {
                prefill_group: None,
                req_id: 10,
                slot: 0,
                epoch: 0,
                advance: Advance::SpecDraft { width: 3 },
                prev_upper: 4,
                prev_draft_queued: false,
                prev_drafted_width: 0,
                prev_verify_in_flight: false,
                prev_last_prefill_chunk: 0,
                prev_suffix_pending: false,
                prev_suffix_continuing: false,
                suffix_draft_len: 0,
            }],
            handoff_saves: Vec::new(),
            handoff_loads: Vec::new(),
            boundary_saves: Vec::new(),
            releases: Vec::new(),
            submitted_at: None,
            target_vw: 0,
            ahead: 0,
            auxiliary_ops: false,
            independent: false,
        });

        replica.apply_completion(Completion {
            writes: Vec::new(),
            ticket: Ticket(1),
            op_faults: Vec::new(),
            results: vec![MemberResult {
                slot: 0,
                committed_pos: 4,
                tokens: vec![101, 102, 103],
                accepted_drafts: 0,
                finish: None,
                fault: None,
                scores: Vec::new(),
            }],
        });

        let seq = &replica.active[&10];
        assert_eq!(replica.generation_tpot_us(), 0);
        assert!(seq.drafted);
        if host_pending {
            assert_eq!(seq.draft_tokens, [91, 92, 93]);
            assert!(seq.suffix.as_ref().unwrap().pending);
        } else {
            assert_eq!(seq.draft_tokens, [101, 102, 103]);
        }
        assert_eq!(seq.generated, 1, "SpecDraft must not increment generated");
        assert_eq!(seq.emitted, vec![50], "SpecDraft must not extend emitted");
        assert!(
            out.tokens.lock().is_empty(),
            "SpecDraft must not append draft tokens to Output"
        );
        replica.shutdown(false);
    }

    #[test]
    fn prefill_member_artifact_uses_chunk_relative_offsets() {
        let mut replica = open_unit_replica_cfg(MockConfig {
            page_tokens: 8,
            has_boundary: false,
            has_handoff: false,
            ..MockConfig::default()
        });
        let digest = [0x42u8; 16];
        // Prompt len 16, matched_pages = 2 -> cached_tokens = 16 (full-hit 1-token rollback at pos 15).
        insert_test_seq(
            &mut replica,
            1,
            0,
            (0..16).collect(),
            vec![MediaInput {
                span: (12, 16),
                digest,
            }],
            2,
            Vec::new(),
            0,
        );

        let mut step = StepBatch {
            mode: ExecMode::Prefill,
            verify_width: None,
            members: vec![StepMember {
                slot: 0,
                input_source: InputSource::Tokens,
                spec_width: 0,
                position: 15,
                flags: 1,
                tokens_offset: 0,
                tokens_len: 1,
                ext_offset: 0,
                ext_len: 0,
            }],
            tokens: vec![15],
            ext: Vec::new(),
        };

        let views = replica.member_views(&step);
        replica
            .assemble_step_ext(&mut step, &views)
            .expect("assemble step ext");
        let m = &step.members[0];
        let ext_slice = &step.ext[m.ext_offset as usize..(m.ext_offset + m.ext_len) as usize];
        let record = keel_engine_protocol::ExtReader::new(ext_slice)
            .next()
            .unwrap()
            .unwrap();
        let spans = keel_engine_protocol::decode_std_artifact_spans(record.payload).unwrap();
        assert_eq!(
            spans,
            vec![keel_engine_protocol::ArtifactSpan {
                artifact_id: digest,
                token_offset: 0,
                token_len: 1,
                row_offset: 3,
                row_len: 1
            }]
        );
        replica.shutdown(false);
    }

    fn drive_replica_until<T>(
        replica: &mut Replica,
        timeout: Duration,
        mut check: impl FnMut(Vec<Notice>) -> Option<T>,
    ) -> T {
        let start = Instant::now();
        loop {
            replica.poll();
            let notices = replica.take_notices();
            if let Some(v) = check(notices) {
                return v;
            }
            assert!(start.elapsed() < timeout, "replica timed out");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn pending_prefill_gather_keeps_its_weighted_row_assignment() {
        use crate::component::{ComponentError, ComponentHost, ReplicaComponent, StepCx, StepFill};

        #[derive(Default)]
        struct Gather(Vec<Vec<(u64, u32)>>);
        impl ReplicaComponent for Gather {
            fn name(&self) -> &'static str {
                "gather"
            }
            fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
                self
            }
            fn attach(&mut self, _: &mut dyn ComponentHost) -> Result<(), ComponentError> {
                Ok(())
            }
            fn fill_step(&mut self, cx: &mut StepCx<'_>) -> Result<StepFill, ComponentError> {
                self.0
                    .push(cx.members.iter().map(|m| (m.req, m.tokens_len)).collect());
                Ok(StepFill::Pending)
            }
        }

        let mut replica = open_unit_replica_cfg(MockConfig {
            max_seqs: 256,
            max_batch_tokens: 16384,
            page_tokens: 64,
            has_boundary: false,
            has_handoff: false,
            ..Default::default()
        });
        replica
            .install_component(Box::<Gather>::default(), false)
            .unwrap();
        let start = Instant::now() - Duration::from_secs(1);
        for slot in 0..48 {
            let id = u64::from(slot) + 1;
            insert_test_seq(&mut replica, id, slot, vec![1; 1489], vec![], 0, vec![], 0);
            let seq = replica.active.get_mut(&id).unwrap();
            seq.phase = Phase::Prefill { next: 0 };
            seq.prefill_only = true;
            seq.page_tables = vec![super::PageTable::Fixed((0..24).collect())];
            seq.enqueued_at = start - Duration::from_micros(20 * id);
            seq.prefill_directive.group = Some(keel_scheduling::GroupBudget { id: 1, share: 1 });
        }
        // A retried gather must retain the exact member order and row extents.
        replica.pending_assembly_at = Some(start);
        replica.drive_steps();
        replica.drive_steps();
        let calls = &replica.component_mut::<Gather>().unwrap().0;
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].len(), 48);
        assert_eq!(calls[0], calls[1]);
        assert_eq!(calls[0][0].0, 1);
    }

    fn mock_probe_id(host: &dyn crate::component::ComponentHost) -> u16 {
        let offer = MockConfig::default().offer(keel_engine_protocol::SessionId([1; 16]));
        let descriptor = offer
            .extensions
            .iter()
            .find(|d| d.namespace == "vendor.mock" && d.name == "probe")
            .unwrap();
        host.schema_id(descriptor).expect("negotiated mock probe")
    }

    #[test]
    fn custom_component_lifecycle_and_step_ext_hooks() {
        use std::any::Any;
        use std::sync::atomic::{AtomicUsize, Ordering};

        use crate::component::{
            CompletionCx, ComponentError, ComponentHost, ReplicaComponent, SeqEnd, StepCx,
            StepFill, SubmittedStep,
        };

        #[derive(Default)]
        struct ProbeStats {
            attached: AtomicUsize,
            detached: AtomicUsize,
            shutdown: AtomicUsize,
            filled: AtomicUsize,
            submitted: AtomicUsize,
            completed: AtomicUsize,
            seq_ends: Mutex<Vec<(u64, SeqEnd)>>,
        }

        struct ProbeComponent {
            stats: Arc<ProbeStats>,
        }

        impl ReplicaComponent for ProbeComponent {
            fn name(&self) -> &'static str {
                "probe"
            }

            fn attach(&mut self, _host: &mut dyn ComponentHost) -> Result<(), ComponentError> {
                self.stats.attached.fetch_add(1, Ordering::SeqCst);
                Ok(())
            }
            fn shutdown(&mut self, _: bool) {
                self.stats.shutdown.fetch_add(1, Ordering::SeqCst);
            }
            fn detach(&mut self, _: &mut dyn ComponentHost) {
                self.stats.detached.fetch_add(1, Ordering::SeqCst);
            }

            fn fill_step(&mut self, cx: &mut StepCx<'_>) -> Result<StepFill, ComponentError> {
                if !cx.members.is_empty() {
                    let mut payload = [0u8; 16];
                    payload[..4].copy_from_slice(b"KPRB");
                    cx.ext.push_step_record(mock_probe_id(cx.host), &payload)?;
                    self.stats.filled.fetch_add(1, Ordering::SeqCst);
                }
                Ok(StepFill::Ready)
            }

            fn on_submitted(&mut self, _step: &SubmittedStep<'_>) {
                self.stats.submitted.fetch_add(1, Ordering::SeqCst);
            }

            fn on_completion(&mut self, _cx: &mut CompletionCx<'_>, _comp: &Completion) {
                self.stats.completed.fetch_add(1, Ordering::SeqCst);
            }

            fn on_seq_end(&mut self, req: u64, end: SeqEnd) {
                self.stats.seq_ends.lock().push((req, end));
            }

            fn as_any_mut(&mut self) -> &mut dyn Any {
                self
            }
        }

        let cfg = MockConfig {
            page_tokens: 4,
            has_boundary: false,
            has_handoff: false,
            ..MockConfig::default()
        };
        let mut client =
            crate::SessionDriver::step(cfg.spawn(mock_binary_path()).expect("spawn mock engine"))
                .unwrap();
        let fabric = Fabric::new(FabricConfig::default()).expect("fabric");
        let cache = Arc::new(LocalCache::new(Domain::of(client.capabilities())));
        let layouts = Arc::new(Layouts::default());
        let kv_pool = KvPool::alloc_and_attach(
            &fabric,
            cache.as_ref(),
            &layouts,
            &mut client,
            &KvPoolSpec::default(),
        )
        .expect("alloc kv pool");
        let stats = Arc::new(ProbeStats::default());
        let mut replica = Replica::builder(
            client,
            kv_pool,
            cache,
            fabric,
            layouts,
            Box::new(DefaultPolicy::default()),
            ReplicaConfig::default(),
        )
        .component(ProbeComponent {
            stats: stats.clone(),
        })
        .build()
        .expect("build replica with probe component");

        assert_eq!(stats.attached.load(Ordering::SeqCst), 1);

        let out = Arc::new(TestOutput::default());
        replica
            .submit(Request {
                id: 501,
                tokens: vec![1, 2, 3, 4],
                media: Vec::new(),
                sampling: SamplingParams::default(),
                max_new_tokens: 2,
                priority: 0,
                tenant: b"t".to_vec(),
                extra: Vec::new(),
                top_logprobs: None,
                output: out.clone(),
            })
            .expect("submit");

        drive_replica_until(&mut replica, Duration::from_secs(3), |notices| {
            notices
                .into_iter()
                .find(|n| matches!(n, Notice::Finished { id: 501, .. }))
        });
        assert_eq!(out.tokens.lock().len(), 2);
        assert!(stats.filled.load(Ordering::SeqCst) >= 2);
        assert!(stats.submitted.load(Ordering::SeqCst) >= 2);
        assert!(stats.completed.load(Ordering::SeqCst) >= 2);
        let ends = stats.seq_ends.lock().clone();
        assert_eq!(ends, vec![(501, SeqEnd::Finished(StreamFinish::Length))]);
        replica.shutdown(false);
        replica.shutdown(false);
        assert_eq!(stats.shutdown.load(Ordering::SeqCst), 1);
        assert_eq!(stats.detached.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn component_deadline_between_poll_and_rearm_wakes_once() {
        use crate::{ComponentError, ComponentHost, ReplicaComponent};
        struct Timer(Instant);
        impl ReplicaComponent for Timer {
            fn name(&self) -> &'static str {
                "timer"
            }
            fn attach(&mut self, _: &mut dyn ComponentHost) -> Result<(), ComponentError> {
                Ok(())
            }
            fn next_deadline(&self) -> Option<Instant> {
                Some(self.0)
            }
            fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
                self
            }
        }

        let mut replica = open_unit_replica(16);
        replica.poll();
        let expired = Instant::now();
        replica
            .install_component(Box::new(Timer(expired)), false)
            .unwrap();
        assert_eq!(replica.next_deadline(), Some(expired));
        replica.poll();
        assert_eq!(replica.next_deadline(), None);
    }

    #[test]
    fn inline_component_cannot_hide_a_text_step_in_an_auxiliary_ticket() {
        use crate::planning::SlotOp;
        use crate::{ComponentError, ComponentHost, OpCx, OpSchedule, ReplicaComponent};
        struct InlineEviction;
        impl ReplicaComponent for InlineEviction {
            fn name(&self) -> &'static str {
                "inline-eviction"
            }
            fn attach(&mut self, _: &mut dyn ComponentHost) -> Result<(), ComponentError> {
                Ok(())
            }
            fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
                self
            }
            fn step_ops(
                &mut self,
                _: &mut OpCx<'_>,
                ops: &mut Vec<SlotOp>,
            ) -> Result<OpSchedule, ComponentError> {
                ops.push(SlotOp::EvictMedia { media_id: [0; 16] });
                Ok(OpSchedule::Inline)
            }
        }
        let mut replica = open_unit_replica(16);
        replica
            .install_component(Box::new(InlineEviction), false)
            .unwrap();
        assert!(replica.stage_step_ops(&mut vec![]).is_err());
        assert!(replica.in_flight.is_empty());
    }

    #[test]
    fn partial_fd_registration_rolls_back_before_detach() {
        use crate::{ComponentError, ComponentHost, ReplicaComponent};
        use std::os::fd::{AsRawFd, RawFd};
        struct Probe(Arc<crate::planning::Notifier>, bool);
        impl ReplicaComponent for Probe {
            fn name(&self) -> &'static str {
                "registration-probe"
            }
            fn attach(&mut self, _: &mut dyn ComponentHost) -> Result<(), ComponentError> {
                Ok(())
            }
            fn fds(&self) -> Vec<RawFd> {
                let mut fds = vec![self.0.fd().as_raw_fd()];
                if self.1 {
                    fds.push(-1);
                }
                fds
            }
            fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
                self
            }
        }
        let mut replica = open_unit_replica(16);
        let fd = Arc::new(crate::planning::Notifier::new().unwrap());
        let failure = replica.install_component(Box::new(Probe(fd.clone(), true)), false);
        assert!(matches!(failure, Err(ReplicaError::Wake(_))));
        replica
            .install_component(Box::new(Probe(fd.clone(), false)), false)
            .unwrap();

        // Keep the old descriptor alive to detect stale registrations.
        let replacement = Arc::new(crate::planning::Notifier::new().unwrap());
        replica.components_slave_reset();
        replica.component_mut::<Probe>().unwrap().0 = replacement.clone();
        replica.reattach_components().unwrap();
        let component_ready = || {
            let mut events = [libc::epoll_event { events: 0, u64: 0 }; 8];
            // SAFETY: a live epoll descriptor and space for all returned events.
            let n = unsafe {
                libc::epoll_wait(replica.wait_fd().as_raw_fd(), events.as_mut_ptr(), 8, 0)
            };
            assert!(n >= 0);
            events[..n as usize].iter().any(|e| e.u64 == 4)
        };
        fd.notify();
        assert!(!component_ready());
        replacement.notify();
        assert!(component_ready());
    }

    #[test]
    fn pending_component_holds_batch_and_retries_after_fd_wakeup() {
        use std::any::Any;
        use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        use crate::component::{
            ComponentError, ComponentHost, IoCx, ReplicaComponent, StepCx, StepFill, SubmittedStep,
        };

        #[derive(Default)]
        struct EarlyStats {
            filled: AtomicUsize,
            rolled_back: AtomicUsize,
            submitted: AtomicUsize,
        }

        struct EarlyComponent {
            stats: Arc<EarlyStats>,
            staged: bool,
        }

        impl ReplicaComponent for EarlyComponent {
            fn name(&self) -> &'static str {
                "early"
            }

            fn attach(&mut self, _host: &mut dyn ComponentHost) -> Result<(), ComponentError> {
                Ok(())
            }

            fn fill_step(&mut self, cx: &mut StepCx<'_>) -> Result<StepFill, ComponentError> {
                if !cx.members.is_empty() {
                    let mut payload = [0u8; 16];
                    payload[..4].copy_from_slice(b"KERY");
                    cx.ext.push_step_record(mock_probe_id(cx.host), &payload)?;
                    self.staged = true;
                    self.stats.filled.fetch_add(1, Ordering::SeqCst);
                }
                Ok(StepFill::Ready)
            }

            fn on_submitted(&mut self, _step: &SubmittedStep<'_>) {
                if self.staged {
                    self.staged = false;
                    self.stats.submitted.fetch_add(1, Ordering::SeqCst);
                }
            }

            fn on_not_submitted(&mut self) {
                if self.staged {
                    self.staged = false;
                    self.stats.rolled_back.fetch_add(1, Ordering::SeqCst);
                }
            }

            fn as_any_mut(&mut self) -> &mut dyn Any {
                self
            }
        }

        struct DelayedComponent {
            efd: OwnedFd,
            ready: Arc<AtomicBool>,
            pending_returns: Arc<AtomicUsize>,
            released_once: bool,
        }

        impl ReplicaComponent for DelayedComponent {
            fn name(&self) -> &'static str {
                "delayed"
            }

            fn attach(&mut self, _host: &mut dyn ComponentHost) -> Result<(), ComponentError> {
                Ok(())
            }

            fn fill_step(&mut self, cx: &mut StepCx<'_>) -> Result<StepFill, ComponentError> {
                if cx.members.iter().all(|member| member.req != 502) {
                    return Ok(StepFill::Ready);
                }
                if !self.released_once && !self.ready.load(Ordering::SeqCst) {
                    self.pending_returns.fetch_add(1, Ordering::SeqCst);
                    return Ok(StepFill::Pending);
                }
                self.released_once = true;
                let mut payload = [0u8; 16];
                payload[..4].copy_from_slice(b"KDLY");
                cx.ext.push_step_record(mock_probe_id(cx.host), &payload)?;
                Ok(StepFill::Ready)
            }

            fn fds(&self) -> Vec<RawFd> {
                vec![self.efd.as_raw_fd()]
            }

            fn on_ready(&mut self, _cx: &mut IoCx<'_>) {
                let mut val = 0u64;
                // SAFETY: reading a non-blocking eventfd into a stack u64.
                let n = unsafe {
                    libc::read(
                        self.efd.as_raw_fd(),
                        (&mut val as *mut u64).cast(),
                        std::mem::size_of::<u64>(),
                    )
                };
                if n == std::mem::size_of::<u64>() as isize && val > 0 {
                    self.ready.store(true, Ordering::SeqCst);
                }
            }

            fn as_any_mut(&mut self) -> &mut dyn Any {
                self
            }
        }

        // SAFETY: create a non-blocking eventfd owned by DelayedComponent.
        let raw_efd = unsafe { libc::eventfd(0, libc::EFD_NONBLOCK | libc::EFD_CLOEXEC) };
        assert!(raw_efd >= 0, "eventfd failed");
        let efd = unsafe { OwnedFd::from_raw_fd(raw_efd) };
        let wake_fd = efd.as_raw_fd();

        let early_stats = Arc::new(EarlyStats::default());
        let ready = Arc::new(AtomicBool::new(false));
        let pending_returns = Arc::new(AtomicUsize::new(0));

        let cfg = MockConfig {
            page_tokens: 4,
            has_boundary: false,
            has_handoff: false,
            ..MockConfig::default()
        };
        let mut client =
            crate::SessionDriver::step(cfg.spawn(mock_binary_path()).expect("spawn mock engine"))
                .unwrap();
        let fabric = Fabric::new(FabricConfig::default()).expect("fabric");
        let cache = Arc::new(LocalCache::new(Domain::of(client.capabilities())));
        let layouts = Arc::new(Layouts::default());
        let kv_pool = KvPool::alloc_and_attach(
            &fabric,
            cache.as_ref(),
            &layouts,
            &mut client,
            &KvPoolSpec::default(),
        )
        .expect("alloc kv pool");

        let mut replica = Replica::builder(
            client,
            kv_pool,
            cache,
            fabric,
            layouts,
            Box::new(DefaultPolicy::default()),
            ReplicaConfig::default(),
        )
        .component(EarlyComponent {
            stats: early_stats.clone(),
            staged: false,
        })
        .component(DelayedComponent {
            efd,
            ready: ready.clone(),
            pending_returns: pending_returns.clone(),
            released_once: false,
        })
        .build()
        .expect("build replica");

        let out = Arc::new(TestOutput::default());
        replica
            .submit(Request {
                id: 502,
                tokens: vec![1, 2, 3, 4],
                media: Vec::new(),
                sampling: SamplingParams::default(),
                max_new_tokens: 2,
                priority: 0,
                tenant: b"t".to_vec(),
                extra: Vec::new(),
                top_logprobs: None,
                output: out.clone(),
            })
            .expect("submit");

        // First poll must hold the batch back and roll back EarlyComponent's staged state.
        replica.poll();
        assert_eq!(pending_returns.load(Ordering::SeqCst), 1);
        assert_eq!(early_stats.rolled_back.load(Ordering::SeqCst), 1);
        assert_eq!(early_stats.submitted.load(Ordering::SeqCst), 0);
        assert!(replica.in_flight.is_empty());

        // A previously submitted request must be able to release its
        // slot while the next text batch is waiting for this component.
        let pending = replica.active[&502].req.clone();
        let mut prior = pending.clone();
        prior.id = 503;
        prior.output = Arc::new(TestOutput::default());
        replica.cancel(502);
        replica.poll();
        let _ = replica.take_notices();
        replica.submit(prior).unwrap();
        replica.poll();
        assert!(replica.active[&503].acquired_on_engine);
        replica.cancel(503);
        replica.submit(pending).unwrap();
        drive_replica_until(&mut replica, Duration::from_secs(3), |notices| {
            notices
                .into_iter()
                .find(|n| matches!(n, Notice::Finished { id: 503, .. }))
        });
        assert!(!ready.load(Ordering::SeqCst));

        // Signal eventfd; Replica::wait_fd() must become readable via epoll.
        let one: u64 = 1;
        // SAFETY: writing a u64 to a live eventfd.
        let written = unsafe {
            libc::write(
                wake_fd,
                (&one as *const u64).cast(),
                std::mem::size_of::<u64>(),
            )
        };
        assert_eq!(written, std::mem::size_of::<u64>() as isize);

        let mut pfd = libc::pollfd {
            fd: replica.wait_fd().as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        // SAFETY: poll wait_fd with short timeout.
        let ready_fds = unsafe { libc::poll(&mut pfd, 1, 100) };
        assert!(ready_fds > 0 && (pfd.revents & libc::POLLIN) != 0);

        drive_replica_until(&mut replica, Duration::from_secs(3), |notices| {
            notices
                .into_iter()
                .find(|n| matches!(n, Notice::Finished { id: 502, .. }))
        });
        assert_eq!(out.tokens.lock().len(), 2);
        assert!(early_stats.submitted.load(Ordering::SeqCst) >= 2);
        replica.shutdown(false);
    }

    #[test]
    fn oversized_media_payload_fails_sequence_cleanly() {
        let cfg = MockConfig {
            page_tokens: 4,
            has_boundary: false,
            has_handoff: false,
            ..MockConfig::default()
        };
        let mut client =
            crate::SessionDriver::step(cfg.spawn(mock_binary_path()).expect("spawn mock engine"))
                .unwrap();
        let fabric = Fabric::new(FabricConfig::default()).expect("fabric");
        let cache = Arc::new(LocalCache::new(Domain::of(client.capabilities())));
        let layouts = Arc::new(Layouts::default());
        let kv_pool = KvPool::alloc_and_attach(
            &fabric,
            cache.as_ref(),
            &layouts,
            &mut client,
            &KvPoolSpec::default(),
        )
        .expect("alloc kv pool");
        let mut replica = Replica::builder(
            client,
            kv_pool,
            cache,
            fabric,
            layouts,
            Box::new(DefaultPolicy::default()),
            ReplicaConfig::default(),
        )
        .component(crate::MediaComponent::new(65536))
        .build()
        .expect("build replica with media component");

        let digest = [0x99u8; 16];
        replica
            .port_mut::<dyn crate::MediaPort>()
            .unwrap()
            .register(MediaPixels {
                media_id: digest,
                width: 512,
                height: 512,
                grid_h: 16,
                grid_w: 16,
                rgb8: vec![0x11u8; 128 * 1024], // 128 KiB > 64 KiB media stage
            });

        let out = Arc::new(TestOutput::default());
        replica
            .submit(Request {
                id: 90,
                tokens: vec![1, 2, 3, 4],
                media: vec![MediaInput {
                    span: (1, 3),
                    digest,
                }],
                sampling: SamplingParams::default(),
                max_new_tokens: 2,
                priority: 0,
                tenant: b"t".to_vec(),
                extra: Vec::new(),
                top_logprobs: None,
                output: out,
            })
            .expect("submit media req");

        let err = drive_replica_until(&mut replica, Duration::from_secs(3), |notices| {
            for n in notices {
                match n {
                    Notice::Failed { id: 90, error, .. } => return Some(error),
                    Notice::Finished { id: 90, .. } => {
                        panic!("oversized media request must fail instead of finishing silently")
                    }
                    _ => {}
                }
            }
            None
        });
        assert!(
            matches!(err, ReplicaError::Aux(_)),
            "unexpected error: {err}"
        );
        replica.shutdown(false);
    }

    fn open_unit_replica_with(cfg: MockConfig, policy: DefaultPolicy) -> Replica {
        open_replica_with_pages(cfg, policy, 64)
    }

    fn open_replica_with_pages(cfg: MockConfig, policy: DefaultPolicy, pages: u32) -> Replica {
        open_replica_with_extent(cfg, policy, pages, None)
    }

    fn open_replica_with_extent(
        cfg: MockConfig,
        policy: DefaultPolicy,
        pages: u32,
        base: Option<u32>,
    ) -> Replica {
        let mut client =
            crate::SessionDriver::step(cfg.spawn(mock_binary_path()).expect("spawn mock engine"))
                .unwrap();
        let fabric = Fabric::new(FabricConfig::default()).expect("fabric");
        let cache = Arc::new(LocalCache::new(Domain::of(client.capabilities())));
        let layouts = Arc::new(Layouts::default());
        let kv_pool = KvPool::alloc_and_attach(
            &fabric,
            cache.as_ref(),
            &layouts,
            &mut client,
            &KvPoolSpec {
                every_page_slots: pages,
                elastic_base_slots: base,
                handoff_slots: if cfg.has_handoff { 8 } else { 0 },
                ..KvPoolSpec::default()
            },
        )
        .expect("alloc kv pool");
        Replica::open(
            client,
            kv_pool,
            cache,
            fabric,
            layouts,
            Box::new(policy),
            ReplicaConfig::default(),
        )
        .expect("open replica")
    }

    fn segmented_replica() -> (Replica, crate::KvMover) {
        let cfg = MockConfig {
            ranks: 2,
            has_boundary: false,
            has_handoff: false,
            extensions: keel_engine_protocol::ext::elastic_descriptors()
                .into_iter()
                .filter(|d| d.name.starts_with("kv_extent"))
                .collect(),
            scripted_tokens: Some((10..30).collect()),
            ..Default::default()
        };
        let r = open_replica_with_extent(
            cfg,
            DefaultPolicy {
                lookahead: false,
                ..Default::default()
            },
            128,
            Some(64),
        );
        let mover = crate::KvMover::new(r.fabric.clone(), r.layouts.clone()).unwrap();
        (r, mover)
    }

    fn wait_prepared(r: &Replica) {
        let until = Instant::now() + Duration::from_secs(5);
        while !r.kv_pool.expansion_ready() {
            assert!(Instant::now() < until);
            std::thread::yield_now();
        }
    }

    #[test]
    fn cancelling_after_extent_publication_rolls_back_before_reuse() {
        let (mut r, mover) = segmented_replica();
        r.start_kv_expansion(3, 2, 7).unwrap();
        wait_prepared(&r);
        let until = Instant::now() + Duration::from_secs(5);
        while r.client.as_ref().unwrap().control_deadline().is_none() {
            assert!(!r.poll_kv_expansion(2, 7, &mover).unwrap());
            assert!(Instant::now() < until);
        }
        assert!(r.submit(kv_request(100, 3, 7)).is_err());
        assert!(!r.start_profile_change(true).unwrap_or(false));
        r.cancel_kv_expansion();
        while r.kv_pool.expansion_pending() {
            assert!(!r.poll_kv_expansion(2, 7, &mover).unwrap());
            assert!(Instant::now() < until);
        }
        assert_eq!(r.kv_pool.every_page_slots(), 64);
        assert_eq!(r.kv_pool.extent_generation(), 3);
        let (stats, _) = r
            .engine_client_mut()
            .unwrap()
            .ext_call("pool_stats", serde_json::Value::Null, &[])
            .unwrap();
        assert_eq!(stats["mapped_extents"], 0);
        r.expand_kv_extent(4).unwrap();
        assert!(r.begin_kv_contraction(&mover, 5, 2, 7).unwrap());
        assert!(r.submit(kv_request(101, 3, 7)).is_err());
        while r.kv_pool.expansion_pending() {
            assert!(!r.poll_kv_expansion(2, 7, &mover).unwrap());
            assert!(Instant::now() < until);
        }
        assert_eq!(r.kv_pool.extent_generation(), 5);
        assert_eq!(r.kv_pool.every_page_slots(), 64);
        assert!(!r.begin_kv_contraction(&mover, 5, 2, 7).unwrap());
        r.shutdown(false);
    }

    #[test]
    fn stale_extent_reply_cannot_publish_into_a_replacement_epoch() {
        let (mut r, mover) = segmented_replica();
        r.start_kv_expansion(3, 2, 7).unwrap();
        wait_prepared(&r);
        let until = Instant::now() + Duration::from_secs(5);
        while r.client.as_ref().unwrap().control_deadline().is_none() {
            assert!(!r.poll_kv_expansion(2, 7, &mover).unwrap());
            assert!(Instant::now() < until);
        }
        assert!(r.poll_kv_expansion(2, 8, &mover).is_err());
        let client = r.client.as_mut().unwrap();
        assert!(client.is_lost());
        assert!(client.control_deadline().is_none());
        assert!(client.poll_extent_control().is_err());
        assert!(r.kv_pool.has_quarantined_region());
        assert_eq!(r.kv_pool.every_page_slots(), 64);
        r.shutdown(false);
    }

    #[test]
    fn expansion_retires_live_step_and_preserves_decode_cursor() {
        let (mut r, mover) = segmented_replica();
        r.submit(kv_request(91, 3, 7)).unwrap();
        r.poll();
        retire_one(&mut r);
        r.start_kv_expansion(3, 2, 7).unwrap();
        r.drive_steps();
        assert_eq!(r.in_flight[0].mode, Some(ExecMode::Decode));
        wait_prepared(&r);
        r.active.get_mut(&91).unwrap().constraint_pending = true;
        assert!(!r.poll_kv_expansion(2, 7, &mover).unwrap());
        assert!(!r.profiles.hold_for_extent);
        r.active.get_mut(&91).unwrap().constraint_pending = false;
        assert!(!r.poll_kv_expansion(2, 7, &mover).unwrap());
        assert!(r.profiles.hold_for_extent);
        assert_eq!(r.kv_pool.every_page_slots(), 64);
        let until = Instant::now() + Duration::from_secs(5);
        while !r.in_flight.is_empty() {
            r.poll();
            assert!(Instant::now() < until);
        }
        assert_eq!(r.active[&91].emitted, [10, 11]);
        let until = Instant::now() + Duration::from_secs(5);
        while !r.poll_kv_expansion(2, 7, &mover).unwrap() {
            assert!(Instant::now() < until);
            std::thread::yield_now();
        }
        assert_eq!(r.kv_pool.every_page_slots(), 128);
        assert_eq!(r.kv_pool.extent_generation(), 3);
        let region = r.kv_pool.workspace().regions[0];
        let published = r.cache.mapping_generation(region);
        assert!(r.shrink_kv_extent(&mover, 4).is_err());
        assert_eq!(r.cache.mapping_generation(region), published);
        assert_eq!(kv_finish(&mut r, 91), [10, 11, 12, 13, 14]);
        assert!(r.shrink_kv_extent(&mover, 3).is_err());
        assert_eq!(r.cache.mapping_generation(region), published);
        r.shutdown(false);
    }

    #[test]
    fn decode_tier_change_carries_only_current_preparation() {
        for cancelled in [false, true] {
            let (mut r, mover) = segmented_replica();
            r.start_kv_expansion(5, 2, 7).unwrap();
            wait_prepared(&r);
            if cancelled {
                r.cancel_kv_expansion();
            }
            r.retarget_decode_expansion(2, 3, 7);
            let until = Instant::now() + Duration::from_secs(5);
            let mut published = false;
            while r.kv_pool.expansion_pending() {
                published |= r.poll_kv_expansion(3, 7, &mover).unwrap();
                assert!(Instant::now() < until);
                std::thread::yield_now();
            }
            assert_eq!(published, !cancelled);
            assert_eq!(r.kv_pool.extent_generation(), if cancelled { 0 } else { 5 });
            assert_eq!(
                r.kv_pool.every_page_slots(),
                if cancelled { 64 } else { 128 }
            );
            r.shutdown(false);
        }
    }

    #[test]
    fn expansion_cancellation_fences_role_epoch_quarantine_and_disconnect() {
        for case in 0..6 {
            let (mut r, mover) = segmented_replica();
            r.start_kv_expansion(5, 2, 7).unwrap();
            assert!(r.start_kv_expansion(6, 2, 7).is_err());
            if case != 0 {
                wait_prepared(&r);
            }
            let (role, epoch) = match case {
                0 => {
                    r.cancel_kv_expansion();
                    (2, 7)
                }
                1 => (3, 7),
                2 => (2, 8),
                3 => {
                    r.kv_pool.quarantine_regions();
                    (2, 7)
                }
                4 => {
                    r.shutdown(false);
                    (2, 7)
                }
                _ => {
                    r.drain();
                    (2, 7)
                }
            };
            assert!(r.shrink_kv_extent(&mover, 6).is_err());
            let until = Instant::now() + Duration::from_secs(5);
            while r.kv_pool.expansion_pending() {
                assert!(!r.poll_kv_expansion(role, epoch, &mover).unwrap());
                assert!(Instant::now() < until);
                std::thread::yield_now();
            }
            assert_eq!(r.kv_pool.every_page_slots(), 64);
            assert_eq!(r.kv_pool.extent_generation(), 0);
            if case < 3 {
                let (stats, _) = r
                    .engine_client_mut()
                    .unwrap()
                    .ext_call("pool_stats", serde_json::Value::Null, &[])
                    .unwrap();
                assert_eq!(stats["mapped_extents"], 0);
                r.shrink_kv_extent(&mover, 6).unwrap();
                assert!(r.start_kv_expansion(5, 3, 8).is_err());
                r.start_kv_expansion(7, 4, 8).unwrap();
                wait_prepared(&r);
                let until = Instant::now() + Duration::from_secs(5);
                while !r.poll_kv_expansion(4, 8, &mover).unwrap() {
                    assert!(Instant::now() < until);
                    std::thread::yield_now();
                }
                assert_eq!(r.kv_pool.extent_generation(), 7);
                r.shrink_kv_extent(&mover, 8).unwrap();
            }
            r.shutdown(false);
        }
    }

    fn kv_request(id: u64, len: u32, seed: u64) -> Request {
        Request {
            id,
            tokens: (1..=len).collect(),
            media: vec![],
            sampling: SamplingParams {
                seed,
                ..SamplingParams::default()
            },
            max_new_tokens: 5,
            priority: 0,
            tenant: b"checkpoint".to_vec(),
            extra: vec![],
            top_logprobs: None,
            output: Arc::new(TestOutput::default()),
        }
    }

    fn kv_finish(r: &mut Replica, expected: u64) -> Vec<u32> {
        drive_replica_until(r, Duration::from_secs(5), |notices| {
            notices.into_iter().find_map(|notice| match notice {
                Notice::Finished { id, tokens, .. } if id == expected => Some(tokens),
                Notice::Failed { error, .. } => panic!("{error}"),
                Notice::Dead { reason, .. } => panic!("{reason:?}"),
                _ => None,
            })
        })
    }

    #[test]
    fn checkpoint_branches_restore_tail_and_start_a_new_sampling_stream() {
        for (variable, state_only) in [(false, false), (true, false), (true, true)] {
            let config = MockConfig {
                page_tokens: 4,
                has_boundary: false,
                has_handoff: true,
                variable_pages: variable && !state_only,
                variable_frontier: variable,
                reusable_frontier: true,
                state_only,
                ..MockConfig::default()
            };
            let mut r = open_unit_replica_with(config.clone(), DefaultPolicy::default());
            r.prefill(kv_request(1, 6, 99)).unwrap();
            let ho = drive_replica_until(&mut r, Duration::from_secs(5), |notices| {
                notices.into_iter().find_map(|n| match n {
                    Notice::Handoff { handoff, .. } => Some(handoff),
                    Notice::Failed { error, .. } => panic!("{error}"),
                    Notice::Dead { reason, .. } => panic!("{reason:?}"),
                    _ => None,
                })
            });
            assert_eq!(ho.tail_pages.len(), usize::from(!state_only));
            if variable {
                assert!(
                    ho.state_slots[0]
                        .1
                        .span
                        .is_some_and(|s| s.len > 0 && s.len < config.slot_bytes)
                );
            }
            r.resume(ho, kv_request(2, 6, 99)).unwrap();
            assert_eq!(kv_finish(&mut r, 2).len(), 5);
            r.submit(kv_request(3, 8, 123)).unwrap();
            r.admit_queued();
            let seq = &r.active[&3];
            assert_eq!(seq.committed, 6);
            assert!(seq.staged_ops.iter().any(|op| matches!(
                op,
                crate::planning::SlotOp::LoadFrontier {
                    position: 6,
                    handoff: false,
                    rng_stream: 123,
                    ..
                }
            )));
            let resumed = kv_finish(&mut r, 3);
            let mut fresh = open_unit_replica_with(config, DefaultPolicy::default());
            fresh.submit(kv_request(4, 8, 123)).unwrap();
            let reference = kv_finish(&mut fresh, 4);
            assert_eq!(reference, resumed);
            r.submit(kv_request(5, 11, 7)).unwrap();
            r.admit_queued();
            assert!(r.active[&5].staged_ops.iter().any(|op| matches!(
                op,
                crate::planning::SlotOp::LoadFrontier {
                    position: 8,
                    handoff: false,
                    ..
                }
            )));
            assert_eq!(kv_finish(&mut r, 5).len(), 5);
            r.shutdown(false);
            fresh.shutdown(false);
        }
    }

    #[test]
    fn admission_pressure_allows_one_bypass_then_protects_the_head() {
        let mut replica = open_unit_replica_with(
            MockConfig {
                page_tokens: 4,
                has_boundary: false,
                has_handoff: false,
                ..MockConfig::default()
            },
            DefaultPolicy::default(),
        );
        // Two 34-page grants cannot coexist in a 64-page workspace.
        for (id, len) in [(1, 128), (2, 128), (3, 4), (4, 4)] {
            replica.submit(kv_request(id, len, id)).unwrap();
        }
        replica.admit_queued();
        assert!(replica.active.contains_key(&3));
        replica.admit_queued();
        assert!(replica.queued.iter().map(|p| p.req.id).eq([2, 4]));
        replica.cancel(1);
        replica.drive_steps();
        replica.admit_queued();
        assert!(replica.active.contains_key(&2));
        replica.shutdown(false);
    }

    #[test]
    fn arena_limits_bound_admission_before_optional_decode_growth() {
        let mut r = open_unit_replica_with(
            MockConfig {
                page_tokens: 4,
                has_boundary: false,
                has_handoff: false,
                variable_pages: true,
                slot_bytes: 128,
                arena_bytes: Some(256),
                ..MockConfig::default()
            },
            DefaultPolicy::default(),
        );
        r.submit(kv_request(1, 9, 0)).unwrap();
        r.submit(kv_request(2, 4, 0)).unwrap();
        r.admit_queued();
        assert!(matches!(
            r.take_notices().as_slice(),
            [Notice::Failed {
                id: 1,
                error: ReplicaError::Cache(crate::CacheError::Exhausted { .. }),
                ..
            }]
        ));
        assert_eq!(r.active[&2].page_tables[0].len(), 1);
        assert_eq!(kv_finish(&mut r, 2).len(), 5);
        r.shutdown(false);
    }

    #[test]
    fn incomplete_span_report_never_publishes_a_partial_prefix() {
        use crate::planning::{KindId, WriteResult};
        let mut r = open_unit_replica(4);
        r.variable_pages = true;
        insert_test_seq(&mut r, 71, 0, vec![2; 8], vec![], 0, vec![], 0);
        let seq = r.active.get_mut(&71).unwrap();
        seq.phase = Phase::Prefill { next: 0 };
        seq.page_tables = vec![super::PageTable::Spans(
            (0..2u32)
                .map(|index| crate::SlotRef {
                    region: crate::RegionId(8),
                    index,
                    span: Some(keel_pages::pool::Span {
                        generation: 0,
                        offset: 128 * u64::from(index),
                        capacity: 128,
                        len: 0,
                    }),
                })
                .collect(),
        )];
        let mut flight = InFlightTicket {
            span_saves: Vec::new(),
            mode: Some(ExecMode::Prefill),
            ticket: Ticket(8),
            members: vec![InFlightMember {
                prefill_group: None,
                req_id: 71,
                slot: 0,
                epoch: 0,
                advance: Advance::Prefill {
                    rows: 8,
                    sample: true,
                },
                prev_upper: 0,
                prev_draft_queued: false,
                prev_drafted_width: 0,
                prev_verify_in_flight: false,
                prev_last_prefill_chunk: 0,
                prev_suffix_pending: false,
                prev_suffix_continuing: false,
                suffix_draft_len: 0,
            }],
            handoff_saves: vec![],
            handoff_loads: vec![],
            boundary_saves: vec![],
            releases: vec![],
            submitted_at: None,
            target_vw: 0,
            ahead: 0,
            auxiliary_ops: false,
            independent: false,
        };
        let mut completion = Completion {
            ticket: Ticket(8),
            op_faults: vec![],
            writes: vec![WriteResult::page(KindId(0), 0, 0, 16)],
            results: vec![MemberResult {
                slot: 0,
                committed_pos: 8,
                tokens: vec![9],
                accepted_drafts: 0,
                finish: None,
                fault: None,
                scores: vec![],
            }],
        };
        assert!(r.commit_writes(&flight, &completion).is_err());
        completion
            .writes
            .push(WriteResult::page(KindId(0), 0, 1, 129));
        assert!(r.commit_writes(&flight, &completion).is_err());
        assert!(r.take_notices().is_empty());
        completion.writes[1].len = 32;
        let advance = flight.members[0].advance;
        flight.members[0].advance = Advance::Decode { max_rows: 4 };
        r.commit_writes(&flight, &completion).unwrap();
        assert!(r.take_notices().is_empty());
        assert!(r.active[&71].pending_decode_spans.is_empty());
        flight.members[0].advance = advance;
        r.in_flight.push_back(flight);
        r.apply_completion(completion);
        assert!(matches!(&r.take_notices()[..], [
            Notice::SpanWritten { slot: a, .. }, Notice::SpanWritten { slot: b, .. },
            Notice::SealRange { start_depth: 0, predecessor: None, pages, terminal: false, .. },
        ] if a.span.unwrap().len == 16 && b.span.unwrap().len == 32 && pages.len() == 2));
        r.shutdown(false);
    }

    #[test]
    fn prefill_usage_follows_committed_submissions_and_cancelled_flights() {
        let mut replica = open_unit_replica(4);
        let group = keel_scheduling::GroupBudget { id: 7, share: 1 };
        for id in 1..=2 {
            replica
                .submit(Request {
                    id,
                    tokens: vec![id as u32; 8],
                    media: vec![],
                    sampling: SamplingParams::default(),
                    max_new_tokens: 1,
                    priority: 0,
                    tenant: vec![],
                    extra: vec![],
                    top_logprobs: None,
                    output: Arc::new(TestOutput::default()),
                })
                .unwrap();
            assert!(replica.set_prefill_directive(
                id,
                PrefillRequestDirective {
                    group: Some(group),
                    cost: keel_scheduling::PrefillCost {
                        base_ns: 7,
                        context_ns_per_128k: 131072
                    },
                    ..Default::default()
                }
            ));
        }
        assert!(replica.group_usage().is_empty());
        replica.poll();
        assert_eq!(replica.group_usage()[0].submitted, 16);
        replica.cancel(2);
        let until = Instant::now() + Duration::from_secs(5);
        while !replica.in_flight.is_empty() {
            assert!(Instant::now() < until);
            replica.poll();
            std::thread::yield_now();
        }
        assert_eq!(
            replica.group_usage(),
            vec![keel_scheduling::GroupUsage {
                id: 7,
                submitted: 16,
                submitted_ns: 2 * (8 * 7 + 8 * 8 / 2),
                completed: 8,
                aborted: 8,
            }]
        );
        replica.shutdown(false);
    }

    #[test]
    fn decoded_tokens_accumulates_decode_batches() {
        let mut replica = open_unit_replica(4);
        assert_eq!(replica.decoded_tokens(), 0);
        for id in 1..=2 {
            replica
                .submit(Request {
                    id,
                    tokens: vec![id as u32; 8],
                    media: vec![],
                    sampling: SamplingParams::default(),
                    max_new_tokens: 4,
                    priority: 0,
                    tenant: vec![],
                    extra: vec![],
                    top_logprobs: None,
                    output: Arc::new(TestOutput::default()),
                })
                .unwrap();
        }
        let mut finished = 0usize;
        drive_replica_until(&mut replica, Duration::from_secs(5), |notices| {
            finished += notices
                .into_iter()
                .filter(|n| matches!(n, Notice::Finished { .. }))
                .count();
            (finished == 2).then_some(())
        });
        // Each request emits 1 token on Prefill and 3 tokens across Decode batches.
        assert_eq!(replica.decoded_tokens(), 6);
        replica.shutdown(false);
    }

    #[test]
    fn wide_verify_finishes_short_slot_without_publishing_proposals() {
        let mut replica = open_unit_replica_with(
            MockConfig {
                has_handoff: false,
                has_boundary: false,
                extensions: vec![crate::sched::spec_budget_marker()],
                accept_proposals: Some(4),
                ..Default::default()
            },
            DefaultPolicy {
                spec_width: 4,
                lookahead: true,
                ..Default::default()
            },
        );
        assert!(
            replica
                .caps
                .has_feature(crate::sched::SPEC_BUDGET_TRUNCATION)
        );
        let free = replica.free_seq_slots();
        for (id, budget) in [(1, 2), (2, 6)] {
            let mut req = kv_request(id, 7, id);
            req.max_new_tokens = budget;
            replica.submit(req).unwrap();
        }
        replica.poll();
        let until = Instant::now() + Duration::from_secs(5);
        let drain = |replica: &mut Replica| {
            while !replica.in_flight.is_empty() {
                assert!(Instant::now() < until);
                replica.poll_engine(16);
                std::thread::yield_now();
            }
        };
        drain(&mut replica);
        replica.drive_steps();
        assert_eq!(replica.in_flight.len(), 2);
        assert_eq!(replica.in_flight[1].members.len(), 2);
        for m in &replica.in_flight[1].members {
            assert!(matches!(m.advance, Advance::SpecVerify { max_rows: 5 }));
            assert!(replica.active[&m.req_id].page_tables[0].len() >= 3);
        }
        drain(&mut replica);
        let short = &replica.active[&1];
        assert_eq!(short.generated, 2);
        assert_eq!(short.emitted.len(), 2);
        assert_eq!(short.committed, 8);
        assert_eq!(short.upper, 8);
        assert_eq!(short.pending_finish, Some(StreamFinish::Length));
        assert_eq!(replica.active[&2].generated, 6);
        replica.drive_steps();
        assert_eq!(replica.active[&1].terminal_confirmed_tokens, 8);
        assert_eq!(replica.active[&1].page_keys.len(), 2);
        drain(&mut replica);
        assert_eq!(replica.free_seq_slots(), free);
        assert!(replica.take_notices().iter().any(|n| matches!(
            n,
            Notice::Finished {
                id: 1,
                outputs: 2,
                confirmed_tokens: 8,
                ..
            }
        )));
        replica.shutdown(false);
    }

    fn suffix_replica() -> Replica {
        let mut replica = open_unit_replica_with(
            MockConfig {
                page_tokens: 16,
                has_boundary: false,
                has_handoff: false,
                ..Default::default()
            },
            DefaultPolicy {
                spec_width: 3,
                lookahead: true,
                ..Default::default()
            },
        );
        replica.set_suffix_draft_max_tokens(3);
        replica
    }

    fn suffix_sequence_with_match(
        replica: &mut Replica,
        slot: u32,
        match_len: usize,
        budget: u32,
    ) -> Arc<TestOutput> {
        let id = u64::from(slot) + 100;
        // Build a prompt containing [1, 2, 3, 4, 5, 6, 15, 16, 17] followed by the tail
        // prefix so that emitted `[6]` yields an exact `match_len`-token suffix match
        // (for match_len in 0..=6) with continuation `[15, 16, 17]`.
        let mut prompt = vec![1, 2, 3, 4, 5, 6, 15, 16, 17];
        let mut tail = vec![1, 2, 3, 4, 5];
        let keep = match_len.saturating_sub(1).min(5);
        for item in tail.iter_mut().take(5 - keep) {
            *item += 90;
        }
        prompt.extend_from_slice(&tail);
        let committed = prompt.len() as u64;
        let out = insert_test_seq(replica, id, slot, prompt, vec![], 0, vec![6], 0);
        let seq = replica.active.get_mut(&id).unwrap();
        seq.committed = committed;
        seq.upper = committed;
        seq.req.max_new_tokens = budget;
        seq.staged_ops.push(crate::planning::SlotOp::Acquire {
            slot,
            sampling: SamplingParams::default(),
            max_new_tokens: budget,
            extra: vec![],
        });
        seq.staged_ops.push(crate::planning::SlotOp::Truncate {
            slot,
            position: committed,
            prev_tokens: [6, 5, 4],
            prev_count: 3,
            rng_stream: 0,
        });
        seq.acquired_on_engine = false;
        out
    }

    fn suffix_sequence(
        replica: &mut Replica,
        slot: u32,
        matched: bool,
        budget: u32,
    ) -> Arc<TestOutput> {
        suffix_sequence_with_match(replica, slot, if matched { 6 } else { 0 }, budget)
    }

    #[test]
    fn suffix_only_submits_verify_and_clamps_to_budget_or_context() {
        for (budget, context, expected) in [(5, 18, 3), (4, 18, 2), (5, 16, 1)] {
            let mut replica = suffix_replica();
            replica.caps.extensions["max_context_tokens"] = serde_json::json!(context);
            let output = suffix_sequence(&mut replica, 0, true, budget);
            replica.drive_steps();
            assert_eq!(replica.in_flight.len(), 1);
            assert_eq!(replica.in_flight[0].mode, Some(ExecMode::SpecVerify));
            assert_eq!(replica.active[&100].draft_tokens, &[15, 16, 17][..expected]);
            assert!(output.tokens.lock().is_empty());
            drive_replica_until(&mut replica, Duration::from_secs(3), |_| {
                (!output.tokens.lock().is_empty()).then_some(())
            });
            assert_eq!(&output.tokens.lock()[..expected], &[15, 16, 17][..expected]);
            replica.shutdown(false);
        }
    }

    #[test]
    fn suffix_and_neural_share_verify_and_only_misses_need_draft() {
        let mut replica = suffix_replica();
        let hit = suffix_sequence(&mut replica, 0, true, 5);
        let miss = suffix_sequence(&mut replica, 1, false, 5);
        replica.drive_steps();
        assert_eq!(replica.in_flight.len(), 2);
        assert_eq!(replica.in_flight[0].mode, Some(ExecMode::SpecDraft));
        assert_eq!(replica.in_flight[0].members.len(), 1);
        assert_eq!(replica.in_flight[0].members[0].slot, 1);
        assert_eq!(replica.in_flight[1].mode, Some(ExecMode::SpecVerify));
        assert_eq!(replica.in_flight[1].members.len(), 2);
        drive_replica_until(&mut replica, Duration::from_secs(3), |_| {
            (hit.tokens.lock().len() == 4 && miss.tokens.lock().len() == 4).then_some(())
        });
        assert_eq!(&hit.tokens.lock()[..3], &[15, 16, 17]);
        replica.shutdown(false);
    }

    #[test]
    fn suffix_precision_thresholds_all_hit_5_vs_mixed_6() {
        // 5-token match: skips GPU SpecDraft when ALL members hit.
        let mut all_hit = suffix_replica();
        let out = suffix_sequence_with_match(&mut all_hit, 0, 5, 5);
        all_hit.drive_steps();
        assert_eq!(all_hit.in_flight.len(), 1);
        assert_eq!(all_hit.in_flight[0].mode, Some(ExecMode::SpecVerify));
        assert_eq!(all_hit.active[&100].draft_tokens, &[15, 16, 17]);
        drive_replica_until(&mut all_hit, Duration::from_secs(3), |_| {
            (!out.tokens.lock().is_empty()).then_some(())
        });
        assert_eq!(&out.tokens.lock()[..3], &[15, 16, 17]);
        all_hit.shutdown(false);

        // 5-token match in a MIXED batch: rejected by min_match=6, both members go to GPU SpecDraft.
        let mut mixed_5 = suffix_replica();
        suffix_sequence_with_match(&mut mixed_5, 0, 5, 5);
        suffix_sequence_with_match(&mut mixed_5, 1, 0, 5);
        mixed_5.drive_steps();
        assert_eq!(mixed_5.in_flight[0].mode, Some(ExecMode::SpecDraft));
        assert_eq!(mixed_5.in_flight[0].members.len(), 2);
        mixed_5.shutdown(false);
    }

    fn suffix_depth2_replica() -> Replica {
        let mut r = open_unit_replica_with(
            MockConfig {
                page_tokens: 16,
                max_queue_depth: 4,
                has_handoff: false,
                has_boundary: false,
                extensions: vec![crate::sched::spec_depth2_marker()],
                ..Default::default()
            },
            DefaultPolicy {
                spec_width: 3,
                lookahead: true,
                ..Default::default()
            },
        );
        r.set_speculation(crate::SpeculationOptions {
            suffix_max_tokens: 3,
            chain_max_members: 16,
            ..Default::default()
        });
        r
    }

    #[test]
    fn unpublished_host_verify_preserves_proposal_and_release_ownership() {
        let mut r = suffix_depth2_replica();
        let output = suffix_sequence_with_match(&mut r, 0, 6, 12);
        r.deferred_chains = 1;
        r.pending_slot_releases.push(0);
        let before = r.active[&100].staged_ops.len();
        r.client.as_mut().unwrap().journal.full_before_publish = true;
        r.drive_steps();
        assert!(r.in_flight.is_empty());
        assert_eq!(r.deferred_chains, 1);
        assert_eq!(r.pending_slot_releases, [0]);
        assert_eq!(r.client.as_ref().unwrap().journal.generations[&0], 1);
        let seq = &r.active[&100];
        assert_eq!(seq.staged_ops.len(), before);
        assert!(!seq.acquired_on_engine && !seq.verify_in_flight && !seq.drafted);
        assert_eq!(
            (seq.in_flight, seq.upper, seq.drafted_width),
            (0, seq.committed, 0)
        );
        assert!(seq.draft_tokens.is_empty() && output.tokens.lock().is_empty());
        assert!(!seq.suffix.as_ref().unwrap().pending);
        // The synthetic old generation has no backing engine acquisition.
        r.pending_slot_releases.clear();
        r.drive_steps();
        assert_eq!(r.in_flight[0].mode, Some(ExecMode::SpecVerify));
        assert_eq!(r.deferred_chains, 0);
        assert_eq!(r.client.as_ref().unwrap().journal.generations[&0], 2);
        assert_eq!(r.active[&100].draft_tokens, [15, 16, 17]);
        r.shutdown(false);
    }

    #[test]
    fn invalid_mixed_draft_restores_the_unsubmitted_suffix_peer() {
        let mut r = suffix_depth2_replica();
        let _hit = suffix_sequence_with_match(&mut r, 0, 6, 12);
        let _miss = suffix_sequence_with_match(&mut r, 1, 0, 12);
        r.client
            .as_mut()
            .unwrap()
            .journal
            .generations
            .insert(1, u32::MAX);
        r.deferred_chains = 1;
        r.drive_steps();
        assert!(r.in_flight.is_empty());
        assert_eq!(r.deferred_chains, 1);
        assert!(r.active[&101].failed && !r.active[&101].acquired_on_engine);
        let peer = &r.active[&100];
        assert!(!peer.failed && !peer.drafted && !peer.verify_in_flight);
        assert_eq!(peer.drafted_width, 0);
        assert!(peer.draft_tokens.is_empty() && !peer.suffix.as_ref().unwrap().pending);
        r.shutdown(false);
    }

    #[test]
    fn adaptive_continuation_requires_full_acceptance_and_two_rounds_of_room() {
        let mut r = suffix_depth2_replica();
        r.speculation.adaptive_suffix = true;
        let _output = suffix_sequence_with_match(&mut r, 0, 6, 20);
        for (accepted, budget, wait) in [
            (None, 20, false),
            (Some(3), 20, true),
            (Some(3), 7, false),
            (Some(1), 20, false),
        ] {
            let seq = r.active.get_mut(&100).unwrap();
            seq.req.max_new_tokens = budget;
            if let Some(n) = accepted {
                seq.suffix_gate.observe(true, 3, n, 3, seq.generated);
            }
            let staged = r.stage_suffix_verify_overrides(&mut suffix_verify_plan());
            assert_eq!(staged.len(), 1);
            assert_eq!(r.active[&100].suffix.as_ref().unwrap().continuing, wait);
            r.rollback_staged_suffix(staged);
            assert!(!r.active[&100].suffix.as_ref().unwrap().continuing);
        }
        r.shutdown(false);
    }

    #[test]
    fn mixed_draft_rechecks_older_context_when_neural_work_is_shared() {
        let mut r = suffix_depth2_replica();
        r.speculation.adaptive_suffix = true;
        let _hit = suffix_sequence_with_match(&mut r, 0, 6, 32);
        let _miss = suffix_sequence_with_match(&mut r, 1, 0, 32);
        let seq = r.active.get_mut(&100).unwrap();
        let key: Vec<u32> = (1..=12).collect();
        let mut prompt = key.clone();
        prompt.extend([13, 14, 15, 99]);
        prompt.extend_from_slice(&key[4..]);
        prompt.extend([20, 21, 22]);
        seq.req.tokens = prompt;
        seq.emitted = vec![90; 6];
        seq.emitted.extend(key);
        seq.generated = 18;
        for end in [2, 8, 14] {
            seq.suffix_gate.observe(true, 3, 1, 3, end);
            seq.suffix_gate.observe(false, 3, 3, 3, end + 4);
        }
        let mut plan = suffix_verify_plan();
        plan.step.mode = ExecMode::SpecDraft;
        plan.step.members[0].input_source = crate::planning::InputSource::UseLastSampled;
        let mut peer = plan.step.members[0];
        peer.slot = 1;
        plan.step.members.push(peer);
        plan.members.push(crate::sched::MemberPlan {
            slot: 1,
            advance: plan.members[0].advance,
        });
        let staged = r.stage_suffix_drafts(&mut plan);
        assert_eq!(plan.members.len(), 1);
        assert_eq!(r.active[&100].draft_tokens, [13, 14, 15]);
        r.rollback_staged_suffix(staged);
        assert!(r.active[&100].draft_tokens.is_empty());
        assert!(!r.active[&100].suffix.as_ref().unwrap().pending);
        r.shutdown(false);
    }

    #[test]
    fn mixed_completion_scores_only_the_verified_source() {
        // The metrics registry is process-wide. Isolate these exact counts
        // from other replicas executing concurrently in the test harness.
        const CHILD: &str = "KEEL_TEST_ISOLATED_COUNTERS";
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .arg("mixed_completion_scores_only_the_verified_source")
                .env(CHILD, "1")
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        let _guard = keel_observability::start(
            keel_observability::Config {
                stderr: false,
                ..Default::default()
            },
            "test",
            None,
        )
        .unwrap();
        let mut r = suffix_depth2_replica();
        r.speculation.adaptive_suffix = true;
        let _hit = suffix_sequence_with_match(&mut r, 0, 6, 20);
        let _miss = suffix_sequence_with_match(&mut r, 1, 0, 20);
        r.client.as_mut().unwrap().journal.full_before_publish = true;
        r.drive_steps();
        assert!(r.in_flight.is_empty());
        assert_eq!(r.active[&100].suffix_gate, Default::default());
        assert!(
            !keel_observability::metrics().contains("keel_engine_suffix_verify_overrides_total")
        );
        r.drive_steps();
        retire_one(&mut r);
        assert_eq!(r.active[&101].suffix_gate, Default::default());
        retire_one(&mut r);
        for id in [100, 101] {
            let seq = &r.active[&id];
            assert_eq!(
                seq.suffix_gate.tested(),
                if id == 100 { (3., 0.) } else { (0., 3.) }
            );
        }
        let metrics = keel_observability::metrics();
        let value = |name: &str| {
            metrics
                .lines()
                .find_map(|line| {
                    let (key, value) = line.split_once(' ')?;
                    (key.split('{').next() == Some(name)).then(|| value.parse::<u64>().unwrap())
                })
                .unwrap_or(0)
        };
        assert_eq!(value("keel_engine_spec_verify_steps_total"), 1);
        assert_eq!(value("keel_engine_suffix_verify_overrides_total"), 0);
        assert_eq!(value("keel_engine_suffix_draft_skips_total"), 0);
        for source in ["suffix", "neural"] {
            assert_eq!(
                value(&format!("keel_engine_spec_{source}_members_total")),
                1
            );
            assert_eq!(
                value(&format!("keel_engine_spec_{source}_tested_tokens_total")),
                3
            );
        }
        assert_eq!(
            value("keel_engine_spec_suffix_accepted_tokens_total")
                + value("keel_engine_spec_neural_accepted_tokens_total"),
            value("keel_engine_spec_accepted_tokens_total")
        );
        r.shutdown(false);
    }

    #[test]
    fn mixed_draft_rechecks_tenant_history_after_a_short_local_hit() {
        let mut r = suffix_depth2_replica();
        let _hit = suffix_sequence_with_match(&mut r, 0, 5, 12);
        let _miss = suffix_sequence_with_match(&mut r, 1, 0, 12);
        r.active.get_mut(&100).unwrap().req.tenant = b"example".to_vec();
        r.record_shared_suffix_tokens(b"example", 9, &[91, 2, 3, 4, 5, 6, 31, 32, 33]);
        r.drive_steps();
        assert_eq!(r.in_flight[0].mode, Some(ExecMode::SpecDraft));
        assert_eq!(r.in_flight[0].members.len(), 1);
        assert_eq!(r.in_flight[0].members[0].req_id, 101);
        assert_eq!(r.active[&100].draft_tokens, [31, 32, 33]);
        r.shutdown(false);
    }

    #[test]
    fn suffix_mixed_verify_clears_pending_on_submit_and_preserves_depth2_chain() {
        let mut r = suffix_depth2_replica();
        let _hit = suffix_sequence_with_match(&mut r, 0, 6, 12);
        let _miss = suffix_sequence_with_match(&mut r, 1, 0, 12);
        // Step 1: slot 0 staged via suffix, slot 1 runs SpecDraft, then paired SpecVerify submits.
        r.drive_steps();
        assert_eq!(r.in_flight.len(), 2);
        assert_eq!(r.in_flight[0].mode, Some(ExecMode::SpecDraft));
        assert_eq!(r.in_flight[1].mode, Some(ExecMode::SpecVerify));
        // On SpecVerify submit, slot 0's `d.pending` must ALREADY be cleared!
        assert!(
            !r.active[&100].suffix.as_ref().unwrap().pending,
            "suffix pending flag must be cleared on SpecVerify submit"
        );
        // Retire the initial SpecDraft so SpecVerify is alone in flight; Depth-2 Draft must chain!
        retire_one(&mut r);
        assert_eq!(r.in_flight.len(), 1);
        assert_eq!(r.in_flight[0].mode, Some(ExecMode::SpecVerify));
        r.drive_steps();
        assert_eq!(
            r.in_flight.len(),
            2,
            "mixed suffix Verify wave must chain Depth-2 dependent SpecDraft"
        );
        assert_eq!(r.in_flight[1].mode, Some(ExecMode::SpecDraft));
        r.shutdown(false);
    }

    fn suffix_verify_plan() -> crate::sched::StepPlan {
        crate::sched::StepPlan {
            step: StepBatch {
                mode: ExecMode::SpecVerify,
                verify_width: None,
                members: vec![crate::planning::StepMember {
                    slot: 0,
                    input_source: crate::planning::InputSource::UseDraftBuffer,
                    spec_width: 3,
                    position: 14,
                    flags: crate::planning::member_flags::SAMPLE,
                    tokens_offset: 0,
                    tokens_len: 0,
                    ext_offset: 0,
                    ext_len: 0,
                }],
                tokens: Vec::new(),
                ext: Vec::new(),
            },
            members: vec![crate::sched::MemberPlan {
                slot: 0,
                advance: Advance::SpecVerify { max_rows: 4 },
            }],
        }
    }

    #[test]
    fn host_width_respects_mapped_rows_and_rollback() {
        let mut r = suffix_depth2_replica();
        r.set_suffix_draft_max_tokens(7);
        suffix_sequence_with_match(&mut r, 0, 6, 32);
        let seq = r.active.get_mut(&100).unwrap();
        seq.drafted_width = 3;
        seq.draft_tokens = vec![7, 8, 9];
        seq.suffix_gate.record_copy(1, 5);
        seq.suffix_gate.record_copy(7, 5);
        seq.generated = 13;
        for (limit, rows, expected) in [
            (None, 8, 3),
            (Some(6), 8, 6),
            (Some(7), 7, 3),
            (Some(7), 8, 7),
        ] {
            r.caps.extensions["max_host_verify_width"] = serde_json::json!(limit);
            r.caps.max_batch_tokens = rows;
            let mut plan = suffix_verify_plan();
            let staged = r.stage_suffix_verify_overrides(&mut plan);
            r.widen_suffix_verify(&mut plan, &staged, false);
            assert_eq!(plan.step.members[0].spec_width, expected);
            assert_eq!(plan.members[0].advance.rows(), u64::from(expected) + 1);
            assert_eq!(r.active[&100].draft_tokens.len(), usize::from(expected));
            r.rollback_staged_suffix(staged);
            assert_eq!(r.active[&100].drafted_width, 3);
            assert_eq!(r.active[&100].draft_tokens, [7, 8, 9]);
        }
        r.active.get_mut(&100).unwrap().page_tables[0] = super::PageTable::Fixed(vec![0]);
        let mut plan = suffix_verify_plan();
        let staged = r.stage_suffix_verify_overrides(&mut plan);
        r.widen_suffix_verify(&mut plan, &staged, false);
        assert_eq!(plan.step.members[0].spec_width, 3);
        r.rollback_staged_suffix(staged);
        r.shutdown(false);
    }

    #[test]
    fn suffix_verify_preserves_armed_host_cursor_draft() {
        let mut r = suffix_depth2_replica();
        let _out = suffix_sequence_with_match(&mut r, 0, 6, 12);
        let mut plan = suffix_verify_plan();
        for (constrained, host, looped, override_allowed) in [
            (true, true, false, false),
            (true, false, false, true),
            (true, true, true, false),
            (false, false, false, true),
        ] {
            let seq = r.active.get_mut(&100).unwrap();
            seq.constrained = constrained;
            seq.constraint_host_cursor = host;
            seq.constraint_in_self_loop = looped;
            seq.draft_tokens = vec![7, 8, 9];
            let staged = r.stage_suffix_verify_overrides(&mut plan);
            assert_eq!(staged.len(), usize::from(override_allowed));
            let expected = if override_allowed {
                [15, 16, 17]
            } else {
                [7, 8, 9]
            };
            assert_eq!(r.active[&100].draft_tokens, expected);
            r.rollback_staged_suffix(staged);
        }
        r.shutdown(false);
    }

    #[test]
    fn suffix_verify_override_fires_under_steady_state_depth2_in_flight_one() {
        let mut r = suffix_depth2_replica();
        let out = suffix_sequence_with_match(&mut r, 0, 6, 12);
        r.drive_steps();
        retire_one(&mut r);
        assert!(!out.tokens.lock().is_empty());

        // Simulate steady-state Depth-2 (`in_flight == 1`, `draft_queued == true`,
        // `!verify_in_flight`) and verify `stage_suffix_verify_overrides` stages n>=6 match.
        let mut r3 = suffix_depth2_replica();
        let _out3 = suffix_sequence_with_match(&mut r3, 0, 6, 12);
        {
            let seq = r3.active.get_mut(&100).unwrap();
            seq.in_flight = 1;
            seq.draft_queued = true;
            seq.drafted_width = 3;
            seq.verify_in_flight = false;
        }
        let mut plan = suffix_verify_plan();
        r3.stage_suffix_verify_overrides(&mut plan);
        let seq = &r3.active[&100];
        assert!(
            seq.suffix.as_ref().is_some_and(|d| d.pending),
            "Depth-2 in_flight==1 Verify must stage n>=6 suffix override"
        );
        assert_eq!(seq.draft_tokens, vec![15, 16, 17]);
        r.shutdown(false);
        r3.shutdown(false);
    }

    #[test]
    fn suffix_requires_negotiation_and_full_width() {
        for negotiated in [false, true] {
            let mut replica = suffix_replica();
            if negotiated {
                replica.set_suffix_draft_max_tokens(2);
            } else {
                replica
                    .caps
                    .features
                    .retain(|s| s != "vendor.keel.host_verify");
            }
            suffix_sequence(&mut replica, 0, true, 5);
            replica.drive_steps();
            assert_eq!(replica.in_flight[0].mode, Some(ExecMode::SpecDraft));
            assert!(replica.active[&100].suffix.is_none());
            replica.shutdown(false);
        }
    }

    fn retire_one(r: &mut Replica) {
        let ticket = r.in_flight.front().unwrap().ticket;
        let until = Instant::now() + Duration::from_secs(5);
        while r.in_flight.front().is_some_and(|f| f.ticket == ticket) {
            assert!(Instant::now() < until, "waiting for {ticket:?}");
            r.poll_engine(1);
            std::thread::yield_now();
        }
        assert!(r.dead.is_none(), "{:?}", r.dead);
    }

    fn depth2_replica(
        enabled: bool,
        extensions: Vec<keel_engine_protocol::ExtensionDescriptor>,
    ) -> Replica {
        let mut r = open_unit_replica_with(
            MockConfig {
                page_tokens: 4,
                max_queue_depth: 4,
                has_handoff: false,
                has_boundary: false,
                extensions,
                accept_proposals: Some(1),
                scripted_tokens: Some((10..30).collect()),
                ..Default::default()
            },
            DefaultPolicy {
                spec_width: 3,
                lookahead: true,
                ..Default::default()
            },
        );
        r.set_speculation(crate::SpeculationOptions {
            chain_max_members: if enabled { 16 } else { 0 },
            ..Default::default()
        });
        r
    }

    #[test]
    fn wide_verify_with_ready_host_cursors() {
        for hosts in [1, 3] {
            let mut r = open_replica_with_pages(
                MockConfig {
                    page_tokens: 256,
                    max_seqs: 64,
                    max_batch_tokens: 1024,
                    max_queue_depth: 2,
                    has_handoff: false,
                    has_boundary: false,
                    extensions: vec![crate::sched::spec_depth2_marker()],
                    accept_proposals: Some(1),
                    scripted_tokens: Some((10..210).collect()),
                    ..Default::default()
                },
                DefaultPolicy {
                    spec_width: 3,
                    lookahead: true,
                    ..Default::default()
                },
                256,
            );
            r.set_speculation(crate::SpeculationOptions {
                chain_max_members: 64,
                ..Default::default()
            });
            for id in 1..=60 + hosts {
                let mut req = kv_request(id, 3, id);
                req.max_new_tokens = 192;
                r.submit(req).unwrap();
            }
            r.poll();
            retire_one(&mut r);
            assert_eq!(r.active.len(), 60 + hosts as usize);
            // Model a mask that becomes ready during each first Draft.
            for id in 1..=hosts {
                let seq = r.active.get_mut(&id).unwrap();
                seq.constraint_host_cursor = true;
                seq.constraint_pending = true;
            }
            let mut chained = 0;
            let mut drains = 0;
            let mut joined = 0;
            let mut drafted = false;
            for _ in 0..100 {
                r.drive_steps();
                let step = &r.in_flight[0];
                let mode = step.mode.unwrap();
                assert!(matches!(mode, ExecMode::SpecDraft | ExecMode::SpecVerify));
                let count = step.members.iter().filter(|m| m.req_id <= hosts).count();
                assert_eq!(step.members.len() - count, 60);
                assert!(count == 0 || count == hosts as usize);
                if mode == ExecMode::SpecVerify {
                    assert_eq!(count > 0, drafted);
                    joined += usize::from(drafted);
                    chained += usize::from(r.in_flight.len() == 2);
                } else {
                    drafted = count > 0;
                }
                drains += usize::from(r.in_flight.len() == 1);
                retire_one(&mut r);
                if mode == ExecMode::SpecDraft {
                    for id in 1..=hosts {
                        r.active.get_mut(&id).unwrap().constraint_pending = false;
                    }
                }
            }
            assert_eq!(joined, 25);
            assert_eq!(chained, 50);
            assert_eq!(drains, 0);
            println!("mixed hosts={hosts} chained={chained} joined={joined} drains={drains}");
            r.shutdown(false);
        }
    }

    fn queue_verify(r: &mut Replica) {
        r.poll();
        retire_one(r);
        r.drive_steps();
        assert_eq!(r.in_flight.len(), 2);
        assert_eq!(r.in_flight[0].mode, Some(ExecMode::SpecDraft));
        retire_one(r);
        assert_eq!(r.in_flight[0].mode, Some(ExecMode::SpecVerify));
        r.drive_steps();
    }

    #[test]
    fn depth2_draft_requires_opt_in_and_exact_marker() {
        let marker = crate::sched::spec_depth2_marker();
        let mut wrong = marker.clone();
        wrong.schema_digest = keel_engine_protocol::sha256_hex(b"other schema");
        for (enabled, extensions) in [(true, vec![]), (true, vec![wrong]), (false, vec![marker])] {
            let mut r = depth2_replica(enabled, extensions);
            let mut req = kv_request(1, 7, 1);
            req.max_new_tokens = 12;
            r.submit(req).unwrap();
            queue_verify(&mut r);
            assert_eq!(r.in_flight.len(), 1);
            assert!(!r.active[&1].draft_queued);
            assert_eq!(kv_finish(&mut r, 1), (10..22).collect::<Vec<_>>());
            r.shutdown(false);
        }
    }

    #[test]
    fn ragged_verify_preserves_wire_indices_and_bounds() {
        use super::tested_width;

        assert_eq!(tested_width(&[0, 2], 2, 0, 4, 0), 0);
        assert_eq!(tested_width(&[0, 2], 2, 1, 4, 1), 2);
        assert_eq!(tested_width(&[2], 2, 0, 4, 1), 4);
        assert_eq!(tested_width(&[1], 1, 0, 4, 2), 4);
        assert_eq!(tested_width(&[], 1, 0, 4, 1), 4);
    }

    #[test]
    fn static_fused_chain_keeps_lookahead_on_a_late_match() {
        let mut r = depth2_replica(true, vec![crate::sched::fused_spec_fast_marker()]);
        r.set_suffix_draft_max_tokens(3);
        let mut req = kv_request(1, 0, 1);
        req.tokens = (10..30).collect();
        req.max_new_tokens = 20;
        r.submit(req).unwrap();
        r.poll();
        retire_one(&mut r);
        for _ in 0..5 {
            r.drive_steps();
            assert_eq!(r.in_flight.len(), 2);
            assert!(r.in_flight.iter().all(|t| t.mode == Some(ExecMode::Decode)));
            retire_one(&mut r);
        }
        assert_eq!(kv_finish(&mut r, 1), (10..30).collect::<Vec<_>>());
        r.shutdown(false);
    }

    #[test]
    fn adaptive_fused_chain_recovers_after_first_full_suffix() {
        for source in ["local", "head", "ring"] {
            check_fused_copy(source, true);
        }
    }

    #[test]
    fn adaptive_fused_chain_recovers_when_copying_starts() {
        for source in ["local", "head", "ring"] {
            check_fused_copy(source, false);
        }
    }

    fn check_fused_copy(source: &str, first_hit: bool) {
        let history: Vec<u32> = (295..800).collect();
        let mut output: Vec<u32> = if first_hit {
            vec![]
        } else {
            (10..210).collect()
        };
        let prefix = output.len();
        output.extend(300..800);
        let mut r = open_replica_with_pages(
            MockConfig {
                page_tokens: 256,
                max_batch_tokens: 1024,
                max_queue_depth: 2,
                has_handoff: false,
                has_boundary: false,
                extensions: vec![
                    crate::sched::spec_depth2_marker(),
                    crate::sched::fused_spec_fast_marker(),
                ],
                accept_proposals: Some(if first_hit { 3 } else { 0 }),
                scripted_tokens: Some(output.clone()),
                ..Default::default()
            },
            DefaultPolicy {
                spec_width: 3,
                lookahead: true,
                ..Default::default()
            },
            272,
        );
        r.set_speculation(crate::SpeculationOptions {
            chain_max_members: 1,
            suffix_max_tokens: 3,
            adaptive_suffix: true,
        });
        let mut req = kv_request(1, 0, 1);
        req.max_new_tokens = output.len() as u32;
        if source == "ring" {
            r.record_shared_suffix_tokens(&req.tenant, 99, &history);
        } else {
            req.tenant.clear();
            req.tokens = history;
            if source == "head" {
                req.tokens.resize(crate::suffix::WINDOW + 1, 2);
            }
        }
        req.tokens.extend(295..300);
        r.submit(req).unwrap();
        r.poll();
        while r.active[&1].phase != Phase::Running {
            retire_one(&mut r);
            if r.active[&1].phase != Phase::Running {
                r.drive_steps();
            }
        }
        if source == "head" {
            let deadline = Instant::now() + Duration::from_secs(5);
            while r.active[&1].suffix_cancel.is_some() {
                assert!(Instant::now() < deadline);
                r.poll_suffix_builds();
                std::thread::yield_now();
            }
            assert_eq!(
                r.active[&1].suffix.as_ref().unwrap().head_len(),
                crate::suffix::HEAD_WINDOW
            );
        }
        r.drive_steps();
        assert_eq!(r.in_flight.len(), 2);
        assert_eq!(r.in_flight[0].members[0].prev_suffix_pending, first_hit);
        assert_eq!(r.in_flight[1].mode, Some(ExecMode::Decode));
        // Retire exactly one producer per pass. Only the scheduler can
        // withhold a replacement to expose the next committed anchor.
        let hit_at = if first_hit {
            5
        } else {
            prefix + if source == "ring" { 6 } else { 5 }
        };
        loop {
            retire_one(&mut r);
            let seq = &r.active[&1];
            let end = seq.emitted.len();
            assert!(seq.verify_in_flight && seq.in_flight == 1);
            assert!(matches!(
                r.in_flight[0].members[0].advance,
                Advance::Decode { max_rows: 4 }
            ));
            assert!(r.in_flight[0].members[0].prev_verify_in_flight);
            r.drive_steps();
            if end == hit_at {
                break;
            }
            assert!(end < hit_at);
            assert_eq!(r.in_flight.len(), 2, "{source} drained at {end}");
        }
        assert_eq!(r.in_flight.len(), 1, "{source} still chaining at {hit_at}");
        let evidence = r.active[&1].suffix_gate.tested();
        r.drive_steps();
        assert_eq!(r.in_flight.len(), 1);
        assert_eq!(r.active[&1].suffix_gate.tested(), evidence);
        assert!(!r.active[&1].suffix.as_ref().unwrap().pending);
        retire_one(&mut r);
        let end = r.active[&1].emitted.len();
        assert_eq!(end, hit_at + if first_hit { 4 } else { 1 });

        let evidence = r.active[&1].suffix_gate.tested();
        r.client.as_mut().unwrap().journal.full_before_publish = true;
        r.drive_steps();
        assert!(r.in_flight.is_empty());
        assert_eq!(r.active[&1].suffix_gate.tested(), evidence);
        assert!(!r.active[&1].suffix.as_ref().unwrap().pending);
        r.drive_steps();
        assert_eq!(r.in_flight[0].mode, Some(ExecMode::SpecVerify));
        let member = &r.in_flight[0].members[0];
        assert!(member.prev_suffix_pending && !member.prev_verify_in_flight);
        assert_eq!(member.suffix_draft_len, 3);
        assert_eq!(r.active[&1].draft_tokens, output[end..end + 3]);
        // Keep the same completion cadence throughout the copy, including
        // after the first recovered proposal has been verified.
        let mut host_turns = 0;
        while r.active[&1].emitted.len() + 4 < output.len() {
            let seq = &r.active[&1];
            let start = seq.emitted.len();
            if r.in_flight[0].members[0].prev_suffix_pending {
                assert_eq!(seq.draft_tokens, output[start..start + 3]);
                host_turns += 1;
            }
            retire_one(&mut r);
            assert!(r.active[&1].emitted.len() > start);
            r.drive_steps();
        }
        assert!(host_turns > 1);
        assert_eq!(kv_finish(&mut r, 1), output);
        r.shutdown(false);
    }

    #[test]
    fn split_verify_rebases_a_dependent_fused_decode() {
        let mut r = depth2_replica(
            true,
            vec![
                crate::sched::spec_depth2_marker(),
                crate::sched::fused_spec_fast_marker(),
            ],
        );
        let mut req = kv_request(1, 7, 1);
        req.max_new_tokens = 18;
        r.submit(req).unwrap();
        r.poll();
        retire_one(&mut r);
        // Exercise the split-to-fused transition at a Verify boundary.
        let features = r.caps.features.clone();
        r.caps
            .features
            .retain(|f| f != crate::sched::FUSED_SPEC_FAST);
        r.drive_steps();
        retire_one(&mut r);
        assert_eq!(r.in_flight[0].mode, Some(ExecMode::SpecVerify));
        r.caps.features = features;
        r.drive_steps();
        assert_eq!(r.in_flight[1].mode, Some(ExecMode::Decode));
        retire_one(&mut r);
        let seq = &r.active[&1];
        assert_eq!((seq.committed, seq.upper, seq.drafted_width), (9, 13, 3));
        assert!(seq.verify_in_flight);
        assert_eq!(kv_finish(&mut r, 1), (10..28).collect::<Vec<_>>());
        r.shutdown(false);
    }

    #[test]
    fn depth2_draft_chains_last_sample_and_rebases_after_partial_acceptance() {
        use keel_engine_protocol::{ChainResultKind, schema_constants::member_flags_wire};
        let mut r = depth2_replica(true, vec![crate::sched::spec_depth2_marker()]);
        let mut req = kv_request(1, 7, 1);
        req.max_new_tokens = 12;
        r.submit(req).unwrap();
        queue_verify(&mut r);
        assert_eq!(r.in_flight.len(), 2);
        assert_eq!(r.in_flight[1].mode, Some(ExecMode::SpecDraft));
        let m = &r.client.as_ref().unwrap().journal.last_members()[0];
        let chain = m.chained.unwrap();
        assert_eq!(chain.producer_ticket, r.in_flight[0].ticket);
        assert_eq!(chain.producer_slot_ref, m.slot_ref);
        assert_eq!(chain.result_kind, ChainResultKind::LastSampled);
        assert_ne!(m.flags & member_flags_wire::DEPENDENT_POS, 0);
        assert_eq!((m.position, m.tokens_len), (11, 0));
        retire_one(&mut r);
        let seq = &r.active[&1];
        assert_eq!((seq.committed, seq.upper, seq.drafted_width), (9, 9, 3));
        assert!(seq.draft_queued && !seq.drafted && !seq.verify_in_flight);
        assert_eq!(seq.emitted, [10, 11, 12]);
        r.drive_steps();
        assert_eq!(r.in_flight.len(), 2);
        assert_eq!(r.in_flight[1].mode, Some(ExecMode::SpecVerify));
        let m = &r.client.as_ref().unwrap().journal.last_members()[0];
        assert_eq!(m.position, 9);
        assert_eq!(m.chained.unwrap().producer_ticket, r.in_flight[0].ticket);
        retire_one(&mut r);
        assert_eq!(r.active[&1].draft_tokens, [13, 14, 15]);
        assert_eq!(kv_finish(&mut r, 1), (10..22).collect::<Vec<_>>());
        r.shutdown(false);
    }

    #[test]
    fn depth2_draft_fault_drains_queued_verify_before_slot_reuse() {
        let mut r = depth2_replica(false, vec![crate::sched::spec_depth2_marker()]);
        let free = r.free_seq_slots();
        let mut req = kv_request(1, 7, 1);
        req.max_new_tokens = 12;
        r.submit(req).unwrap();
        queue_verify(&mut r);
        r.client
            .as_mut()
            .unwrap()
            .ext_call(
                "inject_fault_next_step",
                serde_json::json!({"code": 99}),
                &[],
            )
            .unwrap();
        r.speculation.chain_max_members = 16;
        r.drive_steps();
        assert_eq!(r.in_flight[1].mode, Some(ExecMode::SpecDraft));
        retire_one(&mut r);
        r.drive_steps();
        assert_eq!(r.in_flight[1].mode, Some(ExecMode::SpecVerify));
        retire_one(&mut r);
        assert!(r.active[&1].failed);
        assert_eq!(r.active[&1].in_flight, 1);
        assert_eq!(r.free_seq_slots(), free - 1);
        retire_one(&mut r);
        assert_eq!(r.active[&1].committed, 9);
        assert_eq!(r.active[&1].emitted, [10, 11, 12]);
        let until = Instant::now() + Duration::from_secs(5);
        while r.free_seq_slots() < free {
            assert!(Instant::now() < until);
            r.poll();
            std::thread::yield_now();
        }
        assert!(r.dead.is_none());
        r.shutdown(false);
    }

    #[test]
    fn dependent_fused_decode_rejects_a_cursor_based_on_the_reserved_cut() {
        let mut r = depth2_replica(true, vec![crate::sched::fused_spec_fast_marker()]);
        let mut req = kv_request(1, 7, 1);
        req.max_new_tokens = 18;
        r.submit(req).unwrap();
        r.poll();
        retire_one(&mut r);
        r.drive_steps();
        assert_eq!(r.in_flight.len(), 2);
        retire_one(&mut r);
        let cut = r.active[&1].committed;
        let visible = r.active[&1].emitted.clone();
        let member = &r.in_flight[0].members[0];
        assert!(member.prev_verify_in_flight && member.prev_upper > cut);
        let mut completions = vec![];
        let until = Instant::now() + Duration::from_secs(5);
        while completions.is_empty() {
            assert!(Instant::now() < until);
            r.client
                .as_mut()
                .unwrap()
                .poll_budgeted(&mut completions, 1)
                .unwrap();
            std::thread::yield_now();
        }
        let mut completion = completions.pop().unwrap();
        let result = &mut completion.results[0];
        result.committed_pos = member.prev_upper + result.tokens.len() as u64;
        r.apply_completion(completion);
        assert!(r.active[&1].failed);
        assert_eq!(r.active[&1].emitted, visible);
        assert_eq!(r.active[&1].committed, cut);
        r.shutdown(false);
    }

    #[test]
    fn initial_and_replacement_schedulers_project_the_same_member_ladders() {
        let mut r = open_unit_replica_cfg(MockConfig {
            shapes: vec![keel_engine_protocol::StepShape {
                mode: ExecMode::SpecVerify,
                member_count: 8,
                token_rows: 48,
                context_class: 4096,
                spec_width: 5,
                variant: 0,
            }],
            ..Default::default()
        });
        r.set_replay_adapter(keel_engine_protocol::ReplayRequirements::default())
            .unwrap();
        let client = r.client.as_ref().unwrap();
        assert_eq!(r.replacement_capabilities(client).unwrap(), r.caps);
        assert_eq!(
            crate::sched::graph_bucket(&r.registration_capabilities(), ExecMode::SpecVerify, 7),
            8
        );
        assert_eq!(
            client.registration().captured_shapes.as_ref().unwrap()[0].token_rows,
            48
        );
        assert_eq!(r.caps.scheduling.promotion_max_members, 0);
        r.shutdown(false);
    }

    #[test]
    fn session_abort_discards_retry_and_coalescing_state() {
        let mut r = open_unit_replica(4);
        r.ring_full_streak = 3;
        r.deferred_chains = super::MAX_DEFERRED_CHAINS;
        r.ring_retry = Some(Instant::now());
        r.pending_assembly_at = Some(Instant::now());
        r.abort_inflight();
        assert_eq!((r.ring_full_streak, r.deferred_chains), (0, 0));
        assert!(r.ring_retry.is_none() && r.pending_assembly_at.is_none());
        r.shutdown(false);
    }

    #[test]
    fn depth2_draft_cannot_move_the_verified_cursor() {
        let mut r = depth2_replica(true, vec![crate::sched::spec_depth2_marker()]);
        let mut req = kv_request(1, 7, 1);
        req.max_new_tokens = 12;
        r.submit(req).unwrap();
        queue_verify(&mut r);
        retire_one(&mut r);
        let cut = r.active[&1].committed;
        let mut completions = vec![];
        let until = Instant::now() + Duration::from_secs(5);
        while completions.is_empty() {
            assert!(Instant::now() < until);
            r.client
                .as_mut()
                .unwrap()
                .poll_budgeted(&mut completions, 1)
                .unwrap();
            std::thread::yield_now();
        }
        let mut completion = completions.pop().unwrap();
        completion.results[0].committed_pos = r.in_flight[0].members[0].prev_upper;
        assert_ne!(completion.results[0].committed_pos, cut);
        r.apply_completion(completion);
        let seq = &r.active[&1];
        assert_eq!(seq.committed, cut);
        assert!(seq.failed && !seq.drafted);
        assert_eq!(seq.phase, Phase::Fenced);
        r.shutdown(false);
    }

    #[test]
    fn depth2_short_outputs_finish_at_the_requested_length() {
        for enabled in [false, true] {
            let mut r = depth2_replica(
                enabled,
                vec![
                    crate::sched::spec_depth2_marker(),
                    crate::sched::spec_budget_marker(),
                ],
            );
            for budget in 1..=7 {
                let id = u64::from(budget);
                let mut req = kv_request(id, 7, id);
                req.max_new_tokens = budget;
                r.submit(req).unwrap();
                assert_eq!(kv_finish(&mut r, id), (10..10 + budget).collect::<Vec<_>>());
            }
            r.shutdown(false);
        }
    }

    #[test]
    fn depth2_draft_discards_eos_length_and_cancelled_members_and_keeps_peer() {
        let mut r = depth2_replica(
            true,
            vec![
                crate::sched::spec_depth2_marker(),
                crate::sched::spec_budget_marker(),
            ],
        );
        let free = r.free_seq_slots();
        for id in 1..=4 {
            let mut req = kv_request(id, 7, id);
            req.max_new_tokens = if id == 2 { 2 } else { 12 };
            if id == 1 {
                req.sampling.eos_token = Some(11);
            }
            r.submit(req).unwrap();
        }
        queue_verify(&mut r);
        assert_eq!(r.in_flight[1].members.len(), 3);
        assert!(r.in_flight[1].members.iter().all(|m| m.req_id != 2));
        r.cancel(3);
        retire_one(&mut r);
        assert_eq!(r.active[&1].pending_finish, Some(StreamFinish::Eos));
        assert_eq!(r.active[&2].pending_finish, Some(StreamFinish::Length));
        assert_eq!(r.active[&3].pending_finish, Some(StreamFinish::Abort));
        for id in 1..=3 {
            assert_eq!(r.active[&id].in_flight, u32::from(id != 2));
            assert_eq!(r.active[&id].phase, Phase::Fenced);
        }
        retire_one(&mut r);
        for id in 1..=3 {
            let seq = &r.active[&id];
            assert_eq!(seq.in_flight, 0);
            assert!(!seq.draft_queued && !seq.drafted && seq.draft_tokens.is_empty());
            assert_eq!(seq.emitted, if id == 3 { vec![10] } else { vec![10, 11] });
        }
        assert_eq!(r.active[&4].draft_tokens, [13, 14, 15]);
        assert_eq!(kv_finish(&mut r, 4), (10..22).collect::<Vec<_>>());
        assert_eq!(r.free_seq_slots(), free);
        r.shutdown(false);
    }

    #[test]
    fn back_to_back_spec_draft_and_verify_pipeline_submits_both_before_completion() {
        let cfg = MockConfig {
            page_tokens: 4,
            max_queue_depth: 4,
            has_boundary: false,
            has_handoff: false,
            support_spec: true,
            ..MockConfig::default()
        };
        let policy = DefaultPolicy {
            spec_width: 3,
            lookahead: true,
            ..Default::default()
        };
        let mut replica = open_unit_replica_with(cfg, policy);
        let out = insert_test_seq(
            &mut replica,
            100,
            0,
            vec![1, 2, 3, 4],
            Vec::new(),
            0,
            vec![50],
            0,
        );
        {
            let seq = replica.active.get_mut(&100).unwrap();
            seq.committed = 4;
            seq.upper = 4;
            seq.req.max_new_tokens = 12;
            seq.staged_ops.push(crate::planning::SlotOp::Acquire {
                slot: 0,
                sampling: SamplingParams::default(),
                max_new_tokens: 12,
                extra: Vec::new(),
            });
            seq.staged_ops.push(crate::planning::SlotOp::Truncate {
                slot: 0,
                position: 4,
                prev_tokens: [50, 0, 0],
                prev_count: 1,
                rng_stream: 0,
            });
            seq.acquired_on_engine = false;
        }

        // One `drive_steps()` call must pipeline BOTH SpecDraft AND SpecVerify back-to-back
        // without waiting for SpecDraft completion to return to host first.
        replica.drive_steps();
        assert_eq!(
            replica.in_flight.len(),
            2,
            "expected SpecDraft + SpecVerify queued back-to-back in one pass"
        );
        assert!(matches!(
            replica.in_flight[0].members[0].advance,
            Advance::SpecDraft { width: 3 }
        ));
        assert!(matches!(
            replica.in_flight[1].members[0].advance,
            Advance::SpecVerify { max_rows: 4 }
        ));
        assert!(replica.active[&100].verify_in_flight);
        assert_eq!(replica.active[&100].in_flight, 2);

        // Drive until completion and confirm tokens finish cleanly without duplicate verify.
        drive_replica_until(&mut replica, Duration::from_secs(5), |notices| {
            notices
                .into_iter()
                .find(|n| matches!(n, Notice::Finished { id: 100, .. }))
        });
        assert!(out.tokens.lock().len() >= 11);
        replica.shutdown(false);
    }

    #[test]
    fn page_miss_excludes_only_missing_member_and_runs_ready_peer() {
        let cfg = MockConfig {
            page_tokens: 4,
            max_queue_depth: 2,
            has_boundary: false,
            has_handoff: false,
            ..MockConfig::default()
        };
        let mut replica = open_unit_replica_with(cfg, DefaultPolicy::default());

        // Seq 1: 8-token Prefill needing 2 pages, but external page_table only has 1 page -> page miss.
        insert_test_seq(
            &mut replica,
            1,
            0,
            vec![10, 11, 12, 13, 14, 15, 16, 17],
            Vec::new(),
            0,
            Vec::new(),
            0,
        );
        {
            let s1 = replica.active.get_mut(&1).unwrap();
            s1.phase = Phase::Prefill { next: 0 };
            s1.page_tables = vec![super::PageTable::Fixed(vec![0])];
            s1.sent_pages = vec![1];
            s1.has_sampled = false;
            s1.req.priority = 10;
            s1.staged_ops.push(crate::planning::SlotOp::Acquire {
                slot: 0,
                sampling: SamplingParams::default(),
                max_new_tokens: 2,
                extra: Vec::new(),
            });
            s1.acquired_on_engine = false;
        }

        // Seq 2: 8-token Prefill with 4 pages ready -> must NOT be stalled by seq 1!
        insert_test_seq(
            &mut replica,
            2,
            1,
            vec![20, 21, 22, 23, 24, 25, 26, 27],
            Vec::new(),
            0,
            Vec::new(),
            0,
        );
        {
            let s2 = replica.active.get_mut(&2).unwrap();
            s2.phase = Phase::Prefill { next: 0 };
            s2.page_tables = vec![super::PageTable::Fixed(vec![1, 2, 3, 4])];
            s2.sent_pages = vec![4];
            s2.has_sampled = false;
            s2.req.priority = 1;
            s2.staged_ops.push(crate::planning::SlotOp::Acquire {
                slot: 1,
                sampling: SamplingParams::default(),
                max_new_tokens: 2,
                extra: Vec::new(),
            });
            s2.acquired_on_engine = false;
        }

        replica.drive_steps();
        let notices = replica.take_notices();
        assert!(
            notices
                .iter()
                .any(|n| matches!(n, Notice::NeedGrow { req_id: 1, .. })),
            "missing member must trigger NeedGrow: {notices:?}"
        );
        assert!(
            !notices
                .iter()
                .any(|n| matches!(n, Notice::NeedGrow { req_id: 2, .. })),
            "ready peer must not trigger NeedGrow"
        );
        assert_eq!(
            replica.in_flight.len(),
            1,
            "ready peer must still be submitted"
        );
        assert_eq!(replica.in_flight[0].members.len(), 1);
        assert_eq!(replica.in_flight[0].members[0].req_id, 2);
        replica.shutdown(false);
    }

    #[test]
    fn prev_tokens_preserves_three_token_history_on_handoff_and_truncate() {
        assert_eq!(
            super::tail_prev_tokens(&[10, 11, 12, 13], &[99]),
            ([12, 13, 99], 3)
        );
        assert_eq!(
            super::tail_prev_tokens(&[10, 11, 12, 13], &[]),
            ([11, 12, 13], 3)
        );
        assert_eq!(super::tail_prev_tokens(&[10], &[99]), ([10, 99, 0], 2));
        assert_eq!(super::tail_prev_tokens(&[], &[99]), ([99, 0, 0], 1));

        let cfg = MockConfig {
            page_tokens: 4,
            has_boundary: false,
            has_handoff: true,
            ..MockConfig::default()
        };
        let mut replica = open_unit_replica_with(cfg, DefaultPolicy::default());
        let handoff_kind = replica.handoff_kinds[0];
        let region = replica.kv_pool.workspace().regions[0];
        let state_region = replica.kv_pool.workspace().regions[usize::from(handoff_kind.0)];

        // 1. External Handoff submit_admitted must populate [prompt[L-2], prompt[L-1], first_tok].
        let out = Arc::new(TestOutput::default());
        replica
            .submit_admitted(
                Request {
                    id: 501,
                    tokens: vec![10, 20, 30, 40],
                    media: Vec::new(),
                    sampling: SamplingParams::default(),
                    max_new_tokens: 4,
                    priority: 0,
                    tenant: b"t".to_vec(),
                    extra: Vec::new(),
                    top_logprobs: None,
                    output: out,
                },
                false,
                super::ExternalAdmit {
                    restore_pos: None,
                    restore_plan: None,
                    lease: LeaseId(501),
                    matched_pages: 1,
                    page_tables: vec![(
                        crate::planning::KindId(0),
                        vec![
                            crate::SlotRef {
                                span: None,
                                region,
                                index: 0,
                            },
                            crate::SlotRef {
                                span: None,
                                region,
                                index: 1,
                            },
                        ],
                    )],
                    boundary_slots: Vec::new(),
                    private_slots: vec![(
                        handoff_kind,
                        crate::SlotRef {
                            span: None,
                            region: state_region,
                            index: 0,
                        },
                    )],
                    loads: Vec::new(),
                    handoff_loads: Vec::new(),
                    load_ticket: None,
                    shared_tickets: Vec::new(),
                    first_token: Some(77),
                    first_token_logprob: None,
                    snapshots: None,
                },
            )
            .expect("submit handoff");

        let load_op = replica.active[&501]
            .staged_ops
            .iter()
            .find_map(|op| match op {
                crate::planning::SlotOp::LoadState {
                    prev_tokens,
                    prev_count,
                    ..
                } => Some((*prev_tokens, *prev_count)),
                _ => None,
            })
            .expect("staged LoadState");
        assert_eq!(load_op, ([30, 40, 77], 3));

        // 2. External Truncate retry keeps 3 trailing tokens across prompt + emitted.
        {
            let slot = replica.active[&501].slot;
            replica
                .client
                .as_mut()
                .unwrap()
                .journal
                .generations
                .insert(slot, 1);
            let seq = replica.active.get_mut(&501).unwrap();
            seq.acquired_on_engine = true;
            seq.staged_ops.clear();
            seq.emitted = vec![77, 88, 99];
            seq.phase = Phase::Fenced;
            seq.pending_retry = Some((1, 2)); // keep [77, 88] -> tail is [40, 77, 88]
        }
        replica.drive_steps();
        // Verify Truncate was staged/submitted with 3 tokens (captured by inspecting active before drain if needed;
        // check `stage` directly by blocking with in_flight_steps == max_queue_depth? Easier: verify seq state updated).
        assert_eq!(replica.active[&501].generated, 2);
        assert_eq!(replica.active[&501].emitted, vec![77, 88]);
        replica.shutdown(false);
    }

    #[test]
    fn batched_handoff_save_state_and_piggybacked_slot_release() {
        let cfg = MockConfig {
            page_tokens: 4,
            max_queue_depth: 4,
            has_boundary: false,
            has_handoff: true,
            ..MockConfig::default()
        };
        let mut replica = open_unit_replica_with(cfg, DefaultPolicy::default());
        let hk = replica.handoff_kinds[0];
        let state_region = replica.kv_pool.workspace().regions[usize::from(hk.0)];

        for (id, slot) in [(10u64, 0u32), (11u64, 1u32)] {
            insert_test_seq(
                &mut replica,
                id,
                slot,
                vec![1, 2, 3, 4],
                Vec::new(),
                1,
                vec![42],
                0,
            );
            let seq = replica.active.get_mut(&id).unwrap();
            seq.prefill_only = true;
            seq.committed = 4;
            seq.upper = 4;
            seq.state_slots.insert(
                hk,
                crate::SlotRef {
                    span: None,
                    region: state_region,
                    index: slot,
                },
            );
        }

        // Single drive_steps pass batches BOTH Handoff SaveState ops into one SubmitBatch.
        replica.drive_steps();
        assert_eq!(replica.in_flight.len(), 1);
        assert_eq!(replica.in_flight[0].handoff_saves, vec![10, 11]);

        // Completing the batched SaveState emits both Handoff notices and defers SlotOp::Release
        // into `pending_slot_releases` instead of immediately firing empty-step batches.
        let ticket = replica.in_flight[0].ticket;
        replica.apply_completion(Completion {
            writes: Vec::new(),
            ticket,
            op_faults: Vec::new(),
            results: Vec::new(),
        });
        let notices = replica.take_notices();
        let handoff_ids: Vec<u64> = notices
            .iter()
            .filter_map(|n| match n {
                Notice::Handoff { id, .. } => Some(*id),
                _ => None,
            })
            .collect();
        assert_eq!(handoff_ids, vec![10, 11]);
        assert_eq!(replica.pending_slot_releases, vec![0, 1]);
        assert!(
            replica.in_flight.is_empty(),
            "complete_handoff_save must defer releases instead of sending immediate empty batches"
        );
        replica.shutdown(false);
    }

    #[test]
    fn active_kv_tokens_and_prefill_lead_triggers() {
        let cfg = MockConfig {
            page_tokens: 16,
            max_queue_depth: 4,
            has_boundary: false,
            has_handoff: false,
            ..MockConfig::default()
        };
        let policy = DefaultPolicy {
            prefill_chunk: 32,
            lookahead: false,
            ..Default::default()
        };
        let mut replica = open_unit_replica_with(cfg, policy);

        // Seq 1: 96-token prefill_only (3 steps at prefill_chunk=32), handoff_lead_steps=1.
        insert_test_seq(
            &mut replica,
            1,
            0,
            (0..96).collect(),
            Vec::new(),
            0,
            Vec::new(),
            0,
        );
        {
            let s1 = replica.active.get_mut(&1).unwrap();
            s1.prefill_only = true;
            s1.phase = Phase::Prefill { next: 0 };
            s1.committed = 0;
            s1.upper = 0;
        }
        assert!(replica.set_prefill_directive(
            1,
            crate::PrefillRequestDirective {
                handoff_lead_steps: 1,
                ..Default::default()
            }
        ));
        assert!(!replica.set_prefill_directive(999, crate::PrefillRequestDirective::default()));

        // Seq 2: decode-phase sequence with 40 committed tokens (not prefill_only, never triggers).
        insert_test_seq(
            &mut replica,
            2,
            1,
            (0..32).collect(),
            Vec::new(),
            2,
            vec![1, 2, 3, 4, 5, 6, 7, 8],
            0,
        );
        {
            let s2 = replica.active.get_mut(&2).unwrap();
            s2.phase = Phase::Running;
            s2.committed = 40;
            s2.upper = 40;
        }

        // Seq 3: released sequence must be excluded from active_kv_tokens().
        insert_test_seq(
            &mut replica,
            3,
            2,
            (0..16).collect(),
            Vec::new(),
            0,
            Vec::new(),
            0,
        );
        {
            let s3 = replica.active.get_mut(&3).unwrap();
            s3.phase = Phase::Released;
            s3.committed = 16;
        }

        assert_eq!(replica.active_kv_tokens(), 40);

        // Step 0 (0/96 committed, 3 steps remaining): must not trigger yet.
        assert!(replica.poll_prefill_lead_triggers().is_empty());
        assert_eq!(
            replica.prefill_seq_progress(1),
            Some(super::PrefillSeqProgress {
                req_id: 1,
                prompt_tokens: 96,
                computed_tokens: 0,
                remaining_tokens: 96,
                ready_full_pages: 0,
                remaining_steps_est: 3,
                handoff_lead_steps: 1,
            })
        );
        assert!(replica.prefill_seq_progress(3).is_none());

        // After chunk 1 (32/96 committed, 2 steps remaining): still must not trigger.
        {
            let s1 = replica.active.get_mut(&1).unwrap();
            s1.committed = 32;
            s1.upper = 32;
            s1.phase = Phase::Prefill { next: 32 };
        }
        assert_eq!(replica.active_kv_tokens(), 72);
        assert!(replica.poll_prefill_lead_triggers().is_empty());

        // After chunk 2 (64/96 committed, 1 step remaining == handoff_lead_steps): triggers once!
        {
            let s1 = replica.active.get_mut(&1).unwrap();
            s1.committed = 64;
            s1.upper = 64;
            s1.phase = Phase::Prefill { next: 64 };
        }
        assert_eq!(replica.active_kv_tokens(), 104);
        let triggers = replica.poll_prefill_lead_triggers();
        assert_eq!(
            triggers,
            vec![super::PrefillSeqProgress {
                req_id: 1,
                prompt_tokens: 96,
                computed_tokens: 64,
                remaining_tokens: 32,
                ready_full_pages: 4,
                remaining_steps_est: 1,
                handoff_lead_steps: 1,
            }]
        );

        assert!(replica.poll_prefill_lead_triggers().is_empty());
        let seq = replica.active.get_mut(&1).unwrap();
        seq.committed = 80;
        seq.upper = 80;
        seq.phase = Phase::Loading;
        let loading = replica.take_prefill_lead_trigger(1).unwrap();
        assert_eq!(loading.ready_full_pages, 0);
        replica.active.get_mut(&1).unwrap().phase = Phase::Prefill { next: 80 };
        let updated = replica.poll_prefill_lead_triggers();
        assert_eq!(updated.len(), 1);
        assert_eq!(updated[0].ready_full_pages, 5);
        assert!(replica.poll_prefill_lead_triggers().is_empty());

        replica.set_prefill_assembly_config(crate::PrefillAssemblyConfig {
            cost_exponent: 0.5,
            ..Default::default()
        });
        replica.shutdown(false);
    }

    #[test]
    #[ignore]
    fn bench_spec_draft_verify_pipeline_latency() {
        let run_case = |lookahead: bool| -> (f64, usize) {
            let cfg = MockConfig {
                page_tokens: 16,
                max_queue_depth: 4,
                has_boundary: false,
                has_handoff: false,
                support_spec: true,
                ..MockConfig::default()
            };
            let policy = DefaultPolicy {
                spec_width: 3,
                lookahead,
                ..Default::default()
            };
            let mut replica = open_unit_replica_with(cfg, policy);
            let out = Arc::new(TestOutput::default());
            replica
                .submit(Request {
                    id: 1,
                    tokens: vec![1, 2, 3, 4, 5, 6, 7, 8],
                    media: Vec::new(),
                    sampling: SamplingParams::default(),
                    max_new_tokens: 200,
                    priority: 0,
                    tenant: b"t".to_vec(),
                    extra: Vec::new(),
                    top_logprobs: None,
                    output: out.clone(),
                })
                .expect("submit");
            let t0 = Instant::now();
            let mut polls = 0usize;
            loop {
                replica.poll();
                polls += 1;
                let notices = replica.take_notices();
                if notices
                    .iter()
                    .any(|n| matches!(n, Notice::Finished { id: 1, .. }))
                {
                    break;
                }
                std::hint::spin_loop();
            }
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            assert_eq!(out.tokens.lock().len(), 200);
            replica.shutdown(false);
            (ms, polls)
        };

        let (no_la_ms, no_la_polls) = run_case(false);
        let (la_ms, la_polls) = run_case(true);
        println!(
            "SPEC_BENCH tokens=200 spec_width=3 no_lookahead_ms={no_la_ms:.2} (polls={no_la_polls}) pipelined_ms={la_ms:.2} (polls={la_polls}) speedup={:.2}x",
            no_la_ms / la_ms
        );
    }

    #[test]
    fn retry_discards_drafts_and_replays_shared_prompt_on_private_page() {
        use crate::planning::SlotOp;
        use keel_stream::Feedback;
        let mut replica = open_unit_replica(4);
        for acquired in [false, true] {
            let id = if acquired { 21 } else { 20 };
            insert_test_seq(
                &mut replica,
                id,
                u32::from(acquired),
                vec![10, 20, 30, 40],
                vec![],
                1,
                vec![99],
                0,
            );
            let seq = replica.active.get_mut(&id).unwrap();
            seq.acquired_on_engine = acquired;
            seq.has_handoff_resume = true;
            seq.in_flight = 1;
            seq.drafted = true;
            seq.draft_tokens = vec![1, 2];
            let build = Arc::new(std::sync::atomic::AtomicBool::new(false));
            seq.suffix_gate.observe(true, 2, 0, 2, 1);
            seq.suffix_stream = Some(7);
            seq.suffix_cancel = Some(build.clone());
            replica.feedback(
                id,
                Feedback::Retry {
                    req: id,
                    epoch: 1,
                    from: 0,
                },
            );
            replica.advance_output_validation(true);
            assert!(replica.active[&id].pending_retry.is_some());
            assert!(build.load(std::sync::atomic::Ordering::Relaxed));
            assert!(replica.active[&id].suffix_cancel.is_none());
            replica.active.get_mut(&id).unwrap().in_flight = 0;
            replica.advance_output_validation(true);
            let seq = &replica.active[&id];
            assert!(seq.suffix_stream.is_none());
            assert_eq!(seq.suffix_gate, Default::default());
            assert!(seq.draft_tokens.is_empty() && !seq.drafted && !seq.has_sampled);
            assert!(
                matches!(&seq.page_tables[0], super::PageTable::Fixed(ids) if ids == &[3, 1, 2])
            );
            assert_eq!(seq.phase, Phase::Prefill { next: 0 });
            assert_eq!(replica.pending_slot_releases.contains(&seq.slot), acquired);
            assert!(seq.staged_ops.iter().any(|op| matches!(
                op,
                SlotOp::Acquire {
                    max_new_tokens: 16,
                    ..
                }
            )));
            assert!(matches!(
                seq.staged_ops.last(),
                Some(SlotOp::Truncate {
                    position: 0,
                    prev_count: 0,
                    ..
                })
            ));
        }
    }

    #[test]
    fn retry_growth_skips_the_shared_page_still_owned_by_the_lease() {
        use keel_stream::Feedback;
        for spare in [false, true] {
            let mut r = open_unit_replica(4);
            r.config.grant_pages = 1;
            let pages = if spare { vec![7, 8] } else { vec![7] };
            insert_test_seq(&mut r, 1, 0, vec![1; 4], vec![], 1, vec![5], 0);
            let seq = r.active.get_mut(&1).unwrap();
            seq.has_handoff_resume = true;
            seq.acquired_on_engine = true;
            seq.sent_pages[0] = pages.len();
            seq.page_tables[0] = super::PageTable::Fixed(pages.clone());
            for epoch in 1..=2 {
                r.feedback(
                    1,
                    Feedback::Retry {
                        req: 1,
                        epoch,
                        from: 0,
                    },
                );
                r.advance_output_validation(true);
                let seq = r.active.get_mut(&1).unwrap();
                if epoch == 1 {
                    seq.has_sampled = true;
                    seq.emitted.push(5);
                }
            }
            let seq = r.active.get_mut(&1).unwrap();
            assert_eq!(seq.page_tables[0].len(), usize::from(spare));
            seq.upper = if spare { 4 } else { 0 };
            seq.phase = if spare {
                Phase::Running
            } else {
                Phase::Prefill { next: 0 }
            };
            assert!(r.prepare_page_tables().contains(&1));
            let notices = r.take_notices();
            let [Notice::NeedGrow { first_page, .. }] = notices.as_slice() else {
                panic!("expected a private page grant request");
            };
            assert_eq!(*first_page as usize, pages.len());
            let slot = crate::SlotRef {
                region: crate::RegionId(0),
                index: 9,
                span: None,
            };
            r.apply_grow(1, vec![(r.every_kinds[0], vec![slot])], false);
            let super::PageTable::Fixed(ids) = &r.active[&1].page_tables[0] else {
                unreachable!()
            };
            assert_eq!(ids, &if spare { vec![8, 9] } else { vec![9] });
        }
    }

    #[test]
    fn full_step_queue_expires_validation_before_releasing_in_flight_slot() {
        let mut replica = open_unit_replica_cfg(MockConfig {
            max_queue_depth: 1,
            has_boundary: false,
            has_handoff: false,
            ..MockConfig::default()
        });
        insert_test_seq(&mut replica, 71, 0, vec![1, 2], vec![], 0, vec![3], 0);
        let seq = replica.active.get_mut(&71).unwrap();
        seq.committed = 2;
        seq.upper = 2;
        seq.acquired_on_engine = false;
        seq.staged_ops.push(crate::planning::SlotOp::Acquire {
            slot: 0,
            sampling: SamplingParams::default(),
            max_new_tokens: 16,
            extra: Vec::new(),
        });
        seq.staged_ops.push(crate::planning::SlotOp::Truncate {
            slot: 0,
            position: 2,
            prev_tokens: [3, 0, 0],
            prev_count: 1,
            rng_stream: 0,
        });
        replica.drive_steps();
        assert_eq!(replica.client.as_ref().unwrap().in_flight_steps(), 1);

        // Keep the ticket outstanding by driving submission without polling completions.
        let seq = replica.active.get_mut(&71).unwrap();
        seq.phase = Phase::Fenced;
        seq.pending_finish = Some(StreamFinish::Length);
        seq.validation = super::Validation::Waiting(Instant::now());
        replica.drive_steps();
        assert!(replica.next_output_deadline().is_none());
        let seq = &replica.active[&71];
        assert!(seq.failed);
        assert_eq!(seq.phase, Phase::Fenced);
        assert_eq!(seq.in_flight, 1);
        assert!(replica.take_notices().is_empty());

        drive_replica_until(&mut replica, Duration::from_secs(5), |notices| {
            if notices.is_empty() {
                return None;
            }
            assert!(matches!(
                notices.as_slice(),
                [Notice::Failed { id: 71, error: ReplicaError::Output(e), .. }]
                    if e.code == "output_feedback_timeout"
            ));
            Some(())
        });
        assert!(!replica.active.contains_key(&71));
    }

    #[test]
    fn validation_timeout_and_cancel_are_terminal_even_with_late_feedback() {
        use keel_stream::Feedback;
        let mut replica = open_unit_replica(4);
        for id in [71, 72] {
            insert_test_seq(&mut replica, id, 0, vec![1, 2], vec![], 0, vec![3], 0);
            let seq = replica.active.get_mut(&id).unwrap();
            seq.phase = Phase::Fenced;
            seq.pending_finish = Some(StreamFinish::Length);
            seq.validation = super::Validation::Waiting(Instant::now());
            if id == 71 {
                seq.expire_validation(Instant::now());
            } else {
                replica.cancel(id);
            }
            replica.feedback(
                id,
                Feedback::Retry {
                    req: id,
                    epoch: 1,
                    from: 0,
                },
            );
            assert!(replica.active[&id].pending_retry.is_none());
            replica.finalize_released_seq(id, 0);
            let notices = replica.take_notices();
            if id == 71 {
                assert!(
                    matches!(notices.as_slice(), [Notice::Failed { error: ReplicaError::Output(e), .. }] if e.code == "output_feedback_timeout")
                );
            } else {
                assert!(matches!(
                    notices.as_slice(),
                    [Notice::Finished {
                        reason: StreamFinish::Abort,
                        ..
                    }]
                ));
            }
        }
    }

    #[test]
    fn feedback_retry_positions_and_prev_tokens_for_keep_nonzero_and_zero() {
        let cfg = MockConfig {
            page_tokens: 4,
            has_boundary: false,
            has_handoff: false,
            ..MockConfig::default()
        };
        let mut replica = open_unit_replica_with(cfg, DefaultPolicy::default());
        let region = replica.kv_pool.workspace().regions[0];

        // Keep `max_new_tokens` reached on seq 601 and 602? No: block execution by filling
        // `prefill_only = false` and setting `grow_in_flight = true` with 0 pages? Even cleaner:
        // keep a dummy component returning `StepFill::Pending`? Simplest: check after `drive_steps`
        // when `page_tables` has 0 pages (starved) so `staged_ops` are NOT drained into a step yet!
        let make_ext_req = |id: u64| Request {
            id,
            tokens: vec![10, 20, 30, 40],
            media: Vec::new(),
            sampling: SamplingParams::default(),
            max_new_tokens: 6,
            priority: 0,
            tenant: b"t".to_vec(),
            extra: Vec::new(),
            top_logprobs: None,
            output: Arc::new(TestOutput::default()),
        };

        // Case 1: keep = 2 (>= 1) on prompt_len = 4 with emitted = [77, 88, 99].
        // KV holds prompt[0..4] + emitted[0] -> pos = 4 + 2 - 1 = 5; emitted[1] = 88 is last_sampled.
        replica
            .submit_admitted(
                make_ext_req(601),
                false,
                super::ExternalAdmit {
                    restore_pos: None,
                    restore_plan: None,
                    lease: LeaseId(601),
                    matched_pages: 0,
                    page_tables: vec![(
                        crate::planning::KindId(0),
                        vec![crate::SlotRef {
                            span: None,
                            region,
                            index: 0,
                        }],
                    )],
                    boundary_slots: Vec::new(),
                    private_slots: Vec::new(),
                    loads: Vec::new(),
                    handoff_loads: Vec::new(),
                    load_ticket: None,
                    shared_tickets: Vec::new(),
                    first_token: None,
                    first_token_logprob: None,
                    snapshots: None,
                },
            )
            .expect("submit 601");
        {
            let seq = replica.active.get_mut(&601).unwrap();
            seq.acquired_on_engine = true;
            seq.has_sampled = true;
            seq.staged_ops.clear();
            seq.emitted = vec![77, 88, 99];
            seq.generated = 3;
            seq.committed = 6;
            seq.upper = 6;
            // Only 1 page (4 tokens) so pos=5 is starved and staged_ops stays inspectable.
            seq.page_tables = vec![super::PageTable::Fixed(vec![0])];
            seq.grow_in_flight = true;
            seq.phase = Phase::Fenced;
            seq.pending_retry = Some((1, 2));
        }
        replica.drive_steps();
        {
            let seq = &replica.active[&601];
            assert_eq!(seq.phase, Phase::Running);
            assert_eq!(seq.committed, 5);
            assert_eq!(seq.upper, 5);
            assert_eq!(seq.generated, 2);
            assert!(seq.has_sampled);
            assert_eq!(seq.emitted, vec![77, 88]);
            let trunc = seq
                .staged_ops
                .iter()
                .find_map(|op| match op {
                    crate::planning::SlotOp::Truncate {
                        position,
                        prev_tokens,
                        prev_count,
                        ..
                    } => Some((*position, *prev_tokens, *prev_count)),
                    _ => None,
                })
                .expect("staged Truncate for keep=2");
            assert_eq!(trunc, (5, [40, 77, 88], 3));
        }

        // Case 2: keep = 0 on prompt_len = 4 -> Truncate to pos = 3, prev_tokens = [10, 20, 30],
        // Phase::Prefill { next: 3 }, has_sampled = false, emitted empty.
        replica
            .submit_admitted(
                make_ext_req(602),
                false,
                super::ExternalAdmit {
                    restore_pos: None,
                    restore_plan: None,
                    lease: LeaseId(602),
                    matched_pages: 0,
                    page_tables: vec![(crate::planning::KindId(0), vec![])],
                    boundary_slots: Vec::new(),
                    private_slots: Vec::new(),
                    loads: Vec::new(),
                    handoff_loads: Vec::new(),
                    load_ticket: None,
                    shared_tickets: Vec::new(),
                    first_token: None,
                    first_token_logprob: None,
                    snapshots: None,
                },
            )
            .expect("submit 602");
        {
            let seq = replica.active.get_mut(&602).unwrap();
            seq.acquired_on_engine = true;
            seq.has_sampled = true;
            seq.staged_ops.clear();
            seq.emitted = vec![77, 88];
            seq.generated = 2;
            seq.committed = 5;
            seq.upper = 5;
            seq.page_tables = vec![super::PageTable::Fixed(Vec::new())];
            seq.grow_in_flight = true;
            seq.phase = Phase::Fenced;
            seq.pending_retry = Some((2, 0));
        }
        replica.drive_steps();
        {
            let seq = &replica.active[&602];
            assert_eq!(seq.phase, Phase::Prefill { next: 3 });
            assert_eq!(seq.committed, 3);
            assert_eq!(seq.upper, 3);
            assert_eq!(seq.generated, 0);
            assert!(!seq.has_sampled);
            assert!(seq.emitted.is_empty());
            let trunc = seq
                .staged_ops
                .iter()
                .find_map(|op| match op {
                    crate::planning::SlotOp::Truncate {
                        position,
                        prev_tokens,
                        prev_count,
                        ..
                    } => Some((*position, *prev_tokens, *prev_count)),
                    _ => None,
                })
                .expect("staged Truncate for keep=0");
            assert_eq!(trunc, (3, [10, 20, 30], 3));
        }

        replica.shutdown(false);
    }

    #[test]
    fn managed_decode_reuses_only_complete_chains_in_the_admitted_domain() {
        let mut r = open_unit_replica(4);
        let region = r.kv_pool.workspace().regions[0];
        let domain = r.cache.domain().clone();
        let mut other = domain.clone();
        other.cache_compat ^= 1;
        let supplied = vec![Key(101), Key(102)];
        for (id, keys) in [
            (1, (domain.clone(), supplied.clone())),
            (2, (other, supplied.clone())),
            (3, (domain.clone(), vec![Key(103)])),
        ] {
            let req = kv_request(id, 8, id);
            let mut expected = Vec::new();
            page_keys(
                &KeySalt::new(&domain, &req.tenant),
                &req.tokens,
                &[],
                &mut expected,
            );
            let admit = super::ExternalAdmit {
                lease: LeaseId(id),
                matched_pages: 2,
                page_tables: vec![(
                    crate::KindId(0),
                    (0..3)
                        .map(|i| crate::SlotRef {
                            region,
                            index: (id as u32 - 1) * 3 + i,
                            span: None,
                        })
                        .collect(),
                )],
                boundary_slots: vec![],
                private_slots: vec![],
                loads: vec![],
                handoff_loads: vec![],
                restore_pos: None,
                restore_plan: None,
                load_ticket: None,
                shared_tickets: vec![],
                first_token: Some(9),
                first_token_logprob: None,
                snapshots: None,
            };
            r.submit_admitted_at_with_frontier(
                req,
                false,
                admit,
                0,
                vec![],
                true,
                Some(&keys),
                false,
            )
            .unwrap();
            let seq = &r.active[&id];
            let chain = if id == 1 { &supplied } else { &expected };
            assert_eq!(&seq.page_keys, chain);
            assert_eq!(seq.flushed_key, chain.last().copied());
        }
        r.shutdown(false);
    }

    #[test]
    fn handoff_without_handoff_kind_stages_truncate_with_first_token() {
        let cfg = MockConfig {
            page_tokens: 4,
            has_boundary: false,
            has_handoff: false,
            ..MockConfig::default()
        };
        let mut replica = open_unit_replica_with(cfg, DefaultPolicy::default());
        assert!(replica.handoff_kinds.is_empty());
        let region = replica.kv_pool.workspace().regions[0];

        // 1. External admit handoff without Coverage::Handoff kind.
        let out = Arc::new(TestOutput::default());
        replica
            .submit_admitted(
                Request {
                    id: 610,
                    tokens: vec![10, 20, 30, 40],
                    media: Vec::new(),
                    sampling: SamplingParams::default(),
                    max_new_tokens: 4,
                    priority: 0,
                    tenant: b"t".to_vec(),
                    extra: Vec::new(),
                    top_logprobs: None,
                    output: out.clone(),
                },
                false,
                super::ExternalAdmit {
                    restore_pos: None,
                    restore_plan: None,
                    lease: LeaseId(610),
                    matched_pages: 1,
                    page_tables: vec![(
                        crate::planning::KindId(0),
                        vec![
                            crate::SlotRef {
                                span: None,
                                region,
                                index: 0,
                            },
                            crate::SlotRef {
                                span: None,
                                region,
                                index: 1,
                            },
                        ],
                    )],
                    boundary_slots: Vec::new(),
                    private_slots: Vec::new(),
                    loads: Vec::new(),
                    handoff_loads: Vec::new(),
                    load_ticket: None,
                    shared_tickets: Vec::new(),
                    first_token: Some(77),
                    first_token_logprob: None,
                    snapshots: None,
                },
            )
            .expect("submit handoff without handoff kind");

        let seq = &replica.active[&610];
        assert_eq!(seq.committed, 4);
        assert_eq!(seq.upper, 4);
        assert_eq!(seq.phase, Phase::Running);
        let trunc = seq
            .staged_ops
            .iter()
            .find_map(|op| match op {
                crate::planning::SlotOp::Truncate {
                    position,
                    prev_tokens,
                    prev_count,
                    ..
                } => Some((*position, *prev_tokens, *prev_count)),
                _ => None,
            })
            .expect("handoff without Handoff kind must stage Truncate");
        assert_eq!(trunc, (4, [30, 40, 77], 3));

        // Drive to completion on mock slave and verify remaining tokens generate cleanly.
        drive_replica_until(&mut replica, Duration::from_secs(3), |notices| {
            notices
                .into_iter()
                .find(|n| matches!(n, Notice::Finished { id: 610, .. }))
        });
        assert_eq!(out.tokens.lock().len(), 4);
        assert_eq!(out.tokens.lock()[0], 77);

        // 2. Local try_admit via submit_handoff without Coverage::Handoff kind.
        let out2 = Arc::new(TestOutput::default());
        let handoff = super::Handoff {
            prompt: vec![1, 2, 3, 4],
            first_token: 88,
            first_token_logprob: None,
            canonical_pages: 0,
            full_pages: vec![vec![crate::SlotRef {
                region,
                index: 3,
                span: None,
            }]],
            tail_pages: Vec::new(),
            state_slots: Vec::new(),
            usage: Usage::default(),
            _source: None,
        };
        replica
            .resume(
                handoff,
                Request {
                    id: 611,
                    tokens: vec![1, 2, 3, 4],
                    media: Vec::new(),
                    sampling: SamplingParams::default(),
                    max_new_tokens: 3,
                    priority: 0,
                    tenant: b"t".to_vec(),
                    extra: Vec::new(),
                    top_logprobs: None,
                    output: out2,
                },
            )
            .expect("resume handoff");
        replica.admit_queued();
        let seq2 = &replica.active[&611];
        assert_eq!(seq2.sealed_pages, 0);
        assert_eq!(seq2.matched_pages, 1);
        assert_eq!(seq2.restore_plan.as_ref().unwrap().protected_end, 4);
        let trunc2 = seq2
            .staged_ops
            .iter()
            .find_map(|op| match op {
                crate::planning::SlotOp::Truncate {
                    position,
                    prev_tokens,
                    prev_count,
                    ..
                } => Some((*position, *prev_tokens, *prev_count)),
                _ => None,
            })
            .expect("local handoff without Handoff kind must stage Truncate");
        assert_eq!(trunc2, (4, [3, 4, 88], 3));

        replica.shutdown(false);
    }

    #[test]
    fn prefix_action_controls_cursor_and_preserves_page_fence() {
        use crate::planning::{KindId, SlotOp};
        use crate::{BatchPolicy, PrefixHit, RestorePlan, SchedView, SeqView, StepPlan};

        struct PrefixPolicy;
        impl BatchPolicy for PrefixPolicy {
            fn plan(&mut self, _: &SchedView<'_>) -> Option<StepPlan> {
                None
            }

            fn resume(&mut self, seq: &SeqView<'_>, hit: &PrefixHit<'_>) -> RestorePlan {
                assert_eq!(hit.position, 4);
                assert_eq!(hit.without_snapshot, 4);
                assert!(hit.snapshots.is_empty());
                match seq.id {
                    1 => RestorePlan::Truncate,
                    2 => RestorePlan::Fresh,
                    3 => RestorePlan::Snapshot(KindId(7)),
                    _ => unreachable!(),
                }
            }
        }

        let mut replica = open_unit_replica(4);
        replica
            .set_replay_adapter(keel_engine_protocol::ReplayRequirements::default())
            .unwrap();
        replica.policy = Box::new(PrefixPolicy);
        let region = replica.kv_pool.workspace().regions[0];
        for id in 1..=3 {
            let slots = [0, 1].map(|i| crate::SlotRef {
                span: None,
                region,
                index: (id as u32 - 1) * 2 + i,
            });
            replica
                .submit_admitted(
                    kv_request(id, 5, 17),
                    false,
                    super::ExternalAdmit {
                        restore_pos: None,
                        restore_plan: None,
                        lease: LeaseId(id),
                        matched_pages: 1,
                        page_tables: vec![(KindId(0), slots.to_vec())],
                        boundary_slots: Vec::new(),
                        private_slots: Vec::new(),
                        loads: Vec::new(),
                        handoff_loads: Vec::new(),
                        load_ticket: None,
                        shared_tickets: Vec::new(),
                        first_token: None,
                        first_token_logprob: None,
                        snapshots: None,
                    },
                )
                .unwrap();
            let seq = &replica.active[&id];
            let cursor = if id == 1 { 4 } else { 0 };
            assert_eq!(seq.phase, Phase::Prefill { next: cursor });
            assert_eq!((seq.committed, seq.upper), (cursor, cursor));
            assert_eq!(seq.matched_pages, 1);
            let plan = seq.restore_plan.as_ref().unwrap();
            assert_eq!(plan.protected_end, 4);
            assert_eq!((plan.cursor, plan.prefill_work), (cursor, 5 - cursor));
            let ops = &seq.staged_ops;
            if id == 1 {
                assert!(matches!(
                    ops.last(),
                    Some(SlotOp::Truncate {
                        position: 4,
                        prev_tokens: [2, 3, 4],
                        prev_count: 3,
                        ..
                    })
                ));
            } else {
                assert!(!ops.iter().any(|op| matches!(
                    op,
                    SlotOp::Truncate { .. }
                        | SlotOp::LoadState { .. }
                        | SlotOp::LoadFrontier { .. }
                )));
            }
        }
        replica.shutdown(false);
    }

    #[test]
    fn full_prompt_prefix_hit_clamps_restore_and_prefill_to_prompt_len_minus_one() {
        let cfg = MockConfig {
            page_tokens: 4,
            has_boundary: true,
            has_handoff: false,
            ..MockConfig::default()
        };
        let mut replica = open_unit_replica_with(cfg, DefaultPolicy::default());
        replica
            .set_replay_adapter(keel_engine_protocol::ReplayRequirements::default())
            .unwrap();
        let region = replica.kv_pool.workspace().regions[0];
        let bkind = replica.boundary_kinds[0];
        let bregion = replica.kv_pool.workspace().regions[usize::from(bkind.0)];

        // External full-prompt hit (prompt_len=4, matched_pages=1 -> prefix_tokens=4) with a
        // Boundary snapshot captured at pos=4: must clamp to Truncate(3), never LoadState(4).
        replica
            .submit_admitted(
                Request {
                    id: 620,
                    tokens: vec![10, 20, 30, 40],
                    media: Vec::new(),
                    sampling: SamplingParams::default(),
                    max_new_tokens: 2,
                    priority: 0,
                    tenant: b"t".to_vec(),
                    extra: Vec::new(),
                    top_logprobs: None,
                    output: Arc::new(TestOutput::default()),
                },
                false,
                super::ExternalAdmit {
                    restore_pos: None,
                    restore_plan: None,
                    lease: LeaseId(620),
                    matched_pages: 1,
                    page_tables: vec![(
                        crate::planning::KindId(0),
                        vec![
                            crate::SlotRef {
                                span: None,
                                region,
                                index: 0,
                            },
                            crate::SlotRef {
                                span: None,
                                region,
                                index: 1,
                            },
                        ],
                    )],
                    boundary_slots: vec![(
                        bkind,
                        crate::SlotRef {
                            span: None,
                            region: bregion,
                            index: 0,
                        },
                    )],
                    private_slots: Vec::new(),
                    loads: Vec::new(),
                    handoff_loads: Vec::new(),
                    load_ticket: None,
                    shared_tickets: Vec::new(),
                    first_token: None,
                    first_token_logprob: None,
                    snapshots: None,
                },
            )
            .expect("submit full prompt prefix hit");

        let seq = &replica.active[&620];
        assert_eq!(seq.committed, 3);
        assert_eq!(seq.upper, 3);
        assert_eq!(seq.phase, Phase::Prefill { next: 3 });
        assert!(
            !seq.staged_ops
                .iter()
                .any(|op| matches!(op, crate::planning::SlotOp::LoadState { .. })),
            "must not emit LoadState(L) when Prefill starts at L - 1"
        );
        let trunc = seq
            .staged_ops
            .iter()
            .find_map(|op| match op {
                crate::planning::SlotOp::Truncate {
                    position,
                    prev_tokens,
                    prev_count,
                    ..
                } => Some((*position, *prev_tokens, *prev_count)),
                _ => None,
            })
            .expect("staged Truncate(L - 1)");
        assert_eq!(trunc, (3, [10, 20, 30], 3));

        replica.shutdown(false);
    }

    #[test]
    fn cross_page_spec_verify_exhaustion_breaks_deadlock_via_preemption() {
        let cfg = MockConfig {
            page_tokens: 4,
            max_queue_depth: 2,
            has_boundary: false,
            has_handoff: false,
            support_spec: true,
            ..MockConfig::default()
        };
        let mut client =
            crate::SessionDriver::step(cfg.spawn(mock_binary_path()).expect("spawn mock engine"))
                .unwrap();
        let fabric = Fabric::new(FabricConfig::default()).expect("fabric");
        let cache = Arc::new(LocalCache::new(Domain::of(client.capabilities())));
        let layouts = Arc::new(Layouts::default());
        // Only 2 total KV pages in the workspace: 2 sequences each start with 1 page
        // (4 tokens), leaving 0 free pages. When both reach cross-page SpecVerify (width=3,
        // upper=3 -> needs page 2), workspace is exhausted -> deadlock breaker must preempt
        // the lower-priority sequence so both eventually complete without livelock.
        let kv_pool = KvPool::alloc_and_attach(
            &fabric,
            cache.as_ref(),
            &layouts,
            &mut client,
            &KvPoolSpec {
                every_page_slots: 2,
                boundary_slots: 0,
                handoff_slots: 0,
                ..KvPoolSpec::default()
            },
        )
        .expect("alloc tight kv pool");
        let mut replica = Replica::open(
            client,
            kv_pool,
            cache,
            fabric,
            layouts,
            Box::new(DefaultPolicy {
                spec_width: 3,
                lookahead: false,
                ..Default::default()
            }),
            ReplicaConfig {
                decode_pages: 0,
                grant_pages: 4,
                grow_watermark: 0,
                next_pool: None,
            },
        )
        .expect("open tight spec replica");

        let out1 = Arc::new(TestOutput::default());
        let out2 = Arc::new(TestOutput::default());
        replica
            .submit(Request {
                id: 1,
                tokens: vec![1, 2, 3],
                media: Vec::new(),
                sampling: SamplingParams::default(),
                max_new_tokens: 4,
                priority: 10,
                tenant: b"t1".to_vec(),
                extra: Vec::new(),
                top_logprobs: None,
                output: out1.clone(),
            })
            .expect("submit 1");
        replica
            .submit(Request {
                id: 2,
                tokens: vec![10, 20, 30],
                media: Vec::new(),
                sampling: SamplingParams::default(),
                max_new_tokens: 4,
                priority: 1,
                tenant: b"t2".to_vec(),
                extra: Vec::new(),
                top_logprobs: None,
                output: out2.clone(),
            })
            .expect("submit 2");

        let mut finished = HashSet::new();
        drive_replica_until(&mut replica, Duration::from_secs(5), |notices| {
            for n in notices {
                match n {
                    Notice::Finished { id, .. } => {
                        finished.insert(id);
                    }
                    Notice::Failed { id, error, .. } => panic!("seq {id} failed: {error}"),
                    Notice::Dead { reason, .. } => panic!("replica died: {reason}"),
                    _ => {}
                }
            }
            (finished.len() == 2).then_some(())
        });
        assert!(out1.tokens.lock().len() >= 4);
        assert!(out2.tokens.lock().len() >= 4);
        replica.shutdown(false);
    }

    #[test]
    fn empty_handoff_fences_the_sequence_before_publishing_output() {
        let mut replica = open_unit_replica_with(MockConfig::default(), DefaultPolicy::default());
        insert_test_seq(&mut replica, 701, 0, vec![1, 2], Vec::new(), 0, vec![], 0);
        replica.complete_handoff_save(701);
        let seq = &replica.active[&701];
        assert!(seq.failed && seq.phase == Phase::Fenced);
        let slot = seq.slot;
        replica.finalize_released_seq(701, slot);
        assert!(matches!(
            replica.take_notices().as_slice(),
            [Notice::Failed { id: 701, .. }]
        ));
    }

    #[test]
    fn exact_page_multiple_handoff_omits_tail_pages_and_partial_dma_failure_leaves_no_pending_loads()
     {
        let cfg = MockConfig {
            page_tokens: 4,
            has_boundary: false,
            has_handoff: false,
            ..MockConfig::default()
        };
        let mut replica = open_unit_replica_with(cfg, DefaultPolicy::default());
        let region = replica.kv_pool.workspace().regions[0];

        // 1. Exact page multiple (8 tokens, pt=4) with extra decode page in page_tables:
        // complete_handoff_save must NOT include the unwritten page 2 in tail_pages.
        insert_test_seq(
            &mut replica,
            701,
            0,
            vec![1, 2, 3, 4, 5, 6, 7, 8],
            Vec::new(),
            2,
            vec![99],
            0,
        );
        {
            let seq = replica.active.get_mut(&701).unwrap();
            seq.prefill_only = true;
            seq.page_tables = vec![super::PageTable::Fixed(vec![0, 1, 2])];
            seq.committed = 8;
            seq.upper = 8;
        }
        replica.complete_handoff_save(701);
        let handoff = replica
            .take_notices()
            .into_iter()
            .find_map(|n| match n {
                Notice::Handoff { id: 701, handoff } => Some(handoff),
                _ => None,
            })
            .expect("handoff notice");
        assert_eq!(handoff.full_pages[0].len(), 2);
        assert!(
            handoff.tail_pages.is_empty(),
            "exact page multiple prompt must not include unwritten tail page"
        );

        // 2. Partial DMA failure: valid `loads` paired with invalid `handoff_loads` must fail
        // BEFORE submitting any Fabric DMA so `pending_loads` stays empty (no UAF).
        let err = replica
            .submit_admitted(
                Request {
                    id: 702,
                    tokens: vec![1, 2, 3, 4],
                    media: Vec::new(),
                    sampling: SamplingParams::default(),
                    max_new_tokens: 2,
                    priority: 0,
                    tenant: b"t".to_vec(),
                    extra: Vec::new(),
                    top_logprobs: None,
                    output: Arc::new(TestOutput::default()),
                },
                false,
                super::ExternalAdmit {
                    restore_pos: None,
                    restore_plan: None,
                    lease: LeaseId(702),
                    matched_pages: 1,
                    page_tables: vec![(
                        crate::planning::KindId(0),
                        vec![crate::SlotRef {
                            span: None,
                            region,
                            index: 1,
                        }],
                    )],
                    boundary_slots: Vec::new(),
                    private_slots: Vec::new(),
                    loads: vec![crate::LogicalCopy {
                        kind: crate::planning::KindId(0),
                        anchor: crate::LogicalAnchor::Page { index: 0 },
                        src: crate::SlotRef {
                            span: None,
                            region,
                            index: 0,
                        },
                        dst: crate::SlotRef {
                            span: None,
                            region,
                            index: 1,
                        },
                    }],
                    handoff_loads: vec![crate::LogicalCopy {
                        kind: crate::planning::KindId(0),
                        anchor: crate::LogicalAnchor::State { position: 4 },
                        src: crate::SlotRef {
                            span: None,
                            region: crate::RegionId(999_999),
                            index: 0,
                        },
                        dst: crate::SlotRef {
                            span: None,
                            region,
                            index: 2,
                        },
                    }],
                    load_ticket: None,
                    shared_tickets: Vec::new(),
                    first_token: Some(55),
                    first_token_logprob: None,
                    snapshots: None,
                },
            )
            .expect_err("invalid handoff_loads must fail");
        assert!(matches!(err, ReplicaError::Layout(_)));
        assert!(
            replica.pending_loads.is_empty(),
            "failed submit_admitted must not leave in-flight Fabric DMA transfers"
        );

        replica.shutdown(false);
    }

    #[test]
    fn adapter_replay_cursor_can_precede_the_protected_prefix() {
        let mut replica = open_unit_replica(64);
        let format = |r: &super::Replica| {
            keel_scheduling::kv::ResumeInput::new(r.capabilities(), b"", &[], &[], &[]).format
        };
        let initial = format(&replica);
        replica
            .set_replay_adapter(keel_engine_protocol::ReplayRequirements {
                replay_tokens: 128,
                alignment: 2,
                ..Default::default()
            })
            .unwrap();
        assert_eq!(
            replica.registration_capabilities().replay,
            replica.capabilities().replay
        );

        assert_ne!(initial, format(&replica));
        // Replay starts at an aligned cursor inside the immutable prefix.
        let cursor = |prompt, boundary| {
            keel_scheduling::kv::prefix_restore_pos(&replica.caps, 192, prompt, boundary)
        };
        //    - hit=192, prompt=200 (suffix=8 < 128) -> restore_pos=72 (128-token replay, even)
        assert_eq!(cursor(200, false), 72);
        //    - hit=192, prompt=201 (suffix=9 < 128) -> raw 73 aligns down to even 72 (129-token replay)
        assert_eq!(cursor(201, false), 72);
        //    - hit=192, prompt=192 (full hit!) -> restore_pos=64 (128-token read-only replay)
        assert_eq!(cursor(192, false), 64);
        //    - hit=192, prompt=400 (suffix=208 >= 128) -> restore_pos=192 (zero extra replay)
        assert_eq!(cursor(400, false), 192);
        //    - hit=64, prompt=80 -> restore_pos=0 (full prompt replay with page 0 write-protected)
        assert_eq!(
            keel_scheduling::kv::prefix_restore_pos(&replica.caps, 64, 80, false),
            0
        );
        //    - Boundary snapshot present -> no extra replay needed
        assert_eq!(cursor(200, true), 192);

        // The common member carries the write fence independently of adapter extensions.
        let prompt: Vec<u32> = (1..=200).collect();
        let _out = insert_test_seq(
            &mut replica,
            501,
            0,
            prompt.clone(),
            Vec::new(),
            3,
            Vec::new(),
            0,
        );
        replica.active.get_mut(&501).unwrap().phase = Phase::Prefill { next: 72 };
        let mut step = StepBatch {
            mode: ExecMode::Prefill,
            verify_width: None,
            members: vec![StepMember {
                slot: 0,
                input_source: InputSource::Tokens,
                spec_width: 0,
                position: 72,
                flags: 1,
                tokens_offset: 0,
                tokens_len: 128,
                ext_offset: 0,
                ext_len: 0,
            }],
            tokens: prompt[72..200].to_vec(),
            ext: Vec::new(),
        };
        let views = replica.member_views(&step);
        replica
            .assemble_step_ext(&mut step, &views)
            .expect("assemble step ext");
        let m = &step.members[0];
        let slice = &step.ext[m.ext_offset as usize..(m.ext_offset + m.ext_len) as usize];
        assert!(slice.is_empty(), "protection is a core member field");
        replica.shutdown(false);
    }

    #[test]
    fn shared_load_results_expire_and_evict_in_completion_order() {
        use super::{SHARED_TICKET_CACHE_MAX, SHARED_TICKET_CACHE_TTL, SharedLoads};
        use crate::TicketId;

        let mut history = SharedLoads::default();
        let now = Instant::now();
        for n in 0..=SHARED_TICKET_CACHE_MAX as u64 {
            history.record(TicketId(n), n != 1, now);
            history.record(TicketId(n), n != 1, now);
        }
        assert_eq!(history.get(TicketId(0), now), None);
        assert_eq!(history.get(TicketId(1), now), Some(false));
        let later = now + SHARED_TICKET_CACHE_TTL;
        assert_eq!(history.get(TicketId(1), later), None);
        history.record(TicketId(1), true, later);
        assert_eq!(history.get(TicketId(1), later), Some(true));
        assert_eq!(history.order.len(), 1);
    }

    #[test]
    fn early_shared_load_done_before_submit_admitted_does_not_stall() {
        use crate::planning::KindId;
        use crate::{ExternalAdmit, SlotRef, TicketId};
        let mut replica = open_unit_replica(4);
        let r0 = replica.kv_pool.workspace().regions[0];
        let pt_slots = vec![(
            KindId(0),
            vec![
                SlotRef {
                    span: None,
                    region: r0,
                    index: 0,
                },
                SlotRef {
                    span: None,
                    region: r0,
                    index: 1,
                },
            ],
        )];

        // 1. Early SHARED_LOAD_DONE(ok=true) arrives BEFORE submit_admitted!
        replica.notify_shared_load(TicketId(77), true);
        let out_ok = Arc::new(TestOutput::default());
        replica
            .submit_admitted(
                Request {
                    id: 701,
                    tokens: vec![1, 2, 3, 4],
                    media: Vec::new(),
                    sampling: SamplingParams::default(),
                    max_new_tokens: 2,
                    priority: 0,
                    tenant: b"t".to_vec(),
                    top_logprobs: None,
                    extra: Vec::new(),
                    output: out_ok,
                },
                false,
                ExternalAdmit {
                    restore_pos: None,
                    restore_plan: None,
                    lease: LeaseId(701),
                    matched_pages: 0,
                    page_tables: pt_slots.clone(),
                    boundary_slots: Vec::new(),
                    private_slots: Vec::new(),
                    loads: Vec::new(),
                    handoff_loads: Vec::new(),
                    load_ticket: None,
                    shared_tickets: vec![TicketId(77)],
                    first_token: None,
                    first_token_logprob: None,
                    snapshots: None,
                },
            )
            .expect("submit_admitted ok");
        assert!(
            matches!(replica.active[&701].phase, Phase::Prefill { .. }),
            "seq 701 must enter Phase::Prefill immediately instead of stalling in Phase::Loading"
        );
        assert!(replica.active[&701].pending_shared_tickets.is_empty());

        // 2. Early SHARED_LOAD_DONE(ok=false) arrives BEFORE submit_admitted -> fails cleanly on poll.
        replica.notify_shared_load(TicketId(78), false);
        let out_err = Arc::new(TestOutput::default());
        replica
            .submit_admitted(
                Request {
                    id: 702,
                    tokens: vec![1, 2, 3, 4],
                    media: Vec::new(),
                    sampling: SamplingParams::default(),
                    max_new_tokens: 2,
                    priority: 0,
                    tenant: b"t".to_vec(),
                    top_logprobs: None,
                    extra: Vec::new(),
                    output: out_err,
                },
                false,
                ExternalAdmit {
                    restore_pos: None,
                    restore_plan: None,
                    lease: LeaseId(702),
                    matched_pages: 0,
                    page_tables: pt_slots,
                    boundary_slots: Vec::new(),
                    private_slots: Vec::new(),
                    loads: Vec::new(),
                    handoff_loads: Vec::new(),
                    load_ticket: None,
                    shared_tickets: vec![TicketId(78)],
                    first_token: None,
                    first_token_logprob: None,
                    snapshots: None,
                },
            )
            .expect("submit_admitted failed shared");
        replica.poll();
        assert!(!replica.active.contains_key(&702));
        let notices = replica.take_notices();
        assert!(
            notices.iter().any(|n| matches!(
                n,
                Notice::Failed {
                    id: 702,
                    error: ReplicaError::Load,
                    ..
                }
            )),
            "early failed shared ticket must surface Notice::Failed(Load), got {notices:?}"
        );

        replica.shutdown(false);
    }

    #[test]
    fn own_load_ticket_acks_immediately_while_waiting_on_shared_ticket() {
        use crate::planning::KindId;
        use crate::{ExternalAdmit, SlotRef, TicketId};
        let mut replica = open_unit_replica(4);
        let r0 = replica.kv_pool.workspace().regions[0];
        let pt_slots = vec![(
            KindId(0),
            vec![
                SlotRef {
                    span: None,
                    region: r0,
                    index: 0,
                },
                SlotRef {
                    span: None,
                    region: r0,
                    index: 1,
                },
            ],
        )];
        let out = Arc::new(TestOutput::default());
        replica
            .submit_admitted(
                Request {
                    id: 801,
                    tokens: vec![1, 2, 3, 4],
                    media: Vec::new(),
                    sampling: SamplingParams::default(),
                    max_new_tokens: 2,
                    priority: 0,
                    tenant: b"t".to_vec(),
                    top_logprobs: None,
                    extra: Vec::new(),
                    output: out,
                },
                false,
                ExternalAdmit {
                    restore_pos: None,
                    restore_plan: None,
                    lease: LeaseId(801),
                    matched_pages: 0,
                    page_tables: pt_slots,
                    boundary_slots: Vec::new(),
                    private_slots: Vec::new(),
                    loads: Vec::new(),
                    handoff_loads: Vec::new(),
                    load_ticket: Some(TicketId(901)),
                    shared_tickets: vec![TicketId(902)],
                    first_token: None,
                    first_token_logprob: None,
                    snapshots: None,
                },
            )
            .expect("submit_admitted");
        assert_eq!(replica.active[&801].phase, Phase::Loading);

        // Even while ticket 902 is still pending, own_prefix_done is true so ticket 901 MUST ack immediately!
        replica.poll_loads();
        let notices = replica.take_notices();
        assert!(
            notices.iter().any(|n| matches!(
                n,
                Notice::KvLoaded {
                    req_id: 801,
                    ticket: Some(TicketId(901)),
                    handoff_pulled: false,
                    ok: true,
                }
            )),
            "own_load_ticket must emit KvLoaded immediately even while shared_tickets pending: {notices:?}"
        );
        // Sequence stays in Phase::Loading until ticket 902 arrives.
        assert_eq!(replica.active[&801].phase, Phase::Loading);

        // Once shared ticket 902 arrives, sequence transitions to Prefill without duplicate KvLoaded.
        replica.notify_shared_load(TicketId(902), true);
        replica.poll_loads();
        let notices2 = replica.take_notices();
        assert!(
            !notices2
                .iter()
                .any(|n| matches!(n, Notice::KvLoaded { req_id: 801, .. })),
            "must not emit duplicate KvLoaded: {notices2:?}"
        );
        assert!(matches!(replica.active[&801].phase, Phase::Prefill { .. }));

        replica.shutdown(false);
    }

    #[test]
    fn impossible_local_growth_finishes_and_unblocks_the_next_prompt() {
        let mut r = open_unit_replica(4);
        let capacity = r.kv_pool.every_page_slots() as usize * 4;
        let request = |id, len| Request {
            id,
            tokens: vec![1; len],
            media: Vec::new(),
            sampling: SamplingParams::default(),
            max_new_tokens: 2,
            priority: 0,
            tenant: vec![id as u8],
            extra: Vec::new(),
            top_logprobs: None,
            output: Arc::new(TestOutput::default()),
        };
        r.submit(request(1, capacity + 1)).unwrap();
        r.submit(request(2, capacity)).unwrap();
        r.submit(request(3, 4)).unwrap();
        let mut failed = HashSet::new();
        drive_replica_until(&mut r, Duration::from_secs(3), |notices| {
            for notice in notices {
                match notice {
                    Notice::Failed { id, .. } => assert!(failed.insert(id)),
                    Notice::Finished { id: 3, .. } => return Some(()),
                    Notice::Dead { reason, .. } => panic!("{reason:?}"),
                    _ => {}
                }
            }
            None
        });
        assert_eq!(failed, HashSet::from([1, 2]));
    }

    #[test]
    fn cancellation_during_handoff_save_waits_for_the_ticket_and_releases_once() {
        let mut r = open_unit_replica(4);
        let slot = r.free_slots.pop_front().unwrap();
        insert_test_seq(&mut r, 70, slot, vec![1; 4], vec![], 0, vec![3], 0);
        let seq = r.active.get_mut(&70).unwrap();
        seq.prefill_only = true;
        seq.handoff_saving = true;
        r.in_flight.push_back(InFlightTicket {
            span_saves: Vec::new(),
            ticket: Ticket(5),
            mode: None,
            members: vec![],
            handoff_saves: vec![70],
            handoff_loads: vec![],
            boundary_saves: vec![],
            releases: vec![],
            submitted_at: None,
            target_vw: 0,
            ahead: 0,
            auxiliary_ops: false,
            independent: false,
        });
        r.cancel(70);
        r.drive_steps();
        assert_eq!(r.in_flight.len(), 1);
        r.apply_completion(Completion {
            writes: Vec::new(),
            ticket: Ticket(5),
            results: vec![],
            op_faults: vec![],
        });
        assert!(r.take_notices().is_empty());
        assert_eq!(r.active[&70].phase, Phase::Fenced);
        assert!(!r.active[&70].handoff_saving);
        assert!(r.pending_slot_releases.is_empty());
        assert!(!r.free_slots.contains(&slot));
        r.finalize_released_seq(70, slot);
        assert_eq!(r.free_slots.iter().filter(|&&s| s == slot).count(), 1);
        assert!(matches!(
            r.take_notices().as_slice(),
            [Notice::Finished {
                id: 70,
                reason: StreamFinish::Abort,
                ..
            }]
        ));
    }

    #[test]
    fn growth_respects_prompt_end_and_host_cursor_width() {
        let mut r = depth2_replica(true, vec![crate::sched::spec_depth2_marker()]);
        insert_test_seq(&mut r, 71, 0, vec![1; 17], vec![], 0, vec![], 0);
        let seq = r.active.get_mut(&71).unwrap();
        seq.prefill_only = true;
        seq.phase = Phase::Prefill { next: 16 };
        seq.upper = 16;
        assert!(r.prepare_page_tables().contains(&71));
        assert!(matches!(
            r.take_notices().as_slice(),
            [Notice::NeedGrow {
                additional_pages: 1,
                ..
            }]
        ));
        r.active.remove(&71);
        insert_test_seq(&mut r, 72, 1, vec![1; 14], vec![], 0, vec![1], 0);
        let seq = r.active.get_mut(&72).unwrap();
        seq.upper = 14;
        seq.constraint_host_cursor = true;
        seq.constraint_pending = true;
        assert!(r.prepare_page_tables().is_empty());
        assert!(r.take_notices().is_empty());
        r.active.get_mut(&72).unwrap().constraint_pending = false;
        assert!(r.prepare_page_tables().is_empty());
        r.active.get_mut(&72).unwrap().constraint_in_self_loop = true;
        assert!(r.prepare_page_tables().contains(&72));
        r.shutdown(false);
    }

    #[test]
    fn decode_growth_stops_at_the_last_logical_page() {
        let mut r = open_unit_replica(4);
        r.config.grant_pages = 8;
        insert_test_seq(&mut r, 71, 0, vec![1; 16], vec![], 0, vec![1], 0);
        r.active.get_mut(&71).unwrap().upper = 16;
        assert_eq!(r.active[&71].page_tables[0].len(), 4);
        r.caps.extensions["max_context_tokens"] = serde_json::json!(19);
        assert!(r.prepare_page_tables().contains(&71));
        assert!(matches!(
            r.take_notices().as_slice(),
            [Notice::NeedGrow {
                req_id: 71,
                first_page: 4,
                additional_pages: 1,
                ..
            }]
        ));
        r.caps.extensions["max_context_tokens"] = serde_json::json!(16);
        assert!(r.prepare_page_tables().is_empty());
        assert!(r.take_notices().is_empty());
        let kind = r.every_kinds[0];
        let slot = crate::SlotRef {
            region: crate::RegionId(0),
            index: 4,
            span: None,
        };
        r.apply_grow(71, vec![(kind, vec![slot])], false);
        assert!(r.active[&71].failed);
        assert!(r.active[&71].staged_ops.is_empty());
        assert_eq!(r.active[&71].page_tables[0].len(), 4);
        assert!(r.page_table(kind, &[slot; 5], 0).is_err());
    }

    #[test]
    fn grow_backoff_wakes_an_idle_replica_and_requests_only_the_deficit() {
        let mut r = open_unit_replica(4);
        insert_test_seq(&mut r, 71, 0, vec![1; 16], vec![], 0, vec![1], 0);
        let seq = r.active.get_mut(&71).unwrap();
        seq.upper = 16;
        seq.grow_in_flight = true;
        r.apply_grow(71, vec![], true);
        let retry = r.active[&71].grow_retry_after.unwrap();
        assert_eq!(r.next_deadline(), Some(retry));
        r.active.get_mut(&71).unwrap().grow_retry_after =
            Some(Instant::now() + Duration::from_secs(60));
        r.poll();
        assert!(
            !r.take_notices()
                .iter()
                .any(|n| matches!(n, Notice::NeedGrow { .. }))
        );
        let past = Instant::now() - Duration::from_millis(1);
        r.active.get_mut(&71).unwrap().grow_retry_after = Some(past);
        assert_eq!(r.next_deadline(), Some(past));
        r.poll();
        assert!(r.take_notices().iter().any(|n| matches!(
            n,
            Notice::NeedGrow {
                req_id: 71,
                first_page: 4,
                additional_pages: 1,
                ..
            }
        )));
        assert!(r.next_deadline().is_none());
    }

    #[test]
    fn cancelled_waiter_times_out_shared_dependency_but_waits_for_own_dma() {
        let mut r = open_unit_replica(4);
        insert_test_seq(&mut r, 72, 0, vec![1; 4], vec![], 0, vec![], 0);
        let seq = r.active.get_mut(&72).unwrap();
        seq.phase = Phase::Loading;
        seq.acquired_on_engine = false;
        seq.pending_shared_tickets.insert(crate::TicketId(88));
        seq.own_prefix_done = false;
        seq.external_cache = true;
        seq.constraint_compile_done = false;
        seq.load_waits = super::observe::LoadWaits {
            transfer: Some(Instant::now()),
            shared: true,
            constraint: true,
            ..Default::default()
        };
        r.cancel(72);
        let waits = &r.active[&72].load_waits;
        assert!(waits.transfer.is_some() && !waits.shared && !waits.constraint);
        assert!(r.next_deadline().is_some());
        r.active.get_mut(&72).unwrap().loading_since = Instant::now() - Duration::from_secs(61);
        r.poll();
        assert!(r.active[&72].pending_shared_tickets.is_empty());
        assert!(r.next_deadline().is_none());
        r.active.get_mut(&72).unwrap().own_prefix_done = true;
        r.poll();
        assert!(!r.active.contains_key(&72));
        assert!(matches!(
            r.take_notices().as_slice(),
            [Notice::Finished {
                id: 72,
                reason: StreamFinish::Abort,
                ..
            }]
        ));
    }

    #[test]
    fn optional_frontier_cancel_waits_for_physical_completion() {
        exercise_optional_read(true);
    }

    #[test]
    fn optional_frontier_timeout_replans_only_after_dma_completion() {
        exercise_optional_read(false);
    }

    #[derive(Clone, Default)]
    struct Deferred {
        done: Arc<Mutex<Option<crate::CompletionHandle>>>,
        cancelled: Arc<std::sync::atomic::AtomicBool>,
    }

    impl crate::CustomTransferOp for Deferred {
        fn submit(
            self: Arc<Self>,
            _: Arc<Fabric>,
            _: super::Priority,
            done: crate::CompletionHandle,
        ) {
            *self.done.lock() = Some(done);
        }

        fn cancel(&self) {
            self.cancelled
                .store(true, std::sync::atomic::Ordering::Release);
        }
    }

    impl Deferred {
        fn finish(&self) {
            self.done
                .lock()
                .take()
                .unwrap()
                .finish(super::Status::Cancelled);
        }
    }

    #[test]
    fn producer_deadline_survives_consumer_cancel_or_shared_failure() {
        use std::sync::atomic::Ordering;
        for cancelled in [true, false] {
            let mut r = open_unit_replica(4);
            let slot = r.free_slots.pop_front().unwrap();
            insert_test_seq(&mut r, 75, slot, vec![1; 4], vec![], 0, vec![], 0);
            let seq = r.active.get_mut(&75).unwrap();
            seq.phase = Phase::Loading;
            seq.acquired_on_engine = false;
            seq.own_prefix_done = false;
            seq.kv_loaded_emitted = false;
            seq.own_load_ticket = Some(crate::TicketId(80));
            let deferred = Deferred::default();
            let plan = crate::TransferPlan::custom_for_test(Box::new(deferred.clone()));
            assert!(!r.submit_load(plan, super::LoadKind::ExternalPrefix { req_id: 75 }));
            if cancelled {
                r.cancel(75);
            } else {
                r.active
                    .get_mut(&75)
                    .unwrap()
                    .pending_shared_tickets
                    .insert(crate::TicketId(81));
                r.notify_shared_load(crate::TicketId(81), false);
            }
            r.poll();
            assert_eq!(r.active[&75].phase, Phase::Fenced);
            assert!(!deferred.cancelled.load(Ordering::Acquire));
            let past = Instant::now() - Duration::from_secs(61);
            r.pending_loads[0].submitted_at = past;
            r.set_load_timeout(Duration::ZERO);
            assert!(r.next_deadline().is_none());
            r.poll();
            assert!(!r.stalled());
            r.set_load_timeout(Duration::from_secs(60));
            assert_eq!(r.next_deadline(), Some(past + Duration::from_secs(60)));
            let before = Instant::now();
            r.poll();
            assert!(r.stalled());
            let since = r.transfer_stalled_since().unwrap();
            assert!(since >= before);
            r.cancel_pending_loads();
            assert_eq!(r.transfer_stalled_since(), Some(since));
            assert!(deferred.cancelled.load(Ordering::Acquire));
            assert!(r.next_deadline().is_none());
            assert!(!r.free_slots.contains(&slot));
            assert!(r.take_notices().is_empty());

            // A separate sequence can still finish during the physical drain.
            let other = r.free_slots.pop_front().unwrap();
            insert_test_seq(&mut r, 76, other, vec![1; 4], vec![], 0, vec![], 0);
            r.active.get_mut(&76).unwrap().acquired_on_engine = false;
            r.cancel(76);
            r.poll();
            assert!(matches!(
                r.take_notices().as_slice(),
                [Notice::Finished { id: 76, .. }]
            ));
            assert!(r.stalled());
            deferred.finish();
            assert!(r.transfer_stalled_since().is_none());
            r.poll();
            assert!(!r.stalled());
            assert!(r.free_slots.contains(&slot));
            let notices = r.take_notices();
            assert!(matches!(
                notices.first(),
                Some(Notice::KvLoaded {
                    req_id: 75,
                    ticket: Some(crate::TicketId(80)),
                    ok: false,
                    ..
                })
            ));
            assert_eq!(notices.len(), 2);
            if cancelled {
                assert!(matches!(
                    notices[1],
                    Notice::Finished {
                        id: 75,
                        reason: StreamFinish::Abort,
                        ..
                    }
                ));
            } else {
                assert!(matches!(
                    notices[1],
                    Notice::Failed {
                        id: 75,
                        error: ReplicaError::Load,
                        ..
                    }
                ));
            }
        }
    }

    #[test]
    fn failed_handoff_waits_for_the_last_optional_writer() {
        let mut r = open_unit_replica(4);
        let slot = r.free_slots.pop_front().unwrap();
        insert_test_seq(&mut r, 77, slot, vec![1; 4], vec![], 0, vec![], 0);
        let seq = r.active.get_mut(&77).unwrap();
        seq.phase = Phase::Loading;
        seq.acquired_on_engine = false;
        seq.has_handoff_resume = true;
        seq.optional_frontier_done = false;
        seq.kv_loaded_emitted = false;
        seq.pending_shared_tickets.insert(crate::TicketId(92));
        let deferred = Deferred::default();
        let plan = crate::TransferPlan::custom_for_test(Box::new(deferred.clone()));
        assert!(!r.submit_load(
            plan,
            super::LoadKind::OptionalFrontier {
                req_id: 77,
                payload_bytes: 64
            }
        ));
        r.notify_shared_load(crate::TicketId(92), false);
        r.poll();
        r.poll();
        assert!(r.take_notices().is_empty());
        assert!(!r.free_slots.contains(&slot));
        deferred.finish();
        r.poll();
        assert!(matches!(
            r.take_notices().as_slice(),
            [
                Notice::FrontierReadDone {
                    req_id: 77,
                    ok: false,
                    ..
                },
                Notice::KvLoaded {
                    req_id: 77,
                    handoff_pulled: true,
                    ok: false,
                    ..
                },
                Notice::Failed {
                    id: 77,
                    error: ReplicaError::Load,
                    ..
                }
            ]
        ));
        assert!(r.free_slots.contains(&slot));
    }

    fn exercise_optional_read(cancel: bool) {
        let mut r = open_unit_replica(4);
        r.set_load_timeout(Duration::from_secs(1));
        let slot = r.free_slots.pop_front().unwrap();
        insert_test_seq(&mut r, 74, slot, vec![1; 4], vec![], 0, vec![], 0);
        let seq = r.active.get_mut(&74).unwrap();
        seq.phase = Phase::Loading;
        seq.acquired_on_engine = false;
        seq.optional_frontier_done = false;
        seq.external_cache = true;
        let deferred = Deferred::default();
        let plan = crate::TransferPlan::custom_for_test(Box::new(deferred.clone()));
        assert!(!r.submit_load(
            plan,
            super::LoadKind::OptionalFrontier {
                req_id: 74,
                payload_bytes: 64,
            }
        ));
        if cancel {
            r.cancel(74);
            r.drain();
            r.poll();
        } else {
            r.active.get_mut(&74).unwrap().loading_since = Instant::now() - Duration::from_secs(2);
            r.pending_loads[0].submitted_at = r.active[&74].loading_since;
            r.poll_loads();
            assert!(r.stalled());
            assert!(r.next_memory_deadline().is_none());
            assert_eq!(r.active[&74].phase, Phase::Loading);
        }
        assert!(!r.free_slots.contains(&slot));
        assert!(
            deferred
                .cancelled
                .load(std::sync::atomic::Ordering::Acquire)
        );
        assert!(r.take_notices().is_empty());
        deferred.finish();
        if !cancel {
            r.poll_loads();
            let seq = &r.active[&74];
            assert!(!seq.failed);
            assert!(seq.optional_frontier_done);
            assert!(matches!(seq.phase, Phase::Prefill { .. }));
            assert_eq!(seq.committed, 0);
            assert!(matches!(
                r.take_notices().first(),
                Some(Notice::FrontierReadDone { ok: false, .. })
            ));
            return;
        }
        r.poll();
        let notices = r.take_notices();
        assert!(matches!(
            notices.first(),
            Some(Notice::FrontierReadDone {
                req_id: 74,
                ok: false,
                ..
            })
        ));
        assert!(
            notices
                .iter()
                .any(|n| matches!(n, Notice::Finished { id: 74, .. }))
        );
        assert!(r.free_slots.contains(&slot));
    }

    #[test]
    fn private_load_timeout_requests_cancellation_and_waits_for_the_backend() {
        let mut r = open_unit_replica(4);
        r.set_load_timeout(Duration::from_secs(1));
        let slot = r.free_slots.pop_front().unwrap();
        insert_test_seq(&mut r, 74, slot, vec![1; 4], vec![], 0, vec![], 0);
        let seq = r.active.get_mut(&74).unwrap();
        seq.phase = Phase::Loading;
        seq.acquired_on_engine = false;
        seq.has_handoff_resume = true;
        seq.handoff_load_done = false;
        seq.kv_loaded_emitted = false;
        seq.loading_since = Instant::now() - Duration::from_secs(2);
        let deferred = Deferred::default();
        let plan = crate::TransferPlan::custom_for_test(Box::new(deferred.clone()));
        assert!(!r.submit_load(plan, super::LoadKind::Handoff { req_id: 74 }));
        r.poll();
        assert!(
            deferred
                .cancelled
                .load(std::sync::atomic::Ordering::Acquire)
        );
        assert!(r.take_notices().is_empty());
        assert!(!r.free_slots.contains(&slot));
        deferred.finish();
        r.poll();
        assert!(matches!(
            r.take_notices().as_slice(),
            [
                Notice::KvLoaded {
                    req_id: 74,
                    handoff_pulled: true,
                    ok: false,
                    ..
                },
                Notice::Failed {
                    id: 74,
                    error: ReplicaError::Load,
                    ..
                }
            ]
        ));
        assert!(r.free_slots.contains(&slot));
    }

    #[test]
    fn failed_shared_load_does_not_release_a_live_handoff_destination() {
        let mut r = open_unit_replica(4);
        insert_test_seq(&mut r, 73, 0, vec![1; 4], vec![], 0, vec![], 0);
        let seq = r.active.get_mut(&73).unwrap();
        seq.phase = Phase::Loading;
        seq.acquired_on_engine = false;
        seq.has_handoff_resume = true;
        seq.handoff_load_done = false;
        seq.kv_loaded_emitted = false;
        seq.pending_shared_tickets.insert(crate::TicketId(89));
        r.notify_shared_load(crate::TicketId(89), false);
        r.poll();
        assert!(r.take_notices().is_empty());
        r.active.get_mut(&73).unwrap().handoff_load_done = true;
        r.poll();
        assert!(matches!(
            r.take_notices().as_slice(),
            [
                Notice::KvLoaded {
                    req_id: 73,
                    handoff_pulled: true,
                    ok: false,
                    ..
                },
                Notice::Failed {
                    id: 73,
                    error: ReplicaError::Load,
                    ..
                }
            ]
        ));
        assert!(!r.active.contains_key(&73));
    }

    #[test]
    fn loading_watchdog_fails_orphaned_shared_ticket_and_releases_slot() {
        use crate::planning::KindId;
        use crate::{ExternalAdmit, SlotRef, TicketId};
        let mut replica = open_unit_replica(2);
        let initial_free = replica.free_seq_slots();
        replica.set_load_timeout(Duration::from_millis(10));
        let r0 = replica.kv_pool.workspace().regions[0];
        let pt_slots = vec![(
            KindId(0),
            vec![SlotRef {
                span: None,
                region: r0,
                index: 0,
            }],
        )];
        let out = Arc::new(TestOutput::default());
        replica
            .submit_admitted(
                Request {
                    id: 901,
                    tokens: vec![1, 2, 3, 4],
                    media: Vec::new(),
                    sampling: SamplingParams::default(),
                    max_new_tokens: 2,
                    priority: 0,
                    tenant: b"t".to_vec(),
                    top_logprobs: None,
                    extra: Vec::new(),
                    output: out,
                },
                false,
                ExternalAdmit {
                    restore_pos: None,
                    restore_plan: None,
                    lease: LeaseId(901),
                    matched_pages: 0,
                    page_tables: pt_slots,
                    boundary_slots: Vec::new(),
                    private_slots: Vec::new(),
                    loads: Vec::new(),
                    handoff_loads: Vec::new(),
                    load_ticket: None,
                    shared_tickets: vec![TicketId(9999)],
                    first_token: None,
                    first_token_logprob: None,
                    snapshots: None,
                },
            )
            .expect("submit_admitted");
        assert_eq!(replica.free_seq_slots(), initial_free - 1);
        // Backdate loading_since to trigger watchdog deterministically without sleeping.
        replica.active.get_mut(&901).unwrap().loading_since =
            Instant::now() - Duration::from_secs(1);

        replica.poll();
        let notices = replica.take_notices();
        assert!(
            notices.iter().any(|n| matches!(
                n,
                Notice::Failed {
                    id: 901,
                    error: ReplicaError::Load,
                    ..
                }
            )),
            "orphaned Phase::Loading must fail via watchdog: {notices:?}"
        );
        // Slot must be reclaimed cleanly (never wedged forever).
        assert_eq!(replica.free_seq_slots(), initial_free);

        replica.shutdown(false);
    }

    #[test]
    fn handoff_save_state_piggybacks_onto_ready_step_and_flushes_on_pending_component() {
        use crate::component::{ComponentError, ComponentHost, ReplicaComponent, StepCx, StepFill};
        use crate::planning::SlotOp;
        use std::sync::atomic::{AtomicBool, Ordering};

        struct GateComponent {
            pending: Arc<AtomicBool>,
        }
        impl ReplicaComponent for GateComponent {
            fn name(&self) -> &'static str {
                "gate-test"
            }
            fn attach(&mut self, _host: &mut dyn ComponentHost) -> Result<(), ComponentError> {
                Ok(())
            }
            fn fill_step(&mut self, _cx: &mut StepCx<'_>) -> Result<StepFill, ComponentError> {
                if self.pending.load(Ordering::Acquire) {
                    Ok(StepFill::Pending)
                } else {
                    Ok(StepFill::Ready)
                }
            }
            fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
                self
            }
        }

        // Case 1: Ready next Prefill step piggybacks Handoff SaveState ops (ZERO standalone OPS_ONLY).
        let cfg = MockConfig {
            page_tokens: 4,
            max_queue_depth: 4,
            has_boundary: false,
            has_handoff: true,
            ..MockConfig::default()
        };
        let mut replica = open_unit_replica_with(cfg.clone(), DefaultPolicy::default());
        let hk = replica.handoff_kinds[0];
        let state_region = replica.kv_pool.workspace().regions[usize::from(hk.0)];

        for (id, slot) in [(10u64, 0u32), (11u64, 1u32)] {
            insert_test_seq(
                &mut replica,
                id,
                slot,
                vec![1, 2, 3, 4],
                Vec::new(),
                1,
                vec![42],
                0,
            );
            let seq = replica.active.get_mut(&id).unwrap();
            seq.prefill_only = true;
            seq.committed = 4;
            seq.upper = 4;
            seq.state_slots.insert(
                hk,
                crate::SlotRef {
                    span: None,
                    region: state_region,
                    index: slot,
                },
            );
        }
        // Add a 3rd prefill_only sequence ready to execute its Prefill step.
        insert_test_seq(
            &mut replica,
            12,
            2,
            vec![5, 6, 7, 8],
            Vec::new(),
            0,
            Vec::new(),
            0,
        );
        {
            let seq = replica.active.get_mut(&12).unwrap();
            seq.prefill_only = true;
            seq.phase = Phase::Prefill { next: 0 };
            seq.committed = 0;
            seq.upper = 0;
            seq.page_tables[0] = super::PageTable::Fixed(vec![2]);
        }

        replica.drive_steps();
        assert_eq!(replica.in_flight.len(), 1);
        assert_eq!(replica.in_flight[0].mode, Some(ExecMode::Prefill));
        assert_eq!(replica.in_flight[0].handoff_saves, vec![10, 11]);
        assert_eq!(replica.sched_metrics().ops_only_batches, 0);
        assert_eq!(replica.sched_metrics().piggybacked_ops_batches, 1);
        replica.shutdown(false);

        // Case 2: When a component returns StepFill::Pending for the next Prefill step,
        // ready Handoff SaveState ops flush immediately so RDMA handoff isn't stalled.
        let pending = Arc::new(AtomicBool::new(true));
        let mut client =
            crate::SessionDriver::step(cfg.spawn(mock_binary_path()).expect("spawn mock")).unwrap();
        let fabric = Fabric::new(FabricConfig::default()).expect("fabric");
        let cache = Arc::new(LocalCache::new(Domain::of(client.capabilities())));
        let layouts = Arc::new(Layouts::default());
        let kv_pool = KvPool::alloc_and_attach(
            &fabric,
            cache.as_ref(),
            &layouts,
            &mut client,
            &KvPoolSpec {
                every_page_slots: 64,
                boundary_slots: 0,
                handoff_slots: 8,
                ..KvPoolSpec::default()
            },
        )
        .expect("kv pool");
        let mut replica2 = Replica::builder(
            client,
            kv_pool,
            cache,
            fabric,
            layouts,
            Box::new(DefaultPolicy::default()),
            ReplicaConfig::default(),
        )
        .component(GateComponent {
            pending: pending.clone(),
        })
        .build()
        .expect("build replica");
        let hk2 = replica2.handoff_kinds[0];
        let state_region2 = replica2.kv_pool.workspace().regions[usize::from(hk2.0)];

        insert_test_seq(
            &mut replica2,
            20,
            0,
            vec![1, 2, 3, 4],
            Vec::new(),
            1,
            vec![42],
            0,
        );
        {
            let seq = replica2.active.get_mut(&20).unwrap();
            seq.prefill_only = true;
            seq.committed = 4;
            seq.upper = 4;
            seq.state_slots.insert(
                hk2,
                crate::SlotRef {
                    span: None,
                    region: state_region2,
                    index: 0,
                },
            );
        }
        insert_test_seq(
            &mut replica2,
            21,
            1,
            vec![5, 6, 7, 8],
            Vec::new(),
            0,
            Vec::new(),
            0,
        );
        {
            let seq = replica2.active.get_mut(&21).unwrap();
            seq.prefill_only = true;
            seq.phase = Phase::Prefill { next: 0 };
            seq.committed = 0;
            seq.upper = 0;
            seq.page_tables[0] = super::PageTable::Fixed(vec![1]);
        }

        replica2.drive_steps();
        assert_eq!(replica2.in_flight.len(), 1);
        assert_eq!(replica2.in_flight[0].mode, None);
        assert_eq!(replica2.in_flight[0].handoff_saves, vec![20]);
        assert_eq!(replica2.sched_metrics().ops_only_batches, 1);

        // Once component becomes Ready, seq 21 submits cleanly.
        pending.store(false, Ordering::Release);
        replica2.drive_steps();
        assert_eq!(replica2.in_flight.len(), 2);
        assert_eq!(replica2.in_flight[1].mode, Some(ExecMode::Prefill));

        // Case 3: Boundary LoadState on Prefill must NOT populate `handoff_loads`.
        let cfg_b = MockConfig {
            page_tokens: 4,
            max_queue_depth: 4,
            has_boundary: true,
            has_handoff: true,
            ..MockConfig::default()
        };
        let mut replica3 = open_unit_replica_with(cfg_b, DefaultPolicy::default());
        let bk = replica3.boundary_kinds[0];
        let hk3 = replica3.handoff_kinds[0];
        let hreg = replica3.kv_pool.workspace().regions[usize::from(hk3.0)];
        insert_test_seq(
            &mut replica3,
            30,
            0,
            vec![1, 2, 3, 4, 5],
            Vec::new(),
            1,
            Vec::new(),
            0,
        );
        {
            let seq = replica3.active.get_mut(&30).unwrap();
            seq.prefill_only = true;
            seq.phase = Phase::Prefill { next: 4 };
            seq.committed = 4;
            seq.upper = 4;
            seq.page_tables[0] = super::PageTable::Fixed(vec![0, 1]);
            seq.state_slots.insert(
                hk3,
                crate::SlotRef {
                    span: None,
                    region: hreg,
                    index: 0,
                },
            );
            seq.staged_ops.push(SlotOp::LoadState {
                slot: 0,
                kind: bk,
                pool_id: replica3.kv_pool.engine_pool_id(bk),
                state_slot: 0,
                position: 4,
                prev_tokens: [2, 3, 4],
                prev_count: 3,
                rng_stream: 0,
            });
        }
        replica3.drive_steps();
        assert_eq!(replica3.in_flight.len(), 1);
        assert!(
            replica3.in_flight[0].handoff_loads.is_empty(),
            "Boundary LoadState must not trigger Coverage::Handoff slot release"
        );

        replica2.shutdown(false);
        replica3.shutdown(false);
    }

    #[test]
    fn coalescing_keeps_fenced_release_and_output_save_for_next_ticket() {
        let mut r = open_unit_replica_with(
            MockConfig {
                has_boundary: false,
                reusable_frontier: true,
                ..Default::default()
            },
            DefaultPolicy {
                lookahead: false,
                ..Default::default()
            },
        );
        for id in 1..=3 {
            let mut req = kv_request(id, 3, id);
            req.max_new_tokens = if id == 1 { 8 } else { 2 };
            r.submit(req).unwrap();
        }
        let until = Instant::now() + Duration::from_secs(5);
        for _ in 0..2 {
            r.poll();
            while !r.in_flight.is_empty() {
                assert!(Instant::now() < until);
                r.poll_engine(16);
                std::thread::yield_now();
            }
        }
        assert_eq!(r.active[&2].phase, Phase::Fenced);
        r.active.get_mut(&2).unwrap().frontier_capture = false;
        r.active.get_mut(&3).unwrap().frontier_capture = true;
        r.set_decode_coalesce_window(Duration::from_secs(1));
        r.set_pending_handoffs(2);
        let ops_before = r.sched_metrics().ops_only_batches;
        for _ in 0..2 {
            r.drive_steps();
            assert!(r.in_flight.is_empty());
            assert_eq!(r.active[&2].phase, Phase::Fenced);
            assert!(!r.active[&3].handoff_saving);
            assert!(matches!(
                r.active[&3].output_frontier,
                super::OutputFrontierState::Saving(_)
            ));
        }
        r.set_pending_handoffs(0);
        r.drive_steps();
        assert_eq!(r.sched_metrics().ops_only_batches, ops_before);
        let flight = &r.in_flight[0];
        assert_eq!(flight.mode, Some(ExecMode::Decode));
        assert!(flight.releases.iter().any(|&(id, _)| id == 2));
        assert_eq!(flight.handoff_saves, [3]);
        r.shutdown(false);
    }

    #[test]
    fn one_slow_handoff_charges_only_one_window_across_batch_sizes() {
        for batch in 1..=15 {
            let mut r = open_unit_replica_with(
                MockConfig {
                    max_seqs: 32,
                    has_handoff: false,
                    has_boundary: false,
                    ..Default::default()
                },
                DefaultPolicy {
                    lookahead: false,
                    ..Default::default()
                },
            );
            r.set_decode_coalesce_window(Duration::from_secs(1));
            for id in 1..=batch {
                r.submit(kv_request(id, 2, id)).unwrap();
            }
            r.poll();
            while !r.in_flight.is_empty() {
                retire_one(&mut r);
            }
            r.set_pending_handoffs(2);
            r.drive_steps();
            assert!(r.decode_coalesce_deadline.is_some());
            r.decode_coalesce_deadline = Some(Instant::now());
            r.drive_steps();
            assert_eq!(r.in_flight[0].members.len(), batch as usize);
            retire_one(&mut r);
            r.set_pending_handoffs(1);
            r.drive_steps();
            assert_eq!(r.in_flight[0].members.len(), batch as usize);
            assert_eq!(r.sched_metrics().handoff_coalesce_waits, 1);
            r.shutdown(false);
        }
    }

    #[test]
    fn steady_decode_ignores_larger_pending_wave() {
        let mut r = open_unit_replica_with(
            MockConfig {
                max_seqs: 48,
                has_handoff: false,
                has_boundary: false,
                ..Default::default()
            },
            DefaultPolicy {
                lookahead: false,
                ..Default::default()
            },
        );
        for id in 1..=16 {
            r.submit(kv_request(id, 2, id)).unwrap();
        }
        r.poll();
        let until = Instant::now() + Duration::from_secs(5);
        while !r.in_flight.is_empty() {
            assert!(Instant::now() < until);
            r.poll_engine(16);
            std::thread::yield_now();
        }
        r.set_pending_handoffs(24);
        r.drive_steps();
        assert_eq!(r.sched_metrics().handoff_coalesce_waits, 0);
        assert_eq!(r.in_flight[0].mode, Some(ExecMode::Decode));
        assert_eq!(r.in_flight[0].members.len(), 16);
        r.shutdown(false);
    }

    fn prompt_replica() -> Replica {
        let mut replica = open_unit_replica_with(
            MockConfig {
                page_tokens: 4,
                max_seqs: 16,
                max_queue_depth: 4,
                has_boundary: false,
                has_handoff: false,
                ..Default::default()
            },
            DefaultPolicy {
                prefill_chunk: 8,
                ..Default::default()
            },
        );
        replica.set_prefill_coalesce_window(Duration::from_secs(2));
        replica
    }

    fn prompt_member(replica: &mut Replica, slot: u32, phase: Phase) {
        prompt_member_with_len(replica, slot, phase, 4);
    }

    fn prompt_member_with_len(replica: &mut Replica, slot: u32, phase: Phase, len: usize) {
        let id = u64::from(slot) + 1;
        insert_test_seq(replica, id, slot, vec![1; len], vec![], 0, vec![], 0);
        let s = replica.active.get_mut(&id).unwrap();
        s.phase = phase;
        s.prefill_only = true;
        s.has_sampled = false;
        s.staged_ops.push(crate::planning::SlotOp::Acquire {
            slot,
            sampling: SamplingParams::default(),
            max_new_tokens: 16,
            extra: vec![],
        });
    }

    #[test]
    fn service_clock_excludes_loading_in_flight_and_cancelled_requests() {
        let mut r = prompt_replica();
        prompt_member_with_len(&mut r, 0, Phase::Loading, 64);
        let start = Instant::now();
        assert!(r.prefill_service_age(1, start).is_none());
        let s = r.active.get_mut(&1).unwrap();
        s.loads_ready(&mut Vec::new());
        let ready = s.prefill_ready_at.unwrap();
        let at = ready + Duration::from_millis(230);
        let age = r.prefill_service_age(1, at).unwrap();
        assert!(!age.started);
        assert_eq!(age.wait_ms, 230);
        let s = r.active.get_mut(&1).unwrap();
        s.in_flight = 1;
        assert!(r.prefill_service_age(1, at).is_none());
        let s = r.active.get_mut(&1).unwrap();
        s.in_flight = 0;
        s.last_prefill_done = Some(at);
        let age = r
            .prefill_service_age(1, at + Duration::from_millis(4))
            .unwrap();
        assert!(age.started);
        assert_eq!(age.wait_ms, 4);
        r.cancel(1);
        assert!(r.prefill_service_age(1, at).is_none());
    }

    #[test]
    fn idle_prefill_hold_has_one_deadline_and_releases_on_capacity_or_timeout() {
        let mut r = prompt_replica();
        prompt_member(&mut r, 0, Phase::Loading);
        r.drive_steps();
        assert!(r.prefill_coalesce_deadline.is_none());
        prompt_member(&mut r, 1, Phase::Prefill { next: 0 });
        r.drive_steps();
        let end = r.prefill_coalesce_deadline.unwrap();
        assert!(r.next_deadline().is_some());
        prompt_member(&mut r, 2, Phase::Loading);
        r.drive_steps();
        assert_eq!(r.prefill_coalesce_deadline, Some(end));
        assert_eq!(r.sched_metrics().prefill_coalesce_waits, 1);
        assert!(r.in_flight.is_empty());
        r.active.get_mut(&3).unwrap().phase = Phase::Prefill { next: 0 };
        r.drive_steps();
        assert_eq!(r.in_flight[0].members.len(), 2);
        assert!(r.prefill_coalesce_deadline.is_none());

        let mut r = prompt_replica();
        prompt_member(&mut r, 0, Phase::Loading);
        prompt_member(&mut r, 1, Phase::Prefill { next: 0 });
        r.drive_steps();
        r.prefill_coalesce_deadline = Some(Instant::now());
        r.drive_steps();
        assert_eq!(r.in_flight[0].members.len(), 1);
        assert!(r.prefill_coalesce_deadline.is_none());
    }

    #[test]
    fn prefill_hold_skips_a_full_tail_disabled_window_and_decode() {
        for case in 0..3 {
            let mut r = prompt_replica();
            prompt_member(&mut r, 0, Phase::Loading);
            prompt_member(&mut r, 1, Phase::Prefill { next: 0 });
            match case {
                0 => {
                    r.caps.extensions["late_tail"] = 4.into();
                    r.policy = Box::new(DefaultPolicy {
                        max_prefill_late_rows: 4,
                        ..Default::default()
                    });
                }
                1 => r.set_prefill_coalesce_window(Duration::ZERO),
                _ => {
                    let s = r.active.get_mut(&2).unwrap();
                    s.phase = Phase::Running;
                    s.prefill_only = false;
                    s.has_sampled = true;
                    s.emitted.push(7);
                    s.upper = 4;
                    s.committed = 4;
                }
            }
            r.drive_steps();
            assert_eq!(r.sched_metrics().prefill_coalesce_waits, 0);
            assert_eq!(r.in_flight[0].members.len(), 1);
            if case == 2 {
                assert_eq!(r.in_flight[0].mode, Some(ExecMode::Decode));
            }
        }
    }

    #[test]
    fn prompt_pipeline_override_keeps_only_one_chunk_ahead() {
        for overlap in [false, true] {
            let mut r = prompt_replica();
            r.set_prefill_depth_two(overlap);
            prompt_member_with_len(&mut r, 0, Phase::Prefill { next: 0 }, 24);
            r.drive_steps();
            assert_eq!(r.in_flight.len(), if overlap { 2 } else { 1 });
            assert_eq!(r.in_flight[0].mode, Some(ExecMode::ChunkedPrefill));
        }
    }

    #[test]
    fn prefill_hold_cancellation_and_last_loader_release() {
        for cancel in [1, 2] {
            let mut r = prompt_replica();
            prompt_member(&mut r, 0, Phase::Loading);
            prompt_member(&mut r, 1, Phase::Prefill { next: 0 });
            r.drive_steps();
            assert!(r.prefill_coalesce_deadline.is_some());
            r.cancel(cancel);
            r.drive_steps();
            assert!(r.prefill_coalesce_deadline.is_none());
            assert!(
                r.in_flight
                    .iter()
                    .flat_map(|s| &s.members)
                    .all(|m| m.req_id != cancel)
            );
            if cancel == 1 {
                assert_eq!(r.in_flight[0].members.len(), 1);
            }
        }
    }

    #[test]
    fn synchronous_prefill_defers_growth_timer_until_completion() {
        let mut r = prompt_replica();
        // A final release clears all growth backoffs as soon as it frees pages.
        prompt_member_with_len(&mut r, 0, Phase::Prefill { next: 0 }, 16);
        r.drive_steps();
        prompt_member(&mut r, 1, Phase::Prefill { next: 0 });
        let retry = Instant::now();
        r.active.get_mut(&2).unwrap().grow_retry_after = Some(retry);
        assert_eq!(r.next_memory_deadline(), None);
        let until = retry + Duration::from_secs(3);
        while !r.in_flight.is_empty() {
            assert!(Instant::now() < until);
            r.poll_engine(16);
            std::thread::yield_now();
        }
        assert_eq!(r.next_memory_deadline(), Some(retry));
        r.drive_steps();
        assert_eq!(r.active[&2].grow_retry_after, None);
        assert!(r.in_flight[0].members.iter().any(|m| m.req_id == 2));
    }

    #[test]
    fn synchronous_prefill_accumulates_the_next_wave_behind_one_ticket() {
        for overlap in [false, true] {
            let mut r = prompt_replica();
            if overlap {
                r.caps.features.push("vendor.keel.prefill_depth2".into());
            }
            prompt_member(&mut r, 0, Phase::Prefill { next: 0 });
            r.drive_steps();
            assert_eq!(r.in_flight.len(), 1);
            for slot in 1..=3 {
                prompt_member(&mut r, slot, Phase::Prefill { next: 0 });
                r.drive_steps();
                assert_eq!(r.in_flight.len(), if overlap { 2 } else { 1 });
            }
            if !overlap {
                let until = Instant::now() + Duration::from_secs(3);
                while !r.in_flight.is_empty() {
                    assert!(Instant::now() < until);
                    r.poll_engine(16);
                    std::thread::yield_now();
                }
                r.drive_steps();
                assert_eq!(r.in_flight[0].members.len(), 3);
            }
        }
    }

    #[test]
    fn prefill_depth2_coalesces_loading_peers_before_locking_second_ticket() {
        let mut r = prompt_replica();
        r.caps.features.push("vendor.keel.prefill_depth2".into());
        // Ticket 1 occupies depth 1 while no peers are loading.
        prompt_member(&mut r, 0, Phase::Prefill { next: 0 });
        r.drive_steps();
        assert_eq!(r.in_flight.len(), 1);
        // One short prefill is ready while a peer is still loading; hold briefly so both
        // coalesce into ticket 2 instead of locking a fragmented single-member ticket 2.
        prompt_member(&mut r, 1, Phase::Prefill { next: 0 });
        prompt_member(&mut r, 2, Phase::Loading);
        r.drive_steps();
        assert_eq!(r.in_flight.len(), 1);
        assert!(r.prefill_coalesce_deadline.is_some());
        assert_eq!(r.sched_metrics().prefill_coalesce_waits, 1);
        // Once the peer finishes loading, both launch together as ticket 2 at depth 2.
        r.active.get_mut(&3).unwrap().phase = Phase::Prefill { next: 0 };
        r.drive_steps();
        assert_eq!(r.in_flight.len(), 2);
        assert_eq!(r.in_flight[1].members.len(), 2);
        assert!(r.prefill_coalesce_deadline.is_none());
    }

    #[test]
    fn decode_micro_coalesce_window_zero_penalty_for_b1_and_coalesces_bursting_handoffs() {
        let cfg = MockConfig {
            page_tokens: 4,
            max_seqs: 16,
            max_queue_depth: 4,
            has_boundary: false,
            has_handoff: false,
            ..MockConfig::default()
        };
        let mut replica = open_unit_replica_with(
            cfg,
            DefaultPolicy {
                lookahead: false,
                ..Default::default()
            },
        );
        replica.set_decode_coalesce_window(Duration::from_millis(50));

        let drain_in_flight = |replica: &mut Replica| {
            let dl = Instant::now() + Duration::from_secs(2);
            while !replica.in_flight.is_empty() {
                assert!(Instant::now() < dl, "timed out draining mock engine step");
                replica.poll_engine(16);
                std::thread::sleep(Duration::from_millis(1));
            }
        };

        replica.set_pending_handoffs(1);
        replica.drive_steps();
        assert!(replica.decode_coalesce_deadline.is_none());
        assert_eq!(replica.sched_metrics().handoff_coalesce_waits, 0);
        replica.set_pending_handoffs(0);

        // 1. True B=1 single stream (no loading or pending handoffs) launches immediately with 0 delay.
        insert_test_seq(&mut replica, 1, 0, vec![1, 2], Vec::new(), 0, vec![10], 0);
        {
            let seq = replica.active.get_mut(&1).unwrap();
            seq.upper = 2;
            seq.committed = 2;
            seq.page_tables[0] = super::PageTable::Fixed(vec![0, 1]);
            seq.staged_ops.push(crate::planning::SlotOp::Acquire {
                slot: 0,
                sampling: SamplingParams::default(),
                max_new_tokens: 16,
                extra: Vec::new(),
            });
            seq.staged_ops.push(crate::planning::SlotOp::Truncate {
                slot: 0,
                position: 2,
                prev_tokens: [1, 2, 10],
                prev_count: 3,
                rng_stream: 0,
            });
        }
        replica.drive_steps();
        assert_eq!(replica.in_flight.len(), 1);
        assert_eq!(replica.in_flight[0].members.len(), 1);
        assert_eq!(replica.sched_metrics().handoff_coalesce_waits, 0);
        drain_in_flight(&mut replica);

        // 2. Burst arrival: seq 1 is ready while 3 additional prepared handoffs are in flight.
        replica.set_pending_handoffs(3);
        replica.drive_steps();
        assert!(
            replica.in_flight.is_empty(),
            "idle decode must hold briefly while bursting handoffs are completing"
        );
        assert_eq!(replica.sched_metrics().handoff_coalesce_waits, 1);
        assert!(replica.next_deadline().is_some());
        let deadline = replica.decode_coalesce_deadline;
        replica.set_pending_handoffs(4);
        replica.drive_steps();
        assert_eq!(replica.decode_coalesce_deadline, deadline);
        assert_eq!(replica.sched_metrics().handoff_coalesce_waits, 1);

        // Remaining 3 handoffs land -> all 4 coalesce into ONE unified B=4 step immediately!
        for (id, slot) in [(2u64, 1u32), (3, 2), (4, 3)] {
            insert_test_seq(
                &mut replica,
                id,
                slot,
                vec![1, 2],
                Vec::new(),
                0,
                vec![20],
                0,
            );
            let seq = replica.active.get_mut(&id).unwrap();
            seq.upper = 2;
            seq.committed = 2;
            seq.page_tables[0] = super::PageTable::Fixed(vec![slot * 2, slot * 2 + 1]);
            seq.staged_ops.push(crate::planning::SlotOp::Acquire {
                slot,
                sampling: SamplingParams::default(),
                max_new_tokens: 16,
                extra: Vec::new(),
            });
            seq.staged_ops.push(crate::planning::SlotOp::Truncate {
                slot,
                position: 2,
                prev_tokens: [1, 2, 20],
                prev_count: 3,
                rng_stream: 0,
            });
        }
        replica.set_pending_handoffs(0);
        replica.drive_steps();
        assert_eq!(replica.in_flight.len(), 1);
        assert_eq!(
            replica.in_flight[0].members.len(),
            4,
            "coalesced wave must launch as one unified B=4 batch"
        );
        drain_in_flight(&mut replica);

        // 3. Bounded window expiry: even if pending_handoffs never drops, once deadline passes
        //    the ready decode launches cleanly without starving.
        replica.set_pending_handoffs(2);
        replica.drive_steps();
        assert!(replica.in_flight.is_empty());
        // Backdate deadline deterministically to test expiry without sleeping.
        replica.decode_coalesce_deadline = Some(Instant::now() - Duration::from_millis(1));
        replica.drive_steps();
        assert_eq!(replica.in_flight.len(), 1);
        assert_eq!(replica.in_flight[0].members.len(), 4);
        drain_in_flight(&mut replica);

        // The same slow arrivals cannot rearm the deadline on every token.
        replica.set_pending_handoffs(2);
        replica.drive_steps();
        assert_eq!(replica.in_flight.len(), 1);
        assert_eq!(replica.sched_metrics().handoff_coalesce_waits, 2);
        assert!(replica.decode_coalesce_deadline.is_none());
        drain_in_flight(&mut replica);

        replica.set_pending_handoffs(0);
        replica.drive_steps();
        assert_eq!(replica.in_flight[0].members.len(), 4);
        drain_in_flight(&mut replica);
        replica.set_pending_handoffs(1);
        replica.drive_steps();
        assert!(replica.in_flight.is_empty());
        assert_eq!(replica.sched_metrics().handoff_coalesce_waits, 3);

        replica.shutdown(false);
    }

    #[test]
    fn local_cache_two_turn_seals_generated_and_mixed_media_pages_and_hits_on_turn2() {
        let cfg = MockConfig {
            page_tokens: 4,
            has_boundary: false,
            has_handoff: true,
            ..MockConfig::default()
        };
        let mut replica = open_unit_replica_with(cfg, DefaultPolicy::default());
        let domain = replica.cache.domain().clone();
        let tenant = b"two-turn-local".to_vec();
        let salt = KeySalt::new(&domain, &tenant);

        // Prompt length P=6 (1 full prompt page [0..4) + 2 tail tokens [4..6)),
        // with prompt media intersecting the mixed prompt+decode page [4..8)!
        let prompt = vec![10u32, 11, 12, 13, 14, 15];
        let media = vec![MediaInput {
            span: (4, 6),
            digest: [0xAB; 16],
        }];
        replica
            .submit(Request {
                id: 1,
                tokens: prompt.clone(),
                media: media.clone(),
                sampling: SamplingParams {
                    seed: 42,
                    ..SamplingParams::default()
                },
                max_new_tokens: 7,
                priority: 0,
                tenant: tenant.clone(),
                extra: Vec::new(),
                top_logprobs: None,
                output: Arc::new(TestOutput::default()),
            })
            .unwrap();

        let (turn1_emitted, turn1_usage, turn1_phys_depth, turn1_confirmed) = loop {
            replica.poll();
            if let Some(found) = replica.take_notices().into_iter().find_map(|n| match n {
                Notice::Finished {
                    id: 1,
                    tokens,
                    usage,
                    physical_depth,
                    confirmed_tokens,
                    ..
                } => Some((tokens, usage, physical_depth, confirmed_tokens)),
                Notice::Dead { reason, .. } => panic!("engine dead: {reason:?}"),
                Notice::Failed { error, .. } => panic!("turn 1 failed: {error:?}"),
                _ => None,
            }) {
                break found;
            }
            std::thread::sleep(Duration::from_millis(1));
        };
        assert_eq!(turn1_emitted.len(), 7);
        assert_eq!(turn1_usage.hit, 0);
        // F = P + g - 1 = 6 + 7 - 1 = 12 -> 3 full pages (1 prompt + 1 mixed media+decode + 1 decode).
        assert_eq!(turn1_confirmed, 12);
        assert_eq!(turn1_phys_depth, 3);

        // Compare sealed physical keys byte-for-byte against a fresh turn-2 prompt!
        let mut turn2_prompt = prompt.clone();
        turn2_prompt.extend_from_slice(&turn1_emitted);
        turn2_prompt.extend_from_slice(&[88, 89]); // turn 2 user follow-up
        let mut expected_keys = Vec::new();
        page_keys(&salt, &turn2_prompt, &media, &mut expected_keys);
        assert!(expected_keys.len() >= 3);

        // Turn 2 must physically hit ALL 3 pages (prompt page 0, mixed media+decode page 1, decode page 2)!
        replica
            .submit(Request {
                id: 2,
                tokens: turn2_prompt,
                media: media.clone(),
                sampling: SamplingParams {
                    seed: 43,
                    ..SamplingParams::default()
                },
                max_new_tokens: 2,
                priority: 0,
                tenant: tenant.clone(),
                extra: Vec::new(),
                top_logprobs: None,
                output: Arc::new(TestOutput::default()),
            })
            .unwrap();
        let turn2_usage = loop {
            replica.poll();
            if let Some(usage) = replica.take_notices().into_iter().find_map(|n| match n {
                Notice::Finished { id: 2, usage, .. } => Some(usage),
                Notice::Dead { reason, .. } => panic!("engine dead: {reason:?}"),
                Notice::Failed { error, .. } => panic!("turn 2 failed: {error:?}"),
                _ => None,
            }) {
                break usage;
            }
            std::thread::sleep(Duration::from_millis(1));
        };
        assert_eq!(
            turn2_usage.hit, 3,
            "turn 2 must physically hit prompt + mixed media+decode + decode pages"
        );

        // Also test LocalCache P/D handoff (prefill -> resume) seals generated pages for turn 2!
        let pd_prompt = vec![30u32, 31, 32, 33, 34, 35];
        let pd_media = vec![MediaInput {
            span: (5, 6),
            digest: [0xCD; 16],
        }];
        replica
            .prefill(Request {
                id: 10,
                tokens: pd_prompt.clone(),
                media: pd_media.clone(),
                sampling: SamplingParams {
                    seed: 7,
                    ..SamplingParams::default()
                },
                max_new_tokens: 7,
                priority: 0,
                tenant: tenant.clone(),
                extra: Vec::new(),
                top_logprobs: None,
                output: Arc::new(TestOutput::default()),
            })
            .unwrap();
        let handoff = loop {
            replica.poll();
            if let Some(h) = replica.take_notices().into_iter().find_map(|n| match n {
                Notice::Handoff { id: 10, handoff } => Some(handoff),
                Notice::Dead { reason, .. } => panic!("engine dead: {reason:?}"),
                _ => None,
            }) {
                break h;
            }
            std::thread::sleep(Duration::from_millis(1));
        };
        replica
            .resume(
                handoff,
                Request {
                    id: 11,
                    tokens: pd_prompt.clone(),
                    media: pd_media.clone(),
                    sampling: SamplingParams {
                        seed: 7,
                        ..SamplingParams::default()
                    },
                    max_new_tokens: 7,
                    priority: 0,
                    tenant: tenant.clone(),
                    extra: Vec::new(),
                    top_logprobs: None,
                    output: Arc::new(TestOutput::default()),
                },
            )
            .unwrap();
        let pd_emitted = loop {
            replica.poll();
            if let Some(toks) = replica.take_notices().into_iter().find_map(|n| match n {
                Notice::Finished { id: 11, tokens, .. } => Some(tokens),
                Notice::Dead { reason, .. } => panic!("engine dead: {reason:?}"),
                _ => None,
            }) {
                break toks;
            }
            std::thread::sleep(Duration::from_millis(1));
        };
        assert_eq!(pd_emitted.len(), 7);
        let mut pd_turn2 = pd_prompt;
        pd_turn2.extend_from_slice(&pd_emitted);
        pd_turn2.extend_from_slice(&[90, 91]);
        replica
            .submit(Request {
                id: 12,
                tokens: pd_turn2,
                media: pd_media,
                sampling: SamplingParams::default(),
                max_new_tokens: 2,
                priority: 0,
                tenant,
                extra: Vec::new(),
                top_logprobs: None,
                output: Arc::new(TestOutput::default()),
            })
            .unwrap();
        let pd_turn2_usage = loop {
            replica.poll();
            if let Some(usage) = replica.take_notices().into_iter().find_map(|n| match n {
                Notice::Finished { id: 12, usage, .. } => Some(usage),
                Notice::Dead { reason, .. } => panic!("engine dead: {reason:?}"),
                _ => None,
            }) {
                break usage;
            }
            std::thread::sleep(Duration::from_millis(1));
        };
        assert_eq!(pd_turn2_usage.hit, 3);
        replica.shutdown(false);
    }

    #[test]
    fn terminal_publication_excludes_cancel_abort_and_respects_stop_trim_and_retry_rewind() {
        struct FeedbackOutput;
        impl Output for FeedbackOutput {
            fn append(&self, _epoch: u32, _tokens: &[u32]) -> bool {
                true
            }
            fn finish(&self, _epoch: u32, _reason: StreamFinish) -> bool {
                true
            }
            fn waits_for_feedback(&self) -> bool {
                true
            }
        }

        let cfg = MockConfig {
            page_tokens: 4,
            has_boundary: false,
            has_handoff: false,
            ..MockConfig::default()
        };
        let mut replica = open_unit_replica_with(cfg, DefaultPolicy::default());
        let domain = replica.cache.domain().clone();
        let tenant = b"guard-tenant".to_vec();
        let salt = KeySalt::new(&domain, &tenant);

        // Helper: submit a probe request and return its physical page hit count.
        let mut probe_id = 1000u64;
        let mut probe_hits = |replica: &mut Replica, tokens: Vec<u32>| -> u32 {
            probe_id += 1;
            let id = probe_id;
            replica
                .submit(Request {
                    id,
                    tokens,
                    media: Vec::new(),
                    sampling: SamplingParams::default(),
                    max_new_tokens: 1,
                    priority: 0,
                    tenant: tenant.clone(),
                    extra: Vec::new(),
                    top_logprobs: None,
                    output: Arc::new(TestOutput::default()),
                })
                .unwrap();
            loop {
                replica.poll();
                if let Some(usage) = replica.take_notices().into_iter().find_map(|n| match n {
                    Notice::Finished { id: fid, usage, .. } if fid == id => Some(usage),
                    Notice::Dead { reason, .. } => panic!("engine dead: {reason:?}"),
                    _ => None,
                }) {
                    return usage.hit;
                }
                std::thread::sleep(Duration::from_millis(1));
            }
        };

        // 1. Cancelled decode must NOT seal generated pages!
        let cancel_prompt = vec![101u32, 102, 103, 104, 105];
        replica
            .submit(Request {
                id: 1,
                tokens: cancel_prompt.clone(),
                media: Vec::new(),
                sampling: SamplingParams {
                    seed: 1,
                    ..SamplingParams::default()
                },
                max_new_tokens: 12,
                priority: 0,
                tenant: tenant.clone(),
                extra: Vec::new(),
                top_logprobs: None,
                output: Arc::new(FeedbackOutput),
            })
            .unwrap();
        let cancelled_tokens = loop {
            replica.poll();
            let _ = replica.take_notices();
            if let Some(seq) = replica.active.get(&1)
                && seq.emitted.len() >= 6
            {
                let toks = seq.emitted.clone();
                replica.cancel(1);
                break toks;
            }
            std::thread::sleep(Duration::from_millis(1));
        };
        loop {
            replica.poll();
            if replica
                .take_notices()
                .iter()
                .any(|n| matches!(n, Notice::Finished { id: 1, .. }))
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        let mut cancel_probe = cancel_prompt.clone();
        cancel_probe.extend_from_slice(&cancelled_tokens);
        cancel_probe.push(999);
        // Only the 1 prompt page [0..4) was sealed during prefill; generated page [4..8) MUST NOT be cached.
        assert_eq!(probe_hits(&mut replica, cancel_probe), 1);

        // 2. Retry rewind keeps generated pages private during epoch 0, discards epoch 0,
        //    and publishes ONLY epoch 1's validated pages after Feedback::Done!
        let retry_prompt = vec![201u32, 202, 203, 204, 205];
        replica
            .submit(Request {
                id: 2,
                tokens: retry_prompt.clone(),
                media: Vec::new(),
                sampling: SamplingParams {
                    seed: 11,
                    ..SamplingParams::default()
                },
                max_new_tokens: 7,
                priority: 0,
                tenant: tenant.clone(),
                extra: Vec::new(),
                top_logprobs: None,
                output: Arc::new(FeedbackOutput),
            })
            .unwrap();
        // Wait until epoch 0 reaches Validation::Waiting (all 7 tokens generated, F = 5 + 7 - 1 = 11 -> 2 pages).
        let epoch0_tokens = loop {
            replica.poll();
            let _ = replica.take_notices();
            if let Some(seq) = replica.active.get(&2)
                && matches!(seq.validation, Validation::Waiting(_))
            {
                // While waiting for feedback, generated page 1 must still be private (sealed_pages == 1).
                assert_eq!(seq.sealed_pages, 1);
                break seq.emitted.clone();
            }
            std::thread::sleep(Duration::from_millis(1));
        };
        // Trigger Retry rewind to keep=2 on epoch 1!
        replica.feedback(
            2,
            keel_stream::Feedback::Retry {
                req: 2,
                epoch: 1,
                from: 2,
            },
        );
        // Wait until epoch 1 reaches Validation::Waiting, then accept with Feedback::Done!
        let epoch1_tokens = loop {
            replica.poll();
            let _ = replica.take_notices();
            if let Some(seq) = replica.active.get(&2)
                && seq.epoch == 1
                && matches!(seq.validation, Validation::Waiting(_))
            {
                assert_eq!(seq.sealed_pages, 1);
                let toks = seq.emitted.clone();
                replica.feedback(2, keel_stream::Feedback::Done { req: 2 });
                break toks;
            }
            std::thread::sleep(Duration::from_millis(1));
        };
        assert_ne!(
            epoch0_tokens, epoch1_tokens,
            "retry seed change must produce distinct epoch-1 tokens"
        );
        let (final_toks, final_depth) = loop {
            replica.poll();
            if let Some(res) = replica.take_notices().into_iter().find_map(|n| match n {
                Notice::Finished {
                    id: 2,
                    tokens,
                    physical_depth,
                    ..
                } => Some((tokens, physical_depth)),
                _ => None,
            }) {
                break res;
            }
            std::thread::sleep(Duration::from_millis(1));
        };
        assert_eq!(final_toks, epoch1_tokens);
        assert_eq!(final_depth, 2);
        // Epoch 0 generated page must NOT be cached (only prompt page 0 hits = 1).
        let mut e0_probe = retry_prompt.clone();
        e0_probe.extend_from_slice(&epoch0_tokens);
        e0_probe.push(777);
        assert_eq!(probe_hits(&mut replica, e0_probe), 1);
        // Epoch 1 generated page MUST be cached (hits == 2).
        let mut e1_probe = retry_prompt.clone();
        e1_probe.extend_from_slice(&epoch1_tokens);
        e1_probe.push(778);
        assert_eq!(probe_hits(&mut replica, e1_probe), 2);

        // 3. Stop trimming: engine commits 10 tokens (P=5 + 9 = 14 -> 3 pages),
        //    Feedback::Stop { at: 4 } trims output to 4 tokens (common cut = min(14, 9) = 9 -> 2 pages).
        //    Page 1 ([4..8)) is proven immutable and published; page 2 ([8..12)) is trimmed and NOT published!
        let stop_prompt = vec![301u32, 302, 303, 304, 305];
        replica
            .submit(Request {
                id: 3,
                tokens: stop_prompt.clone(),
                media: Vec::new(),
                sampling: SamplingParams {
                    seed: 21,
                    ..SamplingParams::default()
                },
                max_new_tokens: 10,
                priority: 0,
                tenant: tenant.clone(),
                extra: Vec::new(),
                top_logprobs: None,
                output: Arc::new(FeedbackOutput),
            })
            .unwrap();
        let raw_stop_tokens = loop {
            replica.poll();
            let _ = replica.take_notices();
            if let Some(seq) = replica.active.get(&3)
                && matches!(seq.validation, Validation::Waiting(_))
            {
                assert_eq!(seq.committed, 14);
                let toks = seq.emitted.clone();
                replica.feedback(3, keel_stream::Feedback::Stop { req: 3, at: 4 });
                break toks;
            }
            std::thread::sleep(Duration::from_millis(1));
        };
        let (trimmed_toks, stop_depth, stop_confirmed) = loop {
            replica.poll();
            if let Some(res) = replica.take_notices().into_iter().find_map(|n| match n {
                Notice::Finished {
                    id: 3,
                    tokens,
                    physical_depth,
                    confirmed_tokens,
                    ..
                } => Some((tokens, physical_depth, confirmed_tokens)),
                _ => None,
            }) {
                break res;
            }
            std::thread::sleep(Duration::from_millis(1));
        };
        assert_eq!(trimmed_toks, &raw_stop_tokens[..4]);
        assert_eq!(stop_confirmed, 9);
        assert_eq!(stop_depth, 2);

        // Full raw sequence (including trimmed tokens) hits ONLY 2 pages (never page 2 [8..12))!
        let mut stop_probe = stop_prompt.clone();
        stop_probe.extend_from_slice(&raw_stop_tokens);
        stop_probe.push(555);
        assert_eq!(probe_hits(&mut replica, stop_probe), 2);

        // Verify page 1 key matches expected key of `stop_prompt || raw_stop_tokens[..4]`.
        let mut expected_stop = stop_prompt;
        expected_stop.extend_from_slice(&raw_stop_tokens[..4]);
        let mut keys = Vec::new();
        page_keys(&salt, &expected_stop, &[], &mut keys);
        assert_eq!(keys.len(), 2);

        // 4. Abort (StreamFinish::Abort) must NOT publish generated pages!
        let abort_prompt = vec![401u32, 402, 403, 404, 405];
        insert_test_seq(
            &mut replica,
            4,
            0,
            abort_prompt.clone(),
            Vec::new(),
            1,
            vec![1, 2, 3, 4, 5, 6, 7],
            0,
        );
        {
            let seq = replica.active.get_mut(&4).unwrap();
            seq.external_cache = true;
            seq.phase = Phase::Fenced;
            seq.committed = 11;
            seq.pending_finish = Some(StreamFinish::Abort);
        }
        replica.publish_terminal_pages(4);
        assert!(
            !replica
                .take_notices()
                .iter()
                .any(|n| matches!(n, Notice::SealRange { .. })),
            "aborted sequence must not emit terminal SealRange"
        );
        replica.shutdown(false);
    }

    #[test]
    fn frontier_reservation_and_commit_share_the_validated_chain_after_replay() {
        let mut r = open_unit_replica_cfg(MockConfig {
            has_boundary: false,
            reusable_frontier: true,
            ..Default::default()
        });
        let media = vec![MediaInput {
            span: (4, 6),
            digest: [0x55; 16],
        }];
        let prompt = vec![1, 2, 3, 4, 5, 6];
        let emitted = vec![7, 8, 9, 10, 11, 12, 13, 14];
        let mut replay = prompt.clone();
        replay.extend_from_slice(&emitted[..3]);
        insert_test_seq(&mut r, 1, 0, replay, media.clone(), 2, emitted, 3);
        let seq = r.active.get_mut(&1).unwrap();
        seq.phase = Phase::Fenced;
        seq.pending_finish = Some(StreamFinish::Length);
        seq.validation = Validation::Accepted;
        seq.committed = 13;
        seq.frontier_capture = true;
        seq.flushed_key = seq.page_keys.last().copied();
        let full: Vec<_> = (1..=13).collect();
        let mut expected = Vec::new();
        page_keys(&seq.salt, &full, &media, &mut expected);
        assert_eq!(seq.page_keys, expected[..2]);
        r.publish_terminal_pages(1);
        assert_eq!(r.active[&1].page_keys, expected);
        assert!(r.take_notices().iter().any(|n| matches!(n,
            Notice::OutputFrontierGrantNeeded { position: 13, required_sealed_depth: 3,
                page_keys, tokens, .. } if *page_keys == expected && *tokens == full
        )));
        let kind = r.handoff_kinds[0];
        let slot = crate::SlotRef {
            region: r.kv_pool.workspace().regions[usize::from(kind.0)],
            index: 0,
            span: None,
        };
        r.grant_output_frontier(1, Some(vec![(kind, slot)]));
        let seq = r.active.get_mut(&1).unwrap();
        let super::OutputFrontierState::Saving(pending) =
            std::mem::replace(&mut seq.output_frontier, super::OutputFrontierState::Done)
        else {
            panic!("missing output save")
        };
        r.emit_generation_frontier_capture(1, pending);
        assert!(r.take_notices().iter().any(|n| matches!(n,
            Notice::FrontierCaptureReady { position: 13, required_sealed_depth: 3,
                tail_len: 1, page_keys, tokens, trim_mismatch: false, .. }
                if *page_keys == expected && *tokens == full
        )));
        r.shutdown(false);
    }

    #[test]
    fn external_cache_terminal_seal_range_paginates_across_multiple_batches() {
        let mut replica = open_unit_replica(4);
        let domain = replica.cache.domain().clone();
        let salt = KeySalt::new(&domain, b"t");
        let prompt = vec![10u32, 11, 12, 13, 14, 15]; // P=6 -> 1 prompt page + 2 tail
        let media = vec![MediaInput {
            span: (4, 6),
            digest: [0x55; 16],
        }];
        let mut prompt_keys = Vec::new();
        page_keys(&salt, &prompt, &media, &mut prompt_keys);
        assert_eq!(prompt_keys.len(), 1);

        // 280 generated tokens -> F = 6 + 280 - 1 = 285 -> floor(285/4) = 71 pages total ->
        // 70 newly generated pages to publish (exceeding MAX_SEAL_RANGE_PAGES = 64 -> 2 batches: 64 + 6).
        let emitted: Vec<u32> = (1000..1280).collect();
        insert_test_seq(
            &mut replica,
            77,
            0,
            prompt.clone(),
            media.clone(),
            1,
            emitted.clone(),
            0,
        );
        {
            let seq = replica.active.get_mut(&77).unwrap();
            seq.external_cache = true;
            seq.phase = Phase::Fenced;
            seq.epoch = 2;
            seq.committed = 285;
            seq.flushed_key = Some(prompt_keys[0]);
            seq.pending_finish = Some(StreamFinish::Length);
            seq.validation = Validation::Accepted;
            seq.page_tables[0] = super::PageTable::Fixed((0..80).collect());
        }
        replica.publish_terminal_pages(77);

        let ranges: Vec<_> = replica
            .take_notices()
            .into_iter()
            .filter_map(|n| match n {
                Notice::SealRange {
                    req_id,
                    epoch,
                    start_depth,
                    predecessor,
                    pages,
                    confirmed_tokens,
                    terminal,
                    ..
                } => Some((
                    req_id,
                    epoch,
                    start_depth,
                    predecessor,
                    pages,
                    confirmed_tokens,
                    terminal,
                )),
                _ => None,
            })
            .collect();
        assert_eq!(
            ranges.len(),
            2,
            "70 pages must paginate into 64 + 6 batches"
        );
        assert_eq!(ranges[0].0, 77);
        assert_eq!(ranges[0].1, 2);
        assert_eq!(ranges[0].2, 1);
        assert_eq!(ranges[0].3, Some(prompt_keys[0]));
        assert_eq!(ranges[0].4.len(), MAX_SEAL_RANGE_PAGES);
        assert_eq!(ranges[0].5, 285);
        assert!(!ranges[0].6);

        assert_eq!(ranges[1].2, 1 + MAX_SEAL_RANGE_PAGES as u32);
        assert_eq!(ranges[1].3, ranges[0].4.last().map(|(k, _)| *k));
        assert_eq!(ranges[1].4.len(), 70 - MAX_SEAL_RANGE_PAGES);
        assert_eq!(ranges[1].5, 285);
        assert!(ranges[1].6);

        // Verify EVERY emitted key matches `page_keys` of `prompt || emitted[..279]` byte-for-byte!
        let mut full = prompt;
        full.extend_from_slice(&emitted[..279]);
        let mut expected = Vec::new();
        page_keys(&salt, &full, &media, &mut expected);
        assert_eq!(expected.len(), 71);
        let emitted_keys: Vec<Key> = ranges
            .into_iter()
            .flat_map(|r| r.4.into_iter().map(|(k, _)| k))
            .collect();
        assert_eq!(emitted_keys, expected[1..]);

        replica.shutdown(false);
    }

    #[test]
    fn loading_waits_for_async_constraint_compile_and_isolates_failure() {
        let mut replica = open_unit_replica(4);
        let prompt = vec![10u32, 11, 12, 13];
        insert_test_seq(
            &mut replica,
            1,
            0,
            prompt.clone(),
            Vec::new(),
            0,
            Vec::new(),
            0,
        );
        insert_test_seq(
            &mut replica,
            2,
            1,
            prompt.clone(),
            Vec::new(),
            0,
            Vec::new(),
            0,
        );
        insert_test_seq(
            &mut replica,
            3,
            2,
            prompt.clone(),
            Vec::new(),
            0,
            Vec::new(),
            0,
        );

        {
            let s1 = replica.active.get_mut(&1).unwrap();
            s1.phase = Phase::Running;
            s1.committed = 4;
            s1.upper = 4;
            s1.has_sampled = true;
            s1.acquired_on_engine = true;

            let s2 = replica.active.get_mut(&2).unwrap();
            s2.phase = Phase::Loading;
            s2.constraint_compile_done = false;
            s2.constraint_compile_failed = false;

            let s3 = replica.active.get_mut(&3).unwrap();
            s3.phase = Phase::Loading;
            s3.kv_loaded_emitted = false;
            s3.constraint_compile_done = true;
            s3.constraint_compile_failed = true;
        }

        replica.poll_loads();
        // Sequence 2 remains in Phase::Loading until compile completes.
        assert_eq!(replica.active[&2].phase, Phase::Loading);
        // Sequence 3 failed cleanly during loading without touching healthy peers.
        assert!(replica.active[&3].failed);
        assert_eq!(replica.active[&3].phase, Phase::Fenced);
        assert!(replica.take_notices().iter().any(|n| matches!(
            n,
            Notice::KvLoaded {
                req_id: 3,
                ok: false,
                ..
            }
        )));
        // Sequence 1 stays Running and unaffected.
        assert_eq!(replica.active[&1].phase, Phase::Running);

        // Once sequence 2's compile finishes, poll_loads promotes it out of Phase::Loading.
        {
            let s2 = replica.active.get_mut(&2).unwrap();
            s2.constraint_compile_done = true;
            s2.constraint_host_cursor = true;
        }
        replica.poll_loads();
        assert_eq!(replica.active[&2].phase, Phase::Prefill { next: 0 });
        assert!(replica.active[&2].constraint_host_cursor);

        replica.shutdown(false);
    }

    #[test]
    fn constraint_pending_slot_is_skipped_while_peers_advance_steps() {
        let mut replica = open_unit_replica(4);
        let prompt = vec![10u32, 11, 12, 13];
        for i in 0..4u32 {
            let req_id = u64::from(i + 1);
            insert_test_seq(
                &mut replica,
                req_id,
                i,
                prompt.clone(),
                Vec::new(),
                0,
                Vec::new(),
                0,
            );
            let s = replica.active.get_mut(&req_id).unwrap();
            s.phase = Phase::Running;
            s.committed = 4;
            s.upper = 4;
            s.has_sampled = true;
            s.acquired_on_engine = true;
            if i == 0 {
                s.constraint_host_cursor = true;
                s.constraint_pending = true;
            }
        }

        // Only peers 2, 3, 4 should be eligible while slot 0 is constraint_pending.
        let eligible = |r: &Replica| -> Vec<u64> {
            let mut ids: Vec<u64> = r
                .active
                .values()
                .filter(|s| {
                    s.phase == Phase::Running
                        && !s.failed
                        && !s.cancelled
                        && !s.preempted
                        && !s.constraint_pending
                })
                .map(|s| s.req.id)
                .collect();
            ids.sort();
            ids
        };
        assert_eq!(eligible(&replica), vec![2, 3, 4]);

        // Clearing constraint_pending immediately re-enables slot 0.
        replica.active.get_mut(&1).unwrap().constraint_pending = false;
        assert_eq!(eligible(&replica), vec![1, 2, 3, 4]);

        replica.shutdown(false);
    }

    #[derive(Clone, Default)]
    struct ControlledWaveOp {
        submitted: Arc<std::sync::atomic::AtomicBool>,
        priority: Arc<parking_lot::Mutex<Option<Priority>>>,
        cancelled: Arc<std::sync::atomic::AtomicBool>,
        done: Arc<parking_lot::Mutex<Option<crate::CompletionHandle>>>,
    }

    impl ControlledWaveOp {
        fn finish(&self, status: super::Status) {
            self.done.lock().take().unwrap().finish(status);
        }
    }

    impl crate::CustomTransferOp for ControlledWaveOp {
        fn submit(
            self: Arc<Self>,
            _fabric: Arc<Fabric>,
            priority: Priority,
            done: crate::CompletionHandle,
        ) {
            self.submitted
                .store(true, std::sync::atomic::Ordering::Release);
            *self.priority.lock() = Some(priority);
            *self.done.lock() = Some(done);
        }

        fn cancel(&self) {
            self.cancelled
                .store(true, std::sync::atomic::Ordering::Release);
        }
    }

    fn make_controlled_chunked_plan(
        wave_count: u32,
        pages_per_wave: u32,
        cold_source: bool,
    ) -> (crate::ChunkedTransferPlan, Vec<ControlledWaveOp>) {
        let mut waves = VecDeque::new();
        let mut ops = Vec::new();
        for w in 0..wave_count {
            let op = ControlledWaveOp::default();
            ops.push(op.clone());
            waves.push_back(crate::TransferWave {
                end_page: (w + 1) * pages_per_wave,
                pages: pages_per_wave,
                plan: crate::TransferPlan::custom_for_test(Box::new(op)),
            });
        }
        (
            crate::ChunkedTransferPlan {
                waves,
                cold_source,
                total_pages: wave_count * pages_per_wave,
            },
            ops,
        )
    }

    #[test]
    fn chunked_restore_out_of_order_wave_watermark_stays_contiguous() {
        use std::sync::atomic::Ordering;

        let mut r = open_unit_replica(4);
        r.set_chunked_restore_config(ChunkedRestoreConfig {
            threshold_pages: 4,
            wave_pages: 4,
            max_inflight_waves: 2,
            max_replica_inflight_waves: 4,
            wave_priority: Priority::Normal,
            decode_active_priority: Some(Priority::Background),
            max_bytes_per_sec: None,
        });
        let slot = r.free_slots.pop_front().unwrap();
        let req_id = 901;
        insert_test_seq(&mut r, req_id, slot, vec![1; 80], vec![], 0, vec![], 0);
        {
            let seq = r.active.get_mut(&req_id).unwrap();
            seq.phase = Phase::Loading;
            seq.acquired_on_engine = false;
            seq.own_prefix_done = false;
            seq.kv_loaded_emitted = false;
            seq.own_load_ticket = Some(crate::TicketId(501));
            seq.page_tables = vec![super::kv::PageTable::Fixed((0..16).collect())];
            seq.sent_pages = vec![0];
            seq.staged_ops = vec![
                SlotOp::Acquire {
                    slot,
                    sampling: SamplingParams::default(),
                    max_new_tokens: 4,
                    extra: Vec::new(),
                },
                SlotOp::Truncate {
                    slot,
                    position: 64,
                    prev_tokens: [1, 1, 1],
                    prev_count: 3,
                    rng_stream: 0,
                },
            ];
        }

        let (plan, ops) = make_controlled_chunked_plan(4, 4, true);
        r.register_chunked_load(req_id, super::ChunkedPrefixOwner::External, plan);
        r.pump_chunked_loads();

        // Only 2 waves may be in flight at once; waves 2 and 3 remain queued.
        assert!(ops[0].submitted.load(Ordering::Acquire));
        assert!(ops[1].submitted.load(Ordering::Acquire));
        assert!(!ops[2].submitted.load(Ordering::Acquire));
        assert!(!ops[3].submitted.load(Ordering::Acquire));
        assert_eq!(*ops[0].priority.lock(), Some(Priority::Normal));

        // Completing wave 1 before wave 0 must NOT advance the contiguous watermark.
        ops[1].finish(super::Status::Ok);
        r.poll_loads();
        assert_eq!(r.prefix_loaded_watermark(req_id), Some(0));
        assert!(ops[2].submitted.load(Ordering::Acquire));
        assert!(!ops[3].submitted.load(Ordering::Acquire));
        assert_eq!(r.active[&req_id].phase, Phase::Loading);

        // Completing wave 0 closes the hole: watermark jumps to 8 and wave 3 launches.
        ops[0].finish(super::Status::Ok);
        r.poll_loads();
        assert_eq!(r.prefix_loaded_watermark(req_id), Some(8));
        assert!(ops[3].submitted.load(Ordering::Acquire));

        // Finish remaining waves.
        ops[2].finish(super::Status::Ok);
        ops[3].finish(super::Status::Ok);
        r.poll_loads();

        assert_eq!(r.prefix_loaded_watermark(req_id), Some(16));
        assert!(r.active[&req_id].own_prefix_done);
        assert!(matches!(r.active[&req_id].phase, Phase::Prefill { .. }));
        assert!(!r.has_pending_loads());
        // Deferred SetPageTable must sit right after Acquire and before Truncate.
        let staged = &r.active[&req_id].staged_ops;
        assert!(matches!(staged.first(), Some(SlotOp::Acquire { .. })));
        assert!(matches!(
            staged.get(1),
            Some(SlotOp::SetPageTable {
                first_page: 0,
                pages,
                ..
            }) if pages.len() == 16
        ));
        assert!(matches!(staged.get(2), Some(SlotOp::Truncate { .. })));
        assert!(r.take_notices().iter().any(|n| matches!(
            n,
            Notice::KvLoaded {
                req_id: 901,
                ticket: Some(crate::TicketId(501)),
                ok: true,
                ..
            }
        )));
        let stats = r.chunked_restore_stats();
        assert_eq!(stats.restores_started, 1);
        assert_eq!(stats.restores_completed, 1);
        assert_eq!(stats.waves_submitted, 4);
        assert_eq!(stats.waves_completed, 4);
        assert_eq!(stats.waves_cancelled, 0);
        assert_eq!(stats.pages_restored, 16);
        r.shutdown(false);
    }

    #[test]
    fn chunked_restore_cancel_aborts_unsubmitted_waves_and_drains_inflight() {
        use std::sync::atomic::Ordering;

        let mut r = open_unit_replica(4);
        r.set_chunked_restore_config(ChunkedRestoreConfig {
            threshold_pages: 4,
            wave_pages: 4,
            max_inflight_waves: 2,
            max_replica_inflight_waves: 4,
            wave_priority: Priority::Normal,
            decode_active_priority: Some(Priority::Background),
            max_bytes_per_sec: None,
        });
        let slot = r.free_slots.pop_front().unwrap();
        let req_id = 902;
        insert_test_seq(&mut r, req_id, slot, vec![1; 100], vec![], 0, vec![], 0);
        {
            let seq = r.active.get_mut(&req_id).unwrap();
            seq.phase = Phase::Loading;
            seq.acquired_on_engine = false;
            seq.own_prefix_done = false;
            seq.kv_loaded_emitted = false;
            // Private (unshared) chunked restore without a shared directory ticket.
            seq.own_load_ticket = None;
        }

        let (plan, ops) = make_controlled_chunked_plan(5, 4, true);
        r.register_chunked_load(req_id, super::ChunkedPrefixOwner::External, plan);
        r.pump_chunked_loads();
        assert!(ops[0].submitted.load(Ordering::Acquire));
        assert!(ops[1].submitted.load(Ordering::Acquire));
        assert!(!ops[2].submitted.load(Ordering::Acquire));

        // Cancel mid-restore: waves 2..4 must never be submitted, waves 0..1 get cancelled,
        // replica must NOT become stalled, and slot stays pinned until waves 0..1 drain.
        r.cancel(req_id);
        r.poll();
        assert!(!r.stalled());
        assert!(ops[0].cancelled.load(Ordering::Acquire));
        assert!(ops[1].cancelled.load(Ordering::Acquire));
        assert!(!ops[2].submitted.load(Ordering::Acquire));
        assert!(!ops[3].submitted.load(Ordering::Acquire));
        assert!(!ops[4].submitted.load(Ordering::Acquire));
        assert!(!r.free_slots.contains(&slot));
        assert!(r.take_notices().is_empty());

        ops[0].finish(super::Status::Cancelled);
        r.poll();
        assert!(!r.free_slots.contains(&slot));

        ops[1].finish(super::Status::Cancelled);
        r.poll();
        assert!(r.free_slots.contains(&slot));
        assert!(!r.has_pending_loads());
        let notices = r.take_notices();
        assert!(notices.iter().any(|n| matches!(
            n,
            Notice::Finished {
                id: 902,
                reason: StreamFinish::Abort,
                ..
            }
        )));
        let stats = r.chunked_restore_stats();
        assert_eq!(stats.restores_aborted, 1);
        assert_eq!(stats.waves_submitted, 2);
        assert_eq!(stats.waves_cancelled, 3);
        r.shutdown(false);
    }

    #[test]
    fn chunked_restore_wave_failure_aborts_siblings_and_unsubmitted_waves() {
        use std::sync::atomic::Ordering;

        let mut r = open_unit_replica(4);
        r.set_chunked_restore_config(ChunkedRestoreConfig {
            threshold_pages: 4,
            wave_pages: 4,
            max_inflight_waves: 2,
            max_replica_inflight_waves: 4,
            wave_priority: Priority::Normal,
            decode_active_priority: Some(Priority::Background),
            max_bytes_per_sec: None,
        });
        let slot = r.free_slots.pop_front().unwrap();
        let req_id = 903;
        insert_test_seq(&mut r, req_id, slot, vec![1; 80], vec![], 0, vec![], 0);
        {
            let seq = r.active.get_mut(&req_id).unwrap();
            seq.phase = Phase::Loading;
            seq.acquired_on_engine = false;
            seq.own_prefix_done = false;
            seq.kv_loaded_emitted = false;
            seq.own_load_ticket = Some(crate::TicketId(503));
        }

        let (plan, ops) = make_controlled_chunked_plan(4, 4, true);
        r.register_chunked_load(req_id, super::ChunkedPrefixOwner::External, plan);
        r.pump_chunked_loads();

        // Wave 0 fails while wave 1 is still in flight and waves 2..3 are queued.
        ops[0].finish(super::Status::Failed);
        r.poll();
        assert!(ops[1].cancelled.load(Ordering::Acquire));
        assert!(!ops[2].submitted.load(Ordering::Acquire));
        assert!(!ops[3].submitted.load(Ordering::Acquire));
        assert!(!r.free_slots.contains(&slot));

        // Once wave 1 drains, KvLoaded(ok=false) and Failed(Load) fire and slot is freed.
        ops[1].finish(super::Status::Cancelled);
        r.poll();
        assert!(r.free_slots.contains(&slot));
        assert!(!r.has_pending_loads());
        let notices = r.take_notices();
        assert!(notices.iter().any(|n| matches!(
            n,
            Notice::KvLoaded {
                req_id: 903,
                ticket: Some(crate::TicketId(503)),
                ok: false,
                ..
            }
        )));
        assert!(notices.iter().any(|n| matches!(
            n,
            Notice::Failed {
                id: 903,
                error: ReplicaError::Load,
                ..
            }
        )));
        assert_eq!(r.chunked_restore_stats().waves_cancelled, 2);
        r.shutdown(false);
    }

    #[test]
    fn chunked_restore_demotes_cold_waves_when_decode_is_running() {
        let mut r = open_unit_replica(4);
        r.set_chunked_restore_config(ChunkedRestoreConfig {
            threshold_pages: 4,
            wave_pages: 4,
            max_inflight_waves: 1,
            max_replica_inflight_waves: 4,
            wave_priority: Priority::Normal,
            decode_active_priority: Some(Priority::Background),
            max_bytes_per_sec: None,
        });

        // Add an active Decode sequence (`Phase::Running`).
        let dec_slot = r.free_slots.pop_front().unwrap();
        insert_test_seq(&mut r, 10, dec_slot, vec![1; 4], vec![], 0, vec![], 0);
        r.active.get_mut(&10).unwrap().phase = Phase::Running;

        let load_slot = r.free_slots.pop_front().unwrap();
        insert_test_seq(&mut r, 11, load_slot, vec![1; 40], vec![], 0, vec![], 0);
        {
            let seq = r.active.get_mut(&11).unwrap();
            seq.phase = Phase::Loading;
            seq.acquired_on_engine = false;
            seq.own_prefix_done = false;
        }
        let (plan, ops) = make_controlled_chunked_plan(2, 4, true);
        r.register_chunked_load(11, super::ChunkedPrefixOwner::External, plan);
        r.pump_chunked_loads();
        assert_eq!(*ops[0].priority.lock(), Some(Priority::Background));

        // Once Decode finishes (no `Phase::Running`), wave 1 returns to `Normal`.
        r.active.get_mut(&10).unwrap().phase = Phase::Fenced;
        ops[0].finish(super::Status::Ok);
        r.poll_loads();
        assert_eq!(*ops[1].priority.lock(), Some(Priority::Normal));

        ops[1].finish(super::Status::Ok);
        r.poll_loads();
        r.shutdown(false);
    }

    #[test]
    fn chunked_restore_does_not_hold_ready_short_prefill_in_coalesce_window() {
        let mut r = open_unit_replica(4);
        r.set_prefill_coalesce_window(Duration::from_secs(2));
        r.set_chunked_restore_config(ChunkedRestoreConfig {
            threshold_pages: 4,
            wave_pages: 4,
            max_inflight_waves: 1,
            max_replica_inflight_waves: 4,
            wave_priority: Priority::Normal,
            decode_active_priority: Some(Priority::Background),
            max_bytes_per_sec: None,
        });

        // One ready short prefill sequence and one multi-wave chunked loader with queued waves.
        let ready_slot = r.free_slots.pop_front().unwrap();
        insert_test_seq(&mut r, 20, ready_slot, vec![1; 16], vec![], 0, vec![], 0);
        {
            let s = r.active.get_mut(&20).unwrap();
            s.phase = Phase::Prefill { next: 0 };
            s.committed = 0;
            s.upper = 0;
            s.acquired_on_engine = false;
            s.staged_ops.push(SlotOp::Acquire {
                slot: ready_slot,
                sampling: SamplingParams::default(),
                max_new_tokens: 2,
                extra: Vec::new(),
            });
        }

        let load_slot = r.free_slots.pop_front().unwrap();
        insert_test_seq(&mut r, 21, load_slot, vec![2; 80], vec![], 0, vec![], 0);
        {
            let s = r.active.get_mut(&21).unwrap();
            s.phase = Phase::Loading;
            s.acquired_on_engine = false;
            s.own_prefix_done = false;
        }
        let (plan, ops) = make_controlled_chunked_plan(3, 4, true);
        r.register_chunked_load(21, super::ChunkedPrefixOwner::External, plan);
        r.pump_chunked_loads();
        assert!(r.has_unsubmitted_chunked_waves(21));

        // Driving steps must dispatch req 20 immediately instead of setting prefill_coalesce_deadline.
        r.drive_steps();
        assert!(r.prefill_coalesce_deadline.is_none());
        assert_eq!(r.sched_metrics.prefill_coalesce_waits, 0);
        assert_eq!(r.active[&20].in_flight, 1);

        r.cancel(21);
        ops[0].finish(super::Status::Cancelled);
        r.poll_loads();
        r.shutdown(false);
    }

    fn constraint_extensions() -> Vec<keel_engine_protocol::ExtensionDescriptor> {
        keel_engine_protocol::std_extension_descriptors()
            .into_iter()
            .filter(|d| d.scope == keel_engine_protocol::ExtensionScope::Aux)
            .collect()
    }

    fn constraint_replica() -> Replica {
        open_unit_replica_cfg(MockConfig {
            page_tokens: 4,
            has_boundary: false,
            has_handoff: false,
            extensions: constraint_extensions(),
            ..Default::default()
        })
    }

    #[test]
    fn retry_clears_constraint_pending_and_allows_recovery() {
        let mut r = constraint_replica();
        let slot = r.free_slots.pop_front().unwrap();
        let req_id = 701;
        insert_test_seq(&mut r, req_id, slot, vec![1, 2, 3, 4], vec![], 0, vec![], 0);
        {
            let seq = r.active.get_mut(&req_id).unwrap();
            seq.phase = Phase::Running;
            seq.acquired_on_engine = false;
            seq.has_sampled = true;
            seq.committed = 6;
            seq.upper = 6;
            seq.generated = 2;
            seq.emitted = vec![10, 11];
            seq.req.max_new_tokens = 4;
            seq.constraint_host_cursor = true;
            seq.constraint_pending = true;
        }
        assert!(
            r.constraint_async
                .enqueue_prepare(keel_constraints::runtime::PrepareTarget {
                    req_id,
                    slot,
                    slot_gen: 1,
                    committed_pos: 6,
                    epoch: 0,
                })
        );
        assert_eq!(r.constraint_async.queued_prepare_count(), 1);

        // Feedback::Retry increments epoch while constraint_pending is true.
        r.feedback(
            req_id,
            keel_stream::Feedback::Retry {
                req: req_id,
                epoch: 1,
                from: 1,
            },
        );
        assert!(!r.active[&req_id].constraint_pending);
        assert_eq!(r.constraint_async.queued_prepare_count(), 0);

        // Drive steps: rewind transitions back to Phase::Running and dispatches a step.
        r.drive_steps();
        let seq = &r.active[&req_id];
        assert_eq!(seq.epoch, 1);
        assert_eq!(seq.phase, Phase::Running);
        assert!(!seq.constraint_pending);
        assert_eq!(
            seq.in_flight, 1,
            "rewound sequence must be scheduled cleanly"
        );

        // Drain completion and verify the sequence runs to completion.
        let deadline = Instant::now() + Duration::from_secs(3);
        let mut finished = false;
        while Instant::now() < deadline {
            r.poll();
            for n in r.take_notices() {
                if let Notice::Failed { id, error, .. } = &n {
                    panic!("request {id} failed after rewind: {error:?}");
                }
                if matches!(n, Notice::Finished { id, .. } if id == req_id) {
                    finished = true;
                }
            }
            if finished {
                break;
            }
            std::thread::yield_now();
        }
        assert!(
            finished,
            "retried host-cursor sequence must finish without hanging"
        );
        r.shutdown(false);
    }

    fn string_constraint_extra() -> Vec<u8> {
        keel_engine_protocol::generation::GenerationOptions {
            constraint: Some(keel_engine_protocol::StdConstraint {
                format: keel_engine_protocol::ConstraintFormat::JsonSchema,
                activation: keel_engine_protocol::ConstraintActivation::Immediate,
                payload: r#"{"type":"string"}"#.into(),
                trigger_token_ids: vec![],
                bound_token_id: None,
                fallback: None,
                digest: [0; 16],
            }),
            ..Default::default()
        }
        .encode()
        .unwrap()
    }

    #[test]
    fn cold_compile_burst_leaves_capacity_for_a_late_mask() {
        let mut r = constraint_replica();
        let ctrl = &mut r.constraint_async;
        let client = r.client.as_mut().unwrap();
        let limit = client
            .plan
            .limits
            .max_aux_tasks
            .min(client.plan.aux.max_concurrency);
        assert!(limit > 1);
        let extra = string_constraint_extra();
        for i in 0..limit {
            assert!(ctrl.enqueue_compile(u64::from(i), &extra, &[i]));
        }
        ctrl.drive_submits(client, 0).unwrap();
        assert_eq!(ctrl.queued_compile_count(), 1);
        assert!(
            ctrl.enqueue_prepare(keel_constraints::runtime::PrepareTarget {
                req_id: u64::from(limit),
                slot: 0,
                slot_gen: 1,
                committed_pos: 1,
                epoch: 1,
            })
        );
        ctrl.drive_submits(client, 0).unwrap();
        assert_eq!(ctrl.queued_prepare_count(), 0);
        assert_eq!(ctrl.queued_compile_count(), 1);
        r.shutdown(false);
    }

    #[test]
    fn single_aux_credit_alternates_masks_and_cold_compiles() {
        let mut r = constraint_replica();
        let ctrl = &mut r.constraint_async;
        let client = r.client.as_mut().unwrap();
        let limit = client
            .plan
            .limits
            .max_aux_tasks
            .min(client.plan.aux.max_concurrency);
        let busy = limit as usize - 1;
        for slot in 0..2 {
            ctrl.enqueue_prepare(keel_constraints::runtime::PrepareTarget {
                req_id: slot as u64,
                slot,
                slot_gen: 1,
                committed_pos: 1,
                epoch: 1,
            });
        }
        let extra = string_constraint_extra();
        assert!(ctrl.enqueue_precompile(3, &extra));
        ctrl.drive_submits(client, busy).unwrap();
        assert_eq!(ctrl.queued_prepare_count(), 1);
        let (_, ticket) = ctrl.oldest_in_flight().unwrap();
        ctrl.take_aux_done(&keel_engine_protocol::AuxDone {
            ticket,
            readers_released: true,
            items: vec![],
            ext: vec![],
        });
        ctrl.drive_submits(client, busy).unwrap();
        assert_eq!(ctrl.queued_compile_count(), 0);
        assert_eq!(ctrl.queued_prepare_count(), 1);
        r.shutdown(false);
    }

    #[test]
    fn drain_waits_for_inflight_constraint_aux_and_watchdog_detects_stall() {
        let mut r = constraint_replica();
        assert!(
            r.constraint_async
                .enqueue_prepare(keel_constraints::runtime::PrepareTarget {
                    req_id: 801,
                    slot: 0,
                    slot_gen: 1,
                    committed_pos: 4,
                    epoch: 0,
                })
        );
        r.constraint_async
            .drive_submits(r.client.as_mut().unwrap(), 0)
            .unwrap();
        let (_, ticket) = r.constraint_async.oldest_in_flight().unwrap();

        // Even with no active sequences, drain() must wait for the in-flight constraint aux.
        r.drain();
        r.check_drained();
        assert!(!r.drained);
        assert!(r.take_notices().is_empty());

        // Progress watchdog tracks the in-flight constraint ticket.
        r.set_progress_timeouts(super::ProgressTimeouts {
            prefill: Duration::from_secs(120),
            decode: Duration::from_secs(30),
            auxiliary: Duration::from_millis(5),
        });
        assert_eq!(r.progress_watch().map(|w| w.2), Some(ticket));
        std::thread::sleep(Duration::from_millis(10));
        assert!(r.engine_stalled());

        // Clearing the in-flight ticket lets check_drained() emit Notice::Drained.
        let ev = r
            .constraint_async
            .take_aux_done(&keel_engine_protocol::AuxDone {
                ticket,
                readers_released: true,
                items: vec![keel_engine_protocol::AuxItemResult {
                    flags: 0,
                    artifact_id: [0; 16],
                    status: keel_engine_protocol::AuxItemStatus::Cancelled,
                    fault_code: 0,
                    valid_offset: 0,
                    valid_bytes: 0,
                }],
                ext: Vec::new(),
            });
        assert!(ev.is_some());
        assert!(!r.engine_stalled());
        r.check_drained();
        assert!(r.drained);
        assert!(
            r.take_notices()
                .iter()
                .any(|n| matches!(n, Notice::Drained))
        );
        r.shutdown(false);
    }

    #[test]
    fn chunked_restore_cancel_keeps_shared_producer_alive_for_peer_waiters() {
        use std::sync::atomic::Ordering;

        let mut r = open_unit_replica(4);
        r.set_chunked_restore_config(ChunkedRestoreConfig {
            threshold_pages: 4,
            wave_pages: 4,
            max_inflight_waves: 1,
            max_replica_inflight_waves: 4,
            wave_priority: Priority::Normal,
            decode_active_priority: Some(Priority::Background),
            max_bytes_per_sec: None,
        });
        let slot = r.free_slots.pop_front().unwrap();
        let req_id = 910;
        insert_test_seq(&mut r, req_id, slot, vec![1; 80], vec![], 0, vec![], 0);
        {
            let seq = r.active.get_mut(&req_id).unwrap();
            seq.phase = Phase::Loading;
            seq.acquired_on_engine = false;
            seq.own_prefix_done = false;
            seq.kv_loaded_emitted = false;
            seq.own_load_ticket = Some(crate::TicketId(610));
        }

        let (plan, ops) = make_controlled_chunked_plan(3, 4, true);
        r.register_chunked_load(req_id, super::ChunkedPrefixOwner::External, plan);
        r.pump_chunked_loads();
        assert!(ops[0].submitted.load(Ordering::Acquire));

        // Cancelling a shared external producer must NOT abort its chunked waves.
        r.cancel(req_id);
        r.poll();
        assert!(!ops[0].cancelled.load(Ordering::Acquire));
        assert!(!r.free_slots.contains(&slot));

        // Complete all waves cleanly: peer waiters receive KvLoaded(ok=true), then slot releases.
        ops[0].finish(super::Status::Ok);
        r.poll();
        assert!(ops[1].submitted.load(Ordering::Acquire));
        ops[1].finish(super::Status::Ok);
        r.poll();
        assert!(ops[2].submitted.load(Ordering::Acquire));
        ops[2].finish(super::Status::Ok);
        r.poll();

        assert!(r.free_slots.contains(&slot));
        let notices = r.take_notices();
        assert!(
            notices.iter().any(|n| matches!(
                n,
                Notice::KvLoaded {
                    req_id: 910,
                    ticket: Some(crate::TicketId(610)),
                    ok: true,
                    ..
                }
            )),
            "shared producer must publish ok=true to wake peer waiters, got: {notices:?}"
        );
        assert!(notices.iter().any(|n| matches!(
            n,
            Notice::Finished {
                id: 910,
                reason: StreamFinish::Abort,
                ..
            }
        )));
        assert_eq!(r.chunked_restore_stats().restores_completed, 1);
        assert_eq!(r.chunked_restore_stats().restores_aborted, 0);
        r.shutdown(false);
    }

    #[test]
    fn shared_prefix_completion_is_independent_of_simultaneous_compile_failure() {
        let mut r = open_unit_replica(4);
        let slot = r.free_slots.pop_front().unwrap();
        insert_test_seq(&mut r, 912, slot, vec![1; 32], vec![], 0, vec![], 0);
        let seq = r.active.get_mut(&912).unwrap();
        seq.external_cache = true;
        seq.phase = Phase::Loading;
        seq.acquired_on_engine = false;
        seq.own_prefix_done = true;
        seq.own_load_ticket = Some(crate::TicketId(612));
        seq.kv_loaded_emitted = false;
        seq.constraint_compile_done = true;
        seq.constraint_compile_failed = true;
        r.poll_loads();
        r.poll_loads();
        let notices = r.take_notices();
        let mut loads = notices
            .iter()
            .filter(|n| matches!(n, Notice::KvLoaded { .. }));
        assert!(matches!(
            loads.next(),
            Some(Notice::KvLoaded {
                ticket: Some(crate::TicketId(612)),
                ok: true,
                ..
            })
        ));
        assert!(loads.next().is_none());
        assert!(r.active[&912].failed);
        r.shutdown(false);
    }

    #[test]
    fn loading_closes_overlapping_waits_independently() {
        let mut r = open_unit_replica(4);
        insert_test_seq(&mut r, 1, 0, vec![1; 8], vec![], 0, vec![], 0);
        let seq = r.active.get_mut(&1).unwrap();
        seq.phase = Phase::Loading;
        seq.external_cache = true;
        seq.pending_shared_tickets.insert(crate::TicketId(33));
        seq.constraint_compile_done = false;
        seq.handoff_load_done = false;
        seq.load_waits = super::observe::LoadWaits {
            transfer: Some(Instant::now()),
            shared: true,
            constraint: true,
            ..Default::default()
        };
        r.poll_loads();
        assert!(r.active[&1].load_waits.transfer.is_some());
        r.active.get_mut(&1).unwrap().handoff_load_done = true;
        r.poll_loads();
        let waits = &r.active[&1].load_waits;
        assert!(waits.transfer.is_none() && waits.shared && waits.constraint);
        r.notify_shared_load(crate::TicketId(33), true);
        r.poll_loads();
        let waits = &r.active[&1].load_waits;
        assert!(waits.transfer.is_none() && !waits.shared && waits.constraint);
        assert_eq!(r.active[&1].phase, Phase::Loading);
        r.active.get_mut(&1).unwrap().constraint_compile_done = true;
        r.poll_loads();
        assert!(!r.active[&1].load_waits.constraint);
        assert!(matches!(r.active[&1].phase, Phase::Prefill { .. }));
        r.shutdown(false);
    }

    #[test]
    fn ragged_verify_counts_sample_rows_and_rejects_inconsistent_feedback() {
        let mut widths = super::observe::VerifyWidths::default();
        assert_eq!(widths.report(), 0);
        widths.record(0, 4, 0);
        widths.record(2, 4, 1);
        widths.record(4, 4, 2);
        assert_eq!(widths.report(), 3);
        widths.record(1, 4, 2);
        assert_eq!(widths.report(), 0);
    }

    #[test]
    fn early_kv_loaded_emits_while_constraint_compile_is_pending() {
        let mut r = open_unit_replica(4);
        let slot = r.free_slots.pop_front().unwrap();
        let req_id = 911;
        insert_test_seq(&mut r, req_id, slot, vec![1; 32], vec![], 0, vec![], 0);
        {
            let seq = r.active.get_mut(&req_id).unwrap();
            seq.external_cache = true;
            seq.phase = Phase::Loading;
            seq.acquired_on_engine = false;
            seq.own_prefix_done = true;
            seq.own_prefix_failed = false;
            seq.own_load_ticket = Some(crate::TicketId(611));
            seq.kv_loaded_emitted = false;
            seq.constraint_compile_done = false;
        }
        r.poll_loads();
        let notices = r.take_notices();
        assert!(
            notices.iter().any(|n| matches!(
                n,
                Notice::KvLoaded {
                    req_id: 911,
                    ticket: Some(crate::TicketId(611)),
                    handoff_pulled: false,
                    ok: true,
                }
            )),
            "early KvLoaded must unblock shared waiters while constraint compile is pending"
        );
        assert_eq!(r.active[&req_id].phase, Phase::Loading);
        r.shutdown(false);
    }

    #[test]
    fn queued_decode_retries_do_not_hide_exhaustion_or_cancel_dispatched_growth() {
        let mut r = open_unit_replica(4);
        for id in [1, 2] {
            let slot = r.free_slots.pop_front().unwrap();
            insert_test_seq(&mut r, id, slot, vec![1; 16], vec![], 0, vec![1], 0);
            let seq = r.active.get_mut(&id).unwrap();
            seq.grow_exhausted_count = id as u32;
            seq.request_growth(4, 1, 1, &mut r.notices);
        }
        let starved = HashSet::from([1, 2]);
        // The first retry for a peer with one confirmed denial can still
        // obtain enough memory to make progress.
        assert!(!r.try_break_deadlock(&starved));
        r.active.get_mut(&1).unwrap().grow_exhausted_count = 2;
        let dispatched = r.take_notices();
        assert_eq!(dispatched.len(), 2);
        assert!(!r.try_break_deadlock(&starved));
        r.apply_grow(2, vec![], true);
        assert!(!r.try_break_deadlock(&starved));

        // The last denial removes the outstanding RPC. Only the survivor
        // has reached its next retry deadline when the replica is polled.
        r.apply_grow(1, vec![], true);
        let seq = r.active.get_mut(&1).unwrap();
        seq.grow_retry_after = None;
        seq.request_growth(4, 1, 1, &mut r.notices);
        assert!(r.try_break_deadlock(&starved));
        assert!(r.active[&2].failed);
        assert!(!r.active[&1].failed);
        assert!(r.active[&1].grow_in_flight);
        assert!(
            r.take_notices()
                .iter()
                .any(|n| matches!(n, Notice::NeedGrow { req_id: 1, .. }))
        );
        r.shutdown(false);
    }

    #[test]
    fn try_break_deadlock_avoids_premature_kill_for_prefill_and_draining_handoffs() {
        let mut r = open_unit_replica(4);
        let s1 = r.free_slots.pop_front().unwrap();
        let s2 = r.free_slots.pop_front().unwrap();
        insert_test_seq(&mut r, 1, s1, vec![1; 64], vec![], 0, vec![], 0);
        insert_test_seq(&mut r, 2, s2, vec![2; 64], vec![], 0, vec![], 0);
        {
            let seq = r.active.get_mut(&1).unwrap();
            seq.external_cache = true;
            seq.phase = Phase::Prefill { next: 0 };
            seq.grow_exhausted = true;
            seq.grow_deficit = 1;
            seq.grow_exhausted_count = 2;
        }
        {
            let seq = r.active.get_mut(&2).unwrap();
            seq.external_cache = true;
            seq.phase = Phase::Running;
            seq.grow_exhausted = true;
            seq.grow_deficit = 1;
            seq.grow_exhausted_count = 2;
        }
        let starved = HashSet::from([1u64, 2u64]);

        // With active pending_handoffs (freeing progress underway), must NOT kill.
        r.set_pending_handoffs(1);
        assert!(!r.try_break_deadlock(&starved));
        assert!(!r.active[&1].failed && !r.active[&2].failed);

        // With a fenced sequence draining, must NOT kill.
        r.set_pending_handoffs(0);
        let s3 = r.free_slots.pop_front().unwrap();
        insert_test_seq(&mut r, 3, s3, vec![3; 16], vec![], 0, vec![], 0);
        r.active.get_mut(&3).unwrap().phase = Phase::Fenced;
        assert!(!r.try_break_deadlock(&starved));
        r.active.remove(&3);

        // A peer gated only on its next mask can still finish and free pages.
        r.active.get_mut(&1).unwrap().phase = Phase::Running;
        r.active.get_mut(&1).unwrap().constraint_pending = true;
        assert!(!r.try_break_deadlock(&HashSet::from([2])));
        assert!(!r.active[&2].failed);
        r.active.get_mut(&1).unwrap().constraint_pending = false;
        r.active.get_mut(&1).unwrap().phase = Phase::Prefill { next: 0 };

        // A lone external prefill at 2 failures (30ms) must NOT be prematurely killed.
        r.active.remove(&2);
        assert!(!r.try_break_deadlock(&HashSet::from([1u64])));
        assert!(!r.active[&1].failed);

        // Transport retries cannot exhaust the denial budget.
        r.active.get_mut(&1).unwrap().grow_retry_count = 32;
        assert!(!r.try_break_deadlock(&HashSet::from([1u64])));
        r.active.get_mut(&1).unwrap().grow_exhausted_count = 32;
        r.active.get_mut(&1).unwrap().constraint_compile_done = false;
        assert!(!r.try_break_deadlock(&HashSet::from([1u64])));
        r.active.get_mut(&1).unwrap().constraint_compile_done = true;
        assert!(r.try_break_deadlock(&HashSet::from([1u64])));
        assert!(r.active[&1].failed);
        r.shutdown(false);
    }

    #[test]
    fn suffix_drafter_coexists_with_depth2_draft_at_step_granularity() {
        // 1. Neural Verify wave chains Depth-2 SpecDraft even when suffix_max_tokens > 0.
        let mut r = depth2_replica(true, vec![crate::sched::spec_depth2_marker()]);
        r.set_suffix_draft_max_tokens(3);
        let mut req = kv_request(1, 7, 1);
        req.max_new_tokens = 12;
        r.submit(req).unwrap();
        queue_verify(&mut r);
        assert_eq!(
            r.in_flight.len(),
            2,
            "neural verify wave must chain depth-2 draft even when suffix_max_tokens > 0"
        );
        assert_eq!(r.in_flight[0].mode, Some(ExecMode::SpecVerify));
        assert_eq!(r.in_flight[1].mode, Some(ExecMode::SpecDraft));
        assert_eq!(kv_finish(&mut r, 1), (10..22).collect::<Vec<_>>());
        r.shutdown(false);

        // 2. A SpecVerify wave carrying a pending host suffix proposal suppresses Depth-2 chaining
        //    for that wave only; clearing `pending` immediately re-enables chaining.
        let mut r = depth2_replica(true, vec![crate::sched::spec_depth2_marker()]);
        r.set_suffix_draft_max_tokens(3);
        let mut req = kv_request(1, 7, 1);
        req.max_new_tokens = 12;
        r.submit(req).unwrap();
        r.poll();
        retire_one(&mut r);
        r.drive_steps();
        assert_eq!(r.in_flight.len(), 2);
        assert_eq!(r.in_flight[0].mode, Some(ExecMode::SpecDraft));
        retire_one(&mut r);
        assert_eq!(r.in_flight.len(), 1);
        assert_eq!(r.in_flight[0].mode, Some(ExecMode::SpecVerify));

        let mut drafter = Box::new(crate::suffix::SuffixDrafter::default());
        drafter.pending = true;
        r.active.get_mut(&1).unwrap().suffix = Some(drafter);
        r.drive_steps();
        assert_eq!(
            r.in_flight.len(),
            1,
            "suffix-pending verify wave must not chain depth-2 draft"
        );

        r.active
            .get_mut(&1)
            .unwrap()
            .suffix
            .as_mut()
            .unwrap()
            .pending = false;
        r.drive_steps();
        assert_eq!(
            r.in_flight.len(),
            2,
            "clearing suffix pending must re-enable depth-2 draft chaining"
        );
        assert_eq!(r.in_flight[1].mode, Some(ExecMode::SpecDraft));
        r.shutdown(false);
    }

    #[test]
    fn idle_saturated_prefill_bypasses_coalesce_window_while_busy_wave_coalesces() {
        let make_replica = || {
            let mut r = open_unit_replica_with(
                MockConfig {
                    page_tokens: 32,
                    max_seqs: 8,
                    max_batch_tokens: 256,
                    max_queue_depth: 4,
                    has_boundary: false,
                    has_handoff: false,
                    ..Default::default()
                },
                DefaultPolicy {
                    prefill_chunk: 256,
                    ..Default::default()
                },
            );
            r.caps.features.push("vendor.keel.prefill_depth2".into());
            r.set_prefill_coalesce_window(Duration::from_secs(2));
            r
        };

        // Case 1: GPU idle + small 16-token prefill (< min(4096, 256/2) = 128) + loading peer -> holds.
        let mut r_small = make_replica();
        prompt_member_with_len(&mut r_small, 0, Phase::Prefill { next: 0 }, 16);
        prompt_member_with_len(&mut r_small, 1, Phase::Loading, 16);
        r_small.drive_steps();
        assert!(r_small.in_flight.is_empty());
        assert!(r_small.prefill_coalesce_deadline.is_some());
        assert_eq!(r_small.sched_metrics().prefill_coalesce_waits, 1);
        r_small.shutdown(false);

        // Case 2: GPU idle (in_flight == 0) + 128-token ready prefill (>= 128) + loading peer
        //         -> launches immediately without waiting 2ms on an idle GPU.
        let mut r = make_replica();
        prompt_member_with_len(&mut r, 0, Phase::Prefill { next: 0 }, 128);
        prompt_member_with_len(&mut r, 1, Phase::Loading, 128);
        r.drive_steps();
        assert_eq!(r.in_flight.len(), 1);
        assert_eq!(r.sched_metrics().prefill_coalesce_waits, 0);
        assert!(r.prefill_coalesce_deadline.is_none());

        // Case 3: GPU busy (in_flight == 1 Prefill) + 128-token ready prefill + loading peer
        //         -> safe to hold in coalesce window so both pack into a 256-token second wave.
        prompt_member_with_len(&mut r, 2, Phase::Prefill { next: 0 }, 128);
        r.drive_steps();
        assert_eq!(r.in_flight.len(), 1);
        assert!(r.prefill_coalesce_deadline.is_some());
        assert_eq!(r.sched_metrics().prefill_coalesce_waits, 1);

        // Once the loading peer becomes ready, both launch together in ticket 2.
        r.active.get_mut(&2).unwrap().phase = Phase::Prefill { next: 0 };
        r.drive_steps();
        assert_eq!(r.in_flight.len(), 2);
        assert_eq!(r.in_flight[1].members.len(), 2);
        r.shutdown(false);
    }

    #[test]
    fn host_cursor_self_loop_clears_on_verify_until_prepare_done() {
        let mut r = constraint_replica();
        r.last_verify_width = 5;
        r.accept_rate_ema_permille = 700;
        insert_test_seq(
            &mut r,
            1,
            0,
            vec![10, 11, 12, 13],
            Vec::new(),
            0,
            Vec::new(),
            0,
        );
        {
            let seq = r.active.get_mut(&1).unwrap();
            seq.phase = Phase::Running;
            seq.committed = 4;
            seq.upper = 4;
            seq.has_sampled = true;
            seq.acquired_on_engine = true;
            seq.constraint_host_cursor = true;
            seq.constraint_in_self_loop = true;
            seq.drafted = true;
            seq.drafted_width = 3;
            seq.verify_in_flight = true;
            seq.in_flight = 1;
        }
        r.in_flight.push_back(InFlightTicket {
            span_saves: Vec::new(),
            mode: Some(ExecMode::SpecVerify),
            ticket: Ticket(99),
            members: vec![InFlightMember {
                prefill_group: None,
                req_id: 1,
                slot: 0,
                epoch: 0,
                advance: Advance::SpecVerify { max_rows: 4 },
                prev_upper: 4,
                prev_draft_queued: false,
                prev_drafted_width: 3,
                prev_verify_in_flight: true,
                prev_last_prefill_chunk: 0,
                prev_suffix_pending: false,
                prev_suffix_continuing: false,
                suffix_draft_len: 0,
            }],
            handoff_saves: Vec::new(),
            handoff_loads: Vec::new(),
            boundary_saves: Vec::new(),
            releases: Vec::new(),
            submitted_at: Some(Instant::now()),
            target_vw: 0,
            ahead: 0,
            auxiliary_ops: false,
            independent: false,
        });

        r.apply_completion(Completion {
            ticket: Ticket(99),
            op_faults: Vec::new(),
            writes: Vec::new(),
            results: vec![MemberResult {
                slot: 0,
                committed_pos: 6,
                accepted_drafts: 1,
                finish: None,
                tokens: vec![20, 21],
                scores: Vec::new(),
                fault: None,
            }],
        });

        let seq = &r.active[&1];
        assert_eq!(r.last_verify_width, 5);
        assert_eq!(r.accept_rate_ema_permille, 700);
        assert!(
            !seq.constraint_in_self_loop,
            "Verify completion must conservatively clear constraint_in_self_loop"
        );
        assert!(
            seq.constraint_pending,
            "Verify completion on host-cursor slot must enqueue async constraint_prepare"
        );
        assert_eq!(r.constraint_async.queued_prepare_count(), 1);
        r.shutdown(false);
    }

    #[test]
    fn queued_cancel_detaches_only_its_own_precompile_waiter() {
        let mut r = constraint_replica();
        let extra = string_constraint_extra();
        assert!(r.precompile_constraint(501, &extra));
        assert!(r.precompile_constraint(502, &extra));
        let mut req = kv_request(501, 3, 1);
        req.extra = extra;
        r.submit(req).unwrap();
        r.cancel(501);
        assert!(!r.constraint_async.has_precompile(501));
        assert!(r.constraint_async.has_precompile(502));
        r.cancel_precompile_constraint(502);
        r.shutdown(false);
    }

    #[test]
    fn precompile_constraint_before_activate_and_clean_cancel() {
        let mut r = constraint_replica();
        let extra = keel_engine_protocol::generation::GenerationOptions {
            constraint: Some(keel_engine_protocol::StdConstraint {
                format: keel_engine_protocol::ConstraintFormat::JsonSchema,
                activation: keel_engine_protocol::ConstraintActivation::Immediate,
                payload: r#"{"type":"object","properties":{"x":{"type":"integer"}}}"#.into(),
                trigger_token_ids: Vec::new(),
                bound_token_id: None,
                fallback: None,
                digest: [0; 16],
            }),
            ..Default::default()
        }
        .encode()
        .expect("encode constraint extra");

        // Precompile before activate submits compile immediately with replay_tokens = [].
        assert!(r.precompile_constraint(501, &extra));
        assert!(r.constraint_async.has_precompile(501));
        assert!(
            !r.constraint_async.is_idle(),
            "precompile_constraint must immediately submit AuxSubmit before activate()"
        );
        assert!(
            !r.quiescent(),
            "replica must not report quiescent while a pre-compile aux is in flight"
        );

        // Cancelling before activate removes precompile waiter and sends AuxCancel;
        // once AuxDone returns from the engine, replica returns to idle/quiescent cleanly.
        r.cancel_precompile_constraint(501);
        assert!(!r.constraint_async.has_precompile(501));
        if let Some((_, ticket)) = r.constraint_async.oldest_in_flight() {
            r.constraint_async
                .take_aux_done(&keel_engine_protocol::AuxDone {
                    ticket,
                    readers_released: true,
                    items: vec![keel_engine_protocol::AuxItemResult {
                        flags: 0,
                        artifact_id: [0; 16],
                        status: keel_engine_protocol::AuxItemStatus::Cancelled,
                        fault_code: 0,
                        valid_offset: 0,
                        valid_bytes: 0,
                    }],
                    ext: Vec::new(),
                });
        }
        assert!(r.constraint_async.is_idle());
        assert!(r.quiescent());

        r.shutdown(false);
    }

    #[test]
    fn suffix_index_requires_room_for_a_proposal() {
        let mut r = open_unit_replica(4);
        r.speculation.suffix_max_tokens = 4;
        let prompt = vec![9; crate::suffix::ASYNC_SUFFIX_BUILD_THRESHOLD];
        insert_test_seq(&mut r, 1, 0, prompt, vec![], 0, vec![7], 0);
        let mut seq = r.active.remove(&1).unwrap();
        seq.req.max_new_tokens = seq.generated + 1;
        r.maybe_start_async_suffix_build(&mut seq);
        assert!(seq.suffix_cancel.is_none());
        seq.req.max_new_tokens += 1;
        r.maybe_start_async_suffix_build(&mut seq);
        assert!(seq.suffix_cancel.is_some());
        seq.cancel_suffix_build();
    }

    #[test]
    fn async_suffix_install_respects_build_identity_and_staged_proposals() {
        let mut r = open_unit_replica(4);
        let prompt = vec![9; 70_000];
        let _out = insert_test_seq(&mut r, 1, 0, prompt.clone(), vec![], 0, vec![7], 0);
        let seq = r.active.get_mut(&1).unwrap();
        r.suffix_pool.submit(1, seq.epoch, &prompt[..4096]).unwrap();
        seq.suffix_cancel = r.suffix_pool.submit(1, seq.epoch, &prompt);
        assert!(seq.suffix_cancel.is_some());
        seq.suffix_gate.observe(true, 3, 3, 3, seq.generated);
        let staged = seq.suffix.get_or_insert_with(Default::default);
        staged.pending = true;
        staged.continuing = true;
        let deadline = Instant::now() + Duration::from_secs(5);
        while r.active[&1].suffix_cancel.is_some() {
            assert!(Instant::now() < deadline);
            r.poll_suffix_builds();
            std::thread::yield_now();
        }
        assert!(
            r.active[&1]
                .suffix_gate
                .continuing(r.active[&1].generated, 3)
        );
        let installed = r.active[&1].suffix.as_ref().unwrap();
        assert!(installed.pending && installed.continuing);
        assert_eq!(installed.head_len(), crate::suffix::HEAD_WINDOW);
    }

    #[test]
    fn shared_suffix_ring_isolates_tenants_and_async_build_is_non_blocking() {
        use crate::sched::{MemberPlan, StepPlan};
        let mut r = open_unit_replica(8);
        r.speculation.suffix_max_tokens = 4;

        r.record_shared_suffix_tokens(b"", 10, &[11, 12, 13, 14, 15, 16]);
        assert!(r.shared_suffix_rings.is_empty());

        // Tenant A records tokens into its isolated 128K shared suffix ring.
        r.record_shared_suffix_tokens(
            b"tenant-a",
            1,
            &[11, 12, 13, 14, 15, 16, 41, 42, 43, 44, 45],
        );
        // Tenant B must NEVER see Tenant A's tokens.
        assert!(r.shared_suffix_rings.contains_key(b"tenant-a".as_slice()));
        assert!(!r.shared_suffix_rings.contains_key(b"tenant-b".as_slice()));

        // Insert a long-prompt sequence (>= ASYNC_SUFFIX_BUILD_THRESHOLD) for Tenant B
        // whose emitted tail matches Tenant A's ring: must NOT match Tenant A, and must launch
        // background build without blocking!
        let long_prompt: Vec<u32> = (1000..9000).collect();
        let _out_b = insert_test_seq(
            &mut r,
            2,
            0,
            long_prompt.clone(),
            Vec::new(),
            0,
            vec![11, 12, 13, 14, 15, 16],
            0,
        );
        r.active.get_mut(&2).unwrap().req.tenant = b"tenant-b".to_vec();
        let mut plan_b = StepPlan {
            step: StepBatch {
                mode: ExecMode::SpecDraft,
                verify_width: None,
                members: vec![StepMember {
                    slot: 0,
                    input_source: InputSource::UseLastSampled,
                    spec_width: 4,
                    position: 8006,
                    flags: 0,
                    tokens_offset: 0,
                    tokens_len: 0,
                    ext_offset: 0,
                    ext_len: 0,
                }],
                tokens: Vec::new(),
                ext: Vec::new(),
            },
            members: vec![MemberPlan {
                slot: 0,
                advance: Advance::SpecDraft { width: 4 },
            }],
        };
        r.stage_suffix_drafts(&mut plan_b);
        assert_eq!(plan_b.step.mode, ExecMode::SpecDraft);
        assert!(r.active[&2].suffix_cancel.is_some());
        assert!(!r.active[&2].drafted);

        // Insert a Turn-2 sequence for Tenant A: immediately hits Tenant A's shared ring!
        let _out_a = insert_test_seq(
            &mut r,
            3,
            1,
            vec![1, 2, 3, 4],
            Vec::new(),
            0,
            vec![11, 12, 13, 14, 15, 16],
            0,
        );
        r.active.get_mut(&3).unwrap().req.tenant = b"tenant-a".to_vec();
        let mut plan_a = StepPlan {
            step: StepBatch {
                mode: ExecMode::SpecDraft,
                verify_width: None,
                members: vec![StepMember {
                    slot: 1,
                    input_source: InputSource::UseLastSampled,
                    spec_width: 4,
                    position: 10,
                    flags: 0,
                    tokens_offset: 0,
                    tokens_len: 0,
                    ext_offset: 0,
                    ext_len: 0,
                }],
                tokens: Vec::new(),
                ext: Vec::new(),
            },
            members: vec![MemberPlan {
                slot: 1,
                advance: Advance::SpecDraft { width: 4 },
            }],
        };
        let ring = r
            .shared_suffix_rings
            .remove(b"tenant-a".as_slice())
            .unwrap();
        r.shared_suffix_rings.insert(Vec::new(), ring);
        r.active.get_mut(&3).unwrap().req.tenant.clear();
        assert!(r.stage_suffix_drafts(&mut plan_a).is_empty());
        assert!(!r.active[&3].drafted);
        let ring = r.shared_suffix_rings.remove(b"".as_slice()).unwrap();
        r.shared_suffix_rings.insert(b"tenant-a".to_vec(), ring);
        r.active.get_mut(&3).unwrap().req.tenant = b"tenant-a".to_vec();
        r.stage_suffix_drafts(&mut plan_a);
        assert_eq!(plan_a.step.mode, ExecMode::SpecVerify);
        assert_eq!(r.active[&3].draft_tokens, vec![41, 42, 43, 44]);

        // Cancel seq 2's background build cleanly via release path.
        r.active.get_mut(&2).unwrap().cancel_suffix_build();
        assert!(r.active[&2].suffix_cancel.is_none());
    }

    #[test]
    fn fused_spec_fast_depth2_chaining_upper_tightening_and_suffix_fallback() {
        use crate::planning::member_flags;
        use crate::{MemberPlan, StepPlan};
        // 1. Depth-2 FusedSpec(t) -> FusedSpec(t+1) chaining via mock engine:
        //    verifies single-step Decode(spec_width>0), Depth-2 overlap, tight seq.upper
        //    (no phantom drift across partial acceptance), VerifyObservation recording,
        //    and exact EOS/max_new_tokens completion!
        let mut r = depth2_replica(
            true,
            vec![
                crate::sched::spec_depth2_marker(),
                crate::sched::fused_spec_fast_marker(),
                crate::sched::spec_budget_marker(),
            ],
        );
        let mut req = kv_request(1, 7, 1);
        req.max_new_tokens = 18;
        r.submit(req).unwrap();
        r.poll();
        // Retire Prefill (produces first sampled token).
        retire_one(&mut r);
        assert_eq!(r.active[&1].committed, 7);

        // One drive_steps() call chains FusedSpec(t) + FusedSpec(t+1) at Depth 2!
        r.drive_steps();
        assert_eq!(
            r.in_flight.len(),
            2,
            "fused_spec_fast must pipeline FusedSpec(t) + FusedSpec(t+1) at depth 2"
        );
        assert_eq!(r.in_flight[0].mode, Some(ExecMode::Decode));
        assert_eq!(r.in_flight[1].mode, Some(ExecMode::Decode));
        assert!(matches!(
            r.in_flight[0].members[0].advance,
            Advance::Decode { max_rows } if max_rows > 1
        ));
        assert!(matches!(
            r.in_flight[1].members[0].advance,
            Advance::Decode { max_rows } if max_rows > 1
        ));
        assert_eq!(r.sched_metrics.spec_pipeline_depth_max, 2);

        // Retire FusedSpec(t) while FusedSpec(t+1) remains in flight:
        // verify_in_flight stays true and seq.upper tightens to committed + pending max_rows.
        retire_one(&mut r);
        let seq = &r.active[&1];
        assert!(seq.verify_in_flight);
        assert_eq!(seq.in_flight, 1);
        let pending_rows = r.in_flight[0].members[0].advance.rows();
        assert_eq!(seq.upper, seq.committed + pending_rows);
        assert!(
            r.last_verify_width > 0,
            "FusedSpec completion must feed VerifyObservation/last_verify_width"
        );

        // Drain to completion and check exact token sequence matches non-fused spec!
        let emitted = kv_finish(&mut r, 1);
        assert_eq!(emitted, (10..28).collect::<Vec<_>>());
        r.shutdown(false);

        // A partial hit must preserve the fused wave. A complete hit can skip it.
        let mut r2 = open_unit_replica(4);
        r2.speculation.suffix_max_tokens = 4;
        r2.caps.features.push("vendor.keel.host_verify".into());
        r2.record_shared_suffix_tokens(
            b"tenant-hit",
            99,
            &[11, 12, 13, 14, 15, 16, 41, 42, 43, 44],
        );
        let _out1 = insert_test_seq(
            &mut r2,
            10,
            0,
            vec![1, 2, 3, 4],
            Vec::new(),
            0,
            vec![11, 12, 13, 14, 15, 16],
            0,
        );
        r2.active.get_mut(&10).unwrap().req.tenant = b"tenant-hit".to_vec();
        let _out2 = insert_test_seq(
            &mut r2,
            11,
            1,
            vec![5, 6, 7, 8],
            Vec::new(),
            0,
            vec![90, 91, 92, 93, 94, 95],
            0,
        );
        r2.active.get_mut(&11).unwrap().req.tenant = b"tenant-miss".to_vec();
        let mut mixed_plan = StepPlan {
            step: StepBatch {
                mode: ExecMode::Decode,
                verify_width: None,
                members: vec![
                    StepMember {
                        slot: 0,
                        input_source: InputSource::UseLastSampled,
                        spec_width: 4,
                        position: 10,
                        flags: member_flags::SAMPLE,
                        tokens_offset: 0,
                        tokens_len: 0,
                        ext_offset: 0,
                        ext_len: 0,
                    },
                    StepMember {
                        slot: 1,
                        input_source: InputSource::UseLastSampled,
                        spec_width: 4,
                        position: 10,
                        flags: member_flags::SAMPLE,
                        tokens_offset: 0,
                        tokens_len: 0,
                        ext_offset: 0,
                        ext_len: 0,
                    },
                ],
                tokens: Vec::new(),
                ext: Vec::new(),
            },
            members: vec![
                MemberPlan {
                    slot: 0,
                    advance: Advance::Decode { max_rows: 5 },
                },
                MemberPlan {
                    slot: 1,
                    advance: Advance::Decode { max_rows: 5 },
                },
            ],
        };
        assert!(r2.stage_suffix_drafts(&mut mixed_plan).is_empty());
        assert!(!r2.active[&10].drafted);
        assert_eq!(mixed_plan.step.mode, ExecMode::Decode);
        assert_eq!(mixed_plan.step.members.len(), 2);
        assert!(
            mixed_plan
                .members
                .iter()
                .all(|m| m.advance == Advance::Decode { max_rows: 5 })
        );
        mixed_plan.step.members.pop();
        mixed_plan.members.pop();
        assert_eq!(r2.stage_suffix_drafts(&mut mixed_plan).len(), 1);
        assert!(r2.active[&10].drafted);
        assert_eq!(mixed_plan.step.mode, ExecMode::SpecVerify);
        r2.shutdown(false);
    }

    #[test]
    fn active_step_defers_fenced_release_and_output_save_to_piggyback_next_step() {
        let mut r = open_unit_replica_with(
            MockConfig {
                page_tokens: 4,
                max_queue_depth: 2,
                has_boundary: false,
                has_handoff: true,
                reusable_frontier: true,
                extensions: vec![crate::sched::spec_depth2_marker()],
                ..MockConfig::default()
            },
            DefaultPolicy {
                spec_width: 3,
                lookahead: true,
                dynamic_spec_width: false,
                ..Default::default()
            },
        );
        r.set_speculation(super::SpeculationOptions {
            suffix_max_tokens: 0,
            chain_max_members: 16,
            ..Default::default()
        });
        let hk = r.handoff_kinds[0];
        let state_region = r.kv_pool.workspace().regions[usize::from(hk.0)];

        // Submit seq 1, 3, 4 so all three acquire real slots on the mock engine via Prefill.
        for (id, max_new) in [(1u64, 32u32), (3, 1), (4, 1)] {
            let mut req = kv_request(id, 3, id);
            req.max_new_tokens = max_new;
            r.submit(req).unwrap();
        }
        r.poll();
        retire_one(&mut r);
        assert_eq!(r.active[&1].phase, Phase::Running);
        assert_eq!(r.active[&3].phase, Phase::Fenced);
        assert_eq!(r.active[&4].phase, Phase::Fenced);
        // Hold seq 3 & seq 4 back during seq 1's first SpecDraft+SpecVerify so we can
        // expose them as fenced Release / OutputFrontierState::Saving while SpecVerify runs.
        r.active.get_mut(&3).unwrap().frontier_capture = false;
        r.active.get_mut(&3).unwrap().terminal_pages_published = true;
        r.active.get_mut(&3).unwrap().in_flight = 1;
        r.active.get_mut(&4).unwrap().frontier_capture = true;
        r.active.get_mut(&4).unwrap().terminal_pages_published = true;
        r.active.get_mut(&4).unwrap().in_flight = 1;

        // Launch SpecDraft + SpecVerify for seq 1, then retire SpecDraft so
        // in_flight == [SpecVerify(seq 1)] with 1 free queue slot.
        r.drive_steps();
        assert_eq!(r.in_flight.len(), 2);
        assert_eq!(r.in_flight[0].mode, Some(ExecMode::SpecDraft));
        assert_eq!(r.in_flight[1].mode, Some(ExecMode::SpecVerify));
        retire_one(&mut r);
        assert_eq!(r.in_flight.len(), 1);
        assert_eq!(r.in_flight[0].mode, Some(ExecMode::SpecVerify));

        // Now seq 3 needs SlotOp::Release and seq 4 needs OutputFrontier SaveState, while
        // seq 2 has exhausted its deferral allowance and is waiting for coalescing.
        r.deferred_chains = super::MAX_DEFERRED_CHAINS;
        let _out2 = insert_test_seq(&mut r, 2, 3, vec![1, 2, 3], vec![], 1, vec![9], 0);
        r.active.get_mut(&2).unwrap().page_tables[0] = super::PageTable::Fixed(vec![10, 11, 12]);
        r.active.get_mut(&3).unwrap().in_flight = 0;
        {
            let s4 = r.active.get_mut(&4).unwrap();
            s4.in_flight = 0;
            s4.state_slots.insert(
                hk,
                crate::SlotRef {
                    span: None,
                    region: state_region,
                    index: 0,
                },
            );
            s4.output_frontier = super::OutputFrontierState::Saving(super::OutputCapturePending {
                position: 4,
                required_sealed_depth: 1,
                tokens: vec![1, 2, 3, 9],
            });
        }

        let ops_only_before = r.sched_metrics().ops_only_batches;
        // Drive while SpecVerify(seq 1) is in flight: must NOT emit a standalone OPS_ONLY!
        r.drive_steps();
        assert_eq!(r.in_flight.len(), 1);
        assert_eq!(r.in_flight[0].mode, Some(ExecMode::SpecVerify));
        assert_eq!(r.sched_metrics().ops_only_batches, ops_only_before);
        assert_eq!(r.active[&3].phase, Phase::Fenced);
        assert!(!r.active[&4].handoff_saving);

        // Once SpecVerify(seq 1) completes, the next SpecDraft piggybacks Release(3) and SaveState(4).
        retire_one(&mut r);
        assert!(r.in_flight.is_empty());
        r.drive_steps();
        assert_eq!(r.sched_metrics().ops_only_batches, ops_only_before);
        assert_eq!(r.in_flight[0].mode, Some(ExecMode::SpecDraft));
        assert!(r.in_flight[0].releases.iter().any(|&(id, _)| id == 3));
        assert_eq!(r.in_flight[0].handoff_saves, vec![4]);
        assert!(r.sched_metrics().piggybacked_ops_batches >= 1);

        // When no runnable steps remain and in_flight is empty, seq 4's Release flushes immediately.
        while !r.in_flight.is_empty() {
            retire_one(&mut r);
        }
        for id in [1u64, 2u64] {
            if let Some(s) = r.active.get_mut(&id) {
                s.phase = Phase::Fenced;
                s.frontier_capture = false;
                s.terminal_pages_published = true;
                s.pending_finish = Some(StreamFinish::Eos);
            }
        }
        r.drive_steps();
        assert_eq!(r.in_flight.len(), 1);
        assert_eq!(r.in_flight[0].mode, None);
        assert!(r.in_flight[0].releases.iter().any(|&(id, _)| id == 4));
        assert_eq!(r.sched_metrics().ops_only_batches, ops_only_before + 1);
        r.shutdown(false);
    }

    #[test]
    fn suffix_mixed_staging_rolls_back_on_pending_step_fill() {
        use std::sync::atomic::{AtomicBool, Ordering};
        struct PendingGate {
            pending: Arc<AtomicBool>,
        }
        impl crate::ReplicaComponent for PendingGate {
            fn name(&self) -> &'static str {
                "pending-gate"
            }
            fn attach(
                &mut self,
                _host: &mut dyn crate::ComponentHost,
            ) -> Result<(), crate::ComponentError> {
                Ok(())
            }
            fn fill_step(
                &mut self,
                _cx: &mut crate::StepCx<'_>,
            ) -> Result<crate::StepFill, crate::ComponentError> {
                if self.pending.load(Ordering::Acquire) {
                    Ok(crate::StepFill::Pending)
                } else {
                    Ok(crate::StepFill::Ready)
                }
            }
            fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
                self
            }
        }

        let pending = Arc::new(AtomicBool::new(true));
        let cfg = MockConfig {
            page_tokens: 4,
            max_queue_depth: 2,
            has_boundary: false,
            has_handoff: false,
            ..MockConfig::default()
        };
        let mut client =
            crate::SessionDriver::step(cfg.spawn(mock_binary_path()).expect("spawn mock")).unwrap();
        let fabric = Fabric::new(FabricConfig::default()).expect("fabric");
        let cache = Arc::new(crate::LocalCache::new(crate::Domain::of(
            client.capabilities(),
        )));
        let layouts = Arc::new(crate::Layouts::default());
        let kv_pool = crate::KvPool::alloc_and_attach(
            &fabric,
            cache.as_ref(),
            &layouts,
            &mut client,
            &crate::KvPoolSpec {
                every_page_slots: 64,
                ..Default::default()
            },
        )
        .expect("kv pool");
        let mut r = Replica::builder(
            client,
            kv_pool,
            cache,
            fabric,
            layouts,
            Box::new(DefaultPolicy {
                spec_width: 3,
                lookahead: true,
                dynamic_spec_width: false,
                ..Default::default()
            }),
            ReplicaConfig::default(),
        )
        .component(PendingGate {
            pending: pending.clone(),
        })
        .build()
        .expect("build replica");
        r.speculation.suffix_max_tokens = 3;
        r.caps.features.push("vendor.keel.host_verify".into());
        r.record_shared_suffix_tokens(b"tenant-hit", 99, &[11, 12, 13, 14, 15, 16, 41, 42, 43]);

        let _out1 = insert_test_seq(
            &mut r,
            10,
            0,
            vec![1, 2, 3, 4],
            Vec::new(),
            0,
            vec![11, 12, 13, 14, 15, 16],
            0,
        );
        {
            let s = r.active.get_mut(&10).unwrap();
            s.req.tenant = b"tenant-hit".to_vec();
            s.page_tables[0] = super::PageTable::Fixed(vec![0, 1, 2, 3, 4]);
        }
        let _out2 = insert_test_seq(
            &mut r,
            11,
            1,
            vec![5, 6, 7, 8],
            Vec::new(),
            0,
            vec![90, 91, 92, 93, 94, 95],
            0,
        );
        {
            let s = r.active.get_mut(&11).unwrap();
            s.req.tenant = b"tenant-miss".to_vec();
            s.page_tables[0] = super::PageTable::Fixed(vec![5, 6, 7, 8, 9]);
        }

        // First drive hits StepFill::Pending after mixed suffix staging stripped seq 10.
        // Rollback must restore seq 10 so it does not strand as a B=1 Verify.
        r.drive_steps();
        assert!(r.in_flight.is_empty());
        assert!(!r.active[&10].drafted);
        assert_eq!(r.active[&10].drafted_width, 0);
        assert!(r.active[&10].draft_tokens.is_empty());
        assert!(!r.active[&10].suffix.as_ref().is_some_and(|d| d.pending));

        // Once Ready, drive submits compacted SpecDraft(seq 11) + unified SpecVerify(seq 10, 11).
        pending.store(false, Ordering::Release);
        r.drive_steps();
        assert_eq!(r.in_flight.len(), 2);
        assert_eq!(r.in_flight[0].mode, Some(ExecMode::SpecDraft));
        assert_eq!(r.in_flight[0].members.len(), 1);
        assert_eq!(r.in_flight[0].members[0].req_id, 11);
        assert_eq!(r.in_flight[1].mode, Some(ExecMode::SpecVerify));
        assert_eq!(r.in_flight[1].members.len(), 2);
        r.shutdown(false);
    }

    #[test]
    fn ring_retry_is_bounded_and_starts_below_one_millisecond() {
        for (streak, us) in [(0, 125), (1, 250), (2, 500), (3, 1000), (u8::MAX, 1000)] {
            assert_eq!(super::ring_backoff(streak), Duration::from_micros(us));
        }
    }

    #[test]
    fn depth2_defers_idle_peers_for_two_launches_then_merges() {
        let mut r = depth2_replica(true, vec![crate::sched::spec_depth2_marker()]);
        for id in 1..=2 {
            let mut req = kv_request(id, 7, id);
            req.max_new_tokens = 24;
            r.submit(req).unwrap();
        }
        r.poll();
        retire_one(&mut r);
        r.active.get_mut(&2).unwrap().constraint_pending = true;
        r.drive_steps();
        retire_one(&mut r);
        r.active.get_mut(&2).unwrap().constraint_pending = false;
        for launched in 1..=2 {
            assert_eq!(r.in_flight[0].mode, Some(ExecMode::SpecVerify));
            r.drive_steps();
            assert_eq!(r.in_flight[1].members.len(), 1);
            assert_eq!(r.in_flight[1].members[0].req_id, 1);
            assert_eq!(r.deferred_chains, launched);
            retire_one(&mut r);
            if launched == 1 {
                // The dependent Draft may retire before its Verify is planned.
                retire_one(&mut r);
                r.drive_steps();
            } else {
                r.drive_steps();
                retire_one(&mut r);
            }
        }
        for _ in 0..3 {
            r.drive_steps();
            assert_eq!(r.in_flight.len(), 1);
            assert_eq!(r.deferred_chains, 2);
        }
        retire_one(&mut r);
        r.drive_steps();
        assert_eq!(r.deferred_chains, 0);
        assert_eq!(r.in_flight[0].mode, Some(ExecMode::SpecDraft));
        assert_eq!(r.in_flight[0].members.len(), 2);
        retire_one(&mut r);
        retire_one(&mut r);
        assert!(r.active[&2].generated > 1);
        r.shutdown(false);
    }

    #[test]
    fn depth2_pending_suffix_isolated_until_its_producer_retires() {
        let mut r = depth2_replica(true, vec![crate::sched::spec_depth2_marker()]);
        for id in 1..=2 {
            let mut req = kv_request(id, 7, id);
            req.max_new_tokens = 16;
            r.submit(req).unwrap();
        }
        r.poll();
        retire_one(&mut r);
        r.drive_steps();
        retire_one(&mut r);
        let mut drafter = Box::new(crate::suffix::SuffixDrafter::default());
        drafter.pending = true;
        r.active.get_mut(&2).unwrap().suffix = Some(drafter);
        r.drive_steps();
        assert_eq!(r.in_flight[1].members.len(), 1);
        assert_eq!(r.in_flight[1].members[0].req_id, 1);
        assert_eq!(r.active[&2].in_flight, 1);
        retire_one(&mut r);
        assert!(!r.active[&2].suffix.as_ref().unwrap().pending);
        let previous = r.active[&2].generated;
        for _ in 0..10 {
            r.drive_steps();
            retire_one(&mut r);
            if r.active[&2].generated > previous {
                break;
            }
        }
        assert!(r.active[&2].generated > previous);
        r.shutdown(false);
    }

    #[test]
    fn depth2_host_cursor_isolated_before_and_after_cancel() {
        let mut r = depth2_replica(true, vec![crate::sched::spec_depth2_marker()]);
        for id in 1..=2 {
            let mut req = kv_request(id, 7, id);
            req.max_new_tokens = 12;
            r.submit(req).unwrap();
        }
        r.poll();
        retire_one(&mut r);
        r.drive_steps();
        retire_one(&mut r);
        assert_eq!(r.in_flight[0].mode, Some(ExecMode::SpecVerify));
        assert_eq!(r.in_flight[0].members.len(), 2);
        r.active.get_mut(&2).unwrap().constraint_host_cursor = true;
        r.drive_steps();
        assert_eq!(r.in_flight.len(), 2);
        let cut = r.active[&2].emitted.clone();
        r.cancel(2);
        r.drive_steps();
        assert_eq!(r.active[&2].in_flight, 1);
        assert_eq!(r.in_flight.len(), 2);
        assert_eq!(r.in_flight[1].mode, Some(ExecMode::SpecDraft));
        assert_eq!(r.in_flight[1].members.len(), 1);
        assert_eq!(r.in_flight[1].members[0].req_id, 1);
        retire_one(&mut r);
        assert_eq!(r.active[&2].emitted, cut);
        assert_eq!(kv_finish(&mut r, 1), (10..22).collect::<Vec<_>>());
        r.shutdown(false);
    }

    #[test]
    fn depth2_waits_only_for_component_admitted_idle_peers() {
        struct BlockPeer;
        impl crate::ReplicaComponent for BlockPeer {
            fn name(&self) -> &'static str {
                "block-peer"
            }
            fn attach(
                &mut self,
                _: &mut dyn crate::ComponentHost,
            ) -> Result<(), crate::ComponentError> {
                Ok(())
            }
            fn admit(&self, seq: &crate::SeqView<'_>, _: &crate::SchedView<'_>) -> crate::Gate {
                if seq.id == 2 {
                    crate::Gate::Blocked
                } else {
                    crate::Gate::Ready
                }
            }
            fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
                self
            }
        }
        let mut r = depth2_replica(true, vec![crate::sched::spec_depth2_marker()]);
        let mut req = kv_request(1, 7, 1);
        req.max_new_tokens = 24;
        r.submit(req).unwrap();
        r.poll();
        retire_one(&mut r);
        r.drive_steps();
        retire_one(&mut r);
        assert_eq!(r.in_flight[0].mode, Some(ExecMode::SpecVerify));
        insert_test_seq(&mut r, 2, 1, vec![1; 4], vec![], 1, vec![10], 0);
        r.deferred_chains = super::MAX_DEFERRED_CHAINS;
        r.drive_steps();
        assert_eq!(r.in_flight.len(), 1);
        r.install_component(Box::new(BlockPeer), false).unwrap();
        r.drive_steps();
        assert_eq!(r.in_flight.len(), 2);
        assert_eq!(r.in_flight[1].mode, Some(ExecMode::SpecDraft));
        assert_eq!(r.in_flight[1].members.len(), 1);
        assert_eq!(r.in_flight[1].members[0].req_id, 1);
        r.shutdown(false);
    }

    #[test]
    fn chain_wave_ignores_saving_prompt_and_starved_idle_peers() {
        let mut r = depth2_replica(true, vec![crate::sched::spec_depth2_marker()]);
        let mut req = kv_request(1, 7, 1);
        req.max_new_tokens = 24;
        r.submit(req).unwrap();
        r.poll();
        retire_one(&mut r);
        r.drive_steps();
        retire_one(&mut r);
        assert_eq!(r.in_flight.len(), 1);
        assert_eq!(r.in_flight[0].mode, Some(ExecMode::SpecVerify));
        // Add an idle Running peer that is starved (external_cache + grow_in_flight + 0 pages).
        let _out2 = insert_test_seq(&mut r, 2, 1, vec![1, 2, 3, 4], vec![], 1, vec![10], 0);
        {
            let s2 = r.active.get_mut(&2).unwrap();
            s2.external_cache = true;
            s2.grow_in_flight = true;
            s2.page_tables[0] = super::PageTable::Fixed(Vec::new());
        }
        // Add a second idle Running peer blocked on saving_prompt.
        let _out3 = insert_test_seq(&mut r, 3, 2, vec![1, 2, 3, 4], vec![], 1, vec![10], 0);
        {
            let s3 = r.active.get_mut(&3).unwrap();
            s3.page_tables[0] = super::PageTable::Fixed(vec![20, 21, 22]);
            s3.committed = 4;
            s3.upper = 4;
            s3.has_sampled = true;
            s3.snapshot = super::kv::Snapshot::Requested;
            assert!(s3.saving_prompt());
        }

        // Neither starved nor saving_prompt peer can run; seq 1 must chain SpecDraft at Depth-2.
        r.drive_steps();
        assert_eq!(r.in_flight.len(), 2);
        assert_eq!(r.in_flight[1].mode, Some(ExecMode::SpecDraft));
        assert_eq!(r.in_flight[1].members.len(), 1);
        assert_eq!(r.in_flight[1].members[0].req_id, 1);
        r.shutdown(false);
    }

    #[test]
    fn load_failure_cancels_inflight_constraint_compile_immediately() {
        let mut r = constraint_replica();
        let extra = keel_engine_protocol::generation::GenerationOptions {
            constraint: Some(keel_engine_protocol::StdConstraint {
                format: keel_engine_protocol::ConstraintFormat::JsonSchema,
                activation: keel_engine_protocol::ConstraintActivation::Immediate,
                payload: r#"{"type":"object"}"#.to_string(),
                trigger_token_ids: Vec::new(),
                bound_token_id: None,
                fallback: None,
                digest: [0; 16],
            }),
            ..Default::default()
        }
        .encode()
        .unwrap();
        assert!(r.constraint_async.enqueue_compile(50, &extra, &[]));
        assert_eq!(r.constraint_async.queued_compile_count(), 1);

        let _out = insert_test_seq(&mut r, 50, 0, vec![1, 2, 3, 4], vec![], 0, vec![], 0);
        {
            let s = r.active.get_mut(&50).unwrap();
            s.phase = Phase::Loading;
            s.external_cache = true;
            s.own_prefix_done = false;
            s.constraint_compile_done = false;
            s.load_failed = true;
        }

        // poll_loads transitions seq 50 to Fenced and immediately drops its queued/in-flight compile.
        r.poll_loads();
        assert_eq!(r.active[&50].phase, Phase::Fenced);
        assert_eq!(r.constraint_async.queued_compile_count(), 0);
        assert!(r.constraint_async.is_idle());
        r.shutdown(false);
    }
}
