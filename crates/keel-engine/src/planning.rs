//! Local batch proposals. Only the session journal turns a proposal into a wire command.
pub use crate::session::SessionDriver as EngineClient;
pub use keel_engine_protocol::{
    AuxBufferAttach, BufferId, BufferPurpose, Capabilities, Coverage, ExecMode, FinishReason,
    KindId, KvKindSpec, KvLayout, KvRankSpec, Lost, Notifier, OpenError, PROTOCOL_VERSION,
    PartPlacement, PartSpec, RegionId as PoolId, SamplingParams, SharedMapping, SpanEntry,
    SpawnConfig, StepBucket, SubmitError, Ticket,
};
pub const MEDIA_PREPARE_BATCH: u32 = 1;
pub const MEDIA_ASYNC: u32 = 2;
pub const VISION_ASYNC_V1: &str = "independent_aux";
pub use keel_engine_protocol::VISION_BATCH_V1;
pub(crate) const AUXILIARY_FEATURES: [&str; 2] = [VISION_BATCH_V1, VISION_ASYNC_V1];
pub const MIXED_INPUT_SOURCE_V1: &str = "mixed_actions";
pub const PADDED_STEP_BUCKETS_V1: &str = "masked_padding";

#[derive(Clone, Debug, PartialEq)]
pub struct TokenLogprob {
    pub logprob: f32,
    pub top_logprobs: Vec<(u32, f32)>,
}
/// Where a step member draws its input tokens from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum InputSource {
    /// Read explicit token IDs from `StepBatch::tokens`.
    Tokens = 0,
    /// Consume the token sampled on device for this slot in the preceding step
    /// (enables zero-bubble asynchronous lookahead decode).
    UseLastSampled = 1,
    /// Consume draft tokens staged on device by a preceding `SpecDraft` step.
    UseDraftBuffer = 2,
}

pub mod member_flags {
    pub const SAMPLE: u32 = 1 << 0;
    pub const LOGPROBS: u32 = 1 << 1;
}
#[derive(Debug, Clone, PartialEq)]
pub enum SlotOp {
    Acquire {
        slot: u32,
        sampling: SamplingParams,
        max_new_tokens: u32,
        extra: Vec<u8>,
    },
    Release {
        slot: u32,
    },
    SetPageTable {
        slot: u32,
        kind: KindId,
        pool_id: PoolId,
        first_page: u32,
        access: keel_engine_protocol::AccessRights,
        pages: Vec<u32>,
    },
    SetSpanTable {
        slot: u32,
        kind: KindId,
        pool_id: PoolId,
        first_page: u32,
        spans: Vec<SpanEntry>,
    },
    /// A zero length addresses a fixed slot by index. Otherwise offset and
    /// length name the readable payload relative to the attached arena.
    LoadFrontier {
        slot: u32,
        kind: KindId,
        pool_id: PoolId,
        offset: u64,
        len: u64,
        position: u64,
        prev_tokens: [u32; 3],
        prev_count: u8,
        rng_stream: u64,
        handoff: bool,
    },
    /// A zero capacity addresses a fixed slot by index. A span save reports
    /// its actual payload size even for a batch with no step.
    SaveFrontier {
        slot: u32,
        kind: KindId,
        pool_id: PoolId,
        offset: u64,
        capacity: u64,
        position: u64,
        handoff: bool,
    },
    LoadState {
        slot: u32,
        kind: KindId,
        pool_id: PoolId,
        state_slot: u32,
        position: u64,
        prev_tokens: [u32; 3],
        prev_count: u8,
        rng_stream: u64,
    },
    SaveState {
        slot: u32,
        kind: KindId,
        pool_id: PoolId,
        state_slot: u32,
        position: u64,
    },
    Truncate {
        slot: u32,
        position: u64,
        prev_tokens: [u32; 3],
        prev_count: u8,
        rng_stream: u64,
    },
    /// Asynchronously pre-encode a preprocessed media item (`Rgb8`) from an attached
    /// `MediaInput` shared buffer into the Engine's bounded GPU embedding cache.
    PrefetchMedia {
        media_id: [u8; 16],
        buf_id: BufferId,
        offset: u64,
        byte_len: u32,
        width: u32,
        height: u32,
        grid_h: u16,
        grid_w: u16,
        flags: u32,
        meta: Vec<u8>,
    },
    /// Evict a cached media embedding from the Engine's bounded GPU embedding cache.
    EvictMedia {
        media_id: [u8; 16],
    },
}

impl SlotOp {
    /// Auxiliary operations use their own command and completion format.
    pub(crate) fn requires_aux_ticket(&self) -> bool {
        matches!(self, Self::PrefetchMedia { .. } | Self::EvictMedia { .. })
    }
}

/// One sequence participating in a `StepBatch`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StepMember {
    pub slot: u32,
    pub input_source: InputSource,
    pub spec_width: u16,
    pub position: u64,
    pub flags: u32,
    pub tokens_offset: u32,
    pub tokens_len: u32,
    pub ext_offset: u32,
    pub ext_len: u32,
}

/// One Master-assembled execution step sent over the hot-path SHM ring.
#[derive(Debug, Clone, PartialEq)]
pub struct StepBatch {
    pub mode: ExecMode,
    pub verify_width: Option<u16>,
    pub members: Vec<StepMember>,
    pub tokens: Vec<u32>,
    pub ext: Vec<u8>,
}

/// One queued asynchronous command unit sent from Master to Engine.
#[derive(Debug, Clone, PartialEq)]
pub struct SubmitBatch {
    pub ticket: Ticket,
    pub ops: Vec<SlotOp>,
    pub step: Option<StepBatch>,
}

impl SubmitBatch {
    /// Only operation families with a negotiated, wire-level independent
    /// completion contract may bypass ordered slot completion.
    pub(crate) fn enable_independent(&mut self, caps: &Capabilities) -> bool {
        caps.has_feature(VISION_ASYNC_V1) && self.enable_async_vision()
    }

    /// A separate completion is valid only for evictions followed by one
    /// contiguous encoder batch. Slot-affecting commands always stay FIFO.
    pub fn is_vision_round(&self) -> bool {
        if self.step.is_some() {
            return false;
        }
        let mut seen = false;
        for op in &self.ops {
            match op {
                SlotOp::EvictMedia { .. } if !seen => {}
                SlotOp::PrefetchMedia { flags, .. } if flags & MEDIA_PREPARE_BATCH != 0 => {
                    seen = true
                }
                _ => return false,
            }
        }
        seen
    }

    pub fn async_vision(&self) -> bool {
        self.ops.iter().any(|op| {
            matches!(op, SlotOp::PrefetchMedia { flags, .. }
            if flags & MEDIA_ASYNC != 0)
        })
    }

    /// Called only after both ends have negotiated vision_async_v1.
    pub fn enable_async_vision(&mut self) -> bool {
        if !self.is_vision_round() {
            return false;
        }
        for op in &mut self.ops {
            if let SlotOp::PrefetchMedia { flags, .. } = op {
                *flags |= MEDIA_ASYNC;
            }
        }
        true
    }
}

/// Failure reported while applying one `SlotOp`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OpFault {
    pub op_index: u32,
    pub slot: u32,
    pub code: u32,
}

/// Execution output for one member in a completed `StepBatch`.
#[derive(Debug, Clone, PartialEq)]
pub struct MemberResult {
    pub slot: u32,
    pub committed_pos: u64,
    pub accepted_drafts: u16,
    pub finish: Option<FinishReason>,
    pub fault: Option<u32>,
    pub tokens: Vec<u32>,
    pub scores: Vec<TokenLogprob>,
}

/// Byte length produced by a save operation or a newly completed span page.
/// Ranks must agree on each report before publishing a completion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WriteResult {
    pub op_index: u32,
    pub slot: u32,
    pub index: u32,
    pub len: u64,
}

impl WriteResult {
    pub fn page(kind: KindId, slot: u32, index: u32, len: u64) -> Self {
        Self {
            op_index: u32::MAX - u32::from(kind.0),
            slot,
            index,
            len,
        }
    }

    /// Page writes reserve the top 65536 operation indices. For a save
    /// report, op_index points into SubmitBatch.ops and index is zero.
    pub fn page_kind(&self) -> Option<KindId> {
        u16::try_from(u32::MAX - self.op_index).ok().map(KindId)
    }
}

/// Asynchronous completion written by Engine to Master in ticket order.
#[derive(Debug, Clone, PartialEq)]
pub struct Completion {
    pub ticket: Ticket,
    pub op_faults: Vec<OpFault>,
    pub writes: Vec<WriteResult>,
    pub results: Vec<MemberResult>,
}
