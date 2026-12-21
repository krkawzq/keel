//! Language-neutral Node <-> Engine IPC contract (`docs/architecture/engine-contract.md`).
//!
//! Single canonical schema (`schema/core_v1.json`) driving:
//! - 24-byte LE Unix Domain Socket control plane (`JSON + SCM_RIGHTS` with `rpc_id` correlation,
//!   bounded tombstones, and schema digest verification before any FD exchange),
//! - Sealed `memfd` dual lock-free SPSC rings (`KEELIPC1`) carrying all 16 message families,
//! - Unified 8-byte aligned extension envelope with `Select`-assigned dense `schema_id`s.

mod scheduling;
pub use scheduling::{Capabilities, GroupRule, ReplayRequirements, SamplingParams, StepBucket};
pub mod client;
pub mod distributed;
pub mod elastic;
pub use elastic::{
    CapabilitySet, CheckpointManifest, ContinuationSupport, CutPhase, CutReceipt, CutSummary,
    ExecutionLimits, PendingSample, PhaseSet, ProfileSpec, ResidentProfile, StateCodec,
};
pub mod ext;
pub mod generation;
pub mod ipc;
pub mod prepare;
pub mod profile;
pub mod protocol;
pub mod schema_constants;
pub mod sha256;
pub mod slave;
pub mod tlv;
pub mod writes;

pub use client::{ClientConfig, EngineClient, SpawnConfig};
pub use ext::{
    ConstraintActivation, ConstraintFallback, ConstraintFormat, ControlGateEdge,
    PenaltyHistoryScope, ScoreSemantics, StdConstraint, StdControlGate, StdGenState, StdMinP,
    StdPenalties, StdScoresReq, StdScoresRes, StdTokenFilter, decode_std_artifact_spans,
    decode_std_write_receipts, encode_std_artifact_spans, encode_std_write_receipts,
    std_extension_descriptors,
};
pub use generation::{Continuation, GenerationSpec, RetainedHistory};
pub use ipc::Notifier;
pub use ipc::shm::Mapping as SharedMapping;
pub use prepare::{PreparePurpose, Prepared, RankPrepareReceipt};
pub use profile::{
    CacheKindSchema, CacheStorage, KvKindSpec, KvRankSpec, ModeWorkspace, PartPlacement, PartSpec,
    RankBudget, Route, ShardingSpec, intersect_shapes,
};
pub use protocol::*;
pub use schema_constants::{
    CORE_SCHEMA_DIGEST, CORE_SCHEMA_NAME, CTRL_FD_MARKER, CTRL_HDR_BYTES, CTRL_KIND_REPLY,
    CTRL_KIND_REQUEST, CTRL_MAX_BODY_BYTES, CTRL_MAX_FDS, CTRL_MAX_TOMBSTONES, ENGINE_FD_ENV,
    EXT_ALIGN, EXT_FLAG_REQUIRED, EXT_HDR_BYTES, MAX_RING_CAPACITY, MIN_RING_CAPACITY,
    PROTOCOL_VERSION, RING_ALIGN, RING_CTL_BYTES, RING_REC_HDR_BYTES, SHM_HDR_BYTES, SHM_MAGIC,
    UNKNOWN_COUNT_U32, UNKNOWN_COUNT_U64,
};
pub use sha256::{hex_decode, hex_encode, sha256, sha256_hex};
pub use slave::{EngineHandler, SlaveConn, SlaveListener};
pub use tlv::{
    ExtError, ExtReader, ExtRecord, ExtWriter, ExtensionRegistry,
    validate_disjoint_exhaustive_ranges, validate_ext_container_framing,
};
pub use writes::{PendingStepWrites, SpanKinds, validate_write_receipts};
pub const VISION_BATCH_V1: &str = "batch_aux";
