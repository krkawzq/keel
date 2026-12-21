//! GENERATED FILE — DO NOT EDIT DIRECTLY.
//! Source: `crates/keel-engine-protocol/schema/core_v1.json`
//! Core schema SHA-256: `00eec081ccfa90707a8c7440f73c3faeb0b33c2112976ccd9f179924873fb59d`

pub const CORE_SCHEMA_NAME: &str = "keel.engine.core";
pub const CORE_SCHEMA_DIGEST: &str =
    "00eec081ccfa90707a8c7440f73c3faeb0b33c2112976ccd9f179924873fb59d";
pub const PROTOCOL_VERSION: u32 = 1;

pub const ENGINE_FD_ENV: &str = "KEEL_ENGINE_FD";
pub const SHM_MAGIC: u64 = 0x314350494C45454B;
pub const MIN_RING_CAPACITY: usize = 4096;
pub const MAX_RING_CAPACITY: usize = 67108864;
pub const CTRL_HDR_BYTES: usize = 24;
pub const CTRL_MAX_BODY_BYTES: usize = 4194304;
pub const CTRL_MAX_FDS: u16 = 64;
pub const CTRL_FD_MARKER: u8 = 102;
pub const CTRL_KIND_REQUEST: u16 = 1;
pub const CTRL_KIND_REPLY: u16 = 2;
pub const CTRL_MAX_TOMBSTONES: usize = 64;
pub const RING_REC_HDR_BYTES: usize = 8;
pub const RING_ALIGN: usize = 8;
pub const SHM_HDR_BYTES: usize = 576;
pub const RING_CTL_BYTES: usize = 256;
pub const EXT_HDR_BYTES: usize = 8;
pub const EXT_ALIGN: usize = 8;
pub const EXT_FLAG_REQUIRED: u16 = 1;
pub const UNKNOWN_COUNT_U32: u32 = 4294967295;
pub const UNKNOWN_COUNT_U64: u64 = 0xFFFFFFFFFFFFFFFF;

pub mod ring_tags {
    pub const PADDING: u16 = 0;
    pub const STEP_SUBMIT: u16 = 1;
    pub const STEP_DONE: u16 = 2;
    pub const REQUEST_START: u16 = 3;
    pub const REQUEST_DECISION: u16 = 4;
    pub const REQUEST_CANCEL: u16 = 5;
    pub const REQUEST_DELTA: u16 = 6;
    pub const CREDIT: u16 = 7;
    pub const REQUEST_END: u16 = 8;
    pub const AUX_SUBMIT: u16 = 9;
    pub const AUX_DONE: u16 = 10;
    pub const TRANSFER_COMMAND: u16 = 11;
    pub const TRANSFER_RESULT: u16 = 12;
    pub const CACHE_SYNC: u16 = 13;
    pub const CACHE_EVENT: u16 = 14;
    pub const AUX_CANCEL: u16 = 15;
    pub const PRESSURE: u16 = 16;
}

pub mod exec_mode_wire {
    pub const PREFILL: u16 = 1;
    pub const CHUNKED_PREFILL: u16 = 2;
    pub const DECODE: u16 = 3;
    pub const MIXED: u16 = 4;
    pub const SPEC_DRAFT: u16 = 5;
    pub const SPEC_VERIFY: u16 = 6;
}

pub mod execution_role_wire {
    pub const GENERATE: u8 = 1;
    pub const PRODUCE: u8 = 2;
    pub const CONSUME: u8 = 3;
}

pub mod slot_op_wire {
    pub const ACQUIRE: u16 = 1;
    pub const MAP_PAGES: u16 = 2;
    pub const RESTORE: u16 = 3;
    pub const SAVE: u16 = 4;
    pub const RELEASE: u16 = 5;
}

pub mod storage_mode_wire {
    pub const FIXED_PAGES: u8 = 0;
    pub const BYTE_ARENA_SPANS: u8 = 1;
}

pub mod access_flags_wire {
    pub const READ: u8 = 1;
    pub const WRITE: u8 = 2;
}

pub mod step_action_wire {
    pub const PREFILL: u8 = 0;
    pub const DECODE: u8 = 1;
    pub const DRAFT: u8 = 2;
    pub const VERIFY: u8 = 3;
}

pub mod input_source_wire {
    pub const TOKENS: u8 = 0;
    pub const CHAINED: u8 = 1;
}

pub mod chain_result_kind_wire {
    pub const NONE: u8 = 0;
    pub const LAST_SAMPLED: u8 = 1;
    pub const DRAFT_PROPOSAL: u8 = 2;
}

pub mod member_flags_wire {
    pub const SAMPLE: u32 = 1;
    pub const SCORES: u32 = 2;
    pub const DEPENDENT_POS: u32 = 4;
}

pub mod restore_flags_wire {
    pub const HAS_PENDING_TOKEN: u32 = 1;
    pub const HAS_PENDING_SCORE: u32 = 2;
    pub const DROP_STALE_MAPPINGS: u32 = 4;
    pub const HANDOFF: u32 = 8;
}

pub mod save_flags_wire {
    pub const HANDOFF: u32 = 1;
}

pub mod continuation_flags_wire {
    pub const HAS_PENDING_TOKEN: u32 = 1;
    pub const HAS_PENDING_SCORE: u32 = 2;
    pub const LOOKBACK_INCLUDES_PENDING: u32 = 4;
    pub const HISTORY_IN_SLICE: u32 = 8;
}

pub mod op_status_wire {
    pub const OK: u8 = 0;
    pub const FAILED: u8 = 1;
    pub const SKIPPED: u8 = 2;
}

pub mod member_status_wire {
    pub const OK: u8 = 0;
    pub const FAULT: u8 = 1;
    pub const SKIPPED: u8 = 2;
}

pub mod finish_reason_wire {
    pub const NONE: u8 = 0;
    pub const EOS: u8 = 1;
    pub const STOP: u8 = 2;
    pub const LENGTH: u8 = 3;
    pub const ABORT: u8 = 4;
}

pub mod request_outcome_wire {
    pub const EOS: u8 = 1;
    pub const STOP: u8 = 2;
    pub const LENGTH: u8 = 3;
    pub const CANCELLED: u8 = 4;
    pub const ERROR: u8 = 5;
    pub const PRODUCED_CUT: u8 = 6;
}

pub mod cancel_reason_wire {
    pub const CLIENT_DISCONNECTED: u32 = 1;
    pub const DEADLINE_EXCEEDED: u32 = 2;
    pub const PREEMPTED: u32 = 3;
    pub const VALIDATION_STOP: u32 = 4;
    pub const DRAIN: u32 = 5;
    pub const ERROR: u32 = 6;
}

pub mod token_source_wire {
    pub const INLINE: u8 = 0;
    pub const BUFFER_SLICE: u8 = 1;
}

pub mod aux_item_status_wire {
    pub const OK: u8 = 0;
    pub const FAILED: u8 = 1;
    pub const CANCELLED: u8 = 2;
    pub const EVICTED: u8 = 3;
}

pub mod constraint_flags_wire {
    pub const HOST_CURSOR: u8 = 1;
    pub const IN_SELF_LOOP: u8 = 2;
}

pub mod aux_done_flags_wire {
    pub const READERS_RELEASED: u32 = 1;
}

pub mod transfer_op_wire {
    pub const RESERVE_READ: u8 = 1;
    pub const RESERVE_WRITE: u8 = 2;
    pub const EXECUTE: u8 = 3;
    pub const IMPORT: u8 = 4;
    pub const ACTIVATE: u8 = 5;
    pub const RELEASE: u8 = 6;
    pub const ABORT: u8 = 7;
}

pub mod transfer_status_wire {
    pub const OK: u8 = 0;
    pub const DECLINED: u8 = 1;
    pub const FAILED: u8 = 2;
    pub const QUARANTINED: u8 = 3;
}

pub mod cache_sync_op_wire {
    pub const REQUEST_SNAPSHOT: u8 = 1;
    pub const ACK_SEQUENCE: u8 = 2;
    pub const RESET_FEED: u8 = 3;
}

pub mod cache_event_kind_wire {
    pub const STORE: u8 = 1;
    pub const REMOVE: u8 = 2;
    pub const RESET: u8 = 3;
}

pub mod cache_event_flags_wire {
    pub const HAS_PARENT_KEY: u16 = 1;
    pub const GAP_RESET: u16 = 2;
}

pub mod cache_medium_wire {
    pub const DEVICE: u8 = 1;
    pub const HOST: u8 = 2;
    pub const DISK: u8 = 3;
}

pub mod throttle_state_wire {
    pub const NORMAL: u8 = 0;
    pub const SOFT: u8 = 1;
    pub const HARD: u8 = 2;
    pub const DRAINING: u8 = 3;
}

pub mod pressure_flags_wire {
    pub const HAS_FREE_BLOCKS: u8 = 1;
    pub const HAS_FREE_BYTES: u8 = 2;
}

pub mod fault_domain_wire {
    pub const NONE: u8 = 0;
    pub const PROTOCOL: u8 = 1;
    pub const NEGOTIATION: u8 = 2;
    pub const MEMORY: u8 = 3;
    pub const EXECUTION: u8 = 4;
    pub const TRANSFER: u8 = 5;
    pub const AUX: u8 = 6;
    pub const SYSTEM: u8 = 7;
}

pub mod fault_scope_wire {
    pub const NONE: u8 = 0;
    pub const OPERATION: u8 = 1;
    pub const MEMBER: u8 = 2;
    pub const STREAM: u8 = 3;
    pub const TICKET: u8 = 4;
    pub const TRANSFER: u8 = 5;
    pub const REGION: u8 = 6;
    pub const RANK: u8 = 7;
    pub const SESSION: u8 = 8;
}

pub mod mutation_status_wire {
    pub const NONE: u8 = 0;
    pub const UNAPPLIED: u8 = 1;
    pub const PARTIAL: u8 = 2;
    pub const APPLIED: u8 = 3;
    pub const INDETERMINATE: u8 = 4;
}

pub mod fault_code_wire {
    pub const NONE: u32 = 0;
    pub const SCHEMA_MISMATCH: u32 = 1;
    pub const UNSUPPORTED_VERSION: u32 = 2;
    pub const INVALID_FRAME: u32 = 3;
    pub const UNEXPECTED_FD_COUNT: u32 = 4;
    pub const UNSUPPORTED_COMBINATION: u32 = 5;
    pub const UNSUPPORTED_FEATURE: u32 = 6;
    pub const INVALID_ARGUMENT: u32 = 7;
    pub const BUSY: u32 = 8;
    pub const RESOURCE_EXHAUSTED: u32 = 9;
    pub const INVALID_STATE: u32 = 10;
    pub const SLOT_GENERATION_MISMATCH: u32 = 11;
    pub const REGION_GENERATION_MISMATCH: u32 = 12;
    pub const GRANT_EXPIRED: u32 = 13;
    pub const EXT_MALFORMED: u32 = 40;
    pub const EXT_UNKNOWN_REQUIRED: u32 = 41;
    pub const EXT_WRONG_SCOPE: u32 = 42;
    pub const EXT_DUPLICATE_SINGLETON: u32 = 43;
    pub const EXT_CONFLICTING_FLAGS: u32 = 44;
    pub const EXT_RANGE_INVALID: u32 = 45;
    pub const CONSTRAINT_COMPILE_FAILED: u32 = 50;
    pub const SIZE_EXCEEDED: u32 = 51;
    pub const RANK_DIVERGENCE: u32 = 60;
    pub const INTERNAL: u32 = 99;
}

pub mod penalty_history_scope_wire {
    pub const OUTPUT_ONLY: u8 = 0;
    pub const PROMPT_AND_OUTPUT: u8 = 1;
}

pub mod constraint_format_wire {
    pub const JSON_OBJECT: u8 = 1;
    pub const JSON_SCHEMA: u8 = 2;
    pub const REGEX: u8 = 3;
    pub const GRAMMAR: u8 = 4;
    pub const STRUCTURAL_TAG: u8 = 5;
    pub const CUSTOM: u8 = 6;
}

pub mod constraint_activation_wire {
    pub const IMMEDIATE: u8 = 0;
    pub const AFTER_REASONING: u8 = 1;
    pub const TRIGGERED: u8 = 2;
}

pub mod score_semantics_wire {
    pub const LOG_PROB: u8 = 1;
    pub const RAW_LOGIT: u8 = 2;
}

pub mod score_req_flags_wire {
    pub const INCLUDE_PROMPT_FIRST: u8 = 1;
}

pub mod wire_sizes {
    pub const KEEL_CTRL_HDR: usize = 24;
    pub const KEEL_RING_CTL: usize = 256;
    pub const KEEL_SHM_HDR: usize = 576;
    pub const KEEL_RING_REC_HDR: usize = 8;
    pub const KEEL_EXT_HDR: usize = 8;
    pub const KEEL_SLOT_REF: usize = 8;
    pub const KEEL_ATTEMPT_ID: usize = 32;
    pub const KEEL_BUFFER_SLICE: usize = 24;
    pub const KEEL_GEN_SPEC_HDR: usize = 48;
    pub const KEEL_SCORE_TOKEN_HDR: usize = 8;
    pub const KEEL_TOKEN_SCORE_PAIR: usize = 8;
    pub const KEEL_ARTIFACT_SPAN: usize = 32;
    pub const KEEL_SPAN_ENTRY: usize = 24;
    pub const KEEL_SNAPSHOT_REF: usize = 32;
    pub const KEEL_SAVE_TARGET: usize = 32;
    pub const KEEL_STEP_SHAPE: usize = 24;
    pub const KEEL_STEP_SUBMIT_HDR: usize = 24;
    pub const KEEL_SLOT_OP_HDR: usize = 16;
    pub const KEEL_OP_ACQUIRE_HDR: usize = 48;
    pub const KEEL_OP_MAP_PAGES_HDR: usize = 24;
    pub const KEEL_OP_RESTORE_HDR: usize = 72;
    pub const KEEL_OP_SAVE_HDR: usize = 24;
    pub const KEEL_OP_RELEASE_HDR: usize = 8;
    pub const KEEL_STEP_HDR: usize = 48;
    pub const KEEL_STEP_MEMBER: usize = 72;
    pub const KEEL_STEP_DONE_HDR: usize = 32;
    pub const KEEL_OP_STATUS: usize = 24;
    pub const KEEL_WRITE_RECEIPT: usize = 32;
    pub const KEEL_STEP_MEMBER_RESULT_HDR: usize = 40;
    pub const KEEL_CONTINUATION_HDR: usize = 144;
    pub const KEEL_TRANSFER_RES_HDR: usize = 32;
    pub const KEEL_REQ_START_HDR: usize = 104;
    pub const KEEL_REQ_DECISION_HDR: usize = 32;
    pub const KEEL_REQ_CANCEL: usize = 16;
    pub const KEEL_REQ_DELTA_HDR: usize = 48;
    pub const KEEL_CREDIT: usize = 24;
    pub const KEEL_REQ_END_HDR: usize = 80;
    pub const KEEL_ARTIFACT_KEY: usize = 80;
    pub const KEEL_AUX_SUBMIT_HDR: usize = 40;
    pub const KEEL_AUX_ITEM_RESULT: usize = 40;
    pub const KEEL_AUX_DONE_HDR: usize = 24;
    pub const KEEL_TRANSFER_RANGE: usize = 56;
    pub const KEEL_TRANSFER_CMD_HDR: usize = 88;
    pub const KEEL_TRANSFER_RESULT_HDR: usize = 88;
    pub const KEEL_CACHE_SYNC_HDR: usize = 32;
    pub const KEEL_CACHE_EVENT_HDR: usize = 80;
    pub const KEEL_AUX_CANCEL: usize = 16;
    pub const KEEL_PRESSURE_HDR: usize = 72;
    pub const KEEL_STD_PENALTIES: usize = 16;
    pub const KEEL_STD_MIN_P: usize = 8;
    pub const KEEL_STD_TOKEN_FILTER_HDR: usize = 8;
    pub const KEEL_CUSTOM_CONSTRAINT: usize = 40;
    pub const KEEL_STD_CONSTRAINT_HDR: usize = 32;
    pub const KEEL_STD_CONTROL_GATE_EDGE: usize = 4;
    pub const KEEL_STD_CONTROL_GATE_HDR: usize = 8;
    pub const KEEL_STD_SCORES_REQ: usize = 8;
    pub const KEEL_STD_SCORES_RES_HDR: usize = 8;
    pub const KEEL_STD_GEN_STATE: usize = 40;
    pub const KEEL_STD_ARTIFACT_SPAN_HDR: usize = 8;
    pub const KEEL_STD_WRITE_RECEIPT_HDR: usize = 8;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StdExtensionDef {
    pub namespace: &'static str,
    pub name: &'static str,
    pub scope: &'static str,
    pub direction: &'static str,
    pub cardinality: &'static str,
    pub required: bool,
    pub max_bytes: u32,
    pub digest: &'static str,
}

pub const STD_EXTENSIONS: &[StdExtensionDef] = &[
    StdExtensionDef {
        namespace: "std",
        name: "penalties",
        scope: "generation",
        direction: "node_to_engine",
        cardinality: "singleton",
        required: true,
        max_bytes: 16,
        digest: "aafa02dee66af1722cf8367f3631811fe3f30b4de852d48efc2e59124e3a337d",
    },
    StdExtensionDef {
        namespace: "std",
        name: "min_p",
        scope: "generation",
        direction: "node_to_engine",
        cardinality: "singleton",
        required: true,
        max_bytes: 8,
        digest: "7544b54d95206a0193983f2abaf20385f5cd6819ed830664b5eefb34d9a18bf3",
    },
    StdExtensionDef {
        namespace: "std",
        name: "token_filter",
        scope: "generation",
        direction: "node_to_engine",
        cardinality: "singleton",
        required: true,
        max_bytes: 65536,
        digest: "e00e9d69877a77f40d830942d3730b35420bac6a5a03fa560d5869cf2f9b421e",
    },
    StdExtensionDef {
        namespace: "std",
        name: "constraint",
        scope: "generation",
        direction: "node_to_engine",
        cardinality: "singleton",
        required: true,
        max_bytes: 524288,
        digest: "0ebd3bc501838a84ac1455b6ef779cca6eda6407ad7b3a77128603f5dd2f0812",
    },
    StdExtensionDef {
        namespace: "std",
        name: "control_gate",
        scope: "generation",
        direction: "node_to_engine",
        cardinality: "singleton",
        required: true,
        max_bytes: 512,
        digest: "36793b019d58ce5bb8c28c3dda57b04e06058731f5b07804ce8efcc1c42f8a42",
    },
    StdExtensionDef {
        namespace: "std",
        name: "scores",
        scope: "generation",
        direction: "node_to_engine",
        cardinality: "singleton",
        required: true,
        max_bytes: 8,
        digest: "395575b44229312952b9dbec37c771cf5521ed731966268a34c0832b717214e4",
    },
    StdExtensionDef {
        namespace: "std",
        name: "scores",
        scope: "result",
        direction: "engine_to_node",
        cardinality: "singleton",
        required: false,
        max_bytes: 1048576,
        digest: "cc9fc601222692a743d7e57d91848f6bdc412cda72854be9a07a0839f321c4df",
    },
    StdExtensionDef {
        namespace: "std",
        name: "gen_state",
        scope: "restore",
        direction: "node_to_engine",
        cardinality: "singleton",
        required: true,
        max_bytes: 40,
        digest: "46320b42e1f40bbb8f40ab3d940d17ebeaaca5d05fb503d09321f2ec24e162df",
    },
    StdExtensionDef {
        namespace: "std",
        name: "artifact_span",
        scope: "member",
        direction: "node_to_engine",
        cardinality: "singleton",
        required: true,
        max_bytes: 65536,
        digest: "7fb6f5420811f6de6b5e6487b5e03df5f21b7f408f1257928f513ba0900e3608",
    },
    StdExtensionDef {
        namespace: "std",
        name: "write_receipt",
        scope: "result",
        direction: "engine_to_node",
        cardinality: "singleton",
        required: true,
        max_bytes: 65536,
        digest: "e98116c0d9bf00ca94bf9525ff18916c63d2635acb8d2c0a15262a664b57adca",
    },
    StdExtensionDef {
        namespace: "std",
        name: "constraint_compile",
        scope: "aux",
        direction: "node_to_engine",
        cardinality: "singleton",
        required: true,
        max_bytes: 524360,
        digest: "cc9c27e11959a6b8c9f69905ee978589c30763f850622cc3cd65823c8a96c41b",
    },
    StdExtensionDef {
        namespace: "std",
        name: "constraint_prepare",
        scope: "aux",
        direction: "node_to_engine",
        cardinality: "singleton",
        required: true,
        max_bytes: 16,
        digest: "4d97d2742e08b4b60f55f2ad77d7c1fb4de1a0fe9c04b922d306f5c5a92985fa",
    },
];

pub const STD_DIGEST_PENALTIES_GENERATION: &str =
    "aafa02dee66af1722cf8367f3631811fe3f30b4de852d48efc2e59124e3a337d";
pub const STD_DIGEST_MIN_P_GENERATION: &str =
    "7544b54d95206a0193983f2abaf20385f5cd6819ed830664b5eefb34d9a18bf3";
pub const STD_DIGEST_TOKEN_FILTER_GENERATION: &str =
    "e00e9d69877a77f40d830942d3730b35420bac6a5a03fa560d5869cf2f9b421e";
pub const STD_DIGEST_CONSTRAINT_GENERATION: &str =
    "0ebd3bc501838a84ac1455b6ef779cca6eda6407ad7b3a77128603f5dd2f0812";
pub const STD_DIGEST_CONTROL_GATE_GENERATION: &str =
    "36793b019d58ce5bb8c28c3dda57b04e06058731f5b07804ce8efcc1c42f8a42";
pub const STD_DIGEST_SCORES_GENERATION: &str =
    "395575b44229312952b9dbec37c771cf5521ed731966268a34c0832b717214e4";
pub const STD_DIGEST_SCORES_RESULT: &str =
    "cc9fc601222692a743d7e57d91848f6bdc412cda72854be9a07a0839f321c4df";
pub const STD_DIGEST_GEN_STATE_RESTORE: &str =
    "46320b42e1f40bbb8f40ab3d940d17ebeaaca5d05fb503d09321f2ec24e162df";
pub const STD_DIGEST_ARTIFACT_SPAN_MEMBER: &str =
    "7fb6f5420811f6de6b5e6487b5e03df5f21b7f408f1257928f513ba0900e3608";
pub const STD_DIGEST_WRITE_RECEIPT_RESULT: &str =
    "e98116c0d9bf00ca94bf9525ff18916c63d2635acb8d2c0a15262a664b57adca";
pub const STD_DIGEST_CONSTRAINT_COMPILE_AUX: &str =
    "cc9c27e11959a6b8c9f69905ee978589c30763f850622cc3cd65823c8a96c41b";
pub const STD_DIGEST_CONSTRAINT_PREPARE_AUX: &str =
    "4d97d2742e08b4b60f55f2ad77d7c1fb4de1a0fe9c04b922d306f5c5a92985fa";
