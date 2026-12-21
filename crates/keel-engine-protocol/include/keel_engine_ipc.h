/*
 * GENERATED FILE — DO NOT EDIT DIRECTLY.
 * Source: crates/keel-engine-protocol/schema/core_v1.json
 * Core schema SHA-256: 00eec081ccfa90707a8c7440f73c3faeb0b33c2112976ccd9f179924873fb59d
 *
 * Attach once per session with both data_wait flags armed. Service
 * control under backpressure and consume events during draining shutdown.
 * Step, auxiliary and transfer submissions share increasing tickets.
 * Return one status per operation and one result per member in order,
 * including faults, with the submitted slot index and generation.
 */

#ifndef KEEL_ENGINE_IPC_H
#define KEEL_ENGINE_IPC_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define KEEL_CORE_SCHEMA_DIGEST "00eec081ccfa90707a8c7440f73c3faeb0b33c2112976ccd9f179924873fb59d"
#define KEEL_ENGINE_PROTOCOL_VERSION 1u

#define KEEL_ENGINE_FD_ENV "KEEL_ENGINE_FD"
#define KEEL_SHM_MAGIC 0x314350494C45454BULL
#define KEEL_MIN_RING_CAPACITY 4096u
#define KEEL_MAX_RING_CAPACITY 67108864u
#define KEEL_CTRL_HDR_BYTES 24u
#define KEEL_CTRL_MAX_BODY_BYTES 4194304u
#define KEEL_CTRL_MAX_FDS 64u
#define KEEL_CTRL_FD_MARKER 102u
#define KEEL_CTRL_KIND_REQUEST 1u
#define KEEL_CTRL_KIND_REPLY 2u
#define KEEL_CTRL_MAX_TOMBSTONES 64u
#define KEEL_RING_REC_HDR_BYTES 8u
#define KEEL_RING_ALIGN 8u
#define KEEL_SHM_HDR_BYTES 576u
#define KEEL_RING_CTL_BYTES 256u
#define KEEL_EXT_HDR_BYTES 8u
#define KEEL_EXT_ALIGN 8u
#define KEEL_EXT_FLAG_REQUIRED 1u
#define KEEL_UNKNOWN_COUNT_U32 4294967295u
#define KEEL_UNKNOWN_COUNT_U64 0xFFFFFFFFFFFFFFFFULL

/* Shared ring message family tags (odd = Node->Engine, even = Engine->Node). */
#define KEEL_RING_TAG_PADDING 0u
#define KEEL_RING_TAG_STEP_SUBMIT 1u
#define KEEL_RING_TAG_STEP_DONE 2u
#define KEEL_RING_TAG_REQUEST_START 3u
#define KEEL_RING_TAG_REQUEST_DECISION 4u
#define KEEL_RING_TAG_REQUEST_CANCEL 5u
#define KEEL_RING_TAG_REQUEST_DELTA 6u
#define KEEL_RING_TAG_CREDIT 7u
#define KEEL_RING_TAG_REQUEST_END 8u
#define KEEL_RING_TAG_AUX_SUBMIT 9u
#define KEEL_RING_TAG_AUX_DONE 10u
#define KEEL_RING_TAG_TRANSFER_COMMAND 11u
#define KEEL_RING_TAG_TRANSFER_RESULT 12u
#define KEEL_RING_TAG_CACHE_SYNC 13u
#define KEEL_RING_TAG_CACHE_EVENT 14u
#define KEEL_RING_TAG_AUX_CANCEL 15u
#define KEEL_RING_TAG_PRESSURE 16u

/* Enum: exec_mode */
#define KEEL_EXEC_MODE_PREFILL 1u
#define KEEL_EXEC_MODE_CHUNKED_PREFILL 2u
#define KEEL_EXEC_MODE_DECODE 3u
#define KEEL_EXEC_MODE_MIXED 4u
#define KEEL_EXEC_MODE_SPEC_DRAFT 5u
#define KEEL_EXEC_MODE_SPEC_VERIFY 6u

/* Enum: execution_role */
#define KEEL_EXECUTION_ROLE_GENERATE 1u
#define KEEL_EXECUTION_ROLE_PRODUCE 2u
#define KEEL_EXECUTION_ROLE_CONSUME 3u

/* Enum: slot_op */
#define KEEL_SLOT_OP_ACQUIRE 1u
#define KEEL_SLOT_OP_MAP_PAGES 2u
#define KEEL_SLOT_OP_RESTORE 3u
#define KEEL_SLOT_OP_SAVE 4u
#define KEEL_SLOT_OP_RELEASE 5u

/* Enum: storage_mode */
#define KEEL_STORAGE_MODE_FIXED_PAGES 0u
#define KEEL_STORAGE_MODE_BYTE_ARENA_SPANS 1u

/* Enum: access_flags */
#define KEEL_ACCESS_FLAGS_READ 1u
#define KEEL_ACCESS_FLAGS_WRITE 2u

/* Enum: step_action */
#define KEEL_STEP_ACTION_PREFILL 0u
#define KEEL_STEP_ACTION_DECODE 1u
#define KEEL_STEP_ACTION_DRAFT 2u
#define KEEL_STEP_ACTION_VERIFY 3u

/* Enum: input_source */
#define KEEL_INPUT_SOURCE_TOKENS 0u
#define KEEL_INPUT_SOURCE_CHAINED 1u

/* Enum: chain_result_kind */
#define KEEL_CHAIN_RESULT_KIND_NONE 0u
#define KEEL_CHAIN_RESULT_KIND_LAST_SAMPLED 1u
#define KEEL_CHAIN_RESULT_KIND_DRAFT_PROPOSAL 2u

/* Enum: member_flags */
#define KEEL_MEMBER_FLAGS_SAMPLE 1u
#define KEEL_MEMBER_FLAGS_SCORES 2u
#define KEEL_MEMBER_FLAGS_DEPENDENT_POS 4u

/* Enum: restore_flags */
#define KEEL_RESTORE_FLAGS_HAS_PENDING_TOKEN 1u
#define KEEL_RESTORE_FLAGS_HAS_PENDING_SCORE 2u
#define KEEL_RESTORE_FLAGS_DROP_STALE_MAPPINGS 4u
#define KEEL_RESTORE_FLAGS_HANDOFF 8u

/* Enum: save_flags */
#define KEEL_SAVE_FLAGS_HANDOFF 1u

/* Enum: continuation_flags */
#define KEEL_CONTINUATION_FLAGS_HAS_PENDING_TOKEN 1u
#define KEEL_CONTINUATION_FLAGS_HAS_PENDING_SCORE 2u
#define KEEL_CONTINUATION_FLAGS_LOOKBACK_INCLUDES_PENDING 4u
#define KEEL_CONTINUATION_FLAGS_HISTORY_IN_SLICE 8u

/* Enum: op_status */
#define KEEL_OP_STATUS_OK 0u
#define KEEL_OP_STATUS_FAILED 1u
#define KEEL_OP_STATUS_SKIPPED 2u

/* Enum: member_status */
#define KEEL_MEMBER_STATUS_OK 0u
#define KEEL_MEMBER_STATUS_FAULT 1u
#define KEEL_MEMBER_STATUS_SKIPPED 2u

/* Enum: finish_reason */
#define KEEL_FINISH_REASON_NONE 0u
#define KEEL_FINISH_REASON_EOS 1u
#define KEEL_FINISH_REASON_STOP 2u
#define KEEL_FINISH_REASON_LENGTH 3u
#define KEEL_FINISH_REASON_ABORT 4u

/* Enum: request_outcome */
#define KEEL_REQUEST_OUTCOME_EOS 1u
#define KEEL_REQUEST_OUTCOME_STOP 2u
#define KEEL_REQUEST_OUTCOME_LENGTH 3u
#define KEEL_REQUEST_OUTCOME_CANCELLED 4u
#define KEEL_REQUEST_OUTCOME_ERROR 5u
#define KEEL_REQUEST_OUTCOME_PRODUCED_CUT 6u

/* Enum: cancel_reason */
#define KEEL_CANCEL_REASON_CLIENT_DISCONNECTED 1u
#define KEEL_CANCEL_REASON_DEADLINE_EXCEEDED 2u
#define KEEL_CANCEL_REASON_PREEMPTED 3u
#define KEEL_CANCEL_REASON_VALIDATION_STOP 4u
#define KEEL_CANCEL_REASON_DRAIN 5u
#define KEEL_CANCEL_REASON_ERROR 6u

/* Enum: token_source */
#define KEEL_TOKEN_SOURCE_INLINE 0u
#define KEEL_TOKEN_SOURCE_BUFFER_SLICE 1u

/* Enum: aux_item_status */
#define KEEL_AUX_ITEM_STATUS_OK 0u
#define KEEL_AUX_ITEM_STATUS_FAILED 1u
#define KEEL_AUX_ITEM_STATUS_CANCELLED 2u
#define KEEL_AUX_ITEM_STATUS_EVICTED 3u

/* Enum: constraint_flags */
#define KEEL_CONSTRAINT_FLAGS_HOST_CURSOR 1u
#define KEEL_CONSTRAINT_FLAGS_IN_SELF_LOOP 2u

/* Enum: aux_done_flags */
#define KEEL_AUX_DONE_FLAGS_READERS_RELEASED 1u

/* Enum: transfer_op */
#define KEEL_TRANSFER_OP_RESERVE_READ 1u
#define KEEL_TRANSFER_OP_RESERVE_WRITE 2u
#define KEEL_TRANSFER_OP_EXECUTE 3u
#define KEEL_TRANSFER_OP_IMPORT 4u
#define KEEL_TRANSFER_OP_ACTIVATE 5u
#define KEEL_TRANSFER_OP_RELEASE 6u
#define KEEL_TRANSFER_OP_ABORT 7u

/* Enum: transfer_status */
#define KEEL_TRANSFER_STATUS_OK 0u
#define KEEL_TRANSFER_STATUS_DECLINED 1u
#define KEEL_TRANSFER_STATUS_FAILED 2u
#define KEEL_TRANSFER_STATUS_QUARANTINED 3u

/* Enum: cache_sync_op */
#define KEEL_CACHE_SYNC_OP_REQUEST_SNAPSHOT 1u
#define KEEL_CACHE_SYNC_OP_ACK_SEQUENCE 2u
#define KEEL_CACHE_SYNC_OP_RESET_FEED 3u

/* Enum: cache_event_kind */
#define KEEL_CACHE_EVENT_KIND_STORE 1u
#define KEEL_CACHE_EVENT_KIND_REMOVE 2u
#define KEEL_CACHE_EVENT_KIND_RESET 3u

/* Enum: cache_event_flags */
#define KEEL_CACHE_EVENT_FLAGS_HAS_PARENT_KEY 1u
#define KEEL_CACHE_EVENT_FLAGS_GAP_RESET 2u

/* Enum: cache_medium */
#define KEEL_CACHE_MEDIUM_DEVICE 1u
#define KEEL_CACHE_MEDIUM_HOST 2u
#define KEEL_CACHE_MEDIUM_DISK 3u

/* Enum: throttle_state */
#define KEEL_THROTTLE_STATE_NORMAL 0u
#define KEEL_THROTTLE_STATE_SOFT 1u
#define KEEL_THROTTLE_STATE_HARD 2u
#define KEEL_THROTTLE_STATE_DRAINING 3u

/* Enum: pressure_flags */
#define KEEL_PRESSURE_FLAGS_HAS_FREE_BLOCKS 1u
#define KEEL_PRESSURE_FLAGS_HAS_FREE_BYTES 2u

/* Enum: fault_domain */
#define KEEL_FAULT_DOMAIN_NONE 0u
#define KEEL_FAULT_DOMAIN_PROTOCOL 1u
#define KEEL_FAULT_DOMAIN_NEGOTIATION 2u
#define KEEL_FAULT_DOMAIN_MEMORY 3u
#define KEEL_FAULT_DOMAIN_EXECUTION 4u
#define KEEL_FAULT_DOMAIN_TRANSFER 5u
#define KEEL_FAULT_DOMAIN_AUX 6u
#define KEEL_FAULT_DOMAIN_SYSTEM 7u

/* Enum: fault_scope */
#define KEEL_FAULT_SCOPE_NONE 0u
#define KEEL_FAULT_SCOPE_OPERATION 1u
#define KEEL_FAULT_SCOPE_MEMBER 2u
#define KEEL_FAULT_SCOPE_STREAM 3u
#define KEEL_FAULT_SCOPE_TICKET 4u
#define KEEL_FAULT_SCOPE_TRANSFER 5u
#define KEEL_FAULT_SCOPE_REGION 6u
#define KEEL_FAULT_SCOPE_RANK 7u
#define KEEL_FAULT_SCOPE_SESSION 8u

/* Enum: mutation_status */
#define KEEL_MUTATION_STATUS_NONE 0u
#define KEEL_MUTATION_STATUS_UNAPPLIED 1u
#define KEEL_MUTATION_STATUS_PARTIAL 2u
#define KEEL_MUTATION_STATUS_APPLIED 3u
#define KEEL_MUTATION_STATUS_INDETERMINATE 4u

/* Enum: fault_code */
#define KEEL_FAULT_CODE_NONE 0u
#define KEEL_FAULT_CODE_SCHEMA_MISMATCH 1u
#define KEEL_FAULT_CODE_UNSUPPORTED_VERSION 2u
#define KEEL_FAULT_CODE_INVALID_FRAME 3u
#define KEEL_FAULT_CODE_UNEXPECTED_FD_COUNT 4u
#define KEEL_FAULT_CODE_UNSUPPORTED_COMBINATION 5u
#define KEEL_FAULT_CODE_UNSUPPORTED_FEATURE 6u
#define KEEL_FAULT_CODE_INVALID_ARGUMENT 7u
#define KEEL_FAULT_CODE_BUSY 8u
#define KEEL_FAULT_CODE_RESOURCE_EXHAUSTED 9u
#define KEEL_FAULT_CODE_INVALID_STATE 10u
#define KEEL_FAULT_CODE_SLOT_GENERATION_MISMATCH 11u
#define KEEL_FAULT_CODE_REGION_GENERATION_MISMATCH 12u
#define KEEL_FAULT_CODE_GRANT_EXPIRED 13u
#define KEEL_FAULT_CODE_EXT_MALFORMED 40u
#define KEEL_FAULT_CODE_EXT_UNKNOWN_REQUIRED 41u
#define KEEL_FAULT_CODE_EXT_WRONG_SCOPE 42u
#define KEEL_FAULT_CODE_EXT_DUPLICATE_SINGLETON 43u
#define KEEL_FAULT_CODE_EXT_CONFLICTING_FLAGS 44u
#define KEEL_FAULT_CODE_EXT_RANGE_INVALID 45u
#define KEEL_FAULT_CODE_CONSTRAINT_COMPILE_FAILED 50u
#define KEEL_FAULT_CODE_SIZE_EXCEEDED 51u
#define KEEL_FAULT_CODE_RANK_DIVERGENCE 60u
#define KEEL_FAULT_CODE_INTERNAL 99u

/* Enum: penalty_history_scope */
#define KEEL_PENALTY_HISTORY_SCOPE_OUTPUT_ONLY 0u
#define KEEL_PENALTY_HISTORY_SCOPE_PROMPT_AND_OUTPUT 1u

/* Enum: constraint_format */
#define KEEL_CONSTRAINT_FORMAT_JSON_OBJECT 1u
#define KEEL_CONSTRAINT_FORMAT_JSON_SCHEMA 2u
#define KEEL_CONSTRAINT_FORMAT_REGEX 3u
#define KEEL_CONSTRAINT_FORMAT_GRAMMAR 4u
#define KEEL_CONSTRAINT_FORMAT_STRUCTURAL_TAG 5u
#define KEEL_CONSTRAINT_FORMAT_CUSTOM 6u

/* Enum: constraint_activation */
#define KEEL_CONSTRAINT_ACTIVATION_IMMEDIATE 0u
#define KEEL_CONSTRAINT_ACTIVATION_AFTER_REASONING 1u
#define KEEL_CONSTRAINT_ACTIVATION_TRIGGERED 2u

/* Enum: score_semantics */
#define KEEL_SCORE_SEMANTICS_LOG_PROB 1u
#define KEEL_SCORE_SEMANTICS_RAW_LOGIT 2u

/* Enum: score_req_flags */
#define KEEL_SCORE_REQ_FLAGS_INCLUDE_PROMPT_FIRST 1u

/* Page write receipt op_index encoding: UINT32_MAX - kind_id. */
#define KEEL_PAGE_WRITE_OP(kind) (UINT32_MAX - (uint32_t)(kind))

/* 24-byte little-endian control frame header on the Unix domain socket. (24 bytes) */
typedef struct keel_ctrl_hdr {
    uint32_t body_len;
    uint16_t kind;
    uint16_t flags;
    uint64_t rpc_id;
    uint16_t fd_count;
    uint8_t reserved[6];
} keel_ctrl_hdr_t;
#define KEEL_CTRL_HDR_BYTES 24u

/* One-way SPSC ring control block in shared memory (separate cache lines). (256 bytes) */
typedef struct keel_ring_ctl {
    uint64_t head;
    uint8_t _pad0[56];
    uint64_t tail;
    uint8_t _pad1[56];
    uint64_t data_wait;
    uint8_t _pad2[56];
    uint64_t space_wait;
    uint8_t _pad3[56];
} keel_ring_ctl_t;
#define KEEL_RING_CTL_BYTES 256u

/* Shared memory header at offset 0 of the ring memfd. (576 bytes) */
typedef struct keel_shm_hdr {
    uint64_t magic;
    uint32_t version;
    uint32_t reserved;
    uint64_t cmd_offset;
    uint64_t cmd_capacity;
    uint64_t evt_offset;
    uint64_t evt_capacity;
    uint8_t _pad[16];
    keel_ring_ctl_t cmd;
    keel_ring_ctl_t evt;
} keel_shm_hdr_t;
#define KEEL_SHM_HDR_BYTES 576u

/* 8-byte outer record header on both shared rings. (8 bytes) */
typedef struct keel_ring_rec_hdr {
    uint32_t total_bytes;
    uint16_t tag;
    uint16_t flags;
} keel_ring_rec_hdr_t;
#define KEEL_RING_REC_HDR_BYTES 8u

/* 8-byte aligned unified extension envelope record header. (8 bytes) */
typedef struct keel_ext_hdr {
    uint16_t schema_id;
    uint16_t flags;
    uint32_t payload_bytes;
} keel_ext_hdr_t;
#define KEEL_EXT_HDR_BYTES 8u

/* Slot index paired with acquisition generation. (8 bytes) */
typedef struct keel_slot_ref {
    uint32_t slot;
    uint32_t generation;
} keel_slot_ref_t;
#define KEEL_SLOT_REF_BYTES 8u

/* Cluster request attempt identity including replica incarnation and role generation. (32 bytes) */
typedef struct keel_attempt_id {
    uint64_t request_id_lo;
    uint64_t request_id_hi;
    uint32_t dispatch_gen;
    uint32_t output_epoch;
    uint32_t replica_incarnation;
    uint32_t role_gen;
} keel_attempt_id_t;
#define KEEL_ATTEMPT_ID_BYTES 32u

/* Byte range within an attached shared auxiliary buffer. (24 bytes) */
typedef struct keel_buffer_slice {
    uint32_t buffer_id;
    uint32_t generation;
    uint64_t offset;
    uint64_t byte_len;
} keel_buffer_slice_t;
#define KEEL_BUFFER_SLICE_BYTES 24u

/* 48-byte fixed GenerationSpec header followed by EOS IDs, stop IDs, pad8, and ext. (48 bytes) */
typedef struct keel_gen_spec_hdr {
    uint64_t prompt_len;
    uint64_t seed;
    uint32_t max_new_tokens;
    float temperature;
    float top_p;
    int32_t top_k;
    uint32_t eos_count;
    uint32_t stop_count;
    uint32_t ext_bytes;
    uint32_t reserved;
} keel_gen_spec_hdr_t;
#define KEEL_GEN_SPEC_HDR_BYTES 48u

/* Per-token score entry header followed by top_count keel_token_score_pair_t items. (8 bytes) */
typedef struct keel_score_token_hdr {
    float chosen_logprob;
    uint16_t top_count;
    uint16_t reserved;
} keel_score_token_hdr_t;
#define KEEL_SCORE_TOKEN_HDR_BYTES 8u

/* Candidate (token_id, logprob) pair. (8 bytes) */
typedef struct keel_token_score_pair {
    uint32_t token_id;
    float logprob;
} keel_token_score_pair_t;
#define KEEL_TOKEN_SCORE_PAIR_BYTES 8u

/* Maps a member-relative token range to an artifact row range. (32 bytes) */
typedef struct keel_artifact_span {
    uint8_t artifact_id[16];
    uint32_t token_offset;
    uint32_t token_len;
    uint32_t row_offset;
    uint32_t row_len;
} keel_artifact_span_t;
#define KEEL_ARTIFACT_SPAN_BYTES 32u

/* Byte-arena page span reservation (len=0 writable, len>0 immutable sealed bytes). (24 bytes) */
typedef struct keel_span_entry {
    uint64_t offset;
    uint64_t capacity;
    uint64_t len;
} keel_span_entry_t;
#define KEEL_SPAN_ENTRY_BYTES 24u

/* Snapshot reference for Restore or Continuation (fixed slot or byte-arena span). (32 bytes) */
typedef struct keel_snapshot_ref {
    uint16_t kind;
    uint8_t storage_mode;
    uint8_t flags;
    uint32_t region_id;
    uint32_t region_gen;
    uint32_t reserved;
    uint64_t offset;
    uint64_t byte_len;
} keel_snapshot_ref_t;
#define KEEL_SNAPSHOT_REF_BYTES 32u

/* Destination target for Save (fixed slot or byte-arena span with capacity). (32 bytes) */
typedef struct keel_save_target {
    uint16_t kind;
    uint8_t storage_mode;
    uint8_t flags;
    uint32_t region_id;
    uint32_t region_gen;
    uint32_t reserved;
    uint64_t offset;
    uint64_t capacity;
} keel_save_target_t;
#define KEEL_SAVE_TARGET_BYTES 32u

/* Complete concrete step shape tuple. (24 bytes) */
typedef struct keel_step_shape {
    uint16_t mode;
    uint16_t spec_width;
    uint32_t member_count;
    uint32_t token_rows;
    uint32_t variant;
    uint64_t context_class;
} keel_step_shape_t;
#define KEEL_STEP_SHAPE_BYTES 24u

/* Tag 1 (StepSubmit) header. (24 bytes) */
typedef struct keel_step_submit_hdr {
    uint64_t ticket;
    uint32_t op_count;
    uint32_t has_step;
    uint32_t ext_bytes;
    uint32_t reserved;
} keel_step_submit_hdr_t;
#define KEEL_STEP_SUBMIT_HDR_BYTES 24u

/* 16-byte header for each SlotOp in StepSubmit. (16 bytes) */
typedef struct keel_slot_op_hdr {
    uint16_t op_tag;
    uint16_t flags;
    uint32_t payload_bytes;
    keel_slot_ref_t slot_ref;
} keel_slot_op_hdr_t;
#define KEEL_SLOT_OP_HDR_BYTES 16u

/* Acquire operation prefix before GenerationSpec. (48 bytes) */
typedef struct keel_op_acquire_hdr {
    uint64_t stream_id;
    keel_attempt_id_t attempt;
    uint8_t role;
    uint8_t flags;
    uint16_t reserved0;
    uint32_t reserved1;
} keel_op_acquire_hdr_t;
#define KEEL_OP_ACQUIRE_HDR_BYTES 48u

/* MapPages operation header followed by fixed page u32s or keel_span_entry_t array. (24 bytes) */
typedef struct keel_op_map_pages_hdr {
    uint16_t kind;
    uint8_t storage_mode;
    uint8_t access;
    uint32_t region_id;
    uint32_t region_gen;
    uint32_t first_page;
    uint32_t entry_count;
    uint32_t reserved;
} keel_op_map_pages_hdr_t;
#define KEEL_OP_MAP_PAGES_HDR_BYTES 24u

/* Restore operation header followed by snapshot refs, history tokens, pad8, and ext. (72 bytes) */
typedef struct keel_op_restore_hdr {
    uint64_t prompt_len;
    uint64_t cursor_c;
    uint64_t protected_r;
    uint64_t rng_seed;
    uint64_t rng_state;
    uint32_t generated_g;
    uint32_t original_budget;
    uint32_t pending_token;
    float pending_logprob;
    uint32_t flags;
    uint32_t snapshot_count;
    uint32_t history_count;
    uint32_t ext_bytes;
} keel_op_restore_hdr_t;
#define KEEL_OP_RESTORE_HDR_BYTES 72u

/* Save operation header followed by save targets and ext. (24 bytes) */
typedef struct keel_op_save_hdr {
    uint64_t position;
    uint32_t flags;
    uint32_t target_count;
    uint32_t ext_bytes;
    uint32_t reserved;
} keel_op_save_hdr_t;
#define KEEL_OP_SAVE_HDR_BYTES 24u

/* Release operation payload. (8 bytes) */
typedef struct keel_op_release_hdr {
    uint32_t flags;
    uint32_t reserved;
} keel_op_release_hdr_t;
#define KEEL_OP_RELEASE_HDR_BYTES 8u

/* Step descriptor header inside StepSubmit. (48 bytes) */
typedef struct keel_step_hdr {
    keel_step_shape_t shape;
    uint32_t physical_row_budget;
    uint16_t has_verify_width;
    uint16_t verify_width;
    uint32_t token_count;
    uint32_t step_ext_bytes;
    uint32_t total_ext_bytes;
    uint32_t reserved;
} keel_step_hdr_t;
#define KEEL_STEP_HDR_BYTES 48u

/* 72-byte logical member descriptor inside StepSubmit. (72 bytes) */
typedef struct keel_step_member {
    keel_slot_ref_t slot_ref;
    uint8_t action;
    uint8_t input_source;
    uint8_t chain_result_kind;
    uint8_t reserved0;
    uint16_t spec_width;
    uint16_t max_output;
    uint64_t position;
    uint64_t protected_prefix_end;
    uint64_t producer_ticket;
    keel_slot_ref_t producer_slot_ref;
    uint32_t flags;
    uint32_t tokens_offset;
    uint32_t tokens_len;
    uint32_t ext_offset;
    uint32_t ext_len;
    uint32_t reserved1;
} keel_step_member_t;
#define KEEL_STEP_MEMBER_BYTES 72u

/* Tag 2 (StepDone) header. (32 bytes) */
typedef struct keel_step_done_hdr {
    uint64_t ticket;
    uint32_t op_status_count;
    uint32_t result_count;
    uint32_t write_count;
    uint32_t ext_bytes;
    uint32_t flags;
    uint32_t reserved;
} keel_step_done_hdr_t;
#define KEEL_STEP_DONE_HDR_BYTES 32u

/* Per-operation status record in StepDone. (24 bytes) */
typedef struct keel_op_status {
    uint32_t op_index;
    keel_slot_ref_t slot_ref;
    uint8_t status;
    uint8_t reserved0[3];
    uint32_t fault_code;
    uint32_t reserved1;
} keel_op_status_t;
#define KEEL_OP_STATUS_BYTES 24u

/* Byte-arena or Save write receipt sorted uniquely by (op_index, slot, generation, target_index, kind). (32 bytes) */
typedef struct keel_write_receipt {
    uint32_t op_index;
    keel_slot_ref_t slot_ref;
    uint32_t target_index;
    uint16_t kind;
    uint16_t reserved0;
    uint32_t reserved1;
    uint64_t written_bytes;
} keel_write_receipt_t;
#define KEEL_WRITE_RECEIPT_BYTES 32u

/* 40-byte per-member result header in StepDone. (40 bytes) */
typedef struct keel_step_member_result_hdr {
    keel_slot_ref_t slot_ref;
    uint64_t committed_pos;
    uint16_t accepted_proposals;
    uint8_t finish_reason;
    uint8_t status;
    uint32_t fault_code;
    uint32_t token_count;
    uint32_t score_count;
    uint32_t ext_bytes;
    uint32_t reserved;
} keel_step_member_result_hdr_t;
#define KEEL_STEP_MEMBER_RESULT_HDR_BYTES 40u

/* 144-byte Continuation cut header. (144 bytes) */
typedef struct keel_continuation_hdr {
    keel_attempt_id_t attempt;
    uint64_t prompt_len;
    uint64_t cursor_c;
    uint64_t protected_r;
    uint64_t seed;
    uint64_t rng_state;
    uint8_t policy_digest[32];
    uint32_t generated_g;
    uint32_t original_budget;
    uint32_t pending_token;
    float pending_logprob;
    uint32_t flags;
    uint32_t rng_algo_len;
    uint32_t snapshot_count;
    uint32_t history_count;
    uint32_t ext_bytes;
    uint32_t reserved;
} keel_continuation_hdr_t;
#define KEEL_CONTINUATION_HDR_BYTES 144u

/* Transfer reservation attached to RequestStart. (32 bytes) */
typedef struct keel_transfer_res_hdr {
    uint64_t transfer_id;
    uint64_t grant_id;
    uint32_t grant_gen;
    uint32_t flags;
    uint32_t handle_bytes;
    uint32_t reserved;
} keel_transfer_res_hdr_t;
#define KEEL_TRANSFER_RES_HDR_BYTES 32u

/* Tag 3 (RequestStart) 104-byte header. (104 bytes) */
typedef struct keel_req_start_hdr {
    uint64_t stream_id;
    keel_attempt_id_t attempt;
    uint8_t role;
    uint8_t token_source;
    uint8_t has_continuation;
    uint8_t has_transfer_res;
    int32_t priority;
    uint64_t remaining_budget_ms;
    uint64_t initial_credit_tokens;
    uint64_t initial_credit_bytes;
    uint32_t inline_token_count;
    uint32_t artifact_span_count;
    uint32_t adapter_len;
    uint32_t cache_scope_len;
    uint32_t continuation_bytes;
    uint32_t transfer_res_bytes;
    uint32_t ext_bytes;
    uint32_t reserved;
} keel_req_start_hdr_t;
#define KEEL_REQ_START_HDR_BYTES 104u

/* Tag 4 (RequestDecision) 32-byte header. (32 bytes) */
typedef struct keel_req_decision_hdr {
    uint64_t stream_id;
    uint8_t accepted;
    uint8_t error_domain;
    uint8_t error_scope;
    uint8_t retryable;
    uint8_t mutation_status;
    uint8_t reserved0[3];
    uint32_t error_code;
    uint32_t detail_len;
    uint32_t ext_bytes;
    uint32_t reserved1;
} keel_req_decision_hdr_t;
#define KEEL_REQ_DECISION_HDR_BYTES 32u

/* Tag 5 (RequestCancel) 16-byte record. (16 bytes) */
typedef struct keel_req_cancel {
    uint64_t stream_id;
    uint32_t reason;
    uint32_t reserved;
} keel_req_cancel_t;
#define KEEL_REQ_CANCEL_BYTES 16u

/* Tag 6 (RequestDelta) 48-byte header. (48 bytes) */
typedef struct keel_req_delta_hdr {
    uint64_t stream_id;
    uint64_t sequence;
    uint64_t prompt_progress;
    uint32_t first_index;
    uint32_t token_count;
    uint32_t score_count;
    uint32_t cached_tokens;
    uint32_t ext_bytes;
    uint32_t reserved;
} keel_req_delta_hdr_t;
#define KEEL_REQ_DELTA_HDR_BYTES 48u

/* Tag 7 (Credit) 24-byte record. (24 bytes) */
typedef struct keel_credit {
    uint64_t stream_id;
    uint64_t cumulative_tokens;
    uint64_t cumulative_bytes;
} keel_credit_t;
#define KEEL_CREDIT_BYTES 24u

/* Tag 8 (RequestEnd) 80-byte header. (80 bytes) */
typedef struct keel_req_end_hdr {
    uint64_t stream_id;
    uint64_t next_sequence;
    uint64_t prompt_tokens;
    uint64_t generated_tokens;
    uint64_t cached_tokens;
    uint64_t replayed_tokens;
    uint32_t final_count;
    uint8_t outcome;
    uint8_t error_domain;
    uint8_t error_scope;
    uint8_t retryable;
    uint8_t mutation_status;
    uint8_t has_cut;
    uint16_t reserved0;
    uint32_t error_code;
    uint32_t detail_len;
    uint32_t cut_bytes;
    uint32_t ext_bytes;
    uint32_t reserved1;
} keel_req_end_hdr_t;
#define KEEL_REQ_END_HDR_BYTES 80u

/* 80-byte artifact cache key. (80 bytes) */
typedef struct keel_artifact_key {
    uint8_t artifact_id[16];
    uint8_t content_digest[32];
    uint8_t scope_digest[16];
    uint8_t encoder_digest[16];
} keel_artifact_key_t;
#define KEEL_ARTIFACT_KEY_BYTES 80u

/* Tag 9 (AuxSubmit) 40-byte header. (40 bytes) */
typedef struct keel_aux_submit_hdr {
    uint64_t ticket;
    uint16_t task_schema_id;
    uint16_t flags;
    uint32_t input_slice_count;
    uint32_t output_grant_count;
    uint32_t artifact_key_count;
    uint32_t dependency_count;
    uint32_t metadata_bytes;
    uint32_t ext_bytes;
    uint32_t reserved;
} keel_aux_submit_hdr_t;
#define KEEL_AUX_SUBMIT_HDR_BYTES 40u

/* 40-byte per-item status in AuxDone. (40 bytes) */
typedef struct keel_aux_item_result {
    uint8_t artifact_id[16];
    uint8_t status;
    uint8_t flags;
    uint8_t reserved0[2];
    uint32_t fault_code;
    uint64_t valid_offset;
    uint64_t valid_bytes;
} keel_aux_item_result_t;
#define KEEL_AUX_ITEM_RESULT_BYTES 40u

/* Tag 10 (AuxDone) 24-byte header. (24 bytes) */
typedef struct keel_aux_done_hdr {
    uint64_t ticket;
    uint32_t item_count;
    uint32_t flags;
    uint32_t ext_bytes;
    uint32_t reserved;
} keel_aux_done_hdr_t;
#define KEEL_AUX_DONE_HDR_BYTES 24u

/* 56-byte authorized transfer range. (56 bytes) */
typedef struct keel_transfer_range {
    uint16_t kind;
    uint16_t part_id;
    uint32_t src_rank;
    uint32_t dst_rank;
    uint32_t src_region_gen;
    uint32_t dst_region_gen;
    uint32_t reserved;
    uint64_t logical_start;
    uint64_t logical_len;
    uint64_t byte_offset;
    uint64_t byte_len;
} keel_transfer_range_t;
#define KEEL_TRANSFER_RANGE_BYTES 56u

/* Tag 11 (TransferCommand) 88-byte header. (88 bytes) */
typedef struct keel_transfer_cmd_hdr {
    uint64_t ticket;
    uint64_t transfer_id;
    uint8_t op;
    uint8_t has_manifest;
    uint16_t reserved0;
    uint32_t src_grant_gen;
    uint32_t dst_grant_gen;
    uint32_t flags;
    uint8_t manifest_digest[32];
    uint64_t stream_id;
    uint32_t range_count;
    uint32_t opaque_handle_bytes;
    uint32_t ext_bytes;
    uint32_t reserved1;
} keel_transfer_cmd_hdr_t;
#define KEEL_TRANSFER_CMD_HDR_BYTES 88u

/* Tag 12 (TransferResult) 88-byte header. (88 bytes) */
typedef struct keel_transfer_result_hdr {
    uint64_t ticket;
    uint64_t transfer_id;
    uint8_t op;
    uint8_t status;
    uint8_t error_domain;
    uint8_t error_scope;
    uint8_t retryable;
    uint8_t mutation_status;
    uint16_t reserved0;
    uint32_t error_code;
    uint32_t grant_gen;
    uint8_t manifest_digest[32];
    uint64_t bytes_transferred;
    uint32_t opaque_handle_bytes;
    uint32_t detail_len;
    uint32_t ext_bytes;
    uint32_t reserved1;
} keel_transfer_result_hdr_t;
#define KEEL_TRANSFER_RESULT_HDR_BYTES 88u

/* Tag 13 (CacheSync) 32-byte header. (32 bytes) */
typedef struct keel_cache_sync_hdr {
    uint64_t feed_incarnation;
    uint64_t after_sequence;
    uint8_t op;
    uint8_t reserved0[3];
    uint32_t scope_len;
    uint32_t ext_bytes;
    uint32_t reserved1;
} keel_cache_sync_hdr_t;
#define KEEL_CACHE_SYNC_HDR_BYTES 32u

/* Tag 14 (CacheEvent) 80-byte header. (80 bytes) */
typedef struct keel_cache_event_hdr {
    uint64_t feed_incarnation;
    uint64_t sequence;
    uint8_t event_kind;
    uint8_t medium;
    uint16_t flags;
    uint32_t group_id;
    uint32_t depth;
    uint32_t block_key_count;
    uint8_t parent_key[32];
    uint32_t scope_len;
    uint32_t key_space_len;
    uint32_t ext_bytes;
    uint32_t reserved;
} keel_cache_event_hdr_t;
#define KEEL_CACHE_EVENT_HDR_BYTES 80u

/* Tag 15 (AuxCancel) 16-byte record. (16 bytes) */
typedef struct keel_aux_cancel {
    uint64_t ticket;
    uint32_t reason;
    uint32_t reserved;
} keel_aux_cancel_t;
#define KEEL_AUX_CANCEL_BYTES 16u

/* Tag 16 (Pressure) 72-byte header. (72 bytes) */
typedef struct keel_pressure_hdr {
    uint64_t incarnation;
    uint64_t sequence;
    uint32_t interval_ms;
    uint32_t active_requests;
    uint32_t queued_requests;
    uint8_t throttle_state;
    uint8_t flags;
    uint16_t reserved0;
    uint64_t queued_tokens;
    uint64_t active_tokens;
    uint64_t free_blocks;
    uint64_t free_bytes;
    uint32_t ext_bytes;
    uint32_t reserved1;
} keel_pressure_hdr_t;
#define KEEL_PRESSURE_HDR_BYTES 72u

/* std.penalties fixed 16-byte payload. (16 bytes) */
typedef struct keel_std_penalties {
    float repetition_penalty;
    float presence_penalty;
    float frequency_penalty;
    uint8_t history_scope;
    uint8_t reserved[3];
} keel_std_penalties_t;
#define KEEL_STD_PENALTIES_BYTES 16u

/* std.min_p fixed 8-byte payload. (8 bytes) */
typedef struct keel_std_min_p {
    float min_p;
    uint32_t reserved;
} keel_std_min_p_t;
#define KEEL_STD_MIN_P_BYTES 8u

/* std.token_filter header followed by banned u32s, pad8, and (u32, f32) bias pairs. (8 bytes) */
typedef struct keel_std_token_filter_hdr {
    uint32_t banned_count;
    uint32_t bias_count;
} keel_std_token_filter_hdr_t;
#define KEEL_STD_TOKEN_FILTER_HDR_BYTES 8u

/* Prefix of CUSTOM payload. Length includes prefix. max_bytes bounds trailing UTF-8 bytes. (40 bytes) */
typedef struct keel_custom_constraint {
    uint32_t format_id;
    uint32_t max_bytes;
    uint8_t schema_digest[32];
} keel_custom_constraint_t;
#define KEEL_CUSTOM_CONSTRAINT_BYTES 40u

/* std.constraint 32-byte header followed by trigger u32[trigger_count], payload (optional custom prefix then UTF-8), and optional UTF-8 fallback payload. (32 bytes) */
typedef struct keel_std_constraint_hdr {
    uint8_t format;
    uint8_t activation;
    uint8_t fallback_format;
    uint8_t trigger_count;
    uint32_t bound_token_id;
    uint32_t payload_len;
    uint32_t fallback_len;
    uint8_t digest[16];
} keel_std_constraint_hdr_t;
#define KEEL_STD_CONSTRAINT_HDR_BYTES 32u

/* std.control_gate 4-byte transition edge (from_state, token_idx -> to_state). (4 bytes) */
typedef struct keel_std_control_gate_edge {
    uint8_t from_state;
    uint8_t token_idx;
    uint8_t to_state;
    uint8_t reserved;
} keel_std_control_gate_edge_t;
#define KEEL_STD_CONTROL_GATE_EDGE_BYTES 4u

/* std.control_gate 8-byte header followed by u32[token_count], u8[state_count], pad4, and edge[transition_count]. (8 bytes) */
typedef struct keel_std_control_gate_hdr {
    uint8_t initial_state;
    uint8_t state_count;
    uint8_t token_count;
    uint8_t transition_count;
    uint32_t reserved;
} keel_std_control_gate_hdr_t;
#define KEEL_STD_CONTROL_GATE_HDR_BYTES 8u

/* std.scores Node->Engine request payload. (8 bytes) */
typedef struct keel_std_scores_req {
    uint16_t top_count;
    uint8_t semantics;
    uint8_t flags;
    uint32_t reserved;
} keel_std_scores_req_t;
#define KEEL_STD_SCORES_REQ_BYTES 8u

/* std.scores Engine->Node result header followed by score entries. (8 bytes) */
typedef struct keel_std_scores_res_hdr {
    uint16_t top_count;
    uint8_t semantics;
    uint8_t reserved;
    uint32_t entry_count;
} keel_std_scores_res_hdr_t;
#define KEEL_STD_SCORES_RES_HDR_BYTES 8u

/* std.gen_state fixed 40-byte payload. (40 bytes) */
typedef struct keel_std_gen_state {
    uint64_t prompt_len;
    uint32_t generated_g;
    uint32_t original_budget;
    uint64_t rng_seed;
    uint64_t rng_state;
    uint32_t flags;
    uint32_t reserved;
} keel_std_gen_state_t;
#define KEEL_STD_GEN_STATE_BYTES 40u

/* std.artifact_span header followed by keel_artifact_span_t items. (8 bytes) */
typedef struct keel_std_artifact_span_hdr {
    uint32_t span_count;
    uint32_t reserved;
} keel_std_artifact_span_hdr_t;
#define KEEL_STD_ARTIFACT_SPAN_HDR_BYTES 8u

/* std.write_receipt header followed by keel_write_receipt_t items. (8 bytes) */
typedef struct keel_std_write_receipt_hdr {
    uint32_t receipt_count;
    uint32_t reserved;
} keel_std_write_receipt_hdr_t;
#define KEEL_STD_WRITE_RECEIPT_HDR_BYTES 8u

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(keel_ctrl_hdr_t) == 24, "sizeof(keel_ctrl_hdr_t) must be 24");
_Static_assert(offsetof(keel_ctrl_hdr_t, body_len) == 0, "offsetof(keel_ctrl_hdr_t, body_len) must be 0");
_Static_assert(offsetof(keel_ctrl_hdr_t, kind) == 4, "offsetof(keel_ctrl_hdr_t, kind) must be 4");
_Static_assert(offsetof(keel_ctrl_hdr_t, flags) == 6, "offsetof(keel_ctrl_hdr_t, flags) must be 6");
_Static_assert(offsetof(keel_ctrl_hdr_t, rpc_id) == 8, "offsetof(keel_ctrl_hdr_t, rpc_id) must be 8");
_Static_assert(offsetof(keel_ctrl_hdr_t, fd_count) == 16, "offsetof(keel_ctrl_hdr_t, fd_count) must be 16");
_Static_assert(offsetof(keel_ctrl_hdr_t, reserved) == 18, "offsetof(keel_ctrl_hdr_t, reserved) must be 18");
_Static_assert(sizeof(keel_ring_ctl_t) == 256, "sizeof(keel_ring_ctl_t) must be 256");
_Static_assert(offsetof(keel_ring_ctl_t, head) == 0, "offsetof(keel_ring_ctl_t, head) must be 0");
_Static_assert(offsetof(keel_ring_ctl_t, _pad0) == 8, "offsetof(keel_ring_ctl_t, _pad0) must be 8");
_Static_assert(offsetof(keel_ring_ctl_t, tail) == 64, "offsetof(keel_ring_ctl_t, tail) must be 64");
_Static_assert(offsetof(keel_ring_ctl_t, _pad1) == 72, "offsetof(keel_ring_ctl_t, _pad1) must be 72");
_Static_assert(offsetof(keel_ring_ctl_t, data_wait) == 128, "offsetof(keel_ring_ctl_t, data_wait) must be 128");
_Static_assert(offsetof(keel_ring_ctl_t, _pad2) == 136, "offsetof(keel_ring_ctl_t, _pad2) must be 136");
_Static_assert(offsetof(keel_ring_ctl_t, space_wait) == 192, "offsetof(keel_ring_ctl_t, space_wait) must be 192");
_Static_assert(offsetof(keel_ring_ctl_t, _pad3) == 200, "offsetof(keel_ring_ctl_t, _pad3) must be 200");
_Static_assert(sizeof(keel_shm_hdr_t) == 576, "sizeof(keel_shm_hdr_t) must be 576");
_Static_assert(offsetof(keel_shm_hdr_t, magic) == 0, "offsetof(keel_shm_hdr_t, magic) must be 0");
_Static_assert(offsetof(keel_shm_hdr_t, version) == 8, "offsetof(keel_shm_hdr_t, version) must be 8");
_Static_assert(offsetof(keel_shm_hdr_t, reserved) == 12, "offsetof(keel_shm_hdr_t, reserved) must be 12");
_Static_assert(offsetof(keel_shm_hdr_t, cmd_offset) == 16, "offsetof(keel_shm_hdr_t, cmd_offset) must be 16");
_Static_assert(offsetof(keel_shm_hdr_t, cmd_capacity) == 24, "offsetof(keel_shm_hdr_t, cmd_capacity) must be 24");
_Static_assert(offsetof(keel_shm_hdr_t, evt_offset) == 32, "offsetof(keel_shm_hdr_t, evt_offset) must be 32");
_Static_assert(offsetof(keel_shm_hdr_t, evt_capacity) == 40, "offsetof(keel_shm_hdr_t, evt_capacity) must be 40");
_Static_assert(offsetof(keel_shm_hdr_t, _pad) == 48, "offsetof(keel_shm_hdr_t, _pad) must be 48");
_Static_assert(offsetof(keel_shm_hdr_t, cmd) == 64, "offsetof(keel_shm_hdr_t, cmd) must be 64");
_Static_assert(offsetof(keel_shm_hdr_t, evt) == 320, "offsetof(keel_shm_hdr_t, evt) must be 320");
_Static_assert(sizeof(keel_ring_rec_hdr_t) == 8, "sizeof(keel_ring_rec_hdr_t) must be 8");
_Static_assert(offsetof(keel_ring_rec_hdr_t, total_bytes) == 0, "offsetof(keel_ring_rec_hdr_t, total_bytes) must be 0");
_Static_assert(offsetof(keel_ring_rec_hdr_t, tag) == 4, "offsetof(keel_ring_rec_hdr_t, tag) must be 4");
_Static_assert(offsetof(keel_ring_rec_hdr_t, flags) == 6, "offsetof(keel_ring_rec_hdr_t, flags) must be 6");
_Static_assert(sizeof(keel_ext_hdr_t) == 8, "sizeof(keel_ext_hdr_t) must be 8");
_Static_assert(offsetof(keel_ext_hdr_t, schema_id) == 0, "offsetof(keel_ext_hdr_t, schema_id) must be 0");
_Static_assert(offsetof(keel_ext_hdr_t, flags) == 2, "offsetof(keel_ext_hdr_t, flags) must be 2");
_Static_assert(offsetof(keel_ext_hdr_t, payload_bytes) == 4, "offsetof(keel_ext_hdr_t, payload_bytes) must be 4");
_Static_assert(sizeof(keel_slot_ref_t) == 8, "sizeof(keel_slot_ref_t) must be 8");
_Static_assert(offsetof(keel_slot_ref_t, slot) == 0, "offsetof(keel_slot_ref_t, slot) must be 0");
_Static_assert(offsetof(keel_slot_ref_t, generation) == 4, "offsetof(keel_slot_ref_t, generation) must be 4");
_Static_assert(sizeof(keel_attempt_id_t) == 32, "sizeof(keel_attempt_id_t) must be 32");
_Static_assert(offsetof(keel_attempt_id_t, request_id_lo) == 0, "offsetof(keel_attempt_id_t, request_id_lo) must be 0");
_Static_assert(offsetof(keel_attempt_id_t, request_id_hi) == 8, "offsetof(keel_attempt_id_t, request_id_hi) must be 8");
_Static_assert(offsetof(keel_attempt_id_t, dispatch_gen) == 16, "offsetof(keel_attempt_id_t, dispatch_gen) must be 16");
_Static_assert(offsetof(keel_attempt_id_t, output_epoch) == 20, "offsetof(keel_attempt_id_t, output_epoch) must be 20");
_Static_assert(offsetof(keel_attempt_id_t, replica_incarnation) == 24, "offsetof(keel_attempt_id_t, replica_incarnation) must be 24");
_Static_assert(offsetof(keel_attempt_id_t, role_gen) == 28, "offsetof(keel_attempt_id_t, role_gen) must be 28");
_Static_assert(sizeof(keel_buffer_slice_t) == 24, "sizeof(keel_buffer_slice_t) must be 24");
_Static_assert(offsetof(keel_buffer_slice_t, buffer_id) == 0, "offsetof(keel_buffer_slice_t, buffer_id) must be 0");
_Static_assert(offsetof(keel_buffer_slice_t, generation) == 4, "offsetof(keel_buffer_slice_t, generation) must be 4");
_Static_assert(offsetof(keel_buffer_slice_t, offset) == 8, "offsetof(keel_buffer_slice_t, offset) must be 8");
_Static_assert(offsetof(keel_buffer_slice_t, byte_len) == 16, "offsetof(keel_buffer_slice_t, byte_len) must be 16");
_Static_assert(sizeof(keel_gen_spec_hdr_t) == 48, "sizeof(keel_gen_spec_hdr_t) must be 48");
_Static_assert(offsetof(keel_gen_spec_hdr_t, prompt_len) == 0, "offsetof(keel_gen_spec_hdr_t, prompt_len) must be 0");
_Static_assert(offsetof(keel_gen_spec_hdr_t, seed) == 8, "offsetof(keel_gen_spec_hdr_t, seed) must be 8");
_Static_assert(offsetof(keel_gen_spec_hdr_t, max_new_tokens) == 16, "offsetof(keel_gen_spec_hdr_t, max_new_tokens) must be 16");
_Static_assert(offsetof(keel_gen_spec_hdr_t, temperature) == 20, "offsetof(keel_gen_spec_hdr_t, temperature) must be 20");
_Static_assert(offsetof(keel_gen_spec_hdr_t, top_p) == 24, "offsetof(keel_gen_spec_hdr_t, top_p) must be 24");
_Static_assert(offsetof(keel_gen_spec_hdr_t, top_k) == 28, "offsetof(keel_gen_spec_hdr_t, top_k) must be 28");
_Static_assert(offsetof(keel_gen_spec_hdr_t, eos_count) == 32, "offsetof(keel_gen_spec_hdr_t, eos_count) must be 32");
_Static_assert(offsetof(keel_gen_spec_hdr_t, stop_count) == 36, "offsetof(keel_gen_spec_hdr_t, stop_count) must be 36");
_Static_assert(offsetof(keel_gen_spec_hdr_t, ext_bytes) == 40, "offsetof(keel_gen_spec_hdr_t, ext_bytes) must be 40");
_Static_assert(offsetof(keel_gen_spec_hdr_t, reserved) == 44, "offsetof(keel_gen_spec_hdr_t, reserved) must be 44");
_Static_assert(sizeof(keel_score_token_hdr_t) == 8, "sizeof(keel_score_token_hdr_t) must be 8");
_Static_assert(offsetof(keel_score_token_hdr_t, chosen_logprob) == 0, "offsetof(keel_score_token_hdr_t, chosen_logprob) must be 0");
_Static_assert(offsetof(keel_score_token_hdr_t, top_count) == 4, "offsetof(keel_score_token_hdr_t, top_count) must be 4");
_Static_assert(offsetof(keel_score_token_hdr_t, reserved) == 6, "offsetof(keel_score_token_hdr_t, reserved) must be 6");
_Static_assert(sizeof(keel_token_score_pair_t) == 8, "sizeof(keel_token_score_pair_t) must be 8");
_Static_assert(offsetof(keel_token_score_pair_t, token_id) == 0, "offsetof(keel_token_score_pair_t, token_id) must be 0");
_Static_assert(offsetof(keel_token_score_pair_t, logprob) == 4, "offsetof(keel_token_score_pair_t, logprob) must be 4");
_Static_assert(sizeof(keel_artifact_span_t) == 32, "sizeof(keel_artifact_span_t) must be 32");
_Static_assert(offsetof(keel_artifact_span_t, artifact_id) == 0, "offsetof(keel_artifact_span_t, artifact_id) must be 0");
_Static_assert(offsetof(keel_artifact_span_t, token_offset) == 16, "offsetof(keel_artifact_span_t, token_offset) must be 16");
_Static_assert(offsetof(keel_artifact_span_t, token_len) == 20, "offsetof(keel_artifact_span_t, token_len) must be 20");
_Static_assert(offsetof(keel_artifact_span_t, row_offset) == 24, "offsetof(keel_artifact_span_t, row_offset) must be 24");
_Static_assert(offsetof(keel_artifact_span_t, row_len) == 28, "offsetof(keel_artifact_span_t, row_len) must be 28");
_Static_assert(sizeof(keel_span_entry_t) == 24, "sizeof(keel_span_entry_t) must be 24");
_Static_assert(offsetof(keel_span_entry_t, offset) == 0, "offsetof(keel_span_entry_t, offset) must be 0");
_Static_assert(offsetof(keel_span_entry_t, capacity) == 8, "offsetof(keel_span_entry_t, capacity) must be 8");
_Static_assert(offsetof(keel_span_entry_t, len) == 16, "offsetof(keel_span_entry_t, len) must be 16");
_Static_assert(sizeof(keel_snapshot_ref_t) == 32, "sizeof(keel_snapshot_ref_t) must be 32");
_Static_assert(offsetof(keel_snapshot_ref_t, kind) == 0, "offsetof(keel_snapshot_ref_t, kind) must be 0");
_Static_assert(offsetof(keel_snapshot_ref_t, storage_mode) == 2, "offsetof(keel_snapshot_ref_t, storage_mode) must be 2");
_Static_assert(offsetof(keel_snapshot_ref_t, flags) == 3, "offsetof(keel_snapshot_ref_t, flags) must be 3");
_Static_assert(offsetof(keel_snapshot_ref_t, region_id) == 4, "offsetof(keel_snapshot_ref_t, region_id) must be 4");
_Static_assert(offsetof(keel_snapshot_ref_t, region_gen) == 8, "offsetof(keel_snapshot_ref_t, region_gen) must be 8");
_Static_assert(offsetof(keel_snapshot_ref_t, reserved) == 12, "offsetof(keel_snapshot_ref_t, reserved) must be 12");
_Static_assert(offsetof(keel_snapshot_ref_t, offset) == 16, "offsetof(keel_snapshot_ref_t, offset) must be 16");
_Static_assert(offsetof(keel_snapshot_ref_t, byte_len) == 24, "offsetof(keel_snapshot_ref_t, byte_len) must be 24");
_Static_assert(sizeof(keel_save_target_t) == 32, "sizeof(keel_save_target_t) must be 32");
_Static_assert(offsetof(keel_save_target_t, kind) == 0, "offsetof(keel_save_target_t, kind) must be 0");
_Static_assert(offsetof(keel_save_target_t, storage_mode) == 2, "offsetof(keel_save_target_t, storage_mode) must be 2");
_Static_assert(offsetof(keel_save_target_t, flags) == 3, "offsetof(keel_save_target_t, flags) must be 3");
_Static_assert(offsetof(keel_save_target_t, region_id) == 4, "offsetof(keel_save_target_t, region_id) must be 4");
_Static_assert(offsetof(keel_save_target_t, region_gen) == 8, "offsetof(keel_save_target_t, region_gen) must be 8");
_Static_assert(offsetof(keel_save_target_t, reserved) == 12, "offsetof(keel_save_target_t, reserved) must be 12");
_Static_assert(offsetof(keel_save_target_t, offset) == 16, "offsetof(keel_save_target_t, offset) must be 16");
_Static_assert(offsetof(keel_save_target_t, capacity) == 24, "offsetof(keel_save_target_t, capacity) must be 24");
_Static_assert(sizeof(keel_step_shape_t) == 24, "sizeof(keel_step_shape_t) must be 24");
_Static_assert(offsetof(keel_step_shape_t, mode) == 0, "offsetof(keel_step_shape_t, mode) must be 0");
_Static_assert(offsetof(keel_step_shape_t, spec_width) == 2, "offsetof(keel_step_shape_t, spec_width) must be 2");
_Static_assert(offsetof(keel_step_shape_t, member_count) == 4, "offsetof(keel_step_shape_t, member_count) must be 4");
_Static_assert(offsetof(keel_step_shape_t, token_rows) == 8, "offsetof(keel_step_shape_t, token_rows) must be 8");
_Static_assert(offsetof(keel_step_shape_t, variant) == 12, "offsetof(keel_step_shape_t, variant) must be 12");
_Static_assert(offsetof(keel_step_shape_t, context_class) == 16, "offsetof(keel_step_shape_t, context_class) must be 16");
_Static_assert(sizeof(keel_step_submit_hdr_t) == 24, "sizeof(keel_step_submit_hdr_t) must be 24");
_Static_assert(offsetof(keel_step_submit_hdr_t, ticket) == 0, "offsetof(keel_step_submit_hdr_t, ticket) must be 0");
_Static_assert(offsetof(keel_step_submit_hdr_t, op_count) == 8, "offsetof(keel_step_submit_hdr_t, op_count) must be 8");
_Static_assert(offsetof(keel_step_submit_hdr_t, has_step) == 12, "offsetof(keel_step_submit_hdr_t, has_step) must be 12");
_Static_assert(offsetof(keel_step_submit_hdr_t, ext_bytes) == 16, "offsetof(keel_step_submit_hdr_t, ext_bytes) must be 16");
_Static_assert(offsetof(keel_step_submit_hdr_t, reserved) == 20, "offsetof(keel_step_submit_hdr_t, reserved) must be 20");
_Static_assert(sizeof(keel_slot_op_hdr_t) == 16, "sizeof(keel_slot_op_hdr_t) must be 16");
_Static_assert(offsetof(keel_slot_op_hdr_t, op_tag) == 0, "offsetof(keel_slot_op_hdr_t, op_tag) must be 0");
_Static_assert(offsetof(keel_slot_op_hdr_t, flags) == 2, "offsetof(keel_slot_op_hdr_t, flags) must be 2");
_Static_assert(offsetof(keel_slot_op_hdr_t, payload_bytes) == 4, "offsetof(keel_slot_op_hdr_t, payload_bytes) must be 4");
_Static_assert(offsetof(keel_slot_op_hdr_t, slot_ref) == 8, "offsetof(keel_slot_op_hdr_t, slot_ref) must be 8");
_Static_assert(sizeof(keel_op_acquire_hdr_t) == 48, "sizeof(keel_op_acquire_hdr_t) must be 48");
_Static_assert(offsetof(keel_op_acquire_hdr_t, stream_id) == 0, "offsetof(keel_op_acquire_hdr_t, stream_id) must be 0");
_Static_assert(offsetof(keel_op_acquire_hdr_t, attempt) == 8, "offsetof(keel_op_acquire_hdr_t, attempt) must be 8");
_Static_assert(offsetof(keel_op_acquire_hdr_t, role) == 40, "offsetof(keel_op_acquire_hdr_t, role) must be 40");
_Static_assert(offsetof(keel_op_acquire_hdr_t, flags) == 41, "offsetof(keel_op_acquire_hdr_t, flags) must be 41");
_Static_assert(offsetof(keel_op_acquire_hdr_t, reserved0) == 42, "offsetof(keel_op_acquire_hdr_t, reserved0) must be 42");
_Static_assert(offsetof(keel_op_acquire_hdr_t, reserved1) == 44, "offsetof(keel_op_acquire_hdr_t, reserved1) must be 44");
_Static_assert(sizeof(keel_op_map_pages_hdr_t) == 24, "sizeof(keel_op_map_pages_hdr_t) must be 24");
_Static_assert(offsetof(keel_op_map_pages_hdr_t, kind) == 0, "offsetof(keel_op_map_pages_hdr_t, kind) must be 0");
_Static_assert(offsetof(keel_op_map_pages_hdr_t, storage_mode) == 2, "offsetof(keel_op_map_pages_hdr_t, storage_mode) must be 2");
_Static_assert(offsetof(keel_op_map_pages_hdr_t, access) == 3, "offsetof(keel_op_map_pages_hdr_t, access) must be 3");
_Static_assert(offsetof(keel_op_map_pages_hdr_t, region_id) == 4, "offsetof(keel_op_map_pages_hdr_t, region_id) must be 4");
_Static_assert(offsetof(keel_op_map_pages_hdr_t, region_gen) == 8, "offsetof(keel_op_map_pages_hdr_t, region_gen) must be 8");
_Static_assert(offsetof(keel_op_map_pages_hdr_t, first_page) == 12, "offsetof(keel_op_map_pages_hdr_t, first_page) must be 12");
_Static_assert(offsetof(keel_op_map_pages_hdr_t, entry_count) == 16, "offsetof(keel_op_map_pages_hdr_t, entry_count) must be 16");
_Static_assert(offsetof(keel_op_map_pages_hdr_t, reserved) == 20, "offsetof(keel_op_map_pages_hdr_t, reserved) must be 20");
_Static_assert(sizeof(keel_op_restore_hdr_t) == 72, "sizeof(keel_op_restore_hdr_t) must be 72");
_Static_assert(offsetof(keel_op_restore_hdr_t, prompt_len) == 0, "offsetof(keel_op_restore_hdr_t, prompt_len) must be 0");
_Static_assert(offsetof(keel_op_restore_hdr_t, cursor_c) == 8, "offsetof(keel_op_restore_hdr_t, cursor_c) must be 8");
_Static_assert(offsetof(keel_op_restore_hdr_t, protected_r) == 16, "offsetof(keel_op_restore_hdr_t, protected_r) must be 16");
_Static_assert(offsetof(keel_op_restore_hdr_t, rng_seed) == 24, "offsetof(keel_op_restore_hdr_t, rng_seed) must be 24");
_Static_assert(offsetof(keel_op_restore_hdr_t, rng_state) == 32, "offsetof(keel_op_restore_hdr_t, rng_state) must be 32");
_Static_assert(offsetof(keel_op_restore_hdr_t, generated_g) == 40, "offsetof(keel_op_restore_hdr_t, generated_g) must be 40");
_Static_assert(offsetof(keel_op_restore_hdr_t, original_budget) == 44, "offsetof(keel_op_restore_hdr_t, original_budget) must be 44");
_Static_assert(offsetof(keel_op_restore_hdr_t, pending_token) == 48, "offsetof(keel_op_restore_hdr_t, pending_token) must be 48");
_Static_assert(offsetof(keel_op_restore_hdr_t, pending_logprob) == 52, "offsetof(keel_op_restore_hdr_t, pending_logprob) must be 52");
_Static_assert(offsetof(keel_op_restore_hdr_t, flags) == 56, "offsetof(keel_op_restore_hdr_t, flags) must be 56");
_Static_assert(offsetof(keel_op_restore_hdr_t, snapshot_count) == 60, "offsetof(keel_op_restore_hdr_t, snapshot_count) must be 60");
_Static_assert(offsetof(keel_op_restore_hdr_t, history_count) == 64, "offsetof(keel_op_restore_hdr_t, history_count) must be 64");
_Static_assert(offsetof(keel_op_restore_hdr_t, ext_bytes) == 68, "offsetof(keel_op_restore_hdr_t, ext_bytes) must be 68");
_Static_assert(sizeof(keel_op_save_hdr_t) == 24, "sizeof(keel_op_save_hdr_t) must be 24");
_Static_assert(offsetof(keel_op_save_hdr_t, position) == 0, "offsetof(keel_op_save_hdr_t, position) must be 0");
_Static_assert(offsetof(keel_op_save_hdr_t, flags) == 8, "offsetof(keel_op_save_hdr_t, flags) must be 8");
_Static_assert(offsetof(keel_op_save_hdr_t, target_count) == 12, "offsetof(keel_op_save_hdr_t, target_count) must be 12");
_Static_assert(offsetof(keel_op_save_hdr_t, ext_bytes) == 16, "offsetof(keel_op_save_hdr_t, ext_bytes) must be 16");
_Static_assert(offsetof(keel_op_save_hdr_t, reserved) == 20, "offsetof(keel_op_save_hdr_t, reserved) must be 20");
_Static_assert(sizeof(keel_op_release_hdr_t) == 8, "sizeof(keel_op_release_hdr_t) must be 8");
_Static_assert(offsetof(keel_op_release_hdr_t, flags) == 0, "offsetof(keel_op_release_hdr_t, flags) must be 0");
_Static_assert(offsetof(keel_op_release_hdr_t, reserved) == 4, "offsetof(keel_op_release_hdr_t, reserved) must be 4");
_Static_assert(sizeof(keel_step_hdr_t) == 48, "sizeof(keel_step_hdr_t) must be 48");
_Static_assert(offsetof(keel_step_hdr_t, shape) == 0, "offsetof(keel_step_hdr_t, shape) must be 0");
_Static_assert(offsetof(keel_step_hdr_t, physical_row_budget) == 24, "offsetof(keel_step_hdr_t, physical_row_budget) must be 24");
_Static_assert(offsetof(keel_step_hdr_t, has_verify_width) == 28, "offsetof(keel_step_hdr_t, has_verify_width) must be 28");
_Static_assert(offsetof(keel_step_hdr_t, verify_width) == 30, "offsetof(keel_step_hdr_t, verify_width) must be 30");
_Static_assert(offsetof(keel_step_hdr_t, token_count) == 32, "offsetof(keel_step_hdr_t, token_count) must be 32");
_Static_assert(offsetof(keel_step_hdr_t, step_ext_bytes) == 36, "offsetof(keel_step_hdr_t, step_ext_bytes) must be 36");
_Static_assert(offsetof(keel_step_hdr_t, total_ext_bytes) == 40, "offsetof(keel_step_hdr_t, total_ext_bytes) must be 40");
_Static_assert(offsetof(keel_step_hdr_t, reserved) == 44, "offsetof(keel_step_hdr_t, reserved) must be 44");
_Static_assert(sizeof(keel_step_member_t) == 72, "sizeof(keel_step_member_t) must be 72");
_Static_assert(offsetof(keel_step_member_t, slot_ref) == 0, "offsetof(keel_step_member_t, slot_ref) must be 0");
_Static_assert(offsetof(keel_step_member_t, action) == 8, "offsetof(keel_step_member_t, action) must be 8");
_Static_assert(offsetof(keel_step_member_t, input_source) == 9, "offsetof(keel_step_member_t, input_source) must be 9");
_Static_assert(offsetof(keel_step_member_t, chain_result_kind) == 10, "offsetof(keel_step_member_t, chain_result_kind) must be 10");
_Static_assert(offsetof(keel_step_member_t, reserved0) == 11, "offsetof(keel_step_member_t, reserved0) must be 11");
_Static_assert(offsetof(keel_step_member_t, spec_width) == 12, "offsetof(keel_step_member_t, spec_width) must be 12");
_Static_assert(offsetof(keel_step_member_t, max_output) == 14, "offsetof(keel_step_member_t, max_output) must be 14");
_Static_assert(offsetof(keel_step_member_t, position) == 16, "offsetof(keel_step_member_t, position) must be 16");
_Static_assert(offsetof(keel_step_member_t, protected_prefix_end) == 24, "offsetof(keel_step_member_t, protected_prefix_end) must be 24");
_Static_assert(offsetof(keel_step_member_t, producer_ticket) == 32, "offsetof(keel_step_member_t, producer_ticket) must be 32");
_Static_assert(offsetof(keel_step_member_t, producer_slot_ref) == 40, "offsetof(keel_step_member_t, producer_slot_ref) must be 40");
_Static_assert(offsetof(keel_step_member_t, flags) == 48, "offsetof(keel_step_member_t, flags) must be 48");
_Static_assert(offsetof(keel_step_member_t, tokens_offset) == 52, "offsetof(keel_step_member_t, tokens_offset) must be 52");
_Static_assert(offsetof(keel_step_member_t, tokens_len) == 56, "offsetof(keel_step_member_t, tokens_len) must be 56");
_Static_assert(offsetof(keel_step_member_t, ext_offset) == 60, "offsetof(keel_step_member_t, ext_offset) must be 60");
_Static_assert(offsetof(keel_step_member_t, ext_len) == 64, "offsetof(keel_step_member_t, ext_len) must be 64");
_Static_assert(offsetof(keel_step_member_t, reserved1) == 68, "offsetof(keel_step_member_t, reserved1) must be 68");
_Static_assert(sizeof(keel_step_done_hdr_t) == 32, "sizeof(keel_step_done_hdr_t) must be 32");
_Static_assert(offsetof(keel_step_done_hdr_t, ticket) == 0, "offsetof(keel_step_done_hdr_t, ticket) must be 0");
_Static_assert(offsetof(keel_step_done_hdr_t, op_status_count) == 8, "offsetof(keel_step_done_hdr_t, op_status_count) must be 8");
_Static_assert(offsetof(keel_step_done_hdr_t, result_count) == 12, "offsetof(keel_step_done_hdr_t, result_count) must be 12");
_Static_assert(offsetof(keel_step_done_hdr_t, write_count) == 16, "offsetof(keel_step_done_hdr_t, write_count) must be 16");
_Static_assert(offsetof(keel_step_done_hdr_t, ext_bytes) == 20, "offsetof(keel_step_done_hdr_t, ext_bytes) must be 20");
_Static_assert(offsetof(keel_step_done_hdr_t, flags) == 24, "offsetof(keel_step_done_hdr_t, flags) must be 24");
_Static_assert(offsetof(keel_step_done_hdr_t, reserved) == 28, "offsetof(keel_step_done_hdr_t, reserved) must be 28");
_Static_assert(sizeof(keel_op_status_t) == 24, "sizeof(keel_op_status_t) must be 24");
_Static_assert(offsetof(keel_op_status_t, op_index) == 0, "offsetof(keel_op_status_t, op_index) must be 0");
_Static_assert(offsetof(keel_op_status_t, slot_ref) == 4, "offsetof(keel_op_status_t, slot_ref) must be 4");
_Static_assert(offsetof(keel_op_status_t, status) == 12, "offsetof(keel_op_status_t, status) must be 12");
_Static_assert(offsetof(keel_op_status_t, reserved0) == 13, "offsetof(keel_op_status_t, reserved0) must be 13");
_Static_assert(offsetof(keel_op_status_t, fault_code) == 16, "offsetof(keel_op_status_t, fault_code) must be 16");
_Static_assert(offsetof(keel_op_status_t, reserved1) == 20, "offsetof(keel_op_status_t, reserved1) must be 20");
_Static_assert(sizeof(keel_write_receipt_t) == 32, "sizeof(keel_write_receipt_t) must be 32");
_Static_assert(offsetof(keel_write_receipt_t, op_index) == 0, "offsetof(keel_write_receipt_t, op_index) must be 0");
_Static_assert(offsetof(keel_write_receipt_t, slot_ref) == 4, "offsetof(keel_write_receipt_t, slot_ref) must be 4");
_Static_assert(offsetof(keel_write_receipt_t, target_index) == 12, "offsetof(keel_write_receipt_t, target_index) must be 12");
_Static_assert(offsetof(keel_write_receipt_t, kind) == 16, "offsetof(keel_write_receipt_t, kind) must be 16");
_Static_assert(offsetof(keel_write_receipt_t, reserved0) == 18, "offsetof(keel_write_receipt_t, reserved0) must be 18");
_Static_assert(offsetof(keel_write_receipt_t, reserved1) == 20, "offsetof(keel_write_receipt_t, reserved1) must be 20");
_Static_assert(offsetof(keel_write_receipt_t, written_bytes) == 24, "offsetof(keel_write_receipt_t, written_bytes) must be 24");
_Static_assert(sizeof(keel_step_member_result_hdr_t) == 40, "sizeof(keel_step_member_result_hdr_t) must be 40");
_Static_assert(offsetof(keel_step_member_result_hdr_t, slot_ref) == 0, "offsetof(keel_step_member_result_hdr_t, slot_ref) must be 0");
_Static_assert(offsetof(keel_step_member_result_hdr_t, committed_pos) == 8, "offsetof(keel_step_member_result_hdr_t, committed_pos) must be 8");
_Static_assert(offsetof(keel_step_member_result_hdr_t, accepted_proposals) == 16, "offsetof(keel_step_member_result_hdr_t, accepted_proposals) must be 16");
_Static_assert(offsetof(keel_step_member_result_hdr_t, finish_reason) == 18, "offsetof(keel_step_member_result_hdr_t, finish_reason) must be 18");
_Static_assert(offsetof(keel_step_member_result_hdr_t, status) == 19, "offsetof(keel_step_member_result_hdr_t, status) must be 19");
_Static_assert(offsetof(keel_step_member_result_hdr_t, fault_code) == 20, "offsetof(keel_step_member_result_hdr_t, fault_code) must be 20");
_Static_assert(offsetof(keel_step_member_result_hdr_t, token_count) == 24, "offsetof(keel_step_member_result_hdr_t, token_count) must be 24");
_Static_assert(offsetof(keel_step_member_result_hdr_t, score_count) == 28, "offsetof(keel_step_member_result_hdr_t, score_count) must be 28");
_Static_assert(offsetof(keel_step_member_result_hdr_t, ext_bytes) == 32, "offsetof(keel_step_member_result_hdr_t, ext_bytes) must be 32");
_Static_assert(offsetof(keel_step_member_result_hdr_t, reserved) == 36, "offsetof(keel_step_member_result_hdr_t, reserved) must be 36");
_Static_assert(sizeof(keel_continuation_hdr_t) == 144, "sizeof(keel_continuation_hdr_t) must be 144");
_Static_assert(offsetof(keel_continuation_hdr_t, attempt) == 0, "offsetof(keel_continuation_hdr_t, attempt) must be 0");
_Static_assert(offsetof(keel_continuation_hdr_t, prompt_len) == 32, "offsetof(keel_continuation_hdr_t, prompt_len) must be 32");
_Static_assert(offsetof(keel_continuation_hdr_t, cursor_c) == 40, "offsetof(keel_continuation_hdr_t, cursor_c) must be 40");
_Static_assert(offsetof(keel_continuation_hdr_t, protected_r) == 48, "offsetof(keel_continuation_hdr_t, protected_r) must be 48");
_Static_assert(offsetof(keel_continuation_hdr_t, seed) == 56, "offsetof(keel_continuation_hdr_t, seed) must be 56");
_Static_assert(offsetof(keel_continuation_hdr_t, rng_state) == 64, "offsetof(keel_continuation_hdr_t, rng_state) must be 64");
_Static_assert(offsetof(keel_continuation_hdr_t, policy_digest) == 72, "offsetof(keel_continuation_hdr_t, policy_digest) must be 72");
_Static_assert(offsetof(keel_continuation_hdr_t, generated_g) == 104, "offsetof(keel_continuation_hdr_t, generated_g) must be 104");
_Static_assert(offsetof(keel_continuation_hdr_t, original_budget) == 108, "offsetof(keel_continuation_hdr_t, original_budget) must be 108");
_Static_assert(offsetof(keel_continuation_hdr_t, pending_token) == 112, "offsetof(keel_continuation_hdr_t, pending_token) must be 112");
_Static_assert(offsetof(keel_continuation_hdr_t, pending_logprob) == 116, "offsetof(keel_continuation_hdr_t, pending_logprob) must be 116");
_Static_assert(offsetof(keel_continuation_hdr_t, flags) == 120, "offsetof(keel_continuation_hdr_t, flags) must be 120");
_Static_assert(offsetof(keel_continuation_hdr_t, rng_algo_len) == 124, "offsetof(keel_continuation_hdr_t, rng_algo_len) must be 124");
_Static_assert(offsetof(keel_continuation_hdr_t, snapshot_count) == 128, "offsetof(keel_continuation_hdr_t, snapshot_count) must be 128");
_Static_assert(offsetof(keel_continuation_hdr_t, history_count) == 132, "offsetof(keel_continuation_hdr_t, history_count) must be 132");
_Static_assert(offsetof(keel_continuation_hdr_t, ext_bytes) == 136, "offsetof(keel_continuation_hdr_t, ext_bytes) must be 136");
_Static_assert(offsetof(keel_continuation_hdr_t, reserved) == 140, "offsetof(keel_continuation_hdr_t, reserved) must be 140");
_Static_assert(sizeof(keel_transfer_res_hdr_t) == 32, "sizeof(keel_transfer_res_hdr_t) must be 32");
_Static_assert(offsetof(keel_transfer_res_hdr_t, transfer_id) == 0, "offsetof(keel_transfer_res_hdr_t, transfer_id) must be 0");
_Static_assert(offsetof(keel_transfer_res_hdr_t, grant_id) == 8, "offsetof(keel_transfer_res_hdr_t, grant_id) must be 8");
_Static_assert(offsetof(keel_transfer_res_hdr_t, grant_gen) == 16, "offsetof(keel_transfer_res_hdr_t, grant_gen) must be 16");
_Static_assert(offsetof(keel_transfer_res_hdr_t, flags) == 20, "offsetof(keel_transfer_res_hdr_t, flags) must be 20");
_Static_assert(offsetof(keel_transfer_res_hdr_t, handle_bytes) == 24, "offsetof(keel_transfer_res_hdr_t, handle_bytes) must be 24");
_Static_assert(offsetof(keel_transfer_res_hdr_t, reserved) == 28, "offsetof(keel_transfer_res_hdr_t, reserved) must be 28");
_Static_assert(sizeof(keel_req_start_hdr_t) == 104, "sizeof(keel_req_start_hdr_t) must be 104");
_Static_assert(offsetof(keel_req_start_hdr_t, stream_id) == 0, "offsetof(keel_req_start_hdr_t, stream_id) must be 0");
_Static_assert(offsetof(keel_req_start_hdr_t, attempt) == 8, "offsetof(keel_req_start_hdr_t, attempt) must be 8");
_Static_assert(offsetof(keel_req_start_hdr_t, role) == 40, "offsetof(keel_req_start_hdr_t, role) must be 40");
_Static_assert(offsetof(keel_req_start_hdr_t, token_source) == 41, "offsetof(keel_req_start_hdr_t, token_source) must be 41");
_Static_assert(offsetof(keel_req_start_hdr_t, has_continuation) == 42, "offsetof(keel_req_start_hdr_t, has_continuation) must be 42");
_Static_assert(offsetof(keel_req_start_hdr_t, has_transfer_res) == 43, "offsetof(keel_req_start_hdr_t, has_transfer_res) must be 43");
_Static_assert(offsetof(keel_req_start_hdr_t, priority) == 44, "offsetof(keel_req_start_hdr_t, priority) must be 44");
_Static_assert(offsetof(keel_req_start_hdr_t, remaining_budget_ms) == 48, "offsetof(keel_req_start_hdr_t, remaining_budget_ms) must be 48");
_Static_assert(offsetof(keel_req_start_hdr_t, initial_credit_tokens) == 56, "offsetof(keel_req_start_hdr_t, initial_credit_tokens) must be 56");
_Static_assert(offsetof(keel_req_start_hdr_t, initial_credit_bytes) == 64, "offsetof(keel_req_start_hdr_t, initial_credit_bytes) must be 64");
_Static_assert(offsetof(keel_req_start_hdr_t, inline_token_count) == 72, "offsetof(keel_req_start_hdr_t, inline_token_count) must be 72");
_Static_assert(offsetof(keel_req_start_hdr_t, artifact_span_count) == 76, "offsetof(keel_req_start_hdr_t, artifact_span_count) must be 76");
_Static_assert(offsetof(keel_req_start_hdr_t, adapter_len) == 80, "offsetof(keel_req_start_hdr_t, adapter_len) must be 80");
_Static_assert(offsetof(keel_req_start_hdr_t, cache_scope_len) == 84, "offsetof(keel_req_start_hdr_t, cache_scope_len) must be 84");
_Static_assert(offsetof(keel_req_start_hdr_t, continuation_bytes) == 88, "offsetof(keel_req_start_hdr_t, continuation_bytes) must be 88");
_Static_assert(offsetof(keel_req_start_hdr_t, transfer_res_bytes) == 92, "offsetof(keel_req_start_hdr_t, transfer_res_bytes) must be 92");
_Static_assert(offsetof(keel_req_start_hdr_t, ext_bytes) == 96, "offsetof(keel_req_start_hdr_t, ext_bytes) must be 96");
_Static_assert(offsetof(keel_req_start_hdr_t, reserved) == 100, "offsetof(keel_req_start_hdr_t, reserved) must be 100");
_Static_assert(sizeof(keel_req_decision_hdr_t) == 32, "sizeof(keel_req_decision_hdr_t) must be 32");
_Static_assert(offsetof(keel_req_decision_hdr_t, stream_id) == 0, "offsetof(keel_req_decision_hdr_t, stream_id) must be 0");
_Static_assert(offsetof(keel_req_decision_hdr_t, accepted) == 8, "offsetof(keel_req_decision_hdr_t, accepted) must be 8");
_Static_assert(offsetof(keel_req_decision_hdr_t, error_domain) == 9, "offsetof(keel_req_decision_hdr_t, error_domain) must be 9");
_Static_assert(offsetof(keel_req_decision_hdr_t, error_scope) == 10, "offsetof(keel_req_decision_hdr_t, error_scope) must be 10");
_Static_assert(offsetof(keel_req_decision_hdr_t, retryable) == 11, "offsetof(keel_req_decision_hdr_t, retryable) must be 11");
_Static_assert(offsetof(keel_req_decision_hdr_t, mutation_status) == 12, "offsetof(keel_req_decision_hdr_t, mutation_status) must be 12");
_Static_assert(offsetof(keel_req_decision_hdr_t, reserved0) == 13, "offsetof(keel_req_decision_hdr_t, reserved0) must be 13");
_Static_assert(offsetof(keel_req_decision_hdr_t, error_code) == 16, "offsetof(keel_req_decision_hdr_t, error_code) must be 16");
_Static_assert(offsetof(keel_req_decision_hdr_t, detail_len) == 20, "offsetof(keel_req_decision_hdr_t, detail_len) must be 20");
_Static_assert(offsetof(keel_req_decision_hdr_t, ext_bytes) == 24, "offsetof(keel_req_decision_hdr_t, ext_bytes) must be 24");
_Static_assert(offsetof(keel_req_decision_hdr_t, reserved1) == 28, "offsetof(keel_req_decision_hdr_t, reserved1) must be 28");
_Static_assert(sizeof(keel_req_cancel_t) == 16, "sizeof(keel_req_cancel_t) must be 16");
_Static_assert(offsetof(keel_req_cancel_t, stream_id) == 0, "offsetof(keel_req_cancel_t, stream_id) must be 0");
_Static_assert(offsetof(keel_req_cancel_t, reason) == 8, "offsetof(keel_req_cancel_t, reason) must be 8");
_Static_assert(offsetof(keel_req_cancel_t, reserved) == 12, "offsetof(keel_req_cancel_t, reserved) must be 12");
_Static_assert(sizeof(keel_req_delta_hdr_t) == 48, "sizeof(keel_req_delta_hdr_t) must be 48");
_Static_assert(offsetof(keel_req_delta_hdr_t, stream_id) == 0, "offsetof(keel_req_delta_hdr_t, stream_id) must be 0");
_Static_assert(offsetof(keel_req_delta_hdr_t, sequence) == 8, "offsetof(keel_req_delta_hdr_t, sequence) must be 8");
_Static_assert(offsetof(keel_req_delta_hdr_t, prompt_progress) == 16, "offsetof(keel_req_delta_hdr_t, prompt_progress) must be 16");
_Static_assert(offsetof(keel_req_delta_hdr_t, first_index) == 24, "offsetof(keel_req_delta_hdr_t, first_index) must be 24");
_Static_assert(offsetof(keel_req_delta_hdr_t, token_count) == 28, "offsetof(keel_req_delta_hdr_t, token_count) must be 28");
_Static_assert(offsetof(keel_req_delta_hdr_t, score_count) == 32, "offsetof(keel_req_delta_hdr_t, score_count) must be 32");
_Static_assert(offsetof(keel_req_delta_hdr_t, cached_tokens) == 36, "offsetof(keel_req_delta_hdr_t, cached_tokens) must be 36");
_Static_assert(offsetof(keel_req_delta_hdr_t, ext_bytes) == 40, "offsetof(keel_req_delta_hdr_t, ext_bytes) must be 40");
_Static_assert(offsetof(keel_req_delta_hdr_t, reserved) == 44, "offsetof(keel_req_delta_hdr_t, reserved) must be 44");
_Static_assert(sizeof(keel_credit_t) == 24, "sizeof(keel_credit_t) must be 24");
_Static_assert(offsetof(keel_credit_t, stream_id) == 0, "offsetof(keel_credit_t, stream_id) must be 0");
_Static_assert(offsetof(keel_credit_t, cumulative_tokens) == 8, "offsetof(keel_credit_t, cumulative_tokens) must be 8");
_Static_assert(offsetof(keel_credit_t, cumulative_bytes) == 16, "offsetof(keel_credit_t, cumulative_bytes) must be 16");
_Static_assert(sizeof(keel_req_end_hdr_t) == 80, "sizeof(keel_req_end_hdr_t) must be 80");
_Static_assert(offsetof(keel_req_end_hdr_t, stream_id) == 0, "offsetof(keel_req_end_hdr_t, stream_id) must be 0");
_Static_assert(offsetof(keel_req_end_hdr_t, next_sequence) == 8, "offsetof(keel_req_end_hdr_t, next_sequence) must be 8");
_Static_assert(offsetof(keel_req_end_hdr_t, prompt_tokens) == 16, "offsetof(keel_req_end_hdr_t, prompt_tokens) must be 16");
_Static_assert(offsetof(keel_req_end_hdr_t, generated_tokens) == 24, "offsetof(keel_req_end_hdr_t, generated_tokens) must be 24");
_Static_assert(offsetof(keel_req_end_hdr_t, cached_tokens) == 32, "offsetof(keel_req_end_hdr_t, cached_tokens) must be 32");
_Static_assert(offsetof(keel_req_end_hdr_t, replayed_tokens) == 40, "offsetof(keel_req_end_hdr_t, replayed_tokens) must be 40");
_Static_assert(offsetof(keel_req_end_hdr_t, final_count) == 48, "offsetof(keel_req_end_hdr_t, final_count) must be 48");
_Static_assert(offsetof(keel_req_end_hdr_t, outcome) == 52, "offsetof(keel_req_end_hdr_t, outcome) must be 52");
_Static_assert(offsetof(keel_req_end_hdr_t, error_domain) == 53, "offsetof(keel_req_end_hdr_t, error_domain) must be 53");
_Static_assert(offsetof(keel_req_end_hdr_t, error_scope) == 54, "offsetof(keel_req_end_hdr_t, error_scope) must be 54");
_Static_assert(offsetof(keel_req_end_hdr_t, retryable) == 55, "offsetof(keel_req_end_hdr_t, retryable) must be 55");
_Static_assert(offsetof(keel_req_end_hdr_t, mutation_status) == 56, "offsetof(keel_req_end_hdr_t, mutation_status) must be 56");
_Static_assert(offsetof(keel_req_end_hdr_t, has_cut) == 57, "offsetof(keel_req_end_hdr_t, has_cut) must be 57");
_Static_assert(offsetof(keel_req_end_hdr_t, reserved0) == 58, "offsetof(keel_req_end_hdr_t, reserved0) must be 58");
_Static_assert(offsetof(keel_req_end_hdr_t, error_code) == 60, "offsetof(keel_req_end_hdr_t, error_code) must be 60");
_Static_assert(offsetof(keel_req_end_hdr_t, detail_len) == 64, "offsetof(keel_req_end_hdr_t, detail_len) must be 64");
_Static_assert(offsetof(keel_req_end_hdr_t, cut_bytes) == 68, "offsetof(keel_req_end_hdr_t, cut_bytes) must be 68");
_Static_assert(offsetof(keel_req_end_hdr_t, ext_bytes) == 72, "offsetof(keel_req_end_hdr_t, ext_bytes) must be 72");
_Static_assert(offsetof(keel_req_end_hdr_t, reserved1) == 76, "offsetof(keel_req_end_hdr_t, reserved1) must be 76");
_Static_assert(sizeof(keel_artifact_key_t) == 80, "sizeof(keel_artifact_key_t) must be 80");
_Static_assert(offsetof(keel_artifact_key_t, artifact_id) == 0, "offsetof(keel_artifact_key_t, artifact_id) must be 0");
_Static_assert(offsetof(keel_artifact_key_t, content_digest) == 16, "offsetof(keel_artifact_key_t, content_digest) must be 16");
_Static_assert(offsetof(keel_artifact_key_t, scope_digest) == 48, "offsetof(keel_artifact_key_t, scope_digest) must be 48");
_Static_assert(offsetof(keel_artifact_key_t, encoder_digest) == 64, "offsetof(keel_artifact_key_t, encoder_digest) must be 64");
_Static_assert(sizeof(keel_aux_submit_hdr_t) == 40, "sizeof(keel_aux_submit_hdr_t) must be 40");
_Static_assert(offsetof(keel_aux_submit_hdr_t, ticket) == 0, "offsetof(keel_aux_submit_hdr_t, ticket) must be 0");
_Static_assert(offsetof(keel_aux_submit_hdr_t, task_schema_id) == 8, "offsetof(keel_aux_submit_hdr_t, task_schema_id) must be 8");
_Static_assert(offsetof(keel_aux_submit_hdr_t, flags) == 10, "offsetof(keel_aux_submit_hdr_t, flags) must be 10");
_Static_assert(offsetof(keel_aux_submit_hdr_t, input_slice_count) == 12, "offsetof(keel_aux_submit_hdr_t, input_slice_count) must be 12");
_Static_assert(offsetof(keel_aux_submit_hdr_t, output_grant_count) == 16, "offsetof(keel_aux_submit_hdr_t, output_grant_count) must be 16");
_Static_assert(offsetof(keel_aux_submit_hdr_t, artifact_key_count) == 20, "offsetof(keel_aux_submit_hdr_t, artifact_key_count) must be 20");
_Static_assert(offsetof(keel_aux_submit_hdr_t, dependency_count) == 24, "offsetof(keel_aux_submit_hdr_t, dependency_count) must be 24");
_Static_assert(offsetof(keel_aux_submit_hdr_t, metadata_bytes) == 28, "offsetof(keel_aux_submit_hdr_t, metadata_bytes) must be 28");
_Static_assert(offsetof(keel_aux_submit_hdr_t, ext_bytes) == 32, "offsetof(keel_aux_submit_hdr_t, ext_bytes) must be 32");
_Static_assert(offsetof(keel_aux_submit_hdr_t, reserved) == 36, "offsetof(keel_aux_submit_hdr_t, reserved) must be 36");
_Static_assert(sizeof(keel_aux_item_result_t) == 40, "sizeof(keel_aux_item_result_t) must be 40");
_Static_assert(offsetof(keel_aux_item_result_t, artifact_id) == 0, "offsetof(keel_aux_item_result_t, artifact_id) must be 0");
_Static_assert(offsetof(keel_aux_item_result_t, status) == 16, "offsetof(keel_aux_item_result_t, status) must be 16");
_Static_assert(offsetof(keel_aux_item_result_t, flags) == 17, "offsetof(keel_aux_item_result_t, flags) must be 17");
_Static_assert(offsetof(keel_aux_item_result_t, reserved0) == 18, "offsetof(keel_aux_item_result_t, reserved0) must be 18");
_Static_assert(offsetof(keel_aux_item_result_t, fault_code) == 20, "offsetof(keel_aux_item_result_t, fault_code) must be 20");
_Static_assert(offsetof(keel_aux_item_result_t, valid_offset) == 24, "offsetof(keel_aux_item_result_t, valid_offset) must be 24");
_Static_assert(offsetof(keel_aux_item_result_t, valid_bytes) == 32, "offsetof(keel_aux_item_result_t, valid_bytes) must be 32");
_Static_assert(sizeof(keel_aux_done_hdr_t) == 24, "sizeof(keel_aux_done_hdr_t) must be 24");
_Static_assert(offsetof(keel_aux_done_hdr_t, ticket) == 0, "offsetof(keel_aux_done_hdr_t, ticket) must be 0");
_Static_assert(offsetof(keel_aux_done_hdr_t, item_count) == 8, "offsetof(keel_aux_done_hdr_t, item_count) must be 8");
_Static_assert(offsetof(keel_aux_done_hdr_t, flags) == 12, "offsetof(keel_aux_done_hdr_t, flags) must be 12");
_Static_assert(offsetof(keel_aux_done_hdr_t, ext_bytes) == 16, "offsetof(keel_aux_done_hdr_t, ext_bytes) must be 16");
_Static_assert(offsetof(keel_aux_done_hdr_t, reserved) == 20, "offsetof(keel_aux_done_hdr_t, reserved) must be 20");
_Static_assert(sizeof(keel_transfer_range_t) == 56, "sizeof(keel_transfer_range_t) must be 56");
_Static_assert(offsetof(keel_transfer_range_t, kind) == 0, "offsetof(keel_transfer_range_t, kind) must be 0");
_Static_assert(offsetof(keel_transfer_range_t, part_id) == 2, "offsetof(keel_transfer_range_t, part_id) must be 2");
_Static_assert(offsetof(keel_transfer_range_t, src_rank) == 4, "offsetof(keel_transfer_range_t, src_rank) must be 4");
_Static_assert(offsetof(keel_transfer_range_t, dst_rank) == 8, "offsetof(keel_transfer_range_t, dst_rank) must be 8");
_Static_assert(offsetof(keel_transfer_range_t, src_region_gen) == 12, "offsetof(keel_transfer_range_t, src_region_gen) must be 12");
_Static_assert(offsetof(keel_transfer_range_t, dst_region_gen) == 16, "offsetof(keel_transfer_range_t, dst_region_gen) must be 16");
_Static_assert(offsetof(keel_transfer_range_t, reserved) == 20, "offsetof(keel_transfer_range_t, reserved) must be 20");
_Static_assert(offsetof(keel_transfer_range_t, logical_start) == 24, "offsetof(keel_transfer_range_t, logical_start) must be 24");
_Static_assert(offsetof(keel_transfer_range_t, logical_len) == 32, "offsetof(keel_transfer_range_t, logical_len) must be 32");
_Static_assert(offsetof(keel_transfer_range_t, byte_offset) == 40, "offsetof(keel_transfer_range_t, byte_offset) must be 40");
_Static_assert(offsetof(keel_transfer_range_t, byte_len) == 48, "offsetof(keel_transfer_range_t, byte_len) must be 48");
_Static_assert(sizeof(keel_transfer_cmd_hdr_t) == 88, "sizeof(keel_transfer_cmd_hdr_t) must be 88");
_Static_assert(offsetof(keel_transfer_cmd_hdr_t, ticket) == 0, "offsetof(keel_transfer_cmd_hdr_t, ticket) must be 0");
_Static_assert(offsetof(keel_transfer_cmd_hdr_t, transfer_id) == 8, "offsetof(keel_transfer_cmd_hdr_t, transfer_id) must be 8");
_Static_assert(offsetof(keel_transfer_cmd_hdr_t, op) == 16, "offsetof(keel_transfer_cmd_hdr_t, op) must be 16");
_Static_assert(offsetof(keel_transfer_cmd_hdr_t, has_manifest) == 17, "offsetof(keel_transfer_cmd_hdr_t, has_manifest) must be 17");
_Static_assert(offsetof(keel_transfer_cmd_hdr_t, reserved0) == 18, "offsetof(keel_transfer_cmd_hdr_t, reserved0) must be 18");
_Static_assert(offsetof(keel_transfer_cmd_hdr_t, src_grant_gen) == 20, "offsetof(keel_transfer_cmd_hdr_t, src_grant_gen) must be 20");
_Static_assert(offsetof(keel_transfer_cmd_hdr_t, dst_grant_gen) == 24, "offsetof(keel_transfer_cmd_hdr_t, dst_grant_gen) must be 24");
_Static_assert(offsetof(keel_transfer_cmd_hdr_t, flags) == 28, "offsetof(keel_transfer_cmd_hdr_t, flags) must be 28");
_Static_assert(offsetof(keel_transfer_cmd_hdr_t, manifest_digest) == 32, "offsetof(keel_transfer_cmd_hdr_t, manifest_digest) must be 32");
_Static_assert(offsetof(keel_transfer_cmd_hdr_t, stream_id) == 64, "offsetof(keel_transfer_cmd_hdr_t, stream_id) must be 64");
_Static_assert(offsetof(keel_transfer_cmd_hdr_t, range_count) == 72, "offsetof(keel_transfer_cmd_hdr_t, range_count) must be 72");
_Static_assert(offsetof(keel_transfer_cmd_hdr_t, opaque_handle_bytes) == 76, "offsetof(keel_transfer_cmd_hdr_t, opaque_handle_bytes) must be 76");
_Static_assert(offsetof(keel_transfer_cmd_hdr_t, ext_bytes) == 80, "offsetof(keel_transfer_cmd_hdr_t, ext_bytes) must be 80");
_Static_assert(offsetof(keel_transfer_cmd_hdr_t, reserved1) == 84, "offsetof(keel_transfer_cmd_hdr_t, reserved1) must be 84");
_Static_assert(sizeof(keel_transfer_result_hdr_t) == 88, "sizeof(keel_transfer_result_hdr_t) must be 88");
_Static_assert(offsetof(keel_transfer_result_hdr_t, ticket) == 0, "offsetof(keel_transfer_result_hdr_t, ticket) must be 0");
_Static_assert(offsetof(keel_transfer_result_hdr_t, transfer_id) == 8, "offsetof(keel_transfer_result_hdr_t, transfer_id) must be 8");
_Static_assert(offsetof(keel_transfer_result_hdr_t, op) == 16, "offsetof(keel_transfer_result_hdr_t, op) must be 16");
_Static_assert(offsetof(keel_transfer_result_hdr_t, status) == 17, "offsetof(keel_transfer_result_hdr_t, status) must be 17");
_Static_assert(offsetof(keel_transfer_result_hdr_t, error_domain) == 18, "offsetof(keel_transfer_result_hdr_t, error_domain) must be 18");
_Static_assert(offsetof(keel_transfer_result_hdr_t, error_scope) == 19, "offsetof(keel_transfer_result_hdr_t, error_scope) must be 19");
_Static_assert(offsetof(keel_transfer_result_hdr_t, retryable) == 20, "offsetof(keel_transfer_result_hdr_t, retryable) must be 20");
_Static_assert(offsetof(keel_transfer_result_hdr_t, mutation_status) == 21, "offsetof(keel_transfer_result_hdr_t, mutation_status) must be 21");
_Static_assert(offsetof(keel_transfer_result_hdr_t, reserved0) == 22, "offsetof(keel_transfer_result_hdr_t, reserved0) must be 22");
_Static_assert(offsetof(keel_transfer_result_hdr_t, error_code) == 24, "offsetof(keel_transfer_result_hdr_t, error_code) must be 24");
_Static_assert(offsetof(keel_transfer_result_hdr_t, grant_gen) == 28, "offsetof(keel_transfer_result_hdr_t, grant_gen) must be 28");
_Static_assert(offsetof(keel_transfer_result_hdr_t, manifest_digest) == 32, "offsetof(keel_transfer_result_hdr_t, manifest_digest) must be 32");
_Static_assert(offsetof(keel_transfer_result_hdr_t, bytes_transferred) == 64, "offsetof(keel_transfer_result_hdr_t, bytes_transferred) must be 64");
_Static_assert(offsetof(keel_transfer_result_hdr_t, opaque_handle_bytes) == 72, "offsetof(keel_transfer_result_hdr_t, opaque_handle_bytes) must be 72");
_Static_assert(offsetof(keel_transfer_result_hdr_t, detail_len) == 76, "offsetof(keel_transfer_result_hdr_t, detail_len) must be 76");
_Static_assert(offsetof(keel_transfer_result_hdr_t, ext_bytes) == 80, "offsetof(keel_transfer_result_hdr_t, ext_bytes) must be 80");
_Static_assert(offsetof(keel_transfer_result_hdr_t, reserved1) == 84, "offsetof(keel_transfer_result_hdr_t, reserved1) must be 84");
_Static_assert(sizeof(keel_cache_sync_hdr_t) == 32, "sizeof(keel_cache_sync_hdr_t) must be 32");
_Static_assert(offsetof(keel_cache_sync_hdr_t, feed_incarnation) == 0, "offsetof(keel_cache_sync_hdr_t, feed_incarnation) must be 0");
_Static_assert(offsetof(keel_cache_sync_hdr_t, after_sequence) == 8, "offsetof(keel_cache_sync_hdr_t, after_sequence) must be 8");
_Static_assert(offsetof(keel_cache_sync_hdr_t, op) == 16, "offsetof(keel_cache_sync_hdr_t, op) must be 16");
_Static_assert(offsetof(keel_cache_sync_hdr_t, reserved0) == 17, "offsetof(keel_cache_sync_hdr_t, reserved0) must be 17");
_Static_assert(offsetof(keel_cache_sync_hdr_t, scope_len) == 20, "offsetof(keel_cache_sync_hdr_t, scope_len) must be 20");
_Static_assert(offsetof(keel_cache_sync_hdr_t, ext_bytes) == 24, "offsetof(keel_cache_sync_hdr_t, ext_bytes) must be 24");
_Static_assert(offsetof(keel_cache_sync_hdr_t, reserved1) == 28, "offsetof(keel_cache_sync_hdr_t, reserved1) must be 28");
_Static_assert(sizeof(keel_cache_event_hdr_t) == 80, "sizeof(keel_cache_event_hdr_t) must be 80");
_Static_assert(offsetof(keel_cache_event_hdr_t, feed_incarnation) == 0, "offsetof(keel_cache_event_hdr_t, feed_incarnation) must be 0");
_Static_assert(offsetof(keel_cache_event_hdr_t, sequence) == 8, "offsetof(keel_cache_event_hdr_t, sequence) must be 8");
_Static_assert(offsetof(keel_cache_event_hdr_t, event_kind) == 16, "offsetof(keel_cache_event_hdr_t, event_kind) must be 16");
_Static_assert(offsetof(keel_cache_event_hdr_t, medium) == 17, "offsetof(keel_cache_event_hdr_t, medium) must be 17");
_Static_assert(offsetof(keel_cache_event_hdr_t, flags) == 18, "offsetof(keel_cache_event_hdr_t, flags) must be 18");
_Static_assert(offsetof(keel_cache_event_hdr_t, group_id) == 20, "offsetof(keel_cache_event_hdr_t, group_id) must be 20");
_Static_assert(offsetof(keel_cache_event_hdr_t, depth) == 24, "offsetof(keel_cache_event_hdr_t, depth) must be 24");
_Static_assert(offsetof(keel_cache_event_hdr_t, block_key_count) == 28, "offsetof(keel_cache_event_hdr_t, block_key_count) must be 28");
_Static_assert(offsetof(keel_cache_event_hdr_t, parent_key) == 32, "offsetof(keel_cache_event_hdr_t, parent_key) must be 32");
_Static_assert(offsetof(keel_cache_event_hdr_t, scope_len) == 64, "offsetof(keel_cache_event_hdr_t, scope_len) must be 64");
_Static_assert(offsetof(keel_cache_event_hdr_t, key_space_len) == 68, "offsetof(keel_cache_event_hdr_t, key_space_len) must be 68");
_Static_assert(offsetof(keel_cache_event_hdr_t, ext_bytes) == 72, "offsetof(keel_cache_event_hdr_t, ext_bytes) must be 72");
_Static_assert(offsetof(keel_cache_event_hdr_t, reserved) == 76, "offsetof(keel_cache_event_hdr_t, reserved) must be 76");
_Static_assert(sizeof(keel_aux_cancel_t) == 16, "sizeof(keel_aux_cancel_t) must be 16");
_Static_assert(offsetof(keel_aux_cancel_t, ticket) == 0, "offsetof(keel_aux_cancel_t, ticket) must be 0");
_Static_assert(offsetof(keel_aux_cancel_t, reason) == 8, "offsetof(keel_aux_cancel_t, reason) must be 8");
_Static_assert(offsetof(keel_aux_cancel_t, reserved) == 12, "offsetof(keel_aux_cancel_t, reserved) must be 12");
_Static_assert(sizeof(keel_pressure_hdr_t) == 72, "sizeof(keel_pressure_hdr_t) must be 72");
_Static_assert(offsetof(keel_pressure_hdr_t, incarnation) == 0, "offsetof(keel_pressure_hdr_t, incarnation) must be 0");
_Static_assert(offsetof(keel_pressure_hdr_t, sequence) == 8, "offsetof(keel_pressure_hdr_t, sequence) must be 8");
_Static_assert(offsetof(keel_pressure_hdr_t, interval_ms) == 16, "offsetof(keel_pressure_hdr_t, interval_ms) must be 16");
_Static_assert(offsetof(keel_pressure_hdr_t, active_requests) == 20, "offsetof(keel_pressure_hdr_t, active_requests) must be 20");
_Static_assert(offsetof(keel_pressure_hdr_t, queued_requests) == 24, "offsetof(keel_pressure_hdr_t, queued_requests) must be 24");
_Static_assert(offsetof(keel_pressure_hdr_t, throttle_state) == 28, "offsetof(keel_pressure_hdr_t, throttle_state) must be 28");
_Static_assert(offsetof(keel_pressure_hdr_t, flags) == 29, "offsetof(keel_pressure_hdr_t, flags) must be 29");
_Static_assert(offsetof(keel_pressure_hdr_t, reserved0) == 30, "offsetof(keel_pressure_hdr_t, reserved0) must be 30");
_Static_assert(offsetof(keel_pressure_hdr_t, queued_tokens) == 32, "offsetof(keel_pressure_hdr_t, queued_tokens) must be 32");
_Static_assert(offsetof(keel_pressure_hdr_t, active_tokens) == 40, "offsetof(keel_pressure_hdr_t, active_tokens) must be 40");
_Static_assert(offsetof(keel_pressure_hdr_t, free_blocks) == 48, "offsetof(keel_pressure_hdr_t, free_blocks) must be 48");
_Static_assert(offsetof(keel_pressure_hdr_t, free_bytes) == 56, "offsetof(keel_pressure_hdr_t, free_bytes) must be 56");
_Static_assert(offsetof(keel_pressure_hdr_t, ext_bytes) == 64, "offsetof(keel_pressure_hdr_t, ext_bytes) must be 64");
_Static_assert(offsetof(keel_pressure_hdr_t, reserved1) == 68, "offsetof(keel_pressure_hdr_t, reserved1) must be 68");
_Static_assert(sizeof(keel_std_penalties_t) == 16, "sizeof(keel_std_penalties_t) must be 16");
_Static_assert(offsetof(keel_std_penalties_t, repetition_penalty) == 0, "offsetof(keel_std_penalties_t, repetition_penalty) must be 0");
_Static_assert(offsetof(keel_std_penalties_t, presence_penalty) == 4, "offsetof(keel_std_penalties_t, presence_penalty) must be 4");
_Static_assert(offsetof(keel_std_penalties_t, frequency_penalty) == 8, "offsetof(keel_std_penalties_t, frequency_penalty) must be 8");
_Static_assert(offsetof(keel_std_penalties_t, history_scope) == 12, "offsetof(keel_std_penalties_t, history_scope) must be 12");
_Static_assert(offsetof(keel_std_penalties_t, reserved) == 13, "offsetof(keel_std_penalties_t, reserved) must be 13");
_Static_assert(sizeof(keel_std_min_p_t) == 8, "sizeof(keel_std_min_p_t) must be 8");
_Static_assert(offsetof(keel_std_min_p_t, min_p) == 0, "offsetof(keel_std_min_p_t, min_p) must be 0");
_Static_assert(offsetof(keel_std_min_p_t, reserved) == 4, "offsetof(keel_std_min_p_t, reserved) must be 4");
_Static_assert(sizeof(keel_std_token_filter_hdr_t) == 8, "sizeof(keel_std_token_filter_hdr_t) must be 8");
_Static_assert(offsetof(keel_std_token_filter_hdr_t, banned_count) == 0, "offsetof(keel_std_token_filter_hdr_t, banned_count) must be 0");
_Static_assert(offsetof(keel_std_token_filter_hdr_t, bias_count) == 4, "offsetof(keel_std_token_filter_hdr_t, bias_count) must be 4");
_Static_assert(sizeof(keel_custom_constraint_t) == 40, "sizeof(keel_custom_constraint_t) must be 40");
_Static_assert(offsetof(keel_custom_constraint_t, format_id) == 0, "offsetof(keel_custom_constraint_t, format_id) must be 0");
_Static_assert(offsetof(keel_custom_constraint_t, max_bytes) == 4, "offsetof(keel_custom_constraint_t, max_bytes) must be 4");
_Static_assert(offsetof(keel_custom_constraint_t, schema_digest) == 8, "offsetof(keel_custom_constraint_t, schema_digest) must be 8");
_Static_assert(sizeof(keel_std_constraint_hdr_t) == 32, "sizeof(keel_std_constraint_hdr_t) must be 32");
_Static_assert(offsetof(keel_std_constraint_hdr_t, format) == 0, "offsetof(keel_std_constraint_hdr_t, format) must be 0");
_Static_assert(offsetof(keel_std_constraint_hdr_t, activation) == 1, "offsetof(keel_std_constraint_hdr_t, activation) must be 1");
_Static_assert(offsetof(keel_std_constraint_hdr_t, fallback_format) == 2, "offsetof(keel_std_constraint_hdr_t, fallback_format) must be 2");
_Static_assert(offsetof(keel_std_constraint_hdr_t, trigger_count) == 3, "offsetof(keel_std_constraint_hdr_t, trigger_count) must be 3");
_Static_assert(offsetof(keel_std_constraint_hdr_t, bound_token_id) == 4, "offsetof(keel_std_constraint_hdr_t, bound_token_id) must be 4");
_Static_assert(offsetof(keel_std_constraint_hdr_t, payload_len) == 8, "offsetof(keel_std_constraint_hdr_t, payload_len) must be 8");
_Static_assert(offsetof(keel_std_constraint_hdr_t, fallback_len) == 12, "offsetof(keel_std_constraint_hdr_t, fallback_len) must be 12");
_Static_assert(offsetof(keel_std_constraint_hdr_t, digest) == 16, "offsetof(keel_std_constraint_hdr_t, digest) must be 16");
_Static_assert(sizeof(keel_std_control_gate_edge_t) == 4, "sizeof(keel_std_control_gate_edge_t) must be 4");
_Static_assert(offsetof(keel_std_control_gate_edge_t, from_state) == 0, "offsetof(keel_std_control_gate_edge_t, from_state) must be 0");
_Static_assert(offsetof(keel_std_control_gate_edge_t, token_idx) == 1, "offsetof(keel_std_control_gate_edge_t, token_idx) must be 1");
_Static_assert(offsetof(keel_std_control_gate_edge_t, to_state) == 2, "offsetof(keel_std_control_gate_edge_t, to_state) must be 2");
_Static_assert(offsetof(keel_std_control_gate_edge_t, reserved) == 3, "offsetof(keel_std_control_gate_edge_t, reserved) must be 3");
_Static_assert(sizeof(keel_std_control_gate_hdr_t) == 8, "sizeof(keel_std_control_gate_hdr_t) must be 8");
_Static_assert(offsetof(keel_std_control_gate_hdr_t, initial_state) == 0, "offsetof(keel_std_control_gate_hdr_t, initial_state) must be 0");
_Static_assert(offsetof(keel_std_control_gate_hdr_t, state_count) == 1, "offsetof(keel_std_control_gate_hdr_t, state_count) must be 1");
_Static_assert(offsetof(keel_std_control_gate_hdr_t, token_count) == 2, "offsetof(keel_std_control_gate_hdr_t, token_count) must be 2");
_Static_assert(offsetof(keel_std_control_gate_hdr_t, transition_count) == 3, "offsetof(keel_std_control_gate_hdr_t, transition_count) must be 3");
_Static_assert(offsetof(keel_std_control_gate_hdr_t, reserved) == 4, "offsetof(keel_std_control_gate_hdr_t, reserved) must be 4");
_Static_assert(sizeof(keel_std_scores_req_t) == 8, "sizeof(keel_std_scores_req_t) must be 8");
_Static_assert(offsetof(keel_std_scores_req_t, top_count) == 0, "offsetof(keel_std_scores_req_t, top_count) must be 0");
_Static_assert(offsetof(keel_std_scores_req_t, semantics) == 2, "offsetof(keel_std_scores_req_t, semantics) must be 2");
_Static_assert(offsetof(keel_std_scores_req_t, flags) == 3, "offsetof(keel_std_scores_req_t, flags) must be 3");
_Static_assert(offsetof(keel_std_scores_req_t, reserved) == 4, "offsetof(keel_std_scores_req_t, reserved) must be 4");
_Static_assert(sizeof(keel_std_scores_res_hdr_t) == 8, "sizeof(keel_std_scores_res_hdr_t) must be 8");
_Static_assert(offsetof(keel_std_scores_res_hdr_t, top_count) == 0, "offsetof(keel_std_scores_res_hdr_t, top_count) must be 0");
_Static_assert(offsetof(keel_std_scores_res_hdr_t, semantics) == 2, "offsetof(keel_std_scores_res_hdr_t, semantics) must be 2");
_Static_assert(offsetof(keel_std_scores_res_hdr_t, reserved) == 3, "offsetof(keel_std_scores_res_hdr_t, reserved) must be 3");
_Static_assert(offsetof(keel_std_scores_res_hdr_t, entry_count) == 4, "offsetof(keel_std_scores_res_hdr_t, entry_count) must be 4");
_Static_assert(sizeof(keel_std_gen_state_t) == 40, "sizeof(keel_std_gen_state_t) must be 40");
_Static_assert(offsetof(keel_std_gen_state_t, prompt_len) == 0, "offsetof(keel_std_gen_state_t, prompt_len) must be 0");
_Static_assert(offsetof(keel_std_gen_state_t, generated_g) == 8, "offsetof(keel_std_gen_state_t, generated_g) must be 8");
_Static_assert(offsetof(keel_std_gen_state_t, original_budget) == 12, "offsetof(keel_std_gen_state_t, original_budget) must be 12");
_Static_assert(offsetof(keel_std_gen_state_t, rng_seed) == 16, "offsetof(keel_std_gen_state_t, rng_seed) must be 16");
_Static_assert(offsetof(keel_std_gen_state_t, rng_state) == 24, "offsetof(keel_std_gen_state_t, rng_state) must be 24");
_Static_assert(offsetof(keel_std_gen_state_t, flags) == 32, "offsetof(keel_std_gen_state_t, flags) must be 32");
_Static_assert(offsetof(keel_std_gen_state_t, reserved) == 36, "offsetof(keel_std_gen_state_t, reserved) must be 36");
_Static_assert(sizeof(keel_std_artifact_span_hdr_t) == 8, "sizeof(keel_std_artifact_span_hdr_t) must be 8");
_Static_assert(offsetof(keel_std_artifact_span_hdr_t, span_count) == 0, "offsetof(keel_std_artifact_span_hdr_t, span_count) must be 0");
_Static_assert(offsetof(keel_std_artifact_span_hdr_t, reserved) == 4, "offsetof(keel_std_artifact_span_hdr_t, reserved) must be 4");
_Static_assert(sizeof(keel_std_write_receipt_hdr_t) == 8, "sizeof(keel_std_write_receipt_hdr_t) must be 8");
_Static_assert(offsetof(keel_std_write_receipt_hdr_t, receipt_count) == 0, "offsetof(keel_std_write_receipt_hdr_t, receipt_count) must be 0");
_Static_assert(offsetof(keel_std_write_receipt_hdr_t, reserved) == 4, "offsetof(keel_std_write_receipt_hdr_t, reserved) must be 4");
#endif

#ifdef __cplusplus
}
#endif

#endif /* KEEL_ENGINE_IPC_H */
