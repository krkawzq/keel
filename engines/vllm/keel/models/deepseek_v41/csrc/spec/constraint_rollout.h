#pragma once

// GPU-native constraint transducer rollout for DeepSeek-V4.1 speculative Verify
// and Decode. Advances per-request CSR plans with optional bounded-context stack
// transforms across draft tokens on device, materializes sharded allow masks,
// propagates global singleton forced-token hints, and tracks whether any rolled-out
// row remains unforced. CUDA-Graph safe, zero host sync.

#include <cuda_runtime.h>
#include <stdint.h>

#if defined(__GNUC__) || defined(__clang__)
#define KEEL_CONSTRAINT_EXPORT __attribute__((visibility("default")))
#else
#define KEEL_CONSTRAINT_EXPORT
#endif

#ifdef __cplusplus
extern "C" {
#endif

// Field indices for each row of `requests` (int64_t[batch, 12]).
enum KeelConstraintRequestField {
    KEEL_CONSTRAINT_REQ_MASKS_PTR = 0,          // const int32_t* [M, global_mask_words]; 0 => skip request
    KEEL_CONSTRAINT_REQ_MASK_IDS_PTR = 1,       // const int32_t* [S]
    KEEL_CONSTRAINT_REQ_OFFSETS_PTR = 2,        // const int32_t* [S + 1]
    KEEL_CONSTRAINT_REQ_TOKENS_PTR = 3,         // const int32_t* [E] sorted ascending per row
    KEEL_CONSTRAINT_REQ_TARGETS_PTR = 4,        // const int32_t* [E] next base state (-1 = invalid)
    KEEL_CONSTRAINT_REQ_DEFAULTS_PTR = 5,       // const int32_t* [S] fallback base state (-1 = invalid)
    KEEL_CONSTRAINT_REQ_EFFECTS_PTR = 6,        // const int32_t* [E] nullable stack effect
    KEEL_CONSTRAINT_REQ_CONTEXTS_PTR = 7,       // const int32_t* [S] nullable context bitmask
    KEEL_CONSTRAINT_REQ_INITIAL_STATE = 8,      // int64 holding int32 current base state
    KEEL_CONSTRAINT_REQ_INITIAL_STACK = 9,      // int64 holding low 64 bits of stack (2b/frame or 64-bit seen bitmap)
    KEEL_CONSTRAINT_REQ_TOTAL_STATES = 10,      // int64 total states S
    KEEL_CONSTRAINT_REQ_GLOBAL_MASK_WORDS = 11, // int64: low 31b = ceil(V / 32), high 32b = optional bitmap ext int32 offset from masks_ptr
    KEEL_CONSTRAINT_REQ_STRIDE = 12,
};

// Roll out up to `batch` independent constraint plans across speculative draft
// tokens, copy sharded allow bitmasks into `out_masks`, and write global
// singleton forced-token hints into `out_forced`.
//
// All pointer parameters address device memory:
//   requests      : [batch, 12] int64 POD descriptors. If masks_ptr == 0, the
//                   request is skipped without touching any outputs or
//                   `any_unforced` (preserves CPU-handled rows and ignores
//                   padded request slots).
//   spans         : [batch, 3] int32 (row_begin, row_count, first_position),
//                   binary-compatible with deepseek_v41::context::QuerySpan.
//   drafts        : [batch, draft_stride] int32 global token IDs excluding anchor
//                   (first row_count - 1 tokens per request). Nullable when all
//                   active spans have row_count <= 1.
//   out_masks     : [row_cap, local_words] int32 sharded allow bitmasks (1=allow).
//   out_active    : [row_cap] uint8 (1 for valid row, 0 after rejected/terminal).
//   out_forced    : [row_cap] int32 global unique allowed token ID when hinted,
//                   or -1 when non-singleton, invalid, or unhinted; nullable.
//   row_cap       : row capacity of output buffers.
//   shard_begin   : starting global token (bit) index of this rank's shard
//                   (e.g., 0 for TP1/unsharded, rank * local_width for TP).
//                   Multiples of 32 take the vectorized word-copy fast path;
//                   non-multiples use funnel-shift bit extraction.
//   local_words   : number of int32 words per row in `out_masks`.
//   forced_tables : nullable [batch] int64 device array of `const int32_t*`
//                   per-mask forced-token tables (`mask_forced[mask_id]` gives
//                   the global unique allowed token ID or -1; 0 disables hints
//                   for that request). Identical across all TP ranks.
//   any_unforced  : nullable device int32 scalar.
//                   When `live_rows == nullptr`: initialized to
//                   0 or 1 by the caller prior to launch, and atomically set
//                   to 1 if any in-bounds row of a non-skipped request is
//                   non-singleton, unhinted, or invalid (never cleared to 0).
//                   When `live_rows != nullptr` (exact live-row mode): written
//                   with the exact flag across live rows `[0, eff_rows)` where
//                   `eff_rows = clamp(*live_rows, 0, row_cap)`, covering both
//                   previously staged host/plain rows and device-rolled-out
//                   rows while ignoring padding `[eff_rows, row_cap)`. Set to
//                   0 iff `eff_rows > 0`, `out_forced != nullptr`, and every
//                   live row has `out_forced[r] >= 0` (and `out_active[r] != 0`
//                   when `out_active != nullptr`); otherwise set to 1.
//   stream        : CUDA stream.
//   live_rows     : optional (nullable) device int32 scalar giving the active
//                   row count for this wave (clamped to `[0, row_cap]`). When
//                   non-null, device rollout clips writes to `[0, eff_rows)`
//                   and, if `any_unforced != nullptr`, launches a small 1-CTA
//                   reduction kernel in `stream` to compute the exact
//                   `any_unforced` flag across live rows only. Pass `nullptr`
//                   to accumulate flags only for device descriptors.
//
// Returns cudaSuccess (0) on success, or a cudaError_t code on launch/arg error.
KEEL_CONSTRAINT_EXPORT int keel_constraint_rollout(
    const int64_t* requests,
    int batch,
    const int32_t* spans,
    const int32_t* drafts,
    int draft_stride,
    int32_t* out_masks,
    uint8_t* out_active,
    int32_t* out_forced,
    int row_cap,
    int shard_begin,
    int local_words,
    const int64_t* forced_tables,
    int32_t* any_unforced,
    cudaStream_t stream,
    const int32_t* live_rows
);

// Advance each active Device Plan request's (state, stack) on GPU across the
// Verify-accepted prefix `drafts[req, 0..a-1]` plus `next_tokens[req]`, writing
// the post-Verify (state, stack) into per-slot workspace arrays indexed by
// `req_slot_ids[req]`. CUDA-Graph safe, zero host sync.
KEEL_CONSTRAINT_EXPORT int keel_constraint_advance_verify(
    const int64_t* requests,
    int batch,
    const int32_t* device_req_count,
    const int32_t* req_slot_ids,
    const int32_t* drafts,
    int draft_stride,
    const int32_t* accepted_counts,
    const int32_t* next_tokens,
    int64_t* out_slot_states,
    int64_t* out_slot_stacks,
    int max_seqs,
    int32_t eos_token_id,
    cudaStream_t stream
);

// When `*use_workspace_flag != 0`, patch each live Device Plan row's
// `(INITIAL_STATE, INITIAL_STACK)` in `requests` from per-slot workspace state
// produced by the immediately preceding overlapped Verify(t). CUDA-Graph safe.
KEEL_CONSTRAINT_EXPORT int keel_constraint_gather_draft_state(
    int64_t* requests,
    int batch,
    const int32_t* device_req_count,
    const int32_t* req_slot_ids,
    const int32_t* use_workspace_flag,
    const int64_t* slot_states,
    const int64_t* slot_stacks,
    int max_seqs,
    cudaStream_t stream
);

#ifdef __cplusplus
}  // extern "C"
#endif
