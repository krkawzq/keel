#pragma once

// SM90a HX distributed filtered sampling, local-shard logits preprocessing,
// HX greedy argmax merge / verify, sharded logprob, and MTP/Verify workspace helpers.

#include "sample.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace deepseek_v41::kernels::sm90a::sample {

// Per-row local-shard preprocessing: banned tokens, grammar bitmask, and
// GPU-resident repetition / presence / frequency penalties.
struct LogitsPreprocessParams {
    float* logits = nullptr;                        // [row_capacity, W] FP32 in-place
    std::size_t row_stride = 0;
    std::int32_t vocab_begin = 0;
    std::int32_t width = 0;                         // multiple of 4
    const std::uint32_t* row_count = nullptr;       // device scalar <= row_capacity
    std::uint32_t row_capacity = 0;
    const std::uint32_t* row_requests = nullptr;    // optional [row_capacity] -> req b
    std::uint32_t request_capacity = 0;             // minimum request capacity across active request-indexed arrays
    const QuerySpan* query_spans = nullptr;         // optional [req_cap] for Verify extra drafts
    std::uint32_t query_spans_capacity = 0;         // req_cap when query_spans != nullptr
    RowView<const TokenId> draft_tokens;            // optional [req_cap, max_spec]

    // Optional banned tokens: [req_cap, max_banned] int32, -1 padded.
    const std::int32_t* banned_tokens = nullptr;
    std::int32_t max_banned = 0;
    const std::int32_t* device_banned_count = nullptr;  // optional [1] active local banned width <= max_banned
    float banned_fill_value = -1e38f;                   // set to -inf or -1e9f by caller

    // Optional grammar bitmask: [row_or_req_cap, bitmask_stride_words] int32 (1=keep, 0=mask).
    const std::int32_t* grammar_bitmask = nullptr;
    std::int32_t bitmask_stride_words = 0;
    bool bitmask_is_sharded = false;
    bool bitmask_per_row = false;
    const std::uint8_t* grammar_active = nullptr;   // optional [row_or_req_cap]

    // Optional per-request penalties: [req_cap] FP32.
    const float* repetition_penalties = nullptr;
    const float* presence_penalties = nullptr;
    const float* frequency_penalties = nullptr;

    // Optional GPU-resident prompt token bitmask [req_cap, prompt_bitmask_stride_words] int32.
    const std::int32_t* prompt_bitmask = nullptr;
    std::int32_t prompt_bitmask_stride_words = 0;
    bool prompt_bitmask_is_sharded = false;

    // Optional GPU-resident local-shard generated token counts [req_cap, W] int32.
    const std::int32_t* gen_counts = nullptr;
    std::size_t gen_counts_stride = 0;
};

// Sharded Decode / Prefill sampling with per-row temperature, top_k, top_p, min_p via HX.
struct SampleRowsFilteredParams {
    LogitsShard logits;
    const std::uint32_t* row_count = nullptr;       // device scalar <= row_capacity
    std::uint32_t row_capacity = 0;
    const std::uint32_t* row_requests = nullptr;    // optional [row_capacity]
    const std::uint32_t* positions = nullptr;       // optional [req_cap]
    const float* temperatures = nullptr;            // optional [req_cap]; null -> greedy
    const std::int32_t* top_k = nullptr;            // optional [req_cap]; <=0 -> disabled
    const float* top_p = nullptr;                   // optional [req_cap]; <=0 or >=1 -> disabled
    const float* min_p = nullptr;                   // optional [req_cap]; <=0 or >=1 -> disabled
    const std::uint64_t* rng_seeds = nullptr;       // optional [req_cap]
    const std::uint64_t* rng_counters = nullptr;    // optional [req_cap]
    TokenId* next_tokens = nullptr;                 // [row_capacity]
    float* filtered_probs_out = nullptr;            // optional [row_capacity, W] FP32 for exact inspection/testing
    std::size_t filtered_probs_stride = 0;

    // Optional fused grammar bitmask (1=allow, 0=mask) on local shard [row_cap, bitmask_stride_words]
    const std::int32_t* grammar_bitmask = nullptr;
    std::int32_t bitmask_stride_words = 0;
    bool bitmask_is_sharded = true;
    bool bitmask_per_row = true;
    std::uint32_t grammar_capacity = 0;                    // Row count of grammar_bitmask (0 => row_capacity)
    const std::uint8_t* grammar_active = nullptr;          // [row_or_req_cap], 0=unconstrained, 1=active
    std::uint32_t grammar_active_capacity = 0;             // Element count of grammar_active (0 => row_capacity)
    const std::int32_t* forced_tokens = nullptr;           // optional [row_or_req_cap], >=0 => deterministic singleton fast-path
    std::uint32_t forced_tokens_capacity = 0;              // Element count of forced_tokens (0 => row_capacity)
    const std::int32_t* grammar_row_map = nullptr;         // optional [row_or_req_cap] indirection -> bitmask/active/forced row (<0 => unconstrained)

    // Optional GPU-resident dynamic control gate ban list: [req_cap, 4] int32, -1 padded (applied in registers!)
    const std::int32_t* dynamic_banned_tokens = nullptr;   // 4 slots/req, zero extra HBM pass
    std::uint32_t dynamic_banned_capacity = 0;             // Request capacity of dynamic_banned_tokens (0 => row_capacity)

    // Optional In-Graph Pinned Memory Acquire Fence (zero-bubble CPU/GPU overlapped SoMaskBuffer):
    const std::uint64_t* bitmask_ready_seq = nullptr;      // pinned/mapped host or device u64
    std::uint64_t bitmask_expected_seq = 0;                // wait until *bitmask_ready_seq >= expected (or *bitmask_expected_seq_dev)
    const std::uint64_t* bitmask_expected_seq_dev = nullptr; // device/pinned scalar for CUDA-Graph capture!
    const std::int32_t* any_grammar_active_dev = nullptr;  // device/pinned scalar: 0 => skip fence & bitmask completely!

    int tp = 1;
    HeadExchangeView exchange;
};

// Sharded speculative Verify with per-request temperature, top_k, top_p, min_p via HX.
struct VerifyFilteredParams {
    LogitsShard logits;
    const std::uint32_t* request_count = nullptr;   // device scalar <= request_capacity
    std::uint32_t request_capacity = 0;
    std::uint32_t row_capacity = 0;                 // target_logits.size(0); validates HX capacity & spans
    const QuerySpan* query_spans = nullptr;         // [request_capacity]
    RowView<const TokenId> draft_tokens;            // [request_capacity, max_spec]
    const float* temperatures = nullptr;            // [request_capacity]; null -> greedy
    const float* draft_temperatures = nullptr;      // [request_capacity]; null or <0 -> follow temperatures
    const std::int32_t* top_k = nullptr;            // optional [request_capacity]
    const float* top_p = nullptr;                   // optional [request_capacity]
    const float* min_p = nullptr;                   // optional [request_capacity]
    const std::uint64_t* rng_seeds = nullptr;       // [request_capacity]
    std::uint64_t* rng_counters = nullptr;          // [request_capacity], incremented by 1 per active req
    const float* q_stats = nullptr;                 // [request_capacity, q_stats_req_stride_steps, 3]
    std::size_t q_stats_req_stride_steps = kDraftBlock;
    const float* q_logits = nullptr;                // [q_logits_slab_capacity, q_logits_req_stride_steps, W]
    std::size_t q_logits_req_stride_steps = kDraftBlock;
    std::size_t q_logits_row_stride = 0;
    std::uint32_t q_logits_slab_capacity = 0;       // Slot capacity of q_logits (0 => request_capacity)
    std::uint32_t* accepted_counts = nullptr;       // [request_capacity]
    TokenId* sampled_tokens = nullptr;              // [request_capacity]

    // Optional fused grammar bitmask (1=allow, 0=mask) on local shard [row_cap, bitmask_stride_words]
    const std::int32_t* grammar_bitmask = nullptr;
    std::int32_t bitmask_stride_words = 0;
    bool bitmask_is_sharded = true;
    bool bitmask_per_row = true;
    const std::uint8_t* grammar_active = nullptr;          // [row_or_req_cap], 0=unconstrained, 1=active
    const std::int32_t* forced_tokens = nullptr;           // optional [row_or_req_cap], >=0 => deterministic singleton fast-path
    std::uint32_t grammar_capacity = 0;                    // Row count of grammar_bitmask/active/forced (0 => bitmask_per_row ? row_capacity : request_capacity)
    const std::int32_t* grammar_row_map = nullptr;         // optional [row_or_req_cap] indirection -> bitmask/active/forced row (<0 => unconstrained)

    // Optional GPU-resident dynamic control gate ban list: [req_cap, 4] int32, -1 padded (applied in registers!)
    const std::int32_t* dynamic_banned_tokens = nullptr;   // 4 slots/req, zero extra HBM pass
    std::uint32_t dynamic_banned_capacity = 0;             // Request capacity of dynamic_banned_tokens (0 => request_capacity)

    // Optional In-Graph Pinned Memory Acquire Fence (zero-bubble CPU/GPU overlapped SoMaskBuffer):
    const std::uint64_t* bitmask_ready_seq = nullptr;      // pinned/mapped host or device u64
    std::uint64_t bitmask_expected_seq = 0;                // wait until *bitmask_ready_seq >= expected (or *bitmask_expected_seq_dev)
    const std::uint64_t* bitmask_expected_seq_dev = nullptr; // device/pinned scalar for CUDA-Graph capture!
    const std::int32_t* any_grammar_active_dev = nullptr;  // device/pinned scalar: 0 => skip fence & bitmask completely!

    // Optional GPU-Side Trigger Guard for Depth-2 zero-bubble speculative verify:
    const TokenId* trigger_guard_tokens = nullptr;         // optional [req_cap], -1 = disabled; if accepted_tok == guard && !grammar_active[row], truncate accepted_counts = j, sampled_tokens = guard
    std::uint8_t* trigger_fired_out = nullptr;             // optional [req_cap], set to 1 when trigger guard fired on this step

    // Optional precomputed per-row finite max ordered_score on this shard (from LMHead epilogue; 0 = none).
    const std::uint32_t* local_row_max_ord = nullptr;

    // Optional per-request active mask [request_capacity + 1]: element [request_capacity] == 0 skips all work,
    // otherwise only requests with active_req_mask[b] != 0 are processed.
    const std::int32_t* active_req_mask = nullptr;

    int tp = 1;
    HeadExchangeView exchange;
};

// HX 8 B/row merge of per-rank local greedy (val, global_id) pairs.
struct HxMergeRowArgmaxParams {
    const float* local_vals = nullptr;              // [row_capacity] FP32
    const std::int32_t* local_ids = nullptr;        // [row_capacity] INT32
    const std::uint32_t* row_count = nullptr;       // device scalar <= row_capacity
    std::uint32_t row_capacity = 0;
    TokenId* tokens_out = nullptr;                  // [row_capacity] INT32
    int tp = 1;
    HeadExchangeView exchange;
};

// Fused HX greedy Verify directly from per-rank local (val, global_id) pairs.
struct VerifyGreedyFromArgmaxParams {
    const float* local_vals = nullptr;              // [row_capacity] FP32
    const std::int32_t* local_ids = nullptr;        // [row_capacity] INT32
    const std::uint32_t* request_count = nullptr;   // device scalar <= request_capacity
    std::uint32_t request_capacity = 0;
    std::uint32_t row_capacity = 0;
    const QuerySpan* query_spans = nullptr;         // [request_capacity]
    RowView<const TokenId> draft_tokens;            // [request_capacity, max_spec]
    std::uint64_t* rng_counters = nullptr;          // optional [request_capacity], += 1
    std::uint32_t* accepted_counts = nullptr;       // [request_capacity]
    TokenId* sampled_tokens = nullptr;              // [request_capacity]
    int tp = 1;
    HeadExchangeView exchange;
};

// Sharded exact log-probability via HX distributed LSE (zero full-vocab all-gather).
struct ShardedTokenLogprobParams {
    LogitsShard logits;
    const TokenId* token_ids = nullptr;             // [row_capacity]
    std::uint32_t row_capacity = 0;
    float* logprobs_out = nullptr;                  // [row_capacity]
    int tp = 1;
    HeadExchangeView exchange;
};

// Sharded exact chosen-token logprob + top-k logprobs via single-RTT HX bulk_inbox.
// Supports explicit-row mode (`token_ids != nullptr`) and on-device Verify emission
// mode (`query_spans != nullptr`, skipping rejected/unrequested rows before any D2H).
struct ShardedTokenLogprobTopKParams {
    LogitsShard logits;
    const TokenId* token_ids = nullptr;             // explicit mode: [row_capacity]
    std::uint32_t row_capacity = 0;
    std::int32_t top_k = 0;                         // [0, kHeadExchangeBulkMaxTopK=128]
    float* logprobs_out = nullptr;                  // [row_capacity] FP32
    float* top_logprobs_out = nullptr;              // [row_capacity, top_k] FP32 when top_k > 0
    TokenId* top_ids_out = nullptr;                 // [row_capacity, top_k] INT32 when top_k > 0

    // Optional Verify-mode on-device emission resolution.
    const std::uint32_t* request_count = nullptr;   // device scalar <= request_capacity
    std::uint32_t request_capacity = 0;
    const std::uint32_t* row_requests = nullptr;    // [row_capacity] -> req b
    const QuerySpan* query_spans = nullptr;         // [request_capacity]
    RowView<const TokenId> draft_tokens;            // [request_capacity, max_spec]
    const std::uint32_t* accepted_counts = nullptr; // [request_capacity]
    const TokenId* next_tokens = nullptr;           // [request_capacity]
    const std::uint8_t* req_score_mask = nullptr;   // optional [request_capacity], 1=score, 0=skip

    int tp = 1;
    HeadExchangeView exchange;
};

// In-graph MTP scatter of draft_tokens, optional q_stats, and optional q_logits into workspace.
struct ScatterMtpWorkspaceParams {
    const std::int32_t* req_slot_ids = nullptr;     // [request_capacity], -1 padded
    const std::uint32_t* request_count = nullptr;   // device scalar <= request_capacity
    std::uint32_t request_capacity = 0;
    std::int32_t copy_width = 0;                    // <= kDraftBlock
    std::int32_t draft_src_stride = kDraftBlock;
    std::int32_t draft_dst_stride = kDraftBlock;
    const std::int32_t* draft_tokens_src = nullptr;
    std::int32_t* draft_tokens_dst = nullptr;
    const float* q_stats_src = nullptr;             // optional [req_cap, kDraftBlock, 3]
    float* q_stats_dst = nullptr;                   // optional [max_seqs, kDraftBlock, 3]
    const float* q_logits_src = nullptr;            // optional [req_cap * kDraftBlock, W]
    float* q_logits_dst = nullptr;                  // optional [max_seqs, kDraftBlock, W]
    std::int32_t local_vocab_width = 0;
};

// In-graph Verify gather of q_logits from contiguous [max_seqs, src_steps, W] slab
// into tight [req_cap * dst_steps, W] (or [req_cap, dst_steps, W]) buffer.
struct GatherQLogitsSlabParams {
    const std::int32_t* req_slot_ids = nullptr;     // [request_capacity], -1 padded
    const std::uint32_t* request_count = nullptr;   // device scalar <= request_capacity
    std::uint32_t request_capacity = 0;
    const float* q_logits_slab = nullptr;           // [max_seqs, src_steps, W]
    float* q_logits_dst = nullptr;                  // [req_cap * dst_steps, W]
    std::int32_t local_vocab_width = 0;
    std::int32_t src_steps = kDraftBlock;           // usually 5
    std::int32_t dst_steps = kDraftBlock;           // verify_width in [1, kDraftBlock]
};

// 1-CTA Gatekeeper: only thread 0 polls bitmask_ready_seq (cuts PCIe MRd by 264x/GPU),
// then releases PDL dependents once host-pinned bitmask writes are visible.
struct WaitGrammarBitmaskReadyParams {
    const std::uint64_t* bitmask_ready_seq = nullptr;      // pinned/mapped host or device u64
    std::uint64_t bitmask_expected_seq = 0;                // static fallback expected seq
    const std::uint64_t* bitmask_expected_seq_dev = nullptr; // device/pinned scalar for CUDA-Graph capture
    const std::int32_t* any_grammar_active_dev = nullptr;  // optional device/pinned scalar: 0 => skip wait
    const unsigned char* hx_arena = nullptr;               // optional HX arena for bounded SpinWatch timeout
    int rank = 0;                                          // rank id for SpinWatch diagnostics
};

// 1-CTA Gatekeeper + Device Ping-Pong Ring staging kernel:
// waits on bitmask_ready_seq with a SINGLE GPU thread (when non-null), then cooperatively stages
// bitmask/active/forced into L2-persisted device ring buffers with optional row_index_map gather.
struct StageGrammarBitmaskParams {
    const std::int32_t* bitmask_src = nullptr;             // [src_row_cap, bitmask_stride_words]
    const std::uint8_t* grammar_active_src = nullptr;      // optional [src_row_cap]
    const std::int32_t* forced_tokens_src = nullptr;       // optional [src_row_cap]
    std::int32_t* bitmask_dst = nullptr;                   // [row_capacity, bitmask_stride_words]
    std::uint8_t* grammar_active_dst = nullptr;            // optional [row_capacity]
    std::int32_t* forced_tokens_dst = nullptr;             // optional [row_capacity]
    const std::int32_t* row_index_map = nullptr;           // optional [row_capacity], dst_row -> src_row (<0 => inactive)
    const std::uint32_t* row_count = nullptr;              // optional device scalar <= row_capacity
    std::uint32_t row_capacity = 0;                        // destination row capacity
    std::uint32_t src_row_capacity = 0;                    // source row capacity (0 => row_capacity)
    std::int32_t bitmask_stride_words = 0;                 // int32 words per row
    const std::uint64_t* bitmask_ready_seq = nullptr;      // optional host-pinned/device u64 fence
    std::uint64_t bitmask_expected_seq = 0;
    const std::uint64_t* bitmask_expected_seq_dev = nullptr;
    const std::int32_t* any_grammar_active_dev = nullptr;  // optional scalar: 0 => skip wait & copy
    std::int32_t* any_grammar_active_dst = nullptr;        // optional device mirror written by block 0 thread 0
    const unsigned char* hx_arena = nullptr;               // optional HX arena for bounded SpinWatch timeout
    int rank = 0;
};

// Fast-path speculative verify directly from per-rank local Top-K logits produced by
// rmsnorm_lm_head_local_topk_lse (top_k <= 64, draft_greedy, skips [T, W] FP32 logits completely).
struct VerifyFromLocalTopKParams {
    const float* local_vals = nullptr;           // [row_capacity, local_k] float32
    const std::int32_t* local_ids = nullptr;     // [row_capacity, local_k] int32 global ids
    std::int32_t local_k = 0;                    // in [1, 64]
    const std::uint32_t* request_count = nullptr;
    std::uint32_t request_capacity = 0;
    std::uint32_t row_capacity = 0;
    const QuerySpan* query_spans = nullptr;
    RowView<const TokenId> draft_tokens;
    const float* temperatures = nullptr;
    const std::int32_t* top_k = nullptr;
    const float* top_p = nullptr;
    const float* min_p = nullptr;
    const std::uint64_t* rng_seeds = nullptr;
    std::uint64_t* rng_counters = nullptr;
    std::uint32_t* accepted_counts = nullptr;
    TokenId* sampled_tokens = nullptr;
    // Optional [request_capacity + 1] fallback flags: [b]=1 when shard boundary tie requires full-logits fallback,
    // [request_capacity]=total count of flagged requests.
    std::int32_t* fallback_flags = nullptr;
    int tp = 1;
    HeadExchangeView exchange{};
};

cudaError_t verify_accept_from_local_topk(const VerifyFromLocalTopKParams& p, bool pdl, cudaStream_t stream);
cudaError_t apply_logits_mask_penalties_sharded(const LogitsPreprocessParams& p, bool pdl, cudaStream_t stream);
cudaError_t sample_rows_filtered(const SampleRowsFilteredParams& p, bool pdl, cudaStream_t stream);
cudaError_t verify_stochastic_filtered(const VerifyFilteredParams& p, bool pdl, cudaStream_t stream);
std::size_t verify_stochastic_filtered_workspace_bytes(std::uint32_t request_capacity, std::uint32_t max_qlen);
cudaError_t verify_stochastic_filtered_ex(const VerifyFilteredParams& p, std::uint32_t max_qlen,
                                          const std::int32_t* q_logits_slot_ids, void* workspace,
                                          std::size_t workspace_bytes, bool pdl, cudaStream_t stream);
cudaError_t wait_grammar_bitmask_ready(const WaitGrammarBitmaskReadyParams& p, bool pdl, cudaStream_t stream);
cudaError_t stage_grammar_bitmask_to_device(const StageGrammarBitmaskParams& p, bool pdl, cudaStream_t stream);
cudaError_t hx_merge_row_argmax(const HxMergeRowArgmaxParams& p, bool pdl, cudaStream_t stream);
cudaError_t verify_greedy_from_argmax(const VerifyGreedyFromArgmaxParams& p, bool pdl, cudaStream_t stream);
cudaError_t sharded_token_logprob(const ShardedTokenLogprobParams& p, bool pdl, cudaStream_t stream);
cudaError_t sharded_token_logprob_topk(const ShardedTokenLogprobTopKParams& p, bool pdl, cudaStream_t stream);
cudaError_t scatter_mtp_workspace_state(const ScatterMtpWorkspaceParams& p, cudaStream_t stream);
cudaError_t gather_q_logits_from_slab(const GatherQLogitsSlabParams& p, cudaStream_t stream);

}  // namespace deepseek_v41::kernels::sm90a::sample
