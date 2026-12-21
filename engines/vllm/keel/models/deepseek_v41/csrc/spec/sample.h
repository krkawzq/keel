#pragma once

// H2 sampling and verification kernels:
// sample_rows Decode / Prefill: one token per row.
// verify_greedy Verify: greedy accept length and correction/bonus token.
// verify_stochastic Verify: greedy + stochastic speculative acceptance with
// residual resampling and fallback to target distribution.
// gather_rows Prefill: compacts output rows before the LM head.
// TP2, TP4, and TP8 use a bound HX arena to merge per-shard row keys/stats.

#include "common/batch_context.h"
#include "sample_contract.h"
#include "sample_exchange.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace deepseek_v41::kernels::sm90a::sample {

using context::QuerySpan;
using context::RowView;
using context::SamplingRng;
using context::TokenId;

// Logits of one vocabulary shard: row r, column c is global token
// vocab_begin + c. FP32, row stride in elements, rows 16-byte aligned.
struct LogitsShard {
    const float* data = nullptr;
    std::size_t row_stride = 0;
    std::int32_t vocab_begin = 0;
    std::int32_t width = 0;  // multiple of 4
};

// Decode / Prefill row sampling. Supports either interleaved `rng` + `query_spans`
// or split `rng_seeds` + `rng_counters` + direct `positions`.
struct SampleRowsParams {
    LogitsShard logits;
    const std::uint32_t* row_count = nullptr;  // Device scalar, at most row_capacity.
    std::uint32_t row_capacity = 0;
    const std::uint32_t* row_requests = nullptr;
    const QuerySpan* query_spans = nullptr;
    const std::uint32_t* positions = nullptr;  // Direct sampled token position per request/row.
    const float* temperatures = nullptr;       // Per request; null: every row greedy.
    const SamplingRng* rng = nullptr;
    const std::uint64_t* rng_seeds = nullptr;
    const std::uint64_t* rng_counters = nullptr;
    TokenId* next_tokens = nullptr;            // Per row.
    int tp = 1;
    HeadExchangeView exchange;
};

// Greedy speculative verification across all rows.
struct VerifyParams {
    LogitsShard logits;
    const std::uint32_t* row_count = nullptr;
    std::uint32_t row_capacity = 0;
    std::uint32_t request_capacity = 0;
    const QuerySpan* query_spans = nullptr;
    const std::uint32_t* row_requests = nullptr;
    RowView<const TokenId> draft_tokens;
    SamplingRng* rng = nullptr;
    std::uint64_t* rng_counters = nullptr;  // Optional split counter array advanced by +1.
    std::uint32_t* accepted_counts = nullptr;
    TokenId* sampled_tokens = nullptr;
    void* workspace = nullptr;  // verify_workspace_bytes; zeroed once.
    int tp = 1;
    HeadExchangeView exchange;
};

// Unified greedy + stochastic speculative verification per request.
struct VerifyStochasticParams {
    LogitsShard logits;
    const std::uint32_t* request_count = nullptr;  // Device scalar in [0, request_capacity].
    std::uint32_t request_capacity = 0;
    std::uint32_t row_capacity = 0;
    const QuerySpan* query_spans = nullptr;        // [request_capacity]
    RowView<const TokenId> draft_tokens;           // [request_capacity, max_spec]
    const float* temperatures = nullptr;           // [request_capacity]; null -> greedy
    const float* draft_temperatures = nullptr;     // [request_capacity]; null or <0 -> follow temperatures
    SamplingRng* rng = nullptr;
    const std::uint64_t* rng_seeds = nullptr;
    std::uint64_t* rng_counters = nullptr;         // Incremented by 1 per active request.
    const float* q_stats = nullptr;                // [request_capacity, q_stats_req_stride_steps, 3]
    std::size_t q_stats_req_stride_steps = kDraftBlock;
    const float* q_logits = nullptr;               // [request_capacity, q_logits_req_stride_steps, W]
    std::size_t q_logits_req_stride_steps = kDraftBlock;
    std::size_t q_logits_row_stride = 0;           // Floats per row; 0 denotes logits.width.
    std::uint32_t* accepted_counts = nullptr;      // [request_capacity]
    TokenId* sampled_tokens = nullptr;             // [request_capacity]
    int tp = 1;
    HeadExchangeView exchange;
};

std::size_t verify_workspace_bytes(std::uint32_t row_capacity, std::uint32_t request_capacity);

// Derives device `row_count` and `row_requests` from `query_spans` and `request_count`
// without host synchronization (safe inside CUDA Graph capture).
cudaError_t build_verify_row_map(const QuerySpan* query_spans, const std::uint32_t* request_count,
                                 std::uint32_t request_capacity, std::uint32_t row_capacity,
                                 std::size_t draft_row_stride,
                                 std::uint32_t* row_count_out, std::uint32_t* row_requests_out,
                                 cudaStream_t stream);

// Prefill exit compaction: y[i] = x[out_rows[i]] for i < *out_count.
struct GatherRowsParams {
    const std::uint16_t* x = nullptr;  // BF16 [*, 5120]
    std::size_t x_stride = 0;
    const std::uint32_t* out_rows = nullptr;
    const std::uint32_t* out_count = nullptr;
    std::uint32_t out_capacity = 0;
    std::uint16_t* y = nullptr;  // BF16 [out_capacity, 5120]
    std::size_t y_stride = 0;
};

inline constexpr int kRowClusterSizes[] = {1, 2, 4, 8, 16};

cudaError_t sample_rows(const SampleRowsParams& p, int cluster_ctas, bool pdl, cudaStream_t stream);
cudaError_t verify_greedy(const VerifyParams& p, int cluster_ctas, bool pdl, cudaStream_t stream);
cudaError_t verify_stochastic(const VerifyStochasticParams& p, bool pdl, cudaStream_t stream);
cudaError_t gather_rows(const GatherRowsParams& p, bool pdl, cudaStream_t stream);

// -------------------------------------------------------------- entry check
struct RequestSampling {
    float temperature = 0.0f;
    float draft_temperature = -1.0f;  // < 0: follow temperature.
    int top_k = 0;
    float top_p = 1.0f;
    float min_p = 0.0f;
    float repetition_penalty = 1.0f;
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;
    bool logit_bias = false;
    bool structured_output = false;
    int logprobs = -1;
};

enum class SamplingCheck {
    ok = 0,
    bad_temperature,
    bad_draft_temperature,
    top_k_unsupported,
    top_p_unsupported,
    min_p_unsupported,
    penalty_unsupported,
    logit_bias_unsupported,
    structured_output_unsupported,
    logprobs_unsupported,
};

SamplingCheck check_request_sampling(const RequestSampling& request);
const char* describe(SamplingCheck check);

}  // namespace deepseek_v41::kernels::sm90a::sample
