// Row-wise sampling (H2-D), greedy & stochastic speculative verify (H2-V),
// and Prefill exit row compaction (gather_rows).

#include "sample.h"
#include "sample_device.cuh"
#include "sample_exchange.cuh"
#include "sample_markov.cuh"

#include <cooperative_groups.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <type_traits>
#include <utility>

namespace deepseek_v41::kernels::sm90a::sample {
namespace {

namespace cg = cooperative_groups;

constexpr int kThreads = 256;
constexpr int kUnroll = 4;
constexpr int kTargetCtas = 1056;

__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }

__device__ __forceinline__ void cluster_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
__device__ __forceinline__ void cluster_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }

template <int C>
__device__ __forceinline__ std::uint64_t cluster_row_key(cg::cluster_group& cluster, const LogitsShard& logits,
                                                         std::uint32_t row, const RowScore& score,
                                                         std::uint64_t* warp_scratch, std::uint64_t* cta_keys) {
    const int vectors = logits.width / 4;
    const int rank = static_cast<int>(cluster.block_rank());
    const int begin = static_cast<int>(static_cast<long long>(vectors) * rank / C);
    const int end = static_cast<int>(static_cast<long long>(vectors) * (rank + 1) / C);
    const auto* base = reinterpret_cast<const float4*>(logits.data + static_cast<std::size_t>(row) * logits.row_stride);
    std::uint64_t key = scan_row<kThreads, kUnroll>(base, begin, end, logits.vocab_begin, score);
    key = cta_key_max<kThreads>(key, warp_scratch);
    if (threadIdx.x == 0) {
        std::uint64_t* leader = cluster.map_shared_rank(cta_keys, 0);
        leader[rank] = key;
    }
    __syncwarp();
    cluster.sync();
    if (rank == 0 && threadIdx.x == 0) {
#pragma unroll
        for (int k = 1; k < C; ++k) key = key_max(key, cta_keys[k]);
    }
    return key;
}

__device__ __forceinline__ RowScore sample_row_score(const SampleRowsParams& p, std::uint32_t request,
                                                     std::uint32_t domain) {
    RowScore s;
    const float t = p.temperatures ? p.temperatures[request] : 0.0f;
    if (t > 0.0f) {
        s.random = true;
        s.temperature = fmaxf(t, kMinTemperature);
        s.seed = p.rng_seeds ? p.rng_seeds[request] : (p.rng ? p.rng[request].seed : 0ull);
        s.round = static_cast<std::uint32_t>(
            p.rng_counters ? p.rng_counters[request] : (p.rng ? p.rng[request].counter : 0ull));
        if (p.positions) {
            s.position = p.positions[request];
        } else if (p.query_spans) {
            const QuerySpan span = p.query_spans[request];
            s.position = span.first_position + span.row_count;
        } else {
            s.position = 0u;
        }
        s.domain = domain;
    }
    return s;
}

template <int C>
__device__ __forceinline__ std::uint64_t cluster_row_finite_raw_max(cg::cluster_group& cluster,
                                                                    const float4* base, int width,
                                                                    std::int32_t vocab_begin,
                                                                    std::uint64_t* warp_scratch,
                                                                    std::uint64_t* cta_keys) {
    const int vectors = width / 4;
    const int rank = static_cast<int>(cluster.block_rank());
    const int begin = static_cast<int>(static_cast<long long>(vectors) * rank / C);
    const int end = static_cast<int>(static_cast<long long>(vectors) * (rank + 1) / C);
    std::uint64_t key = scan_row_finite_raw_max<kThreads, kUnroll>(base, begin, end, vocab_begin);
    key = cta_key_max<kThreads>(key, warp_scratch);
    if constexpr (C > 1) {
        if (threadIdx.x == 0) {
            std::uint64_t* leader = cluster.map_shared_rank(cta_keys, 0);
            leader[rank] = key;
        }
        __syncwarp();
        cluster.sync();
        if (rank == 0 && threadIdx.x == 0) {
#pragma unroll
            for (int k = 1; k < C; ++k) key = key_max(key, cta_keys[k]);
        }
    }
    return key;
}

template <int C, int Tp>
__global__ void __launch_bounds__(kThreads) sample_rows_kernel(const __grid_constant__ SampleRowsParams p) {
    __shared__ std::uint64_t warp_scratch[kThreads / 32];
    __shared__ std::uint64_t cta_keys[C];
    __shared__ int s_need_shift;
    __shared__ float s_raw_shift;
    cg::cluster_group cluster = cg::this_cluster();
    const int c_rank = static_cast<int>(cluster.block_rank());
    const bool is_leader = (c_rank == 0);

    cluster_arrive();
    pdl_wait();
    pdl_trigger();
    cluster_wait();
    const std::uint32_t rows = *p.row_count;
    const std::uint32_t clusters = gridDim.x / C;
    for (std::uint32_t row = blockIdx.x / C; row < rows; row += clusters) {
        const std::uint32_t request = p.row_requests ? p.row_requests[row] : row;
        RowScore score = sample_row_score(p, request, kDomainTarget);
        const std::uint64_t key = cluster_row_key<C>(cluster, p.logits, row, score, warp_scratch, cta_keys);
        TokenId pass1_tok = 0;
        if (is_leader && threadIdx.x == 0) {
            const std::uint64_t g_word = merge_row_key_word<Tp>(p.exchange, row, key);
            pass1_tok = static_cast<TokenId>(exchange_token(g_word));
            if (score.random && gumbel_word_needs_shift(g_word)) {
                s_need_shift = 1;
            } else {
                p.next_tokens[row] = pass1_tok;
                s_need_shift = 0;
            }
        }
        __syncthreads();
        if constexpr (C > 1) cluster.sync();
        const int need_shift = (C > 1 && !is_leader) ? *cluster.map_shared_rank(&s_need_shift, 0) : s_need_shift;
        if constexpr (C > 1) cluster.sync();
        if (need_shift != 0) {
            const auto* base =
                reinterpret_cast<const float4*>(p.logits.data + static_cast<std::size_t>(row) * p.logits.row_stride);
            const std::uint64_t rkey = cluster_row_finite_raw_max<C>(
                cluster, base, p.logits.width, p.logits.vocab_begin, warp_scratch, cta_keys);
            if (is_leader && threadIdx.x == 0) {
                const std::uint64_t g_rword = merge_row_key_word<Tp>(p.exchange, row, rkey);
                const std::uint32_t r_ord = exchange_score(g_rword);
                if (r_ord > 0u && r_ord < 0xffffffffu) {
                    s_raw_shift = unorder_score_bits(r_ord);
                    s_need_shift = 2;
                } else {
                    s_raw_shift = 0.0f;
                    s_need_shift = 0;
                    p.next_tokens[row] = pass1_tok;
                }
            }
            __syncthreads();
            if constexpr (C > 1) cluster.sync();
            const int do_rescan = (C > 1 && !is_leader) ? *cluster.map_shared_rank(&s_need_shift, 0) : s_need_shift;
            const float raw_shift_val = (C > 1 && !is_leader) ? *cluster.map_shared_rank(&s_raw_shift, 0) : s_raw_shift;
            if constexpr (C > 1) cluster.sync();
            if (do_rescan == 2) {
                score.has_shift = true;
                score.raw_shift = raw_shift_val;
                const std::uint64_t skey = cluster_row_key<C>(cluster, p.logits, row, score, warp_scratch, cta_keys);
                if (is_leader && threadIdx.x == 0) {
                    p.next_tokens[row] = static_cast<TokenId>(merge_row_key<Tp>(p.exchange, row, skey));
                }
            }
            __syncthreads();
            if constexpr (C > 1) cluster.sync();
        }
    }
    if constexpr (C > 1) cluster.sync();
}

struct VerifyWorkspace {
    TokenId* tokens;
    std::uint32_t* tickets;
};

__host__ __device__ inline VerifyWorkspace verify_workspace(void* base, std::uint32_t row_capacity) {
    auto* bytes = static_cast<unsigned char*>(base);
    const std::size_t token_bytes = (static_cast<std::size_t>(row_capacity) * sizeof(TokenId) + 255) & ~std::size_t{255};
    return {reinterpret_cast<TokenId*>(bytes), reinterpret_cast<std::uint32_t*>(bytes + token_bytes)};
}

template <int C, int Tp>
__global__ void __launch_bounds__(kThreads) verify_greedy_kernel(const __grid_constant__ VerifyParams p) {
    __shared__ std::uint64_t warp_scratch[kThreads / 32];
    __shared__ std::uint64_t cta_keys[C];
    cg::cluster_group cluster = cg::this_cluster();
    const VerifyWorkspace ws = verify_workspace(p.workspace, p.row_capacity);

    cluster_arrive();
    pdl_wait();
    pdl_trigger();
    cluster_wait();
    const std::uint32_t rows = *p.row_count;
    if (rows > p.row_capacity) __trap();
    const std::uint32_t clusters = gridDim.x / C;
    const RowScore greedy;
    for (std::uint32_t row = blockIdx.x / C; row < rows; row += clusters) {
        const std::uint32_t request = p.row_requests[row];
        if (request >= p.request_capacity) continue;
        const std::uint64_t key = cluster_row_key<C>(cluster, p.logits, row, greedy, warp_scratch, cta_keys);
        if (cluster.block_rank() == 0 && threadIdx.x == 0) {
            const QuerySpan span = p.query_spans[request];
            if (span.row_count == 0u || span.row_begin >= p.row_capacity ||
                span.row_count > p.row_capacity - span.row_begin ||
                static_cast<std::size_t>(span.row_count - 1u) > p.draft_tokens.row_stride) {
                __trap();
            }
            ws.tokens[row] = static_cast<TokenId>(merge_row_key<Tp>(p.exchange, row, key));
            __threadfence();
            const std::uint32_t seen = atomicAdd(&ws.tickets[request], 1u);
            if (seen + 1u == span.row_count) {
                atomicExch(&ws.tickets[request], 0u);
                __threadfence();
                const volatile TokenId* tokens = ws.tokens + span.row_begin;
                const TokenId* candidates = p.draft_tokens.row(request);
                const std::uint32_t m = span.row_count - 1u;
                std::uint32_t accepted = m;
                for (std::uint32_t j = 0; j < m; ++j) {
                    if (tokens[j] != candidates[j]) {
                        accepted = j;
                        break;
                    }
                }
                p.accepted_counts[request] = accepted;
                p.sampled_tokens[request] = tokens[accepted];
                if (p.rng_counters != nullptr) {
                    p.rng_counters[request] += 1u;
                } else if (p.rng != nullptr) {
                    p.rng[request].counter += 1u;
                }
            }
        }
        __syncwarp();
        cluster.sync();
    }
}

// ------------------------------------------------ stochastic speculative verify

using markov_detail::LogSumExp;
using markov_detail::empty_lse;
using markov_detail::merge_lse;
using markov_detail::prob_from_lse;

__device__ __forceinline__ LogSumExp warp_merge_lse(LogSumExp v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float o_max = __shfl_xor_sync(kFullMask, v.max, offset);
        const float o_sum = __shfl_xor_sync(kFullMask, v.sumexp, offset);
        v = merge_lse(v, {o_max, o_sum});
    }
    return v;
}

template <int Threads>
__device__ __forceinline__ LogSumExp cta_merge_lse(LogSumExp v, LogSumExp* scratch) {
    constexpr int kWarps = Threads / 32;
    v = warp_merge_lse(v);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    if ((threadIdx.x & 31) == 0) scratch[warp] = v;
    asm volatile("barrier.sync 0;" ::: "memory");
    if (threadIdx.x == 0) {
#pragma unroll
        for (int w = 1; w < kWarps; ++w) v = merge_lse(v, scratch[w]);
    }
    asm volatile("barrier.sync 0;" ::: "memory");
    return v;
}

template <int Threads, int Unroll>
__device__ __forceinline__ LogSumExp scan_row_lse(const float4* row, int vec_begin, int vec_end, float temperature,
                                                  LogSumExp* warp_scratch, bool has_shift = false,
                                                  float raw_shift = 0.0f) {
    LogSumExp mine = empty_lse();
    int my_ovf = 0;
    for (int base = vec_begin; base < vec_end; base += Threads * Unroll) {
        float4 v[Unroll];
#pragma unroll
        for (int u = 0; u < Unroll; ++u) {
            const int vec = base + u * Threads + static_cast<int>(threadIdx.x);
            if (vec < vec_end) v[u] = load_logits(row + vec);
        }
#pragma unroll
        for (int u = 0; u < Unroll; ++u) {
            const int vec = base + u * Threads + static_cast<int>(threadIdx.x);
            if (vec < vec_end) {
                const float vals[4] = {v[u].x, v[u].y, v[u].z, v[u].w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float x = vals[i];
                    const float s = isfinite(x)
                        ? (has_shift ? __fdiv_rn(__fsub_rn(x, raw_shift), temperature) : __fdiv_rn(x, temperature))
                        : x;
                    if (!has_shift && isfinite(x) && !isfinite(s)) {
                        my_ovf = 1;
                    } else {
                        mine = merge_lse(mine, {s, s == -CUDART_INF_F ? 0.0f : 1.0f});
                    }
                }
            }
        }
    }
    const int cta_ovf = (!has_shift) ? __syncthreads_or(my_ovf) : 0;
    LogSumExp res = cta_merge_lse<Threads>(mine, warp_scratch);
    if (threadIdx.x == 0 && cta_ovf != 0) {
        res = {-CUDART_INF_F, -1.0f};
    }
    return res;
}

template <int C>
__device__ __forceinline__ LogSumExp cluster_row_lse(cg::cluster_group& cluster, const float4* row,
                                                     int vec_begin, int vec_end, float temperature,
                                                     LogSumExp* warp_scratch, LogSumExp* cta_lse,
                                                     bool has_shift = false, float raw_shift = 0.0f) {
    LogSumExp lse = scan_row_lse<kThreads, kUnroll>(row, vec_begin, vec_end, temperature, warp_scratch,
                                                    has_shift, raw_shift);
    if constexpr (C == 1) {
        return lse;
    } else {
        const int rank = static_cast<int>(cluster.block_rank());
        if (threadIdx.x == 0) {
            LogSumExp* leader = cluster.map_shared_rank(cta_lse, 0);
            leader[rank] = lse;
        }
        __syncwarp();
        cluster.sync();
        if (rank == 0 && threadIdx.x == 0) {
            bool any_ovf = (!has_shift && lse.sumexp < 0.0f);
#pragma unroll
            for (int k = 1; k < C; ++k) {
                if (!has_shift && cta_lse[k].sumexp < 0.0f) {
                    any_ovf = true;
                } else if (!any_ovf) {
                    lse = merge_lse(lse, cta_lse[k]);
                }
            }
            if (any_ovf) lse = {-CUDART_INF_F, -1.0f};
        }
        return lse;
    }
}

__device__ __forceinline__ bool q_stats_needs_rescan(LogSumExp gq, float sq_x) {
    return !isfinite(gq.max) || !isfinite(gq.sumexp) || gq.sumexp <= 0.0f ||
           __float_as_uint(gq.max) == 0x80000000u ||
           fabsf(gq.max) > kUnshiftedGumbelLimit ||
           isnan(sq_x) || (isinf(sq_x) && sq_x > 0.0f);
}

// Clustered stochastic + greedy speculative verify: C CTAs cooperate per request
// across vocabulary shards via DSM, preserving exact rank-order HX lockstep.
template <int C, int Tp>
__global__ void __launch_bounds__(kThreads) verify_stochastic_kernel(const __grid_constant__ VerifyStochasticParams p) {
    __shared__ std::uint64_t warp_keys[kThreads / 32];
    __shared__ std::uint64_t warp_keys2[kThreads / 32];
    __shared__ std::uint64_t cta_keys[C];
    __shared__ std::uint64_t cta_keys2[C];
    __shared__ LogSumExp warp_lse[kThreads / 32];
    __shared__ LogSumExp cta_lse[C];
    __shared__ int s_done;
    __shared__ std::uint32_t s_accepted;
    __shared__ LogSumExp s_lse_p;
    __shared__ LogSumExp s_lse_q;
    __shared__ int s_has_shift_p;
    __shared__ float s_raw_shift_p;
    __shared__ int s_has_shift_q;
    __shared__ float s_raw_shift_q;
    __shared__ int s_need_shift;
    __shared__ float s_tmp_shift;

    cg::cluster_group cluster = cg::this_cluster();
    const int c_rank = static_cast<int>(cluster.block_rank());
    const bool is_leader = (c_rank == 0);

    if constexpr (C > 1) cluster_arrive();
    pdl_wait();
    pdl_trigger();
    if constexpr (C > 1) cluster_wait();

    const std::uint32_t req_count = *p.request_count;
    if (req_count > p.request_capacity) __trap();
    const std::uint32_t num_clusters = gridDim.x / C;
    const int vectors = p.logits.width / 4;
    const int vec_begin = static_cast<int>(static_cast<long long>(vectors) * c_rank / C);
    const int vec_end = static_cast<int>(static_cast<long long>(vectors) * (c_rank + 1) / C);
    const std::size_t q_row_stride =
        p.q_logits_row_stride ? p.q_logits_row_stride : static_cast<std::size_t>(p.logits.width);

    for (std::uint32_t b = blockIdx.x / C; b < req_count; b += num_clusters) {
        const QuerySpan span = p.query_spans[b];
        if (span.row_count == 0u) continue;
        if (span.row_begin >= p.row_capacity || span.row_count > p.row_capacity - span.row_begin) __trap();
        const std::uint32_t m = span.row_count - 1u;
        if (m > p.draft_tokens.row_stride) __trap();
        const float t_req_raw = p.temperatures ? p.temperatures[b] : 0.0f;
        const float t_req = (t_req_raw > 0.0f) ? fmaxf(t_req_raw, kMinTemperature) : 0.0f;

        if (is_leader && threadIdx.x == 0) {
            s_done = 0;
            s_accepted = m;
            s_lse_p = empty_lse();
            s_lse_q = empty_lse();
            s_has_shift_p = 0;
            s_raw_shift_p = 0.0f;
            s_has_shift_q = 0;
            s_raw_shift_q = 0.0f;
            s_need_shift = 0;
            s_tmp_shift = 0.0f;
        }
        __syncthreads();
        if constexpr (C > 1) cluster.sync();

        if (t_req == 0.0f) {
            const RowScore greedy;
            TokenId chosen = 0;
            std::uint32_t accepted = m;
            for (std::uint32_t j = 0; j <= m; ++j) {
                const std::uint32_t row = span.row_begin + j;
                const std::uint64_t key = cluster_row_key<C>(cluster, p.logits, row, greedy, warp_keys, cta_keys);
                if (is_leader && threadIdx.x == 0) {
                    const TokenId y_j = static_cast<TokenId>(merge_row_key<Tp>(p.exchange, row, key));
                    if (j < m) {
                        if (y_j != p.draft_tokens.row(b)[j]) {
                            accepted = j;
                            chosen = y_j;
                            s_done = 1;
                        }
                    } else {
                        accepted = m;
                        chosen = y_j;
                        s_done = 1;
                    }
                }
                __syncthreads();
                if constexpr (C > 1) cluster.sync();
                const int done = (C > 1 && !is_leader) ? *cluster.map_shared_rank(&s_done, 0) : s_done;
                if constexpr (C > 1) cluster.sync();
                if (done != 0) break;
            }
            if (is_leader && threadIdx.x == 0) {
                p.accepted_counts[b] = accepted;
                p.sampled_tokens[b] = chosen;
                if (p.rng_counters != nullptr) {
                    p.rng_counters[b] += 1u;
                } else if (p.rng != nullptr) {
                    p.rng[b].counter += 1u;
                }
            }
            __syncthreads();
            if constexpr (C > 1) cluster.sync();
            continue;
        }

        // Stochastic speculative verify request.
        // Without full q_logits, q(v) for v != x_a cannot be reconstructed for non-Dirac
        // proposals. Degrade uniformly to a Dirac proposal at the realized draft token x_a
        // (t_draft = 0.0f, matching sample_filtered.cu) so acceptance and residual resampling
        // preserve the exact target marginal distribution P(v) for any proposal Q.
        const float t_draft_raw = p.draft_temperatures ? p.draft_temperatures[b] : -1.0f;
        const float t_draft =
            (p.q_logits != nullptr) ? markov_detail::effective_temperature(t_req_raw, t_draft_raw) : 0.0f;
        if (t_draft > 0.0f) {
            if (m > p.q_logits_req_stride_steps) __trap();
            if (p.q_stats != nullptr && m > p.q_stats_req_stride_steps) __trap();
        }
        const std::uint64_t seed = p.rng_seeds ? p.rng_seeds[b] : (p.rng ? p.rng[b].seed : 0ull);
        const std::uint32_t round = static_cast<std::uint32_t>(
            p.rng_counters ? p.rng_counters[b] : (p.rng ? p.rng[b].counter : 0ull));

        // Round 1: per-candidate acceptance u_j * q_j(x) < p_j(x), stopping at first rejection.
        for (std::uint32_t j = 0; j < m; ++j) {
            const std::uint32_t row = span.row_begin + j;
            const TokenId x = p.draft_tokens.row(b)[j];
            const int owner = (Tp == 1)
                ? ((x >= p.logits.vocab_begin && x < p.logits.vocab_begin + p.logits.width) ? 0 : -1)
                : ((x >= 0 && x < kVocab) ? (x / p.logits.width) : -1);
            const float* p_row_f = p.logits.data + static_cast<std::size_t>(row) * p.logits.row_stride;
            const LogSumExp local_lse_p0 = cluster_row_lse<C>(
                cluster, reinterpret_cast<const float4*>(p_row_f), vec_begin, vec_end, t_req, warp_lse, cta_lse);
            if (is_leader && threadIdx.x == 0) {
                float max_p_arr[Tp], sum_p_arr[Tp];
                exchange_float_allgather<Tp>(p.exchange, row, local_lse_p0.max, max_p_arr);
                exchange_float_allgather<Tp>(p.exchange, row, local_lse_p0.sumexp, sum_p_arr);
                bool any_p_ovf = false;
                LogSumExp gp0 = empty_lse();
#pragma unroll
                for (int q = 0; q < Tp; ++q) {
                    if (sum_p_arr[q] < 0.0f) {
                        any_p_ovf = true;
                    } else if (!any_p_ovf) {
                        gp0 = merge_lse(gp0, {max_p_arr[q], sum_p_arr[q]});
                    }
                }
                const bool need_p_shift = any_p_ovf ||
                    ((gp0.sumexp > 0.0f) && (!isfinite(gp0.max) || fabsf(gp0.max) > kUnshiftedScoreLimit));
                s_need_shift = need_p_shift ? 1 : 0;
                s_lse_p = gp0;
            }
            __syncthreads();
            if constexpr (C > 1) cluster.sync();
            const int need_p_shift =
                (C > 1 && !is_leader) ? *cluster.map_shared_rank(&s_need_shift, 0) : s_need_shift;
            if constexpr (C > 1) cluster.sync();
            bool row_has_shift_p = false;
            float row_raw_shift_p = 0.0f;
            if (need_p_shift != 0) {
                const std::uint64_t rkey = cluster_row_finite_raw_max<C>(
                    cluster, reinterpret_cast<const float4*>(p_row_f), p.logits.width, p.logits.vocab_begin,
                    warp_keys, cta_keys);
                if (is_leader && threadIdx.x == 0) {
                    const std::uint64_t g_rword = merge_row_key_word<Tp>(p.exchange, row, rkey);
                    const std::uint32_t r_ord = exchange_score(g_rword);
                    if (r_ord > 0u && r_ord < 0xffffffffu) {
                        s_tmp_shift = unorder_score_bits(r_ord);
                        s_need_shift = 2;
                    } else {
                        s_tmp_shift = 0.0f;
                        s_need_shift = 0;
                    }
                }
                __syncthreads();
                if constexpr (C > 1) cluster.sync();
                const int do_p_rescan =
                    (C > 1 && !is_leader) ? *cluster.map_shared_rank(&s_need_shift, 0) : s_need_shift;
                const float tmp_p_shift =
                    (C > 1 && !is_leader) ? *cluster.map_shared_rank(&s_tmp_shift, 0) : s_tmp_shift;
                if constexpr (C > 1) cluster.sync();
                if (do_p_rescan == 2) {
                    row_has_shift_p = true;
                    row_raw_shift_p = tmp_p_shift;
                    const LogSumExp local_lse_p_sh = cluster_row_lse<C>(
                        cluster, reinterpret_cast<const float4*>(p_row_f), vec_begin, vec_end, t_req,
                        warp_lse, cta_lse, true, row_raw_shift_p);
                    if (is_leader && threadIdx.x == 0) {
                        float max_p_arr[Tp], sum_p_arr[Tp];
                        exchange_float_allgather<Tp>(p.exchange, row, local_lse_p_sh.max, max_p_arr);
                        exchange_float_allgather<Tp>(p.exchange, row, local_lse_p_sh.sumexp, sum_p_arr);
                        LogSumExp gp_sh = empty_lse();
#pragma unroll
                        for (int q = 0; q < Tp; ++q) gp_sh = merge_lse(gp_sh, {max_p_arr[q], sum_p_arr[q]});
                        s_lse_p = gp_sh;
                    }
                }
                __syncthreads();
                if constexpr (C > 1) cluster.sync();
            }

            LogSumExp global_lse_q_leader = empty_lse();
            float s_q_x_leader = -CUDART_INF_F;
            bool row_has_shift_q = false;
            float row_raw_shift_q = 0.0f;
            if (t_draft > 0.0f) {
                if (p.q_stats != nullptr) {
                    if (is_leader && threadIdx.x == 0) {
                        const float* qs = p.q_stats + (static_cast<std::size_t>(b) * p.q_stats_req_stride_steps + j) * 3;
                        const LogSumExp local_lse_q = {qs[0], qs[1]};
                        const float local_sq_x = qs[2];
                        float max_q_arr[Tp], sum_q_arr[Tp], sq_arr[Tp];
                        exchange_float_allgather<Tp>(p.exchange, row, local_lse_q.max, max_q_arr);
                        exchange_float_allgather<Tp>(p.exchange, row, local_lse_q.sumexp, sum_q_arr);
                        exchange_float_allgather<Tp>(p.exchange, row, local_sq_x, sq_arr);
                        LogSumExp gq0 = empty_lse();
#pragma unroll
                        for (int q = 0; q < Tp; ++q) gq0 = merge_lse(gq0, {max_q_arr[q], sum_q_arr[q]});
                        global_lse_q_leader = gq0;
                        s_q_x_leader = (owner >= 0 && owner < Tp) ? sq_arr[owner] : -CUDART_INF_F;
                        const bool need_q_shift = (p.q_logits != nullptr) &&
                                                  q_stats_needs_rescan(gq0, s_q_x_leader);
                        s_need_shift = need_q_shift ? 1 : 0;
                    }
                } else if (p.q_logits != nullptr) {
                    const float* q_row_f =
                        p.q_logits + (static_cast<std::size_t>(b) * p.q_logits_req_stride_steps + j) * q_row_stride;
                    const LogSumExp local_lse_q0 = cluster_row_lse<C>(
                        cluster, reinterpret_cast<const float4*>(q_row_f), vec_begin, vec_end, t_draft, warp_lse, cta_lse);
                    if (is_leader && threadIdx.x == 0) {
                        float max_q_arr[Tp], sum_q_arr[Tp];
                        exchange_float_allgather<Tp>(p.exchange, row, local_lse_q0.max, max_q_arr);
                        exchange_float_allgather<Tp>(p.exchange, row, local_lse_q0.sumexp, sum_q_arr);
                        bool any_q_ovf = false;
                        LogSumExp gq0 = empty_lse();
#pragma unroll
                        for (int q = 0; q < Tp; ++q) {
                            if (sum_q_arr[q] < 0.0f) {
                                any_q_ovf = true;
                            } else if (!any_q_ovf) {
                                gq0 = merge_lse(gq0, {max_q_arr[q], sum_q_arr[q]});
                            }
                        }
                        global_lse_q_leader = gq0;
                        const bool need_q_shift = any_q_ovf ||
                            ((gq0.sumexp > 0.0f) && (!isfinite(gq0.max) || fabsf(gq0.max) > kUnshiftedGumbelLimit));
                        s_need_shift = need_q_shift ? 1 : 0;
                    }
                }
                if (p.q_logits != nullptr) {
                    __syncthreads();
                    if constexpr (C > 1) cluster.sync();
                    const int need_q_shift =
                        (C > 1 && !is_leader) ? *cluster.map_shared_rank(&s_need_shift, 0) : s_need_shift;
                    if constexpr (C > 1) cluster.sync();
                    const float* q_row_f =
                        p.q_logits + (static_cast<std::size_t>(b) * p.q_logits_req_stride_steps + j) * q_row_stride;
                    if (need_q_shift != 0) {
                        const std::uint64_t rkey_q = cluster_row_finite_raw_max<C>(
                            cluster, reinterpret_cast<const float4*>(q_row_f), p.logits.width, p.logits.vocab_begin,
                            warp_keys, cta_keys);
                        if (is_leader && threadIdx.x == 0) {
                            const std::uint64_t g_rword_q = merge_row_key_word<Tp>(p.exchange, row, rkey_q);
                            const std::uint32_t r_ord_q = exchange_score(g_rword_q);
                            if (r_ord_q > 0u && r_ord_q < 0xffffffffu) {
                                s_tmp_shift = unorder_score_bits(r_ord_q);
                                s_need_shift = 2;
                            } else {
                                s_tmp_shift = 0.0f;
                                s_need_shift = 0;
                            }
                        }
                        __syncthreads();
                        if constexpr (C > 1) cluster.sync();
                        const int do_q_rescan =
                            (C > 1 && !is_leader) ? *cluster.map_shared_rank(&s_need_shift, 0) : s_need_shift;
                        const float tmp_q_shift =
                            (C > 1 && !is_leader) ? *cluster.map_shared_rank(&s_tmp_shift, 0) : s_tmp_shift;
                        if constexpr (C > 1) cluster.sync();
                        if (do_q_rescan == 2) {
                            row_has_shift_q = true;
                            row_raw_shift_q = tmp_q_shift;
                            const LogSumExp local_lse_q_sh = cluster_row_lse<C>(
                                cluster, reinterpret_cast<const float4*>(q_row_f), vec_begin, vec_end, t_draft,
                                warp_lse, cta_lse, true, row_raw_shift_q);
                            if (is_leader && threadIdx.x == 0) {
                                float max_q_arr[Tp], sum_q_arr[Tp], sq_arr[Tp];
                                exchange_float_allgather<Tp>(p.exchange, row, local_lse_q_sh.max, max_q_arr);
                                exchange_float_allgather<Tp>(p.exchange, row, local_lse_q_sh.sumexp, sum_q_arr);
                                float local_sq_x_sh = -CUDART_INF_F;
                                if (x >= p.logits.vocab_begin && x < p.logits.vocab_begin + p.logits.width) {
                                    const float raw_qx = q_row_f[x - p.logits.vocab_begin];
                                    local_sq_x_sh = isfinite(raw_qx)
                                        ? __fdiv_rn(__fsub_rn(raw_qx, row_raw_shift_q), t_draft)
                                        : raw_qx;
                                }
                                exchange_float_allgather<Tp>(p.exchange, row, local_sq_x_sh, sq_arr);
                                LogSumExp gq_sh = empty_lse();
#pragma unroll
                                for (int q = 0; q < Tp; ++q) gq_sh = merge_lse(gq_sh, {max_q_arr[q], sum_q_arr[q]});
                                global_lse_q_leader = gq_sh;
                                s_q_x_leader = (owner >= 0 && owner < Tp) ? sq_arr[owner] : -CUDART_INF_F;
                            }
                        }
                        __syncthreads();
                        if constexpr (C > 1) cluster.sync();
                    }
                    if (p.q_stats == nullptr && !row_has_shift_q && is_leader && threadIdx.x == 0) {
                        float local_sq_x_un = -CUDART_INF_F;
                        if (x >= p.logits.vocab_begin && x < p.logits.vocab_begin + p.logits.width) {
                            const float raw_qx = q_row_f[x - p.logits.vocab_begin];
                            local_sq_x_un = isfinite(raw_qx) ? __fdiv_rn(raw_qx, t_draft) : raw_qx;
                        }
                        float sq_arr[Tp];
                        exchange_float_allgather<Tp>(p.exchange, row, local_sq_x_un, sq_arr);
                        s_q_x_leader = (owner >= 0 && owner < Tp) ? sq_arr[owner] : -CUDART_INF_F;
                    }
                }
            }

            if (is_leader && threadIdx.x == 0) {
                float local_sp_x = -CUDART_INF_F;
                if (x >= p.logits.vocab_begin && x < p.logits.vocab_begin + p.logits.width) {
                    const float raw_x = p_row_f[x - p.logits.vocab_begin];
                    local_sp_x = isfinite(raw_x)
                        ? (row_has_shift_p ? __fdiv_rn(__fsub_rn(raw_x, row_raw_shift_p), t_req)
                                           : __fdiv_rn(raw_x, t_req))
                        : raw_x;
                }

                float sp_arr[Tp];
                exchange_float_allgather<Tp>(p.exchange, row, local_sp_x, sp_arr);

                const LogSumExp global_lse_p = s_lse_p;
                const float s_p_x = (owner >= 0 && owner < Tp) ? sp_arr[owner] : -CUDART_INF_F;
                const float p_x = prob_from_lse(s_p_x, global_lse_p);

                const LogSumExp global_lse_q = (t_draft > 0.0f) ? global_lse_q_leader : empty_lse();
                const float q_x = (t_draft > 0.0f)
                    ? prob_from_lse(s_q_x_leader, global_lse_q)
                    : 1.0f;

                const Philox4 coin_words =
                    philox4x32_10(j, span.first_position + 1u + j, kDomainAccept, round, seed);
                const float u = uniform_from_word(coin_words.v[0]);
                const bool accept = (u * q_x < p_x);
                if (!accept) {
                    s_done = 1;
                    s_accepted = j;
                    s_lse_p = global_lse_p;
                    s_lse_q = global_lse_q;
                    s_has_shift_p = row_has_shift_p ? 1 : 0;
                    s_raw_shift_p = row_raw_shift_p;
                    s_has_shift_q = row_has_shift_q ? 1 : 0;
                    s_raw_shift_q = row_raw_shift_q;
                }
            }
            __syncthreads();
            if constexpr (C > 1) cluster.sync();
            const int done = (C > 1 && !is_leader) ? *cluster.map_shared_rank(&s_done, 0) : s_done;
            if constexpr (C > 1) cluster.sync();
            if (done != 0) break;
        }

        // Round 2: correction token from residual max(p_a - q_a, 0) (fallback p_a),
        // or bonus token from p_M when all M candidates are accepted.
        const std::uint32_t accepted =
            (C > 1 && !is_leader) ? *cluster.map_shared_rank(&s_accepted, 0) : s_accepted;
        const LogSumExp lse_p_r2 = (C > 1 && !is_leader) ? *cluster.map_shared_rank(&s_lse_p, 0) : s_lse_p;
        const LogSumExp lse_q_r2 = (C > 1 && !is_leader) ? *cluster.map_shared_rank(&s_lse_q, 0) : s_lse_q;
        const bool has_shift_p_r2 =
            (((C > 1 && !is_leader) ? *cluster.map_shared_rank(&s_has_shift_p, 0) : s_has_shift_p) != 0);
        const float raw_shift_p_r2 =
            (C > 1 && !is_leader) ? *cluster.map_shared_rank(&s_raw_shift_p, 0) : s_raw_shift_p;
        const bool has_shift_q_r2 =
            (((C > 1 && !is_leader) ? *cluster.map_shared_rank(&s_has_shift_q, 0) : s_has_shift_q) != 0);
        const float raw_shift_q_r2 =
            (C > 1 && !is_leader) ? *cluster.map_shared_rank(&s_raw_shift_q, 0) : s_raw_shift_q;
        if constexpr (C > 1) cluster.sync();
        const std::uint32_t row_a = span.row_begin + accepted;
        const std::uint32_t pos_a = span.first_position + 1u + accepted;
        const auto* p_row = reinterpret_cast<const float4*>(
            p.logits.data + static_cast<std::size_t>(row_a) * p.logits.row_stride);

        if (accepted < m) {
            const LogSumExp lse_p = lse_p_r2;
            const LogSumExp lse_q = lse_q_r2;
            const bool has_shift_p = has_shift_p_r2;
            const float raw_shift_p = raw_shift_p_r2;
            const bool has_shift_q = has_shift_q_r2;
            const float raw_shift_q = raw_shift_q_r2;
            const TokenId x_a = p.draft_tokens.row(b)[accepted];
            const float4* q_row = (t_draft > 0.0f && p.q_logits != nullptr)
                ? reinterpret_cast<const float4*>(
                      p.q_logits + (static_cast<std::size_t>(b) * p.q_logits_req_stride_steps + accepted) * q_row_stride)
                : nullptr;

            std::uint64_t best_res = kEmptyKey;
            std::uint64_t best_fb = kEmptyKey;
            for (int base = vec_begin; base < vec_end; base += kThreads * kUnroll) {
                float4 vp[kUnroll];
                float4 vq[kUnroll];
#pragma unroll
                for (int u = 0; u < kUnroll; ++u) {
                    const int vec = base + u * kThreads + static_cast<int>(threadIdx.x);
                    if (vec < vec_end) {
                        vp[u] = load_logits(p_row + vec);
                        vq[u] = (q_row != nullptr) ? load_logits(q_row + vec)
                                                   : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    }
                }
#pragma unroll
                for (int u = 0; u < kUnroll; ++u) {
                    const int vec = base + u * kThreads + static_cast<int>(threadIdx.x);
                    if (vec < vec_end) {
                        const std::uint32_t id0 = static_cast<std::uint32_t>(p.logits.vocab_begin + 4 * vec);
                        const Philox4 words = philox4x32_10(id0 >> 2, pos_a, kDomainTarget, round, seed);
                        const float lp[4] = {vp[u].x, vp[u].y, vp[u].z, vp[u].w};
                        const float lq[4] = {vq[u].x, vq[u].y, vq[u].z, vq[u].w};
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const std::uint32_t tok = id0 + i;
                            const float g = gumbel_from_word(words.v[i]);
                            const float sp = isfinite(lp[i])
                                ? (has_shift_p ? __fdiv_rn(__fsub_rn(lp[i], raw_shift_p), t_req)
                                               : __fdiv_rn(lp[i], t_req))
                                : lp[i];
                            const float pv = prob_from_lse(sp, lse_p);
                            float qv = 0.0f;
                            if (t_draft == 0.0f) {
                                qv = (static_cast<TokenId>(tok) == x_a) ? 1.0f : 0.0f;
                            } else {
                                const float sq = isfinite(lq[i])
                                    ? (has_shift_q ? __fdiv_rn(__fsub_rn(lq[i], raw_shift_q), t_draft)
                                                   : __fdiv_rn(lq[i], t_draft))
                                    : lq[i];
                                qv = prob_from_lse(sq, lse_q);
                            }
                            const float diff = pv - qv;
                            const float res_score = (isnan(pv) || isnan(qv))
                                ? CUDART_NAN_F
                                : ((diff > 0.0f) ? __fadd_rn(logf(diff), g) : -CUDART_INF_F);
                            const float fb_score = isfinite(sp) ? __fadd_rn(sp, g) : sp;
                            best_res = key_max(best_res, make_key(__float_as_uint(res_score), tok));
                            best_fb = key_max(best_fb, make_key(__float_as_uint(fb_score), tok));
                        }
                    }
                }
            }
            best_res = cta_key_max<kThreads>(best_res, warp_keys);
            best_fb = cta_key_max<kThreads>(best_fb, warp_keys2);
            if constexpr (C > 1) {
                if (threadIdx.x == 0) {
                    cluster.map_shared_rank(cta_keys, 0)[c_rank] = best_res;
                    cluster.map_shared_rank(cta_keys2, 0)[c_rank] = best_fb;
                }
                __syncwarp();
                cluster.sync();
                if (is_leader && threadIdx.x == 0) {
#pragma unroll
                    for (int k = 1; k < C; ++k) {
                        best_res = key_max(best_res, cta_keys[k]);
                        best_fb = key_max(best_fb, cta_keys2[k]);
                    }
                }
            }
            if (is_leader && threadIdx.x == 0) {
                const std::uint64_t res_word = merge_row_key_word<Tp>(p.exchange, row_a, best_res);
                const std::uint64_t fb_word = merge_row_key_word<Tp>(p.exchange, row_a, best_fb);
                const std::uint32_t neg_inf_ord = ordered_score(0xff800000u);
                const TokenId chosen = static_cast<TokenId>(
                    (exchange_score(res_word) > neg_inf_ord) ? exchange_token(res_word) : exchange_token(fb_word));
                p.accepted_counts[b] = accepted;
                p.sampled_tokens[b] = chosen;
                if (p.rng_counters != nullptr) {
                    p.rng_counters[b] += 1u;
                } else if (p.rng != nullptr) {
                    p.rng[b].counter += 1u;
                }
            }
        } else {
            RowScore bonus_score{true, t_req, seed, pos_a, kDomainTarget, round};
            const std::uint64_t key = cluster_row_key<C>(cluster, p.logits, row_a, bonus_score, warp_keys, cta_keys);
            TokenId pass1_bonus_tok = 0;
            if (is_leader && threadIdx.x == 0) {
                const std::uint64_t g_word = merge_row_key_word<Tp>(p.exchange, row_a, key);
                pass1_bonus_tok = static_cast<TokenId>(exchange_token(g_word));
                if (gumbel_word_needs_shift(g_word)) {
                    s_need_shift = 1;
                } else {
                    p.accepted_counts[b] = m;
                    p.sampled_tokens[b] = pass1_bonus_tok;
                    if (p.rng_counters != nullptr) {
                        p.rng_counters[b] += 1u;
                    } else if (p.rng != nullptr) {
                        p.rng[b].counter += 1u;
                    }
                    s_need_shift = 0;
                }
            }
            __syncthreads();
            if constexpr (C > 1) cluster.sync();
            const int need_bonus_shift =
                (C > 1 && !is_leader) ? *cluster.map_shared_rank(&s_need_shift, 0) : s_need_shift;
            if constexpr (C > 1) cluster.sync();
            if (need_bonus_shift != 0) {
                const std::uint64_t rkey = cluster_row_finite_raw_max<C>(
                    cluster, p_row, p.logits.width, p.logits.vocab_begin, warp_keys, cta_keys);
                if (is_leader && threadIdx.x == 0) {
                    const std::uint64_t g_rword = merge_row_key_word<Tp>(p.exchange, row_a, rkey);
                    const std::uint32_t r_ord = exchange_score(g_rword);
                    if (r_ord > 0u && r_ord < 0xffffffffu) {
                        s_tmp_shift = unorder_score_bits(r_ord);
                        s_need_shift = 2;
                    } else {
                        s_tmp_shift = 0.0f;
                        s_need_shift = 0;
                        p.accepted_counts[b] = m;
                        p.sampled_tokens[b] = pass1_bonus_tok;
                        if (p.rng_counters != nullptr) {
                            p.rng_counters[b] += 1u;
                        } else if (p.rng != nullptr) {
                            p.rng[b].counter += 1u;
                        }
                    }
                }
                __syncthreads();
                if constexpr (C > 1) cluster.sync();
                const int do_bonus_rescan =
                    (C > 1 && !is_leader) ? *cluster.map_shared_rank(&s_need_shift, 0) : s_need_shift;
                const float tmp_bonus_shift =
                    (C > 1 && !is_leader) ? *cluster.map_shared_rank(&s_tmp_shift, 0) : s_tmp_shift;
                if constexpr (C > 1) cluster.sync();
                if (do_bonus_rescan == 2) {
                    bonus_score.has_shift = true;
                    bonus_score.raw_shift = tmp_bonus_shift;
                    const std::uint64_t skey =
                        cluster_row_key<C>(cluster, p.logits, row_a, bonus_score, warp_keys, cta_keys);
                    if (is_leader && threadIdx.x == 0) {
                        const TokenId chosen = static_cast<TokenId>(merge_row_key<Tp>(p.exchange, row_a, skey));
                        p.accepted_counts[b] = m;
                        p.sampled_tokens[b] = chosen;
                        if (p.rng_counters != nullptr) {
                            p.rng_counters[b] += 1u;
                        } else if (p.rng != nullptr) {
                            p.rng[b].counter += 1u;
                        }
                    }
                }
            }
        }
        __syncthreads();
        if constexpr (C > 1) cluster.sync();
    }
}

__global__ void build_verify_row_map_kernel(const QuerySpan* query_spans, const std::uint32_t* request_count,
                                            std::uint32_t request_capacity, std::uint32_t row_capacity,
                                            std::size_t draft_row_stride,
                                            std::uint32_t* row_count_out, std::uint32_t* row_requests_out) {
    __shared__ std::uint32_t max_end;
    if (threadIdx.x == 0) max_end = 0u;
    for (std::uint32_t r = threadIdx.x; r < row_capacity; r += blockDim.x) {
        row_requests_out[r] = 0xffffffffu;
    }
    __syncthreads();
    const std::uint32_t reqs = request_count ? *request_count : request_capacity;
    if (reqs > request_capacity) __trap();
    for (std::uint32_t b = threadIdx.x; b < reqs; b += blockDim.x) {
        const QuerySpan s = query_spans[b];
        if (s.row_count == 0u) continue;
        if (s.row_begin >= row_capacity || s.row_count > row_capacity - s.row_begin ||
            static_cast<std::size_t>(s.row_count - 1u) > draft_row_stride) {
            __trap();
        }
        const std::uint32_t end = s.row_begin + s.row_count;
        for (std::uint32_t r = s.row_begin; r < end; ++r) {
            row_requests_out[r] = b;
        }
        atomicMax(&max_end, end);
    }
    __syncthreads();
    if (threadIdx.x == 0) *row_count_out = max_end;
}

// 5120 BF16 = 640 16-byte vectors per row; 128 threads take 5 each.
constexpr int kGatherThreads = 128;
constexpr int kRowVectors = 5120 * 2 / 16;

__global__ void __launch_bounds__(kGatherThreads) gather_rows_kernel(const __grid_constant__ GatherRowsParams p) {
    pdl_wait();
    pdl_trigger();
    const std::uint32_t count = *p.out_count;
    for (std::uint32_t i = blockIdx.x; i < count; i += gridDim.x) {
        const auto* source = reinterpret_cast<const uint4*>(p.x + static_cast<std::size_t>(p.out_rows[i]) * p.x_stride);
        auto* target = reinterpret_cast<uint4*>(p.y + static_cast<std::size_t>(i) * p.y_stride);
        uint4 v[kRowVectors / kGatherThreads];
#pragma unroll
        for (int k = 0; k < kRowVectors / kGatherThreads; ++k) v[k] = source[threadIdx.x + k * kGatherThreads];
#pragma unroll
        for (int k = 0; k < kRowVectors / kGatherThreads; ++k) target[threadIdx.x + k * kGatherThreads] = v[k];
    }
}

template <class Params>
cudaError_t launch(void (*kernel)(Params), const Params& p, unsigned ctas, unsigned threads, int cluster, bool pdl,
                   cudaStream_t stream, bool explicit_cluster = false) {
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(ctas);
    config.blockDim = dim3(threads);
    config.stream = stream;
    cudaLaunchAttribute attributes[2]{};
    int count = 0;
    if (cluster > 1 || explicit_cluster) {
        attributes[count].id = cudaLaunchAttributeClusterDimension;
        attributes[count].val.clusterDim.x = static_cast<unsigned>(cluster);
        attributes[count].val.clusterDim.y = 1;
        attributes[count].val.clusterDim.z = 1;
        ++count;
    }
    if (pdl) {
        attributes[count].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attributes[count].val.programmaticStreamSerializationAllowed = 1;
        ++count;
    }
    config.attrs = attributes;
    config.numAttrs = count;
    return cudaLaunchKernelEx(&config, kernel, p);
}

template <int C, int Tp, class Params>
constexpr auto row_kernel() {
    if constexpr (std::is_same_v<Params, SampleRowsParams>) return sample_rows_kernel<C, Tp>;
    else return verify_greedy_kernel<C, Tp>;
}

template <int C, class Kernel>
cudaError_t set_cluster_attribute(Kernel kernel) {
    if constexpr (C > 8) {
        return cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    }
    return cudaSuccess;
}

template <int C, class Kernel>
cudaError_t resident_clusters(Kernel kernel, unsigned& limit) {
    auto status = set_cluster_attribute<C>(kernel);
    if (status != cudaSuccess) return status;
    cudaLaunchAttribute attribute{};
    attribute.id = cudaLaunchAttributeClusterDimension;
    attribute.val.clusterDim = {C, 1, 1};
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(kTargetCtas / C * C);
    config.blockDim = dim3(kThreads);
    config.attrs = &attribute;
    config.numAttrs = 1;
    int active = 0;
    status = cudaOccupancyMaxActiveClusters(&active, kernel, &config);
    if (status != cudaSuccess) return status;
    if (active <= 0) return cudaErrorInvalidConfiguration;
    limit = static_cast<unsigned>(active);
    return cudaSuccess;
}

template <int C>
constexpr int cluster_index() {
    int index = 0;
    for (int c = 1; c < C; c *= 2) ++index;
    return index;
}

template <int C, int Tp>
std::atomic<unsigned>& verify_stochastic_limit_cache(int device) {
    static std::atomic<unsigned> limits[64]{};
    return limits[device];
}

template <int Tp, int... Cs>
cudaError_t prepare_limits(HeadExchangeLaunchLimits& limits, std::integer_sequence<int, Cs...>) {
    int device = 0;
    (void)cudaGetDevice(&device);
    cudaError_t status = cudaSuccess;
    const auto prepare = [&](auto size) {
        constexpr int c = decltype(size)::value;
        constexpr int i = cluster_index<c>();
        status = resident_clusters<c>(row_kernel<c, Tp, SampleRowsParams>(), limits.sample[i]);
        if (status != cudaSuccess) return false;
        status = resident_clusters<c>(row_kernel<c, Tp, VerifyParams>(), limits.verify[i]);
        if (status != cudaSuccess) return false;
        unsigned stoch_lim = 0;
        status = resident_clusters<c>(verify_stochastic_kernel<c, Tp>, stoch_lim);
        if (status != cudaSuccess) return false;
        if (device >= 0 && device < 64) {
            verify_stochastic_limit_cache<c, Tp>(device).store(stoch_lim, std::memory_order_release);
        }
        return true;
    };
    (void)(prepare(std::integral_constant<int, Cs>{}) && ...);
    return status;
}

template <int C, int Tp, class Params>
cudaError_t launch_rows(const Params& p, bool pdl, cudaStream_t stream) {
    const auto kernel = row_kernel<C, Tp, Params>();
    unsigned clusters = std::max(1u, std::min(p.row_capacity, static_cast<unsigned>(kTargetCtas / C)));
    if constexpr (Tp > 1) {
        const auto& limits = p.exchange.limits;
        const auto* table = std::is_same_v<Params, SampleRowsParams> ? limits.sample : limits.verify;
        unsigned limit = table[cluster_index<C>()];
        if (limit == 0) {
            const auto status = resident_clusters<C>(kernel, limit);
            if (status != cudaSuccess) return status;
        }
        clusters = std::min(clusters, limit);
    } else {
        const auto status = set_cluster_attribute<C>(kernel);
        if (status != cudaSuccess) return status;
    }
    return launch(kernel, p, clusters * C, kThreads, C, pdl, stream, Tp > 1);
}

template <int Tp, class Params>
cudaError_t dispatch_rows(const Params& p, int cluster_ctas, bool pdl, cudaStream_t stream) {
    if constexpr (Tp > 1) {
        const auto& view = p.exchange;
        if (view.tp != Tp || view.rank < 0 || view.rank >= Tp || view.uses == nullptr || view.arena == nullptr ||
            p.row_capacity > view.row_capacity || p.logits.vocab_begin < 0 ||
            p.logits.width > kVocab - p.logits.vocab_begin) {
            return cudaErrorInvalidValue;
        }
        for (int q = 0; q < Tp; ++q) {
            if (view.inbox[q] == nullptr) return cudaErrorInvalidValue;
        }
    }

    switch (cluster_ctas) {
        case 1: return launch_rows<1, Tp>(p, pdl, stream);
        case 2: return launch_rows<2, Tp>(p, pdl, stream);
        case 4: return launch_rows<4, Tp>(p, pdl, stream);
        case 8: return launch_rows<8, Tp>(p, pdl, stream);
        case 16: return launch_rows<16, Tp>(p, pdl, stream);
        default: return cudaErrorInvalidValue;
    }
}

template <class Params>
cudaError_t dispatch_tp(const Params& p, int cluster_ctas, bool pdl, cudaStream_t stream) {
    switch (p.tp) {
        case 1: return dispatch_rows<1>(p, cluster_ctas, pdl, stream);
        case 2: return dispatch_rows<2>(p, cluster_ctas, pdl, stream);
        case 4: return dispatch_rows<4>(p, cluster_ctas, pdl, stream);
        case 8: return dispatch_rows<8>(p, cluster_ctas, pdl, stream);
        default: return cudaErrorInvalidValue;
    }
}

template <int C, int Tp>
cudaError_t launch_verify_stochastic_cluster(const VerifyStochasticParams& p, bool pdl, cudaStream_t stream) {
    const auto kernel = verify_stochastic_kernel<C, Tp>;
    int device = 0;
    (void)cudaGetDevice(&device);
    unsigned limit = (device >= 0 && device < 64)
        ? verify_stochastic_limit_cache<C, Tp>(device).load(std::memory_order_acquire)
        : 0u;
    if (limit == 0u) {
        const auto status = resident_clusters<C>(kernel, limit);
        if (status != cudaSuccess) return status;
        if (device >= 0 && device < 64) {
            verify_stochastic_limit_cache<C, Tp>(device).store(limit, std::memory_order_release);
        }
    }
    unsigned clusters = std::max(1u, std::min(p.request_capacity, static_cast<unsigned>(kTargetCtas / C)));
    clusters = std::min(clusters, limit);
    return launch(kernel, p, clusters * C, kThreads, C, pdl, stream, Tp > 1);
}

template <int Tp>
cudaError_t launch_verify_stochastic(const VerifyStochasticParams& p, bool pdl, cudaStream_t stream) {
    if constexpr (Tp > 1) {
        const auto& view = p.exchange;
        if (view.tp != Tp || view.rank < 0 || view.rank >= Tp || view.uses == nullptr || view.arena == nullptr ||
            p.row_capacity > view.row_capacity || p.logits.vocab_begin < 0 ||
            p.logits.width > kVocab - p.logits.vocab_begin) {
            return cudaErrorInvalidValue;
        }
        for (int q = 0; q < Tp; ++q) {
            if (view.inbox[q] == nullptr) return cudaErrorInvalidValue;
        }
    }
    if (p.request_capacity <= 8) return launch_verify_stochastic_cluster<16, Tp>(p, pdl, stream);
    if (p.request_capacity <= 16) return launch_verify_stochastic_cluster<8, Tp>(p, pdl, stream);
    if (p.request_capacity <= 32) return launch_verify_stochastic_cluster<4, Tp>(p, pdl, stream);
    if (p.request_capacity <= 64) return launch_verify_stochastic_cluster<2, Tp>(p, pdl, stream);
    return launch_verify_stochastic_cluster<1, Tp>(p, pdl, stream);
}

bool shard_ok(const LogitsShard& s) {
    return s.data != nullptr && s.width > 0 && s.width % 4 == 0 && s.row_stride % 4 == 0 && s.vocab_begin % 4 == 0 &&
           (reinterpret_cast<std::uintptr_t>(s.data) & 15u) == 0;
}

}  // namespace

cudaError_t prepare_exchange_kernels(int tp, HeadExchangeLaunchLimits& limits) {
    using ClusterSizes = std::integer_sequence<int, 1, 2, 4, 8, 16>;
    switch (tp) {
        case 2: return prepare_limits<2>(limits, ClusterSizes{});
        case 4: return prepare_limits<4>(limits, ClusterSizes{});
        case 8: return prepare_limits<8>(limits, ClusterSizes{});
        default: return cudaErrorInvalidValue;
    }
}

std::size_t verify_workspace_bytes(std::uint32_t row_capacity, std::uint32_t request_capacity) {
    const std::size_t token_bytes = (static_cast<std::size_t>(row_capacity) * sizeof(TokenId) + 255) & ~std::size_t{255};
    return token_bytes + static_cast<std::size_t>(request_capacity) * sizeof(std::uint32_t);
}

cudaError_t build_verify_row_map(const QuerySpan* query_spans, const std::uint32_t* request_count,
                                 std::uint32_t request_capacity, std::uint32_t row_capacity,
                                 std::size_t draft_row_stride,
                                 std::uint32_t* row_count_out, std::uint32_t* row_requests_out,
                                 cudaStream_t stream) {
    if (!query_spans || !row_count_out || !row_requests_out || request_capacity == 0 || row_capacity == 0) {
        return cudaErrorInvalidValue;
    }
    build_verify_row_map_kernel<<<1, 128, 0, stream>>>(
        query_spans, request_count, request_capacity, row_capacity, draft_row_stride, row_count_out, row_requests_out);
    return cudaGetLastError();
}

cudaError_t sample_rows(const SampleRowsParams& p, int cluster_ctas, bool pdl, cudaStream_t stream) {
    if (!shard_ok(p.logits) || p.row_count == nullptr || p.next_tokens == nullptr || p.row_capacity == 0) {
        return cudaErrorInvalidValue;
    }
    const bool has_rng = (p.rng != nullptr) || (p.rng_seeds != nullptr && p.rng_counters != nullptr);
    if (p.temperatures != nullptr && !has_rng) return cudaErrorInvalidValue;
    return dispatch_tp(p, cluster_ctas, pdl, stream);
}

cudaError_t verify_greedy(const VerifyParams& p, int cluster_ctas, bool pdl, cudaStream_t stream) {
    if (!shard_ok(p.logits) || p.row_count == nullptr || p.row_capacity == 0 || p.query_spans == nullptr ||
        p.row_requests == nullptr || p.draft_tokens.data == nullptr ||
        p.accepted_counts == nullptr || p.sampled_tokens == nullptr || p.workspace == nullptr) {
        return cudaErrorInvalidValue;
    }
    return dispatch_tp(p, cluster_ctas, pdl, stream);
}

cudaError_t verify_stochastic(const VerifyStochasticParams& p, bool pdl, cudaStream_t stream) {
    if (!shard_ok(p.logits) || p.request_count == nullptr || p.request_capacity == 0 || p.row_capacity == 0 ||
        p.query_spans == nullptr || p.draft_tokens.data == nullptr || p.accepted_counts == nullptr ||
        p.sampled_tokens == nullptr) {
        return cudaErrorInvalidValue;
    }
    if (p.q_logits != nullptr &&
        ((reinterpret_cast<std::uintptr_t>(p.q_logits) & 15u) != 0u ||
         p.q_logits_req_stride_steps == 0 || (p.q_logits_row_stride % 4) != 0)) {
        return cudaErrorInvalidValue;
    }
    if (p.q_stats != nullptr && p.q_stats_req_stride_steps == 0) {
        return cudaErrorInvalidValue;
    }
    switch (p.tp) {
        case 1: return launch_verify_stochastic<1>(p, pdl, stream);
        case 2: return launch_verify_stochastic<2>(p, pdl, stream);
        case 4: return launch_verify_stochastic<4>(p, pdl, stream);
        case 8: return launch_verify_stochastic<8>(p, pdl, stream);
        default: return cudaErrorInvalidValue;
    }
}

cudaError_t gather_rows(const GatherRowsParams& p, bool pdl, cudaStream_t stream) {
    if (p.x == nullptr || p.y == nullptr || p.out_rows == nullptr || p.out_count == nullptr || p.out_capacity == 0 ||
        p.x_stride % 8 != 0 || p.y_stride % 8 != 0) {
        return cudaErrorInvalidValue;
    }
    const unsigned ctas = std::min(p.out_capacity, 1024u);
    return launch(gather_rows_kernel, p, ctas, kGatherThreads, 1, pdl, stream);
}

// ---------------------------------------------------------------- checks

SamplingCheck check_request_sampling(const RequestSampling& r) {
    if (!std::isfinite(r.temperature) || r.temperature < 0.0f) return SamplingCheck::bad_temperature;
    if (r.draft_temperature >= 0.0f ? !std::isfinite(r.draft_temperature) : std::isnan(r.draft_temperature)) {
        return SamplingCheck::bad_draft_temperature;
    }
    if (r.top_k > 0 && r.top_k < kVocab) return SamplingCheck::top_k_unsupported;
    if (r.top_p != 1.0f) return SamplingCheck::top_p_unsupported;
    if (r.min_p != 0.0f) return SamplingCheck::min_p_unsupported;
    if (r.repetition_penalty != 1.0f || r.presence_penalty != 0.0f || r.frequency_penalty != 0.0f) {
        return SamplingCheck::penalty_unsupported;
    }
    if (r.logit_bias) return SamplingCheck::logit_bias_unsupported;
    if (r.structured_output) return SamplingCheck::structured_output_unsupported;
    if (r.logprobs >= 0) return SamplingCheck::logprobs_unsupported;
    return SamplingCheck::ok;
}

const char* describe(SamplingCheck check) {
    switch (check) {
        case SamplingCheck::ok: return "ok";
        case SamplingCheck::bad_temperature: return "temperature must be finite and >= 0";
        case SamplingCheck::bad_draft_temperature: return "draft temperature must be finite";
        case SamplingCheck::top_k_unsupported: return "top-k is not supported";
        case SamplingCheck::top_p_unsupported: return "top-p is not supported";
        case SamplingCheck::min_p_unsupported: return "min-p is not supported";
        case SamplingCheck::penalty_unsupported: return "repetition, presence and frequency penalties are not supported";
        case SamplingCheck::logit_bias_unsupported: return "logit bias is not supported";
        case SamplingCheck::structured_output_unsupported: return "structured output is not supported";
        case SamplingCheck::logprobs_unsupported: return "logprobs are not supported";
    }
    return "unknown";
}

}  // namespace deepseek_v41::kernels::sm90a::sample
