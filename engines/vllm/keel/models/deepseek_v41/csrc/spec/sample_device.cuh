#pragma once

// Device components of the row-wise H2 kernels: the shard scan that turns
// one row of logits into its best key, and the CTA / cluster reductions.

#include "sample_contract.h"

#include <cooperative_groups.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace deepseek_v41::kernels::sm90a::sample {

inline constexpr unsigned kFullMask = 0xffffffffu;

__device__ __forceinline__ std::uint64_t key_max(std::uint64_t a, std::uint64_t b) { return a > b ? a : b; }

__device__ __forceinline__ std::uint64_t warp_key_max(std::uint64_t key) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) key = key_max(key, __shfl_xor_sync(kFullMask, key, offset));
    return key;
}

// Read-once logits: streaming load, evict first.
__device__ __forceinline__ float4 load_logits(const float4* address) { return __ldcs(address); }

// How a row turns logits into scores.
struct RowScore {
    bool random = false;
    float temperature = 1.0f;  // max(t, kMinTemperature) when random
    std::uint64_t seed = 0;
    std::uint32_t position = 0;
    std::uint32_t domain = kDomainTarget;
    std::uint32_t round = 0;
    bool has_shift = false;
    float raw_shift = 0.0f;
};

__device__ __forceinline__ float unorder_score_bits(std::uint32_t ord) {
    if (ord == 0xffffffffu) return __uint_as_float(0x7fc00000u);
    const std::uint32_t bits = (ord & 0x80000000u) ? (ord & 0x7fffffffu) : ~ord;
    return __uint_as_float(bits);
}

__device__ __forceinline__ bool gumbel_word_needs_shift(std::uint64_t g_word) {
    const std::uint32_t sc_ord = exchange_score(g_word);
    if (sc_ord == kShiftNeededScore) return true;
    const float sc = unorder_score_bits(sc_ord);
    return isfinite(sc) && fabsf(sc) > kUnshiftedGumbelLimit;
}

// Best key over float4 vectors [vec_begin, vec_end) of a row; `first_id` is
// the global token of vector 0.
template <int Threads, int Unroll>
__device__ __forceinline__ std::uint64_t scan_row(const float4* row, int vec_begin, int vec_end, std::int32_t first_id,
                                                  const RowScore& score) {
    std::uint64_t best = kEmptyKey;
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
                const std::uint32_t id0 = static_cast<std::uint32_t>(first_id + 4 * vec);
                float s[4] = {v[u].x, v[u].y, v[u].z, v[u].w};
                if (score.random) {
                    const Philox4 words = philox4x32_10(id0 >> 2, score.position, score.domain, score.round, score.seed);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float x = s[i];
                        if (isfinite(x)) {
                            const float sc = score.has_shift
                                ? __fdiv_rn(__fsub_rn(x, score.raw_shift), score.temperature)
                                : __fdiv_rn(x, score.temperature);
                            if (!score.has_shift && !isfinite(sc)) {
                                best = key_max(best, kShiftNeededKey);
                                continue;
                            }
                            const float val = isfinite(sc) ? __fadd_rn(sc, gumbel_from_word(words.v[i])) : sc;
                            best = key_max(best, make_key(__float_as_uint(val), id0 + i));
                        } else {
                            best = key_max(best, make_key(__float_as_uint(x), id0 + i));
                        }
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 4; ++i) best = key_max(best, make_key(__float_as_uint(s[i]), id0 + i));
                }
            }
        }
    }
    return best;
}

// Maximum finite raw logit key over [vec_begin, vec_end), ignoring +/-Inf and NaN.
template <int Threads, int Unroll>
__device__ __forceinline__ std::uint64_t scan_row_finite_raw_max(const float4* row, int vec_begin, int vec_end,
                                                                 std::int32_t first_id) {
    std::uint64_t best = kEmptyKey;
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
                const std::uint32_t id0 = static_cast<std::uint32_t>(first_id + 4 * vec);
                const float s[4] = {v[u].x, v[u].y, v[u].z, v[u].w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (isfinite(s[i])) best = key_max(best, make_key(__float_as_uint(s[i]), id0 + i));
                }
            }
        }
    }
    return best;
}

// CTA maximum, valid in thread 0. `scratch` holds one key per warp.
template <int Threads>
__device__ __forceinline__ std::uint64_t cta_key_max(std::uint64_t key, std::uint64_t* scratch) {
    constexpr int kWarps = Threads / 32;
    key = warp_key_max(key);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    if ((threadIdx.x & 31) == 0) scratch[warp] = key;
    asm volatile("barrier.sync 0;" ::: "memory");
    if (threadIdx.x == 0) {
#pragma unroll
        for (int w = 1; w < kWarps; ++w) key = key_max(key, scratch[w]);
    }
    return key;
}

}  // namespace deepseek_v41::kernels::sm90a::sample
