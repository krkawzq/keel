#pragma once

// Hierarchical Page-Envelope Two-Stage Coarse-to-Fine Pruning Kernels
// (Prefill P2 G=32 + Decode/Verify D3 4-WG Parallel) for SM90a Lightning Indexer.
//
// Included by `indexer_full_scan_prefill.cu` (shares WGMMA, FP16 codec, select, and TP helpers).

#include "indexer/indexer_full_scan.h"
#include "indexer/indexer_page_envelope.h"
#include "indexer/indexer_select.cuh"
#include "indexer/indexer_tp_device.cuh"
#include "indexer/indexer_tp_exchange.h"
#include "indexer/indexer_wgmma.cuh"

#include <cuda_fp16.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <unordered_set>

namespace keel_deepseek_v41::indexer {
namespace env_scan {

inline constexpr int kEnvMathWgs = 4;
inline constexpr int kEnvMathThreads = 512;
inline constexpr int kEnvCtaThreads = 640;  // 4 math WGs + 1 TMA producer WG
inline constexpr int kEnvMathBar = 1;
inline constexpr int kEnvTmaStages = 3;
inline constexpr int kEnvHistBins = 1024;
inline constexpr int kEnvDecPosCap = 2048;
inline constexpr int kEnvDecCompactTrigger = 1024;
inline constexpr int kEnvDecCompactTarget = 512;
inline constexpr int kEnvDecCheckSteps = 4;
inline constexpr int kEnvDecBlkOverCap = 256;
inline constexpr int kEnvDecBlkCap = kMaxCandidateBlocks + kEnvDecBlkOverCap;  // 2304 <= 2560

__device__ __forceinline__ void env_ws_barrier(int id, int threads) {
    asm volatile("barrier.sync %0, %1;" :: "r"(id), "r"(threads) : "memory");
}

__device__ __forceinline__ int env_ctz_u32(std::uint32_t v) {
    return __ffs(static_cast<int>(v)) - 1;
}

__host__ __device__ __forceinline__ std::size_t env_align_up(std::size_t n, std::size_t a) {
    return (n + a - 1u) & ~(a - 1u);
}

// IEEE FP16 score codec for TopM Stage-2 score staging (2 B/score, 2x L2 capacity).
__device__ __forceinline__ std::uint16_t env_encode_fp16(float v) {
    if (!(v == v)) return 0xffffu;
    if (v == INFINITY) return 0x7c00u;
    const float c = fminf(fmaxf(v, -65504.0f), 65504.0f) + 0.0f;
    std::uint16_t h = static_cast<std::uint16_t>(__half_as_ushort(__float2half_rn(c)));
    if ((h & 0x7fffu) == 0u) {
        h = (c == 0.0f) ? 0x0000u : ((c > 0.0f) ? 0x0001u : 0x8001u);
    }
    return h;
}

__device__ __forceinline__ std::uint32_t env_fp16_order_key(std::uint16_t h) {
    // Strictly monotonic 16-bit order key in [1..65535]; 0 reserved for invalid (0xffffu).
    if (h == 0xffffu || (h & 0x7fffu) > 0x7c00u) return 0u;
    if (h == 0x8000u) h = 0x0000u;
    return (h & 0x8000u) ? static_cast<std::uint32_t>((~h) & 0x7fffu) + 1u
                         : static_cast<std::uint32_t>(h) + 0x8001u;
}

__device__ __forceinline__ float env_decode_fp16(std::uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

// Linear-channel Q builder for Stage 1 Page-Envelope WGMMA:
// Folds MXFP4 Q -> E4M3FN in plain channel order [0..127] (matching env_data[p, 0..127]),
// writing BOTH `q_panel` and `q_abs_panel` (`q & 0x7f7f7f7fu`) simultaneously.
__device__ void build_q_smem_linear_with_abs(std::uint8_t* q_panel,
                                             std::uint8_t* q_abs_panel,
                                             float* weights_smem,
                                             const FoldTable& fold,
                                             const IndexerFullScanParams& p,
                                             std::int32_t row,
                                             int n_offset,
                                             int t) {
    const int head = t >> 2;
    const int k_step = t & 3;

    const std::uint8_t* q_row = p.q_packed + static_cast<std::int64_t>(row) * p.q_packed_row_stride;
    const std::uint32_t* s_row = p.q_scales + static_cast<std::int64_t>(row) * p.q_scales_row_stride;
    const float* w_row = p.weights + static_cast<std::int64_t>(row) * p.weights_row_stride;

    const std::uint32_t sw = s_row[head];
    const std::uint32_t emax = max_scale_exp(sw);
    const std::uint32_t diff = scale_diff_clamped(sw, emax, k_step);
    const std::uint32_t lo = fold.lo[diff];
    const std::uint32_t hi = fold.hi[diff];

    const uint4 raw = *reinterpret_cast<const uint4*>(q_row + head * kPackedBytesPerHead + k_step * 16);
    const uint2 f0 = fold_group8(raw.x, lo, hi);
    const uint2 f1 = fold_group8(raw.y, lo, hi);
    const uint2 f2 = fold_group8(raw.z, lo, hi);
    const uint2 f3 = fold_group8(raw.w, lo, hi);

    const uint4 q0 = make_uint4(f0.x, f0.y, f1.x, f1.y);
    const uint4 q1 = make_uint4(f2.x, f2.y, f3.x, f3.y);
    const uint4 qa0 = make_uint4(q0.x & 0x7f7f7f7fu, q0.y & 0x7f7f7f7fu, q0.z & 0x7f7f7f7fu, q0.w & 0x7f7f7f7fu);
    const uint4 qa1 = make_uint4(q1.x & 0x7f7f7f7fu, q1.y & 0x7f7f7f7fu, q1.z & 0x7f7f7f7fu, q1.w & 0x7f7f7f7fu);

    const int n = n_offset + head;
    const int off0 = swizzle128(n, 32 * k_step);
    const int off1 = swizzle128(n, 32 * k_step + 16);
    *reinterpret_cast<uint4*>(q_panel + off0) = q0;
    *reinterpret_cast<uint4*>(q_panel + off1) = q1;
    *reinterpret_cast<uint4*>(q_abs_panel + off0) = qa0;
    *reinterpret_cast<uint4*>(q_abs_panel + off1) = qa1;

    if (k_step == 0) {
        weights_smem[head] = w_row[head] * ue8m0_to_float(emax);
    }
}

__device__ void zero_q_smem_linear_with_abs(std::uint8_t* q_panel,
                                            std::uint8_t* q_abs_panel,
                                            float* weights_smem,
                                            int n_offset,
                                            int t) {
    const int head = t >> 2;
    const int k_step = t & 3;
    const int n = n_offset + head;
    const int off0 = swizzle128(n, 32 * k_step);
    const int off1 = swizzle128(n, 32 * k_step + 16);
    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(q_panel + off0) = z;
    *reinterpret_cast<uint4*>(q_panel + off1) = z;
    *reinterpret_cast<uint4*>(q_abs_panel + off0) = z;
    *reinterpret_cast<uint4*>(q_abs_panel + off1) = z;
    if (k_step == 0 && weights_smem != nullptr) weights_smem[head] = 0.0f;
}

// Direct-channel Q builder for Stage 2 MXFP4 WGMMA.
__device__ void build_q_smem_direct(std::uint8_t* q_panel,
                                    float* weights_smem,
                                    const FoldTable& fold,
                                    const IndexerFullScanParams& p,
                                    std::int32_t row,
                                    int n_offset,
                                    int t) {
    const int head = t >> 2;
    const int k_step = t & 3;
    const std::uint8_t* q_row = p.q_packed + static_cast<std::int64_t>(row) * p.q_packed_row_stride;
    const std::uint32_t* s_row = p.q_scales + static_cast<std::int64_t>(row) * p.q_scales_row_stride;
    const float* w_row = p.weights + static_cast<std::int64_t>(row) * p.weights_row_stride;

    const std::uint32_t sw = s_row[head];
    const std::uint32_t emax = max_scale_exp(sw);
    const std::uint8_t* q_head = q_row + head * kPackedBytesPerHead;
    uint4 all[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        all[g] = *reinterpret_cast<const uint4*>(q_head + g * 16);
    }

    auto nibble_at = [&](int channel) -> std::uint32_t {
        const int g = channel >> 5;
        uint4 v = (g == 0) ? all[0] : ((g == 1) ? all[1] : ((g == 2) ? all[2] : all[3]));
        const int in_group = channel & 31;
        const int wi = in_group >> 3;
        std::uint32_t word = (wi == 0) ? v.x : ((wi == 1) ? v.y : ((wi == 2) ? v.z : v.w));
        return (word >> (4 * (in_group & 7))) & 0xfu;
    };

    std::uint32_t out[8];
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        std::uint32_t packed = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int ch = direct_slot_channel(k_step, 4 * w + j);
            const int g = ch >> 5;
            const std::uint32_t diff = scale_diff_clamped(sw, emax, g);
            const std::uint32_t lo = fold.lo[diff];
            const std::uint32_t hi = fold.hi[diff];
            const std::uint32_t code = nibble_at(ch);
            const std::uint32_t mag = code & 7u;
            std::uint32_t byte = ((mag < 4u ? lo : hi) >> (8 * (mag & 3u))) & 0xffu;
            if (code & 8u) byte |= 0x80u;
            packed |= byte << (8 * j);
        }
        out[w] = packed;
    }

    const int n = n_offset + head;
    *reinterpret_cast<uint4*>(q_panel + swizzle128(n, 32 * k_step)) =
        make_uint4(out[0], out[1], out[2], out[3]);
    *reinterpret_cast<uint4*>(q_panel + swizzle128(n, 32 * k_step + 16)) =
        make_uint4(out[4], out[5], out[6], out[7]);

    if (k_step == 0) {
        weights_smem[head] = w_row[head] * ue8m0_to_float(emax);
    }
}

__device__ void zero_q_smem_direct(std::uint8_t* q_panel,
                                   float* weights_smem,
                                   int n_offset,
                                   int t) {
    const int head = t >> 2;
    const int k_step = t & 3;
    const int n = n_offset + head;
    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(q_panel + swizzle128(n, 32 * k_step)) = z;
    *reinterpret_cast<uint4*>(q_panel + swizzle128(n, 32 * k_step + 16)) = z;
    if (k_step == 0 && weights_smem != nullptr) weights_smem[head] = 0.0f;
}

__device__ __forceinline__ void env_reduce_row_fp32_exact(const float* acc_base,
                                                          const float* weights_row,
                                                          int quad,
                                                          float ksc0,
                                                          float ksc1,
                                                          float& score0,
                                                          float& score1) {
    float p0 = 0.0f;
    float p1 = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int base = 4 * j;
        const float w_even = weights_row[8 * j + 2 * quad];
        const float w_odd = weights_row[8 * j + 2 * quad + 1];
        p0 = fmaf(w_even, fmaxf(acc_base[base], 0.0f), p0);
        p0 = fmaf(w_odd, fmaxf(acc_base[base + 1], 0.0f), p0);
        p1 = fmaf(w_even, fmaxf(acc_base[base + 2], 0.0f), p1);
        p1 = fmaf(w_odd, fmaxf(acc_base[base + 3], 0.0f), p1);
    }
    p0 += __shfl_xor_sync(0xffffffffu, p0, 1);
    p1 += __shfl_xor_sync(0xffffffffu, p1, 1);
    p0 += __shfl_xor_sync(0xffffffffu, p0, 2);
    p1 += __shfl_xor_sync(0xffffffffu, p1, 2);
    score0 = p0 * ksc0 + 0.0f;
    score1 = p1 * ksc1 + 0.0f;
}

__device__ __forceinline__ void env_reduce_row_bound(const float* acc_mid,
                                                     const float* acc_rad,
                                                     const float* weights_row,
                                                     int quad,
                                                     float msc0,
                                                     float rsc0,
                                                     float msc1,
                                                     float rsc1,
                                                     float alpha,
                                                     bool use_rad,
                                                     bool is_strict,
                                                     float& ub0,
                                                     float& ub1,
                                                     float& mid0,
                                                     float& mid1) {
    float u0 = 0.0f, u1 = 0.0f;
    float m0 = 0.0f, m1 = 0.0f;
    const float ar0 = use_rad ? (is_strict ? __fmul_ru(alpha, rsc0) : (alpha * rsc0)) : 0.0f;
    const float ar1 = use_rad ? (is_strict ? __fmul_ru(alpha, rsc1) : (alpha * rsc1)) : 0.0f;
    bool bad0 = is_strict && (!isfinite(msc0) || !isfinite(ar0));
    bool bad1 = is_strict && (!isfinite(msc1) || !isfinite(ar1));
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int base = 4 * j;
        const float we = weights_row[8 * j + 2 * quad];
        const float wo = weights_row[8 * j + 2 * quad + 1];

        const float am0e = acc_mid[base];
        const float am0o = acc_mid[base + 1];
        const float am1e = acc_mid[base + 2];
        const float am1o = acc_mid[base + 3];

        const float dm0e = am0e * msc0;
        const float dm0o = am0o * msc0;
        const float dm1e = am1e * msc1;
        const float dm1o = am1o * msc1;

        m0 = fmaf(we, fmaxf(dm0e, 0.0f), m0);
        m0 = fmaf(wo, fmaxf(dm0o, 0.0f), m0);
        m1 = fmaf(we, fmaxf(dm1e, 0.0f), m1);
        m1 = fmaf(wo, fmaxf(dm1o, 0.0f), m1);

        if (use_rad) {
            const float ar0e = acc_rad[base];
            const float ar0o = acc_rad[base + 1];
            const float ar1e = acc_rad[base + 2];
            const float ar1o = acc_rad[base + 3];
            if (is_strict) {
                if (!isfinite(we) || !isfinite(wo) ||
                    !isfinite(am0e) || !isfinite(am0o) ||
                    !isfinite(ar0e) || !isfinite(ar0o)) {
                    bad0 = true;
                }
                if (!isfinite(we) || !isfinite(wo) ||
                    !isfinite(am1e) || !isfinite(am1o) ||
                    !isfinite(ar1e) || !isfinite(ar1o)) {
                    bad1 = true;
                }
                auto accum_strict = [](float w, float am, float msc, float ar_v, float ar_s, float acc) -> float {
                    float dr_hi = __fmul_ru(fmaxf(ar_v, 0.0f), ar_s);
                    if (w >= 0.0f) {
                        const float dm_hi = __fmul_ru(am, msc);
                        dr_hi = __fmaf_ru(dr_hi, 1.0009765625f, __fmul_ru(fabsf(dm_hi), 0.0009765625f));
                        return __fmaf_ru(w, fmaxf(__fadd_ru(dm_hi, dr_hi), 0.0f), acc);
                    } else {
                        const float dm_lo = __fmul_rd(am, msc);
                        dr_hi = __fmaf_ru(dr_hi, 1.0009765625f, __fmul_ru(fabsf(dm_lo), 0.0009765625f));
                        return __fmaf_ru(w, fmaxf(__fsub_rd(dm_lo, dr_hi), 0.0f), acc);
                    }
                };
                u0 = accum_strict(we, am0e, msc0, ar0e, ar0, u0);
                u0 = accum_strict(wo, am0o, msc0, ar0o, ar0, u0);
                u1 = accum_strict(we, am1e, msc1, ar1e, ar1, u1);
                u1 = accum_strict(wo, am1o, msc1, ar1o, ar1, u1);
            } else {
                const float dr0e = ar0e * ar0;
                const float dr0o = ar0o * ar0;
                const float dr1e = ar1e * ar1;
                const float dr1o = ar1o * ar1;
                const float b0e = (we >= 0.0f) ? (dm0e + dr0e) : (dm0e - dr0e);
                const float b0o = (wo >= 0.0f) ? (dm0o + dr0o) : (dm0o - dr0o);
                const float b1e = (we >= 0.0f) ? (dm1e + dr1e) : (dm1e - dr1e);
                const float b1o = (wo >= 0.0f) ? (dm1o + dr1o) : (dm1o - dr1o);
                u0 = fmaf(we, fmaxf(b0e, 0.0f), u0);
                u0 = fmaf(wo, fmaxf(b0o, 0.0f), u0);
                u1 = fmaf(we, fmaxf(b1e, 0.0f), u1);
                u1 = fmaf(wo, fmaxf(b1o, 0.0f), u1);
            }
        }
    }
    m0 += __shfl_xor_sync(0xffffffffu, m0, 1);
    m1 += __shfl_xor_sync(0xffffffffu, m1, 1);
    m0 += __shfl_xor_sync(0xffffffffu, m0, 2);
    m1 += __shfl_xor_sync(0xffffffffu, m1, 2);
    if (use_rad) {
        if (is_strict) {
            u0 = __fadd_ru(u0, __shfl_xor_sync(0xffffffffu, u0, 1));
            u1 = __fadd_ru(u1, __shfl_xor_sync(0xffffffffu, u1, 1));
            u0 = __fadd_ru(u0, __shfl_xor_sync(0xffffffffu, u0, 2));
            u1 = __fadd_ru(u1, __shfl_xor_sync(0xffffffffu, u1, 2));
            std::uint32_t bad_bits = (bad0 ? 1u : 0u) | (bad1 ? 2u : 0u);
            bad_bits |= __shfl_xor_sync(0xffffffffu, bad_bits, 1);
            bad_bits |= __shfl_xor_sync(0xffffffffu, bad_bits, 2);
            ub0 = ((bad_bits & 1u) != 0u || !isfinite(u0)) ? INFINITY : (u0 + 0.0f);
            ub1 = ((bad_bits & 2u) != 0u || !isfinite(u1)) ? INFINITY : (u1 + 0.0f);
        } else {
            u0 += __shfl_xor_sync(0xffffffffu, u0, 1);
            u1 += __shfl_xor_sync(0xffffffffu, u1, 1);
            u0 += __shfl_xor_sync(0xffffffffu, u0, 2);
            u1 += __shfl_xor_sync(0xffffffffu, u1, 2);
            ub0 = u0 + 0.0f;
            ub1 = u1 + 0.0f;
        }
    } else {
        ub0 = m0 + 0.0f;
        ub1 = m1 + 0.0f;
    }
    mid0 = m0 + 0.0f;
    mid1 = m1 + 0.0f;
}

// ============================================================================
// Fast 512-thread 1024-bin exact threshold finder (3-pass 10+10+12 radix bits;
// Pass 1 spreads across 1024 bins with low contention; Passes 2-3 touch ~0.1%
// of elements!). Also supports 2-pass exact 16-bit FP16 threshold (10+6 bits).
// ============================================================================

struct EnvHistScratch {
    std::uint32_t hist[kEnvHistBins];  // 4 KB
    std::uint32_t kmin;
    std::uint32_t kmax;
    std::uint32_t out_cnt;
    std::uint32_t warp_scan[16];
};

// Fast single-warp descending scan over 1024 bins in `hs.hist[0..1023]`.
__device__ __forceinline__ void env_scan_desc_1024(EnvHistScratch& hs, std::uint32_t rem, int tid) {
    if (tid < 32) {
        const int lane = tid;
        std::uint32_t sum = 0u;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            sum += hs.hist[1023 - (lane * 32 + i)];
        }
        std::uint32_t incl = sum;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const std::uint32_t v = __shfl_up_sync(0xffffffffu, incl, o);
            if (lane >= o) incl += v;
        }
        const std::uint32_t before = incl - sum;
        if (before < rem && rem <= incl) {
            std::uint32_t acc = before;
            for (int i = 0; i < 32; ++i) {
                const int b = 1023 - (lane * 32 + i);
                const std::uint32_t c = hs.hist[b];
                if (acc + c >= rem) {
                    hs.kmin = static_cast<std::uint32_t>(b);
                    hs.out_cnt = acc;
                    break;
                }
                acc += c;
            }
        }
    }
    __syncthreads();
}

// Fast single-warp descending scan over 64 bins in `hs.hist[0..63]`.
__device__ __forceinline__ void env_scan_desc_64(EnvHistScratch& hs, std::uint32_t rem, int tid) {
    if (tid < 32) {
        const int lane = tid;
        const std::uint32_t c0 = hs.hist[63 - 2 * lane];
        const std::uint32_t c1 = hs.hist[63 - 2 * lane - 1];
        const std::uint32_t sum = c0 + c1;
        std::uint32_t incl = sum;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const std::uint32_t v = __shfl_up_sync(0xffffffffu, incl, o);
            if (lane >= o) incl += v;
        }
        const std::uint32_t before = incl - sum;
        if (before < rem && rem <= incl) {
            if (before + c0 >= rem) {
                hs.kmin = static_cast<std::uint32_t>(63 - 2 * lane);
                hs.out_cnt = before;
            } else {
                hs.kmin = static_cast<std::uint32_t>(63 - 2 * lane - 1);
                hs.out_cnt = before + c0;
            }
        }
    }
    __syncthreads();
}

__device__ __noinline__ std::uint32_t env_find_kth_fp32_512(
    const float* __restrict__ scores,
    std::uint32_t n,
    std::uint32_t keep,
    EnvHistScratch& hs,
    int tid) {
    if (n == 0u || keep == 0u) return 0xffffffffu;
    if (keep >= n) return 0u;

    std::uint32_t prefix = 0u;
    std::uint32_t rem = keep;

    // Pass 1: top 10 bits [31:22] -> 1024 bins.
    hs.hist[tid] = 0u;
    hs.hist[tid + 512] = 0u;
    __syncthreads();
    for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < n; i += kEnvMathThreads) {
        const float v = scores[i];
        if (v == v) {
            const std::uint32_t k = select::order_key(v);
            atomicAdd(&hs.hist[k >> 22], 1u);
        }
    }
    __syncthreads();
    env_scan_desc_1024(hs, rem, tid);
    rem -= hs.out_cnt;
    prefix = hs.kmin << 22;
    if (rem == 0u) return prefix;

    // Pass 2: middle 10 bits [21:12] -> 1024 bins (typically <0.2% of elements enter!).
    hs.hist[tid] = 0u;
    hs.hist[tid + 512] = 0u;
    __syncthreads();
    for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < n; i += kEnvMathThreads) {
        const float v = scores[i];
        if (v == v) {
            const std::uint32_t k = select::order_key(v);
            if ((k & 0xffc00000u) == prefix) {
                atomicAdd(&hs.hist[(k >> 12) & 0x3ffu], 1u);
            }
        }
    }
    __syncthreads();
    env_scan_desc_1024(hs, rem, tid);
    rem -= hs.out_cnt;
    prefix |= (hs.kmin << 12);
    if (rem == 0u) return prefix;

    // Pass 3: bits [11:6] -> 64 bins.
    if (tid < 64) hs.hist[tid] = 0u;
    __syncthreads();
    for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < n; i += kEnvMathThreads) {
        const float v = scores[i];
        if (v == v) {
            const std::uint32_t k = select::order_key(v);
            if ((k & 0xfffff000u) == prefix) {
                atomicAdd(&hs.hist[(k >> 6) & 0x3fu], 1u);
            }
        }
    }
    __syncthreads();
    env_scan_desc_64(hs, rem, tid);
    rem -= hs.out_cnt;
    prefix |= (hs.kmin << 6);
    if (rem == 0u) return prefix;

    // Pass 4: low 6 bits [5:0] -> 64 bins.
    if (tid < 64) hs.hist[tid] = 0u;
    __syncthreads();
    for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < n; i += kEnvMathThreads) {
        const float v = scores[i];
        if (v == v) {
            const std::uint32_t k = select::order_key(v);
            if ((k & 0xffffffc0u) == prefix) {
                atomicAdd(&hs.hist[k & 0x3fu], 1u);
            }
        }
    }
    __syncthreads();
    env_scan_desc_64(hs, rem, tid);
    prefix |= hs.kmin;
    return prefix;
}

__device__ __noinline__ std::uint32_t env_find_kth_fp16_512(
    const std::uint16_t* __restrict__ scores,
    std::uint32_t n,
    std::uint32_t keep,
    EnvHistScratch& hs,
    int tid) {
    if (n == 0u || keep == 0u) return 0xffffu;
    if (keep >= n) return 1u;

    // Pass 1: top 10 bits of 16-bit order_key -> 1024 bins.
    hs.hist[tid] = 0u;
    hs.hist[tid + 512] = 0u;
    __syncthreads();
    const std::uint32_t n2 = n >> 1;
    const std::uint32_t* scores2 = reinterpret_cast<const std::uint32_t*>(scores);
    for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < n2; i += kEnvMathThreads) {
        const std::uint32_t packed = scores2[i];
        const std::uint32_t k0 = env_fp16_order_key(static_cast<std::uint16_t>(packed & 0xffffu));
        const std::uint32_t k1 = env_fp16_order_key(static_cast<std::uint16_t>(packed >> 16));
        if (k0 != 0u) atomicAdd(&hs.hist[k0 >> 6], 1u);
        if (k1 != 0u) atomicAdd(&hs.hist[k1 >> 6], 1u);
    }
    if ((n & 1u) != 0u && tid == 0) {
        const std::uint32_t k = env_fp16_order_key(scores[n - 1u]);
        if (k != 0u) atomicAdd(&hs.hist[k >> 6], 1u);
    }
    __syncthreads();
    env_scan_desc_1024(hs, keep, tid);
    const std::uint32_t hi = hs.kmin;
    const std::uint32_t rem = keep - hs.out_cnt;
    if (rem == 0u) return hi << 6;

    // Pass 2: low 6 bits -> 64 bins.
    if (tid < 64) hs.hist[tid] = 0u;
    __syncthreads();
    for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < n2; i += kEnvMathThreads) {
        const std::uint32_t packed = scores2[i];
        const std::uint32_t k0 = env_fp16_order_key(static_cast<std::uint16_t>(packed & 0xffffu));
        const std::uint32_t k1 = env_fp16_order_key(static_cast<std::uint16_t>(packed >> 16));
        if (k0 != 0u && (k0 >> 6) == hi) atomicAdd(&hs.hist[k0 & 63u], 1u);
        if (k1 != 0u && (k1 >> 6) == hi) atomicAdd(&hs.hist[k1 & 63u], 1u);
    }
    if ((n & 1u) != 0u && tid == 0) {
        const std::uint32_t k = env_fp16_order_key(scores[n - 1u]);
        if (k != 0u && (k >> 6) == hi) atomicAdd(&hs.hist[k & 63u], 1u);
    }
    __syncthreads();
    env_scan_desc_64(hs, rem, tid);
    return (hi << 6) | hs.kmin;
}

// ============================================================================
// Kernel 0: Build consecutive same-request groups (uint4: r0, r_cnt, req, max_vis)
// ============================================================================

__global__ void __launch_bounds__(256)
env_build_groups_kernel(const std::int32_t* __restrict__ row_requests,
                        const std::int32_t* __restrict__ row_causal_limits,
                        std::int32_t num_rows,
                        std::int32_t num_reqs,
                        std::int32_t max_pages,
                        std::int32_t rows_per_page,
                        std::int32_t max_group_size,
                        uint4* __restrict__ groups_out,
                        std::uint32_t* __restrict__ group_count_out) {
    if (blockIdx.x != 0) return;
    constexpr int kThreads = 256;
    constexpr int kChunk = 8;
    constexpr int kTile = kThreads * kChunk;  // 2048 rows per tile

    __shared__ std::int32_t s_req[kTile];
    __shared__ std::uint16_t s_rstarts[kTile];
    __shared__ std::uint32_t s_run_gbase[kTile];
    __shared__ std::uint32_t s_warp_sum[8];
    __shared__ std::uint32_t s_total;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::uint32_t mg = static_cast<std::uint32_t>(max_group_size > 0 ? max_group_size : 1);

    auto block_excl_scan = [&](std::uint32_t val, std::uint32_t& total_out) -> std::uint32_t {
        std::uint32_t w = val;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const std::uint32_t v = __shfl_up_sync(0xffffffffu, w, o);
            if (lane >= o) w += v;
        }
        if (lane == 31) s_warp_sum[warp] = w;
        __syncthreads();
        if (warp == 0) {
            const std::uint32_t ws = (lane < 8) ? s_warp_sum[lane] : 0u;
            std::uint32_t scan = ws;
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) {
                const std::uint32_t v = __shfl_up_sync(0xffffffffu, scan, o);
                if (lane >= o) scan += v;
            }
            if (lane < 8) s_warp_sum[lane] = scan - ws;
            if (lane == 7) s_total = scan;
        }
        __syncthreads();
        total_out = s_total;
        return s_warp_sum[warp] + (w - val);
    };

    auto emit_single_run_parallel = [&](std::uint32_t r_start, std::uint32_t r_len,
                                        std::int32_t req, std::uint32_t ng_base) -> std::uint32_t {
        const std::uint32_t n_grp = (r_len + mg - 1u) / mg;
        for (std::uint32_t g = static_cast<std::uint32_t>(tid); g < n_grp; g += static_cast<std::uint32_t>(kThreads)) {
            const std::uint32_t off = g * mg;
            const std::uint32_t r0 = r_start + off;
            const std::uint32_t cnt = min(mg, r_len - off);
            std::uint32_t mv = 0u;
            if (req >= 0) {
                for (std::uint32_t k = 0u; k < cnt; ++k) {
                    const std::int32_t lim = clamp_causal_limit(
                        row_causal_limits[r0 + k], max_pages, rows_per_page);
                    if (static_cast<std::uint32_t>(lim) > mv) mv = static_cast<std::uint32_t>(lim);
                }
            }
            groups_out[ng_base + g] = make_uint4(
                r0, cnt, (req >= 0) ? static_cast<std::uint32_t>(req) : 0xffffffffu, mv);
        }
        return ng_base + n_grp;
    };

    std::uint32_t ng_base = 0u;
    std::uint32_t carry_start = 0u;
    std::uint32_t carry_len = 0u;
    std::int32_t carry_req = -2;

    for (std::int32_t tile_base = 0; tile_base < num_rows; tile_base += kTile) {
        const std::int32_t tile_n = min(kTile, num_rows - tile_base);
        for (std::int32_t i = tid; i < tile_n; i += kThreads) {
            const std::int32_t r_raw = row_requests[tile_base + i];
            s_req[i] = (r_raw >= 0 && r_raw < num_reqs) ? r_raw : -1;
        }
        __syncthreads();

        const std::int32_t c_beg = tid * kChunk;
        const std::int32_t c_end = min(c_beg + kChunk, tile_n);
        std::uint32_t local_rs = 0u;
        for (std::int32_t i = c_beg; i < c_end; ++i) {
            if (i == 0 || s_req[i] != s_req[i - 1]) ++local_rs;
        }
        std::uint32_t n_rs = 0u;
        std::uint32_t rs_off = block_excl_scan(local_rs, n_rs);
        for (std::int32_t i = c_beg; i < c_end; ++i) {
            if (i == 0 || s_req[i] != s_req[i - 1]) {
                s_rstarts[rs_off++] = static_cast<std::uint16_t>(i);
            }
        }
        __syncthreads();

        if (n_rs == 1u) {
            const std::int32_t r0_req = s_req[0];
            if (carry_len > 0u && r0_req == carry_req) {
                carry_len += static_cast<std::uint32_t>(tile_n);
            } else {
                if (carry_len > 0u) {
                    ng_base = emit_single_run_parallel(carry_start, carry_len, carry_req, ng_base);
                }
                carry_start = static_cast<std::uint32_t>(tile_base);
                carry_len = static_cast<std::uint32_t>(tile_n);
                carry_req = r0_req;
            }
            __syncthreads();
            continue;
        }

        const std::uint32_t first_len = static_cast<std::uint32_t>(s_rstarts[1]);
        const std::int32_t first_req = s_req[0];
        if (carry_len > 0u) {
            if (first_req == carry_req) {
                ng_base = emit_single_run_parallel(carry_start, carry_len + first_len, carry_req, ng_base);
            } else {
                ng_base = emit_single_run_parallel(carry_start, carry_len, carry_req, ng_base);
                ng_base = emit_single_run_parallel(
                    static_cast<std::uint32_t>(tile_base), first_len, first_req, ng_base);
            }
            carry_len = 0u;
        } else {
            ng_base = emit_single_run_parallel(
                static_cast<std::uint32_t>(tile_base), first_len, first_req, ng_base);
        }

        // Emit middle runs [1 .. n_rs - 2] in parallel across all 256 threads.
        const std::uint32_t mid_runs = (n_rs > 2u) ? (n_rs - 2u) : 0u;
        if (mid_runs > 0u) {
            std::uint32_t my_g = 0u;
            for (std::uint32_t j = static_cast<std::uint32_t>(tid); j < mid_runs; j += static_cast<std::uint32_t>(kThreads)) {
                const std::uint32_t s0 = static_cast<std::uint32_t>(s_rstarts[1u + j]);
                const std::uint32_t s1 = static_cast<std::uint32_t>(s_rstarts[2u + j]);
                const std::uint32_t ng_j = ((s1 - s0) + mg - 1u) / mg;
                s_run_gbase[j] = ng_j;
                my_g += ng_j;
            }
            __syncthreads();
            // Compute exact prefix sum of s_run_gbase[0..mid_runs) in chunks of 256.
            std::uint32_t run_prefix = 0u;
            for (std::uint32_t base_j = 0u; base_j < mid_runs; base_j += static_cast<std::uint32_t>(kThreads)) {
                const std::uint32_t j = base_j + static_cast<std::uint32_t>(tid);
                const std::uint32_t v = (j < mid_runs) ? s_run_gbase[j] : 0u;
                std::uint32_t chunk_tot = 0u;
                const std::uint32_t excl = block_excl_scan(v, chunk_tot);
                if (j < mid_runs) s_run_gbase[j] = run_prefix + excl;
                run_prefix += chunk_tot;
                __syncthreads();
            }
            for (std::uint32_t j = static_cast<std::uint32_t>(tid); j < mid_runs; j += static_cast<std::uint32_t>(kThreads)) {
                const std::uint32_t s0 = static_cast<std::uint32_t>(s_rstarts[1u + j]);
                const std::uint32_t s1 = static_cast<std::uint32_t>(s_rstarts[2u + j]);
                const std::uint32_t r_len = s1 - s0;
                const std::int32_t req = s_req[s0];
                const std::uint32_t g0 = ng_base + s_run_gbase[j];
                const std::uint32_t n_grp = (r_len + mg - 1u) / mg;
                for (std::uint32_t g = 0u; g < n_grp; ++g) {
                    const std::uint32_t off = g * mg;
                    const std::uint32_t r0 = static_cast<std::uint32_t>(tile_base) + s0 + off;
                    const std::uint32_t cnt = min(mg, r_len - off);
                    std::uint32_t mv = 0u;
                    if (req >= 0) {
                        for (std::uint32_t k = 0u; k < cnt; ++k) {
                            const std::int32_t lim = clamp_causal_limit(
                                row_causal_limits[r0 + k], max_pages, rows_per_page);
                            if (static_cast<std::uint32_t>(lim) > mv) mv = static_cast<std::uint32_t>(lim);
                        }
                    }
                    groups_out[g0 + g] = make_uint4(
                        r0, cnt, (req >= 0) ? static_cast<std::uint32_t>(req) : 0xffffffffu, mv);
                }
            }
            ng_base += run_prefix;
            __syncthreads();
        }

        const std::uint32_t last_s0 = static_cast<std::uint32_t>(s_rstarts[n_rs - 1u]);
        carry_start = static_cast<std::uint32_t>(tile_base) + last_s0;
        carry_len = static_cast<std::uint32_t>(tile_n) - last_s0;
        carry_req = s_req[last_s0];
        __syncthreads();
    }

    if (carry_len > 0u) {
        ng_base = emit_single_run_parallel(carry_start, carry_len, carry_req, ng_base);
    }
    __syncthreads();
    if (tid == 0) *group_count_out = ng_base;
}

// ============================================================================
// Kernel 1a (Prefill G=32): Zero-Spill Split-Pages Stage 1 Scorer
// Uses `m64n64k32` (`acc_m[32]` + `acc_r[32]` = 64 floats -> ZERO local memory spill!)
// in 2 half-passes (rows 0..15, rows 16..31) across `s1_splits` CTAs saturating all 132 SMs!
// ============================================================================

struct EnvStage1PrefillShared {
    alignas(1024) std::uint8_t q[4][4 * kHeads * kHeadDim];      // 64 KB (16 rows at a time)
    alignas(1024) std::uint8_t q_abs[4][4 * kHeads * kHeadDim];  // 64 KB
    alignas(1024) std::uint8_t k_mid[kTilePositions * kHeadDim]; //  8 KB
    alignas(1024) std::uint8_t k_rad[kTilePositions * kHeadDim]; //  8 KB
    float weights[16][kHeads];                                   //  2 KB
    float mid_sc[kTilePositions];                                // 256 B
    float rad_sc[kTilePositions];                                // 256 B
    std::uint8_t pg_valid[kTilePositions];                       //  64 B
    float page_ub[4][kTilePositions];                            //  1 KB
    float page_mid[4][kTilePositions];                           //  1 KB
    std::uint32_t row_active[32];
    FoldTable fold;
};
static_assert(sizeof(EnvStage1PrefillShared) + 1024u <= 164u * 1024u,
              "EnvStage1PrefillShared exceeds 164 KiB SMEM");

__global__ void __launch_bounds__(kEnvMathThreads, 1)
env_stage1_score_prefill_kernel(const __grid_constant__ IndexerFullScanParams p,
                                const uint4* __restrict__ groups,
                                const std::uint32_t* __restrict__ group_count,
                                std::int32_t wave_g_beg,
                                std::int32_t wave_g_end,
                                std::int32_t max_shard_tiles,
                                std::int32_t s1_splits,
                                float* __restrict__ ws_tile_ub,
                                float* __restrict__ ws_tile_mid) {
    extern __shared__ std::uint8_t raw_shared[];
    auto& s = *reinterpret_cast<EnvStage1PrefillShared*>(
        raw_shared + ((1024u - (smem_u32(raw_shared) & 1023u)) & 1023u));

    const int tid = threadIdx.x;
    const int wg = tid >> 7;
    const int t_in_wg = tid & 127;
    const int warp_in_wg = t_in_wg >> 5;
    const int lane = tid & 31;
    const int quad = lane & 3;
    const std::uint32_t tok_in_blk = static_cast<std::uint32_t>(lane >> 2);
    const std::uint32_t local0 = static_cast<std::uint32_t>(warp_in_wg * 16) + tok_in_blk;
    const std::uint32_t local1 = local0 + 8u;

    const std::uint32_t ng_total = *group_count;
    const std::uint32_t w_beg = static_cast<std::uint32_t>(wave_g_beg);
    const std::uint32_t w_end = min(ng_total, static_cast<std::uint32_t>(wave_g_end));
    if (w_beg >= w_end) return;
    const std::uint32_t w_cnt = w_end - w_beg;
    const std::uint32_t ks = static_cast<std::uint32_t>(max(1, s1_splits));
    const std::uint32_t total_tasks = w_cnt * ks;

    const std::uint32_t shard_count = static_cast<std::uint32_t>(p.shard_count > 1 ? p.shard_count : 1);
    const std::uint32_t shard_rank = static_cast<std::uint32_t>(p.shard_count > 1 ? p.shard_rank : 0);
    const std::uint32_t rpp = static_cast<std::uint32_t>(p.rows_per_page);
    const std::uint32_t pages_per_tile = static_cast<std::uint32_t>(kTilePositions) / rpp;
    const bool is_strict = (p.envelope.mode == kEnvelopeModeStrict);
    const float alpha = is_strict ? 1.0f : p.envelope.alpha;
    const bool use_rad = is_strict || (alpha > 0.0f);

    if (tid == 0) s.fold = make_fold_table();
    __syncthreads();

    const std::uint64_t km_base = make_q_descriptor(s.k_mid, 0);
    const std::uint64_t kr_base = make_q_descriptor(s.k_rad, 0);
    const std::uint64_t km_d[4] = {km_base, km_base + 2ull, km_base + 4ull, km_base + 6ull};
    const std::uint64_t kr_d[4] = {kr_base, kr_base + 2ull, kr_base + 4ull, kr_base + 6ull};

    for (std::uint32_t task = blockIdx.x; task < total_tasks; task += gridDim.x) {
        const std::uint32_t g_loc = task / ks;
        const std::uint32_t split = task % ks;
        const uint4 grp = groups[w_beg + g_loc];
        const std::int32_t r0 = static_cast<std::int32_t>(grp.x);
        const int r_cnt = static_cast<int>(grp.y);
        const std::int32_t req = static_cast<std::int32_t>(grp.z);
        const std::uint32_t max_vis = grp.w;
        if (req < 0 || req >= p.num_reqs || max_vis == 0u ||
            max_vis < static_cast<std::uint32_t>(max(1, p.envelope.min_visible))) {
            continue;
        }

        const std::uint32_t total_tiles = (max_vis + kTilePositions - 1u) / kTilePositions;
        const std::uint32_t tiles_per_shard = (total_tiles + shard_count - 1u) / shard_count;
        const std::uint32_t shard_begin = min(total_tiles, shard_rank * tiles_per_shard);
        const std::uint32_t shard_end = min(total_tiles, shard_begin + tiles_per_shard);
        const std::uint32_t shard_tiles = shard_end - shard_begin;
        if (shard_tiles == 0u) continue;

        const std::uint32_t total_pages = (max_vis + rpp - 1u) / rpp;
        const std::uint32_t shard_page_beg = shard_begin * pages_per_tile;
        const std::uint32_t shard_pages = shard_tiles * pages_per_tile;
        const std::uint32_t num_page_tiles = (shard_pages + kTilePositions - 1u) / kTilePositions;
        const std::uint32_t pt_per_split = (num_page_tiles + ks - 1u) / ks;
        const std::uint32_t pt_beg = min(num_page_tiles, split * pt_per_split);
        const std::uint32_t pt_end = min(num_page_tiles, pt_beg + pt_per_split);
        if (pt_beg >= pt_end) continue;

        if (tid < 32) {
            std::uint32_t act = 0u;
            if (tid < r_cnt) {
                const std::int32_t lim = clamp_causal_limit(
                    p.row_causal_limits[r0 + tid], p.max_pages, p.rows_per_page);
                if (lim > kTopK) act = 1u;
            }
            s.row_active[tid] = act;
        }
        __syncthreads();

        const std::int32_t* req_pages = resolve_page_table_row(
            p.page_table, p.page_table_row_stride, p.page_table_num_rows, p.req_slot_ids, p.num_reqs, req);
        const std::uint32_t local_keep_tiles =
            (static_cast<std::uint32_t>(max(1, p.envelope.local_keep_pages)) + pages_per_tile - 1u) / pages_per_tile;
        const std::uint32_t local_pin_tile_start =
            (total_tiles > local_keep_tiles) ? (total_tiles - local_keep_tiles) : 0u;

        float* dst_ub = ws_tile_ub + static_cast<std::size_t>(g_loc) * static_cast<std::size_t>(max_shard_tiles);
        float* dst_mid = (ws_tile_mid != nullptr)
                             ? (ws_tile_mid + static_cast<std::size_t>(g_loc) * static_cast<std::size_t>(max_shard_tiles))
                             : nullptr;

        const int num_halves = (r_cnt > 16) ? 2 : 1;
        for (int half = 0; half < num_halves; ++half) {
            const int h_base = half * 16;
            const int sub_r = tid >> 7;
            const int q_t = tid & 127;
#pragma unroll
            for (int qg = 0; qg < 4; ++qg) {
                const int lr = qg * 4 + sub_r;
                const int rr = h_base + lr;
                if (rr < r_cnt && s.row_active[rr]) {
                    build_q_smem_linear_with_abs(
                        s.q[qg], s.q_abs[qg], s.weights[lr], s.fold, p, r0 + rr, sub_r * kHeads, q_t);
                } else {
                    zero_q_smem_linear_with_abs(s.q[qg], s.q_abs[qg], s.weights[lr], sub_r * kHeads, q_t);
                }
            }
            fence_proxy_async_shared();
            __syncthreads();

            // Precompute the 2 m64n64k32 descriptors for this WG's 4 rows (rows [0,1] and [2,3]).
            const std::uint64_t q0_b = make_q_descriptor(s.q[wg], 0);
            const std::uint64_t q1_b = make_q_descriptor(s.q[wg] + 2 * kHeads * kHeadDim, 0);
            const std::uint64_t qa0_b = make_q_descriptor(s.q_abs[wg], 0);
            const std::uint64_t qa1_b = make_q_descriptor(s.q_abs[wg] + 2 * kHeads * kHeadDim, 0);
            const std::uint64_t q0_d[4] = {q0_b, q0_b + 2ull, q0_b + 4ull, q0_b + 6ull};
            const std::uint64_t q1_d[4] = {q1_b, q1_b + 2ull, q1_b + 4ull, q1_b + 6ull};
            const std::uint64_t qa0_d[4] = {qa0_b, qa0_b + 2ull, qa0_b + 4ull, qa0_b + 6ull};
            const std::uint64_t qa1_d[4] = {qa1_b, qa1_b + 2ull, qa1_b + 4ull, qa1_b + 6ull};

            const int wg_r0 = h_base + wg * 4;
            const bool pair0_act =
                ((wg_r0 < r_cnt && s.row_active[wg_r0]) || (wg_r0 + 1 < r_cnt && s.row_active[wg_r0 + 1]));
            const bool pair1_act =
                ((wg_r0 + 2 < r_cnt && s.row_active[wg_r0 + 2]) || (wg_r0 + 3 < r_cnt && s.row_active[wg_r0 + 3]));

            for (std::uint32_t pt = pt_beg; pt < pt_end; ++pt) {
                const int p_loc = tid >> 3;
                const int vec_i = tid & 7;
                const std::uint32_t lp_off = pt * kTilePositions + static_cast<std::uint32_t>(p_loc);
                const std::uint32_t lp = shard_page_beg + lp_off;
                std::int32_t phys = -1;
                bool p_ok = false;
                if (lp_off < shard_pages && lp < total_pages) {
                    phys = load_phys_page(req_pages, lp, p.max_pages);
                    if (phys >= 0 && phys < p.envelope.env_num_pages) {
                        p_ok = (p.envelope.env_valid[phys] != 0u);
                    }
                }
                const int sw_off = swizzle128(p_loc, vec_i * 16);
                if (p_ok) {
                    const std::uint8_t* ep = p.envelope.env_data + static_cast<std::int64_t>(phys) * 256;
                    *reinterpret_cast<uint4*>(s.k_mid + sw_off) =
                        *reinterpret_cast<const uint4*>(ep + vec_i * 16);
                    if (use_rad) {
                        *reinterpret_cast<uint4*>(s.k_rad + sw_off) =
                            *reinterpret_cast<const uint4*>(ep + 128 + vec_i * 16);
                    }
                    if (vec_i == 0) {
                        s.mid_sc[p_loc] = p.envelope.env_scales[static_cast<std::int64_t>(phys) * 2];
                        s.rad_sc[p_loc] = p.envelope.env_scales[static_cast<std::int64_t>(phys) * 2 + 1];
                        s.pg_valid[p_loc] = 1u;
                    }
                } else {
                    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(s.k_mid + sw_off) = z;
                    if (use_rad) *reinterpret_cast<uint4*>(s.k_rad + sw_off) = z;
                    if (vec_i == 0) {
                        s.mid_sc[p_loc] = 0.0f;
                        s.rad_sc[p_loc] = 0.0f;
                        s.pg_valid[p_loc] = 0u;
                    }
                }
                fence_proxy_async_shared();
                __syncthreads();

                const float msc0 = s.mid_sc[local0];
                const float rsc0 = s.rad_sc[local0];
                const float msc1 = s.mid_sc[local1];
                const float rsc1 = s.rad_sc[local1];

                float best_ub0 = -INFINITY, best_ub1 = -INFINITY;
                float best_mid0 = -INFINITY, best_mid1 = -INFINITY;

                if (pair0_act) {
                    float acc_m[32];
                    float acc_r[32];
                    ss_issue_four_m64n64(acc_m, km_d, q0_d);
                    if (use_rad) ss_issue_four_m64n64(acc_r, kr_d, qa0_d);
                    wgmma_wait_group<0>();
#pragma unroll
                    for (int sr = 0; sr < 2; ++sr) {
                        const int rr = wg_r0 + sr;
                        if (rr < r_cnt && s.row_active[rr]) {
                            float u0, u1, m0, m1;
                            env_reduce_row_bound(&acc_m[16 * sr], &acc_r[16 * sr], s.weights[wg * 4 + sr], quad,
                                                 msc0, rsc0, msc1, rsc1, alpha, use_rad, is_strict, u0, u1, m0, m1);
                            best_ub0 = fmaxf(best_ub0, u0);
                            best_ub1 = fmaxf(best_ub1, u1);
                            best_mid0 = fmaxf(best_mid0, m0);
                            best_mid1 = fmaxf(best_mid1, m1);
                        }
                    }
                }
                if (pair1_act) {
                    float acc_m[32];
                    float acc_r[32];
                    ss_issue_four_m64n64(acc_m, km_d, q1_d);
                    if (use_rad) ss_issue_four_m64n64(acc_r, kr_d, qa1_d);
                    wgmma_wait_group<0>();
#pragma unroll
                    for (int sr = 0; sr < 2; ++sr) {
                        const int rr = wg_r0 + 2 + sr;
                        if (rr < r_cnt && s.row_active[rr]) {
                            float u0, u1, m0, m1;
                            env_reduce_row_bound(&acc_m[16 * sr], &acc_r[16 * sr], s.weights[wg * 4 + 2 + sr], quad,
                                                 msc0, rsc0, msc1, rsc1, alpha, use_rad, is_strict, u0, u1, m0, m1);
                            best_ub0 = fmaxf(best_ub0, u0);
                            best_ub1 = fmaxf(best_ub1, u1);
                            best_mid0 = fmaxf(best_mid0, m0);
                            best_mid1 = fmaxf(best_mid1, m1);
                        }
                    }
                }
                if (quad == 0) {
                    s.page_ub[wg][local0] = best_ub0;
                    s.page_mid[wg][local0] = best_mid0;
                }
                if (quad == 1) {
                    s.page_ub[wg][local1] = best_ub1;
                    s.page_mid[wg][local1] = best_mid1;
                }
                __syncthreads();

                const std::uint32_t tiles_in_pt = kTilePositions / pages_per_tile;
                if (tid < static_cast<int>(tiles_in_pt)) {
                    const std::uint32_t t_loc = pt * tiles_in_pt + static_cast<std::uint32_t>(tid);
                    if (t_loc < shard_tiles) {
                        const std::uint32_t global_tile = shard_begin + t_loc;
                        const bool pinned_local = (global_tile >= local_pin_tile_start);
                        bool all_valid = !pinned_local;
                        float mx_ub = -INFINITY;
                        float mx_mid = -INFINITY;
                        for (std::uint32_t sp = 0u; sp < pages_per_tile; ++sp) {
                            const std::uint32_t pl = static_cast<std::uint32_t>(tid) * pages_per_tile + sp;
                            const std::uint32_t lp_chk = shard_page_beg + pt * kTilePositions + pl;
                            if (lp_chk < total_pages) {
                                if (s.pg_valid[pl] == 0u) {
                                    all_valid = false;
                                } else {
#pragma unroll
                                    for (int qg = 0; qg < 4; ++qg) {
                                        mx_ub = fmaxf(mx_ub, s.page_ub[qg][pl]);
                                        mx_mid = fmaxf(mx_mid, s.page_mid[qg][pl]);
                                    }
                                }
                            }
                        }
                        const float ub_val = all_valid ? mx_ub : INFINITY;
                        if (half == 0) {
                            dst_ub[t_loc] = ub_val;
                        } else {
                            dst_ub[t_loc] = fmaxf(dst_ub[t_loc], ub_val);
                        }
                        if (dst_mid != nullptr) {
                            const float mid_val = pinned_local ? INFINITY : (all_valid ? mx_mid : ub_val);
                            if (half == 0) {
                                dst_mid[t_loc] = mid_val;
                            } else {
                                dst_mid[t_loc] = fmaxf(dst_mid[t_loc], mid_val);
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }
    }
}

// ============================================================================
// Kernel 1a (Decode/Verify G=5): 4-WG Parallel Zero-Spill Stage 1 Scorer!
// All 4 WGs independently score 4 different 64-page tiles in parallel (256 pages/iter)
// with ZERO cross-WG barriers inside the page loop and m64n32/m64n64 WGMMA!
// ============================================================================

struct EnvStage1DecodeShared {
    alignas(1024) std::uint8_t q[2][4 * kHeads * kHeadDim];         // 32 KB (up to 5 rows)
    alignas(1024) std::uint8_t q_abs[2][4 * kHeads * kHeadDim];     // 32 KB
    alignas(1024) std::uint8_t k_mid[4][kTilePositions * kHeadDim]; // 32 KB (1 per WG!)
    alignas(1024) std::uint8_t k_rad[4][kTilePositions * kHeadDim]; // 32 KB (1 per WG!)
    float weights[5][kHeads];
    float mid_sc[4][kTilePositions];
    float rad_sc[4][kTilePositions];
    std::uint8_t pg_valid[4][kTilePositions];
    float page_ub[4][kTilePositions];
    float page_mid[4][kTilePositions];
    std::uint32_t row_active[5];
    FoldTable fold;
};
static_assert(sizeof(EnvStage1DecodeShared) + 1024u <= 164u * 1024u,
              "EnvStage1DecodeShared exceeds 164 KiB SMEM");

__global__ void __launch_bounds__(kEnvMathThreads, 1)
env_stage1_score_decode_kernel(const __grid_constant__ IndexerFullScanParams p,
                               const uint4* __restrict__ groups,
                               const std::uint32_t* __restrict__ group_count,
                               std::int32_t wave_g_beg,
                               std::int32_t wave_g_end,
                               std::int32_t max_shard_tiles,
                               std::int32_t s1_splits,
                               float* __restrict__ ws_tile_ub,
                               float* __restrict__ ws_tile_mid) {
    extern __shared__ std::uint8_t raw_shared[];
    auto& s = *reinterpret_cast<EnvStage1DecodeShared*>(
        raw_shared + ((1024u - (smem_u32(raw_shared) & 1023u)) & 1023u));

    const int tid = threadIdx.x;
    const int wg = tid >> 7;
    const int t_in_wg = tid & 127;
    const int warp_in_wg = t_in_wg >> 5;
    const int lane = tid & 31;
    const int quad = lane & 3;
    const std::uint32_t tok_in_blk = static_cast<std::uint32_t>(lane >> 2);
    const std::uint32_t local0 = static_cast<std::uint32_t>(warp_in_wg * 16) + tok_in_blk;
    const std::uint32_t local1 = local0 + 8u;

    const std::uint32_t ng_total = *group_count;
    const std::uint32_t w_beg = static_cast<std::uint32_t>(wave_g_beg);
    const std::uint32_t w_end = min(ng_total, static_cast<std::uint32_t>(wave_g_end));
    if (w_beg >= w_end) return;
    const std::uint32_t w_cnt = w_end - w_beg;
    const std::uint32_t ks = static_cast<std::uint32_t>(max(1, s1_splits));
    const std::uint32_t total_tasks = w_cnt * ks;

    const std::uint32_t shard_count = static_cast<std::uint32_t>(p.shard_count > 1 ? p.shard_count : 1);
    const std::uint32_t shard_rank = static_cast<std::uint32_t>(p.shard_count > 1 ? p.shard_rank : 0);
    const std::uint32_t rpp = static_cast<std::uint32_t>(p.rows_per_page);
    const std::uint32_t pages_per_tile = static_cast<std::uint32_t>(kTilePositions) / rpp;
    const bool is_strict = (p.envelope.mode == kEnvelopeModeStrict);
    const float alpha = is_strict ? 1.0f : p.envelope.alpha;
    const bool use_rad = is_strict || (alpha > 0.0f);

    if (tid == 0) s.fold = make_fold_table();
    __syncthreads();

    const std::uint64_t km_base = make_q_descriptor(s.k_mid[wg], 0);
    const std::uint64_t kr_base = make_q_descriptor(s.k_rad[wg], 0);
    const std::uint64_t km_d[4] = {km_base, km_base + 2ull, km_base + 4ull, km_base + 6ull};
    const std::uint64_t kr_d[4] = {kr_base, kr_base + 2ull, kr_base + 4ull, kr_base + 6ull};

    const std::uint64_t q0_b = make_q_descriptor(s.q[0], 0);
    const std::uint64_t q1_b = make_q_descriptor(s.q[0] + 2 * kHeads * kHeadDim, 0);
    const std::uint64_t q2_b = make_q_descriptor(s.q[1], 0);
    const std::uint64_t qa0_b = make_q_descriptor(s.q_abs[0], 0);
    const std::uint64_t qa1_b = make_q_descriptor(s.q_abs[0] + 2 * kHeads * kHeadDim, 0);
    const std::uint64_t qa2_b = make_q_descriptor(s.q_abs[1], 0);
    const std::uint64_t q0_d[4] = {q0_b, q0_b + 2ull, q0_b + 4ull, q0_b + 6ull};
    const std::uint64_t q1_d[4] = {q1_b, q1_b + 2ull, q1_b + 4ull, q1_b + 6ull};
    const std::uint64_t q2_d[4] = {q2_b, q2_b + 2ull, q2_b + 4ull, q2_b + 6ull};
    const std::uint64_t qa0_d[4] = {qa0_b, qa0_b + 2ull, qa0_b + 4ull, qa0_b + 6ull};
    const std::uint64_t qa1_d[4] = {qa1_b, qa1_b + 2ull, qa1_b + 4ull, qa1_b + 6ull};
    const std::uint64_t qa2_d[4] = {qa2_b, qa2_b + 2ull, qa2_b + 4ull, qa2_b + 6ull};

    for (std::uint32_t task = blockIdx.x; task < total_tasks; task += gridDim.x) {
        const std::uint32_t g_loc = task / ks;
        const std::uint32_t split = task % ks;
        const uint4 grp = groups[w_beg + g_loc];
        const std::int32_t r0 = static_cast<std::int32_t>(grp.x);
        const int r_cnt = static_cast<int>(grp.y);
        const std::int32_t req = static_cast<std::int32_t>(grp.z);
        const std::uint32_t max_vis = grp.w;
        if (req < 0 || req >= p.num_reqs || max_vis == 0u ||
            max_vis < static_cast<std::uint32_t>(max(1, p.envelope.min_visible))) {
            continue;
        }

        const std::uint32_t total_tiles = (max_vis + kTilePositions - 1u) / kTilePositions;
        const std::uint32_t tiles_per_shard = (total_tiles + shard_count - 1u) / shard_count;
        const std::uint32_t shard_begin = min(total_tiles, shard_rank * tiles_per_shard);
        const std::uint32_t shard_end = min(total_tiles, shard_begin + tiles_per_shard);
        const std::uint32_t shard_tiles = shard_end - shard_begin;
        if (shard_tiles == 0u) continue;

        const std::uint32_t total_pages = (max_vis + rpp - 1u) / rpp;
        const std::uint32_t shard_page_beg = shard_begin * pages_per_tile;
        const std::uint32_t shard_pages = shard_tiles * pages_per_tile;
        const std::uint32_t num_page_tiles = (shard_pages + kTilePositions - 1u) / kTilePositions;
        const std::uint32_t pt_per_split = (num_page_tiles + ks - 1u) / ks;
        const std::uint32_t pt_beg = min(num_page_tiles, split * pt_per_split);
        const std::uint32_t pt_end = min(num_page_tiles, pt_beg + pt_per_split);
        if (pt_beg >= pt_end) continue;

        if (tid < 5) {
            std::uint32_t act = 0u;
            if (tid < r_cnt) {
                const std::int32_t lim = clamp_causal_limit(
                    p.row_causal_limits[r0 + tid], p.max_pages, p.rows_per_page);
                if (lim > kTopK) act = 1u;
            }
            s.row_active[tid] = act;
        }
        __syncthreads();

        // Build up to 5 rows of Q + |Q| in parallel.
        {
            const int sub_r = tid >> 7;
            const int q_t = tid & 127;
            if (sub_r < r_cnt && s.row_active[sub_r]) {
                build_q_smem_linear_with_abs(s.q[0], s.q_abs[0], s.weights[sub_r], s.fold, p, r0 + sub_r, sub_r * kHeads, q_t);
            } else {
                zero_q_smem_linear_with_abs(s.q[0], s.q_abs[0], (sub_r < 5) ? s.weights[sub_r] : nullptr, sub_r * kHeads, q_t);
            }
            if (sub_r == 0) {
                if (4 < r_cnt && s.row_active[4]) {
                    build_q_smem_linear_with_abs(s.q[1], s.q_abs[1], s.weights[4], s.fold, p, r0 + 4, 0, q_t);
                } else {
                    zero_q_smem_linear_with_abs(s.q[1], s.q_abs[1], s.weights[4], 0, q_t);
                }
            }
            fence_proxy_async_shared();
        }
        __syncthreads();

        const std::int32_t* req_pages = resolve_page_table_row(
            p.page_table, p.page_table_row_stride, p.page_table_num_rows, p.req_slot_ids, p.num_reqs, req);
        const std::uint32_t local_keep_tiles =
            (static_cast<std::uint32_t>(max(1, p.envelope.local_keep_pages)) + pages_per_tile - 1u) / pages_per_tile;
        const std::uint32_t local_pin_tile_start =
            (total_tiles > local_keep_tiles) ? (total_tiles - local_keep_tiles) : 0u;

        float* dst_ub = ws_tile_ub + static_cast<std::size_t>(g_loc) * static_cast<std::size_t>(max_shard_tiles);
        float* dst_mid = (ws_tile_mid != nullptr)
                             ? (ws_tile_mid + static_cast<std::size_t>(g_loc) * static_cast<std::size_t>(max_shard_tiles))
                             : nullptr;
        const std::uint32_t tiles_in_pt = kTilePositions / pages_per_tile;
        const int wg_bar = 2 + wg;

        // Each WG independently steps `pt_beg + wg, +4, +8, ...` with ZERO cross-WG barriers!
        for (std::uint32_t pt = pt_beg + static_cast<std::uint32_t>(wg); pt < pt_end; pt += 4u) {
            // 128 threads in this WG load 64 pages (4 passes of 16 pages x 8 uint4 = 128 threads!).
#pragma unroll
            for (int blk = 0; blk < 4; ++blk) {
                const int p_loc = blk * 16 + (t_in_wg >> 3);
                const int vec_i = t_in_wg & 7;
                const std::uint32_t lp_off = pt * kTilePositions + static_cast<std::uint32_t>(p_loc);
                const std::uint32_t lp = shard_page_beg + lp_off;
                std::int32_t phys = -1;
                bool p_ok = false;
                if (lp_off < shard_pages && lp < total_pages) {
                    phys = load_phys_page(req_pages, lp, p.max_pages);
                    if (phys >= 0 && phys < p.envelope.env_num_pages) {
                        p_ok = (p.envelope.env_valid[phys] != 0u);
                    }
                }
                const int sw_off = swizzle128(p_loc, vec_i * 16);
                if (p_ok) {
                    const std::uint8_t* ep = p.envelope.env_data + static_cast<std::int64_t>(phys) * 256;
                    *reinterpret_cast<uint4*>(s.k_mid[wg] + sw_off) =
                        *reinterpret_cast<const uint4*>(ep + vec_i * 16);
                    if (use_rad) {
                        *reinterpret_cast<uint4*>(s.k_rad[wg] + sw_off) =
                            *reinterpret_cast<const uint4*>(ep + 128 + vec_i * 16);
                    }
                    if (vec_i == 0) {
                        s.mid_sc[wg][p_loc] = p.envelope.env_scales[static_cast<std::int64_t>(phys) * 2];
                        s.rad_sc[wg][p_loc] = p.envelope.env_scales[static_cast<std::int64_t>(phys) * 2 + 1];
                        s.pg_valid[wg][p_loc] = 1u;
                    }
                } else {
                    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(s.k_mid[wg] + sw_off) = z;
                    if (use_rad) *reinterpret_cast<uint4*>(s.k_rad[wg] + sw_off) = z;
                    if (vec_i == 0) {
                        s.mid_sc[wg][p_loc] = 0.0f;
                        s.rad_sc[wg][p_loc] = 0.0f;
                        s.pg_valid[wg][p_loc] = 0u;
                    }
                }
            }
            fence_proxy_async_shared();
            select::named_barrier(wg_bar, 128);

            const float msc0 = s.mid_sc[wg][local0];
            const float rsc0 = s.rad_sc[wg][local0];
            const float msc1 = s.mid_sc[wg][local1];
            const float rsc1 = s.rad_sc[wg][local1];

            float best_ub0 = -INFINITY, best_ub1 = -INFINITY;
            float best_mid0 = -INFINITY, best_mid1 = -INFINITY;

            if (r_cnt == 1) {
                float acc_m[16];
                float acc_r[16];
                ss_issue_four_m64n32(acc_m, km_d, q0_d);
                if (use_rad) ss_issue_four_m64n32(acc_r, kr_d, qa0_d);
                wgmma_wait_group<0>();
                if (s.row_active[0]) {
                    env_reduce_row_bound(acc_m, acc_r, s.weights[0], quad,
                                         msc0, rsc0, msc1, rsc1, alpha, use_rad, is_strict,
                                         best_ub0, best_ub1, best_mid0, best_mid1);
                }
            } else {
                float acc_m[32];
                float acc_r[32];
                ss_issue_four_m64n64(acc_m, km_d, q0_d);
                if (use_rad) ss_issue_four_m64n64(acc_r, kr_d, qa0_d);
                wgmma_wait_group<0>();
#pragma unroll
                for (int sr = 0; sr < 2; ++sr) {
                    if (sr < r_cnt && s.row_active[sr]) {
                        float u0, u1, m0, m1;
                        env_reduce_row_bound(&acc_m[16 * sr], &acc_r[16 * sr], s.weights[sr], quad,
                                             msc0, rsc0, msc1, rsc1, alpha, use_rad, is_strict, u0, u1, m0, m1);
                        best_ub0 = fmaxf(best_ub0, u0);
                        best_ub1 = fmaxf(best_ub1, u1);
                        best_mid0 = fmaxf(best_mid0, m0);
                        best_mid1 = fmaxf(best_mid1, m1);
                    }
                }
                if (r_cnt >= 3) {
                    ss_issue_four_m64n64(acc_m, km_d, q1_d);
                    if (use_rad) ss_issue_four_m64n64(acc_r, kr_d, qa1_d);
                    wgmma_wait_group<0>();
#pragma unroll
                    for (int sr = 0; sr < 2; ++sr) {
                        const int rr = 2 + sr;
                        if (rr < r_cnt && s.row_active[rr]) {
                            float u0, u1, m0, m1;
                            env_reduce_row_bound(&acc_m[16 * sr], &acc_r[16 * sr], s.weights[rr], quad,
                                                 msc0, rsc0, msc1, rsc1, alpha, use_rad, is_strict, u0, u1, m0, m1);
                            best_ub0 = fmaxf(best_ub0, u0);
                            best_ub1 = fmaxf(best_ub1, u1);
                            best_mid0 = fmaxf(best_mid0, m0);
                            best_mid1 = fmaxf(best_mid1, m1);
                        }
                    }
                }
                if (r_cnt >= 5 && s.row_active[4]) {
                    float acc_m4[16];
                    float acc_r4[16];
                    ss_issue_four_m64n32(acc_m4, km_d, q2_d);
                    if (use_rad) ss_issue_four_m64n32(acc_r4, kr_d, qa2_d);
                    wgmma_wait_group<0>();
                    float u0, u1, m0, m1;
                    env_reduce_row_bound(acc_m4, acc_r4, s.weights[4], quad,
                                         msc0, rsc0, msc1, rsc1, alpha, use_rad, is_strict, u0, u1, m0, m1);
                    best_ub0 = fmaxf(best_ub0, u0);
                    best_ub1 = fmaxf(best_ub1, u1);
                    best_mid0 = fmaxf(best_mid0, m0);
                    best_mid1 = fmaxf(best_mid1, m1);
                }
            }
            if (quad == 0) {
                s.page_ub[wg][local0] = best_ub0;
                s.page_mid[wg][local0] = best_mid0;
            }
            if (quad == 1) {
                s.page_ub[wg][local1] = best_ub1;
                s.page_mid[wg][local1] = best_mid1;
            }
            select::named_barrier(wg_bar, 128);

            if (t_in_wg < static_cast<int>(tiles_in_pt)) {
                const std::uint32_t t_loc = pt * tiles_in_pt + static_cast<std::uint32_t>(t_in_wg);
                if (t_loc < shard_tiles) {
                    const std::uint32_t global_tile = shard_begin + t_loc;
                    const bool pinned_local = (global_tile >= local_pin_tile_start);
                    bool all_valid = !pinned_local;
                    float mx_ub = -INFINITY;
                    float mx_mid = -INFINITY;
                    for (std::uint32_t sp = 0u; sp < pages_per_tile; ++sp) {
                        const std::uint32_t pl = static_cast<std::uint32_t>(t_in_wg) * pages_per_tile + sp;
                        const std::uint32_t lp_chk = shard_page_beg + pt * kTilePositions + pl;
                        if (lp_chk < total_pages) {
                            if (s.pg_valid[wg][pl] == 0u) {
                                all_valid = false;
                            } else {
                                mx_ub = fmaxf(mx_ub, s.page_ub[wg][pl]);
                                mx_mid = fmaxf(mx_mid, s.page_mid[wg][pl]);
                            }
                        }
                    }
                    const float ub_val = all_valid ? mx_ub : INFINITY;
                    dst_ub[t_loc] = ub_val;
                    if (dst_mid != nullptr) {
                        dst_mid[t_loc] = pinned_local ? INFINITY : (all_valid ? mx_mid : ub_val);
                    }
                }
            }
            select::named_barrier(wg_bar, 128);
        }
        __syncthreads();
    }
}

// ============================================================================
// Kernel 1b: Fast 1024-Bin Stage 1 Surviving-Tile Selector (1 CTA per group)
// ============================================================================

__global__ void __launch_bounds__(kEnvMathThreads, 1)
env_stage1_select_kernel(const __grid_constant__ IndexerFullScanParams p,
                         const uint4* __restrict__ groups,
                         const std::uint32_t* __restrict__ group_count,
                         std::int32_t wave_g_beg,
                         std::int32_t wave_g_end,
                         std::int32_t max_shard_tiles,
                         bool is_source,
                         const float* __restrict__ ws_tile_ub,
                         const float* __restrict__ ws_tile_mid,
                         std::uint32_t* __restrict__ surv_tiles,
                         std::uint32_t* __restrict__ surv_counts) {
    __shared__ EnvHistScratch hs;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const std::uint32_t ng_total = *group_count;
    const std::uint32_t w_beg = static_cast<std::uint32_t>(wave_g_beg);
    const std::uint32_t w_end = min(ng_total, static_cast<std::uint32_t>(wave_g_end));
    if (w_beg >= w_end) return;
    const std::uint32_t w_cnt = w_end - w_beg;

    const std::uint32_t shard_count = static_cast<std::uint32_t>(p.shard_count > 1 ? p.shard_count : 1);
    const std::uint32_t shard_rank = static_cast<std::uint32_t>(p.shard_count > 1 ? p.shard_rank : 0);
    const std::uint32_t rpp = static_cast<std::uint32_t>(p.rows_per_page);
    const std::uint32_t pages_per_tile = static_cast<std::uint32_t>(kTilePositions) / rpp;
    const bool is_strict = (p.envelope.mode == kEnvelopeModeStrict);

    for (std::uint32_t g_loc = blockIdx.x; g_loc < w_cnt; g_loc += gridDim.x) {
        const uint4 grp = groups[w_beg + g_loc];
        const std::int32_t r0 = static_cast<std::int32_t>(grp.x);
        const int r_cnt = static_cast<int>(grp.y);
        const std::int32_t req = static_cast<std::int32_t>(grp.z);
        const std::uint32_t max_vis = grp.w;

        std::uint32_t* dst_surv = surv_tiles + static_cast<std::size_t>(g_loc) * static_cast<std::size_t>(max_shard_tiles);
        if (req < 0 || req >= p.num_reqs || max_vis == 0u) {
            if (tid == 0) surv_counts[g_loc] = 0u;
            __syncthreads();
            continue;
        }

        const std::uint32_t total_tiles = (max_vis + kTilePositions - 1u) / kTilePositions;
        const std::uint32_t tiles_per_shard = (total_tiles + shard_count - 1u) / shard_count;
        const std::uint32_t shard_begin = min(total_tiles, shard_rank * tiles_per_shard);
        const std::uint32_t shard_end = min(total_tiles, shard_begin + tiles_per_shard);
        const std::uint32_t shard_tiles = shard_end - shard_begin;
        if (shard_tiles == 0u) {
            if (tid == 0) surv_counts[g_loc] = 0u;
            __syncthreads();
            continue;
        }

        const std::uint32_t min_keep_tiles = max(
            1u,
            (static_cast<std::uint32_t>(max(1, p.envelope.min_keep_pages)) + pages_per_tile - 1u) / pages_per_tile);
        const std::uint32_t topm_keep_tiles = is_strict
            ? min(shard_tiles, is_source ? 288u : 48u)
            : min(shard_tiles,
                  max(min_keep_tiles,
                      static_cast<std::uint32_t>(ceilf(p.envelope.keep_ratio * static_cast<float>(shard_tiles)))));

        // Short context or no active row > kTopK or keep_all -> keep every shard tile!
        bool any_active = false;
        for (int rr = 0; rr < r_cnt; ++rr) {
            if (clamp_causal_limit(p.row_causal_limits[r0 + rr], p.max_pages, p.rows_per_page) > kTopK) {
                any_active = true;
                break;
            }
        }
        if (!any_active || max_vis < static_cast<std::uint32_t>(max(1, p.envelope.min_visible)) ||
            (!is_strict && topm_keep_tiles >= shard_tiles)) {
            for (std::uint32_t t = static_cast<std::uint32_t>(tid); t < shard_tiles; t += kEnvMathThreads) {
                dst_surv[t] = shard_begin + t;
            }
            if (tid == 0) surv_counts[g_loc] = shard_tiles;
            __syncthreads();
            continue;
        }

        const float* rank_scores = is_strict
            ? (ws_tile_mid + static_cast<std::size_t>(g_loc) * static_cast<std::size_t>(max_shard_tiles))
            : (ws_tile_ub + static_cast<std::size_t>(g_loc) * static_cast<std::size_t>(max_shard_tiles));

        const std::uint32_t th_key = env_find_kth_fp32_512(rank_scores, shard_tiles, topm_keep_tiles, hs, tid);

        if (tid == 0) {
            hs.out_cnt = 0u;
            hs.kmax = 0u;
        }
        __syncthreads();

        constexpr std::uint32_t kInfKey = 0xff800000u;
        std::uint32_t my_gt = 0u;
        for (std::uint32_t t = static_cast<std::uint32_t>(tid); t < shard_tiles; t += kEnvMathThreads) {
            const std::uint32_t k = select::order_key(rank_scores[t]);
            if (k > th_key || k >= kInfKey) ++my_gt;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) my_gt += __shfl_xor_sync(0xffffffffu, my_gt, o);
        if (lane == 0) atomicAdd(&hs.kmax, my_gt);
        __syncthreads();

        const std::uint32_t gt_cnt = hs.kmax;
        const std::uint32_t eq_budget = (topm_keep_tiles > gt_cnt) ? (topm_keep_tiles - gt_cnt) : 0u;
        if (tid == 0) {
            hs.out_cnt = 0u;
            hs.kmin = 0u;
        }
        __syncthreads();

        const std::uint32_t padded_t =
            ((shard_tiles + kEnvMathThreads - 1u) / kEnvMathThreads) * kEnvMathThreads;
        for (std::uint32_t t0 = 0u; t0 < padded_t; t0 += kEnvMathThreads) {
            const std::uint32_t t = t0 + static_cast<std::uint32_t>(tid);
            bool take = false;
            if (t < shard_tiles) {
                const std::uint32_t k = select::order_key(rank_scores[t]);
                if (k > th_key || k >= kInfKey) {
                    take = true;
                } else if (k == th_key && eq_budget > 0u) {
                    const std::uint32_t eq_idx = atomicAdd(&hs.kmin, 1u);
                    if (eq_idx < eq_budget) take = true;
                }
            }
            const std::uint32_t wmask = __ballot_sync(0xffffffffu, take);
            if (lane == 0) hs.warp_scan[tid >> 5] = static_cast<std::uint32_t>(__popc(wmask));
            __syncthreads();
            if (tid < 32) {
                std::uint32_t v = (tid < 16) ? hs.warp_scan[tid] : 0u;
                std::uint32_t scan = v;
#pragma unroll
                for (int o = 1; o < 16; o <<= 1) {
                    const std::uint32_t other = __shfl_up_sync(0xffffffffu, scan, o);
                    if (tid >= o) scan += other;
                }
                if (tid < 16) hs.warp_scan[tid] = scan - v;
                if (tid == 15) hs.kmax = scan;
            }
            __syncthreads();
            const std::uint32_t base_out = hs.out_cnt + hs.warp_scan[tid >> 5];
            if (take) {
                const std::uint32_t pos_in_w = static_cast<std::uint32_t>(__popc(wmask & ((1u << lane) - 1u)));
                dst_surv[base_out + pos_in_w] = shard_begin + t;
            }
            __syncthreads();
            if (tid == 0) hs.out_cnt += hs.kmax;
            __syncthreads();
        }
        if (tid == 0) surv_counts[g_loc] = hs.out_cnt;
        __syncthreads();
    }
}

// ============================================================================
// Kernel 1c (Strict Lossless Mode): Exact seed threshold tau -> filter ub >= tau
// Supports both FP32 score-buffer seed (Prefill & L20) and Entry-buffer seed (Decode C2)!
// ============================================================================

__global__ void __launch_bounds__(kEnvMathThreads, 1)
env_strict_filter_kernel(const __grid_constant__ IndexerFullScanParams p,
                         const uint4* __restrict__ groups,
                         const std::uint32_t* __restrict__ group_count,
                         std::int32_t wave_g_beg,
                         std::int32_t wave_g_end,
                         std::int32_t group_size,
                         std::int32_t max_shard_tiles,
                         std::int32_t seed_pos_stride,
                         std::int32_t seed_blk_stride,
                         bool is_source,
                         const float* __restrict__ seed_pos_scores,
                         const float* __restrict__ seed_blk_scores,
                         const select::Entry* __restrict__ seed_entries,
                         const std::uint32_t* __restrict__ seed_entry_counts,
                         std::int32_t seed_splits,
                         std::int32_t seed_total_splits,
                         const float* __restrict__ ws_tile_ub,
                         std::uint32_t* __restrict__ surv_tiles,
                         std::uint32_t* __restrict__ surv_counts,
                         std::int32_t max_seed_scored,
                         bool delta_only,
                         const select::Entry* __restrict__ seed_blk_entries = nullptr,
                         const std::uint32_t* __restrict__ seed_blk_counts = nullptr) {
    constexpr std::uint32_t kMaxSeedBmTiles = 65536u;
    __shared__ EnvHistScratch hs;
    __shared__ float s_group_tau;
    __shared__ std::uint32_t seed_bm[kMaxSeedBmTiles / 32u];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const std::uint32_t ng_total = *group_count;
    const std::uint32_t w_beg = static_cast<std::uint32_t>(wave_g_beg);
    const std::uint32_t w_end = min(ng_total, static_cast<std::uint32_t>(wave_g_end));
    if (w_beg >= w_end) return;
    const std::uint32_t w_cnt = w_end - w_beg;

    const std::uint32_t shard_count = static_cast<std::uint32_t>(p.shard_count > 1 ? p.shard_count : 1);
    const std::uint32_t shard_rank = static_cast<std::uint32_t>(p.shard_count > 1 ? p.shard_rank : 0);

    for (std::uint32_t g_loc = blockIdx.x; g_loc < w_cnt; g_loc += gridDim.x) {
        const uint4 grp = groups[w_beg + g_loc];
        const std::int32_t r0 = static_cast<std::int32_t>(grp.x);
        const int r_cnt = static_cast<int>(grp.y);
        const std::int32_t req = static_cast<std::int32_t>(grp.z);
        const std::uint32_t max_vis = grp.w;

        if (req < 0 || req >= p.num_reqs || max_vis == 0u) {
            if (tid == 0) surv_counts[g_loc] = 0u;
            __syncthreads();
            continue;
        }

        const std::uint32_t total_tiles = (max_vis + kTilePositions - 1u) / kTilePositions;
        const std::uint32_t tiles_per_shard = (total_tiles + shard_count - 1u) / shard_count;
        const std::uint32_t shard_begin = min(total_tiles, shard_rank * tiles_per_shard);
        const std::uint32_t shard_end = min(total_tiles, shard_begin + tiles_per_shard);
        const std::uint32_t shard_tiles = shard_end - shard_begin;

        std::uint32_t* dst_surv = surv_tiles + static_cast<std::size_t>(g_loc) * static_cast<std::size_t>(max_shard_tiles);
        const std::uint32_t n_seed = surv_counts[g_loc];
        const std::uint32_t n_scored =
            (max_seed_scored > 0) ? min(n_seed, static_cast<std::uint32_t>(max_seed_scored)) : n_seed;
        const bool use_bm = delta_only && (shard_tiles <= kMaxSeedBmTiles);

        if (use_bm) {
            if (n_scored >= shard_tiles) {
                if (tid == 0) surv_counts[g_loc] = 0u;
                __syncthreads();
                continue;
            }
            const std::uint32_t bm_words = (shard_tiles + 31u) >> 5;
            for (std::uint32_t w = static_cast<std::uint32_t>(tid); w < bm_words; w += kEnvMathThreads) {
                seed_bm[w] = 0u;
            }
            __syncthreads();
            for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < n_scored; i += kEnvMathThreads) {
                const std::uint32_t tile = dst_surv[i];
                if (tile >= shard_begin && tile < shard_end) {
                    const std::uint32_t loc = tile - shard_begin;
                    atomicOr(&seed_bm[loc >> 5], 1u << (loc & 31u));
                }
            }
            __syncthreads();
        } else if (n_seed >= shard_tiles || max_vis < static_cast<std::uint32_t>(max(1, p.envelope.min_visible))) {
            __syncthreads();
            continue;
        }

        const std::uint32_t n_seed_pos = n_scored * kTilePositions;
        const std::uint32_t n_seed_blk = n_scored * kBlocksPerTile;
        if (tid == 0) s_group_tau = INFINITY;
        __syncthreads();

        bool can_prune = (n_seed < shard_tiles) && (max_vis >= static_cast<std::uint32_t>(max(1, p.envelope.min_visible)));
        for (int rr = 0; can_prune && rr < r_cnt; ++rr) {
            const std::int32_t lim = clamp_causal_limit(
                p.row_causal_limits[r0 + rr], p.max_pages, p.rows_per_page);
            if (lim <= kTopK) continue;

            const std::int64_t slot_row = static_cast<std::int64_t>(g_loc) * group_size + rr;
            float row_tau = -INFINITY;

            if (seed_entries != nullptr) {
                // Entry-based seed (Decode C2): gather split entries -> find 512th score.
                const std::int64_t row_base = slot_row * static_cast<std::int64_t>(seed_total_splits);
                std::uint32_t tot_e = 0u;
                for (int sp = 0; sp < seed_splits; ++sp) tot_e += seed_entry_counts[row_base + sp];
                if (tot_e < static_cast<std::uint32_t>(kTopK)) {
                    can_prune = false;
                    break;
                }
                if (seed_splits == 1) {
                    // Single split emitted top-512 entries: minimum score IS the exact 512th score!
                    const select::Entry* ep = seed_entries + row_base * static_cast<std::int64_t>(kTopK);
                    float my_mn = INFINITY;
                    for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < tot_e; i += kEnvMathThreads) {
                        const float sc = ep[i].score;
                        my_mn = (sc == sc) ? fminf(my_mn, sc) : -INFINITY;
                    }
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) my_mn = fminf(my_mn, __shfl_xor_sync(0xffffffffu, my_mn, o));
                    if (lane == 0) hs.hist[tid >> 5] = __float_as_uint(my_mn);
                    __syncthreads();
                    if (tid == 0) {
                        float mn = INFINITY;
                        for (int w = 0; w < 16; ++w) mn = fminf(mn, __uint_as_float(hs.hist[w]));
                        s_group_tau = fminf(s_group_tau, mn);
                    }
                    __syncthreads();
                    row_tau = INFINITY;
                } else {
                    // Multi-split seed: exact 512th across all splits (fast 1024-bin radix over <= 4096 entries).
                    std::uint32_t prefix = 0u;
                    std::uint32_t rem = static_cast<std::uint32_t>(kTopK);
                    for (int pass = 0; pass < 4; ++pass) {
                        const int shift = (pass == 0) ? 22 : ((pass == 1) ? 12 : ((pass == 2) ? 6 : 0));
                        const std::uint32_t mask_hi = (pass == 0) ? 0u : ((pass == 1) ? 0xffc00000u : ((pass == 2) ? 0xfffff000u : 0xffffffc0u));
                        const std::uint32_t bin_mask = (pass < 2) ? 0x3ffu : 0x3fu;
                        if (pass < 2) { hs.hist[tid] = 0u; hs.hist[tid + 512] = 0u; }
                        else if (tid < 64) { hs.hist[tid] = 0u; }
                        __syncthreads();
                        for (int sp = 0; sp < seed_splits; ++sp) {
                            const std::uint32_t cnt = seed_entry_counts[row_base + sp];
                            const select::Entry* ep = seed_entries + (row_base + sp) * static_cast<std::int64_t>(kTopK);
                            for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < cnt; i += kEnvMathThreads) {
                                const std::uint32_t k = select::order_key(ep[i].score);
                                if ((k & mask_hi) == prefix) atomicAdd(&hs.hist[(k >> shift) & bin_mask], 1u);
                            }
                        }
                        __syncthreads();
                        if (pass < 2) env_scan_desc_1024(hs, rem, tid);
                        else env_scan_desc_64(hs, rem, tid);
                        rem -= hs.out_cnt;
                        prefix |= (hs.kmin << shift);
                        if (rem == 0u) break;
                    }
                    row_tau = select::key_score(prefix);
                }
                if (is_source && seed_blk_entries != nullptr && seed_blk_counts != nullptr) {
                    const std::uint32_t keep_b = static_cast<std::uint32_t>(p.max_cand_blocks);
                    std::uint32_t tot_b = 0u;
                    for (int sp = 0; sp < seed_splits; ++sp) tot_b += seed_blk_counts[row_base + sp];
                    if (tot_b < keep_b) {
                        can_prune = false;
                        break;
                    }
                    std::uint32_t b_prefix = 0u;
                    std::uint32_t b_rem = keep_b;
                    for (int pass = 0; pass < 4; ++pass) {
                        const int shift = (pass == 0) ? 22 : ((pass == 1) ? 12 : ((pass == 2) ? 6 : 0));
                        const std::uint32_t mask_hi = (pass == 0) ? 0u : ((pass == 1) ? 0xffc00000u : ((pass == 2) ? 0xfffff000u : 0xffffffc0u));
                        const std::uint32_t bin_mask = (pass < 2) ? 0x3ffu : 0x3fu;
                        if (pass < 2) { hs.hist[tid] = 0u; hs.hist[tid + 512] = 0u; }
                        else if (tid < 64) { hs.hist[tid] = 0u; }
                        __syncthreads();
                        for (int sp = 0; sp < seed_splits; ++sp) {
                            const std::uint32_t cnt = seed_blk_counts[row_base + sp];
                            const select::Entry* ep = seed_blk_entries + (row_base + sp) * static_cast<std::int64_t>(keep_b);
                            for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < cnt; i += kEnvMathThreads) {
                                const std::uint32_t k = select::order_key(ep[i].score);
                                if ((k & mask_hi) == b_prefix) atomicAdd(&hs.hist[(k >> shift) & bin_mask], 1u);
                            }
                        }
                        __syncthreads();
                        if (pass < 2) env_scan_desc_1024(hs, b_rem, tid);
                        else env_scan_desc_64(hs, b_rem, tid);
                        b_rem -= hs.out_cnt;
                        b_prefix |= (hs.kmin << shift);
                        if (b_rem == 0u) break;
                    }
                    row_tau = fminf(row_tau, select::key_score(b_prefix));
                }
                if (seed_splits == 1 && !(is_source && seed_blk_entries != nullptr)) {
                    continue;
                }
            } else {
                const float* ps = seed_pos_scores + slot_row * static_cast<std::int64_t>(seed_pos_stride);
                if (tid == 0) hs.out_cnt = 0u;
                __syncthreads();
                std::uint32_t my_v = 0u;
                for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < n_seed_pos; i += kEnvMathThreads) {
                    const float v = ps[i];
                    if (v == v && v > -1e30f) ++my_v;
                }
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) my_v += __shfl_xor_sync(0xffffffffu, my_v, o);
                if (lane == 0) atomicAdd(&hs.out_cnt, my_v);
                __syncthreads();
                if (hs.out_cnt < static_cast<std::uint32_t>(kTopK)) {
                    can_prune = false;
                    break;
                }
                const std::uint32_t pos_th_k = env_find_kth_fp32_512(ps, n_seed_pos, kTopK, hs, tid);
                row_tau = select::key_score(pos_th_k);

                if (is_source && seed_blk_scores != nullptr) {
                    const float* bs = seed_blk_scores + slot_row * static_cast<std::int64_t>(seed_blk_stride);
                    if (tid == 0) hs.out_cnt = 0u;
                    __syncthreads();
                    std::uint32_t my_bv = 0u;
                    for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < n_seed_blk; i += kEnvMathThreads) {
                        const float v = bs[i];
                        if (v == v && v > -1e30f) ++my_bv;
                    }
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) my_bv += __shfl_xor_sync(0xffffffffu, my_bv, o);
                    if (lane == 0) atomicAdd(&hs.out_cnt, my_bv);
                    __syncthreads();
                    if (hs.out_cnt < static_cast<std::uint32_t>(p.max_cand_blocks)) {
                        can_prune = false;
                        break;
                    }
                    const std::uint32_t blk_th_k =
                        env_find_kth_fp32_512(bs, n_seed_blk, static_cast<std::uint32_t>(p.max_cand_blocks), hs, tid);
                    row_tau = fminf(row_tau, select::key_score(blk_th_k));
                }
            }
            if (tid == 0) s_group_tau = fminf(s_group_tau, row_tau);
            __syncthreads();
        }

        const float group_tau = (can_prune && isfinite(s_group_tau))
                                    ? (s_group_tau - fmaxf(1e-3f, 1e-4f * fabsf(s_group_tau)))
                                    : -INFINITY;
        const float* ub_row = ws_tile_ub + static_cast<std::size_t>(g_loc) * static_cast<std::size_t>(max_shard_tiles);

        if (tid == 0) hs.out_cnt = 0u;
        __syncthreads();

        const std::uint32_t padded_t =
            ((shard_tiles + kEnvMathThreads - 1u) / kEnvMathThreads) * kEnvMathThreads;
        for (std::uint32_t t0 = 0u; t0 < padded_t; t0 += kEnvMathThreads) {
            const std::uint32_t t = t0 + static_cast<std::uint32_t>(tid);
            bool take = false;
            if (t < shard_tiles) {
                const bool in_seed = use_bm && (((seed_bm[t >> 5] >> (t & 31u)) & 1u) != 0u);
                if (!in_seed) {
                    const float ub = ub_row[t];
                    take = (!can_prune) || !(ub < group_tau);
                }
            }
            const std::uint32_t wmask = __ballot_sync(0xffffffffu, take);
            if (lane == 0) hs.warp_scan[tid >> 5] = static_cast<std::uint32_t>(__popc(wmask));
            __syncthreads();
            if (tid < 32) {
                std::uint32_t v = (tid < 16) ? hs.warp_scan[tid] : 0u;
                std::uint32_t scan = v;
#pragma unroll
                for (int o = 1; o < 16; o <<= 1) {
                    const std::uint32_t other = __shfl_up_sync(0xffffffffu, scan, o);
                    if (tid >= o) scan += other;
                }
                if (tid < 16) hs.warp_scan[tid] = scan - v;
                if (tid == 15) hs.kmax = scan;
            }
            __syncthreads();
            const std::uint32_t base_out = hs.out_cnt + hs.warp_scan[tid >> 5];
            if (take) {
                const std::uint32_t pos_in_w = static_cast<std::uint32_t>(__popc(wmask & ((1u << lane) - 1u)));
                dst_surv[base_out + pos_in_w] = shard_begin + t;
            }
            __syncthreads();
            if (tid == 0) hs.out_cnt += hs.kmax;
            __syncthreads();
        }
        if (tid == 0) surv_counts[g_loc] = hs.out_cnt;
        __syncthreads();
    }
}

// ============================================================================
// Kernel 2A (Decode/Verify C2 Plain): 4-WG Parallel Direct-Load Sparse-Tile Scorer
// + In-SMEM Running Top-512 Compaction (ZERO global score buffer, ALL 4 WGs active!)
// ============================================================================

struct alignas(128) EnvStage2KvTile {
    std::uint8_t data[kTilePositions * kPackedBytesPerHead];  // 4,096 B
    std::uint32_t scales[kTilePositions];                     // 256 B
};

struct EnvDecRawTile {
    uint4 d0, d1;
    std::uint32_t s0, s1;
    std::uint32_t pos0, pos1;
    bool v0, v1;
};

template <bool EmitBlk>
struct EnvStage2Decode4WgShared {
    alignas(1024) std::uint8_t q[5 * kHeads * kHeadDim];          // 20 KB (5 rows)
    alignas(128) EnvStage2KvTile kv[4][2];                        // 34.8 KB (4 WGs x 2-stage TMA)
    float weights[5][kHeads];                                     // 640 B
    alignas(16) float pos_scores[5][kEnvDecPosCap];               // 40 KB
    alignas(16) std::uint32_t pos_ids[5][kEnvDecPosCap];          // 40 KB
    select::Fast256Scratch fs;                                    //  5 KB
    std::uint64_t tma_bar[4][2];                                  //  64 B
    std::uint32_t tma_vmask[4][2];                                //  32 B
    std::uint32_t tma_tile[4][2];                                 //  32 B
    std::uint32_t pos_count[5];
    std::uint32_t blk_count[5];
    select::Threshold pos_th[5];
    std::uint32_t vis[5];
    FoldTable fold;
    // In-SMEM overflow compaction staging for L20 candidate blocks when my_tiles > 256.
    alignas(16) float blk_over_scores[EmitBlk ? 5 : 1][EmitBlk ? kEnvDecBlkOverCap : 1];
    alignas(16) std::uint32_t blk_over_ids[EmitBlk ? 5 : 1][EmitBlk ? kEnvDecBlkOverCap : 1];
    alignas(16) float blk_tmp_scores[EmitBlk ? kEnvDecBlkCap : 1];
    alignas(16) std::uint32_t blk_tmp_ids[EmitBlk ? kEnvDecBlkCap : 1];
    std::uint32_t blk_over_cnt[EmitBlk ? 5 : 1];
    std::uint32_t blk_tmp_cnt;
    select::Threshold blk_th[EmitBlk ? 5 : 1];
};
static_assert(sizeof(EnvStage2Decode4WgShared<false>) + 1024u <= 164u * 1024u,
              "EnvStage2Decode4WgShared<false> exceeds 164 KiB SMEM");
static_assert(sizeof(EnvStage2Decode4WgShared<true>) + 1024u <= 196u * 1024u,
              "EnvStage2Decode4WgShared<true> exceeds 196 KiB SMEM");

__device__ __forceinline__ void env_rs_issue_four_m64n64(float (&d)[32],
                                                         const std::uint32_t (&a)[4][4],
                                                         const std::uint64_t (&b)[4]) {
    asm volatile(
        "{\n\t"
        ".reg .pred p_set, p_add;\n\t"
        "setp.ne.b32 p_set, 0, 0;\n\t"
        "setp.ne.b32 p_add, 1, 0;\n\t"
        "wgmma.fence.sync.aligned;\n\t"
        "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
        "{%32,%33,%34,%35}, %48, p_set, 1, 1;\n\t"
        "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
        "{%36,%37,%38,%39}, %49, p_add, 1, 1;\n\t"
        "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
        "{%40,%41,%42,%43}, %50, p_add, 1, 1;\n\t"
        "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
        "{%44,%45,%46,%47}, %51, p_add, 1, 1;\n\t"
        "wgmma.commit_group.sync.aligned;\n\t"
        "}"
        : "=&f"(d[0]), "=&f"(d[1]), "=&f"(d[2]), "=&f"(d[3]), "=&f"(d[4]), "=&f"(d[5]), "=&f"(d[6]), "=&f"(d[7]),
          "=&f"(d[8]), "=&f"(d[9]), "=&f"(d[10]), "=&f"(d[11]), "=&f"(d[12]), "=&f"(d[13]), "=&f"(d[14]), "=&f"(d[15]),
          "=&f"(d[16]), "=&f"(d[17]), "=&f"(d[18]), "=&f"(d[19]), "=&f"(d[20]), "=&f"(d[21]), "=&f"(d[22]), "=&f"(d[23]),
          "=&f"(d[24]), "=&f"(d[25]), "=&f"(d[26]), "=&f"(d[27]), "=&f"(d[28]), "=&f"(d[29]), "=&f"(d[30]), "=&f"(d[31])
        : "r"(a[0][0]), "r"(a[0][1]), "r"(a[0][2]), "r"(a[0][3]),
          "r"(a[1][0]), "r"(a[1][1]), "r"(a[1][2]), "r"(a[1][3]),
          "r"(a[2][0]), "r"(a[2][1]), "r"(a[2][2]), "r"(a[2][3]),
          "r"(a[3][0]), "r"(a[3][1]), "r"(a[3][2]), "r"(a[3][3]),
          "l"(b[0]), "l"(b[1]), "l"(b[2]), "l"(b[3])
        : "memory");
}

__device__ __forceinline__ void env_dec_load_pos(const IndexerFullScanParams& p,
                                                 const std::int32_t* req_pages,
                                                 std::uint32_t page_shift,
                                                 std::uint32_t page_mask,
                                                 std::int64_t scale_plane_offset,
                                                 std::uint32_t pos,
                                                 std::uint32_t max_vis,
                                                 int quad,
                                                 uint4& d_out,
                                                 std::uint32_t& s_out,
                                                 bool& v_out) {
    v_out = false;
    d_out = make_uint4(0u, 0u, 0u, 0u);
    s_out = 0u;
    if (pos < max_vis) {
        const std::uint32_t page_idx = pos >> page_shift;
        const std::int32_t phys = load_phys_page(req_pages, page_idx, p.max_pages);
        if (phys >= 0 && phys < p.num_pages) {
            const std::uint32_t in_page = pos & page_mask;
            const std::uint8_t* page_ptr =
                p.k_cache + static_cast<std::int64_t>(phys) * p.k_page_stride_bytes;
            d_out = *reinterpret_cast<const uint4*>(
                page_ptr + static_cast<std::int64_t>(in_page) * kPackedBytesPerHead + quad * 16);
            s_out = *reinterpret_cast<const std::uint32_t*>(
                page_ptr + scale_plane_offset + static_cast<std::int64_t>(in_page) * 4);
            v_out = true;
        }
    }
}

template <bool EmitBlk = false, bool UseTma = true>
__global__ void __launch_bounds__(kEnvMathThreads, 1)
env_stage2_decode_4wg_kernel(const __grid_constant__ IndexerFullScanParams p,
                             const uint4* __restrict__ groups,
                             const std::uint32_t* __restrict__ group_count,
                             std::int32_t wave_g_beg,
                             std::int32_t wave_g_end,
                             std::int32_t max_shard_tiles,
                             std::int32_t split_k,
                             std::int32_t split_offset,
                             std::int32_t total_splits,
                             const std::uint32_t* __restrict__ surv_tiles,
                             const std::uint32_t* __restrict__ surv_counts,
                             select::Entry* __restrict__ split_entries,
                             std::uint32_t* __restrict__ split_counts,
                             select::Entry* __restrict__ split_blk_entries = nullptr,
                             std::uint32_t* __restrict__ split_blk_counts = nullptr) {
    extern __shared__ std::uint8_t raw_shared[];
    auto& s = *reinterpret_cast<EnvStage2Decode4WgShared<EmitBlk>*>(
        raw_shared + ((1024u - (smem_u32(raw_shared) & 1023u)) & 1023u));

    const int tid = threadIdx.x;
    const int wg = tid >> 7;
    const int t_in_wg = tid & 127;
    const int warp_in_wg = t_in_wg >> 5;
    const int lane = tid & 31;
    const int quad = lane & 3;
    const std::uint32_t tok_in_blk = static_cast<std::uint32_t>(lane >> 2);
    const std::uint32_t local0 = static_cast<std::uint32_t>(warp_in_wg * 16) + tok_in_blk;
    const std::uint32_t local1 = local0 + 8u;

    const std::uint32_t ng_total = *group_count;
    const std::uint32_t w_beg = static_cast<std::uint32_t>(wave_g_beg);
    const std::uint32_t w_end = min(ng_total, static_cast<std::uint32_t>(wave_g_end));
    if (w_beg >= w_end) return;
    const std::uint32_t w_cnt = w_end - w_beg;
    const std::uint32_t ks = static_cast<std::uint32_t>(max(1, split_k));
    const std::uint32_t total_tasks = w_cnt * ks;

    const std::uint32_t rpp = static_cast<std::uint32_t>(p.rows_per_page);
    const std::uint32_t page_shift = static_cast<std::uint32_t>(env_ctz_u32(rpp));
    const std::uint32_t page_mask = rpp - 1u;
    const std::int64_t scale_plane_offset = static_cast<std::int64_t>(rpp) * kPackedBytesPerHead;
    const std::uint32_t chunk_rows = min(rpp, static_cast<std::uint32_t>(kTilePositions));
    const std::uint32_t chunk_shift = static_cast<std::uint32_t>(env_ctz_u32(chunk_rows));
    const std::uint32_t num_chunks = static_cast<std::uint32_t>(kTilePositions) >> chunk_shift;
    const std::uint32_t data_bytes = chunk_rows * kPackedBytesPerHead;
    const std::uint32_t scale_bytes = chunk_rows * 4u;
    const std::uint64_t l2_evict = l2_policy_evict_first();

    if (tid == 0) s.fold = make_fold_table();
    __syncthreads();

    const std::uint64_t q0_b = make_q_descriptor(s.q, 0);
    const std::uint64_t q2_b = make_q_descriptor(s.q + 2 * kHeads * kHeadDim, 0);
    const std::uint64_t q4_b = make_q_descriptor(s.q + 4 * kHeads * kHeadDim, 0);
    const std::uint64_t q0_d[4] = {q0_b, q0_b + 2ull, q0_b + 4ull, q0_b + 6ull};
    const std::uint64_t q2_d[4] = {q2_b, q2_b + 2ull, q2_b + 4ull, q2_b + 6ull};
    const std::uint64_t q4_d[4] = {q4_b, q4_b + 2ull, q4_b + 4ull, q4_b + 6ull};

    for (std::uint32_t task = blockIdx.x; task < total_tasks; task += gridDim.x) {
        const std::uint32_t g_loc = task / ks;
        const std::uint32_t split = task % ks;
        const uint4 grp = groups[w_beg + g_loc];
        const std::int32_t r0 = static_cast<std::int32_t>(grp.x);
        const int r_cnt = static_cast<int>(grp.y);
        const std::int32_t req = static_cast<std::int32_t>(grp.z);
        const std::uint32_t max_vis = grp.w;

        const std::uint32_t n_surv = (req >= 0 && req < p.num_reqs && max_vis > 0u) ? surv_counts[g_loc] : 0u;
        const std::uint32_t per_split = (n_surv + ks - 1u) / ks;
        const std::uint32_t step_beg = min(n_surv, split * per_split);
        const std::uint32_t step_end = min(n_surv, step_beg + per_split);
        const std::uint32_t my_tiles = step_end - step_beg;

        if (my_tiles == 0u) {
            if (tid < r_cnt) {
                const std::int64_t slot_row = static_cast<std::int64_t>(g_loc) * 5 + tid;
                const std::int64_t out_slot = slot_row * static_cast<std::int64_t>(total_splits) + split_offset + split;
                split_counts[out_slot] = 0u;
                if constexpr (EmitBlk) {
                    if (split_blk_counts != nullptr) split_blk_counts[out_slot] = 0u;
                }
            }
            __syncthreads();
            continue;
        }

        const std::uint32_t keep_b =
            min(static_cast<std::uint32_t>(max(0, p.max_cand_blocks)),
                static_cast<std::uint32_t>(kMaxCandidateBlocks));
        const bool need_blk_compact =
            EmitBlk && (keep_b > 0u) &&
            (my_tiles * static_cast<std::uint32_t>(kBlocksPerTile) > keep_b);
        if (tid < 5) {
            s.pos_count[tid] = 0u;
            s.blk_count[tid] = 0u;
            s.pos_th[tid] = {0u, 0u};
            if constexpr (EmitBlk) {
                s.blk_over_cnt[tid] = 0u;
                s.blk_th[tid] = {0u, 0u};
            }
            s.vis[tid] = (tid < r_cnt)
                             ? static_cast<std::uint32_t>(clamp_causal_limit(
                                   p.row_causal_limits[r0 + tid], p.max_pages, p.rows_per_page))
                             : 0u;
        }
        if constexpr (UseTma) {
            if (t_in_wg == 0) {
                mbarrier_init(&s.tma_bar[wg][0], 1u);
                mbarrier_init(&s.tma_bar[wg][1], 1u);
            }
        }
        if (wg < r_cnt) {
            build_q_smem_direct(s.q, s.weights[wg], s.fold, p, r0 + wg, wg * kHeads, t_in_wg);
        }
        if (r_cnt == 5 && wg == 0) {
            build_q_smem_direct(s.q, s.weights[4], s.fold, p, r0 + 4, 4 * kHeads, t_in_wg);
        }
        fence_proxy_async_shared();
        __syncthreads();

        const std::int32_t* req_pages = resolve_page_table_row(
            p.page_table, p.page_table_row_stride, p.page_table_num_rows, p.req_slot_ids, p.num_reqs, req);
        const std::uint32_t* g_surv =
            surv_tiles + static_cast<std::size_t>(g_loc) * static_cast<std::size_t>(max_shard_tiles) + step_beg;

        const std::uint32_t num_steps = (my_tiles + 3u) >> 2;
        const std::uint32_t first_t = static_cast<std::uint32_t>(wg);
        const std::uint32_t my_steps =
            (first_t < my_tiles) ? (((my_tiles - 1u - first_t) >> 2) + 1u) : 0u;

        auto load_tile = [&](std::uint32_t idx, EnvDecRawTile& out) {
            const std::uint32_t tile = g_surv[idx];
            out.pos0 = tile * kTilePositions + local0;
            out.pos1 = tile * kTilePositions + local1;
            env_dec_load_pos(p, req_pages, page_shift, page_mask, scale_plane_offset,
                             out.pos0, max_vis, quad, out.d0, out.s0, out.v0);
            env_dec_load_pos(p, req_pages, page_shift, page_mask, scale_plane_offset,
                             out.pos1, max_vis, quad, out.d1, out.s1, out.v1);
        };

        auto issue_tile_tma = [&](std::uint32_t idx, int st) {
            if (t_in_wg == 0) {
                const std::uint32_t tile = g_surv[idx];
                const std::uint32_t tile_pos = tile * kTilePositions;
                std::uint32_t vm = 0u;
                std::uint32_t tx_bytes = 0u;
                for (std::uint32_t c = 0u; c < num_chunks; ++c) {
                    const std::uint32_t pos_c = tile_pos + c * chunk_rows;
                    if (pos_c >= max_vis) continue;
                    const std::uint32_t page_idx = pos_c >> page_shift;
                    const std::int32_t phys = load_phys_page(req_pages, page_idx, p.max_pages);
                    if (phys < 0 || phys >= p.num_pages) continue;
                    vm |= (1u << c);
                    const std::uint32_t in_page = pos_c & page_mask;
                    const std::uint8_t* page_ptr =
                        p.k_cache + static_cast<std::int64_t>(phys) * p.k_page_stride_bytes;
                    cp_async_bulk_shared_global_hint(
                        s.kv[wg][st].data + c * data_bytes,
                        page_ptr + static_cast<std::int64_t>(in_page) * kPackedBytesPerHead,
                        data_bytes, &s.tma_bar[wg][st], l2_evict);
                    cp_async_bulk_shared_global_hint(
                        s.kv[wg][st].scales + c * chunk_rows,
                        page_ptr + scale_plane_offset + static_cast<std::int64_t>(in_page) * 4,
                        scale_bytes, &s.tma_bar[wg][st], l2_evict);
                    tx_bytes += data_bytes + scale_bytes;
                }
                s.tma_vmask[wg][st] = vm;
                s.tma_tile[wg][st] = tile;
                if (tx_bytes > 0u) mbarrier_arrive_expect_tx(&s.tma_bar[wg][st], tx_bytes);
                else mbarrier_arrive(&s.tma_bar[wg][st]);
            }
        };

        auto load_tile_from_smem = [&](int st, std::uint32_t phase, EnvDecRawTile& out) {
            mbarrier_wait_parity(&s.tma_bar[wg][st], phase);
            const std::uint32_t tile = s.tma_tile[wg][st];
            const std::uint32_t vm = s.tma_vmask[wg][st];
            out.pos0 = tile * kTilePositions + local0;
            out.pos1 = tile * kTilePositions + local1;
            out.v0 = (out.pos0 < max_vis) && (((vm >> (local0 >> chunk_shift)) & 1u) != 0u);
            out.v1 = (out.pos1 < max_vis) && (((vm >> (local1 >> chunk_shift)) & 1u) != 0u);
            if (out.v0) {
                out.d0 = *reinterpret_cast<const uint4*>(
                    s.kv[wg][st].data + local0 * kPackedBytesPerHead + quad * 16);
                out.s0 = s.kv[wg][st].scales[local0];
            } else {
                out.d0 = make_uint4(0u, 0u, 0u, 0u);
                out.s0 = 0u;
            }
            if (out.v1) {
                out.d1 = *reinterpret_cast<const uint4*>(
                    s.kv[wg][st].data + local1 * kPackedBytesPerHead + quad * 16);
                out.s1 = s.kv[wg][st].scales[local1];
            } else {
                out.d1 = make_uint4(0u, 0u, 0u, 0u);
                out.s1 = 0u;
            }
        };

        auto fold_raw = [&](const EnvDecRawTile& cur, std::uint32_t (&a)[4][4], float& ksc0, float& ksc1) {
            const std::uint32_t e0 = max_scale_exp(cur.s0);
            const std::uint32_t e1 = max_scale_exp(cur.s1);
            const std::uint32_t diff0 = scale_diff_clamped(cur.s0, e0, quad);
            const std::uint32_t diff1 = scale_diff_clamped(cur.s1, e1, quad);
            const std::uint32_t l0 = s.fold.lo[diff0], h0 = s.fold.hi[diff0];
            const std::uint32_t l1 = s.fold.lo[diff1], h1 = s.fold.hi[diff1];
            const std::uint32_t w0[4] = {cur.d0.x, cur.d0.y, cur.d0.z, cur.d0.w};
            const std::uint32_t w1[4] = {cur.d1.x, cur.d1.y, cur.d1.z, cur.d1.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint2 f0 = fold_group8(w0[j], l0, h0);
                const uint2 f1 = fold_group8(w1[j], l1, h1);
                a[j][0] = f0.x; a[j][1] = f1.x; a[j][2] = f0.y; a[j][3] = f1.y;
            }
            ksc0 = ue8m0_to_float(e0);
            ksc1 = ue8m0_to_float(e1);
        };

        auto append_row = [&](int rr, std::uint32_t pos0, std::uint32_t pos1,
                              bool v0, bool v1, float sc0, float sc1) {
            const bool take0 = (quad == 0);
            const bool take1 = (quad == 1);
            const std::uint32_t pos = take0 ? pos0 : pos1;
            const float score = take0 ? sc0 : sc1;
            const bool valid_p = (take0 ? v0 : (take1 ? v1 : false)) && (pos < s.vis[rr]);
            const bool want = valid_p && select::better(select::order_key(score), pos, s.pos_th[rr]);
            select::warp_append(want, score, pos, &s.pos_count[rr],
                                s.pos_scores[rr], s.pos_ids[rr], lane);
            if constexpr (EmitBlk) {
                float bval = valid_p ? score : -INFINITY;
                bval = fmaxf(bval, __shfl_xor_sync(0xffffffffu, bval, 4));
                bval = fmaxf(bval, __shfl_xor_sync(0xffffffffu, bval, 8));
                bval = fmaxf(bval, __shfl_xor_sync(0xffffffffu, bval, 16));
                if ((lane == 0 || lane == 1) && bval > -INFINITY && split_blk_entries != nullptr) {
                    const std::uint32_t blk_id = pos >> 3;
                    const std::uint32_t last_blk = (s.vis[rr] > 0u) ? ((s.vis[rr] - 1u) >> 3) : 0xffffffffu;
                    const float bscore = (blk_id == last_blk) ? INFINITY : bval;
                    if (!need_blk_compact) {
                        const std::uint32_t dst_idx = atomicAdd(&s.blk_count[rr], 1u);
                        if (dst_idx < static_cast<std::uint32_t>(p.max_cand_blocks)) {
                            const std::int64_t slot_row = static_cast<std::int64_t>(g_loc) * 5 + rr;
                            const std::int64_t out_slot =
                                slot_row * static_cast<std::int64_t>(total_splits) + split_offset + split;
                            split_blk_entries[out_slot * static_cast<std::int64_t>(p.max_cand_blocks) + dst_idx] =
                                select::Entry{bscore, blk_id};
                        }
                    } else if (select::better(select::order_key(bscore), blk_id, s.blk_th[rr])) {
                        const std::uint32_t dst_idx = atomicAdd(&s.blk_over_cnt[rr], 1u);
                        if (dst_idx < static_cast<std::uint32_t>(kEnvDecBlkOverCap)) {
                            s.blk_over_scores[rr][dst_idx] = bscore;
                            s.blk_over_ids[rr][dst_idx] = blk_id;
                        }
                    }
                }
            }
        };

        auto flush_blk_overflow = [&]() {
            if constexpr (EmitBlk) {
                if (!need_blk_compact || split_blk_entries == nullptr || keep_b == 0u) return;
                for (int rr = 0; rr < r_cnt; ++rr) {
                    const std::uint32_t over = min(s.blk_over_cnt[rr], static_cast<std::uint32_t>(kEnvDecBlkOverCap));
                    if (over == 0u) continue;
                    const std::int64_t slot_row = static_cast<std::int64_t>(g_loc) * 5 + rr;
                    const std::int64_t out_slot =
                        slot_row * static_cast<std::int64_t>(total_splits) + split_offset + split;
                    select::Entry* dst_b =
                        split_blk_entries + out_slot * static_cast<std::int64_t>(p.max_cand_blocks);
                    const std::uint32_t cur = min(s.blk_count[rr], keep_b);
                    if (cur + over <= keep_b) {
                        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < over; i += kEnvMathThreads) {
                            dst_b[cur + i] = select::Entry{s.blk_over_scores[rr][i], s.blk_over_ids[rr][i]};
                        }
                        __syncthreads();
                        if (tid == 0) {
                            s.blk_count[rr] = cur + over;
                            s.blk_over_cnt[rr] = 0u;
                        }
                        __syncthreads();
                    } else {
                        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < cur; i += kEnvMathThreads) {
                            const select::Entry e = dst_b[i];
                            s.blk_tmp_scores[i] = e.score;
                            s.blk_tmp_ids[i] = e.position;
                        }
                        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < over; i += kEnvMathThreads) {
                            s.blk_tmp_scores[cur + i] = s.blk_over_scores[rr][i];
                            s.blk_tmp_ids[cur + i] = s.blk_over_ids[rr][i];
                        }
                        if (tid == 0) s.blk_tmp_cnt = cur + over;
                        __syncthreads();
                        select::compact_buffer_fast256_512<kEnvDecBlkCap, -1>(
                            s.blk_tmp_scores, s.blk_tmp_ids, s.blk_tmp_cnt, s.blk_th[rr],
                            keep_b, keep_b, s.fs, tid);
                        const std::uint32_t new_cnt = min(s.blk_tmp_cnt, keep_b);
                        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < new_cnt; i += kEnvMathThreads) {
                            dst_b[i] = select::Entry{s.blk_tmp_scores[i], s.blk_tmp_ids[i]};
                        }
                        __syncthreads();
                        if (tid == 0) {
                            s.blk_count[rr] = new_cnt;
                            s.blk_over_cnt[rr] = 0u;
                        }
                        __syncthreads();
                    }
                }
            }
        };

        auto maybe_compact = [&](std::uint32_t step) {
            if (((step % kEnvDecCheckSteps) == (kEnvDecCheckSteps - 1u)) && (step + 1u < num_steps)) {
                __syncthreads();
                for (int rr = 0; rr < r_cnt; ++rr) {
                    if (s.pos_count[rr] > static_cast<std::uint32_t>(kEnvDecCompactTrigger)) {
                        select::compact_buffer_fast256_512<kEnvDecPosCap, -1>(
                            s.pos_scores[rr], s.pos_ids[rr],
                            s.pos_count[rr], s.pos_th[rr],
                            kTopK, kEnvDecCompactTarget, s.fs, tid);
                    }
                }
                flush_blk_overflow();
                __syncthreads();
            }
        };

        EnvDecRawTile raw[2];
        if constexpr (UseTma) {
            if (my_steps > 0u) issue_tile_tma(first_t, 0);
            if (my_steps > 1u) issue_tile_tma(first_t + 4u, 1);
        } else {
            if (my_steps > 0u) load_tile(first_t, raw[0]);
            if (my_steps > 1u) load_tile(first_t + 4u, raw[1]);
        }

        auto prepare_step = [&](std::uint32_t step, int u,
                                std::uint32_t (&a)[4][4], float& ksc0, float& ksc1,
                                std::uint32_t& p0, std::uint32_t& p1, bool& v0, bool& v1) {
            if constexpr (UseTma) {
                EnvDecRawTile cur;
                load_tile_from_smem(u, (step >> 1) & 1u, cur);
                select::named_barrier(4 + wg, 128);
                if (step + 2u < my_steps) issue_tile_tma(first_t + (step + 2u) * 4u, u);
                fold_raw(cur, a, ksc0, ksc1);
                p0 = cur.pos0; p1 = cur.pos1; v0 = cur.v0; v1 = cur.v1;
            } else {
                fold_raw(raw[u], a, ksc0, ksc1);
                p0 = raw[u].pos0; p1 = raw[u].pos1; v0 = raw[u].v0; v1 = raw[u].v1;
            }
        };

        if (r_cnt == 1) {
            for (std::uint32_t sp = 0u; sp < num_steps; sp += 2u) {
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const std::uint32_t step = sp + static_cast<std::uint32_t>(u);
                    if (step >= num_steps) break;
                    if (step < my_steps) {
                        std::uint32_t a[4][4];
                        float ksc0, ksc1;
                        std::uint32_t p0, p1;
                        bool v0, v1;
                        prepare_step(step, u, a, ksc0, ksc1, p0, p1, v0, v1);
                        float acc[16];
                        rs_issue_four_m64n32(acc, a, q0_d);
                        if constexpr (!UseTma) {
                            if (step + 2u < my_steps) load_tile(first_t + (step + 2u) * 4u, raw[u]);
                        }
                        wgmma_wait_group<0>();
                        float sc0, sc1;
                        env_reduce_row_fp32_exact(acc, s.weights[0], quad, ksc0, ksc1, sc0, sc1);
                        append_row(0, p0, p1, v0, v1, sc0, sc1);
                    }
                    maybe_compact(step);
                }
            }
        } else if (r_cnt == 2) {
            for (std::uint32_t sp = 0u; sp < num_steps; sp += 2u) {
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const std::uint32_t step = sp + static_cast<std::uint32_t>(u);
                    if (step >= num_steps) break;
                    if (step < my_steps) {
                        std::uint32_t a[4][4];
                        float ksc0, ksc1;
                        std::uint32_t p0, p1;
                        bool v0, v1;
                        prepare_step(step, u, a, ksc0, ksc1, p0, p1, v0, v1);
                        float acc01[32];
                        env_rs_issue_four_m64n64(acc01, a, q0_d);
                        if constexpr (!UseTma) {
                            if (step + 2u < my_steps) load_tile(first_t + (step + 2u) * 4u, raw[u]);
                        }
                        wgmma_wait_group<0>();
#pragma unroll
                        for (int rr = 0; rr < 2; ++rr) {
                            float sc0, sc1;
                            env_reduce_row_fp32_exact(&acc01[16 * rr], s.weights[rr], quad, ksc0, ksc1, sc0, sc1);
                            append_row(rr, p0, p1, v0, v1, sc0, sc1);
                        }
                    }
                    maybe_compact(step);
                }
            }
        } else if (r_cnt == 4) {
            for (std::uint32_t sp = 0u; sp < num_steps; sp += 2u) {
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const std::uint32_t step = sp + static_cast<std::uint32_t>(u);
                    if (step >= num_steps) break;
                    if (step < my_steps) {
                        std::uint32_t a[4][4];
                        float ksc0, ksc1;
                        std::uint32_t p0, p1;
                        bool v0, v1;
                        prepare_step(step, u, a, ksc0, ksc1, p0, p1, v0, v1);
                        float acc[64];
                        rs_issue_four_m64n128(acc, a, q0_d);
                        if constexpr (!UseTma) {
                            if (step + 2u < my_steps) load_tile(first_t + (step + 2u) * 4u, raw[u]);
                        }
                        wgmma_wait_group<0>();
#pragma unroll
                        for (int rr = 0; rr < 4; ++rr) {
                            float sc0, sc1;
                            env_reduce_row_fp32_exact(&acc[16 * rr], s.weights[rr], quad, ksc0, ksc1, sc0, sc1);
                            append_row(rr, p0, p1, v0, v1, sc0, sc1);
                        }
                    }
                    maybe_compact(step);
                }
            }
        } else {
            for (std::uint32_t sp = 0u; sp < num_steps; sp += 2u) {
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const std::uint32_t step = sp + static_cast<std::uint32_t>(u);
                    if (step >= num_steps) break;
                    if (step < my_steps) {
                        std::uint32_t a[4][4];
                        float ksc0, ksc1;
                        std::uint32_t p0, p1;
                        bool v0, v1;
                        prepare_step(step, u, a, ksc0, ksc1, p0, p1, v0, v1);
                        float acc01[32], acc23[32];
                        env_rs_issue_four_m64n64(acc01, a, q0_d);
                        if (r_cnt == 3) {
                            float (&acc2)[16] = *reinterpret_cast<float (*)[16]>(&acc23[0]);
                            rs_issue_four_m64n32(acc2, a, q2_d);
                            if constexpr (!UseTma) {
                                if (step + 2u < my_steps) load_tile(first_t + (step + 2u) * 4u, raw[u]);
                            }
                            wgmma_wait_group<1>();
#pragma unroll
                            for (int rr = 0; rr < 2; ++rr) {
                                float sc0, sc1;
                                env_reduce_row_fp32_exact(&acc01[16 * rr], s.weights[rr], quad, ksc0, ksc1, sc0, sc1);
                                append_row(rr, p0, p1, v0, v1, sc0, sc1);
                            }
                            wgmma_wait_group<0>();
                            float sc0, sc1;
                            env_reduce_row_fp32_exact(acc2, s.weights[2], quad, ksc0, ksc1, sc0, sc1);
                            append_row(2, p0, p1, v0, v1, sc0, sc1);
                        } else {
                            env_rs_issue_four_m64n64(acc23, a, q2_d);
                            if constexpr (!UseTma) {
                                if (r_cnt == 4 && step + 2u < my_steps) load_tile(first_t + (step + 2u) * 4u, raw[u]);
                            }
                            wgmma_wait_group<1>();
#pragma unroll
                            for (int rr = 0; rr < 2; ++rr) {
                                float sc0, sc1;
                                env_reduce_row_fp32_exact(&acc01[16 * rr], s.weights[rr], quad, ksc0, ksc1, sc0, sc1);
                                append_row(rr, p0, p1, v0, v1, sc0, sc1);
                            }
                            if (r_cnt == 5) {
                                float (&acc4)[16] = *reinterpret_cast<float (*)[16]>(&acc01[0]);
                                rs_issue_four_m64n32(acc4, a, q4_d);
                                if constexpr (!UseTma) {
                                    if (step + 2u < my_steps) load_tile(first_t + (step + 2u) * 4u, raw[u]);
                                }
                                wgmma_wait_group<1>();
#pragma unroll
                                for (int rr = 0; rr < 2; ++rr) {
                                    float sc0, sc1;
                                    env_reduce_row_fp32_exact(&acc23[16 * rr], s.weights[2 + rr], quad, ksc0, ksc1, sc0, sc1);
                                    append_row(2 + rr, p0, p1, v0, v1, sc0, sc1);
                                }
                                wgmma_wait_group<0>();
                                float sc0, sc1;
                                env_reduce_row_fp32_exact(acc4, s.weights[4], quad, ksc0, ksc1, sc0, sc1);
                                append_row(4, p0, p1, v0, v1, sc0, sc1);
                            } else {
                                wgmma_wait_group<0>();
#pragma unroll
                                for (int rr = 0; rr < 2; ++rr) {
                                    float sc0, sc1;
                                    env_reduce_row_fp32_exact(&acc23[16 * rr], s.weights[2 + rr], quad, ksc0, ksc1, sc0, sc1);
                                    append_row(2 + rr, p0, p1, v0, v1, sc0, sc1);
                                }
                            }
                        }
                    }
                    maybe_compact(step);
                }
            }
        }
        __syncthreads();
        if constexpr (UseTma) {
            if (t_in_wg == 0) {
                mbarrier_inval(&s.tma_bar[wg][0]);
                mbarrier_inval(&s.tma_bar[wg][1]);
            }
        }
        flush_blk_overflow();

        // Compact each row's SMEM buffer to <= 512 Entry items and write directly to `split_entries`.
        for (int rr = 0; rr < r_cnt; ++rr) {
            const std::int64_t slot_row = static_cast<std::int64_t>(g_loc) * 5 + rr;
            const std::int64_t out_slot = slot_row * static_cast<std::int64_t>(total_splits) + split_offset + split;
            select::Entry* dst_e = split_entries + out_slot * static_cast<std::int64_t>(kTopK);
            std::uint32_t cnt = min(s.pos_count[rr], static_cast<std::uint32_t>(kEnvDecPosCap));
            if (cnt > static_cast<std::uint32_t>(kTopK)) {
                select::compact_buffer_fast256_512<kEnvDecPosCap, -1>(
                    s.pos_scores[rr], s.pos_ids[rr],
                    s.pos_count[rr], s.pos_th[rr],
                    kTopK, kTopK, s.fs, tid);
                cnt = min(s.pos_count[rr], static_cast<std::uint32_t>(kTopK));
            }
            for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < cnt; i += kEnvMathThreads) {
                dst_e[i] = select::Entry{s.pos_scores[rr][i], s.pos_ids[rr][i]};
            }
            if (tid == 0) {
                split_counts[out_slot] = cnt;
                if constexpr (EmitBlk) {
                    if (split_blk_counts != nullptr) {
                        split_blk_counts[out_slot] = min(s.blk_count[rr], static_cast<std::uint32_t>(p.max_cand_blocks));
                    }
                }
            }
            __syncthreads();
        }
    }
}

// ============================================================================
// Kernel 2B (Prefill G=32 & Decode L20 G=5): 640T TMA + WGMMA Sparse-Tile Scorer
// Supports FP16 staging (`UseFp16=true`, TopM) and exact FP32 staging (`UseFp16=false`, Strict).
// ============================================================================

template <int GroupSize>
struct EnvStage2Shared {
    static constexpr int kQGroups = (GroupSize + 3) / 4;  // 8 for G32, 2 for G5
    static_assert(GroupSize == 32 || GroupSize == 5);

    alignas(1024) std::uint8_t q[kQGroups][4 * kHeads * kHeadDim];   // 128 KB (G32) / 32 KB (G5)
    alignas(1024) std::uint8_t k_e4m3[2][kTilePositions * kHeadDim]; //  16 KB
    alignas(128) EnvStage2KvTile kv[kEnvTmaStages];                  //  13.4 KB
    alignas(16) float score_buf[kEnvMathWgs][kTilePositions];        //   1 KB (1 row per WG staged at a time!)
    float weights[GroupSize][kHeads];                                //   4 KB (G32) / 640 B (G5)
    float k_scale[2][kTilePositions];                                // 512 B
    std::uint32_t k_vmask[2];
    std::uint32_t vmask[kEnvTmaStages];
    std::uint64_t full[kEnvTmaStages];
    std::uint64_t empty[kEnvTmaStages];
    std::uint32_t vis[GroupSize];
    std::uint32_t row_active[GroupSize];
    FoldTable fold;
};
static_assert(sizeof(EnvStage2Shared<32>) + 1024u <= 176u * 1024u,
              "EnvStage2Shared<32> exceeds 176 KiB SMEM");

template <int GroupSize, bool EmitBlk, bool UseFp16>
__global__ void __launch_bounds__(kEnvCtaThreads, 1)
env_stage2_sparse_score_kernel(const __grid_constant__ IndexerFullScanParams p,
                               const uint4* __restrict__ groups,
                               const std::uint32_t* __restrict__ group_count,
                               std::int32_t wave_g_beg,
                               std::int32_t wave_g_end,
                               std::int32_t max_shard_tiles,
                               std::int32_t chunk_tile_beg,
                               std::int32_t chunk_tiles,
                               std::int32_t split_k,
                               const std::uint32_t* __restrict__ surv_tiles,
                               const std::uint32_t* __restrict__ surv_counts,
                               void* __restrict__ pos_scores_out,
                               std::int32_t pos_stride,
                               void* __restrict__ blk_scores_out,
                               std::int32_t blk_stride) {
    using Shared = EnvStage2Shared<GroupSize>;
    constexpr int kQGroups = Shared::kQGroups;
    constexpr int kQGroupsPerWg = (GroupSize == 32) ? 2 : 1;

    extern __shared__ std::uint8_t raw_shared[];
    auto& s = *reinterpret_cast<Shared*>(
        raw_shared + ((1024u - (smem_u32(raw_shared) & 1023u)) & 1023u));

    const std::uint32_t ng_total = *group_count;
    const std::uint32_t w_beg = static_cast<std::uint32_t>(wave_g_beg);
    const std::uint32_t w_end = min(ng_total, static_cast<std::uint32_t>(wave_g_end));
    if (w_beg >= w_end) return;
    const std::uint32_t w_cnt = w_end - w_beg;
    const std::uint32_t ks = static_cast<std::uint32_t>(max(1, split_k));
    const std::uint32_t total_tasks = w_cnt * ks;

    const int tid = threadIdx.x;
    const std::uint32_t rpp = static_cast<std::uint32_t>(p.rows_per_page);
    const std::uint32_t page_shift = static_cast<std::uint32_t>(env_ctz_u32(rpp));
    const std::uint32_t page_mask = rpp - 1u;
    const std::int64_t scale_plane_offset = static_cast<std::int64_t>(rpp) * kPackedBytesPerHead;
    const std::uint32_t chunk_rows = min(rpp, static_cast<std::uint32_t>(kTilePositions));
    const std::uint32_t chunk_shift = static_cast<std::uint32_t>(env_ctz_u32(chunk_rows));
    const std::uint32_t num_chunks = static_cast<std::uint32_t>(kTilePositions) >> chunk_shift;

    if (tid >= kEnvMathThreads) {
        warpgroup_reg_dealloc<32>();
        const bool is_lane0 = (tid == kEnvMathThreads);

        for (std::uint32_t task = blockIdx.x; task < total_tasks; task += gridDim.x) {
            const std::uint32_t g_loc = task / ks;
            const std::uint32_t split = task % ks;
            const uint4 grp = groups[w_beg + g_loc];
            const std::int32_t req = static_cast<std::int32_t>(grp.z);
            const std::uint32_t max_vis = grp.w;
            if (req < 0 || req >= p.num_reqs || max_vis == 0u) continue;

            const std::uint32_t n_surv = surv_counts[g_loc];
            const std::uint32_t c_beg = static_cast<std::uint32_t>(chunk_tile_beg);
            const std::uint32_t c_end = min(n_surv, c_beg + static_cast<std::uint32_t>(chunk_tiles));
            if (c_beg >= c_end) continue;
            const std::uint32_t c_cnt = c_end - c_beg;
            const std::uint32_t per_split = (c_cnt + ks - 1u) / ks;
            const std::uint32_t step_beg = min(c_cnt, split * per_split);
            const std::uint32_t step_end = min(c_cnt, step_beg + per_split);
            if (step_beg >= step_end) continue;

            if (is_lane0) {
#pragma unroll
                for (int st = 0; st < kEnvTmaStages; ++st) {
                    mbarrier_init(&s.full[st], 1u);
                    mbarrier_init(&s.empty[st], static_cast<std::uint32_t>(kEnvMathThreads));
                }
                fence_barrier_init();
            }
            env_ws_barrier(0, kEnvCtaThreads);

            if (is_lane0) {
                const std::int32_t* req_pages = resolve_page_table_row(
                    p.page_table, p.page_table_row_stride, p.page_table_num_rows, p.req_slot_ids, p.num_reqs, req);
                const std::uint32_t* g_surv =
                    surv_tiles + static_cast<std::size_t>(g_loc) * static_cast<std::size_t>(max_shard_tiles) + c_beg;
                const std::uint32_t data_bytes = chunk_rows * kPackedBytesPerHead;
                const std::uint32_t scale_bytes = chunk_rows * 4u;
                const std::uint64_t l2_evict = l2_policy_evict_first();

                const std::uint32_t my_steps = step_end - step_beg;
                for (std::uint32_t st_i = 0u; st_i < my_steps; ++st_i) {
                    const std::uint32_t stage = st_i % kEnvTmaStages;
                    const std::uint32_t phase = (st_i / kEnvTmaStages) & 1u;
                    if (st_i >= static_cast<std::uint32_t>(kEnvTmaStages)) {
                        mbarrier_wait_parity(&s.empty[stage], phase ^ 1u);
                    }
                    const std::uint32_t tile = g_surv[step_beg + st_i];
                    const std::uint32_t tile_pos = tile * kTilePositions;
                    std::uint32_t vm = 0u;
                    std::uint32_t tx_bytes = 0u;
                    for (std::uint32_t c = 0u; c < num_chunks; ++c) {
                        const std::uint32_t pos_c = tile_pos + c * chunk_rows;
                        if (pos_c >= max_vis) continue;
                        const std::uint32_t page_idx = pos_c >> page_shift;
                        const std::int32_t phys = load_phys_page(req_pages, page_idx, p.max_pages);
                        if (phys < 0 || phys >= p.num_pages) continue;
                        vm |= (1u << c);
                        const std::uint32_t in_page = pos_c & page_mask;
                        const std::uint8_t* page_ptr =
                            p.k_cache + static_cast<std::int64_t>(phys) * p.k_page_stride_bytes;
                        cp_async_bulk_shared_global_hint(
                            s.kv[stage].data + c * data_bytes,
                            page_ptr + static_cast<std::int64_t>(in_page) * kPackedBytesPerHead,
                            data_bytes, &s.full[stage], l2_evict);
                        cp_async_bulk_shared_global_hint(
                            s.kv[stage].scales + c * chunk_rows,
                            page_ptr + scale_plane_offset + static_cast<std::int64_t>(in_page) * 4,
                            scale_bytes, &s.full[stage], l2_evict);
                        tx_bytes += data_bytes + scale_bytes;
                    }
                    s.vmask[stage] = vm;
                    if (tx_bytes > 0u) mbarrier_arrive_expect_tx(&s.full[stage], tx_bytes);
                    else mbarrier_arrive(&s.full[stage]);
                }
            }

            env_ws_barrier(0, kEnvCtaThreads);
            if (is_lane0) {
#pragma unroll
                for (int st = 0; st < kEnvTmaStages; ++st) {
                    mbarrier_inval(&s.full[st]);
                    mbarrier_inval(&s.empty[st]);
                }
            }
        }
        return;
    }

    warpgroup_reg_alloc<112>();
    if (tid == 0) s.fold = make_fold_table();
    select::named_barrier(kEnvMathBar, kEnvMathThreads);

    const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
    const int t_in_wg = tid & 127;
    const int warp_in_wg = __shfl_sync(0xffffffffu, t_in_wg >> 5, 0);
    const int lane = tid & 31;
    const int quad = lane & 3;
    const std::uint32_t tok_in_blk = static_cast<std::uint32_t>(lane >> 2);
    const std::uint32_t local0 = static_cast<std::uint32_t>(warp_in_wg * 16) + tok_in_blk;
    const std::uint32_t local1 = local0 + 8u;
    const float invalid_f = __uint_as_float(0xffffffffu);
    const std::uint64_t l2_keep = l2_policy_evict_last();

    for (std::uint32_t task = blockIdx.x; task < total_tasks; task += gridDim.x) {
        const std::uint32_t g_loc = task / ks;
        const std::uint32_t split = task % ks;
        const uint4 grp = groups[w_beg + g_loc];
        const std::int32_t r0 = static_cast<std::int32_t>(grp.x);
        const int r_cnt = static_cast<int>(grp.y);
        const std::int32_t req = static_cast<std::int32_t>(grp.z);
        const std::uint32_t max_vis = grp.w;
        if (req < 0 || req >= p.num_reqs || max_vis == 0u) continue;

        const std::uint32_t n_surv = surv_counts[g_loc];
        const std::uint32_t c_beg = static_cast<std::uint32_t>(chunk_tile_beg);
        const std::uint32_t c_end = min(n_surv, c_beg + static_cast<std::uint32_t>(chunk_tiles));
        if (c_beg >= c_end) continue;
        const std::uint32_t c_cnt = c_end - c_beg;
        const std::uint32_t per_split = (c_cnt + ks - 1u) / ks;
        const std::uint32_t step_beg = min(c_cnt, split * per_split);
        const std::uint32_t step_end = min(c_cnt, step_beg + per_split);
        if (step_beg >= step_end) continue;

        if (tid < GroupSize) {
            s.vis[tid] = 0u;
            s.row_active[tid] = 0u;
            if (tid < r_cnt) {
                const std::int32_t lim = clamp_causal_limit(
                    p.row_causal_limits[r0 + tid], p.max_pages, p.rows_per_page);
                if (lim > kTopK) {
                    s.vis[tid] = static_cast<std::uint32_t>(lim);
                    s.row_active[tid] = 1u;
                }
            }
        }
        select::named_barrier(kEnvMathBar, kEnvMathThreads);

        {
            const int sub_r = tid >> 7;
            const int q_t = tid & 127;
#pragma unroll
            for (int qg = 0; qg < kQGroups; ++qg) {
                const int rr = qg * 4 + sub_r;
                if (rr < r_cnt && s.row_active[rr]) {
                    build_q_smem_direct(s.q[qg], s.weights[rr], s.fold, p, r0 + rr, sub_r * kHeads, q_t);
                } else if (rr < GroupSize) {
                    zero_q_smem_direct(s.q[qg], s.weights[rr], sub_r * kHeads, q_t);
                } else {
                    zero_q_smem_direct(s.q[qg], nullptr, sub_r * kHeads, q_t);
                }
            }
            fence_proxy_async_shared();
        }
        env_ws_barrier(0, kEnvCtaThreads);

        const std::uint32_t* g_surv =
            surv_tiles + static_cast<std::size_t>(g_loc) * static_cast<std::size_t>(max_shard_tiles) + c_beg;
        const std::int64_t slot_base = static_cast<std::int64_t>(g_loc) * GroupSize;
        const std::uint32_t my_steps = step_end - step_beg;
        const int fold_m = tid >> 3;
        const int fold_jpair = (tid >> 2) & 1;
        const int fold_c = tid & 3;
        const int wg_bar = 2 + wg;

        for (std::uint32_t st_i = 0u; st_i < my_steps; ++st_i) {
            const std::uint32_t dense_idx = step_beg + st_i;
            const std::uint32_t tile = g_surv[dense_idx];
            const std::uint32_t stage = st_i % kEnvTmaStages;
            const std::uint32_t phase = (st_i / kEnvTmaStages) & 1u;
            const std::uint32_t buf = st_i & 1u;

            mbarrier_wait_parity(&s.full[stage], phase);
            const std::uint32_t vm = s.vmask[stage];
            const std::uint32_t pos_m = tile * kTilePositions + static_cast<std::uint32_t>(fold_m);
            const bool v_fold = (pos_m < max_vis) &&
                                (((vm >> (static_cast<std::uint32_t>(fold_m) >> chunk_shift)) & 1u) != 0u);

            uint2 raw = make_uint2(0u, 0u);
            std::uint32_t sc = 0u;
            if (v_fold) {
                const EnvStage2KvTile& src = s.kv[stage];
                raw = *reinterpret_cast<const uint2*>(
                    src.data + fold_m * kPackedBytesPerHead + fold_c * 16 + fold_jpair * 8);
                sc = src.scales[fold_m];
            }
            mbarrier_arrive(&s.empty[stage]);

            const std::uint32_t emax = max_scale_exp(sc);
            const std::uint32_t diff = scale_diff_clamped(sc, emax, fold_c);
            const std::uint32_t lo = s.fold.lo[diff];
            const std::uint32_t hi = s.fold.hi[diff];
            const uint2 f0 = fold_group8(raw.x, lo, hi);
            const uint2 f1 = fold_group8(raw.y, lo, hi);

            std::uint8_t* dst_k = s.k_e4m3[buf];
            *reinterpret_cast<std::uint32_t*>(dst_k + swizzle128(fold_m, 64 * fold_jpair + 0  + 4 * fold_c)) = f0.x;
            *reinterpret_cast<std::uint32_t*>(dst_k + swizzle128(fold_m, 64 * fold_jpair + 16 + 4 * fold_c)) = f0.y;
            *reinterpret_cast<std::uint32_t*>(dst_k + swizzle128(fold_m, 64 * fold_jpair + 32 + 4 * fold_c)) = f1.x;
            *reinterpret_cast<std::uint32_t*>(dst_k + swizzle128(fold_m, 64 * fold_jpair + 48 + 4 * fold_c)) = f1.y;
            if (fold_jpair == 0 && fold_c == 0) s.k_scale[buf][fold_m] = ue8m0_to_float(emax);
            if (tid == 0) s.k_vmask[buf] = vm;
            fence_proxy_async_shared();
            select::named_barrier(kEnvMathBar, kEnvMathThreads);

            if (wg * kQGroupsPerWg < kQGroups) {
                const std::uint64_t k_base = make_q_descriptor(s.k_e4m3[buf], 0);
                const std::uint64_t k_d[4] = {k_base, k_base + 2ull, k_base + 4ull, k_base + 6ull};
                const float ksc0 = s.k_scale[buf][local0];
                const float ksc1 = s.k_scale[buf][local1];
                const std::uint32_t vmask_t = s.k_vmask[buf];
                const std::uint32_t pos0 = tile * kTilePositions + local0;
                const std::uint32_t pos1 = pos0 + 8u;
                const bool v0 = (pos0 < max_vis) && (((vmask_t >> (local0 >> chunk_shift)) & 1u) != 0u);
                const bool v1 = (pos1 < max_vis) && (((vmask_t >> (local1 >> chunk_shift)) & 1u) != 0u);

#pragma unroll
                for (int qi = 0; qi < kQGroupsPerWg; ++qi) {
                    const int qg = wg * kQGroupsPerWg + qi;
                    if (qg >= kQGroups || qg * 4 >= r_cnt) break;

                    const std::uint64_t q_base = make_q_descriptor(s.q[qg], 0);
                    const std::uint64_t q_d[4] = {q_base, q_base + 2ull, q_base + 4ull, q_base + 6ull};
                    float acc[64];
                    ss_issue_four_m64n128(acc, k_d, q_d);
                    wgmma_wait_group<0>();

#pragma unroll
                    for (int sr = 0; sr < 4; ++sr) {
                        const int rr = qg * 4 + sr;
                        if (rr >= r_cnt || !s.row_active[rr]) continue;
                        float sc0, sc1;
                        env_reduce_row_fp32_exact(&acc[16 * sr], s.weights[rr], quad, ksc0, ksc1, sc0, sc1);
                        const std::uint32_t vr = s.vis[rr];
                        if (quad == 0) s.score_buf[wg][local0] = (v0 && pos0 < vr) ? sc0 : invalid_f;
                        if (quad == 1) s.score_buf[wg][local1] = (v1 && pos1 < vr) ? sc1 : invalid_f;
                        select::named_barrier(wg_bar, 128);

                        const std::int64_t slot_row = slot_base + rr;
                        if constexpr (UseFp16) {
                            if (t_in_wg < 8) {
                                const float4* sp4 = reinterpret_cast<const float4*>(s.score_buf[wg] + t_in_wg * 8);
                                const float4 a = sp4[0];
                                const float4 b = sp4[1];
                                const std::uint32_t w0 = static_cast<std::uint32_t>(env_encode_fp16(a.x)) |
                                                         (static_cast<std::uint32_t>(env_encode_fp16(a.y)) << 16);
                                const std::uint32_t w1 = static_cast<std::uint32_t>(env_encode_fp16(a.z)) |
                                                         (static_cast<std::uint32_t>(env_encode_fp16(a.w)) << 16);
                                const std::uint32_t w2 = static_cast<std::uint32_t>(env_encode_fp16(b.x)) |
                                                         (static_cast<std::uint32_t>(env_encode_fp16(b.y)) << 16);
                                const std::uint32_t w3 = static_cast<std::uint32_t>(env_encode_fp16(b.z)) |
                                                         (static_cast<std::uint32_t>(env_encode_fp16(b.w)) << 16);
                                std::uint16_t* dst = static_cast<std::uint16_t*>(pos_scores_out) +
                                                     slot_row * static_cast<std::int64_t>(pos_stride) +
                                                     static_cast<std::int64_t>(dense_idx * kTilePositions);
                                st_global_wb_hint_u4(reinterpret_cast<uint4*>(dst) + t_in_wg,
                                                     make_uint4(w0, w1, w2, w3), l2_keep);
                            }
                            if constexpr (EmitBlk) {
                                if (t_in_wg >= 8 && t_in_wg < 16) {
                                    const int b_loc = t_in_wg - 8;
                                    const float4* bp = reinterpret_cast<const float4*>(s.score_buf[wg] + b_loc * 8);
                                    const float4 a = bp[0];
                                    const float4 b = bp[1];
                                    float mx = -INFINITY;
                                    bool any_v = false;
                                    auto upd = [&](float v) {
                                        if (v == v) { mx = any_v ? fmaxf(mx, v) : v; any_v = true; }
                                    };
                                    upd(a.x); upd(a.y); upd(a.z); upd(a.w);
                                    upd(b.x); upd(b.y); upd(b.z); upd(b.w);
                                    const std::uint32_t blk_global = tile * kBlocksPerTile + static_cast<std::uint32_t>(b_loc);
                                    const std::uint32_t last_blk = (vr - 1u) >> 3;
                                    const float bscore = any_v ? ((blk_global == last_blk) ? INFINITY : mx) : invalid_f;
                                    std::uint16_t* bdst = static_cast<std::uint16_t*>(blk_scores_out) +
                                                          slot_row * static_cast<std::int64_t>(blk_stride) +
                                                          static_cast<std::int64_t>(dense_idx * kBlocksPerTile + b_loc);
                                    st_global_wb_hint_u16(bdst, env_encode_fp16(bscore), l2_keep);
                                }
                            }
                        } else {
                            if (t_in_wg < 16) {
                                const float4 v4 = reinterpret_cast<const float4*>(s.score_buf[wg])[t_in_wg];
                                float* dst = static_cast<float*>(pos_scores_out) +
                                             slot_row * static_cast<std::int64_t>(pos_stride) +
                                             static_cast<std::int64_t>(dense_idx * kTilePositions);
                                st_global_wb_hint_f4(reinterpret_cast<float4*>(dst) + t_in_wg, v4, l2_keep);
                            }
                            if constexpr (EmitBlk) {
                                if (t_in_wg >= 16 && t_in_wg < 24) {
                                    const int b_loc = t_in_wg - 16;
                                    const float4* bp = reinterpret_cast<const float4*>(s.score_buf[wg] + b_loc * 8);
                                    const float4 a = bp[0];
                                    const float4 b = bp[1];
                                    float mx = -INFINITY;
                                    bool any_v = false;
                                    auto upd = [&](float v) {
                                        if (v == v) { mx = any_v ? fmaxf(mx, v) : v; any_v = true; }
                                    };
                                    upd(a.x); upd(a.y); upd(a.z); upd(a.w);
                                    upd(b.x); upd(b.y); upd(b.z); upd(b.w);
                                    const std::uint32_t blk_global = tile * kBlocksPerTile + static_cast<std::uint32_t>(b_loc);
                                    const std::uint32_t last_blk = (vr - 1u) >> 3;
                                    const float bscore = any_v ? ((blk_global == last_blk) ? INFINITY : mx) : invalid_f;
                                    float* bdst = static_cast<float*>(blk_scores_out) +
                                                  slot_row * static_cast<std::int64_t>(blk_stride) +
                                                  static_cast<std::int64_t>(dense_idx * kBlocksPerTile + b_loc);
                                    st_global_wb_hint_f32(bdst, bscore, l2_keep);
                                }
                            }
                        }
                        select::named_barrier(wg_bar, 128);
                    }
                }
            }
        }
        env_ws_barrier(0, kEnvCtaThreads);
    }
}

// ============================================================================
// Kernel 3: Fast Exact Remapped Selector (FP16 & FP32) + Split/Chunk Merger
// ============================================================================

struct EnvSelectShared {
    EnvHistScratch hs;
    alignas(16) select::Entry local_pos[kTopK];
    alignas(16) select::Entry local_blk[kMaxCandidateBlocks];
    std::uint32_t merged[kMaxCandidateBlocks];
};

template <int Shift, int MaxOut, bool UseFp16>
__device__ std::uint32_t env_select_remapped_512(const void* __restrict__ scores_raw,
                                                 const std::uint32_t* __restrict__ g_surv,
                                                 std::uint32_t n,
                                                 std::uint32_t keep,
                                                 EnvHistScratch& hs,
                                                 std::uint32_t* out_ids,
                                                 select::Entry* out_entries,
                                                 int tid) {
    const int lane = tid & 31;
    if (n == 0u || keep == 0u) return 0u;

    const auto* scores_f32 = static_cast<const float*>(scores_raw);
    const auto* scores_f16 = static_cast<const std::uint16_t*>(scores_raw);

    if (tid == 0) hs.out_cnt = 0u;
    __syncthreads();
    std::uint32_t my_v = 0u;
    if constexpr (UseFp16) {
        const std::uint32_t n2 = n >> 1;
        const auto* s2 = reinterpret_cast<const std::uint32_t*>(scores_f16);
        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < n2; i += kEnvMathThreads) {
            const std::uint32_t pk = s2[i];
            if (env_fp16_order_key(static_cast<std::uint16_t>(pk & 0xffffu)) != 0u) ++my_v;
            if (env_fp16_order_key(static_cast<std::uint16_t>(pk >> 16)) != 0u) ++my_v;
        }
        if ((n & 1u) != 0u && tid == 0 && env_fp16_order_key(scores_f16[n - 1u]) != 0u) ++my_v;
    } else {
        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < n; i += kEnvMathThreads) {
            const float v = scores_f32[i];
            if (v == v) ++my_v;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) my_v += __shfl_xor_sync(0xffffffffu, my_v, o);
    if (lane == 0) atomicAdd(&hs.out_cnt, my_v);
    __syncthreads();

    const std::uint32_t total_valid = hs.out_cnt;
    if (total_valid == 0u) return 0u;

    constexpr std::uint32_t kLowMask = (1u << Shift) - 1u;
    auto emit = [&](std::uint32_t dst, float v, std::uint32_t dense_i) {
        const std::uint32_t g_tile = g_surv[dense_i >> Shift];
        const std::uint32_t gid = (g_tile << Shift) | (dense_i & kLowMask);
        if (dst < static_cast<std::uint32_t>(MaxOut)) {
            if (out_entries != nullptr) out_entries[dst] = select::Entry{v, gid};
            if (out_ids != nullptr) out_ids[dst] = gid;
        }
    };

    if (total_valid <= keep) {
        if (tid == 0) hs.out_cnt = 0u;
        __syncthreads();
        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < n; i += kEnvMathThreads) {
            if constexpr (UseFp16) {
                const std::uint16_t h = scores_f16[i];
                if (env_fp16_order_key(h) != 0u) {
                    const std::uint32_t dst = atomicAdd(&hs.out_cnt, 1u);
                    emit(dst, env_decode_fp16(h), i);
                }
            } else {
                const float v = scores_f32[i];
                if (v == v) {
                    const std::uint32_t dst = atomicAdd(&hs.out_cnt, 1u);
                    emit(dst, v, i);
                }
            }
        }
        __syncthreads();
        return min(hs.out_cnt, keep);
    }

    const std::uint32_t th_key = UseFp16
        ? env_find_kth_fp16_512(scores_f16, n, keep, hs, tid)
        : env_find_kth_fp32_512(scores_f32, n, keep, hs, tid);

    if (tid == 0) {
        hs.out_cnt = 0u;
        hs.kmax = 0u;
    }
    __syncthreads();

    for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < n; i += kEnvMathThreads) {
        if constexpr (UseFp16) {
            const std::uint16_t h = scores_f16[i];
            const std::uint32_t k = env_fp16_order_key(h);
            if (k > th_key) {
                const std::uint32_t dst = atomicAdd(&hs.out_cnt, 1u);
                emit(dst, env_decode_fp16(h), i);
            }
        } else {
            const float v = scores_f32[i];
            if (v == v && select::order_key(v) > th_key) {
                const std::uint32_t dst = atomicAdd(&hs.out_cnt, 1u);
                emit(dst, v, i);
            }
        }
    }
    __syncthreads();

    const std::uint32_t gt_cnt = hs.out_cnt;
    const std::uint32_t eq_need = (keep > gt_cnt) ? (keep - gt_cnt) : 0u;

    if (eq_need > 0u) {
        const std::uint32_t padded_n = ((n + kEnvMathThreads - 1u) / kEnvMathThreads) * kEnvMathThreads;
        for (std::uint32_t i0 = 0u; i0 < padded_n; i0 += kEnvMathThreads) {
            if (hs.kmax >= eq_need) break;
            const std::uint32_t i = i0 + static_cast<std::uint32_t>(tid);
            bool is_eq = false;
            float v_eq = 0.0f;
            if (i < n) {
                if constexpr (UseFp16) {
                    const std::uint16_t h = scores_f16[i];
                    if (env_fp16_order_key(h) == th_key) {
                        is_eq = true;
                        v_eq = env_decode_fp16(h);
                    }
                } else {
                    const float v = scores_f32[i];
                    if (v == v && select::order_key(v) == th_key) {
                        is_eq = true;
                        v_eq = v;
                    }
                }
            }
            const std::uint32_t wmask = __ballot_sync(0xffffffffu, is_eq);
            if (lane == 0) hs.warp_scan[tid >> 5] = static_cast<std::uint32_t>(__popc(wmask));
            __syncthreads();
            if (tid < 32) {
                std::uint32_t vv = (tid < 16) ? hs.warp_scan[tid] : 0u;
                std::uint32_t scan = vv;
#pragma unroll
                for (int o = 1; o < 16; o <<= 1) {
                    const std::uint32_t other = __shfl_up_sync(0xffffffffu, scan, o);
                    if (tid >= o) scan += other;
                }
                if (tid < 16) hs.warp_scan[tid] = scan - vv;
                if (tid == 15) hs.kmin = scan;
            }
            __syncthreads();
            const std::uint32_t prev_eq = hs.kmax;
            if (is_eq) {
                const std::uint32_t rank_eq =
                    prev_eq + hs.warp_scan[tid >> 5] + static_cast<std::uint32_t>(__popc(wmask & ((1u << lane) - 1u)));
                if (rank_eq < eq_need) emit(gt_cnt + rank_eq, v_eq, i);
            }
            __syncthreads();
            if (tid == 0) hs.kmax += hs.kmin;
            __syncthreads();
        }
    }
    return keep;
}

template <int MaxOut>
__device__ std::uint32_t env_merge_entries_512(const select::Entry* __restrict__ entries,
                                               std::uint32_t total,
                                               std::uint32_t keep,
                                               EnvHistScratch& hs,
                                               std::uint32_t* out_ids,
                                               select::Entry* out_entries,
                                               int tid) {
    if (total == 0u || keep == 0u) return 0u;

    if (total <= keep) {
        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < total; i += kEnvMathThreads) {
            const select::Entry e = entries[i];
            if (out_entries != nullptr) out_entries[i] = e;
            if (out_ids != nullptr) out_ids[i] = e.position;
        }
        __syncthreads();
        return total;
    }

    std::uint32_t prefix = 0u;
    std::uint32_t rem = keep;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = (pass == 0) ? 22 : ((pass == 1) ? 12 : ((pass == 2) ? 6 : 0));
        const std::uint32_t mask_hi = (pass == 0) ? 0u : ((pass == 1) ? 0xffc00000u : ((pass == 2) ? 0xfffff000u : 0xffffffc0u));
        const std::uint32_t bin_mask = (pass < 2) ? 0x3ffu : 0x3fu;
        if (pass < 2) { hs.hist[tid] = 0u; hs.hist[tid + 512] = 0u; }
        else if (tid < 64) { hs.hist[tid] = 0u; }
        __syncthreads();
        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < total; i += kEnvMathThreads) {
            const std::uint32_t k = select::order_key(entries[i].score);
            if ((k & mask_hi) == prefix) atomicAdd(&hs.hist[(k >> shift) & bin_mask], 1u);
        }
        __syncthreads();
        if (pass < 2) env_scan_desc_1024(hs, rem, tid);
        else env_scan_desc_64(hs, rem, tid);
        rem -= hs.out_cnt;
        prefix |= (hs.kmin << shift);
        if (rem == 0u) break;
    }

    const std::uint32_t th_key = prefix;
    if (tid == 0) {
        hs.out_cnt = 0u;
        hs.kmax = 0u;
    }
    __syncthreads();

    for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < total; i += kEnvMathThreads) {
        const select::Entry e = entries[i];
        if (select::order_key(e.score) > th_key) {
            const std::uint32_t dst = atomicAdd(&hs.out_cnt, 1u);
            if (dst < static_cast<std::uint32_t>(MaxOut)) {
                if (out_entries != nullptr) out_entries[dst] = e;
                if (out_ids != nullptr) out_ids[dst] = e.position;
            }
        }
    }
    __syncthreads();

    const std::uint32_t gt_cnt = hs.out_cnt;
    const std::uint32_t eq_need = (keep > gt_cnt) ? (keep - gt_cnt) : 0u;
    if (eq_need == 0u) return keep;

    // Deterministic tie-break on `key == th_key` by smallest global `e.position`.
    std::uint32_t p_prefix = 0u;
    std::uint32_t p_rem = eq_need;
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (tid < 256) hs.hist[tid] = 0u;
        __syncthreads();
        const std::uint32_t mask_hi = (shift == 24) ? 0u : (~((1u << (shift + 8)) - 1u));
        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < total; i += kEnvMathThreads) {
            const select::Entry e = entries[i];
            if (select::order_key(e.score) == th_key && (e.position & mask_hi) == p_prefix) {
                atomicAdd(&hs.hist[(e.position >> shift) & 0xffu], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            std::uint32_t acc = 0u;
            std::uint32_t chosen = 0u;
            for (int b = 0; b < 256; ++b) {
                const std::uint32_t c = hs.hist[b];
                if (acc + c >= p_rem) {
                    chosen = static_cast<std::uint32_t>(b);
                    hs.out_cnt = acc;
                    break;
                }
                acc += c;
            }
            hs.kmin = chosen;
        }
        __syncthreads();
        p_rem -= hs.out_cnt;
        p_prefix |= (hs.kmin << shift);
        if (p_rem == 0u) break;
    }
    const std::uint32_t max_eq_pos = p_prefix;
    if (tid == 0) hs.kmax = 0u;
    __syncthreads();

    for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < total; i += kEnvMathThreads) {
        const select::Entry e = entries[i];
        if (select::order_key(e.score) == th_key && e.position <= max_eq_pos) {
            const std::uint32_t r = atomicAdd(&hs.kmax, 1u);
            if (r < eq_need && (gt_cnt + r) < static_cast<std::uint32_t>(MaxOut)) {
                if (out_entries != nullptr) out_entries[gt_cnt + r] = e;
                if (out_ids != nullptr) out_ids[gt_cnt + r] = e.position;
            }
        }
    }
    __syncthreads();
    return keep;
}

template <bool EmitBlk, bool IsTpFused, bool UseFp16>
__global__ void __launch_bounds__(kEnvMathThreads, 1)
env_stage2_select_kernel(const __grid_constant__ IndexerFullScanParams p,
                         const __grid_constant__ tp_dev::ExchangeView view,
                         const uint4* __restrict__ groups,
                         const std::uint32_t* __restrict__ group_count,
                         std::int32_t wave_g_beg,
                         std::int32_t wave_g_end,
                         std::int32_t group_size,
                         std::int32_t max_shard_tiles,
                         std::int32_t chunk_idx,
                         std::int32_t dst_chunk_idx,
                         std::int32_t num_chunks,
                         std::int32_t chunk_tiles,
                         bool force_store_chunk,
                         const std::uint32_t* __restrict__ surv_tiles,
                         const std::uint32_t* __restrict__ surv_counts,
                         const void* __restrict__ pos_scores,
                         std::int32_t pos_stride,
                         const void* __restrict__ blk_scores,
                         std::int32_t blk_stride,
                         select::Entry* __restrict__ chunk_pos_buf,
                         std::uint32_t* __restrict__ chunk_pos_cnt,
                         select::Entry* __restrict__ chunk_blk_buf,
                         std::uint32_t* __restrict__ chunk_blk_cnt,
                         bool arrive_tp_peers) {
    extern __shared__ std::uint8_t raw_shared[];
    auto& s = *reinterpret_cast<EnvSelectShared*>(raw_shared);

    const int tid = threadIdx.x;
    const std::uint32_t ng_total = *group_count;
    const std::uint32_t w_beg = static_cast<std::uint32_t>(wave_g_beg);
    const std::uint32_t w_end = min(ng_total, static_cast<std::uint32_t>(wave_g_end));
    const std::uint32_t w_cnt = (w_beg < w_end) ? (w_end - w_beg) : 0u;
    const bool multi_chunk = (num_chunks > 1);

    std::uint32_t bulk_gen = 0u;
    std::size_t bulk_slot = 0u;
    if constexpr (IsTpFused) {
        std::uint8_t* local_base = view.peers[view.rank];
        bulk_gen = tp_dev::ld_cg_u32(
                       reinterpret_cast<const std::uint32_t*>(local_base + view.layout.grid_gen_off)) + 1u;
        bulk_slot = static_cast<std::size_t>(bulk_gen & 1u);
    }

    const std::size_t elem_bytes = UseFp16 ? sizeof(std::uint16_t) : sizeof(float);
    const std::uint32_t total_slots = w_cnt * static_cast<std::uint32_t>(group_size);
    for (std::uint32_t slot = blockIdx.x; slot < total_slots; slot += gridDim.x) {
        const std::uint32_t g_loc = slot / static_cast<std::uint32_t>(group_size);
        const int rr = static_cast<int>(slot % static_cast<std::uint32_t>(group_size));
        const uint4 grp = groups[w_beg + g_loc];
        const std::int32_t r0 = static_cast<std::int32_t>(grp.x);
        const int r_cnt = static_cast<int>(grp.y);
        if (rr >= r_cnt) continue;

        const std::int32_t row = r0 + rr;
        const std::int32_t req = static_cast<std::int32_t>(grp.z);
        const std::int32_t lim = (req >= 0 && req < p.num_reqs)
                                     ? clamp_causal_limit(p.row_causal_limits[row], p.max_pages, p.rows_per_page)
                                     : 0;

        if (lim <= kTopK) {
            if (dst_chunk_idx == 0) {
                if constexpr (IsTpFused) {
                    const std::uint32_t bypass_cnt = 0x80000000u | static_cast<std::uint32_t>(max(0, lim));
                    tp_dev::bulk_push_pos_smem_buf<kEnvMathThreads>(view, row, bulk_slot, bypass_cnt, nullptr, tid);
                    if constexpr (EmitBlk) {
                        const std::uint32_t n_b = static_cast<std::uint32_t>((max(0, lim) + 7) / 8);
                        const std::uint32_t bypass_blk =
                            0x80000000u | min(n_b, static_cast<std::uint32_t>(p.max_cand_blocks));
                        tp_dev::bulk_push_blk_smem_buf<kEnvMathThreads>(
                            view, row, bulk_slot, bypass_blk, static_cast<std::uint32_t>(p.max_cand_blocks), nullptr, tid);
                    }
                } else {
                    std::int32_t* out_row = p.topk_indices_out + static_cast<std::int64_t>(row) * p.topk_row_stride;
                    std::int32_t* pos_row = (p.topk_positions_out != nullptr)
                                                ? (p.topk_positions_out + static_cast<std::int64_t>(row) * p.topk_pos_row_stride)
                                                : nullptr;
                    for (int i = tid; i < kTopK; i += kEnvMathThreads) {
                        out_row[i] = (i < lim) ? i : -1;
                        if (pos_row != nullptr) pos_row[i] = (i < lim) ? i : 0;
                    }
                    if (tid == 0 && p.topk_counts_out != nullptr) p.topk_counts_out[row] = max(0, lim);
                    if constexpr (EmitBlk) {
                        const int n_b = (max(0, lim) + 7) / 8;
                        std::int32_t* cand_row = p.candidate_blocks_out + static_cast<std::int64_t>(row) * p.cand_row_stride;
                        for (int i = tid; i < p.max_cand_blocks; i += kEnvMathThreads) {
                            cand_row[i] = (i < n_b) ? i : -1;
                        }
                    }
                }
                if (multi_chunk && tid == 0) {
                    chunk_pos_cnt[static_cast<std::size_t>(slot) * static_cast<std::size_t>(num_chunks)] = 0xffffffffu;
                }
            }
            __syncthreads();
            continue;
        }

        const std::uint32_t n_surv = surv_counts[g_loc];
        const std::uint32_t c_beg = static_cast<std::uint32_t>(chunk_idx) * static_cast<std::uint32_t>(chunk_tiles);
        const std::uint32_t c_end = min(n_surv, c_beg + static_cast<std::uint32_t>(chunk_tiles));
        const std::uint32_t c_cnt = (c_beg < c_end) ? (c_end - c_beg) : 0u;
        const bool finalize_directly =
            (!force_store_chunk) && ((!multi_chunk) || (dst_chunk_idx == 0 && n_surv <= static_cast<std::uint32_t>(chunk_tiles)));

        if (!force_store_chunk && multi_chunk && dst_chunk_idx > 0 && n_surv <= static_cast<std::uint32_t>(chunk_tiles)) continue;
        if (multi_chunk && !finalize_directly && c_cnt == 0u) {
            if (tid == 0) {
                const std::size_t c_slot =
                    static_cast<std::size_t>(slot) * static_cast<std::size_t>(num_chunks) +
                    static_cast<std::size_t>(dst_chunk_idx);
                chunk_pos_cnt[c_slot] = 0u;
                if constexpr (EmitBlk) chunk_blk_cnt[c_slot] = 0u;
            }
            __syncthreads();
            continue;
        }

        const std::uint32_t* g_surv =
            surv_tiles + static_cast<std::size_t>(g_loc) * static_cast<std::size_t>(max_shard_tiles) + c_beg;
        const void* ps = static_cast<const std::uint8_t*>(pos_scores) +
                         static_cast<std::size_t>(slot) * static_cast<std::size_t>(pos_stride) * elem_bytes;

        if (finalize_directly) {
            if constexpr (IsTpFused) {
                const std::uint32_t cnt_pos = env_select_remapped_512<6, kTopK, UseFp16>(
                    ps, g_surv, c_cnt * kTilePositions, kTopK, s.hs, nullptr, s.local_pos, tid);
                tp_dev::bulk_push_pos_smem_buf<kEnvMathThreads>(view, row, bulk_slot, cnt_pos, s.local_pos, tid);
            } else {
                const std::uint32_t cnt_pos = env_select_remapped_512<6, kTopK, UseFp16>(
                    ps, g_surv, c_cnt * kTilePositions, kTopK, s.hs, s.merged, nullptr, tid);
                if (cnt_pos > 0u) {
                    select::cta_sort<kTopK>(s.merged, nullptr, cnt_pos, tid, kEnvMathThreads, 0);
                }
                std::int32_t* out_row = p.topk_indices_out + static_cast<std::int64_t>(row) * p.topk_row_stride;
                std::int32_t* pos_row = (p.topk_positions_out != nullptr)
                                            ? (p.topk_positions_out + static_cast<std::int64_t>(row) * p.topk_pos_row_stride)
                                            : nullptr;
                for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < kTopK; i += kEnvMathThreads) {
                    out_row[i] = (i < cnt_pos) ? static_cast<std::int32_t>(s.merged[i]) : -1;
                    if (pos_row != nullptr) pos_row[i] = (i < cnt_pos) ? static_cast<std::int32_t>(s.merged[i]) : 0;
                }
                if (tid == 0 && p.topk_counts_out != nullptr) p.topk_counts_out[row] = static_cast<std::int32_t>(cnt_pos);
            }
            __syncthreads();

            if constexpr (EmitBlk) {
                const void* bs = static_cast<const std::uint8_t*>(blk_scores) +
                                 static_cast<std::size_t>(slot) * static_cast<std::size_t>(blk_stride) * elem_bytes;
                const std::uint32_t keep_b = static_cast<std::uint32_t>(p.max_cand_blocks);
                if constexpr (IsTpFused) {
                    const std::uint32_t cnt_blk = env_select_remapped_512<3, kMaxCandidateBlocks, UseFp16>(
                        bs, g_surv, c_cnt * kBlocksPerTile, keep_b, s.hs, nullptr, s.local_blk, tid);
                    tp_dev::bulk_push_blk_smem_buf<kEnvMathThreads>(
                        view, row, bulk_slot, cnt_blk, keep_b, s.local_blk, tid);
                } else {
                    const std::uint32_t cnt_blk = env_select_remapped_512<3, kMaxCandidateBlocks, UseFp16>(
                        bs, g_surv, c_cnt * kBlocksPerTile, keep_b, s.hs, s.merged, nullptr, tid);
                    if (cnt_blk > 0u) {
                        select::cta_sort<kMaxCandidateBlocks>(s.merged, nullptr, cnt_blk, tid, kEnvMathThreads, 0);
                    }
                    std::int32_t* cand_row = p.candidate_blocks_out + static_cast<std::int64_t>(row) * p.cand_row_stride;
                    for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < keep_b; i += kEnvMathThreads) {
                        cand_row[i] = (i < cnt_blk) ? static_cast<std::int32_t>(s.merged[i]) : -1;
                    }
                }
                __syncthreads();
            }

            if (multi_chunk && tid == 0) {
                chunk_pos_cnt[static_cast<std::size_t>(slot) * static_cast<std::size_t>(num_chunks)] = 0xffffffffu;
            }
            __syncthreads();
        } else {
            const std::size_t c_slot =
                static_cast<std::size_t>(slot) * static_cast<std::size_t>(num_chunks) +
                static_cast<std::size_t>(dst_chunk_idx);
            const std::uint32_t cnt_pos = env_select_remapped_512<6, kTopK, UseFp16>(
                ps, g_surv, c_cnt * kTilePositions, kTopK, s.hs, nullptr, s.local_pos, tid);
            select::Entry* dst_p = chunk_pos_buf + c_slot * static_cast<std::size_t>(kTopK);
            for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < cnt_pos; i += kEnvMathThreads) {
                dst_p[i] = s.local_pos[i];
            }
            if (tid == 0) chunk_pos_cnt[c_slot] = cnt_pos;
            __syncthreads();

            if constexpr (EmitBlk) {
                const void* bs = static_cast<const std::uint8_t*>(blk_scores) +
                                 static_cast<std::size_t>(slot) * static_cast<std::size_t>(blk_stride) * elem_bytes;
                const std::uint32_t keep_b = static_cast<std::uint32_t>(p.max_cand_blocks);
                const std::uint32_t cnt_blk = env_select_remapped_512<3, kMaxCandidateBlocks, UseFp16>(
                    bs, g_surv, c_cnt * kBlocksPerTile, keep_b, s.hs, nullptr, s.local_blk, tid);
                select::Entry* dst_b = chunk_blk_buf + c_slot * static_cast<std::size_t>(p.max_cand_blocks);
                for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < cnt_blk; i += kEnvMathThreads) {
                    dst_b[i] = s.local_blk[i];
                }
                if (tid == 0) chunk_blk_cnt[c_slot] = cnt_blk;
                __syncthreads();
            }
        }
    }

    if constexpr (IsTpFused) {
        if (arrive_tp_peers) {
            tp_dev::bulk_arrive_and_signal_peers_dev<kEnvMathThreads, -1>(view, bulk_gen, gridDim.x, tid);
        }
    }
}

template <bool EmitBlk, bool IsTpFused>
__global__ void __launch_bounds__(kEnvMathThreads, 1)
env_stage2_merge_entries_kernel(const __grid_constant__ IndexerFullScanParams p,
                                const __grid_constant__ tp_dev::ExchangeView view,
                                const uint4* __restrict__ groups,
                                const std::uint32_t* __restrict__ group_count,
                                std::int32_t wave_g_beg,
                                std::int32_t wave_g_end,
                                std::int32_t group_size,
                                std::int32_t num_chunks,
                                select::Entry* __restrict__ chunk_pos_buf,
                                const std::uint32_t* __restrict__ chunk_pos_cnt,
                                select::Entry* __restrict__ chunk_blk_buf,
                                const std::uint32_t* __restrict__ chunk_blk_cnt,
                                bool check_short_bypass,
                                bool arrive_tp_peers) {
    extern __shared__ std::uint8_t raw_shared[];
    auto& s = *reinterpret_cast<EnvSelectShared*>(raw_shared);

    const int tid = threadIdx.x;
    const std::uint32_t ng_total = *group_count;
    const std::uint32_t w_beg = static_cast<std::uint32_t>(wave_g_beg);
    const std::uint32_t w_end = min(ng_total, static_cast<std::uint32_t>(wave_g_end));
    const std::uint32_t w_cnt = (w_beg < w_end) ? (w_end - w_beg) : 0u;

    std::uint32_t bulk_gen = 0u;
    std::size_t bulk_slot = 0u;
    if constexpr (IsTpFused) {
        std::uint8_t* local_base = view.peers[view.rank];
        bulk_gen = tp_dev::ld_cg_u32(
                       reinterpret_cast<const std::uint32_t*>(local_base + view.layout.grid_gen_off)) + 1u;
        bulk_slot = static_cast<std::size_t>(bulk_gen & 1u);
    }

    const std::uint32_t total_slots = w_cnt * static_cast<std::uint32_t>(group_size);
    for (std::uint32_t slot = blockIdx.x; slot < total_slots; slot += gridDim.x) {
        const std::uint32_t g_loc = slot / static_cast<std::uint32_t>(group_size);
        const int rr = static_cast<int>(slot % static_cast<std::uint32_t>(group_size));
        const uint4 grp = groups[w_beg + g_loc];
        const std::int32_t r0 = static_cast<std::int32_t>(grp.x);
        const int r_cnt = static_cast<int>(grp.y);
        if (rr >= r_cnt) continue;

        const std::int32_t row = r0 + rr;
        if (check_short_bypass) {
            const std::int32_t req = static_cast<std::int32_t>(grp.z);
            const std::int32_t lim = (req >= 0 && req < p.num_reqs)
                                         ? clamp_causal_limit(p.row_causal_limits[row], p.max_pages, p.rows_per_page)
                                         : 0;
            if (lim <= kTopK) {
                if constexpr (IsTpFused) {
                    const std::uint32_t bypass_cnt = 0x80000000u | static_cast<std::uint32_t>(max(0, lim));
                    tp_dev::bulk_push_pos_smem_buf<kEnvMathThreads>(view, row, bulk_slot, bypass_cnt, nullptr, tid);
                    if constexpr (EmitBlk) {
                        const std::uint32_t n_b = static_cast<std::uint32_t>((max(0, lim) + 7) / 8);
                        const std::uint32_t bypass_blk =
                            0x80000000u | min(n_b, static_cast<std::uint32_t>(p.max_cand_blocks));
                        tp_dev::bulk_push_blk_smem_buf<kEnvMathThreads>(
                            view, row, bulk_slot, bypass_blk, static_cast<std::uint32_t>(p.max_cand_blocks), nullptr, tid);
                    }
                } else {
                    std::int32_t* out_row = p.topk_indices_out + static_cast<std::int64_t>(row) * p.topk_row_stride;
                    std::int32_t* pos_row = (p.topk_positions_out != nullptr)
                                                ? (p.topk_positions_out + static_cast<std::int64_t>(row) * p.topk_pos_row_stride)
                                                : nullptr;
                    for (int i = tid; i < kTopK; i += kEnvMathThreads) {
                        out_row[i] = (i < lim) ? i : -1;
                        if (pos_row != nullptr) pos_row[i] = (i < lim) ? i : 0;
                    }
                    if constexpr (EmitBlk) {
                        if (p.candidate_blocks_out != nullptr) {
                            const int n_b = min((max(0, lim) + 7) / 8, p.max_cand_blocks);
                            std::int32_t* cand_row =
                                p.candidate_blocks_out + static_cast<std::int64_t>(row) * p.cand_row_stride;
                            for (int i = tid; i < p.max_cand_blocks; i += kEnvMathThreads) {
                                cand_row[i] = (i < n_b) ? i : -1;
                            }
                        }
                    }
                    if (tid == 0 && p.topk_counts_out != nullptr) p.topk_counts_out[row] = max(0, lim);
                }
                __syncthreads();
                continue;
            }
        }

        const std::size_t c_base = static_cast<std::size_t>(slot) * static_cast<std::size_t>(num_chunks);
        if (!check_short_bypass && chunk_pos_cnt[c_base] == 0xffffffffu) continue;

        select::Entry* base_p = chunk_pos_buf + c_base * static_cast<std::size_t>(kTopK);
        std::uint32_t total_p = 0u;
        for (int c = 0; c < num_chunks; ++c) {
            const std::uint32_t cnt = min(
                chunk_pos_cnt[c_base + static_cast<std::size_t>(c)],
                static_cast<std::uint32_t>(kTopK));
            if (cnt > 0u) {
                const select::Entry* src = base_p + static_cast<std::size_t>(c) * static_cast<std::size_t>(kTopK);
                if (total_p != static_cast<std::uint32_t>(c) * static_cast<std::uint32_t>(kTopK)) {
                    for (std::uint32_t off = 0u; off < cnt; off += kEnvMathThreads) {
                        const std::uint32_t idx = off + static_cast<std::uint32_t>(tid);
                        const select::Entry e = (idx < cnt) ? src[idx] : select::Entry{};
                        __syncthreads();
                        if (idx < cnt) {
                            base_p[total_p + idx] = e;
                        }
                        __syncthreads();
                    }
                }
                total_p += cnt;
            }
        }
        __syncthreads();

        if constexpr (IsTpFused) {
            const std::uint32_t cnt_pos = env_merge_entries_512<kTopK>(
                base_p, total_p, kTopK, s.hs, nullptr, s.local_pos, tid);
            tp_dev::bulk_push_pos_smem_buf<kEnvMathThreads>(view, row, bulk_slot, cnt_pos, s.local_pos, tid);
        } else {
            const std::uint32_t cnt_pos = env_merge_entries_512<kTopK>(
                base_p, total_p, kTopK, s.hs, s.merged, nullptr, tid);
            if (cnt_pos > 0u) {
                select::cta_sort<kTopK>(s.merged, nullptr, cnt_pos, tid, kEnvMathThreads, 0);
            }
            std::int32_t* out_row = p.topk_indices_out + static_cast<std::int64_t>(row) * p.topk_row_stride;
            std::int32_t* pos_row = (p.topk_positions_out != nullptr)
                                        ? (p.topk_positions_out + static_cast<std::int64_t>(row) * p.topk_pos_row_stride)
                                        : nullptr;
            for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < kTopK; i += kEnvMathThreads) {
                out_row[i] = (i < cnt_pos) ? static_cast<std::int32_t>(s.merged[i]) : -1;
                if (pos_row != nullptr) pos_row[i] = (i < cnt_pos) ? static_cast<std::int32_t>(s.merged[i]) : 0;
            }
            if (tid == 0 && p.topk_counts_out != nullptr) p.topk_counts_out[row] = static_cast<std::int32_t>(cnt_pos);
        }
        __syncthreads();

        if constexpr (EmitBlk) {
            const std::uint32_t keep_b = static_cast<std::uint32_t>(p.max_cand_blocks);
            select::Entry* base_b = chunk_blk_buf + c_base * static_cast<std::size_t>(p.max_cand_blocks);
            std::uint32_t total_b = 0u;
            for (int c = 0; c < num_chunks; ++c) {
                const std::uint32_t cnt = min(
                    chunk_blk_cnt[c_base + static_cast<std::size_t>(c)], keep_b);
                if (cnt > 0u) {
                    const select::Entry* src =
                        base_b + static_cast<std::size_t>(c) * static_cast<std::size_t>(p.max_cand_blocks);
                    if (total_b != static_cast<std::uint32_t>(c) * keep_b) {
                        for (std::uint32_t off = 0u; off < cnt; off += kEnvMathThreads) {
                            const std::uint32_t idx = off + static_cast<std::uint32_t>(tid);
                            const select::Entry e = (idx < cnt) ? src[idx] : select::Entry{};
                            __syncthreads();
                            if (idx < cnt) {
                                base_b[total_b + idx] = e;
                            }
                            __syncthreads();
                        }
                    }
                    total_b += cnt;
                }
            }
            __syncthreads();

            if constexpr (IsTpFused) {
                const std::uint32_t cnt_blk = env_merge_entries_512<kMaxCandidateBlocks>(
                    base_b, total_b, keep_b, s.hs, nullptr, s.local_blk, tid);
                tp_dev::bulk_push_blk_smem_buf<kEnvMathThreads>(
                    view, row, bulk_slot, cnt_blk, keep_b, s.local_blk, tid);
            } else {
                const std::uint32_t cnt_blk = env_merge_entries_512<kMaxCandidateBlocks>(
                    base_b, total_b, keep_b, s.hs, s.merged, nullptr, tid);
                if (cnt_blk > 0u) {
                    select::cta_sort<kMaxCandidateBlocks>(s.merged, nullptr, cnt_blk, tid, kEnvMathThreads, 0);
                }
                std::int32_t* cand_row = p.candidate_blocks_out + static_cast<std::int64_t>(row) * p.cand_row_stride;
                for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < keep_b; i += kEnvMathThreads) {
                    cand_row[i] = (i < cnt_blk) ? static_cast<std::int32_t>(s.merged[i]) : -1;
                }
            }
            __syncthreads();
        }
    }

    if constexpr (IsTpFused) {
        if (arrive_tp_peers) {
            tp_dev::bulk_arrive_and_signal_peers_dev<kEnvMathThreads, -1>(view, bulk_gen, gridDim.x, tid);
        }
    }
}

template <typename KernelFn>
cudaError_t ensure_env_smem(KernelFn fn, std::size_t smem_bytes, cudaStream_t stream) {
    if (smem_bytes <= 48u * 1024u) return cudaSuccess;
    int device = 0;
    cudaError_t err = cudaGetDevice(&device);
    if (err != cudaSuccess) return err;
    const std::uintptr_t key =
        reinterpret_cast<std::uintptr_t>(fn) ^ (static_cast<std::uintptr_t>(device) * 0x9e3779b97f4a7c15ull);
    static std::mutex mu;
    static std::unordered_set<std::uintptr_t> configured;
    {
        std::lock_guard<std::mutex> lock(mu);
        if (configured.count(key) != 0) return cudaSuccess;
    }
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const cudaError_t cap_err = cudaStreamIsCapturing(stream, &cap_status);
    if (cap_err == cudaErrorStreamCaptureImplicit ||
        (cap_err == cudaSuccess && cap_status != cudaStreamCaptureStatusNone)) {
        return cudaErrorStreamCaptureUnsupported;
    }
    err = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes));
    if (err != cudaSuccess) return err;
    {
        std::lock_guard<std::mutex> lock(mu);
        configured.insert(key);
    }
    return cudaSuccess;
}

}  // namespace env_scan

void prepare_page_envelope_smem_attrs(cudaStream_t stream) {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= 64) return;
    static std::atomic<bool> prepared[64] = {};
    if (prepared[device].load(std::memory_order_acquire)) return;
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const cudaError_t cap_err = cudaStreamIsCapturing(stream, &cap_status);
    if (cap_err == cudaErrorStreamCaptureImplicit ||
        (cap_err == cudaSuccess && cap_status != cudaStreamCaptureStatusNone)) {
        return;
    }
    bool ok = true;
    constexpr std::size_t kS1P = sizeof(env_scan::EnvStage1PrefillShared) + 1024u;
    constexpr std::size_t kS1D = sizeof(env_scan::EnvStage1DecodeShared) + 1024u;
    constexpr std::size_t kS2D_NoBlk = sizeof(env_scan::EnvStage2Decode4WgShared<false>) + 1024u;
    constexpr std::size_t kS2D_Blk = sizeof(env_scan::EnvStage2Decode4WgShared<true>) + 1024u;
    constexpr std::size_t kS2_32 = sizeof(env_scan::EnvStage2Shared<32>) + 1024u;
    constexpr std::size_t kS2_5 = sizeof(env_scan::EnvStage2Shared<5>) + 1024u;
    constexpr std::size_t kSel = sizeof(env_scan::EnvSelectShared) + 256u;
    ok &= (env_scan::ensure_env_smem(env_scan::env_stage1_score_prefill_kernel, kS1P, stream) == cudaSuccess);
    ok &= (env_scan::ensure_env_smem(env_scan::env_stage1_score_decode_kernel, kS1D, stream) == cudaSuccess);
    ok &= (env_scan::ensure_env_smem(env_scan::env_stage2_decode_4wg_kernel<false, true>, kS2D_NoBlk, stream) == cudaSuccess);
    ok &= (env_scan::ensure_env_smem(env_scan::env_stage2_decode_4wg_kernel<false, false>, kS2D_NoBlk, stream) == cudaSuccess);
    ok &= (env_scan::ensure_env_smem(env_scan::env_stage2_decode_4wg_kernel<true, true>, kS2D_Blk, stream) == cudaSuccess);
    ok &= (env_scan::ensure_env_smem(env_scan::env_stage2_decode_4wg_kernel<true, false>, kS2D_Blk, stream) == cudaSuccess);
    ok &= (env_scan::ensure_env_smem(env_scan::env_stage2_sparse_score_kernel<32, false, false>, kS2_32, stream) == cudaSuccess);
    ok &= (env_scan::ensure_env_smem(env_scan::env_stage2_sparse_score_kernel<32, false, true>, kS2_32, stream) == cudaSuccess);
    ok &= (env_scan::ensure_env_smem(env_scan::env_stage2_sparse_score_kernel<32, true, false>, kS2_32, stream) == cudaSuccess);
    ok &= (env_scan::ensure_env_smem(env_scan::env_stage2_sparse_score_kernel<32, true, true>, kS2_32, stream) == cudaSuccess);
    ok &= (env_scan::ensure_env_smem(env_scan::env_stage2_sparse_score_kernel<5, true, false>, kS2_5, stream) == cudaSuccess);
    ok &= (env_scan::ensure_env_smem(env_scan::env_stage2_sparse_score_kernel<5, true, true>, kS2_5, stream) == cudaSuccess);
    ok &= (env_scan::ensure_env_smem(env_scan::env_stage2_select_kernel<false, false, false>, kSel, stream) == cudaSuccess);
    ok &= (env_scan::ensure_env_smem(env_scan::env_stage2_select_kernel<false, false, true>, kSel, stream) == cudaSuccess);
    ok &= (env_scan::ensure_env_smem(env_scan::env_stage2_select_kernel<true, false, false>, kSel, stream) == cudaSuccess);
    ok &= (env_scan::ensure_env_smem(env_scan::env_stage2_select_kernel<true, false, true>, kSel, stream) == cudaSuccess);
    ok &= (env_scan::ensure_env_smem(env_scan::env_stage2_select_kernel<false, true, false>, kSel, stream) == cudaSuccess);
    ok &= (env_scan::ensure_env_smem(env_scan::env_stage2_select_kernel<false, true, true>, kSel, stream) == cudaSuccess);
    ok &= (env_scan::ensure_env_smem(env_scan::env_stage2_select_kernel<true, true, false>, kSel, stream) == cudaSuccess);
    ok &= (env_scan::ensure_env_smem(env_scan::env_stage2_select_kernel<true, true, true>, kSel, stream) == cudaSuccess);
    ok &= (env_scan::ensure_env_smem(env_scan::env_stage2_merge_entries_kernel<false, false>, kSel, stream) == cudaSuccess);
    ok &= (env_scan::ensure_env_smem(env_scan::env_stage2_merge_entries_kernel<true, false>, kSel, stream) == cudaSuccess);
    ok &= (env_scan::ensure_env_smem(env_scan::env_stage2_merge_entries_kernel<false, true>, kSel, stream) == cudaSuccess);
    ok &= (env_scan::ensure_env_smem(env_scan::env_stage2_merge_entries_kernel<true, true>, kSel, stream) == cudaSuccess);
    if (ok) prepared[device].store(true, std::memory_order_release);
}

cudaError_t try_launch_indexer_full_scan_with_envelope(const IndexerFullScanParams& params,
                                                       void* workspace,
                                                       std::size_t workspace_bytes,
                                                       cudaStream_t stream,
                                                       bool* handled) {
    *handled = false;
    if (params.num_rows <= 0) return cudaSuccess;
    const auto& env = params.envelope;
    if (env.mode == kEnvelopeModeOff || env.env_data == nullptr || env.env_scales == nullptr ||
        env.env_valid == nullptr || env.env_num_pages <= 0) {
        return cudaSuccess;
    }
    if (params.rows_per_page != 32 && params.rows_per_page != 64) return cudaSuccess;
    if (params.max_visible_hint > 0 && params.max_visible_hint < env.min_visible) return cudaSuccess;

    const bool is_source = (params.candidate_blocks_out != nullptr && params.max_cand_blocks > 0);
    const bool sharded = (params.shard_count > 1 && params.local_pos_entries_out != nullptr &&
                          params.local_pos_counts_out != nullptr);
    if (sharded && params.tp_handle <= 0) return cudaSuccess;
    tp_dev::ExchangeView view{};
    if (sharded && !tp_dev::get_exchange_view(params.tp_handle, params.num_rows, view)) {
        return cudaSuccess;
    }

    const std::int32_t shard_count = sharded ? params.shard_count : 1;
    const std::int64_t max_vis_cap =
        static_cast<std::int64_t>(params.max_pages) * static_cast<std::int64_t>(params.rows_per_page);
    const std::int64_t eff_vis =
        (params.max_visible_hint > 0) ? std::min<std::int64_t>(max_vis_cap, params.max_visible_hint) : max_vis_cap;
    const std::int64_t total_tiles_cap = (max_vis_cap + kTilePositions - 1) / kTilePositions;
    const std::int32_t max_shard_tiles = static_cast<std::int32_t>(
        std::max<std::int64_t>(1, (total_tiles_cap + shard_count - 1) / shard_count));
    if (eff_vis < env.min_visible || max_shard_tiles <= 32) return cudaSuccess;

    const bool is_prefill = params.allow_prefill_g32 && (params.num_rows >= 32);
    const int group_size = is_prefill ? 32 : 5;
    const std::int32_t max_groups = params.num_rows;
    const bool is_strict = (env.mode == kEnvelopeModeStrict);

    const std::int32_t est_groups = is_prefill
        ? std::min<std::int32_t>(max_groups, (params.num_rows + 31) / 32 + std::max<std::int32_t>(0, params.num_reqs))
        : std::min<std::int32_t>(max_groups, std::max<std::int32_t>(1, params.num_reqs) + (params.num_rows + 4) / 5);

    std::int32_t dec_split_k =
        std::max<std::int32_t>(1, std::min<std::int32_t>(8, 132 / std::max<std::int32_t>(1, est_groups)));
    const std::int32_t dec_pages_per_tile = kTilePositions / params.rows_per_page;
    const std::int32_t dec_min_keep_tiles = std::max<std::int32_t>(
        1, (std::max<std::int32_t>(1, env.min_keep_pages) + dec_pages_per_tile - 1) / dec_pages_per_tile);
    const std::int32_t dec_local_tiles =
        (std::max<std::int32_t>(1, env.local_keep_pages) + dec_pages_per_tile - 1) / dec_pages_per_tile + 1;
    const std::int32_t dec_topm_tiles = std::min<std::int32_t>(
        max_shard_tiles,
        std::max<std::int32_t>(
            dec_local_tiles,
            std::max<std::int32_t>(
                dec_min_keep_tiles,
                static_cast<std::int32_t>(std::ceil(env.keep_ratio * static_cast<float>(max_shard_tiles))))));
    const char* l20_dblk_env = std::getenv("KEEL_DEEPSEEK_V41_INDEXER_ENVELOPE_L20_DIRECT_BLK");
    const bool allow_l20_dblk = (l20_dblk_env == nullptr || l20_dblk_env[0] != '0');
    if (!is_prefill && is_source && !is_strict && allow_l20_dblk &&
        params.max_cand_blocks == kMaxCandidateBlocks &&
        dec_topm_tiles > 256 * dec_split_k && dec_topm_tiles <= 256 * 8) {
        dec_split_k = std::min<std::int32_t>(8, (dec_topm_tiles + 255) / 256);
    }
    // L20 DirectBlk handles arbitrary surviving tile counts via In-SMEM block compaction
    // when my_tiles > 256, keeping strict mode on 1-Wave Path A through 1M+ contexts.
    const bool decode_l20_direct_blk =
        (!is_prefill && is_source && allow_l20_dblk &&
         params.max_cand_blocks == kMaxCandidateBlocks);
    const bool decode_fast_4wg = (!is_prefill && (!is_source || decode_l20_direct_blk));
    const bool use_fp16 = (!is_strict && !decode_fast_4wg);
    const std::size_t score_elem_bytes = use_fp16 ? sizeof(std::uint16_t) : sizeof(float);

    const std::size_t fixed_b =
        env_scan::env_align_up(static_cast<std::size_t>(max_groups) * sizeof(uint4), 256u) + 256u;

    prepare_page_envelope_smem_attrs(stream);
    auto* ws = static_cast<std::uint8_t*>(workspace);
    if (workspace == nullptr || workspace_bytes <= fixed_b + 8192u) return cudaSuccess;

    // ------------------------------------------------------------------------
    // Path A: Decode/Verify C2 & L20 DirectBlk -> 4-WG Parallel TMA + In-SMEM Compaction!
    // ZERO global score buffer, 1 SINGLE WAVE, ALL 132 SMs saturated!
    // ------------------------------------------------------------------------
    if (decode_fast_4wg) {
        const std::int32_t s1_splits = std::max<std::int32_t>(1, std::min<std::int32_t>(16, 132 / std::max<std::int32_t>(1, est_groups)));
        const std::int32_t split_k = dec_split_k;
        const bool use_delta = is_strict && (max_shard_tiles <= 65536);
        const std::int32_t total_splits = use_delta ? (2 * split_k) : split_k;
        const std::size_t per_group_meta =
            static_cast<std::size_t>(max_shard_tiles) * (sizeof(std::uint32_t) + sizeof(float) * (is_strict ? 2u : 1u)) + 16u;
        const std::size_t per_group_blk_entries = is_source
            ? (static_cast<std::size_t>(group_size) * static_cast<std::size_t>(total_splits) *
               (static_cast<std::size_t>(params.max_cand_blocks) * sizeof(select::Entry) + sizeof(std::uint32_t)))
            : 0u;
        const std::size_t per_group_entries =
            static_cast<std::size_t>(group_size) * static_cast<std::size_t>(total_splits) *
            (static_cast<std::size_t>(kTopK) * sizeof(select::Entry) + sizeof(std::uint32_t)) +
            per_group_blk_entries;
        const std::size_t per_group_bytes = per_group_meta + per_group_entries;
        if (workspace_bytes <= fixed_b + per_group_bytes + 4096u) return cudaSuccess;

        const std::size_t avail = workspace_bytes - fixed_b - 4096u;
        std::int32_t wave_groups = static_cast<std::int32_t>(std::max<std::size_t>(1u, avail / per_group_bytes));
        wave_groups = std::min<std::int32_t>(wave_groups, max_groups);
        const std::int32_t num_waves = std::max<std::int32_t>(1, (est_groups + wave_groups - 1) / wave_groups);

        std::size_t off = 0u;
        auto* groups_ptr = reinterpret_cast<uint4*>(ws + off);
        off += env_scan::env_align_up(static_cast<std::size_t>(max_groups) * sizeof(uint4), 256u);
        auto* group_cnt_ptr = reinterpret_cast<std::uint32_t*>(ws + off);
        off += 256u;
        auto* surv_tiles_ptr = reinterpret_cast<std::uint32_t*>(ws + off);
        off += env_scan::env_align_up(
            static_cast<std::size_t>(wave_groups) * static_cast<std::size_t>(max_shard_tiles) * sizeof(std::uint32_t), 256u);
        auto* surv_cnts_ptr = reinterpret_cast<std::uint32_t*>(ws + off);
        off += env_scan::env_align_up(static_cast<std::size_t>(wave_groups) * sizeof(std::uint32_t), 256u);
        auto* tile_ub_ptr = reinterpret_cast<float*>(ws + off);
        off += env_scan::env_align_up(
            static_cast<std::size_t>(wave_groups) * static_cast<std::size_t>(max_shard_tiles) * sizeof(float), 256u);
        float* tile_mid_ptr = nullptr;
        if (is_strict) {
            tile_mid_ptr = reinterpret_cast<float*>(ws + off);
            off += env_scan::env_align_up(
                static_cast<std::size_t>(wave_groups) * static_cast<std::size_t>(max_shard_tiles) * sizeof(float), 256u);
        }
        const std::size_t total_sp = static_cast<std::size_t>(wave_groups) * 5u * static_cast<std::size_t>(total_splits);
        auto* split_entries_ptr = reinterpret_cast<select::Entry*>(ws + off);
        off += env_scan::env_align_up(total_sp * static_cast<std::size_t>(kTopK) * sizeof(select::Entry), 256u);
        auto* split_cnts_ptr = reinterpret_cast<std::uint32_t*>(ws + off);
        off += env_scan::env_align_up(total_sp * sizeof(std::uint32_t), 256u);
        select::Entry* split_blk_entries_ptr = nullptr;
        std::uint32_t* split_blk_cnts_ptr = nullptr;
        if (is_source) {
            split_blk_entries_ptr = reinterpret_cast<select::Entry*>(ws + off);
            off += env_scan::env_align_up(
                total_sp * static_cast<std::size_t>(params.max_cand_blocks) * sizeof(select::Entry), 256u);
            split_blk_cnts_ptr = reinterpret_cast<std::uint32_t*>(ws + off);
            off += env_scan::env_align_up(total_sp * sizeof(std::uint32_t), 256u);
        }
        if (off > workspace_bytes) return cudaSuccess;

        env_scan::env_build_groups_kernel<<<1, 256, 0, stream>>>(
            params.row_requests, params.row_causal_limits,
            params.num_rows, params.num_reqs, params.max_pages, params.rows_per_page,
            group_size, groups_ptr, group_cnt_ptr);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return err;

        constexpr std::size_t kS1D = sizeof(env_scan::EnvStage1DecodeShared) + 1024u;
        constexpr std::size_t kS2D_NoBlk = sizeof(env_scan::EnvStage2Decode4WgShared<false>) + 1024u;
        constexpr std::size_t kS2D_Blk = sizeof(env_scan::EnvStage2Decode4WgShared<true>) + 1024u;
        constexpr std::size_t kSelSmem = sizeof(env_scan::EnvSelectShared) + 256u;
        const char* s2_tma_env = std::getenv("KEEL_DEEPSEEK_V41_INDEXER_ENVELOPE_STAGE2_TMA");
        const bool use_s2_tma = (s2_tma_env == nullptr || s2_tma_env[0] != '0');

        auto launch_s2_dec = [&](unsigned grid_x, std::int32_t wb, std::int32_t we, std::int32_t sp_off) -> cudaError_t {
            if (is_source) {
                if (use_s2_tma) {
                    env_scan::env_stage2_decode_4wg_kernel<true, true><<<grid_x, env_scan::kEnvMathThreads, kS2D_Blk, stream>>>(
                        params, groups_ptr, group_cnt_ptr, wb, we, max_shard_tiles, split_k, sp_off, total_splits,
                        surv_tiles_ptr, surv_cnts_ptr, split_entries_ptr, split_cnts_ptr,
                        split_blk_entries_ptr, split_blk_cnts_ptr);
                } else {
                    env_scan::env_stage2_decode_4wg_kernel<true, false><<<grid_x, env_scan::kEnvMathThreads, kS2D_Blk, stream>>>(
                        params, groups_ptr, group_cnt_ptr, wb, we, max_shard_tiles, split_k, sp_off, total_splits,
                        surv_tiles_ptr, surv_cnts_ptr, split_entries_ptr, split_cnts_ptr,
                        split_blk_entries_ptr, split_blk_cnts_ptr);
                }
            } else {
                if (use_s2_tma) {
                    env_scan::env_stage2_decode_4wg_kernel<false, true><<<grid_x, env_scan::kEnvMathThreads, kS2D_NoBlk, stream>>>(
                        params, groups_ptr, group_cnt_ptr, wb, we, max_shard_tiles, split_k, sp_off, total_splits,
                        surv_tiles_ptr, surv_cnts_ptr, split_entries_ptr, split_cnts_ptr);
                } else {
                    env_scan::env_stage2_decode_4wg_kernel<false, false><<<grid_x, env_scan::kEnvMathThreads, kS2D_NoBlk, stream>>>(
                        params, groups_ptr, group_cnt_ptr, wb, we, max_shard_tiles, split_k, sp_off, total_splits,
                        surv_tiles_ptr, surv_cnts_ptr, split_entries_ptr, split_cnts_ptr);
                }
            }
            return cudaGetLastError();
        };

        for (std::int32_t w = 0; w < num_waves; ++w) {
            const std::int32_t w_beg = w * wave_groups;
            const std::int32_t w_end = std::min<std::int32_t>(max_groups, w_beg + wave_groups);
            const std::int32_t w_est = std::min<std::int32_t>(wave_groups, std::max<std::int32_t>(1, est_groups - w_beg));
            const bool is_final = (w + 1 == num_waves);

            const unsigned s1_grid = std::min<unsigned>(static_cast<unsigned>(w_est * s1_splits), 132u);
            const unsigned sel1_grid = std::min<unsigned>(static_cast<unsigned>(w_est), 132u);
            const unsigned s2_grid = std::min<unsigned>(static_cast<unsigned>(w_est * split_k), 132u);
            const unsigned mrg_grid = std::min<unsigned>(static_cast<unsigned>(w_est * 5), 132u);

            env_scan::env_stage1_score_decode_kernel<<<s1_grid, env_scan::kEnvMathThreads, kS1D, stream>>>(
                params, groups_ptr, group_cnt_ptr, w_beg, w_end, max_shard_tiles, s1_splits,
                tile_ub_ptr, tile_mid_ptr);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;

            env_scan::env_stage1_select_kernel<<<sel1_grid, env_scan::kEnvMathThreads, 0, stream>>>(
                params, groups_ptr, group_cnt_ptr, w_beg, w_end, max_shard_tiles, is_source,
                tile_ub_ptr, tile_mid_ptr, surv_tiles_ptr, surv_cnts_ptr);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;

            if (is_strict) {
                err = launch_s2_dec(s2_grid, w_beg, w_end, 0);
                if (err != cudaSuccess) return err;

                env_scan::env_strict_filter_kernel<<<sel1_grid, env_scan::kEnvMathThreads, 0, stream>>>(
                    params, groups_ptr, group_cnt_ptr, w_beg, w_end, 5, max_shard_tiles,
                    0, 0, is_source, nullptr, nullptr, split_entries_ptr, split_cnts_ptr, split_k, total_splits,
                    tile_ub_ptr, surv_tiles_ptr, surv_cnts_ptr, 0, use_delta,
                    split_blk_entries_ptr, split_blk_cnts_ptr);
                err = cudaGetLastError();
                if (err != cudaSuccess) return err;
            }

            const std::int32_t p2_offset = use_delta ? split_k : 0;
            err = launch_s2_dec(s2_grid, w_beg, w_end, p2_offset);
            if (err != cudaSuccess) return err;

            if (is_source) {
                if (sharded) {
                    env_scan::env_stage2_merge_entries_kernel<true, true>
                        <<<mrg_grid, env_scan::kEnvMathThreads, kSelSmem, stream>>>(
                            params, view, groups_ptr, group_cnt_ptr, w_beg, w_end, 5, total_splits,
                            split_entries_ptr, split_cnts_ptr, split_blk_entries_ptr, split_blk_cnts_ptr, true, is_final);
                } else {
                    env_scan::env_stage2_merge_entries_kernel<true, false>
                        <<<mrg_grid, env_scan::kEnvMathThreads, kSelSmem, stream>>>(
                            params, view, groups_ptr, group_cnt_ptr, w_beg, w_end, 5, total_splits,
                            split_entries_ptr, split_cnts_ptr, split_blk_entries_ptr, split_blk_cnts_ptr, true, false);
                }
            } else {
                if (sharded) {
                    env_scan::env_stage2_merge_entries_kernel<false, true>
                        <<<mrg_grid, env_scan::kEnvMathThreads, kSelSmem, stream>>>(
                            params, view, groups_ptr, group_cnt_ptr, w_beg, w_end, 5, total_splits,
                            split_entries_ptr, split_cnts_ptr, nullptr, nullptr, true, is_final);
                } else {
                    env_scan::env_stage2_merge_entries_kernel<false, false>
                        <<<mrg_grid, env_scan::kEnvMathThreads, kSelSmem, stream>>>(
                            params, view, groups_ptr, group_cnt_ptr, w_beg, w_end, 5, total_splits,
                            split_entries_ptr, split_cnts_ptr, nullptr, nullptr, true, false);
                }
            }
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
        }

        *handled = true;
        if (sharded) {
            if (is_source) {
                return launch_indexer_tp_bulk_merge_pos_blk(
                    params.tp_handle, params.num_rows, params.max_cand_blocks,
                    params.topk_indices_out, params.topk_row_stride,
                    params.candidate_blocks_out, params.cand_row_stride,
                    params.topk_positions_out, params.topk_pos_row_stride,
                    params.topk_counts_out, stream);
            }
            return launch_indexer_tp_bulk_merge_pos(
                params.tp_handle, params.num_rows,
                params.topk_indices_out, params.topk_row_stride,
                params.topk_positions_out, params.topk_pos_row_stride,
                params.topk_counts_out, stream);
        }
        return cudaSuccess;
    }

    // ------------------------------------------------------------------------
    // Path B: Prefill (G=32, C2 + L20) & Decode L20 (G=5)
    // Stage 1: Zero-spill m64n64k32 across 132 SMs (ONCE per wave).
    // Stage 2: G=32 640T TMA + WGMMA -> L2-resident FP16 (TopM) / FP32 (Strict) -> Fast 1024-bin select!
    // ------------------------------------------------------------------------
    const std::int32_t pages_per_tile = kTilePositions / params.rows_per_page;
    const std::int32_t est_topm_surv = is_strict
        ? std::min<std::int32_t>(max_shard_tiles, 2048)
        : std::min<std::int32_t>(
              max_shard_tiles,
              std::max<std::int32_t>(
                  (std::max<std::int32_t>(1, env.min_keep_pages) + pages_per_tile - 1) / pages_per_tile,
                  static_cast<std::int32_t>(std::ceil(env.keep_ratio * static_cast<float>(max_shard_tiles)))) +
                  (std::max<std::int32_t>(1, env.local_keep_pages) + pages_per_tile - 1) / pages_per_tile + 16);
    const std::int32_t chunk_tiles = std::min<std::int32_t>(
        max_shard_tiles, std::max<std::int32_t>(512, std::min<std::int32_t>(use_fp16 ? 2560 : 2048, est_topm_surv)));
    const std::int32_t num_chunks = (max_shard_tiles + chunk_tiles - 1) / chunk_tiles;
    const bool use_delta = is_strict && (max_shard_tiles <= 65536);
    const std::int32_t total_chunks = use_delta ? (num_chunks + 1) : num_chunks;
    const bool multi_chunk = (total_chunks > 1);

    const std::int32_t pos_stride = static_cast<std::int32_t>(
        env_scan::env_align_up(static_cast<std::size_t>(chunk_tiles) * kTilePositions, 64u));
    const std::int32_t blk_stride = is_source
        ? static_cast<std::int32_t>(
              env_scan::env_align_up(static_cast<std::size_t>(chunk_tiles) * kBlocksPerTile, 64u))
        : 0;

    const std::size_t per_group_meta =
        static_cast<std::size_t>(max_shard_tiles) * (sizeof(std::uint32_t) + sizeof(float) * (is_strict ? 2u : 1u)) + 16u;
    const std::size_t per_group_scores =
        static_cast<std::size_t>(group_size) * static_cast<std::size_t>(pos_stride + blk_stride) * score_elem_bytes;
    const std::size_t per_group_chunk = multi_chunk
        ? (static_cast<std::size_t>(group_size) * static_cast<std::size_t>(total_chunks) *
           (static_cast<std::size_t>(kTopK) * sizeof(select::Entry) + sizeof(std::uint32_t) +
            (is_source ? (static_cast<std::size_t>(params.max_cand_blocks) * sizeof(select::Entry) +
                          sizeof(std::uint32_t))
                       : 0u)))
        : 0u;
    const std::size_t per_group_bytes = per_group_meta + per_group_scores + per_group_chunk;
    if (workspace_bytes <= fixed_b + per_group_bytes + 4096u) return cudaSuccess;

    const std::size_t avail = workspace_bytes - fixed_b - 4096u;
    const std::size_t l2_target = std::min<std::size_t>(avail, std::max<std::size_t>(42ull << 20, per_group_bytes));
    std::int32_t wave_groups = static_cast<std::int32_t>(std::max<std::size_t>(1u, l2_target / per_group_bytes));
    wave_groups = std::min<std::int32_t>(wave_groups, max_groups);
    const std::int32_t num_waves = std::max<std::int32_t>(1, (est_groups + wave_groups - 1) / wave_groups);

    std::size_t off = 0u;
    auto* groups_ptr = reinterpret_cast<uint4*>(ws + off);
    off += env_scan::env_align_up(static_cast<std::size_t>(max_groups) * sizeof(uint4), 256u);
    auto* group_cnt_ptr = reinterpret_cast<std::uint32_t*>(ws + off);
    off += 256u;

    auto* surv_tiles_ptr = reinterpret_cast<std::uint32_t*>(ws + off);
    off += env_scan::env_align_up(
        static_cast<std::size_t>(wave_groups) * static_cast<std::size_t>(max_shard_tiles) * sizeof(std::uint32_t), 256u);
    auto* surv_cnts_ptr = reinterpret_cast<std::uint32_t*>(ws + off);
    off += env_scan::env_align_up(static_cast<std::size_t>(wave_groups) * sizeof(std::uint32_t), 256u);
    auto* tile_ub_ptr = reinterpret_cast<float*>(ws + off);
    off += env_scan::env_align_up(
        static_cast<std::size_t>(wave_groups) * static_cast<std::size_t>(max_shard_tiles) * sizeof(float), 256u);
    float* tile_mid_ptr = nullptr;
    if (is_strict) {
        tile_mid_ptr = reinterpret_cast<float*>(ws + off);
        off += env_scan::env_align_up(
            static_cast<std::size_t>(wave_groups) * static_cast<std::size_t>(max_shard_tiles) * sizeof(float), 256u);
    }
    void* pos_scores_ptr = ws + off;
    off += env_scan::env_align_up(
        static_cast<std::size_t>(wave_groups) * static_cast<std::size_t>(group_size) *
            static_cast<std::size_t>(pos_stride) * score_elem_bytes,
        256u);
    void* blk_scores_ptr = nullptr;
    if (is_source) {
        blk_scores_ptr = ws + off;
        off += env_scan::env_align_up(
            static_cast<std::size_t>(wave_groups) * static_cast<std::size_t>(group_size) *
                static_cast<std::size_t>(blk_stride) * score_elem_bytes,
            256u);
    }
    select::Entry* chunk_pos_buf = nullptr;
    std::uint32_t* chunk_pos_cnt = nullptr;
    select::Entry* chunk_blk_buf = nullptr;
    std::uint32_t* chunk_blk_cnt = nullptr;
    if (multi_chunk) {
        const std::size_t total_c_slots =
            static_cast<std::size_t>(wave_groups) * static_cast<std::size_t>(group_size) *
            static_cast<std::size_t>(total_chunks);
        chunk_pos_buf = reinterpret_cast<select::Entry*>(ws + off);
        off += env_scan::env_align_up(total_c_slots * static_cast<std::size_t>(kTopK) * sizeof(select::Entry), 256u);
        chunk_pos_cnt = reinterpret_cast<std::uint32_t*>(ws + off);
        off += env_scan::env_align_up(total_c_slots * sizeof(std::uint32_t), 256u);
        if (is_source) {
            chunk_blk_buf = reinterpret_cast<select::Entry*>(ws + off);
            off += env_scan::env_align_up(
                total_c_slots * static_cast<std::size_t>(params.max_cand_blocks) * sizeof(select::Entry), 256u);
            chunk_blk_cnt = reinterpret_cast<std::uint32_t*>(ws + off);
            off += env_scan::env_align_up(total_c_slots * sizeof(std::uint32_t), 256u);
        }
    }
    if (off > workspace_bytes) return cudaSuccess;

    env_scan::env_build_groups_kernel<<<1, 256, 0, stream>>>(
        params.row_requests, params.row_causal_limits,
        params.num_rows, params.num_reqs, params.max_pages, params.rows_per_page,
        group_size, groups_ptr, group_cnt_ptr);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    constexpr std::size_t kS1P = sizeof(env_scan::EnvStage1PrefillShared) + 1024u;
    constexpr std::size_t kS1D = sizeof(env_scan::EnvStage1DecodeShared) + 1024u;
    constexpr std::size_t kS2_32 = sizeof(env_scan::EnvStage2Shared<32>) + 1024u;
    constexpr std::size_t kS2_5 = sizeof(env_scan::EnvStage2Shared<5>) + 1024u;
    constexpr std::size_t kSelSmem = sizeof(env_scan::EnvSelectShared) + 256u;

    for (std::int32_t w = 0; w < num_waves; ++w) {
        const std::int32_t w_beg = w * wave_groups;
        const std::int32_t w_end = std::min<std::int32_t>(max_groups, w_beg + wave_groups);
        const std::int32_t w_est = std::min<std::int32_t>(wave_groups, std::max<std::int32_t>(1, est_groups - w_beg));
        const bool is_final = (w + 1 == num_waves);

        const std::int32_t s1_splits =
            std::max<std::int32_t>(1, std::min<std::int32_t>(64, 132 / std::max<std::int32_t>(1, w_est)));
        const unsigned s1_grid = std::min<unsigned>(static_cast<unsigned>(w_est * s1_splits), 132u);
        const unsigned sel1_grid = std::min<unsigned>(static_cast<unsigned>(w_est), 132u);
        const std::int32_t split_k =
            std::max<std::int32_t>(1, std::min<std::int32_t>(64, 132 / std::max<std::int32_t>(1, w_est)));
        const unsigned s2_grid = std::min<unsigned>(static_cast<unsigned>(w_est * split_k), 132u);
        const unsigned sel_grid = std::min<unsigned>(static_cast<unsigned>(w_est * group_size), 132u);

        if (is_prefill) {
            env_scan::env_stage1_score_prefill_kernel<<<s1_grid, env_scan::kEnvMathThreads, kS1P, stream>>>(
                params, groups_ptr, group_cnt_ptr, w_beg, w_end, max_shard_tiles, s1_splits,
                tile_ub_ptr, tile_mid_ptr);
        } else {
            env_scan::env_stage1_score_decode_kernel<<<s1_grid, env_scan::kEnvMathThreads, kS1D, stream>>>(
                params, groups_ptr, group_cnt_ptr, w_beg, w_end, max_shard_tiles, s1_splits,
                tile_ub_ptr, tile_mid_ptr);
        }
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;

        env_scan::env_stage1_select_kernel<<<sel1_grid, env_scan::kEnvMathThreads, 0, stream>>>(
            params, groups_ptr, group_cnt_ptr, w_beg, w_end, max_shard_tiles, is_source,
            tile_ub_ptr, tile_mid_ptr, surv_tiles_ptr, surv_cnts_ptr);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;

        auto launch_stage2_score = [&](std::int32_t c_beg, std::int32_t c_tiles) -> cudaError_t {
            if (is_prefill) {
                if (is_source) {
                    if (use_fp16) {
                        env_scan::env_stage2_sparse_score_kernel<32, true, true>
                            <<<s2_grid, env_scan::kEnvCtaThreads, kS2_32, stream>>>(
                                params, groups_ptr, group_cnt_ptr, w_beg, w_end, max_shard_tiles,
                                c_beg, c_tiles, split_k, surv_tiles_ptr, surv_cnts_ptr,
                                pos_scores_ptr, pos_stride, blk_scores_ptr, blk_stride);
                    } else {
                        env_scan::env_stage2_sparse_score_kernel<32, true, false>
                            <<<s2_grid, env_scan::kEnvCtaThreads, kS2_32, stream>>>(
                                params, groups_ptr, group_cnt_ptr, w_beg, w_end, max_shard_tiles,
                                c_beg, c_tiles, split_k, surv_tiles_ptr, surv_cnts_ptr,
                                pos_scores_ptr, pos_stride, blk_scores_ptr, blk_stride);
                    }
                } else {
                    if (use_fp16) {
                        env_scan::env_stage2_sparse_score_kernel<32, false, true>
                            <<<s2_grid, env_scan::kEnvCtaThreads, kS2_32, stream>>>(
                                params, groups_ptr, group_cnt_ptr, w_beg, w_end, max_shard_tiles,
                                c_beg, c_tiles, split_k, surv_tiles_ptr, surv_cnts_ptr,
                                pos_scores_ptr, pos_stride, nullptr, 0);
                    } else {
                        env_scan::env_stage2_sparse_score_kernel<32, false, false>
                            <<<s2_grid, env_scan::kEnvCtaThreads, kS2_32, stream>>>(
                                params, groups_ptr, group_cnt_ptr, w_beg, w_end, max_shard_tiles,
                                c_beg, c_tiles, split_k, surv_tiles_ptr, surv_cnts_ptr,
                                pos_scores_ptr, pos_stride, nullptr, 0);
                    }
                }
            } else {
                if (use_fp16) {
                    env_scan::env_stage2_sparse_score_kernel<5, true, true>
                        <<<s2_grid, env_scan::kEnvCtaThreads, kS2_5, stream>>>(
                            params, groups_ptr, group_cnt_ptr, w_beg, w_end, max_shard_tiles,
                            c_beg, c_tiles, split_k, surv_tiles_ptr, surv_cnts_ptr,
                            pos_scores_ptr, pos_stride, blk_scores_ptr, blk_stride);
                } else {
                    env_scan::env_stage2_sparse_score_kernel<5, true, false>
                        <<<s2_grid, env_scan::kEnvCtaThreads, kS2_5, stream>>>(
                            params, groups_ptr, group_cnt_ptr, w_beg, w_end, max_shard_tiles,
                            c_beg, c_tiles, split_k, surv_tiles_ptr, surv_cnts_ptr,
                            pos_scores_ptr, pos_stride, blk_scores_ptr, blk_stride);
                }
            }
            return cudaGetLastError();
        };

        auto launch_stage2_select = [&](std::int32_t src_c, std::int32_t dst_c,
                                        bool force_store, bool arrive_here) -> cudaError_t {
            auto launch_sel = [&](auto emit_tag, auto tp_tag, auto fp16_tag) {
                env_scan::env_stage2_select_kernel<decltype(emit_tag)::value, decltype(tp_tag)::value, decltype(fp16_tag)::value>
                    <<<sel_grid, env_scan::kEnvMathThreads, kSelSmem, stream>>>(
                        params, view, groups_ptr, group_cnt_ptr, w_beg, w_end, group_size, max_shard_tiles,
                        src_c, dst_c, total_chunks, chunk_tiles, force_store, surv_tiles_ptr, surv_cnts_ptr,
                        pos_scores_ptr, pos_stride, blk_scores_ptr, blk_stride,
                        chunk_pos_buf, chunk_pos_cnt, chunk_blk_buf, chunk_blk_cnt, arrive_here);
            };
            if (sharded) {
                if (is_source) {
                    if (use_fp16) launch_sel(std::true_type{}, std::true_type{}, std::true_type{});
                    else launch_sel(std::true_type{}, std::true_type{}, std::false_type{});
                } else {
                    if (use_fp16) launch_sel(std::false_type{}, std::true_type{}, std::true_type{});
                    else launch_sel(std::false_type{}, std::true_type{}, std::false_type{});
                }
            } else {
                if (is_source) {
                    if (use_fp16) launch_sel(std::true_type{}, std::false_type{}, std::true_type{});
                    else launch_sel(std::true_type{}, std::false_type{}, std::false_type{});
                } else {
                    if (use_fp16) launch_sel(std::false_type{}, std::false_type{}, std::true_type{});
                    else launch_sel(std::false_type{}, std::false_type{}, std::false_type{});
                }
            }
            return cudaGetLastError();
        };

        if (is_strict) {
            err = launch_stage2_score(0, chunk_tiles);
            if (err != cudaSuccess) return err;

            if (use_delta) {
                err = launch_stage2_select(0, 0, true, false);
                if (err != cudaSuccess) return err;
            }

            env_scan::env_strict_filter_kernel<<<sel1_grid, env_scan::kEnvMathThreads, 0, stream>>>(
                params, groups_ptr, group_cnt_ptr, w_beg, w_end, group_size, max_shard_tiles,
                pos_stride, blk_stride, is_source,
                static_cast<const float*>(pos_scores_ptr), static_cast<const float*>(blk_scores_ptr),
                nullptr, nullptr, 0, 0,
                tile_ub_ptr, surv_tiles_ptr, surv_cnts_ptr, chunk_tiles, use_delta);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
        }

        for (std::int32_t c = 0; c < num_chunks; ++c) {
            err = launch_stage2_score(c * chunk_tiles, chunk_tiles);
            if (err != cudaSuccess) return err;

            const bool arrive_here = (!multi_chunk) && is_final;
            const std::int32_t dst_c = use_delta ? (c + 1) : c;
            err = launch_stage2_select(c, dst_c, use_delta, arrive_here);
            if (err != cudaSuccess) return err;
        }

        if (multi_chunk) {
            if (sharded) {
                if (is_source) {
                    env_scan::env_stage2_merge_entries_kernel<true, true>
                        <<<sel_grid, env_scan::kEnvMathThreads, kSelSmem, stream>>>(
                            params, view, groups_ptr, group_cnt_ptr, w_beg, w_end, group_size, total_chunks,
                            chunk_pos_buf, chunk_pos_cnt, chunk_blk_buf, chunk_blk_cnt, false, is_final);
                } else {
                    env_scan::env_stage2_merge_entries_kernel<false, true>
                        <<<sel_grid, env_scan::kEnvMathThreads, kSelSmem, stream>>>(
                            params, view, groups_ptr, group_cnt_ptr, w_beg, w_end, group_size, total_chunks,
                            chunk_pos_buf, chunk_pos_cnt, nullptr, nullptr, false, is_final);
                }
            } else {
                if (is_source) {
                    env_scan::env_stage2_merge_entries_kernel<true, false>
                        <<<sel_grid, env_scan::kEnvMathThreads, kSelSmem, stream>>>(
                            params, view, groups_ptr, group_cnt_ptr, w_beg, w_end, group_size, total_chunks,
                            chunk_pos_buf, chunk_pos_cnt, chunk_blk_buf, chunk_blk_cnt, false, false);
                } else {
                    env_scan::env_stage2_merge_entries_kernel<false, false>
                        <<<sel_grid, env_scan::kEnvMathThreads, kSelSmem, stream>>>(
                            params, view, groups_ptr, group_cnt_ptr, w_beg, w_end, group_size, total_chunks,
                            chunk_pos_buf, chunk_pos_cnt, nullptr, nullptr, false, false);
                }
            }
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
        }
    }

    *handled = true;
    if (sharded) {
        if (is_source) {
            return launch_indexer_tp_bulk_merge_pos_blk(
                params.tp_handle, params.num_rows, params.max_cand_blocks,
                params.topk_indices_out, params.topk_row_stride,
                params.candidate_blocks_out, params.cand_row_stride,
                params.topk_positions_out, params.topk_pos_row_stride,
                params.topk_counts_out, stream);
        }
        return launch_indexer_tp_bulk_merge_pos(
            params.tp_handle, params.num_rows,
            params.topk_indices_out, params.topk_row_stride,
            params.topk_positions_out, params.topk_pos_row_stride,
            params.topk_counts_out, stream);
    }
    return cudaSuccess;
}

}  // namespace keel_deepseek_v41::indexer
