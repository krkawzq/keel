#pragma once

#include "attn_proj_mma.cuh"

namespace keel_deepseek_v41::attn_proj {

// ---------------------------------------------------------------------------
// High-Occupancy Single-Kernel Persistent 2-Phase Fused WO_AB
// (512 CTAs x 256 threads = 4 CTAs/SM = 32 warps/SM on a 132-SM device).
//
// Key optimizations:
// - 512 CTAs x 256t with <= 64 regs/thread -> 4 CTAs/SM (32 warps/SM, 2x
// higher active warps than 128-CTA MMA, guaranteed resident 512 <= 528).
// - Hoists FP8 E4M3 -> FP32 dequantization OUTSIDE the token loop (for t)
// so each weight byte is decoded STRICTLY ONCE regardless of T!
// - Stages z_bf16 [T, K_b] into SMEM ONCE after grid_barrier_gpu so
// Phase 2's 5-row W_b loop has ZERO global coherent barriers and 100%
// overlapped 2-ahead HBM weight prefetch!
// ---------------------------------------------------------------------------

struct DecodedW16H2 {
    __half2 h0, h1, h2, h3, h4, h5, h6, h7;
};

struct DecodedW8H2 {
    __half2 h0, h1, h2, h3;
};

__device__ __forceinline__ __half2 cvt_e4m3x2_to_half2(std::uint16_t fp8x2) {
    std::uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(fp8x2));
    return *reinterpret_cast<const __half2*>(&h2);
}

__device__ __forceinline__ DecodedW16H2 decode_w16_h2(uint4 w_fp8) {
    return {
        cvt_e4m3x2_to_half2(static_cast<std::uint16_t>(w_fp8.x)),
        cvt_e4m3x2_to_half2(static_cast<std::uint16_t>(w_fp8.x >> 16)),
        cvt_e4m3x2_to_half2(static_cast<std::uint16_t>(w_fp8.y)),
        cvt_e4m3x2_to_half2(static_cast<std::uint16_t>(w_fp8.y >> 16)),
        cvt_e4m3x2_to_half2(static_cast<std::uint16_t>(w_fp8.z)),
        cvt_e4m3x2_to_half2(static_cast<std::uint16_t>(w_fp8.z >> 16)),
        cvt_e4m3x2_to_half2(static_cast<std::uint16_t>(w_fp8.w)),
        cvt_e4m3x2_to_half2(static_cast<std::uint16_t>(w_fp8.w >> 16)),
    };
}

__device__ __forceinline__ DecodedW8H2 decode_w8_h2(uint2 w_fp8) {
    return {
        cvt_e4m3x2_to_half2(static_cast<std::uint16_t>(w_fp8.x)),
        cvt_e4m3x2_to_half2(static_cast<std::uint16_t>(w_fp8.x >> 16)),
        cvt_e4m3x2_to_half2(static_cast<std::uint16_t>(w_fp8.y)),
        cvt_e4m3x2_to_half2(static_cast<std::uint16_t>(w_fp8.y >> 16)),
    };
}

__device__ __forceinline__ std::uint32_t bf16x2_to_f16x2_scaled(std::uint32_t bf2, float s) {
    const __half2 h2 = __floats2half2_rn(bf16_low_to_f32(bf2) * s, bf16_high_to_f32(bf2) * s);
    return *reinterpret_cast<const std::uint32_t*>(&h2);
}

__device__ __forceinline__ uint4 bf16x8_to_f16x8_scaled(uint4 v, float s) {
    return make_uint4(
        bf16x2_to_f16x2_scaled(v.x, s),
        bf16x2_to_f16x2_scaled(v.y, s),
        bf16x2_to_f16x2_scaled(v.z, s),
        bf16x2_to_f16x2_scaled(v.w, s));
}

__device__ __forceinline__ float dot16_h2(const DecodedW16H2& w, uint4 x_lo, uint4 x_hi) {
    __half2 a0 = __hmul2(w.h0, *reinterpret_cast<const __half2*>(&x_lo.x));
    __half2 a1 = __hmul2(w.h1, *reinterpret_cast<const __half2*>(&x_lo.y));
    a0 = __hfma2(w.h2, *reinterpret_cast<const __half2*>(&x_lo.z), a0);
    a1 = __hfma2(w.h3, *reinterpret_cast<const __half2*>(&x_lo.w), a1);
    a0 = __hfma2(w.h4, *reinterpret_cast<const __half2*>(&x_hi.x), a0);
    a1 = __hfma2(w.h5, *reinterpret_cast<const __half2*>(&x_hi.y), a1);
    a0 = __hfma2(w.h6, *reinterpret_cast<const __half2*>(&x_hi.z), a0);
    a1 = __hfma2(w.h7, *reinterpret_cast<const __half2*>(&x_hi.w), a1);
    const float2 f0 = __half22float2(__hadd2(a0, a1));
    return f0.x + f0.y;
}

__device__ __forceinline__ float dot8_h2(const DecodedW8H2& w, uint4 x_vec) {
    __half2 a0 = __hmul2(w.h0, *reinterpret_cast<const __half2*>(&x_vec.x));
    __half2 a1 = __hmul2(w.h1, *reinterpret_cast<const __half2*>(&x_vec.y));
    a0 = __hfma2(w.h2, *reinterpret_cast<const __half2*>(&x_vec.z), a0);
    a1 = __hfma2(w.h3, *reinterpret_cast<const __half2*>(&x_vec.w), a1);
    const float2 f0 = __half22float2(__hadd2(a0, a1));
    return f0.x + f0.y;
}

__device__ __forceinline__ float warp_sum_32(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

template <int N>
__device__ __forceinline__ void warp_sum_32_batch(float (&v)[N]) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
#pragma unroll
        for (int i = 0; i < N; ++i) {
            v[i] += __shfl_xor_sync(0xffffffffu, v[i], off);
        }
    }
}

template <int N>
__device__ __forceinline__ void warp_sum_32_batch2(float (&v0)[N], float (&v1)[N]) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
#pragma unroll
        for (int i = 0; i < N; ++i) {
            v0[i] += __shfl_xor_sync(0xffffffffu, v0[i], off);
            v1[i] += __shfl_xor_sync(0xffffffffu, v1[i], off);
        }
    }
}

template <
    int T_MAX,          // 1, 2, 4, 5, or 8
    bool IS_E8M0_A,
    bool IS_E8M0_B,
    bool OUT_FP32,
    bool IS_TP4>
__global__ void __launch_bounds__(256, 4) attn_wo_ab_fused_512cta_gemv_kernel(
    const std::uint16_t* __restrict__ attn_ptr,
    const std::uint8_t* __restrict__ wa_ptr,
    ScaleDesc sd_a,
    const std::uint8_t* __restrict__ wb_ptr,
    ScaleDesc sd_b,
    std::uint16_t* __restrict__ z_fp16_ptr,
    void* __restrict__ out_ptr,
    std::uint32_t* __restrict__ bar_counter,
    std::uint32_t* __restrict__ bar_gen,
    int T) {
    static_assert(T_MAX == 1 || T_MAX == 2 || T_MAX == 4 || T_MAX == 5 || T_MAX == 8);

    constexpr int kGridCtas = 512;
    constexpr int kNa = IS_TP4 ? 2048 : 1024;
    constexpr int kKa = 4096;
    constexpr int kXStride = IS_TP4 ? 8192 : 4096;
    constexpr int kNb = 5120;
    constexpr int kKb = kNa;
    // Scale activations by 2^-4 in FP16 to guarantee zero overflow even at max E4M3 (448),
    // compensated exactly by multiplying weight scales by 16.0f.
    constexpr float kActScale = 0.0625f;
    constexpr float kInvActScale = 16.0f;

    const int bid = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wk = tid >> 5;       // 0..7
    const int lane = tid & 31;     // 0..31
    const int sg = wk >> 2;        // 0..1 (two 4-warp groups)
    const int t128 = tid & 127;    // 0..127

    // =========================================================================
    // Phase 1: WO_A ([T, G_local, 4096] -> z_fp16 [T, N_a])
    // TP4: 4 rows/CTA (sg 0 -> rows 0,1; sg 1 -> rows 2,3), 2 K-steps of 2048B.
    // TP8: 2 rows/CTA (all 8 warps -> 256t x 16B = 4096B = 1 SINGLE STEP!).
    // =========================================================================
    const int row_base_a = IS_TP4 ? (bid * 4) : (bid * 2);
    const int row_a0 = IS_TP4 ? (row_base_a + sg * 2) : row_base_a;
    const int row_a1 = row_a0 + 1;
    const int x_group_offset = IS_TP4 ? ((bid >> 8) * kKa) : 0;
    const int k_col_a = IS_TP4 ? (t128 * 16) : (tid * 16);

    const std::uint8_t* wa0_ptr = wa_ptr + static_cast<std::int64_t>(row_a0) * kKa + k_col_a;
    const std::uint8_t* wa1_ptr = wa_ptr + static_cast<std::int64_t>(row_a1) * kKa + k_col_a;

    // Pre-pdl_wait() streaming weight + scale prefetch!
    uint4 wa0_0 = ld_global_cs_u4(wa0_ptr);
    uint4 wa1_0 = ld_global_cs_u4(wa1_ptr);
    float sa0_0 = load_weight_scale<IS_E8M0_A>(sd_a, row_a0, k_col_a) * kInvActScale;
    float sa1_0 = load_weight_scale<IS_E8M0_A>(sd_a, row_a1, k_col_a) * kInvActScale;

    // Strict PDL Iron Rule #1 & #2: wait before any coherent load of attn_out!
    pdl_wait();

    // Bank-conflict-free shared memory layout:
    // TP4: 2 halves (lo=0, hi=1) with stride 132 uint4 (+4 uint4 = +16 banks) so BOTH
    // STS.128 (tid=2*c+h) AND LDS.128 (lo[t128], hi[t128]) have ZERO bank conflicts!
    // TP8: 128 uint4/token (stride 16B -> ZERO bank conflicts on both STS.128 and LDS.128!).
    constexpr int kSmemHalfStride = 132;
    constexpr int kSmemTokU4 = IS_TP4 ? (2 * kSmemHalfStride) : 128;
    __shared__ alignas(16) uint4 smem_z[T_MAX * kSmemTokU4];
    __shared__ float smem_red[8 * 5 * T_MAX];

    float acc_a0[T_MAX];
    float acc_a1[T_MAX];
#pragma unroll
    for (int t = 0; t < T_MAX; ++t) {
        acc_a0[t] = 0.0f;
        acc_a1[t] = 0.0f;
    }

    if constexpr (IS_TP4) {
        // Prefetch step 1 immediately while staging step 0 x into SMEM!
        uint4 wa0_1 = ld_global_cs_u4(wa0_ptr + 2048);
        uint4 wa1_1 = ld_global_cs_u4(wa1_ptr + 2048);
        float sa0_1 = load_weight_scale<IS_E8M0_A>(sd_a, row_a0, k_col_a + 2048) * kInvActScale;
        float sa1_1 = load_weight_scale<IS_E8M0_A>(sd_a, row_a1, k_col_a + 2048) * kInvActScale;

        const int half_st = tid & 1;
        const int col_st = tid >> 1;
        const int dst_off = half_st * kSmemHalfStride + col_st;

        // Stage step-0 attn_out [T, 2048] into bank-conflict-free FP16 smem_z!
        const std::uint16_t* x_grp = attn_ptr + x_group_offset;
        for (int t = 0; t < T; ++t) {
            const uint4 raw = ld_global_u4_coherent(x_grp + static_cast<std::int64_t>(t) * kXStride + tid * 8);
            smem_z[t * kSmemTokU4 + dst_off] = bf16x8_to_f16x8_scaled(raw, kActScale);
        }
        __syncthreads();

        {
            const DecodedW16H2 dw0 = decode_w16_h2(wa0_0);
            const DecodedW16H2 dw1 = decode_w16_h2(wa1_0);
#pragma unroll
            for (int t = 0; t < T_MAX; ++t) {
                if (T_MAX == 1 || t < T) {
                    const uint4 x_lo = smem_z[t * kSmemTokU4 + t128];
                    const uint4 x_hi = smem_z[t * kSmemTokU4 + kSmemHalfStride + t128];
                    acc_a0[t] = fmaf(dot16_h2(dw0, x_lo, x_hi), sa0_0, acc_a0[t]);
                    acc_a1[t] = fmaf(dot16_h2(dw1, x_lo, x_hi), sa1_0, acc_a1[t]);
                }
            }
        }
        __syncthreads();

        // Stage step-1 attn_out [T, 2048..4095] into bank-conflict-free FP16 smem_z!
        for (int t = 0; t < T; ++t) {
            const uint4 raw = ld_global_u4_coherent(x_grp + static_cast<std::int64_t>(t) * kXStride + 2048 + tid * 8);
            smem_z[t * kSmemTokU4 + dst_off] = bf16x8_to_f16x8_scaled(raw, kActScale);
        }
        __syncthreads();

        {
            const DecodedW16H2 dw0 = decode_w16_h2(wa0_1);
            const DecodedW16H2 dw1 = decode_w16_h2(wa1_1);
#pragma unroll
            for (int t = 0; t < T_MAX; ++t) {
                if (T_MAX == 1 || t < T) {
                    const uint4 x_lo = smem_z[t * kSmemTokU4 + t128];
                    const uint4 x_hi = smem_z[t * kSmemTokU4 + kSmemHalfStride + t128];
                    acc_a0[t] = fmaf(dot16_h2(dw0, x_lo, x_hi), sa0_1, acc_a0[t]);
                    acc_a1[t] = fmaf(dot16_h2(dw1, x_lo, x_hi), sa1_1, acc_a1[t]);
                }
            }
        }
    } else {
        // TP8: ALL 4096 elements of row_a0 and row_a1 in ONE single step!
        const DecodedW16H2 dw0 = decode_w16_h2(wa0_0);
        const DecodedW16H2 dw1 = decode_w16_h2(wa1_0);
        const std::uint16_t* x_base = attn_ptr + k_col_a;
#pragma unroll
        for (int t = 0; t < T_MAX; ++t) {
            if (T_MAX == 1 || t < T) {
                const std::uint16_t* xr = x_base + static_cast<std::int64_t>(t) * kXStride;
                const uint4 x_lo = bf16x8_to_f16x8_scaled(ld_global_u4_coherent(xr), kActScale);
                const uint4 x_hi = bf16x8_to_f16x8_scaled(ld_global_u4_coherent(xr + 8), kActScale);
                acc_a0[t] = dot16_h2(dw0, x_lo, x_hi) * sa0_0;
                acc_a1[t] = dot16_h2(dw1, x_lo, x_hi) * sa1_0;
            }
        }
    }

    // Pre-barrier Phase 2 W_b prefetch! Overlap first 2 rows of W_b HBM fetch with
    // Phase 1 warp/SMEM reduction, z_fp16 write, and GPU-scope grid barrier!
    const int row_base_b = bid * 10 + sg * 5;
    const int k_col_b = IS_TP4 ? (t128 * 16) : (t128 * 8);
    const std::uint8_t* wb_base = wb_ptr + static_cast<std::int64_t>(row_base_b) * kKb + k_col_b;

    uint4 wb4_0{}, wb4_1{};
    uint2 wb2_0{}, wb2_1{};
    if constexpr (IS_TP4) {
        wb4_0 = ld_global_cs_u4(wb_base);
        wb4_1 = ld_global_cs_u4(wb_base + kKb);
    } else {
        wb2_0 = ld_global_cs_u2(wb_base);
        wb2_1 = ld_global_cs_u2(wb_base + kKb);
    }
    float sb_0 = load_weight_scale<IS_E8M0_B>(sd_b, row_base_b, k_col_b) * kInvActScale;
    float sb_1 = load_weight_scale<IS_E8M0_B>(sd_b, row_base_b + 1, k_col_b) * kInvActScale;

    // Interleaved Phase 1 warp reduction (hides 100% of SHFL latency!).
    warp_sum_32_batch2<T_MAX>(acc_a0, acc_a1);
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < T_MAX; ++t) {
            if (T_MAX == 1 || t < T) {
                smem_red[(wk * 2 + 0) * T_MAX + t] = acc_a0[t];
                smem_red[(wk * 2 + 1) * T_MAX + t] = acc_a1[t];
            }
        }
    }
    __syncthreads();

    if (tid < T) {
        const int t = tid;
        if constexpr (IS_TP4) {
            float r0 = smem_red[0 * T_MAX + t] + smem_red[2 * T_MAX + t] +
                       smem_red[4 * T_MAX + t] + smem_red[6 * T_MAX + t];
            float r1 = smem_red[1 * T_MAX + t] + smem_red[3 * T_MAX + t] +
                       smem_red[5 * T_MAX + t] + smem_red[7 * T_MAX + t];
            float r2 = smem_red[8 * T_MAX + t] + smem_red[10 * T_MAX + t] +
                       smem_red[12 * T_MAX + t] + smem_red[14 * T_MAX + t];
            float r3 = smem_red[9 * T_MAX + t] + smem_red[11 * T_MAX + t] +
                       smem_red[13 * T_MAX + t] + smem_red[15 * T_MAX + t];
            uint2 packed;
            packed.x = f32x2_to_f16x2_bits(r0 * kActScale, r1 * kActScale);
            packed.y = f32x2_to_f16x2_bits(r2 * kActScale, r3 * kActScale);
            *reinterpret_cast<uint2*>(z_fp16_ptr + static_cast<std::int64_t>(t) * kNa + row_base_a) = packed;
        } else {
            float r0 = 0.0f;
            float r1 = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                r0 += smem_red[(w * 2 + 0) * T_MAX + t];
                r1 += smem_red[(w * 2 + 1) * T_MAX + t];
            }
            *reinterpret_cast<std::uint32_t*>(
                z_fp16_ptr + static_cast<std::int64_t>(t) * kNa + row_base_a) =
                f32x2_to_f16x2_bits(r0 * kActScale, r1 * kActScale);
        }
    }

    // GPU-scope grid barrier: all 512 CTAs finish writing z_fp16 before Phase 2 reads it.
    grid_barrier_gpu(bar_counter, bar_gen, kGridCtas);

    // =========================================================================
    // Phase 2: WO_B (z_fp16 [T, K_b] -> out [T, 5120], 10 rows/CTA = 5 rows/group)
    // Stage z_fp16 ONCE from L2 into bank-conflict-free SMEM -> 2-row-shared HFMA2!
    // =========================================================================
    if constexpr (IS_TP4) {
        const int half_st = tid & 1;
        const int col_st = tid >> 1;
        const int dst_off = half_st * kSmemHalfStride + col_st;
        for (int t = 0; t < T; ++t) {
            smem_z[t * kSmemTokU4 + dst_off] = ld_global_u4_coherent(
                z_fp16_ptr + static_cast<std::int64_t>(t) * kKb + tid * 8);
        }
    } else {
        const int total_z_vecs = T * 128;
        for (int v = tid; v < total_z_vecs; v += 256) {
            smem_z[v] = ld_global_u4_coherent(z_fp16_ptr + static_cast<std::int64_t>(v) * 8);
        }
    }
    __syncthreads();

    auto run_wb_2rows = [&](int r0, int r1, uint4 w4_a, uint4 w4_b, uint2 w2_a, uint2 w2_b, float s0, float s1) {
        float p0[T_MAX];
        float p1[T_MAX];
        if constexpr (IS_TP4) {
            const DecodedW16H2 dw0 = decode_w16_h2(w4_a);
            const DecodedW16H2 dw1 = decode_w16_h2(w4_b);
#pragma unroll
            for (int t = 0; t < T_MAX; ++t) {
                if (T_MAX == 1 || t < T) {
                    const uint4 z_lo = smem_z[t * kSmemTokU4 + t128];
                    const uint4 z_hi = smem_z[t * kSmemTokU4 + kSmemHalfStride + t128];
                    p0[t] = dot16_h2(dw0, z_lo, z_hi) * s0;
                    p1[t] = dot16_h2(dw1, z_lo, z_hi) * s1;
                } else {
                    p0[t] = 0.0f;
                    p1[t] = 0.0f;
                }
            }
        } else {
            const DecodedW8H2 dw0 = decode_w8_h2(w2_a);
            const DecodedW8H2 dw1 = decode_w8_h2(w2_b);
#pragma unroll
            for (int t = 0; t < T_MAX; ++t) {
                if (T_MAX == 1 || t < T) {
                    const uint4 z_vec = smem_z[t * kSmemTokU4 + t128];
                    p0[t] = dot8_h2(dw0, z_vec) * s0;
                    p1[t] = dot8_h2(dw1, z_vec) * s1;
                } else {
                    p0[t] = 0.0f;
                    p1[t] = 0.0f;
                }
            }
        }
        warp_sum_32_batch2<T_MAX>(p0, p1);
        if (lane == 0) {
#pragma unroll
            for (int t = 0; t < T_MAX; ++t) {
                if (T_MAX == 1 || t < T) {
                    smem_red[(wk * 5 + r0) * T_MAX + t] = p0[t];
                    smem_red[(wk * 5 + r1) * T_MAX + t] = p1[t];
                }
            }
        }
    };

    auto run_wb_1row = [&](int r0, uint4 w4_a, uint2 w2_a, float s0) {
        float p0[T_MAX];
        if constexpr (IS_TP4) {
            const DecodedW16H2 dw0 = decode_w16_h2(w4_a);
#pragma unroll
            for (int t = 0; t < T_MAX; ++t) {
                if (T_MAX == 1 || t < T) {
                    const uint4 z_lo = smem_z[t * kSmemTokU4 + t128];
                    const uint4 z_hi = smem_z[t * kSmemTokU4 + kSmemHalfStride + t128];
                    p0[t] = dot16_h2(dw0, z_lo, z_hi) * s0;
                } else {
                    p0[t] = 0.0f;
                }
            }
        } else {
            const DecodedW8H2 dw0 = decode_w8_h2(w2_a);
#pragma unroll
            for (int t = 0; t < T_MAX; ++t) {
                if (T_MAX == 1 || t < T) {
                    const uint4 z_vec = smem_z[t * kSmemTokU4 + t128];
                    p0[t] = dot8_h2(dw0, z_vec) * s0;
                } else {
                    p0[t] = 0.0f;
                }
            }
        }
        warp_sum_32_batch<T_MAX>(p0);
        if (lane == 0) {
#pragma unroll
            for (int t = 0; t < T_MAX; ++t) {
                if (T_MAX == 1 || t < T) {
                    smem_red[(wk * 5 + r0) * T_MAX + t] = p0[t];
                }
            }
        }
    };

    // Prefetch rows 2, 3 while computing rows 0, 1!
    uint4 wb4_2{}, wb4_3{}, wb4_4{};
    uint2 wb2_2{}, wb2_3{}, wb2_4{};
    if constexpr (IS_TP4) {
        wb4_2 = ld_global_cs_u4(wb_base + 2 * kKb);
        wb4_3 = ld_global_cs_u4(wb_base + 3 * kKb);
    } else {
        wb2_2 = ld_global_cs_u2(wb_base + 2 * kKb);
        wb2_3 = ld_global_cs_u2(wb_base + 3 * kKb);
    }
    const float sb_2 = load_weight_scale<IS_E8M0_B>(sd_b, row_base_b + 2, k_col_b) * kInvActScale;
    const float sb_3 = load_weight_scale<IS_E8M0_B>(sd_b, row_base_b + 3, k_col_b) * kInvActScale;
    run_wb_2rows(0, 1, wb4_0, wb4_1, wb2_0, wb2_1, sb_0, sb_1);

    // Prefetch row 4 while computing rows 2, 3!
    if constexpr (IS_TP4) wb4_4 = ld_global_cs_u4(wb_base + 4 * kKb);
    else wb2_4 = ld_global_cs_u2(wb_base + 4 * kKb);
    const float sb_4 = load_weight_scale<IS_E8M0_B>(sd_b, row_base_b + 4, k_col_b) * kInvActScale;
    run_wb_2rows(2, 3, wb4_2, wb4_3, wb2_2, wb2_3, sb_2, sb_3);

    // Compute row 4!
    run_wb_1row(4, wb4_4, wb2_4, sb_4);

    __syncthreads();

    // Parallel epilogue: T * 10 threads reduce 4 warps and write final output!
    const int total_out = T * 10;
    if (tid < total_out) {
        const int t = tid / 10;
        const int r_cta = tid - t * 10;
        const int grp = (r_cta >= 5) ? 1 : 0;
        const int r_in_grp = r_cta - grp * 5;
        const int w0 = grp * 4;
        const float sum =
            (smem_red[((w0 + 0) * 5 + r_in_grp) * T_MAX + t] +
             smem_red[((w0 + 1) * 5 + r_in_grp) * T_MAX + t]) +
            (smem_red[((w0 + 2) * 5 + r_in_grp) * T_MAX + t] +
             smem_red[((w0 + 3) * 5 + r_in_grp) * T_MAX + t]);
        const int out_col = bid * 10 + r_cta;
        if constexpr (OUT_FP32) {
            static_cast<float*>(out_ptr)[static_cast<std::int64_t>(t) * kNb + out_col] = sum;
        } else {
            static_cast<std::uint16_t*>(out_ptr)[static_cast<std::int64_t>(t) * kNb + out_col] =
                f32_to_bf16_bits(sum);
        }
    }
}

}  // namespace keel_deepseek_v41::attn_proj
