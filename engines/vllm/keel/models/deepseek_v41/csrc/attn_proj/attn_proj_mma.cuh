#pragma once

#include "attn_proj_common.cuh"
#include "attn_proj_gemv.cuh"

namespace keel_deepseek_v41::attn_proj {

// ---------------------------------------------------------------------------
// Zero-Cluster, Zero-Split-K, Zero-Quant, Non-TMA mma.m16n8k16 W8A16.
//
// Architecture:
// - Swapped orientation: A = X [16 tokens, K=16], B = W^T [K=16, 8 rows].
// - Each CTA computes BN = RN * 8 output rows (RN in {1, 2}) using WK warps
// cooperating along K (K_per_iter = WK * 64 -> 2..5 loop steps, ZERO global
// Split-K writes/atomics, ZERO Hopper Clusters, ZERO TMA descriptors, ZERO
// activation quantization -> exact BF16 W8A16 precision!).
// - When RN == 2, each warp loads & transposes BF16 X ONCE and reuses it across
// both 8-row weight tiles (2x less X traffic & 2x in-flight weight MLP!).
// - For WQB+RoPE, even/odd RoPE pairs (2*tl, 2*tl+1) reside in the SAME thread,
// eliminating all cross-lane shuffles for fused GPT-J interleaved RoPE.
// - Strict PDL Iron Rules #1 & #2:
// * Step-0 streaming weight + scale prefetch issues BEFORE pdl_wait().
// * All activation X loads strictly AFTER pdl_wait() use ld_global_u4_coherent()
// with "memory" clobber (never ld.global.nc / __ldg).
// * static_assert(!PDL_TRIGGER || PDL_WAIT || IS_K5).
// ---------------------------------------------------------------------------

__device__ __forceinline__ std::uint32_t prmt_b32(
    std::uint32_t a, std::uint32_t b, std::uint32_t sel) {
    std::uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}

// 4x4 in-register transpose across 4 consecutive lanes (tl = lane_id & 3).
// Input: lane tl holds (r0, r1, r2, r3) where r_d is destined for lane d.
// Output: lane tl holds (o0, o1, o2, o3) where o_s came from lane s.
__device__ __forceinline__ void transpose4x4_u32(
    std::uint32_t r0, std::uint32_t r1, std::uint32_t r2, std::uint32_t r3,
    int tl,
    std::uint32_t& o0, std::uint32_t& o1, std::uint32_t& o2, std::uint32_t& o3) {
    const bool odd = (tl & 1) != 0;
    const std::uint32_t s1_a = __shfl_xor_sync(0xffffffffu, odd ? r0 : r1, 1);
    const std::uint32_t s1_b = __shfl_xor_sync(0xffffffffu, odd ? r2 : r3, 1);
    const std::uint32_t a0 = odd ? s1_a : r0;
    const std::uint32_t a1 = odd ? r1   : s1_a;
    const std::uint32_t b0 = odd ? s1_b : r2;
    const std::uint32_t b1 = odd ? r3   : s1_b;

    const bool hi = (tl & 2) != 0;
    const std::uint32_t s2_0 = __shfl_xor_sync(0xffffffffu, hi ? a0 : b0, 2);
    const std::uint32_t s2_1 = __shfl_xor_sync(0xffffffffu, hi ? a1 : b1, 2);
    o0 = hi ? s2_0 : a0;
    o1 = hi ? s2_1 : a1;
    o2 = hi ? b0   : s2_0;
    o3 = hi ? b1   : s2_1;
}

// Pure (non-volatile) 1-instruction exact E4M3x2 -> FP16x2 conversion (4x fewer
// ALU/F2F ops than E4M3x2 -> BF16x2!). Every BF16 activation in [6.1e-5, 65504]
// converts to FP16 with 0 ULP loss (7 mantissa bits -> 10 mantissa bits).
__device__ __forceinline__ std::uint32_t cvt_e4m3x2_to_f16x2(std::uint16_t fp8x2) {
    std::uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(fp8x2));
    return h2;
}

__device__ __forceinline__ std::uint32_t bf16x2_to_f16x2(std::uint32_t bf2) {
    const __half2 h2 = __floats2half2_rn(bf16_low_to_f32(bf2), bf16_high_to_f32(bf2));
    return *reinterpret_cast<const std::uint32_t*>(&h2);
}

__device__ __forceinline__ std::uint32_t f32x2_to_f16x2_bits(float a, float b) {
    const __half2 h2 = __floats2half2_rn(a, b);
    return *reinterpret_cast<const std::uint32_t*>(&h2);
}

// Pure (non-volatile) register-only mma.m16n8k16 FP16->FP32 so ptxas freely
// overlaps streaming weight loads with TensorCore execution.
__device__ __forceinline__ void mma_m16n8k16_f16(
    float (&d)[4],
    std::uint32_t a0, std::uint32_t a1, std::uint32_t a2, std::uint32_t a3,
    std::uint32_t b0, std::uint32_t b1) {
    asm(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Pure (non-volatile) register-only mma.m16n8k16 BF16->FP32.
__device__ __forceinline__ void mma_m16n8k16_bf16(
    float (&d)[4],
    std::uint32_t a0, std::uint32_t a1, std::uint32_t a2, std::uint32_t a3,
    std::uint32_t b0, std::uint32_t b1) {
    asm(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <
    int T_TILE,         // 8, 16, or 32
    bool IS_E8M0,
    int RN,             // 1 (BN=8) or 2 (BN=16) 8-row groups per warp
    int WK,             // K-warps per CTA (e.g. 4, 5, 8, 10, 16, 20, 32)
    bool IS_GROUPED,
    bool IS_K5,
    bool OUT_FP32,
    bool PDL_WAIT,
    bool PDL_TRIGGER,
    bool FUSE_Q_ROPE = false,
    bool BLOCK_N_GE_32 = true,
    bool USE_FP16 = false,
    bool X_IS_FP16 = false,
    bool OUT_FP16 = false>
__global__ void __launch_bounds__(WK * 32) attn_proj_mma_w8a16_kernel(
    const std::uint16_t* __restrict__ x_ptr,
    const std::uint8_t* __restrict__ w_ptr,
    ScaleDesc scale_desc,
    void* __restrict__ out0_ptr,
    void* __restrict__ out1_ptr,
    int T,
    int N,
    int K,
    int x_row_stride,
    int group_n_size,
    int q_dim,
    const void* __restrict__ positions_ptr = nullptr,
    bool pos_is_i64 = true,
    RopeCacheArg cos_sin = {},
    int head_dim = 512,
    int nope_dim = 448) {
    static_assert(T_TILE == 8 || T_TILE == 16 || T_TILE == 32);
    static_assert(RN == 1 || RN == 2);
    static_assert(WK >= 1 && WK <= 32);
    // PDL Iron Rule #2: ProgrammaticStreamSerialization=1 MUST pair PDL_TRIGGER with PDL_WAIT.
    static_assert(!PDL_TRIGGER || PDL_WAIT || IS_K5);
    static_assert(!FUSE_Q_ROPE || (!IS_K5 && !OUT_FP32 && !OUT_FP16));
    static_assert(!OUT_FP16 || (!IS_K5 && !OUT_FP32 && !FUSE_Q_ROPE));
    static_assert(!X_IS_FP16 || USE_FP16);

    constexpr int kBN = RN * 8;
    constexpr int kKStepStride = WK * 64;
    constexpr int kAccElems = (T_TILE == 8) ? 2 : ((T_TILE == 16) ? 4 : 8);

    const int tid = static_cast<int>(threadIdx.x);
    const int wk = tid >> 5;
    const int lane_id = tid & 31;
    const int g = lane_id >> 2;   // 0..7 (weight row in 8-row group; token in 8-token half)
    const int tl = lane_id & 3;   // 0..3 (4 lanes per row; output col pair 2*tl, 2*tl+1)

    const int row_base = static_cast<int>(blockIdx.x) * kBN;
    const int k_start = wk * 64;

    const int group_id = IS_GROUPED ? (row_base / group_n_size) : 0;
    const int x_group_offset = IS_GROUPED ? (group_id * K) : 0;

    // Issue step-0 streaming weight + scale prefetch BEFORE pdl_wait()!
    const std::uint8_t* w_base[RN];
    int out_row_e[RN];
    uint4 w_cur[RN];
    float ws0_e[RN], ws1_e[RN];
    float ws0_o[BLOCK_N_GE_32 ? 1 : RN], ws1_o[BLOCK_N_GE_32 ? 1 : RN];
#pragma unroll
    for (int r = 0; r < RN; ++r) {
        const int r_base = row_base + r * 8;
        w_base[r] = w_ptr + static_cast<std::int64_t>(r_base + g) * K + k_start + tl * 16;
        out_row_e[r] = r_base + 2 * tl;
        w_cur[r] = ld_global_cs_u4(w_base[r]);
        ws0_e[r] = load_weight_scale<IS_E8M0>(scale_desc, out_row_e[r], k_start);
        ws1_e[r] = load_weight_scale<IS_E8M0>(scale_desc, out_row_e[r], k_start + 32);
        if constexpr (!BLOCK_N_GE_32) {
            ws0_o[r] = load_weight_scale<IS_E8M0>(scale_desc, out_row_e[r] + 1, k_start);
            ws1_o[r] = load_weight_scale<IS_E8M0>(scale_desc, out_row_e[r] + 1, k_start + 32);
        }
    }

    if constexpr (PDL_WAIT) {
        pdl_wait();
    }

    float acc[RN][kAccElems];
#pragma unroll
    for (int r = 0; r < RN; ++r) {
#pragma unroll
        for (int e = 0; e < kAccElems; ++e) {
            acc[r][e] = 0.0f;
        }
    }

    auto cvt_x_u4 = [](uint4 v) -> uint4 {
        if constexpr (!USE_FP16 || X_IS_FP16) {
            return v;
        } else {
            return make_uint4(
                bf16x2_to_f16x2(v.x), bf16x2_to_f16x2(v.y),
                bf16x2_to_f16x2(v.z), bf16x2_to_f16x2(v.w));
        }
    };

    auto run_mma_k16 = [](
        float (&d)[4],
        std::uint32_t a0, std::uint32_t a1, std::uint32_t a2, std::uint32_t a3,
        std::uint32_t q_packed) {
        if constexpr (USE_FP16) {
            mma_m16n8k16_f16(
                d, a0, a1, a2, a3,
                cvt_e4m3x2_to_f16x2(static_cast<std::uint16_t>(q_packed)),
                cvt_e4m3x2_to_f16x2(static_cast<std::uint16_t>(q_packed >> 16)));
        } else {
            mma_m16n8k16_bf16(
                d, a0, a1, a2, a3,
                cvt_e4m3x2_to_bf16x2(static_cast<std::uint16_t>(q_packed)),
                cvt_e4m3x2_to_bf16x2(static_cast<std::uint16_t>(q_packed >> 16)));
        }
    };

    const std::uint16_t* x_grp_base = x_ptr + x_group_offset + k_start + tl * 8;
    const int k_steps = K / kKStepStride;

    for (int step = 0; step < k_steps; ++step) {
        const int k_off = step * kKStepStride;

        uint4 x0_lo = make_uint4(0u, 0u, 0u, 0u);
        uint4 x1_lo = make_uint4(0u, 0u, 0u, 0u);
        if (g < T) {
            const std::uint16_t* xp = x_grp_base + static_cast<std::int64_t>(g) * x_row_stride + k_off;
            x0_lo = cvt_x_u4(PDL_WAIT ? ld_global_u4_coherent(xp) : __ldg(reinterpret_cast<const uint4*>(xp)));
            x1_lo = cvt_x_u4(PDL_WAIT ? ld_global_u4_coherent(xp + 32) : __ldg(reinterpret_cast<const uint4*>(xp + 32)));
        }
        std::uint32_t a0_s0, a2_s0, a0_s1, a2_s1, a0_s2, a2_s2, a0_s3, a2_s3;
        transpose4x4_u32(x0_lo.x, x0_lo.y, x0_lo.z, x0_lo.w, tl, a0_s0, a2_s0, a0_s1, a2_s1);
        transpose4x4_u32(x1_lo.x, x1_lo.y, x1_lo.z, x1_lo.w, tl, a0_s2, a2_s2, a0_s3, a2_s3);

        std::uint32_t a1_s0 = 0u, a3_s0 = 0u, a1_s1 = 0u, a3_s1 = 0u;
        std::uint32_t a1_s2 = 0u, a3_s2 = 0u, a1_s3 = 0u, a3_s3 = 0u;
        if constexpr (T_TILE >= 16) {
            uint4 x0_hi = make_uint4(0u, 0u, 0u, 0u);
            uint4 x1_hi = make_uint4(0u, 0u, 0u, 0u);
            if (g + 8 < T) {
                const std::uint16_t* xp = x_grp_base + static_cast<std::int64_t>(g + 8) * x_row_stride + k_off;
                x0_hi = cvt_x_u4(PDL_WAIT ? ld_global_u4_coherent(xp) : __ldg(reinterpret_cast<const uint4*>(xp)));
                x1_hi = cvt_x_u4(PDL_WAIT ? ld_global_u4_coherent(xp + 32) : __ldg(reinterpret_cast<const uint4*>(xp + 32)));
            }
            transpose4x4_u32(x0_hi.x, x0_hi.y, x0_hi.z, x0_hi.w, tl, a1_s0, a3_s0, a1_s1, a3_s1);
            transpose4x4_u32(x1_hi.x, x1_hi.y, x1_hi.z, x1_hi.w, tl, a1_s2, a3_s2, a1_s3, a3_s3);
        }

        uint4 w_nxt[RN];
        float ws0_e_nxt[RN], ws1_e_nxt[RN];
        float ws0_o_nxt[BLOCK_N_GE_32 ? 1 : RN], ws1_o_nxt[BLOCK_N_GE_32 ? 1 : RN];
        if (step + 1 < k_steps) {
            const int next_delta = (step + 1) * kKStepStride;
#pragma unroll
            for (int r = 0; r < RN; ++r) {
                w_nxt[r] = ld_global_cs_u4(w_base[r] + next_delta);
                ws0_e_nxt[r] = load_weight_scale<IS_E8M0>(scale_desc, out_row_e[r], k_start + next_delta);
                ws1_e_nxt[r] = load_weight_scale<IS_E8M0>(scale_desc, out_row_e[r], k_start + next_delta + 32);
                if constexpr (!BLOCK_N_GE_32) {
                    ws0_o_nxt[r] = load_weight_scale<IS_E8M0>(scale_desc, out_row_e[r] + 1, k_start + next_delta);
                    ws1_o_nxt[r] = load_weight_scale<IS_E8M0>(scale_desc, out_row_e[r] + 1, k_start + next_delta + 32);
                }
            }
        }

        std::uint32_t q0_arr[RN], q1_arr[RN], q2_arr[RN], q3_arr[RN];
#pragma unroll
        for (int r = 0; r < RN; ++r) {
            const std::uint32_t p0 = prmt_b32(w_cur[r].x, w_cur[r].z, 0x5410u);
            const std::uint32_t p1 = prmt_b32(w_cur[r].x, w_cur[r].z, 0x7632u);
            const std::uint32_t p2 = prmt_b32(w_cur[r].y, w_cur[r].w, 0x5410u);
            const std::uint32_t p3 = prmt_b32(w_cur[r].y, w_cur[r].w, 0x7632u);
            std::uint32_t q0, q1, q2, q3;
            transpose4x4_u32(p0, p1, p2, p3, tl, q0, q1, q2, q3);
            if constexpr (T_TILE == 32) {
                q0_arr[r] = q0; q1_arr[r] = q1; q2_arr[r] = q2; q3_arr[r] = q3;
            }

            const float s0_o = BLOCK_N_GE_32 ? ws0_e[r] : ws0_o[BLOCK_N_GE_32 ? 0 : r];
            float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            run_mma_k16(d0, a0_s0, a1_s0, a2_s0, a3_s0, q0);
            run_mma_k16(d0, a0_s1, a1_s1, a2_s1, a3_s1, q1);
            acc[r][0] = fmaf(d0[0], ws0_e[r], acc[r][0]);
            acc[r][1] = fmaf(d0[1], s0_o, acc[r][1]);
            if constexpr (T_TILE >= 16) {
                acc[r][2] = fmaf(d0[2], ws0_e[r], acc[r][2]);
                acc[r][3] = fmaf(d0[3], s0_o, acc[r][3]);
            }

            const float s1_o = BLOCK_N_GE_32 ? ws1_e[r] : ws1_o[BLOCK_N_GE_32 ? 0 : r];
            float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            run_mma_k16(d1, a0_s2, a1_s2, a2_s2, a3_s2, q2);
            run_mma_k16(d1, a0_s3, a1_s3, a2_s3, a3_s3, q3);
            acc[r][0] = fmaf(d1[0], ws1_e[r], acc[r][0]);
            acc[r][1] = fmaf(d1[1], s1_o, acc[r][1]);
            if constexpr (T_TILE >= 16) {
                acc[r][2] = fmaf(d1[2], ws1_e[r], acc[r][2]);
                acc[r][3] = fmaf(d1[3], s1_o, acc[r][3]);
            }
        }

        if constexpr (T_TILE == 32) {
            uint4 x0_lo2 = make_uint4(0u, 0u, 0u, 0u);
            uint4 x1_lo2 = make_uint4(0u, 0u, 0u, 0u);
            if (g + 16 < T) {
                const std::uint16_t* xp = x_grp_base + static_cast<std::int64_t>(g + 16) * x_row_stride + k_off;
                x0_lo2 = cvt_x_u4(PDL_WAIT ? ld_global_u4_coherent(xp) : __ldg(reinterpret_cast<const uint4*>(xp)));
                x1_lo2 = cvt_x_u4(PDL_WAIT ? ld_global_u4_coherent(xp + 32) : __ldg(reinterpret_cast<const uint4*>(xp + 32)));
            }
            transpose4x4_u32(x0_lo2.x, x0_lo2.y, x0_lo2.z, x0_lo2.w, tl, a0_s0, a2_s0, a0_s1, a2_s1);
            transpose4x4_u32(x1_lo2.x, x1_lo2.y, x1_lo2.z, x1_lo2.w, tl, a0_s2, a2_s2, a0_s3, a2_s3);

            uint4 x0_hi2 = make_uint4(0u, 0u, 0u, 0u);
            uint4 x1_hi2 = make_uint4(0u, 0u, 0u, 0u);
            if (g + 24 < T) {
                const std::uint16_t* xp = x_grp_base + static_cast<std::int64_t>(g + 24) * x_row_stride + k_off;
                x0_hi2 = cvt_x_u4(PDL_WAIT ? ld_global_u4_coherent(xp) : __ldg(reinterpret_cast<const uint4*>(xp)));
                x1_hi2 = cvt_x_u4(PDL_WAIT ? ld_global_u4_coherent(xp + 32) : __ldg(reinterpret_cast<const uint4*>(xp + 32)));
            }
            transpose4x4_u32(x0_hi2.x, x0_hi2.y, x0_hi2.z, x0_hi2.w, tl, a1_s0, a3_s0, a1_s1, a3_s1);
            transpose4x4_u32(x1_hi2.x, x1_hi2.y, x1_hi2.z, x1_hi2.w, tl, a1_s2, a3_s2, a1_s3, a3_s3);

#pragma unroll
            for (int r = 0; r < RN; ++r) {
                const float s0_o = BLOCK_N_GE_32 ? ws0_e[r] : ws0_o[BLOCK_N_GE_32 ? 0 : r];
                float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                run_mma_k16(d0, a0_s0, a1_s0, a2_s0, a3_s0, q0_arr[r]);
                run_mma_k16(d0, a0_s1, a1_s1, a2_s1, a3_s1, q1_arr[r]);
                acc[r][4] = fmaf(d0[0], ws0_e[r], acc[r][4]);
                acc[r][5] = fmaf(d0[1], s0_o, acc[r][5]);
                acc[r][6] = fmaf(d0[2], ws0_e[r], acc[r][6]);
                acc[r][7] = fmaf(d0[3], s0_o, acc[r][7]);

                const float s1_o = BLOCK_N_GE_32 ? ws1_e[r] : ws1_o[BLOCK_N_GE_32 ? 0 : r];
                float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                run_mma_k16(d1, a0_s2, a1_s2, a2_s2, a3_s2, q2_arr[r]);
                run_mma_k16(d1, a0_s3, a1_s3, a2_s3, a3_s3, q3_arr[r]);
                acc[r][4] = fmaf(d1[0], ws1_e[r], acc[r][4]);
                acc[r][5] = fmaf(d1[1], s1_o, acc[r][5]);
                acc[r][6] = fmaf(d1[2], ws1_e[r], acc[r][6]);
                acc[r][7] = fmaf(d1[3], s1_o, acc[r][7]);
            }
        }

#pragma unroll
        for (int r = 0; r < RN; ++r) {
            w_cur[r] = w_nxt[r];
            ws0_e[r] = ws0_e_nxt[r];
            ws1_e[r] = ws1_e_nxt[r];
            if constexpr (!BLOCK_N_GE_32) {
                ws0_o[r] = ws0_o_nxt[r];
                ws1_o[r] = ws1_o_nxt[r];
            }
        }
    }

    // Coalesced direct register-to-global epilogue (even/odd pair in same thread!).
    auto store_pair = [&](int r_idx, int tok, float v0, float v1) {
        const int r_base = row_base + r_idx * 8;
        const int col_e = r_base + 2 * tl;
        if constexpr (FUSE_Q_ROPE) {
            std::uint16_t* out_bf16 = static_cast<std::uint16_t*>(out0_ptr);
            const int in_head = r_base & (head_dim - 1);
            if (in_head >= nope_dim) {
                const int rope_half = (head_dim - nope_dim) >> 1;
                const int p_idx = ((in_head - nope_dim) >> 1) + tl;
                const std::int64_t pos = pos_is_i64
                    ? __ldg(static_cast<const std::int64_t*>(positions_ptr) + tok)
                    : static_cast<std::int64_t>(__ldg(static_cast<const std::int32_t*>(positions_ptr) + tok));
                if (pos >= 0 && pos < cos_sin.rows) {
                    const float* cs = cos_sin.ptr + pos * (rope_half * 2);
                    const float c_val = __ldg(cs + p_idx);
                    const float s_val = __ldg(cs + rope_half + p_idx);
                    const float ev = bf16_bits_to_f32(f32_to_bf16_bits(v0));
                    const float od = bf16_bits_to_f32(f32_to_bf16_bits(v1));
                    *reinterpret_cast<std::uint32_t*>(
                        out_bf16 + static_cast<std::int64_t>(tok) * N + col_e) =
                        f32x2_to_bf16x2_bits(ev * c_val - od * s_val, od * c_val + ev * s_val);
                } else {
                    *reinterpret_cast<std::uint32_t*>(
                        out_bf16 + static_cast<std::int64_t>(tok) * N + col_e) = 0u;
                }
            } else {
                *reinterpret_cast<std::uint32_t*>(
                    out_bf16 + static_cast<std::int64_t>(tok) * N + col_e) =
                    f32x2_to_bf16x2_bits(v0, v1);
            }
        } else if constexpr (OUT_FP32) {
            float* out_f32 = static_cast<float*>(out0_ptr);
            *reinterpret_cast<float2*>(
                out_f32 + static_cast<std::int64_t>(tok) * N + col_e) = make_float2(v0, v1);
        } else if constexpr (IS_K5) {
            const bool is_q = (r_base < q_dim);
            std::uint16_t* dst_base = static_cast<std::uint16_t*>(is_q ? out0_ptr : out1_ptr);
            const int out_stride = is_q ? q_dim : (N - q_dim);
            const int out_col = is_q ? col_e : (col_e - q_dim);
            *reinterpret_cast<std::uint32_t*>(
                dst_base + static_cast<std::int64_t>(tok) * out_stride + out_col) =
                f32x2_to_bf16x2_bits(v0, v1);
        } else if constexpr (OUT_FP16) {
            std::uint16_t* out_f16 = static_cast<std::uint16_t*>(out0_ptr);
            *reinterpret_cast<std::uint32_t*>(
                out_f16 + static_cast<std::int64_t>(tok) * N + col_e) =
                f32x2_to_f16x2_bits(v0, v1);
        } else {
            std::uint16_t* out_bf16 = static_cast<std::uint16_t*>(out0_ptr);
            *reinterpret_cast<std::uint32_t*>(
                out_bf16 + static_cast<std::int64_t>(tok) * N + col_e) =
                f32x2_to_bf16x2_bits(v0, v1);
        }
    };

    if constexpr (WK > 1) {
        if constexpr (PDL_TRIGGER) {
            pdl_trigger();
        }
        __shared__ float smem_red[WK * T_TILE * kBN];
        const int base_off = wk * (T_TILE * kBN);
#pragma unroll
        for (int r = 0; r < RN; ++r) {
            if (g < T) {
                smem_red[base_off + g * kBN + r * 8 + 2 * tl] = acc[r][0];
                smem_red[base_off + g * kBN + r * 8 + 2 * tl + 1] = acc[r][1];
            }
            if constexpr (T_TILE >= 16) {
                if (g + 8 < T) {
                    smem_red[base_off + (g + 8) * kBN + r * 8 + 2 * tl] = acc[r][2];
                    smem_red[base_off + (g + 8) * kBN + r * 8 + 2 * tl + 1] = acc[r][3];
                }
            }
            if constexpr (T_TILE == 32) {
                if (g + 16 < T) {
                    smem_red[base_off + (g + 16) * kBN + r * 8 + 2 * tl] = acc[r][4];
                    smem_red[base_off + (g + 16) * kBN + r * 8 + 2 * tl + 1] = acc[r][5];
                }
                if (g + 24 < T) {
                    smem_red[base_off + (g + 24) * kBN + r * 8 + 2 * tl] = acc[r][6];
                    smem_red[base_off + (g + 24) * kBN + r * 8 + 2 * tl + 1] = acc[r][7];
                }
            }
        }
        __syncthreads();
        if (wk >= RN) {
            return;
        }
        const int r = wk;
        auto reduce_tok = [&](int tok) {
            if (tok < T) {
                float s0 = smem_red[tok * kBN + r * 8 + 2 * tl];
                float s1 = smem_red[tok * kBN + r * 8 + 2 * tl + 1];
#pragma unroll
                for (int k = 1; k < WK; ++k) {
                    const int idx = k * (T_TILE * kBN) + tok * kBN + r * 8 + 2 * tl;
                    s0 += smem_red[idx];
                    s1 += smem_red[idx + 1];
                }
                store_pair(r, tok, s0, s1);
            }
        };
        reduce_tok(g);
        if constexpr (T_TILE >= 16) reduce_tok(g + 8);
        if constexpr (T_TILE == 32) {
            reduce_tok(g + 16);
            reduce_tok(g + 24);
        }
    } else {
        if constexpr (PDL_TRIGGER) {
            pdl_trigger();
        }
#pragma unroll
        for (int r = 0; r < RN; ++r) {
            if (g < T) store_pair(r, g, acc[r][0], acc[r][1]);
            if constexpr (T_TILE >= 16) {
                if (g + 8 < T) store_pair(r, g + 8, acc[r][2], acc[r][3]);
            }
            if constexpr (T_TILE == 32) {
                if (g + 16 < T) store_pair(r, g + 16, acc[r][4], acc[r][5]);
                if (g + 24 < T) store_pair(r, g + 24, acc[r][6], acc[r][7]);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 128B Cache-Line-Coalesced Zero-Cluster mma.m16n8k16 W8A16:
// - Each warp loads 8 rows x 128 consecutive FP8 bytes (8 full 128B cache lines!)
// via 2 x ld.global.cs.v4 (r4 = lane >> 3, c8 = lane & 7 -> 8 lanes x 16B = 128B/row).
// - A single 4-word XOR-4 warp exchange maps (w_lo, w_hi) into (w_k0, w_k64) for
// exact (g, tl) MMA lanes with ZERO SMEM in the K-loop.
// - K_STEP = 128/warp needs HALF the threads/CTA (256-512t instead of 1024t),
// unlocking full PDL overlap with downstream kernels AND zero side-stream stalls!
// ---------------------------------------------------------------------------
__device__ __forceinline__ void exchange_128b_to_k0_k64(
    uint4 w_lo, uint4 w_hi, bool g_odd, uint4& w_k0, uint4& w_k64) {
    const uint4 send = g_odd ? w_lo : w_hi;
    uint4 recv;
    recv.x = __shfl_xor_sync(0xffffffffu, send.x, 4);
    recv.y = __shfl_xor_sync(0xffffffffu, send.y, 4);
    recv.z = __shfl_xor_sync(0xffffffffu, send.z, 4);
    recv.w = __shfl_xor_sync(0xffffffffu, send.w, 4);
    w_k0 = g_odd ? recv : w_lo;
    w_k64 = g_odd ? w_hi : recv;
}

// Packed 4-scale descriptor for a 128-K chunk [k128 .. k128+127].
// Keeps UE8M0 in a single 32-bit register across software-pipelined loads.
template <bool IS_E8M0>
struct RawScale4 {
    float s0, s1, s2, s3;
};

template <>
struct RawScale4<true> {
    std::uint32_t packed;
};

template <bool IS_E8M0>
__device__ __forceinline__ RawScale4<IS_E8M0> load_raw_scale4_128k(
    const ScaleDesc& sd, int row, int k128) {
    const int r_idx = row >> sd.bn_shift;
    if constexpr (IS_E8M0) {
        if (sd.bk_shift == 5) {
            const int idx = r_idx * sd.stride_n + (k128 >> 5);
            const std::uint32_t p = __ldg(
                reinterpret_cast<const std::uint32_t*>(
                    static_cast<const std::uint8_t*>(sd.ptr) + idx));
            return {p};
        } else {
            const int idx = r_idx * sd.stride_n + (k128 >> 7);
            const std::uint32_t b = __ldg(static_cast<const std::uint8_t*>(sd.ptr) + idx);
            return {b | (b << 8) | (b << 16) | (b << 24)};
        }
    } else {
        if (sd.is_transposed_k128) {
            const int idx = (k128 >> 7) * sd.stride_n + (row >> 5);
            const float s = __ldg(static_cast<const float*>(sd.ptr) + idx);
            return {s, s, s, s};
        } else if (sd.bk_shift == 7) {
            const int idx = r_idx * sd.stride_n + (k128 >> 7);
            const float s = __ldg(static_cast<const float*>(sd.ptr) + idx);
            return {s, s, s, s};
        } else {
            const int idx = r_idx * sd.stride_n + (k128 >> 5);
            const float4 v = __ldg(
                reinterpret_cast<const float4*>(
                    static_cast<const float*>(sd.ptr) + idx));
            return {v.x, v.y, v.z, v.w};
        }
    }
}

template <bool IS_E8M0>
__device__ __forceinline__ float get_raw_scale4(const RawScale4<IS_E8M0>& sc, int sub_idx) {
    if constexpr (IS_E8M0) {
        return decode_e8m0(static_cast<std::uint8_t>((sc.packed >> (sub_idx * 8)) & 0xffu));
    } else {
        return (sub_idx == 0) ? sc.s0 : ((sub_idx == 1) ? sc.s1 : ((sub_idx == 2) ? sc.s2 : sc.s3));
    }
}

template <
    int T_TILE,         // 8, 16, or 32
    bool IS_E8M0,
    int RN,             // 1 (BN=8) or 2 (BN=16)
    int WK,             // K-warps per CTA (K_per_iter = WK * 128)
    bool IS_GROUPED,
    bool IS_K5,
    bool OUT_FP32,
    bool PDL_WAIT,
    bool PDL_TRIGGER,
    bool FUSE_Q_ROPE = false,
    bool BLOCK_N_GE_32 = true,
    bool FUSE_K5_NORM = false,
    bool USE_FP16 = false,
    bool X_IS_FP16 = false,
    bool OUT_FP16 = false>
__global__ void __launch_bounds__(
    WK * 32,
    (RN == 1 && T_TILE <= 16) ? ((WK <= 5) ? 6 : ((WK <= 8) ? 4 : ((WK <= 16) ? 2 : 1))) : 1)
attn_proj_mma128b_w8a16_kernel(
    const std::uint16_t* __restrict__ x_ptr,
    const std::uint8_t* __restrict__ w_ptr,
    ScaleDesc scale_desc,
    void* __restrict__ out0_ptr,
    void* __restrict__ out1_ptr,
    int T,
    int N,
    int K,
    int x_row_stride,
    int group_n_size,
    int q_dim,
    const void* __restrict__ positions_ptr = nullptr,
    bool pos_is_i64 = true,
    RopeCacheArg cos_sin = {},
    int head_dim = 512,
    int nope_dim = 448,
    ScratchPtrs k5_scratch = {},
    const std::uint16_t* __restrict__ q_norm_w = nullptr,
    const std::uint16_t* __restrict__ kv_norm_w = nullptr,
    float rms_eps = 0.0f) {
    static_assert(T_TILE == 8 || T_TILE == 16 || T_TILE == 32);
    static_assert(RN == 1 || RN == 2);
    static_assert(WK >= 1 && WK <= 32);
    static_assert(!PDL_TRIGGER || PDL_WAIT || IS_K5);
    static_assert(!FUSE_Q_ROPE || (!IS_K5 && !OUT_FP32 && !OUT_FP16));
    static_assert(!FUSE_K5_NORM || (IS_K5 && !OUT_FP32 && !OUT_FP16));
    static_assert(!OUT_FP16 || (!IS_K5 && !OUT_FP32 && !FUSE_Q_ROPE));
    static_assert(!X_IS_FP16 || USE_FP16);

    constexpr int kBN = RN * 8;
    constexpr int kKStepStride = WK * 128;
    constexpr int kAccElems = (T_TILE == 8) ? 2 : ((T_TILE == 16) ? 4 : 8);

    const int tid = static_cast<int>(threadIdx.x);
    const int wk = tid >> 5;
    const int lane_id = tid & 31;
    const int g = lane_id >> 2;
    const int tl = lane_id & 3;
    const int r4 = lane_id >> 3;     // 0..3 -> 4 even/odd row pairs
    const int c8 = lane_id & 7;      // 0..7 -> 8 lanes x 16B = 128B cache line!
    const bool g_odd = (g & 1) != 0;

    const int row_base = static_cast<int>(blockIdx.x) * kBN;
    const int k_start = wk * 128;

    const int group_id = IS_GROUPED ? (row_base / group_n_size) : 0;
    const int x_group_offset = IS_GROUPED ? (group_id * K) : 0;
    const int k_steps = K / kKStepStride;

    // Issue step-0 128B-coalesced streaming weight + packed RawScale4 prefetch
    // BEFORE pdl_wait() to hide upstream tail latency!
    const std::uint8_t* w_base_lo[RN];
    const std::uint8_t* w_base_hi[RN];
    int out_row_e[RN];
    uint4 w_lo_cur[RN], w_hi_cur[RN];
    RawScale4<IS_E8M0> sc_e_cur[RN];
    RawScale4<IS_E8M0> sc_o_cur[BLOCK_N_GE_32 ? 1 : RN];

#pragma unroll
    for (int r = 0; r < RN; ++r) {
        const int r_base = row_base + r * 8;
        w_base_lo[r] = w_ptr + static_cast<std::int64_t>(r_base + 2 * r4) * K + k_start + c8 * 16;
        w_base_hi[r] = w_ptr + static_cast<std::int64_t>(r_base + 2 * r4 + 1) * K + k_start + c8 * 16;
        out_row_e[r] = r_base + 2 * tl;
        w_lo_cur[r] = ld_global_cs_u4(w_base_lo[r]);
        w_hi_cur[r] = ld_global_cs_u4(w_base_hi[r]);
        sc_e_cur[r] = load_raw_scale4_128k<IS_E8M0>(scale_desc, out_row_e[r], k_start);
        if constexpr (!BLOCK_N_GE_32) {
            sc_o_cur[r] = load_raw_scale4_128k<IS_E8M0>(scale_desc, out_row_e[r] + 1, k_start);
        }
    }

    if constexpr (PDL_WAIT) {
        pdl_wait();
    }

    float acc[RN][kAccElems];
#pragma unroll
    for (int r = 0; r < RN; ++r) {
#pragma unroll
        for (int e = 0; e < kAccElems; ++e) {
            acc[r][e] = 0.0f;
        }
    }

    const std::uint16_t* x_grp_base = x_ptr + x_group_offset + tl * 8;

    auto cvt_x_u4 = [](uint4 v) -> uint4 {
        if constexpr (!USE_FP16 || X_IS_FP16) {
            return v;
        } else {
            return make_uint4(
                bf16x2_to_f16x2(v.x), bf16x2_to_f16x2(v.y),
                bf16x2_to_f16x2(v.z), bf16x2_to_f16x2(v.w));
        }
    };

    auto run_mma_k16 = [](
        float (&d)[4],
        std::uint32_t a0, std::uint32_t a1, std::uint32_t a2, std::uint32_t a3,
        std::uint32_t q_packed) {
        if constexpr (USE_FP16) {
            mma_m16n8k16_f16(
                d, a0, a1, a2, a3,
                cvt_e4m3x2_to_f16x2(static_cast<std::uint16_t>(q_packed)),
                cvt_e4m3x2_to_f16x2(static_cast<std::uint16_t>(q_packed >> 16)));
        } else {
            mma_m16n8k16_bf16(
                d, a0, a1, a2, a3,
                cvt_e4m3x2_to_bf16x2(static_cast<std::uint16_t>(q_packed)),
                cvt_e4m3x2_to_bf16x2(static_cast<std::uint16_t>(q_packed >> 16)));
        }
    };

    // 64-K MMA stage:
    // - USE_FP16=true + X_IS_FP16=true (WO_B): ZERO X conversion + 1-inst E4M3->FP16!
    // - USE_FP16=false (K5, WQB, WO_A): ZERO X conversion + native BF16 MMA!
    // - T_TILE == 32: processes tok 0..15 then tok 16..31 reusing unpacked weights!
    auto mma_sub64 = [&](
        int k_sub,
        const uint4 (&w64)[RN],
        const RawScale4<IS_E8M0> (&sc_e)[RN],
        const RawScale4<IS_E8M0> (&sc_o)[BLOCK_N_GE_32 ? 1 : RN],
        int sc_base) {
        uint4 x0_lo = make_uint4(0u, 0u, 0u, 0u);
        uint4 x1_lo = make_uint4(0u, 0u, 0u, 0u);
        if (g < T) {
            const std::uint16_t* xp = x_grp_base + static_cast<std::int64_t>(g) * x_row_stride + k_sub;
            x0_lo = cvt_x_u4(PDL_WAIT ? ld_global_u4_coherent(xp) : __ldg(reinterpret_cast<const uint4*>(xp)));
            x1_lo = cvt_x_u4(PDL_WAIT ? ld_global_u4_coherent(xp + 32) : __ldg(reinterpret_cast<const uint4*>(xp + 32)));
        }
        std::uint32_t a0_s0, a2_s0, a0_s1, a2_s1, a0_s2, a2_s2, a0_s3, a2_s3;
        transpose4x4_u32(x0_lo.x, x0_lo.y, x0_lo.z, x0_lo.w, tl, a0_s0, a2_s0, a0_s1, a2_s1);
        transpose4x4_u32(x1_lo.x, x1_lo.y, x1_lo.z, x1_lo.w, tl, a0_s2, a2_s2, a0_s3, a2_s3);

        std::uint32_t a1_s0 = 0u, a3_s0 = 0u, a1_s1 = 0u, a3_s1 = 0u;
        std::uint32_t a1_s2 = 0u, a3_s2 = 0u, a1_s3 = 0u, a3_s3 = 0u;
        if constexpr (T_TILE >= 16) {
            uint4 x0_hi = make_uint4(0u, 0u, 0u, 0u);
            uint4 x1_hi = make_uint4(0u, 0u, 0u, 0u);
            if (g + 8 < T) {
                const std::uint16_t* xp = x_grp_base + static_cast<std::int64_t>(g + 8) * x_row_stride + k_sub;
                x0_hi = cvt_x_u4(PDL_WAIT ? ld_global_u4_coherent(xp) : __ldg(reinterpret_cast<const uint4*>(xp)));
                x1_hi = cvt_x_u4(PDL_WAIT ? ld_global_u4_coherent(xp + 32) : __ldg(reinterpret_cast<const uint4*>(xp + 32)));
            }
            transpose4x4_u32(x0_hi.x, x0_hi.y, x0_hi.z, x0_hi.w, tl, a1_s0, a3_s0, a1_s1, a3_s1);
            transpose4x4_u32(x1_hi.x, x1_hi.y, x1_hi.z, x1_hi.w, tl, a1_s2, a3_s2, a1_s3, a3_s3);
        }

        std::uint32_t q0_arr[RN], q1_arr[RN], q2_arr[RN], q3_arr[RN];
#pragma unroll
        for (int r = 0; r < RN; ++r) {
            const float ws0_e = get_raw_scale4<IS_E8M0>(sc_e[r], sc_base);
            const float ws0_o = BLOCK_N_GE_32 ? ws0_e : get_raw_scale4<IS_E8M0>(sc_o[BLOCK_N_GE_32 ? 0 : r], sc_base);
            const float ws1_e = get_raw_scale4<IS_E8M0>(sc_e[r], sc_base + 1);
            const float ws1_o = BLOCK_N_GE_32 ? ws1_e : get_raw_scale4<IS_E8M0>(sc_o[BLOCK_N_GE_32 ? 0 : r], sc_base + 1);

            const std::uint32_t p0 = prmt_b32(w64[r].x, w64[r].z, 0x5410u);
            const std::uint32_t p1 = prmt_b32(w64[r].x, w64[r].z, 0x7632u);
            const std::uint32_t p2 = prmt_b32(w64[r].y, w64[r].w, 0x5410u);
            const std::uint32_t p3 = prmt_b32(w64[r].y, w64[r].w, 0x7632u);
            std::uint32_t q0, q1, q2, q3;
            transpose4x4_u32(p0, p1, p2, p3, tl, q0, q1, q2, q3);
            if constexpr (T_TILE == 32) {
                q0_arr[r] = q0; q1_arr[r] = q1; q2_arr[r] = q2; q3_arr[r] = q3;
            }

            float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            run_mma_k16(d0, a0_s0, a1_s0, a2_s0, a3_s0, q0);
            run_mma_k16(d0, a0_s1, a1_s1, a2_s1, a3_s1, q1);
            acc[r][0] = fmaf(d0[0], ws0_e, acc[r][0]);
            acc[r][1] = fmaf(d0[1], ws0_o, acc[r][1]);
            if constexpr (T_TILE >= 16) {
                acc[r][2] = fmaf(d0[2], ws0_e, acc[r][2]);
                acc[r][3] = fmaf(d0[3], ws0_o, acc[r][3]);
            }

            float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            run_mma_k16(d1, a0_s2, a1_s2, a2_s2, a3_s2, q2);
            run_mma_k16(d1, a0_s3, a1_s3, a2_s3, a3_s3, q3);
            acc[r][0] = fmaf(d1[0], ws1_e, acc[r][0]);
            acc[r][1] = fmaf(d1[1], ws1_o, acc[r][1]);
            if constexpr (T_TILE >= 16) {
                acc[r][2] = fmaf(d1[2], ws1_e, acc[r][2]);
                acc[r][3] = fmaf(d1[3], ws1_o, acc[r][3]);
            }
        }

        if constexpr (T_TILE == 32) {
            uint4 x0_lo2 = make_uint4(0u, 0u, 0u, 0u);
            uint4 x1_lo2 = make_uint4(0u, 0u, 0u, 0u);
            if (g + 16 < T) {
                const std::uint16_t* xp = x_grp_base + static_cast<std::int64_t>(g + 16) * x_row_stride + k_sub;
                x0_lo2 = cvt_x_u4(PDL_WAIT ? ld_global_u4_coherent(xp) : __ldg(reinterpret_cast<const uint4*>(xp)));
                x1_lo2 = cvt_x_u4(PDL_WAIT ? ld_global_u4_coherent(xp + 32) : __ldg(reinterpret_cast<const uint4*>(xp + 32)));
            }
            transpose4x4_u32(x0_lo2.x, x0_lo2.y, x0_lo2.z, x0_lo2.w, tl, a0_s0, a2_s0, a0_s1, a2_s1);
            transpose4x4_u32(x1_lo2.x, x1_lo2.y, x1_lo2.z, x1_lo2.w, tl, a0_s2, a2_s2, a0_s3, a2_s3);

            uint4 x0_hi2 = make_uint4(0u, 0u, 0u, 0u);
            uint4 x1_hi2 = make_uint4(0u, 0u, 0u, 0u);
            if (g + 24 < T) {
                const std::uint16_t* xp = x_grp_base + static_cast<std::int64_t>(g + 24) * x_row_stride + k_sub;
                x0_hi2 = cvt_x_u4(PDL_WAIT ? ld_global_u4_coherent(xp) : __ldg(reinterpret_cast<const uint4*>(xp)));
                x1_hi2 = cvt_x_u4(PDL_WAIT ? ld_global_u4_coherent(xp + 32) : __ldg(reinterpret_cast<const uint4*>(xp + 32)));
            }
            transpose4x4_u32(x0_hi2.x, x0_hi2.y, x0_hi2.z, x0_hi2.w, tl, a1_s0, a3_s0, a1_s1, a3_s1);
            transpose4x4_u32(x1_hi2.x, x1_hi2.y, x1_hi2.z, x1_hi2.w, tl, a1_s2, a3_s2, a1_s3, a3_s3);

#pragma unroll
            for (int r = 0; r < RN; ++r) {
                const float ws0_e = get_raw_scale4<IS_E8M0>(sc_e[r], sc_base);
                const float ws0_o = BLOCK_N_GE_32 ? ws0_e : get_raw_scale4<IS_E8M0>(sc_o[BLOCK_N_GE_32 ? 0 : r], sc_base);
                const float ws1_e = get_raw_scale4<IS_E8M0>(sc_e[r], sc_base + 1);
                const float ws1_o = BLOCK_N_GE_32 ? ws1_e : get_raw_scale4<IS_E8M0>(sc_o[BLOCK_N_GE_32 ? 0 : r], sc_base + 1);

                float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                run_mma_k16(d0, a0_s0, a1_s0, a2_s0, a3_s0, q0_arr[r]);
                run_mma_k16(d0, a0_s1, a1_s1, a2_s1, a3_s1, q1_arr[r]);
                acc[r][4] = fmaf(d0[0], ws0_e, acc[r][4]);
                acc[r][5] = fmaf(d0[1], ws0_o, acc[r][5]);
                acc[r][6] = fmaf(d0[2], ws0_e, acc[r][6]);
                acc[r][7] = fmaf(d0[3], ws0_o, acc[r][7]);

                float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                run_mma_k16(d1, a0_s2, a1_s2, a2_s2, a3_s2, q2_arr[r]);
                run_mma_k16(d1, a0_s3, a1_s3, a2_s3, a3_s3, q3_arr[r]);
                acc[r][4] = fmaf(d1[0], ws1_e, acc[r][4]);
                acc[r][5] = fmaf(d1[1], ws1_o, acc[r][5]);
                acc[r][6] = fmaf(d1[2], ws1_e, acc[r][6]);
                acc[r][7] = fmaf(d1[3], ws1_o, acc[r][7]);
            }
        }
    };

    for (int step = 0; step < k_steps; ++step) {
        const int k_off = k_start + step * kKStepStride;

        uint4 w_k0[RN], w_k64[RN];
#pragma unroll
        for (int r = 0; r < RN; ++r) {
            exchange_128b_to_k0_k64(w_lo_cur[r], w_hi_cur[r], g_odd, w_k0[r], w_k64[r]);
        }

        // Issue step+1 weight + packed scale prefetch BEFORE BOTH mma_sub64 calls!
        uint4 w_lo_nxt[RN], w_hi_nxt[RN];
        RawScale4<IS_E8M0> sc_e_nxt[RN];
        RawScale4<IS_E8M0> sc_o_nxt[BLOCK_N_GE_32 ? 1 : RN];
        if (step + 1 < k_steps) {
            const int next_delta = (step + 1) * kKStepStride;
#pragma unroll
            for (int r = 0; r < RN; ++r) {
                w_lo_nxt[r] = ld_global_cs_u4(w_base_lo[r] + next_delta);
                w_hi_nxt[r] = ld_global_cs_u4(w_base_hi[r] + next_delta);
                sc_e_nxt[r] = load_raw_scale4_128k<IS_E8M0>(scale_desc, out_row_e[r], k_start + next_delta);
                if constexpr (!BLOCK_N_GE_32) {
                    sc_o_nxt[r] = load_raw_scale4_128k<IS_E8M0>(scale_desc, out_row_e[r] + 1, k_start + next_delta);
                }
            }
        }

        mma_sub64(k_off,      w_k0,  sc_e_cur, sc_o_cur, 0);
        mma_sub64(k_off + 64, w_k64, sc_e_cur, sc_o_cur, 2);

#pragma unroll
        for (int r = 0; r < RN; ++r) {
            w_lo_cur[r] = w_lo_nxt[r];
            w_hi_cur[r] = w_hi_nxt[r];
            sc_e_cur[r] = sc_e_nxt[r];
            if constexpr (!BLOCK_N_GE_32) {
                sc_o_cur[r] = sc_o_nxt[r];
            }
        }
    }

    auto store_pair = [&](int r_idx, int tok, float v0, float v1) -> float {
        const int r_base = row_base + r_idx * 8;
        const int col_e = r_base + 2 * tl;
        if constexpr (FUSE_Q_ROPE) {
            std::uint16_t* out_bf16 = static_cast<std::uint16_t*>(out0_ptr);
            const int in_head = r_base & (head_dim - 1);
            if (in_head >= nope_dim) {
                const int rope_half = (head_dim - nope_dim) >> 1;
                const int p_idx = ((in_head - nope_dim) >> 1) + tl;
                const std::int64_t pos = pos_is_i64
                    ? __ldg(static_cast<const std::int64_t*>(positions_ptr) + tok)
                    : static_cast<std::int64_t>(__ldg(static_cast<const std::int32_t*>(positions_ptr) + tok));
                if (pos >= 0 && pos < cos_sin.rows) {
                    const float* cs = cos_sin.ptr + pos * (rope_half * 2);
                    const float c_val = __ldg(cs + p_idx);
                    const float s_val = __ldg(cs + rope_half + p_idx);
                    const float ev = bf16_bits_to_f32(f32_to_bf16_bits(v0));
                    const float od = bf16_bits_to_f32(f32_to_bf16_bits(v1));
                    *reinterpret_cast<std::uint32_t*>(
                        out_bf16 + static_cast<std::int64_t>(tok) * N + col_e) =
                        f32x2_to_bf16x2_bits(ev * c_val - od * s_val, od * c_val + ev * s_val);
                } else {
                    *reinterpret_cast<std::uint32_t*>(
                        out_bf16 + static_cast<std::int64_t>(tok) * N + col_e) = 0u;
                }
            } else {
                *reinterpret_cast<std::uint32_t*>(
                    out_bf16 + static_cast<std::int64_t>(tok) * N + col_e) =
                    f32x2_to_bf16x2_bits(v0, v1);
            }
            return 0.0f;
        } else if constexpr (OUT_FP32) {
            float* out_f32 = static_cast<float*>(out0_ptr);
            *reinterpret_cast<float2*>(
                out_f32 + static_cast<std::int64_t>(tok) * N + col_e) = make_float2(v0, v1);
            return 0.0f;
        } else if constexpr (IS_K5) {
            const bool is_q = (r_base < q_dim);
            std::uint16_t* dst_base = static_cast<std::uint16_t*>(is_q ? out0_ptr : out1_ptr);
            const int out_stride = is_q ? q_dim : (N - q_dim);
            const int out_col = is_q ? col_e : (col_e - q_dim);
            const std::uint32_t packed = f32x2_to_bf16x2_bits(v0, v1);
            *reinterpret_cast<std::uint32_t*>(
                dst_base + static_cast<std::int64_t>(tok) * out_stride + out_col) = packed;
            if constexpr (FUSE_K5_NORM) {
                const float b0 = bf16_low_to_f32(packed);
                const float b1 = bf16_high_to_f32(packed);
                return fmaf(b0, b0, b1 * b1);
            }
            return 0.0f;
        } else if constexpr (OUT_FP16) {
            std::uint16_t* out_f16 = static_cast<std::uint16_t*>(out0_ptr);
            *reinterpret_cast<std::uint32_t*>(
                out_f16 + static_cast<std::int64_t>(tok) * N + col_e) =
                f32x2_to_f16x2_bits(v0, v1);
            return 0.0f;
        } else {
            std::uint16_t* out_bf16 = static_cast<std::uint16_t*>(out0_ptr);
            *reinterpret_cast<std::uint32_t*>(
                out_bf16 + static_cast<std::int64_t>(tok) * N + col_e) =
                f32x2_to_bf16x2_bits(v0, v1);
            return 0.0f;
        }
    };

    __shared__ float smem_sq[FUSE_K5_NORM ? (RN * kMaxSmallT) : 1];
    __shared__ std::uint32_t smem_flag;
    __shared__ float smem_inv_rms[FUSE_K5_NORM ? kMaxSmallT : 1];

    auto reduce_and_record_sq = [&](int r_idx, int tok, bool active, float sq_pair) {
        if constexpr (FUSE_K5_NORM) {
            float sq = active ? sq_pair : 0.0f;
            sq += __shfl_xor_sync(0xffffffffu, sq, 2);
            sq += __shfl_xor_sync(0xffffffffu, sq, 1);
            if (active && tl == 0) {
                smem_sq[r_idx * kMaxSmallT + tok] = sq;
            }
        }
    };

    if constexpr (WK > 1) {
        if constexpr (PDL_TRIGGER && !FUSE_K5_NORM) {
            pdl_trigger();
        }
        __shared__ float smem_red[WK * T_TILE * kBN];
        const int base_off = wk * (T_TILE * kBN);
#pragma unroll
        for (int r = 0; r < RN; ++r) {
            if (g < T) {
                smem_red[base_off + g * kBN + r * 8 + 2 * tl] = acc[r][0];
                smem_red[base_off + g * kBN + r * 8 + 2 * tl + 1] = acc[r][1];
            }
            if constexpr (T_TILE >= 16) {
                if (g + 8 < T) {
                    smem_red[base_off + (g + 8) * kBN + r * 8 + 2 * tl] = acc[r][2];
                    smem_red[base_off + (g + 8) * kBN + r * 8 + 2 * tl + 1] = acc[r][3];
                }
            }
            if constexpr (T_TILE == 32) {
                if (g + 16 < T) {
                    smem_red[base_off + (g + 16) * kBN + r * 8 + 2 * tl] = acc[r][4];
                    smem_red[base_off + (g + 16) * kBN + r * 8 + 2 * tl + 1] = acc[r][5];
                }
                if (g + 24 < T) {
                    smem_red[base_off + (g + 24) * kBN + r * 8 + 2 * tl] = acc[r][6];
                    smem_red[base_off + (g + 24) * kBN + r * 8 + 2 * tl + 1] = acc[r][7];
                }
            }
        }
        __syncthreads();
        if (wk < RN) {
            const int r = wk;
            auto do_tok = [&](int tok) {
                const bool active = (tok < T);
                float sqp = 0.0f;
                if (active) {
                    float s0 = smem_red[tok * kBN + r * 8 + 2 * tl];
                    float s1 = smem_red[tok * kBN + r * 8 + 2 * tl + 1];
#pragma unroll
                    for (int k = 1; k < WK; ++k) {
                        const int idx = k * (T_TILE * kBN) + tok * kBN + r * 8 + 2 * tl;
                        s0 += smem_red[idx];
                        s1 += smem_red[idx + 1];
                    }
                    sqp = store_pair(r, tok, s0, s1);
                }
                reduce_and_record_sq(r, tok, active, sqp);
            };
            do_tok(g);
            if constexpr (T_TILE >= 16) {
                do_tok(g + 8);
            }
            if constexpr (T_TILE == 32) {
                do_tok(g + 16);
                do_tok(g + 24);
            }
        }
        if constexpr (!FUSE_K5_NORM) {
            return;
        }
    } else {
        if constexpr (PDL_TRIGGER && !FUSE_K5_NORM) {
            pdl_trigger();
        }
#pragma unroll
        for (int r = 0; r < RN; ++r) {
            {
                const bool act = (g < T);
                const float sqp = act ? store_pair(r, g, acc[r][0], acc[r][1]) : 0.0f;
                reduce_and_record_sq(r, g, act, sqp);
            }
            if constexpr (T_TILE >= 16) {
                const bool act = (g + 8 < T);
                const float sqp = act ? store_pair(r, g + 8, acc[r][2], acc[r][3]) : 0.0f;
                reduce_and_record_sq(r, g + 8, act, sqp);
            }
            if constexpr (T_TILE == 32) {
                {
                    const bool act = (g + 16 < T);
                    const float sqp = act ? store_pair(r, g + 16, acc[r][4], acc[r][5]) : 0.0f;
                    reduce_and_record_sq(r, g + 16, act, sqp);
                }
                {
                    const bool act = (g + 24 < T);
                    const float sqp = act ? store_pair(r, g + 24, acc[r][6], acc[r][7]) : 0.0f;
                    reduce_and_record_sq(r, g + 24, act, sqp);
                }
            }
        }
    }

    if constexpr (FUSE_K5_NORM) {
        __syncthreads();
        if (tid < T) {
            float total_sq = smem_sq[tid];
            if constexpr (RN == 2) {
                total_sq += smem_sq[kMaxSmallT + tid];
            }
            k5_scratch.k5_sq_partials[static_cast<int>(blockIdx.x) * kMaxSmallT + tid] = total_sq;
        }
        if constexpr (PDL_TRIGGER) {
            pdl_trigger();
        }
        const bool is_q = (row_base < q_dim);
        const int seg_id = is_q ? 0 : 1;
        const int tile_begin = is_q ? 0 : (q_dim / kBN);
        const int num_seg_tiles = (is_q ? q_dim : (N - q_dim)) / kBN;
        if (arrive_last_cta(
                &k5_scratch.k5_norm_counters[seg_id],
                static_cast<std::uint32_t>(num_seg_tiles),
                &smem_flag)) {
            k5_finish_segment_rmsnorm<WK * 32>(
                static_cast<std::uint16_t*>(is_q ? out0_ptr : out1_ptr),
                is_q ? q_norm_w : kv_norm_w,
                k5_scratch.k5_sq_partials,
                T,
                is_q ? q_dim : (N - q_dim),
                tile_begin,
                num_seg_tiles,
                rms_eps,
                smem_inv_rms);
        }
    }
}

}  // namespace keel_deepseek_v41::attn_proj
