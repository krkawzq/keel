// SM90a Shared Expert MLP Tensor Core Kernels (T = 2..8192)
// Directly consumes KeelSharedMLP's canonical row-major FP8 weights [2*I, H] and [H, I]
// with [N/32, K/32] block scales (UE8M0 or FP32) and zero extra weight copies.
//
// Two SM90a Tensor Core families:
// 1. Small-T (T = 2..32): zero-quant BF16-activation mma.sync.aligned.m16n8k16
// preloading FP8 weights & scales into registers ahead of pdl_wait.
// 2. Wide-T (T = 33..8192): 3-kernel PDL-chained MXFP8 pipeline:
// (a) High-occupancy uint4 BF16 -> MXFP8 activation quantization (block-32 UE8M0)
// (b) Persistent / Cluster-Split-K 2D TMA + FP8 QGMMA (m64n{64,128}k32) gate_up
// with ping-pong promotion and fused in-register SiluAndMulWithClamp + MXFP8 quant
// (c) Persistent 2D TMA + FP8 QGMMA (m64n{64,128}k32) down_proj with ping-pong
// promotion and coalesced 16B SMEM-staged epilogue.

#include "common/sm90_tma.cuh"
#include "common/sm90_wgmma.cuh"
#include "moe/moe_ops.h"
#include "moe/router_common.cuh"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cooperative_groups.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace keel_deepseek_v41 {
namespace shared_tc {
namespace {

namespace sm90 = deepseek_v41::kernels::sm90a;
namespace wgmma = deepseek_v41::kernels::sm90a::wgmma;
using keel_deepseek_v41::moe::kFullMask;
using keel_deepseek_v41::moe::load_global_v4_nc;
using keel_deepseek_v41::moe::load_global_v4_stream;
using keel_deepseek_v41::moe::pdl_trigger;
using keel_deepseek_v41::moe::pdl_wait;

template <typename ScaleT>
__device__ __forceinline__ float decode_block_scale(ScaleT v) {
    if constexpr (std::is_same_v<ScaleT, std::uint8_t>) {
        const std::uint32_t bits = static_cast<std::uint32_t>(v);
        return bits == 0u ? __uint_as_float(0x00400000u) : __uint_as_float(bits << 23);
    } else {
        return v;
    }
}

__device__ __forceinline__ float decode_ue8m0_fast(std::uint8_t v) {
    // Non-zero UE8M0 exponents (all real MXFP8 scales >= 1e-4/448 -> exp >= 105) decode in 1 shift.
    return __uint_as_float(static_cast<std::uint32_t>(v) << 23);
}

template <typename ScaleT>
__device__ __forceinline__ float decode_block_scale_fast(ScaleT v) {
    if constexpr (std::is_same_v<ScaleT, std::uint8_t>) {
        const std::uint32_t bits = static_cast<std::uint32_t>(v);
        return bits == 0u ? __uint_as_float(0x00400000u) : __uint_as_float(bits << 23);
    } else {
        return v;
    }
}

__device__ __forceinline__ std::uint32_t ue8m0_exponent_f32(float amax) {
    const std::uint32_t bits = __float_as_uint(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
    return ((bits >> 23) & 0xffu) + ((bits & 0x7fffffu) != 0u);
}

__device__ __forceinline__ float bf16_round(float v) {
    return __bfloat162float(__float2bfloat16_rn(v));
}

__device__ __forceinline__ float apply_swiglu_clamp(float gate, float up, float swiglu_limit) {
    if (swiglu_limit > 0.0f) {
        gate = fminf(gate, swiglu_limit);
        up = fminf(fmaxf(up, -swiglu_limit), swiglu_limit);
    }
    const float silu = __fdiv_rn(gate, __fadd_rn(1.0f, expf(-gate)));
    return __fmul_rn(silu, up);
}

__device__ __forceinline__ std::uint32_t prmt(std::uint32_t a, std::uint32_t b, std::uint32_t sel) {
    std::uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}

__device__ __forceinline__ std::uint32_t mul_bf16x2(std::uint32_t a, std::uint32_t b) {
    std::uint32_t d;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}

template <typename ScaleT>
__device__ __forceinline__ uint2 dequant_fp8x4_to_bf16x2x2(std::uint32_t four, ScaleT raw_scale) {
    if constexpr (std::is_same_v<ScaleT, std::uint8_t>) {
        const std::uint32_t e = static_cast<std::uint32_t>(raw_scale);
        if (e >= 1u && e <= 134u) {
            const std::uint32_t h = (e + 120u) << 7;
            const std::uint32_t sc2 = h | (h << 16);
            const std::uint32_t s01 = prmt(four, 0u, 0x9180u);
            const std::uint32_t s23 = prmt(four, 0u, 0xB3A2u);
            const std::uint32_t r0 = (s01 << 4) & 0x87F087F0u;
            const std::uint32_t r1 = (s23 << 4) & 0x87F087F0u;
            return make_uint2(mul_bf16x2(r0, sc2), mul_bf16x2(r1, sc2));
        }
    }
    const float sc = decode_block_scale(raw_scale);
    const __half2 h01 = __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<std::uint16_t>(four & 0xffffu), __NV_E4M3));
    const __half2 h23 = __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<std::uint16_t>(four >> 16), __NV_E4M3));
    const float2 f01 = __half22float2(h01);
    const float2 f23 = __half22float2(h23);
    const __nv_bfloat162 b01 = __floats2bfloat162_rn(__fmul_rn(f01.x, sc), __fmul_rn(f01.y, sc));
    const __nv_bfloat162 b23 = __floats2bfloat162_rn(__fmul_rn(f23.x, sc), __fmul_rn(f23.y, sc));
    return make_uint2(
        *reinterpret_cast<const std::uint32_t*>(&b01),
        *reinterpret_cast<const std::uint32_t*>(&b23));
}

template <typename ScaleT>
__device__ __forceinline__ uint4 dequant_fp8x8_to_bf16x8(uint2 w8, ScaleT raw_scale) {
    const uint2 lo = dequant_fp8x4_to_bf16x2x2(w8.x, raw_scale);
    const uint2 hi = dequant_fp8x4_to_bf16x2x2(w8.y, raw_scale);
    return make_uint4(lo.x, lo.y, hi.x, hi.y);
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float (&d)[4],
    std::uint32_t a0,
    std::uint32_t a1,
    std::uint32_t a2,
    std::uint32_t a3,
    std::uint32_t b0,
    std::uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ int atom_add_acq_rel_s32(int* ptr, int val) {
    int old;
    asm volatile("atom.add.acq_rel.gpu.global.s32 %0, [%1], %2;"
                 : "=r"(old)
                 : "l"(ptr), "r"(val)
                 : "memory");
    return old;
}

template <typename ScaleT>
__device__ __forceinline__ void dequant_fp8x16_to_bf16x16(
    uint4 w16,
    ScaleT raw_scale,
    uint4& out_lo,
    uint4& out_hi) {
    const uint2 a = dequant_fp8x4_to_bf16x2x2(w16.x, raw_scale);
    const uint2 b = dequant_fp8x4_to_bf16x2x2(w16.y, raw_scale);
    const uint2 c = dequant_fp8x4_to_bf16x2x2(w16.z, raw_scale);
    const uint2 d = dequant_fp8x4_to_bf16x2x2(w16.w, raw_scale);
    out_lo = make_uint4(a.x, a.y, b.x, b.y);
    out_hi = make_uint4(c.x, c.y, d.x, d.y);
}

__device__ __forceinline__ std::uint32_t smem_ptr_u32(const void* ptr) {
    return static_cast<std::uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ std::uint64_t l2_policy_evict_first() {
    std::uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}

__device__ __forceinline__ void mbar_init_cta(std::uint64_t* b, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_ptr_u32(b)), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_arrive_tx_cta(std::uint64_t* b, std::uint32_t tx) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(smem_ptr_u32(b)), "r"(tx) : "memory");
}

__device__ __forceinline__ void mbar_wait_cta(std::uint64_t* b, std::uint32_t parity) {
    std::uint32_t ok = 0u;
    do {
        asm volatile(
            "{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
            : "=r"(ok) : "r"(smem_ptr_u32(b)), "r"(parity) : "memory");
    } while (!ok);
}

__device__ __forceinline__ void bulk_g2s_evict_first(
    void* dst_smem, const void* src_gmem, std::uint32_t bytes, std::uint64_t* bar, std::uint64_t policy) {
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
        :: "r"(smem_ptr_u32(dst_smem)), "l"(src_gmem), "r"(bytes), "r"(smem_ptr_u32(bar)), "l"(policy)
        : "memory");
}

__device__ __forceinline__ void tma_load_2d_evict_first(
    void* dst_smem, const CUtensorMap* tmap, std::uint64_t* bar, int c0, int c1, std::uint64_t policy) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
        " [%0], [%1, {%3, %4}], [%2], %5;"
        :: "r"(smem_ptr_u32(dst_smem)), "l"(tmap), "r"(smem_ptr_u32(bar)), "r"(c0), "r"(c1), "l"(policy)
        : "memory");
}

// ============================================================================
// Family 1 (T = 1..64): Zero-Quant 512B-Coalesced cp.async-to-SMEM BF16 MMA
// ============================================================================
// Stage 1: Each CTA owns 8 channels (8 gate + 8 up = 16 rows) x K_slice = H / KS bytes.
// Before pdl_wait(), all warps stream their entire weight slice into padded SMEM via
// 512B-contiguous cp.async.cg (100% HBM cache-line efficiency, ZERO weight registers!).
// After pdl_wait(), pdl_trigger() launches Stage 2 immediately so W_dn preloads concurrently,
// while Stage 1 runs bank-conflict-free SMEM LDS.128 -> dequant -> mma.m16n8k16!

template <typename ScaleT>
__device__ __forceinline__ ScaleT fetch_smem_scale(
    const ScaleT* s_ptr,
    int n_blk,
    int k_blk,
    int k_groups,
    int n_blocks,
    bool prealigned_k128) {
    if constexpr (std::is_same_v<ScaleT, float>) {
        if (prealigned_k128) {
            return s_ptr[static_cast<std::size_t>(k_blk >> 2) * n_blocks + n_blk];
        }
    }
    return s_ptr[static_cast<std::size_t>(n_blk) * k_groups + k_blk];
}

template <typename ScaleT, int NT, int KW, int KS>
__global__ void __launch_bounds__(KW * 32) shared_gu_smem_mma_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const std::uint8_t* __restrict__ w_gu,
    const ScaleT* __restrict__ s_gu,
    __nv_bfloat16* __restrict__ h_bf16,
    float* __restrict__ part_buf,
    int* __restrict__ block_cnt,
    int T,
    int H,
    int I,
    float swiglu_limit,
    bool prealigned_k128) {
    constexpr int kMT = NT * 8;
    constexpr int kRowPad = kMT + 1;
    const int blk = static_cast<int>(blockIdx.x);
    const int ks = (KS > 1) ? static_cast<int>(blockIdx.y) : 0;
    const int c0 = blk * 8;
    const int tid = static_cast<int>(threadIdx.x);
    const int kw = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;  // 0..7
    const int q = lane & 3;   // 0..3

    const int k_slice = H / KS;           // 5120 (KS=1) or 2560 (KS=2)
    const int k_base = ks * k_slice;
    const int k_wpad = k_slice + 16;      // 5136 or 2576 -> 0 bank conflicts on LDS.128!
    const int k_groups = H >> 5;          // 160
    const int k_grp_slice = k_slice >> 5; // 160 or 80
    const int k_grp_base = k_base >> 5;
    const int k_pairs_slice = k_slice >> 6; // 80 or 40

    extern __shared__ __align__(16) std::uint8_t dyn_smem[];
    std::uint8_t* w_sm = dyn_smem;  // [16][k_wpad]
    __shared__ ScaleT s_sm[2][160];
    __shared__ __align__(8) std::uint64_t w_bar;

    // 16-row Hopper TMA bulk copy with L2::evict_first BEFORE pdl_wait() (zero L2 thrashing!).
    if (tid == 0) {
        mbar_init_cta(&w_bar, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        const std::uint64_t evict = l2_policy_evict_first();
        mbar_arrive_tx_cta(&w_bar, static_cast<std::uint32_t>(16 * k_slice));
#pragma unroll
        for (int row = 0; row < 16; ++row) {
            const int src_row = (row < 8) ? (c0 + row) : (I + c0 + (row - 8));
            bulk_g2s_evict_first(
                w_sm + row * k_wpad,
                w_gu + static_cast<std::size_t>(src_row) * H + k_base,
                static_cast<std::uint32_t>(k_slice),
                &w_bar,
                evict);
        }
    }

    const int n_blocks = (2 * I) >> 5;
    const int gb = c0 >> 5;
    const int ub = (I + c0) >> 5;
    if (tid < k_grp_slice) {
        s_sm[0][tid] = fetch_smem_scale(s_gu, gb, k_grp_base + tid, k_groups, n_blocks, prealigned_k128);
        s_sm[1][tid] = fetch_smem_scale(s_gu, ub, k_grp_base + tid, k_groups, n_blocks, prealigned_k128);
    }

    pdl_wait();
    pdl_trigger();

    // Overlap the first k-pair's L2 activation loads with TMA HBM weight loads for NT <= 2!
    uint4 nx0[NT <= 2 ? NT : 1], nx1[NT <= 2 ? NT : 1];
    if constexpr (NT <= 2) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            nx0[nt] = make_uint4(0u, 0u, 0u, 0u);
            nx1[nt] = make_uint4(0u, 0u, 0u, 0u);
        }
        if (kw < k_pairs_slice) {
            const std::size_t x_koff0 = static_cast<std::size_t>(k_base) + kw * 64 + q * 16;
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int x_tok = 8 * nt + g;
                if (x_tok < T) {
                    const __nv_bfloat16* xp = x_bf16 + static_cast<std::size_t>(x_tok) * H + x_koff0;
                    nx0[nt] = load_global_v4_nc(xp);
                    nx1[nt] = load_global_v4_nc(xp + 8);
                }
            }
        }
    }

    __syncthreads();
    mbar_wait_cta(&w_bar, 0u);

    float acc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

    const std::uint8_t* wg_srow = w_sm + g * k_wpad;
    const std::uint8_t* wu_srow = w_sm + (8 + g) * k_wpad;

    for (int kp = kw; kp < k_pairs_slice; kp += KW) {
        const int koff_loc = kp * 64 + q * 16;
        const int kb_loc = (kp << 1) + (q >> 1);
        const uint4 wga = *reinterpret_cast<const uint4*>(wg_srow + koff_loc);
        const uint4 wua = *reinterpret_cast<const uint4*>(wu_srow + koff_loc);
        const ScaleT sg = s_sm[0][kb_loc];
        const ScaleT su = s_sm[1][kb_loc];

        uint4 wg_lo, wg_hi, wu_lo, wu_hi;
        dequant_fp8x16_to_bf16x16(wga, sg, wg_lo, wg_hi);
        dequant_fp8x16_to_bf16x16(wua, su, wu_lo, wu_hi);

        if constexpr (NT <= 2) {
            uint4 cx0[NT], cx1[NT];
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                cx0[nt] = nx0[nt];
                cx1[nt] = nx1[nt];
            }
            if (kp + KW < k_pairs_slice) {
                const std::size_t nx_koff = static_cast<std::size_t>(k_base) + (kp + KW) * 64 + q * 16;
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    const int x_tok = 8 * nt + g;
                    if (x_tok < T) {
                        const __nv_bfloat16* xp = x_bf16 + static_cast<std::size_t>(x_tok) * H + nx_koff;
                        nx0[nt] = load_global_v4_nc(xp);
                        nx1[nt] = load_global_v4_nc(xp + 8);
                    }
                }
            }
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                mma_m16n8k16_bf16(acc[nt], wg_lo.x, wu_lo.x, wg_lo.y, wu_lo.y, cx0[nt].x, cx0[nt].y);
                mma_m16n8k16_bf16(acc[nt], wg_lo.z, wu_lo.z, wg_lo.w, wu_lo.w, cx0[nt].z, cx0[nt].w);
                mma_m16n8k16_bf16(acc[nt], wg_hi.x, wu_hi.x, wg_hi.y, wu_hi.y, cx1[nt].x, cx1[nt].y);
                mma_m16n8k16_bf16(acc[nt], wg_hi.z, wu_hi.z, wg_hi.w, wu_hi.w, cx1[nt].z, cx1[nt].w);
            }
        } else {
            const std::size_t x_koff = static_cast<std::size_t>(k_base) + koff_loc;
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int x_tok = 8 * nt + g;
                uint4 x0 = make_uint4(0u, 0u, 0u, 0u);
                uint4 x1 = make_uint4(0u, 0u, 0u, 0u);
                if (x_tok < T) {
                    const __nv_bfloat16* xp = x_bf16 + static_cast<std::size_t>(x_tok) * H + x_koff;
                    x0 = load_global_v4_nc(xp);
                    x1 = load_global_v4_nc(xp + 8);
                }
                mma_m16n8k16_bf16(acc[nt], wg_lo.x, wu_lo.x, wg_lo.y, wu_lo.y, x0.x, x0.y);
                mma_m16n8k16_bf16(acc[nt], wg_lo.z, wu_lo.z, wg_lo.w, wu_lo.w, x0.z, x0.w);
                mma_m16n8k16_bf16(acc[nt], wg_hi.x, wu_hi.x, wg_hi.y, wu_hi.y, x1.x, x1.y);
                mma_m16n8k16_bf16(acc[nt], wg_hi.z, wu_hi.z, wg_hi.w, wu_hi.w, x1.z, x1.w);
            }
        }
    }

    __syncthreads();
    // Reuse dyn_smem for warp reduction!
    float* sm_g = reinterpret_cast<float*>(dyn_smem);
    float* sm_u = sm_g + KW * 8 * kRowPad;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int col0 = 8 * nt + 2 * q;
        sm_g[kw * (8 * kRowPad) + g * kRowPad + col0] = acc[nt][0];
        sm_g[kw * (8 * kRowPad) + g * kRowPad + col0 + 1] = acc[nt][1];
        sm_u[kw * (8 * kRowPad) + g * kRowPad + col0] = acc[nt][2];
        sm_u[kw * (8 * kRowPad) + g * kRowPad + col0 + 1] = acc[nt][3];
    }
    __syncthreads();

    const int total = T * 8;
    const std::size_t part_stride = static_cast<std::size_t>(T) * 16;
    if constexpr (KS == 1) {
        for (int idx = tid; idx < total; idx += KW * 32) {
            const int tok = idx >> 3;
            const int ch = idx & 7;
            const int flat = ch * kRowPad + tok;
            float gv = sm_g[flat];
            float uv = sm_u[flat];
#pragma unroll
            for (int w = 1; w < KW; ++w) {
                gv += sm_g[w * (8 * kRowPad) + flat];
                uv += sm_u[w * (8 * kRowPad) + flat];
            }
            gv = bf16_round(gv);
            uv = bf16_round(uv);
            h_bf16[static_cast<std::size_t>(tok) * I + c0 + ch] =
                __float2bfloat16_rn(apply_swiglu_clamp(gv, uv, swiglu_limit));
        }
    } else {
        float* my_part_base = part_buf + (static_cast<std::size_t>(blk) * KS + ks) * part_stride;
        for (int idx = tid; idx < total; idx += KW * 32) {
            const int tok = idx >> 3;
            const int ch = idx & 7;
            const int flat = ch * kRowPad + tok;
            float gv = sm_g[flat];
            float uv = sm_u[flat];
#pragma unroll
            for (int w = 1; w < KW; ++w) {
                gv += sm_g[w * (8 * kRowPad) + flat];
                uv += sm_u[w * (8 * kRowPad) + flat];
            }
            my_part_base[static_cast<std::size_t>(tok) * 16 + ch] = gv;
            my_part_base[static_cast<std::size_t>(tok) * 16 + 8 + ch] = uv;
        }
        __shared__ int is_last;
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            const int old = atom_add_acq_rel_s32(block_cnt + blk, 1);
            if (old == KS - 1) {
                block_cnt[blk] = 0;
                is_last = 1;
            } else {
                is_last = 0;
            }
        }
        __syncthreads();
        if (!is_last) return;

        const float* blk_part = part_buf + static_cast<std::size_t>(blk) * KS * part_stride;
        for (int idx = tid; idx < total; idx += KW * 32) {
            const int tok = idx >> 3;
            const int ch = idx & 7;
            const std::size_t off = static_cast<std::size_t>(tok) * 16 + ch;
            float gv = 0.0f;
            float uv = 0.0f;
#pragma unroll
            for (int r = 0; r < KS; ++r) {
                gv += __ldcg(blk_part + static_cast<std::size_t>(r) * part_stride + off);
                uv += __ldcg(blk_part + static_cast<std::size_t>(r) * part_stride + off + 8);
            }
            gv = bf16_round(gv);
            uv = bf16_round(uv);
            h_bf16[static_cast<std::size_t>(tok) * I + c0 + ch] =
                __float2bfloat16_rn(apply_swiglu_clamp(gv, uv, swiglu_limit));
        }
    }
}

// Stage 2: 128B-coalesced cp.async.cg W_dn -> SMEM (ZERO weight registers!) + BF16 MMA.
// RowsPerCta = 32 (160 CTAs x 128 threads -> 4-6 CTAs/SM -> 1 wave co-scheduled with Stage 1!)
// or RowsPerCta = 64 (80 CTAs x 256 threads).
template <typename ScaleT, typename OutT, int NT, int RowsPerCta>
__global__ void __launch_bounds__((RowsPerCta / 16) * 2 * 32) shared_dn_smem_mma_kernel(
    const __nv_bfloat16* __restrict__ h_bf16,
    const std::uint8_t* __restrict__ w_dn,
    const ScaleT* __restrict__ s_dn,
    OutT* __restrict__ out,
    int T,
    int H,
    int I,
    bool prealigned_k128) {
    constexpr int kMT = NT * 8;
    constexpr int kRowPad = kMT + 1;
    constexpr int kRowTiles = RowsPerCta / 16;  // 2 for 32 rows, 4 for 64 rows
    constexpr int kThreads = kRowTiles * 2 * 32;
    extern __shared__ __align__(16) std::uint8_t dyn_smem[];
    __shared__ ScaleT s_row[RowsPerCta / 32][32];
    __shared__ __align__(8) std::uint64_t w_bar;

    const int blk = static_cast<int>(blockIdx.x);
    const int base_n = blk * RowsPerCta;
    const int k_groups = I >> 5;
    const int n_blocks = H >> 5;
    const int k_pairs = (I + 63) >> 6;  // 9 for I=576, 5 for I=288
    const int I_wpad = I;               // 1-shot contiguous TMA bulk copy (16B aligned, 0 conflicts at I=288)
    const int I_hpad = I + 16;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rtile = warp >> 1;
    const int kw = warp & 1;
    const int g = lane >> 2;
    const int q = lane & 3;

    std::uint8_t* w_sm = dyn_smem;  // [RowsPerCta][I]
    const std::size_t w_sm_bytes = (static_cast<std::size_t>(RowsPerCta) * I_wpad + 15u) & ~std::size_t{15u};
    __nv_bfloat16* h_sm = reinterpret_cast<__nv_bfloat16*>(dyn_smem + w_sm_bytes);  // [T][I_hpad]

    // Single-shot Hopper TMA bulk copy of W_dn [RowsPerCta, I] with L2::evict_first BEFORE pdl_wait()!
    if (tid == 0) {
        mbar_init_cta(&w_bar, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        const std::uint64_t evict = l2_policy_evict_first();
        const std::uint32_t tx_bytes = static_cast<std::uint32_t>(RowsPerCta * I);
        mbar_arrive_tx_cta(&w_bar, tx_bytes);
        bulk_g2s_evict_first(w_sm, w_dn + static_cast<std::size_t>(base_n) * I, tx_bytes, &w_bar, evict);
    }

    if (tid < k_groups) {
#pragma unroll
        for (int sb = 0; sb < RowsPerCta / 32; ++sb) {
            s_row[sb][tid] = fetch_smem_scale(s_dn, blk * (RowsPerCta / 32) + sb, tid, k_groups, n_blocks, prealigned_k128);
        }
    }

    pdl_wait();
    pdl_trigger();

    // Load h_bf16 [T, I] coherently after pdl_wait (h_bf16 is tiny in L2)
    const int h_vecs_per_row = I >> 3;
    const int h_total_vecs = T * h_vecs_per_row;
    const uint4* h_src = reinterpret_cast<const uint4*>(h_bf16);
    for (int v = tid; v < h_total_vecs; v += kThreads) {
        const int r = v / h_vecs_per_row;
        const int c8 = v % h_vecs_per_row;
        *reinterpret_cast<uint4*>(h_sm + r * I_hpad + c8 * 8) = load_global_v4_nc(h_src + v);
    }
    __syncthreads();
    mbar_wait_cta(&w_bar, 0u);

    float acc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

    const int sb_idx = rtile >> 1;
    const std::uint8_t* w0_srow = w_sm + (rtile * 16 + g) * I_wpad;
    const std::uint8_t* w1_srow = w_sm + (rtile * 16 + g + 8) * I_wpad;

    for (int kp = kw; kp < k_pairs; kp += 2) {
        const int koff = kp * 64 + q * 16;
        const bool valid_k = (koff < I);
        const int kb = (kp << 1) + (q >> 1);
        const ScaleT sc = valid_k ? s_row[sb_idx][kb] : ScaleT(0);
        uint4 w0_lo = make_uint4(0u, 0u, 0u, 0u), w0_hi = make_uint4(0u, 0u, 0u, 0u);
        uint4 w1_lo = make_uint4(0u, 0u, 0u, 0u), w1_hi = make_uint4(0u, 0u, 0u, 0u);
        if (valid_k) {
            const uint4 w0a = *reinterpret_cast<const uint4*>(w0_srow + koff);
            const uint4 w1a = *reinterpret_cast<const uint4*>(w1_srow + koff);
            dequant_fp8x16_to_bf16x16(w0a, sc, w0_lo, w0_hi);
            dequant_fp8x16_to_bf16x16(w1a, sc, w1_lo, w1_hi);
        }

#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int h_tok = 8 * nt + g;
            uint4 h0 = make_uint4(0u, 0u, 0u, 0u), h1 = make_uint4(0u, 0u, 0u, 0u);
            if (valid_k && h_tok < T) {
                const __nv_bfloat16* hp = h_sm + h_tok * I_hpad + koff;
                h0 = *reinterpret_cast<const uint4*>(hp);
                h1 = *reinterpret_cast<const uint4*>(hp + 8);
            }
            mma_m16n8k16_bf16(acc[nt], w0_lo.x, w1_lo.x, w0_lo.y, w1_lo.y, h0.x, h0.y);
            mma_m16n8k16_bf16(acc[nt], w0_lo.z, w1_lo.z, w0_lo.w, w1_lo.w, h0.z, h0.w);
            mma_m16n8k16_bf16(acc[nt], w0_hi.x, w1_hi.x, w0_hi.y, w1_hi.y, h1.x, h1.y);
            mma_m16n8k16_bf16(acc[nt], w0_hi.z, w1_hi.z, w0_hi.w, w1_hi.w, h1.z, h1.w);
        }
    }

    __syncthreads();
    float* sm_red = reinterpret_cast<float*>(dyn_smem);  // [2][RowsPerCta][kRowPad]
    const int row0_loc = rtile * 16 + g;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int col0 = 8 * nt + 2 * q;
        const int base0 = (kw * RowsPerCta + row0_loc) * kRowPad + col0;
        const int base1 = (kw * RowsPerCta + row0_loc + 8) * kRowPad + col0;
        sm_red[base0] = acc[nt][0];
        sm_red[base0 + 1] = acc[nt][1];
        sm_red[base1] = acc[nt][2];
        sm_red[base1 + 1] = acc[nt][3];
    }
    __syncthreads();

    const int total_out = T * RowsPerCta;
    for (int idx = tid; idx < total_out; idx += kThreads) {
        const int tok = idx / RowsPerCta;
        const int r_loc = idx % RowsPerCta;
        const float val = sm_red[r_loc * kRowPad + tok] + sm_red[(RowsPerCta + r_loc) * kRowPad + tok];
        OutT* dst = out + static_cast<std::size_t>(tok) * H + base_n + r_loc;
        if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
            *dst = __float2bfloat16_rn(val);
        } else {
            *dst = val;
        }
    }
}

template <int K>
__device__ __forceinline__ std::uint32_t row_order_word_shared(const std::int32_t* idx) {
    int key[K];
    int order[K];
#pragma unroll
    for (int j = 0; j < K; ++j) {
        key[j] = idx[j];
        order[j] = j;
    }
#pragma unroll
    for (int pass = 0; pass < K; ++pass) {
#pragma unroll
        for (int i = pass & 1; i + 1 < K; i += 2) {
            if (key[i] > key[i + 1]) {
                const int tk = key[i];
                key[i] = key[i + 1];
                key[i + 1] = tk;
                const int to = order[i];
                order[i] = order[i + 1];
                order[i + 1] = to;
            }
        }
    }
    std::uint32_t word = 0u;
#pragma unroll
    for (int i = 0; i < K; ++i) {
        word |= static_cast<std::uint32_t>(order[i]) << (4 * i);
    }
    return word;
}

// Fused Stage 2 (W_dn BF16 MMA) + Canonical Ascending-Expert Slot Combine!
// When HReadyPrewait=true (Schedule C-Fused: shared_gu finished BEFORE fp4_moe launched),
// ALL of W_dn preload + h_bf16 load + topk_ids sort + h @ W_dn^T MMA runs BEFORE pdl_wait(),
// completely overlapped with the tail of fp4_moe! After hardware PDL griddepcontrol.wait,
// each thread does coalesced 128B L2 reads of slots_fp32, sums in canonical order, adds the
// already-computed shared_dn result, and stores combined_out in a single pass!
template <typename ScaleT, typename OutT, int NT, int RowsPerCta, int K, bool HReadyPrewait>
__global__ void __launch_bounds__((RowsPerCta / 16) * 2 * 32) shared_dn_smem_mma_combine_kernel(
    const __nv_bfloat16* __restrict__ h_bf16,
    const std::uint8_t* __restrict__ w_dn,
    const ScaleT* __restrict__ s_dn,
    const float* __restrict__ slots_fp32,
    const std::int32_t* __restrict__ topk_ids,
    OutT* __restrict__ out,
    int T,
    int H,
    int I,
    bool prealigned_k128) {
    constexpr int kMT = NT * 8;
    constexpr int kRowPad = kMT + 1;
    constexpr int kRowTiles = RowsPerCta / 16;
    constexpr int kThreads = kRowTiles * 2 * 32;
    extern __shared__ __align__(16) std::uint8_t dyn_smem[];
    __shared__ ScaleT s_row[RowsPerCta / 32][32];
    __shared__ std::uint32_t s_order[kMT];
    __shared__ __align__(8) std::uint64_t w_bar;

    const int blk = static_cast<int>(blockIdx.x);
    const int base_n = blk * RowsPerCta;
    const int k_groups = I >> 5;
    const int n_blocks = H >> 5;
    const int k_pairs = (I + 63) >> 6;
    const int I_wpad = I;
    const int I_hpad = I + 16;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rtile = warp >> 1;
    const int kw = warp & 1;
    const int g = lane >> 2;
    const int q = lane & 3;

    std::uint8_t* w_sm = dyn_smem;
    const std::size_t w_sm_bytes = (static_cast<std::size_t>(RowsPerCta) * I_wpad + 15u) & ~std::size_t{15u};
    __nv_bfloat16* h_sm = reinterpret_cast<__nv_bfloat16*>(dyn_smem + w_sm_bytes);

    // 1. Single-shot Hopper TMA bulk copy of W_dn [RowsPerCta, I] with L2::evict_first BEFORE pdl_wait()!
    if (tid == 0) {
        mbar_init_cta(&w_bar, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        const std::uint64_t evict = l2_policy_evict_first();
        const std::uint32_t tx_bytes = static_cast<std::uint32_t>(RowsPerCta * I);
        mbar_arrive_tx_cta(&w_bar, tx_bytes);
        bulk_g2s_evict_first(w_sm, w_dn + static_cast<std::size_t>(base_n) * I, tx_bytes, &w_bar, evict);
    }

    if (tid < k_groups) {
#pragma unroll
        for (int sb = 0; sb < RowsPerCta / 32; ++sb) {
            s_row[sb][tid] = fetch_smem_scale(s_dn, blk * (RowsPerCta / 32) + sb, tid, k_groups, n_blocks, prealigned_k128);
        }
    }
    if (tid < T) {
        s_order[tid] = row_order_word_shared<K>(topk_ids + static_cast<std::size_t>(tid) * K);
    }

    if constexpr (!HReadyPrewait) {
        pdl_wait();
        pdl_trigger();
    }

    const int h_vecs_per_row = I >> 3;
    const int h_total_vecs = T * h_vecs_per_row;
    const uint4* h_src = reinterpret_cast<const uint4*>(h_bf16);
    for (int v = tid; v < h_total_vecs; v += kThreads) {
        const int r = v / h_vecs_per_row;
        const int c8 = v % h_vecs_per_row;
        *reinterpret_cast<uint4*>(h_sm + r * I_hpad + c8 * 8) = load_global_v4_nc(h_src + v);
    }
    __syncthreads();
    mbar_wait_cta(&w_bar, 0u);

    float acc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

    const int sb_idx = rtile >> 1;
    const std::uint8_t* w0_srow = w_sm + (rtile * 16 + g) * I_wpad;
    const std::uint8_t* w1_srow = w_sm + (rtile * 16 + g + 8) * I_wpad;

    for (int kp = kw; kp < k_pairs; kp += 2) {
        const int koff = kp * 64 + q * 16;
        const bool valid_k = (koff < I);
        const int kb = (kp << 1) + (q >> 1);
        const ScaleT sc = valid_k ? s_row[sb_idx][kb] : ScaleT(0);
        uint4 w0_lo = make_uint4(0u, 0u, 0u, 0u), w0_hi = make_uint4(0u, 0u, 0u, 0u);
        uint4 w1_lo = make_uint4(0u, 0u, 0u, 0u), w1_hi = make_uint4(0u, 0u, 0u, 0u);
        if (valid_k) {
            const uint4 w0a = *reinterpret_cast<const uint4*>(w0_srow + koff);
            const uint4 w1a = *reinterpret_cast<const uint4*>(w1_srow + koff);
            dequant_fp8x16_to_bf16x16(w0a, sc, w0_lo, w0_hi);
            dequant_fp8x16_to_bf16x16(w1a, sc, w1_lo, w1_hi);
        }

#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int h_tok = 8 * nt + g;
            uint4 h0 = make_uint4(0u, 0u, 0u, 0u), h1 = make_uint4(0u, 0u, 0u, 0u);
            if (valid_k && h_tok < T) {
                const __nv_bfloat16* hp = h_sm + h_tok * I_hpad + koff;
                h0 = *reinterpret_cast<const uint4*>(hp);
                h1 = *reinterpret_cast<const uint4*>(hp + 8);
            }
            mma_m16n8k16_bf16(acc[nt], w0_lo.x, w1_lo.x, w0_lo.y, w1_lo.y, h0.x, h0.y);
            mma_m16n8k16_bf16(acc[nt], w0_lo.z, w1_lo.z, w0_lo.w, w1_lo.w, h0.z, h0.w);
            mma_m16n8k16_bf16(acc[nt], w0_hi.x, w1_hi.x, w0_hi.y, w1_hi.y, h1.x, h1.y);
            mma_m16n8k16_bf16(acc[nt], w0_hi.z, w1_hi.z, w0_hi.w, w1_hi.w, h1.z, h1.w);
        }
    }

    __syncthreads();
    float* sm_red = reinterpret_cast<float*>(dyn_smem);
    const int row0_loc = rtile * 16 + g;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int col0 = 8 * nt + 2 * q;
        const int base0 = (kw * RowsPerCta + row0_loc) * kRowPad + col0;
        const int base1 = (kw * RowsPerCta + row0_loc + 8) * kRowPad + col0;
        sm_red[base0] = acc[nt][0];
        sm_red[base0 + 1] = acc[nt][1];
        sm_red[base1] = acc[nt][2];
        sm_red[base1 + 1] = acc[nt][3];
    }
    __syncthreads();

    // Hardware PDL barrier BEFORE reading slots_fp32 from fp4_moe!
    if constexpr (HReadyPrewait) {
        pdl_wait();
        pdl_trigger();
    }

    constexpr int kVec4PerRow = RowsPerCta >> 2;  // 16 for RowsPerCta=64
    const int total_vec4 = T * kVec4PerRow;
    for (int v = tid; v < total_vec4; v += kThreads) {
        const int tok = v / kVec4PerRow;
        const int c4 = v % kVec4PerRow;
        const int r_loc0 = c4 << 2;
        const int dim = base_n + r_loc0;
        const std::uint32_t order = s_order[tok];

        float4 part[K];
#pragma unroll
        for (int i = 0; i < K; ++i) {
            const int j = static_cast<int>((order >> (4 * i)) & 0xfu);
            const uint4 raw = load_global_v4_stream(
                slots_fp32 + (static_cast<std::size_t>(tok) * K + j) * H + dim);
            part[i] = make_float4(
                __uint_as_float(raw.x), __uint_as_float(raw.y),
                __uint_as_float(raw.z), __uint_as_float(raw.w));
        }

        float sh0 = sm_red[(r_loc0 + 0) * kRowPad + tok] + sm_red[(RowsPerCta + r_loc0 + 0) * kRowPad + tok];
        float sh1 = sm_red[(r_loc0 + 1) * kRowPad + tok] + sm_red[(RowsPerCta + r_loc0 + 1) * kRowPad + tok];
        float sh2 = sm_red[(r_loc0 + 2) * kRowPad + tok] + sm_red[(RowsPerCta + r_loc0 + 2) * kRowPad + tok];
        float sh3 = sm_red[(r_loc0 + 3) * kRowPad + tok] + sm_red[(RowsPerCta + r_loc0 + 3) * kRowPad + tok];
        if constexpr (!std::is_same_v<OutT, float>) {
            sh0 = bf16_round(sh0);
            sh1 = bf16_round(sh1);
            sh2 = bf16_round(sh2);
            sh3 = bf16_round(sh3);
        }

        float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int i = 0; i < K; ++i) {
            sum.x = __fadd_rn(sum.x, part[i].x);
            sum.y = __fadd_rn(sum.y, part[i].y);
            sum.z = __fadd_rn(sum.z, part[i].z);
            sum.w = __fadd_rn(sum.w, part[i].w);
        }
        sum.x = __fadd_rn(sum.x, sh0);
        sum.y = __fadd_rn(sum.y, sh1);
        sum.z = __fadd_rn(sum.z, sh2);
        sum.w = __fadd_rn(sum.w, sh3);

        if constexpr (std::is_same_v<OutT, float>) {
            *reinterpret_cast<float4*>(out + static_cast<std::size_t>(tok) * H + dim) = sum;
        } else {
            const __nv_bfloat162 lo = __floats2bfloat162_rn(sum.x, sum.y);
            const __nv_bfloat162 hi = __floats2bfloat162_rn(sum.z, sum.w);
            const std::uint32_t u0 = *reinterpret_cast<const std::uint32_t*>(&lo);
            const std::uint32_t u1 = *reinterpret_cast<const std::uint32_t*>(&hi);
            *reinterpret_cast<uint2*>(out + static_cast<std::size_t>(tok) * H + dim) = make_uint2(u0, u1);
        }
    }
}

// Legacy Family 1 helpers kept for reference if needed:
__device__ __forceinline__ uint2 ld_global_v2_prewait(const void* ptr) {
    uint2 v;
    asm volatile("ld.global.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void named_bar(int id, int count) {
    asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_arrive_cta(std::uint64_t* bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(sm90::shared_address(bar)) : "memory");
}

// ============================================================================
// Family 1 (T = 2..32): Zero-Quant Register-Preloaded FP8->BF16 mma.m16n8k16
// ============================================================================

template <typename ScaleT, int NT, int KW, int MaxSteps>
__global__ void __launch_bounds__(KW * 32) shared_gu_bf16_mma_preloaded_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const std::uint8_t* __restrict__ w_gu,
    const ScaleT* __restrict__ s_gu,
    __nv_bfloat16* __restrict__ h_bf16,
    int T,
    int H,
    int I,
    float swiglu_limit,
    bool prealigned_k128) {
    const int c0 = static_cast<int>(blockIdx.x) * 8;
    const int tid = static_cast<int>(threadIdx.x);
    const int kw = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int q = lane & 3;
    const int k_groups = H >> 5;
    const int n_blocks = (2 * I) >> 5;
    const int gb = c0 >> 5;
    const int ub = (I + c0) >> 5;

    const std::uint8_t* wg_row = w_gu + static_cast<std::size_t>(c0 + g) * H;
    const std::uint8_t* wu_row = w_gu + static_cast<std::size_t>(I + c0 + g) * H;

    uint2 wg_reg[MaxSteps];
    uint2 wu_reg[MaxSteps];
    ScaleT sg_reg[MaxSteps];
    ScaleT su_reg[MaxSteps];
#pragma unroll
    for (int s = 0; s < MaxSteps; ++s) {
        const int kb = kw + s * KW;
        if (kb < k_groups) {
            const std::size_t koff = static_cast<std::size_t>(kb) * 32 + q * 8;
            wg_reg[s] = ld_global_v2_prewait(wg_row + koff);
            wu_reg[s] = ld_global_v2_prewait(wu_row + koff);
            sg_reg[s] = fetch_smem_scale(s_gu, gb, kb, k_groups, n_blocks, prealigned_k128);
            su_reg[s] = fetch_smem_scale(s_gu, ub, kb, k_groups, n_blocks, prealigned_k128);
        }
    }

    pdl_wait();
    pdl_trigger();

    float acc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

#pragma unroll
    for (int s = 0; s < MaxSteps; ++s) {
        const int kb = kw + s * KW;
        if (kb < k_groups) {
            const uint4 wg_bf = dequant_fp8x8_to_bf16x8(wg_reg[s], sg_reg[s]);
            const uint4 wu_bf = dequant_fp8x8_to_bf16x8(wu_reg[s], su_reg[s]);
            const std::size_t x_koff = static_cast<std::size_t>(kb) * 32 + q * 8;

            uint4 xv[NT];
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int x_tok = 8 * nt + g;
                xv[nt] = (x_tok < T)
                             ? load_global_v4_nc(x_bf16 + static_cast<std::size_t>(x_tok) * H + x_koff)
                             : make_uint4(0u, 0u, 0u, 0u);
            }
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                mma_m16n8k16_bf16(acc[nt], wg_bf.x, wu_bf.x, wg_bf.y, wu_bf.y, xv[nt].x, xv[nt].y);
                mma_m16n8k16_bf16(acc[nt], wg_bf.z, wu_bf.z, wg_bf.w, wu_bf.w, xv[nt].z, xv[nt].w);
            }
        }
    }

    constexpr int kRowPad = NT * 8 + 1;
    __shared__ float sm_g[KW][8 * kRowPad];
    __shared__ float sm_u[KW][8 * kRowPad];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int col0 = 8 * nt + 2 * q;
        sm_g[kw][g * kRowPad + col0] = acc[nt][0];
        sm_g[kw][g * kRowPad + col0 + 1] = acc[nt][1];
        sm_u[kw][g * kRowPad + col0] = acc[nt][2];
        sm_u[kw][g * kRowPad + col0 + 1] = acc[nt][3];
    }
    __syncthreads();

    const int total = T * 8;
    for (int idx = tid; idx < total; idx += KW * 32) {
        const int tok = idx >> 3;
        const int ch = idx & 7;
        const int flat = ch * kRowPad + tok;
        float gv = sm_g[0][flat];
        float uv = sm_u[0][flat];
#pragma unroll
        for (int w = 1; w < KW; ++w) {
            gv += sm_g[w][flat];
            uv += sm_u[w][flat];
        }
        gv = bf16_round(gv);
        uv = bf16_round(uv);
        h_bf16[static_cast<std::size_t>(tok) * I + c0 + ch] =
            __float2bfloat16_rn(apply_swiglu_clamp(gv, uv, swiglu_limit));
    }
}

template <typename ScaleT, typename OutT, int NT, int MaxSteps>
__global__ void __launch_bounds__(256) shared_dn_bf16_mma_preloaded_kernel(
    const __nv_bfloat16* __restrict__ h_bf16,
    const std::uint8_t* __restrict__ w_dn,
    const ScaleT* __restrict__ s_dn,
    OutT* __restrict__ out,
    int T,
    int H,
    int I,
    bool prealigned_k128) {
    extern __shared__ __align__(16) __nv_bfloat16 h_sm[];
    __shared__ ScaleT s_row[2][32];
    __shared__ float sm_red[2][64][NT * 8 + 1];

    const int blk = static_cast<int>(blockIdx.x);
    const int base_n = blk * 64;
    const int k_groups = I >> 5;
    const int n_blocks = H >> 5;
    const int I_pad = I + 8;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rtile = warp >> 1;
    const int kw = warp & 1;
    const int g = lane >> 2;
    const int q = lane & 3;

    if (tid < k_groups) {
        s_row[0][tid] = fetch_smem_scale(s_dn, blk * 2 + 0, tid, k_groups, n_blocks, prealigned_k128);
        s_row[1][tid] = fetch_smem_scale(s_dn, blk * 2 + 1, tid, k_groups, n_blocks, prealigned_k128);
    }

    const int n0 = base_n + rtile * 16;
    const std::uint8_t* w0_row = w_dn + static_cast<std::size_t>(n0 + g) * I;
    const std::uint8_t* w1_row = w_dn + static_cast<std::size_t>(n0 + g + 8) * I;

    uint2 w0_reg[MaxSteps];
    uint2 w1_reg[MaxSteps];
#pragma unroll
    for (int s = 0; s < MaxSteps; ++s) {
        const int kb = kw + s * 2;
        if (kb < k_groups) {
            const std::size_t koff = static_cast<std::size_t>(kb) * 32 + q * 8;
            w0_reg[s] = ld_global_v2_prewait(w0_row + koff);
            w1_reg[s] = ld_global_v2_prewait(w1_row + koff);
        }
    }

    pdl_wait();
    pdl_trigger();

    const int vecs_per_row = I >> 3;
    const int total_vec8 = T * vecs_per_row;
    const uint4* h_src = reinterpret_cast<const uint4*>(h_bf16);
    for (int v = tid; v < total_vec8; v += 256) {
        const int r = v / vecs_per_row;
        const int c8 = v % vecs_per_row;
        *reinterpret_cast<uint4*>(h_sm + r * I_pad + c8 * 8) = load_global_v4_nc(h_src + v);
    }
    __syncthreads();

    float acc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

    const int sb_idx = rtile >> 1;
#pragma unroll
    for (int s = 0; s < MaxSteps; ++s) {
        const int kb = kw + s * 2;
        if (kb < k_groups) {
            const ScaleT sc = s_row[sb_idx][kb];
            const uint4 w0_bf = dequant_fp8x8_to_bf16x8(w0_reg[s], sc);
            const uint4 w1_bf = dequant_fp8x8_to_bf16x8(w1_reg[s], sc);
            const int h_koff = kb * 32 + q * 8;

#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int h_tok = 8 * nt + g;
                const uint4 hv = (h_tok < T)
                                     ? *reinterpret_cast<const uint4*>(h_sm + h_tok * I_pad + h_koff)
                                     : make_uint4(0u, 0u, 0u, 0u);
                mma_m16n8k16_bf16(acc[nt], w0_bf.x, w1_bf.x, w0_bf.y, w1_bf.y, hv.x, hv.y);
                mma_m16n8k16_bf16(acc[nt], w0_bf.z, w1_bf.z, w0_bf.w, w1_bf.w, hv.z, hv.w);
            }
        }
    }

    const int row0_loc = rtile * 16 + g;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int col0 = 8 * nt + 2 * q;
        sm_red[kw][row0_loc][col0] = acc[nt][0];
        sm_red[kw][row0_loc][col0 + 1] = acc[nt][1];
        sm_red[kw][row0_loc + 8][col0] = acc[nt][2];
        sm_red[kw][row0_loc + 8][col0 + 1] = acc[nt][3];
    }
    __syncthreads();

    const int total_out = T * 64;
    for (int idx = tid; idx < total_out; idx += 256) {
        const int tok = idx >> 6;
        const int r_loc = idx & 63;
        const float val = sm_red[0][r_loc][tok] + sm_red[1][r_loc][tok];
        OutT* dst = out + static_cast<std::size_t>(tok) * H + base_n + r_loc;
        if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
            *dst = __float2bfloat16_rn(val);
        } else {
            *dst = val;
        }
    }
}

// ============================================================================
// Family 2 (T = 33..8192): Persistent SM90a 2D TMA + FP8 QGMMA (m64n{64,128}k32)
// ============================================================================
// 2A. High-occupancy BF16 [T, H] -> MXFP8 E4M3 [T, H] + UE8M0 [T, H/32]
// 320 threads/CTA (10 warps): 2 consecutive lanes share one 32-elem group,
// each issuing 2 x uint4 BF16 loads (32 B) and 1 x uint4 FP8 store (16 B).
__global__ void __launch_bounds__(320) shared_quant_bf16_to_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    std::uint8_t* __restrict__ x_fp8,
    std::uint8_t* __restrict__ x_scale,
    int T,
    int H) {
    pdl_wait();
    pdl_trigger();

    const int tid = static_cast<int>(threadIdx.x);  // 0..319
    const int k_groups = H >> 5;                    // 160 for H=5120
    const int group = tid >> 1;                     // 0..159
    const int half = tid & 1;                       // 0..1 (16 elems each)
    if (group >= k_groups) return;

    for (int row = static_cast<int>(blockIdx.x); row < T; row += static_cast<int>(gridDim.x)) {
        const __nv_bfloat16* src = x_bf16 + static_cast<std::size_t>(row) * H + tid * 16;
        const uint4 r0 = load_global_v4_stream(src);
        const uint4 r1 = load_global_v4_stream(src + 8);
        const std::uint32_t words[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
        float y[16];
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            y[2 * i] = __uint_as_float(words[i] << 16);
            y[2 * i + 1] = __uint_as_float(words[i] & 0xffff0000u);
            amax = fmaxf(amax, fmaxf(fabsf(y[2 * i]), fabsf(y[2 * i + 1])));
        }
        amax = fmaxf(amax, __shfl_xor_sync(kFullMask, amax, 1));
        const std::uint32_t exp = ue8m0_exponent_f32(amax);
        const float inv = __uint_as_float((254u - exp) << 23);

        std::uint32_t out_w[4];
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float2 p0 = make_float2(__fmul_rn(y[4 * h + 0], inv), __fmul_rn(y[4 * h + 1], inv));
            const float2 p1 = make_float2(__fmul_rn(y[4 * h + 2], inv), __fmul_rn(y[4 * h + 3], inv));
            const __nv_fp8x2_storage_t c0 = __nv_cvt_float2_to_fp8x2(p0, __NV_SATFINITE, __NV_E4M3);
            const __nv_fp8x2_storage_t c1 = __nv_cvt_float2_to_fp8x2(p1, __NV_SATFINITE, __NV_E4M3);
            out_w[h] = static_cast<std::uint32_t>(c0) | (static_cast<std::uint32_t>(c1) << 16);
        }
        *reinterpret_cast<uint4*>(x_fp8 + static_cast<std::size_t>(row) * H + tid * 16) =
            make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
        if (half == 0) {
            x_scale[static_cast<std::size_t>(row) * k_groups + group] =
                static_cast<std::uint8_t>(exp);
        }
    }
}

// 2B. Stage 1: Persistent (KS=1) or Cluster-Split-K (KS=2,4) 2D TMA + FP8 QGMMA
template <int CW_, int BN_, int STAGES_, int KS_>
struct GuFp8QgmmaCfg {
    static constexpr int CW = CW_;
    static constexpr int BM = 64 * CW;
    static constexpr int BN = BN_;
    static constexpr int kOutChans = BN / 2;  // 32 or 64
    static constexpr int STAGES = STAGES_;
    static constexpr int KS = KS_;
    static constexpr int kThreads = 128 * (1 + CW);
    static constexpr int kProdRegs = 40;
    static constexpr int kConsRegs = (CW == 2) ? 232 : 240;
    static constexpr int kATxBytes = CW * 64 * 128;
    static constexpr int kBTxBytes = BN * 128;
    static constexpr int kTxBytes = kATxBytes + kBTxBytes;
    static constexpr int kEmptyArrivals = CW * 4;

    static_assert(BN == 64 || BN == 128);
    static_assert(KS == 1 || (CW == 1 && BN == 64 && KS <= 4));

    struct Smem {
        union {
            struct {
                alignas(1024) std::uint8_t a[STAGES][CW][64 * 128];
                alignas(1024) std::uint8_t b[STAGES][BN * 128];
            } pipe;
            alignas(1024) float epi_part[128][BN / 2];
        } u;
        std::uint64_t full[STAGES];
        std::uint64_t empty[STAGES];
    };
    static constexpr std::size_t kSmemBytes = sizeof(Smem) + 1024;
    static_assert(kSmemBytes <= 227 * 1024, "GuFp8Qgmma SMEM exceeds 227 KiB");
};

template <typename ScaleT>
struct GuFp8Params {
    CUtensorMap x_map;
    CUtensorMap w_map;
    const std::uint8_t* x_scale;
    const ScaleT* s_gu;
    std::uint8_t* h_fp8;
    std::uint8_t* h_scale;
    int T;
    int H;
    int I;
    int h_scale_stride;
    int num_n;
    int num_m;
    float swiglu_limit;
    bool x_scale_per_tok;
};

template <int BN>
__device__ __forceinline__ void promote_gu_block(
    wgmma::Accumulator<BN>& acc,
    const wgmma::Accumulator<BN>& tmp,
    float sfa0,
    float sfa1,
    const float (&sfb_g)[BN / 64],
    const float (&sfb_u)[BN / 64]) {
    constexpr int kBlocks = BN / 64;
    constexpr int kHalf = BN / 4;
#pragma unroll
    for (int blk = 0; blk < kBlocks; ++blk) {
        const float g0 = sfa0 * sfb_g[blk];
        const float g1 = sfa1 * sfb_g[blk];
        const float u0 = sfa0 * sfb_u[blk];
        const float u1 = sfa1 * sfb_u[blk];
        const int base = blk * 16;
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const int i = base + v * 4;
            acc.values[i + 0] = fmaf(tmp.values[i + 0], g0, acc.values[i + 0]);
            acc.values[i + 1] = fmaf(tmp.values[i + 1], g0, acc.values[i + 1]);
            acc.values[i + 2] = fmaf(tmp.values[i + 2], g1, acc.values[i + 2]);
            acc.values[i + 3] = fmaf(tmp.values[i + 3], g1, acc.values[i + 3]);
            acc.values[kHalf + i + 0] = fmaf(tmp.values[kHalf + i + 0], u0, acc.values[kHalf + i + 0]);
            acc.values[kHalf + i + 1] = fmaf(tmp.values[kHalf + i + 1], u0, acc.values[kHalf + i + 1]);
            acc.values[kHalf + i + 2] = fmaf(tmp.values[kHalf + i + 2], u1, acc.values[kHalf + i + 2]);
            acc.values[kHalf + i + 3] = fmaf(tmp.values[kHalf + i + 3], u1, acc.values[kHalf + i + 3]);
        }
    }
}

template <typename ScaleT, class C>
__global__ void __launch_bounds__(C::kThreads, 1) shared_gu_fp8_qgmma_kernel(const __grid_constant__ GuFp8Params<ScaleT> p) {
    extern __shared__ __align__(1024) unsigned char raw_smem[];
    auto& sm = *reinterpret_cast<typename C::Smem*>(
        (reinterpret_cast<std::uintptr_t>(raw_smem) + 1023u) & ~std::uintptr_t{1023u});

    const int tid = static_cast<int>(threadIdx.x);
    const int wg = tid >> 7;
    const int ltid = tid & 127;

    if (tid == 0) {
        sm90::prefetch_tensor_map(&p.x_map);
        sm90::prefetch_tensor_map(&p.w_map);
        for (int s = 0; s < C::STAGES; ++s) {
            sm90::mbarrier_init(&sm.full[s], 1);
            sm90::mbarrier_init(&sm.empty[s], C::kEmptyArrivals);
        }
        sm90::fence_barrier_init();
    }
    __syncthreads();

    pdl_wait();
    if (tid == 0) pdl_trigger();

    const int total_k_stages = p.H >> 7;  // 40
    const int stages_per_kz = total_k_stages / C::KS;
    const int k_groups = p.H >> 5;        // 160
    const int total_tiles = p.num_n * p.num_m;

    auto decode_tile = [&](int tile_idx, int& n_tile, int& m_tile) {
        if constexpr (C::KS > 1) {
            n_tile = static_cast<int>(blockIdx.x);
            m_tile = static_cast<int>(blockIdx.y);
        } else {
            m_tile = tile_idx / p.num_n;
            n_tile = tile_idx % p.num_n;
        }
    };

    const int kz = (C::KS > 1) ? static_cast<int>(blockIdx.z) : 0;
    const int ks_start = kz * stages_per_kz;
    const int tile_start = (C::KS > 1) ? 0 : static_cast<int>(blockIdx.x);
    const int tile_step = (C::KS > 1) ? total_tiles : static_cast<int>(gridDim.x);
    const int tile_end = (C::KS > 1) ? 1 : total_tiles;

    if (wg == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(C::kProdRegs) : "memory");
        if (ltid == 0) {
            const bool evict_w = (p.num_m == 1);
            const std::uint64_t evict = l2_policy_evict_first();
            int gstep = 0;
            for (int tile_idx = tile_start; tile_idx < tile_end; tile_idx += tile_step) {
                int n_tile, m_tile;
                decode_tile(tile_idx, n_tile, m_tile);
                const int c0 = n_tile * C::kOutChans;
                const int m0 = m_tile * C::BM;
                for (int step = 0; step < stages_per_kz; ++step, ++gstep) {
                    const int s = gstep % C::STAGES;
                    if (gstep >= C::STAGES) {
                        sm90::mbarrier_wait(&sm.empty[s], ((gstep / C::STAGES) - 1) & 1);
                    }
                    const int k0 = (ks_start + step) * 128;
                    sm90::mbarrier_arrive_expect_tx(&sm.full[s], C::kTxBytes);
#pragma unroll
                    for (int cw = 0; cw < C::CW; ++cw) {
                        sm90::tma_load_2d(sm.u.pipe.a[s][cw], &p.x_map, &sm.full[s], k0, m0 + cw * 64);
                    }
                    if (evict_w) {
                        tma_load_2d_evict_first(sm.u.pipe.b[s], &p.w_map, &sm.full[s], k0, c0, evict);
                        tma_load_2d_evict_first(sm.u.pipe.b[s] + C::kOutChans * 128, &p.w_map, &sm.full[s], k0, p.I + c0, evict);
                    } else {
                        sm90::tma_load_2d(sm.u.pipe.b[s], &p.w_map, &sm.full[s], k0, c0);
                        sm90::tma_load_2d(sm.u.pipe.b[s] + C::kOutChans * 128, &p.w_map, &sm.full[s], k0, p.I + c0);
                    }
                }
            }
        }
        if constexpr (C::KS > 1) {
            auto cluster = cooperative_groups::this_cluster();
            cluster.sync();
            cluster.sync();
            cluster.sync();
        }
        return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(C::kConsRegs) : "memory");
    const int cw = wg - 1;
    const int warp = ltid >> 5;
    const int lane = ltid & 31;
    const int quad = lane & 3;
    const int r_in_warp = lane >> 2;
    constexpr int kBlocks = C::BN / 64;
    constexpr int kHalf = C::BN / 4;

    int gstep = 0;
    for (int tile_idx = tile_start; tile_idx < tile_end; tile_idx += tile_step) {
        int n_tile, m_tile;
        decode_tile(tile_idx, n_tile, m_tile);
        const int c0 = n_tile * C::kOutChans;
        const int m0 = m_tile * C::BM;

        const int row0 = m0 + cw * 64 + warp * 16 + r_in_warp;
        const int row1 = row0 + 8;
        const bool v_r0 = (row0 < p.T);
        const bool v_r1 = (row1 < p.T);

        const std::uint8_t* x_sc0 = v_r0 ? (p.x_scale + static_cast<std::size_t>(row0) * k_groups) : nullptr;
        const std::uint8_t* x_sc1 = v_r1 ? (p.x_scale + static_cast<std::size_t>(row1) * k_groups) : nullptr;
        const int gb0 = c0 >> 5;
        const int ub0 = (p.I + c0) >> 5;

        wgmma::Accumulator<C::BN> acc;
#pragma unroll
        for (int i = 0; i < C::BN / 2; ++i) acc.values[i] = 0.0f;
        wgmma::Accumulator<C::BN> tmp0;
        wgmma::Accumulator<C::BN> tmp1;

        for (int step = 0; step < stages_per_kz; ++step, ++gstep) {
            const int s = gstep % C::STAGES;
            const std::uint32_t parity = (gstep / C::STAGES) & 1;
            const int kb0 = (ks_start + step) * 4;

            // Preload scales while waiting for TMA stage arrival.
            const std::uint32_t sa0_pack =
                v_r0 ? *reinterpret_cast<const std::uint32_t*>(x_sc0 + kb0) : 0u;
            const std::uint32_t sa1_pack =
                v_r1 ? *reinterpret_cast<const std::uint32_t*>(x_sc1 + kb0) : 0u;

            float sfa0[4], sfa1[4];
            float sfb_g[4][kBlocks], sfb_u[4][kBlocks];
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                sfa0[kk] = decode_ue8m0_fast(static_cast<std::uint8_t>((sa0_pack >> (8 * kk)) & 0xffu));
                sfa1[kk] = decode_ue8m0_fast(static_cast<std::uint8_t>((sa1_pack >> (8 * kk)) & 0xffu));
#pragma unroll
                for (int blk = 0; blk < kBlocks; ++blk) {
                    sfb_g[kk][blk] = decode_block_scale_fast(p.s_gu[static_cast<std::size_t>(gb0 + blk) * k_groups + kb0 + kk]);
                    sfb_u[kk][blk] = decode_block_scale_fast(p.s_gu[static_cast<std::size_t>(ub0 + blk) * k_groups + kb0 + kk]);
                }
            }

            sm90::mbarrier_wait(&sm.full[s], parity);
            const std::uint8_t* a_ptr = sm.u.pipe.a[s][cw];
            const std::uint8_t* b_ptr = sm.u.pipe.b[s];

            wgmma::fence();
            wgmma::Mma<C::BN>::template e4m3<wgmma::Accumulate::overwrite>(
                wgmma::make_shared_descriptor(a_ptr + 0, 16, 1024, wgmma::Swizzle::bytes_128),
                wgmma::make_shared_descriptor(b_ptr + 0, 16, 1024, wgmma::Swizzle::bytes_128),
                tmp0);
            wgmma::commit_group();

            wgmma::fence();
            wgmma::Mma<C::BN>::template e4m3<wgmma::Accumulate::overwrite>(
                wgmma::make_shared_descriptor(a_ptr + 32, 16, 1024, wgmma::Swizzle::bytes_128),
                wgmma::make_shared_descriptor(b_ptr + 32, 16, 1024, wgmma::Swizzle::bytes_128),
                tmp1);
            wgmma::commit_group();
            wgmma::wait_group<1>();
            promote_gu_block<C::BN>(acc, tmp0, sfa0[0], sfa1[0], sfb_g[0], sfb_u[0]);

            wgmma::fence();
            wgmma::Mma<C::BN>::template e4m3<wgmma::Accumulate::overwrite>(
                wgmma::make_shared_descriptor(a_ptr + 64, 16, 1024, wgmma::Swizzle::bytes_128),
                wgmma::make_shared_descriptor(b_ptr + 64, 16, 1024, wgmma::Swizzle::bytes_128),
                tmp0);
            wgmma::commit_group();
            wgmma::wait_group<1>();
            promote_gu_block<C::BN>(acc, tmp1, sfa0[1], sfa1[1], sfb_g[1], sfb_u[1]);

            wgmma::fence();
            wgmma::Mma<C::BN>::template e4m3<wgmma::Accumulate::overwrite>(
                wgmma::make_shared_descriptor(a_ptr + 96, 16, 1024, wgmma::Swizzle::bytes_128),
                wgmma::make_shared_descriptor(b_ptr + 96, 16, 1024, wgmma::Swizzle::bytes_128),
                tmp1);
            wgmma::commit_group();
            wgmma::wait_group<1>();
            promote_gu_block<C::BN>(acc, tmp0, sfa0[2], sfa1[2], sfb_g[2], sfb_u[2]);

            wgmma::wait_group<0>();
            if (lane == 0) {
                mbar_arrive_cta(&sm.empty[s]);
            }
            promote_gu_block<C::BN>(acc, tmp1, sfa0[3], sfa1[3], sfb_g[3], sfb_u[3]);
        }

        if constexpr (C::KS > 1) {
            auto cluster = cooperative_groups::this_cluster();
            cluster.sync();
#pragma unroll
            for (int i = 0; i < C::BN / 2; ++i) {
                sm.u.epi_part[ltid][i] = acc.values[i];
            }
            cluster.sync();
            if (kz != 0) {
                cluster.sync();
                return;
            }
#pragma unroll
            for (int r = 1; r < C::KS; ++r) {
                const float* peer = cluster.map_shared_rank(&sm.u.epi_part[0][0], r);
#pragma unroll
                for (int i = 0; i < C::BN / 2; ++i) {
                    acc.values[i] += peer[ltid * (C::BN / 2) + i];
                }
            }
            cluster.sync();
        }

        // Fused in-register SiluAndMulWithClamp + block-32 MXFP8 quantization.
#pragma unroll
        for (int blk = 0; blk < kBlocks; ++blk) {
            float h0[8], h1[8];
            float amax0 = 0.0f, amax1 = 0.0f;
            const int base = blk * 16;
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                const int i = base + v * 4;
                h0[2 * v + 0] = bf16_round(apply_swiglu_clamp(bf16_round(acc.values[i + 0]), bf16_round(acc.values[kHalf + i + 0]), p.swiglu_limit));
                h0[2 * v + 1] = bf16_round(apply_swiglu_clamp(bf16_round(acc.values[i + 1]), bf16_round(acc.values[kHalf + i + 1]), p.swiglu_limit));
                h1[2 * v + 0] = bf16_round(apply_swiglu_clamp(bf16_round(acc.values[i + 2]), bf16_round(acc.values[kHalf + i + 2]), p.swiglu_limit));
                h1[2 * v + 1] = bf16_round(apply_swiglu_clamp(bf16_round(acc.values[i + 3]), bf16_round(acc.values[kHalf + i + 3]), p.swiglu_limit));
                amax0 = fmaxf(amax0, fmaxf(fabsf(h0[2 * v + 0]), fabsf(h0[2 * v + 1])));
                amax1 = fmaxf(amax1, fmaxf(fabsf(h1[2 * v + 0]), fabsf(h1[2 * v + 1])));
            }
            amax0 = fmaxf(amax0, __shfl_xor_sync(kFullMask, amax0, 1));
            amax0 = fmaxf(amax0, __shfl_xor_sync(kFullMask, amax0, 2));
            amax1 = fmaxf(amax1, __shfl_xor_sync(kFullMask, amax1, 1));
            amax1 = fmaxf(amax1, __shfl_xor_sync(kFullMask, amax1, 2));

            const std::uint32_t e0 = ue8m0_exponent_f32(amax0);
            const std::uint32_t e1 = ue8m0_exponent_f32(amax1);
            const float inv0 = __uint_as_float((254u - e0) << 23);
            const float inv1 = __uint_as_float((254u - e1) << 23);

            const int grp = (c0 >> 5) + blk;
            const int col_base = c0 + blk * 32 + quad * 2;
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                const std::uint16_t q0 = __nv_cvt_float2_to_fp8x2(
                    make_float2(__fmul_rn(h0[2 * v + 0], inv0), __fmul_rn(h0[2 * v + 1], inv0)),
                    __NV_SATFINITE, __NV_E4M3);
                const std::uint16_t q1 = __nv_cvt_float2_to_fp8x2(
                    make_float2(__fmul_rn(h1[2 * v + 0], inv1), __fmul_rn(h1[2 * v + 1], inv1)),
                    __NV_SATFINITE, __NV_E4M3);
                if (v_r0) {
                    *reinterpret_cast<std::uint16_t*>(
                        p.h_fp8 + static_cast<std::size_t>(row0) * p.I + col_base + 8 * v) = q0;
                }
                if (v_r1) {
                    *reinterpret_cast<std::uint16_t*>(
                        p.h_fp8 + static_cast<std::size_t>(row1) * p.I + col_base + 8 * v) = q1;
                }
            }
            if (quad == 0) {
                if (v_r0) p.h_scale[static_cast<std::size_t>(row0) * p.h_scale_stride + grp] = static_cast<std::uint8_t>(e0);
                if (v_r1) p.h_scale[static_cast<std::size_t>(row1) * p.h_scale_stride + grp] = static_cast<std::uint8_t>(e1);
            }
        }
    }
}

// 2C. Stage 2: Persistent 2D TMA + FP8 QGMMA down_proj with coalesced 16B epilogue.
template <int CW_, int BN_, int STAGES_, typename OutT>
struct DnFp8QgmmaCfg {
    static constexpr int CW = CW_;
    static constexpr int BM = 64 * CW;
    static constexpr int BN = BN_;
    static constexpr int STAGES = STAGES_;
    static constexpr int kThreads = 128 * (1 + CW);
    static constexpr int kProdRegs = 40;
    static constexpr int kConsRegs = (CW == 2) ? 232 : 240;
    static constexpr int kATxBytes = CW * 64 * 128;
    static constexpr int kBTxBytes = BN * 128;
    static constexpr int kTxBytes = kATxBytes + kBTxBytes;
    static constexpr int kEmptyArrivals = CW * 4;

    static_assert(BN == 64 || BN == 128);

    static constexpr int kEpiRows = (sizeof(OutT) == 2 || BN == 64) ? 64 : 16;

    struct Smem {
        alignas(1024) std::uint8_t a[STAGES][CW][64 * 128];
        alignas(1024) std::uint8_t b[STAGES][BN * 128];
        alignas(16) OutT epi[CW][kEpiRows][BN];
        std::uint64_t full[STAGES];
        std::uint64_t empty[STAGES];
    };
    static constexpr std::size_t kSmemBytes = sizeof(Smem) + 1024;
    static_assert(kSmemBytes <= 227 * 1024, "DnFp8Qgmma SMEM exceeds 227 KiB");
};

template <typename ScaleT, typename OutT>
struct DnFp8Params {
    CUtensorMap h_map;
    CUtensorMap w_map;
    const std::uint8_t* h_scale;
    const ScaleT* s_dn;
    OutT* out;
    int T;
    int H;
    int I;
    int h_scale_stride;
    int num_n;
    int num_m;
};

template <int BN>
__device__ __forceinline__ void promote_dn_block(
    wgmma::Accumulator<BN>& acc,
    const wgmma::Accumulator<BN>& tmp,
    float sfa0,
    float sfa1,
    const float (&sfb)[BN / 32]) {
    constexpr int kBlocks = BN / 32;
#pragma unroll
    for (int blk = 0; blk < kBlocks; ++blk) {
        const float sc0 = sfa0 * sfb[blk];
        const float sc1 = sfa1 * sfb[blk];
        const int base = blk * 16;
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const int i = base + v * 4;
            acc.values[i + 0] = fmaf(tmp.values[i + 0], sc0, acc.values[i + 0]);
            acc.values[i + 1] = fmaf(tmp.values[i + 1], sc0, acc.values[i + 1]);
            acc.values[i + 2] = fmaf(tmp.values[i + 2], sc1, acc.values[i + 2]);
            acc.values[i + 3] = fmaf(tmp.values[i + 3], sc1, acc.values[i + 3]);
        }
    }
}

template <typename ScaleT, typename OutT, class C>
__global__ void __launch_bounds__(C::kThreads, 1) shared_dn_fp8_qgmma_kernel(const __grid_constant__ DnFp8Params<ScaleT, OutT> p) {
    extern __shared__ __align__(1024) unsigned char raw_smem[];
    auto& sm = *reinterpret_cast<typename C::Smem*>(
        (reinterpret_cast<std::uintptr_t>(raw_smem) + 1023u) & ~std::uintptr_t{1023u});

    const int tid = static_cast<int>(threadIdx.x);
    const int wg = tid >> 7;
    const int ltid = tid & 127;

    if (tid == 0) {
        sm90::prefetch_tensor_map(&p.h_map);
        sm90::prefetch_tensor_map(&p.w_map);
        for (int s = 0; s < C::STAGES; ++s) {
            sm90::mbarrier_init(&sm.full[s], 1);
            sm90::mbarrier_init(&sm.empty[s], C::kEmptyArrivals);
        }
        sm90::fence_barrier_init();
    }
    __syncthreads();

    pdl_wait();
    if (tid == 0) pdl_trigger();

    const int k_groups = p.I >> 5;
    const int k_stages = (p.I + 127) >> 7;  // 5 for I=576, 3 for I=288
    const int total_tiles = p.num_n * p.num_m;

    // 2D L2-swizzled tile scheduler (groups of 8 M-tiles sweep N to keep w_dn & h_fp8 in L2).
    auto decode_tile = [&](int tile_idx, int& n_tile, int& m_tile) {
        constexpr int kGroupM = 8;
        const int group_tiles = kGroupM * p.num_n;
        const int grp = tile_idx / group_tiles;
        const int first_m = grp * kGroupM;
        const int m_in_grp = min(kGroupM, p.num_m - first_m);
        const int rem = tile_idx - grp * group_tiles;
        n_tile = rem / m_in_grp;
        m_tile = first_m + (rem % m_in_grp);
    };

    if (wg == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(C::kProdRegs) : "memory");
        if (ltid == 0) {
            const bool evict_w = (p.num_m == 1);
            const std::uint64_t evict = l2_policy_evict_first();
            int gstep = 0;
            for (int tile_idx = static_cast<int>(blockIdx.x); tile_idx < total_tiles;
                 tile_idx += static_cast<int>(gridDim.x)) {
                int n_tile, m_tile;
                decode_tile(tile_idx, n_tile, m_tile);
                const int n0 = n_tile * C::BN;
                const int m0 = m_tile * C::BM;
                for (int ks = 0; ks < k_stages; ++ks, ++gstep) {
                    const int s = gstep % C::STAGES;
                    if (gstep >= C::STAGES) {
                        sm90::mbarrier_wait(&sm.empty[s], ((gstep / C::STAGES) - 1) & 1);
                    }
                    const int k0 = ks * 128;
                    sm90::mbarrier_arrive_expect_tx(&sm.full[s], C::kTxBytes);
#pragma unroll
                    for (int cw = 0; cw < C::CW; ++cw) {
                        sm90::tma_load_2d(sm.a[s][cw], &p.h_map, &sm.full[s], k0, m0 + cw * 64);
                    }
                    if (evict_w) {
                        tma_load_2d_evict_first(sm.b[s], &p.w_map, &sm.full[s], k0, n0, evict);
                    } else {
                        sm90::tma_load_2d(sm.b[s], &p.w_map, &sm.full[s], k0, n0);
                    }
                }
            }
        }
        return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(C::kConsRegs) : "memory");
    const int cw = wg - 1;
    const int warp = ltid >> 5;
    const int lane = ltid & 31;
    const int quad = lane & 3;
    const int r_in_warp = lane >> 2;
    const int bar_id = 1 + cw;
    constexpr int kBlocks = C::BN / 32;
    constexpr int kCols8 = C::BN / 8;

    int gstep = 0;
    for (int tile_idx = static_cast<int>(blockIdx.x); tile_idx < total_tiles;
         tile_idx += static_cast<int>(gridDim.x)) {
        int n_tile, m_tile;
        decode_tile(tile_idx, n_tile, m_tile);
        const int n0 = n_tile * C::BN;
        const int m0 = m_tile * C::BM;

        const int row0 = m0 + cw * 64 + warp * 16 + r_in_warp;
        const int row1 = row0 + 8;
        const bool v_r0 = (row0 < p.T);
        const bool v_r1 = (row1 < p.T);
        const std::uint8_t* h_sc0 = v_r0 ? (p.h_scale + static_cast<std::size_t>(row0) * p.h_scale_stride) : nullptr;
        const std::uint8_t* h_sc1 = v_r1 ? (p.h_scale + static_cast<std::size_t>(row1) * p.h_scale_stride) : nullptr;
        const int nb0 = n0 >> 5;

        wgmma::Accumulator<C::BN> acc;
#pragma unroll
        for (int i = 0; i < C::BN / 2; ++i) acc.values[i] = 0.0f;
        wgmma::Accumulator<C::BN> tmp0;
        wgmma::Accumulator<C::BN> tmp1;

        for (int ks = 0; ks < k_stages; ++ks, ++gstep) {
            const int s = gstep % C::STAGES;
            const std::uint32_t parity = (gstep / C::STAGES) & 1;
            const int kb0 = ks * 4;
            const int rem = k_groups - kb0;

            const std::uint32_t sa0_pack =
                v_r0 ? *reinterpret_cast<const std::uint32_t*>(h_sc0 + kb0) : 0u;
            const std::uint32_t sa1_pack =
                v_r1 ? *reinterpret_cast<const std::uint32_t*>(h_sc1 + kb0) : 0u;

            if (rem >= 4) {
                float sfa0[4], sfa1[4];
                float sfb[4][kBlocks];
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    sfa0[kk] = decode_ue8m0_fast(static_cast<std::uint8_t>((sa0_pack >> (8 * kk)) & 0xffu));
                    sfa1[kk] = decode_ue8m0_fast(static_cast<std::uint8_t>((sa1_pack >> (8 * kk)) & 0xffu));
#pragma unroll
                    for (int blk = 0; blk < kBlocks; ++blk) {
                        sfb[kk][blk] = decode_block_scale_fast(p.s_dn[static_cast<std::size_t>(nb0 + blk) * k_groups + kb0 + kk]);
                    }
                }

                sm90::mbarrier_wait(&sm.full[s], parity);
                const std::uint8_t* a_ptr = sm.a[s][cw];
                const std::uint8_t* b_ptr = sm.b[s];

                wgmma::fence();
                wgmma::Mma<C::BN>::template e4m3<wgmma::Accumulate::overwrite>(
                    wgmma::make_shared_descriptor(a_ptr + 0, 16, 1024, wgmma::Swizzle::bytes_128),
                    wgmma::make_shared_descriptor(b_ptr + 0, 16, 1024, wgmma::Swizzle::bytes_128),
                    tmp0);
                wgmma::commit_group();

                wgmma::fence();
                wgmma::Mma<C::BN>::template e4m3<wgmma::Accumulate::overwrite>(
                    wgmma::make_shared_descriptor(a_ptr + 32, 16, 1024, wgmma::Swizzle::bytes_128),
                    wgmma::make_shared_descriptor(b_ptr + 32, 16, 1024, wgmma::Swizzle::bytes_128),
                    tmp1);
                wgmma::commit_group();
                wgmma::wait_group<1>();
                promote_dn_block<C::BN>(acc, tmp0, sfa0[0], sfa1[0], sfb[0]);

                wgmma::fence();
                wgmma::Mma<C::BN>::template e4m3<wgmma::Accumulate::overwrite>(
                    wgmma::make_shared_descriptor(a_ptr + 64, 16, 1024, wgmma::Swizzle::bytes_128),
                    wgmma::make_shared_descriptor(b_ptr + 64, 16, 1024, wgmma::Swizzle::bytes_128),
                    tmp0);
                wgmma::commit_group();
                wgmma::wait_group<1>();
                promote_dn_block<C::BN>(acc, tmp1, sfa0[1], sfa1[1], sfb[1]);

                wgmma::fence();
                wgmma::Mma<C::BN>::template e4m3<wgmma::Accumulate::overwrite>(
                    wgmma::make_shared_descriptor(a_ptr + 96, 16, 1024, wgmma::Swizzle::bytes_128),
                    wgmma::make_shared_descriptor(b_ptr + 96, 16, 1024, wgmma::Swizzle::bytes_128),
                    tmp1);
                wgmma::commit_group();
                wgmma::wait_group<1>();
                promote_dn_block<C::BN>(acc, tmp0, sfa0[2], sfa1[2], sfb[2]);

                wgmma::wait_group<0>();
                if (lane == 0) {
                    mbar_arrive_cta(&sm.empty[s]);
                }
                promote_dn_block<C::BN>(acc, tmp1, sfa0[3], sfa1[3], sfb[3]);
            } else {
                sm90::mbarrier_wait(&sm.full[s], parity);
                const std::uint8_t* a_ptr = sm.a[s][cw];
                const std::uint8_t* b_ptr = sm.b[s];
                for (int kk = 0; kk < rem; ++kk) {
                    const float sa0 = decode_ue8m0_fast(static_cast<std::uint8_t>((sa0_pack >> (8 * kk)) & 0xffu));
                    const float sa1 = decode_ue8m0_fast(static_cast<std::uint8_t>((sa1_pack >> (8 * kk)) & 0xffu));
                    float sfb[kBlocks];
#pragma unroll
                    for (int blk = 0; blk < kBlocks; ++blk) {
                        sfb[blk] = decode_block_scale_fast(p.s_dn[static_cast<std::size_t>(nb0 + blk) * k_groups + kb0 + kk]);
                    }
                    wgmma::fence();
                    wgmma::Mma<C::BN>::template e4m3<wgmma::Accumulate::overwrite>(
                        wgmma::make_shared_descriptor(a_ptr + kk * 32, 16, 1024, wgmma::Swizzle::bytes_128),
                        wgmma::make_shared_descriptor(b_ptr + kk * 32, 16, 1024, wgmma::Swizzle::bytes_128),
                        tmp0);
                    wgmma::commit_group();
                    wgmma::wait_group<0>();
                    promote_dn_block<C::BN>(acc, tmp0, sa0, sa1, sfb);
                }
                if (lane == 0) {
                    mbar_arrive_cta(&sm.empty[s]);
                }
            }
        }

        // Coalesced 16B (uint4) epilogue via SMEM staging (overlapped with producer TMA of next tile!).
        constexpr int kElemsPerVec = 16 / sizeof(OutT);  // 8 (BF16) or 4 (FP32)
        constexpr int kVecsPerRow = C::BN / kElemsPerVec;
        if constexpr (C::kEpiRows == 64) {
            // All 4 warps write their 16 rows in parallel -> single barrier + unbroken uint4 burst!
            const int wr0 = warp * 16 + r_in_warp;
#pragma unroll
            for (int j = 0; j < kCols8; ++j) {
                const int col0 = 8 * j + 2 * quad;
                if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
                    const __nv_bfloat162 b0 = __floats2bfloat162_rn(acc.values[4 * j + 0], acc.values[4 * j + 1]);
                    const __nv_bfloat162 b1 = __floats2bfloat162_rn(acc.values[4 * j + 2], acc.values[4 * j + 3]);
                    *reinterpret_cast<std::uint32_t*>(&sm.epi[cw][wr0][col0]) =
                        *reinterpret_cast<const std::uint32_t*>(&b0);
                    *reinterpret_cast<std::uint32_t*>(&sm.epi[cw][wr0 + 8][col0]) =
                        *reinterpret_cast<const std::uint32_t*>(&b1);
                } else {
                    *reinterpret_cast<float2*>(&sm.epi[cw][wr0][col0]) =
                        make_float2(acc.values[4 * j + 0], acc.values[4 * j + 1]);
                    *reinterpret_cast<float2*>(&sm.epi[cw][wr0 + 8][col0]) =
                        make_float2(acc.values[4 * j + 2], acc.values[4 * j + 3]);
                }
            }
            named_bar(bar_id, 128);
            constexpr int kTotalVecs = 64 * kVecsPerRow;
#pragma unroll
            for (int v = ltid; v < kTotalVecs; v += 128) {
                const int lr = v / kVecsPerRow;
                const int vc = v % kVecsPerRow;
                const int gr = m0 + cw * 64 + lr;
                if (gr < p.T) {
                    *reinterpret_cast<uint4*>(
                        p.out + static_cast<std::size_t>(gr) * p.H + n0 + vc * kElemsPerVec) =
                        *reinterpret_cast<const uint4*>(&sm.epi[cw][lr][vc * kElemsPerVec]);
                }
            }
            named_bar(bar_id, 128);
        } else {
            constexpr int kTotalVecs = 16 * kVecsPerRow;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                if (warp == w) {
#pragma unroll
                    for (int j = 0; j < kCols8; ++j) {
                        const int col0 = 8 * j + 2 * quad;
                        if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
                            const __nv_bfloat162 b0 = __floats2bfloat162_rn(acc.values[4 * j + 0], acc.values[4 * j + 1]);
                            const __nv_bfloat162 b1 = __floats2bfloat162_rn(acc.values[4 * j + 2], acc.values[4 * j + 3]);
                            *reinterpret_cast<std::uint32_t*>(&sm.epi[cw][r_in_warp][col0]) =
                                *reinterpret_cast<const std::uint32_t*>(&b0);
                            *reinterpret_cast<std::uint32_t*>(&sm.epi[cw][r_in_warp + 8][col0]) =
                                *reinterpret_cast<const std::uint32_t*>(&b1);
                        } else {
                            *reinterpret_cast<float2*>(&sm.epi[cw][r_in_warp][col0]) =
                                make_float2(acc.values[4 * j + 0], acc.values[4 * j + 1]);
                            *reinterpret_cast<float2*>(&sm.epi[cw][r_in_warp + 8][col0]) =
                                make_float2(acc.values[4 * j + 2], acc.values[4 * j + 3]);
                        }
                    }
                }
                named_bar(bar_id, 128);
                for (int v = ltid; v < kTotalVecs; v += 128) {
                    const int lr = v / kVecsPerRow;
                    const int vc = v % kVecsPerRow;
                    const int gr = m0 + cw * 64 + w * 16 + lr;
                    if (gr < p.T) {
                        *reinterpret_cast<uint4*>(
                            p.out + static_cast<std::size_t>(gr) * p.H + n0 + vc * kElemsPerVec) =
                            *reinterpret_cast<const uint4*>(&sm.epi[cw][lr][vc * kElemsPerVec]);
                    }
                }
                named_bar(bar_id, 128);
            }
        }
    }
}

void make_u8_tma_map(CUtensorMap* map, const void* ptr, int rows, int cols, int box_rows, int box_cols) {
    const cuuint64_t global_dim[2] = {
        static_cast<cuuint64_t>(cols),
        static_cast<cuuint64_t>(rows),
    };
    const cuuint64_t global_strides[1] = {
        static_cast<cuuint64_t>(cols),
    };
    const cuuint32_t box_dim[2] = {
        static_cast<cuuint32_t>(box_cols),
        static_cast<cuuint32_t>(box_rows),
    };
    const cuuint32_t elem_strides[2] = {1, 1};
    const CUresult res = cuTensorMapEncodeTiled(
        map,
        CU_TENSOR_MAP_DATA_TYPE_UINT8,
        2,
        const_cast<void*>(ptr),
        global_dim,
        global_strides,
        box_dim,
        elem_strides,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(res == CUDA_SUCCESS, "shared_mlp_tc: cuTensorMapEncodeTiled(UINT8) failed with code ", static_cast<int>(res));
}

template <auto Kernel, int SmemBytes>
void ensure_smem_attr(int device) {
    static std::mutex mu;
    static std::unordered_set<int> prepared;
    std::lock_guard<std::mutex> lock(mu);
    if (prepared.count(device) > 0) return;
    const cudaError_t err =
        cudaFuncSetAttribute(Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SmemBytes);
    TORCH_CHECK(err == cudaSuccess, "shared_mlp_tc: cudaFuncSetAttribute(", SmemBytes, ") failed: ",
                cudaGetErrorString(err));
    prepared.insert(device);
}

int get_sm_count(int device) {
    static std::mutex mu;
    static std::array<int, 64> counts{};
    std::lock_guard<std::mutex> lock(mu);
    if (counts[device] == 0) {
        int sms = 132;
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
        counts[device] = sms > 0 ? sms : 132;
    }
    return counts[device];
}

struct TcScratch {
    std::mutex mu;
    bool primary_stream_bound = false;
    cudaStream_t primary_stream = nullptr;
    at::Tensor buf;
    at::Tensor cnt;
    std::size_t cap_bytes = 0;
    std::unordered_map<std::uintptr_t, at::Tensor> extra_cnts;
    // Keep replaced scratch buffers alive so captured CUDA Graphs never UAF on growth.
    std::vector<at::Tensor> retired_bufs;
};

int* get_tc_counters(int device, cudaStream_t stream, at::Tensor& cnt_holder) {
    static constexpr int kMaxDevs = 64;
    static auto* table = new std::array<TcScratch, kMaxDevs>();
    TORCH_CHECK(device >= 0 && device < kMaxDevs, "shared_mlp_tc: invalid device ", device);
    auto& st = (*table)[device];

    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    (void)cudaStreamIsCapturing(stream, &cap_status);
    const bool capturing = (cap_status != cudaStreamCaptureStatusNone);
    const auto cnt_opts =
        at::TensorOptions().dtype(at::kInt).device(at::Device(at::kCUDA, static_cast<c10::DeviceIndex>(device)));

    if (capturing) {
        cnt_holder = at::zeros({256}, cnt_opts);
        return cnt_holder.data_ptr<int>();
    }

    std::lock_guard<std::mutex> lock(st.mu);
    if (!st.primary_stream_bound) {
        st.primary_stream = stream;
        st.primary_stream_bound = true;
    }
    if (st.primary_stream == stream) {
        if (!st.cnt.defined()) {
            st.cnt = at::zeros({256}, cnt_opts);
        }
        return st.cnt.data_ptr<int>();
    }
    const std::uintptr_t key = reinterpret_cast<std::uintptr_t>(stream);
    auto it = st.extra_cnts.find(key);
    if (it == st.extra_cnts.end()) {
        it = st.extra_cnts.emplace(key, at::zeros({256}, cnt_opts)).first;
    }
    return it->second.data_ptr<int>();
}

std::uint8_t* get_tc_scratch(int device, std::size_t need_bytes, cudaStream_t stream, at::Tensor& holder) {
    static constexpr int kMaxDevs = 64;
    static auto* table = new std::array<TcScratch, kMaxDevs>();
    TORCH_CHECK(device >= 0 && device < kMaxDevs, "shared_mlp_tc: invalid device ", device);
    auto& st = (*table)[device];

    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    (void)cudaStreamIsCapturing(stream, &cap_status);
    const bool capturing = (cap_status != cudaStreamCaptureStatusNone);

    const auto opts = at::TensorOptions().dtype(at::kByte).device(at::Device(at::kCUDA, static_cast<c10::DeviceIndex>(device)));
    if (capturing) {
        holder = at::empty({static_cast<int64_t>(need_bytes)}, opts);
        return holder.data_ptr<std::uint8_t>();
    }
    std::lock_guard<std::mutex> lock(st.mu);
    if (!st.primary_stream_bound) {
        st.primary_stream = stream;
        st.primary_stream_bound = true;
    }
    if (st.primary_stream != stream) {
        holder = at::empty({static_cast<int64_t>(need_bytes)}, opts);
        return holder.data_ptr<std::uint8_t>();
    }
    if (st.cap_bytes >= need_bytes && st.buf.defined()) {
        return st.buf.data_ptr<std::uint8_t>();
    }
    const std::size_t alloc = std::max<std::size_t>(need_bytes, std::size_t{64u} * 1024u * 1024u);
    if (st.buf.defined()) {
        st.retired_bufs.push_back(std::move(st.buf));
    }
    st.buf = at::empty({static_cast<int64_t>(alloc)}, opts);
    st.cap_bytes = alloc;
    return st.buf.data_ptr<std::uint8_t>();
}

inline std::size_t align_up(std::size_t n, std::size_t a) {
    return (n + a - 1) & ~(a - 1);
}

template <typename ScaleT, int NT, int KW>
__global__ void __launch_bounds__(KW * 32) shared_gu_smem_mma_ch4_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const std::uint8_t* __restrict__ w_gu,
    const ScaleT* __restrict__ s_gu,
    __nv_bfloat16* __restrict__ h_bf16,
    int T,
    int H,
    int I,
    float swiglu_limit,
    bool prealigned_k128);

template <typename ScaleT, typename OutT, int NT>
void launch_small_t_bf16_mma_u4_pair(
    const __nv_bfloat16* x_bf16,
    const std::uint8_t* w_gu,
    const ScaleT* s_gu,
    const std::uint8_t* w_dn,
    const ScaleT* s_dn,
    __nv_bfloat16* h_bf16,
    float* part_buf,
    int* block_cnt,
    OutT* out,
    int T,
    int H,
    int I,
    float swiglu_limit,
    bool prealigned_k128,
    int device,
    cudaStream_t stream) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;

    // Stage 1: 512B-coalesced TMA L2::evict_first weight-to-SMEM BF16 MMA (ZERO weight registers!).
    // 72 CTAs (TP8: 72 zero-Split-K ch4 CTAs; TP4: 72 x KS=1 CTAs) leave 60 SMs free for
    // PDL-overlapped Stage 2 (80 CTAs) to preload W_dn concurrently!
    {
        cudaLaunchConfig_t cfg{};
        cfg.stream = stream;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        cudaError_t err = cudaSuccess;
        const int n_blks = I / 8;
        if constexpr (NT <= 2) {
            if (I == 288 && H == 5120) {
                constexpr int kKw = 16;
                const std::size_t w_bytes = 8u * static_cast<std::size_t>(H + 16);
                const std::size_t r_bytes = static_cast<std::size_t>(kKw) * (NT * 8) * 9u * sizeof(float);
                const std::size_t smem = std::max(w_bytes, r_bytes);
                cfg.gridDim = dim3(static_cast<unsigned>(I / 4));
                cfg.blockDim = dim3(kKw * 32u);
                cfg.dynamicSmemBytes = smem;
                err = cudaLaunchKernelEx(
                    &cfg, shared_gu_smem_mma_ch4_kernel<ScaleT, NT, kKw>,
                    x_bf16, w_gu, s_gu, h_bf16, T, H, I, swiglu_limit, prealigned_k128);
                TORCH_CHECK(err == cudaSuccess, "shared_gu_smem_mma_ch4 launch failed: ", cudaGetErrorString(err));
            } else if (n_blks <= 40 && n_blks * 2 <= 256) {
                constexpr int kKw = 8;
                constexpr int kKs = 2;
                const std::size_t w_bytes = 16u * static_cast<std::size_t>(H / kKs + 16);
                const std::size_t r_bytes = static_cast<std::size_t>(kKw) * 16u * (NT * 8 + 1) * sizeof(float);
                const std::size_t smem = std::max(w_bytes, r_bytes);
                ensure_smem_attr<&shared_gu_smem_mma_kernel<ScaleT, NT, kKw, kKs>, 96 * 1024>(device);
                cfg.gridDim = dim3(static_cast<unsigned>(n_blks), static_cast<unsigned>(kKs), 1u);
                cfg.blockDim = dim3(kKw * 32u);
                cfg.dynamicSmemBytes = smem;
                err = cudaLaunchKernelEx(
                    &cfg, shared_gu_smem_mma_kernel<ScaleT, NT, kKw, kKs>,
                    x_bf16, w_gu, s_gu, h_bf16, part_buf, block_cnt, T, H, I, swiglu_limit, prealigned_k128);
                TORCH_CHECK(err == cudaSuccess, "shared_gu_smem_mma launch failed: ", cudaGetErrorString(err));
            } else {
                constexpr int kKw = 16;
                constexpr int kKs = 1;
                const std::size_t w_bytes = 16u * static_cast<std::size_t>(H + 16);
                const std::size_t r_bytes = static_cast<std::size_t>(kKw) * 16u * (NT * 8 + 1) * sizeof(float);
                const std::size_t smem = std::max(w_bytes, r_bytes);
                ensure_smem_attr<&shared_gu_smem_mma_kernel<ScaleT, NT, kKw, kKs>, 128 * 1024>(device);
                cfg.gridDim = dim3(static_cast<unsigned>(n_blks), 1u, 1u);
                cfg.blockDim = dim3(kKw * 32u);
                cfg.dynamicSmemBytes = smem;
                err = cudaLaunchKernelEx(
                    &cfg, shared_gu_smem_mma_kernel<ScaleT, NT, kKw, kKs>,
                    x_bf16, w_gu, s_gu, h_bf16, part_buf, block_cnt, T, H, I, swiglu_limit, prealigned_k128);
                TORCH_CHECK(err == cudaSuccess, "shared_gu_smem_mma launch failed: ", cudaGetErrorString(err));
            }
        } else if (n_blks <= 40 && n_blks * 2 <= 256) {
            constexpr int kKw = 8;
            constexpr int kKs = 2;
            const std::size_t w_bytes = 16u * static_cast<std::size_t>(H / kKs + 16);
            const std::size_t r_bytes = static_cast<std::size_t>(kKw) * 16u * (NT * 8 + 1) * sizeof(float);
            const std::size_t smem = std::max(w_bytes, r_bytes);
            ensure_smem_attr<&shared_gu_smem_mma_kernel<ScaleT, NT, kKw, kKs>, 96 * 1024>(device);
            cfg.gridDim = dim3(static_cast<unsigned>(n_blks), static_cast<unsigned>(kKs), 1u);
            cfg.blockDim = dim3(kKw * 32u);
            cfg.dynamicSmemBytes = smem;
            err = cudaLaunchKernelEx(
                &cfg, shared_gu_smem_mma_kernel<ScaleT, NT, kKw, kKs>,
                x_bf16, w_gu, s_gu, h_bf16, part_buf, block_cnt, T, H, I, swiglu_limit, prealigned_k128);
            TORCH_CHECK(err == cudaSuccess, "shared_gu_smem_mma launch failed: ", cudaGetErrorString(err));
        } else {
            constexpr int kKw = 16;
            constexpr int kKs = 1;
            const std::size_t w_bytes = 16u * static_cast<std::size_t>(H + 16);
            const std::size_t r_bytes = static_cast<std::size_t>(kKw) * 16u * (NT * 8 + 1) * sizeof(float);
            const std::size_t smem = std::max(w_bytes, r_bytes);
            ensure_smem_attr<&shared_gu_smem_mma_kernel<ScaleT, NT, kKw, kKs>, 128 * 1024>(device);
            cfg.gridDim = dim3(static_cast<unsigned>(n_blks), 1u, 1u);
            cfg.blockDim = dim3(kKw * 32u);
            cfg.dynamicSmemBytes = smem;
            err = cudaLaunchKernelEx(
                &cfg, shared_gu_smem_mma_kernel<ScaleT, NT, kKw, kKs>,
                x_bf16, w_gu, s_gu, h_bf16, part_buf, block_cnt, T, H, I, swiglu_limit, prealigned_k128);
            TORCH_CHECK(err == cudaSuccess, "shared_gu_smem_mma launch failed: ", cudaGetErrorString(err));
        }
    }

    // Stage 2: 1-shot contiguous TMA L2::evict_first W_dn-to-SMEM BF16 MMA (80 CTAs x 64 rows -> 1 wave!).
    {
        constexpr int kRows = 64;
        const std::size_t w_bytes = align_up(static_cast<std::size_t>(kRows) * static_cast<std::size_t>(I + 16), 16);
        const std::size_t h_bytes = static_cast<std::size_t>(T) * (I + 16) * sizeof(__nv_bfloat16);
        const std::size_t r_bytes = 2u * static_cast<std::size_t>(kRows) * static_cast<std::size_t>(NT * 8 + 1) * sizeof(float);
        const std::size_t dyn_bytes = std::max(w_bytes + h_bytes, r_bytes);
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(static_cast<unsigned>(H / kRows));
        cfg.blockDim = dim3((kRows / 16) * 2 * 32);
        cfg.dynamicSmemBytes = dyn_bytes;
        cfg.stream = stream;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        ensure_smem_attr<&shared_dn_smem_mma_kernel<ScaleT, OutT, NT, kRows>, 160 * 1024>(device);
        const cudaError_t err = cudaLaunchKernelEx(
            &cfg, shared_dn_smem_mma_kernel<ScaleT, OutT, NT, kRows>,
            h_bf16, w_dn, s_dn, out, T, H, I, prealigned_k128);
        TORCH_CHECK(err == cudaSuccess, "shared_dn_smem_mma launch failed: ", cudaGetErrorString(err));
    }
}

template <typename ScaleT, typename OutT, int NT>
void launch_small_t_bf16_mma_pair(
    const __nv_bfloat16* x_bf16,
    const std::uint8_t* w_gu,
    const ScaleT* s_gu,
    const std::uint8_t* w_dn,
    const ScaleT* s_dn,
    __nv_bfloat16* h_bf16,
    OutT* out,
    int T,
    int H,
    int I,
    float swiglu_limit,
    bool prealigned_k128,
    int device,
    cudaStream_t stream) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;

    {
        constexpr int kKw = (NT <= 4) ? 16 : 8;
        constexpr int kMaxS = (160 + kKw - 1) / kKw;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(static_cast<unsigned>(I / 8));
        cfg.blockDim = dim3(kKw * 32);
        cfg.stream = stream;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        const cudaError_t err = cudaLaunchKernelEx(
            &cfg, shared_gu_bf16_mma_preloaded_kernel<ScaleT, NT, kKw, kMaxS>,
            x_bf16, w_gu, s_gu, h_bf16, T, H, I, swiglu_limit, prealigned_k128);
        TORCH_CHECK(err == cudaSuccess, "shared_gu_bf16_mma launch failed: ", cudaGetErrorString(err));
    }

    {
        const std::size_t dyn_bytes = static_cast<std::size_t>(T) * (I + 8) * sizeof(__nv_bfloat16);
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(static_cast<unsigned>(H / 64));
        cfg.blockDim = dim3(256);
        cfg.dynamicSmemBytes = dyn_bytes;
        cfg.stream = stream;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        cudaError_t err = cudaSuccess;
        if (I <= 384) {
            if constexpr (NT >= 4) {
                ensure_smem_attr<&shared_dn_bf16_mma_preloaded_kernel<ScaleT, OutT, NT, 5>, 96 * 1024>(device);
            }
            err = cudaLaunchKernelEx(
                &cfg, shared_dn_bf16_mma_preloaded_kernel<ScaleT, OutT, NT, 5>,
                h_bf16, w_dn, s_dn, out, T, H, I, prealigned_k128);
        } else {
            if constexpr (NT >= 4) {
                ensure_smem_attr<&shared_dn_bf16_mma_preloaded_kernel<ScaleT, OutT, NT, 9>, 96 * 1024>(device);
            }
            err = cudaLaunchKernelEx(
                &cfg, shared_dn_bf16_mma_preloaded_kernel<ScaleT, OutT, NT, 9>,
                h_bf16, w_dn, s_dn, out, T, H, I, prealigned_k128);
        }
        TORCH_CHECK(err == cudaSuccess, "shared_dn_bf16_mma launch failed: ", cudaGetErrorString(err));
    }
}

template <typename ScaleT, class C1>
void launch_gu_qgmma(GuFp8Params<ScaleT>& p1, int T, int I, int sms, int device, cudaStream_t stream) {
    ensure_smem_attr<&shared_gu_fp8_qgmma_kernel<ScaleT, C1>, static_cast<int>(C1::kSmemBytes)>(device);
    p1.num_n = I / C1::kOutChans;
    p1.num_m = (T + C1::BM - 1) / C1::BM;

    cudaLaunchConfig_t cfg{};
    if constexpr (C1::KS > 1) {
        cfg.gridDim = dim3(
            static_cast<unsigned>(p1.num_n),
            static_cast<unsigned>(p1.num_m),
            static_cast<unsigned>(C1::KS));
    } else {
        cfg.gridDim = dim3(static_cast<unsigned>(std::min(p1.num_n * p1.num_m, sms)));
    }
    cfg.blockDim = dim3(C1::kThreads);
    cfg.dynamicSmemBytes = C1::kSmemBytes;
    cfg.stream = stream;

    cudaLaunchAttribute attrs[2];
    int na = 0;
    attrs[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[na].val.programmaticStreamSerializationAllowed = 1;
    ++na;
    if constexpr (C1::KS > 1) {
        attrs[na].id = cudaLaunchAttributeClusterDimension;
        attrs[na].val.clusterDim.x = 1;
        attrs[na].val.clusterDim.y = 1;
        attrs[na].val.clusterDim.z = C1::KS;
        ++na;
    }
    cfg.attrs = attrs;
    cfg.numAttrs = na;
    const cudaError_t err = cudaLaunchKernelEx(&cfg, shared_gu_fp8_qgmma_kernel<ScaleT, C1>, p1);
    TORCH_CHECK(err == cudaSuccess, "shared_gu_fp8_qgmma launch failed: ", cudaGetErrorString(err));
}

template <typename ScaleT, typename OutT, class C2>
void launch_dn_qgmma(DnFp8Params<ScaleT, OutT>& p2, int T, int H, int sms, int device, cudaStream_t stream) {
    ensure_smem_attr<&shared_dn_fp8_qgmma_kernel<ScaleT, OutT, C2>, static_cast<int>(C2::kSmemBytes)>(device);
    p2.num_n = H / C2::BN;
    p2.num_m = (T + C2::BM - 1) / C2::BM;

    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(static_cast<unsigned>(std::min(p2.num_n * p2.num_m, sms)));
    cfg.blockDim = dim3(C2::kThreads);
    cfg.dynamicSmemBytes = C2::kSmemBytes;
    cfg.stream = stream;

    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    const cudaError_t err = cudaLaunchKernelEx(&cfg, shared_dn_fp8_qgmma_kernel<ScaleT, OutT, C2>, p2);
    TORCH_CHECK(err == cudaSuccess, "shared_dn_fp8_qgmma launch failed: ", cudaGetErrorString(err));
}

template <typename ScaleT, typename OutT>
void launch_wide_t_fp8_qgmma(
    const __nv_bfloat16* x_bf16,
    const std::uint8_t* w_gu,
    const ScaleT* s_gu,
    const std::uint8_t* w_dn,
    const ScaleT* s_dn,
    OutT* out,
    int T,
    int H,
    int I,
    float swiglu_limit,
    int device,
    cudaStream_t stream) {
    const int sms = get_sm_count(device);
    const int k_groups_h = H >> 5;
    const int k_groups_i = I >> 5;
    const int h_scale_stride = (k_groups_i + 3) & ~3;

    const std::size_t x_fp8_bytes = align_up(static_cast<std::size_t>(T) * H, 1024);
    const std::size_t x_sc_bytes = align_up(static_cast<std::size_t>(T) * k_groups_h, 256);
    const std::size_t h_fp8_bytes = align_up(static_cast<std::size_t>(T) * I, 1024);
    const std::size_t h_sc_bytes = align_up(static_cast<std::size_t>(T) * h_scale_stride, 256);

    at::Tensor holder;
    std::uint8_t* scratch = get_tc_scratch(
        device, x_fp8_bytes + x_sc_bytes + h_fp8_bytes + h_sc_bytes, stream, holder);
    std::uint8_t* x_fp8 = scratch;
    std::uint8_t* x_scale = x_fp8 + x_fp8_bytes;
    std::uint8_t* h_fp8 = x_scale + x_sc_bytes;
    std::uint8_t* h_scale = h_fp8 + h_fp8_bytes;

    // 1. High-occupancy BF16 -> MXFP8 activation quantization
    {
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(static_cast<unsigned>(std::min(T, sms * 4)));
        cfg.blockDim = dim3(320);
        cfg.stream = stream;
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        const cudaError_t err = cudaLaunchKernelEx(
            &cfg, shared_quant_bf16_to_mxfp8_kernel, x_bf16, x_fp8, x_scale, T, H);
        TORCH_CHECK(err == cudaSuccess, "shared_quant_bf16_to_mxfp8 launch failed: ", cudaGetErrorString(err));
    }

    // 2. Stage 1: Wave-aligned Cluster Split-K (mid T) or Persistent 132-CTA QGMMA (large T)
    {
        GuFp8Params<ScaleT> p1{};
        p1.x_scale = x_scale;
        p1.s_gu = s_gu;
        p1.h_fp8 = h_fp8;
        p1.h_scale = h_scale;
        p1.T = T;
        p1.H = H;
        p1.I = I;
        p1.h_scale_stride = h_scale_stride;
        p1.swiglu_limit = swiglu_limit;

        make_u8_tma_map(&p1.x_map, x_fp8, T, H, 64, 128);
        const int base_tiles_32 = (I / 32) * ((T + 63) / 64);
        if (T >= 3072 && (I % 64 == 0)) {
            make_u8_tma_map(&p1.w_map, w_gu, 2 * I, H, 64, 128);
            using C1 = GuFp8QgmmaCfg<2, 128, 5, 1>;
            launch_gu_qgmma<ScaleT, C1>(p1, T, I, sms, device, stream);
        } else if (T >= 512) {
            make_u8_tma_map(&p1.w_map, w_gu, 2 * I, H, 32, 128);
            using C1 = GuFp8QgmmaCfg<2, 64, 6, 1>;
            launch_gu_qgmma<ScaleT, C1>(p1, T, I, sms, device, stream);
        } else if (base_tiles_32 * 4 <= sms && ((H >> 7) % 4 == 0)) {
            make_u8_tma_map(&p1.w_map, w_gu, 2 * I, H, 32, 128);
            using C1 = GuFp8QgmmaCfg<1, 64, 5, 4>;
            launch_gu_qgmma<ScaleT, C1>(p1, T, I, sms, device, stream);
        } else if (base_tiles_32 * 2 <= sms && ((H >> 7) % 2 == 0)) {
            make_u8_tma_map(&p1.w_map, w_gu, 2 * I, H, 32, 128);
            using C1 = GuFp8QgmmaCfg<1, 64, 5, 2>;
            launch_gu_qgmma<ScaleT, C1>(p1, T, I, sms, device, stream);
        } else {
            make_u8_tma_map(&p1.w_map, w_gu, 2 * I, H, 32, 128);
            using C1 = GuFp8QgmmaCfg<1, 64, 5, 1>;
            launch_gu_qgmma<ScaleT, C1>(p1, T, I, sms, device, stream);
        }
    }

    // 3. Stage 2: Persistent 132-CTA 2D TMA + FP8 QGMMA down_proj
    {
        DnFp8Params<ScaleT, OutT> p2{};
        p2.h_scale = h_scale;
        p2.s_dn = s_dn;
        p2.out = out;
        p2.T = T;
        p2.H = H;
        p2.I = I;
        p2.h_scale_stride = h_scale_stride;

        make_u8_tma_map(&p2.h_map, h_fp8, T, I, 64, 128);
        if (T >= 1024 && (H % 128 == 0)) {
            make_u8_tma_map(&p2.w_map, w_dn, H, I, 128, 128);
            using C2 = DnFp8QgmmaCfg<2, 128, 3, OutT>;
            launch_dn_qgmma<ScaleT, OutT, C2>(p2, T, H, sms, device, stream);
        } else if (T >= 192 && (H % 64 == 0)) {
            make_u8_tma_map(&p2.w_map, w_dn, H, I, 64, 128);
            using C2 = DnFp8QgmmaCfg<2, 64, 4, OutT>;
            launch_dn_qgmma<ScaleT, OutT, C2>(p2, T, H, sms, device, stream);
        } else {
            make_u8_tma_map(&p2.w_map, w_dn, H, I, 64, 128);
            using C2 = DnFp8QgmmaCfg<1, 64, 3, OutT>;
            launch_dn_qgmma<ScaleT, OutT, C2>(p2, T, H, sms, device, stream);
        }
    }
}

// ============================================================================
// Family 3 (Pre-Aligned K=128 Wide-T): 4x-Acc GateUp + 2x-Acc DownProj QGMMA
// ============================================================================
// Consumes load-time statically pre-aligned K=128 FP8 weights + transposed
// [ceil(K/128), N/32] FP32 scales -> eliminates 1x32 C7514 serialization,
// uses 4x-acc QGMMA on gate_up, coalesced uint4 SMEM-staged h_fp8 epilogue,
// and 2x-acc ping-pong QGMMA on down_proj (ZERO wait_group<0> in mainloop!).

__device__ __forceinline__ std::uint16_t cvt_f32x2_to_e4m3x2_tc(float lo, float hi) {
    std::uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out) : "f"(hi), "f"(lo));
    return out;
}

__device__ __forceinline__ std::uint32_t cvt_f32x4_to_e4m3x4_tc(float v0, float v1, float v2, float v3) {
    const std::uint16_t p0 = cvt_f32x2_to_e4m3x2_tc(v0, v1);
    const std::uint16_t p1 = cvt_f32x2_to_e4m3x2_tc(v2, v3);
    return static_cast<std::uint32_t>(p0) | (static_cast<std::uint32_t>(p1) << 16);
}

template <int BN>
__device__ __forceinline__ void fence_accum_tc(wgmma::Accumulator<BN>& a) {
#pragma unroll
    for (int i = 0; i < BN / 2; ++i) {
        asm volatile("" : "+f"(a.values[i]) :: "memory");
    }
}

// 3A. Vectorized 1x128 FP32-scale BF16 -> FP8 activation quantization.
// Wide mode: 256 threads = 32 x 8-lane sub-warps = 16 tokens x 2 K-chunks -> 16B uint4 coalesced stores!
// MidT mode: 128 threads = 8 tokens/CTA, 1 K-chunk (128 elems)/CTA (4x more CTAs for T <= 256).
template <bool MID_T>
__global__ void __launch_bounds__(MID_T ? 128 : 256) shared_quant_bf16_to_fp8_128_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    std::uint8_t* __restrict__ x_fp8,
    float* __restrict__ x_scale,
    int T,
    int H,
    int T_aligned) {
    if constexpr (!MID_T) {
        const int grp = static_cast<int>(threadIdx.x) >> 3;      // 0..31
        const int sub_lane = static_cast<int>(threadIdx.x) & 7;  // 0..7
        const int tok = static_cast<int>(blockIdx.y) * 16 + (grp >> 1);
        const int chunk = static_cast<int>(blockIdx.x) * 2 + (grp & 1);

        if (tok >= T_aligned) {
            pdl_trigger();
            return;
        }
        if (tok >= T) {
            if (sub_lane == 0) {
                x_scale[static_cast<std::size_t>(chunk) * T_aligned + tok] = 0.0f;
            }
            pdl_trigger();
            return;
        }

        pdl_wait();
        pdl_trigger();

        const std::size_t row_off = static_cast<std::size_t>(tok) * H;
        const int k_off = chunk * 128 + sub_lane * 16;
        const uint4 r0 = load_global_v4_stream(x_bf16 + row_off + k_off);
        const uint4 r1 = load_global_v4_stream(x_bf16 + row_off + k_off + 8);

        const float v0 = __uint_as_float(r0.x << 16);
        const float v1 = __uint_as_float(r0.x & 0xffff0000u);
        const float v2 = __uint_as_float(r0.y << 16);
        const float v3 = __uint_as_float(r0.y & 0xffff0000u);
        const float v4 = __uint_as_float(r0.z << 16);
        const float v5 = __uint_as_float(r0.z & 0xffff0000u);
        const float v6 = __uint_as_float(r0.w << 16);
        const float v7 = __uint_as_float(r0.w & 0xffff0000u);
        const float v8 = __uint_as_float(r1.x << 16);
        const float v9 = __uint_as_float(r1.x & 0xffff0000u);
        const float v10 = __uint_as_float(r1.y << 16);
        const float v11 = __uint_as_float(r1.y & 0xffff0000u);
        const float v12 = __uint_as_float(r1.z << 16);
        const float v13 = __uint_as_float(r1.z & 0xffff0000u);
        const float v14 = __uint_as_float(r1.w << 16);
        const float v15 = __uint_as_float(r1.w & 0xffff0000u);

        float amax0 = fmaxf(
            fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
            fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
        float amax1 = fmaxf(
            fmaxf(fmaxf(fabsf(v8), fabsf(v9)), fmaxf(fabsf(v10), fabsf(v11))),
            fmaxf(fmaxf(fabsf(v12), fabsf(v13)), fmaxf(fabsf(v14), fabsf(v15))));
        float amax = fmaxf(amax0, amax1);

        const unsigned sub_mask = 0xffu << (threadIdx.x & 24);
        amax = fmaxf(amax, __shfl_xor_sync(sub_mask, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(sub_mask, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(sub_mask, amax, 1));

        const float scale = fmaxf(amax, 1e-10f) * (1.0f / 448.0f);
        const float inv = 1.0f / scale;

        uint4 packed;
        packed.x = cvt_f32x4_to_e4m3x4_tc(v0 * inv, v1 * inv, v2 * inv, v3 * inv);
        packed.y = cvt_f32x4_to_e4m3x4_tc(v4 * inv, v5 * inv, v6 * inv, v7 * inv);
        packed.z = cvt_f32x4_to_e4m3x4_tc(v8 * inv, v9 * inv, v10 * inv, v11 * inv);
        packed.w = cvt_f32x4_to_e4m3x4_tc(v12 * inv, v13 * inv, v14 * inv, v15 * inv);
        *reinterpret_cast<uint4*>(x_fp8 + row_off + k_off) = packed;
        if (sub_lane == 0) {
            x_scale[static_cast<std::size_t>(chunk) * T_aligned + tok] = scale;
        }
        return;
    }

    const int hw_id = static_cast<int>(threadIdx.x) >> 4;
    const int hw_lane = static_cast<int>(threadIdx.x) & 15;
    const int tok = static_cast<int>(blockIdx.y) * 8 + hw_id;
    const int chunk0 = static_cast<int>(blockIdx.x);

    if (tok >= T_aligned) {
        pdl_trigger();
        return;
    }
    if (tok >= T) {
        if (hw_lane == 0) {
            x_scale[static_cast<std::size_t>(chunk0) * T_aligned + tok] = 0.0f;
        }
        pdl_trigger();
        return;
    }

    pdl_wait();
    pdl_trigger();

    const std::size_t row_off = static_cast<std::size_t>(tok) * H;
    const int k_base0 = chunk0 * 128;
    const uint4 raw0 = load_global_v4_stream(x_bf16 + row_off + k_base0 + hw_lane * 8);
    const unsigned hw_mask = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;

    const float v0 = __uint_as_float(raw0.x << 16);
    const float v1 = __uint_as_float(raw0.x & 0xffff0000u);
    const float v2 = __uint_as_float(raw0.y << 16);
    const float v3 = __uint_as_float(raw0.y & 0xffff0000u);
    const float v4 = __uint_as_float(raw0.z << 16);
    const float v5 = __uint_as_float(raw0.z & 0xffff0000u);
    const float v6 = __uint_as_float(raw0.w << 16);
    const float v7 = __uint_as_float(raw0.w & 0xffff0000u);

    float amax = fmaxf(
        fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
        fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
    amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 1));

    const float scale = fmaxf(amax, 1e-10f) * (1.0f / 448.0f);
    const float inv = 1.0f / scale;
    uint2 packed;
    packed.x = cvt_f32x4_to_e4m3x4_tc(v0 * inv, v1 * inv, v2 * inv, v3 * inv);
    packed.y = cvt_f32x4_to_e4m3x4_tc(v4 * inv, v5 * inv, v6 * inv, v7 * inv);
    *reinterpret_cast<uint2*>(x_fp8 + row_off + k_base0 + hw_lane * 8) = packed;
    if (hw_lane == 0) {
        x_scale[static_cast<std::size_t>(chunk0) * T_aligned + tok] = scale;
    }
}

// Fast inline PTX helpers for Family 3b (H_BLK=128 true 4x-acc QGMMA + async TMA store)
__device__ __forceinline__ void tc_tma_bulk_1d_cta(
    void* dst, const void* src, std::uint32_t bytes, std::uint64_t* bar) {
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
        :: "r"(sm90::shared_address(dst)), "l"(src), "r"(bytes), "r"(sm90::shared_address(bar))
        : "memory");
}

__device__ __forceinline__ void tc_tma_store_2d(
    const void* src_smem, const CUtensorMap* map, int inner_col, int outer_row) {
    asm volatile(
        "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%0, {%2, %3}], [%1];"
        :: "l"(map), "r"(sm90::shared_address(src_smem)), "r"(inner_col), "r"(outer_row)
        : "memory");
}

void make_bf16_store_tma_map(CUtensorMap* map, void* ptr, int rows, int cols, int box_rows, int box_cols) {
    const cuuint64_t global_dim[2] = {
        static_cast<cuuint64_t>(cols),
        static_cast<cuuint64_t>(rows),
    };
    const cuuint64_t global_strides[1] = {
        static_cast<cuuint64_t>(cols) * sizeof(__nv_bfloat16),
    };
    const cuuint32_t box_dim[2] = {
        static_cast<cuuint32_t>(box_cols),
        static_cast<cuuint32_t>(box_rows),
    };
    const cuuint32_t elem_strides[2] = {1, 1};
    const CUresult res = cuTensorMapEncodeTiled(
        map,
        CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        2,
        ptr,
        global_dim,
        global_strides,
        box_dim,
        elem_strides,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_NONE,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(res == CUDA_SUCCESS, "shared_mlp_tc: cuTensorMapEncodeTiled(BF16 store) failed with code ", static_cast<int>(res));
}

__device__ __forceinline__ std::uint64_t tc_make_desc_from_lo_128b(std::uint32_t addr_lo) {
    // leading=16B (1), stride=1024B (64), swizzle=128B (mode 1)
    return static_cast<std::uint64_t>(addr_lo & 0x3fffu) |
           (std::uint64_t{1} << 16) |
           (std::uint64_t{64} << 32) |
           (std::uint64_t{1} << 62);
}

__device__ __forceinline__ void tc_fence_arr64(float (&c)[64]) {
#pragma unroll
    for (int i = 0; i < 64; ++i) {
        asm volatile("" : "+f"(c[i]) :: "memory");
    }
}

__device__ __forceinline__ void tc_wgmma_e4m3_128_overwrite(
    std::uint64_t a_desc, std::uint64_t b_desc, float (&c)[64]) {
    asm volatile(
        "{ .reg .pred p; setp.ne.b32 p, 0, 0;"
        "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
        "%64, %65, p, 1, 1; }"
        : "+f"(c[0]),  "+f"(c[1]),  "+f"(c[2]),  "+f"(c[3]),  "+f"(c[4]),  "+f"(c[5]),  "+f"(c[6]),  "+f"(c[7]),
          "+f"(c[8]),  "+f"(c[9]),  "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]),
          "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]), "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23]),
          "+f"(c[24]), "+f"(c[25]), "+f"(c[26]), "+f"(c[27]), "+f"(c[28]), "+f"(c[29]), "+f"(c[30]), "+f"(c[31]),
          "+f"(c[32]), "+f"(c[33]), "+f"(c[34]), "+f"(c[35]), "+f"(c[36]), "+f"(c[37]), "+f"(c[38]), "+f"(c[39]),
          "+f"(c[40]), "+f"(c[41]), "+f"(c[42]), "+f"(c[43]), "+f"(c[44]), "+f"(c[45]), "+f"(c[46]), "+f"(c[47]),
          "+f"(c[48]), "+f"(c[49]), "+f"(c[50]), "+f"(c[51]), "+f"(c[52]), "+f"(c[53]), "+f"(c[54]), "+f"(c[55]),
          "+f"(c[56]), "+f"(c[57]), "+f"(c[58]), "+f"(c[59]), "+f"(c[60]), "+f"(c[61]), "+f"(c[62]), "+f"(c[63])
        : "l"(a_desc), "l"(b_desc)
        : "memory");
}

__device__ __forceinline__ void tc_wgmma_e4m3_128_acc(
    std::uint64_t a_desc, std::uint64_t b_desc, float (&c)[64]) {
    asm volatile(
        "{ .reg .pred p; setp.ne.b32 p, 1, 0;"
        "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
        "%64, %65, p, 1, 1; }"
        : "+f"(c[0]),  "+f"(c[1]),  "+f"(c[2]),  "+f"(c[3]),  "+f"(c[4]),  "+f"(c[5]),  "+f"(c[6]),  "+f"(c[7]),
          "+f"(c[8]),  "+f"(c[9]),  "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]),
          "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]), "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23]),
          "+f"(c[24]), "+f"(c[25]), "+f"(c[26]), "+f"(c[27]), "+f"(c[28]), "+f"(c[29]), "+f"(c[30]), "+f"(c[31]),
          "+f"(c[32]), "+f"(c[33]), "+f"(c[34]), "+f"(c[35]), "+f"(c[36]), "+f"(c[37]), "+f"(c[38]), "+f"(c[39]),
          "+f"(c[40]), "+f"(c[41]), "+f"(c[42]), "+f"(c[43]), "+f"(c[44]), "+f"(c[45]), "+f"(c[46]), "+f"(c[47]),
          "+f"(c[48]), "+f"(c[49]), "+f"(c[50]), "+f"(c[51]), "+f"(c[52]), "+f"(c[53]), "+f"(c[54]), "+f"(c[55]),
          "+f"(c[56]), "+f"(c[57]), "+f"(c[58]), "+f"(c[59]), "+f"(c[60]), "+f"(c[61]), "+f"(c[62]), "+f"(c[63])
        : "l"(a_desc), "l"(b_desc)
        : "memory");
}

// 3B. Stage 1: Pre-Aligned K=128 4x-Acc QGMMA GateUp + Fused SwiGLU + Coalesced uint4 h_fp8 Epilogue.
template <int CW_, int BN_, int STAGES_, int KS_>
struct GuK128QgmmaCfg {
    static constexpr int CW = CW_;
    static constexpr int BM = 64 * CW;
    static constexpr int BN = BN_;
    static constexpr int kOutChans = BN / 2;  // 32 (BN=64) or 64 (BN=128)
    static constexpr int STAGES = STAGES_;
    static constexpr int KS = KS_;
    static constexpr int kThreads = 128 * (1 + CW);
    static constexpr int kProdRegs = 40;
    static constexpr int kConsRegs = (CW == 2) ? 232 : 240;
    static constexpr int kATxBytes = CW * 64 * 128;
    static constexpr int kBTxBytes = BN * 128;
    static constexpr int kTxBytes = kATxBytes + kBTxBytes;
    static constexpr int kEmptyArrivals = CW * 4;

    static_assert(BN == 64 || BN == 128);
    static_assert(KS == 1 || (CW == 1 && BN == 64 && KS <= 4));

    struct Smem {
        union {
            struct {
                alignas(1024) std::uint8_t a[STAGES][CW][64 * 128];
                alignas(1024) std::uint8_t b[STAGES][BN * 128];
            } pipe;
            alignas(1024) float epi_part[KS > 1 ? 128 : 1][KS > 1 ? (BN / 2) : 1];
        } u;
        alignas(16) std::uint8_t epi_h[CW][64][BN / 2];
        std::uint64_t full[STAGES];
        std::uint64_t empty[STAGES];
    };
    static constexpr std::size_t kSmemBytes = sizeof(Smem) + 1024;
    static_assert(kSmemBytes <= 227 * 1024, "GuK128Qgmma SMEM exceeds 227 KiB");
};

struct GuK128Params {
    CUtensorMap x_map;
    CUtensorMap w_map;
    const float* x_scale;  // [H/128, T_aligned]
    const float* s_gu;     // [H/128, 2*I/32]
    std::uint8_t* h_fp8;   // [T, I]
    float* h_scale;        // [num_n, T_aligned] (block-64 for BN=128, block-32 for BN=64)
    int T;
    int T_aligned;
    int H;
    int I;
    int num_n;
    int num_m;
    float swiglu_limit;
    bool x_scale_per_tok;
};

template <class C>
__global__ void __launch_bounds__(C::kThreads, 1) shared_gu_fp8_k128_qgmma_kernel(
    const __grid_constant__ GuK128Params p) {
    extern __shared__ __align__(1024) unsigned char raw_smem[];
    auto& sm = *reinterpret_cast<typename C::Smem*>(
        (reinterpret_cast<std::uintptr_t>(raw_smem) + 1023u) & ~std::uintptr_t{1023u});

    const int tid = static_cast<int>(threadIdx.x);
    const int wg = tid >> 7;
    const int ltid = tid & 127;

    if (tid == 0) {
        sm90::prefetch_tensor_map(&p.x_map);
        sm90::prefetch_tensor_map(&p.w_map);
        for (int s = 0; s < C::STAGES; ++s) {
            sm90::mbarrier_init(&sm.full[s], 1);
            sm90::mbarrier_init(&sm.empty[s], C::kEmptyArrivals);
        }
        sm90::fence_barrier_init();
    }
    __syncthreads();

    pdl_wait();
    if (tid == 0) pdl_trigger();

    const int total_k_stages = p.H >> 7;  // 40
    const int stages_per_kz = total_k_stages / C::KS;
    const int n_scale_cols = (2 * p.I) >> 5;
    const int total_tiles = p.num_n * p.num_m;

    auto decode_tile = [&](int tile_idx, int& n_tile, int& m_tile) {
        if constexpr (C::KS > 1) {
            n_tile = static_cast<int>(blockIdx.x);
            m_tile = static_cast<int>(blockIdx.y);
        } else {
            // L2-swizzled 4-M-tile strips keep x_fp8 and w_gu hot in L2!
            constexpr int kGroupM = 4;
            const int group_tiles = kGroupM * p.num_n;
            const int grp = tile_idx / group_tiles;
            const int first_m = grp * kGroupM;
            const int m_in_grp = min(kGroupM, p.num_m - first_m);
            const int rem = tile_idx - grp * group_tiles;
            n_tile = rem / m_in_grp;
            m_tile = first_m + (rem % m_in_grp);
        }
    };

    const int kz = (C::KS > 1) ? static_cast<int>(blockIdx.z) : 0;
    const int ks_start = kz * stages_per_kz;
    const int tile_start = (C::KS > 1) ? 0 : static_cast<int>(blockIdx.x);
    const int tile_step = (C::KS > 1) ? total_tiles : static_cast<int>(gridDim.x);
    const int tile_end = (C::KS > 1) ? 1 : total_tiles;

    if (wg == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(C::kProdRegs) : "memory");
        if (ltid == 0) {
            const bool evict_w = (p.num_m == 1);
            const std::uint64_t evict = l2_policy_evict_first();
            int gstep = 0;
            for (int tile_idx = tile_start; tile_idx < tile_end; tile_idx += tile_step) {
                int n_tile, m_tile;
                decode_tile(tile_idx, n_tile, m_tile);
                const int c0 = n_tile * C::kOutChans;
                const int m0 = m_tile * C::BM;
                for (int step = 0; step < stages_per_kz; ++step, ++gstep) {
                    const int s = gstep % C::STAGES;
                    if (gstep >= C::STAGES) {
                        sm90::mbarrier_wait(&sm.empty[s], ((gstep / C::STAGES) - 1) & 1);
                    }
                    const int k0 = (ks_start + step) * 128;
                    sm90::mbarrier_arrive_expect_tx(&sm.full[s], C::kTxBytes);
#pragma unroll
                    for (int cw = 0; cw < C::CW; ++cw) {
                        sm90::tma_load_2d(sm.u.pipe.a[s][cw], &p.x_map, &sm.full[s], k0, m0 + cw * 64);
                    }
                    if (evict_w) {
                        tma_load_2d_evict_first(sm.u.pipe.b[s], &p.w_map, &sm.full[s], k0, c0, evict);
                        tma_load_2d_evict_first(sm.u.pipe.b[s] + C::kOutChans * 128, &p.w_map, &sm.full[s], k0, p.I + c0, evict);
                    } else {
                        sm90::tma_load_2d(sm.u.pipe.b[s], &p.w_map, &sm.full[s], k0, c0);
                        sm90::tma_load_2d(sm.u.pipe.b[s] + C::kOutChans * 128, &p.w_map, &sm.full[s], k0, p.I + c0);
                    }
                }
            }
        }
        if constexpr (C::KS > 1) {
            auto cluster = cooperative_groups::this_cluster();
            cluster.sync();
            cluster.sync();
            cluster.sync();
        }
        return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(C::kConsRegs) : "memory");
    const int cw = wg - 1;
    const int warp = ltid >> 5;
    const int lane = ltid & 31;
    const int quad = lane & 3;
    const int r_in_warp = lane >> 2;
    const int bar_id = 1 + cw;
    constexpr int kBlocks = C::BN / 64;  // 1 (BN=64) or 2 (BN=128)
    constexpr int kHalf = C::BN / 4;     // 16 (BN=64) or 32 (BN=128)

    auto issue_4x = [&](int s_cur, wgmma::Accumulator<C::BN>& tmp) {
        const std::uint8_t* a_ptr = sm.u.pipe.a[s_cur][cw];
        const std::uint8_t* b_ptr = sm.u.pipe.b[s_cur];
        fence_accum_tc<C::BN>(tmp);
        wgmma::fence();
        wgmma::Mma<C::BN>::template e4m3<wgmma::Accumulate::overwrite>(
            wgmma::make_shared_descriptor(a_ptr + 0, 16, 1024, wgmma::Swizzle::bytes_128),
            wgmma::make_shared_descriptor(b_ptr + 0, 16, 1024, wgmma::Swizzle::bytes_128),
            tmp);
        wgmma::Mma<C::BN>::template e4m3<wgmma::Accumulate::add>(
            wgmma::make_shared_descriptor(a_ptr + 32, 16, 1024, wgmma::Swizzle::bytes_128),
            wgmma::make_shared_descriptor(b_ptr + 32, 16, 1024, wgmma::Swizzle::bytes_128),
            tmp);
        wgmma::Mma<C::BN>::template e4m3<wgmma::Accumulate::add>(
            wgmma::make_shared_descriptor(a_ptr + 64, 16, 1024, wgmma::Swizzle::bytes_128),
            wgmma::make_shared_descriptor(b_ptr + 64, 16, 1024, wgmma::Swizzle::bytes_128),
            tmp);
        wgmma::Mma<C::BN>::template e4m3<wgmma::Accumulate::add>(
            wgmma::make_shared_descriptor(a_ptr + 96, 16, 1024, wgmma::Swizzle::bytes_128),
            wgmma::make_shared_descriptor(b_ptr + 96, 16, 1024, wgmma::Swizzle::bytes_128),
            tmp);
        wgmma::commit_group();
        fence_accum_tc<C::BN>(tmp);
    };

    int gstep = 0;
    for (int tile_idx = tile_start; tile_idx < tile_end; tile_idx += tile_step) {
        int n_tile, m_tile;
        decode_tile(tile_idx, n_tile, m_tile);
        const int c0 = n_tile * C::kOutChans;
        const int m0 = m_tile * C::BM;

        const int row0 = m0 + cw * 64 + warp * 16 + r_in_warp;
        const int row1 = row0 + 8;
        const bool v_r0 = (row0 < p.T);
        const bool v_r1 = (row1 < p.T);
        const int gb0 = c0 >> 5;
        const int ub0 = (p.I + c0) >> 5;

        auto load_scales = [&](int k_chunk, float& sfa0, float& sfa1, float (&sg)[kBlocks], float (&su)[kBlocks]) {
            const std::size_t a_off = p.x_scale_per_tok ? 0u : static_cast<std::size_t>(k_chunk) * p.T_aligned;
            sfa0 = v_r0 ? __ldg(p.x_scale + a_off + row0) : 0.0f;
            sfa1 = v_r1 ? __ldg(p.x_scale + a_off + row1) : 0.0f;
            const float* sb_row = p.s_gu + static_cast<std::size_t>(k_chunk) * n_scale_cols;
#pragma unroll
            for (int blk = 0; blk < kBlocks; ++blk) {
                const bool valid_blk = (c0 + blk * 32 < p.I);
                sg[blk] = valid_blk ? __ldg(sb_row + gb0 + blk) : 0.0f;
                su[blk] = valid_blk ? __ldg(sb_row + ub0 + blk) : 0.0f;
            }
        };

        wgmma::Accumulator<C::BN> acc;
#pragma unroll
        for (int i = 0; i < C::BN / 2; ++i) acc.values[i] = 0.0f;
        wgmma::Accumulator<C::BN> tmp0;
        wgmma::Accumulator<C::BN> tmp1;

        // 2x-unrolled cross-chunk ping-pong (100% WARPGROUP.DEPBAR.LE gsb0, 0x1, ZERO wait_group<0> in loop!)
        int s_prev = gstep % C::STAGES;
        sm90::mbarrier_wait(&sm.full[s_prev], (gstep / C::STAGES) & 1);
        float sfa0_0, sfa1_0, sg_0[kBlocks], su_0[kBlocks];
        load_scales(ks_start, sfa0_0, sfa1_0, sg_0, su_0);
        issue_4x(s_prev, tmp0);
        ++gstep;

        int step = 1;
        for (; step + 1 < stages_per_kz; step += 2) {
            const int s1 = gstep % C::STAGES;
            sm90::mbarrier_wait(&sm.full[s1], (gstep / C::STAGES) & 1);
            float sfa0_1, sfa1_1, sg_1[kBlocks], su_1[kBlocks];
            load_scales(ks_start + step, sfa0_1, sfa1_1, sg_1, su_1);
            issue_4x(s1, tmp1);
            ++gstep;

            wgmma::wait_group<1>();
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncwarp();
            if (lane == 0) mbar_arrive_cta(&sm.empty[s_prev]);
            promote_gu_block<C::BN>(acc, tmp0, sfa0_0, sfa1_0, sg_0, su_0);

            const int s2 = gstep % C::STAGES;
            sm90::mbarrier_wait(&sm.full[s2], (gstep / C::STAGES) & 1);
            load_scales(ks_start + step + 1, sfa0_0, sfa1_0, sg_0, su_0);
            issue_4x(s2, tmp0);
            ++gstep;

            wgmma::wait_group<1>();
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncwarp();
            if (lane == 0) mbar_arrive_cta(&sm.empty[s1]);
            promote_gu_block<C::BN>(acc, tmp1, sfa0_1, sfa1_1, sg_1, su_1);
            s_prev = s2;
        }
        if (step < stages_per_kz) {
            const int s1 = gstep % C::STAGES;
            sm90::mbarrier_wait(&sm.full[s1], (gstep / C::STAGES) & 1);
            float sfa0_1, sfa1_1, sg_1[kBlocks], su_1[kBlocks];
            load_scales(ks_start + step, sfa0_1, sfa1_1, sg_1, su_1);
            issue_4x(s1, tmp1);
            ++gstep;

            wgmma::wait_group<1>();
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncwarp();
            if (lane == 0) mbar_arrive_cta(&sm.empty[s_prev]);
            promote_gu_block<C::BN>(acc, tmp0, sfa0_0, sfa1_0, sg_0, su_0);

            wgmma::wait_group<0>();
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncwarp();
            if (lane == 0) mbar_arrive_cta(&sm.empty[s1]);
            promote_gu_block<C::BN>(acc, tmp1, sfa0_1, sfa1_1, sg_1, su_1);
        } else {
            wgmma::wait_group<0>();
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncwarp();
            if (lane == 0) mbar_arrive_cta(&sm.empty[s_prev]);
            promote_gu_block<C::BN>(acc, tmp0, sfa0_0, sfa1_0, sg_0, su_0);
        }

        if constexpr (C::KS > 1) {
            auto cluster = cooperative_groups::this_cluster();
            cluster.sync();
#pragma unroll
            for (int i = 0; i < C::BN / 2; ++i) {
                sm.u.epi_part[ltid][i] = acc.values[i];
            }
            cluster.sync();
            if (kz != 0) {
                cluster.sync();
                return;
            }
#pragma unroll
            for (int r = 1; r < C::KS; ++r) {
                const float* peer = cluster.map_shared_rank(&sm.u.epi_part[0][0], r);
#pragma unroll
                for (int i = 0; i < C::BN / 2; ++i) {
                    acc.values[i] += peer[ltid * (C::BN / 2) + i];
                }
            }
            cluster.sync();
        }

        // Fused in-register SwiGLU + block-(BN/2) FP32-scale FP8 quant + coalesced uint4 SMEM-staged store!
        constexpr int kPairs = kHalf / 4;  // 4 (BN=64, 32ch) or 8 (BN=128, 64ch)
        float h0[kPairs * 2], h1[kPairs * 2];
        float amax0 = 0.0f, amax1 = 0.0f;
#pragma unroll
        for (int v = 0; v < kPairs; ++v) {
            const int i = v * 4;
            const int local_c = v * 8 + quad * 2;
            const bool vc = (c0 + local_c < p.I);
            if (vc) {
                h0[2 * v + 0] = apply_swiglu_clamp(bf16_round(acc.values[i + 0]), bf16_round(acc.values[kHalf + i + 0]), p.swiglu_limit);
                h0[2 * v + 1] = apply_swiglu_clamp(bf16_round(acc.values[i + 1]), bf16_round(acc.values[kHalf + i + 1]), p.swiglu_limit);
                h1[2 * v + 0] = apply_swiglu_clamp(bf16_round(acc.values[i + 2]), bf16_round(acc.values[kHalf + i + 2]), p.swiglu_limit);
                h1[2 * v + 1] = apply_swiglu_clamp(bf16_round(acc.values[i + 3]), bf16_round(acc.values[kHalf + i + 3]), p.swiglu_limit);
                amax0 = fmaxf(amax0, fmaxf(fabsf(h0[2 * v + 0]), fabsf(h0[2 * v + 1])));
                amax1 = fmaxf(amax1, fmaxf(fabsf(h1[2 * v + 0]), fabsf(h1[2 * v + 1])));
            } else {
                h0[2 * v + 0] = 0.0f;
                h0[2 * v + 1] = 0.0f;
                h1[2 * v + 0] = 0.0f;
                h1[2 * v + 1] = 0.0f;
            }
        }
        amax0 = fmaxf(amax0, __shfl_xor_sync(kFullMask, amax0, 1));
        amax0 = fmaxf(amax0, __shfl_xor_sync(kFullMask, amax0, 2));
        amax1 = fmaxf(amax1, __shfl_xor_sync(kFullMask, amax1, 1));
        amax1 = fmaxf(amax1, __shfl_xor_sync(kFullMask, amax1, 2));

        const float sc0 = fmaxf(amax0, 1e-10f) * (1.0f / 448.0f);
        const float sc1 = fmaxf(amax1, 1e-10f) * (1.0f / 448.0f);
        const float inv0 = 1.0f / sc0;
        const float inv1 = 1.0f / sc1;

        const int wr0 = warp * 16 + r_in_warp;
#pragma unroll
        for (int v = 0; v < kPairs; ++v) {
            const int local_c = v * 8 + quad * 2;
            *reinterpret_cast<std::uint16_t*>(&sm.epi_h[cw][wr0][local_c]) =
                cvt_f32x2_to_e4m3x2_tc(h0[2 * v + 0] * inv0, h0[2 * v + 1] * inv0);
            *reinterpret_cast<std::uint16_t*>(&sm.epi_h[cw][wr0 + 8][local_c]) =
                cvt_f32x2_to_e4m3x2_tc(h1[2 * v + 0] * inv1, h1[2 * v + 1] * inv1);
        }
        if (quad == 0) {
            const std::size_t sc_off = static_cast<std::size_t>(n_tile) * p.T_aligned;
            if (row0 < p.T_aligned) p.h_scale[sc_off + row0] = v_r0 ? sc0 : 0.0f;
            if (row1 < p.T_aligned) p.h_scale[sc_off + row1] = v_r1 ? sc1 : 0.0f;
        }
        named_bar(bar_id, 128);
        constexpr int kVecsPerRow = C::kOutChans / 16;  // 2 (32ch) or 4 (64ch)
        constexpr int kTotalVecs = 64 * kVecsPerRow;    // 128 or 256
#pragma unroll
        for (int v = ltid; v < kTotalVecs; v += 128) {
            const int lr = v / kVecsPerRow;
            const int vc = v % kVecsPerRow;
            const int gr = m0 + cw * 64 + lr;
            const int gc = c0 + vc * 16;
            if (gr < p.T && gc < p.I) {
                *reinterpret_cast<uint4*>(p.h_fp8 + static_cast<std::size_t>(gr) * p.I + gc) =
                    *reinterpret_cast<const uint4*>(&sm.epi_h[cw][lr][vc * 16]);
            }
        }
        named_bar(bar_id, 128);
    }
}

// 3C. Stage 2: Pre-Aligned K=128 2x-Acc (H_BLK=64) / 1x-PingPong (H_BLK=32) DownProj QGMMA.
// Reads transposed s_dn [ceil(I/128), H/32] in 1 float4 (BN=128) or float2 (BN=64) __ldg per K=128 chunk!
template <int CW_, int BN_, int STAGES_, typename OutT>
struct DnK128QgmmaCfg {
    static constexpr int CW = CW_;
    static constexpr int BM = 64 * CW;
    static constexpr int BN = BN_;
    static constexpr int STAGES = STAGES_;
    static constexpr int kThreads = 128 * (1 + CW);
    static constexpr int kProdRegs = 40;
    static constexpr int kConsRegs = (CW == 2) ? 232 : 240;
    static constexpr int kATxBytes = CW * 64 * 128;
    static constexpr int kBTxBytes = BN * 128;
    static constexpr int kTxBytes = kATxBytes + kBTxBytes;
    static constexpr int kEmptyArrivals = CW * 4;
    static constexpr int kEpiRows = (sizeof(OutT) == 2 || BN == 64) ? 64 : 16;

    static_assert(BN == 64 || BN == 128);

    struct Smem {
        alignas(1024) std::uint8_t a[STAGES][CW][64 * 128];
        alignas(1024) std::uint8_t b[STAGES][BN * 128];
        alignas(16) OutT epi[CW][kEpiRows][BN];
        std::uint64_t full[STAGES];
        std::uint64_t empty[STAGES];
    };
    static constexpr std::size_t kSmemBytes = sizeof(Smem) + 1024;
    static_assert(kSmemBytes <= 227 * 1024, "DnK128Qgmma SMEM exceeds 227 KiB");
};

template <typename OutT>
struct DnK128Params {
    CUtensorMap h_map;
    CUtensorMap w_map;
    const float* h_scale;  // [ceil(I/H_BLK), T_aligned]
    const float* s_dn;     // [ceil(I/128), H/32]
    OutT* out;
    int T;
    int T_aligned;
    int H;
    int I;
    int num_n;
    int num_m;
};

template <int BN>
__device__ __forceinline__ void promote_dn_k128(
    wgmma::Accumulator<BN>& acc,
    const wgmma::Accumulator<BN>& tmp,
    float sfa0,
    float sfa1,
    const float (&sfb)[BN / 32]) {
    constexpr int kBlocks = BN / 32;
#pragma unroll
    for (int blk = 0; blk < kBlocks; ++blk) {
        const float sc0 = sfa0 * sfb[blk];
        const float sc1 = sfa1 * sfb[blk];
        const int base = blk * 16;
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const int i = base + v * 4;
            acc.values[i + 0] = fmaf(tmp.values[i + 0], sc0, acc.values[i + 0]);
            acc.values[i + 1] = fmaf(tmp.values[i + 1], sc0, acc.values[i + 1]);
            acc.values[i + 2] = fmaf(tmp.values[i + 2], sc1, acc.values[i + 2]);
            acc.values[i + 3] = fmaf(tmp.values[i + 3], sc1, acc.values[i + 3]);
        }
    }
}

template <class C, int H_BLK, typename OutT>
__global__ void __launch_bounds__(C::kThreads, 1) shared_dn_fp8_k128_qgmma_kernel(
    const __grid_constant__ DnK128Params<OutT> p) {
    static_assert(H_BLK == 32 || H_BLK == 64);
    extern __shared__ __align__(1024) unsigned char raw_smem[];
    auto& sm = *reinterpret_cast<typename C::Smem*>(
        (reinterpret_cast<std::uintptr_t>(raw_smem) + 1023u) & ~std::uintptr_t{1023u});

    const int tid = static_cast<int>(threadIdx.x);
    const int wg = tid >> 7;
    const int ltid = tid & 127;

    if (tid == 0) {
        sm90::prefetch_tensor_map(&p.h_map);
        sm90::prefetch_tensor_map(&p.w_map);
        for (int s = 0; s < C::STAGES; ++s) {
            sm90::mbarrier_init(&sm.full[s], 1);
            sm90::mbarrier_init(&sm.empty[s], C::kEmptyArrivals);
        }
        sm90::fence_barrier_init();
    }
    __syncthreads();

    pdl_wait();
    if (tid == 0) pdl_trigger();

    const int k_stages = (p.I + 127) >> 7;  // 5 (I=576) or 3 (I=288)
    const int n_scale_cols = p.H >> 5;      // 160
    const int total_tiles = p.num_n * p.num_m;

    auto decode_tile = [&](int tile_idx, int& n_tile, int& m_tile) {
        constexpr int kGroupM = 8;
        const int group_tiles = kGroupM * p.num_n;
        const int grp = tile_idx / group_tiles;
        const int first_m = grp * kGroupM;
        const int m_in_grp = min(kGroupM, p.num_m - first_m);
        const int rem = tile_idx - grp * group_tiles;
        n_tile = rem / m_in_grp;
        m_tile = first_m + (rem % m_in_grp);
    };

    if (wg == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(C::kProdRegs) : "memory");
        if (ltid == 0) {
            const bool evict_w = (p.num_m == 1);
            const std::uint64_t evict = l2_policy_evict_first();
            int gstep = 0;
            for (int tile_idx = static_cast<int>(blockIdx.x); tile_idx < total_tiles;
                 tile_idx += static_cast<int>(gridDim.x)) {
                int n_tile, m_tile;
                decode_tile(tile_idx, n_tile, m_tile);
                const int n0 = n_tile * C::BN;
                const int m0 = m_tile * C::BM;
                for (int ks = 0; ks < k_stages; ++ks, ++gstep) {
                    const int s = gstep % C::STAGES;
                    if (gstep >= C::STAGES) {
                        sm90::mbarrier_wait(&sm.empty[s], ((gstep / C::STAGES) - 1) & 1);
                    }
                    const int k0 = ks * 128;
                    sm90::mbarrier_arrive_expect_tx(&sm.full[s], C::kTxBytes);
#pragma unroll
                    for (int cw = 0; cw < C::CW; ++cw) {
                        sm90::tma_load_2d(sm.a[s][cw], &p.h_map, &sm.full[s], k0, m0 + cw * 64);
                    }
                    if (evict_w) {
                        tma_load_2d_evict_first(sm.b[s], &p.w_map, &sm.full[s], k0, n0, evict);
                    } else {
                        sm90::tma_load_2d(sm.b[s], &p.w_map, &sm.full[s], k0, n0);
                    }
                }
            }
        }
        return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(C::kConsRegs) : "memory");
    const int cw = wg - 1;
    const int warp = ltid >> 5;
    const int lane = ltid & 31;
    const int quad = lane & 3;
    const int r_in_warp = lane >> 2;
    const int bar_id = 1 + cw;
    constexpr int kBlocks = C::BN / 32;  // 4 (BN=128) or 2 (BN=64)
    constexpr int kCols8 = C::BN / 8;
    constexpr int kSubsPerStage = 128 / H_BLK;  // 2 (H_BLK=64) or 4 (H_BLK=32)
    constexpr int kSubShift = (H_BLK == 64) ? 1 : 2;
    const int total_subs = (p.I + H_BLK - 1) / H_BLK;

    auto post_wait_cfg_split = [&]() {
        if (__builtin_expect(p.H < 0, 0)) {
            asm volatile("membar.cta;" ::: "memory");
        }
    };

    auto issue_sub_k128 = [&](int s_cur, int sub_in_stage, int k_rem_elems, wgmma::Accumulator<C::BN>& tmp) {
        const int off = sub_in_stage * H_BLK;
        const std::uint8_t* a_ptr = sm.a[s_cur][cw] + off;
        const std::uint8_t* b_ptr = sm.b[s_cur] + off;
        fence_accum_tc<C::BN>(tmp);
        wgmma::fence();
        wgmma::Mma<C::BN>::template e4m3<wgmma::Accumulate::overwrite>(
            wgmma::make_shared_descriptor(a_ptr + 0, 16, 1024, wgmma::Swizzle::bytes_128),
            wgmma::make_shared_descriptor(b_ptr + 0, 16, 1024, wgmma::Swizzle::bytes_128),
            tmp);
        if constexpr (H_BLK == 64) {
            if (k_rem_elems >= 64) {
                wgmma::Mma<C::BN>::template e4m3<wgmma::Accumulate::add>(
                    wgmma::make_shared_descriptor(a_ptr + 32, 16, 1024, wgmma::Swizzle::bytes_128),
                    wgmma::make_shared_descriptor(b_ptr + 32, 16, 1024, wgmma::Swizzle::bytes_128),
                    tmp);
            }
        }
        wgmma::commit_group();
        fence_accum_tc<C::BN>(tmp);
    };

    int gstep = 0;
    for (int tile_idx = static_cast<int>(blockIdx.x); tile_idx < total_tiles;
         tile_idx += static_cast<int>(gridDim.x)) {
        int n_tile, m_tile;
        decode_tile(tile_idx, n_tile, m_tile);
        const int n0 = n_tile * C::BN;
        const int m0 = m_tile * C::BM;

        const int row0 = m0 + cw * 64 + warp * 16 + r_in_warp;
        const int row1 = row0 + 8;
        const bool v_r0 = (row0 < p.T);
        const bool v_r1 = (row1 < p.T);
        const int nb0 = n0 >> 5;

        auto load_sfb = [&](int ks, float (&sfb)[kBlocks]) {
            const float* sp = p.s_dn + static_cast<std::size_t>(ks) * n_scale_cols + nb0;
            if constexpr (C::BN == 128) {
                const float4 v = __ldg(reinterpret_cast<const float4*>(sp));
                sfb[0] = v.x; sfb[1] = v.y; sfb[2] = v.z; sfb[3] = v.w;
            } else {
                const float2 v = __ldg(reinterpret_cast<const float2*>(sp));
                sfb[0] = v.x; sfb[1] = v.y;
            }
        };

        auto load_sfa = [&](int sub_idx, float& sfa0, float& sfa1) {
            const std::size_t off = static_cast<std::size_t>(sub_idx) * p.T_aligned;
            sfa0 = v_r0 ? __ldg(p.h_scale + off + row0) : 0.0f;
            sfa1 = v_r1 ? __ldg(p.h_scale + off + row1) : 0.0f;
        };

        wgmma::Accumulator<C::BN> acc;
#pragma unroll
        for (int i = 0; i < C::BN / 2; ++i) acc.values[i] = 0.0f;
        wgmma::Accumulator<C::BN> tmp0;
        wgmma::Accumulator<C::BN> tmp1;

        // Cross-chunk ping-pong over all H_BLK sub-steps (ZERO wait_group<0> inside K-loop!)
        int s_cur = gstep % C::STAGES;
        sm90::mbarrier_wait(&sm.full[s_cur], (gstep / C::STAGES) & 1);
        ++gstep;
        float sfb_cur[kBlocks];
        load_sfb(0, sfb_cur);
        float sa0_p0, sa1_p0;
        load_sfa(0, sa0_p0, sa1_p0);
        float sfb_p0[kBlocks];
#pragma unroll
        for (int b = 0; b < kBlocks; ++b) sfb_p0[b] = sfb_cur[b];
        issue_sub_k128(s_cur, 0, p.I, tmp0);

        int sub = 1;
        for (; sub + 1 < total_subs; sub += 2) {
            // Odd sub -> tmp1
            const int sub1_in = sub & (kSubsPerStage - 1);
            const int s_prev1 = s_cur;
            if (sub1_in == 0) {
                s_cur = gstep % C::STAGES;
                sm90::mbarrier_wait(&sm.full[s_cur], (gstep / C::STAGES) & 1);
                ++gstep;
                load_sfb(sub >> kSubShift, sfb_cur);
            }
            float sa0_p1, sa1_p1;
            load_sfa(sub, sa0_p1, sa1_p1);
            float sfb_p1[kBlocks];
#pragma unroll
            for (int b = 0; b < kBlocks; ++b) sfb_p1[b] = sfb_cur[b];
            issue_sub_k128(s_cur, sub1_in, p.I - sub * H_BLK, tmp1);

            wgmma::wait_group<1>();
            if (sub1_in == 0) {
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                __syncwarp();
                if (lane == 0) mbar_arrive_cta(&sm.empty[s_prev1]);
            } else {
                post_wait_cfg_split();
            }
            promote_dn_k128<C::BN>(acc, tmp0, sa0_p0, sa1_p0, sfb_p0);

            // Even sub -> tmp0
            const int sub2 = sub + 1;
            const int sub2_in = sub2 & (kSubsPerStage - 1);
            const int s_prev2 = s_cur;
            if (sub2_in == 0) {
                s_cur = gstep % C::STAGES;
                sm90::mbarrier_wait(&sm.full[s_cur], (gstep / C::STAGES) & 1);
                ++gstep;
                load_sfb(sub2 >> kSubShift, sfb_cur);
            }
            load_sfa(sub2, sa0_p0, sa1_p0);
#pragma unroll
            for (int b = 0; b < kBlocks; ++b) sfb_p0[b] = sfb_cur[b];
            issue_sub_k128(s_cur, sub2_in, p.I - sub2 * H_BLK, tmp0);

            wgmma::wait_group<1>();
            if (sub2_in == 0) {
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                __syncwarp();
                if (lane == 0) mbar_arrive_cta(&sm.empty[s_prev2]);
            } else {
                post_wait_cfg_split();
            }
            promote_dn_k128<C::BN>(acc, tmp1, sa0_p1, sa1_p1, sfb_p1);
        }
        if (sub < total_subs) {
            const int sub1_in = sub & (kSubsPerStage - 1);
            const int s_prev1 = s_cur;
            if (sub1_in == 0) {
                s_cur = gstep % C::STAGES;
                sm90::mbarrier_wait(&sm.full[s_cur], (gstep / C::STAGES) & 1);
                ++gstep;
                load_sfb(sub >> kSubShift, sfb_cur);
            }
            float sa0_p1, sa1_p1;
            load_sfa(sub, sa0_p1, sa1_p1);
            float sfb_p1[kBlocks];
#pragma unroll
            for (int b = 0; b < kBlocks; ++b) sfb_p1[b] = sfb_cur[b];
            issue_sub_k128(s_cur, sub1_in, p.I - sub * H_BLK, tmp1);

            wgmma::wait_group<1>();
            if (sub1_in == 0) {
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                __syncwarp();
                if (lane == 0) mbar_arrive_cta(&sm.empty[s_prev1]);
            } else {
                post_wait_cfg_split();
            }
            promote_dn_k128<C::BN>(acc, tmp0, sa0_p0, sa1_p0, sfb_p0);

            wgmma::wait_group<0>();
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncwarp();
            if (lane == 0) mbar_arrive_cta(&sm.empty[s_cur]);
            promote_dn_k128<C::BN>(acc, tmp1, sa0_p1, sa1_p1, sfb_p1);
        } else {
            wgmma::wait_group<0>();
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncwarp();
            if (lane == 0) mbar_arrive_cta(&sm.empty[s_cur]);
            promote_dn_k128<C::BN>(acc, tmp0, sa0_p0, sa1_p0, sfb_p0);
        }

        // Coalesced 16B (uint4) epilogue via SMEM staging.
        constexpr int kElemsPerVec = 16 / sizeof(OutT);
        constexpr int kVecsPerRow = C::BN / kElemsPerVec;
        if constexpr (C::kEpiRows == 64) {
            const int wr0 = warp * 16 + r_in_warp;
#pragma unroll
            for (int j = 0; j < kCols8; ++j) {
                const int col0 = 8 * j + 2 * quad;
                if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
                    const __nv_bfloat162 b0 = __floats2bfloat162_rn(acc.values[4 * j + 0], acc.values[4 * j + 1]);
                    const __nv_bfloat162 b1 = __floats2bfloat162_rn(acc.values[4 * j + 2], acc.values[4 * j + 3]);
                    *reinterpret_cast<std::uint32_t*>(&sm.epi[cw][wr0][col0]) =
                        *reinterpret_cast<const std::uint32_t*>(&b0);
                    *reinterpret_cast<std::uint32_t*>(&sm.epi[cw][wr0 + 8][col0]) =
                        *reinterpret_cast<const std::uint32_t*>(&b1);
                } else {
                    *reinterpret_cast<float2*>(&sm.epi[cw][wr0][col0]) =
                        make_float2(acc.values[4 * j + 0], acc.values[4 * j + 1]);
                    *reinterpret_cast<float2*>(&sm.epi[cw][wr0 + 8][col0]) =
                        make_float2(acc.values[4 * j + 2], acc.values[4 * j + 3]);
                }
            }
            named_bar(bar_id, 128);
            constexpr int kTotalVecs = 64 * kVecsPerRow;
#pragma unroll
            for (int v = ltid; v < kTotalVecs; v += 128) {
                const int lr = v / kVecsPerRow;
                const int vc = v % kVecsPerRow;
                const int gr = m0 + cw * 64 + lr;
                if (gr < p.T) {
                    *reinterpret_cast<uint4*>(
                        p.out + static_cast<std::size_t>(gr) * p.H + n0 + vc * kElemsPerVec) =
                        *reinterpret_cast<const uint4*>(&sm.epi[cw][lr][vc * kElemsPerVec]);
                }
            }
            named_bar(bar_id, 128);
        } else {
            constexpr int kTotalVecs = 16 * kVecsPerRow;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                if (warp == w) {
#pragma unroll
                    for (int j = 0; j < kCols8; ++j) {
                        const int col0 = 8 * j + 2 * quad;
                        if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
                            const __nv_bfloat162 b0 = __floats2bfloat162_rn(acc.values[4 * j + 0], acc.values[4 * j + 1]);
                            const __nv_bfloat162 b1 = __floats2bfloat162_rn(acc.values[4 * j + 2], acc.values[4 * j + 3]);
                            *reinterpret_cast<std::uint32_t*>(&sm.epi[cw][r_in_warp][col0]) =
                                *reinterpret_cast<const std::uint32_t*>(&b0);
                            *reinterpret_cast<std::uint32_t*>(&sm.epi[cw][r_in_warp + 8][col0]) =
                                *reinterpret_cast<const std::uint32_t*>(&b1);
                        } else {
                            *reinterpret_cast<float2*>(&sm.epi[cw][r_in_warp][col0]) =
                                make_float2(acc.values[4 * j + 0], acc.values[4 * j + 1]);
                            *reinterpret_cast<float2*>(&sm.epi[cw][r_in_warp + 8][col0]) =
                                make_float2(acc.values[4 * j + 2], acc.values[4 * j + 3]);
                        }
                    }
                }
                named_bar(bar_id, 128);
                for (int v = ltid; v < kTotalVecs; v += 128) {
                    const int lr = v / kVecsPerRow;
                    const int vc = v % kVecsPerRow;
                    const int gr = m0 + cw * 64 + w * 16 + lr;
                    if (gr < p.T) {
                        *reinterpret_cast<uint4*>(
                            p.out + static_cast<std::size_t>(gr) * p.H + n0 + vc * kElemsPerVec) =
                            *reinterpret_cast<const uint4*>(&sm.epi[cw][lr][vc * kElemsPerVec]);
                    }
                }
                named_bar(bar_id, 128);
            }
        }
    }
}

// 3D. Family 3b High-T (H_BLK=128): Split-N GateUp (BM=64, BN=256, kOutChans=128) + True 4x-Acc DownProj!
// Halves A (x_fp8) memory traffic in GateUp, computes exact 1x128 h_scale across the 2 consumer WGs,
// and enables pure unbranched 4x-acc K=128 QGMMA in DownProj with padded bank-conflict-free epilogue!
template <int STAGES_, int KS_>
struct GuSplitNK128Cfg {
    static constexpr int STAGES = STAGES_;
    static constexpr int KS = KS_;
    static constexpr int kThreads = 384;   // 1 producer + 2 split-N consumer WGs
    static constexpr int kProdRegs = 40;
    static constexpr int kConsRegs = 232;
    static constexpr int kATxBytes = 64 * 128;
    static constexpr int kBTxBytes = 256 * 128;
    static constexpr int kAScaleBytes = 64 * sizeof(float);
    static constexpr int kTxBytes = kATxBytes + kBTxBytes + kAScaleBytes;
    static constexpr int kEmptyArrivals = 8;

    static_assert(KS == 1 || KS == 2 || KS == 4);

    struct Smem {
        union {
            struct {
                alignas(1024) std::uint8_t a[STAGES][64 * 128];
                alignas(1024) std::uint8_t b[STAGES][2][128 * 128];
                alignas(16) float a_scales[STAGES][64];
            } pipe;
            alignas(1024) float epi_part[KS > 1 ? 2 : 1][KS > 1 ? 128 : 1][KS > 1 ? 64 : 1];
        } u;
        alignas(16) std::uint8_t epi_h[2][64][80];  // +16B pad -> 16B aligned & 0 SMEM bank conflicts
        alignas(16) float sm_amax[2][64];
        std::uint64_t full[STAGES];
        std::uint64_t empty[STAGES];
    };
    static constexpr std::size_t kSmemBytes = sizeof(Smem) + 1024;
    static_assert(kSmemBytes <= 227 * 1024, "GuSplitNK128 SMEM exceeds 227 KiB");
};

template <class C>
__global__ void __launch_bounds__(C::kThreads, 1) shared_gu_splitn_k128_qgmma_kernel(
    const __grid_constant__ GuK128Params p) {
    extern __shared__ __align__(1024) unsigned char raw_smem[];
    auto& sm = *reinterpret_cast<typename C::Smem*>(
        (reinterpret_cast<std::uintptr_t>(raw_smem) + 1023u) & ~std::uintptr_t{1023u});

    const int tid = static_cast<int>(threadIdx.x);
    const int wg = tid >> 7;
    const int ltid = tid & 127;

    if (tid == 0) {
        sm90::prefetch_tensor_map(&p.x_map);
        sm90::prefetch_tensor_map(&p.w_map);
#pragma unroll
        for (int s = 0; s < C::STAGES; ++s) {
            sm90::mbarrier_init(&sm.full[s], 1);
            sm90::mbarrier_init(&sm.empty[s], C::kEmptyArrivals);
        }
        sm90::fence_barrier_init();
    }
    __syncthreads();

    const int total_k_stages = p.H >> 7;  // 40
    const int stages_per_kz = total_k_stages / C::KS;
    const int n_scale_cols = (2 * p.I) >> 5;
    const int total_tiles = p.num_n * p.num_m;

    auto decode_tile = [&](int tile_idx, int& n_tile, int& m_tile) {
        if constexpr (C::KS > 1) {
            n_tile = static_cast<int>(blockIdx.x);
            m_tile = static_cast<int>(blockIdx.y);
        } else {
            constexpr int kGroupM = 4;
            const int group_tiles = kGroupM * p.num_n;
            const int grp = tile_idx / group_tiles;
            const int first_m = grp * kGroupM;
            const int m_in_grp = min(kGroupM, p.num_m - first_m);
            const int rem = tile_idx - grp * group_tiles;
            n_tile = rem / m_in_grp;
            m_tile = first_m + (rem % m_in_grp);
        }
    };

    const int kz = (C::KS > 1) ? static_cast<int>(blockIdx.z) : 0;
    const int ks_start = kz * stages_per_kz;
    const int tile_start = (C::KS > 1) ? 0 : static_cast<int>(blockIdx.x);
    const int tile_step = (C::KS > 1) ? total_tiles : static_cast<int>(gridDim.x);
    const int tile_end = (C::KS > 1) ? 1 : total_tiles;

    if (wg == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(C::kProdRegs) : "memory");
        if (ltid == 0) {
            const std::uint32_t stage_tx_bytes =
                p.x_scale_per_tok ? (C::kTxBytes - C::kAScaleBytes) : C::kTxBytes;
            int prefetched = 0;
            if (tile_start < tile_end) {
                int nt0, mt0;
                decode_tile(tile_start, nt0, mt0);
                const int c0_init = nt0 * 128;
                prefetched = (stages_per_kz < C::STAGES) ? stages_per_kz : C::STAGES;
                for (int s = 0; s < prefetched; ++s) {
                    const int k0 = (ks_start + s) * 128;
                    sm90::mbarrier_arrive_expect_tx(&sm.full[s], stage_tx_bytes);
                    sm90::tma_load_2d(sm.u.pipe.b[s][0], &p.w_map, &sm.full[s], k0, c0_init);
                    sm90::tma_load_2d(sm.u.pipe.b[s][0] + 64 * 128, &p.w_map, &sm.full[s], k0, p.I + c0_init);
                    sm90::tma_load_2d(sm.u.pipe.b[s][1], &p.w_map, &sm.full[s], k0, c0_init + 64);
                    sm90::tma_load_2d(sm.u.pipe.b[s][1] + 64 * 128, &p.w_map, &sm.full[s], k0, p.I + c0_init + 64);
                }
            }
            pdl_wait();
            pdl_trigger();

            int gstep = 0;
            for (int tile_idx = tile_start; tile_idx < tile_end; tile_idx += tile_step) {
                int n_tile, m_tile;
                decode_tile(tile_idx, n_tile, m_tile);
                const int c0 = n_tile * 128;
                const int m0 = m_tile * 64;
                for (int step = 0; step < stages_per_kz; ++step, ++gstep) {
                    const int s = gstep % C::STAGES;
                    if (gstep >= C::STAGES) {
                        sm90::mbarrier_wait(&sm.empty[s], ((gstep / C::STAGES) - 1) & 1);
                    }
                    const int k_chunk = ks_start + step;
                    const int k0 = k_chunk * 128;
                    if (gstep >= prefetched) {
                        sm90::mbarrier_arrive_expect_tx(&sm.full[s], stage_tx_bytes);
                        sm90::tma_load_2d(sm.u.pipe.b[s][0], &p.w_map, &sm.full[s], k0, c0);
                        sm90::tma_load_2d(sm.u.pipe.b[s][0] + 64 * 128, &p.w_map, &sm.full[s], k0, p.I + c0);
                        sm90::tma_load_2d(sm.u.pipe.b[s][1], &p.w_map, &sm.full[s], k0, c0 + 64);
                        sm90::tma_load_2d(sm.u.pipe.b[s][1] + 64 * 128, &p.w_map, &sm.full[s], k0, p.I + c0 + 64);
                    }
                    sm90::tma_load_2d(sm.u.pipe.a[s], &p.x_map, &sm.full[s], k0, m0);
                    if (!p.x_scale_per_tok) {
                        tc_tma_bulk_1d_cta(
                            sm.u.pipe.a_scales[s],
                            p.x_scale + static_cast<std::size_t>(k_chunk) * p.T_aligned + m0,
                            C::kAScaleBytes,
                            &sm.full[s]);
                    }
                }
            }
        }
        if constexpr (C::KS > 1) {
            auto cluster = cooperative_groups::this_cluster();
            cluster.sync();
            cluster.sync();
            cluster.sync();
        }
        return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(C::kConsRegs) : "memory");
    const int cw = wg - 1;  // 0 = channels [c0..c0+63], 1 = channels [c0+64..c0+127]
    const int warp = ltid >> 5;
    const int lane = ltid & 31;
    const int quad = lane & 3;
    const int r_in_warp = lane >> 2;
    const int wr0 = warp * 16 + r_in_warp;
    const int bar_id = 1 + cw;

    const std::uint32_t a_desc_lo0 = sm90::shared_address(sm.u.pipe.a[0]) >> 4;
    const std::uint32_t b_desc_lo0 = sm90::shared_address(sm.u.pipe.b[0][cw]) >> 4;
    constexpr std::uint32_t kAStageStrideLo = (64 * 128) >> 4;
    constexpr std::uint32_t kBStageStrideLo = (2 * 128 * 128) >> 4;

    auto issue_4x = [&](int s_cur, float (&tmp)[64]) {
        const std::uint32_t a_lo = a_desc_lo0 + static_cast<std::uint32_t>(s_cur) * kAStageStrideLo;
        const std::uint32_t b_lo = b_desc_lo0 + static_cast<std::uint32_t>(s_cur) * kBStageStrideLo;
        tc_fence_arr64(tmp);
        wgmma::fence();
        tc_wgmma_e4m3_128_overwrite(tc_make_desc_from_lo_128b(a_lo + 0), tc_make_desc_from_lo_128b(b_lo + 0), tmp);
        tc_wgmma_e4m3_128_acc(tc_make_desc_from_lo_128b(a_lo + 2), tc_make_desc_from_lo_128b(b_lo + 2), tmp);
        tc_wgmma_e4m3_128_acc(tc_make_desc_from_lo_128b(a_lo + 4), tc_make_desc_from_lo_128b(b_lo + 4), tmp);
        tc_wgmma_e4m3_128_acc(tc_make_desc_from_lo_128b(a_lo + 6), tc_make_desc_from_lo_128b(b_lo + 6), tmp);
        wgmma::commit_group();
        tc_fence_arr64(tmp);
    };

    auto promote_gu = [&](float (&acc)[64], const float (&tmp)[64], float sa0, float sa1, float4 sb) {
        const float sc_g0_0 = sa0 * sb.x, sc_g0_1 = sa1 * sb.x;
        const float sc_g1_0 = sa0 * sb.y, sc_g1_1 = sa1 * sb.y;
        const float sc_u0_0 = sa0 * sb.z, sc_u0_1 = sa1 * sb.z;
        const float sc_u1_0 = sa0 * sb.w, sc_u1_1 = sa1 * sb.w;
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const int i = v * 4;
            acc[i + 0] = fmaf(tmp[i + 0], sc_g0_0, acc[i + 0]);
            acc[i + 1] = fmaf(tmp[i + 1], sc_g0_0, acc[i + 1]);
            acc[i + 2] = fmaf(tmp[i + 2], sc_g0_1, acc[i + 2]);
            acc[i + 3] = fmaf(tmp[i + 3], sc_g0_1, acc[i + 3]);

            acc[16 + i + 0] = fmaf(tmp[16 + i + 0], sc_g1_0, acc[16 + i + 0]);
            acc[16 + i + 1] = fmaf(tmp[16 + i + 1], sc_g1_0, acc[16 + i + 1]);
            acc[16 + i + 2] = fmaf(tmp[16 + i + 2], sc_g1_1, acc[16 + i + 2]);
            acc[16 + i + 3] = fmaf(tmp[16 + i + 3], sc_g1_1, acc[16 + i + 3]);

            acc[32 + i + 0] = fmaf(tmp[32 + i + 0], sc_u0_0, acc[32 + i + 0]);
            acc[32 + i + 1] = fmaf(tmp[32 + i + 1], sc_u0_0, acc[32 + i + 1]);
            acc[32 + i + 2] = fmaf(tmp[32 + i + 2], sc_u0_1, acc[32 + i + 2]);
            acc[32 + i + 3] = fmaf(tmp[32 + i + 3], sc_u0_1, acc[32 + i + 3]);

            acc[48 + i + 0] = fmaf(tmp[48 + i + 0], sc_u1_0, acc[48 + i + 0]);
            acc[48 + i + 1] = fmaf(tmp[48 + i + 1], sc_u1_0, acc[48 + i + 1]);
            acc[48 + i + 2] = fmaf(tmp[48 + i + 2], sc_u1_1, acc[48 + i + 2]);
            acc[48 + i + 3] = fmaf(tmp[48 + i + 3], sc_u1_1, acc[48 + i + 3]);
        }
    };

    int gstep = 0;
    for (int tile_idx = tile_start; tile_idx < tile_end; tile_idx += tile_step) {
        int n_tile, m_tile;
        decode_tile(tile_idx, n_tile, m_tile);
        const int c0 = n_tile * 128;
        const int cw_c0 = c0 + cw * 64;
        const int m0 = m_tile * 64;
        const int row0 = m0 + wr0;
        const int row1 = row0 + 8;
        const bool v_r0 = (row0 < p.T);
        const bool v_r1 = (row1 < p.T);
        const int gb0 = cw_c0 >> 5;
        const int ub0 = (p.I + cw_c0) >> 5;
        const bool vb0 = (cw_c0 < p.I);
        const bool vb1 = (cw_c0 + 32 < p.I);

        auto load_sb = [&](int k_chunk) -> float4 {
            const float* sb_row = p.s_gu + static_cast<std::size_t>(k_chunk) * n_scale_cols;
            return make_float4(
                vb0 ? __ldg(sb_row + gb0) : 0.0f,
                vb1 ? __ldg(sb_row + gb0 + 1) : 0.0f,
                vb0 ? __ldg(sb_row + ub0) : 0.0f,
                vb1 ? __ldg(sb_row + ub0 + 1) : 0.0f);
        };

        const float sa0_tok = (p.x_scale_per_tok && v_r0) ? __ldg(p.x_scale + row0) : 0.0f;
        const float sa1_tok = (p.x_scale_per_tok && v_r1) ? __ldg(p.x_scale + row1) : 0.0f;

        float acc[64];
#pragma unroll
        for (int i = 0; i < 64; ++i) acc[i] = 0.0f;
        float tmp0[64], tmp1[64];

        int s_prev = gstep % C::STAGES;
        sm90::mbarrier_wait(&sm.full[s_prev], (gstep / C::STAGES) & 1);
        float sa0_0 = p.x_scale_per_tok ? sa0_tok : sm.u.pipe.a_scales[s_prev][wr0];
        float sa1_0 = p.x_scale_per_tok ? sa1_tok : sm.u.pipe.a_scales[s_prev][wr0 + 8];
        float4 sb_0 = load_sb(ks_start);
        issue_4x(s_prev, tmp0);
        ++gstep;

        int step = 1;
        for (; step + 1 < stages_per_kz; step += 2) {
            const int s1 = gstep % C::STAGES;
            sm90::mbarrier_wait(&sm.full[s1], (gstep / C::STAGES) & 1);
            const float sa0_1 = p.x_scale_per_tok ? sa0_tok : sm.u.pipe.a_scales[s1][wr0];
            const float sa1_1 = p.x_scale_per_tok ? sa1_tok : sm.u.pipe.a_scales[s1][wr0 + 8];
            const float4 sb_1 = load_sb(ks_start + step);
            issue_4x(s1, tmp1);
            ++gstep;

            wgmma::wait_group<1>();
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncwarp();
            if (lane == 0) mbar_arrive_cta(&sm.empty[s_prev]);
            promote_gu(acc, tmp0, sa0_0, sa1_0, sb_0);

            const int s2 = gstep % C::STAGES;
            sm90::mbarrier_wait(&sm.full[s2], (gstep / C::STAGES) & 1);
            sa0_0 = p.x_scale_per_tok ? sa0_tok : sm.u.pipe.a_scales[s2][wr0];
            sa1_0 = p.x_scale_per_tok ? sa1_tok : sm.u.pipe.a_scales[s2][wr0 + 8];
            sb_0 = load_sb(ks_start + step + 1);
            issue_4x(s2, tmp0);
            ++gstep;

            wgmma::wait_group<1>();
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncwarp();
            if (lane == 0) mbar_arrive_cta(&sm.empty[s1]);
            promote_gu(acc, tmp1, sa0_1, sa1_1, sb_1);
            s_prev = s2;
        }
        if (step < stages_per_kz) {
            const int s1 = gstep % C::STAGES;
            sm90::mbarrier_wait(&sm.full[s1], (gstep / C::STAGES) & 1);
            const float sa0_1 = p.x_scale_per_tok ? sa0_tok : sm.u.pipe.a_scales[s1][wr0];
            const float sa1_1 = p.x_scale_per_tok ? sa1_tok : sm.u.pipe.a_scales[s1][wr0 + 8];
            const float4 sb_1 = load_sb(ks_start + step);
            issue_4x(s1, tmp1);
            ++gstep;

            wgmma::wait_group<1>();
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncwarp();
            if (lane == 0) mbar_arrive_cta(&sm.empty[s_prev]);
            promote_gu(acc, tmp0, sa0_0, sa1_0, sb_0);

            wgmma::wait_group<0>();
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncwarp();
            if (lane == 0) mbar_arrive_cta(&sm.empty[s1]);
            promote_gu(acc, tmp1, sa0_1, sa1_1, sb_1);
        } else {
            wgmma::wait_group<0>();
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncwarp();
            if (lane == 0) mbar_arrive_cta(&sm.empty[s_prev]);
            promote_gu(acc, tmp0, sa0_0, sa1_0, sb_0);
        }

        if constexpr (C::KS > 1) {
            auto cluster = cooperative_groups::this_cluster();
            cluster.sync();
#pragma unroll
            for (int i = 0; i < 64; ++i) {
                sm.u.epi_part[cw][ltid][i] = acc[i];
            }
            cluster.sync();
            if (kz != 0) {
                cluster.sync();
                return;
            }
#pragma unroll
            for (int r = 1; r < C::KS; ++r) {
                const float* peer = cluster.map_shared_rank(&sm.u.epi_part[cw][0][0], r);
#pragma unroll
                for (int i = 0; i < 64; ++i) {
                    acc[i] += peer[ltid * 64 + i];
                }
            }
            cluster.sync();
        }

        // Fused SwiGLU + 2-WG shared 1x128 amax reduction + bank-conflict-free uint4 h_fp8 store!
        float h0[16], h1[16];
        float amax0 = 0.0f, amax1 = 0.0f;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int i = v * 4;
            const int local_c = v * 8 + quad * 2;
            if (cw_c0 + local_c < p.I) {
                h0[2 * v + 0] = apply_swiglu_clamp(bf16_round(acc[i + 0]), bf16_round(acc[32 + i + 0]), p.swiglu_limit);
                h0[2 * v + 1] = apply_swiglu_clamp(bf16_round(acc[i + 1]), bf16_round(acc[32 + i + 1]), p.swiglu_limit);
                h1[2 * v + 0] = apply_swiglu_clamp(bf16_round(acc[i + 2]), bf16_round(acc[32 + i + 2]), p.swiglu_limit);
                h1[2 * v + 1] = apply_swiglu_clamp(bf16_round(acc[i + 3]), bf16_round(acc[32 + i + 3]), p.swiglu_limit);
                amax0 = fmaxf(amax0, fmaxf(fabsf(h0[2 * v + 0]), fabsf(h0[2 * v + 1])));
                amax1 = fmaxf(amax1, fmaxf(fabsf(h1[2 * v + 0]), fabsf(h1[2 * v + 1])));
            } else {
                h0[2 * v + 0] = 0.0f;
                h0[2 * v + 1] = 0.0f;
                h1[2 * v + 0] = 0.0f;
                h1[2 * v + 1] = 0.0f;
            }
        }
        amax0 = fmaxf(amax0, __shfl_xor_sync(kFullMask, amax0, 1));
        amax0 = fmaxf(amax0, __shfl_xor_sync(kFullMask, amax0, 2));
        amax1 = fmaxf(amax1, __shfl_xor_sync(kFullMask, amax1, 1));
        amax1 = fmaxf(amax1, __shfl_xor_sync(kFullMask, amax1, 2));

        if (quad == 0) {
            sm.sm_amax[cw][wr0] = amax0;
            sm.sm_amax[cw][wr0 + 8] = amax1;
        }
        named_bar(3, 256);
        const float full_amax0 = fmaxf(sm.sm_amax[0][wr0], sm.sm_amax[1][wr0]);
        const float full_amax1 = fmaxf(sm.sm_amax[0][wr0 + 8], sm.sm_amax[1][wr0 + 8]);
        named_bar(3, 256);

        const float sc0 = fmaxf(full_amax0, 1e-10f) * (1.0f / 448.0f);
        const float sc1 = fmaxf(full_amax1, 1e-10f) * (1.0f / 448.0f);
        const float inv0 = 1.0f / sc0;
        const float inv1 = 1.0f / sc1;

        if (cw == 0 && quad == 0) {
            const std::size_t sc_off = static_cast<std::size_t>(n_tile) * p.T_aligned;
            if (row0 < p.T_aligned) p.h_scale[sc_off + row0] = v_r0 ? sc0 : 0.0f;
            if (row1 < p.T_aligned) p.h_scale[sc_off + row1] = v_r1 ? sc1 : 0.0f;
        }

        if (vb0) {
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int local_c = v * 8 + quad * 2;
                *reinterpret_cast<std::uint16_t*>(&sm.epi_h[cw][wr0][local_c]) =
                    cvt_f32x2_to_e4m3x2_tc(h0[2 * v + 0] * inv0, h0[2 * v + 1] * inv0);
                *reinterpret_cast<std::uint16_t*>(&sm.epi_h[cw][wr0 + 8][local_c]) =
                    cvt_f32x2_to_e4m3x2_tc(h1[2 * v + 0] * inv1, h1[2 * v + 1] * inv1);
            }
            named_bar(bar_id, 128);
            constexpr int kVecsPerRow = 4;  // 64B / 16B
            constexpr int kTotalVecs = 64 * kVecsPerRow;
#pragma unroll
            for (int v = ltid; v < kTotalVecs; v += 128) {
                const int lr = v >> 2;
                const int vc = v & 3;
                const int gr = m0 + lr;
                const int gc = cw_c0 + vc * 16;
                if (gr < p.T && gc < p.I) {
                    *reinterpret_cast<uint4*>(p.h_fp8 + static_cast<std::size_t>(gr) * p.I + gc) =
                        *reinterpret_cast<const uint4*>(&sm.epi_h[cw][lr][vc * 16]);
                }
            }
            named_bar(bar_id, 128);
        }
    }
}

// 3E. Stage 2 (H_BLK=128): True 4x-Acc Pre-Aligned K=128 DownProj QGMMA + Async TMA Store!
// Features: 4x-acc inline PTX QGMMA, precomputed descriptor lo, TMA bulk 1D a_scales,
// B prefetch before pdl_wait, SWIZZLE_128B 0-bank-conflict async TMA store (overlapped with next tile!).
template <typename OutT>
struct Dn4xK128Params {
    CUtensorMap h_map;
    CUtensorMap w_map;
    CUtensorMap out_map;
    const float* h_scale;  // [ceil(I/128), T_aligned]
    const float* s_dn;     // [ceil(I/128), H/32]
    OutT* out;
    int T;
    int T_aligned;
    int H;
    int I;
    int num_n;
    int num_m;
};

template <int CW_, int STAGES_, typename OutT>
struct Dn4xK128Cfg {
    static constexpr int CW = CW_;
    static constexpr int BM = 64 * CW;
    static constexpr int STAGES = STAGES_;
    static constexpr int kThreads = 128 * (1 + CW);
    static constexpr bool kTwoCtaPerSm = (CW == 1 && STAGES <= 3 && sizeof(OutT) == 2);
    // 2 CTAs/SM requires 128*(kProdRegs + kConsRegs) <= 32768 -> 24 + 232 = 256!
    static constexpr int kProdRegs = kTwoCtaPerSm ? 24 : 40;
    static constexpr int kConsRegs = 232;
    static constexpr int kATxBytes = CW * 64 * 128;
    static constexpr int kBTxBytes = 128 * 128;
    static constexpr int kAScaleBytes = BM * sizeof(float);
    static constexpr int kTxBytes = kATxBytes + kBTxBytes + kAScaleBytes;
    static constexpr int kEmptyArrivals = CW * 4;
    static constexpr int kEpiRows = (sizeof(OutT) == 2) ? 64 : 16;
    static constexpr int kEpiStride = (sizeof(OutT) == 2) ? 64 : 136;

    struct Smem {
        alignas(1024) std::uint8_t a[STAGES][CW][64 * 128];
        alignas(1024) std::uint8_t b[STAGES][128 * 128];
        alignas(16) float a_scales[STAGES][BM];
        // For BF16: two 64x64 SWIZZLE_128B boxes per CW for async TMA store (zero bank conflicts!).
        // For FP32: 16x136 padded staging buffer for coalesced STG.E.128.
        alignas(1024) OutT epi[CW][sizeof(OutT) == 2 ? 2 : 1][kEpiRows][kEpiStride];
        std::uint64_t full[STAGES];
        std::uint64_t empty[STAGES];
    };
    static constexpr std::size_t kSmemBytes = sizeof(Smem) + 1024;
    static_assert(kSmemBytes <= 227 * 1024, "Dn4xK128 SMEM exceeds 227 KiB");
};

template <class C, typename OutT>
__global__ void __launch_bounds__(C::kThreads, C::kTwoCtaPerSm ? 2 : 1)
shared_dn_4x_k128_qgmma_kernel(const __grid_constant__ Dn4xK128Params<OutT> p) {
    extern __shared__ __align__(1024) unsigned char raw_smem[];
    auto& sm = *reinterpret_cast<typename C::Smem*>(
        (reinterpret_cast<std::uintptr_t>(raw_smem) + 1023u) & ~std::uintptr_t{1023u});

    const int tid = static_cast<int>(threadIdx.x);
    const int wg = tid >> 7;
    const int ltid = tid & 127;

    if (tid == 0) {
        sm90::prefetch_tensor_map(&p.h_map);
        sm90::prefetch_tensor_map(&p.w_map);
        if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
            sm90::prefetch_tensor_map(&p.out_map);
        }
#pragma unroll
        for (int s = 0; s < C::STAGES; ++s) {
            sm90::mbarrier_init(&sm.full[s], 1);
            sm90::mbarrier_init(&sm.empty[s], C::kEmptyArrivals);
        }
        sm90::fence_barrier_init();
    }
    __syncthreads();

    const int k_full = p.I >> 7;            // 4 (I=576) or 2 (I=288)
    const int k_tail = p.I & 127;           // 64 (I=576) or 32 (I=288)
    const int k_stages = (p.I + 127) >> 7;  // 5 (I=576) or 3 (I=288)
    const int n_scale_cols = p.H >> 5;      // 160
    const int total_tiles = p.num_n * p.num_m;

    auto decode_tile = [&](int tile_idx, int& n_tile, int& m_tile) {
        constexpr int kGroupM = 4;
        const int group_tiles = kGroupM * p.num_n;
        const int grp = tile_idx / group_tiles;
        const int first_m = grp * kGroupM;
        const int m_in_grp = min(kGroupM, p.num_m - first_m);
        const int rem = tile_idx - grp * group_tiles;
        n_tile = rem / m_in_grp;
        m_tile = first_m + (rem % m_in_grp);
    };

    if (wg == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(C::kProdRegs) : "memory");
        if (ltid == 0) {
            const int cta0 = static_cast<int>(blockIdx.x);
            int prefetched = 0;
            if (cta0 < total_tiles) {
                int nt0, mt0;
                decode_tile(cta0, nt0, mt0);
                const int n0_init = nt0 * 128;
                prefetched = (k_stages < C::STAGES) ? k_stages : C::STAGES;
                for (int s = 0; s < prefetched; ++s) {
                    const int k0 = s * 128;
                    sm90::mbarrier_arrive_expect_tx(&sm.full[s], C::kTxBytes);
                    sm90::tma_load_2d(sm.b[s], &p.w_map, &sm.full[s], k0, n0_init);
                    sm90::tma_load_2d(sm.b[s] + 64 * 128, &p.w_map, &sm.full[s], k0, n0_init + 64);
                }
            }
            pdl_wait();
            pdl_trigger();

            int gstep = 0;
            for (int tile_idx = cta0; tile_idx < total_tiles; tile_idx += static_cast<int>(gridDim.x)) {
                int n_tile, m_tile;
                decode_tile(tile_idx, n_tile, m_tile);
                const int n0 = n_tile * 128;
                const int m0 = m_tile * C::BM;
                for (int ks = 0; ks < k_stages; ++ks, ++gstep) {
                    const int s = gstep % C::STAGES;
                    if (gstep >= C::STAGES) {
                        sm90::mbarrier_wait(&sm.empty[s], ((gstep / C::STAGES) - 1) & 1);
                    }
                    const int k0 = ks * 128;
                    if (gstep >= prefetched) {
                        sm90::mbarrier_arrive_expect_tx(&sm.full[s], C::kTxBytes);
                        sm90::tma_load_2d(sm.b[s], &p.w_map, &sm.full[s], k0, n0);
                        sm90::tma_load_2d(sm.b[s] + 64 * 128, &p.w_map, &sm.full[s], k0, n0 + 64);
                    }
#pragma unroll
                    for (int cw = 0; cw < C::CW; ++cw) {
                        sm90::tma_load_2d(sm.a[s][cw], &p.h_map, &sm.full[s], k0, m0 + cw * 64);
                    }
                    tc_tma_bulk_1d_cta(
                        sm.a_scales[s],
                        p.h_scale + static_cast<std::size_t>(ks) * p.T_aligned + m0,
                        C::kAScaleBytes,
                        &sm.full[s]);
                }
            }
        }
        return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(C::kConsRegs) : "memory");
    const int cw = wg - 1;
    const int warp = ltid >> 5;
    const int lane = ltid & 31;
    const int quad = lane & 3;
    const int r_in_warp = lane >> 2;
    const int wr0 = warp * 16 + r_in_warp;
    const int m_wg_off = cw * 64;
    const int bar_id = 1 + cw;

    const std::uint32_t a_desc_lo0 = sm90::shared_address(sm.a[0][cw]) >> 4;
    const std::uint32_t b_desc_lo0 = sm90::shared_address(sm.b[0]) >> 4;
    constexpr std::uint32_t kAStageStrideLo = (C::CW * 64 * 128) >> 4;
    constexpr std::uint32_t kBStageStrideLo = (128 * 128) >> 4;

    auto issue_chunk = [&](int s_cur, int ks, float (&tmp)[64]) {
        const std::uint32_t a_lo = a_desc_lo0 + static_cast<std::uint32_t>(s_cur) * kAStageStrideLo;
        const std::uint32_t b_lo = b_desc_lo0 + static_cast<std::uint32_t>(s_cur) * kBStageStrideLo;
        tc_fence_arr64(tmp);
        wgmma::fence();
        tc_wgmma_e4m3_128_overwrite(tc_make_desc_from_lo_128b(a_lo + 0), tc_make_desc_from_lo_128b(b_lo + 0), tmp);
        if (ks < k_full) {
            tc_wgmma_e4m3_128_acc(tc_make_desc_from_lo_128b(a_lo + 2), tc_make_desc_from_lo_128b(b_lo + 2), tmp);
            tc_wgmma_e4m3_128_acc(tc_make_desc_from_lo_128b(a_lo + 4), tc_make_desc_from_lo_128b(b_lo + 4), tmp);
            tc_wgmma_e4m3_128_acc(tc_make_desc_from_lo_128b(a_lo + 6), tc_make_desc_from_lo_128b(b_lo + 6), tmp);
        } else {
            if (k_tail >= 64) {
                tc_wgmma_e4m3_128_acc(tc_make_desc_from_lo_128b(a_lo + 2), tc_make_desc_from_lo_128b(b_lo + 2), tmp);
            }
            if (k_tail >= 96) {
                tc_wgmma_e4m3_128_acc(tc_make_desc_from_lo_128b(a_lo + 4), tc_make_desc_from_lo_128b(b_lo + 4), tmp);
            }
        }
        wgmma::commit_group();
        tc_fence_arr64(tmp);
    };

    auto promote_dn4 = [&](float (&acc)[64], const float (&tmp)[64], float sa0, float sa1, float4 sb) {
        const float sb_arr[4] = {sb.x, sb.y, sb.z, sb.w};
#pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            const float sc0 = sa0 * sb_arr[blk];
            const float sc1 = sa1 * sb_arr[blk];
            const int base = blk * 16;
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                const int i = base + v * 4;
                acc[i + 0] = fmaf(tmp[i + 0], sc0, acc[i + 0]);
                acc[i + 1] = fmaf(tmp[i + 1], sc0, acc[i + 1]);
                acc[i + 2] = fmaf(tmp[i + 2], sc1, acc[i + 2]);
                acc[i + 3] = fmaf(tmp[i + 3], sc1, acc[i + 3]);
            }
        }
    };

    int gstep = 0;
    bool has_pending_tma_store = false;
    for (int tile_idx = static_cast<int>(blockIdx.x); tile_idx < total_tiles;
         tile_idx += static_cast<int>(gridDim.x)) {
        int n_tile, m_tile;
        decode_tile(tile_idx, n_tile, m_tile);
        const int n0 = n_tile * 128;
        const int m0 = m_tile * C::BM;
        const int nb0 = n0 >> 5;

        auto load_sb = [&](int ks) -> float4 {
            return __ldg(reinterpret_cast<const float4*>(
                p.s_dn + static_cast<std::size_t>(ks) * n_scale_cols + nb0));
        };

        float acc[64];
#pragma unroll
        for (int i = 0; i < 64; ++i) acc[i] = 0.0f;
        float tmp0[64], tmp1[64];

        int s_prev = gstep % C::STAGES;
        sm90::mbarrier_wait(&sm.full[s_prev], (gstep / C::STAGES) & 1);
        float sa0_0 = sm.a_scales[s_prev][m_wg_off + wr0];
        float sa1_0 = sm.a_scales[s_prev][m_wg_off + wr0 + 8];
        float4 sb_0 = load_sb(0);
        issue_chunk(s_prev, 0, tmp0);
        ++gstep;

        int ks = 1;
        for (; ks + 1 < k_stages; ks += 2) {
            const int s1 = gstep % C::STAGES;
            sm90::mbarrier_wait(&sm.full[s1], (gstep / C::STAGES) & 1);
            const float sa0_1 = sm.a_scales[s1][m_wg_off + wr0];
            const float sa1_1 = sm.a_scales[s1][m_wg_off + wr0 + 8];
            const float4 sb_1 = load_sb(ks);
            issue_chunk(s1, ks, tmp1);
            ++gstep;

            wgmma::wait_group<1>();
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncwarp();
            if (lane == 0) mbar_arrive_cta(&sm.empty[s_prev]);
            promote_dn4(acc, tmp0, sa0_0, sa1_0, sb_0);

            const int s2 = gstep % C::STAGES;
            sm90::mbarrier_wait(&sm.full[s2], (gstep / C::STAGES) & 1);
            sa0_0 = sm.a_scales[s2][m_wg_off + wr0];
            sa1_0 = sm.a_scales[s2][m_wg_off + wr0 + 8];
            sb_0 = load_sb(ks + 1);
            issue_chunk(s2, ks + 1, tmp0);
            ++gstep;

            wgmma::wait_group<1>();
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncwarp();
            if (lane == 0) mbar_arrive_cta(&sm.empty[s1]);
            promote_dn4(acc, tmp1, sa0_1, sa1_1, sb_1);
            s_prev = s2;
        }
        if (ks < k_stages) {
            const int s1 = gstep % C::STAGES;
            sm90::mbarrier_wait(&sm.full[s1], (gstep / C::STAGES) & 1);
            const float sa0_1 = sm.a_scales[s1][m_wg_off + wr0];
            const float sa1_1 = sm.a_scales[s1][m_wg_off + wr0 + 8];
            const float4 sb_1 = load_sb(ks);
            issue_chunk(s1, ks, tmp1);
            ++gstep;

            wgmma::wait_group<1>();
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncwarp();
            if (lane == 0) mbar_arrive_cta(&sm.empty[s_prev]);
            promote_dn4(acc, tmp0, sa0_0, sa1_0, sb_0);

            wgmma::wait_group<0>();
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncwarp();
            if (lane == 0) mbar_arrive_cta(&sm.empty[s1]);
            promote_dn4(acc, tmp1, sa0_1, sa1_1, sb_1);
        } else {
            wgmma::wait_group<0>();
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncwarp();
            if (lane == 0) mbar_arrive_cta(&sm.empty[s_prev]);
            promote_dn4(acc, tmp0, sa0_0, sa1_0, sb_0);
        }

        if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
            // Wait for previous tile's async TMA store to finish reading sm.epi[cw] before overwriting!
            if (has_pending_tma_store) {
                if (ltid == 0) {
                    asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
                }
                named_bar(bar_id, 128);
            }
            // Write two 64x64 BF16 boxes with SWIZZLE_128B layout -> 0 SMEM bank conflicts!
            const int swz_r0 = wr0 & 7;
            const int swz_r1 = (wr0 + 8) & 7;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int jj = half * 8 + j;
                    const __nv_bfloat162 b0 = __floats2bfloat162_rn(acc[4 * jj + 0], acc[4 * jj + 1]);
                    const __nv_bfloat162 b1 = __floats2bfloat162_rn(acc[4 * jj + 2], acc[4 * jj + 3]);
                    const int c0 = ((j ^ swz_r0) << 3) + (quad << 1);
                    const int c1 = ((j ^ swz_r1) << 3) + (quad << 1);
                    *reinterpret_cast<std::uint32_t*>(&sm.epi[cw][half][wr0][c0]) =
                        *reinterpret_cast<const std::uint32_t*>(&b0);
                    *reinterpret_cast<std::uint32_t*>(&sm.epi[cw][half][wr0 + 8][c1]) =
                        *reinterpret_cast<const std::uint32_t*>(&b1);
                }
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            named_bar(bar_id, 128);
            if (ltid == 0) {
                tc_tma_store_2d(&sm.epi[cw][0][0][0], &p.out_map, n0, m0 + m_wg_off);
                tc_tma_store_2d(&sm.epi[cw][1][0][0], &p.out_map, n0 + 64, m0 + m_wg_off);
                asm volatile("cp.async.bulk.commit_group;" ::: "memory");
            }
            has_pending_tma_store = true;
        } else {
            constexpr int kElemsPerVec = 16 / sizeof(OutT);
            constexpr int kVecsPerRow = 128 / kElemsPerVec;
            constexpr int kTotalVecs = 16 * kVecsPerRow;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                if (warp == w) {
#pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        const int col0 = 8 * j + 2 * quad;
                        *reinterpret_cast<float2*>(&sm.epi[cw][0][r_in_warp][col0]) =
                            make_float2(acc[4 * j + 0], acc[4 * j + 1]);
                        *reinterpret_cast<float2*>(&sm.epi[cw][0][r_in_warp + 8][col0]) =
                            make_float2(acc[4 * j + 2], acc[4 * j + 3]);
                    }
                }
                named_bar(bar_id, 128);
                for (int v = ltid; v < kTotalVecs; v += 128) {
                    const int lr = v / kVecsPerRow;
                    const int vc = v % kVecsPerRow;
                    const int gr = m0 + m_wg_off + w * 16 + lr;
                    if (gr < p.T) {
                        *reinterpret_cast<uint4*>(
                            p.out + static_cast<std::size_t>(gr) * p.H + n0 + vc * kElemsPerVec) =
                            *reinterpret_cast<const uint4*>(&sm.epi[cw][0][lr][vc * kElemsPerVec]);
                    }
                }
                named_bar(bar_id, 128);
            }
        }
    }
    if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
        if (has_pending_tma_store && ltid == 0) {
            asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
        }
    }
}

template <class C1>
void launch_gu_splitn_k128(GuK128Params& p1, int T, int I, int sms, int device, cudaStream_t stream) {
    ensure_smem_attr<&shared_gu_splitn_k128_qgmma_kernel<C1>, static_cast<int>(C1::kSmemBytes)>(device);
    p1.num_n = (I + 127) / 128;
    p1.num_m = (T + 63) / 64;

    cudaLaunchConfig_t cfg{};
    if constexpr (C1::KS > 1) {
        cfg.gridDim = dim3(
            static_cast<unsigned>(p1.num_n),
            static_cast<unsigned>(p1.num_m),
            static_cast<unsigned>(C1::KS));
    } else {
        cfg.gridDim = dim3(static_cast<unsigned>(std::min(p1.num_n * p1.num_m, sms)));
    }
    cfg.blockDim = dim3(C1::kThreads);
    cfg.dynamicSmemBytes = C1::kSmemBytes;
    cfg.stream = stream;

    cudaLaunchAttribute attrs[2];
    int na = 0;
    attrs[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[na].val.programmaticStreamSerializationAllowed = 1;
    ++na;
    if constexpr (C1::KS > 1) {
        attrs[na].id = cudaLaunchAttributeClusterDimension;
        attrs[na].val.clusterDim.x = 1;
        attrs[na].val.clusterDim.y = 1;
        attrs[na].val.clusterDim.z = C1::KS;
        ++na;
    }
    cfg.attrs = attrs;
    cfg.numAttrs = na;
    const cudaError_t err = cudaLaunchKernelEx(&cfg, shared_gu_splitn_k128_qgmma_kernel<C1>, p1);
    TORCH_CHECK(err == cudaSuccess, "shared_gu_splitn_k128 launch failed: ", cudaGetErrorString(err));
}

template <class C2, typename OutT>
void launch_dn_4x_k128(Dn4xK128Params<OutT>& p2, int T, int H, int sms, int device, cudaStream_t stream) {
    ensure_smem_attr<&shared_dn_4x_k128_qgmma_kernel<C2, OutT>, static_cast<int>(C2::kSmemBytes)>(device);
    p2.num_n = H / 128;
    p2.num_m = (T + C2::BM - 1) / C2::BM;
    const int max_ctas = C2::kTwoCtaPerSm ? (sms * 2) : sms;

    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(static_cast<unsigned>(std::min(p2.num_n * p2.num_m, max_ctas)));
    cfg.blockDim = dim3(C2::kThreads);
    cfg.dynamicSmemBytes = C2::kSmemBytes;
    cfg.stream = stream;

    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    const cudaError_t err = cudaLaunchKernelEx(&cfg, shared_dn_4x_k128_qgmma_kernel<C2, OutT>, p2);
    TORCH_CHECK(err == cudaSuccess, "shared_dn_4x_k128 launch failed: ", cudaGetErrorString(err));
}

template <class C1>
void launch_gu_k128_qgmma(GuK128Params& p1, int T, int I, int sms, int device, cudaStream_t stream) {
    ensure_smem_attr<&shared_gu_fp8_k128_qgmma_kernel<C1>, static_cast<int>(C1::kSmemBytes)>(device);
    p1.num_n = (I + C1::kOutChans - 1) / C1::kOutChans;
    p1.num_m = (T + C1::BM - 1) / C1::BM;

    cudaLaunchConfig_t cfg{};
    if constexpr (C1::KS > 1) {
        cfg.gridDim = dim3(
            static_cast<unsigned>(p1.num_n),
            static_cast<unsigned>(p1.num_m),
            static_cast<unsigned>(C1::KS));
    } else {
        cfg.gridDim = dim3(static_cast<unsigned>(std::min(p1.num_n * p1.num_m, sms)));
    }
    cfg.blockDim = dim3(C1::kThreads);
    cfg.dynamicSmemBytes = C1::kSmemBytes;
    cfg.stream = stream;

    cudaLaunchAttribute attrs[2];
    int na = 0;
    attrs[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[na].val.programmaticStreamSerializationAllowed = 1;
    ++na;
    if constexpr (C1::KS > 1) {
        attrs[na].id = cudaLaunchAttributeClusterDimension;
        attrs[na].val.clusterDim.x = 1;
        attrs[na].val.clusterDim.y = 1;
        attrs[na].val.clusterDim.z = C1::KS;
        ++na;
    }
    cfg.attrs = attrs;
    cfg.numAttrs = na;
    const cudaError_t err = cudaLaunchKernelEx(&cfg, shared_gu_fp8_k128_qgmma_kernel<C1>, p1);
    TORCH_CHECK(err == cudaSuccess, "shared_gu_fp8_k128_qgmma launch failed: ", cudaGetErrorString(err));
}

template <class C2, int H_BLK, typename OutT>
void launch_dn_k128_qgmma(DnK128Params<OutT>& p2, int T, int H, int sms, int device, cudaStream_t stream) {
    ensure_smem_attr<&shared_dn_fp8_k128_qgmma_kernel<C2, H_BLK, OutT>, static_cast<int>(C2::kSmemBytes)>(device);
    p2.num_n = H / C2::BN;
    p2.num_m = (T + C2::BM - 1) / C2::BM;

    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(static_cast<unsigned>(std::min(p2.num_n * p2.num_m, sms)));
    cfg.blockDim = dim3(C2::kThreads);
    cfg.dynamicSmemBytes = C2::kSmemBytes;
    cfg.stream = stream;

    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    const cudaError_t err = cudaLaunchKernelEx(&cfg, shared_dn_fp8_k128_qgmma_kernel<C2, H_BLK, OutT>, p2);
    TORCH_CHECK(err == cudaSuccess, "shared_dn_fp8_k128_qgmma launch failed: ", cudaGetErrorString(err));
}

template <typename OutT>
void launch_wide_t_k128_fp8_qgmma(
    const __nv_bfloat16* x_bf16,
    const std::uint8_t* w_gu,
    const float* s_gu,
    const std::uint8_t* w_dn,
    const float* s_dn,
    OutT* out,
    int T,
    int H,
    int I,
    float swiglu_limit,
    int device,
    cudaStream_t stream,
    const std::uint8_t* prequant_x_fp8 = nullptr,
    const float* prequant_x_scale = nullptr,
    int prequant_t_aligned = 0,
    bool prequant_x_scale_per_tok = false) {
    const int sms = get_sm_count(device);
    const bool has_prequant = (prequant_x_fp8 != nullptr && prequant_x_scale != nullptr);
    const int T_aligned = has_prequant
        ? prequant_t_aligned
        : static_cast<int>(align_up(static_cast<std::size_t>(T), 128));
    const int h_chunks = H >> 7;
    const bool use_hblk128 = (H % 128 == 0) && (I >= 256) &&
        ((I >= 512 && T > 384) || (I < 512 && T >= 640));
    const int num_h_blk = use_hblk128 ? ((I + 127) / 128) : (I / 32);

    const std::size_t x_fp8_bytes = has_prequant ? 0u : align_up(static_cast<std::size_t>(T) * H, 1024);
    const std::size_t x_sc_bytes = has_prequant ? 0u : align_up(static_cast<std::size_t>(h_chunks) * T_aligned * sizeof(float), 256);
    const std::size_t h_fp8_bytes = align_up(static_cast<std::size_t>(T) * I, 1024);
    const std::size_t h_sc_bytes = align_up(static_cast<std::size_t>(num_h_blk) * T_aligned * sizeof(float), 256);

    at::Tensor holder;
    std::uint8_t* scratch = get_tc_scratch(
        device, x_fp8_bytes + x_sc_bytes + h_fp8_bytes + h_sc_bytes, stream, holder);
    const std::uint8_t* x_fp8 = has_prequant ? prequant_x_fp8 : scratch;
    const float* x_scale = has_prequant
        ? prequant_x_scale
        : reinterpret_cast<const float*>(scratch + x_fp8_bytes);
    std::uint8_t* h_fp8 = scratch + x_fp8_bytes + x_sc_bytes;
    float* h_scale = reinterpret_cast<float*>(h_fp8 + h_fp8_bytes);

    // 1. Vectorized 1x128 FP32-scale BF16 -> FP8 activation quantization (skipped when prequantized by mhc.ffn_entry!)
    if (!has_prequant) {
        auto* x_fp8_mut = scratch;
        auto* x_scale_mut = reinterpret_cast<float*>(scratch + x_fp8_bytes);
        cudaLaunchConfig_t cfg{};
        cfg.stream = stream;
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        cudaError_t err = cudaSuccess;
        if (T <= 256) {
            cfg.gridDim = dim3(static_cast<unsigned>(H / 128), static_cast<unsigned>((T_aligned + 7) / 8), 1u);
            cfg.blockDim = dim3(128);
            err = cudaLaunchKernelEx(
                &cfg, shared_quant_bf16_to_fp8_128_kernel<true>, x_bf16, x_fp8_mut, x_scale_mut, T, H, T_aligned);
        } else {
            cfg.gridDim = dim3(static_cast<unsigned>(H / 256), static_cast<unsigned>((T_aligned + 15) / 16), 1u);
            cfg.blockDim = dim3(256);
            err = cudaLaunchKernelEx(
                &cfg, shared_quant_bf16_to_fp8_128_kernel<false>, x_bf16, x_fp8_mut, x_scale_mut, T, H, T_aligned);
        }
        TORCH_CHECK(err == cudaSuccess, "shared_quant_bf16_to_fp8_128 launch failed: ", cudaGetErrorString(err));
    }

    if (use_hblk128) {
        // High-T H_BLK=128 path: Split-N GateUp (BM=64, BN=256) + True 4x-Acc DownProj (BM=128, BN=128)
        GuK128Params p1{};
        p1.x_scale = x_scale;
        p1.s_gu = s_gu;
        p1.h_fp8 = h_fp8;
        p1.h_scale = h_scale;
        p1.T = T;
        p1.T_aligned = T_aligned;
        p1.H = H;
        p1.I = I;
        p1.swiglu_limit = swiglu_limit;
        p1.x_scale_per_tok = has_prequant && prequant_x_scale_per_tok;
        make_u8_tma_map(&p1.x_map, x_fp8, T, H, 64, 128);
        make_u8_tma_map(&p1.w_map, w_gu, 2 * I, H, 64, 128);

        const int base_tiles = ((I + 127) / 128) * ((T + 63) / 64);
        if (base_tiles <= 32 && base_tiles * 2 <= sms && ((H >> 7) % 2 == 0)) {
            using C1 = GuSplitNK128Cfg<4, 2>;
            launch_gu_splitn_k128<C1>(p1, T, I, sms, device, stream);
        } else {
            using C1 = GuSplitNK128Cfg<5, 1>;
            launch_gu_splitn_k128<C1>(p1, T, I, sms, device, stream);
        }

        Dn4xK128Params<OutT> p2{};
        p2.h_scale = h_scale;
        p2.s_dn = s_dn;
        p2.out = out;
        p2.T = T;
        p2.T_aligned = T_aligned;
        p2.H = H;
        p2.I = I;
        make_u8_tma_map(&p2.h_map, h_fp8, T, I, 64, 128);
        make_u8_tma_map(&p2.w_map, w_dn, H, I, 64, 128);
        if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
            make_bf16_store_tma_map(&p2.out_map, out, T, H, 64, 64);
        }
        using C2 = Dn4xK128Cfg<2, 5, OutT>;
        launch_dn_4x_k128<C2, OutT>(p2, T, H, sms, device, stream);
        return;
    }

    // Mid-T H_BLK=32 path (T = 33..384 TP4, T = 65..512 TP8).
    {
        GuK128Params p1{};
        p1.x_scale = x_scale;
        p1.s_gu = s_gu;
        p1.h_fp8 = h_fp8;
        p1.h_scale = h_scale;
        p1.T = T;
        p1.T_aligned = T_aligned;
        p1.H = H;
        p1.I = I;
        p1.swiglu_limit = swiglu_limit;
        p1.x_scale_per_tok = has_prequant && prequant_x_scale_per_tok;

        make_u8_tma_map(&p1.x_map, x_fp8, T, H, 64, 128);
        make_u8_tma_map(&p1.w_map, w_gu, 2 * I, H, 32, 128);
        const int base_tiles_32 = (I / 32) * ((T + 63) / 64);
        if (base_tiles_32 * 4 <= sms && ((H >> 7) % 4 == 0)) {
            using C1 = GuK128QgmmaCfg<1, 64, 5, 4>;
            launch_gu_k128_qgmma<C1>(p1, T, I, sms, device, stream);
        } else if (base_tiles_32 * 2 <= sms && ((H >> 7) % 2 == 0)) {
            using C1 = GuK128QgmmaCfg<1, 64, 5, 2>;
            launch_gu_k128_qgmma<C1>(p1, T, I, sms, device, stream);
        } else {
            using C1 = GuK128QgmmaCfg<1, 64, 5, 1>;
            launch_gu_k128_qgmma<C1>(p1, T, I, sms, device, stream);
        }
    }

    {
        DnK128Params<OutT> p2{};
        p2.h_scale = h_scale;
        p2.s_dn = s_dn;
        p2.out = out;
        p2.T = T;
        p2.T_aligned = T_aligned;
        p2.H = H;
        p2.I = I;

        make_u8_tma_map(&p2.h_map, h_fp8, T, I, 64, 128);
        if (T > 192 && (H % 128 == 0)) {
            make_u8_tma_map(&p2.w_map, w_dn, H, I, 128, 128);
            using C2 = DnK128QgmmaCfg<1, 128, 4, OutT>;
            launch_dn_k128_qgmma<C2, 32, OutT>(p2, T, H, sms, device, stream);
        } else {
            make_u8_tma_map(&p2.w_map, w_dn, H, I, 64, 128);
            using C2 = DnK128QgmmaCfg<1, 64, 4, OutT>;
            launch_dn_k128_qgmma<C2, 32, OutT>(p2, T, H, sms, device, stream);
        }
    }
}

// ============================================================================
// Zero-Split-K 72-CTA TMA L2::evict_first GateUp for TP8 (I = 288)
// ============================================================================
// Each CTA owns 4 channels (4 gate + 4 up = 8 rows x 5120B = 41 KB TMA evict_first),
// eliminating Split-K atomics, L2 partial buffers, and the 288-CTA scalar SM flood!
// Uses M = 8*NT tokens (<=16), N = 8 weight rows (0..3 gate, 4..7 up) in mma.m16n8k16,
// pre-issuing the first k-pair's x loads BEFORE waiting on the TMA mbarrier.
template <typename ScaleT, int NT, int KW>
__global__ void __launch_bounds__(KW * 32) shared_gu_smem_mma_ch4_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const std::uint8_t* __restrict__ w_gu,
    const ScaleT* __restrict__ s_gu,
    __nv_bfloat16* __restrict__ h_bf16,
    int T,
    int H,
    int I,
    float swiglu_limit,
    bool prealigned_k128) {
    static_assert(NT == 1 || NT == 2);
    constexpr int kThreads = KW * 32;
    constexpr int kMT = NT * 8;
    constexpr int kColPad = 9;  // 8 cols (0..3 gate, 4..7 up) + 1 pad

    const int blk = static_cast<int>(blockIdx.x);
    const int c0 = blk * 4;
    const int tid = static_cast<int>(threadIdx.x);
    const int kw = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;  // 0..7
    const int q = lane & 3;   // 0..3

    const int k_wpad = H + 16;   // 5136 (16B aligned, 0 LDS.128 bank conflicts)
    const int k_groups = H >> 5; // 160
    const int k_pairs = H >> 6;  // 80
    const int n_blocks = (2 * I) >> 5;

    extern __shared__ __align__(128) std::uint8_t dyn_smem[];
    __shared__ ScaleT s_sm[2][160];
    __shared__ __align__(8) std::uint64_t w_bar;

    if (tid == 0) {
        mbar_init_cta(&w_bar, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        const std::uint64_t evict = l2_policy_evict_first();
        mbar_arrive_tx_cta(&w_bar, static_cast<std::uint32_t>(8 * H));
#pragma unroll
        for (int row = 0; row < 8; ++row) {
            const int src_row = (row < 4) ? (c0 + row) : (I + c0 + (row - 4));
            bulk_g2s_evict_first(
                dyn_smem + static_cast<std::size_t>(row) * k_wpad,
                w_gu + static_cast<std::size_t>(src_row) * H,
                static_cast<std::uint32_t>(H),
                &w_bar,
                evict);
        }
    }

    if (tid < k_groups) {
        s_sm[0][tid] = fetch_smem_scale(s_gu, c0 >> 5, tid, k_groups, n_blocks, prealigned_k128);
        s_sm[1][tid] = fetch_smem_scale(s_gu, (I + c0) >> 5, tid, k_groups, n_blocks, prealigned_k128);
    }

    pdl_wait();
    pdl_trigger();

    // Overlap the first k-pair's L2 activation loads with TMA HBM weight loads!
    const bool v0 = (g < T);
    const bool v1 = (NT > 1) && (g + 8 < T);
    const __nv_bfloat16* x_r0 = x_bf16 + static_cast<std::size_t>(v0 ? g : 0) * H;
    const __nv_bfloat16* x_r1 = x_bf16 + static_cast<std::size_t>(v1 ? (g + 8) : 0) * H;

    uint4 nx0a = make_uint4(0u, 0u, 0u, 0u), nx1a = make_uint4(0u, 0u, 0u, 0u);
    uint4 nx0b = make_uint4(0u, 0u, 0u, 0u), nx1b = make_uint4(0u, 0u, 0u, 0u);
    if (kw < k_pairs) {
        const int koff0 = kw * 64 + q * 16;
        if (v0) {
            nx0a = load_global_v4_nc(x_r0 + koff0);
            nx1a = load_global_v4_nc(x_r0 + koff0 + 8);
        }
        if constexpr (NT > 1) {
            if (v1) {
                nx0b = load_global_v4_nc(x_r1 + koff0);
                nx1b = load_global_v4_nc(x_r1 + koff0 + 8);
            }
        }
    }

    __syncthreads();
    mbar_wait_cta(&w_bar, 0u);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const std::uint8_t* w_srow = dyn_smem + static_cast<std::size_t>(g) * k_wpad;
    const int s_side = (g >= 4) ? 1 : 0;

    for (int kp = kw; kp < k_pairs; kp += KW) {
        const uint4 x0a = nx0a;
        const uint4 x1a = nx1a;
        const uint4 x0b = nx0b;
        const uint4 x1b = nx1b;
        if (kp + KW < k_pairs) {
            const int nkoff = (kp + KW) * 64 + q * 16;
            if (v0) {
                nx0a = load_global_v4_nc(x_r0 + nkoff);
                nx1a = load_global_v4_nc(x_r0 + nkoff + 8);
            }
            if constexpr (NT > 1) {
                if (v1) {
                    nx0b = load_global_v4_nc(x_r1 + nkoff);
                    nx1b = load_global_v4_nc(x_r1 + nkoff + 8);
                }
            }
        }
        const int koff = kp * 64 + q * 16;
        const int kb = (kp << 1) + (q >> 1);
        const uint4 wa = *reinterpret_cast<const uint4*>(w_srow + koff);
        uint4 w_lo, w_hi;
        dequant_fp8x16_to_bf16x16(wa, s_sm[s_side][kb], w_lo, w_hi);
        if constexpr (NT == 1) {
            mma_m16n8k16_bf16(acc, x0a.x, 0u, x0a.y, 0u, w_lo.x, w_lo.y);
            mma_m16n8k16_bf16(acc, x0a.z, 0u, x0a.w, 0u, w_lo.z, w_lo.w);
            mma_m16n8k16_bf16(acc, x1a.x, 0u, x1a.y, 0u, w_hi.x, w_hi.y);
            mma_m16n8k16_bf16(acc, x1a.z, 0u, x1a.w, 0u, w_hi.z, w_hi.w);
        } else {
            mma_m16n8k16_bf16(acc, x0a.x, x0b.x, x0a.y, x0b.y, w_lo.x, w_lo.y);
            mma_m16n8k16_bf16(acc, x0a.z, x0b.z, x0a.w, x0b.w, w_lo.z, w_lo.w);
            mma_m16n8k16_bf16(acc, x1a.x, x1b.x, x1a.y, x1b.y, w_hi.x, w_hi.y);
            mma_m16n8k16_bf16(acc, x1a.z, x1b.z, x1a.w, x1b.w, w_hi.z, w_hi.w);
        }
    }

    __syncthreads();
    float* sm_gu = reinterpret_cast<float*>(dyn_smem);
    const int w_off = kw * (kMT * kColPad);
    sm_gu[w_off + g * kColPad + 2 * q] = acc[0];
    sm_gu[w_off + g * kColPad + 2 * q + 1] = acc[1];
    if constexpr (NT > 1) {
        sm_gu[w_off + (g + 8) * kColPad + 2 * q] = acc[2];
        sm_gu[w_off + (g + 8) * kColPad + 2 * q + 1] = acc[3];
    }
    __syncthreads();

    const int total = T * 4;
    for (int idx = tid; idx < total; idx += kThreads) {
        const int tok = idx >> 2;
        const int ch = idx & 3;
        const int flat_g = tok * kColPad + ch;
        const int flat_u = tok * kColPad + 4 + ch;
        float gv = sm_gu[flat_g];
        float uv = sm_gu[flat_u];
#pragma unroll
        for (int w = 1; w < KW; ++w) {
            gv += sm_gu[w * (kMT * kColPad) + flat_g];
            uv += sm_gu[w * (kMT * kColPad) + flat_u];
        }
        gv = bf16_round(gv);
        uv = bf16_round(uv);
        h_bf16[static_cast<std::size_t>(tok) * I + c0 + ch] =
            __float2bfloat16_rn(apply_swiglu_clamp(gv, uv, swiglu_limit));
    }
}

template <typename ScaleT, typename OutT>
void dispatch_tc_typed(
    const __nv_bfloat16* x_bf16,
    const std::uint8_t* w_gu,
    const ScaleT* s_gu,
    const std::uint8_t* w_dn,
    const ScaleT* s_dn,
    OutT* out,
    int T,
    int H,
    int I,
    float swiglu_limit,
    bool prealigned_k128,
    int device,
    cudaStream_t stream) {
    // Family 1a (T <= 16): Hopper TMA L2::evict_first SMEM-MMA (72-CTA S1 + 1-shot contiguous TMA 80-CTA S2)
    // Family 1b (T = 17..32): register-preloaded BF16 MMA
    // Family 1c (T = 33..64, I <= 384 / TP8): SMEM-MMA preferred over QGMMA.
    // Family 3 (T >= 33 TP4 / T >= 65 TP8, prealigned_k128): 4x-Acc GateUp + 2x-Acc DownProj QGMMA
    // Family 2 (T >= 33 TP4 / T >= 65 TP8, blk32): 2D TMA + FP8 QGMMA
    if (T <= 16 && I <= 640 && H == 5120) {
        const std::size_t h_bytes = align_up(static_cast<std::size_t>(T) * I * sizeof(__nv_bfloat16), 256);
        const int n_blks = I / 8;
        const bool needs_splitk = !(I == 288 && H == 5120) && (n_blks <= 40 && n_blks * 2 <= 256);
        const std::size_t part_bytes = needs_splitk
            ? align_up(static_cast<std::size_t>(n_blks) * 2u * static_cast<std::size_t>(T) * 16 * sizeof(float), 256)
            : 0u;
        at::Tensor holder;
        std::uint8_t* raw = get_tc_scratch(device, h_bytes + part_bytes, stream, holder);
        auto* h_bf16 = reinterpret_cast<__nv_bfloat16*>(raw);
        float* part_buf = needs_splitk ? reinterpret_cast<float*>(raw + h_bytes) : nullptr;
        at::Tensor cnt_holder;
        int* block_cnt = needs_splitk ? get_tc_counters(device, stream, cnt_holder) : nullptr;
        if (T <= 8) {
            launch_small_t_bf16_mma_u4_pair<ScaleT, OutT, 1>(
                x_bf16, w_gu, s_gu, w_dn, s_dn, h_bf16, part_buf, block_cnt, out, T, H, I, swiglu_limit, prealigned_k128, device, stream);
        } else {
            launch_small_t_bf16_mma_u4_pair<ScaleT, OutT, 2>(
                x_bf16, w_gu, s_gu, w_dn, s_dn, h_bf16, part_buf, block_cnt, out, T, H, I, swiglu_limit, prealigned_k128, device, stream);
        }
        return;
    }

    if (T <= 32 && I <= 640 && H == 5120) {
        const std::size_t h_bytes = align_up(static_cast<std::size_t>(T) * I * sizeof(__nv_bfloat16), 256);
        at::Tensor holder;
        auto* h_bf16 = reinterpret_cast<__nv_bfloat16*>(get_tc_scratch(device, h_bytes, stream, holder));
        launch_small_t_bf16_mma_pair<ScaleT, OutT, 4>(
            x_bf16, w_gu, s_gu, w_dn, s_dn, h_bf16, out, T, H, I, swiglu_limit, prealigned_k128, device, stream);
        return;
    }

    if (T <= 64 && I <= 384 && H == 5120) {
        const std::size_t h_bytes = align_up(static_cast<std::size_t>(T) * I * sizeof(__nv_bfloat16), 256);
        const int n_blks = I / 8;
        const bool needs_splitk = (n_blks <= 40 && n_blks * 2 <= 256);
        const std::size_t part_bytes = needs_splitk
            ? align_up(static_cast<std::size_t>(n_blks) * 2u * static_cast<std::size_t>(T) * 16 * sizeof(float), 256)
            : 0u;
        at::Tensor holder;
        std::uint8_t* raw = get_tc_scratch(device, h_bytes + part_bytes, stream, holder);
        auto* h_bf16 = reinterpret_cast<__nv_bfloat16*>(raw);
        float* part_buf = needs_splitk ? reinterpret_cast<float*>(raw + h_bytes) : nullptr;
        at::Tensor cnt_holder;
        int* block_cnt = needs_splitk ? get_tc_counters(device, stream, cnt_holder) : nullptr;
        launch_small_t_bf16_mma_u4_pair<ScaleT, OutT, 8>(
            x_bf16, w_gu, s_gu, w_dn, s_dn, h_bf16, part_buf, block_cnt, out, T, H, I, swiglu_limit, prealigned_k128, device, stream);
        return;
    }

    if constexpr (std::is_same_v<ScaleT, float>) {
        if (prealigned_k128 && (H % 256 == 0)) {
            launch_wide_t_k128_fp8_qgmma<OutT>(
                x_bf16, w_gu, s_gu, w_dn, s_dn, out, T, H, I, swiglu_limit, device, stream);
            return;
        }
    }

    launch_wide_t_fp8_qgmma<ScaleT, OutT>(
        x_bf16, w_gu, s_gu, w_dn, s_dn, out, T, H, I, swiglu_limit, device, stream);
}

}  // namespace

void launch_shared_mlp_tc(
    const __nv_bfloat16* x_bf16,
    const std::uint8_t* w_gu,
    const void* s_gu,
    const std::uint8_t* w_dn,
    const void* s_dn,
    void* out,
    bool scales_are_e8m0,
    bool prealigned_k128,
    bool out_is_fp32,
    int T,
    int H,
    int I,
    float swiglu_limit,
    int device,
    cudaStream_t stream) {
    if (scales_are_e8m0) {
        const auto* sg = static_cast<const std::uint8_t*>(s_gu);
        const auto* sd = static_cast<const std::uint8_t*>(s_dn);
        if (out_is_fp32) {
            dispatch_tc_typed<std::uint8_t, float>(
                x_bf16, w_gu, sg, w_dn, sd, static_cast<float*>(out), T, H, I, swiglu_limit, false, device, stream);
        } else {
            dispatch_tc_typed<std::uint8_t, __nv_bfloat16>(
                x_bf16, w_gu, sg, w_dn, sd, static_cast<__nv_bfloat16*>(out), T, H, I, swiglu_limit, false, device, stream);
        }
    } else {
        const auto* sg = static_cast<const float*>(s_gu);
        const auto* sd = static_cast<const float*>(s_dn);
        if (out_is_fp32) {
            dispatch_tc_typed<float, float>(
                x_bf16, w_gu, sg, w_dn, sd, static_cast<float*>(out), T, H, I, swiglu_limit, prealigned_k128, device, stream);
        } else {
            dispatch_tc_typed<float, __nv_bfloat16>(
                x_bf16, w_gu, sg, w_dn, sd, static_cast<__nv_bfloat16*>(out), T, H, I, swiglu_limit, prealigned_k128, device, stream);
        }
    }
}

namespace {

template <typename ScaleT, int NT>
void launch_gu_smem_mma_only(
    const __nv_bfloat16* x_bf16,
    const std::uint8_t* w_gu,
    const ScaleT* s_gu,
    __nv_bfloat16* h_bf16,
    int T,
    int H,
    int I,
    float swiglu_limit,
    bool prealigned_k128,
    int device,
    cudaStream_t stream) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;

    const int n_blks = I / 8;

    cudaLaunchConfig_t cfg{};
    cfg.stream = stream;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    cudaError_t err = cudaSuccess;
    if constexpr (NT <= 2) {
        if (I == 288 && H == 5120) {
            constexpr int kKw = 16;
            const std::size_t w_bytes = 8u * static_cast<std::size_t>(H + 16);
            const std::size_t r_bytes = static_cast<std::size_t>(kKw) * (NT * 8) * 9u * sizeof(float);
            const std::size_t smem = std::max(w_bytes, r_bytes);
            cfg.gridDim = dim3(static_cast<unsigned>(I / 4));
            cfg.blockDim = dim3(kKw * 32u);
            cfg.dynamicSmemBytes = smem;
            err = cudaLaunchKernelEx(
                &cfg, shared_gu_smem_mma_ch4_kernel<ScaleT, NT, kKw>,
                x_bf16, w_gu, s_gu, h_bf16, T, H, I, swiglu_limit, prealigned_k128);
            TORCH_CHECK(err == cudaSuccess, "shared_gu_smem_mma_ch4_only launch failed: ", cudaGetErrorString(err));
            return;
        }
    }
    if (n_blks <= 40 && n_blks * 2 <= 256) {
        const std::size_t part_bytes = align_up(
            static_cast<std::size_t>(n_blks) * 2u * static_cast<std::size_t>(T) * 16 * sizeof(float), 256);
        at::Tensor holder;
        auto* part_buf = reinterpret_cast<float*>(get_tc_scratch(device, part_bytes, stream, holder));
        at::Tensor cnt_holder;
        int* block_cnt = get_tc_counters(device, stream, cnt_holder);
        constexpr int kKw = 8;
        constexpr int kKs = 2;
        const std::size_t w_bytes = 16u * static_cast<std::size_t>(H / kKs + 16);
        const std::size_t r_bytes = static_cast<std::size_t>(kKw) * 16u * (NT * 8 + 1) * sizeof(float);
        const std::size_t smem = std::max(w_bytes, r_bytes);
        ensure_smem_attr<&shared_gu_smem_mma_kernel<ScaleT, NT, kKw, kKs>, 96 * 1024>(device);
        cfg.gridDim = dim3(static_cast<unsigned>(n_blks), static_cast<unsigned>(kKs), 1u);
        cfg.blockDim = dim3(kKw * 32u);
        cfg.dynamicSmemBytes = smem;
        err = cudaLaunchKernelEx(
            &cfg, shared_gu_smem_mma_kernel<ScaleT, NT, kKw, kKs>,
            x_bf16, w_gu, s_gu, h_bf16, part_buf, block_cnt, T, H, I, swiglu_limit, prealigned_k128);
    } else {
        constexpr int kKw = 16;
        constexpr int kKs = 1;
        const std::size_t w_bytes = 16u * static_cast<std::size_t>(H + 16);
        const std::size_t r_bytes = static_cast<std::size_t>(kKw) * 16u * (NT * 8 + 1) * sizeof(float);
        const std::size_t smem = std::max(w_bytes, r_bytes);
        ensure_smem_attr<&shared_gu_smem_mma_kernel<ScaleT, NT, kKw, kKs>, 128 * 1024>(device);
        cfg.gridDim = dim3(static_cast<unsigned>(n_blks), 1u, 1u);
        cfg.blockDim = dim3(kKw * 32u);
        cfg.dynamicSmemBytes = smem;
        err = cudaLaunchKernelEx(
            &cfg, shared_gu_smem_mma_kernel<ScaleT, NT, kKw, kKs>,
            x_bf16, w_gu, s_gu, h_bf16, nullptr, nullptr, T, H, I, swiglu_limit, prealigned_k128);
    }
    TORCH_CHECK(err == cudaSuccess, "shared_gu_smem_mma_only launch failed: ", cudaGetErrorString(err));
}

template <typename ScaleT, typename OutT, int NT, int K, bool HReadyPrewait>
void launch_dn_smem_mma_combine_impl(
    const __nv_bfloat16* h_bf16,
    const std::uint8_t* w_dn,
    const ScaleT* s_dn,
    const float* slots_fp32,
    const std::int32_t* topk_ids,
    OutT* out,
    int T,
    int H,
    int I,
    bool prealigned_k128,
    int device,
    cudaStream_t stream) {
    constexpr int kRows = 64;
    const std::size_t w_bytes = align_up(static_cast<std::size_t>(kRows) * static_cast<std::size_t>(I + 16), 16);
    const std::size_t h_bytes = static_cast<std::size_t>(T) * (I + 16) * sizeof(__nv_bfloat16);
    const std::size_t r_bytes = 2u * static_cast<std::size_t>(kRows) * static_cast<std::size_t>(NT * 8 + 1) * sizeof(float);
    const std::size_t dyn_bytes = std::max(w_bytes + h_bytes, r_bytes);

    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;

    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(static_cast<unsigned>(H / kRows));
    cfg.blockDim = dim3((kRows / 16) * 2 * 32);
    cfg.dynamicSmemBytes = dyn_bytes;
    cfg.stream = stream;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    ensure_smem_attr<&shared_dn_smem_mma_combine_kernel<ScaleT, OutT, NT, kRows, K, HReadyPrewait>, 160 * 1024>(device);
    const cudaError_t err = cudaLaunchKernelEx(
        &cfg, shared_dn_smem_mma_combine_kernel<ScaleT, OutT, NT, kRows, K, HReadyPrewait>,
        h_bf16, w_dn, s_dn, slots_fp32, topk_ids, out, T, H, I, prealigned_k128);
    TORCH_CHECK(err == cudaSuccess, "shared_dn_smem_mma_combine launch failed: ", cudaGetErrorString(err));
}

template <typename ScaleT, typename OutT, int NT>
void dispatch_dn_combine_nt(
    const __nv_bfloat16* h_bf16,
    const std::uint8_t* w_dn,
    const ScaleT* s_dn,
    const float* slots_fp32,
    const std::int32_t* topk_ids,
    OutT* out,
    int T,
    int H,
    int I,
    int K,
    bool h_ready_prewait,
    bool prealigned_k128,
    int device,
    cudaStream_t stream) {
    if (K == 6) {
        if (h_ready_prewait) {
            launch_dn_smem_mma_combine_impl<ScaleT, OutT, NT, 6, true>(
                h_bf16, w_dn, s_dn, slots_fp32, topk_ids, out, T, H, I, prealigned_k128, device, stream);
        } else {
            launch_dn_smem_mma_combine_impl<ScaleT, OutT, NT, 6, false>(
                h_bf16, w_dn, s_dn, slots_fp32, topk_ids, out, T, H, I, prealigned_k128, device, stream);
        }
    } else {
        if (h_ready_prewait) {
            launch_dn_smem_mma_combine_impl<ScaleT, OutT, NT, 3, true>(
                h_bf16, w_dn, s_dn, slots_fp32, topk_ids, out, T, H, I, prealigned_k128, device, stream);
        } else {
            launch_dn_smem_mma_combine_impl<ScaleT, OutT, NT, 3, false>(
                h_bf16, w_dn, s_dn, slots_fp32, topk_ids, out, T, H, I, prealigned_k128, device, stream);
        }
    }
}

template <typename ScaleT, typename OutT>
void dispatch_dn_combine_typed(
    const __nv_bfloat16* h_bf16,
    const std::uint8_t* w_dn,
    const ScaleT* s_dn,
    const float* slots_fp32,
    const std::int32_t* topk_ids,
    OutT* out,
    int T,
    int H,
    int I,
    int K,
    bool h_ready_prewait,
    bool prealigned_k128,
    int device,
    cudaStream_t stream) {
    if (T <= 8) {
        dispatch_dn_combine_nt<ScaleT, OutT, 1>(
            h_bf16, w_dn, s_dn, slots_fp32, topk_ids, out, T, H, I, K, h_ready_prewait, prealigned_k128, device, stream);
    } else if (T <= 16) {
        dispatch_dn_combine_nt<ScaleT, OutT, 2>(
            h_bf16, w_dn, s_dn, slots_fp32, topk_ids, out, T, H, I, K, h_ready_prewait, prealigned_k128, device, stream);
    } else if (T <= 32) {
        dispatch_dn_combine_nt<ScaleT, OutT, 4>(
            h_bf16, w_dn, s_dn, slots_fp32, topk_ids, out, T, H, I, K, h_ready_prewait, prealigned_k128, device, stream);
    } else {
        dispatch_dn_combine_nt<ScaleT, OutT, 8>(
            h_bf16, w_dn, s_dn, slots_fp32, topk_ids, out, T, H, I, K, h_ready_prewait, prealigned_k128, device, stream);
    }
}

}  // namespace

void launch_shared_mlp_gate_up_tc(
    const __nv_bfloat16* x_bf16,
    const std::uint8_t* w_gu,
    const void* s_gu,
    __nv_bfloat16* h_bf16,
    bool scales_are_e8m0,
    bool prealigned_k128,
    int T,
    int H,
    int I,
    float swiglu_limit,
    int device,
    cudaStream_t stream) {
    if (scales_are_e8m0) {
        const auto* sg = static_cast<const std::uint8_t*>(s_gu);
        if (T <= 8) {
            launch_gu_smem_mma_only<std::uint8_t, 1>(x_bf16, w_gu, sg, h_bf16, T, H, I, swiglu_limit, false, device, stream);
        } else if (T <= 16) {
            launch_gu_smem_mma_only<std::uint8_t, 2>(x_bf16, w_gu, sg, h_bf16, T, H, I, swiglu_limit, false, device, stream);
        } else if (T <= 32) {
            launch_gu_smem_mma_only<std::uint8_t, 4>(x_bf16, w_gu, sg, h_bf16, T, H, I, swiglu_limit, false, device, stream);
        } else {
            launch_gu_smem_mma_only<std::uint8_t, 8>(x_bf16, w_gu, sg, h_bf16, T, H, I, swiglu_limit, false, device, stream);
        }
    } else {
        const auto* sg = static_cast<const float*>(s_gu);
        if (T <= 8) {
            launch_gu_smem_mma_only<float, 1>(x_bf16, w_gu, sg, h_bf16, T, H, I, swiglu_limit, prealigned_k128, device, stream);
        } else if (T <= 16) {
            launch_gu_smem_mma_only<float, 2>(x_bf16, w_gu, sg, h_bf16, T, H, I, swiglu_limit, prealigned_k128, device, stream);
        } else if (T <= 32) {
            launch_gu_smem_mma_only<float, 4>(x_bf16, w_gu, sg, h_bf16, T, H, I, swiglu_limit, prealigned_k128, device, stream);
        } else {
            launch_gu_smem_mma_only<float, 8>(x_bf16, w_gu, sg, h_bf16, T, H, I, swiglu_limit, prealigned_k128, device, stream);
        }
    }
}

void launch_shared_mlp_down_combine_tc(
    const __nv_bfloat16* h_bf16,
    const std::uint8_t* w_dn,
    const void* s_dn,
    const float* slots_fp32,
    const std::int32_t* topk_ids,
    void* out,
    bool scales_are_e8m0,
    bool prealigned_k128,
    bool out_is_fp32,
    int T,
    int H,
    int I,
    int K,
    bool h_ready_prewait,
    int device,
    cudaStream_t stream) {
    if (scales_are_e8m0) {
        const auto* sd = static_cast<const std::uint8_t*>(s_dn);
        if (out_is_fp32) {
            dispatch_dn_combine_typed<std::uint8_t, float>(
                h_bf16, w_dn, sd, slots_fp32, topk_ids, static_cast<float*>(out),
                T, H, I, K, h_ready_prewait, false, device, stream);
        } else {
            dispatch_dn_combine_typed<std::uint8_t, __nv_bfloat16>(
                h_bf16, w_dn, sd, slots_fp32, topk_ids, static_cast<__nv_bfloat16*>(out),
                T, H, I, K, h_ready_prewait, false, device, stream);
        }
    } else {
        const auto* sd = static_cast<const float*>(s_dn);
        if (out_is_fp32) {
            dispatch_dn_combine_typed<float, float>(
                h_bf16, w_dn, sd, slots_fp32, topk_ids, static_cast<float*>(out),
                T, H, I, K, h_ready_prewait, prealigned_k128, device, stream);
        } else {
            dispatch_dn_combine_typed<float, __nv_bfloat16>(
                h_bf16, w_dn, sd, slots_fp32, topk_ids, static_cast<__nv_bfloat16*>(out),
                T, H, I, K, h_ready_prewait, prealigned_k128, device, stream);
        }
    }
}

}  // namespace shared_tc

at::Tensor moe_shared_mlp_prequant_k128(
    const at::Tensor& x_fp8,
    const at::Tensor& x_scale,
    const at::Tensor& gate_up_weight,
    const at::Tensor& gate_up_scale,
    const at::Tensor& down_weight,
    const at::Tensor& down_scale,
    double swiglu_limit,
    const c10::optional<at::Tensor>& out,
    bool out_fp32) {
    TORCH_CHECK(x_fp8.is_cuda() && x_fp8.is_contiguous() && x_fp8.dim() == 2 &&
                    (x_fp8.scalar_type() == at::kByte || x_fp8.scalar_type() == at::kFloat8_e4m3fn),
                "moe_shared_mlp_prequant_k128: x_fp8 must be contiguous CUDA [T, H] uint8 or float8_e4m3fn");
    const int64_t T = x_fp8.size(0);
    const int64_t H = x_fp8.size(1);
    TORCH_CHECK(H % 256 == 0, "moe_shared_mlp_prequant_k128: H must be a multiple of 256");
    TORCH_CHECK(x_scale.is_cuda() && x_scale.is_contiguous(),
                "moe_shared_mlp_prequant_k128: x_scale must be contiguous CUDA tensor");
    const bool x_scale_per_tok = (x_scale.dim() == 1);
    int64_t T_aligned = 0;
    if (x_scale_per_tok) {
        TORCH_CHECK(x_scale.size(0) == T && x_scale.scalar_type() == at::kFloat,
                    "moe_shared_mlp_prequant_k128: 1D per-token x_scale must be [T] float32");
        T_aligned = static_cast<int64_t>(shared_tc::align_up(static_cast<std::size_t>(T), 128u));
    } else {
        TORCH_CHECK(x_scale.dim() == 2 && x_scale.size(0) == H / 128 &&
                        (x_scale.scalar_type() == at::kInt || x_scale.scalar_type() == at::kFloat),
                    "moe_shared_mlp_prequant_k128: 2D x_scale must be [H/128, T_aligned] int32 or float32");
        T_aligned = x_scale.size(1);
        TORCH_CHECK(T_aligned >= T && (T_aligned % 128) == 0,
                    "moe_shared_mlp_prequant_k128: x_scale.size(1) must be >= T and a multiple of 128");
    }
    TORCH_CHECK(gate_up_weight.is_cuda() && down_weight.is_cuda() &&
                    gate_up_scale.is_cuda() && down_scale.is_cuda(),
                "moe_shared_mlp_prequant_k128: weights and scales must be CUDA tensors");
    TORCH_CHECK(gate_up_weight.dim() == 2 && gate_up_weight.size(1) == H && gate_up_weight.size(0) % 64 == 0,
                "moe_shared_mlp_prequant_k128: gate_up_weight must be [2*I, H] with I % 32 == 0");
    const int64_t I = gate_up_weight.size(0) / 2;
    TORCH_CHECK(down_weight.dim() == 2 && down_weight.size(0) == H && down_weight.size(1) == I,
                "moe_shared_mlp_prequant_k128: down_weight must be [H, I]");
    TORCH_CHECK(gate_up_scale.scalar_type() == at::kFloat && down_scale.scalar_type() == at::kFloat &&
                    gate_up_scale.dim() == 2 && gate_up_scale.size(0) == H / 128 &&
                    gate_up_scale.size(1) == (2 * I) / 32 &&
                    down_scale.dim() == 2 && down_scale.size(0) == (I + 127) / 128 &&
                    down_scale.size(1) == H / 32,
                "moe_shared_mlp_prequant_k128: scales must be prealigned K=128 float32");

    c10::cuda::CUDAGuard device_guard(x_fp8.device());
    at::Tensor dst;
    if (out.has_value() && out->defined()) {
        TORCH_CHECK(out->is_cuda() && out->is_contiguous() && out->dim() == 2 &&
                        out->size(0) == T && out->size(1) == H &&
                        (out->scalar_type() == at::kBFloat16 || out->scalar_type() == at::kFloat),
                    "moe_shared_mlp_prequant_k128: invalid out tensor");
        dst = *out;
    } else {
        dst = at::empty({T, H}, x_fp8.options().dtype(out_fp32 ? at::kFloat : at::kBFloat16));
    }
    if (T == 0) return dst;

    at::Tensor w_gu_c = gate_up_weight.contiguous();
    at::Tensor s_gu_c = gate_up_scale.contiguous();
    at::Tensor w_dn_c = down_weight.contiguous();
    at::Tensor s_dn_c = down_scale.contiguous();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x_fp8.get_device()).stream();
    const auto* x_fp8_ptr = reinterpret_cast<const std::uint8_t*>(x_fp8.data_ptr());
    const auto* x_sc_ptr = reinterpret_cast<const float*>(x_scale.data_ptr());
    const auto* w_gu_ptr = reinterpret_cast<const std::uint8_t*>(w_gu_c.data_ptr());
    const auto* s_gu_ptr = s_gu_c.data_ptr<float>();
    const auto* w_dn_ptr = reinterpret_cast<const std::uint8_t*>(w_dn_c.data_ptr());
    const auto* s_dn_ptr = s_dn_c.data_ptr<float>();
    const bool dst_is_fp32 = (dst.scalar_type() == at::kFloat);
    if (dst_is_fp32) {
        shared_tc::launch_wide_t_k128_fp8_qgmma<float>(
            nullptr, w_gu_ptr, s_gu_ptr, w_dn_ptr, s_dn_ptr, dst.data_ptr<float>(),
            static_cast<int>(T), static_cast<int>(H), static_cast<int>(I), static_cast<float>(swiglu_limit),
            x_fp8.get_device(), stream, x_fp8_ptr, x_sc_ptr, static_cast<int>(T_aligned), x_scale_per_tok);
    } else {
        shared_tc::launch_wide_t_k128_fp8_qgmma<__nv_bfloat16>(
            nullptr, w_gu_ptr, s_gu_ptr, w_dn_ptr, s_dn_ptr, reinterpret_cast<__nv_bfloat16*>(dst.data_ptr()),
            static_cast<int>(T), static_cast<int>(H), static_cast<int>(I), static_cast<float>(swiglu_limit),
            x_fp8.get_device(), stream, x_fp8_ptr, x_sc_ptr, static_cast<int>(T_aligned), x_scale_per_tok);
    }
    return dst;
}

}  // namespace keel_deepseek_v41
