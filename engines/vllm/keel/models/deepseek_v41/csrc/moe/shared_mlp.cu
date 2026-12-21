// SM90a Zero-Redundancy-Weight Small-T Shared Expert MLP (`moe_shared_mlp_small_t`):
// Directly consumes KeelSharedMLP's standard row-major FP8 [N, K] + [N/32, K/32]
// block-scale weights (UE8M0 uint8/float8_e8m0fnu or FP32) with zero extra copies.
//
// Two PDL-chained kernels:
// Stage 1 (gate_up + SiluAndMulWithClamp):
// Preloads each warp's FP8 gate/up weights and block scales into registers
// ahead of pdl_wait so weights are read from HBM exactly once across all
// tokens, batches L2 activation loads per tile, applies SiluAndMulWithClamp
// in registers, and writes BF16 h [T, I] into L2.
// Stage 2 (down_proj):
// Preloads row-major FP8 W2 [H, I] + block scales into registers ahead of
// pdl_wait, stages h [T, I] into shared memory, and writes BF16/FP32 [T, H].

#include "moe/moe_ops.h"
#include "moe/router_common.cuh"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <torch/types.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

namespace keel_deepseek_v41 {

// Implemented in shared_mlp_tc.cu
namespace shared_tc {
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
    cudaStream_t stream);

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
    cudaStream_t stream);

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
    cudaStream_t stream);
}  // namespace shared_tc

namespace {

using keel_deepseek_v41::moe::kFullMask;
using keel_deepseek_v41::moe::load_global_v4_nc;
using keel_deepseek_v41::moe::load_global_v4_prewait;
using keel_deepseek_v41::moe::load_global_v4_prewait_cs;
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

// Convert 16 E4M3 bytes (packed in uint4) to 16 FP32 floats via Hopper's native
// cvt.rn.f16x2.e4m3x2 instruction (every E4M3 finite value is exact in FP16).
__device__ __forceinline__ void unpack_e4m3x16_to_f32(uint4 raw, float (&dst)[16]) {
    const std::uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const std::uint16_t lo = static_cast<std::uint16_t>(words[i] & 0xffffu);
        const std::uint16_t hi = static_cast<std::uint16_t>(words[i] >> 16);
        const __half2 h_lo = __half2(__nv_cvt_fp8x2_to_halfraw2(lo, __NV_E4M3));
        const __half2 h_hi = __half2(__nv_cvt_fp8x2_to_halfraw2(hi, __NV_E4M3));
        const float2 f_lo = __half22float2(h_lo);
        const float2 f_hi = __half22float2(h_hi);
        dst[4 * i + 0] = f_lo.x;
        dst[4 * i + 1] = f_lo.y;
        dst[4 * i + 2] = f_hi.x;
        dst[4 * i + 3] = f_hi.y;
    }
}

__device__ __forceinline__ void dot16_f32w_bf16x_pair(
    const float (&wg)[16],
    const float (&wu)[16],
    uint4 x0,
    uint4 x1,
    float& dg,
    float& du) {
    float sg = 0.0f;
    float su = 0.0f;
    const std::uint32_t xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float xf0 = __uint_as_float(xv[i] << 16);
        const float xf1 = __uint_as_float(xv[i] & 0xffff0000u);
        sg = fmaf(wg[2 * i + 0], xf0, sg);
        su = fmaf(wu[2 * i + 0], xf0, su);
        sg = fmaf(wg[2 * i + 1], xf1, sg);
        su = fmaf(wu[2 * i + 1], xf1, su);
    }
    dg = sg;
    du = su;
}

__device__ __forceinline__ float dot16_f32w_bf16x(const float (&w)[16], uint4 x0, uint4 x1) {
    float s = 0.0f;
    s = fmaf(w[0],  __uint_as_float(x0.x << 16), s);
    s = fmaf(w[1],  __uint_as_float(x0.x & 0xffff0000u), s);
    s = fmaf(w[2],  __uint_as_float(x0.y << 16), s);
    s = fmaf(w[3],  __uint_as_float(x0.y & 0xffff0000u), s);
    s = fmaf(w[4],  __uint_as_float(x0.z << 16), s);
    s = fmaf(w[5],  __uint_as_float(x0.z & 0xffff0000u), s);
    s = fmaf(w[6],  __uint_as_float(x0.w << 16), s);
    s = fmaf(w[7],  __uint_as_float(x0.w & 0xffff0000u), s);
    s = fmaf(w[8],  __uint_as_float(x1.x << 16), s);
    s = fmaf(w[9],  __uint_as_float(x1.x & 0xffff0000u), s);
    s = fmaf(w[10], __uint_as_float(x1.y << 16), s);
    s = fmaf(w[11], __uint_as_float(x1.y & 0xffff0000u), s);
    s = fmaf(w[12], __uint_as_float(x1.z << 16), s);
    s = fmaf(w[13], __uint_as_float(x1.z & 0xffff0000u), s);
    s = fmaf(w[14], __uint_as_float(x1.w << 16), s);
    s = fmaf(w[15], __uint_as_float(x1.w & 0xffff0000u), s);
    return s;
}

__device__ __forceinline__ float apply_swiglu_clamp(float gate, float up, float swiglu_limit) {
    if (swiglu_limit > 0.0f) {
        gate = fminf(gate, swiglu_limit);
        up = fminf(fmaxf(up, -swiglu_limit), swiglu_limit);
    }
    const float silu = gate / (1.0f + expf(-gate));
    return silu * up;
}

// ============================================================================
// Stage 1 (Fast H = 5120): Register-Cached Weights + Batched L2 Activations
// ============================================================================
// KW = 5 warps per channel -> only 2 warp-steps (5120 / 512 / 5 = 2) per warp!
// Each warp preloads its 2 uint4 gate weights + 2 uint4 up weights + scales
// before pdl_wait (only 18 regs total), so HBM weights are read exactly once
// across all T tokens.
// For TP4 (I=576): IPerCta=4, KW=5 -> 144 CTAs x 20 warps (640 threads).
// For TP8 (I=288): IPerCta=2, KW=5 -> 144 CTAs x 10 warps (320 threads).

template <typename ScaleT>
__device__ __forceinline__ float load_shared_scale(
    const ScaleT* s_ptr,
    int n_blk,
    int k_blk,
    int k_blocks,
    int n_blocks,
    bool prealigned_k128) {
    if constexpr (std::is_same_v<ScaleT, float>) {
        if (prealigned_k128) {
            return s_ptr[static_cast<std::size_t>(k_blk >> 2) * n_blocks + n_blk];
        }
    }
    return decode_block_scale(s_ptr[static_cast<std::size_t>(n_blk) * k_blocks + k_blk]);
}

template <typename ScaleT, int IPerCta, int MT>
__global__ void __launch_bounds__(IPerCta * 5 * 32) shared_gate_up_swiglu_h5120_kernel(
    const __nv_bfloat16* __restrict__ x,
    const std::uint8_t* __restrict__ w_gu,
    const ScaleT* __restrict__ s_gu,
    __nv_bfloat16* __restrict__ h_out,
    int T,
    int I,
    float swiglu_limit,
    bool prealigned_k128) {
    constexpr int kHidden = 5120;
    constexpr int kKBlocks = kHidden / 32;  // 160
    constexpr int KW = 5;
    constexpr int kSteps = 2;               // 10 / 5

    const int warp_id = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int i_local = warp_id / KW;
    const int kw = warp_id % KW;
    const int chan = static_cast<int>(blockIdx.x) * IPerCta + i_local;
    const bool valid_c = (chan < I);

    uint4 wg_raw[kSteps];
    uint4 wu_raw[kSteps];
    float sg_val[kSteps];
    float su_val[kSteps];

    if (valid_c) {
        const std::uint8_t* wg_row = w_gu + static_cast<std::size_t>(chan) * kHidden;
        const std::uint8_t* wu_row = w_gu + static_cast<std::size_t>(I + chan) * kHidden;
        const int n_blocks = (2 * I) >> 5;
        const int gb = chan >> 5;
        const int ub = (I + chan) >> 5;
#pragma unroll
        for (int s = 0; s < kSteps; ++s) {
            const int step = kw + s * KW;
            const int k_off = step * 512 + lane * 16;
            const int sb_col = step * 16 + (lane >> 1);
            wg_raw[s] = load_global_v4_prewait_cs(wg_row + k_off);
            wu_raw[s] = load_global_v4_prewait_cs(wu_row + k_off);
            sg_val[s] = load_shared_scale(s_gu, gb, sb_col, kKBlocks, n_blocks, prealigned_k128);
            su_val[s] = load_shared_scale(s_gu, ub, sb_col, kKBlocks, n_blocks, prealigned_k128);
        }
    }

    pdl_wait();
    pdl_trigger();

    __shared__ float smem_gate[IPerCta][KW][MT];
    __shared__ float smem_up[IPerCta][KW][MT];

    for (int t0 = 0; t0 < T; t0 += MT) {
        const int count = (T - t0 < MT) ? (T - t0) : MT;
        float acc_g[MT];
        float acc_u[MT];
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            acc_g[m] = 0.0f;
            acc_u[m] = 0.0f;
        }

        if (valid_c) {
            const __nv_bfloat16* x_rows[MT];
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                const int r = (t0 + m < T) ? (t0 + m) : (T - 1);
                x_rows[m] = x + static_cast<std::size_t>(r) * kHidden;
            }

#pragma unroll
            for (int s = 0; s < kSteps; ++s) {
                const int step = kw + s * KW;
                const int k_off = step * 512 + lane * 16;

                float wg_f[16];
                float wu_f[16];
                unpack_e4m3x16_to_f32(wg_raw[s], wg_f);
                unpack_e4m3x16_to_f32(wu_raw[s], wu_f);

#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    const uint4 x0 = load_global_v4_nc(x_rows[m] + k_off);
                    const uint4 x1 = load_global_v4_nc(x_rows[m] + k_off + 8);
                    float dg, du;
                    dot16_f32w_bf16x_pair(wg_f, wu_f, x0, x1, dg, du);
                    acc_g[m] = fmaf(sg_val[s], dg, acc_g[m]);
                    acc_u[m] = fmaf(su_val[s], du, acc_u[m]);
                }
            }
        }

#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < count) {
                float vg = acc_g[m];
                float vu = acc_u[m];
#pragma unroll
                for (int mask = 16; mask > 0; mask >>= 1) {
                    vg += __shfl_xor_sync(kFullMask, vg, mask);
                    vu += __shfl_xor_sync(kFullMask, vu, mask);
                }
                if (lane == 0) {
                    smem_gate[i_local][kw][m] = vg;
                    smem_up[i_local][kw][m] = vu;
                }
            }
        }

        __syncthreads();

        const int total_out = count * IPerCta;
        for (int idx = threadIdx.x; idx < total_out; idx += blockDim.x) {
            const int m = idx / IPerCta;
            const int il = idx % IPerCta;
            const int cid = static_cast<int>(blockIdx.x) * IPerCta + il;
            if (cid < I) {
                float g = smem_gate[il][0][m];
                float u = smem_up[il][0][m];
#pragma unroll
                for (int q = 1; q < KW; ++q) {
                    g += smem_gate[il][q][m];
                    u += smem_up[il][q][m];
                }
                g = __bfloat162float(__float2bfloat16_rn(g));
                u = __bfloat162float(__float2bfloat16_rn(u));
                const float h = apply_swiglu_clamp(g, u, swiglu_limit);
                h_out[static_cast<std::size_t>(t0 + m) * I + cid] = __float2bfloat16_rn(h);
            }
        }

        if (t0 + MT < T) {
            __syncthreads();
        }
    }
}

// Generic Stage 1 for arbitrary H % 512 == 0 != 5120.
template <typename ScaleT, int IPerCta, int KW, int MT>
__global__ void __launch_bounds__(IPerCta * KW * 32) shared_gate_up_swiglu_generic_kernel(
    const __nv_bfloat16* __restrict__ x,
    const std::uint8_t* __restrict__ w_gu,
    const ScaleT* __restrict__ s_gu,
    __nv_bfloat16* __restrict__ h_out,
    int T,
    int H,
    int I,
    float swiglu_limit,
    bool prealigned_k128) {
    const int warp_id = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int i_local = warp_id / KW;
    const int kw = warp_id % KW;
    const int chan = static_cast<int>(blockIdx.x) * IPerCta + i_local;
    const bool valid_c = (chan < I);

    const int k_blocks = H / 32;
    const int n_blocks = (2 * I) >> 5;
    const int total_warp_steps = H / 512;

    const std::uint8_t* wg_row = valid_c ? (w_gu + static_cast<std::size_t>(chan) * H) : nullptr;
    const std::uint8_t* wu_row = valid_c ? (w_gu + static_cast<std::size_t>(I + chan) * H) : nullptr;
    const int gb = chan >> 5;
    const int ub = (I + chan) >> 5;

    pdl_wait();
    pdl_trigger();

    __shared__ float smem_gate[IPerCta][KW][MT];
    __shared__ float smem_up[IPerCta][KW][MT];

    for (int t0 = 0; t0 < T; t0 += MT) {
        const int count = (T - t0 < MT) ? (T - t0) : MT;
        float acc_g[MT];
        float acc_u[MT];
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            acc_g[m] = 0.0f;
            acc_u[m] = 0.0f;
        }

        if (valid_c) {
            for (int step = kw; step < total_warp_steps; step += KW) {
                const int k_off = step * 512 + lane * 16;
                const int sb_col = step * 16 + (lane >> 1);
                const uint4 wg_raw = load_global_v4_stream(wg_row + k_off);
                const uint4 wu_raw = load_global_v4_stream(wu_row + k_off);
                const float sg = load_shared_scale(s_gu, gb, sb_col, k_blocks, n_blocks, prealigned_k128);
                const float su = load_shared_scale(s_gu, ub, sb_col, k_blocks, n_blocks, prealigned_k128);
                float wg_f[16];
                float wu_f[16];
                unpack_e4m3x16_to_f32(wg_raw, wg_f);
                unpack_e4m3x16_to_f32(wu_raw, wu_f);
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (m < count) {
                        const __nv_bfloat16* x_ptr = x + static_cast<std::size_t>(t0 + m) * H + k_off;
                        const uint4 x0 = load_global_v4_nc(x_ptr);
                        const uint4 x1 = load_global_v4_nc(x_ptr + 8);
                        acc_g[m] = fmaf(sg, dot16_f32w_bf16x(wg_f, x0, x1), acc_g[m]);
                        acc_u[m] = fmaf(su, dot16_f32w_bf16x(wu_f, x0, x1), acc_u[m]);
                    }
                }
            }
        }

#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < count) {
                float vg = acc_g[m];
                float vu = acc_u[m];
#pragma unroll
                for (int mask = 16; mask > 0; mask >>= 1) {
                    vg += __shfl_xor_sync(kFullMask, vg, mask);
                    vu += __shfl_xor_sync(kFullMask, vu, mask);
                }
                if (lane == 0) {
                    smem_gate[i_local][kw][m] = vg;
                    smem_up[i_local][kw][m] = vu;
                }
            }
        }
        __syncthreads();

        const int total_out = count * IPerCta;
        for (int idx = threadIdx.x; idx < total_out; idx += blockDim.x) {
            const int m = idx / IPerCta;
            const int il = idx % IPerCta;
            const int cid = static_cast<int>(blockIdx.x) * IPerCta + il;
            if (cid < I) {
                float g = smem_gate[il][0][m];
                float u = smem_up[il][0][m];
#pragma unroll
                for (int q = 1; q < KW; ++q) {
                    g += smem_gate[il][q][m];
                    u += smem_up[il][q][m];
                }
                g = __bfloat162float(__float2bfloat16_rn(g));
                u = __bfloat162float(__float2bfloat16_rn(u));
                h_out[static_cast<std::size_t>(t0 + m) * I + cid] =
                    __float2bfloat16_rn(apply_swiglu_clamp(g, u, swiglu_limit));
            }
        }
        if (t0 + MT < T) __syncthreads();
    }
}

// ============================================================================
// Stage 2: down_proj with Register-Cached Weights (I <= 640: TP4=576, TP8=288)
// ============================================================================
// Preloads this lane's entire W2 row slice (<= 5 uint4 = 20 regs) + block scales
// ahead of pdl_wait so W2 is read from HBM exactly once across all T tokens.

// 128-CTA single-wave down_proj for H=5120 (40 rows/CTA x 8 threads/row = 320 threads).
// Eliminates the 160-CTA (132+28) 2-wave tail penalty while keeping 100% 128B coalesced loads!
template <typename ScaleT, typename OutT, int MaxSteps, int MT>
__global__ void __launch_bounds__(320) shared_down_proj_h5120_128cta_kernel(
    const __nv_bfloat16* __restrict__ h_in,
    const std::uint8_t* __restrict__ w_down,
    const ScaleT* __restrict__ s_down,
    OutT* __restrict__ out,
    int T,
    int H,
    int I,
    bool prealigned_k128) {
    extern __shared__ __align__(16) __nv_bfloat16 h_smem[];  // [MT, I]
    __shared__ float s_row_smem[2][32];  // 40 consecutive rows touch at most 2 block-32 scale rows

    const int base_n = static_cast<int>(blockIdx.x) * 40;
    const int sb0 = base_n >> 5;
    const int sb1 = (base_n + 39) >> 5;
    const int k_blocks = I >> 5;
    const int n_blocks = H >> 5;
    const int group_id = threadIdx.x >> 3;  // 0..39
    const int lane8 = threadIdx.x & 7;      // 0..7 (16B/lane -> 128B full cache line!)
    const int n = base_n + group_id;

    if (threadIdx.x < k_blocks) {
        s_row_smem[0][threadIdx.x] = load_shared_scale(s_down, sb0, threadIdx.x, k_blocks, n_blocks, prealigned_k128);
        if (sb1 != sb0) {
            s_row_smem[1][threadIdx.x] = load_shared_scale(s_down, sb1, threadIdx.x, k_blocks, n_blocks, prealigned_k128);
        }
    }

    uint4 w_reg[MaxSteps];
    const std::uint8_t* w_row = w_down + static_cast<std::size_t>(n) * I;
#pragma unroll
    for (int s = 0; s < MaxSteps; ++s) {
        const int k_off = s * 128 + lane8 * 16;
        if (k_off < I) {
            w_reg[s] = load_global_v4_prewait_cs(w_row + k_off);
        }
    }

    pdl_wait();
    pdl_trigger();
    __syncthreads();

    const int my_sb = (n >> 5) - sb0;  // 0 or 1
    for (int t0 = 0; t0 < T; t0 += MT) {
        const int count = (T - t0 < MT) ? (T - t0) : MT;
        const int vec8_total = (count * I) >> 3;
        const uint4* h_src = reinterpret_cast<const uint4*>(
            h_in + static_cast<std::size_t>(t0) * I);
        uint4* h_dst = reinterpret_cast<uint4*>(h_smem);
        for (int v = threadIdx.x; v < vec8_total; v += 320) {
            h_dst[v] = load_global_v4_nc(h_src + v);
        }
        __syncthreads();

        float acc[MT];
#pragma unroll
        for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

#pragma unroll
        for (int s = 0; s < MaxSteps; ++s) {
            const int k_off = s * 128 + lane8 * 16;
            if (k_off < I) {
                const float sc = s_row_smem[my_sb][k_off >> 5];
                float wf[16];
                unpack_e4m3x16_to_f32(w_reg[s], wf);
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (m < count) {
                        const __nv_bfloat16* hp = h_smem + static_cast<std::size_t>(m) * I + k_off;
                        const uint4 x0 = *reinterpret_cast<const uint4*>(hp);
                        const uint4 x1 = *reinterpret_cast<const uint4*>(hp + 8);
                        acc[m] = fmaf(sc, dot16_f32w_bf16x(wf, x0, x1), acc[m]);
                    }
                }
            }
        }

#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < count) {
                float v = acc[m];
                v += __shfl_xor_sync(kFullMask, v, 4);
                v += __shfl_xor_sync(kFullMask, v, 2);
                v += __shfl_xor_sync(kFullMask, v, 1);
                if (lane8 == 0) {
                    OutT* dst = out + static_cast<std::size_t>(t0 + m) * H + n;
                    if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
                        *dst = __float2bfloat16_rn(v);
                    } else {
                        *dst = v;
                    }
                }
            }
        }
        if (t0 + MT < T) {
            __syncthreads();
        }
    }
}

template <int K>
__device__ __forceinline__ std::uint32_t row_order_word_s128(const std::int32_t* idx) {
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

__device__ __forceinline__ float load_f32_stream_coherent(const float* ptr) {
    float v;
    asm volatile("ld.global.L1::no_allocate.f32 %0, [%1];" : "=f"(v) : "l"(ptr) : "memory");
    return v;
}

// Single-wave 128-CTA down_proj + canonical ascending-expert slot combine for T == 1 (and small T <= 5).
// When HReadyPrewait=true, W_dn preload + h_in load + h @ W_dn^T dot-product run BEFORE pdl_wait()
// (overlapped with fp4_moe_low_lat's tail!), then after hardware PDL wait, lane8 == 0 combines K slots + shared!
template <typename ScaleT, typename OutT, int MaxSteps, int K, bool HReadyPrewait>
__global__ void __launch_bounds__(320) shared_down_proj_h5120_128cta_combine_t1_kernel(
    const __nv_bfloat16* __restrict__ h_in,
    const std::uint8_t* __restrict__ w_down,
    const ScaleT* __restrict__ s_down,
    const float* __restrict__ slots_fp32,
    const std::int32_t* __restrict__ topk_ids,
    OutT* __restrict__ out,
    int H,
    int I,
    bool prealigned_k128) {
    extern __shared__ __align__(16) __nv_bfloat16 h_smem[];  // [I]
    __shared__ float s_row_smem[2][32];
    __shared__ std::uint32_t s_order;

    const int base_n = static_cast<int>(blockIdx.x) * 40;
    const int sb0 = base_n >> 5;
    const int sb1 = (base_n + 39) >> 5;
    const int k_blocks = I >> 5;
    const int n_blocks = H >> 5;
    const int group_id = threadIdx.x >> 3;  // 0..39
    const int lane8 = threadIdx.x & 7;      // 0..7
    const int n = base_n + group_id;

    if (threadIdx.x < k_blocks) {
        s_row_smem[0][threadIdx.x] = load_shared_scale(s_down, sb0, threadIdx.x, k_blocks, n_blocks, prealigned_k128);
        if (sb1 != sb0) {
            s_row_smem[1][threadIdx.x] = load_shared_scale(s_down, sb1, threadIdx.x, k_blocks, n_blocks, prealigned_k128);
        }
    }
    if (threadIdx.x == 0) {
        s_order = row_order_word_s128<K>(topk_ids);
    }

    uint4 w_reg[MaxSteps];
    const std::uint8_t* w_row = w_down + static_cast<std::size_t>(n) * I;
#pragma unroll
    for (int s = 0; s < MaxSteps; ++s) {
        const int k_off = s * 128 + lane8 * 16;
        if (k_off < I) {
            w_reg[s] = load_global_v4_prewait_cs(w_row + k_off);
        }
    }

    if constexpr (!HReadyPrewait) {
        pdl_wait();
        pdl_trigger();
    }

    const int vec8_total = I >> 3;
    const uint4* h_src = reinterpret_cast<const uint4*>(h_in);
    uint4* h_dst = reinterpret_cast<uint4*>(h_smem);
    for (int v = threadIdx.x; v < vec8_total; v += 320) {
        h_dst[v] = load_global_v4_nc(h_src + v);
    }
    __syncthreads();

    const int my_sb = (n >> 5) - sb0;
    float acc = 0.0f;
#pragma unroll
    for (int s = 0; s < MaxSteps; ++s) {
        const int k_off = s * 128 + lane8 * 16;
        if (k_off < I) {
            const float sc = s_row_smem[my_sb][k_off >> 5];
            float wf[16];
            unpack_e4m3x16_to_f32(w_reg[s], wf);
            const __nv_bfloat16* hp = h_smem + k_off;
            const uint4 x0 = *reinterpret_cast<const uint4*>(hp);
            const uint4 x1 = *reinterpret_cast<const uint4*>(hp + 8);
            acc = fmaf(sc, dot16_f32w_bf16x(wf, x0, x1), acc);
        }
    }
    acc += __shfl_xor_sync(kFullMask, acc, 4);
    acc += __shfl_xor_sync(kFullMask, acc, 2);
    acc += __shfl_xor_sync(kFullMask, acc, 1);

    if constexpr (HReadyPrewait) {
        pdl_wait();
        pdl_trigger();
    }

    if (lane8 == 0) {
        const std::uint32_t order = s_order;
        float part[K];
#pragma unroll
        for (int i = 0; i < K; ++i) {
            const int j = static_cast<int>((order >> (4 * i)) & 0xfu);
            part[i] = load_f32_stream_coherent(slots_fp32 + static_cast<std::size_t>(j) * H + n);
        }
        float sh = acc;
        if constexpr (!std::is_same_v<OutT, float>) {
            sh = __bfloat162float(__float2bfloat16_rn(sh));
        }
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < K; ++i) {
            sum = __fadd_rn(sum, part[i]);
        }
        sum = __fadd_rn(sum, sh);
        if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
            out[n] = __float2bfloat16_rn(sum);
        } else {
            out[n] = sum;
        }
    }
}

template <typename ScaleT, typename OutT, int MaxSteps, int K, bool HReadyPrewait>
void launch_stage2_128cta_combine_t1_impl(
    const __nv_bfloat16* h_in,
    const std::uint8_t* w_down,
    const ScaleT* s_down,
    const float* slots_fp32,
    const std::int32_t* topk_ids,
    OutT* out,
    int H,
    int I,
    bool prealigned_k128,
    cudaStream_t stream) {
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(128);
    config.blockDim = dim3(320);
    config.dynamicSmemBytes = static_cast<std::size_t>(I) * sizeof(__nv_bfloat16);
    config.stream = stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    config.attrs = &attr;
    config.numAttrs = 1;
    const cudaError_t err = cudaLaunchKernelEx(
        &config,
        shared_down_proj_h5120_128cta_combine_t1_kernel<ScaleT, OutT, MaxSteps, K, HReadyPrewait>,
        h_in, w_down, s_down, slots_fp32, topk_ids, out, H, I, prealigned_k128);
    TORCH_CHECK(err == cudaSuccess, "shared_down_proj_128cta_combine_t1 launch failed: ", cudaGetErrorString(err));
}

template <typename ScaleT, typename OutT>
void launch_stage2_128cta_combine_t1(
    const __nv_bfloat16* h_in,
    const std::uint8_t* w_down,
    const ScaleT* s_down,
    const float* slots_fp32,
    const std::int32_t* topk_ids,
    OutT* out,
    int H,
    int I,
    int K,
    bool h_ready_prewait,
    bool prealigned_k128,
    cudaStream_t stream) {
    if (I <= 384) {
        if (K == 6) {
            if (h_ready_prewait)
                launch_stage2_128cta_combine_t1_impl<ScaleT, OutT, 3, 6, true>(h_in, w_down, s_down, slots_fp32, topk_ids, out, H, I, prealigned_k128, stream);
            else
                launch_stage2_128cta_combine_t1_impl<ScaleT, OutT, 3, 6, false>(h_in, w_down, s_down, slots_fp32, topk_ids, out, H, I, prealigned_k128, stream);
        } else {
            if (h_ready_prewait)
                launch_stage2_128cta_combine_t1_impl<ScaleT, OutT, 3, 3, true>(h_in, w_down, s_down, slots_fp32, topk_ids, out, H, I, prealigned_k128, stream);
            else
                launch_stage2_128cta_combine_t1_impl<ScaleT, OutT, 3, 3, false>(h_in, w_down, s_down, slots_fp32, topk_ids, out, H, I, prealigned_k128, stream);
        }
    } else {
        if (K == 6) {
            if (h_ready_prewait)
                launch_stage2_128cta_combine_t1_impl<ScaleT, OutT, 5, 6, true>(h_in, w_down, s_down, slots_fp32, topk_ids, out, H, I, prealigned_k128, stream);
            else
                launch_stage2_128cta_combine_t1_impl<ScaleT, OutT, 5, 6, false>(h_in, w_down, s_down, slots_fp32, topk_ids, out, H, I, prealigned_k128, stream);
        } else {
            if (h_ready_prewait)
                launch_stage2_128cta_combine_t1_impl<ScaleT, OutT, 5, 3, true>(h_in, w_down, s_down, slots_fp32, topk_ids, out, H, I, prealigned_k128, stream);
            else
                launch_stage2_128cta_combine_t1_impl<ScaleT, OutT, 5, 3, false>(h_in, w_down, s_down, slots_fp32, topk_ids, out, H, I, prealigned_k128, stream);
        }
    }
}

template <typename ScaleT, typename OutT, int MaxSteps, int MT>
__global__ void __launch_bounds__(256) shared_down_proj_cached_kernel(
    const __nv_bfloat16* __restrict__ h_in,
    const std::uint8_t* __restrict__ w_down,
    const ScaleT* __restrict__ s_down,
    OutT* __restrict__ out,
    int T,
    int H,
    int I,
    bool prealigned_k128) {
    extern __shared__ __align__(16) __nv_bfloat16 h_smem[];  // [MT, I]
    __shared__ float s_row_smem[32];  // I <= 640 -> <= 20 blocks

    const int row_block = static_cast<int>(blockIdx.x);
    const int base_n = row_block * 32;
    const int k_blocks = I / 32;
    const int n_blocks = H / 32;
    const int group_id = threadIdx.x / 8;  // 0..31
    const int lane8 = threadIdx.x % 8;     // 0..7 (16 elements/lane -> 128/step)
    const int n = base_n + group_id;
    const bool valid_n = (n < H);

    if (base_n < H) {
        for (int b = threadIdx.x; b < k_blocks; b += blockDim.x) {
            s_row_smem[b] = load_shared_scale(s_down, row_block, b, k_blocks, n_blocks, prealigned_k128);
        }
    }

    uint4 w_reg[MaxSteps];
    if (valid_n) {
        const std::uint8_t* w_row = w_down + static_cast<std::size_t>(n) * I;
#pragma unroll
        for (int s = 0; s < MaxSteps; ++s) {
            const int k_off = s * 128 + lane8 * 16;
            if (k_off < I) {
                w_reg[s] = load_global_v4_prewait_cs(w_row + k_off);
            }
        }
    }

    pdl_wait();
    pdl_trigger();
    __syncthreads();  // ensure s_row_smem is visible

    for (int t0 = 0; t0 < T; t0 += MT) {
        const int count = (T - t0 < MT) ? (T - t0) : MT;

        const int vec8_total = (count * I) / 8;
        const uint4* h_src = reinterpret_cast<const uint4*>(
            h_in + static_cast<std::size_t>(t0) * I);
        uint4* h_dst = reinterpret_cast<uint4*>(h_smem);
        for (int v = threadIdx.x; v < vec8_total; v += blockDim.x) {
            h_dst[v] = load_global_v4_nc(h_src + v);
        }
        __syncthreads();

        float acc[MT];
#pragma unroll
        for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

        if (valid_n) {
#pragma unroll
            for (int s = 0; s < MaxSteps; ++s) {
                const int k_off = s * 128 + lane8 * 16;
                if (k_off < I) {
                    const float sc = s_row_smem[k_off / 32];
                    float wf[16];
                    unpack_e4m3x16_to_f32(w_reg[s], wf);
#pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        if (m < count) {
                            const __nv_bfloat16* hp = h_smem + static_cast<std::size_t>(m) * I + k_off;
                            const uint4 x0 = *reinterpret_cast<const uint4*>(hp);
                            const uint4 x1 = *reinterpret_cast<const uint4*>(hp + 8);
                            acc[m] = fmaf(sc, dot16_f32w_bf16x(wf, x0, x1), acc[m]);
                        }
                    }
                }
            }
        }

#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < count) {
                float v = acc[m];
                v += __shfl_xor_sync(kFullMask, v, 4);
                v += __shfl_xor_sync(kFullMask, v, 2);
                v += __shfl_xor_sync(kFullMask, v, 1);
                if (lane8 == 0 && valid_n) {
                    OutT* dst = out + static_cast<std::size_t>(t0 + m) * H + n;
                    if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
                        *dst = __float2bfloat16_rn(v);
                    } else {
                        *dst = v;
                    }
                }
            }
        }

        if (t0 + MT < T) {
            __syncthreads();
        }
    }
}

// Generic Stage 2 for arbitrary I > 640 (up to 4096).
template <typename ScaleT, typename OutT, int MT>
__global__ void __launch_bounds__(256) shared_down_proj_generic_kernel(
    const __nv_bfloat16* __restrict__ h_in,
    const std::uint8_t* __restrict__ w_down,
    const ScaleT* __restrict__ s_down,
    OutT* __restrict__ out,
    int T,
    int H,
    int I,
    bool prealigned_k128) {
    extern __shared__ __align__(16) __nv_bfloat16 h_smem[];
    __shared__ float s_row_smem[128];

    const int row_block = static_cast<int>(blockIdx.x);
    const int base_n = row_block * 32;
    const int k_blocks = I / 32;
    const int n_blocks = H / 32;

    if (base_n < H) {
        for (int b = threadIdx.x; b < k_blocks; b += blockDim.x) {
            s_row_smem[b] = load_shared_scale(s_down, row_block, b, k_blocks, n_blocks, prealigned_k128);
        }
    }

    pdl_wait();
    pdl_trigger();
    __syncthreads();

    const int group_id = threadIdx.x / 8;
    const int lane8 = threadIdx.x % 8;
    const int n = base_n + group_id;
    const bool valid_n = (n < H);
    const std::uint8_t* w_row = valid_n ? (w_down + static_cast<std::size_t>(n) * I) : nullptr;

    for (int t0 = 0; t0 < T; t0 += MT) {
        const int count = (T - t0 < MT) ? (T - t0) : MT;
        const int vec8_total = (count * I) / 8;
        const uint4* h_src = reinterpret_cast<const uint4*>(
            h_in + static_cast<std::size_t>(t0) * I);
        uint4* h_dst = reinterpret_cast<uint4*>(h_smem);
        for (int v = threadIdx.x; v < vec8_total; v += blockDim.x) {
            h_dst[v] = load_global_v4_nc(h_src + v);
        }
        __syncthreads();

        float acc[MT];
#pragma unroll
        for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

        if (valid_n) {
            for (int k_base = 0; k_base < I; k_base += 128) {
                const int k_off = k_base + lane8 * 16;
                if (k_off < I) {
                    const uint4 w_raw = load_global_v4_stream(w_row + k_off);
                    const float sc = s_row_smem[k_off / 32];
                    float wf[16];
                    unpack_e4m3x16_to_f32(w_raw, wf);
#pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        if (m < count) {
                            const __nv_bfloat16* hp = h_smem + static_cast<std::size_t>(m) * I + k_off;
                            const uint4 x0 = *reinterpret_cast<const uint4*>(hp);
                            const uint4 x1 = *reinterpret_cast<const uint4*>(hp + 8);
                            acc[m] = fmaf(sc, dot16_f32w_bf16x(wf, x0, x1), acc[m]);
                        }
                    }
                }
            }
        }

#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < count) {
                float v = acc[m];
                v += __shfl_xor_sync(kFullMask, v, 4);
                v += __shfl_xor_sync(kFullMask, v, 2);
                v += __shfl_xor_sync(kFullMask, v, 1);
                if (lane8 == 0 && valid_n) {
                    OutT* dst = out + static_cast<std::size_t>(t0 + m) * H + n;
                    if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
                        *dst = __float2bfloat16_rn(v);
                    } else {
                        *dst = v;
                    }
                }
            }
        }
        if (t0 + MT < T) __syncthreads();
    }
}

template <typename ScaleT, int IPerCta>
void launch_stage1_h5120(
    const __nv_bfloat16* x,
    const std::uint8_t* w_gu,
    const ScaleT* s_gu,
    __nv_bfloat16* h_out,
    int T,
    int I,
    float swiglu_limit,
    bool prealigned_k128,
    cudaStream_t stream) {
    const int blocks = (I + IPerCta - 1) / IPerCta;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(blocks);
    config.blockDim = dim3(IPerCta * 5 * 32);
    config.stream = stream;
    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = 1;
    config.attrs = attrs;
    config.numAttrs = 1;

    cudaError_t err = cudaSuccess;
    if (T == 1) {
        err = cudaLaunchKernelEx(
            &config, shared_gate_up_swiglu_h5120_kernel<ScaleT, IPerCta, 1>,
            x, w_gu, s_gu, h_out, T, I, swiglu_limit, prealigned_k128);
    } else if (T <= 5) {
        err = cudaLaunchKernelEx(
            &config, shared_gate_up_swiglu_h5120_kernel<ScaleT, IPerCta, 5>,
            x, w_gu, s_gu, h_out, T, I, swiglu_limit, prealigned_k128);
    } else {
        err = cudaLaunchKernelEx(
            &config, shared_gate_up_swiglu_h5120_kernel<ScaleT, IPerCta, 8>,
            x, w_gu, s_gu, h_out, T, I, swiglu_limit, prealigned_k128);
    }
    TORCH_CHECK(err == cudaSuccess, "shared_gate_up_swiglu_h5120 launch failed: ", cudaGetErrorString(err));
}

template <typename ScaleT, typename OutT>
void launch_stage2(
    const __nv_bfloat16* h_in,
    const std::uint8_t* w_down,
    const ScaleT* s_down,
    OutT* out,
    int T,
    int H,
    int I,
    bool prealigned_k128,
    cudaStream_t stream) {
    const int blocks = (H + 31) / 32;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(blocks);
    config.blockDim = dim3(256);
    config.stream = stream;
    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = 1;
    config.attrs = attrs;
    config.numAttrs = 1;

    cudaError_t err = cudaSuccess;
    if (H == 5120 && I <= 640 && T >= 2) {
        config.gridDim = dim3(128);
        config.blockDim = dim3(320);
        if (I <= 384) {
            if (T == 1) {
                config.dynamicSmemBytes = static_cast<std::size_t>(1) * I * sizeof(__nv_bfloat16);
                err = cudaLaunchKernelEx(&config, shared_down_proj_h5120_128cta_kernel<ScaleT, OutT, 3, 1>, h_in, w_down, s_down, out, T, H, I, prealigned_k128);
            } else if (T <= 5) {
                config.dynamicSmemBytes = static_cast<std::size_t>(5) * I * sizeof(__nv_bfloat16);
                err = cudaLaunchKernelEx(&config, shared_down_proj_h5120_128cta_kernel<ScaleT, OutT, 3, 5>, h_in, w_down, s_down, out, T, H, I, prealigned_k128);
            } else {
                config.dynamicSmemBytes = static_cast<std::size_t>(8) * I * sizeof(__nv_bfloat16);
                err = cudaLaunchKernelEx(&config, shared_down_proj_h5120_128cta_kernel<ScaleT, OutT, 3, 8>, h_in, w_down, s_down, out, T, H, I, prealigned_k128);
            }
        } else {
            if (T == 1) {
                config.dynamicSmemBytes = static_cast<std::size_t>(1) * I * sizeof(__nv_bfloat16);
                err = cudaLaunchKernelEx(&config, shared_down_proj_h5120_128cta_kernel<ScaleT, OutT, 5, 1>, h_in, w_down, s_down, out, T, H, I, prealigned_k128);
            } else if (T <= 5) {
                config.dynamicSmemBytes = static_cast<std::size_t>(5) * I * sizeof(__nv_bfloat16);
                err = cudaLaunchKernelEx(&config, shared_down_proj_h5120_128cta_kernel<ScaleT, OutT, 5, 5>, h_in, w_down, s_down, out, T, H, I, prealigned_k128);
            } else {
                config.dynamicSmemBytes = static_cast<std::size_t>(8) * I * sizeof(__nv_bfloat16);
                err = cudaLaunchKernelEx(&config, shared_down_proj_h5120_128cta_kernel<ScaleT, OutT, 5, 8>, h_in, w_down, s_down, out, T, H, I, prealigned_k128);
            }
        }
        TORCH_CHECK(err == cudaSuccess, "shared_down_proj_h5120_128cta launch failed: ", cudaGetErrorString(err));
        return;
    }
    if (I <= 384) {
        if (T == 1) {
            config.dynamicSmemBytes = static_cast<std::size_t>(1) * I * sizeof(__nv_bfloat16);
            err = cudaLaunchKernelEx(&config, shared_down_proj_cached_kernel<ScaleT, OutT, 3, 1>, h_in, w_down, s_down, out, T, H, I, prealigned_k128);
        } else if (T <= 5) {
            config.dynamicSmemBytes = static_cast<std::size_t>(5) * I * sizeof(__nv_bfloat16);
            err = cudaLaunchKernelEx(&config, shared_down_proj_cached_kernel<ScaleT, OutT, 3, 5>, h_in, w_down, s_down, out, T, H, I, prealigned_k128);
        } else {
            config.dynamicSmemBytes = static_cast<std::size_t>(8) * I * sizeof(__nv_bfloat16);
            err = cudaLaunchKernelEx(&config, shared_down_proj_cached_kernel<ScaleT, OutT, 3, 8>, h_in, w_down, s_down, out, T, H, I, prealigned_k128);
        }
    } else if (I <= 640) {
        if (T == 1) {
            config.dynamicSmemBytes = static_cast<std::size_t>(1) * I * sizeof(__nv_bfloat16);
            err = cudaLaunchKernelEx(&config, shared_down_proj_cached_kernel<ScaleT, OutT, 5, 1>, h_in, w_down, s_down, out, T, H, I, prealigned_k128);
        } else if (T <= 5) {
            config.dynamicSmemBytes = static_cast<std::size_t>(5) * I * sizeof(__nv_bfloat16);
            err = cudaLaunchKernelEx(&config, shared_down_proj_cached_kernel<ScaleT, OutT, 5, 5>, h_in, w_down, s_down, out, T, H, I, prealigned_k128);
        } else {
            config.dynamicSmemBytes = static_cast<std::size_t>(8) * I * sizeof(__nv_bfloat16);
            err = cudaLaunchKernelEx(&config, shared_down_proj_cached_kernel<ScaleT, OutT, 5, 8>, h_in, w_down, s_down, out, T, H, I, prealigned_k128);
        }
    } else {
        const int mt = (T == 1) ? 1 : ((T <= 4) ? 4 : 8);
        config.dynamicSmemBytes = static_cast<std::size_t>(mt) * I * sizeof(__nv_bfloat16);
        if (mt == 1) {
            err = cudaLaunchKernelEx(&config, shared_down_proj_generic_kernel<ScaleT, OutT, 1>, h_in, w_down, s_down, out, T, H, I, prealigned_k128);
        } else if (mt == 4) {
            err = cudaLaunchKernelEx(&config, shared_down_proj_generic_kernel<ScaleT, OutT, 4>, h_in, w_down, s_down, out, T, H, I, prealigned_k128);
        } else {
            err = cudaLaunchKernelEx(&config, shared_down_proj_generic_kernel<ScaleT, OutT, 8>, h_in, w_down, s_down, out, T, H, I, prealigned_k128);
        }
    }
    TORCH_CHECK(err == cudaSuccess, "shared_down_proj launch failed: ", cudaGetErrorString(err));
}

bool is_e8m0_scale_dtype(at::ScalarType st) {
    return st == at::kByte || st == at::kFloat8_e8m0fnu;
}

bool is_prealigned_k128_scale(const at::Tensor& s, int64_t N, int64_t K) {
    return s.scalar_type() == at::kFloat && s.dim() == 2 &&
           s.size(0) == ((K + 127) / 128) && s.size(1) == (N / 32);
}

template <typename ScaleT>
void dispatch_shared_mlp(
    const __nv_bfloat16* x_ptr,
    const std::uint8_t* w_gu_ptr,
    const ScaleT* s_gu_ptr,
    const std::uint8_t* w_down_ptr,
    const ScaleT* s_down_ptr,
    __nv_bfloat16* h_ptr,
    void* out_ptr,
    bool out_is_fp32,
    bool prealigned_k128,
    int T,
    int H,
    int I,
    float swiglu_limit,
    cudaStream_t stream) {
    if (H == 5120) {
        if (T == 1) {
            if (I <= 288) {
                launch_stage1_h5120<ScaleT, 2>(x_ptr, w_gu_ptr, s_gu_ptr, h_ptr, T, I, swiglu_limit, prealigned_k128, stream);
            } else {
                launch_stage1_h5120<ScaleT, 4>(x_ptr, w_gu_ptr, s_gu_ptr, h_ptr, T, I, swiglu_limit, prealigned_k128, stream);
            }
        } else if (I <= 288) {
            launch_stage1_h5120<ScaleT, 1>(x_ptr, w_gu_ptr, s_gu_ptr, h_ptr, T, I, swiglu_limit, prealigned_k128, stream);
        } else {
            launch_stage1_h5120<ScaleT, 2>(x_ptr, w_gu_ptr, s_gu_ptr, h_ptr, T, I, swiglu_limit, prealigned_k128, stream);
        }
    } else {
        const int blocks = (I + 3) / 4;
        cudaLaunchConfig_t config{};
        config.gridDim = dim3(blocks);
        config.blockDim = dim3(4 * 2 * 32);
        config.stream = stream;
        cudaLaunchAttribute attrs[1];
        attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[0].val.programmaticStreamSerializationAllowed = 1;
        config.attrs = attrs;
        config.numAttrs = 1;
        cudaError_t err = cudaLaunchKernelEx(
            &config, shared_gate_up_swiglu_generic_kernel<ScaleT, 4, 2, 8>,
            x_ptr, w_gu_ptr, s_gu_ptr, h_ptr, T, H, I, swiglu_limit, prealigned_k128);
        TORCH_CHECK(err == cudaSuccess, "shared_gate_up_swiglu_generic launch failed: ", cudaGetErrorString(err));
    }

    if (out_is_fp32) {
        launch_stage2<ScaleT, float>(
            h_ptr, w_down_ptr, s_down_ptr, static_cast<float*>(out_ptr), T, H, I, prealigned_k128, stream);
    } else {
        launch_stage2<ScaleT, __nv_bfloat16>(
            h_ptr, w_down_ptr, s_down_ptr, static_cast<__nv_bfloat16*>(out_ptr), T, H, I, prealigned_k128, stream);
    }
}

struct SharedMlpScratch {
    std::mutex mu;
    at::Tensor buf;
    int64_t capacity_elems = 0;
    // Keep replaced scratch buffers alive so captured CUDA Graphs never UAF on growth.
    std::vector<at::Tensor> retired_bufs;
};

__nv_bfloat16* get_shared_mlp_scratch(int device, int64_t need_elems, cudaStream_t stream, at::Tensor& fallback_holder) {
    static constexpr int kMaxDevs = 64;
    static auto* table = new std::array<SharedMlpScratch, kMaxDevs>();
    TORCH_CHECK(device >= 0 && device < kMaxDevs, "moe_shared_mlp_small_t: invalid device ", device);
    auto& st = (*table)[device];

    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    (void)cudaStreamIsCapturing(stream, &cap_status);
    const bool capturing = (cap_status != cudaStreamCaptureStatusNone);

    std::lock_guard<std::mutex> lock(st.mu);
    if (st.capacity_elems >= need_elems && st.buf.defined()) {
        return reinterpret_cast<__nv_bfloat16*>(st.buf.data_ptr());
    }
    if (capturing) {
        fallback_holder = at::empty(
            {need_elems},
            at::TensorOptions().dtype(at::kBFloat16).device(at::Device(at::kCUDA, static_cast<c10::DeviceIndex>(device))));
        return reinterpret_cast<__nv_bfloat16*>(fallback_holder.data_ptr());
    }
    // Pre-size to at least 64 * 4096 BF16 (512 KiB) so CUDA Graph capture never reallocates.
    const int64_t alloc_elems = std::max<int64_t>(need_elems, 64LL * 4096LL);
    if (st.buf.defined()) {
        st.retired_bufs.push_back(std::move(st.buf));
    }
    st.buf = at::empty(
        {alloc_elems},
        at::TensorOptions().dtype(at::kBFloat16).device(at::Device(at::kCUDA, static_cast<c10::DeviceIndex>(device))));
    st.capacity_elems = alloc_elems;
    return reinterpret_cast<__nv_bfloat16*>(st.buf.data_ptr());
}

}  // namespace

at::Tensor moe_shared_mlp_small_t(
    const at::Tensor& x,
    const at::Tensor& gate_up_weight,
    const at::Tensor& gate_up_scale,
    const at::Tensor& down_weight,
    const at::Tensor& down_scale,
    double swiglu_limit,
    const c10::optional<at::Tensor>& out,
    bool out_fp32) {
    TORCH_CHECK(x.is_cuda(), "moe_shared_mlp_small_t: x must be a CUDA tensor");
    TORCH_CHECK(x.dim() == 2 && x.scalar_type() == at::kBFloat16,
                "moe_shared_mlp_small_t: x must be 2D [T, H] bfloat16");
    TORCH_CHECK(gate_up_weight.is_cuda() && down_weight.is_cuda(),
                "moe_shared_mlp_small_t: weights must be CUDA tensors");
    TORCH_CHECK(gate_up_scale.is_cuda() && down_scale.is_cuda(),
                "moe_shared_mlp_small_t: scales must be CUDA tensors");
    TORCH_CHECK(
        gate_up_weight.scalar_type() == at::kFloat8_e4m3fn || gate_up_weight.scalar_type() == at::kByte,
        "moe_shared_mlp_small_t: gate_up_weight must be float8_e4m3fn (or uint8 view)");
    TORCH_CHECK(
        down_weight.scalar_type() == at::kFloat8_e4m3fn || down_weight.scalar_type() == at::kByte,
        "moe_shared_mlp_small_t: down_weight must be float8_e4m3fn (or uint8 view)");

    const int64_t T = x.size(0);
    const int64_t H = x.size(1);
    TORCH_CHECK(H % 512 == 0, "moe_shared_mlp_small_t: hidden_size must be a multiple of 512");
    TORCH_CHECK(gate_up_weight.dim() == 2 && gate_up_weight.size(1) == H && gate_up_weight.size(0) % 64 == 0,
                "moe_shared_mlp_small_t: gate_up_weight must be [2*I, H] with I % 32 == 0");
    const int64_t I = gate_up_weight.size(0) / 2;
    TORCH_CHECK(I <= 4096, "moe_shared_mlp_small_t: intermediate_size must be <= 4096");
    TORCH_CHECK(down_weight.dim() == 2 && down_weight.size(0) == H && down_weight.size(1) == I,
                "moe_shared_mlp_small_t: down_weight must be [H, I]");
    const bool gu_pre = is_prealigned_k128_scale(gate_up_scale, 2 * I, H);
    const bool dn_pre = is_prealigned_k128_scale(down_scale, H, I);
    TORCH_CHECK(
        gu_pre == dn_pre,
        "moe_shared_mlp_small_t: gate_up_scale and down_scale must both be pre-aligned K=128 or both block-32");
    if (!gu_pre) {
        TORCH_CHECK(
            gate_up_scale.dim() == 2 && gate_up_scale.size(0) == (2 * I) / 32 && gate_up_scale.size(1) == H / 32,
            "moe_shared_mlp_small_t: gate_up_scale shape must be [2*I/32, H/32] or [H/128, 2*I/32]");
        TORCH_CHECK(
            down_scale.dim() == 2 && down_scale.size(0) == H / 32 && down_scale.size(1) == I / 32,
            "moe_shared_mlp_small_t: down_scale shape must be [H/32, I/32] or [ceil(I/128), H/32]");
    }

    const bool gu_e8m0 = is_e8m0_scale_dtype(gate_up_scale.scalar_type());
    const bool dn_e8m0 = is_e8m0_scale_dtype(down_scale.scalar_type());
    const bool gu_f32 = (gate_up_scale.scalar_type() == at::kFloat);
    const bool dn_f32 = (down_scale.scalar_type() == at::kFloat);
    TORCH_CHECK(
        (gu_e8m0 && dn_e8m0) || (gu_f32 && dn_f32),
        "moe_shared_mlp_small_t: gate_up_scale and down_scale must both be UE8M0 (float8_e8m0fnu/uint8) or float32");

    c10::cuda::CUDAGuard device_guard(x.device());

    at::Tensor dst;
    if (out.has_value() && out->defined()) {
        TORCH_CHECK(out->is_cuda() && out->is_contiguous(), "moe_shared_mlp_small_t: out must be contiguous CUDA");
        TORCH_CHECK(out->sizes() == x.sizes(), "moe_shared_mlp_small_t: out shape mismatch");
        TORCH_CHECK(
            out->scalar_type() == at::kBFloat16 || out->scalar_type() == at::kFloat,
            "moe_shared_mlp_small_t: out must be bfloat16 or float32");
        dst = *out;
    } else {
        dst = at::empty(x.sizes(), x.options().dtype(out_fp32 ? at::kFloat : at::kBFloat16));
    }

    if (T == 0) {
        return dst;
    }

    at::Tensor x_c = x.contiguous();
    at::Tensor w_gu_c = gate_up_weight.contiguous();
    at::Tensor s_gu_c = gate_up_scale.contiguous();
    at::Tensor w_dn_c = down_weight.contiguous();
    at::Tensor s_dn_c = down_scale.contiguous();

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x_c.get_device()).stream();
    const auto* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x_c.data_ptr());
    const auto* w_gu_ptr = reinterpret_cast<const std::uint8_t*>(w_gu_c.data_ptr());
    const auto* w_dn_ptr = reinterpret_cast<const std::uint8_t*>(w_dn_c.data_ptr());
    const bool dst_is_fp32 = (dst.scalar_type() == at::kFloat);
    const float limit = static_cast<float>(swiglu_limit);

    // Dispatch across T = 1..8192:
    // T == 1: register-cached scalar
    // T in 2..5 & I <= 384: low-SMEM scalar (avoids TMA/WGMMA SM lock against concurrent TP8 fp4_moe_low_lat!)
    // Otherwise (T >= 2): Tensor Core path (TMA L2::evict_first SMEM-MMA / ch4 / QGMMA)
    const bool use_tc = (T >= 2) && !(T <= 5 && I <= 384 && H == 5120);
    if (use_tc && (H % 128 == 0) && (I % 32 == 0)) {
        shared_tc::launch_shared_mlp_tc(
            x_ptr,
            w_gu_ptr,
            s_gu_c.data_ptr(),
            w_dn_ptr,
            s_dn_c.data_ptr(),
            dst.data_ptr(),
            gu_e8m0,
            gu_pre,
            dst_is_fp32,
            static_cast<int>(T),
            static_cast<int>(H),
            static_cast<int>(I),
            limit,
            x_c.get_device(),
            stream);
        return dst;
    }

    at::Tensor fallback_h;
    auto* h_ptr = get_shared_mlp_scratch(x_c.get_device(), T * I, stream, fallback_h);

    if (gu_e8m0) {
        dispatch_shared_mlp<std::uint8_t>(
            x_ptr, w_gu_ptr, reinterpret_cast<const std::uint8_t*>(s_gu_c.data_ptr()),
            w_dn_ptr, reinterpret_cast<const std::uint8_t*>(s_dn_c.data_ptr()),
            h_ptr, dst.data_ptr(), dst_is_fp32, false,
            static_cast<int>(T), static_cast<int>(H), static_cast<int>(I), limit, stream);
    } else {
        dispatch_shared_mlp<float>(
            x_ptr, w_gu_ptr, s_gu_c.data_ptr<float>(),
            w_dn_ptr, s_dn_c.data_ptr<float>(),
            h_ptr, dst.data_ptr(), dst_is_fp32, gu_pre,
            static_cast<int>(T), static_cast<int>(H), static_cast<int>(I), limit, stream);
    }

    return dst;
}

at::Tensor moe_shared_mlp_gate_up(
    const at::Tensor& x,
    const at::Tensor& gate_up_weight,
    const at::Tensor& gate_up_scale,
    double swiglu_limit) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.scalar_type() == at::kBFloat16,
                "moe_shared_mlp_gate_up: x must be 2D [T, H] CUDA bfloat16");
    TORCH_CHECK(gate_up_weight.is_cuda() && gate_up_scale.is_cuda(),
                "moe_shared_mlp_gate_up: weight/scale must be CUDA tensors");
    const int64_t T = x.size(0);
    const int64_t H = x.size(1);
    TORCH_CHECK(H % 512 == 0, "moe_shared_mlp_gate_up: hidden_size must be a multiple of 512");
    TORCH_CHECK(gate_up_weight.dim() == 2 && gate_up_weight.size(1) == H && gate_up_weight.size(0) % 64 == 0,
                "moe_shared_mlp_gate_up: gate_up_weight must be [2*I, H]");
    const int64_t I = gate_up_weight.size(0) / 2;
    const bool gu_e8m0 = is_e8m0_scale_dtype(gate_up_scale.scalar_type());
    const bool gu_f32 = (gate_up_scale.scalar_type() == at::kFloat);
    const bool gu_pre = is_prealigned_k128_scale(gate_up_scale, 2 * I, H);
    TORCH_CHECK(gu_e8m0 || gu_f32, "moe_shared_mlp_gate_up: invalid scale dtype");

    c10::cuda::CUDAGuard device_guard(x.device());
    at::Tensor h_out = at::empty({T, I}, x.options().dtype(at::kBFloat16));
    if (T == 0) return h_out;

    at::Tensor x_c = x.contiguous();
    at::Tensor w_gu_c = gate_up_weight.contiguous();
    at::Tensor s_gu_c = gate_up_scale.contiguous();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x_c.get_device()).stream();
    const auto* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x_c.data_ptr());
    const auto* w_gu_ptr = reinterpret_cast<const std::uint8_t*>(w_gu_c.data_ptr());
    auto* h_ptr = reinterpret_cast<__nv_bfloat16*>(h_out.data_ptr());
    const float limit = static_cast<float>(swiglu_limit);

    // 72-CTA SMEM-MMA for T = 2..64 (co-runs cleanly with 48-CTA Router+Prep in 1 wave: 72+48=120<=132 SMs!)
    if (T >= 2 && T <= 64 && H == 5120 && I <= 640 && (I % 32 == 0)) {
        shared_tc::launch_shared_mlp_gate_up_tc(
            x_ptr, w_gu_ptr, s_gu_c.data_ptr(), h_ptr, gu_e8m0, gu_pre,
            static_cast<int>(T), static_cast<int>(H), static_cast<int>(I),
            limit, x_c.get_device(), stream);
        return h_out;
    }

    if (H == 5120) {
        if (gu_e8m0) {
            const auto* s_ptr = reinterpret_cast<const std::uint8_t*>(s_gu_c.data_ptr());
            if (I <= 288) {
                launch_stage1_h5120<std::uint8_t, 2>(x_ptr, w_gu_ptr, s_ptr, h_ptr, static_cast<int>(T), static_cast<int>(I), limit, false, stream);
            } else {
                launch_stage1_h5120<std::uint8_t, 4>(x_ptr, w_gu_ptr, s_ptr, h_ptr, static_cast<int>(T), static_cast<int>(I), limit, false, stream);
            }
        } else {
            const auto* s_ptr = s_gu_c.data_ptr<float>();
            if (I <= 288) {
                launch_stage1_h5120<float, 2>(x_ptr, w_gu_ptr, s_ptr, h_ptr, static_cast<int>(T), static_cast<int>(I), limit, gu_pre, stream);
            } else {
                launch_stage1_h5120<float, 4>(x_ptr, w_gu_ptr, s_ptr, h_ptr, static_cast<int>(T), static_cast<int>(I), limit, gu_pre, stream);
            }
        }
        return h_out;
    }

    cudaLaunchConfig_t config{};
    config.gridDim = dim3(static_cast<unsigned>((I + 3) / 4));
    config.blockDim = dim3(4 * 2 * 32);
    config.stream = stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    config.attrs = &attr;
    config.numAttrs = 1;
    cudaError_t err = cudaSuccess;
    if (gu_e8m0) {
        err = cudaLaunchKernelEx(
            &config, shared_gate_up_swiglu_generic_kernel<std::uint8_t, 4, 2, 8>,
            x_ptr, w_gu_ptr, reinterpret_cast<const std::uint8_t*>(s_gu_c.data_ptr()),
            h_ptr, static_cast<int>(T), static_cast<int>(H), static_cast<int>(I), limit, false);
    } else {
        err = cudaLaunchKernelEx(
            &config, shared_gate_up_swiglu_generic_kernel<float, 4, 2, 8>,
            x_ptr, w_gu_ptr, s_gu_c.data_ptr<float>(),
            h_ptr, static_cast<int>(T), static_cast<int>(H), static_cast<int>(I), limit, gu_pre);
    }
    TORCH_CHECK(err == cudaSuccess, "moe_shared_mlp_gate_up launch failed: ", cudaGetErrorString(err));
    return h_out;
}

at::Tensor moe_shared_mlp_down_combine_slots(
    const at::Tensor& h_bf16,
    const at::Tensor& down_weight,
    const at::Tensor& down_scale,
    const at::Tensor& slots_fp32,
    const at::Tensor& topk_ids,
    const c10::optional<at::Tensor>& out,
    bool out_fp32,
    bool h_ready_prewait) {
    TORCH_CHECK(h_bf16.is_cuda() && h_bf16.dim() == 2 && h_bf16.scalar_type() == at::kBFloat16,
                "moe_shared_mlp_down_combine_slots: h_bf16 must be [T, I] CUDA bfloat16");
    TORCH_CHECK(down_weight.is_cuda() && down_scale.is_cuda(),
                "moe_shared_mlp_down_combine_slots: weight/scale must be CUDA tensors");
    TORCH_CHECK(slots_fp32.is_cuda() && slots_fp32.dim() == 2 && slots_fp32.scalar_type() == at::kFloat,
                "moe_shared_mlp_down_combine_slots: slots_fp32 must be [T*K, H] CUDA float32");
    TORCH_CHECK(topk_ids.is_cuda() && topk_ids.dim() == 2 && topk_ids.scalar_type() == at::kInt,
                "moe_shared_mlp_down_combine_slots: topk_ids must be [T, K] CUDA int32");

    const int64_t T = h_bf16.size(0);
    const int64_t I = h_bf16.size(1);
    const int64_t H = down_weight.size(0);
    const int64_t K = topk_ids.size(1);
    TORCH_CHECK(K == 6 || K == 3, "moe_shared_mlp_down_combine_slots: K must be 6 or 3");
    TORCH_CHECK(down_weight.dim() == 2 && down_weight.size(1) == I,
                "moe_shared_mlp_down_combine_slots: down_weight shape mismatch");
    TORCH_CHECK(slots_fp32.size(0) == T * K && slots_fp32.size(1) == H && topk_ids.size(0) == T,
                "moe_shared_mlp_down_combine_slots: slots/topk_ids shape mismatch");

    const bool dn_e8m0 = is_e8m0_scale_dtype(down_scale.scalar_type());
    const bool dn_f32 = (down_scale.scalar_type() == at::kFloat);
    const bool dn_pre = is_prealigned_k128_scale(down_scale, H, I);
    TORCH_CHECK(dn_e8m0 || dn_f32, "moe_shared_mlp_down_combine_slots: invalid scale dtype");

    c10::cuda::CUDAGuard device_guard(h_bf16.device());
    at::Tensor dst;
    if (out.has_value() && out->defined()) {
        TORCH_CHECK(out->is_cuda() && out->is_contiguous() && out->dim() == 2 &&
                        out->size(0) == T && out->size(1) == H,
                    "moe_shared_mlp_down_combine_slots: invalid out tensor");
        TORCH_CHECK(out->scalar_type() == at::kBFloat16 || out->scalar_type() == at::kFloat,
                    "moe_shared_mlp_down_combine_slots: out must be bfloat16 or float32");
        dst = *out;
    } else {
        dst = at::empty({T, H}, h_bf16.options().dtype(out_fp32 ? at::kFloat : at::kBFloat16));
    }
    if (T == 0) return dst;

    at::Tensor h_c = h_bf16.contiguous();
    at::Tensor w_dn_c = down_weight.contiguous();
    at::Tensor s_dn_c = down_scale.contiguous();
    at::Tensor sl_c = slots_fp32.contiguous();
    at::Tensor ti_c = topk_ids.contiguous();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(h_c.get_device()).stream();
    const bool dst_is_fp32 = (dst.scalar_type() == at::kFloat);

    if (T == 1 && H == 5120 && I <= 640 && (I % 32 == 0)) {
        const auto* h_ptr = reinterpret_cast<const __nv_bfloat16*>(h_c.data_ptr());
        const auto* w_ptr = reinterpret_cast<const std::uint8_t*>(w_dn_c.data_ptr());
        const float* sl_ptr = sl_c.data_ptr<float>();
        const std::int32_t* ti_ptr = ti_c.data_ptr<std::int32_t>();
        if (dn_e8m0) {
            const auto* s_ptr = reinterpret_cast<const std::uint8_t*>(s_dn_c.data_ptr());
            if (dst_is_fp32) {
                launch_stage2_128cta_combine_t1<std::uint8_t, float>(
                    h_ptr, w_ptr, s_ptr, sl_ptr, ti_ptr, dst.data_ptr<float>(),
                    static_cast<int>(H), static_cast<int>(I), static_cast<int>(K), h_ready_prewait, false, stream);
            } else {
                launch_stage2_128cta_combine_t1<std::uint8_t, __nv_bfloat16>(
                    h_ptr, w_ptr, s_ptr, sl_ptr, ti_ptr, reinterpret_cast<__nv_bfloat16*>(dst.data_ptr()),
                    static_cast<int>(H), static_cast<int>(I), static_cast<int>(K), h_ready_prewait, false, stream);
            }
        } else {
            const auto* s_ptr = s_dn_c.data_ptr<float>();
            if (dst_is_fp32) {
                launch_stage2_128cta_combine_t1<float, float>(
                    h_ptr, w_ptr, s_ptr, sl_ptr, ti_ptr, dst.data_ptr<float>(),
                    static_cast<int>(H), static_cast<int>(I), static_cast<int>(K), h_ready_prewait, dn_pre, stream);
            } else {
                launch_stage2_128cta_combine_t1<float, __nv_bfloat16>(
                    h_ptr, w_ptr, s_ptr, sl_ptr, ti_ptr, reinterpret_cast<__nv_bfloat16*>(dst.data_ptr()),
                    static_cast<int>(H), static_cast<int>(I), static_cast<int>(K), h_ready_prewait, dn_pre, stream);
            }
        }
        return dst;
    }

    if (T >= 2 && T <= 64 && H == 5120 && I <= 640 && (I % 32 == 0)) {
        shared_tc::launch_shared_mlp_down_combine_tc(
            reinterpret_cast<const __nv_bfloat16*>(h_c.data_ptr()),
            reinterpret_cast<const std::uint8_t*>(w_dn_c.data_ptr()),
            s_dn_c.data_ptr(),
            sl_c.data_ptr<float>(),
            ti_c.data_ptr<std::int32_t>(),
            dst.data_ptr(),
            dn_e8m0,
            dn_pre,
            dst_is_fp32,
            static_cast<int>(T),
            static_cast<int>(H),
            static_cast<int>(I),
            static_cast<int>(K),
            h_ready_prewait,
            h_c.get_device(),
            stream);
        return dst;
    }

    // Fallback for T > 64 or non-standard shapes: Stage 2 + moe_combine_slots
    at::Tensor sh_out = at::empty({T, H}, h_c.options().dtype(dst_is_fp32 ? at::kFloat : at::kBFloat16));
    if (dn_e8m0) {
        if (dst_is_fp32) {
            launch_stage2<std::uint8_t, float>(
                reinterpret_cast<const __nv_bfloat16*>(h_c.data_ptr()),
                reinterpret_cast<const std::uint8_t*>(w_dn_c.data_ptr()),
                reinterpret_cast<const std::uint8_t*>(s_dn_c.data_ptr()),
                sh_out.data_ptr<float>(), static_cast<int>(T), static_cast<int>(H), static_cast<int>(I), false, stream);
        } else {
            launch_stage2<std::uint8_t, __nv_bfloat16>(
                reinterpret_cast<const __nv_bfloat16*>(h_c.data_ptr()),
                reinterpret_cast<const std::uint8_t*>(w_dn_c.data_ptr()),
                reinterpret_cast<const std::uint8_t*>(s_dn_c.data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(sh_out.data_ptr()), static_cast<int>(T), static_cast<int>(H), static_cast<int>(I), false, stream);
        }
    } else {
        if (dst_is_fp32) {
            launch_stage2<float, float>(
                reinterpret_cast<const __nv_bfloat16*>(h_c.data_ptr()),
                reinterpret_cast<const std::uint8_t*>(w_dn_c.data_ptr()),
                s_dn_c.data_ptr<float>(),
                sh_out.data_ptr<float>(), static_cast<int>(T), static_cast<int>(H), static_cast<int>(I), dn_pre, stream);
        } else {
            launch_stage2<float, __nv_bfloat16>(
                reinterpret_cast<const __nv_bfloat16*>(h_c.data_ptr()),
                reinterpret_cast<const std::uint8_t*>(w_dn_c.data_ptr()),
                s_dn_c.data_ptr<float>(),
                reinterpret_cast<__nv_bfloat16*>(sh_out.data_ptr()), static_cast<int>(T), static_cast<int>(H), static_cast<int>(I), dn_pre, stream);
        }
    }
    return moe_combine_slots(sl_c, ti_c, sh_out, dst, dst_is_fp32);
}

}  // namespace keel_deepseek_v41
