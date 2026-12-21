#include "attn_proj_common.cuh"
#include "attn_proj_gemv.cuh"
#include "attn_proj_mma.cuh"
#include "attn_proj_ops.h"
#include "attn_proj_qgmma_skinny.cuh"
#include "attn_proj_qgmma_ws.cuh"
#include "attn_proj_wgmma.cuh"

#include <cstdint>
#include <tuple>

namespace keel_deepseek_v41::attn_proj {

namespace {

inline int align_up_int(int v, int a) {
    return ((v + a - 1) / a) * a;
}

// Static L2-resident buffers for MXFP8 activation staging & shared Stream-K partials.
inline constexpr int kStaticActMaxT = 512;
__device__ alignas(128) std::uint8_t g_k5_act_fp8[kStaticActMaxT * 5120];
__device__ alignas(128) std::uint32_t g_k5_act_scales[40 * kStaticActMaxT];
__device__ alignas(128) float g_attn_proj_sk_partials[kMaxStreamKCtas * 16384];
__device__ alignas(128) std::uint32_t g_attn_proj_sk_ready[kMaxStreamKCtas];

std::array<AttnProjScratchSlot, kMaxScratchDevices>& k5_act_pool() {
    static auto* pool = new std::array<AttnProjScratchSlot, kMaxScratchDevices>();
    return *pool;
}

std::array<StaticScratchOwner, kMaxScratchDevices>& k5_static_owners() {
    static auto* owners = new std::array<StaticScratchOwner, kMaxScratchDevices>();
    return *owners;
}

// static 10 MiB scratch for 1-pass 32x32 UE8M0 -> 32x128 weight alignment.
// Covers all DeepSeek-V4.1-Flash AttnProj shapes (K5: 8.75 MiB, WQB TP4: 10.0 MiB,
// WO_A TP4: 8.0 MiB, WO_B TP4: 10.0 MiB) with zero cudaMalloc (100% CG-safe).
inline constexpr std::size_t kStaticAlignedWBytes = 8192u * 1280u;
inline constexpr std::size_t kStaticAlignedScales = 32768u;
__device__ alignas(128) std::uint8_t g_e8m0_w_aligned[kStaticAlignedWBytes];
__device__ alignas(128) float g_e8m0_w_scales[kStaticAlignedScales];

// 1-pass 32x32 UE8M0 -> 32x128 FP32-scale aligned E4M3 weight kernel.
// Grid: (K / 128, N / 32), Block: 256 threads (each thread processes 16B = uint4).
// 100% coalesced 128B transactions, zero SMEM, zero __syncthreads().
__global__ void __launch_bounds__(256) align_e8m0_w_k128_kernel(
    const std::uint8_t* __restrict__ w_in,
    ScaleDesc sd_in,
    std::uint8_t* __restrict__ w_out,
    float* __restrict__ sc_out,
    int K) {
    const int c = static_cast<int>(blockIdx.x);       // 0 .. K/128 - 1
    const int n_blk = static_cast<int>(blockIdx.y);   // 0 .. N/32 - 1
    const int tid = static_cast<int>(threadIdx.x);
    const int row_in_blk = tid >> 3;                  // 0 .. 31
    const int col16 = tid & 7;                        // 0 .. 7 (16B chunks)
    const int sub = col16 >> 1;                       // 0 .. 3 (32-elem K sub-block)

    const int n_row_scale = (n_blk << 5) >> sd_in.bn_shift;
    int emax = 0;
    int d = 0;
    if (sd_in.bk_shift == 5) {
        const std::uint8_t* s_ptr =
            static_cast<const std::uint8_t*>(sd_in.ptr) +
            static_cast<std::int64_t>(n_row_scale) * sd_in.stride_n + (c << 2);
        const int e0 = static_cast<int>(__ldg(s_ptr + 0));
        const int e1 = static_cast<int>(__ldg(s_ptr + 1));
        const int e2 = static_cast<int>(__ldg(s_ptr + 2));
        const int e3 = static_cast<int>(__ldg(s_ptr + 3));
        const int e01 = (e0 > e1) ? e0 : e1;
        const int e23 = (e2 > e3) ? e2 : e3;
        emax = (e01 > e23) ? e01 : e23;
        const int e_sub = (sub == 0) ? e0 : ((sub == 1) ? e1 : ((sub == 2) ? e2 : e3));
        d = emax - e_sub;
    } else {
        const std::uint8_t* s_ptr =
            static_cast<const std::uint8_t*>(sd_in.ptr) +
            static_cast<std::int64_t>(n_row_scale) * sd_in.stride_n + c;
        emax = static_cast<int>(__ldg(s_ptr));
        d = 0;
    }

    const std::int64_t g_row = static_cast<std::int64_t>((n_blk << 5) + row_in_blk);
    const std::int64_t byte_off = g_row * K + (c << 7) + (col16 << 4);
    uint4 v = __ldg(reinterpret_cast<const uint4*>(w_in + byte_off));
    if (d != 0) {
        if (d >= 25) {
            v = make_uint4(0u, 0u, 0u, 0u);
        } else {
            const std::uint32_t hm = make_fp16x2_pow2_neg(d);
            v.x = rescale_e4m3x4_pow2(v.x, hm);
            v.y = rescale_e4m3x4_pow2(v.y, hm);
            v.z = rescale_e4m3x4_pow2(v.z, hm);
            v.w = rescale_e4m3x4_pow2(v.w, hm);
        }
    }
    *reinterpret_cast<uint4*>(w_out + byte_off) = v;

    if (tid == 0) {
        const int n_blks = static_cast<int>(gridDim.y);
        sc_out[static_cast<std::int64_t>(c) * n_blks + n_blk] =
            decode_e8m0(static_cast<std::uint8_t>(emax));
    }
}

// General load-time static pre-alignment kernel supporting arbitrary N%32==0, K%32==0
// (including partial K%128!=0 tail blocks such as SharedMLP down_proj K=576, 288).
// Output: w_out [N, K] float8_e4m3fn, sc_out [ceil(K/128), N/32] float32.
template <bool IS_E8M0>
__global__ void __launch_bounds__(256) prealign_w_k128_general_kernel(
    const std::uint8_t* __restrict__ w_in,
    const void* __restrict__ s_in,
    int s_stride_n,
    int bn_shift,
    std::uint8_t* __restrict__ w_out,
    float* __restrict__ sc_out,
    int K,
    int k_blk32) {
    const int c = static_cast<int>(blockIdx.x);       // 0 .. ceil(K/128) - 1
    const int n_blk = static_cast<int>(blockIdx.y);   // 0 .. N/32 - 1
    const int tid = static_cast<int>(threadIdx.x);
    const int row_in_blk = tid >> 3;                  // 0 .. 31
    const int col16 = tid & 7;                        // 0 .. 7 (16B chunks)
    const int sub = col16 >> 1;                       // 0 .. 3 (32-elem K sub-block)
    const int kb0 = c << 2;
    const int rem_sub = (k_blk32 - kb0 < 4) ? (k_blk32 - kb0) : 4;
    const int n_row_scale = (n_blk << 5) >> bn_shift;

    if constexpr (IS_E8M0) {
        const std::uint8_t* s_ptr =
            static_cast<const std::uint8_t*>(s_in) +
            static_cast<std::int64_t>(n_row_scale) * s_stride_n + kb0;
        const int e0 = static_cast<int>(__ldg(s_ptr + 0));
        const int e1 = (rem_sub > 1) ? static_cast<int>(__ldg(s_ptr + 1)) : 0;
        const int e2 = (rem_sub > 2) ? static_cast<int>(__ldg(s_ptr + 2)) : 0;
        const int e3 = (rem_sub > 3) ? static_cast<int>(__ldg(s_ptr + 3)) : 0;
        const int e01 = (e0 > e1) ? e0 : e1;
        const int e23 = (e2 > e3) ? e2 : e3;
        const int emax = (e01 > e23) ? e01 : e23;

        if (sub < rem_sub) {
            const int e_sub = (sub == 0) ? e0 : ((sub == 1) ? e1 : ((sub == 2) ? e2 : e3));
            const int d = emax - e_sub;
            const std::int64_t g_row = static_cast<std::int64_t>((n_blk << 5) + row_in_blk);
            const std::int64_t byte_off = g_row * K + (c << 7) + (col16 << 4);
            uint4 v = __ldg(reinterpret_cast<const uint4*>(w_in + byte_off));
            if (d != 0) {
                if (d >= 25) {
                    v = make_uint4(0u, 0u, 0u, 0u);
                } else {
                    const std::uint32_t hm = make_fp16x2_pow2_neg(d);
                    v.x = rescale_e4m3x4_pow2(v.x, hm);
                    v.y = rescale_e4m3x4_pow2(v.y, hm);
                    v.z = rescale_e4m3x4_pow2(v.z, hm);
                    v.w = rescale_e4m3x4_pow2(v.w, hm);
                }
            }
            *reinterpret_cast<uint4*>(w_out + byte_off) = v;
        }
        if (tid == 0) {
            const int n_blks = static_cast<int>(gridDim.y);
            sc_out[static_cast<std::int64_t>(c) * n_blks + n_blk] =
                decode_e8m0(static_cast<std::uint8_t>(emax));
        }
    } else {
        const float* s_ptr =
            static_cast<const float*>(s_in) +
            static_cast<std::int64_t>(n_row_scale) * s_stride_n + kb0;
        const float s0 = __ldg(s_ptr + 0);
        const float s1 = (rem_sub > 1) ? __ldg(s_ptr + 1) : 0.0f;
        const float s2 = (rem_sub > 2) ? __ldg(s_ptr + 2) : 0.0f;
        const float s3 = (rem_sub > 3) ? __ldg(s_ptr + 3) : 0.0f;
        const float smax = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));

        if (sub < rem_sub) {
            const float s_sub = (sub == 0) ? s0 : ((sub == 1) ? s1 : ((sub == 2) ? s2 : s3));
            const std::int64_t g_row = static_cast<std::int64_t>((n_blk << 5) + row_in_blk);
            const std::int64_t byte_off = g_row * K + (c << 7) + (col16 << 4);
            uint4 v = __ldg(reinterpret_cast<const uint4*>(w_in + byte_off));
            if (smax > 0.0f && s_sub != smax) {
                const float ratio = s_sub / smax;
                auto scale_u32 = [&](std::uint32_t w4) -> std::uint32_t {
                    const float2 lo = cvt_e4m3x2_to_f32x2(static_cast<std::uint16_t>(w4));
                    const float2 hi = cvt_e4m3x2_to_f32x2(static_cast<std::uint16_t>(w4 >> 16));
                    return cvt_f32x4_to_e4m3x4(lo.x * ratio, lo.y * ratio, hi.x * ratio, hi.y * ratio);
                };
                v.x = scale_u32(v.x);
                v.y = scale_u32(v.y);
                v.z = scale_u32(v.z);
                v.w = scale_u32(v.w);
            }
            *reinterpret_cast<uint4*>(w_out + byte_off) = v;
        }
        if (tid == 0) {
            const int n_blks = static_cast<int>(gridDim.y);
            sc_out[static_cast<std::int64_t>(c) * n_blks + n_blk] = smax;
        }
    }
}

// Parallel PDL dual RMSNorm kernel for K5: grid = (T or T_aligned, 2), 128 threads/CTA.
// When QUANT_QR_BLK128 == true, fuses 1x128 FP32-scale E4M3 quantization of seg==0 (qr)
// directly in registers (each half-warp = 16 lanes x 8 elems = 128 elems, zero extra SMEM/reads!).
template <bool QUANT_QR_BLK128 = false>
__global__ void __launch_bounds__(128) k5_dual_rmsnorm_pdl_kernel(
    std::uint16_t* __restrict__ qr_out,
    std::uint16_t* __restrict__ kv_out,
    const std::uint16_t* __restrict__ q_norm_w,
    const std::uint16_t* __restrict__ kv_norm_w,
    int T,
    int q_dim,
    int kv_dim,
    float rms_eps,
    std::uint8_t* __restrict__ qr_fp8_out = nullptr,
    std::uint32_t* __restrict__ qr_sc_out = nullptr,
    int T_aligned = 0) {
    const int tok = blockIdx.x;
    const int seg = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    if constexpr (QUANT_QR_BLK128) {
        if (tok >= T) {
            if (seg == 0 && tok < T_aligned && tid < (q_dim >> 7)) {
                qr_sc_out[static_cast<std::int64_t>(tid) * T_aligned + tok] = 0u;
            }
            pdl_trigger();
            return;
        }
    }

    std::uint16_t* row_ptr = (seg == 0)
        ? (qr_out + static_cast<std::int64_t>(tok) * q_dim)
        : (kv_out + static_cast<std::int64_t>(tok) * kv_dim);
    const std::uint16_t* w_ptr = (seg == 0) ? q_norm_w : kv_norm_w;
    const int dim = (seg == 0) ? q_dim : kv_dim;
    const int vec_cols = dim >> 3;

    uint4 w_reg[2];
    if (tid < vec_cols) {
        w_reg[0] = __ldg(reinterpret_cast<const uint4*>(w_ptr + tid * 8));
    }
    if (tid + 128 < vec_cols) {
        w_reg[1] = __ldg(reinterpret_cast<const uint4*>(w_ptr + (tid + 128) * 8));
    }

    pdl_wait();
    pdl_trigger();

    uint4 x_reg[2];
    float sq = 0.0f;
    if (tid < vec_cols) {
        x_reg[0] = ld_global_u4_coherent(row_ptr + tid * 8);
        const std::uint32_t xw[4] = {x_reg[0].x, x_reg[0].y, x_reg[0].z, x_reg[0].w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float a = bf16_low_to_f32(xw[i]);
            const float b = bf16_high_to_f32(xw[i]);
            sq = fmaf(a, a, sq);
            sq = fmaf(b, b, sq);
        }
    }
    if (tid + 128 < vec_cols) {
        x_reg[1] = ld_global_u4_coherent(row_ptr + (tid + 128) * 8);
        const std::uint32_t xw[4] = {x_reg[1].x, x_reg[1].y, x_reg[1].z, x_reg[1].w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float a = bf16_low_to_f32(xw[i]);
            const float b = bf16_high_to_f32(xw[i]);
            sq = fmaf(a, a, sq);
            sq = fmaf(b, b, sq);
        }
    }

#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, off);
    }
    __shared__ float smem_sq[4];
    if (lane_id == 0) {
        smem_sq[warp_id] = sq;
    }
    __syncthreads();

    const float total_sq = (smem_sq[0] + smem_sq[1]) + (smem_sq[2] + smem_sq[3]);
    const float rrms = rsqrtf(total_sq / static_cast<float>(dim) + rms_eps);
    const unsigned hw_mask = (lane_id & 16) ? 0xffff0000u : 0x0000ffffu;
    const int hw_lane = lane_id & 15;

    auto apply_and_store = [&](int vc, uint4 xv, uint4 wv) {
        const std::uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
        const std::uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
        float v[8];
        std::uint32_t ow[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float a = (bf16_low_to_f32(xw[i]) * rrms) * bf16_low_to_f32(ww[i]);
            const float b = (bf16_high_to_f32(xw[i]) * rrms) * bf16_high_to_f32(ww[i]);
            ow[i] = f32x2_to_bf16x2_bits(a, b);
            if constexpr (QUANT_QR_BLK128) {
                v[2 * i] = bf16_low_to_f32(ow[i]);
                v[2 * i + 1] = bf16_high_to_f32(ow[i]);
            }
        }
        *reinterpret_cast<uint4*>(row_ptr + vc * 8) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        if constexpr (QUANT_QR_BLK128) {
            if (seg == 0) {
                float amax = fmaxf(
                    fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                    fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
                amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 8));
                amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 4));
                amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 2));
                amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 1));
                const float scale = fmaxf(amax, 1e-10f) * (1.0f / 448.0f);
                const float inv_scale = __fdividef(1.0f, scale);
                uint2 packed_fp8;
                packed_fp8.x = cvt_f32x4_to_e4m3x4(
                    v[0] * inv_scale, v[1] * inv_scale, v[2] * inv_scale, v[3] * inv_scale);
                packed_fp8.y = cvt_f32x4_to_e4m3x4(
                    v[4] * inv_scale, v[5] * inv_scale, v[6] * inv_scale, v[7] * inv_scale);
                *reinterpret_cast<uint2*>(
                    qr_fp8_out + static_cast<std::int64_t>(tok) * q_dim + vc * 8) = packed_fp8;
                if (hw_lane == 0) {
                    const int chunk = vc >> 4;
                    qr_sc_out[static_cast<std::int64_t>(chunk) * T_aligned + tok] =
                        __float_as_uint(scale);
                }
            }
        }
    };

    if (tid < vec_cols) {
        apply_and_store(tid, x_reg[0], w_reg[0]);
    }
    if (tid + 128 < vec_cols) {
        apply_and_store(tid + 128, x_reg[1], w_reg[1]);
    }
}

// Standalone PDL dual RMSNorm reading contiguous [T, q_dim + kv_dim] BF16 and
// writing contiguous qr_out [T, q_dim] and kv_out [T, kv_dim] in one launch.
__global__ void __launch_bounds__(128) dual_rmsnorm_split_pdl_kernel(
    const std::uint16_t* __restrict__ qr_kv_in,
    std::int64_t in_row_stride,
    std::uint16_t* __restrict__ qr_out,
    std::uint16_t* __restrict__ kv_out,
    const std::uint16_t* __restrict__ q_norm_w,
    const std::uint16_t* __restrict__ kv_norm_w,
    int q_dim,
    int kv_dim,
    float rms_eps) {
    const int tok = blockIdx.x;
    const int seg = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    const std::uint16_t* in_ptr = qr_kv_in + static_cast<std::int64_t>(tok) * in_row_stride + (seg == 0 ? 0 : q_dim);
    std::uint16_t* out_ptr = (seg == 0)
        ? (qr_out + static_cast<std::int64_t>(tok) * q_dim)
        : (kv_out + static_cast<std::int64_t>(tok) * kv_dim);
    const std::uint16_t* w_ptr = (seg == 0) ? q_norm_w : kv_norm_w;
    const int dim = (seg == 0) ? q_dim : kv_dim;
    const int vec_cols = dim >> 3;

    uint4 w_reg[2];
    if (tid < vec_cols) {
        w_reg[0] = __ldg(reinterpret_cast<const uint4*>(w_ptr + tid * 8));
    }
    if (tid + 128 < vec_cols) {
        w_reg[1] = __ldg(reinterpret_cast<const uint4*>(w_ptr + (tid + 128) * 8));
    }

    pdl_wait();
    pdl_trigger();

    uint4 x_reg[2];
    float sq = 0.0f;
    if (tid < vec_cols) {
        x_reg[0] = ld_global_u4_coherent(in_ptr + tid * 8);
        const std::uint32_t xw[4] = {x_reg[0].x, x_reg[0].y, x_reg[0].z, x_reg[0].w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float a = bf16_low_to_f32(xw[i]);
            const float b = bf16_high_to_f32(xw[i]);
            sq = fmaf(a, a, sq);
            sq = fmaf(b, b, sq);
        }
    }
    if (tid + 128 < vec_cols) {
        x_reg[1] = ld_global_u4_coherent(in_ptr + (tid + 128) * 8);
        const std::uint32_t xw[4] = {x_reg[1].x, x_reg[1].y, x_reg[1].z, x_reg[1].w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float a = bf16_low_to_f32(xw[i]);
            const float b = bf16_high_to_f32(xw[i]);
            sq = fmaf(a, a, sq);
            sq = fmaf(b, b, sq);
        }
    }

#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, off);
    }
    __shared__ float smem_sq[4];
    if (lane_id == 0) {
        smem_sq[warp_id] = sq;
    }
    __syncthreads();

    const float total_sq = (smem_sq[0] + smem_sq[1]) + (smem_sq[2] + smem_sq[3]);
    const float rrms = rsqrtf(total_sq / static_cast<float>(dim) + rms_eps);

    auto apply_and_store = [&](int vc, uint4 xv, uint4 wv) {
        const std::uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
        const std::uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
        std::uint32_t ow[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            ow[i] = f32x2_to_bf16x2_bits(
                (bf16_low_to_f32(xw[i]) * rrms) * bf16_low_to_f32(ww[i]),
                (bf16_high_to_f32(xw[i]) * rrms) * bf16_high_to_f32(ww[i]));
        }
        *reinterpret_cast<uint4*>(out_ptr + vc * 8) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    };

    if (tid < vec_cols) {
        apply_and_store(tid, x_reg[0], w_reg[0]);
    }
    if (tid + 128 < vec_cols) {
        apply_and_store(tid + 128, x_reg[1], w_reg[1]);
    }
}

// High-T warp-per-token PDL DualRMSNorm kernel (zero __syncthreads(), zero SMEM, 8 tokens/CTA).
// Specialized for dim in {512, 1280} (or any multiple of 256 <= 2048 via MAX_VECS).
// When QUANT_QR_BLK128 == true, fuses 1x128 FP32-scale E4M3 quantization of seg==0 (qr)
// directly in registers (each half-warp = 16 lanes x 8 elems = 128 elems, zero extra reads!).
template <int VECS_PER_LANE, bool SPLIT_INPUT, bool QUANT_QR_BLK128 = false>
__global__ void __launch_bounds__(256) dual_rmsnorm_warp_pdl_kernel(
    const std::uint16_t* __restrict__ in_base,
    std::int64_t in_row_stride,
    std::uint16_t* __restrict__ qr_out,
    std::uint16_t* __restrict__ kv_out,
    const std::uint16_t* __restrict__ q_norm_w,
    const std::uint16_t* __restrict__ kv_norm_w,
    int T,
    int q_dim,
    int kv_dim,
    float rms_eps,
    std::uint8_t* __restrict__ qr_fp8_out = nullptr,
    std::uint32_t* __restrict__ qr_sc_out = nullptr,
    int T_aligned = 0) {
    const int warp_id = threadIdx.x >> 5;  // 0..7 -> 8 tokens/CTA
    const int lane = threadIdx.x & 31;
    const int tok = static_cast<int>(blockIdx.x) * 8 + warp_id;
    const int seg = static_cast<int>(blockIdx.y);

    const std::uint16_t* w_ptr = (seg == 0) ? q_norm_w : kv_norm_w;
    const int dim = (seg == 0) ? q_dim : kv_dim;
    const int vec_cols = dim >> 3;  // uint4 count

    uint4 w_reg[VECS_PER_LANE];
#pragma unroll
    for (int k = 0; k < VECS_PER_LANE; ++k) {
        const int vc = lane + k * 32;
        if (vc < vec_cols) {
            w_reg[k] = __ldg(reinterpret_cast<const uint4*>(w_ptr + vc * 8));
        }
    }

    pdl_wait();
    pdl_trigger();

    if (tok >= T) {
        if constexpr (QUANT_QR_BLK128) {
            if (seg == 0 && tok < T_aligned && lane < (q_dim >> 7)) {
                qr_sc_out[static_cast<std::int64_t>(lane) * T_aligned + tok] = 0u;
            }
        }
        return;
    }

    std::uint16_t* out_ptr = (seg == 0)
        ? (qr_out + static_cast<std::int64_t>(tok) * q_dim)
        : (kv_out + static_cast<std::int64_t>(tok) * kv_dim);
    const std::uint16_t* src_ptr = SPLIT_INPUT
        ? (in_base + static_cast<std::int64_t>(tok) * in_row_stride + (seg == 0 ? 0 : q_dim))
        : out_ptr;

    uint4 x_reg[VECS_PER_LANE];
    float sq = 0.0f;
#pragma unroll
    for (int k = 0; k < VECS_PER_LANE; ++k) {
        const int vc = lane + k * 32;
        if (vc < vec_cols) {
            x_reg[k] = ld_global_u4_coherent(src_ptr + vc * 8);
            const std::uint32_t xw[4] = {x_reg[k].x, x_reg[k].y, x_reg[k].z, x_reg[k].w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float a = bf16_low_to_f32(xw[i]);
                const float b = bf16_high_to_f32(xw[i]);
                sq = fmaf(a, a, sq);
                sq = fmaf(b, b, sq);
            }
        }
    }

#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, off);
    }
    const float rrms = rsqrtf(sq / static_cast<float>(dim) + rms_eps);
    const unsigned hw_mask = (lane & 16) ? 0xffff0000u : 0x0000ffffu;
    const int hw_lane = lane & 15;

#pragma unroll
    for (int k = 0; k < VECS_PER_LANE; ++k) {
        const int vc = lane + k * 32;
        if (vc < vec_cols) {
            const std::uint32_t xw[4] = {x_reg[k].x, x_reg[k].y, x_reg[k].z, x_reg[k].w};
            const std::uint32_t ww[4] = {w_reg[k].x, w_reg[k].y, w_reg[k].z, w_reg[k].w};
            float v[8];
            std::uint32_t ow[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float a = (bf16_low_to_f32(xw[i]) * rrms) * bf16_low_to_f32(ww[i]);
                const float b = (bf16_high_to_f32(xw[i]) * rrms) * bf16_high_to_f32(ww[i]);
                ow[i] = f32x2_to_bf16x2_bits(a, b);
                if constexpr (QUANT_QR_BLK128) {
                    v[2 * i] = bf16_low_to_f32(ow[i]);
                    v[2 * i + 1] = bf16_high_to_f32(ow[i]);
                }
            }
            *reinterpret_cast<uint4*>(out_ptr + vc * 8) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
            if constexpr (QUANT_QR_BLK128) {
                if (seg == 0) {
                    float amax = fmaxf(
                        fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                        fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
                    amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 8));
                    amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 4));
                    amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 2));
                    amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 1));
                    const float scale = fmaxf(amax, 1e-10f) * (1.0f / 448.0f);
                    const float inv_scale = __fdividef(1.0f, scale);
                    uint2 packed_fp8;
                    packed_fp8.x = cvt_f32x4_to_e4m3x4(
                        v[0] * inv_scale, v[1] * inv_scale, v[2] * inv_scale, v[3] * inv_scale);
                    packed_fp8.y = cvt_f32x4_to_e4m3x4(
                        v[4] * inv_scale, v[5] * inv_scale, v[6] * inv_scale, v[7] * inv_scale);
                    *reinterpret_cast<uint2*>(
                        qr_fp8_out + static_cast<std::int64_t>(tok) * q_dim + vc * 8) = packed_fp8;
                    if (hw_lane == 0) {
                        const int chunk = vc >> 4;
                        qr_sc_out[static_cast<std::int64_t>(chunk) * T_aligned + tok] =
                            __float_as_uint(scale);
                    }
                }
            }
        }
    }
}

template <int T_PAD, int CHUNKS, bool IS_E8M0, int SPLIT_K, int K5_MODE, bool USE_CLUSTER = false>
void launch_k5_wgmma_inst(
    const CUtensorMap& wmap,
    const std::uint16_t* x_ptr,
    const ScaleDesc& sd,
    const ScratchPtrs& scratch,
    std::uint16_t* qr_out,
    std::uint16_t* kv_out,
    const std::uint16_t* q_norm_w,
    const std::uint16_t* kv_norm_w,
    int T,
    int N,
    int K,
    int q_dim,
    float rms_eps,
    cudaStream_t stream) {
    constexpr std::size_t kWorkBytes =
        static_cast<std::size_t>(CHUNKS) * 64u * 128u +
        static_cast<std::size_t>(CHUNKS) * 2u * T_PAD * 128u;
    constexpr int kOutSlots = (USE_CLUSTER && SPLIT_K > 4) ? SPLIT_K : 4;
    constexpr std::size_t kOutBytes =
        static_cast<std::size_t>(kOutSlots) * static_cast<std::size_t>(T_PAD) * 64u * sizeof(float);
    constexpr std::size_t kSmemBytes = (kWorkBytes > kOutBytes) ? kWorkBytes : kOutBytes;
    constexpr int kClusterX = USE_CLUSTER ? SPLIT_K : 1;
    const dim3 grid(USE_CLUSTER ? ((N / 64) * SPLIT_K) : (N / 64), USE_CLUSTER ? 1 : SPLIT_K, 1);
    const dim3 block(512, 1, 1);
    constexpr bool kUsePdl = (K5_MODE == 1 || K5_MODE == 2);
    auto* fn = attn_proj_wgmma_4wg_kernel<
        T_PAD, CHUNKS, IS_E8M0, SPLIT_K, false, K5_MODE, false, kUsePdl, kUsePdl, false, USE_CLUSTER>;
    static bool configured = false;
    configure_max_smem_once(fn, kSmemBytes, stream, configured);
    launch_sm90_kernel(
        fn, grid, block, kSmemBytes, stream, kClusterX, kUsePdl,
        wmap, x_ptr, sd, scratch, qr_out, kv_out, q_norm_w, kv_norm_w,
        T, N, K, K, N, q_dim, rms_eps,
        static_cast<const void*>(nullptr), false, RopeCacheArg{}, 0, 0);
}

template <int T_PAD, int CHUNKS, int CLUSTER_K, bool IS_E8M0, bool BLOCK_N_GE_32>
void launch_k5_inquant_inst(
    const CUtensorMap& wmap,
    const std::uint16_t* x_ptr,
    const ScaleDesc& sd,
    std::uint16_t* qr_out,
    std::uint16_t* kv_out,
    int T,
    int N,
    int K,
    int q_dim,
    cudaStream_t stream) {
    constexpr std::size_t kWScalesBytes = static_cast<std::size_t>(BLOCK_N_GE_32 ? 2 : 64) * CHUNKS * 16u;
    constexpr std::size_t kSmemBytes =
        static_cast<std::size_t>(CHUNKS) * (64u * 128u + T_PAD * 128u) +
        static_cast<std::size_t>(CHUNKS) * T_PAD * 4u +
        kWScalesBytes +
        static_cast<std::size_t>(T_PAD) * 64u * 4u + 2048u;
    const int n_tiles = N / 64;
    const dim3 grid(n_tiles * CLUSTER_K, 1, 1);
    const dim3 block(128, 1, 1);
    auto* fn = attn_proj_qgmma_inquant_kernel<
        T_PAD, CHUNKS, CLUSTER_K, IS_E8M0, BLOCK_N_GE_32, false, 2, true, true>;
    static bool configured = false;
    configure_max_smem_once(fn, kSmemBytes, stream, configured);
    launch_sm90_kernel(
        fn, grid, block, kSmemBytes, stream, CLUSTER_K, true,
        wmap, x_ptr, sd, qr_out, kv_out, nullptr, false, nullptr,
        T, T_PAD, N, K, K, N, q_dim, 0, 0,
        static_cast<const std::uint16_t*>(nullptr), static_cast<const std::uint16_t*>(nullptr),
        static_cast<float*>(nullptr), static_cast<std::uint32_t*>(nullptr), 0.0f);
}

template <int T_PAD, int CHUNKS, int STAGES, int CLUSTER_K, bool IS_E8M0, bool BLOCK_N_GE_32>
void launch_k5_skinny_inst(
    const CUtensorMap& wmap,
    const CUtensorMap& amap,
    const std::uint32_t* a_scales,
    const ScaleDesc& sd,
    std::uint16_t* qr_out,
    std::uint16_t* kv_out,
    int T,
    int T_aligned,
    int N,
    int K,
    int q_dim,
    cudaStream_t stream) {
    constexpr std::size_t kWScalesBytes = static_cast<std::size_t>(BLOCK_N_GE_32 ? 2 : 64) * CHUNKS * 16u;
    constexpr std::size_t kSmemBytes =
        static_cast<std::size_t>(STAGES) * (64u * 128u + T_PAD * 128u) +
        static_cast<std::size_t>(CHUNKS) * T_PAD * 4u +
        kWScalesBytes +
        static_cast<std::size_t>(T_PAD) * 64u * 4u + 2048u;
    const int n_tiles = N / 64;
    const int m_tiles = (T + T_PAD - 1) / T_PAD;
    const dim3 grid(n_tiles * CLUSTER_K, m_tiles, 1);
    const dim3 block(128, 1, 1);
    auto* fn = attn_proj_qgmma_skinny_kernel<
        T_PAD, CHUNKS, STAGES, CLUSTER_K, IS_E8M0, BLOCK_N_GE_32, false, 2, true, true>;
    static bool configured = false;
    configure_max_smem_once(fn, kSmemBytes, stream, configured);
    launch_sm90_kernel(
        fn, grid, block, kSmemBytes, stream, CLUSTER_K, true,
        wmap, amap, a_scales, sd, qr_out, kv_out, nullptr, false, nullptr,
        T, T_aligned, N, K, N, q_dim, 0, 0);
}

template <
    int BM,
    int BN,
    int STAGES,
    bool IS_E8M0,
    bool BLOCK_N_GE_32,
    bool ACT_BLK128 = false,
    bool SINGLE_WG_128 = false,
    bool STREAM_K = false,
    bool CLUSTER_MCAST_A = false>
void launch_k5_ws_inst(
    const CUtensorMap& amap,
    const CUtensorMap& bmap,
    const std::uint32_t* a_scales,
    const ScaleDesc& sd,
    std::uint16_t* qr_out,
    std::uint16_t* kv_out,
    int T,
    int T_aligned,
    int N,
    int K,
    int q_dim,
    cudaStream_t stream) {
    constexpr int kNumConsWgs =
        SINGLE_WG_128 ? 1 : ((BM == 128 || BN == 128 || BN == 256) ? 2 : 1);
    constexpr int kClusterX = CLUSTER_MCAST_A ? 2 : 1;
    constexpr std::size_t kSmemBytes =
        qgmma_ws_smem_bytes<BM, BN, STAGES, 2, ACT_BLK128, SINGLE_WG_128>();
    const int m_tiles = (T + BM - 1) / BM;
    const int n_tiles = N / BN;
    const int eff_units = m_tiles * (n_tiles / kClusterX);
    const int k_chunks = K >> 7;
    const dim3 block((1 + kNumConsWgs) * 128, 1, 1);
    if constexpr (STREAM_K) {
        auto* fn = attn_proj_qgmma_ws_sk_kernel<
            BM, BN, STAGES, IS_E8M0, BLOCK_N_GE_32, false, 2, true, true, ACT_BLK128, false, SINGLE_WG_128, CLUSTER_MCAST_A>;
        static bool configured = false;
        configure_max_smem_once(fn, kSmemBytes, stream, configured);
        float* sk_partials = nullptr;
        std::uint32_t* sk_ready = nullptr;
        at::Tensor sk_partials_owner, sk_ready_owner;
        get_attn_proj_sk_scratch(stream, &sk_partials, &sk_ready, sk_partials_owner, sk_ready_owner);
        static int max_res = 0;
        const int res_clusters = cached_max_resident_clusters(fn, block.x, kSmemBytes, kClusterX, max_res);
        const int max_sk_clusters = kMaxStreamKCtas / kClusterX;
        const int eff_cap = (res_clusters < max_sk_clusters) ? res_clusters : max_sk_clusters;
        const int total_work = eff_units * k_chunks;
        int num_ctas = ((total_work < eff_cap) ? total_work : eff_cap) * kClusterX;
        // Snap K5 64x64 Stream-K grids to 112 CTAs (exact 4-way split for 28 tiles at T<=64,
        // exact 2-way split for 56 tiles at T=65..128) so tiles split evenly with zero boundary
        // partials and leave SM headroom for concurrent side streams.
        if constexpr (!CLUSTER_MCAST_A) {
            if ((eff_units == 28 || eff_units == 56) && k_chunks == 40 && num_ctas > 112) {
                num_ctas = 112;
            }
        }
        launch_sm90_kernel(
            fn, dim3(num_ctas, 1, 1), block, kSmemBytes, stream, kClusterX, true,
            amap, bmap, a_scales, sd, qr_out, kv_out, nullptr, false, nullptr,
            T, T_aligned, N, K, N, q_dim, 0, 0, sk_partials, sk_ready);
    } else {
        auto* fn = attn_proj_qgmma_ws_kernel<
            BM, BN, STAGES, IS_E8M0, BLOCK_N_GE_32, false, 2, true, true, ACT_BLK128, false, SINGLE_WG_128, CLUSTER_MCAST_A>;
        static bool configured = false;
        configure_max_smem_once(fn, kSmemBytes, stream, configured);
        int eff_cap = 0;
        if constexpr (CLUSTER_MCAST_A) {
            static int max_res = 0;
            eff_cap = cached_max_resident_clusters(fn, block.x, kSmemBytes, kClusterX, max_res);
            eff_cap = apply_tbo_reserve_sms_cap(eff_cap, kClusterX, 1);
        } else {
            constexpr int kMaxCtas =
                ((BM == 64 && BN == 64) || (BM == 64 && BN == 128 && SINGLE_WG_128 && STAGES <= 4)) ? 264 : 132;
            constexpr int kCtasPerSm = (kMaxCtas > 132) ? 2 : 1;
            eff_cap = apply_tbo_reserve_sms_cap(kMaxCtas / kClusterX, kClusterX, kCtasPerSm);
        }
        const int num_ctas = ((eff_units < eff_cap) ? eff_units : eff_cap) * kClusterX;
        launch_sm90_kernel(
            fn, dim3(num_ctas, 1, 1), block, kSmemBytes, stream, kClusterX, true,
            amap, bmap, a_scales, sd, qr_out, kv_out, nullptr, false, nullptr,
            T, T_aligned, N, K, N, q_dim, 0, 0);
    }
}

template <bool IS_E8M0>
void launch_k5(
    const at::Tensor& hidden_states,
    const at::Tensor& weight,
    const at::Tensor& qr_tensor,
    const std::uint16_t* x_ptr,
    const ScaleDesc& sd,
    std::uint16_t* qr_out,
    std::uint16_t* kv_out,
    const std::uint16_t* q_norm_w,
    const std::uint16_t* kv_norm_w,
    int T,
    int N,
    int K,
    int q_dim,
    float rms_eps,
    bool act_blk128,
    cudaStream_t stream) {
    TORCH_CHECK(K == 5120, "attn_k5 expects K=5120, got K=", K);
    const bool prealigned = (!IS_E8M0 && sd.is_transposed_k128);
    const bool quant_qr_blk128 =
        ((q_dim % 128) == 0) && (prealigned ? (T > 8) : (T > 16 && act_blk128));

    // T == 1: Zero-Split-K, Zero-Quant Multi-Row W8A16 GEMV + PDL DualRMSNorm.
    if (T == 1 && N <= 4096) {
        const auto* w_ptr = reinterpret_cast<const std::uint8_t*>(weight.data_ptr());
        constexpr int kWarps = 4;  // 448 CTAs (1 wave at 4 CTAs/SM!)
        const dim3 grid(N / kWarps, 1, 1);
        const dim3 block(kWarps * 32, 1, 1);
        launch_maybe_pdl(
            attn_proj_multirow_w8a16_kernel<1, IS_E8M0, kWarps, false, true, false, true, true, true, false>,
            grid, block, 0, stream, true,
            x_ptr, w_ptr, sd, qr_out, kv_out, T, N, K, K, N, q_dim,
            ScratchPtrs{}, static_cast<const std::uint16_t*>(nullptr),
            static_cast<const std::uint16_t*>(nullptr), 0.0f);
        launch_k5_dual_rmsnorm_quant_qr(
            qr_tensor, qr_out, kv_out, q_norm_w, kv_norm_w, T, q_dim, N - q_dim, rms_eps, false, stream);
        return;
    }

    // Zero-Cluster, Zero-Quant MMA K5 for small T + PDL DualRMSNorm:
    // - Prealigned K128 weights switch to 64x64 Stream-K FP8 WGMMA at T > 16;
    // - Unaligned weights stay on BF16 MMA through T <= 32.
    if (((prealigned && T <= 16) || (!prealigned && T <= 32)) && N <= 4096) {
        const auto* w_ptr = reinterpret_cast<const std::uint8_t*>(weight.data_ptr());
        const bool blk_ge_32 = (sd.bn_shift >= 5);
        const ScratchPtrs no_scr{};
        auto launch_t = [&](auto blk_tag) {
            constexpr bool BLK = decltype(blk_tag)::value;
            if (T <= 8) {
                launch_maybe_pdl(
                    attn_proj_mma_w8a16_kernel<8, IS_E8M0, 2, 20, false, true, false, true, true, false, BLK, false, false, false>,
                    dim3(N / 16, 1, 1), dim3(20 * 32, 1, 1), 0, stream, true,
                    x_ptr, w_ptr, sd, qr_out, kv_out, T, N, K, K, N, q_dim,
                    static_cast<const void*>(nullptr), false, RopeCacheArg{}, 0, 0);
            } else if (T <= 16) {
                launch_maybe_pdl(
                    attn_proj_mma128b_w8a16_kernel<16, IS_E8M0, 2, 20, false, true, false, true, true, false, BLK, false, false, false, false>,
                    dim3(N / 16, 1, 1), dim3(20 * 32, 1, 1), 0, stream, true,
                    x_ptr, w_ptr, sd, qr_out, kv_out, T, N, K, K, N, q_dim,
                    static_cast<const void*>(nullptr), false, RopeCacheArg{}, 0, 0,
                    no_scr, q_norm_w, kv_norm_w, rms_eps);
            } else {
                launch_maybe_pdl(
                    attn_proj_mma_w8a16_kernel<32, IS_E8M0, 2, 20, false, true, false, true, true, false, BLK, false, false, false>,
                    dim3(N / 16, 1, 1), dim3(20 * 32, 1, 1), 0, stream, true,
                    x_ptr, w_ptr, sd, qr_out, kv_out, T, N, K, K, N, q_dim,
                    static_cast<const void*>(nullptr), false, RopeCacheArg{}, 0, 0);
            }
        };
        if (blk_ge_32) launch_t(std::true_type{});
        else launch_t(std::false_type{});
        launch_k5_dual_rmsnorm_quant_qr(
            qr_tensor, qr_out, kv_out, q_norm_w, kv_norm_w, T, q_dim, N - q_dim, rms_eps, quant_qr_blk128, stream);
        return;
    }

    const int T_aligned = align_up_int(T, 128);

    at::Tensor x_fp8_dyn, x_sc_dyn;
    std::uint8_t* x_fp8_ptr = nullptr;
    std::uint32_t* x_sc_ptr = nullptr;
    const int dev_idx = hidden_states.device().index();
    const bool allow_static_k5 =
        (T <= kStaticActMaxT && K <= 5120 && dev_idx >= 0 && dev_idx < kMaxScratchDevices &&
         allow_static_scratch_for_stream(k5_static_owners()[dev_idx], stream));
    if (allow_static_k5) {
        TORCH_CHECK(cudaGetSymbolAddress(reinterpret_cast<void**>(&x_fp8_ptr), g_k5_act_fp8) == cudaSuccess);
        TORCH_CHECK(cudaGetSymbolAddress(reinterpret_cast<void**>(&x_sc_ptr), g_k5_act_scales) == cudaSuccess);
    } else {
        alloc_or_reuse_fp8_scratch(
            k5_act_pool(), dev_idx, T, K, T_aligned, 5120,
            stream, hidden_states.options(), x_fp8_ptr, x_sc_ptr, x_fp8_dyn, x_sc_dyn);
    }

    const bool use_blk128 = prealigned
        ? (T > 16)
        : (act_blk128 && (T > 64) &&
           (IS_E8M0 ? (sd.bn_shift >= 5 && (sd.bk_shift == 5 || sd.bk_shift == 7))
                    : (sd.bk_shift == 7 && sd.bn_shift == 7)));

    at::Tensor w_al_dyn, sc_al_dyn;
    const void* w_tma_ptr = weight.data_ptr();
    ScaleDesc sd_eff = sd;
    if constexpr (IS_E8M0) {
        if (use_blk128) {
            auto aligned = align_e8m0_weight_k128(
                weight.data_ptr(), sd, N, K, weight.options(), w_al_dyn, sc_al_dyn, stream);
            w_tma_ptr = aligned.first;
            sd_eff = aligned.second;
        }
    }

    // CTA-aware mid-T vs wide K128 quant dispatch with upstream PDL_WAIT disabled
    // (eliminates SM-squatting PDL stalls while keeping PDL_TRIGGER=true for the following GEMM!).
    // Use 4x-CTA mid_t whenever wide would launch < 2 waves on a 132-SM device (T <= 512).
    if (use_blk128) {
        const int wide_ctas = (K / 256) * ((T_aligned + 15) / 16);
        if (T <= 512 && wide_ctas < 264) {
            const dim3 q_grid(K / 128, (T_aligned + 7) / 8, 1);
            launch_sm90_kernel(
                fp8_quant_act_128_mid_t_kernel<true, false>, q_grid, dim3(128, 1, 1), 0, stream, 1, false,
                x_ptr, x_fp8_ptr, x_sc_ptr, T, K, T_aligned);
        } else {
            const dim3 q_grid(K / 256, (T_aligned + 15) / 16, 1);
            launch_sm90_kernel(
                fp8_quant_act_128_kernel<true, false>, q_grid, dim3(256, 1, 1), 0, stream, 1, false,
                x_ptr, x_fp8_ptr, x_sc_ptr, T, K, T_aligned);
        }
    } else if (T <= 64) {
        const dim3 q_grid(K / 128, (T + 7) / 8, 1);
        launch_sm90_kernel(
            mxfp8_quant_act_kernel<true, false>, q_grid, dim3(256, 1, 1), 0, stream, 1, false,
            x_ptr, x_fp8_ptr, x_sc_ptr, T, K, T_aligned);
    } else {
        const dim3 q_grid(K / 256, (T_aligned + 15) / 16, 1);
        launch_sm90_kernel(
            mxfp8_quant_act_wide_kernel<true, false>, q_grid, dim3(256, 1, 1), 0, stream, 1, false,
            x_ptr, x_fp8_ptr, x_sc_ptr, T, K, T_aligned);
    }

    const CUtensorMap wmap = make_fp8_tma_map(w_tma_ptr, N, K, 64, 128);
    const bool blk_ge_32 = (sd.bn_shift >= 5);

    auto dispatch = [&](auto blk_tag) {
        constexpr bool BLK = decltype(blk_tag)::value;
        if (!use_blk128 && T <= 8) {
            const CUtensorMap amap = make_fp8_tma_map(x_fp8_ptr, T, K, 8, 128);
            launch_k5_skinny_inst<8, 10, 10, 4, IS_E8M0, BLK>(
                wmap, amap, x_sc_ptr, sd_eff, qr_out, kv_out, T, T_aligned, N, K, q_dim, stream);
        } else if (!use_blk128 && T <= 16) {
            const CUtensorMap amap = make_fp8_tma_map(x_fp8_ptr, T, K, 16, 128);
            launch_k5_skinny_inst<16, 10, 10, 4, IS_E8M0, BLK>(
                wmap, amap, x_sc_ptr, sd_eff, qr_out, kv_out, T, T_aligned, N, K, q_dim, stream);
        } else if (!use_blk128 && T <= 32) {
            const CUtensorMap amap = make_fp8_tma_map(x_fp8_ptr, T, K, 32, 128);
            launch_k5_skinny_inst<32, 10, 10, 4, IS_E8M0, BLK>(
                wmap, amap, x_sc_ptr, sd_eff, qr_out, kv_out, T, T_aligned, N, K, q_dim, stream);
        } else if (!use_blk128 && T <= 64) {
            const CUtensorMap amap = make_fp8_tma_map(x_fp8_ptr, T, K, 64, 128);
            launch_k5_skinny_inst<64, 10, 10, 4, IS_E8M0, BLK>(
                wmap, amap, x_sc_ptr, sd_eff, qr_out, kv_out, T, T_aligned, N, K, q_dim, stream);
        } else {
            const CUtensorMap amap = make_fp8_tma_map(x_fp8_ptr, T, K, 64, 128);
            auto dispatch_ws = [&](auto ws_e8_tag, auto blk128_tag) {
                constexpr bool WS_E8 = decltype(ws_e8_tag)::value;
                constexpr bool B128 = decltype(blk128_tag)::value;
                if constexpr (B128) {
                    if (T <= 128) {
                        // 64x64 Stream-K snapped to 112 CTAs (2 CTAs/SM): exact 4-way (T<=64) or
                        // 2-way (T=65..128) split per tile with zero cross-tile boundary partials.
                        launch_k5_ws_inst<64, 64, 5, WS_E8, BLK, true, false, true, false>(
                            amap, wmap, x_sc_ptr, sd_eff, qr_out, kv_out, T, T_aligned, N, K, q_dim, stream);
                    } else if (T <= 256) {
                        launch_k5_ws_inst<64, 64, 5, WS_E8, BLK, true, false, false, false>(
                            amap, wmap, x_sc_ptr, sd_eff, qr_out, kv_out, T, T_aligned, N, K, q_dim, stream);
                    } else if (T <= 512) {
                        launch_k5_ws_inst<128, 64, 5, WS_E8, BLK, true, false, false, false>(
                            amap, wmap, x_sc_ptr, sd_eff, qr_out, kv_out, T, T_aligned, N, K, q_dim, stream);
                    } else if (T >= 4096 && (N % 256) == 0 && attn_proj_mcast_a_enabled("KEEL_DEEPSEEK_V41_MCAST_K5")) {
                        launch_k5_ws_inst<128, 128, 5, WS_E8, BLK, true, false, false, true>(
                            amap, wmap, x_sc_ptr, sd_eff, qr_out, kv_out, T, T_aligned, N, K, q_dim, stream);
                    } else {
                        // Non-SK 128x128 is preferred over 128x64 and avoids 1-CTA/SM Stream-K spin-wait stalls.
                        launch_k5_ws_inst<128, 128, 5, WS_E8, BLK, true, false, false, false>(
                            amap, wmap, x_sc_ptr, sd_eff, qr_out, kv_out, T, T_aligned, N, K, q_dim, stream);
                    }
                } else {
                    if (T <= 192) {
                        launch_k5_ws_inst<64, 64, 5, WS_E8, BLK, false, false, false, false>(
                            amap, wmap, x_sc_ptr, sd_eff, qr_out, kv_out, T, T_aligned, N, K, q_dim, stream);
                    } else if ((T % 128) != 0 && T <= 384) {
                        launch_k5_ws_inst<64, 128, 5, WS_E8, BLK, false, false, true, false>(
                            amap, wmap, x_sc_ptr, sd_eff, qr_out, kv_out, T, T_aligned, N, K, q_dim, stream);
                    } else if (T >= 8192) {
                        if ((N % 256) == 0 && attn_proj_mcast_a_enabled("KEEL_DEEPSEEK_V41_MCAST_K5")) {
                            launch_k5_ws_inst<128, 128, 5, WS_E8, BLK, false, false, false, true>(
                                amap, wmap, x_sc_ptr, sd_eff, qr_out, kv_out, T, T_aligned, N, K, q_dim, stream);
                        } else {
                            launch_k5_ws_inst<128, 128, 5, WS_E8, BLK, false, false, false, false>(
                                amap, wmap, x_sc_ptr, sd_eff, qr_out, kv_out, T, T_aligned, N, K, q_dim, stream);
                        }
                    } else {
                        launch_k5_ws_inst<128, 128, 5, WS_E8, BLK, false, false, true, false>(
                            amap, wmap, x_sc_ptr, sd_eff, qr_out, kv_out, T, T_aligned, N, K, q_dim, stream);
                    }
                }
            };
            if constexpr (BLK) {
                if (prealigned) {
                    // Reuse kE8M0Rescale (WS_E8=true, B128=true) float4 transposed scale path directly!
                    dispatch_ws(std::true_type{}, std::true_type{});
                } else if (use_blk128) {
                    dispatch_ws(std::integral_constant<bool, IS_E8M0>{}, std::true_type{});
                } else {
                    dispatch_ws(std::integral_constant<bool, IS_E8M0>{}, std::false_type{});
                }
            } else {
                dispatch_ws(std::integral_constant<bool, IS_E8M0>{}, std::false_type{});
            }
        }
    };

    if constexpr (IS_E8M0) {
        if (blk_ge_32) {
            dispatch(std::integral_constant<bool, true>{});
        } else {
            dispatch(std::integral_constant<bool, false>{});
        }
    } else {
        dispatch(std::integral_constant<bool, true>{});
    }

    launch_k5_dual_rmsnorm_quant_qr(
        qr_tensor, qr_out, kv_out, q_norm_w, kv_norm_w, T, q_dim, N - q_dim, rms_eps, quant_qr_blk128, stream);
}

}  // namespace

void launch_k5_dual_rmsnorm_quant_qr(
    const at::Tensor& qr_out,
    std::uint16_t* qr_ptr,
    std::uint16_t* kv_ptr,
    const std::uint16_t* q_norm_w,
    const std::uint16_t* kv_norm_w,
    int T,
    int q_dim,
    int kv_dim,
    float rms_eps,
    bool quant_qr_blk128,
    cudaStream_t stream) {
    const bool qr_has_ver = qr_out.defined() && qr_out.unsafeGetTensorImpl()->version_counter().enabled();
    if (quant_qr_blk128 && qr_has_ver && (q_dim % 128) == 0) {
        const int T_aligned = align_up_int(T, 128);
        std::uint8_t* qr_fp8_ptr = nullptr;
        std::uint32_t* qr_sc_ptr = nullptr;
        at::Tensor qr_fp8_owner, qr_sc_owner;
        const int dev_idx = qr_out.device().index();
        invalidate_qr_fp8_handoff(dev_idx);
        prepare_qr_fp8_buffers(
            dev_idx, T, q_dim, T_aligned, stream, qr_out.options(), qr_fp8_ptr, qr_sc_ptr, qr_fp8_owner, qr_sc_owner);
        if (qr_out.defined()) {
        invalidate_qr_fp8_handoff(qr_out.device().index());
    }
    if (T > 64 && q_dim <= 1280 && kv_dim <= 1280) {
            launch_maybe_pdl(
                dual_rmsnorm_warp_pdl_kernel<5, false, true>,
                dim3((T_aligned + 7) / 8, 2, 1), dim3(256, 1, 1), 0, stream, true,
                static_cast<const std::uint16_t*>(nullptr), static_cast<std::int64_t>(0),
                qr_ptr, kv_ptr, q_norm_w, kv_norm_w, T, q_dim, kv_dim, rms_eps,
                qr_fp8_ptr, qr_sc_ptr, T_aligned);
        } else {
            launch_maybe_pdl(
                k5_dual_rmsnorm_pdl_kernel<true>,
                dim3(T_aligned, 2, 1), dim3(128, 1, 1), 0, stream, true,
                qr_ptr, kv_ptr, q_norm_w, kv_norm_w, T, q_dim, kv_dim, rms_eps,
                qr_fp8_ptr, qr_sc_ptr, T_aligned);
        }
        publish_qr_fp8_handoff(
            qr_out.device().index(), qr_out, T, q_dim, T_aligned, stream,
            qr_fp8_ptr, qr_sc_ptr, std::move(qr_fp8_owner), std::move(qr_sc_owner));
        return;
    }

    if (qr_out.defined()) {
        invalidate_qr_fp8_handoff(qr_out.device().index());
    }
    if (T > 64 && q_dim <= 1280 && kv_dim <= 1280) {
        launch_maybe_pdl(
            dual_rmsnorm_warp_pdl_kernel<5, false, false>,
            dim3((T + 7) / 8, 2, 1), dim3(256, 1, 1), 0, stream, true,
            static_cast<const std::uint16_t*>(nullptr), static_cast<std::int64_t>(0),
            qr_ptr, kv_ptr, q_norm_w, kv_norm_w, T, q_dim, kv_dim, rms_eps,
            static_cast<std::uint8_t*>(nullptr), static_cast<std::uint32_t*>(nullptr), 0);
    } else {
        launch_maybe_pdl(
            k5_dual_rmsnorm_pdl_kernel<false>,
            dim3(T, 2, 1), dim3(128, 1, 1), 0, stream, true,
            qr_ptr, kv_ptr, q_norm_w, kv_norm_w, T, q_dim, kv_dim, rms_eps,
            static_cast<std::uint8_t*>(nullptr), static_cast<std::uint32_t*>(nullptr), 0);
    }
}

void get_attn_proj_sk_scratch(
    cudaStream_t stream,
    float** partials_out,
    std::uint32_t** ready_out,
    at::Tensor& partials_owner,
    at::Tensor& ready_owner) {
    int device = 0;
    TORCH_CHECK(cudaGetDevice(&device) == cudaSuccess, "get_attn_proj_sk_scratch: cudaGetDevice failed");
    static std::array<StaticScratchOwner, kMaxScratchDevices> sk_static_owners;
    if (device >= 0 && device < kMaxScratchDevices &&
        allow_static_scratch_for_stream(sk_static_owners[device], stream)) {
        TORCH_CHECK(cudaGetSymbolAddress(reinterpret_cast<void**>(partials_out), g_attn_proj_sk_partials) == cudaSuccess);
        TORCH_CHECK(cudaGetSymbolAddress(reinterpret_cast<void**>(ready_out), g_attn_proj_sk_ready) == cudaSuccess);
        partials_owner = at::Tensor();
        ready_owner = at::Tensor();
        return;
    }

    constexpr std::int64_t kPartialsElems =
        static_cast<std::int64_t>(kMaxStreamKCtas) * 16384;
    const auto dev_opts = at::TensorOptions().device(at::Device(at::kCUDA, static_cast<c10::DeviceIndex>(device)));
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool is_capturing =
        (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
         cap_status != cudaStreamCaptureStatusNone);
    if (is_capturing || device < 0 || device >= kMaxScratchDevices) {
        partials_owner = at::empty({kPartialsElems}, dev_opts.dtype(at::kFloat));
        ready_owner = at::zeros({kMaxStreamKCtas}, dev_opts.dtype(at::kInt));
        *partials_out = partials_owner.data_ptr<float>();
        *ready_out = reinterpret_cast<std::uint32_t*>(ready_owner.data_ptr<std::int32_t>());
        return;
    }

    struct SkStreamBuf {
        at::Tensor partials;
        at::Tensor ready;
    };
    struct SkStreamTable {
        std::mutex mu;
        std::unordered_map<std::uintptr_t, SkStreamBuf> by_stream;
    };
    static auto* tables = new std::array<SkStreamTable, kMaxScratchDevices>();
    auto& tbl = (*tables)[device];
    const std::uintptr_t key = reinterpret_cast<std::uintptr_t>(stream);
    const std::lock_guard<std::mutex> lock(tbl.mu);
    auto it = tbl.by_stream.find(key);
    if (it == tbl.by_stream.end()) {
        SkStreamBuf buf{};
        buf.partials = at::empty({kPartialsElems}, dev_opts.dtype(at::kFloat));
        buf.ready = at::zeros({kMaxStreamKCtas}, dev_opts.dtype(at::kInt));
        it = tbl.by_stream.emplace(key, std::move(buf)).first;
    }
    *partials_out = it->second.partials.data_ptr<float>();
    *ready_out = reinterpret_cast<std::uint32_t*>(it->second.ready.data_ptr<std::int32_t>());
    partials_owner = at::Tensor();
    ready_owner = at::Tensor();
}

std::pair<const void*, ScaleDesc> align_e8m0_weight_k128(
    const void* w_in_ptr,
    const ScaleDesc& sd_in,
    int N,
    int K,
    const at::TensorOptions& opts,
    at::Tensor& w_dyn,
    at::Tensor& sc_dyn,
    cudaStream_t stream) {
    TORCH_CHECK((N % 32) == 0 && (K % 128) == 0,
                "align_e8m0_weight_k128 requires N%32==0 and K%128==0, got N=", N, " K=", K);
    TORCH_CHECK((reinterpret_cast<std::uintptr_t>(w_in_ptr) % 16) == 0,
                "align_e8m0_weight_k128: weight must be 16-byte aligned");
    const std::size_t w_bytes = static_cast<std::size_t>(N) * static_cast<std::size_t>(K);
    const int n_blks = N >> 5;
    const int k_chunks = K >> 7;
    const std::size_t sc_elems = static_cast<std::size_t>(n_blks) * static_cast<std::size_t>(k_chunks);

    std::uint8_t* w_out_ptr = nullptr;
    float* sc_out_ptr = nullptr;
    int device = 0;
    (void)cudaGetDevice(&device);
    static std::array<StaticScratchOwner, kMaxScratchDevices> e8m0_static_owners;
    if (w_bytes <= kStaticAlignedWBytes && sc_elems <= kStaticAlignedScales &&
        device >= 0 && device < kMaxScratchDevices &&
        allow_static_scratch_for_stream(e8m0_static_owners[device], stream)) {
        TORCH_CHECK(cudaGetSymbolAddress(reinterpret_cast<void**>(&w_out_ptr), g_e8m0_w_aligned) == cudaSuccess);
        TORCH_CHECK(cudaGetSymbolAddress(reinterpret_cast<void**>(&sc_out_ptr), g_e8m0_w_scales) == cudaSuccess);
    } else {
        w_dyn = at::empty({N, K}, opts.dtype(at::kByte));
        sc_dyn = at::empty({n_blks, k_chunks}, opts.dtype(at::kFloat));
        w_out_ptr = reinterpret_cast<std::uint8_t*>(w_dyn.data_ptr());
        sc_out_ptr = sc_dyn.data_ptr<float>();
    }

    // Strict stream ordering (no PDL) so shared static scratch never races with prior/next GEMMs.
    align_e8m0_w_k128_kernel<<<dim3(k_chunks, n_blks, 1), dim3(256, 1, 1), 0, stream>>>(
        static_cast<const std::uint8_t*>(w_in_ptr), sd_in, w_out_ptr, sc_out_ptr, K);
    const cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "align_e8m0_w_k128_kernel launch failed: ", cudaGetErrorString(err));

    // Transposed [K/128, N/32] layout so consumer WGs load 4 contiguous N-block scales in 1 float4 LDG!
    ScaleDesc sd_out{sc_out_ptr, n_blks, 5, 7, true};
    return {w_out_ptr, sd_out};
}

}  // namespace keel_deepseek_v41::attn_proj

namespace keel_deepseek_v41 {

std::tuple<at::Tensor, at::Tensor> attn_prealign_e8m0_k128_op(
    const at::Tensor& weight,
    const at::Tensor& weight_scale) {
    using namespace attn_proj;
    TORCH_CHECK(weight.is_cuda() && weight_scale.is_cuda(),
                "attn_prealign_e8m0_k128: weight and weight_scale must be on CUDA");
    TORCH_CHECK(weight.scalar_type() == at::kFloat8_e4m3fn,
                "attn_prealign_e8m0_k128: weight must be float8_e4m3fn");
    TORCH_CHECK(weight.dim() == 2 || weight.dim() == 3,
                "attn_prealign_e8m0_k128: weight must be 2D [N, K] or 3D [G, R, K]");
    const at::Tensor w_c = weight.contiguous();
    const at::Tensor s_c = weight_scale.contiguous();
    TORCH_CHECK((reinterpret_cast<std::uintptr_t>(w_c.data_ptr()) % 16) == 0,
                "attn_prealign_e8m0_k128: weight must be 16-byte aligned");

    const int K = static_cast<int>(w_c.size(-1));
    const int N = static_cast<int>(w_c.numel() / K);
    TORCH_CHECK(N > 0 && (N % 32 == 0) && K > 0 && (K % 32 == 0),
                "attn_prealign_e8m0_k128: requires N%32==0 and K%32==0, got N=", N, " K=", K);

    const auto dt = s_c.scalar_type();
    const bool is_e8m0 = (dt == at::kByte || dt == at::kFloat8_e8m0fnu);
    const bool is_f32 = (dt == at::kFloat);
    TORCH_CHECK(is_e8m0 || is_f32,
                "attn_prealign_e8m0_k128: weight_scale must be uint8, float8_e8m0fnu, or float32");

    int scale_n = 0;
    int scale_k = 0;
    if (s_c.dim() == 2) {
        scale_n = static_cast<int>(s_c.size(0));
        scale_k = static_cast<int>(s_c.size(1));
    } else if (s_c.dim() == 3) {
        scale_n = static_cast<int>(s_c.size(0) * s_c.size(1));
        scale_k = static_cast<int>(s_c.size(2));
    } else {
        TORCH_CHECK(false, "attn_prealign_e8m0_k128: weight_scale must be 2D or 3D");
    }

    const int k_blk32 = K / 32;
    const int n_blks = N / 32;
    const int k_chunks = (K + 127) / 128;

    // Fast pass-through if already pre-aligned [ceil(K/128), N/32] FP32.
    if (is_f32 && s_c.dim() == 2 && scale_n == k_chunks && scale_k == n_blks) {
        return std::make_tuple(w_c.clone(), s_c.clone());
    }

    TORCH_CHECK(scale_k >= k_blk32,
                "attn_prealign_e8m0_k128: scale_k (", scale_k, ") < K/32 (", k_blk32, ")");
    int bn_shift = 5;
    if (scale_n == n_blks || (scale_n > n_blks && scale_n < N)) {
        bn_shift = 5;
    } else if (scale_n >= N) {
        bn_shift = 0;
    } else {
        TORCH_CHECK(false, "attn_prealign_e8m0_k128: unsupported scale_n=", scale_n, " for N=", N);
    }

    const c10::cuda::CUDAGuard guard(w_c.device());
    at::Tensor w_out = at::empty(w_c.sizes(), w_c.options());
    at::Tensor sc_out = at::empty({k_chunks, n_blks}, w_c.options().dtype(at::kFloat));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const dim3 grid(k_chunks, n_blks, 1);
    const dim3 block(256, 1, 1);
    if (is_e8m0) {
        prealign_w_k128_general_kernel<true><<<grid, block, 0, stream>>>(
            reinterpret_cast<const std::uint8_t*>(w_c.data_ptr()),
            s_c.data_ptr(), scale_k, bn_shift,
            reinterpret_cast<std::uint8_t*>(w_out.data_ptr()),
            sc_out.data_ptr<float>(), K, k_blk32);
    } else {
        prealign_w_k128_general_kernel<false><<<grid, block, 0, stream>>>(
            reinterpret_cast<const std::uint8_t*>(w_c.data_ptr()),
            s_c.data_ptr(), scale_k, bn_shift,
            reinterpret_cast<std::uint8_t*>(w_out.data_ptr()),
            sc_out.data_ptr<float>(), K, k_blk32);
    }
    const cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "prealign_w_k128_general_kernel failed: ", cudaGetErrorString(err));
    return std::make_tuple(w_out, sc_out);
}

std::tuple<at::Tensor, at::Tensor> attn_k5_small_t_op(
    const at::Tensor& hidden_states,
    const at::Tensor& weight,
    const at::Tensor& weight_scale,
    const at::Tensor& q_norm_weight,
    const at::Tensor& kv_norm_weight,
    double rms_eps,
    bool act_blk128) {
    using namespace attn_proj;
    TORCH_CHECK(hidden_states.is_cuda() && weight.is_cuda(), "Tensors must be on CUDA");
    TORCH_CHECK(hidden_states.scalar_type() == at::kBFloat16, "hidden_states must be BF16");
    TORCH_CHECK(weight.scalar_type() == at::kFloat8_e4m3fn, "weight must be float8_e4m3fn");
    TORCH_CHECK(q_norm_weight.scalar_type() == at::kBFloat16 &&
                kv_norm_weight.scalar_type() == at::kBFloat16,
                "norm weights must be BF16");
    TORCH_CHECK(hidden_states.dim() == 2 && weight.dim() == 2,
                "hidden_states and weight must be 2D");
    TORCH_CHECK(hidden_states.is_contiguous() && weight.is_contiguous() &&
                q_norm_weight.is_contiguous() && kv_norm_weight.is_contiguous(),
                "Inputs must be contiguous");
    TORCH_CHECK(reinterpret_cast<std::uintptr_t>(hidden_states.data_ptr()) % 16 == 0 &&
                reinterpret_cast<std::uintptr_t>(weight.data_ptr()) % 16 == 0 &&
                reinterpret_cast<std::uintptr_t>(q_norm_weight.data_ptr()) % 16 == 0 &&
                reinterpret_cast<std::uintptr_t>(kv_norm_weight.data_ptr()) % 16 == 0,
                "attn_k5_small_t: hidden_states, weight, and norm weights must be 16-byte aligned");

    const int T = static_cast<int>(hidden_states.size(0));
    const int K = static_cast<int>(hidden_states.size(1));
    const int N = static_cast<int>(weight.size(0));
    const int q_dim = static_cast<int>(q_norm_weight.size(0));
    const int kv_dim = static_cast<int>(kv_norm_weight.size(0));

    TORCH_CHECK(T >= 1, "attn_k5 requires T >= 1, got ", T);
    TORCH_CHECK(weight.size(1) == K, "weight K mismatch: ", weight.size(1), " vs ", K);
    TORCH_CHECK(q_dim + kv_dim == N, "q_dim + kv_dim (", q_dim + kv_dim, ") != weight N (", N, ")");
    TORCH_CHECK(q_dim % 128 == 0 && kv_dim % 128 == 0 && q_dim <= 2048 && kv_dim <= 2048,
                "q_dim and kv_dim must be multiples of 128 (<= 2048)");

    ScaleDesc sd{};
    const bool is_e8m0 = parse_scale_desc(weight_scale, N, K, sd);

    const c10::cuda::CUDAGuard guard(hidden_states.device());
    auto opts = hidden_states.options();
    at::Tensor qr_out = at::empty({T, q_dim}, opts);
    at::Tensor kv_out = at::empty({T, kv_dim}, opts);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const auto* x_ptr = reinterpret_cast<const std::uint16_t*>(hidden_states.data_ptr());
    const auto* qw_ptr = reinterpret_cast<const std::uint16_t*>(q_norm_weight.data_ptr());
    const auto* kvw_ptr = reinterpret_cast<const std::uint16_t*>(kv_norm_weight.data_ptr());
    auto* qr_ptr = reinterpret_cast<std::uint16_t*>(qr_out.data_ptr());
    auto* kv_ptr = reinterpret_cast<std::uint16_t*>(kv_out.data_ptr());

    if (is_e8m0) {
        launch_k5<true>(hidden_states, weight, qr_out, x_ptr, sd, qr_ptr, kv_ptr, qw_ptr, kvw_ptr,
                        T, N, K, q_dim, static_cast<float>(rms_eps), act_blk128, stream);
    } else {
        launch_k5<false>(hidden_states, weight, qr_out, x_ptr, sd, qr_ptr, kv_ptr, qw_ptr, kvw_ptr,
                         T, N, K, q_dim, static_cast<float>(rms_eps), act_blk128, stream);
    }

    return std::make_tuple(qr_out, kv_out);
}

std::tuple<at::Tensor, at::Tensor> attn_dual_rmsnorm_split_op(
    const at::Tensor& qr_kv,
    const at::Tensor& q_norm_weight,
    const at::Tensor& kv_norm_weight,
    double rms_eps) {
    using namespace attn_proj;
    TORCH_CHECK(qr_kv.is_cuda() && q_norm_weight.is_cuda() && kv_norm_weight.is_cuda(),
                "attn_dual_rmsnorm_split: tensors must be on CUDA");
    TORCH_CHECK(qr_kv.scalar_type() == at::kBFloat16 &&
                q_norm_weight.scalar_type() == at::kBFloat16 &&
                kv_norm_weight.scalar_type() == at::kBFloat16,
                "attn_dual_rmsnorm_split: tensors must be BF16");
    TORCH_CHECK(qr_kv.dim() == 2 && qr_kv.stride(1) == 1 && (qr_kv.stride(0) % 8 == 0),
                "attn_dual_rmsnorm_split: qr_kv must be 2D contiguous along dim 1 with 8-elem aligned row stride");
    TORCH_CHECK(q_norm_weight.is_contiguous() && kv_norm_weight.is_contiguous(),
                "attn_dual_rmsnorm_split: norm weights must be contiguous");
    TORCH_CHECK((reinterpret_cast<std::uintptr_t>(qr_kv.data_ptr()) % 16) == 0 &&
                    (reinterpret_cast<std::uintptr_t>(q_norm_weight.data_ptr()) % 16) == 0 &&
                    (reinterpret_cast<std::uintptr_t>(kv_norm_weight.data_ptr()) % 16) == 0,
                "attn_dual_rmsnorm_split: qr_kv and norm weights must be 16-byte aligned");

    const int T = static_cast<int>(qr_kv.size(0));
    const int q_dim = static_cast<int>(q_norm_weight.size(0));
    const int kv_dim = static_cast<int>(kv_norm_weight.size(0));
    TORCH_CHECK(q_dim + kv_dim == qr_kv.size(1),
                "attn_dual_rmsnorm_split: q_dim + kv_dim mismatch");
    TORCH_CHECK(q_dim > 0 && kv_dim > 0 && (q_dim % 8 == 0) && (kv_dim % 8 == 0) &&
                q_dim <= 2048 && kv_dim <= 2048,
                "attn_dual_rmsnorm_split: dims must be multiples of 8 in (0, 2048]");

    const c10::cuda::CUDAGuard guard(qr_kv.device());
    auto opts = qr_kv.options();
    at::Tensor qr_out = at::empty({T, q_dim}, opts);
    at::Tensor kv_out = at::empty({T, kv_dim}, opts);
    if (T == 0) {
        return std::make_tuple(qr_out, kv_out);
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    if (qr_out.defined()) {
        invalidate_qr_fp8_handoff(qr_out.device().index());
    }
    if (T > 64 && q_dim <= 1280 && kv_dim <= 1280) {
        launch_maybe_pdl(
            dual_rmsnorm_warp_pdl_kernel<5, true, false>,
            dim3((T + 7) / 8, 2, 1), dim3(256, 1, 1), 0, stream, true,
            reinterpret_cast<const std::uint16_t*>(qr_kv.data_ptr()),
            static_cast<std::int64_t>(qr_kv.stride(0)),
            reinterpret_cast<std::uint16_t*>(qr_out.data_ptr()),
            reinterpret_cast<std::uint16_t*>(kv_out.data_ptr()),
            reinterpret_cast<const std::uint16_t*>(q_norm_weight.data_ptr()),
            reinterpret_cast<const std::uint16_t*>(kv_norm_weight.data_ptr()),
            T, q_dim, kv_dim, static_cast<float>(rms_eps),
            static_cast<std::uint8_t*>(nullptr), static_cast<std::uint32_t*>(nullptr), 0);
    } else {
        launch_maybe_pdl(
            dual_rmsnorm_split_pdl_kernel,
            dim3(T, 2, 1), dim3(128, 1, 1), 0, stream, true,
            reinterpret_cast<const std::uint16_t*>(qr_kv.data_ptr()),
            static_cast<std::int64_t>(qr_kv.stride(0)),
            reinterpret_cast<std::uint16_t*>(qr_out.data_ptr()),
            reinterpret_cast<std::uint16_t*>(kv_out.data_ptr()),
            reinterpret_cast<const std::uint16_t*>(q_norm_weight.data_ptr()),
            reinterpret_cast<const std::uint16_t*>(kv_norm_weight.data_ptr()),
            q_dim, kv_dim, static_cast<float>(rms_eps));
    }

    return std::make_tuple(qr_out, kv_out);
}

}  // namespace keel_deepseek_v41
