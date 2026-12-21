// SM90a fused edge kernels for Keel DeepSeek V4.1:
// 1. engram_dequant_fp8_e8m0_to_bf16: single-kernel FP8 E4M3 + UE8M0 -> BF16
// dequantization with optional GPU int32/int64 row gather and trailing zero-padding
// directly into fixed-address CUDA Graph static buffers.
// 2. draft_seed_norm_rope_quant_insert: single-kernel 3-layer DSpark DraftSeed
// (RMSNorm + GPT-J RoPE + MXFP8 quantization + planar SWA ring insert),
// replacing 6 kernels and 3 temporary allocations per step.
// 3. dspark_rmsnorm_bf16 & dspark_fp8_linear: fast SM90a 5120-dim RMSNorm and
// row-major FP8 projection kernels for DSpark main_proj and context_wkv_proj.

#include "attn_proj/attn_proj_common.cuh"
#include "attn_proj/attn_proj_gemv.cuh"
#include "attn_proj/attn_proj_qgmma_skinny.cuh"
#include "attn_proj/attn_proj_qgmma_ws.cuh"
#include "common/keel_deepseek_v41_contract.h"
#include "lm_head/lm_head_ops.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <torch/types.h>

#include <algorithm>
#include <cstdint>
#include <vector>

namespace keel_deepseek_v41 {
namespace {

using namespace keel_deepseek_v41::attn_proj;

constexpr int kRopePairs = kRopeDim / 2;  // 32

__device__ __forceinline__ int64_t fast_mod_ring(int64_t pos, int64_t cap, int64_t cap_mask) {
    if (cap_mask >= 0) return pos & cap_mask;
    if (pos <= 0x7fffffffLL && cap <= 0x7fffffffLL) {
        return static_cast<int64_t>(static_cast<std::uint32_t>(pos) % static_cast<std::uint32_t>(cap));
    }
    return pos % cap;
}

// ---------------------------------------------------------------------------
// 1. Fused Engram FP8 E4M3 + UE8M0 -> BF16 dequantization (with optional gather & pad)

__device__ __forceinline__ float decode_engram_e8m0(std::uint8_t s) {
    return (s == 0u || s == 255u) ? 0.0f : __uint_as_float(static_cast<std::uint32_t>(s) << 23);
}

__device__ __forceinline__ std::uint32_t dequant_fp8x2_to_bf16x2(std::uint16_t fp8x2, float scale) {
    const float2 f2 = cvt_e4m3x2_to_f32x2(fp8x2);
    const __nv_bfloat162 bf2 = __floats2bfloat162_rn(f2.x * scale, f2.y * scale);
    return *reinterpret_cast<const std::uint32_t*>(&bf2);
}

template <bool ALIGNED4>
__device__ __forceinline__ uint4 dequant_8_elems(
    const std::uint8_t* __restrict__ src_fp8, float scale) {
    std::uint16_t p0, p1, p2, p3;
    if constexpr (ALIGNED4) {
        const std::uint32_t w0 = __ldg(reinterpret_cast<const std::uint32_t*>(src_fp8));
        const std::uint32_t w1 = __ldg(reinterpret_cast<const std::uint32_t*>(src_fp8 + 4));
        p0 = static_cast<std::uint16_t>(w0);
        p1 = static_cast<std::uint16_t>(w0 >> 16);
        p2 = static_cast<std::uint16_t>(w1);
        p3 = static_cast<std::uint16_t>(w1 >> 16);
    } else {
        const auto* u16 = reinterpret_cast<const std::uint16_t*>(src_fp8);
        p0 = __ldg(u16);
        p1 = __ldg(u16 + 1);
        p2 = __ldg(u16 + 2);
        p3 = __ldg(u16 + 3);
    }
    return make_uint4(
        dequant_fp8x2_to_bf16x2(p0, scale),
        dequant_fp8x2_to_bf16x2(p1, scale),
        dequant_fp8x2_to_bf16x2(p2, scale),
        dequant_fp8x2_to_bf16x2(p3, scale));
}

template <bool ALIGNED4>
__global__ void __launch_bounds__(256) engram_dequant_flat_kernel(
    const std::uint8_t* __restrict__ packed,
    std::uint16_t* __restrict__ out,
    int64_t num_heads,
    int head_dim,
    int bph,
    int cph_shift) {
    const int chunks_per_head = head_dim >> 3;
    const int64_t total_chunks = num_heads * chunks_per_head;
    const int64_t gid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gid >= total_chunks) return;

    const int64_t head_idx = (cph_shift >= 0) ? (gid >> cph_shift) : (gid / chunks_per_head);
    const int sub = (cph_shift >= 0) ? static_cast<int>(gid & (chunks_per_head - 1))
                                     : static_cast<int>(gid - head_idx * chunks_per_head);
    const int group = sub >> 2;  // 4 chunks of 8 = 32 elements per UE8M0 scale

    const std::uint8_t* head_ptr = packed + head_idx * bph;
    const float scale = decode_engram_e8m0(__ldg(head_ptr + head_dim + group));
    reinterpret_cast<uint4*>(out)[gid] = dequant_8_elems<ALIGNED4>(head_ptr + sub * 8, scale);
}

// Fast 2D-grid Engram 4D kernel for power-of-2 chunks_per_head & chunks_per_row dividing 256:
// ZERO 64-bit integer divisions, fully coalesced 16B/thread uint4 writes, multiple rows per block.
template <bool ALIGNED4, bool HAS_INDICES, bool IDX_I64>
__global__ void __launch_bounds__(256) engram_dequant_4d_fast_kernel(
    const std::uint8_t* __restrict__ packed,
    const void* __restrict__ row_indices,
    std::uint16_t* __restrict__ out,
    int64_t layer_src_offset,
    int64_t T_in,
    int64_t T_copy,
    int64_t T_out,
    int64_t C,
    int head_dim,
    int bph,
    int cph_shift,
    int cpr_shift) {
    const int cpr = 1 << cpr_shift;
    const int rows_per_block = 256 >> cpr_shift;
    const int local_t = threadIdx.x >> cpr_shift;
    const int chunk_in_row = threadIdx.x & (cpr - 1);
    const int64_t t_out = static_cast<int64_t>(blockIdx.x) * rows_per_block + local_t;
    if (t_out >= T_out) return;
    const int64_t l = static_cast<int64_t>(blockIdx.y);

    const int64_t gid = (l * T_out + t_out) * cpr + chunk_in_row;
    uint4* dst = reinterpret_cast<uint4*>(out) + gid;
    if (t_out >= T_copy) {
        *dst = make_uint4(0u, 0u, 0u, 0u);
        return;
    }

    int64_t src_t = t_out;
    if constexpr (HAS_INDICES) {
        if constexpr (IDX_I64) {
            src_t = __ldg(static_cast<const std::int64_t*>(row_indices) + t_out);
        } else {
            src_t = static_cast<int64_t>(__ldg(static_cast<const std::int32_t*>(row_indices) + t_out));
        }
        if (src_t < 0 || src_t >= T_in) {
            *dst = make_uint4(0u, 0u, 0u, 0u);
            return;
        }
    }

    const int c = chunk_in_row >> cph_shift;
    const int sub = chunk_in_row & ((1 << cph_shift) - 1);
    const int group = sub >> 2;

    const int64_t head_byte_off = (((l + layer_src_offset) * T_in + src_t) * C + c) * bph;
    const std::uint8_t* head_ptr = packed + head_byte_off;
    const float scale = decode_engram_e8m0(__ldg(head_ptr + head_dim + group));
    *dst = dequant_8_elems<ALIGNED4>(head_ptr + sub * 8, scale);
}

template <bool ALIGNED4, bool HAS_INDICES, bool IDX_I64>
__global__ void __launch_bounds__(256) engram_dequant_4d_kernel(
    const std::uint8_t* __restrict__ packed,
    const void* __restrict__ row_indices,
    std::uint16_t* __restrict__ out,
    int64_t L_eff,
    int64_t layer_src_offset,
    int64_t T_in,
    int64_t T_copy,
    int64_t T_out,
    int64_t C,
    int head_dim,
    int bph) {
    const int chunks_per_head = head_dim >> 3;
    const int64_t chunks_per_row = C * chunks_per_head;
    const int64_t total_chunks = L_eff * T_out * chunks_per_row;
    const int64_t gid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gid >= total_chunks) return;

    const int64_t row_linear = gid / chunks_per_row;
    const int64_t chunk_in_row = gid - row_linear * chunks_per_row;
    const int64_t l = row_linear / T_out;
    const int64_t t_out = row_linear - l * T_out;

    uint4* dst = reinterpret_cast<uint4*>(out) + gid;
    if (t_out >= T_copy) {
        *dst = make_uint4(0u, 0u, 0u, 0u);
        return;
    }

    int64_t src_t = t_out;
    if constexpr (HAS_INDICES) {
        if constexpr (IDX_I64) {
            src_t = __ldg(static_cast<const std::int64_t*>(row_indices) + t_out);
        } else {
            src_t = static_cast<int64_t>(__ldg(static_cast<const std::int32_t*>(row_indices) + t_out));
        }
        if (src_t < 0 || src_t >= T_in) {
            *dst = make_uint4(0u, 0u, 0u, 0u);
            return;
        }
    }

    const int64_t c = chunk_in_row / chunks_per_head;
    const int sub = static_cast<int>(chunk_in_row - c * chunks_per_head);
    const int group = sub >> 2;

    const int64_t head_byte_off = (((l + layer_src_offset) * T_in + src_t) * C + c) * bph;
    const std::uint8_t* head_ptr = packed + head_byte_off;
    const float scale = decode_engram_e8m0(__ldg(head_ptr + head_dim + group));
    *dst = dequant_8_elems<ALIGNED4>(head_ptr + sub * 8, scale);
}

// ---------------------------------------------------------------------------
// 2. Fused 3-layer DSpark DraftSeed: RMSNorm + RoPE + MXFP8 quant + planar SWA ring insert

__device__ __forceinline__ int64_t load_idx_dyn(const void* ptr, bool is_i64, int64_t idx) {
    return is_i64
        ? static_cast<int64_t>(reinterpret_cast<const std::int64_t*>(ptr)[idx])
        : static_cast<int64_t>(reinterpret_cast<const std::int32_t*>(ptr)[idx]);
}

__device__ __forceinline__ __nv_bfloat162 draft_rotate_pair(float x, float y, float c, float s) {
    return __floats2bfloat162_rn(fmaf(-y, s, x * c), fmaf(x, s, y * c));
}

// Matches kv_ops.cu e4m3_scale_exponent and quantize_store_mxfp8_pair bit-for-bit.
__device__ __forceinline__ unsigned draft_e4m3_scale_exponent(float amax) {
    const unsigned bits = __float_as_uint(fmaxf(amax, 1.0e-4f) * (1.0f / 448.0f));
    return (bits >> 23) + ((bits & 0x007fffffu) != 0);
}

__device__ __forceinline__ float draft_inv_pow2(unsigned exponent) {
    return __uint_as_float((254u - exponent) << 23);
}

__global__ void __launch_bounds__(96) draft_seed_norm_rope_quant_insert_kernel(
    const __nv_bfloat16* __restrict__ all_kv,
    const __nv_bfloat16* __restrict__ norm_w0,
    const __nv_bfloat16* __restrict__ norm_w1,
    const __nv_bfloat16* __restrict__ norm_w2,
    float rms_eps,
    const void* __restrict__ positions,
    bool pos_is_i64,
    const float* __restrict__ cos_sin_cache,
    int64_t cos_sin_stride,
    int64_t cos_sin_rows,
    std::uint8_t* __restrict__ swa_ring0,
    std::uint8_t* __restrict__ swa_ring1,
    std::uint8_t* __restrict__ swa_ring2,
    const void* __restrict__ req_slot_ids,
    bool slot_is_i64,
    const void* __restrict__ row_requests,
    bool row_req_is_i64,
    bool has_row_requests,
    const std::int32_t* __restrict__ req_min_write_pos,
    int64_t ring_cap,
    int64_t ring_mask,
    int64_t ring_stride_bytes,
    int64_t num_rows) {
    // 1 CTA per token row, 3 warps per CTA (warp_id == draft layer 0..2).
    // 2 contiguous 256-ch passes (8 ch/lane -> 100% coalesced uint4 loads & uint2 stores, 4 shuffles total).
    const int64_t r = static_cast<int64_t>(blockIdx.x);
    if (r >= num_rows) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_id >= 3) return;

    const int64_t pos = load_idx_dyn(positions, pos_is_i64, r);
    if (pos < 0 || pos >= cos_sin_rows) return;

    const int64_t req = has_row_requests ? load_idx_dyn(row_requests, row_req_is_i64, r) : r;
    if (req_min_write_pos != nullptr && pos < static_cast<int64_t>(req_min_write_pos[req])) {
        return;
    }
    const int64_t ring_idx = load_idx_dyn(req_slot_ids, slot_is_i64, req);
    if (ring_idx < 0) return;

    const __nv_bfloat16* norm_w = (warp_id == 0) ? norm_w0 : ((warp_id == 1) ? norm_w1 : norm_w2);
    std::uint8_t* swa_ring = (warp_id == 0) ? swa_ring0 : ((warp_id == 1) ? swa_ring1 : swa_ring2);
    const uint4* kv_u4 = reinterpret_cast<const uint4*>(all_kv + (r * 3 + warp_id) * kHeadDim);

    const uint4 v0 = kv_u4[lane];
    const uint4 v1 = kv_u4[32 + lane];
    float f0[8] = {
        bf16_low_to_f32(v0.x), bf16_high_to_f32(v0.x),
        bf16_low_to_f32(v0.y), bf16_high_to_f32(v0.y),
        bf16_low_to_f32(v0.z), bf16_high_to_f32(v0.z),
        bf16_low_to_f32(v0.w), bf16_high_to_f32(v0.w),
    };
    float f1[8] = {
        bf16_low_to_f32(v1.x), bf16_high_to_f32(v1.x),
        bf16_low_to_f32(v1.y), bf16_high_to_f32(v1.y),
        bf16_low_to_f32(v1.z), bf16_high_to_f32(v1.z),
        bf16_low_to_f32(v1.w), bf16_high_to_f32(v1.w),
    };

    float sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        sq = fmaf(f0[i], f0[i], sq);
        sq = fmaf(f1[i], f1[i], sq);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, off);
    }
    const float inv_rms = rsqrtf(sq * (1.0f / static_cast<float>(kHeadDim)) + rms_eps);

    const int64_t slot = fast_mod_ring(pos, ring_cap, ring_mask);
    std::uint8_t* ring_base = swa_ring + ring_idx * ring_stride_bytes;
    uint2* dst_u2 = reinterpret_cast<uint2*>(ring_base + slot * kSwaDataBytes);
    std::uint8_t* dst_scales = ring_base + ring_cap * kSwaDataBytes + slot * kSwaScaleBytes;

    const uint4* nw_u4 = reinterpret_cast<const uint4*>(norm_w);
    const float* rope_row = cos_sin_cache + pos * cos_sin_stride;

    auto process_pass = [&](int pass, float vals[8]) -> unsigned {
        const uint4 wv = __ldg(nw_u4 + pass * 32 + lane);
        const std::uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const __nv_bfloat162 normed = __floats2bfloat162_rn(
                (vals[2 * i + 0] * inv_rms) * bf16_low_to_f32(ww[i]),
                (vals[2 * i + 1] * inv_rms) * bf16_high_to_f32(ww[i]));
            vals[2 * i + 0] = __low2float(normed);
            vals[2 * i + 1] = __high2float(normed);
        }
        if (pass == 1 && lane >= 24) {
            const int pair_base = (lane - 24) * 4;
            const float4 cv = __ldg(reinterpret_cast<const float4*>(rope_row + pair_base));
            const float4 sv = __ldg(reinterpret_cast<const float4*>(rope_row + kRopePairs + pair_base));
            const __nv_bfloat162 r0 = draft_rotate_pair(vals[0], vals[1], cv.x, sv.x);
            const __nv_bfloat162 r1 = draft_rotate_pair(vals[2], vals[3], cv.y, sv.y);
            const __nv_bfloat162 r2 = draft_rotate_pair(vals[4], vals[5], cv.z, sv.z);
            const __nv_bfloat162 r3 = draft_rotate_pair(vals[6], vals[7], cv.w, sv.w);
            vals[0] = __low2float(r0); vals[1] = __high2float(r0);
            vals[2] = __low2float(r1); vals[3] = __high2float(r1);
            vals[4] = __low2float(r2); vals[5] = __high2float(r2);
            vals[6] = __low2float(r3); vals[7] = __high2float(r3);
        }
        float amax = fmaxf(fmaxf(fabsf(vals[0]), fabsf(vals[1])), fmaxf(fabsf(vals[2]), fabsf(vals[3])));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(vals[4]), fabsf(vals[5])), fmaxf(fabsf(vals[6]), fabsf(vals[7]))));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        const unsigned scale = draft_e4m3_scale_exponent(amax);
        const float inv = draft_inv_pow2(scale);
        const std::uint16_t p0 =
            __nv_cvt_float2_to_fp8x2(make_float2(vals[0] * inv, vals[1] * inv), __NV_SATFINITE, __NV_E4M3);
        const std::uint16_t p1 =
            __nv_cvt_float2_to_fp8x2(make_float2(vals[2] * inv, vals[3] * inv), __NV_SATFINITE, __NV_E4M3);
        const std::uint16_t p2 =
            __nv_cvt_float2_to_fp8x2(make_float2(vals[4] * inv, vals[5] * inv), __NV_SATFINITE, __NV_E4M3);
        const std::uint16_t p3 =
            __nv_cvt_float2_to_fp8x2(make_float2(vals[6] * inv, vals[7] * inv), __NV_SATFINITE, __NV_E4M3);
        dst_u2[pass * 32 + lane] = make_uint2(
            static_cast<std::uint32_t>(p0) | (static_cast<std::uint32_t>(p1) << 16),
            static_cast<std::uint32_t>(p2) | (static_cast<std::uint32_t>(p3) << 16));
        return scale;
    };

    const unsigned s0 = process_pass(0, f0);
    const unsigned s1 = process_pass(1, f1);
    const int src_lane = (lane & 7) * 4;
    const unsigned g0 = __shfl_sync(0xffffffffu, s0, src_lane);
    const unsigned g1 = __shfl_sync(0xffffffffu, s1, src_lane);
    if (lane < 16) {
        dst_scales[lane] = static_cast<std::uint8_t>((lane < 8) ? g0 : g1);
    }
}

// ---------------------------------------------------------------------------
// 3. Fast SM90a 5120-dim RMSNorm (160 threads = exact 4 uint4/thread, 2x ILP, PDL-coherent load)

template <bool PDL_WAIT>
__global__ void __launch_bounds__(256) dspark_rmsnorm_bf16_5120_small_kernel(
    const std::uint16_t* __restrict__ x,
    std::uint64_t x_stride,
    const std::uint16_t* __restrict__ w,
    std::uint16_t* __restrict__ out,
    std::uint64_t out_stride,
    float eps,
    int T) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= T) return;

    const int tid = threadIdx.x;
    const uint4* w_row = reinterpret_cast<const uint4*>(w);
    uint4 wv[3];
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int idx = tid + i * 256;
        if (idx < 640) wv[i] = __ldg(w_row + idx);
    }

    if constexpr (PDL_WAIT) {
        pdl_wait();
    }

    const uint4* x_row = reinterpret_cast<const uint4*>(x + static_cast<std::uint64_t>(row) * x_stride);
    uint4* o_row = reinterpret_cast<uint4*>(out + static_cast<std::uint64_t>(row) * out_stride);

    uint4 xv[3];
    float sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int idx = tid + i * 256;
        if (idx < 640) {
            uint4 v;
            asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                         : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                         : "l"(x_row + idx)
                         : "memory");
            xv[i] = v;
            const std::uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float f0 = bf16_low_to_f32(words[j]);
                const float f1 = bf16_high_to_f32(words[j]);
                sq = fmaf(f0, f0, sq);
                sq = fmaf(f1, f1, sq);
            }
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, off);
    }
    __shared__ float warp_sq[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) warp_sq[warp] = sq;
    __syncthreads();

    float tot = (lane < 8) ? warp_sq[lane] : 0.0f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        tot += __shfl_xor_sync(0xffffffffu, tot, off);
    }
    const float rrms = rsqrtf(tot * (1.0f / static_cast<float>(kHiddenSize)) + eps);

#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int idx = tid + i * 256;
        if (idx < 640) {
            const std::uint32_t xw[4] = {xv[i].x, xv[i].y, xv[i].z, xv[i].w};
            const std::uint32_t ww[4] = {wv[i].x, wv[i].y, wv[i].z, wv[i].w};
            std::uint32_t ow[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float x0 = bf16_low_to_f32(xw[j]);
                const float x1 = bf16_high_to_f32(xw[j]);
                const float w0 = bf16_low_to_f32(ww[j]);
                const float w1 = bf16_high_to_f32(ww[j]);
                ow[j] = f32x2_to_bf16x2_bits((x0 * rrms) * w0, (x1 * rrms) * w1);
            }
            o_row[idx] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        }
    }
}

template <bool PDL_WAIT>
__global__ void __launch_bounds__(160) dspark_rmsnorm_bf16_5120_kernel(
    const std::uint16_t* __restrict__ x,
    std::uint64_t x_stride,
    const std::uint16_t* __restrict__ w,
    std::uint16_t* __restrict__ out,
    std::uint64_t out_stride,
    float eps,
    int T) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= T) return;

    const int tid = threadIdx.x;
    const uint4* w_row = reinterpret_cast<const uint4*>(w);
    // 160 threads x 4 uint4 (32 BF16/thread) = 5120 exact -> zero branches, 2x ILP, 12 CTAs/SM!
    const uint4 wv0 = __ldg(w_row + tid);
    const uint4 wv1 = __ldg(w_row + tid + 160);
    const uint4 wv2 = __ldg(w_row + tid + 320);
    const uint4 wv3 = __ldg(w_row + tid + 480);

    if constexpr (PDL_WAIT) {
        pdl_wait();
    }

    const uint4* x_row = reinterpret_cast<const uint4*>(x + static_cast<std::uint64_t>(row) * x_stride);
    uint4* o_row = reinterpret_cast<uint4*>(out + static_cast<std::uint64_t>(row) * out_stride);

    auto ld_u4_coherent = [](const uint4* addr) {
        uint4 v;
        asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(addr)
                     : "memory");
        return v;
    };
    const uint4 xv0 = ld_u4_coherent(x_row + tid);
    const uint4 xv1 = ld_u4_coherent(x_row + tid + 160);
    const uint4 xv2 = ld_u4_coherent(x_row + tid + 320);
    const uint4 xv3 = ld_u4_coherent(x_row + tid + 480);

    float sq = 0.0f;
    auto acc_sq = [&](uint4 v) {
        const std::uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float f0 = bf16_low_to_f32(words[j]);
            const float f1 = bf16_high_to_f32(words[j]);
            sq = fmaf(f0, f0, sq);
            sq = fmaf(f1, f1, sq);
        }
    };
    acc_sq(xv0);
    acc_sq(xv1);
    acc_sq(xv2);
    acc_sq(xv3);

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, off);
    }
    __shared__ float warp_sq[5];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) warp_sq[warp] = sq;
    __syncthreads();

    float tot = (lane < 5) ? warp_sq[lane] : 0.0f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        tot += __shfl_xor_sync(0xffffffffu, tot, off);
    }
    const float rrms = rsqrtf(tot * (1.0f / static_cast<float>(kHiddenSize)) + eps);

    auto emit = [&](int idx, uint4 xv, uint4 wv) {
        const std::uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
        const std::uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
        std::uint32_t ow[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float x0 = bf16_low_to_f32(xw[j]);
            const float x1 = bf16_high_to_f32(xw[j]);
            const float w0 = bf16_low_to_f32(ww[j]);
            const float w1 = bf16_high_to_f32(ww[j]);
            ow[j] = f32x2_to_bf16x2_bits((x0 * rrms) * w0, (x1 * rrms) * w1);
        }
        o_row[idx] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    };
    emit(tid, xv0, wv0);
    emit(tid + 160, xv1, wv1);
    emit(tid + 320, xv2, wv2);
    emit(tid + 480, xv3, wv3);
}

inline int align_up_int(int v, int a) {
    return ((v + a - 1) / a) * a;
}

inline constexpr int kDsparkActMaxT = 64;
__device__ std::uint8_t g_dspark_act_fp8[kDsparkActMaxT * 15360];
__device__ std::uint32_t g_dspark_act_scales[120 * 128];
__device__ float g_dspark_splitk_buf[128 * 2 * 1 * 16];
__device__ std::uint32_t g_dspark_splitk_counters[128];

inline ScratchPtrs get_dspark_scratch() {
    ScratchPtrs s{};
    TORCH_CHECK(cudaGetSymbolAddress(reinterpret_cast<void**>(&s.splitk_buf), g_dspark_splitk_buf) == cudaSuccess);
    TORCH_CHECK(cudaGetSymbolAddress(reinterpret_cast<void**>(&s.splitk_counters), g_dspark_splitk_counters) == cudaSuccess);
    return s;
}

template <int T_PAD, int CHUNKS, int STAGES, int CLUSTER_K, bool IS_E8M0, bool BLOCK_N_GE_32, bool PDL_TRIGGER>
void launch_dspark_skinny_inst(
    const CUtensorMap& wmap,
    const CUtensorMap& amap,
    const std::uint32_t* a_scales,
    const ScaleDesc& sd,
    std::uint16_t* out_ptr,
    int T,
    int T_aligned,
    int N,
    int K,
    cudaStream_t stream) {
    constexpr std::size_t kWScaleRows = BLOCK_N_GE_32 ? 2u : 64u;
    constexpr std::size_t kSmemBytes =
        static_cast<std::size_t>(STAGES) * (64u * 128u + T_PAD * 128u) +
        static_cast<std::size_t>(CHUNKS) * T_PAD * 4u +
        kWScaleRows * static_cast<std::size_t>(CHUNKS) * 16u +
        static_cast<std::size_t>(T_PAD) * 64u * 4u + 2048u;
    const int n_tiles = N / 64;
    const int m_tiles = (T + T_PAD - 1) / T_PAD;
    const dim3 grid(n_tiles * CLUSTER_K, m_tiles, 1);
    const dim3 block(128, 1, 1);
    auto* fn = attn_proj_qgmma_skinny_kernel<
        T_PAD, CHUNKS, STAGES, CLUSTER_K, IS_E8M0, BLOCK_N_GE_32, false, 0, true, PDL_TRIGGER>;
    static bool configured = false;
    configure_max_smem_once(fn, kSmemBytes, stream, configured);
    launch_sm90_kernel(
        fn, grid, block, kSmemBytes, stream, CLUSTER_K, true,
        wmap, amap, a_scales, sd, out_ptr, nullptr, nullptr, false, nullptr,
        T, T_aligned, N, K, N, 0, 0, 0);
}

template <int BM, int BN, int STAGES, bool IS_E8M0, bool BLOCK_N_GE_32, bool PDL_TRIGGER, bool ACT_BLK128 = false>
void launch_dspark_ws_inst(
    const CUtensorMap& amap,
    const CUtensorMap& bmap,
    const std::uint32_t* a_scales,
    const ScaleDesc& sd,
    std::uint16_t* out_ptr,
    int T,
    int T_aligned,
    int N,
    int K,
    cudaStream_t stream) {
    constexpr int kNumConsWgs = (BM == 128 || BN == 128) ? 2 : 1;
    constexpr std::size_t kSmemBytes =
        qgmma_ws_smem_bytes<BM, BN, STAGES, 0, ACT_BLK128, false>();
    const int m_tiles = (T + BM - 1) / BM;
    const int n_tiles = N / BN;
    const int total_units = m_tiles * n_tiles;
    constexpr int kMaxCtas = (BM == 64 && BN == 64) ? 264 : 132;
    const int num_ctas = (total_units < kMaxCtas) ? total_units : kMaxCtas;
    const dim3 grid(num_ctas, 1, 1);
    const dim3 block((1 + kNumConsWgs) * 128, 1, 1);
    auto* fn = attn_proj_qgmma_ws_kernel<
        BM, BN, STAGES, IS_E8M0, BLOCK_N_GE_32, false, 0, true, PDL_TRIGGER, ACT_BLK128>;
    static bool configured = false;
    configure_max_smem_once(fn, kSmemBytes, stream, configured);
    launch_sm90_kernel(
        fn, grid, block, kSmemBytes, stream, 1, true,
        amap, bmap, a_scales, sd, out_ptr, nullptr, nullptr, false, nullptr,
        T, T_aligned, N, K, N, 0, 0, 0);
}

template <bool IS_E8M0, bool WITH_NORM>
void launch_dspark_fp8_linear(
    const at::Tensor& x,
    const at::Tensor& weight,
    const ScaleDesc& sd,
    std::uint16_t* out_ptr,
    int T,
    int N,
    int K,
    cudaStream_t stream) {
    const auto* x_ptr = reinterpret_cast<const std::uint16_t*>(x.data_ptr());
    const auto* w_ptr = reinterpret_cast<const std::uint8_t*>(weight.data_ptr());

    // T == 1 && N <= 2048 (context_wkv_proj): vectorized W8A16 GEMV directly from BF16 activations (zero quant launch).
    // Larger N (main_proj N=5120, K=15360) and T >= 2 run faster on Skinny QGMMA.
    if (T == 1 && N <= 2048) {
        const ScratchPtrs scratch = get_dspark_scratch();
        const dim3 grid(N / 16, 2, 1);
        launch_maybe_pdl(
            attn_proj_gemv_kernel<1, IS_E8M0, 2, false, false, false, false, WITH_NORM>,
            grid, dim3(256, 1, 1), 0, stream, WITH_NORM,
            x_ptr, w_ptr, sd, scratch, out_ptr, nullptr, nullptr, nullptr,
            T, N, K, K, N, 0, 0.0f, nullptr, false, nullptr, 512, 448);
        return;
    }

    const int T_aligned = align_up_int(T, 128);
    at::Tensor x_fp8_dyn, x_sc_dyn;
    std::uint8_t* x_fp8_ptr = nullptr;
    std::uint32_t* x_sc_ptr = nullptr;
    if (static_cast<int64_t>(T) * K <= static_cast<int64_t>(kDsparkActMaxT) * 15360 &&
        static_cast<int64_t>(K / 128) * T_aligned <= 120 * 128) {
        TORCH_CHECK(cudaGetSymbolAddress(reinterpret_cast<void**>(&x_fp8_ptr), g_dspark_act_fp8) == cudaSuccess);
        TORCH_CHECK(cudaGetSymbolAddress(reinterpret_cast<void**>(&x_sc_ptr), g_dspark_act_scales) == cudaSuccess);
    } else {
        x_fp8_dyn = at::empty({T, K}, x.options().dtype(at::kByte));
        x_sc_dyn = at::empty({K / 128, T_aligned}, x.options().dtype(at::kInt));
        x_fp8_ptr = reinterpret_cast<std::uint8_t*>(x_fp8_dyn.data_ptr());
        x_sc_ptr = reinterpret_cast<std::uint32_t*>(x_sc_dyn.data_ptr());
    }

    const bool prealigned = (!IS_E8M0 && sd.is_transposed_k128);
    const bool use_blk128 = prealigned
        ? ((K == 5120 || K == 15360) && (T > 64))
        : ((T > 64) && (K == 5120 || K == 15360) &&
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
    } else if (T > 64) {
        const dim3 q_grid(K / 256, (T_aligned + 15) / 16, 1);
        launch_sm90_kernel(
            mxfp8_quant_act_wide_kernel<true, false>, q_grid, dim3(256, 1, 1), 0, stream, 1, false,
            x_ptr, x_fp8_ptr, x_sc_ptr, T, K, T_aligned);
    } else {
        const dim3 q_grid(K / 128, T_aligned / 8, 1);
        launch_sm90_kernel(
            mxfp8_quant_act_kernel<true>, q_grid, dim3(256, 1, 1), 0, stream, 1, false,
            x_ptr, x_fp8_ptr, x_sc_ptr, T, K, T_aligned);
    }

    const CUtensorMap wmap = make_fp8_tma_map(w_tma_ptr, N, K, 64, 128);
    const bool blk_ge_32 = (sd.bn_shift >= 5);

    auto dispatch = [&](auto blk_tag) {
        constexpr bool BLK = decltype(blk_tag)::value;
        auto dispatch_ws = [&](auto ws_e8_tag, auto b128_tag, const CUtensorMap& amap) {
            constexpr bool WS_E8 = decltype(ws_e8_tag)::value;
            constexpr bool B128 = decltype(b128_tag)::value;
            if (T <= 128) {
                launch_dspark_ws_inst<64, 64, 5, WS_E8, BLK, WITH_NORM, B128>(
                    amap, wmap, x_sc_ptr, sd_eff, out_ptr, T, T_aligned, N, K, stream);
            } else if (T >= 256 || (N >= 4096 && (N % 128 == 0))) {
                // High-T (and N=5120 T=129..255 where 128x64 hits 160 CTAs = 2 waves vs 128x128 80 CTAs = 1 wave!).
                launch_dspark_ws_inst<128, 128, 5, WS_E8, BLK, WITH_NORM, B128>(
                    amap, wmap, x_sc_ptr, sd_eff, out_ptr, T, T_aligned, N, K, stream);
            } else {
                launch_dspark_ws_inst<128, 64, 5, WS_E8, BLK, WITH_NORM, B128>(
                    amap, wmap, x_sc_ptr, sd_eff, out_ptr, T, T_aligned, N, K, stream);
            }
        };
        auto launch_ws_for = [&](const CUtensorMap& amap) {
            if constexpr (BLK) {
                if (prealigned) {
                    // Reuse kE8M0Rescale (WS_E8=true, B128=true) float4 transposed scale path directly!
                    dispatch_ws(std::true_type{}, std::true_type{}, amap);
                } else if (use_blk128) {
                    dispatch_ws(std::integral_constant<bool, IS_E8M0>{}, std::true_type{}, amap);
                } else {
                    dispatch_ws(std::integral_constant<bool, IS_E8M0>{}, std::false_type{}, amap);
                }
            } else {
                dispatch_ws(std::integral_constant<bool, IS_E8M0>{}, std::false_type{}, amap);
            }
        };
        if (K == 5120) {
            // context_wkv_proj (N=1536, K=5120) or generic K=5120 projection.
            if (T <= 64) {
                if (T <= 8) {
                    const CUtensorMap amap = make_fp8_tma_map(x_fp8_ptr, T, K, 8, 128);
                    launch_dspark_skinny_inst<8, 10, 10, 4, IS_E8M0, BLK, WITH_NORM>(
                        wmap, amap, x_sc_ptr, sd_eff, out_ptr, T, T_aligned, N, K, stream);
                } else if (T <= 16) {
                    const CUtensorMap amap = make_fp8_tma_map(x_fp8_ptr, T, K, 16, 128);
                    launch_dspark_skinny_inst<16, 10, 10, 4, IS_E8M0, BLK, WITH_NORM>(
                        wmap, amap, x_sc_ptr, sd_eff, out_ptr, T, T_aligned, N, K, stream);
                } else if (T <= 32) {
                    const CUtensorMap amap = make_fp8_tma_map(x_fp8_ptr, T, K, 32, 128);
                    launch_dspark_skinny_inst<32, 10, 10, 4, IS_E8M0, BLK, WITH_NORM>(
                        wmap, amap, x_sc_ptr, sd_eff, out_ptr, T, T_aligned, N, K, stream);
                } else {
                    // T=33..64: Skinny Cluster-K=4 gives 96 CTAs @ N=1536 (4x SM utilization vs WS 24 CTAs!).
                    const CUtensorMap amap = make_fp8_tma_map(x_fp8_ptr, T, K, 64, 128);
                    launch_dspark_skinny_inst<64, 10, 10, 4, IS_E8M0, BLK, WITH_NORM>(
                        wmap, amap, x_sc_ptr, sd_eff, out_ptr, T, T_aligned, N, K, stream);
                }
            } else {
                const CUtensorMap amap = make_fp8_tma_map(x_fp8_ptr, T, K, 64, 128);
                launch_ws_for(amap);
            }
        } else if (K == 15360) {
            // main_proj (N=5120, K=15360 = 120 chunks): Skinny Cluster-K=4 for T<=64, persistent WS for T>64!
            if (T <= 8) {
                const CUtensorMap amap = make_fp8_tma_map(x_fp8_ptr, T, K, 8, 128);
                launch_dspark_skinny_inst<8, 30, 6, 4, IS_E8M0, BLK, WITH_NORM>(
                    wmap, amap, x_sc_ptr, sd_eff, out_ptr, T, T_aligned, N, K, stream);
            } else if (T <= 16) {
                const CUtensorMap amap = make_fp8_tma_map(x_fp8_ptr, T, K, 16, 128);
                launch_dspark_skinny_inst<16, 30, 6, 4, IS_E8M0, BLK, WITH_NORM>(
                    wmap, amap, x_sc_ptr, sd_eff, out_ptr, T, T_aligned, N, K, stream);
            } else if (T <= 32) {
                const CUtensorMap amap = make_fp8_tma_map(x_fp8_ptr, T, K, 32, 128);
                launch_dspark_skinny_inst<32, 30, 6, 4, IS_E8M0, BLK, WITH_NORM>(
                    wmap, amap, x_sc_ptr, sd_eff, out_ptr, T, T_aligned, N, K, stream);
            } else if (T <= 64) {
                const CUtensorMap amap = make_fp8_tma_map(x_fp8_ptr, T, K, 64, 128);
                launch_dspark_skinny_inst<64, 30, 6, 4, IS_E8M0, BLK, WITH_NORM>(
                    wmap, amap, x_sc_ptr, sd_eff, out_ptr, T, T_aligned, N, K, stream);
            } else {
                const CUtensorMap amap = make_fp8_tma_map(x_fp8_ptr, T, K, 64, 128);
                launch_ws_for(amap);
            }
        } else {
            TORCH_CHECK(false, "dspark_fp8_linear: unsupported K=", K, " for T > 4 (expected 5120 or 15360)");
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
}

}  // namespace

// ---------------------------------------------------------------------------
// Public C++ entrypoints

at::Tensor engram_dequant_fp8_e8m0_to_bf16(
    const at::Tensor& packed,
    std::int64_t head_dim,
    const c10::optional<at::Tensor>& row_indices,
    const c10::optional<at::Tensor>& out,
    std::int64_t pad_rows,
    std::int64_t layer_idx) {
    TORCH_CHECK(packed.is_cuda() && packed.scalar_type() == at::kByte,
                "engram_dequant_fp8_e8m0_to_bf16: packed must be a CUDA uint8 tensor");
    TORCH_CHECK(head_dim > 0 && (head_dim % 32 == 0),
                "engram_dequant_fp8_e8m0_to_bf16: head_dim must be positive and divisible by 32, got ", head_dim);
    TORCH_CHECK(packed.dim() >= 1, "engram_dequant_fp8_e8m0_to_bf16: packed must be at least 1D");

    const int64_t bph = head_dim + head_dim / 32;
    TORCH_CHECK(packed.size(-1) == bph,
                "engram_dequant_fp8_e8m0_to_bf16: packed last dim ", packed.size(-1),
                " != head_dim + head_dim // 32 (", bph, ")");

    const bool has_indices = row_indices.has_value() && row_indices->defined();
    const bool has_out = out.has_value() && out->defined();
    const bool single_layer = (layer_idx >= 0);
    const bool structured = has_indices || has_out || pad_rows > 0 || single_layer;

    const int device = packed.get_device();
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device)).stream();
    at::Tensor packed_c = packed.contiguous();

    if (!structured) {
        std::vector<int64_t> out_shape(packed_c.sizes().begin(), packed_c.sizes().end());
        out_shape.back() = head_dim;
        at::Tensor dst = at::empty(out_shape, packed_c.options().dtype(at::kBFloat16));
        const int64_t num_heads = packed_c.numel() / bph;
        if (num_heads == 0) return dst;

        const int64_t chunks_per_head = head_dim / 8;
        const int cph_shift = ((chunks_per_head & (chunks_per_head - 1)) == 0)
            ? __builtin_ctzll(static_cast<unsigned long long>(chunks_per_head))
            : -1;
        const int64_t total_chunks = num_heads * chunks_per_head;
        const int64_t blocks = (total_chunks + 255) / 256;
        if ((bph & 3) == 0) {
            engram_dequant_flat_kernel<true><<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
                packed_c.data_ptr<std::uint8_t>(),
                reinterpret_cast<std::uint16_t*>(dst.data_ptr()),
                num_heads,
                static_cast<int>(head_dim),
                static_cast<int>(bph),
                cph_shift);
        } else {
            engram_dequant_flat_kernel<false><<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
                packed_c.data_ptr<std::uint8_t>(),
                reinterpret_cast<std::uint16_t*>(dst.data_ptr()),
                num_heads,
                static_cast<int>(head_dim),
                static_cast<int>(bph),
                cph_shift);
        }
        TORCH_CHECK(cudaGetLastError() == cudaSuccess, "engram_dequant_flat_kernel launch failed");
        return dst;
    }

    TORCH_CHECK(packed_c.dim() == 4,
                "engram_dequant_fp8_e8m0_to_bf16: structured gather/out/pad/layer_idx requires 4D packed [L, T, C, bph], got ",
                packed_c.dim(), "D");
    const int64_t L = packed_c.size(0);
    const int64_t T_in = packed_c.size(1);
    const int64_t C = packed_c.size(2);
    if (single_layer) {
        TORCH_CHECK(layer_idx < L,
                    "engram_dequant_fp8_e8m0_to_bf16: layer_idx=", layer_idx, " >= L=", L);
    }

    at::Tensor idx_c;
    bool idx_is_i64 = false;
    int64_t T_active = T_in;
    if (has_indices) {
        idx_c = row_indices->contiguous();
        TORCH_CHECK(idx_c.is_cuda() && idx_c.dim() == 1,
                    "engram_dequant_fp8_e8m0_to_bf16: row_indices must be 1D CUDA tensor");
        TORCH_CHECK(idx_c.scalar_type() == at::kInt || idx_c.scalar_type() == at::kLong,
                    "engram_dequant_fp8_e8m0_to_bf16: row_indices must be int32 or int64");
        idx_is_i64 = (idx_c.scalar_type() == at::kLong);
        T_active = idx_c.size(0);
    }

    at::Tensor dst;
    std::uint16_t* dst_ptr = nullptr;
    int64_t L_eff = single_layer ? 1 : L;
    const int64_t layer_src_offset = single_layer ? layer_idx : 0;
    int64_t T_out = T_active + std::max<int64_t>(0, pad_rows);
    int64_t T_copy = T_active;
    if (has_out) {
        dst = *out;
        TORCH_CHECK(dst.is_cuda() && dst.is_contiguous() && dst.scalar_type() == at::kBFloat16,
                    "engram_dequant_fp8_e8m0_to_bf16: out must be contiguous CUDA bfloat16");
        if (single_layer && dst.dim() == 2) {
            TORCH_CHECK(dst.size(1) == C * head_dim,
                        "engram_dequant_fp8_e8m0_to_bf16: 2D out.size(1) mismatch");
            T_out = dst.size(0);
            dst_ptr = reinterpret_cast<std::uint16_t*>(dst.data_ptr());
        } else {
            TORCH_CHECK(dst.dim() == 3 || dst.dim() == 4,
                        "engram_dequant_fp8_e8m0_to_bf16: out must be 2D (single_layer), 3D [L, T_out, C*D], or 4D [L, T_out, C, D]");
            if (dst.dim() == 3) {
                TORCH_CHECK(dst.size(2) == C * head_dim,
                            "engram_dequant_fp8_e8m0_to_bf16: out.size(2) mismatch");
            } else {
                TORCH_CHECK(dst.size(2) == C && dst.size(3) == head_dim,
                            "engram_dequant_fp8_e8m0_to_bf16: out shape mismatch");
            }
            T_out = dst.size(1);
            if (single_layer) {
                const int64_t dst_layer_slot = (dst.size(0) > layer_idx) ? layer_idx : 0;
                TORCH_CHECK(dst.size(0) > dst_layer_slot,
                            "engram_dequant_fp8_e8m0_to_bf16: empty out layer dim");
                dst_ptr = reinterpret_cast<std::uint16_t*>(dst.data_ptr()) +
                          dst_layer_slot * T_out * C * head_dim;
            } else {
                L_eff = std::min(L, dst.size(0));
                dst_ptr = reinterpret_cast<std::uint16_t*>(dst.data_ptr());
            }
        }
        if (pad_rows > 0) {
            T_copy = std::max<int64_t>(0, std::min(T_active, T_out - pad_rows));
        } else {
            T_copy = std::min(T_active, T_out);
        }
    } else {
        dst = at::empty({L_eff, T_out, C, head_dim}, packed_c.options().dtype(at::kBFloat16));
        dst_ptr = reinterpret_cast<std::uint16_t*>(dst.data_ptr());
    }

    if (L_eff == 0 || T_out == 0 || C == 0) return dst;

    const int64_t chunks_per_head = head_dim / 8;
    const int64_t chunks_per_row = C * chunks_per_head;
    const bool pow2_fast =
        (chunks_per_head > 0) && ((chunks_per_head & (chunks_per_head - 1)) == 0) &&
        (chunks_per_row > 0) && (chunks_per_row <= 256) && ((chunks_per_row & (chunks_per_row - 1)) == 0);
    const int cph_shift = pow2_fast ? __builtin_ctzll(static_cast<unsigned long long>(chunks_per_head)) : -1;
    const int cpr_shift = pow2_fast ? __builtin_ctzll(static_cast<unsigned long long>(chunks_per_row)) : -1;
    const int64_t total_chunks = L_eff * T_out * chunks_per_row;
    const int64_t blocks = (total_chunks + 255) / 256;
    const void* idx_ptr = has_indices ? idx_c.data_ptr() : nullptr;

    auto launch_4d = [&](auto aligned_tag, auto has_idx_tag, auto i64_tag) {
        constexpr bool A4 = decltype(aligned_tag)::value;
        constexpr bool HI = decltype(has_idx_tag)::value;
        constexpr bool I64 = decltype(i64_tag)::value;
        if (pow2_fast) {
            const int rows_per_block = 256 >> cpr_shift;
            const dim3 grid(
                static_cast<unsigned>((T_out + rows_per_block - 1) / rows_per_block),
                static_cast<unsigned>(L_eff),
                1u);
            engram_dequant_4d_fast_kernel<A4, HI, I64><<<grid, 256, 0, stream>>>(
                packed_c.data_ptr<std::uint8_t>(),
                idx_ptr,
                dst_ptr,
                layer_src_offset,
                T_in,
                T_copy,
                T_out,
                C,
                static_cast<int>(head_dim),
                static_cast<int>(bph),
                cph_shift,
                cpr_shift);
        } else {
            engram_dequant_4d_kernel<A4, HI, I64><<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
                packed_c.data_ptr<std::uint8_t>(),
                idx_ptr,
                dst_ptr,
                L_eff,
                layer_src_offset,
                T_in,
                T_copy,
                T_out,
                C,
                static_cast<int>(head_dim),
                static_cast<int>(bph));
        }
    };

    const bool aligned4 = ((bph & 3) == 0);
    if (aligned4) {
        if (!has_indices) {
            launch_4d(std::true_type{}, std::false_type{}, std::false_type{});
        } else if (!idx_is_i64) {
            launch_4d(std::true_type{}, std::true_type{}, std::false_type{});
        } else {
            launch_4d(std::true_type{}, std::true_type{}, std::true_type{});
        }
    } else {
        if (!has_indices) {
            launch_4d(std::false_type{}, std::false_type{}, std::false_type{});
        } else if (!idx_is_i64) {
            launch_4d(std::false_type{}, std::true_type{}, std::false_type{});
        } else {
            launch_4d(std::false_type{}, std::true_type{}, std::true_type{});
        }
    }
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "engram_dequant_4d_kernel launch failed");
    return dst;
}

void draft_seed_norm_rope_quant_insert(
    const at::Tensor& all_kv,
    const at::Tensor& norm_w0,
    const at::Tensor& norm_w1,
    const at::Tensor& norm_w2,
    double rms_eps,
    const at::Tensor& positions,
    const at::Tensor& cos_sin_cache,
    const at::Tensor& swa_ring0,
    const at::Tensor& swa_ring1,
    const at::Tensor& swa_ring2,
    const at::Tensor& req_slot_ids,
    const c10::optional<at::Tensor>& row_requests,
    const c10::optional<at::Tensor>& req_min_write_pos,
    std::int64_t ring_cap,
    std::int64_t ring_stride_bytes) {
    TORCH_CHECK(all_kv.is_cuda() && all_kv.scalar_type() == at::kBFloat16,
                "draft_seed_norm_rope_quant_insert: all_kv must be CUDA bfloat16");
    TORCH_CHECK((all_kv.dim() == 3 && all_kv.size(1) == 3 && all_kv.size(2) == kHeadDim) ||
                    (all_kv.dim() == 2 && all_kv.size(1) == 3 * kHeadDim),
                "draft_seed_norm_rope_quant_insert: all_kv must have shape [T, 3, 512] or [T, 1536]");
    const int64_t num_rows = all_kv.size(0);
    if (num_rows == 0) return;

    for (const at::Tensor* nw : {&norm_w0, &norm_w1, &norm_w2}) {
        TORCH_CHECK(nw->is_cuda() && nw->is_contiguous() && nw->scalar_type() == at::kBFloat16 &&
                        nw->numel() == kHeadDim,
                    "draft_seed_norm_rope_quant_insert: norm weights must be contiguous CUDA bfloat16 [512]");
    }
    for (const at::Tensor* r : {&swa_ring0, &swa_ring1, &swa_ring2}) {
        TORCH_CHECK(r->is_cuda() && r->is_contiguous() && r->scalar_type() == at::kByte,
                    "draft_seed_norm_rope_quant_insert: swa rings must be contiguous CUDA uint8");
    }
    TORCH_CHECK(positions.is_cuda() && positions.is_contiguous() &&
                    (positions.scalar_type() == at::kInt || positions.scalar_type() == at::kLong) &&
                    positions.numel() >= num_rows,
                "draft_seed_norm_rope_quant_insert: invalid positions");
    TORCH_CHECK(cos_sin_cache.is_cuda() && cos_sin_cache.is_contiguous() &&
                    cos_sin_cache.scalar_type() == at::kFloat && cos_sin_cache.dim() == 2 &&
                    cos_sin_cache.size(0) > 0 && cos_sin_cache.size(1) >= kRopeDim,
                "draft_seed_norm_rope_quant_insert: invalid cos_sin_cache");
    TORCH_CHECK(req_slot_ids.is_cuda() && req_slot_ids.is_contiguous() &&
                    (req_slot_ids.scalar_type() == at::kInt || req_slot_ids.scalar_type() == at::kLong),
                "draft_seed_norm_rope_quant_insert: invalid req_slot_ids");
    TORCH_CHECK(ring_cap > 0 && ring_stride_bytes >= ring_cap * kSwaRowBytes,
                "draft_seed_norm_rope_quant_insert: invalid ring geometry");

    const bool has_row_req = row_requests.has_value() && row_requests->defined();
    at::Tensor row_req_c;
    bool row_req_i64 = false;
    if (has_row_req) {
        row_req_c = row_requests->contiguous();
        TORCH_CHECK(row_req_c.is_cuda() &&
                        (row_req_c.scalar_type() == at::kInt || row_req_c.scalar_type() == at::kLong) &&
                        row_req_c.numel() >= num_rows,
                    "draft_seed_norm_rope_quant_insert: invalid row_requests");
        row_req_i64 = (row_req_c.scalar_type() == at::kLong);
    }

    const std::int32_t* min_pos_ptr = nullptr;
    at::Tensor min_pos_c;
    if (req_min_write_pos.has_value() && req_min_write_pos->defined()) {
        min_pos_c = req_min_write_pos->contiguous();
        TORCH_CHECK(min_pos_c.is_cuda() && min_pos_c.scalar_type() == at::kInt,
                    "draft_seed_norm_rope_quant_insert: req_min_write_pos must be CUDA int32");
        min_pos_ptr = min_pos_c.data_ptr<std::int32_t>();
    }

    const int device = all_kv.get_device();
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device)).stream();
    at::Tensor kv_c = all_kv.contiguous();

    const int64_t ring_mask = ((ring_cap & (ring_cap - 1)) == 0) ? (ring_cap - 1) : -1;
    draft_seed_norm_rope_quant_insert_kernel<<<static_cast<unsigned>(num_rows), 96, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(kv_c.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(norm_w0.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(norm_w1.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(norm_w2.data_ptr()),
        static_cast<float>(rms_eps),
        positions.data_ptr(),
        positions.scalar_type() == at::kLong,
        cos_sin_cache.data_ptr<float>(),
        cos_sin_cache.stride(0),
        cos_sin_cache.size(0),
        swa_ring0.data_ptr<std::uint8_t>(),
        swa_ring1.data_ptr<std::uint8_t>(),
        swa_ring2.data_ptr<std::uint8_t>(),
        req_slot_ids.data_ptr(),
        req_slot_ids.scalar_type() == at::kLong,
        has_row_req ? row_req_c.data_ptr() : nullptr,
        row_req_i64,
        has_row_req,
        min_pos_ptr,
        ring_cap,
        ring_mask,
        ring_stride_bytes,
        num_rows);
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "draft_seed_norm_rope_quant_insert_kernel launch failed");
}

at::Tensor dspark_rmsnorm_bf16(
    const at::Tensor& x,
    const at::Tensor& norm_weight,
    double eps,
    const c10::optional<at::Tensor>& out) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() == 2 && x.size(1) == kHiddenSize,
                "dspark_rmsnorm_bf16: x must be 2D CUDA bfloat16 [T, 5120]");
    TORCH_CHECK(norm_weight.is_cuda() && norm_weight.is_contiguous() &&
                    norm_weight.scalar_type() == at::kBFloat16 && norm_weight.numel() == kHiddenSize,
                "dspark_rmsnorm_bf16: norm_weight must be contiguous CUDA bfloat16 [5120]");

    const int64_t T = x.size(0);
    const int device = x.get_device();
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    at::Tensor dst = (out.has_value() && out->defined())
                         ? *out
                         : at::empty({T, kHiddenSize}, x.options());
    TORCH_CHECK(dst.is_cuda() && dst.scalar_type() == at::kBFloat16 && dst.dim() == 2 &&
                    dst.size(0) == T && dst.size(1) == kHiddenSize && dst.stride(1) == 1 &&
                    (dst.stride(0) % 8 == 0),
                "dspark_rmsnorm_bf16: invalid out tensor");
    if (T == 0) return dst;

    at::Tensor x_c = (x.stride(1) == 1 && (x.stride(0) % 8 == 0) &&
                      (reinterpret_cast<std::uintptr_t>(x.data_ptr()) % 16 == 0))
                         ? x
                         : x.contiguous();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device)).stream();
    if (T <= 1024) {
        dspark_rmsnorm_bf16_5120_small_kernel<false><<<static_cast<unsigned>(T), 256, 0, stream>>>(
            reinterpret_cast<const std::uint16_t*>(x_c.data_ptr()),
            static_cast<std::uint64_t>(x_c.stride(0)),
            reinterpret_cast<const std::uint16_t*>(norm_weight.data_ptr()),
            reinterpret_cast<std::uint16_t*>(dst.data_ptr()),
            static_cast<std::uint64_t>(dst.stride(0)),
            static_cast<float>(eps),
            static_cast<int>(T));
    } else {
        dspark_rmsnorm_bf16_5120_kernel<false><<<static_cast<unsigned>(T), 160, 0, stream>>>(
            reinterpret_cast<const std::uint16_t*>(x_c.data_ptr()),
            static_cast<std::uint64_t>(x_c.stride(0)),
            reinterpret_cast<const std::uint16_t*>(norm_weight.data_ptr()),
            reinterpret_cast<std::uint16_t*>(dst.data_ptr()),
            static_cast<std::uint64_t>(dst.stride(0)),
            static_cast<float>(eps),
            static_cast<int>(T));
    }
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "dspark_rmsnorm_bf16_5120_kernel launch failed");
    return dst;
}

at::Tensor dspark_fp8_linear(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& weight_scale,
    const c10::optional<at::Tensor>& norm_weight,
    double rms_eps) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda(), "dspark_fp8_linear: tensors must be on CUDA");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.dim() == 2,
                "dspark_fp8_linear: x must be 2D CUDA bfloat16");
    TORCH_CHECK(weight.scalar_type() == at::kFloat8_e4m3fn && weight.dim() == 2,
                "dspark_fp8_linear: weight must be 2D CUDA float8_e4m3fn");

    const int64_t T = x.size(0);
    const int64_t K = x.size(1);
    const int64_t N = weight.size(0);
    TORCH_CHECK(weight.size(1) == K, "dspark_fp8_linear: weight K mismatch");
    TORCH_CHECK(N > 0 && (N % 128 == 0) && K > 0 && (K % 256 == 0),
                "dspark_fp8_linear: N must be divisible by 128 and K by 256");

    const bool with_norm = norm_weight.has_value() && norm_weight->defined();
    if (with_norm) {
        TORCH_CHECK(N == kHiddenSize, "dspark_fp8_linear: fused norm requires N == 5120");
        TORCH_CHECK(norm_weight->is_cuda() && norm_weight->is_contiguous() &&
                        norm_weight->scalar_type() == at::kBFloat16 && norm_weight->numel() == kHiddenSize,
                    "dspark_fp8_linear: norm_weight must be contiguous CUDA bfloat16 [5120]");
    }

    const int device = x.get_device();
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    at::Tensor out = at::empty({T, N}, x.options());
    if (T == 0) return out;

    at::Tensor x_c = x.contiguous();
    at::Tensor w_c = weight.contiguous();
    at::Tensor s_c = weight_scale.contiguous();

    ScaleDesc sd{};
    const bool is_e8m0 = parse_scale_desc(s_c, static_cast<int>(N), static_cast<int>(K), sd);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device)).stream();
    auto* out_ptr = reinterpret_cast<std::uint16_t*>(out.data_ptr());

    if (is_e8m0) {
        if (with_norm) {
            launch_dspark_fp8_linear<true, true>(x_c, w_c, sd, out_ptr, static_cast<int>(T), static_cast<int>(N), static_cast<int>(K), stream);
        } else {
            launch_dspark_fp8_linear<true, false>(x_c, w_c, sd, out_ptr, static_cast<int>(T), static_cast<int>(N), static_cast<int>(K), stream);
        }
    } else {
        if (with_norm) {
            launch_dspark_fp8_linear<false, true>(x_c, w_c, sd, out_ptr, static_cast<int>(T), static_cast<int>(N), static_cast<int>(K), stream);
        } else {
            launch_dspark_fp8_linear<false, false>(x_c, w_c, sd, out_ptr, static_cast<int>(T), static_cast<int>(N), static_cast<int>(K), stream);
        }
    }

    if (with_norm) {
        if (T <= 1024) {
            launch_maybe_pdl(
                dspark_rmsnorm_bf16_5120_small_kernel<true>,
                dim3(static_cast<unsigned>(T), 1u, 1u),
                dim3(256u, 1u, 1u),
                0,
                stream,
                true,
                out_ptr,
                static_cast<std::uint64_t>(kHiddenSize),
                reinterpret_cast<const std::uint16_t*>(norm_weight->data_ptr()),
                out_ptr,
                static_cast<std::uint64_t>(kHiddenSize),
                static_cast<float>(rms_eps),
                static_cast<int>(T));
        } else {
            launch_maybe_pdl(
                dspark_rmsnorm_bf16_5120_kernel<true>,
                dim3(static_cast<unsigned>(T), 1u, 1u),
                dim3(160u, 1u, 1u),
                0,
                stream,
                true,
                out_ptr,
                static_cast<std::uint64_t>(kHiddenSize),
                reinterpret_cast<const std::uint16_t*>(norm_weight->data_ptr()),
                out_ptr,
                static_cast<std::uint64_t>(kHiddenSize),
                static_cast<float>(rms_eps),
                static_cast<int>(T));
        }
    }
    return out;
}

}  // namespace keel_deepseek_v41
