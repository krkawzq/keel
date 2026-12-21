// SM90a-native vectorized MXFP4 quantization kernels for Lightning Indexer Q and K.
// Matches vLLM's `indexer_k_norm_rope_store(..., use_fp4_cache=True)` and
// `fused_indexer_q_rope_quant(..., use_fp4=True)` bit-for-bit without requiring
// Blackwell SM100 `cvt.e2m1x2` PTX instructions.

#include "indexer/indexer_c1_rescore.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace keel_deepseek_v41::indexer {
namespace {

inline constexpr int kHeadDim = 128;
inline constexpr int kHalfRope = 32;
inline constexpr int kHeads = 32;
inline constexpr float kE2m1Max = 6.0f;
inline constexpr float kAmaxFloor = 6.0f * 1.1754943508222875e-38f;  // 6 * 2^-126

__device__ __forceinline__ float bf16_lo(std::uint32_t packed) {
    return __uint_as_float(packed << 16);
}

__device__ __forceinline__ float bf16_hi(std::uint32_t packed) {
    return __uint_as_float(packed & 0xffff0000u);
}

__device__ __forceinline__ float bf16_roundtrip(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

// Round-to-nearest-even E2M1 code for y in [-6, 6]. Zero takes positive sign.
__device__ __forceinline__ std::uint32_t e2m1_rn(float y) {
    const float a = fabsf(y);
    const std::uint32_t m =
        static_cast<std::uint32_t>(a > 0.25f) +
        static_cast<std::uint32_t>(a >= 0.75f) +
        static_cast<std::uint32_t>(a > 1.25f) +
        static_cast<std::uint32_t>(a >= 1.75f) +
        static_cast<std::uint32_t>(a > 2.5f) +
        static_cast<std::uint32_t>(a >= 3.5f) +
        static_cast<std::uint32_t>(a > 5.0f);
    return (y < 0.0f && m != 0u) ? (8u | m) : m;
}

// Biased UE8M0 scale exponent: ceil(log2(max(amax, 6*2^-126) / 6)) + 127, clamped [1, 254].
__device__ __forceinline__ std::uint32_t compute_ue8m0(float amax) {
    const float clamped = fmaxf(amax, kAmaxFloor);
    const float ratio = clamped * (1.0f / kE2m1Max);
    const std::uint32_t bits = __float_as_uint(ratio);
    const std::uint32_t exp = ((bits + 0x7fffffu) >> 23) & 0xffu;
    return min(max(exp, 1u), 254u);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float group8_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

__device__ __forceinline__ std::uint32_t pack8_e2m1(const float (&v)[8], float inv_scale) {
    std::uint32_t word = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float y = fminf(fmaxf(v[i] * inv_scale, -kE2m1Max), kE2m1Max);
        word |= e2m1_rn(y) << (4 * i);
    }
    return word;
}

__device__ __forceinline__ void quantize_4groups_warp(float x0,
                                                      float x1,
                                                      float x2,
                                                      float x3,
                                                      int lane,
                                                      std::uint8_t* out_64_bytes,
                                                      std::uint32_t& packed_scales_out) {
    const float local_max = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
    const float amax = group8_reduce_max(local_max);
    const std::uint32_t ue8m0 = compute_ue8m0(amax);
    const float inv_scale = __uint_as_float((254u - ue8m0) << 23);

    const std::uint32_t c0 = e2m1_rn(fminf(fmaxf(x0 * inv_scale, -kE2m1Max), kE2m1Max));
    const std::uint32_t c1 = e2m1_rn(fminf(fmaxf(x1 * inv_scale, -kE2m1Max), kE2m1Max));
    const std::uint32_t c2 = e2m1_rn(fminf(fmaxf(x2 * inv_scale, -kE2m1Max), kE2m1Max));
    const std::uint32_t c3 = e2m1_rn(fminf(fmaxf(x3 * inv_scale, -kE2m1Max), kE2m1Max));

    const std::uint16_t b01 = static_cast<std::uint16_t>((c0 | (c1 << 4)) | ((c2 | (c3 << 4)) << 8));
    reinterpret_cast<std::uint16_t*>(out_64_bytes)[lane] = b01;

    const std::uint32_t s0 = __shfl_sync(0xffffffffu, ue8m0, 0);
    const std::uint32_t s1 = __shfl_sync(0xffffffffu, ue8m0, 8);
    const std::uint32_t s2 = __shfl_sync(0xffffffffu, ue8m0, 16);
    const std::uint32_t s3 = __shfl_sync(0xffffffffu, ue8m0, 24);
    packed_scales_out = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
}

// 8 warps per CTA -> 8 tokens per CTA; each lane owns 4 contiguous channels.
__global__ void __launch_bounds__(256)
indexer_k_norm_rope_mxfp4_store_kernel(IndexerKStoreParams p) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const std::int64_t tok = static_cast<std::int64_t>(blockIdx.x) * 8 + warp;
    if (tok >= p.num_tokens) return;

    const std::int64_t slot = p.slot_is_i64 ? p.slot_mapping_i64[tok]
                                            : static_cast<std::int64_t>(p.slot_mapping_i32[tok]);
    if (slot < 0) return;

    const std::int64_t pos = p.pos_is_i64 ? p.positions_i64[tok]
                                          : static_cast<std::int64_t>(p.positions_i32[tok]);
    if (pos < 0 || ((pos + 1) % p.compress_ratio != 0)) return;
    const std::int64_t comp_pos = (pos / p.compress_ratio) * p.compress_ratio;
    if (comp_pos < 0 || comp_pos >= p.cos_sin_rows) return;

    const __nv_bfloat16* k_row = p.k_pre + tok * p.k_pre_row_stride;
    const uint2 raw = *reinterpret_cast<const uint2*>(k_row + 4 * lane);
    float x0 = bf16_lo(raw.x);
    float x1 = bf16_hi(raw.x);
    float x2 = bf16_lo(raw.y);
    float x3 = bf16_hi(raw.y);

    const float sq = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, x3 * x3)));
    const float variance = warp_reduce_sum(sq) * (1.0f / static_cast<float>(kHeadDim));
    const float rrms = rsqrtf(variance + p.rms_norm_eps);

    float w0, w1, w2, w3;
    if (p.weight_is_bf16) {
        const uint2 rw = *reinterpret_cast<const uint2*>(p.rms_weight_bf16 + 4 * lane);
        w0 = bf16_lo(rw.x);
        w1 = bf16_hi(rw.x);
        w2 = bf16_lo(rw.y);
        w3 = bf16_hi(rw.y);
    } else {
        const float4 rw = *reinterpret_cast<const float4*>(p.rms_weight_f32 + 4 * lane);
        w0 = rw.x;
        w1 = rw.y;
        w2 = rw.z;
        w3 = rw.w;
    }

    x0 = bf16_roundtrip(x0 * rrms * w0);
    x1 = bf16_roundtrip(x1 * rrms * w1);
    x2 = bf16_roundtrip(x2 * rrms * w2);
    x3 = bf16_roundtrip(x3 * rrms * w3);

    if (lane >= 16) {
        const std::int64_t comp_pos = (pos / p.compress_ratio) * p.compress_ratio;
        const float* cs_row = p.cos_sin_cache + comp_pos * p.cos_sin_row_stride;
        const int pair0 = (lane - 16) * 2;
        const float2 c01 = *reinterpret_cast<const float2*>(cs_row + pair0);
        const float2 s01 = *reinterpret_cast<const float2*>(cs_row + kHalfRope + pair0);
        const float r0 = bf16_roundtrip(x0 * c01.x - x1 * s01.x);
        const float r1 = bf16_roundtrip(x1 * c01.x + x0 * s01.x);
        const float r2 = bf16_roundtrip(x2 * c01.y - x3 * s01.y);
        const float r3 = bf16_roundtrip(x3 * c01.y + x2 * s01.y);
        x0 = r0;
        x1 = r1;
        x2 = r2;
        x3 = r3;
    }

    const std::int64_t page_idx = slot / p.tokens_per_page;
    if (page_idx < 0 || page_idx >= p.num_pages) return;
    const std::int64_t in_page = slot % p.tokens_per_page;
    std::uint8_t* page_ptr = p.k_cache + page_idx * p.k_page_stride_bytes;
    std::uint8_t* val_ptr = page_ptr + in_page * 64;
    std::uint8_t* scale_ptr = page_ptr + static_cast<std::int64_t>(p.tokens_per_page) * 64 + in_page * 4;

    std::uint32_t packed_sc = 0u;
    quantize_4groups_warp(x0, x1, x2, x3, lane, val_ptr, packed_sc);
    if (lane == 0) {
        *reinterpret_cast<std::uint32_t*>(scale_ptr) = packed_sc;
        if (p.env_valid != nullptr) {
            p.env_valid[page_idx] = 0u;
        }
    }
}

// Low-latency small-T path (T <= 64): 4 warps/CTA, 1 warp per (token, head), zero __syncthreads().
__global__ void __launch_bounds__(128)
indexer_q_rope_mxfp4_quant_small_kernel(IndexerQQuantParams p) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const std::int64_t th = static_cast<std::int64_t>(blockIdx.x) * 4 + warp;
    const std::int64_t total_th = static_cast<std::int64_t>(p.num_tokens) * kHeads;
    if (th >= total_th) return;

    const std::int64_t tok = th >> 5;
    const int head = static_cast<int>(th & 31);

    const __nv_bfloat16* q_head = p.q_in + tok * p.q_in_row_stride + head * p.q_in_head_stride;
    const uint2 raw = *reinterpret_cast<const uint2*>(q_head + 4 * lane);
    float x0 = bf16_lo(raw.x);
    float x1 = bf16_hi(raw.x);
    float x2 = bf16_lo(raw.y);
    float x3 = bf16_hi(raw.y);

    if (lane >= 16) {
        const std::int64_t pos = p.pos_is_i64 ? p.positions_i64[tok]
                                              : static_cast<std::int64_t>(p.positions_i32[tok]);
        if (pos >= 0 && pos < p.cos_sin_rows) {
            const float* cs_row = p.cos_sin_cache + pos * p.cos_sin_row_stride;
            const int pair0 = (lane - 16) * 2;
            const float2 c01 = *reinterpret_cast<const float2*>(cs_row + pair0);
            const float2 s01 = *reinterpret_cast<const float2*>(cs_row + kHalfRope + pair0);
            const float r0 = bf16_roundtrip(x0 * c01.x - x1 * s01.x);
            const float r1 = bf16_roundtrip(x1 * c01.x + x0 * s01.x);
            const float r2 = bf16_roundtrip(x2 * c01.y - x3 * s01.y);
            const float r3 = bf16_roundtrip(x3 * c01.y + x2 * s01.y);
            x0 = r0;
            x1 = r1;
            x2 = r2;
            x3 = r3;
        } else {
            x0 = 0.0f;
            x1 = 0.0f;
            x2 = 0.0f;
            x3 = 0.0f;
        }
    }

    std::uint8_t* out_packed = p.q_packed + tok * p.q_packed_row_stride + head * 64;
    std::uint32_t packed_sc = 0u;
    quantize_4groups_warp(x0, x1, x2, x3, lane, out_packed, packed_sc);
    if (lane == 0) {
        p.q_scales[tok * p.q_scales_row_stride + head] = packed_sc;
        const float w = p.weights_is_bf16
                            ? __bfloat162float(p.weights_in_bf16[tok * p.weights_in_row_stride + head])
                            : p.weights_in_f32[tok * p.weights_in_row_stride + head];
        p.weights_out[tok * p.weights_out_row_stride + head] = w * p.softmax_scale * p.head_scale;
    }
}

// High-bandwidth path (T > 64): 1 CTA = 1 token (256 threads = 32 heads x 8 lanes/head).
// Loads cos/sin once per token into SMEM, reads Q with 128-bit uint4 loads, reduces
// 32-element group amax in 1 shuffle, and writes packed FP4 with 64-bit uint2 stores.
__global__ void __launch_bounds__(256)
indexer_q_rope_mxfp4_quant_token_kernel(IndexerQQuantParams p) {
    __shared__ float cs_smem[64];

    const std::int64_t tok = static_cast<std::int64_t>(blockIdx.x);
    if (tok >= p.num_tokens) return;

    const int tid = threadIdx.x;
    if (tid < 64) {
        const std::int64_t pos = p.pos_is_i64 ? p.positions_i64[tok]
                                              : static_cast<std::int64_t>(p.positions_i32[tok]);
        cs_smem[tid] = (pos >= 0 && pos < p.cos_sin_rows)
                           ? p.cos_sin_cache[pos * p.cos_sin_row_stride + tid]
                           : 0.0f;
    }
    __syncthreads();

    const int head = tid >> 3;   // 0..31
    const int sub = tid & 7;     // 0..7 (16 contiguous channels per lane)

    const __nv_bfloat16* q_head = p.q_in + tok * p.q_in_row_stride + head * p.q_in_head_stride;
    const uint4 r0 = reinterpret_cast<const uint4*>(q_head)[2 * sub];
    const uint4 r1 = reinterpret_cast<const uint4*>(q_head)[2 * sub + 1];

    float v0[8] = {
        bf16_lo(r0.x), bf16_hi(r0.x), bf16_lo(r0.y), bf16_hi(r0.y),
        bf16_lo(r0.z), bf16_hi(r0.z), bf16_lo(r0.w), bf16_hi(r0.w),
    };
    float v1[8] = {
        bf16_lo(r1.x), bf16_hi(r1.x), bf16_lo(r1.y), bf16_hi(r1.y),
        bf16_lo(r1.z), bf16_hi(r1.z), bf16_lo(r1.w), bf16_hi(r1.w),
    };

    if (sub >= 4) {
        const int pair_base = (sub - 4) * 8;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float c = cs_smem[pair_base + k];
            const float s = cs_smem[kHalfRope + pair_base + k];
            const float a = v0[2 * k];
            const float b = v0[2 * k + 1];
            v0[2 * k] = bf16_roundtrip(a * c - b * s);
            v0[2 * k + 1] = bf16_roundtrip(b * c + a * s);
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float c = cs_smem[pair_base + 4 + k];
            const float s = cs_smem[kHalfRope + pair_base + 4 + k];
            const float a = v1[2 * k];
            const float b = v1[2 * k + 1];
            v1[2 * k] = bf16_roundtrip(a * c - b * s);
            v1[2 * k + 1] = bf16_roundtrip(b * c + a * s);
        }
    }

    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        amax = fmaxf(amax, fabsf(v0[i]));
        amax = fmaxf(amax, fabsf(v1[i]));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    const std::uint32_t ue8m0 = compute_ue8m0(amax);
    const float inv_scale = __uint_as_float((254u - ue8m0) << 23);

    const uint2 packed8 = make_uint2(pack8_e2m1(v0, inv_scale), pack8_e2m1(v1, inv_scale));
    std::uint8_t* out_packed = p.q_packed + tok * p.q_packed_row_stride + head * 64;
    reinterpret_cast<uint2*>(out_packed)[sub] = packed8;

    const std::uint32_t s1 = __shfl_xor_sync(0xffffffffu, ue8m0, 2);
    const std::uint32_t s2 = __shfl_xor_sync(0xffffffffu, ue8m0, 4);
    const std::uint32_t s3 = __shfl_xor_sync(0xffffffffu, ue8m0, 6);
    if (sub == 0) {
        p.q_scales[tok * p.q_scales_row_stride + head] =
            ue8m0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
        const float w = p.weights_is_bf16
                            ? __bfloat162float(p.weights_in_bf16[tok * p.weights_in_row_stride + head])
                            : p.weights_in_f32[tok * p.weights_in_row_stride + head];
        p.weights_out[tok * p.weights_out_row_stride + head] = w * p.softmax_scale * p.head_scale;
    }
}

// 1 CTA per row, 128 threads: vectorized int4 writes of short-context indices
// [0..count) with -1 padding for topk_indices_out and 0 padding for packed topk_positions_out.
__global__ void __launch_bounds__(128)
fill_short_context_packed_topk_kernel(FillShortCtxPackedTopkParams p) {
    const std::int32_t row = static_cast<std::int32_t>(blockIdx.x);
    if (row >= p.num_rows) return;
    const std::int64_t pos = p.pos_is_i64 ? p.positions_i64[row]
                                          : static_cast<std::int64_t>(p.positions_i32[row]);
    std::int64_t num_comp = (pos + 1) / static_cast<std::int64_t>(p.compress_ratio);
    if (num_comp < 0) num_comp = 0;
    if (num_comp > p.top_k) num_comp = p.top_k;
    const std::int32_t count = static_cast<std::int32_t>(num_comp);

    const std::int32_t tid = static_cast<std::int32_t>(threadIdx.x);
    if (tid == 0 && p.topk_counts_out != nullptr) {
        p.topk_counts_out[row] = count;
    }

    std::int32_t* idx_row = (p.topk_indices_out != nullptr)
                                ? (p.topk_indices_out + static_cast<std::int64_t>(row) * p.topk_indices_row_stride)
                                : nullptr;
    std::int32_t* pos_row = (p.topk_positions_out != nullptr)
                                ? (p.topk_positions_out + static_cast<std::int64_t>(row) * p.topk_positions_row_stride)
                                : nullptr;

    if ((p.top_k & 3) == 0 &&
        (idx_row == nullptr || (reinterpret_cast<std::uintptr_t>(idx_row) & 15u) == 0u) &&
        (pos_row == nullptr || (reinterpret_cast<std::uintptr_t>(pos_row) & 15u) == 0u)) {
        const std::int32_t vec_cols = p.top_k >> 2;
        for (std::int32_t v = tid; v < vec_cols; v += 128) {
            const std::int32_t base = v << 2;
            const std::int32_t c0 = base;
            const std::int32_t c1 = base + 1;
            const std::int32_t c2 = base + 2;
            const std::int32_t c3 = base + 3;
            if (idx_row != nullptr) {
                reinterpret_cast<int4*>(idx_row)[v] = make_int4(
                    c0 < count ? c0 : -1,
                    c1 < count ? c1 : -1,
                    c2 < count ? c2 : -1,
                    c3 < count ? c3 : -1);
            }
            if (pos_row != nullptr) {
                reinterpret_cast<int4*>(pos_row)[v] = make_int4(
                    c0 < count ? c0 : 0,
                    c1 < count ? c1 : 0,
                    c2 < count ? c2 : 0,
                    c3 < count ? c3 : 0);
            }
        }
        return;
    }

    for (std::int32_t c = tid; c < p.top_k; c += 128) {
        if (idx_row != nullptr) idx_row[c] = (c < count) ? c : -1;
        if (pos_row != nullptr) pos_row[c] = (c < count) ? c : 0;
    }
}

}  // namespace

cudaError_t launch_indexer_k_norm_rope_mxfp4_store(const IndexerKStoreParams& params,
                                                   cudaStream_t stream) {
    if (params.num_tokens <= 0) return cudaSuccess;
    const unsigned grid = static_cast<unsigned>((params.num_tokens + 7) / 8);
    indexer_k_norm_rope_mxfp4_store_kernel<<<grid, 256, 0, stream>>>(params);
    return cudaGetLastError();
}

cudaError_t launch_indexer_q_rope_mxfp4_quant(const IndexerQQuantParams& params,
                                              cudaStream_t stream) {
    if (params.num_tokens <= 0) return cudaSuccess;
    if (params.num_tokens <= 64) {
        const std::int64_t total_th = static_cast<std::int64_t>(params.num_tokens) * kHeads;
        const unsigned grid = static_cast<unsigned>((total_th + 3) / 4);
        indexer_q_rope_mxfp4_quant_small_kernel<<<grid, 128, 0, stream>>>(params);
        return cudaGetLastError();
    }
    const unsigned grid = static_cast<unsigned>(params.num_tokens);
    indexer_q_rope_mxfp4_quant_token_kernel<<<grid, 256, 0, stream>>>(params);
    return cudaGetLastError();
}

cudaError_t launch_fill_short_context_packed_topk(const FillShortCtxPackedTopkParams& params,
                                                  cudaStream_t stream) {
    if (params.num_rows <= 0 || params.top_k <= 0) return cudaSuccess;
    fill_short_context_packed_topk_kernel<<<static_cast<unsigned>(params.num_rows), 128, 0, stream>>>(params);
    return cudaGetLastError();
}

}  // namespace keel_deepseek_v41::indexer

#include "indexer/indexer_page_envelope_build.cuh"
