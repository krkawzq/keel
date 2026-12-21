// Planar SWA MXFP8 and B1 NVFP4 KV write/commit CUDA kernels for Keel DeepSeek V4.1.

#include "kv_ops/kv_ops.h"

#include "common/keel_deepseek_v41_contract.h"
#include "common/kv_format.cuh"
#include "common/batch_context.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace keel_deepseek_v41 {
namespace {

namespace nvfp4_kv = deepseek_v41::kernels::sm90a::nvfp4_kv;
using SwaFormat = deepseek_v41::state::cache::Mxfp8Row512;
using Nvfp4Format = deepseek_v41::state::cache::Nvfp4Row512;

static_assert(SwaFormat::kChannels == kHeadDim);
static_assert(SwaFormat::kDataBytes == kSwaDataBytes);
static_assert(SwaFormat::kScaleBytes == kSwaScaleBytes);
static_assert(Nvfp4Format::kChannels == kHeadDim);
static_assert(Nvfp4Format::kDataBytes == kNvfp4DataBytes);
static_assert(Nvfp4Format::kScaleBytes == kNvfp4ScaleBytes);

constexpr int kWarpSize = 32;
constexpr int kRopePairs = kRopeDim / 2;  // 32

__device__ __forceinline__ float bf16_low(std::uint32_t pair) {
    return __uint_as_float(pair << 16);
}

__device__ __forceinline__ float bf16_high(std::uint32_t pair) {
    return __uint_as_float(pair & 0xffff0000u);
}

__device__ __forceinline__ float round_bf16(float value) {
    return __bfloat162float(__float2bfloat16_rn(value));
}

__device__ __forceinline__ __nv_bfloat162 rotate_pair(float x, float y, float c, float s) {
    return __floats2bfloat162_rn(fmaf(-y, s, x * c), fmaf(x, s, y * c));
}

// UE8M0 scale exponent: smallest power of two at or above max(amax, 1e-4) / 448.
__device__ __forceinline__ unsigned e4m3_scale_exponent(float amax) {
    const unsigned bits = __float_as_uint(fmaxf(amax, 1.0e-4f) * (1.0f / 448.0f));
    return (bits >> 23) + ((bits & 0x007fffffu) != 0);
}

__device__ __forceinline__ float inverse_power_of_two(unsigned exponent) {
    return __uint_as_float((254u - exponent) << 23);
}

__device__ __forceinline__ int64_t fast_mod_pos(int64_t pos, int64_t cap, int64_t cap_mask) {
    if (cap_mask >= 0) return pos & cap_mask;
    if (pos <= 0x7fffffffLL && cap <= 0x7fffffffLL) {
        return static_cast<int64_t>(static_cast<std::uint32_t>(pos) % static_cast<std::uint32_t>(cap));
    }
    return pos % cap;
}

// Per-channel FP32 2-element softmax pooling
// using 1 expf and 1 IEEE division (result is immediately BF16-rounded).
__device__ __forceinline__ float pool_pair(float kv0, float gate0, float kv1, float gate1) {
    const bool g0_ge = (gate0 >= gate1);
    const float diff = g0_ge ? (gate1 - gate0) : (gate0 - gate1);
    const float e_small = expf(diff);
    const float s = 1.0f + e_small;
    const float w_big = __fdiv_rn(1.0f, s);
    const float w_small = __fmul_rn(e_small, w_big);
    const float w0 = g0_ge ? w_big : w_small;
    const float w1 = g0_ge ? w_small : w_big;
    return __fadd_rn(__fmul_rn(kv0, w0), __fmul_rn(kv1, w1));
}

// Exact E2M1 code for BF16-rounded x with precomputed group thresholds (bit-exact with nvfp4_code).
__device__ __forceinline__ std::uint32_t nvfp4_code_precomp(
    float x,
    float t0, float t1, float t2, float t3, float t4, float t5, float t6) {
    const float a = fabsf(x);
    const std::uint32_t m =
        (a > t0) + (a >= t1) + (a > t2) + (a >= t3) +
        (a > t4) + (a >= t5) + (a > t6);
    return (x < 0.0f && m != 0) ? (m | 8u) : m;
}

// Pack 8 consecutive E2M1 codes (channels 8*w .. 8*w+7) into one B1-codec 32-bit word without shuffles.
__device__ __forceinline__ std::uint32_t pack_b1_word_8(const std::uint32_t c[8]) {
    std::uint32_t word = 0u;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const std::uint32_t lo = ((c[j] & 8u) << 4) | ((c[j] & 7u) << 2);
        const std::uint32_t hi = ((c[j + 4] & 4u) << 4) | ((c[j + 4] & 8u) << 2) | (c[j + 4] & 3u);
        word |= (lo | hi) << (8 * j);
    }
    return word;
}

__device__ __forceinline__ std::uint8_t nvfp4_scale_bits(float amax) {
    const float scaled = __fdiv_rn(fmaxf(amax, nvfp4_kv::kAmaxFloor), nvfp4_kv::kE2m1Max);
    return static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(scaled, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ float e4m3_to_float(std::uint8_t bits) {
    __nv_fp8_e4m3 v;
    v.__x = bits;
    return static_cast<float>(v);
}

// 1-pass 16-ch/lane vectorized MXFP8 quantize+store (1 shuffle, 1 uint4 store).
template <bool Aligned16>
__device__ __forceinline__ void warp_swa_rope_quant_store_vec16(
    const __nv_bfloat16* __restrict__ kv_row,
    const float* __restrict__ rope_row,
    std::uint8_t* __restrict__ dst_data,
    std::uint8_t* __restrict__ dst_scales,
    int lane) {
    float f[16];
    if constexpr (Aligned16) {
        const uint4* kv_u4 = reinterpret_cast<const uint4*>(kv_row);
        const uint4 v0 = __ldg(kv_u4 + lane * 2 + 0);
        const uint4 v1 = __ldg(kv_u4 + lane * 2 + 1);
        const std::uint32_t words[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            f[2 * i + 0] = bf16_low(words[i]);
            f[2 * i + 1] = bf16_high(words[i]);
        }
    } else {
        const __nv_bfloat16* kv_bf16 = kv_row + lane * 16;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            f[i] = __bfloat162float(__ldg(kv_bf16 + i));
        }
    }

    if (lane >= 28) {
        const int pair_base = (lane - 28) * 8;
        float cs[8];
        float sn[8];
        if constexpr (Aligned16) {
            const float4 c0 = __ldg(reinterpret_cast<const float4*>(rope_row + pair_base));
            const float4 c1 = __ldg(reinterpret_cast<const float4*>(rope_row + pair_base + 4));
            const float4 s0 = __ldg(reinterpret_cast<const float4*>(rope_row + kRopePairs + pair_base));
            const float4 s1 = __ldg(reinterpret_cast<const float4*>(rope_row + kRopePairs + pair_base + 4));
            cs[0] = c0.x; cs[1] = c0.y; cs[2] = c0.z; cs[3] = c0.w;
            cs[4] = c1.x; cs[5] = c1.y; cs[6] = c1.z; cs[7] = c1.w;
            sn[0] = s0.x; sn[1] = s0.y; sn[2] = s0.z; sn[3] = s0.w;
            sn[4] = s1.x; sn[5] = s1.y; sn[6] = s1.z; sn[7] = s1.w;
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                cs[i] = __ldg(rope_row + pair_base + i);
                sn[i] = __ldg(rope_row + kRopePairs + pair_base + i);
            }
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const __nv_bfloat162 rot = rotate_pair(f[2 * i], f[2 * i + 1], cs[i], sn[i]);
            f[2 * i + 0] = __low2float(rot);
            f[2 * i + 1] = __high2float(rot);
        }
    }

    float amax = fmaxf(fabsf(f[0]), fabsf(f[1]));
    #pragma unroll
    for (int i = 2; i < 16; i += 2) {
        amax = fmaxf(amax, fmaxf(fabsf(f[i]), fabsf(f[i + 1])));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    const unsigned scale = e4m3_scale_exponent(amax);
    const float inv = inverse_power_of_two(scale);

    std::uint32_t packed[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const std::uint16_t lo =
            __nv_cvt_float2_to_fp8x2(make_float2(f[4 * i + 0] * inv, f[4 * i + 1] * inv), __NV_SATFINITE, __NV_E4M3);
        const std::uint16_t hi =
            __nv_cvt_float2_to_fp8x2(make_float2(f[4 * i + 2] * inv, f[4 * i + 3] * inv), __NV_SATFINITE, __NV_E4M3);
        packed[i] = static_cast<std::uint32_t>(lo) | (static_cast<std::uint32_t>(hi) << 16);
    }
    if constexpr (Aligned16) {
        reinterpret_cast<uint4*>(dst_data)[lane] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
    } else {
        std::uint8_t* dst_b = dst_data + lane * 16;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            dst_b[4 * i + 0] = static_cast<std::uint8_t>(packed[i] & 0xffu);
            dst_b[4 * i + 1] = static_cast<std::uint8_t>((packed[i] >> 8) & 0xffu);
            dst_b[4 * i + 2] = static_cast<std::uint8_t>((packed[i] >> 16) & 0xffu);
            dst_b[4 * i + 3] = static_cast<std::uint8_t>((packed[i] >> 24) & 0xffu);
        }
    }

    const unsigned gathered_s = __shfl_sync(0xffffffffu, scale, (lane & 15) * 2);
    if (lane < 16) {
        dst_scales[lane] = static_cast<std::uint8_t>(gathered_s);
    }
}

template <typename IndexT>
__device__ __forceinline__ int64_t read_index(const void* ptr, int64_t idx) {
    return static_cast<int64_t>(reinterpret_cast<const IndexT*>(ptr)[idx]);
}

__device__ __forceinline__ int64_t load_index_dynamic(const void* ptr, bool is_i64, int64_t idx) {
    return is_i64 ? read_index<int64_t>(ptr, idx) : read_index<int32_t>(ptr, idx);
}

// ---------------------------------------------------------------------------
// Kernel 1: swa_rope_quant_insert

template <bool HasQ, bool Aligned16>
__global__ void swa_rope_quant_insert_kernel(
    const __nv_bfloat16* __restrict__ kv,
    int64_t kv_row_stride,
    __nv_bfloat16* __restrict__ q,
    int64_t q_row_stride,
    int64_t q_head_stride,
    int num_q_heads,
    const void* __restrict__ positions,
    bool pos_is_i64,
    const float* __restrict__ cos_sin_cache,
    int64_t cos_sin_stride,
    int64_t cos_sin_rows,
    std::uint8_t* __restrict__ swa_rings,
    const void* __restrict__ req_slot_ids,
    bool slot_is_i64,
    const void* __restrict__ row_requests,
    bool row_req_is_i64,
    bool has_row_requests,
    const int32_t* __restrict__ req_min_write_pos,
    int64_t ring_cap,
    int64_t ring_mask,
    int64_t ring_stride_bytes,
    int64_t num_requests,
    int64_t swa_num_rings,
    int64_t num_rows) {
    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    const int num_warps = blockDim.x >> 5;

    if constexpr (!HasQ) {
        const int64_t r = static_cast<int64_t>(blockIdx.x) * num_warps + warp_id;
        if (r >= num_rows) return;
        const int64_t pos = load_index_dynamic(positions, pos_is_i64, r);
        if (pos < 0 || pos >= cos_sin_rows) return;
        const int64_t req = has_row_requests ? load_index_dynamic(row_requests, row_req_is_i64, r) : r;
        if (req < 0 || req >= num_requests) return;
        if (req_min_write_pos != nullptr && pos < static_cast<int64_t>(req_min_write_pos[req])) {
            return;
        }
        const int64_t ring_idx = load_index_dynamic(req_slot_ids, slot_is_i64, req);
        if (ring_idx < 0 || ring_idx >= swa_num_rings) return;

        const int64_t slot = fast_mod_pos(pos, ring_cap, ring_mask);
        std::uint8_t* ring_base = swa_rings + ring_idx * ring_stride_bytes;
        std::uint8_t* dst_data = ring_base + slot * kSwaDataBytes;
        std::uint8_t* dst_scales = ring_base + ring_cap * kSwaDataBytes + slot * kSwaScaleBytes;

        const __nv_bfloat16* kv_row = kv + r * kv_row_stride;
        const float* rope_row = cos_sin_cache + pos * cos_sin_stride;
        // 1-pass 16-ch/lane vectorized uint4 load/store + 1-shuffle amax (eliminates 8-pass 16B stores).
        warp_swa_rope_quant_store_vec16<Aligned16>(kv_row, rope_row, dst_data, dst_scales, lane);
    } else {
        // Dedicated warp 0 performs vectorized KV RoPE + MXFP8 quant + planar ring store;
        // warps 1..(num_warps-1) perform ILP-unrolled in-place Q RoPE across all H heads.
        const int64_t r = static_cast<int64_t>(blockIdx.x);
        if (r >= num_rows) return;
        const int64_t pos = load_index_dynamic(positions, pos_is_i64, r);
        if (pos < 0 || pos >= cos_sin_rows) return;
        const float* rope_row = cos_sin_cache + pos * cos_sin_stride;

        if (warp_id == 0) {
            const int64_t req = has_row_requests ? load_index_dynamic(row_requests, row_req_is_i64, r) : r;
            const bool req_ok = (req >= 0 && req < num_requests);
            const bool write_allowed =
                req_ok &&
                ((req_min_write_pos == nullptr) || (pos >= static_cast<int64_t>(req_min_write_pos[req])));
            const int64_t ring_idx = write_allowed ? load_index_dynamic(req_slot_ids, slot_is_i64, req) : -1;
            if (ring_idx >= 0 && ring_idx < swa_num_rings) {
                const int64_t slot = fast_mod_pos(pos, ring_cap, ring_mask);
                std::uint8_t* ring_base = swa_rings + ring_idx * ring_stride_bytes;
                std::uint8_t* dst_data = ring_base + slot * kSwaDataBytes;
                std::uint8_t* dst_scales = ring_base + ring_cap * kSwaDataBytes + slot * kSwaScaleBytes;
                const __nv_bfloat16* kv_row = kv + r * kv_row_stride;
                warp_swa_rope_quant_store_vec16<Aligned16>(kv_row, rope_row, dst_data, dst_scales, lane);
            }
        } else {
            const int q_warp = warp_id - 1;
            const int num_q_warps = num_warps - 1;
            const float cos_v = __ldg(rope_row + lane);
            const float sin_v = __ldg(rope_row + kRopePairs + lane);
            __nv_bfloat16* q_row_base = q + r * q_row_stride + kNopeDim + 2 * lane;

            int h = q_warp;
            if constexpr (Aligned16) {
                // Issue 4 independent head loads before rotating/storing to maximize HBM MLP.
                for (; h + 3 * num_q_warps < num_q_heads; h += 4 * num_q_warps) {
                    __nv_bfloat16* p0 = q_row_base + static_cast<int64_t>(h) * q_head_stride;
                    __nv_bfloat16* p1 = q_row_base + static_cast<int64_t>(h + num_q_warps) * q_head_stride;
                    __nv_bfloat16* p2 = q_row_base + static_cast<int64_t>(h + 2 * num_q_warps) * q_head_stride;
                    __nv_bfloat16* p3 = q_row_base + static_cast<int64_t>(h + 3 * num_q_warps) * q_head_stride;
                    const std::uint32_t v0 = *reinterpret_cast<const std::uint32_t*>(p0);
                    const std::uint32_t v1 = *reinterpret_cast<const std::uint32_t*>(p1);
                    const std::uint32_t v2 = *reinterpret_cast<const std::uint32_t*>(p2);
                    const std::uint32_t v3 = *reinterpret_cast<const std::uint32_t*>(p3);
                    *reinterpret_cast<__nv_bfloat162*>(p0) = rotate_pair(bf16_low(v0), bf16_high(v0), cos_v, sin_v);
                    *reinterpret_cast<__nv_bfloat162*>(p1) = rotate_pair(bf16_low(v1), bf16_high(v1), cos_v, sin_v);
                    *reinterpret_cast<__nv_bfloat162*>(p2) = rotate_pair(bf16_low(v2), bf16_high(v2), cos_v, sin_v);
                    *reinterpret_cast<__nv_bfloat162*>(p3) = rotate_pair(bf16_low(v3), bf16_high(v3), cos_v, sin_v);
                }
                for (; h < num_q_heads; h += num_q_warps) {
                    __nv_bfloat16* q_head_rope = q_row_base + static_cast<int64_t>(h) * q_head_stride;
                    const std::uint32_t pair = *reinterpret_cast<const std::uint32_t*>(q_head_rope);
                    *reinterpret_cast<__nv_bfloat162*>(q_head_rope) =
                        rotate_pair(bf16_low(pair), bf16_high(pair), cos_v, sin_v);
                }
            } else {
                for (; h < num_q_heads; h += num_q_warps) {
                    __nv_bfloat16* q_head_rope = q_row_base + static_cast<int64_t>(h) * q_head_stride;
                    const float a = __bfloat162float(q_head_rope[0]);
                    const float b = __bfloat162float(q_head_rope[1]);
                    const __nv_bfloat162 rot = rotate_pair(a, b, cos_v, sin_v);
                    q_head_rope[0] = rot.x;
                    q_head_rope[1] = rot.y;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: swa_prefill_commit (zero-stack, ILP=2 scalar regs + fast bitmask)

template <int RowsPerWarp>
__global__ void swa_prefill_commit_kernel(
    const std::uint8_t* __restrict__ staging_rings,
    std::uint8_t* __restrict__ dst_rings,
    const int32_t* __restrict__ dst_slot_ids,
    const int32_t* __restrict__ query_spans,
    int64_t staging_cap,
    int64_t staging_mask,
    int64_t staging_stride_bytes,
    int64_t dst_cap,
    int64_t dst_mask,
    int64_t dst_stride_bytes,
    int64_t num_reqs) {
    const int64_t b = static_cast<int64_t>(blockIdx.y);
    if (b >= num_reqs) return;

    const int64_t dst_slot_id = static_cast<int64_t>(dst_slot_ids[b]);
    if (dst_slot_id < 0) return;

    const int32_t row_count = query_spans[b * 3 + 1];
    const int32_t first_pos = query_spans[b * 3 + 2];
    const int32_t copy_len = row_count < kSlidingWindow ? row_count : kSlidingWindow;
    if (copy_len <= 0) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int num_warps = blockDim.x >> 5;
    const int row_base = (static_cast<int>(blockIdx.x) * num_warps + warp_id) * RowsPerWarp;
    if (row_base >= copy_len) return;

    const int64_t start_pos = static_cast<int64_t>(first_pos) + (row_count - copy_len);
    const std::uint8_t* src_base = staging_rings + b * staging_stride_bytes;
    std::uint8_t* dst_base = dst_rings + dst_slot_id * dst_stride_bytes;
    const std::uint8_t* src_scale_base = src_base + staging_cap * kSwaDataBytes;
    std::uint8_t* dst_scale_base = dst_base + dst_cap * kSwaDataBytes;
    const bool aligned16 =
        (((reinterpret_cast<std::uintptr_t>(src_base) | reinterpret_cast<std::uintptr_t>(dst_base)) & 15u) == 0u);

    if constexpr (RowsPerWarp == 2) {
        const int64_t pos0 = start_pos + row_base;
        const int64_t pos1 = pos0 + 1;
        if (aligned16 && row_base + 1 < copy_len && pos0 >= 0) {
            const int64_t s0 = fast_mod_pos(pos0, staging_cap, staging_mask);
            const int64_t d0 = fast_mod_pos(pos0, dst_cap, dst_mask);
            const int64_t s1 = fast_mod_pos(pos1, staging_cap, staging_mask);
            const int64_t d1 = fast_mod_pos(pos1, dst_cap, dst_mask);
            const uint4 v0 = __ldg(reinterpret_cast<const uint4*>(src_base + s0 * kSwaDataBytes) + lane);
            const uint4 v1 = __ldg(reinterpret_cast<const uint4*>(src_base + s1 * kSwaDataBytes) + lane);
            uint4 sc{};
            if (lane < 2) {
                sc = __ldg(reinterpret_cast<const uint4*>(src_scale_base + (lane == 0 ? s0 : s1) * kSwaScaleBytes));
            }
            reinterpret_cast<uint4*>(dst_base + d0 * kSwaDataBytes)[lane] = v0;
            reinterpret_cast<uint4*>(dst_base + d1 * kSwaDataBytes)[lane] = v1;
            if (lane < 2) {
                *reinterpret_cast<uint4*>(dst_scale_base + (lane == 0 ? d0 : d1) * kSwaScaleBytes) = sc;
            }
            return;
        }
    }

    for (int i = 0; i < RowsPerWarp; ++i) {
        const int row_idx = row_base + i;
        if (row_idx >= copy_len) break;
        const int64_t pos = start_pos + row_idx;
        if (pos < 0) continue;
        const int64_t src_slot = fast_mod_pos(pos, staging_cap, staging_mask);
        const int64_t dst_slot = fast_mod_pos(pos, dst_cap, dst_mask);
        if (aligned16) {
            reinterpret_cast<uint4*>(dst_base + dst_slot * kSwaDataBytes)[lane] =
                __ldg(reinterpret_cast<const uint4*>(src_base + src_slot * kSwaDataBytes) + lane);
            if (lane == 0) {
                *reinterpret_cast<uint4*>(dst_scale_base + dst_slot * kSwaScaleBytes) =
                    __ldg(reinterpret_cast<const uint4*>(src_scale_base + src_slot * kSwaScaleBytes));
            }
        } else {
            const std::uint8_t* sp = src_base + src_slot * kSwaDataBytes + lane * 16;
            std::uint8_t* dp = dst_base + dst_slot * kSwaDataBytes + lane * 16;
            #pragma unroll
            for (int k = 0; k < 16; ++k) dp[k] = sp[k];
            if (lane < 16) {
                dst_scale_base[dst_slot * kSwaScaleBytes + lane] =
                    src_scale_base[src_slot * kSwaScaleBytes + lane];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 3: compress_norm_b1_insert (2-pass x 8 contiguous channels/lane, zero spills)

template <typename KvT, bool Aligned16>
__device__ __forceinline__ void load_kv_8(
    const KvT* __restrict__ row_ptr, int pass, int lane, float out[8]) {
    if constexpr (std::is_same_v<KvT, __nv_bfloat16>) {
        if constexpr (Aligned16) {
            const uint4 v = reinterpret_cast<const uint4*>(row_ptr)[pass * 32 + lane];
            out[0] = bf16_low(v.x); out[1] = bf16_high(v.x);
            out[2] = bf16_low(v.y); out[3] = bf16_high(v.y);
            out[4] = bf16_low(v.z); out[5] = bf16_high(v.z);
            out[6] = bf16_low(v.w); out[7] = bf16_high(v.w);
        } else {
            const __nv_bfloat16* p = row_ptr + pass * 256 + lane * 8;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                out[i] = __bfloat162float(p[i]);
            }
        }
    } else {
        if constexpr (Aligned16) {
            const float4* p = reinterpret_cast<const float4*>(row_ptr + pass * 256 + lane * 8);
            const float4 v0 = p[0];
            const float4 v1 = p[1];
            out[0] = v0.x; out[1] = v0.y; out[2] = v0.z; out[3] = v0.w;
            out[4] = v1.x; out[5] = v1.y; out[6] = v1.z; out[7] = v1.w;
        } else {
            const float* p = row_ptr + pass * 256 + lane * 8;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                out[i] = p[i];
            }
        }
    }
}

template <bool Aligned16>
__device__ __forceinline__ void store_f32_8(float* __restrict__ dst_row, int pass, int lane, const float v[8]) {
    if constexpr (Aligned16) {
        float4* d = reinterpret_cast<float4*>(dst_row + pass * 256 + lane * 8);
        d[0] = make_float4(v[0], v[1], v[2], v[3]);
        d[1] = make_float4(v[4], v[5], v[6], v[7]);
    } else {
        float* d = dst_row + pass * 256 + lane * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) d[i] = v[i];
    }
}

template <int CompressRatio, typename KvT, bool Aligned16>
__global__ void compress_norm_b1_insert_kernel(
    const KvT* __restrict__ kv_score,
    int64_t kv_row_stride,
    const __nv_bfloat16* __restrict__ norm_weight,
    float rms_eps,
    const void* __restrict__ positions,
    bool pos_is_i64,
    const float* __restrict__ cos_sin_cache,
    int64_t cos_sin_stride,
    int64_t cos_sin_rows,
    const int32_t* __restrict__ query_spans,
    const void* __restrict__ row_requests,
    bool row_req_is_i64,
    bool has_row_requests,
    const int32_t* __restrict__ req_slot_ids,
    const int32_t* __restrict__ page_table,
    int64_t page_table_stride,
    int64_t page_table_num_rows,
    int64_t max_pages,
    bool page_table_indexed_by_slot,
    int64_t rows_per_page,
    int rpp_shift,
    std::uint8_t* __restrict__ latent_cache,
    int64_t latent_page_stride_bytes,
    const float* __restrict__ c2_pending_in_latent,
    const float* __restrict__ c2_pending_in_gate,
    const int32_t* __restrict__ c2_pending_in_pos,
    float* __restrict__ c2_pending_out_latent,
    float* __restrict__ c2_pending_out_gate,
    int32_t* __restrict__ c2_pending_out_pos,
    float* __restrict__ c2_ckpt_latent,
    float* __restrict__ c2_ckpt_gate,
    int32_t* __restrict__ c2_ckpt_pos,
    __nv_bfloat16* __restrict__ latent_out_bf16,
    int64_t latent_out_stride,
    const int32_t* __restrict__ req_cached_tokens,
    int64_t num_requests,
    int64_t latent_num_pages,
    int64_t num_rows) {
    // 1 warp per row, 2 contiguous 256-ch passes (8 ch/lane = 1 exact B1 word, 2 lanes/NVFP4 group).
    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    const int num_warps = blockDim.x >> 5;
    const int64_t r = static_cast<int64_t>(blockIdx.x) * num_warps + warp_id;
    if (r >= num_rows) return;

    const int64_t pos = load_index_dynamic(positions, pos_is_i64, r);
    if (pos < 0) return;

    const int64_t req = has_row_requests ? load_index_dynamic(row_requests, row_req_is_i64, r) : r;
    if (req < 0 || req >= num_requests) return;
    const int64_t slot_id = static_cast<int64_t>(req_slot_ids[req]);
    const KvT* own_row = kv_score + r * kv_row_stride;

    float z0[8];
    float z1[8];
    int64_t rope_pos = pos;
    int64_t compressed_pos = pos;

    auto zero_latent_out = [&]() {
        __nv_bfloat16* out_row = latent_out_bf16 + r * latent_out_stride;
        if constexpr (Aligned16) {
            uint4* o4 = reinterpret_cast<uint4*>(out_row);
            const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
            o4[lane] = z4;
            o4[32 + lane] = z4;
        } else {
            const __nv_bfloat16 zero1 = __float2bfloat16_rn(0.0f);
            __nv_bfloat16* o_0 = out_row + lane * 8;
            __nv_bfloat16* o_1 = out_row + 256 + lane * 8;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                o_0[i] = zero1;
                o_1[i] = zero1;
            }
        }
    };

    if constexpr (CompressRatio == 1) {
        load_kv_8<KvT, Aligned16>(own_row, 0, lane, z0);
        load_kv_8<KvT, Aligned16>(own_row, 1, lane, z1);
    } else {
        const int32_t span_begin = query_spans[req * 3 + 0];
        const int32_t span_count = query_spans[req * 3 + 1];
        const bool closes = (pos & 1LL) != 0;
        const bool is_last = (r == static_cast<int64_t>(span_begin) + span_count - 1);
        const bool need_ckpt = (c2_ckpt_pos != nullptr);
        const bool need_pending_out = (is_last && c2_pending_out_pos != nullptr && slot_id >= 0);

        if (!closes) {
            if (need_ckpt || need_pending_out) {
                #pragma unroll
                for (int pass = 0; pass < 2; ++pass) {
                    float kv1[8], g1[8];
                    load_kv_8<KvT, Aligned16>(own_row, pass, lane, kv1);
                    load_kv_8<KvT, Aligned16>(own_row + kHeadDim, pass, lane, g1);
                    if (need_ckpt) {
                        store_f32_8<Aligned16>(c2_ckpt_latent + r * kHeadDim, pass, lane, kv1);
                        store_f32_8<Aligned16>(c2_ckpt_gate + r * kHeadDim, pass, lane, g1);
                    }
                    if (need_pending_out) {
                        store_f32_8<Aligned16>(c2_pending_out_latent + slot_id * kHeadDim, pass, lane, kv1);
                        store_f32_8<Aligned16>(c2_pending_out_gate + slot_id * kHeadDim, pass, lane, g1);
                    }
                }
                if (lane == 0) {
                    if (need_ckpt) c2_ckpt_pos[r] = static_cast<int32_t>(pos);
                    if (need_pending_out) c2_pending_out_pos[slot_id] = static_cast<int32_t>(pos);
                }
            }
            zero_latent_out();
            return;
        }

        if (lane == 0) {
            if (need_ckpt) c2_ckpt_pos[r] = -1;
            if (need_pending_out) c2_pending_out_pos[slot_id] = -1;
        }

        rope_pos = pos - 1;
        compressed_pos = pos >> 1;
        const bool use_prev_row = (r > static_cast<int64_t>(span_begin));
        const bool use_pending_in =
            (!use_prev_row) && (c2_pending_in_pos != nullptr) && (slot_id >= 0) &&
            (c2_pending_in_pos[slot_id] == static_cast<int32_t>(pos - 1));
        if (!use_prev_row && !use_pending_in) {
            zero_latent_out();
            return;
        }

        auto pool_pass = [&](int pass, float z_dst[8]) {
            float kv1[8], g1[8], kv0[8], g0[8];
            load_kv_8<KvT, Aligned16>(own_row, pass, lane, kv1);
            load_kv_8<KvT, Aligned16>(own_row + kHeadDim, pass, lane, g1);
            if (use_prev_row) {
                const KvT* prev_row = kv_score + (r - 1) * kv_row_stride;
                load_kv_8<KvT, Aligned16>(prev_row, pass, lane, kv0);
                load_kv_8<KvT, Aligned16>(prev_row + kHeadDim, pass, lane, g0);
            } else {
                load_kv_8<float, Aligned16>(c2_pending_in_latent + slot_id * kHeadDim, pass, lane, kv0);
                load_kv_8<float, Aligned16>(c2_pending_in_gate + slot_id * kHeadDim, pass, lane, g0);
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                z_dst[i] = round_bf16(pool_pair(kv0[i], g0[i], kv1[i], g1[i]));
            }
        };
        pool_pass(0, z0);
        pool_pass(1, z1);
    }

    // RMSNorm over 512 channels, preserving BF16 boundary before RoPE & NVFP4.
    float sq_sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        sq_sum = fmaf(z0[i], z0[i], sq_sum);
        sq_sum = fmaf(z1[i], z1[i], sq_sum);
    }
    #pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
        sq_sum += __shfl_xor_sync(0xffffffffu, sq_sum, delta);
    }
    const float inv_rms = rsqrtf(sq_sum * (1.0f / static_cast<float>(kHeadDim)) + rms_eps);

    __nv_bfloat16* out_row = latent_out_bf16 + r * latent_out_stride;

    auto norm_store_pass = [&](int pass, float z_vals[8]) {
        float w_f[8];
        if constexpr (Aligned16) {
            const uint4* nw4 = reinterpret_cast<const uint4*>(norm_weight);
            const uint4 gw = __ldg(nw4 + pass * 32 + lane);
            const std::uint32_t gww[4] = {gw.x, gw.y, gw.z, gw.w};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                w_f[2 * i + 0] = bf16_low(gww[i]);
                w_f[2 * i + 1] = bf16_high(gww[i]);
            }
        } else {
            const __nv_bfloat16* nw = norm_weight + pass * 256 + lane * 8;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                w_f[i] = __bfloat162float(__ldg(nw + i));
            }
        }
        std::uint32_t ow[4];
        __nv_bfloat16 obf[8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const __nv_bfloat162 bf2 = __floats2bfloat162_rn(
                (z_vals[2 * i + 0] * inv_rms) * w_f[2 * i + 0],
                (z_vals[2 * i + 1] * inv_rms) * w_f[2 * i + 1]);
            z_vals[2 * i + 0] = __low2float(bf2);
            z_vals[2 * i + 1] = __high2float(bf2);
            if constexpr (Aligned16) {
                ow[i] = *reinterpret_cast<const std::uint32_t*>(&bf2);
            } else {
                obf[2 * i + 0] = bf2.x;
                obf[2 * i + 1] = bf2.y;
            }
        }
        if constexpr (Aligned16) {
            reinterpret_cast<uint4*>(out_row)[pass * 32 + lane] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        } else {
            __nv_bfloat16* dst = out_row + pass * 256 + lane * 8;
            #pragma unroll
            for (int i = 0; i < 8; ++i) dst[i] = obf[i];
        }
    };
    norm_store_pass(0, z0);
    norm_store_pass(1, z1);

    // Protect sealed shared-prefix KV pages when pos < cached_tokens[req].
    if (req_cached_tokens != nullptr && pos < static_cast<int64_t>(req_cached_tokens[req])) {
        return;
    }

    // Resolve physical page and planar destination row (shift/mask when rows_per_page is power of 2).
    const int64_t logical_page = (rpp_shift >= 0) ? (compressed_pos >> rpp_shift) : (compressed_pos / rows_per_page);
    if (logical_page < 0 || logical_page >= max_pages) return;
    const int64_t pt_row = page_table_indexed_by_slot ? slot_id : req;
    if (pt_row < 0 || pt_row >= page_table_num_rows) return;
    const int64_t phys_page = static_cast<int64_t>(page_table[pt_row * page_table_stride + logical_page]);
    if (phys_page < 0 || phys_page >= latent_num_pages) return;

    const int64_t row_in_page =
        (rpp_shift >= 0) ? (compressed_pos & (rows_per_page - 1)) : (compressed_pos % rows_per_page);
    std::uint8_t* page_base = latent_cache + phys_page * latent_page_stride_bytes;
    std::uint8_t* dst_data_bytes = page_base + row_in_page * kNvfp4DataBytes;
    std::uint8_t* dst_scales = page_base + rows_per_page * kNvfp4DataBytes + row_in_page * kNvfp4ScaleBytes;

    // RoPE on channels 448..511 (pass 1, lanes 24..31).
    if (rope_pos < 0 || rope_pos >= cos_sin_rows) return;
    if (lane >= 24) {
        const float* rope_row = cos_sin_cache + rope_pos * cos_sin_stride;
        const int pair_base = (lane - 24) * 4;
        float4 cv, sv;
        if constexpr (Aligned16) {
            cv = __ldg(reinterpret_cast<const float4*>(rope_row + pair_base));
            sv = __ldg(reinterpret_cast<const float4*>(rope_row + kRopePairs + pair_base));
        } else {
            cv = make_float4(__ldg(rope_row + pair_base + 0), __ldg(rope_row + pair_base + 1),
                             __ldg(rope_row + pair_base + 2), __ldg(rope_row + pair_base + 3));
            sv = make_float4(__ldg(rope_row + kRopePairs + pair_base + 0), __ldg(rope_row + kRopePairs + pair_base + 1),
                             __ldg(rope_row + kRopePairs + pair_base + 2), __ldg(rope_row + kRopePairs + pair_base + 3));
        }
        const __nv_bfloat162 r0 = rotate_pair(z1[0], z1[1], cv.x, sv.x);
        const __nv_bfloat162 r1 = rotate_pair(z1[2], z1[3], cv.y, sv.y);
        const __nv_bfloat162 r2 = rotate_pair(z1[4], z1[5], cv.z, sv.z);
        const __nv_bfloat162 r3 = rotate_pair(z1[6], z1[7], cv.w, sv.w);
        z1[0] = __low2float(r0); z1[1] = __high2float(r0);
        z1[2] = __low2float(r1); z1[3] = __high2float(r1);
        z1[4] = __low2float(r2); z1[5] = __high2float(r2);
        z1[6] = __low2float(r3); z1[7] = __high2float(r3);
    }

    // 1-shuffle per-pass NVFP4 quantization & zero-shuffle B1 word packing (2 lanes = 16-ch group, 1 lane = 1 B1 word).
    auto quant_pack_pass = [&](int pass, const float vals[8]) -> std::uint8_t {
        float amax = fmaxf(fmaxf(fabsf(vals[0]), fabsf(vals[1])), fmaxf(fabsf(vals[2]), fabsf(vals[3])));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(vals[4]), fabsf(vals[5])), fmaxf(fabsf(vals[6]), fabsf(vals[7]))));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        const std::uint8_t scale = nvfp4_scale_bits(amax);
        const float s = e4m3_to_float(scale);
        const float t0 = 0.25f * s;
        const float t1 = 0.75f * s;
        const float t2 = 1.25f * s;
        const float t3 = 1.75f * s;
        const float t4 = 2.5f * s;
        const float t5 = 3.5f * s;
        const float t6 = 5.0f * s;
        std::uint32_t codes[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            codes[i] = nvfp4_code_precomp(vals[i], t0, t1, t2, t3, t4, t5, t6);
        }
        const std::uint32_t word = pack_b1_word_8(codes);
        if constexpr (Aligned16) {
            reinterpret_cast<std::uint32_t*>(dst_data_bytes)[pass * 32 + lane] = word;
        } else {
            std::uint8_t* dp = dst_data_bytes + (pass * 32 + lane) * 4;
            dp[0] = static_cast<std::uint8_t>(word & 0xffu);
            dp[1] = static_cast<std::uint8_t>((word >> 8) & 0xffu);
            dp[2] = static_cast<std::uint8_t>((word >> 16) & 0xffu);
            dp[3] = static_cast<std::uint8_t>((word >> 24) & 0xffu);
        }
        return scale;
    };

    const unsigned sc0 = quant_pack_pass(0, z0);
    const unsigned sc1 = quant_pack_pass(1, z1);
    const int src_lane = (lane & 15) * 2;
    const unsigned g0 = __shfl_sync(0xffffffffu, sc0, src_lane);
    const unsigned g1 = __shfl_sync(0xffffffffu, sc1, src_lane);
    dst_scales[lane] = static_cast<std::uint8_t>((lane < 16) ? g0 : g1);
}

// ---------------------------------------------------------------------------
// Kernel 4: commit_c2_pending

__global__ void commit_c2_pending_kernel(
    const int32_t* __restrict__ req_slot_ids,
    const float* __restrict__ src_latent,
    const float* __restrict__ src_gate,
    const int32_t* __restrict__ src_pos,
    float* __restrict__ dst_latent,
    float* __restrict__ dst_gate,
    int32_t* __restrict__ dst_pos,
    int64_t num_reqs) {
    const int64_t b = static_cast<int64_t>(blockIdx.x);
    if (b >= num_reqs) return;

    const int64_t slot = static_cast<int64_t>(req_slot_ids[b]);
    if (slot < 0) return;

    const int32_t pos = src_pos[slot];
    if (pos >= 0) {
        const float* sl_f = src_latent + slot * kHeadDim;
        const float* sg_f = src_gate + slot * kHeadDim;
        float* dl_f = dst_latent + slot * kHeadDim;
        float* dg_f = dst_gate + slot * kHeadDim;
        const bool aligned16 =
            (((reinterpret_cast<std::uintptr_t>(sl_f) | reinterpret_cast<std::uintptr_t>(sg_f) |
               reinterpret_cast<std::uintptr_t>(dl_f) | reinterpret_cast<std::uintptr_t>(dg_f)) & 15u) == 0u);
        if (aligned16) {
            const float4* s_l = reinterpret_cast<const float4*>(sl_f);
            const float4* s_g = reinterpret_cast<const float4*>(sg_f);
            float4* d_l = reinterpret_cast<float4*>(dl_f);
            float4* d_g = reinterpret_cast<float4*>(dg_f);
            // blockDim.x == 128 covers all 128 float4 vectors (512 floats) in one step.
            for (int i = threadIdx.x; i < kHeadDim / 4; i += blockDim.x) {
                d_l[i] = s_l[i];
                d_g[i] = s_g[i];
            }
        } else {
            for (int i = threadIdx.x; i < kHeadDim; i += blockDim.x) {
                dl_f[i] = sl_f[i];
                dg_f[i] = sg_f[i];
            }
        }
    }
    if (threadIdx.x == 0) {
        dst_pos[slot] = pos;
    }
}

// ---------------------------------------------------------------------------
// Kernel 5: commit_verify_c2_pending

__global__ void commit_verify_c2_pending_kernel(
    const int32_t* __restrict__ next_tokens,
    const int32_t* __restrict__ accepted_counts,
    const int32_t* __restrict__ query_spans,
    const int32_t* __restrict__ req_slot_ids,
    const float* __restrict__ c2_ckpt_latent,
    const float* __restrict__ c2_ckpt_gate,
    const int32_t* __restrict__ c2_ckpt_pos,
    float* __restrict__ c2_dst_latent,
    float* __restrict__ c2_dst_gate,
    int32_t* __restrict__ c2_dst_pos,
    int64_t num_reqs,
    int64_t num_ckpt_rows,
    int64_t num_slots) {
    const int64_t b = static_cast<int64_t>(blockIdx.x);
    if (b >= num_reqs) return;

    const int64_t slot = static_cast<int64_t>(req_slot_ids[b]);
    if (slot < 0 || slot >= num_slots) return;

    const int32_t row_begin = query_spans[b * 3 + 0];
    const int32_t row_count = query_spans[b * 3 + 1];
    if (row_count <= 0) return;

    // Zero accepted drafts still commit the anchor on a valid rejection.
    if (next_tokens && next_tokens[b] < 0) return;
    int32_t acc = accepted_counts[b];
    if (acc < 0) acc = 0;
    if (acc >= row_count) acc = row_count - 1;
    const int64_t r = static_cast<int64_t>(row_begin) + acc;
    if (r < 0 || r >= num_ckpt_rows) return;

    const int32_t pos = c2_ckpt_pos[r];
    if (pos >= 0) {
        const float* sl_f = c2_ckpt_latent + r * kHeadDim;
        const float* sg_f = c2_ckpt_gate + r * kHeadDim;
        float* dl_f = c2_dst_latent + slot * kHeadDim;
        float* dg_f = c2_dst_gate + slot * kHeadDim;
        const bool aligned16 =
            (((reinterpret_cast<std::uintptr_t>(sl_f) | reinterpret_cast<std::uintptr_t>(sg_f) |
               reinterpret_cast<std::uintptr_t>(dl_f) | reinterpret_cast<std::uintptr_t>(dg_f)) & 15u) == 0u);
        if (aligned16) {
            const float4* s_l = reinterpret_cast<const float4*>(sl_f);
            const float4* s_g = reinterpret_cast<const float4*>(sg_f);
            float4* d_l = reinterpret_cast<float4*>(dl_f);
            float4* d_g = reinterpret_cast<float4*>(dg_f);
            for (int i = threadIdx.x; i < kHeadDim / 4; i += blockDim.x) {
                d_l[i] = s_l[i];
                d_g[i] = s_g[i];
            }
        } else {
            for (int i = threadIdx.x; i < kHeadDim; i += blockDim.x) {
                dl_f[i] = sl_f[i];
                dg_f[i] = sg_f[i];
            }
        }
    }
    if (threadIdx.x == 0) {
        c2_dst_pos[slot] = pos;
    }
}

// ---------------------------------------------------------------------------
// Kernel 6 & 7: swa_snapshot_pack / swa_snapshot_unpack (compact 128-row layout)

template <bool Pack>
__global__ void swa_snapshot_transfer_kernel(
    const std::uint64_t* __restrict__ ring_ptrs,
    const int32_t* __restrict__ layer_valid_begin,
    const int32_t* __restrict__ layer_valid_end,
    int64_t slot,
    int64_t ring_cap,
    int64_t ring_stride_bytes,
    std::uint8_t* __restrict__ snapshot_swa_region,
    int64_t compact_cap,
    int64_t compact_layer_stride_bytes,
    int64_t num_layers) {
    const int64_t lid = static_cast<int64_t>(blockIdx.y);
    if (lid >= num_layers) return;

    const int64_t v_beg = static_cast<int64_t>(layer_valid_begin[lid]);
    const int64_t v_end = static_cast<int64_t>(layer_valid_end[lid]);
    const int64_t eff_beg = (v_end - compact_cap > v_beg) ? (v_end - compact_cap) : v_beg;
    const int64_t count = v_end - eff_beg;
    if (count <= 0) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int num_warps = blockDim.x >> 5;
    const int64_t row_idx = static_cast<int64_t>(blockIdx.x) * num_warps + warp_id;
    if (row_idx >= count) return;

    const int64_t pos = eff_beg + row_idx;
    if (pos < 0) return;

    std::uint8_t* ring_base =
        reinterpret_cast<std::uint8_t*>(ring_ptrs[lid]) + slot * ring_stride_bytes;
    std::uint8_t* snap_base = snapshot_swa_region + lid * compact_layer_stride_bytes;

    const int64_t ring_slot = pos % ring_cap;
    const int64_t snap_slot = pos % compact_cap;

    std::uint8_t* ring_data = ring_base + ring_slot * kSwaDataBytes;
    std::uint8_t* snap_data = snap_base + snap_slot * kSwaDataBytes;
    std::uint8_t* ring_scales = ring_base + ring_cap * kSwaDataBytes + ring_slot * kSwaScaleBytes;
    std::uint8_t* snap_scales = snap_base + compact_cap * kSwaDataBytes + snap_slot * kSwaScaleBytes;
    const bool aligned16 =
        (((reinterpret_cast<std::uintptr_t>(ring_data) | reinterpret_cast<std::uintptr_t>(snap_data) |
           reinterpret_cast<std::uintptr_t>(ring_scales) | reinterpret_cast<std::uintptr_t>(snap_scales)) & 15u) == 0u);

    if (aligned16) {
        if constexpr (Pack) {
            reinterpret_cast<uint4*>(snap_data)[lane] = reinterpret_cast<const uint4*>(ring_data)[lane];
            if (lane == 0) {
                *reinterpret_cast<uint4*>(snap_scales) = *reinterpret_cast<const uint4*>(ring_scales);
            }
        } else {
            reinterpret_cast<uint4*>(ring_data)[lane] = reinterpret_cast<const uint4*>(snap_data)[lane];
            if (lane == 0) {
                *reinterpret_cast<uint4*>(ring_scales) = *reinterpret_cast<const uint4*>(snap_scales);
            }
        }
    } else {
        if constexpr (Pack) {
            const std::uint8_t* sp = ring_data + lane * 16;
            std::uint8_t* dp = snap_data + lane * 16;
            #pragma unroll
            for (int k = 0; k < 16; ++k) dp[k] = sp[k];
            if (lane < 16) snap_scales[lane] = ring_scales[lane];
        } else {
            const std::uint8_t* sp = snap_data + lane * 16;
            std::uint8_t* dp = ring_data + lane * 16;
            #pragma unroll
            for (int k = 0; k < 16; ++k) dp[k] = sp[k];
            if (lane < 16) ring_scales[lane] = snap_scales[lane];
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 8: advance_swa_ranges_batch

__device__ __forceinline__ void advance_one_swa_range(
    int32_t* vb,
    int32_t* ve,
    int64_t slot,
    int32_t first_pos,
    int32_t new_end,
    int32_t sliding_window) {
    const int32_t cur_beg = vb[slot];
    const int32_t cur_end = ve[slot];
    const int32_t base_beg =
        (cur_beg < cur_end && cur_end == first_pos) ? cur_beg : first_pos;
    const int32_t win_beg = new_end - sliding_window;
    vb[slot] = (base_beg > win_beg) ? base_beg : win_beg;
    ve[slot] = new_end;
}

__global__ void advance_swa_ranges_batch_kernel(
    const int32_t* __restrict__ req_slot_ids,
    const int32_t* __restrict__ first_positions,
    const int32_t* __restrict__ new_ends,
    const int32_t* __restrict__ accepted_counts,
    const int32_t* __restrict__ device_req_count,
    int32_t* __restrict__ valid_begin_1,
    int32_t* __restrict__ valid_end_1,
    int32_t* __restrict__ valid_begin_2,
    int32_t* __restrict__ valid_end_2,
    int32_t* __restrict__ valid_begin_3,
    int32_t* __restrict__ valid_end_3,
    const int64_t* __restrict__ rng_counter_src,
    int64_t* __restrict__ rng_counter_dst,
    const int32_t* __restrict__ last_tokens_src,
    int32_t* __restrict__ last_tokens_dst,
    int32_t* __restrict__ verify_base,
    int32_t sliding_window,
    int64_t num_reqs,
    int64_t max_seqs) {
    const int64_t b = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t limit = num_reqs;
    if (device_req_count != nullptr) {
        const int64_t dev_n = static_cast<int64_t>(*device_req_count);
        if (dev_n < limit) limit = dev_n;
    }
    if (b >= limit) return;

    const int64_t slot = static_cast<int64_t>(req_slot_ids[b]);
    if (slot < 0 || slot >= max_seqs) return;

    const int32_t first_pos = first_positions[b];
    const int32_t new_end =
        (accepted_counts != nullptr) ? (first_pos + 1 + accepted_counts[b]) : new_ends[b];
    const bool has_invalid_tok = (last_tokens_src != nullptr && last_tokens_src[b] < 0);
    // A host control boundary can shorten the accepted prefix. Preserve the
    // contiguous start before the speculative end advances the window.
    if (verify_base) {
        const int32_t* begins[] = {valid_begin_1, valid_begin_2, valid_begin_3};
        const int32_t* ends[] = {valid_end_1, valid_end_2, valid_end_3};
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            int32_t base = -1;
            if (!has_invalid_tok && begins[i] && ends[i]) {
                base = ends[i][slot] == first_pos && begins[i][slot] < first_pos
                    ? begins[i][slot] : first_pos;
            }
            verify_base[i * max_seqs + slot] = base;
        }
    }
    if (has_invalid_tok) return;
    if (new_end > first_pos) {
        advance_one_swa_range(valid_begin_1, valid_end_1, slot, first_pos, new_end, sliding_window);
        if (valid_begin_2 != nullptr && valid_end_2 != nullptr) {
            advance_one_swa_range(valid_begin_2, valid_end_2, slot, first_pos, new_end, sliding_window);
        }
        if (valid_begin_3 != nullptr && valid_end_3 != nullptr) {
            advance_one_swa_range(valid_begin_3, valid_end_3, slot, first_pos, new_end, sliding_window);
        }
    }
    if (rng_counter_src != nullptr && rng_counter_dst != nullptr) {
        rng_counter_dst[slot] = rng_counter_src[b];
    }
    if (last_tokens_src != nullptr && last_tokens_dst != nullptr) {
        last_tokens_dst[slot] = last_tokens_src[b];
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// Host launchers

void swa_rope_quant_insert(
    const torch::Tensor& kv,
    const std::optional<torch::Tensor>& q,
    const torch::Tensor& positions,
    const torch::Tensor& cos_sin_cache,
    torch::Tensor swa_rings,
    const torch::Tensor& req_slot_ids,
    const torch::Tensor& row_requests,
    int64_t ring_cap,
    int64_t ring_stride_bytes,
    const std::optional<torch::Tensor>& req_min_write_pos) {
    TORCH_CHECK(kv.is_cuda(), "kv must be a CUDA tensor");
    TORCH_CHECK(kv.scalar_type() == torch::kBFloat16, "kv must be bfloat16");
    TORCH_CHECK(kv.dim() == 2 && kv.size(1) == kHeadDim && kv.stride(1) == 1,
                "kv must have shape [T, 512] with unit last-dim stride");
    TORCH_CHECK(positions.is_cuda() && positions.is_contiguous(), "positions must be contiguous CUDA tensor");
    TORCH_CHECK(positions.scalar_type() == torch::kInt32 || positions.scalar_type() == torch::kInt64,
                "positions must be int32 or int64");
    TORCH_CHECK(cos_sin_cache.is_cuda() && cos_sin_cache.scalar_type() == torch::kFloat32,
                "cos_sin_cache must be float32 CUDA tensor");
    TORCH_CHECK(cos_sin_cache.dim() == 2 && cos_sin_cache.size(0) > 0 &&
                    cos_sin_cache.size(1) == kRopeDim && cos_sin_cache.stride(1) == 1,
                "cos_sin_cache must have shape [max_pos, 64] with unit last-dim stride");
    TORCH_CHECK(swa_rings.is_cuda() && swa_rings.scalar_type() == torch::kUInt8 &&
                    swa_rings.dim() >= 1 && swa_rings.stride(swa_rings.dim() - 1) == 1,
                "swa_rings must be uint8 CUDA tensor with unit innermost stride");
    TORCH_CHECK(req_slot_ids.is_cuda() && req_slot_ids.is_contiguous(),
                "req_slot_ids must be contiguous CUDA tensor");
    TORCH_CHECK(req_slot_ids.scalar_type() == torch::kInt32 || req_slot_ids.scalar_type() == torch::kInt64,
                "req_slot_ids must be int32 or int64");
    TORCH_CHECK(ring_cap > 0 && ring_stride_bytes >= ring_cap * kSwaRowBytes,
                "invalid ring_cap / ring_stride_bytes");

    const int64_t num_rows = kv.size(0);
    if (num_rows == 0) return;
    TORCH_CHECK(positions.numel() >= num_rows, "positions length < T");

    const bool has_row_requests = row_requests.numel() > 0;
    if (has_row_requests) {
        TORCH_CHECK(row_requests.is_cuda() && row_requests.is_contiguous(),
                    "row_requests must be contiguous CUDA tensor");
        TORCH_CHECK(row_requests.scalar_type() == torch::kInt32 || row_requests.scalar_type() == torch::kInt64,
                    "row_requests must be int32 or int64");
        TORCH_CHECK(row_requests.numel() >= num_rows, "row_requests length < T");
    }

    const int32_t* min_write_ptr = nullptr;
    if (req_min_write_pos.has_value() && req_min_write_pos->defined() && req_min_write_pos->numel() > 0) {
        TORCH_CHECK(req_min_write_pos->is_cuda() && req_min_write_pos->scalar_type() == torch::kInt32 &&
                        req_min_write_pos->is_contiguous(),
                    "req_min_write_pos must be contiguous int32 CUDA tensor");
        min_write_ptr = req_min_write_pos->data_ptr<int32_t>();
    }

    const c10::cuda::CUDAGuard device_guard(kv.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const bool pos_is_i64 = positions.scalar_type() == torch::kInt64;
    const bool slot_is_i64 = req_slot_ids.scalar_type() == torch::kInt64;
    const bool row_req_is_i64 = has_row_requests && row_requests.scalar_type() == torch::kInt64;
    const int64_t ring_mask = ((ring_cap & (ring_cap - 1)) == 0) ? (ring_cap - 1) : -1;
    const bool kv_aligned16 =
        ((reinterpret_cast<std::uintptr_t>(kv.data_ptr()) & 15u) == 0u) &&
        ((kv.stride(0) & 7) == 0) &&
        ((reinterpret_cast<std::uintptr_t>(swa_rings.data_ptr()) & 15u) == 0u) &&
        ((ring_stride_bytes & 15) == 0) &&
        ((reinterpret_cast<std::uintptr_t>(cos_sin_cache.data_ptr()) & 15u) == 0u) &&
        ((cos_sin_cache.stride(0) & 3) == 0);
    int64_t swa_num_requests = req_slot_ids.numel();
    if (min_write_ptr != nullptr) {
        swa_num_requests = std::min(swa_num_requests, req_min_write_pos->numel());
    }
    const int64_t swa_num_rings = swa_rings.numel() / ring_stride_bytes;

    if (q.has_value() && q->defined() && q->numel() > 0) {
        const torch::Tensor& q_ref = *q;
        TORCH_CHECK(q_ref.is_cuda() && q_ref.scalar_type() == torch::kBFloat16,
                    "q must be bfloat16 CUDA tensor");
        TORCH_CHECK(q_ref.dim() == 3 && q_ref.size(0) == num_rows &&
                        q_ref.size(2) == kHeadDim && q_ref.stride(2) == 1,
                    "q must have shape [T, H, 512] with unit last-dim stride");
        const int num_q_heads = static_cast<int>(q_ref.size(1));
        // 1 dedicated vectorized KV warp + Q warps (4 Q warps for H=8..24 -> 5 warps/block,
        // 8 Q warps for H>=25, or min(num_q_heads, 4) for tiny H).
        const int q_warps = num_q_heads >= 25 ? 8 : (num_q_heads >= 4 ? 4 : num_q_heads);
        const int warps = 1 + q_warps;
        const dim3 grid(static_cast<unsigned>(num_rows));
        const dim3 block(static_cast<unsigned>(warps * kWarpSize));
        auto launch_q = [&](auto aligned_tag) {
            swa_rope_quant_insert_kernel<true, decltype(aligned_tag)::value><<<grid, block, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(kv.data_ptr()),
                kv.stride(0),
                reinterpret_cast<__nv_bfloat16*>(q_ref.data_ptr()),
                q_ref.stride(0),
                q_ref.stride(1),
                num_q_heads,
                positions.data_ptr(),
                pos_is_i64,
                cos_sin_cache.data_ptr<float>(),
                cos_sin_cache.stride(0),
                cos_sin_cache.size(0),
                swa_rings.data_ptr<std::uint8_t>(),
                req_slot_ids.data_ptr(),
                slot_is_i64,
                has_row_requests ? row_requests.data_ptr() : nullptr,
                row_req_is_i64,
                has_row_requests,
                min_write_ptr,
                ring_cap,
                ring_mask,
                ring_stride_bytes,
                swa_num_requests,
                swa_num_rings,
                num_rows);
        };
        const bool q_aligned4 =
            ((reinterpret_cast<std::uintptr_t>(q_ref.data_ptr()) & 3u) == 0u) &&
            ((q_ref.stride(0) & 1) == 0) &&
            ((q_ref.stride(1) & 1) == 0);
        if (kv_aligned16 && q_aligned4) launch_q(std::true_type{});
        else launch_q(std::false_type{});
    } else {
        constexpr int kWarpsPerBlock = 4;
        const dim3 grid(static_cast<unsigned>((num_rows + kWarpsPerBlock - 1) / kWarpsPerBlock));
        const dim3 block(kWarpsPerBlock * kWarpSize);
        auto launch_noq = [&](auto aligned_tag) {
            swa_rope_quant_insert_kernel<false, decltype(aligned_tag)::value><<<grid, block, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(kv.data_ptr()),
                kv.stride(0),
                nullptr,
                0,
                0,
                0,
                positions.data_ptr(),
                pos_is_i64,
                cos_sin_cache.data_ptr<float>(),
                cos_sin_cache.stride(0),
                cos_sin_cache.size(0),
                swa_rings.data_ptr<std::uint8_t>(),
                req_slot_ids.data_ptr(),
                slot_is_i64,
                has_row_requests ? row_requests.data_ptr() : nullptr,
                row_req_is_i64,
                has_row_requests,
                min_write_ptr,
                ring_cap,
                ring_mask,
                ring_stride_bytes,
                swa_num_requests,
                swa_num_rings,
                num_rows);
        };
        if (kv_aligned16) launch_noq(std::true_type{});
        else launch_noq(std::false_type{});
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void swa_prefill_commit(
    const torch::Tensor& staging_rings,
    torch::Tensor dst_rings,
    const torch::Tensor& dst_slot_ids,
    const torch::Tensor& query_spans,
    int64_t staging_cap,
    int64_t staging_stride_bytes,
    int64_t dst_cap,
    int64_t dst_stride_bytes) {
    TORCH_CHECK(staging_rings.is_cuda() && staging_rings.scalar_type() == torch::kUInt8 &&
                    staging_rings.dim() >= 1 && staging_rings.stride(staging_rings.dim() - 1) == 1,
                "staging_rings must be uint8 CUDA tensor with unit innermost stride");
    TORCH_CHECK(dst_rings.is_cuda() && dst_rings.scalar_type() == torch::kUInt8 &&
                    dst_rings.dim() >= 1 && dst_rings.stride(dst_rings.dim() - 1) == 1,
                "dst_rings must be uint8 CUDA tensor with unit innermost stride");
    TORCH_CHECK(dst_slot_ids.is_cuda() && dst_slot_ids.scalar_type() == torch::kInt32 &&
                    dst_slot_ids.is_contiguous(),
                "dst_slot_ids must be contiguous int32 CUDA tensor");
    TORCH_CHECK(query_spans.is_cuda() && query_spans.scalar_type() == torch::kInt32 &&
                    query_spans.is_contiguous() && query_spans.dim() == 2 && query_spans.size(1) == 3,
                "query_spans must be contiguous int32 [B, 3] CUDA tensor");
    TORCH_CHECK(staging_cap > 0 && staging_stride_bytes >= staging_cap * kSwaRowBytes &&
                    (staging_stride_bytes % 16) == 0,
                "invalid staging_cap / staging_stride_bytes");
    TORCH_CHECK(dst_cap > 0 && dst_stride_bytes >= dst_cap * kSwaRowBytes &&
                    (dst_stride_bytes % 16) == 0,
                "invalid dst_cap / dst_stride_bytes");

    const int64_t num_reqs = query_spans.size(0);
    if (num_reqs == 0) return;
    TORCH_CHECK(dst_slot_ids.numel() >= num_reqs, "dst_slot_ids length < B");

    const c10::cuda::CUDAGuard device_guard(dst_rings.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const int64_t staging_mask = ((staging_cap & (staging_cap - 1)) == 0) ? (staging_cap - 1) : -1;
    const int64_t dst_mask = ((dst_cap & (dst_cap - 1)) == 0) ? (dst_cap - 1) : -1;

    if (num_reqs <= 8) {
        // Low-B: maximize SM parallelism (64 CTAs/req, 1 warp/CTA, ILP=2 rows/warp, 0 stack).
        constexpr int kRowsPerWarp = 2;
        constexpr int kWarpsPerBlock = 1;
        constexpr int kBlocksX = (kSlidingWindow + kRowsPerWarp * kWarpsPerBlock - 1) / (kRowsPerWarp * kWarpsPerBlock);
        const dim3 grid(kBlocksX, static_cast<unsigned>(num_reqs));
        const dim3 block(kWarpsPerBlock * kWarpSize);
        swa_prefill_commit_kernel<kRowsPerWarp><<<grid, block, 0, stream>>>(
            staging_rings.data_ptr<std::uint8_t>(),
            dst_rings.data_ptr<std::uint8_t>(),
            dst_slot_ids.data_ptr<int32_t>(),
            query_spans.data_ptr<int32_t>(),
            staging_cap,
            staging_mask,
            staging_stride_bytes,
            dst_cap,
            dst_mask,
            dst_stride_bytes,
            num_reqs);
    } else {
        // High-B: 4 warps/block x 2 rows/warp (ILP=2 scalar regs, 0 stack, 16 CTAs/req).
        constexpr int kRowsPerWarp = 2;
        constexpr int kWarpsPerBlock = 4;
        constexpr int kBlocksX = (kSlidingWindow + kRowsPerWarp * kWarpsPerBlock - 1) / (kRowsPerWarp * kWarpsPerBlock);
        const dim3 grid(kBlocksX, static_cast<unsigned>(num_reqs));
        const dim3 block(kWarpsPerBlock * kWarpSize);
        swa_prefill_commit_kernel<kRowsPerWarp><<<grid, block, 0, stream>>>(
            staging_rings.data_ptr<std::uint8_t>(),
            dst_rings.data_ptr<std::uint8_t>(),
            dst_slot_ids.data_ptr<int32_t>(),
            query_spans.data_ptr<int32_t>(),
            staging_cap,
            staging_mask,
            staging_stride_bytes,
            dst_cap,
            dst_mask,
            dst_stride_bytes,
            num_reqs);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void compress_norm_b1_insert(
    int64_t compress_ratio,
    const torch::Tensor& kv_score,
    const torch::Tensor& norm_weight,
    double rms_eps,
    const torch::Tensor& positions,
    const torch::Tensor& cos_sin_cache,
    const torch::Tensor& query_spans,
    const torch::Tensor& row_requests,
    const torch::Tensor& req_slot_ids,
    const torch::Tensor& page_table,
    int64_t tokens_per_page,
    torch::Tensor latent_cache,
    int64_t latent_page_stride_bytes,
    const std::optional<torch::Tensor>& c2_pending_in_latent,
    const std::optional<torch::Tensor>& c2_pending_in_gate,
    const std::optional<torch::Tensor>& c2_pending_in_pos,
    const std::optional<torch::Tensor>& c2_pending_out_latent,
    const std::optional<torch::Tensor>& c2_pending_out_gate,
    const std::optional<torch::Tensor>& c2_pending_out_pos,
    const std::optional<torch::Tensor>& c2_ckpt_latent,
    const std::optional<torch::Tensor>& c2_ckpt_gate,
    const std::optional<torch::Tensor>& c2_ckpt_pos,
    torch::Tensor latent_out_bf16,
    const std::optional<torch::Tensor>& req_cached_tokens,
    bool page_table_indexed_by_slot) {
    TORCH_CHECK(compress_ratio == 1 || compress_ratio == 2, "compress_ratio must be 1 or 2");
    TORCH_CHECK(kv_score.is_cuda(), "kv_score must be a CUDA tensor");
    TORCH_CHECK(kv_score.scalar_type() == torch::kBFloat16 || kv_score.scalar_type() == torch::kFloat32,
                "kv_score must be bfloat16 or float32");
    TORCH_CHECK(kv_score.dim() == 2 && kv_score.size(1) == kHeadDim * compress_ratio &&
                    kv_score.stride(1) == 1,
                "kv_score must have shape [T, 512 * compress_ratio] with unit last-dim stride");
    TORCH_CHECK(norm_weight.is_cuda() && norm_weight.scalar_type() == torch::kBFloat16 &&
                    norm_weight.is_contiguous() && norm_weight.numel() == kHeadDim,
                "norm_weight must be contiguous bfloat16 [512]");
    TORCH_CHECK(positions.is_cuda() && positions.is_contiguous(), "positions must be contiguous CUDA tensor");
    TORCH_CHECK(positions.scalar_type() == torch::kInt32 || positions.scalar_type() == torch::kInt64,
                "positions must be int32 or int64");
    TORCH_CHECK(cos_sin_cache.is_cuda() && cos_sin_cache.scalar_type() == torch::kFloat32 &&
                    cos_sin_cache.dim() == 2 && cos_sin_cache.size(1) == kRopeDim &&
                    cos_sin_cache.stride(1) == 1,
                "cos_sin_cache must be float32 [max_pos, 64] with unit last-dim stride");
    TORCH_CHECK(req_slot_ids.is_cuda() && req_slot_ids.scalar_type() == torch::kInt32 &&
                    req_slot_ids.is_contiguous(),
                "req_slot_ids must be contiguous int32 CUDA tensor");
    TORCH_CHECK(page_table.is_cuda() && page_table.scalar_type() == torch::kInt32 &&
                    page_table.dim() == 2 && page_table.stride(1) == 1,
                "page_table must be int32 [B, max_pages] CUDA tensor");
    TORCH_CHECK(tokens_per_page > 0 && (tokens_per_page % compress_ratio) == 0,
                "tokens_per_page must be a positive multiple of compress_ratio");
    const int64_t rows_per_page = tokens_per_page / compress_ratio;
    TORCH_CHECK(latent_cache.is_cuda() && latent_cache.scalar_type() == torch::kUInt8 &&
                    latent_cache.dim() >= 1 && latent_cache.stride(latent_cache.dim() - 1) == 1,
                "latent_cache must be uint8 CUDA tensor with unit innermost stride");
    TORCH_CHECK(latent_page_stride_bytes >= rows_per_page * kNvfp4RowBytes,
                "latent_page_stride_bytes too small for rows_per_page * 288");
    TORCH_CHECK(latent_out_bf16.is_cuda() && latent_out_bf16.scalar_type() == torch::kBFloat16 &&
                    latent_out_bf16.dim() == 2 && latent_out_bf16.size(0) == kv_score.size(0) &&
                    latent_out_bf16.size(1) == kHeadDim && latent_out_bf16.stride(1) == 1,
                "latent_out_bf16 must be bfloat16 [T, 512] with unit last-dim stride");

    const int64_t num_rows = kv_score.size(0);
    if (num_rows == 0) return;
    TORCH_CHECK(positions.numel() >= num_rows, "positions length < T");

    const bool has_row_requests = row_requests.numel() > 0;
    if (has_row_requests) {
        TORCH_CHECK(row_requests.is_cuda() && row_requests.is_contiguous(),
                    "row_requests must be contiguous CUDA tensor");
        TORCH_CHECK(row_requests.scalar_type() == torch::kInt32 || row_requests.scalar_type() == torch::kInt64,
                    "row_requests must be int32 or int64");
        TORCH_CHECK(row_requests.numel() >= num_rows, "row_requests length < T");
    }

    const int32_t* query_spans_ptr = nullptr;
    if (compress_ratio == 2) {
        TORCH_CHECK(query_spans.is_cuda() && query_spans.scalar_type() == torch::kInt32 &&
                        query_spans.is_contiguous() && query_spans.dim() == 2 && query_spans.size(1) == 3,
                    "query_spans must be contiguous int32 [B, 3] CUDA tensor for C2");
        query_spans_ptr = query_spans.data_ptr<int32_t>();
    }

    auto extract_opt_f32 = [](const std::optional<torch::Tensor>& opt, const char* name) -> float* {
        if (!opt.has_value() || !opt->defined() || opt->numel() == 0) return nullptr;
        TORCH_CHECK(opt->is_cuda() && opt->scalar_type() == torch::kFloat32 && opt->is_contiguous(),
                    name, " must be contiguous float32 CUDA tensor");
        return opt->data_ptr<float>();
    };
    auto extract_opt_i32 = [](const std::optional<torch::Tensor>& opt, const char* name) -> int32_t* {
        if (!opt.has_value() || !opt->defined() || opt->numel() == 0) return nullptr;
        TORCH_CHECK(opt->is_cuda() && opt->scalar_type() == torch::kInt32 && opt->is_contiguous(),
                    name, " must be contiguous int32 CUDA tensor");
        return opt->data_ptr<int32_t>();
    };

    const float* p_in_l = extract_opt_f32(c2_pending_in_latent, "c2_pending_in_latent");
    const float* p_in_g = extract_opt_f32(c2_pending_in_gate, "c2_pending_in_gate");
    const int32_t* p_in_p = extract_opt_i32(c2_pending_in_pos, "c2_pending_in_pos");
    if (p_in_p != nullptr) {
        TORCH_CHECK(p_in_l != nullptr && p_in_g != nullptr,
                    "c2_pending_in_latent and c2_pending_in_gate required when c2_pending_in_pos is set");
    }

    float* p_out_l = extract_opt_f32(c2_pending_out_latent, "c2_pending_out_latent");
    float* p_out_g = extract_opt_f32(c2_pending_out_gate, "c2_pending_out_gate");
    int32_t* p_out_p = extract_opt_i32(c2_pending_out_pos, "c2_pending_out_pos");
    if (p_out_p != nullptr) {
        TORCH_CHECK(p_out_l != nullptr && p_out_g != nullptr,
                    "c2_pending_out_latent and c2_pending_out_gate required when c2_pending_out_pos is set");
    }

    float* ckpt_l = extract_opt_f32(c2_ckpt_latent, "c2_ckpt_latent");
    float* ckpt_g = extract_opt_f32(c2_ckpt_gate, "c2_ckpt_gate");
    int32_t* ckpt_p = extract_opt_i32(c2_ckpt_pos, "c2_ckpt_pos");
    if (ckpt_p != nullptr) {
        TORCH_CHECK(ckpt_l != nullptr && ckpt_g != nullptr,
                    "c2_ckpt_latent and c2_ckpt_gate required when c2_ckpt_pos is set");
    }

    const int32_t* cached_toks_ptr = extract_opt_i32(req_cached_tokens, "req_cached_tokens");
    int64_t comp_num_requests = page_table_indexed_by_slot
                                    ? req_slot_ids.numel()
                                    : std::min(req_slot_ids.numel(), page_table.size(0));
    if (compress_ratio == 2) {
        comp_num_requests = std::min(comp_num_requests, query_spans.size(0));
    }
    if (cached_toks_ptr != nullptr) {
        comp_num_requests = std::min(comp_num_requests, req_cached_tokens->numel());
    }
    const int64_t latent_num_pages = latent_cache.numel() / latent_page_stride_bytes;

    const c10::cuda::CUDAGuard device_guard(kv_score.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    // For C2 at high-T, 8 warps/block keeps 4 active odd warps/CTA after even warps fast-exit.
    const int warps_per_block = (compress_ratio == 2 && num_rows >= 256) ? 8 : 4;
    const dim3 grid(static_cast<unsigned>((num_rows + warps_per_block - 1) / warps_per_block));
    const dim3 block(static_cast<unsigned>(warps_per_block * kWarpSize));

    const bool pos_is_i64 = positions.scalar_type() == torch::kInt64;
    const bool row_req_is_i64 = has_row_requests && row_requests.scalar_type() == torch::kInt64;
    const float eps_f = static_cast<float>(rms_eps);
    int rpp_shift = -1;
    if (rows_per_page > 0 && (rows_per_page & (rows_per_page - 1)) == 0) {
        rpp_shift = __builtin_ctzll(static_cast<unsigned long long>(rows_per_page));
    }
    auto ptr_aligned16 = [](const void* ptr) -> bool {
        return ptr == nullptr || ((reinterpret_cast<std::uintptr_t>(ptr) & 15u) == 0u);
    };
    const int64_t kv_stride_bytes = kv_score.stride(0) * static_cast<int64_t>(kv_score.element_size());
    const bool aligned16 =
        ptr_aligned16(kv_score.data_ptr()) &&
        ptr_aligned16(latent_out_bf16.data_ptr()) &&
        ptr_aligned16(norm_weight.data_ptr()) &&
        ptr_aligned16(cos_sin_cache.data_ptr()) &&
        ptr_aligned16(p_in_l) && ptr_aligned16(p_in_g) &&
        ptr_aligned16(p_out_l) && ptr_aligned16(p_out_g) &&
        ptr_aligned16(ckpt_l) && ptr_aligned16(ckpt_g) &&
        ((kv_stride_bytes & 15) == 0) &&
        ((latent_out_bf16.stride(0) & 7) == 0) &&
        ((cos_sin_cache.stride(0) & 3) == 0) &&
        ((reinterpret_cast<std::uintptr_t>(latent_cache.data_ptr()) & 3u) == 0u) &&
        ((latent_page_stride_bytes & 3) == 0);

    auto launch_compress = [&](auto cr_tag, auto kvt_tag, auto aligned_tag) {
        constexpr int CR = decltype(cr_tag)::value;
        using KvT = typename decltype(kvt_tag)::type;
        constexpr bool A16 = decltype(aligned_tag)::value;
        compress_norm_b1_insert_kernel<CR, KvT, A16><<<grid, block, 0, stream>>>(
            reinterpret_cast<const KvT*>(kv_score.data_ptr()),
            kv_score.stride(0),
            reinterpret_cast<const __nv_bfloat16*>(norm_weight.data_ptr()),
            eps_f,
            positions.data_ptr(),
            pos_is_i64,
            cos_sin_cache.data_ptr<float>(),
            cos_sin_cache.stride(0),
            cos_sin_cache.size(0),
            query_spans_ptr,
            has_row_requests ? row_requests.data_ptr() : nullptr,
            row_req_is_i64,
            has_row_requests,
            req_slot_ids.data_ptr<int32_t>(),
            page_table.data_ptr<int32_t>(),
            page_table.stride(0),
            page_table.size(0),
            page_table.size(1),
            page_table_indexed_by_slot,
            rows_per_page,
            rpp_shift,
            latent_cache.data_ptr<std::uint8_t>(),
            latent_page_stride_bytes,
            p_in_l,
            p_in_g,
            p_in_p,
            p_out_l,
            p_out_g,
            p_out_p,
            ckpt_l,
            ckpt_g,
            ckpt_p,
            reinterpret_cast<__nv_bfloat16*>(latent_out_bf16.data_ptr()),
            latent_out_bf16.stride(0),
            cached_toks_ptr,
            comp_num_requests,
            latent_num_pages,
            num_rows);
    };

    if (compress_ratio == 1) {
        if (kv_score.scalar_type() == torch::kBFloat16) {
            if (aligned16) launch_compress(std::integral_constant<int, 1>{}, std::type_identity<__nv_bfloat16>{}, std::true_type{});
            else launch_compress(std::integral_constant<int, 1>{}, std::type_identity<__nv_bfloat16>{}, std::false_type{});
        } else {
            if (aligned16) launch_compress(std::integral_constant<int, 1>{}, std::type_identity<float>{}, std::true_type{});
            else launch_compress(std::integral_constant<int, 1>{}, std::type_identity<float>{}, std::false_type{});
        }
    } else {
        if (kv_score.scalar_type() == torch::kBFloat16) {
            if (aligned16) launch_compress(std::integral_constant<int, 2>{}, std::type_identity<__nv_bfloat16>{}, std::true_type{});
            else launch_compress(std::integral_constant<int, 2>{}, std::type_identity<__nv_bfloat16>{}, std::false_type{});
        } else {
            if (aligned16) launch_compress(std::integral_constant<int, 2>{}, std::type_identity<float>{}, std::true_type{});
            else launch_compress(std::integral_constant<int, 2>{}, std::type_identity<float>{}, std::false_type{});
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void commit_c2_pending(
    const torch::Tensor& req_slot_ids,
    const torch::Tensor& src_latent,
    const torch::Tensor& src_gate,
    const torch::Tensor& src_pos,
    torch::Tensor dst_latent,
    torch::Tensor dst_gate,
    torch::Tensor dst_pos) {
    TORCH_CHECK(req_slot_ids.is_cuda() && req_slot_ids.scalar_type() == torch::kInt32 &&
                    req_slot_ids.is_contiguous(),
                "req_slot_ids must be contiguous int32 CUDA tensor");
    TORCH_CHECK(src_latent.is_cuda() && src_latent.scalar_type() == torch::kFloat32 &&
                    src_latent.is_contiguous() && src_latent.dim() == 2 && src_latent.size(1) == kHeadDim,
                "src_latent must be contiguous float32 [max_seqs, 512]");
    TORCH_CHECK(src_gate.is_cuda() && src_gate.scalar_type() == torch::kFloat32 &&
                    src_gate.is_contiguous() && src_gate.dim() == 2 && src_gate.size(1) == kHeadDim,
                "src_gate must be contiguous float32 [max_seqs, 512]");
    TORCH_CHECK(src_pos.is_cuda() && src_pos.scalar_type() == torch::kInt32 && src_pos.is_contiguous(),
                "src_pos must be contiguous int32 [max_seqs]");
    TORCH_CHECK(dst_latent.is_cuda() && dst_latent.scalar_type() == torch::kFloat32 &&
                    dst_latent.is_contiguous() && dst_latent.dim() == 2 && dst_latent.size(1) == kHeadDim,
                "dst_latent must be contiguous float32 [max_seqs, 512]");
    TORCH_CHECK(dst_gate.is_cuda() && dst_gate.scalar_type() == torch::kFloat32 &&
                    dst_gate.is_contiguous() && dst_gate.dim() == 2 && dst_gate.size(1) == kHeadDim,
                "dst_gate must be contiguous float32 [max_seqs, 512]");
    TORCH_CHECK(dst_pos.is_cuda() && dst_pos.scalar_type() == torch::kInt32 && dst_pos.is_contiguous(),
                "dst_pos must be contiguous int32 [max_seqs]");

    const int64_t num_reqs = req_slot_ids.numel();
    if (num_reqs == 0) return;

    const c10::cuda::CUDAGuard device_guard(dst_latent.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    commit_c2_pending_kernel<<<static_cast<unsigned>(num_reqs), 128, 0, stream>>>(
        req_slot_ids.data_ptr<int32_t>(),
        src_latent.data_ptr<float>(),
        src_gate.data_ptr<float>(),
        src_pos.data_ptr<int32_t>(),
        dst_latent.data_ptr<float>(),
        dst_gate.data_ptr<float>(),
        dst_pos.data_ptr<int32_t>(),
        num_reqs);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void commit_verify_c2_pending(
    const torch::Tensor& accepted_counts,
    const torch::Tensor& query_spans,
    const torch::Tensor& req_slot_ids,
    const torch::Tensor& c2_ckpt_latent,
    const torch::Tensor& c2_ckpt_gate,
    const torch::Tensor& c2_ckpt_pos,
    torch::Tensor c2_dst_latent,
    torch::Tensor c2_dst_gate,
    torch::Tensor c2_dst_pos,
    const std::optional<torch::Tensor>& next_tokens) {
    TORCH_CHECK(accepted_counts.is_cuda() && accepted_counts.scalar_type() == torch::kInt32 &&
                    accepted_counts.is_contiguous(),
                "accepted_counts must be contiguous int32 CUDA tensor");
    TORCH_CHECK(query_spans.is_cuda() && query_spans.scalar_type() == torch::kInt32 &&
                    query_spans.is_contiguous() && query_spans.dim() == 2 && query_spans.size(1) == 3,
                "query_spans must be contiguous int32 [B, 3] CUDA tensor");
    TORCH_CHECK(req_slot_ids.is_cuda() && req_slot_ids.scalar_type() == torch::kInt32 &&
                    req_slot_ids.is_contiguous(),
                "req_slot_ids must be contiguous int32 CUDA tensor");
    TORCH_CHECK(c2_ckpt_latent.is_cuda() && c2_ckpt_latent.scalar_type() == torch::kFloat32 &&
                    c2_ckpt_latent.is_contiguous() && c2_ckpt_latent.dim() == 2 &&
                    c2_ckpt_latent.size(1) == kHeadDim,
                "c2_ckpt_latent must be contiguous float32 [max_verify_rows, 512]");
    TORCH_CHECK(c2_ckpt_gate.is_cuda() && c2_ckpt_gate.scalar_type() == torch::kFloat32 &&
                    c2_ckpt_gate.is_contiguous() && c2_ckpt_gate.dim() == 2 &&
                    c2_ckpt_gate.size(1) == kHeadDim,
                "c2_ckpt_gate must be contiguous float32 [max_verify_rows, 512]");
    TORCH_CHECK(c2_ckpt_pos.is_cuda() && c2_ckpt_pos.scalar_type() == torch::kInt32 &&
                    c2_ckpt_pos.is_contiguous(),
                "c2_ckpt_pos must be contiguous int32 [max_verify_rows]");
    TORCH_CHECK(c2_dst_latent.is_cuda() && c2_dst_latent.scalar_type() == torch::kFloat32 &&
                    c2_dst_latent.is_contiguous() && c2_dst_latent.dim() == 2 &&
                    c2_dst_latent.size(1) == kHeadDim,
                "c2_dst_latent must be contiguous float32 [max_seqs, 512]");
    TORCH_CHECK(c2_dst_gate.is_cuda() && c2_dst_gate.scalar_type() == torch::kFloat32 &&
                    c2_dst_gate.is_contiguous() && c2_dst_gate.dim() == 2 &&
                    c2_dst_gate.size(1) == kHeadDim,
                "c2_dst_gate must be contiguous float32 [max_seqs, 512]");
    TORCH_CHECK(c2_dst_pos.is_cuda() && c2_dst_pos.scalar_type() == torch::kInt32 &&
                    c2_dst_pos.is_contiguous(),
                "c2_dst_pos must be contiguous int32 [max_seqs]");

    const int64_t num_reqs = query_spans.size(0);
    if (num_reqs == 0) return;
    TORCH_CHECK(accepted_counts.numel() >= num_reqs, "accepted_counts length < B");
    TORCH_CHECK(req_slot_ids.numel() >= num_reqs, "req_slot_ids length < B");
    TORCH_CHECK(c2_ckpt_gate.sizes() == c2_ckpt_latent.sizes() &&
                    c2_ckpt_pos.numel() == c2_ckpt_latent.size(0) &&
                    c2_dst_gate.sizes() == c2_dst_latent.sizes() &&
                    c2_dst_pos.numel() == c2_dst_latent.size(0),
                "inconsistent C2 checkpoint or destination sizes");
    for (const auto& t : {accepted_counts, query_spans, req_slot_ids, c2_ckpt_latent,
                          c2_ckpt_gate, c2_ckpt_pos, c2_dst_gate, c2_dst_pos}) {
        TORCH_CHECK(t.device() == c2_dst_latent.device(), "C2 commit device mismatch");
    }

    const int32_t* next = nullptr;
    if (next_tokens.has_value()) {
        TORCH_CHECK(next_tokens->device() == c2_dst_latent.device() &&
                    next_tokens->scalar_type() == torch::kInt32 &&
                    next_tokens->is_contiguous() && next_tokens->numel() >= num_reqs,
                    "next_tokens must be contiguous int32 [>=B] on the C2 device");
        next = next_tokens->data_ptr<int32_t>();
    }
    const c10::cuda::CUDAGuard device_guard(c2_dst_latent.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    commit_verify_c2_pending_kernel<<<static_cast<unsigned>(num_reqs), 128, 0, stream>>>(
        next,
        accepted_counts.data_ptr<int32_t>(),
        query_spans.data_ptr<int32_t>(),
        req_slot_ids.data_ptr<int32_t>(),
        c2_ckpt_latent.data_ptr<float>(),
        c2_ckpt_gate.data_ptr<float>(),
        c2_ckpt_pos.data_ptr<int32_t>(),
        c2_dst_latent.data_ptr<float>(),
        c2_dst_gate.data_ptr<float>(),
        c2_dst_pos.data_ptr<int32_t>(),
        num_reqs,
        c2_ckpt_latent.size(0),
        c2_dst_latent.size(0));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void swa_snapshot_pack(
    const torch::Tensor& ring_ptrs_u64,
    const torch::Tensor& layer_valid_begin,
    const torch::Tensor& layer_valid_end,
    int64_t slot,
    int64_t ring_cap,
    int64_t ring_stride_bytes,
    torch::Tensor snapshot_swa_region,
    int64_t compact_cap,
    int64_t compact_layer_stride_bytes) {
    TORCH_CHECK(ring_ptrs_u64.is_cuda() && ring_ptrs_u64.is_contiguous() &&
                    (ring_ptrs_u64.scalar_type() == torch::kInt64 || ring_ptrs_u64.scalar_type() == torch::kUInt64),
                "ring_ptrs_u64 must be contiguous int64/uint64 CUDA tensor");
    TORCH_CHECK(layer_valid_begin.is_cuda() && layer_valid_begin.scalar_type() == torch::kInt32 &&
                    layer_valid_begin.is_contiguous(),
                "layer_valid_begin must be contiguous int32 CUDA tensor");
    TORCH_CHECK(layer_valid_end.is_cuda() && layer_valid_end.scalar_type() == torch::kInt32 &&
                    layer_valid_end.is_contiguous(),
                "layer_valid_end must be contiguous int32 CUDA tensor");
    TORCH_CHECK(snapshot_swa_region.is_cuda() && snapshot_swa_region.scalar_type() == torch::kUInt8 &&
                    snapshot_swa_region.is_contiguous(),
                "snapshot_swa_region must be contiguous uint8 CUDA tensor");
    TORCH_CHECK(slot >= 0 && ring_cap > 0 && compact_cap > 0, "invalid slot/cap");
    TORCH_CHECK(ring_stride_bytes >= ring_cap * kSwaRowBytes && (ring_stride_bytes % 16) == 0,
                "invalid ring_stride_bytes");
    TORCH_CHECK(compact_layer_stride_bytes >= compact_cap * kSwaRowBytes &&
                    (compact_layer_stride_bytes % 16) == 0,
                "invalid compact_layer_stride_bytes");

    const int64_t num_layers = ring_ptrs_u64.numel();
    if (num_layers == 0) return;
    TORCH_CHECK(layer_valid_begin.numel() == num_layers && layer_valid_end.numel() == num_layers,
                "layer valid bounds length mismatch");

    const c10::cuda::CUDAGuard device_guard(snapshot_swa_region.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    constexpr int kWarpsPerBlock = 4;
    const unsigned blocks_x = static_cast<unsigned>((compact_cap + kWarpsPerBlock - 1) / kWarpsPerBlock);
    const dim3 grid(blocks_x, static_cast<unsigned>(num_layers));
    const dim3 block(kWarpsPerBlock * kWarpSize);

    swa_snapshot_transfer_kernel<true><<<grid, block, 0, stream>>>(
        reinterpret_cast<const std::uint64_t*>(ring_ptrs_u64.data_ptr()),
        layer_valid_begin.data_ptr<int32_t>(),
        layer_valid_end.data_ptr<int32_t>(),
        slot,
        ring_cap,
        ring_stride_bytes,
        snapshot_swa_region.data_ptr<std::uint8_t>(),
        compact_cap,
        compact_layer_stride_bytes,
        num_layers);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void swa_snapshot_unpack(
    const torch::Tensor& snapshot_swa_region,
    int64_t compact_cap,
    int64_t compact_layer_stride_bytes,
    const torch::Tensor& ring_ptrs_u64,
    const torch::Tensor& layer_valid_begin,
    const torch::Tensor& layer_valid_end,
    int64_t slot,
    int64_t ring_cap,
    int64_t ring_stride_bytes) {
    TORCH_CHECK(ring_ptrs_u64.is_cuda() && ring_ptrs_u64.is_contiguous() &&
                    (ring_ptrs_u64.scalar_type() == torch::kInt64 || ring_ptrs_u64.scalar_type() == torch::kUInt64),
                "ring_ptrs_u64 must be contiguous int64/uint64 CUDA tensor");
    TORCH_CHECK(layer_valid_begin.is_cuda() && layer_valid_begin.scalar_type() == torch::kInt32 &&
                    layer_valid_begin.is_contiguous(),
                "layer_valid_begin must be contiguous int32 CUDA tensor");
    TORCH_CHECK(layer_valid_end.is_cuda() && layer_valid_end.scalar_type() == torch::kInt32 &&
                    layer_valid_end.is_contiguous(),
                "layer_valid_end must be contiguous int32 CUDA tensor");
    TORCH_CHECK(snapshot_swa_region.is_cuda() && snapshot_swa_region.scalar_type() == torch::kUInt8 &&
                    snapshot_swa_region.is_contiguous(),
                "snapshot_swa_region must be contiguous uint8 CUDA tensor");
    TORCH_CHECK(slot >= 0 && ring_cap > 0 && compact_cap > 0, "invalid slot/cap");
    TORCH_CHECK(ring_stride_bytes >= ring_cap * kSwaRowBytes && (ring_stride_bytes % 16) == 0,
                "invalid ring_stride_bytes");
    TORCH_CHECK(compact_layer_stride_bytes >= compact_cap * kSwaRowBytes &&
                    (compact_layer_stride_bytes % 16) == 0,
                "invalid compact_layer_stride_bytes");

    const int64_t num_layers = ring_ptrs_u64.numel();
    if (num_layers == 0) return;
    TORCH_CHECK(layer_valid_begin.numel() == num_layers && layer_valid_end.numel() == num_layers,
                "layer valid bounds length mismatch");

    const c10::cuda::CUDAGuard device_guard(snapshot_swa_region.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    constexpr int kWarpsPerBlock = 4;
    const unsigned blocks_x = static_cast<unsigned>((compact_cap + kWarpsPerBlock - 1) / kWarpsPerBlock);
    const dim3 grid(blocks_x, static_cast<unsigned>(num_layers));
    const dim3 block(kWarpsPerBlock * kWarpSize);

    swa_snapshot_transfer_kernel<false><<<grid, block, 0, stream>>>(
        reinterpret_cast<const std::uint64_t*>(ring_ptrs_u64.data_ptr()),
        layer_valid_begin.data_ptr<int32_t>(),
        layer_valid_end.data_ptr<int32_t>(),
        slot,
        ring_cap,
        ring_stride_bytes,
        const_cast<std::uint8_t*>(snapshot_swa_region.data_ptr<std::uint8_t>()),
        compact_cap,
        compact_layer_stride_bytes,
        num_layers);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void advance_swa_ranges_batch(
    const torch::Tensor& req_slot_ids,
    const torch::Tensor& first_positions,
    const torch::Tensor& new_ends,
    torch::Tensor valid_begin,
    torch::Tensor valid_end,
    int64_t sliding_window,
    const std::optional<torch::Tensor>& device_req_count,
    const std::optional<torch::Tensor>& valid_begin_2,
    const std::optional<torch::Tensor>& valid_end_2,
    const std::optional<torch::Tensor>& valid_begin_3,
    const std::optional<torch::Tensor>& valid_end_3,
    const std::optional<torch::Tensor>& accepted_counts,
    const std::optional<torch::Tensor>& rng_counter_src,
    const std::optional<torch::Tensor>& rng_counter_dst,
    const std::optional<torch::Tensor>& last_tokens_src,
    const std::optional<torch::Tensor>& last_tokens_dst,
    const std::optional<torch::Tensor>& verify_base) {
    TORCH_CHECK(req_slot_ids.is_cuda() && req_slot_ids.scalar_type() == torch::kInt32 &&
                    req_slot_ids.is_contiguous(),
                "req_slot_ids must be contiguous int32 CUDA tensor");
    TORCH_CHECK(first_positions.is_cuda() && first_positions.scalar_type() == torch::kInt32 &&
                    first_positions.is_contiguous(),
                "first_positions must be contiguous int32 CUDA tensor");
    TORCH_CHECK(new_ends.is_cuda() && new_ends.scalar_type() == torch::kInt32 &&
                    new_ends.is_contiguous(),
                "new_ends must be contiguous int32 CUDA tensor");
    TORCH_CHECK(valid_begin.is_cuda() && valid_begin.scalar_type() == torch::kInt32 &&
                    valid_begin.is_contiguous(),
                "valid_begin must be contiguous int32 CUDA tensor");
    TORCH_CHECK(valid_end.is_cuda() && valid_end.scalar_type() == torch::kInt32 &&
                    valid_end.is_contiguous(),
                "valid_end must be contiguous int32 CUDA tensor");
    TORCH_CHECK(valid_begin.numel() == valid_end.numel(), "valid_begin/valid_end size mismatch");
    const auto device = valid_begin.device();
    TORCH_CHECK(req_slot_ids.device() == device && first_positions.device() == device &&
                    new_ends.device() == device && valid_end.device() == device,
                "SWA range device mismatch");
    for (const auto* opt : {&device_req_count, &valid_begin_2, &valid_end_2,
                            &valid_begin_3, &valid_end_3, &accepted_counts,
                            &rng_counter_src, &rng_counter_dst}) {
        TORCH_CHECK(!opt->has_value() || !opt->value().defined() ||
                        opt->value().device() == device, "SWA control device mismatch");
    }

    const int64_t num_reqs = req_slot_ids.numel();
    const int64_t max_seqs = valid_begin.numel();
    if (num_reqs == 0 || max_seqs == 0) return;
    TORCH_CHECK(first_positions.numel() >= num_reqs, "first_positions length < B");
    TORCH_CHECK(new_ends.numel() >= num_reqs, "new_ends length < B");

    const int32_t* dev_req_ptr = nullptr;
    if (device_req_count.has_value() && device_req_count->defined() && device_req_count->numel() > 0) {
        TORCH_CHECK(device_req_count->is_cuda() && device_req_count->scalar_type() == torch::kInt32 &&
                        device_req_count->is_contiguous(),
                    "device_req_count must be contiguous int32 CUDA tensor");
        dev_req_ptr = device_req_count->data_ptr<int32_t>();
    }

    int32_t* vb2_ptr = nullptr;
    int32_t* ve2_ptr = nullptr;
    if (valid_begin_2.has_value() && valid_begin_2->defined() &&
        valid_end_2.has_value() && valid_end_2->defined()) {
        TORCH_CHECK(valid_begin_2->is_cuda() && valid_begin_2->scalar_type() == torch::kInt32 &&
                        valid_begin_2->is_contiguous() && valid_begin_2->numel() == max_seqs,
                    "valid_begin_2 must match valid_begin");
        TORCH_CHECK(valid_end_2->is_cuda() && valid_end_2->scalar_type() == torch::kInt32 &&
                        valid_end_2->is_contiguous() && valid_end_2->numel() == max_seqs,
                    "valid_end_2 must match valid_end");
        vb2_ptr = valid_begin_2->data_ptr<int32_t>();
        ve2_ptr = valid_end_2->data_ptr<int32_t>();
    }

    int32_t* vb3_ptr = nullptr;
    int32_t* ve3_ptr = nullptr;
    if (valid_begin_3.has_value() && valid_begin_3->defined() &&
        valid_end_3.has_value() && valid_end_3->defined()) {
        TORCH_CHECK(valid_begin_3->is_cuda() && valid_begin_3->scalar_type() == torch::kInt32 &&
                        valid_begin_3->is_contiguous() && valid_begin_3->numel() == max_seqs,
                    "valid_begin_3 must match valid_begin");
        TORCH_CHECK(valid_end_3->is_cuda() && valid_end_3->scalar_type() == torch::kInt32 &&
                        valid_end_3->is_contiguous() && valid_end_3->numel() == max_seqs,
                    "valid_end_3 must match valid_end");
        vb3_ptr = valid_begin_3->data_ptr<int32_t>();
        ve3_ptr = valid_end_3->data_ptr<int32_t>();
    }

    const int32_t* acc_ptr = nullptr;
    if (accepted_counts.has_value() && accepted_counts->defined() && accepted_counts->numel() > 0) {
        TORCH_CHECK(accepted_counts->is_cuda() && accepted_counts->scalar_type() == torch::kInt32 &&
                        accepted_counts->is_contiguous() && accepted_counts->numel() >= num_reqs,
                    "accepted_counts must be contiguous int32 CUDA tensor [>=B]");
        acc_ptr = accepted_counts->data_ptr<int32_t>();
    }

    const int64_t* rng_src_ptr = nullptr;
    int64_t* rng_dst_ptr = nullptr;
    if (rng_counter_src.has_value() && rng_counter_src->defined() &&
        rng_counter_dst.has_value() && rng_counter_dst->defined()) {
        TORCH_CHECK(rng_counter_src->is_cuda() && rng_counter_src->scalar_type() == torch::kInt64 &&
                        rng_counter_src->is_contiguous() && rng_counter_src->numel() >= num_reqs,
                    "rng_counter_src must be contiguous int64 CUDA tensor [>=B]");
        TORCH_CHECK(rng_counter_dst->is_cuda() && rng_counter_dst->scalar_type() == torch::kInt64 &&
                        rng_counter_dst->is_contiguous() && rng_counter_dst->numel() >= max_seqs,
                    "rng_counter_dst must be contiguous int64 CUDA tensor [>=max_seqs]");
        rng_src_ptr = rng_counter_src->data_ptr<int64_t>();
        rng_dst_ptr = rng_counter_dst->data_ptr<int64_t>();
    }

    const int32_t* tok_src_ptr = nullptr;
    int32_t* tok_dst_ptr = nullptr;
    if (last_tokens_src.has_value() && last_tokens_src->defined()) {
        TORCH_CHECK(last_tokens_src->device() == valid_begin.device() &&
                        last_tokens_src->scalar_type() == torch::kInt32 &&
                        last_tokens_src->is_contiguous() && last_tokens_src->numel() >= num_reqs,
                    "last_tokens_src must be contiguous int32 CUDA tensor [>=B]");
        tok_src_ptr = last_tokens_src->data_ptr<int32_t>();
    }
    if (last_tokens_dst.has_value() && last_tokens_dst->defined()) {
        TORCH_CHECK(last_tokens_dst->device() == valid_begin.device() &&
                        last_tokens_dst->scalar_type() == torch::kInt32 &&
                        last_tokens_dst->is_contiguous() && last_tokens_dst->numel() >= max_seqs,
                    "last_tokens_dst must be contiguous int32 CUDA tensor [>=max_seqs]");
        tok_dst_ptr = last_tokens_dst->data_ptr<int32_t>();
    }

    int32_t* base_ptr = nullptr;
    if (verify_base.has_value()) {
        TORCH_CHECK(verify_base->device() == valid_begin.device() &&
                    verify_base->scalar_type() == torch::kInt32 &&
                    verify_base->is_contiguous() && verify_base->numel() == 3 * max_seqs,
                    "verify_base must be contiguous int32 [3, max_seqs]");
        base_ptr = verify_base->data_ptr<int32_t>();
    }
    const c10::cuda::CUDAGuard device_guard(valid_begin.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    constexpr int kThreads = 128;
    const unsigned blocks = static_cast<unsigned>((num_reqs + kThreads - 1) / kThreads);
    advance_swa_ranges_batch_kernel<<<blocks, kThreads, 0, stream>>>(
        req_slot_ids.data_ptr<int32_t>(),
        first_positions.data_ptr<int32_t>(),
        new_ends.data_ptr<int32_t>(),
        acc_ptr,
        dev_req_ptr,
        valid_begin.data_ptr<int32_t>(),
        valid_end.data_ptr<int32_t>(),
        vb2_ptr,
        ve2_ptr,
        vb3_ptr,
        ve3_ptr,
        rng_src_ptr,
        rng_dst_ptr,
        tok_src_ptr,
        tok_dst_ptr,
        base_ptr,
        static_cast<int32_t>(sliding_window),
        num_reqs,
        max_seqs);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace keel_deepseek_v41
