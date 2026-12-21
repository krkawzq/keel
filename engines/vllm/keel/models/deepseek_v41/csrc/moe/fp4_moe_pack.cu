// GPU B1 weight packer, BF16->MXFP8 quantizer, deterministic routing counting sort,
// and canonical ascending-expert slot combine for DeepSeek V4.1 SM90a fp4_moe.

#include "moe/fp4_experts/contract.h"
#include "moe/fp4_experts/w4a8_layout.h"
#include "moe/moe_ops.h"
#include "moe/router_common.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <torch/types.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <tuple>

namespace keel_deepseek_v41 {
namespace {

namespace w4a8 = deepseek_v41::kernels::sm90a::moe::w4a8;
using keel_deepseek_v41::moe::kFullMask;
using keel_deepseek_v41::moe::load_global_v4_stream;
using keel_deepseek_v41::moe::pdl_trigger;
using keel_deepseek_v41::moe::pdl_wait;

inline constexpr int kHidden = 5120;
inline constexpr int kHiddenGroups = kHidden / 32;  // 160
inline constexpr int kW1Window = 16;
inline constexpr int kW13Windows = kHiddenGroups / kW1Window;  // 10
inline constexpr int kRowTiles = kHidden / 64;                 // 80

__host__ __device__ __forceinline__ int b1_block_bytes(int g) {
    return g * 1024 + ((g + 3) / 4) * 256;
}

__device__ __forceinline__ std::uint8_t nibble_at(const std::uint8_t* row_codes, int k) {
    const std::uint8_t byte = row_codes[k >> 1];
    return (k & 1) ? static_cast<std::uint8_t>(byte >> 4) : static_cast<std::uint8_t>(byte & 0x0Fu);
}

// Packs w13_weight [E, 2*I_local, 2560] + w13_weight_scale [E, 2*I_local, 160]
// into B1 layout: [E][hb][10 windows][words 16 KiB | meta 1 KiB].
// Grid: (hb * 10, E), Block: 128 threads (one warpgroup per (tile, window)).
__global__ void __launch_bounds__(128) pack_b1_w13_kernel(
    const std::uint8_t* __restrict__ w13_codes,
    const std::uint8_t* __restrict__ w13_scales,
    std::uint8_t* __restrict__ out_w13,
    int i_local,
    int hb) {
    const int e = static_cast<int>(blockIdx.y);
    const int tw = static_cast<int>(blockIdx.x);
    const int tile = tw / kW13Windows;
    const int win = tw % kW13Windows;
    const int tid = static_cast<int>(threadIdx.x);
    const int quad = tid & 3;

    constexpr int kBlockBytes = kW1Window * 1024 + (kW1Window / 4) * 256;  // 17408
    const std::size_t expert_bytes = static_cast<std::size_t>(hb) * kW13Windows * kBlockBytes;
    std::uint8_t* block_out =
        out_w13 + static_cast<std::size_t>(e) * expert_bytes + static_cast<std::size_t>(tw) * kBlockBytes;
    auto* words_out = reinterpret_cast<std::uint32_t*>(block_out);
    std::uint8_t* meta_out = block_out + kW1Window * 1024;

    const std::size_t expert_code_base = static_cast<std::size_t>(e) * (2 * i_local) * (kHidden / 2);
    const std::size_t expert_scale_base = static_cast<std::size_t>(e) * (2 * i_local) * kHiddenGroups;

#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int r = w4a8::frag_row(tid, h);
        // Gate/up rows interleaved by 8: even 8-row chunk -> w1, odd -> w3.
        const int chunk8 = r >> 3;
        const int half_row = tile * 32 + (chunk8 >> 1) * 8 + (r & 7);
        const int src_row = ((chunk8 & 1) ? i_local : 0) + half_row;
        const std::uint8_t* row_codes =
            w13_codes + expert_code_base + static_cast<std::size_t>(src_row) * (kHidden / 2);
        const std::uint8_t* row_scales =
            w13_scales + expert_scale_base + static_cast<std::size_t>(src_row) * kHiddenGroups;

        for (int gg = 0; gg < kW1Window; ++gg) {
            const int gk = win * kW1Window + gg;
            std::uint8_t codes[8];
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                codes[s] = nibble_at(row_codes, gk * 32 + w4a8::fp8_slot_k(s, quad));
            }
            words_out[w4a8::word_index(0, gg, kW1Window, tid, h)] = w4a8::place_word(w4a8::Path::b1, codes);
            if (quad == 0) {
                meta_out[w4a8::meta_index(0, gg, kW1Window, tid, h)] = row_scales[gk];
            }
        }
    }
}

// Packs w2_weight [E, 5120, I_local/2] + w2_weight_scale [E, 5120, I_local/32]
// into B1 layout: [E][80 row tiles][words hb KiB | meta ceil(hb/4)*256 B].
// Grid: (80, E), Block: 128 threads.
__global__ void __launch_bounds__(128) pack_b1_w2_kernel(
    const std::uint8_t* __restrict__ w2_codes,
    const std::uint8_t* __restrict__ w2_scales,
    std::uint8_t* __restrict__ out_w2,
    int i_local,
    int hb) {
    const int e = static_cast<int>(blockIdx.y);
    const int rt = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int quad = tid & 3;

    const int meta_bytes = ((hb + 3) / 4) * 256;
    const int block_bytes = hb * 1024 + meta_bytes;
    const std::size_t expert_bytes = static_cast<std::size_t>(kRowTiles) * block_bytes;
    std::uint8_t* block_out =
        out_w2 + static_cast<std::size_t>(e) * expert_bytes + static_cast<std::size_t>(rt) * block_bytes;
    auto* words_out = reinterpret_cast<std::uint32_t*>(block_out);
    std::uint8_t* meta_out = block_out + hb * 1024;

    // Zero padded meta bytes when hb is not a multiple of 4 (e.g., hb=18 or hb=9).
    for (int i = tid; i < meta_bytes; i += 128) {
        meta_out[i] = 0;
    }
    __syncthreads();

    const std::size_t expert_code_base = static_cast<std::size_t>(e) * kHidden * (i_local / 2);
    const std::size_t expert_scale_base = static_cast<std::size_t>(e) * kHidden * hb;

#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int src_row = rt * 64 + w4a8::frag_row(tid, h);
        const std::uint8_t* row_codes =
            w2_codes + expert_code_base + static_cast<std::size_t>(src_row) * (i_local / 2);
        const std::uint8_t* row_scales =
            w2_scales + expert_scale_base + static_cast<std::size_t>(src_row) * hb;

        for (int gg = 0; gg < hb; ++gg) {
            std::uint8_t codes[8];
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                codes[s] = nibble_at(row_codes, gg * 32 + w4a8::fp8_slot_k(s, quad));
            }
            words_out[w4a8::word_index(0, gg, hb, tid, h)] = w4a8::place_word(w4a8::Path::b1, codes);
            if (quad == 0) {
                meta_out[w4a8::meta_index(0, gg, hb, tid, h)] = row_scales[gg];
            }
        }
    }
}

// ============================================================================
// Fused BF16->MXFP8 quantization + parallel deterministic bitmap-popc sort
// ============================================================================

__device__ __forceinline__ std::uint32_t ue8m0_exponent_f32(float amax) {
    const float scaled = __fmul_rn(fmaxf(amax, 1e-4f), 1.0f / 448.0f);
    const std::uint32_t bits = __float_as_uint(scaled);
    return ((bits >> 23) & 0xffu) + ((bits & 0x7fffffu) != 0u);
}

// Exclusive scan over E threads (E = 384 -> 12 warps, E = 128 -> 4 warps).
// Packed value format: low 20 bits = count, high 12 bits = active flag (0 or 1).
template <int E>
__device__ __forceinline__ std::uint32_t block_exclusive_scan_e(
    std::uint32_t val,
    std::uint32_t* s_warp,
    std::uint32_t& total_out) {
    constexpr int kWarps = E / 32;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    std::uint32_t inc = val;
    if (tid < E) {
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const std::uint32_t up = __shfl_up_sync(kFullMask, inc, off);
            if (lane >= off) inc += up;
        }
        if (lane == 31) {
            s_warp[warp] = inc;
        }
    }
    __syncthreads();

    if (warp == 0) {
        std::uint32_t wv = (lane < kWarps) ? s_warp[lane] : 0u;
#pragma unroll
        for (int off = 1; off < kWarps; off <<= 1) {
            const std::uint32_t up = __shfl_up_sync(kFullMask, wv, off);
            if (lane >= off) wv += up;
        }
        if (lane < kWarps) {
            s_warp[lane] = wv;
        }
    }
    __syncthreads();

    total_out = s_warp[kWarps - 1];
    if (tid < E) {
        const std::uint32_t warp_base = (warp > 0) ? s_warp[warp - 1] : 0u;
        return warp_base + inc - val;
    }
    return 0u;
}

__device__ __forceinline__ void quantize_row_bf16_to_mxfp8(
    const __nv_bfloat16* __restrict__ x_bf16,
    std::uint8_t* __restrict__ x_fp8,
    std::uint8_t* __restrict__ x_scale,
    std::size_t row) {
    const int tid = static_cast<int>(threadIdx.x);  // 0..639
    const int group = tid >> 2;                     // 0..159
    const int q = tid & 3;                          // 0..3 (8 elems each)
    const uint4 raw = load_global_v4_stream(x_bf16 + row * kHidden + tid * 8);
    const std::uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
    float y[8];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        y[2 * i] = __uint_as_float(words[i] << 16);
        y[2 * i + 1] = __uint_as_float(words[i] & 0xffff0000u);
        amax = fmaxf(amax, fabsf(y[2 * i]));
        amax = fmaxf(amax, fabsf(y[2 * i + 1]));
    }
    amax = fmaxf(amax, __shfl_xor_sync(kFullMask, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(kFullMask, amax, 2));
    const std::uint32_t exp = ue8m0_exponent_f32(amax);
    const float inv = __uint_as_float((254u - exp) << 23);

    std::uint32_t out_w[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        std::uint32_t w = 0;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const float2 pair = make_float2(
                __fmul_rn(y[4 * h + 2 * p], inv),
                __fmul_rn(y[4 * h + 2 * p + 1], inv));
            const __nv_fp8x2_storage_t codes = __nv_cvt_float2_to_fp8x2(pair, __NV_SATFINITE, __NV_E4M3);
            w |= static_cast<std::uint32_t>(codes) << (16 * p);
        }
        out_w[h] = w;
    }
    *reinterpret_cast<uint2*>(x_fp8 + row * kHidden + tid * 8) = make_uint2(out_w[0], out_w[1]);
    if (q == 0) {
        x_scale[row * kHiddenGroups + group] = static_cast<std::uint8_t>(exp);
    }
}

// Single-launch fused quant + parallel bitmap-popc deterministic sort for T <= 256.
// Sort CTA is placed at blockIdx.x == 0 so it launches immediately without waiting
// for quantization CTAs to drain.
template <int E, int K>
__global__ void __launch_bounds__(640) moe_fp4_prep_small_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const std::int32_t* __restrict__ topk_ids,
    std::uint8_t* __restrict__ x_fp8,
    std::uint8_t* __restrict__ x_scale,
    std::int32_t* __restrict__ expert_count,
    std::int32_t* __restrict__ expert_offset,
    std::int32_t* __restrict__ sorted_slot,
    std::int32_t* __restrict__ active_experts,
    std::int32_t* __restrict__ num_active,
    int T) {
    pdl_wait();
    pdl_trigger();

    const int bid = static_cast<int>(blockIdx.x);
    if (bid > 0) {
        quantize_row_bf16_to_mxfp8(x_bf16, x_fp8, x_scale, static_cast<std::size_t>(bid - 1));
        return;
    }

    __shared__ std::uint32_t s_bitmap[E * 8];
    __shared__ std::int32_t s_idx[256 * K];
    __shared__ std::int32_t s_off[E];
    __shared__ std::uint32_t s_warp[16];

    const int tid = static_cast<int>(threadIdx.x);
    const int total_slots = T * K;
    const int nwords = (T + 31) >> 5;

    for (int i = tid; i < E * nwords; i += 640) {
        s_bitmap[i] = 0u;
    }
    __syncthreads();

    for (int s = tid; s < total_slots; s += 640) {
        const std::int32_t eid = topk_ids[s];
        s_idx[s] = eid;
        if (eid >= 0 && eid < E) {
            const int row = s / K;
            atomicOr(&s_bitmap[eid * nwords + (row >> 5)], 1u << (row & 31));
        }
    }
    __syncthreads();

    std::uint32_t cnt = 0u;
    if (tid < E) {
        const std::uint32_t* b = &s_bitmap[tid * nwords];
        for (int w = 0; w < nwords; ++w) {
            cnt += static_cast<std::uint32_t>(__popc(b[w]));
        }
    }
    const std::uint32_t packed = cnt | ((cnt > 0u ? 1u : 0u) << 20);
    std::uint32_t total_packed = 0u;
    const std::uint32_t prefix = block_exclusive_scan_e<E>(packed, s_warp, total_packed);

    if (tid < E) {
        const std::int32_t off = static_cast<std::int32_t>(prefix & 0xfffffu);
        const std::int32_t act_pos = static_cast<std::int32_t>(prefix >> 20);
        s_off[tid] = off;
        expert_count[tid] = static_cast<std::int32_t>(cnt);
        expert_offset[tid] = off;
        if (cnt > 0u) {
            active_experts[act_pos] = tid;
        }
        if (tid == 0) {
            expert_offset[E] = static_cast<std::int32_t>(total_packed & 0xfffffu);
            num_active[0] = static_cast<std::int32_t>(total_packed >> 20);
        }
    }
    __syncthreads();

    for (int s = tid; s < total_slots; s += 640) {
        const std::int32_t eid = s_idx[s];
        if (eid >= 0 && eid < E) {
            const int row = s / K;
            const int word = row >> 5;
            const std::uint32_t* b = &s_bitmap[eid * nwords];
            int rank = __popc(b[word] & ((1u << (row & 31)) - 1u));
            for (int w = 0; w < word; ++w) {
                rank += __popc(b[w]);
            }
            sorted_slot[s_off[eid] + rank] = s;
        }
    }
}

// Pass 1 for T > 256: histogram CTAs run first (bid < num_tiles), quant CTAs follow.
template <int E, int K>
__global__ void __launch_bounds__(640) moe_fp4_prep_quant_hist_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const std::int32_t* __restrict__ topk_ids,
    std::uint8_t* __restrict__ x_fp8,
    std::uint8_t* __restrict__ x_scale,
    std::int32_t* __restrict__ tile_hist,
    int T,
    int num_tiles) {
    pdl_wait();
    pdl_trigger();

    const int bid = static_cast<int>(blockIdx.x);
    if (bid >= num_tiles) {
        quantize_row_bf16_to_mxfp8(x_bf16, x_fp8, x_scale, static_cast<std::size_t>(bid - num_tiles));
        return;
    }

    const int tb = bid;
    const int row0 = tb * 128;
    const int rows_here = min(128, T - row0);
    if (rows_here <= 0) return;

    __shared__ std::uint32_t s_bitmap[E * 4];
    const int tid = static_cast<int>(threadIdx.x);
    for (int i = tid; i < E * 4; i += 640) {
        s_bitmap[i] = 0u;
    }
    __syncthreads();

    const int slots_here = rows_here * K;
    const std::int32_t* ids_base = topk_ids + static_cast<std::size_t>(row0) * K;
    for (int s = tid; s < slots_here; s += 640) {
        const std::int32_t eid = ids_base[s];
        if (eid >= 0 && eid < E) {
            const int row = s / K;
            atomicOr(&s_bitmap[eid * 4 + (row >> 5)], 1u << (row & 31));
        }
    }
    __syncthreads();

    if (tid < E) {
        const std::uint32_t* b = &s_bitmap[tid * 4];
        const std::int32_t cnt = __popc(b[0]) + __popc(b[1]) + __popc(b[2]) + __popc(b[3]);
        tile_hist[static_cast<std::size_t>(tb) * E + tid] = cnt;
    }
}

// Pass 2 for T > 128: parallel prefix over tiles + 128-row bitmap-popc deterministic scatter.
template <int E, int K>
__global__ void __launch_bounds__(E) moe_fp4_prep_place_kernel(
    const std::int32_t* __restrict__ topk_ids,
    const std::int32_t* __restrict__ tile_hist,
    std::int32_t* __restrict__ expert_count,
    std::int32_t* __restrict__ expert_offset,
    std::int32_t* __restrict__ sorted_slot,
    std::int32_t* __restrict__ active_experts,
    std::int32_t* __restrict__ num_active,
    int T,
    int num_tiles) {
    pdl_wait();
    pdl_trigger();

    __shared__ std::uint32_t s_bitmap[E * 4];
    __shared__ std::int32_t s_idx[128 * K];
    __shared__ std::int32_t s_base[E];
    __shared__ std::uint32_t s_warp[16];

    const int tb = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);  // 0..E-1
    const int row0 = tb * 128;
    const int rows_here = min(128, T - row0);

    std::int32_t prior = 0;
    std::int32_t total = 0;
    for (int t = 0; t < num_tiles; ++t) {
        const std::int32_t c = __ldcg(tile_hist + static_cast<std::size_t>(t) * E + tid);
        if (t < tb) prior += c;
        total += c;
    }

    const std::uint32_t packed = static_cast<std::uint32_t>(total) | ((total > 0 ? 1u : 0u) << 20);
    std::uint32_t total_packed = 0u;
    const std::uint32_t prefix = block_exclusive_scan_e<E>(packed, s_warp, total_packed);

    const std::int32_t off = static_cast<std::int32_t>(prefix & 0xfffffu);
    const std::int32_t act_pos = static_cast<std::int32_t>(prefix >> 20);
    s_base[tid] = off + prior;
    if (tb == 0) {
        expert_count[tid] = total;
        expert_offset[tid] = off;
        if (total > 0) {
            active_experts[act_pos] = tid;
        }
        if (tid == 0) {
            expert_offset[E] = static_cast<std::int32_t>(total_packed & 0xfffffu);
            num_active[0] = static_cast<std::int32_t>(total_packed >> 20);
        }
    }

#pragma unroll
    for (int w = 0; w < 4; ++w) {
        s_bitmap[tid * 4 + w] = 0u;
    }
    __syncthreads();

    const int slots_here = rows_here * K;
    const int slot_base = row0 * K;
    for (int s = tid; s < slots_here; s += E) {
        const std::int32_t eid = __ldcg(topk_ids + slot_base + s);
        s_idx[s] = eid;
        if (eid >= 0 && eid < E) {
            const int row = s / K;
            atomicOr(&s_bitmap[eid * 4 + (row >> 5)], 1u << (row & 31));
        }
    }
    __syncthreads();

    for (int s = tid; s < slots_here; s += E) {
        const std::int32_t eid = s_idx[s];
        if (eid >= 0 && eid < E) {
            const int row = s / K;
            const int word = row >> 5;
            const std::uint32_t* b = &s_bitmap[eid * 4];
            int rank = __popc(b[word] & ((1u << (row & 31)) - 1u));
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                if (w < word) rank += __popc(b[w]);
            }
            sorted_slot[s_base[eid] + rank] = slot_base + s;
        }
    }
}

// ============================================================================
// Canonical ascending-expert-id slot combine (+ optional shared expert output)
// ============================================================================

template <int K>
__device__ __forceinline__ std::uint32_t row_order_word_tp(const std::int32_t* idx) {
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
    std::uint32_t word = 0;
#pragma unroll
    for (int i = 0; i < K; ++i) {
        word |= static_cast<std::uint32_t>(order[i]) << (4 * i);
    }
    return word;
}

template <typename T>
__device__ __forceinline__ float4 load4_as_f32(const T* ptr) {
    if constexpr (std::is_same_v<T, float>) {
        const uint4 raw = load_global_v4_stream(ptr);
        return make_float4(__uint_as_float(raw.x), __uint_as_float(raw.y),
                           __uint_as_float(raw.z), __uint_as_float(raw.w));
    } else {
        uint2 raw;
        asm volatile("ld.global.L1::no_allocate.v2.u32 {%0,%1}, [%2];"
                     : "=r"(raw.x), "=r"(raw.y)
                     : "l"(ptr)
                     : "memory");
        return make_float4(__uint_as_float(raw.x << 16), __uint_as_float(raw.x & 0xffff0000u),
                           __uint_as_float(raw.y << 16), __uint_as_float(raw.y & 0xffff0000u));
    }
}

template <typename T, bool StreamStore>
__device__ __forceinline__ void store4_from_f32(T* ptr, float4 v) {
    if constexpr (std::is_same_v<T, float>) {
        if constexpr (StreamStore) {
            asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                         :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
        } else {
            *reinterpret_cast<float4*>(ptr) = v;
        }
    } else {
        const __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y);
        const __nv_bfloat162 hi = __floats2bfloat162_rn(v.z, v.w);
        const std::uint32_t u0 = *reinterpret_cast<const std::uint32_t*>(&lo);
        const std::uint32_t u1 = *reinterpret_cast<const std::uint32_t*>(&hi);
        if constexpr (StreamStore) {
            asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};"
                         :: "l"(ptr), "r"(u0), "r"(u1) : "memory");
        } else {
            *reinterpret_cast<uint2*>(ptr) = make_uint2(u0, u1);
        }
    }
}

// Adaptive multi-row / pre-wait combine kernel:
// - Pre-computes ascending-expert order from topk_ids BEFORE pdl_wait so it
// overlaps with the tail of fp4_moe.
// - Adapts Threads & RowsPerCta so small T spreads across 20..160 CTAs while
// large T amortizes syncs across 4 rows/CTA with streaming stores.
template <int K, int Threads, int RowsPerCta, typename SharedT, typename OutT, bool HasShared, bool StreamStore>
__global__ void __launch_bounds__(Threads) moe_combine_slots_kernel(
    const float* __restrict__ slots,
    const std::int32_t* __restrict__ topk_ids,
    const SharedT* __restrict__ shared_out,
    OutT* __restrict__ out,
    int T) {
    static_assert((kHidden / 4) % Threads == 0);
    __shared__ std::uint32_t s_order[RowsPerCta];

    const int row0 = static_cast<int>(blockIdx.y) * RowsPerCta;
    // topk_ids is ready prior to fp4_moe; pre-computing row order ahead of pdl_wait
    // hides routing latency behind fp4_moe's tail.
    if (static_cast<int>(threadIdx.x) < RowsPerCta && row0 + static_cast<int>(threadIdx.x) < T) {
        const int r = row0 + static_cast<int>(threadIdx.x);
        s_order[threadIdx.x] = row_order_word_tp<K>(topk_ids + static_cast<std::size_t>(r) * K);
    }

    pdl_wait();
    pdl_trigger();
    if (row0 >= T) return;
    __syncthreads();

    const int rows_here = min(RowsPerCta, T - row0);
    const int dim = (static_cast<int>(blockIdx.x) * Threads + static_cast<int>(threadIdx.x)) * 4;

#pragma unroll
    for (int ri = 0; ri < RowsPerCta; ++ri) {
        if (ri >= rows_here) break;
        const std::size_t row = static_cast<std::size_t>(row0 + ri);
        const std::uint32_t order = s_order[ri];
        float4 part[K];
#pragma unroll
        for (int i = 0; i < K; ++i) {
            const int j = static_cast<int>((order >> (4 * i)) & 0xfu);
            part[i] = load4_as_f32(slots + (row * K + j) * kHidden + dim);
        }
        float4 sh = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if constexpr (HasShared) {
            sh = load4_as_f32(shared_out + row * kHidden + dim);
        }

        float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int i = 0; i < K; ++i) {
            sum.x = __fadd_rn(sum.x, part[i].x);
            sum.y = __fadd_rn(sum.y, part[i].y);
            sum.z = __fadd_rn(sum.z, part[i].z);
            sum.w = __fadd_rn(sum.w, part[i].w);
        }
        if constexpr (HasShared) {
            sum.x = __fadd_rn(sum.x, sh.x);
            sum.y = __fadd_rn(sum.y, sh.y);
            sum.z = __fadd_rn(sum.z, sh.z);
            sum.w = __fadd_rn(sum.w, sh.w);
        }
        store4_from_f32<OutT, StreamStore>(out + row * kHidden + dim, sum);
    }
}

}  // namespace

void launch_moe_fp4_prep(
    const __nv_bfloat16* x_bf16,
    const std::int32_t* topk_ids,
    std::uint8_t* x_fp8,
    std::uint8_t* x_scale,
    std::int32_t* expert_count,
    std::int32_t* expert_offset,
    std::int32_t* sorted_slot,
    std::int32_t* active_experts,
    std::int32_t* num_active,
    std::int32_t* tile_hist,
    int T,
    int E,
    int K,
    cudaStream_t stream) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;

    cudaError_t err = cudaErrorInvalidValue;
    if (T <= 256) {
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(static_cast<unsigned>(T + 1));
        cfg.blockDim = dim3(640);
        cfg.stream = stream;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        if (E == 384 && K == 6) {
            err = cudaLaunchKernelEx(
                &cfg, moe_fp4_prep_small_kernel<384, 6>,
                x_bf16, topk_ids, x_fp8, x_scale,
                expert_count, expert_offset, sorted_slot, active_experts, num_active, T);
        } else if (E == 128 && K == 3) {
            err = cudaLaunchKernelEx(
                &cfg, moe_fp4_prep_small_kernel<128, 3>,
                x_bf16, topk_ids, x_fp8, x_scale,
                expert_count, expert_offset, sorted_slot, active_experts, num_active, T);
        }
        TORCH_CHECK(err == cudaSuccess, "moe_fp4_prep_small_kernel launch failed: ", cudaGetErrorString(err));
        return;
    }

    const int num_tiles = (T + 127) / 128;
    cudaLaunchConfig_t cfg1{};
    cfg1.gridDim = dim3(static_cast<unsigned>(T + num_tiles));
    cfg1.blockDim = dim3(640);
    cfg1.stream = stream;
    cfg1.attrs = &attr;
    cfg1.numAttrs = 1;

    cudaLaunchConfig_t cfg2{};
    cfg2.gridDim = dim3(static_cast<unsigned>(num_tiles));
    cfg2.blockDim = dim3(static_cast<unsigned>(E));
    cfg2.stream = stream;
    cfg2.attrs = &attr;
    cfg2.numAttrs = 1;

    if (E == 384 && K == 6) {
        err = cudaLaunchKernelEx(
            &cfg1, moe_fp4_prep_quant_hist_kernel<384, 6>,
            x_bf16, topk_ids, x_fp8, x_scale, tile_hist, T, num_tiles);
        TORCH_CHECK(err == cudaSuccess, "moe_fp4_prep_quant_hist launch failed: ", cudaGetErrorString(err));
        err = cudaLaunchKernelEx(
            &cfg2, moe_fp4_prep_place_kernel<384, 6>,
            topk_ids, tile_hist, expert_count, expert_offset, sorted_slot, active_experts, num_active, T, num_tiles);
    } else if (E == 128 && K == 3) {
        err = cudaLaunchKernelEx(
            &cfg1, moe_fp4_prep_quant_hist_kernel<128, 3>,
            x_bf16, topk_ids, x_fp8, x_scale, tile_hist, T, num_tiles);
        TORCH_CHECK(err == cudaSuccess, "moe_fp4_prep_quant_hist launch failed: ", cudaGetErrorString(err));
        err = cudaLaunchKernelEx(
            &cfg2, moe_fp4_prep_place_kernel<128, 3>,
            topk_ids, tile_hist, expert_count, expert_offset, sorted_slot, active_experts, num_active, T, num_tiles);
    }
    TORCH_CHECK(err == cudaSuccess, "moe_fp4_prep_place launch failed: ", cudaGetErrorString(err));
}

template <int K, int Threads, int RowsPerCta, bool StreamStore>
cudaError_t launch_combine_cfg(
    const float* slots,
    const std::int32_t* topk_ids,
    const void* shared_out,
    bool shared_is_fp32,
    void* out,
    bool out_is_fp32,
    int T,
    cudaStream_t stream) {
    constexpr int kColBlocks = (kHidden / 4) / Threads;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(static_cast<unsigned>(kColBlocks),
                       static_cast<unsigned>((T + RowsPerCta - 1) / RowsPerCta));
    cfg.blockDim = dim3(static_cast<unsigned>(Threads));
    cfg.stream = stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;

    const bool has_shared = (shared_out != nullptr);
#define KEEL_LAUNCH_COMBINE(SH_T, OUT_T, HAS_SH)                                                     \
    cudaLaunchKernelEx(                                                                              \
        &cfg, moe_combine_slots_kernel<K, Threads, RowsPerCta, SH_T, OUT_T, HAS_SH, StreamStore>,    \
        slots, topk_ids, static_cast<const SH_T*>(shared_out), static_cast<OUT_T*>(out), T)

    if (!has_shared) {
        return out_is_fp32 ? KEEL_LAUNCH_COMBINE(float, float, false)
                           : KEEL_LAUNCH_COMBINE(float, __nv_bfloat16, false);
    }
    if (shared_is_fp32) {
        return out_is_fp32 ? KEEL_LAUNCH_COMBINE(float, float, true)
                           : KEEL_LAUNCH_COMBINE(float, __nv_bfloat16, true);
    }
    return out_is_fp32 ? KEEL_LAUNCH_COMBINE(__nv_bfloat16, float, true)
                       : KEEL_LAUNCH_COMBINE(__nv_bfloat16, __nv_bfloat16, true);
#undef KEEL_LAUNCH_COMBINE
}

void launch_moe_combine_slots(
    const float* slots,
    const std::int32_t* topk_ids,
    const void* shared_out,
    bool shared_is_fp32,
    void* out,
    bool out_is_fp32,
    int T,
    int K,
    cudaStream_t stream) {
    cudaError_t err = cudaErrorInvalidValue;
    auto dispatch_k = [&](auto k_tag) {
        constexpr int KK = decltype(k_tag)::value;
        if (T <= 2) {
            return launch_combine_cfg<KK, 32, 1, false>(
                slots, topk_ids, shared_out, shared_is_fp32, out, out_is_fp32, T, stream);
        }
        if (T <= 16) {
            return launch_combine_cfg<KK, 64, 1, false>(
                slots, topk_ids, shared_out, shared_is_fp32, out, out_is_fp32, T, stream);
        }
        if (T < 128) {
            return launch_combine_cfg<KK, 256, 1, false>(
                slots, topk_ids, shared_out, shared_is_fp32, out, out_is_fp32, T, stream);
        }
        return launch_combine_cfg<KK, 256, 4, true>(
            slots, topk_ids, shared_out, shared_is_fp32, out, out_is_fp32, T, stream);
    };
    if (K == 6) {
        err = dispatch_k(std::integral_constant<int, 6>{});
    } else if (K == 3) {
        err = dispatch_k(std::integral_constant<int, 3>{});
    }
    TORCH_CHECK(err == cudaSuccess, "moe_combine_slots_kernel launch failed: ", cudaGetErrorString(err));
}

std::tuple<at::Tensor, at::Tensor> moe_fp4_pack_weights(
    const at::Tensor& w13_weight,
    const at::Tensor& w13_weight_scale,
    const at::Tensor& w2_weight,
    const at::Tensor& w2_weight_scale,
    int64_t tp_size) {
    TORCH_CHECK(tp_size == 4 || tp_size == 8, "moe_fp4_pack_weights: tp_size must be 4 or 8, got ", tp_size);
    TORCH_CHECK(w13_weight.is_cuda() && w13_weight_scale.is_cuda() &&
                    w2_weight.is_cuda() && w2_weight_scale.is_cuda(),
                "moe_fp4_pack_weights: all tensors must be CUDA");

    const int i_local = 2304 / static_cast<int>(tp_size);
    const int hb = i_local / 32;  // 18 for TP4, 9 for TP8

    TORCH_CHECK(w13_weight.dim() == 3 && w13_weight.size(1) == 2 * i_local && w13_weight.size(2) == kHidden / 2,
                "moe_fp4_pack_weights: w13_weight must be [E, 2*I_local, 2560]");
    const int64_t E = w13_weight.size(0);
    TORCH_CHECK(w13_weight_scale.dim() == 3 && w13_weight_scale.size(0) == E &&
                    w13_weight_scale.size(1) == 2 * i_local && w13_weight_scale.size(2) == kHiddenGroups,
                "moe_fp4_pack_weights: w13_weight_scale must be [E, 2*I_local, 160]");
    TORCH_CHECK(w2_weight.dim() == 3 && w2_weight.size(0) == E && w2_weight.size(1) == kHidden &&
                    w2_weight.size(2) == i_local / 2,
                "moe_fp4_pack_weights: w2_weight must be [E, 5120, I_local/2]");
    TORCH_CHECK(w2_weight_scale.dim() == 3 && w2_weight_scale.size(0) == E && w2_weight_scale.size(1) == kHidden &&
                    w2_weight_scale.size(2) == hb,
                "moe_fp4_pack_weights: w2_weight_scale must be [E, 5120, I_local/32]");

    c10::cuda::CUDAGuard guard(w13_weight.device());
    at::Tensor w13_c = w13_weight.contiguous();
    at::Tensor w13s_c = w13_weight_scale.contiguous();
    at::Tensor w2_c = w2_weight.contiguous();
    at::Tensor w2s_c = w2_weight_scale.contiguous();

    const int64_t expert_w13_bytes = static_cast<int64_t>(hb) * kW13Windows * b1_block_bytes(kW1Window);
    const int64_t expert_w2_bytes = static_cast<int64_t>(kRowTiles) * b1_block_bytes(hb);

    const auto u8_opts = w13_c.options().dtype(at::kByte);
    at::Tensor b1_w13 = at::empty({E * expert_w13_bytes}, u8_opts);
    at::Tensor b1_w2 = at::empty({E * expert_w2_bytes}, u8_opts);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(w13_c.get_device()).stream();
    pack_b1_w13_kernel<<<dim3(static_cast<unsigned>(hb * kW13Windows), static_cast<unsigned>(E)), 128, 0, stream>>>(
        reinterpret_cast<const std::uint8_t*>(w13_c.data_ptr()),
        reinterpret_cast<const std::uint8_t*>(w13s_c.data_ptr()),
        b1_w13.data_ptr<std::uint8_t>(),
        i_local, hb);
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "pack_b1_w13_kernel launch failed");

    pack_b1_w2_kernel<<<dim3(static_cast<unsigned>(kRowTiles), static_cast<unsigned>(E)), 128, 0, stream>>>(
        reinterpret_cast<const std::uint8_t*>(w2_c.data_ptr()),
        reinterpret_cast<const std::uint8_t*>(w2s_c.data_ptr()),
        b1_w2.data_ptr<std::uint8_t>(),
        i_local, hb);
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "pack_b1_w2_kernel launch failed");

    return std::make_tuple(b1_w13, b1_w2);
}

}  // namespace keel_deepseek_v41
