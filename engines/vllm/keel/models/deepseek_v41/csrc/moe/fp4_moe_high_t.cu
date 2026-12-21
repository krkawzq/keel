// High-T B1->FP8 E4M3 (default) and B1->BF16 (fallback) WGMMA Routed Experts launcher,
// fused quant+sort prep, and BF16-slot canonical combine.

#include "common/keel_deepseek_v41_contract.h"
#include "moe/fp4_experts/runtime.cuh"
#include "moe/fp4_experts/experts_high_t_bf16.cuh"
#include "moe/fp4_experts/experts_high_t_fp8.cuh"
#include "moe/router_common.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <torch/types.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace keel_deepseek_v41 {

namespace {

namespace ht = deepseek_v41::kernels::sm90a::moe::fp4_high_t_bf16;
namespace htf = deepseek_v41::kernels::sm90a::moe::fp4_high_t_fp8;
namespace d3 = deepseek_v41::kernels::sm90a::moe::fp4;
namespace moe_c = deepseek_v41::kernels::sm90a::moe;
using keel_deepseek_v41::moe::kFullMask;
using keel_deepseek_v41::moe::pdl_trigger;
using keel_deepseek_v41::moe::pdl_wait;

inline constexpr int kMaxDevices = 64;
inline constexpr int kHidden = 5120;
inline constexpr int kXScaleCols = kHidden / 128;  // 40
inline constexpr int kMaxFp4HighTRows = 16384;
inline constexpr int kDefaultFp4HighTRows = 8192;
inline constexpr int kMaxTopK = 6;

bool use_high_t_fp8_mode() {
    static const bool val = []() {
        const char* s = std::getenv("KEEL_DEEPSEEK_V41_MOE_HIGH_T_FP8");
        if (!s || !s[0]) s = std::getenv("KEEL_DEEPSEEK_V41_MOE_HIGHT_FP8");
        if (!s || !s[0]) return true;
        return std::atoi(s) != 0;
    }();
    return val;
}

bool parse_env_int(const char* s, int* out) {
    if (!s || !s[0]) return false;
    errno = 0;
    char* end = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (end == s || errno == ERANGE) return false;
    while (*end == ' ' || *end == '\t' || *end == '\n' || *end == '\r') ++end;
    if (*end != '\0') return false;
    if (v < static_cast<long>(INT_MIN) || v > static_cast<long>(INT_MAX)) return false;
    *out = static_cast<int>(v);
    return true;
}

int read_high_t_bm_override() {
    static const int val = []() {
        const char* s = std::getenv("KEEL_DEEPSEEK_V41_MOE_HIGH_T_BM");
        if (!s || !s[0]) s = std::getenv("KEEL_DEEPSEEK_V41_HIGHT_BM");
        if (!s || !s[0]) return -1;
        // Exact canonical string whitelist matching Python _use_high_t(): only "0" forces
        // Mid-T, and any non-canonical form (e.g. "00", "+0", "-0", " 0 ", "auto") falls
        // back to auto dispatch (-1).
        struct Entry {
            const char* str;
            int bm;
        };
        static constexpr Entry kWhitelist[] = {
            {"0", 0},     {"16", 16},   {"24", 24},   {"32", 32},   {"40", 40},
            {"48", 48},   {"64", 64},   {"80", 80},   {"82", 82},   {"84", 84},
            {"128", 128}, {"160", 160}, {"164", 164}, {"824", 824}, {"864", 864},
        };
        for (const auto& e : kWhitelist) {
            if (std::strcmp(s, e.str) == 0) return e.bm;
        }
        return -1;
    }();
    return val;
}

// Maximum token count routed to fused `fp4_low_lat_g8` before switching to High-T
// `Hybrid32_Ck40` (BM=824) on TP4 main layers. Unset default is 191 for TP4 main
// (routing T>=192 to Hybrid32_Ck40 + 3-segment h_fp8) and 256 for TP8 main.
int read_g8_max_t_threshold(bool* has_override = nullptr) {
    const char* s = std::getenv("KEEL_DEEPSEEK_V41_MOE_G8_MAX_T");
    int v = 0;
    if (!parse_env_int(s, &v)) {
        if (has_override) *has_override = false;
        return 191;
    }
    if (has_override) *has_override = true;
    if (v < 15) return 15;
    if (v > 320) return 320;
    return v;
}

// Returns: -1 = auto (default), 0 = force disable, 1 = force enable on all supported BMs.
int read_h_fp8_override() {
    const char* s = std::getenv("KEEL_DEEPSEEK_V41_MOE_H_FP8");
    int v = 0;
    if (!parse_env_int(s, &v)) return -1;
    return (v != 0) ? 1 : 0;
}

bool use_dyn128_mode() {
    const char* s = std::getenv("KEEL_DEEPSEEK_V41_MOE_DYN128");
    if (!s || !s[0]) return true;
    return std::atoi(s) != 0;
}

bool use_dyn128_cluster_mode() {
    const char* s = std::getenv("KEEL_DEEPSEEK_V41_MOE_DYN128_CLUSTER");
    if (s && s[0]) return std::atoi(s) != 0;
    // TP4 renorm-free 3-segment h_fp8 pairs 2x3=6 tiles per cluster; otherwise C1
    // avoids cross-SM cluster barriers and is preferred for L2-cached x_fp8.
    return read_h_fp8_override() > 0;
}

int read_dyn128_w2_ck() {
    const char* s = std::getenv("KEEL_DEEPSEEK_V41_MOE_DYN128_W2_CK");
    if (!s || !s[0]) return 80;
    const int v = std::atoi(s);
    if (v == 40 || v == 42 || v == 80) return v;
    return 80;
}

bool use_dyn128_w2_overlap() {
    const char* s = std::getenv("KEEL_DEEPSEEK_V41_MOE_DYN128_W2_OVL");
    if (!s || !s[0]) return false;
    return std::atoi(s) != 0;
}

bool supports_h_fp8(int tp_size, int bm, bool dyn128) {
    if (tp_size == 8) {
        return bm == 128 && dyn128;
    }
    if (tp_size != 4) return false;
    if (bm == 82 || bm == 824 || bm == 864 || bm == 84 || bm == 164 ||
        bm == 16 || bm == 24 || bm == 32 || bm == 40 || bm == 48 || bm == 64) {
        return true;
    }
    return bm == 128 && dyn128 && use_dyn128_cluster_mode();
}

bool should_enable_h_fp8(int tp_size, int bm, bool dyn128, int rows, moe_c::LayerKind kind) {
    if (!supports_h_fp8(tp_size, bm, dyn128)) return false;
    const int ov = read_h_fp8_override();
    if (ov >= 0) return ov > 0;
    // Enable 3-segment FP8 intermediate h on TP4 main Hybrid32 (T >= 192): halves W13->W2
    // intermediate memory traffic and improves accuracy via 3-segment group scaling.
    return tp_size == 4 && kind == moe_c::LayerKind::main && rows >= 192 && (bm == 82 || bm == 824);
}

// ============================================================================
// Fast Sort + Quant/Unzip Prep Kernels
// ============================================================================

template <int E>
__device__ __forceinline__ std::uint32_t sort_block_exclusive_scan_e(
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
        if (lane == 31) s_warp[warp] = inc;
    }
    __syncthreads();
    if (warp == 0) {
        std::uint32_t wv = (lane < kWarps) ? s_warp[lane] : 0u;
#pragma unroll
        for (int off = 1; off < kWarps; off <<= 1) {
            const std::uint32_t up = __shfl_up_sync(kFullMask, wv, off);
            if (lane >= off) wv += up;
        }
        if (lane < kWarps) s_warp[lane] = wv;
    }
    __syncthreads();
    total_out = s_warp[kWarps - 1];
    if (tid < E) {
        const std::uint32_t warp_base = (warp > 0) ? s_warp[warp - 1] : 0u;
        return warp_base + inc - val;
    }
    return 0u;
}

// Quantize one row of x_bf16 [5120] -> x_fp8 [5120] + x_scale [1] (per-token FP32 scale = amax / 448).
// 640 threads = 20 warps x 32 lanes x 8 BF16 = full 5120 row with 100% 128B coalesced LDG & STG!
__device__ __forceinline__ void quant_x_fp8_row_640(
    const __nv_bfloat16* __restrict__ x_bf16,
    std::uint8_t* __restrict__ x_fp8,
    float* __restrict__ x_scale,
    float* s_wamax,
    int row,
    int tid) {
    const int warp = tid >> 5;   // 0..19
    const int lane = tid & 31;   // 0..31
    const std::size_t off = static_cast<std::size_t>(row) * kHidden + static_cast<std::size_t>(tid) * 8;
    uint4 raw;
    asm volatile("ld.global.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w) : "l"(x_bf16 + off) : "memory");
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
    amax = fmaxf(amax, __shfl_xor_sync(kFullMask, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(kFullMask, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(kFullMask, amax, 16));
    if (lane == 0) s_wamax[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float wa = (lane < 20) ? s_wamax[lane] : 0.0f;
        wa = fmaxf(wa, __shfl_xor_sync(kFullMask, wa, 1));
        wa = fmaxf(wa, __shfl_xor_sync(kFullMask, wa, 2));
        wa = fmaxf(wa, __shfl_xor_sync(kFullMask, wa, 4));
        wa = fmaxf(wa, __shfl_xor_sync(kFullMask, wa, 8));
        wa = fmaxf(wa, __shfl_xor_sync(kFullMask, wa, 16));
        if (lane == 0) {
            s_wamax[0] = wa;
            x_scale[row] = (wa > 0.0f) ? (wa * (1.0f / 448.0f)) : 0.0f;
        }
    }
    __syncthreads();

    const float row_amax = s_wamax[0];
    // Barrier before any warp advances to the next row and overwrites s_wamax[].
    __syncthreads();
    const float inv = (row_amax > 0.0f) ? (448.0f / row_amax) : 0.0f;
    std::uint32_t out_w[2];
    if (row_amax > 0.0f) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            std::uint32_t w = 0u;
#pragma unroll
            for (int pr = 0; pr < 2; ++pr) {
                const float2 pair = make_float2(
                    __fmul_rn(y[4 * h + 2 * pr], inv),
                    __fmul_rn(y[4 * h + 2 * pr + 1], inv));
                const __nv_fp8x2_storage_t codes =
                    __nv_cvt_float2_to_fp8x2(pair, __NV_SATFINITE, __NV_E4M3);
                w |= static_cast<std::uint32_t>(codes) << (16 * pr);
            }
            out_w[h] = w;
        }
    } else {
        out_w[0] = 0u;
        out_w[1] = 0u;
    }
    *reinterpret_cast<uint2*>(x_fp8 + off) = make_uint2(out_w[0], out_w[1]);
}

__global__ void __launch_bounds__(640) quant_x_fp8_k128_only_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    std::uint8_t* __restrict__ x_fp8,
    float* __restrict__ x_scale,
    int T) {
    pdl_wait();
    __shared__ float s_wamax[20];
    const int tid = static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(gridDim.x);
    for (int row = static_cast<int>(blockIdx.x); row < T; row += stride) {
        quant_x_fp8_row_640(x_bf16, x_fp8, x_scale, s_wamax, row, tid);
    }
    pdl_trigger();
}

// Single-launch fused BF16->FP8 quant + parallel bitmap-popc deterministic sort for T <= 256.
// CTA 0 runs the deterministic SMEM bitmap-popc sort while CTAs 1..grid-1 quantize rows in parallel.
// Eliminates an entire kernel launch + inter-kernel sync when High-T FP8 enters at T <= 256.
template <int E, int K>
__global__ void __launch_bounds__(640) moe_prep_fp8_quant_sort_small_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    std::uint8_t* __restrict__ x_fp8,
    float* __restrict__ x_scale,
    const std::int32_t* __restrict__ topk_ids,
    std::int32_t* __restrict__ expert_count,
    std::int32_t* __restrict__ expert_offset,
    std::int32_t* __restrict__ sorted_slot,
    std::int32_t* __restrict__ active_experts,
    std::int32_t* __restrict__ num_active,
    int T) {
    pdl_wait();

    const int bid = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (bid > 0) {
        __shared__ float s_wamax[20];
        const int q_ctas = static_cast<int>(gridDim.x) - 1;
        for (int row = bid - 1; row < T; row += q_ctas) {
            quant_x_fp8_row_640(x_bf16, x_fp8, x_scale, s_wamax, row, tid);
        }
        pdl_trigger();
        return;
    }

    __shared__ std::uint32_t s_bitmap[E * 8];
    __shared__ std::int32_t s_idx[256 * K];
    __shared__ std::int32_t s_off[E];
    __shared__ std::uint32_t s_warp[16];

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
    const std::uint32_t prefix = sort_block_exclusive_scan_e<E>(packed, s_warp, total_packed);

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
            *num_active = static_cast<std::int32_t>(total_packed >> 20);
        }
    }
    __syncthreads();

    for (int s = tid; s < total_slots; s += 640) {
        const std::int32_t eid = s_idx[s];
        if (eid >= 0 && eid < E) {
            const int row = s / K;
            const int word = row >> 5;
            const int bit = row & 31;
            const std::uint32_t* b = &s_bitmap[eid * nwords];
            int rank = 0;
            for (int w = 0; w < word; ++w) {
                rank += __popc(b[w]);
            }
            const std::uint32_t mask = (bit == 0) ? 0u : ((1u << bit) - 1u);
            rank += __popc(b[word] & mask);
            sorted_slot[s_off[eid] + rank] = s;
        }
    }
    pdl_trigger();
}

// Single-CTA sort-only kernel for T <= MaxT (up to 512) when activations were prequantized in mhc.ffn_entry.
// Zeroes s_bitmap before pdl_wait() to hide init behind router tail, uses 1024 threads and an O(1) word-prefix
// popcount table s_wpre to eliminate inner-loop SMEM bank conflicts during slot placement.
template <int E, int K, int MaxT>
__global__ void __launch_bounds__(1024) moe_prep_sort_only_small_kernel(
    const std::int32_t* __restrict__ topk_ids,
    std::int32_t* __restrict__ expert_count,
    std::int32_t* __restrict__ expert_offset,
    std::int32_t* __restrict__ sorted_slot,
    std::int32_t* __restrict__ active_experts,
    std::int32_t* __restrict__ num_active,
    int T) {
    constexpr int kMaxWords = MaxT / 32;
    const int tid = static_cast<int>(threadIdx.x);

    __shared__ std::uint32_t s_bitmap[E * kMaxWords];
    __shared__ std::uint16_t s_wpre[E * kMaxWords];
    __shared__ std::int16_t s_idx[MaxT * K];
    __shared__ std::int32_t s_off[E];
    __shared__ std::uint32_t s_warp[16];

    const int total_slots = T * K;
    const int nwords = (T + 31) >> 5;
    for (int i = tid; i < E * nwords; i += 1024) {
        s_bitmap[i] = 0u;
    }
    __syncthreads();

    pdl_wait();

    for (int s = tid; s < total_slots; s += 1024) {
        const std::int32_t eid = topk_ids[s];
        s_idx[s] = static_cast<std::int16_t>((eid >= 0 && eid < E) ? eid : -1);
        if (eid >= 0 && eid < E) {
            const int row = s / K;
            atomicOr(&s_bitmap[eid * nwords + (row >> 5)], 1u << (row & 31));
        }
    }
    __syncthreads();

    std::uint32_t cnt = 0u;
    if (tid < E) {
        const std::uint32_t* b = &s_bitmap[tid * nwords];
        std::uint16_t* wp = &s_wpre[tid * nwords];
        for (int w = 0; w < nwords; ++w) {
            wp[w] = static_cast<std::uint16_t>(cnt);
            cnt += static_cast<std::uint32_t>(__popc(b[w]));
        }
    }
    const std::uint32_t packed = cnt | ((cnt > 0u ? 1u : 0u) << 20);
    std::uint32_t total_packed = 0u;
    const std::uint32_t prefix = sort_block_exclusive_scan_e<E>(packed, s_warp, total_packed);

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
            *num_active = static_cast<std::int32_t>(total_packed >> 20);
        }
    }
    __syncthreads();

    for (int s = tid; s < total_slots; s += 1024) {
        const std::int32_t eid = s_idx[s];
        if (eid >= 0 && eid < E) {
            const int row = s / K;
            const int word = row >> 5;
            const int bit = row & 31;
            const std::uint32_t mask = (bit == 0) ? 0u : ((1u << bit) - 1u);
            const int rank =
                static_cast<int>(s_wpre[eid * nwords + word]) + __popc(s_bitmap[eid * nwords + word] & mask);
            sorted_slot[s_off[eid] + rank] = s;
        }
    }
    pdl_trigger();
}

// Histogram-only kernel for T > 512 when activations were prequantized in mhc.ffn_entry.
template <int E, int K>
__global__ void __launch_bounds__(640) moe_prep_hist_only_kernel(
    const std::int32_t* __restrict__ topk_ids,
    std::int32_t* __restrict__ tile_hist,
    int T) {
    pdl_wait();
    const int tb = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int row0 = tb * 128;
    const int rows_here = min(128, T - row0);
    if (rows_here <= 0) {
        pdl_trigger();
        return;
    }

    __shared__ std::uint32_t s_bitmap[E * 4];
    for (int i = tid; i < E * 4; i += 640) s_bitmap[i] = 0u;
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
        tile_hist[static_cast<std::size_t>(tb) * E + tid] =
            __popc(b[0]) + __popc(b[1]) + __popc(b[2]) + __popc(b[3]);
    }
    pdl_trigger();
}

template <int E, int K>
__global__ void __launch_bounds__(640) moe_prep_fp8_quant_hist_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    std::uint8_t* __restrict__ x_fp8,
    float* __restrict__ x_scale,
    const std::int32_t* __restrict__ topk_ids,
    std::int32_t* __restrict__ tile_hist,
    int T,
    int num_tiles) {
    pdl_wait();

    __shared__ float s_wamax[20];
    const int bid = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (bid >= num_tiles) {
        const int q_ctas = static_cast<int>(gridDim.x) - num_tiles;
        for (int row = bid - num_tiles; row < T; row += q_ctas) {
            quant_x_fp8_row_640(x_bf16, x_fp8, x_scale, s_wamax, row, tid);
        }
        pdl_trigger();
        return;
    }

    const int tb = bid;
    const int row0 = tb * 128;
    const int rows_here = min(128, T - row0);
    if (rows_here <= 0) {
        pdl_trigger();
        return;
    }

    __shared__ std::uint32_t s_bitmap[E * 4];
    for (int i = tid; i < E * 4; i += 640) s_bitmap[i] = 0u;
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
        tile_hist[static_cast<std::size_t>(tb) * E + tid] =
            __popc(b[0]) + __popc(b[1]) + __popc(b[2]) + __popc(b[3]);
    }
    pdl_trigger();
}

// Unzip one row of x_bf16 [5120] -> x_unzip [5120] (BF16 fallback path).
__device__ __forceinline__ void unzip_x_row_320(
    const __nv_bfloat16* __restrict__ x_bf16,
    __nv_bfloat16* __restrict__ x_unzip,
    int row,
    int lane320) {
    const std::size_t off = static_cast<std::size_t>(row) * kHidden + lane320 * 16;
    uint4 v0, v1;
    asm volatile("ld.global.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v0.x), "=r"(v0.y), "=r"(v0.z), "=r"(v0.w) : "l"(x_bf16 + off) : "memory");
    asm volatile("ld.global.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v1.x), "=r"(v1.y), "=r"(v1.z), "=r"(v1.w) : "l"(x_bf16 + off + 8) : "memory");
    const uint4 even = make_uint4(v0.x, v0.z, v1.x, v1.z);
    const uint4 odd = make_uint4(v0.y, v0.w, v1.y, v1.w);
    *reinterpret_cast<uint4*>(x_unzip + off) = even;
    *reinterpret_cast<uint4*>(x_unzip + off + 8) = odd;
}

__global__ void __launch_bounds__(640) unzip_x_bf16_only_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    __nv_bfloat16* __restrict__ x_unzip,
    int T) {
    pdl_wait();
    const int tid = static_cast<int>(threadIdx.x);
    const int half = tid / 320;
    const int lane320 = tid - half * 320;
    const int stride = static_cast<int>(gridDim.x) * 2;
    for (int row = static_cast<int>(blockIdx.x) * 2 + half; row < T; row += stride) {
        unzip_x_row_320(x_bf16, x_unzip, row, lane320);
    }
    pdl_trigger();
}

template <int E, int K>
__global__ void __launch_bounds__(640) moe_prep_sort_hist_only_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    __nv_bfloat16* __restrict__ x_unzip,
    const std::int32_t* __restrict__ topk_ids,
    std::int32_t* __restrict__ tile_hist,
    int T,
    int num_tiles) {
    pdl_wait();

    const int bid = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (bid >= num_tiles) {
        const int half = tid / 320;
        const int lane320 = tid - half * 320;
        const int q_ctas = static_cast<int>(gridDim.x) - num_tiles;
        const int stride = q_ctas * 2;
        for (int row = (bid - num_tiles) * 2 + half; row < T; row += stride) {
            unzip_x_row_320(x_bf16, x_unzip, row, lane320);
        }
        pdl_trigger();
        return;
    }

    const int tb = bid;
    const int row0 = tb * 128;
    const int rows_here = min(128, T - row0);
    if (rows_here <= 0) {
        pdl_trigger();
        return;
    }

    __shared__ std::uint32_t s_bitmap[E * 4];
    for (int i = tid; i < E * 4; i += 640) s_bitmap[i] = 0u;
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
        tile_hist[static_cast<std::size_t>(tb) * E + tid] =
            __popc(b[0]) + __popc(b[1]) + __popc(b[2]) + __popc(b[3]);
    }
    pdl_trigger();
}

template <int E, int K>
__global__ void __launch_bounds__(E) moe_prep_sort_place_only_kernel(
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
    const int tid = static_cast<int>(threadIdx.x);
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
    const std::uint32_t prefix = sort_block_exclusive_scan_e<E>(packed, s_warp, total_packed);

    const std::int32_t off = static_cast<std::int32_t>(prefix & 0xfffffu);
    const std::int32_t act_pos = static_cast<std::int32_t>(prefix >> 20);
    s_base[tid] = off + prior;
    if (tb == 0) {
        expert_count[tid] = total;
        expert_offset[tid] = off;
        if (total > 0) active_experts[act_pos] = tid;
        if (tid == 0) {
            expert_offset[E] = static_cast<std::int32_t>(total_packed & 0xfffffu);
            num_active[0] = static_cast<std::int32_t>(total_packed >> 20);
        }
    }

#pragma unroll
    for (int w = 0; w < 4; ++w) s_bitmap[tid * 4 + w] = 0u;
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
// Canonical Ascending-Expert Slot Combine from BF16 Slots (50% less HBM traffic!)
// ============================================================================

template <int K>
__device__ __forceinline__ std::uint32_t bf16_row_order_word(const std::int32_t* idx) {
    int key[K];
    int order[K];
#pragma unroll
    for (int j = 0; j < K; ++j) {
        key[j] = idx[j] < 0 ? INT32_MAX : idx[j];
        order[j] = idx[j] < 0 ? 0xf : j;
    }
#pragma unroll
    for (int pass = 0; pass < K; ++pass) {
#pragma unroll
        for (int i = pass & 1; i + 1 < K; i += 2) {
            if (key[i] > key[i + 1]) {
                const int tk = key[i]; key[i] = key[i + 1]; key[i + 1] = tk;
                const int to = order[i]; order[i] = order[i + 1]; order[i + 1] = to;
            }
        }
    }
    std::uint32_t word = 0u;
#pragma unroll
    for (int i = 0; i < K; ++i) word |= static_cast<std::uint32_t>(order[i]) << (4 * i);
    return word;
}

template <typename T>
__device__ __forceinline__ void load8_bf16_or_f32(const T* ptr, float4& lo, float4& hi) {
    if constexpr (std::is_same_v<T, float>) {
        uint4 r0, r1;
        asm volatile("ld.global.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(r0.x), "=r"(r0.y), "=r"(r0.z), "=r"(r0.w) : "l"(ptr) : "memory");
        asm volatile("ld.global.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(r1.x), "=r"(r1.y), "=r"(r1.z), "=r"(r1.w) : "l"(ptr + 4) : "memory");
        lo = make_float4(__uint_as_float(r0.x), __uint_as_float(r0.y),
                         __uint_as_float(r0.z), __uint_as_float(r0.w));
        hi = make_float4(__uint_as_float(r1.x), __uint_as_float(r1.y),
                         __uint_as_float(r1.z), __uint_as_float(r1.w));
    } else {
        uint4 raw;
        asm volatile("ld.global.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w) : "l"(ptr) : "memory");
        lo = make_float4(__uint_as_float(raw.x << 16), __uint_as_float(raw.x & 0xffff0000u),
                         __uint_as_float(raw.y << 16), __uint_as_float(raw.y & 0xffff0000u));
        hi = make_float4(__uint_as_float(raw.z << 16), __uint_as_float(raw.z & 0xffff0000u),
                         __uint_as_float(raw.w << 16), __uint_as_float(raw.w & 0xffff0000u));
    }
}

template <int K, int Threads, int RowsPerCta, typename SharedT, typename OutT, bool HasShared>
__global__ void __launch_bounds__(Threads) moe_combine_slots_bf16_kernel(
    const __nv_bfloat16* __restrict__ slots_bf16,
    const std::int32_t* __restrict__ topk_ids,
    const SharedT* __restrict__ shared_out,
    OutT* __restrict__ out,
    int T) {
    static_assert((kHidden / 8) % Threads == 0);
    __shared__ std::uint32_t s_order[RowsPerCta];

    const int row0 = static_cast<int>(blockIdx.y) * RowsPerCta;
    if (static_cast<int>(threadIdx.x) < RowsPerCta && row0 + static_cast<int>(threadIdx.x) < T) {
        const int r = row0 + static_cast<int>(threadIdx.x);
        s_order[threadIdx.x] = bf16_row_order_word<K>(topk_ids + static_cast<std::size_t>(r) * K);
    }
    pdl_wait();
    if (row0 >= T) {
        pdl_trigger();
        return;
    }
    __syncthreads();

    const int rows_here = min(RowsPerCta, T - row0);
    const int dim = (static_cast<int>(blockIdx.x) * Threads + static_cast<int>(threadIdx.x)) * 8;

#pragma unroll
    for (int ri = 0; ri < RowsPerCta; ++ri) {
        if (ri >= rows_here) break;
        const std::size_t row = static_cast<std::size_t>(row0 + ri);
        const std::uint32_t order = s_order[ri];
        uint4 raw_k[K];
#pragma unroll
        for (int i = 0; i < K; ++i) {
            const int j = static_cast<int>((order >> (4 * i)) & 0xfu);
            if (j >= K) {
                raw_k[i] = make_uint4(0u, 0u, 0u, 0u);
                continue;
            }
            const __nv_bfloat16* src = slots_bf16 + (row * K + j) * kHidden + dim;
            asm volatile("ld.global.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(raw_k[i].x), "=r"(raw_k[i].y), "=r"(raw_k[i].z), "=r"(raw_k[i].w)
                         : "l"(src) : "memory");
        }
        float4 slo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 shi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if constexpr (HasShared) {
            load8_bf16_or_f32(shared_out + row * kHidden + dim, slo, shi);
        }
        float4 sum0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 sum1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int i = 0; i < K; ++i) {
            sum0.x = __fadd_rn(sum0.x, __uint_as_float(raw_k[i].x << 16));
            sum0.y = __fadd_rn(sum0.y, __uint_as_float(raw_k[i].x & 0xffff0000u));
            sum0.z = __fadd_rn(sum0.z, __uint_as_float(raw_k[i].y << 16));
            sum0.w = __fadd_rn(sum0.w, __uint_as_float(raw_k[i].y & 0xffff0000u));
            sum1.x = __fadd_rn(sum1.x, __uint_as_float(raw_k[i].z << 16));
            sum1.y = __fadd_rn(sum1.y, __uint_as_float(raw_k[i].z & 0xffff0000u));
            sum1.z = __fadd_rn(sum1.z, __uint_as_float(raw_k[i].w << 16));
            sum1.w = __fadd_rn(sum1.w, __uint_as_float(raw_k[i].w & 0xffff0000u));
        }
        if constexpr (HasShared) {
            sum0.x = __fadd_rn(sum0.x, slo.x);
            sum0.y = __fadd_rn(sum0.y, slo.y);
            sum0.z = __fadd_rn(sum0.z, slo.z);
            sum0.w = __fadd_rn(sum0.w, slo.w);
            sum1.x = __fadd_rn(sum1.x, shi.x);
            sum1.y = __fadd_rn(sum1.y, shi.y);
            sum1.z = __fadd_rn(sum1.z, shi.z);
            sum1.w = __fadd_rn(sum1.w, shi.w);
        }
        if constexpr (std::is_same_v<OutT, float>) {
            float* dst = out + row * kHidden + dim;
            asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                         :: "l"(dst), "f"(sum0.x), "f"(sum0.y), "f"(sum0.z), "f"(sum0.w) : "memory");
            asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                         :: "l"(dst + 4), "f"(sum1.x), "f"(sum1.y), "f"(sum1.z), "f"(sum1.w) : "memory");
        } else {
            __nv_bfloat16* dst = out + row * kHidden + dim;
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(sum0.x, sum0.y);
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(sum0.z, sum0.w);
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(sum1.x, sum1.y);
            const __nv_bfloat162 b3 = __floats2bfloat162_rn(sum1.z, sum1.w);
            const std::uint32_t u0 = *reinterpret_cast<const std::uint32_t*>(&b0);
            const std::uint32_t u1 = *reinterpret_cast<const std::uint32_t*>(&b1);
            const std::uint32_t u2 = *reinterpret_cast<const std::uint32_t*>(&b2);
            const std::uint32_t u3 = *reinterpret_cast<const std::uint32_t*>(&b3);
            asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                         :: "l"(dst), "r"(u0), "r"(u1), "r"(u2), "r"(u3) : "memory");
        }
    }
    pdl_trigger();
}

// ============================================================================
// B2->FP8 E4M3 WGMMA Instantiations (Default)
// ============================================================================

using Tp4Fp8W13_16  = htf::W13Fp8Cfg<576,  16, 3, 3, 2, 2, false>;
using Tp4Fp8W13_24  = htf::W13Fp8Cfg<576,  24, 3, 4, 1, 2, false>;
using Tp4Fp8W13_32  = htf::W13Fp8Cfg<576,  32, 3, 4, 1, 2, false>;
using Tp4Fp8W13_40  = htf::W13Fp8Cfg<576,  40, 3, 4, 1, 2, false>;
using Tp4Fp8W13_48  = htf::W13Fp8Cfg<576,  48, 3, 4, 1, 2, false>;
using Tp4Fp8W13_64  = htf::W13Fp8Cfg<576,  64, 3, 4, 1, 2, true>;
using Tp4Fp8W13_80  = htf::W13Fp8Cfg<576,  80, 3, 4, 1, 2, true>;
using Tp4Fp8W13_128 = htf::W13Fp8Cfg<576, 128, 3, 5, 1, 1, true>;
using Tp4Fp8W13_160 = htf::W13Fp8Cfg<576, 160, 3, 4, 1, 1, true>;

using Tp8Fp8W13_16  = htf::W13Fp8Cfg<288,  16, 3, 4, 2, 1, false>;
using Tp8Fp8W13_24  = htf::W13Fp8Cfg<288,  24, 3, 5, 1, 1, false>;
using Tp8Fp8W13_32  = htf::W13Fp8Cfg<288,  32, 3, 5, 1, 1, false>;
using Tp8Fp8W13_40  = htf::W13Fp8Cfg<288,  40, 3, 5, 1, 1, false>;
using Tp8Fp8W13_48  = htf::W13Fp8Cfg<288,  48, 3, 5, 1, 1, false>;
using Tp8Fp8W13_64  = htf::W13Fp8Cfg<288,  64, 3, 5, 1, 1, false>;
using Tp8Fp8W13_80  = htf::W13Fp8Cfg<288,  80, 3, 5, 1, 1, true>;
using Tp8Fp8W13_128 = htf::W13Fp8Cfg<288, 128, 3, 5, 1, 1, true>;
using Tp8Fp8W13_160 = htf::W13Fp8Cfg<288, 160, 3, 4, 1, 1, true>;

using Tp4Fp8W2_16   = htf::W2Fp8Cfg<576,  16, 2, 20, 3, 2, 2, false>;
using Tp4Fp8W2_24   = htf::W2Fp8Cfg<576,  24, 2, 20, 3, 2, 1, false>;
using Tp4Fp8W2_32   = htf::W2Fp8Cfg<576,  32, 3, 27, 3, 1, 1, false>;
using Tp4Fp8W2_40   = htf::W2Fp8Cfg<576,  40, 3, 27, 3, 1, 1, false>;
using Tp4Fp8W2_48   = htf::W2Fp8Cfg<576,  48, 3, 27, 3, 1, 1, false>;
using Tp4Fp8W2_64   = htf::W2Fp8Cfg<576,  64, 3, 27, 3, 1, 1, false>;
using Tp4Fp8W2_80   = htf::W2Fp8Cfg<576,  80, 3, 40, 3, 1, 1, true>;
using Tp4Fp8W2_128  = htf::W2Fp8Cfg<576, 128, 3, 80, 3, 1, 1, true>;
using Tp4Fp8W2_160  = htf::W2Fp8Cfg<576, 160, 3, 80, 3, 1, 1, true>;

using Tp8Fp8W2_16   = htf::W2Fp8Cfg<288,  16, 2, 20, 3, 2, 1, false>;
using Tp8Fp8W2_24   = htf::W2Fp8Cfg<288,  24, 3, 27, 3, 1, 1, false>;
using Tp8Fp8W2_32   = htf::W2Fp8Cfg<288,  32, 3, 27, 3, 1, 1, false>;
using Tp8Fp8W2_40   = htf::W2Fp8Cfg<288,  40, 3, 27, 3, 1, 1, false>;
using Tp8Fp8W2_48   = htf::W2Fp8Cfg<288,  48, 3, 27, 3, 1, 1, false>;
using Tp8Fp8W2_64   = htf::W2Fp8Cfg<288,  64, 3, 27, 3, 1, 1, false>;
using Tp8Fp8W2_80   = htf::W2Fp8Cfg<288,  80, 3, 40, 3, 1, 1, true>;
using Tp8Fp8W2_128  = htf::W2Fp8Cfg<288, 128, 3, 80, 3, 1, 1, true>;
using Tp8Fp8W2_160  = htf::W2Fp8Cfg<288, 160, 3, 80, 3, 1, 1, true>;

// Hybrid Per-Expert Multi-M-Tile Weight Reuse Instantiations:
// - M8x4 (bm=84, 2-CTA/SM): BM_UNIT=8 x GM=4 (BM_MAX=32) for mid-batch T=160..1280 (cold experts <=8 rows
//   pay 0.5x WGMMA/SMEM, hot experts <=32 rows get 2x-4x weight reuse at full 264-CTA occupancy!).
// - M16x4 (bm=164, 1-CTA/SM): BM_UNIT=16 x GM=4 (BM_MAX=64) with CHUNK_TILES=80 W2 for T=1281..4608 & P4096!
using Tp4Fp8W13_M8x4       = htf::W13MultiMCfg<576, 4, 3, 3, 2, 2, 8>;
using Tp4Fp8W2_M8x4        = htf::W2MultiMCfg<576, 4, 2, 20, 3, 2, 2, 8>;
using Tp4Fp8W13_M16x4      = htf::W13MultiMCfg<576, 4, 3, 4, 1, 2, 16>;
using Tp4Fp8W2_M16x4       = htf::W2MultiMCfg<576, 4, 3, 80, 3, 1, 2, 16>;

using Tp8Fp8W13_M8x4       = htf::W13MultiMCfg<288, 4, 3, 4, 2, 1, 8>;
using Tp8Fp8W2_M8x4        = htf::W2MultiMCfg<288, 4, 2, 20, 3, 2, 2, 8>;
using Tp8Fp8W13_M16x4      = htf::W13MultiMCfg<288, 4, 3, 5, 1, 1, 16>;
using Tp8Fp8W2_M16x4       = htf::W2MultiMCfg<288, 4, 3, 80, 3, 1, 1, 16>;

// Hybrid M8/16x2 (BM_MAX=32, 2-CTA/SM) and M8/16/32x2 (BM_MAX=64, 1-CTA/SM, opt-in bm=864):
using Tp4Fp8W13_Hybrid32        = htf::W13Hybrid32Cfg<576, 3, 3, 2, 32>;
using Tp4Fp8W2_Hybrid32_Ck20    = htf::W2Hybrid32Cfg<576, 2, 20, 3, 2, 32>;
using Tp4Fp8W2_Hybrid32_Ck40    = htf::W2Hybrid32Cfg<576, 2, 40, 3, 2, 32>;
using Tp4Fp8W13_Hybrid64        = htf::W13Hybrid32Cfg<576, 3, 3, 1, 64>;
using Tp4Fp8W2_Hybrid64_Ck40    = htf::W2Hybrid32Cfg<576, 3, 40, 3, 1, 64>;

// Dynamic-BM Prefill (BM in {32, 64, 96, 128}, WGS=3, TPW=1, Folded B1):
// - TP4 W13: 1x1 C1 default (L2-cached x_fp8, zero cross-SM sync) + 2x1 Cluster DSMEM opt-in / 3-seg h_fp8
// - TP4 W2: 3-stage zero-spill NoOvl default (Ck80/Ck40) + dual BM=64 half-tile overlap opt-in (Ck40/Ck42/Ck80)
// - TP8 W13/W2: D=288 (TGROUPS=3, G2=9, kSubG=9) with native 3-segment h_fp8 & dynamic BM in {32, 64, 96, 128}
using Tp4Fp8W13_Dyn128_C2       = htf::W13Dyn128Cfg<576, 3, 5, 1, 2>;
using Tp4Fp8W13_Dyn128_C1       = htf::W13Dyn128Cfg<576, 3, 5, 1, 1>;
using Tp4Fp8W13_Dyn256          = htf::W13Dyn256Cfg<576, 256, 4, 32, 160>;
using Tp4Fp8W2_Dyn192_Ck80      = htf::W2Dyn192Cfg<576, 80, 4>;
using Tp4Fp8W2_Dyn192_Ck40      = htf::W2Dyn192Cfg<576, 40, 4>;
using Tp4Fp8W2_Dyn128_Ck40      = htf::W2Dyn128Cfg<576, 3, 40, 6, 1, true>;
using Tp4Fp8W2_Dyn128_Ck42      = htf::W2Dyn128Cfg<576, 3, 42, 6, 1, true>;
using Tp4Fp8W2_Dyn128_Ck80      = htf::W2Dyn128Cfg<576, 3, 80, 6, 1, true>;
using Tp4Fp8W2_Dyn128_Ck40NoOvl = htf::W2Dyn128Cfg<576, 3, 40, 6, 1, false>;
using Tp4Fp8W2_Dyn128_Ck80NoOvl = htf::W2Dyn128Cfg<576, 3, 80, 6, 1, false>;

using Tp8Fp8W13_Dyn128          = htf::W13Dyn128Cfg<288, 3, 5, 1, 1>;
using Tp8Fp8W2_Dyn128_Ck40      = htf::W2Dyn128Cfg<288, 3, 40, 3, 1, true>;
using Tp8Fp8W2_Dyn128_Ck80      = htf::W2Dyn128Cfg<288, 3, 80, 3, 1, true>;
using Tp8Fp8W2_Dyn128_Ck40NoOvl = htf::W2Dyn128Cfg<288, 3, 40, 3, 1, false>;
using Tp8Fp8W2_Dyn128_Ck80NoOvl = htf::W2Dyn128Cfg<288, 3, 80, 3, 1, false>;

static_assert(htf::w13_hybrid32_smem_bytes<Tp4Fp8W13_Hybrid32>() <= 114688,
              "Tp4Fp8W13_Hybrid32 SMEM exceeds 2-CTA/SM budget");
static_assert(htf::w2_hybrid32_smem_bytes<Tp4Fp8W2_Hybrid32_Ck20>() <= 114688,
              "Tp4Fp8W2_Hybrid32 SMEM exceeds 2-CTA/SM budget");
static_assert(htf::w13_hybrid32_smem_bytes<Tp4Fp8W13_Hybrid64>() <= 227 * 1024,
              "Tp4Fp8W13_Hybrid64 SMEM exceeds SM90 227 KiB budget");
static_assert(htf::w2_hybrid32_smem_bytes<Tp4Fp8W2_Hybrid64_Ck40>() <= 227 * 1024,
              "Tp4Fp8W2_Hybrid64 SMEM exceeds SM90 227 KiB budget");
static_assert(htf::w13_dyn128_smem_bytes<Tp4Fp8W13_Dyn128_C2>() <= 227 * 1024,
              "Tp4Fp8W13_Dyn128_C2 SMEM exceeds SM90 227 KiB budget");
static_assert(htf::w13_dyn128_smem_bytes<Tp4Fp8W13_Dyn128_C1>() <= 227 * 1024,
              "Tp4Fp8W13_Dyn128_C1 SMEM exceeds SM90 227 KiB budget");
static_assert(htf::w13_dyn256_smem_bytes<Tp4Fp8W13_Dyn256>() <= 227 * 1024,
              "Tp4Fp8W13_Dyn256 SMEM exceeds SM90 227 KiB budget");
static_assert(htf::w2_dyn192_smem_bytes<Tp4Fp8W2_Dyn192_Ck80>() <= 227 * 1024,
              "Tp4Fp8W2_Dyn192_Ck80 SMEM exceeds SM90 227 KiB budget");
static_assert(htf::w2_dyn128_smem_bytes<Tp4Fp8W2_Dyn128_Ck40>() <= 227 * 1024,
              "Tp4Fp8W2_Dyn128_Ck40 SMEM exceeds SM90 227 KiB budget");
static_assert(htf::w2_dyn128_smem_bytes<Tp4Fp8W2_Dyn128_Ck80NoOvl>() <= 227 * 1024,
              "Tp4Fp8W2_Dyn128_Ck80NoOvl SMEM exceeds SM90 227 KiB budget");
static_assert(htf::w13_dyn128_smem_bytes<Tp8Fp8W13_Dyn128>() <= 227 * 1024,
              "Tp8Fp8W13_Dyn128 SMEM exceeds SM90 227 KiB budget");
static_assert(htf::w2_dyn128_smem_bytes<Tp8Fp8W2_Dyn128_Ck40>() <= 227 * 1024,
              "Tp8Fp8W2_Dyn128_Ck40 SMEM exceeds SM90 227 KiB budget");

// Tiny PDL kernel to pre-seed BF16 output buffer with shared_out (or zeros) before W2 Direct-Reduce BF16x2.
__global__ void __launch_bounds__(256) moe_direct_reduce_seed_bf16_kernel(
    const void* __restrict__ shared_out,
    bool shared_is_fp32,
    __nv_bfloat16* __restrict__ dst,
    int total_v8) {
    pdl_wait();
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx < total_v8) {
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (shared_out != nullptr) {
            if (shared_is_fp32) {
                const float* sp = static_cast<const float*>(shared_out) + static_cast<std::size_t>(idx) * 8;
                const float4 a = *reinterpret_cast<const float4*>(sp);
                const float4 b = *reinterpret_cast<const float4*>(sp + 4);
                const __nv_bfloat162 b0 = __floats2bfloat162_rn(a.x, a.y);
                const __nv_bfloat162 b1 = __floats2bfloat162_rn(a.z, a.w);
                const __nv_bfloat162 b2 = __floats2bfloat162_rn(b.x, b.y);
                const __nv_bfloat162 b3 = __floats2bfloat162_rn(b.z, b.w);
                v = make_uint4(*reinterpret_cast<const std::uint32_t*>(&b0),
                               *reinterpret_cast<const std::uint32_t*>(&b1),
                               *reinterpret_cast<const std::uint32_t*>(&b2),
                               *reinterpret_cast<const std::uint32_t*>(&b3));
            } else {
                const auto* sp = static_cast<const __nv_bfloat16*>(shared_out) + static_cast<std::size_t>(idx) * 8;
                v = *reinterpret_cast<const uint4*>(sp);
            }
        }
        *reinterpret_cast<uint4*>(dst + static_cast<std::size_t>(idx) * 8) = v;
    }
    pdl_trigger();
}

// ============================================================================
// B1->BF16 WGMMA Instantiations (KEEL_DEEPSEEK_V41_MOE_HIGHT_FP8=0 Fallback)
// ============================================================================

using Tp4W13_64  = ht::W13Cfg<576,  64, 3, 5>;
using Tp4W13_80  = ht::W13Cfg<576,  80, 3, 4>;
using Tp4W13_128 = ht::W13Cfg<576, 128, 3, 4>;
using Tp4W13_160 = ht::W13Cfg<576, 160, 3, 3>;

using Tp8W13_64  = ht::W13Cfg<288,  64, 3, 5>;
using Tp8W13_80  = ht::W13Cfg<288,  80, 3, 4>;
using Tp8W13_128 = ht::W13Cfg<288, 128, 3, 4>;
using Tp8W13_160 = ht::W13Cfg<288, 160, 3, 3>;

using Tp4W2_64   = ht::W2Cfg<576,  64, 2, 16, 3>;
using Tp4W2_80   = ht::W2Cfg<576,  80, 2, 16, 3>;
using Tp4W2_128  = ht::W2Cfg<576, 128, 2, 16, 3>;
using Tp4W2_160  = ht::W2Cfg<576, 160, 2, 16, 2>;

using Tp8W2_64   = ht::W2Cfg<288,  64, 2, 16, 3>;
using Tp8W2_80   = ht::W2Cfg<288,  80, 2, 16, 3>;
using Tp8W2_128  = ht::W2Cfg<288, 128, 2, 16, 3>;
using Tp8W2_160  = ht::W2Cfg<288, 160, 2, 16, 3>;

struct HighTDeviceState {
    std::mutex mu;
    bool prepared_tp[2] = {false, false};
    int row_cap = 0;
    std::uint64_t act_buf_gen = 0;
    bool graph_captured_act_write = false;
    std::uint8_t* x_fp8 = nullptr;
    float* x_scale_k128 = nullptr;
    __nv_bfloat16* x_unzip = nullptr;
    __nv_bfloat16* h_bf16 = nullptr;
    float* h_scale = nullptr;
    __nv_bfloat16* slots_bf16 = nullptr;
    int* counters = nullptr;  // [4]: w13_work_next, w13_cta_done, w2_work_next, w2_cta_done
    std::size_t h_bytes = 0;
    std::size_t slots_bf16_bytes = 0;
    // Retired device buffers retained across growth so already-captured CUDA Graphs
    // or non-owning views never observe dangling pointers; freed on reset/unbind.
    std::vector<void*> retired_ptrs;

    void release_locked(int device) {
        ++act_buf_gen;
        graph_captured_act_write = false;
        int prev_dev = -1;
        const bool saved = (cudaGetDevice(&prev_dev) == cudaSuccess);
        if (device >= 0) (void)cudaSetDevice(device);
        auto free_ptr = [](auto*& p) {
            if (p != nullptr) {
                (void)cudaFree(p);
                p = nullptr;
            }
        };
        free_ptr(x_fp8);
        free_ptr(x_scale_k128);
        free_ptr(x_unzip);
        free_ptr(h_bf16);
        free_ptr(h_scale);
        free_ptr(slots_bf16);
        free_ptr(counters);
        for (void* p : retired_ptrs) {
            if (p != nullptr) (void)cudaFree(p);
        }
        retired_ptrs.clear();
        row_cap = 0;
        h_bytes = 0;
        slots_bf16_bytes = 0;
        if (saved && prev_dev >= 0 && prev_dev != device) (void)cudaSetDevice(prev_dev);
    }
};

HighTDeviceState& get_high_t_state(int device) {
    static auto* states = new std::array<HighTDeviceState, kMaxDevices>();
    TORCH_CHECK(device >= 0 && device < kMaxDevices, "fp4_high_t_bf16: invalid device ", device);
    return (*states)[device];
}

template <class C>
cudaError_t prep_fp8_w13() {
    int sms = 0;
    constexpr int smem = static_cast<int>(htf::w13_smem_bytes<C>());
    return d3::launch_sms<&htf::experts_fp4_high_t_fp8_w13_kernel<C>, smem>(true, sms);
}

template <class C, bool EnableDR = false>
cudaError_t prep_fp8_w2() {
    int sms = 0;
    constexpr int smem = static_cast<int>(htf::w2_smem_bytes<C>());
    cudaError_t e = d3::launch_sms<&htf::experts_fp4_high_t_fp8_w2_kernel<C, 0>, smem>(true, sms);
    if (e != cudaSuccess) return e;
    e = d3::launch_sms<&htf::experts_fp4_high_t_fp8_w2_kernel<C, 1>, smem>(true, sms);
    if (e != cudaSuccess) return e;
    if constexpr (EnableDR) {
        return d3::launch_sms<&htf::experts_fp4_high_t_fp8_w2_kernel<C, 2>, smem>(true, sms);
    }
    return cudaSuccess;
}

template <class C>
cudaError_t prep_fp8_w13_multi_m() {
    int sms = 0;
    constexpr int smem = static_cast<int>(htf::w13_multi_m_smem_bytes<C>());
    return d3::launch_sms<&htf::experts_fp4_high_t_fp8_w13_multi_m_kernel<C>, smem>(true, sms);
}

template <class C, bool EnableDR = false>
cudaError_t prep_fp8_w2_multi_m() {
    int sms = 0;
    constexpr int smem = static_cast<int>(htf::w2_multi_m_smem_bytes<C>());
    cudaError_t e = d3::launch_sms<&htf::experts_fp4_high_t_fp8_w2_multi_m_kernel<C, 0>, smem>(true, sms);
    if (e != cudaSuccess) return e;
    e = d3::launch_sms<&htf::experts_fp4_high_t_fp8_w2_multi_m_kernel<C, 1>, smem>(true, sms);
    if (e != cudaSuccess) return e;
    if constexpr (EnableDR) {
        return d3::launch_sms<&htf::experts_fp4_high_t_fp8_w2_multi_m_kernel<C, 2>, smem>(true, sms);
    }
    return cudaSuccess;
}

template <class C>
cudaError_t prep_fp8_w13_hybrid32() {
    int sms = 0;
    constexpr int smem = static_cast<int>(htf::w13_hybrid32_smem_bytes<C>());
    return d3::launch_sms<&htf::experts_fp4_high_t_fp8_w13_hybrid32_kernel<C>, smem>(true, sms);
}

template <class C>
cudaError_t prep_fp8_w2_hybrid32() {
    int sms = 0;
    constexpr int smem = static_cast<int>(htf::w2_hybrid32_smem_bytes<C>());
    cudaError_t e = d3::launch_sms<&htf::experts_fp4_high_t_fp8_w2_hybrid32_kernel<C, 0>, smem>(true, sms);
    if (e != cudaSuccess) return e;
    e = d3::launch_sms<&htf::experts_fp4_high_t_fp8_w2_hybrid32_kernel<C, 1>, smem>(true, sms);
    if (e != cudaSuccess) return e;
    return d3::launch_sms<&htf::experts_fp4_high_t_fp8_w2_hybrid32_kernel<C, 2>, smem>(true, sms);
}

template <class C>
cudaError_t prep_fp8_w13_dyn128() {
    int sms = 0;
    constexpr int smem = static_cast<int>(htf::w13_dyn128_smem_bytes<C>());
    return d3::launch_sms<&htf::experts_fp4_high_t_fp8_w13_dyn128_kernel<C>, smem>(true, sms);
}

template <class C>
cudaError_t prep_fp8_w13_dyn256() {
    int sms = 0;
    constexpr int smem = static_cast<int>(htf::w13_dyn256_smem_bytes<C>());
    return d3::launch_sms<&htf::experts_fp4_high_t_fp8_w13_dyn256_kernel<C>, smem>(true, sms);
}

template <class C>
cudaError_t prep_fp8_w2_dyn192() {
    int sms = 0;
    constexpr int smem = static_cast<int>(htf::w2_dyn192_smem_bytes<C>());
    cudaError_t e = d3::launch_sms<&htf::experts_fp4_high_t_fp8_w2_dyn192_kernel<C, 0>, smem>(true, sms);
    if (e != cudaSuccess) return e;
    e = d3::launch_sms<&htf::experts_fp4_high_t_fp8_w2_dyn192_kernel<C, 1>, smem>(true, sms);
    if (e != cudaSuccess) return e;
    return d3::launch_sms<&htf::experts_fp4_high_t_fp8_w2_dyn192_kernel<C, 2>, smem>(true, sms);
}

template <class C>
cudaError_t prep_fp8_w2_dyn128() {
    int sms = 0;
    constexpr int smem = static_cast<int>(htf::w2_dyn128_smem_bytes<C>());
    cudaError_t e = d3::launch_sms<&htf::experts_fp4_high_t_fp8_w2_dyn128_kernel<C, 0>, smem>(true, sms);
    if (e != cudaSuccess) return e;
    e = d3::launch_sms<&htf::experts_fp4_high_t_fp8_w2_dyn128_kernel<C, 1>, smem>(true, sms);
    if (e != cudaSuccess) return e;
    return d3::launch_sms<&htf::experts_fp4_high_t_fp8_w2_dyn128_kernel<C, 2>, smem>(true, sms);
}

template <class C>
cudaError_t prep_bf16_w13() {
    int sms = 0;
    constexpr int smem = static_cast<int>(ht::w13_smem_bytes<C>());
    return d3::launch_sms<&ht::experts_fp4_high_t_bf16_w13_kernel<C>, smem>(true, sms);
}

template <class C>
cudaError_t prep_bf16_w2() {
    int sms = 0;
    constexpr int smem = static_cast<int>(ht::w2_smem_bytes<C>());
    cudaError_t e = d3::launch_sms<&ht::experts_fp4_high_t_bf16_w2_kernel<C, false>, smem>(true, sms);
    if (e != cudaSuccess) return e;
    return d3::launch_sms<&ht::experts_fp4_high_t_bf16_w2_kernel<C, true>, smem>(true, sms);
}

template <class C1, class C2, bool EnableDR = false>
int launch_fp8_pair(
    htf::HighTFp8Params& p,
    int* counters,
    int grid_sms,
    bool pdl,
    int out_mode,
    cudaStream_t stream) {
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;

    p.work_next = counters + 0;
    p.cta_done = counters + 1;
    cudaLaunchConfig_t cfg1{};
    cfg1.gridDim = dim3(static_cast<unsigned>(grid_sms * C1::kMinCtas));
    cfg1.blockDim = dim3(C1::kThreads);
    cfg1.dynamicSmemBytes = htf::w13_smem_bytes<C1>();
    cfg1.stream = stream;
    cfg1.attrs = at;
    cfg1.numAttrs = 1;
    cudaError_t err = cudaLaunchKernelEx(&cfg1, htf::experts_fp4_high_t_fp8_w13_kernel<C1>, p);
    if (err != cudaSuccess) return static_cast<int>(err);

    p.work_next = counters + 2;
    p.cta_done = counters + 3;
    // Leave 4 SMs headroom when kMinCtas > 1 so all w2 CTAs launch in wave 1
    // immediately and prologue pdl_trigger() can never starve queued primary CTAs.
    const int w2_sms = (C2::kMinCtas > 1 && grid_sms > 16) ? (grid_sms - 4) : grid_sms;
    cudaLaunchConfig_t cfg2{};
    cfg2.gridDim = dim3(static_cast<unsigned>(w2_sms * C2::kMinCtas));
    cfg2.blockDim = dim3(C2::kThreads);
    cfg2.dynamicSmemBytes = htf::w2_smem_bytes<C2>();
    cfg2.stream = stream;
    cfg2.attrs = at;
    cfg2.numAttrs = 1;
    if constexpr (EnableDR) {
        if (out_mode == 2) {
            err = cudaLaunchKernelEx(&cfg2, htf::experts_fp4_high_t_fp8_w2_kernel<C2, 2>, p);
            return static_cast<int>(err);
        }
    }
    if (out_mode >= 1) {
        err = cudaLaunchKernelEx(&cfg2, htf::experts_fp4_high_t_fp8_w2_kernel<C2, 1>, p);
    } else {
        err = cudaLaunchKernelEx(&cfg2, htf::experts_fp4_high_t_fp8_w2_kernel<C2, 0>, p);
    }
    return static_cast<int>(err);
}

template <class C1, class C2, bool EnableDR = false>
int launch_fp8_multi_m_pair(
    htf::HighTFp8Params& p,
    int* counters,
    int grid_sms,
    bool pdl,
    int out_mode,
    cudaStream_t stream) {
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;

    p.work_next = counters + 0;
    p.cta_done = counters + 1;
    cudaLaunchConfig_t cfg1{};
    cfg1.gridDim = dim3(static_cast<unsigned>(grid_sms * C1::kMinCtas));
    cfg1.blockDim = dim3(C1::kThreads);
    cfg1.dynamicSmemBytes = htf::w13_multi_m_smem_bytes<C1>();
    cfg1.stream = stream;
    cfg1.attrs = at;
    cfg1.numAttrs = 1;
    cudaError_t err = cudaLaunchKernelEx(&cfg1, htf::experts_fp4_high_t_fp8_w13_multi_m_kernel<C1>, p);
    if (err != cudaSuccess) return static_cast<int>(err);

    p.work_next = counters + 2;
    p.cta_done = counters + 3;
    const int w2_sms = (C2::kMinCtas > 1 && grid_sms > 16) ? (grid_sms - 4) : grid_sms;
    cudaLaunchConfig_t cfg2{};
    cfg2.gridDim = dim3(static_cast<unsigned>(w2_sms * C2::kMinCtas));
    cfg2.blockDim = dim3(C2::kThreads);
    cfg2.dynamicSmemBytes = htf::w2_multi_m_smem_bytes<C2>();
    cfg2.stream = stream;
    cfg2.attrs = at;
    cfg2.numAttrs = 1;
    if constexpr (EnableDR) {
        if (out_mode == 2) {
            err = cudaLaunchKernelEx(&cfg2, htf::experts_fp4_high_t_fp8_w2_multi_m_kernel<C2, 2>, p);
            return static_cast<int>(err);
        }
    }
    if (out_mode >= 1) {
        err = cudaLaunchKernelEx(&cfg2, htf::experts_fp4_high_t_fp8_w2_multi_m_kernel<C2, 1>, p);
    } else {
        err = cudaLaunchKernelEx(&cfg2, htf::experts_fp4_high_t_fp8_w2_multi_m_kernel<C2, 0>, p);
    }
    return static_cast<int>(err);
}

template <class C1, class C2>
int launch_fp8_hybrid32_pair(
    htf::HighTFp8Params& p,
    int* counters,
    int grid_sms,
    bool pdl,
    int out_mode,
    cudaStream_t stream) {
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;

    p.work_next = counters + 0;
    p.cta_done = counters + 1;
    cudaLaunchConfig_t cfg1{};
    cfg1.gridDim = dim3(static_cast<unsigned>(grid_sms * C1::kMinCtas));
    cfg1.blockDim = dim3(C1::kThreads);
    cfg1.dynamicSmemBytes = htf::w13_hybrid32_smem_bytes<C1>();
    cfg1.stream = stream;
    cfg1.attrs = at;
    cfg1.numAttrs = 1;
    cudaError_t err = cudaLaunchKernelEx(&cfg1, htf::experts_fp4_high_t_fp8_w13_hybrid32_kernel<C1>, p);
    if (err != cudaSuccess) return static_cast<int>(err);

    p.work_next = counters + 2;
    p.cta_done = counters + 3;
    const int w2_sms = (C2::kMinCtas > 1 && grid_sms > 16) ? (grid_sms - 4) : grid_sms;
    cudaLaunchConfig_t cfg2{};
    cfg2.gridDim = dim3(static_cast<unsigned>(w2_sms * C2::kMinCtas));
    cfg2.blockDim = dim3(C2::kThreads);
    cfg2.dynamicSmemBytes = htf::w2_hybrid32_smem_bytes<C2>();
    cfg2.stream = stream;
    cfg2.attrs = at;
    cfg2.numAttrs = 1;
    if (out_mode == 2) {
        err = cudaLaunchKernelEx(&cfg2, htf::experts_fp4_high_t_fp8_w2_hybrid32_kernel<C2, 2>, p);
    } else if (out_mode == 1) {
        err = cudaLaunchKernelEx(&cfg2, htf::experts_fp4_high_t_fp8_w2_hybrid32_kernel<C2, 1>, p);
    } else {
        err = cudaLaunchKernelEx(&cfg2, htf::experts_fp4_high_t_fp8_w2_hybrid32_kernel<C2, 0>, p);
    }
    return static_cast<int>(err);
}

template <class C1, class C2>
int launch_fp8_dyn128_pair(
    htf::HighTFp8Params& p,
    int* counters,
    int grid_sms,
    bool pdl,
    int out_mode,
    cudaStream_t stream) {
    cudaLaunchAttribute at1[2];
    at1[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at1[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
    int num_at1 = 1;
    int w13_grid = grid_sms * C1::kMinCtas;
    if constexpr (C1::kClusterX > 1) {
        w13_grid = (w13_grid / C1::kClusterX) * C1::kClusterX;
        if (w13_grid < C1::kClusterX) w13_grid = C1::kClusterX;
        at1[1].id = cudaLaunchAttributeClusterDimension;
        at1[1].val.clusterDim.x = static_cast<unsigned>(C1::kClusterX);
        at1[1].val.clusterDim.y = 1;
        at1[1].val.clusterDim.z = 1;
        num_at1 = 2;
    }

    p.work_next = counters + 0;
    p.cta_done = counters + 1;
    cudaLaunchConfig_t cfg1{};
    cfg1.gridDim = dim3(static_cast<unsigned>(w13_grid));
    cfg1.blockDim = dim3(C1::kThreads);
    cfg1.dynamicSmemBytes = htf::w13_dyn128_smem_bytes<C1>();
    cfg1.stream = stream;
    cfg1.attrs = at1;
    cfg1.numAttrs = num_at1;
    cudaError_t err = cudaLaunchKernelEx(&cfg1, htf::experts_fp4_high_t_fp8_w13_dyn128_kernel<C1>, p);
    if (err != cudaSuccess) return static_cast<int>(err);

    cudaLaunchAttribute at2[1];
    at2[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at2[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;

    p.work_next = counters + 2;
    p.cta_done = counters + 3;
    cudaLaunchConfig_t cfg2{};
    cfg2.gridDim = dim3(static_cast<unsigned>(grid_sms * C2::kMinCtas));
    cfg2.blockDim = dim3(C2::kThreads);
    cfg2.dynamicSmemBytes = htf::w2_dyn128_smem_bytes<C2>();
    cfg2.stream = stream;
    cfg2.attrs = at2;
    cfg2.numAttrs = 1;
    if (out_mode == 2) {
        err = cudaLaunchKernelEx(&cfg2, htf::experts_fp4_high_t_fp8_w2_dyn128_kernel<C2, 2>, p);
    } else if (out_mode == 1) {
        err = cudaLaunchKernelEx(&cfg2, htf::experts_fp4_high_t_fp8_w2_dyn128_kernel<C2, 1>, p);
    } else {
        err = cudaLaunchKernelEx(&cfg2, htf::experts_fp4_high_t_fp8_w2_dyn128_kernel<C2, 0>, p);
    }
    return static_cast<int>(err);
}

template <class C1, class C2>
int launch_fp8_dyn256_w13_dyn192_w2_pair(
    htf::HighTFp8Params& p,
    int* counters,
    int grid_sms,
    bool pdl,
    int out_mode,
    cudaStream_t stream) {
    cudaLaunchAttribute at1[1];
    at1[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at1[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;

    p.work_next = counters + 0;
    p.cta_done = counters + 1;
    cudaLaunchConfig_t cfg1{};
    cfg1.gridDim = dim3(static_cast<unsigned>(grid_sms * C1::kMinCtas));
    cfg1.blockDim = dim3(C1::kThreads);
    cfg1.dynamicSmemBytes = htf::w13_dyn256_smem_bytes<C1>();
    cfg1.stream = stream;
    cfg1.attrs = at1;
    cfg1.numAttrs = 1;
    cudaError_t err = cudaLaunchKernelEx(&cfg1, htf::experts_fp4_high_t_fp8_w13_dyn256_kernel<C1>, p);
    if (err != cudaSuccess) return static_cast<int>(err);

    cudaLaunchAttribute at2[1];
    at2[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at2[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;

    p.work_next = counters + 2;
    p.cta_done = counters + 3;
    cudaLaunchConfig_t cfg2{};
    cfg2.gridDim = dim3(static_cast<unsigned>(grid_sms * C2::kMinCtas));
    cfg2.blockDim = dim3(C2::kThreads);
    cfg2.dynamicSmemBytes = htf::w2_dyn192_smem_bytes<C2>();
    cfg2.stream = stream;
    cfg2.attrs = at2;
    cfg2.numAttrs = 1;
    if (out_mode == 2) {
        err = cudaLaunchKernelEx(&cfg2, htf::experts_fp4_high_t_fp8_w2_dyn192_kernel<C2, 2>, p);
    } else if (out_mode == 1) {
        err = cudaLaunchKernelEx(&cfg2, htf::experts_fp4_high_t_fp8_w2_dyn192_kernel<C2, 1>, p);
    } else {
        err = cudaLaunchKernelEx(&cfg2, htf::experts_fp4_high_t_fp8_w2_dyn192_kernel<C2, 0>, p);
    }
    return static_cast<int>(err);
}

template <class C1, class C2>
int launch_bf16_pair(
    ht::HighTBf16Params& p,
    int* counters,
    int grid_sms,
    bool pdl,
    bool bf16_slots,
    cudaStream_t stream) {
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;

    p.work_next = counters + 0;
    p.cta_done = counters + 1;
    cudaLaunchConfig_t cfg1{};
    cfg1.gridDim = dim3(static_cast<unsigned>(grid_sms));
    cfg1.blockDim = dim3(C1::kThreads);
    cfg1.dynamicSmemBytes = ht::w13_smem_bytes<C1>();
    cfg1.stream = stream;
    cfg1.attrs = at;
    cfg1.numAttrs = 1;
    cudaError_t err = cudaLaunchKernelEx(&cfg1, ht::experts_fp4_high_t_bf16_w13_kernel<C1>, p);
    if (err != cudaSuccess) return static_cast<int>(err);

    p.work_next = counters + 2;
    p.cta_done = counters + 3;
    cudaLaunchConfig_t cfg2{};
    cfg2.gridDim = dim3(static_cast<unsigned>(grid_sms));
    cfg2.blockDim = dim3(C2::kThreads);
    cfg2.dynamicSmemBytes = ht::w2_smem_bytes<C2>();
    cfg2.stream = stream;
    cfg2.attrs = at;
    cfg2.numAttrs = 1;
    if (bf16_slots) {
        err = cudaLaunchKernelEx(&cfg2, ht::experts_fp4_high_t_bf16_w2_kernel<C2, true>, p);
    } else {
        err = cudaLaunchKernelEx(&cfg2, ht::experts_fp4_high_t_bf16_w2_kernel<C2, false>, p);
    }
    return static_cast<int>(err);
}

}  // namespace

bool fp4_high_t_supports_direct_reduce_bf16(int tp_size, int bm) {
    if (!use_high_t_fp8_mode()) return false;
    if (tp_size == 8) return bm == 128 && use_dyn128_mode();
    return tp_size == 4 && (bm == 82 || bm == 824 || bm == 864 || bm == 164 || bm == 128 || bm == 160);
}

void reset_fp4_high_t_state(int device) {
    auto& st = get_high_t_state(device);
    std::lock_guard<std::mutex> lock(st.mu);
    st.release_locked(device);
}

void* ensure_fp4_high_t_bf16_slots(int device, int T, int K) {
    auto& st = get_high_t_state(device);
    std::lock_guard<std::mutex> lock(st.mu);
    // Always grow to at least kMaxFp4HighTRows (16384) once T > 8192 so returned
    // non-owning tensor views never become stale due to a later reallocation.
    const int cap_rows = (T > 8192) ? std::max(T, 16384) : T;
    const std::size_t need =
        static_cast<std::size_t>(cap_rows) * static_cast<std::size_t>(K) * static_cast<std::size_t>(kHidden) * sizeof(__nv_bfloat16);
    if (st.slots_bf16_bytes < need) {
        __nv_bfloat16* new_slots = nullptr;
        cudaError_t err = cudaMalloc(&new_slots, need);
        TORCH_CHECK(err == cudaSuccess, "ensure_fp4_high_t_bf16_slots cudaMalloc failed: ", cudaGetErrorString(err));
        if (st.slots_bf16 != nullptr) {
            st.retired_ptrs.push_back(st.slots_bf16);
        }
        st.slots_bf16 = new_slots;
        st.slots_bf16_bytes = need;
    }
    return st.slots_bf16;
}

int select_fp4_high_t_bm(int64_t T, int tp, moe_c::LayerKind kind) {
    (void)tp;
    const int ov = read_high_t_bm_override();
    if (ov == 0) return 0;  // force mid-T W4A8 path
    const bool fp8 = use_high_t_fp8_mode();
    if (fp8) {
        if (ov == 16 || ov == 24 || ov == 32 || ov == 40 || ov == 48 || ov == 64 || ov == 80 || ov == 82 ||
            ov == 84 || ov == 128 || ov == 160 || ov == 164 || ov == 824 || ov == 864) {
            return (T >= 16) ? ov : 0;
        }
        // Hybrid M8/16x2 (BM=82 CK20, BM=824 CK40), Multi-M 16x4 (BM=164), and Dyn128 (BM=128) ladder:
        // - BM=824 (Hybrid32 CK40, 2-CTA/SM): optimal for Trunk TP4 T=g8_max_t+1..1280 with 3-seg h_fp8.
        // - BM=82  (Hybrid32 CK20, 2-CTA/SM): Draft TP4 T=257..640 (fewer experts, needs 4-chunk parallelism).
        // - BM=164 (Unified Multi-M-Tile 16x4): optimal for T=1281..4095.
        // - BM=128 (Dyn128 dynamic BM in {32, 64, 128}, CHUNK_TILES=80 W2): optimal for T >= 4096.
        if (kind == moe_c::LayerKind::main) {
            bool has_g8_ovr = false;
            const int g8_max_t = read_g8_max_t_threshold(&has_g8_ovr);
            if (tp == 4) {
                if (T <= g8_max_t) return 0;
                if (T <= 1280) return 824;
                if (T < 4096) return 164;
                return 128;
            }
            // Keep TP8 High-T threshold >= TP4 threshold (default 256 when unset so TP8
            // T=192..256 remains on mid-T W4A8 instead of falling into BM16).
            const int tp8_g8_max_t = has_g8_ovr ? std::max(191, g8_max_t) : 256;
            if (T <= tp8_g8_max_t) return 0;
            if (T <= 1024) return 16;
            if (T < 4096) return 164;
            return 128;
        }
        if (tp == 4) {
            if (T <= 256) return 0;
            if (T <= 640) return 82;
            if (T <= 1920) return 164;
            if (T <= 2432) return 80;
            if (T <= 3584) return 128;
            return 160;
        }
        if (T <= 256) return 0;
        if (T <= 640) return 16;
        if (T <= 1920) return 164;
        if (T <= 2432) return 80;
        if (T <= 3584) return 128;
        return 160;
    }

    // BF16 WGMMA fallback (KEEL_DEEPSEEK_V41_MOE_HIGHT_FP8=0)
    if (ov == 64 || ov == 80 || ov == 128 || ov == 160) return (T >= 16) ? ov : 0;
    if (kind == moe_c::LayerKind::main) {
        if (T < 1792) return 0;
        if (T <= 3200) return 64;
        if (T <= 5120) return 80;
        if (T <= 6656) return 128;
        return 160;
    }
    if (T < 1280) return 0;
    if (T <= 2400) return 64;
    if (T <= 3840) return 80;
    if (T <= 5120) return 128;
    return 160;
}

cudaError_t prepare_fp4_high_t_kernels(int tp_size, int min_rows = kDefaultFp4HighTRows) {
    int device = -1;
    cudaError_t err = cudaGetDevice(&device);
    if (err != cudaSuccess) return err;
    auto& st = get_high_t_state(device);
    std::lock_guard<std::mutex> lock(st.mu);
    const int tp_idx = (tp_size == 8) ? 1 : 0;
    if (!st.prepared_tp[tp_idx]) {
        if (tp_size == 4) {
            if ((err = prep_fp8_w13<Tp4Fp8W13_16>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w13<Tp4Fp8W13_24>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w13<Tp4Fp8W13_32>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w13<Tp4Fp8W13_40>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w13<Tp4Fp8W13_48>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w13<Tp4Fp8W13_64>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w13<Tp4Fp8W13_80>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w13<Tp4Fp8W13_128>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w13<Tp4Fp8W13_160>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w2<Tp4Fp8W2_16>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w2<Tp4Fp8W2_24>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w2<Tp4Fp8W2_32>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w2<Tp4Fp8W2_40>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w2<Tp4Fp8W2_48>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w2<Tp4Fp8W2_64>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w2<Tp4Fp8W2_80>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w2<Tp4Fp8W2_128, true>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w2<Tp4Fp8W2_160, true>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w13_multi_m<Tp4Fp8W13_M8x4>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w2_multi_m<Tp4Fp8W2_M8x4>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w13_multi_m<Tp4Fp8W13_M16x4>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w2_multi_m<Tp4Fp8W2_M16x4, true>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w13_hybrid32<Tp4Fp8W13_Hybrid32>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w2_hybrid32<Tp4Fp8W2_Hybrid32_Ck20>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w2_hybrid32<Tp4Fp8W2_Hybrid32_Ck40>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w13_hybrid32<Tp4Fp8W13_Hybrid64>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w2_hybrid32<Tp4Fp8W2_Hybrid64_Ck40>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w13_dyn128<Tp4Fp8W13_Dyn128_C2>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w13_dyn128<Tp4Fp8W13_Dyn128_C1>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w13_dyn256<Tp4Fp8W13_Dyn256>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w2_dyn192<Tp4Fp8W2_Dyn192_Ck80>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w2_dyn192<Tp4Fp8W2_Dyn192_Ck40>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w2_dyn128<Tp4Fp8W2_Dyn128_Ck40>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w2_dyn128<Tp4Fp8W2_Dyn128_Ck42>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w2_dyn128<Tp4Fp8W2_Dyn128_Ck80>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w2_dyn128<Tp4Fp8W2_Dyn128_Ck40NoOvl>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w2_dyn128<Tp4Fp8W2_Dyn128_Ck80NoOvl>()) != cudaSuccess) return err;

            if ((err = prep_bf16_w13<Tp4W13_64>()) != cudaSuccess) return err;
            if ((err = prep_bf16_w13<Tp4W13_80>()) != cudaSuccess) return err;
            if ((err = prep_bf16_w13<Tp4W13_128>()) != cudaSuccess) return err;
            if ((err = prep_bf16_w13<Tp4W13_160>()) != cudaSuccess) return err;
            if ((err = prep_bf16_w2<Tp4W2_64>()) != cudaSuccess) return err;
            if ((err = prep_bf16_w2<Tp4W2_80>()) != cudaSuccess) return err;
            if ((err = prep_bf16_w2<Tp4W2_128>()) != cudaSuccess) return err;
            if ((err = prep_bf16_w2<Tp4W2_160>()) != cudaSuccess) return err;
        } else {
            if ((err = prep_fp8_w13<Tp8Fp8W13_16>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w13<Tp8Fp8W13_24>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w13<Tp8Fp8W13_32>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w13<Tp8Fp8W13_40>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w13<Tp8Fp8W13_48>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w13<Tp8Fp8W13_64>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w13<Tp8Fp8W13_80>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w13<Tp8Fp8W13_128>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w13<Tp8Fp8W13_160>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w2<Tp8Fp8W2_16>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w2<Tp8Fp8W2_24>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w2<Tp8Fp8W2_32>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w2<Tp8Fp8W2_40>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w2<Tp8Fp8W2_48>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w2<Tp8Fp8W2_64>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w2<Tp8Fp8W2_80>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w2<Tp8Fp8W2_128>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w2<Tp8Fp8W2_160>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w13_multi_m<Tp8Fp8W13_M8x4>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w2_multi_m<Tp8Fp8W2_M8x4>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w13_multi_m<Tp8Fp8W13_M16x4>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w2_multi_m<Tp8Fp8W2_M16x4>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w13_dyn128<Tp8Fp8W13_Dyn128>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w2_dyn128<Tp8Fp8W2_Dyn128_Ck40>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w2_dyn128<Tp8Fp8W2_Dyn128_Ck80>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w2_dyn128<Tp8Fp8W2_Dyn128_Ck40NoOvl>()) != cudaSuccess) return err;
            if ((err = prep_fp8_w2_dyn128<Tp8Fp8W2_Dyn128_Ck80NoOvl>()) != cudaSuccess) return err;

            if ((err = prep_bf16_w13<Tp8W13_64>()) != cudaSuccess) return err;
            if ((err = prep_bf16_w13<Tp8W13_80>()) != cudaSuccess) return err;
            if ((err = prep_bf16_w13<Tp8W13_128>()) != cudaSuccess) return err;
            if ((err = prep_bf16_w13<Tp8W13_160>()) != cudaSuccess) return err;
            if ((err = prep_bf16_w2<Tp8W2_64>()) != cudaSuccess) return err;
            if ((err = prep_bf16_w2<Tp8W2_80>()) != cudaSuccess) return err;
            if ((err = prep_bf16_w2<Tp8W2_128>()) != cudaSuccess) return err;
            if ((err = prep_bf16_w2<Tp8W2_160>()) != cudaSuccess) return err;
        }
        st.prepared_tp[tp_idx] = true;
    }

    const int target_cap = std::min(kMaxFp4HighTRows, std::max(kDefaultFp4HighTRows, min_rows));
    if (st.row_cap < target_cap) {
        std::uint8_t* new_x_fp8 = nullptr;
        float* new_x_scale_k128 = nullptr;
        __nv_bfloat16* new_x_unzip = nullptr;
        __nv_bfloat16* new_h_bf16 = nullptr;
        float* new_h_scale = nullptr;
        auto cleanup_new = [&]() {
            if (new_x_fp8 != nullptr) (void)cudaFree(new_x_fp8);
            if (new_x_scale_k128 != nullptr) (void)cudaFree(new_x_scale_k128);
            if (new_x_unzip != nullptr) (void)cudaFree(new_x_unzip);
            if (new_h_bf16 != nullptr) (void)cudaFree(new_h_bf16);
            if (new_h_scale != nullptr) (void)cudaFree(new_h_scale);
        };

        const bool fp8_mode = use_high_t_fp8_mode();
        if (fp8_mode) {
            err = cudaMalloc(&new_x_fp8, static_cast<std::size_t>(target_cap) * kHidden);
            if (err != cudaSuccess) {
                cleanup_new();
                return err;
            }
            err = cudaMalloc(&new_x_scale_k128, static_cast<std::size_t>(target_cap) * kXScaleCols * sizeof(float));
            if (err != cudaSuccess) {
                cleanup_new();
                return err;
            }
            err = cudaMalloc(&new_h_scale, static_cast<std::size_t>(target_cap) * kMaxTopK * 6u * sizeof(float));
            if (err != cudaSuccess) {
                cleanup_new();
                return err;
            }
        } else {
            err = cudaMalloc(&new_x_unzip, static_cast<std::size_t>(target_cap) * kHidden * sizeof(__nv_bfloat16));
            if (err != cudaSuccess) {
                cleanup_new();
                return err;
            }
        }
        const std::size_t need_h = static_cast<std::size_t>(target_cap) * kMaxTopK * 576u * sizeof(__nv_bfloat16);
        err = cudaMalloc(&new_h_bf16, need_h);
        if (err != cudaSuccess) {
            cleanup_new();
            return err;
        }

        // Retire old allocations instead of freeing immediately so already-captured
        // CUDA Graphs referencing prior device pointers remain valid.
        if (fp8_mode) {
            if (st.x_fp8 != nullptr) st.retired_ptrs.push_back(st.x_fp8);
            if (st.x_scale_k128 != nullptr) st.retired_ptrs.push_back(st.x_scale_k128);
            if (st.h_scale != nullptr) st.retired_ptrs.push_back(st.h_scale);
            st.x_fp8 = new_x_fp8;
            st.x_scale_k128 = new_x_scale_k128;
            st.h_scale = new_h_scale;
        } else {
            if (st.x_unzip != nullptr) st.retired_ptrs.push_back(st.x_unzip);
            st.x_unzip = new_x_unzip;
        }
        if (st.h_bf16 != nullptr) st.retired_ptrs.push_back(st.h_bf16);
        st.h_bf16 = new_h_bf16;
        st.h_bytes = need_h;
        st.row_cap = target_cap;
        ++st.act_buf_gen;
    }
    if (st.counters == nullptr) {
        err = cudaMalloc(&st.counters, 4 * sizeof(int));
        if (err != cudaSuccess) return err;
        err = cudaMemset(st.counters, 0, 4 * sizeof(int));
        if (err != cudaSuccess) return err;
        err = cudaDeviceSynchronize();
        if (err != cudaSuccess) return err;
    }
    return cudaSuccess;
}

inline cudaError_t query_high_t_stream_capturing(cudaStream_t stream, bool& capturing) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    unsigned long long capture_id = 0ull;
    const cudaError_t err = cudaStreamGetCaptureInfo(stream, &status, &capture_id);
    if (err != cudaSuccess) return err;
    if (status == cudaStreamCaptureStatusInvalidated) return cudaErrorStreamCaptureInvalidated;
    capturing = (status == cudaStreamCaptureStatusActive);
    return cudaSuccess;
}

void fp4_high_t_act_buf_state(
    int device,
    const void*& act_ptr,
    std::uint64_t& gen,
    bool& graph_captured_act_write) {
    auto& st = get_high_t_state(device);
    std::lock_guard<std::mutex> lock(st.mu);
    act_ptr = use_high_t_fp8_mode()
        ? static_cast<const void*>(st.x_fp8)
        : static_cast<const void*>(st.x_unzip);
    gen = st.act_buf_gen;
    graph_captured_act_write = st.graph_captured_act_write;
}

void launch_moe_prep_sort_only(
    const __nv_bfloat16* x_bf16,
    const std::int32_t* topk_ids,
    std::int32_t* expert_count,
    std::int32_t* expert_offset,
    std::int32_t* sorted_slot,
    std::int32_t* active_experts,
    std::int32_t* num_active,
    std::int32_t* tile_hist,
    int T,
    int E,
    int K,
    cudaStream_t stream,
    bool skip_quant = false,
    const void** out_act_ptr = nullptr,
    std::uint64_t* out_act_gen = nullptr) {
    if (out_act_ptr != nullptr) *out_act_ptr = nullptr;
    if (out_act_gen != nullptr) *out_act_gen = 0u;
    int device = -1;
    TORCH_CHECK(cudaGetDevice(&device) == cudaSuccess, "cudaGetDevice failed");
    bool capturing = false;
    const cudaError_t cap_err = query_high_t_stream_capturing(stream, capturing);
    TORCH_CHECK(cap_err == cudaSuccess,
                "launch_moe_prep_sort_only: cudaStreamGetCaptureInfo failed: ",
                cudaGetErrorString(cap_err));
    auto& st = get_high_t_state(device);
    std::lock_guard<std::mutex> lock(st.mu);
    const bool fp8 = use_high_t_fp8_mode();
    TORCH_CHECK(
        st.row_cap >= T && (fp8 ? (skip_quant || (st.x_fp8 != nullptr && st.x_scale_k128 != nullptr))
                                : (st.x_unzip != nullptr)),
        "launch_moe_prep_sort_only: prepare_fp4_high_t_kernels not called for T=", T);

    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;

    if (fp8 && skip_quant && T > 0 && T <= 480 &&
        ((E == 384 && K == 6) || (E == 128 && K == 3))) {
        cudaLaunchConfig_t cfgs{};
        cfgs.gridDim = dim3(1u);
        cfgs.blockDim = dim3(1024u);
        cfgs.stream = stream;
        cfgs.attrs = &attr;
        cfgs.numAttrs = 1;
        cudaError_t errs = cudaErrorInvalidValue;
        if (E == 384 && K == 6) {
            errs = (T <= 256)
                ? cudaLaunchKernelEx(
                      &cfgs, moe_prep_sort_only_small_kernel<384, 6, 256>,
                      topk_ids, expert_count, expert_offset, sorted_slot, active_experts, num_active, T)
                : ((T <= 384)
                       ? cudaLaunchKernelEx(
                             &cfgs, moe_prep_sort_only_small_kernel<384, 6, 384>,
                             topk_ids, expert_count, expert_offset, sorted_slot, active_experts, num_active, T)
                       : cudaLaunchKernelEx(
                             &cfgs, moe_prep_sort_only_small_kernel<384, 6, 512>,
                             topk_ids, expert_count, expert_offset, sorted_slot, active_experts, num_active, T));
        } else {
            errs = (T <= 256)
                ? cudaLaunchKernelEx(
                      &cfgs, moe_prep_sort_only_small_kernel<128, 3, 256>,
                      topk_ids, expert_count, expert_offset, sorted_slot, active_experts, num_active, T)
                : ((T <= 384)
                       ? cudaLaunchKernelEx(
                             &cfgs, moe_prep_sort_only_small_kernel<128, 3, 384>,
                             topk_ids, expert_count, expert_offset, sorted_slot, active_experts, num_active, T)
                       : cudaLaunchKernelEx(
                             &cfgs, moe_prep_sort_only_small_kernel<128, 3, 512>,
                             topk_ids, expert_count, expert_offset, sorted_slot, active_experts, num_active, T));
        }
        TORCH_CHECK(errs == cudaSuccess, "moe_prep_sort_only_small launch failed: ", cudaGetErrorString(errs));
        return;
    }

    const int sms = d3::device_sms();
    const bool writes_act_buf = (!fp8 || !skip_quant) && T > 0;
    std::uint64_t write_gen = 0u;
    if (writes_act_buf) {
        write_gen = ++st.act_buf_gen;
        if (capturing) {
            st.graph_captured_act_write = true;
        }
    }
    if (fp8 && !skip_quant && T > 0 && T <= 256 && ((E == 384 && K == 6) || (E == 128 && K == 3))) {
        cudaLaunchConfig_t cfgs{};
        cfgs.gridDim = dim3(static_cast<unsigned>(std::min(T + 1, std::max(sms, 2))));
        cfgs.blockDim = dim3(640);
        cfgs.stream = stream;
        cfgs.attrs = &attr;
        cfgs.numAttrs = 1;
        cudaError_t errs = (E == 384 && K == 6)
            ? cudaLaunchKernelEx(
                  &cfgs, moe_prep_fp8_quant_sort_small_kernel<384, 6>,
                  x_bf16, st.x_fp8, st.x_scale_k128, topk_ids,
                  expert_count, expert_offset, sorted_slot, active_experts, num_active, T)
            : cudaLaunchKernelEx(
                  &cfgs, moe_prep_fp8_quant_sort_small_kernel<128, 3>,
                  x_bf16, st.x_fp8, st.x_scale_k128, topk_ids,
                  expert_count, expert_offset, sorted_slot, active_experts, num_active, T);
        TORCH_CHECK(errs == cudaSuccess, "moe_prep_fp8_quant_sort_small launch failed: ", cudaGetErrorString(errs));
        if (writes_act_buf) {
            if (out_act_ptr != nullptr) *out_act_ptr = static_cast<const void*>(st.x_fp8);
            if (out_act_gen != nullptr) *out_act_gen = write_gen;
        }
        return;
    }

    const int num_tiles = (T + 127) / 128;
    const int prep_ctas = (fp8 && skip_quant)
        ? 0
        : (fp8 ? std::min(T, std::max(sms * 2, 256))
               : std::min((T + 1) / 2, std::max(sms * 2, 256)));
    cudaLaunchConfig_t cfg1{};
    cfg1.gridDim = dim3(static_cast<unsigned>(num_tiles + prep_ctas));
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

    cudaError_t err = cudaErrorInvalidValue;
    if (E == 384 && K == 6) {
        if (fp8 && skip_quant) {
            err = cudaLaunchKernelEx(
                &cfg1, moe_prep_hist_only_kernel<384, 6>,
                topk_ids, tile_hist, T);
        } else if (fp8) {
            err = cudaLaunchKernelEx(
                &cfg1, moe_prep_fp8_quant_hist_kernel<384, 6>,
                x_bf16, st.x_fp8, st.x_scale_k128, topk_ids, tile_hist, T, num_tiles);
        } else {
            err = cudaLaunchKernelEx(
                &cfg1, moe_prep_sort_hist_only_kernel<384, 6>,
                x_bf16, st.x_unzip, topk_ids, tile_hist, T, num_tiles);
        }
        TORCH_CHECK(err == cudaSuccess, "moe_fp4_prep_high_t_hist launch failed: ", cudaGetErrorString(err));
        err = cudaLaunchKernelEx(
            &cfg2, moe_prep_sort_place_only_kernel<384, 6>,
            topk_ids, tile_hist, expert_count, expert_offset, sorted_slot, active_experts, num_active, T, num_tiles);
    } else if (E == 128 && K == 3) {
        if (fp8 && skip_quant) {
            err = cudaLaunchKernelEx(
                &cfg1, moe_prep_hist_only_kernel<128, 3>,
                topk_ids, tile_hist, T);
        } else if (fp8) {
            err = cudaLaunchKernelEx(
                &cfg1, moe_prep_fp8_quant_hist_kernel<128, 3>,
                x_bf16, st.x_fp8, st.x_scale_k128, topk_ids, tile_hist, T, num_tiles);
        } else {
            err = cudaLaunchKernelEx(
                &cfg1, moe_prep_sort_hist_only_kernel<128, 3>,
                x_bf16, st.x_unzip, topk_ids, tile_hist, T, num_tiles);
        }
        TORCH_CHECK(err == cudaSuccess, "moe_fp4_prep_high_t_hist launch failed: ", cudaGetErrorString(err));
        err = cudaLaunchKernelEx(
            &cfg2, moe_prep_sort_place_only_kernel<128, 3>,
            topk_ids, tile_hist, expert_count, expert_offset, sorted_slot, active_experts, num_active, T, num_tiles);
    }
    TORCH_CHECK(err == cudaSuccess, "moe_prep_sort_place_only launch failed: ", cudaGetErrorString(err));
    if (writes_act_buf) {
        if (out_act_ptr != nullptr) {
            *out_act_ptr = fp8 ? static_cast<const void*>(st.x_fp8) : static_cast<const void*>(st.x_unzip);
        }
        if (out_act_gen != nullptr) {
            *out_act_gen = write_gen;
        }
    }
}

void launch_moe_combine_slots_bf16(
    const __nv_bfloat16* slots_bf16,
    const std::int32_t* topk_ids,
    const void* shared_out,
    bool shared_is_fp32,
    void* out,
    bool out_is_fp32,
    int T,
    int K,
    cudaStream_t stream) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;

    const bool has_shared = (shared_out != nullptr);
    cudaError_t err = cudaErrorInvalidValue;
#define KEEL_LAUNCH_BF16_COMBINE(KK, TH, RPC, SH_T, OUT_T, HAS_SH)                                  \
    do {                                                                                            \
        constexpr int kColBlocks = (kHidden / 8) / (TH);                                            \
        cudaLaunchConfig_t cfg{};                                                                   \
        cfg.gridDim = dim3(static_cast<unsigned>(kColBlocks),                                       \
                           static_cast<unsigned>((T + (RPC) - 1) / (RPC)));                         \
        cfg.blockDim = dim3(static_cast<unsigned>(TH));                                             \
        cfg.stream = stream;                                                                        \
        cfg.attrs = &attr;                                                                          \
        cfg.numAttrs = 1;                                                                           \
        err = cudaLaunchKernelEx(                                                                   \
            &cfg, moe_combine_slots_bf16_kernel<KK, TH, RPC, SH_T, OUT_T, HAS_SH>,                  \
            slots_bf16, topk_ids, static_cast<const SH_T*>(shared_out), static_cast<OUT_T*>(out), T); \
    } while (0)

    auto dispatch_cfg = [&](auto k_tag, auto th_tag, auto rpc_tag) {
        constexpr int KK = decltype(k_tag)::value;
        constexpr int TH = decltype(th_tag)::value;
        constexpr int RPC = decltype(rpc_tag)::value;
        if (!has_shared) {
            if (out_is_fp32) KEEL_LAUNCH_BF16_COMBINE(KK, TH, RPC, float, float, false);
            else KEEL_LAUNCH_BF16_COMBINE(KK, TH, RPC, float, __nv_bfloat16, false);
        } else if (shared_is_fp32) {
            if (out_is_fp32) KEEL_LAUNCH_BF16_COMBINE(KK, TH, RPC, float, float, true);
            else KEEL_LAUNCH_BF16_COMBINE(KK, TH, RPC, float, __nv_bfloat16, true);
        } else {
            if (out_is_fp32) KEEL_LAUNCH_BF16_COMBINE(KK, TH, RPC, __nv_bfloat16, float, true);
            else KEEL_LAUNCH_BF16_COMBINE(KK, TH, RPC, __nv_bfloat16, __nv_bfloat16, true);
        }
    };
    auto dispatch_k = [&](auto k_tag) {
        if (T >= 192) {
            dispatch_cfg(k_tag, std::integral_constant<int, 320>{}, std::integral_constant<int, 2>{});
        } else {
            dispatch_cfg(k_tag, std::integral_constant<int, 128>{}, std::integral_constant<int, 2>{});
        }
    };
    if (K == 6) dispatch_k(std::integral_constant<int, 6>{});
    else if (K == 3) dispatch_k(std::integral_constant<int, 3>{});
#undef KEEL_LAUNCH_BF16_COMBINE
    TORCH_CHECK(err == cudaSuccess, "moe_combine_slots_bf16 launch failed: ", cudaGetErrorString(err));
}

void launch_moe_direct_reduce_seed_bf16(
    const void* shared_out,
    bool shared_is_fp32,
    __nv_bfloat16* dst,
    int T,
    cudaStream_t stream) {
    if (T <= 0) return;
    const int total_v8 = T * (kHidden / 8);
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(static_cast<unsigned>((total_v8 + 255) / 256));
    cfg.blockDim = dim3(256u);
    cfg.stream = stream;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    cudaError_t err = cudaLaunchKernelEx(
        &cfg, moe_direct_reduce_seed_bf16_kernel, shared_out, shared_is_fp32, dst, total_v8);
    TORCH_CHECK(err == cudaSuccess, "moe_direct_reduce_seed_bf16 launch failed: ", cudaGetErrorString(err));
}

int launch_fp4_high_t(
    const moe_c::MoeLaunch& l,
    int tp_size,
    int bm,
    bool bf16_slots,
    void* slots_ptr,
    bool x_already_prepped,
    cudaStream_t stream,
    const std::uint8_t* prequant_x_fp8 = nullptr,
    const float* prequant_x_scale = nullptr,
    bool direct_reduce_bf16 = false) {
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess) return static_cast<int>(cudaErrorInvalidDevice);
    bool capturing = false;
    const cudaError_t cap_err = query_high_t_stream_capturing(stream, capturing);
    if (cap_err != cudaSuccess) return static_cast<int>(cap_err);
    auto& st = get_high_t_state(device);
    std::lock_guard<std::mutex> lock(st.mu);
    const int sms = d3::device_sms();
    const bool fp8 = use_high_t_fp8_mode();
    if (direct_reduce_bf16 && !fp4_high_t_supports_direct_reduce_bf16(tp_size, bm)) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    const bool has_prequant = (fp8 && prequant_x_fp8 != nullptr && prequant_x_scale != nullptr);
    if (has_prequant &&
        ((reinterpret_cast<std::uintptr_t>(prequant_x_fp8) & 15u) != 0u ||
         (reinterpret_cast<std::uintptr_t>(prequant_x_scale) & (alignof(float) - 1u)) != 0u)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (sms <= 0 || st.h_bf16 == nullptr || st.counters == nullptr || st.row_cap < l.in.rows) {
        return static_cast<int>(cudaErrorNotReady);
    }
    if (fp8 && !has_prequant && (st.x_fp8 == nullptr || st.x_scale_k128 == nullptr)) {
        return static_cast<int>(cudaErrorNotReady);
    }
    if (!fp8 && st.x_unzip == nullptr) {
        return static_cast<int>(cudaErrorNotReady);
    }
    const int eff_reserve_sms = std::max(l.reserve_sms, keel_deepseek_v41::get_tbo_reserve_sms());
    const int grid_sms = (eff_reserve_sms > 0 && sms - eff_reserve_sms >= 16) ? (sms - eff_reserve_sms) : sms;

    const auto* pk = static_cast<const d3::Packed*>(l.packed);

    if (fp8) {
        if (!has_prequant && !x_already_prepped && l.in.rows > 0) {
            ++st.act_buf_gen;
            if (capturing) {
                st.graph_captured_act_write = true;
            }
            cudaLaunchAttribute at[1];
            at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
            at[0].val.programmaticStreamSerializationAllowed = l.pdl ? 1 : 0;
            cudaLaunchConfig_t cfgq{};
            cfgq.gridDim = dim3(static_cast<unsigned>(std::min(l.in.rows, std::max(sms * 2, 256))));
            cfgq.blockDim = dim3(640);
            cfgq.stream = stream;
            cfgq.attrs = at;
            cfgq.numAttrs = 1;
            cudaError_t err = cudaLaunchKernelEx(
                &cfgq, quant_x_fp8_k128_only_kernel, l.in.x_bf16, st.x_fp8, st.x_scale_k128, l.in.rows);
            if (err != cudaSuccess) return static_cast<int>(err);
        }

        const bool dyn128 = use_dyn128_mode();
        const bool enable_h_fp8 = should_enable_h_fp8(tp_size, bm, dyn128, l.in.rows, l.kind) && (st.h_scale != nullptr);

        htf::HighTFp8Params p{};
        p.x_fp8 = has_prequant ? prequant_x_fp8 : st.x_fp8;
        p.x_scale = has_prequant ? prequant_x_scale : st.x_scale_k128;
        p.w13 = pk->w13;
        p.w2 = pk->w2;
        p.h_bf16 = st.h_bf16;
        if (enable_h_fp8) {
            // Alias h_fp8 in the h_bf16 scratch buffer (mutually exclusive per launch).
            p.h_fp8 = reinterpret_cast<std::uint8_t*>(st.h_bf16);
            p.h_scale = st.h_scale;
        }
        p.slots = slots_ptr;
        p.expert_count = l.routing.expert_count;
        p.expert_offset = l.routing.expert_offset;
        p.sorted_slot = l.routing.sorted_slot;
        p.active_experts = l.routing.active_experts;
        p.num_active = l.routing.num_active;
        p.topk_weight = l.routing.topk_weight;
        p.rows = l.in.rows;
        p.top_k = (l.kind == moe_c::LayerKind::main) ? 6 : 3;
        p.experts = (l.kind == moe_c::LayerKind::main) ? 384 : 128;

        const int out_mode = direct_reduce_bf16 ? 2 : (bf16_slots ? 1 : 0);
        if (tp_size == 4) {
            if (bm == 82) return launch_fp8_hybrid32_pair<Tp4Fp8W13_Hybrid32, Tp4Fp8W2_Hybrid32_Ck20>(p, st.counters, grid_sms, l.pdl, out_mode, stream);
            if (bm == 824) return launch_fp8_hybrid32_pair<Tp4Fp8W13_Hybrid32, Tp4Fp8W2_Hybrid32_Ck40>(p, st.counters, grid_sms, l.pdl, out_mode, stream);
            if (bm == 864) return launch_fp8_hybrid32_pair<Tp4Fp8W13_Hybrid64, Tp4Fp8W2_Hybrid64_Ck40>(p, st.counters, grid_sms, l.pdl, out_mode, stream);
            if (bm == 84) return launch_fp8_multi_m_pair<Tp4Fp8W13_M8x4, Tp4Fp8W2_M8x4>(p, st.counters, grid_sms, l.pdl, out_mode, stream);
            if (bm == 164) return launch_fp8_multi_m_pair<Tp4Fp8W13_M16x4, Tp4Fp8W2_M16x4, true>(p, st.counters, grid_sms, l.pdl, out_mode, stream);
            if (bm == 16) return launch_fp8_pair<Tp4Fp8W13_16, Tp4Fp8W2_16>(p, st.counters, grid_sms, l.pdl, out_mode, stream);
            if (bm == 24) return launch_fp8_pair<Tp4Fp8W13_24, Tp4Fp8W2_24>(p, st.counters, grid_sms, l.pdl, out_mode, stream);
            if (bm == 32) return launch_fp8_pair<Tp4Fp8W13_32, Tp4Fp8W2_32>(p, st.counters, grid_sms, l.pdl, out_mode, stream);
            if (bm == 40) return launch_fp8_pair<Tp4Fp8W13_40, Tp4Fp8W2_40>(p, st.counters, grid_sms, l.pdl, out_mode, stream);
            if (bm == 48) return launch_fp8_pair<Tp4Fp8W13_48, Tp4Fp8W2_48>(p, st.counters, grid_sms, l.pdl, out_mode, stream);
            if (bm == 64) return launch_fp8_pair<Tp4Fp8W13_64, Tp4Fp8W2_64>(p, st.counters, grid_sms, l.pdl, out_mode, stream);
            if (bm == 80) return launch_fp8_pair<Tp4Fp8W13_80, Tp4Fp8W2_80>(p, st.counters, grid_sms, l.pdl, out_mode, stream);
            if (bm == 128) {
                if (dyn128) {
                    const bool cl2 = use_dyn128_cluster_mode();
                    const int ck = read_dyn128_w2_ck();
                    const bool ovl = use_dyn128_w2_overlap();
                    if (cl2) {
                        if (!ovl) {
                            if (ck == 40) return launch_fp8_dyn128_pair<Tp4Fp8W13_Dyn128_C2, Tp4Fp8W2_Dyn128_Ck40NoOvl>(p, st.counters, grid_sms, l.pdl, out_mode, stream);
                            return launch_fp8_dyn128_pair<Tp4Fp8W13_Dyn128_C2, Tp4Fp8W2_Dyn128_Ck80NoOvl>(p, st.counters, grid_sms, l.pdl, out_mode, stream);
                        }
                        if (ck == 42) return launch_fp8_dyn128_pair<Tp4Fp8W13_Dyn128_C2, Tp4Fp8W2_Dyn128_Ck42>(p, st.counters, grid_sms, l.pdl, out_mode, stream);
                        if (ck == 80) return launch_fp8_dyn128_pair<Tp4Fp8W13_Dyn128_C2, Tp4Fp8W2_Dyn128_Ck80>(p, st.counters, grid_sms, l.pdl, out_mode, stream);
                        return launch_fp8_dyn128_pair<Tp4Fp8W13_Dyn128_C2, Tp4Fp8W2_Dyn128_Ck40>(p, st.counters, grid_sms, l.pdl, out_mode, stream);
                    }
                    if (!ovl) {
                        const int bm_ovr = read_high_t_bm_override();
                        const bool use_dyn256 =
                            (bm_ovr != 128 && l.in.rows >= 6144 && p.h_fp8 == nullptr && l.kind == moe_c::LayerKind::main);
                        if (use_dyn256) {
                            if (ck == 40) return launch_fp8_dyn256_w13_dyn192_w2_pair<Tp4Fp8W13_Dyn256, Tp4Fp8W2_Dyn192_Ck40>(p, st.counters, grid_sms, l.pdl, out_mode, stream);
                            return launch_fp8_dyn256_w13_dyn192_w2_pair<Tp4Fp8W13_Dyn256, Tp4Fp8W2_Dyn192_Ck80>(p, st.counters, grid_sms, l.pdl, out_mode, stream);
                        }
                        if (ck == 40) return launch_fp8_dyn128_pair<Tp4Fp8W13_Dyn128_C1, Tp4Fp8W2_Dyn128_Ck40NoOvl>(p, st.counters, grid_sms, l.pdl, out_mode, stream);
                        return launch_fp8_dyn128_pair<Tp4Fp8W13_Dyn128_C1, Tp4Fp8W2_Dyn128_Ck80NoOvl>(p, st.counters, grid_sms, l.pdl, out_mode, stream);
                    }
                    if (ck == 42) return launch_fp8_dyn128_pair<Tp4Fp8W13_Dyn128_C1, Tp4Fp8W2_Dyn128_Ck42>(p, st.counters, grid_sms, l.pdl, out_mode, stream);
                    if (ck == 80) return launch_fp8_dyn128_pair<Tp4Fp8W13_Dyn128_C1, Tp4Fp8W2_Dyn128_Ck80>(p, st.counters, grid_sms, l.pdl, out_mode, stream);
                    return launch_fp8_dyn128_pair<Tp4Fp8W13_Dyn128_C1, Tp4Fp8W2_Dyn128_Ck40>(p, st.counters, grid_sms, l.pdl, out_mode, stream);
                }
                return launch_fp8_pair<Tp4Fp8W13_128, Tp4Fp8W2_128, true>(p, st.counters, grid_sms, l.pdl, out_mode, stream);
            }
            return launch_fp8_pair<Tp4Fp8W13_160, Tp4Fp8W2_160, true>(p, st.counters, grid_sms, l.pdl, out_mode, stream);
        }
        if (bm == 84 || bm == 82 || bm == 824) return launch_fp8_multi_m_pair<Tp8Fp8W13_M8x4, Tp8Fp8W2_M8x4>(p, st.counters, grid_sms, l.pdl, out_mode, stream);
        if (bm == 164) return launch_fp8_multi_m_pair<Tp8Fp8W13_M16x4, Tp8Fp8W2_M16x4>(p, st.counters, grid_sms, l.pdl, out_mode, stream);
        if (bm == 16) return launch_fp8_pair<Tp8Fp8W13_16, Tp8Fp8W2_16>(p, st.counters, grid_sms, l.pdl, out_mode, stream);
        if (bm == 24) return launch_fp8_pair<Tp8Fp8W13_24, Tp8Fp8W2_24>(p, st.counters, grid_sms, l.pdl, out_mode, stream);
        if (bm == 32) return launch_fp8_pair<Tp8Fp8W13_32, Tp8Fp8W2_32>(p, st.counters, grid_sms, l.pdl, out_mode, stream);
        if (bm == 40) return launch_fp8_pair<Tp8Fp8W13_40, Tp8Fp8W2_40>(p, st.counters, grid_sms, l.pdl, out_mode, stream);
        if (bm == 48) return launch_fp8_pair<Tp8Fp8W13_48, Tp8Fp8W2_48>(p, st.counters, grid_sms, l.pdl, out_mode, stream);
        if (bm == 64) return launch_fp8_pair<Tp8Fp8W13_64, Tp8Fp8W2_64>(p, st.counters, grid_sms, l.pdl, out_mode, stream);
        if (bm == 80) return launch_fp8_pair<Tp8Fp8W13_80, Tp8Fp8W2_80>(p, st.counters, grid_sms, l.pdl, out_mode, stream);
        if (bm == 128) {
            if (dyn128) {
                const int ck = read_dyn128_w2_ck();
                const bool ovl = use_dyn128_w2_overlap();
                if (!ovl) {
                    if (ck == 80) return launch_fp8_dyn128_pair<Tp8Fp8W13_Dyn128, Tp8Fp8W2_Dyn128_Ck80NoOvl>(p, st.counters, grid_sms, l.pdl, out_mode, stream);
                    return launch_fp8_dyn128_pair<Tp8Fp8W13_Dyn128, Tp8Fp8W2_Dyn128_Ck40NoOvl>(p, st.counters, grid_sms, l.pdl, out_mode, stream);
                }
                if (ck == 80) return launch_fp8_dyn128_pair<Tp8Fp8W13_Dyn128, Tp8Fp8W2_Dyn128_Ck80>(p, st.counters, grid_sms, l.pdl, out_mode, stream);
                return launch_fp8_dyn128_pair<Tp8Fp8W13_Dyn128, Tp8Fp8W2_Dyn128_Ck40>(p, st.counters, grid_sms, l.pdl, out_mode, stream);
            }
            return launch_fp8_pair<Tp8Fp8W13_128, Tp8Fp8W2_128>(p, st.counters, grid_sms, l.pdl, out_mode, stream);
        }
        return launch_fp8_pair<Tp8Fp8W13_160, Tp8Fp8W2_160>(p, st.counters, grid_sms, l.pdl, out_mode, stream);
    }

    // BF16 fallback path
    if (!x_already_prepped && l.in.rows > 0) {
        ++st.act_buf_gen;
        if (capturing) {
            st.graph_captured_act_write = true;
        }
        cudaLaunchAttribute at[1];
        at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at[0].val.programmaticStreamSerializationAllowed = l.pdl ? 1 : 0;
        cudaLaunchConfig_t cfgu{};
        cfgu.gridDim = dim3(static_cast<unsigned>(std::min((l.in.rows + 1) / 2, std::max(sms * 2, 256))));
        cfgu.blockDim = dim3(640);
        cfgu.stream = stream;
        cfgu.attrs = at;
        cfgu.numAttrs = 1;
        cudaError_t err = cudaLaunchKernelEx(&cfgu, unzip_x_bf16_only_kernel, l.in.x_bf16, st.x_unzip, l.in.rows);
        if (err != cudaSuccess) return static_cast<int>(err);
    }

    ht::HighTBf16Params p{};
    p.x_bf16 = st.x_unzip;
    p.w13 = pk->w13;
    p.w2 = pk->w2;
    p.h_bf16 = st.h_bf16;
    p.slots = slots_ptr;
    p.expert_count = l.routing.expert_count;
    p.expert_offset = l.routing.expert_offset;
    p.sorted_slot = l.routing.sorted_slot;
    p.active_experts = l.routing.active_experts;
    p.num_active = l.routing.num_active;
    p.topk_weight = l.routing.topk_weight;
    p.rows = l.in.rows;
    p.top_k = (l.kind == moe_c::LayerKind::main) ? 6 : 3;
    p.experts = (l.kind == moe_c::LayerKind::main) ? 384 : 128;

    if (tp_size == 4) {
        if (bm == 64) return launch_bf16_pair<Tp4W13_64, Tp4W2_64>(p, st.counters, grid_sms, l.pdl, bf16_slots, stream);
        if (bm == 80) return launch_bf16_pair<Tp4W13_80, Tp4W2_80>(p, st.counters, grid_sms, l.pdl, bf16_slots, stream);
        if (bm == 128) return launch_bf16_pair<Tp4W13_128, Tp4W2_128>(p, st.counters, grid_sms, l.pdl, bf16_slots, stream);
        return launch_bf16_pair<Tp4W13_160, Tp4W2_160>(p, st.counters, grid_sms, l.pdl, bf16_slots, stream);
    }
    if (bm == 64) return launch_bf16_pair<Tp8W13_64, Tp8W2_64>(p, st.counters, grid_sms, l.pdl, bf16_slots, stream);
    if (bm == 80) return launch_bf16_pair<Tp8W13_80, Tp8W2_80>(p, st.counters, grid_sms, l.pdl, bf16_slots, stream);
    if (bm == 128) return launch_bf16_pair<Tp8W13_128, Tp8W2_128>(p, st.counters, grid_sms, l.pdl, bf16_slots, stream);
    return launch_bf16_pair<Tp8W13_160, Tp8W2_160>(p, st.counters, grid_sms, l.pdl, bf16_slots, stream);
}

}  // namespace keel_deepseek_v41
