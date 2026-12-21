// SM90a Hopper CUDA kernels for Zero-Bubble Engram Execution:
// 1. engram_dequant_fp8_e8m0_to_bf16_fast: zero-division warp-per-head FP8+UE8M0 -> BF16
//    (handles C=24, head_dim=256 natively with 1 warp/head, 100% coalesced uint4 writes).
// 2. engram_wait_and_dequant_pinned: CUDA-Graph-safe Layer-0 hiding wait (1-thread
//    ld.acquire.sys.global.u32 poll + nanosleep) + zero-copy PCIe/C2C pinned dequant.
// 3. engram_wkv_fp8_gemv: streaming-load (ld.global.cs) W8A16 FP8 GEMV with persistent
//    `max_ctas` throttling to eliminate L2 eviction & TP rank skew during overlap.

#include "attn_proj/attn_proj_common.cuh"
#include "attn_proj/attn_proj_qgmma_skinny.cuh"
#include "attn_proj/attn_proj_qgmma_ws.cuh"
#include "engram/engram_ops.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <torch/library.h>
#include <torch/types.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace keel_deepseek_v41 {
namespace {

using namespace keel_deepseek_v41::attn_proj;

__device__ __forceinline__ float engram_decode_e8m0(std::uint8_t s) {
    return (s == 0u || s == 255u) ? 0.0f : __uint_as_float(static_cast<std::uint32_t>(s) << 23);
}

__device__ __forceinline__ std::uint32_t engram_dequant_fp8x2_to_bf16x2(
    std::uint16_t fp8x2, float scale) {
    const float2 f2 = cvt_e4m3x2_to_f32x2(fp8x2);
    const __nv_bfloat162 bf2 = __floats2bfloat162_rn(f2.x * scale, f2.y * scale);
    return *reinterpret_cast<const std::uint32_t*>(&bf2);
}

__device__ __forceinline__ uint2 ld_global_cv_u2(const void* addr) {
    uint2 v;
    asm volatile("ld.global.cv.v2.u32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(addr)
                 : "memory");
    return v;
}

__device__ __forceinline__ std::uint32_t ld_global_cv_u32(const void* addr) {
    std::uint32_t v;
    asm volatile("ld.global.cv.u32 %0, [%1];"
                 : "=r"(v)
                 : "l"(addr)
                 : "memory");
    return v;
}

__device__ __forceinline__ std::uint16_t ld_global_cv_u16(const void* addr) {
    std::uint16_t v;
    asm volatile("ld.global.cv.u16 %0, [%1];"
                 : "=h"(v)
                 : "l"(addr)
                 : "memory");
    return v;
}

__device__ __forceinline__ std::uint8_t ld_global_cv_u8(const void* addr) {
    std::uint32_t v;
    asm volatile("ld.global.cv.u8 %0, [%1];"
                 : "=r"(v)
                 : "l"(addr)
                 : "memory");
    return static_cast<std::uint8_t>(v);
}

__device__ __forceinline__ float engram_load_warp_e8m0_scale_coherent(
    const std::uint8_t* head_ptr, int lane, int group) {
    // Load all 8 UE8M0 scale bytes in one 64-bit load by lane 0 and
    // broadcast across the warp, reducing per-thread uncached scale loads 32x.
    std::uint32_t s_lo = 0u;
    std::uint32_t s_hi = 0u;
    if (lane == 0) {
        const uint2 s8 = ld_global_cv_u2(head_ptr + 256);
        s_lo = s8.x;
        s_hi = s8.y;
    }
    s_lo = __shfl_sync(0xffffffffu, s_lo, 0);
    s_hi = __shfl_sync(0xffffffffu, s_hi, 0);
    const std::uint32_t word = (group < 4) ? s_lo : s_hi;
    const std::uint8_t sb = static_cast<std::uint8_t>((word >> ((group & 3) * 8)) & 0xffu);
    return engram_decode_e8m0(sb);
}

// Coherent vs read-only-cache 8-byte FP8 load + dequant to 16-byte BF16x8 uint4.
// When COHERENT_HOST is true (zero-copy reads from CPU pinned memory modified by host
// threads), we MUST use ld.global.cv so GPU L1/L2 never serves stale cached host lines.
// ALIGN_BYTES is guaranteed alignment of `src_fp8` (8, 4, or 2):
//   - head_dim=256 => bph=264 (divisible by 8) => ALIGN_BYTES=8 uses ld.global.cv.v2.u32
//   - head_dim=128 => bph=132 (divisible by 4, NOT 8) => ALIGN_BYTES=4 uses 2x u32 loads
template <bool COHERENT_HOST, int ALIGN_BYTES>
__device__ __forceinline__ uint4 engram_dequant_8_elems(
    const std::uint8_t* __restrict__ src_fp8, float scale) {
    std::uint16_t p0, p1, p2, p3;
    if constexpr (ALIGN_BYTES >= 8) {
        std::uint32_t w0, w1;
        if constexpr (COHERENT_HOST) {
            const uint2 v = ld_global_cv_u2(src_fp8);
            w0 = v.x;
            w1 = v.y;
        } else {
            const uint2 v = __ldg(reinterpret_cast<const uint2*>(src_fp8));
            w0 = v.x;
            w1 = v.y;
        }
        p0 = static_cast<std::uint16_t>(w0);
        p1 = static_cast<std::uint16_t>(w0 >> 16);
        p2 = static_cast<std::uint16_t>(w1);
        p3 = static_cast<std::uint16_t>(w1 >> 16);
    } else if constexpr (ALIGN_BYTES >= 4) {
        std::uint32_t w0, w1;
        if constexpr (COHERENT_HOST) {
            w0 = ld_global_cv_u32(src_fp8);
            w1 = ld_global_cv_u32(src_fp8 + 4);
        } else {
            w0 = __ldg(reinterpret_cast<const std::uint32_t*>(src_fp8));
            w1 = __ldg(reinterpret_cast<const std::uint32_t*>(src_fp8 + 4));
        }
        p0 = static_cast<std::uint16_t>(w0);
        p1 = static_cast<std::uint16_t>(w0 >> 16);
        p2 = static_cast<std::uint16_t>(w1);
        p3 = static_cast<std::uint16_t>(w1 >> 16);
    } else {
        const auto* u16 = reinterpret_cast<const std::uint16_t*>(src_fp8);
        if constexpr (COHERENT_HOST) {
            p0 = ld_global_cv_u16(u16);
            p1 = ld_global_cv_u16(u16 + 1);
            p2 = ld_global_cv_u16(u16 + 2);
            p3 = ld_global_cv_u16(u16 + 3);
        } else {
            p0 = __ldg(u16);
            p1 = __ldg(u16 + 1);
            p2 = __ldg(u16 + 2);
            p3 = __ldg(u16 + 3);
        }
    }
    return make_uint4(
        engram_dequant_fp8x2_to_bf16x2(p0, scale),
        engram_dequant_fp8x2_to_bf16x2(p1, scale),
        engram_dequant_fp8x2_to_bf16x2(p2, scale),
        engram_dequant_fp8x2_to_bf16x2(p3, scale));
}

template <bool COHERENT_HOST>
__device__ __forceinline__ std::uint8_t load_u8(const std::uint8_t* ptr) {
    if constexpr (COHERENT_HOST) {
        return ld_global_cv_u8(ptr);
    } else {
        return __ldg(ptr);
    }
}

// ---------------------------------------------------------------------------
// 1. Zero-Division Warp-Per-Head Dequant Kernel (head_dim == 256, any C)
// ---------------------------------------------------------------------------
// Grid: dim3(T_out, L_eff, 1), Block: 256 threads (8 warps).
// 1 warp (32 lanes) = 1 exact head of 256 FP8 elems (32 * 8 = 256).
// For DeepSeek V4.1 (C=24, head_dim=256): each warp processes 3 heads, 0 divisions!

template <bool COHERENT_HOST, bool HAS_INDICES, bool IDX_I64>
__global__ void __launch_bounds__(256) engram_dequant_hd256_kernel(
    const std::uint8_t* __restrict__ packed,
    const void* __restrict__ row_indices,
    std::uint16_t* __restrict__ out,
    int64_t layer_src_offset,
    int64_t T_in,
    int64_t T_copy,
    int64_t T_out,
    int C) {
    constexpr int kHeadDim = 256;
    constexpr int kBph = 264;       // 256 FP8 + 8 UE8M0 (divisible by 8!)
    constexpr int kChunksPerHead = 32;  // 256 / 8

    const int64_t t_out = static_cast<int64_t>(blockIdx.x);
    const int64_t l = static_cast<int64_t>(blockIdx.y);
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;  // 0..7 (4 lanes * 8 elems = 32 elems per scale)

    uint4* out_row =
        reinterpret_cast<uint4*>(out) + (l * T_out + t_out) * (static_cast<int64_t>(C) * kChunksPerHead);

    if (t_out >= T_copy) {
        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
        for (int c = warp_id; c < C; c += 8) {
            out_row[c * kChunksPerHead + lane] = zero4;
        }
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
            const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
            for (int c = warp_id; c < C; c += 8) {
                out_row[c * kChunksPerHead + lane] = zero4;
            }
            return;
        }
    }

    const std::uint8_t* src_row =
        packed + ((l + layer_src_offset) * T_in + src_t) * (static_cast<int64_t>(C) * kBph);

    for (int c = warp_id; c < C; c += 8) {
        const std::uint8_t* head_ptr = src_row + static_cast<int64_t>(c) * kBph;
        const float scale = engram_decode_e8m0(load_u8<COHERENT_HOST>(head_ptr + kHeadDim + group));
        out_row[c * kChunksPerHead + lane] =
            engram_dequant_8_elems<COHERENT_HOST, 8>(head_ptr + lane * 8, scale);
    }
}

// Generic zero-64-bit-div 2D-grid fallback for arbitrary head_dim % 32 == 0.
template <bool COHERENT_HOST, int ALIGN_BYTES, bool HAS_INDICES, bool IDX_I64>
__global__ void __launch_bounds__(256) engram_dequant_generic_kernel(
    const std::uint8_t* __restrict__ packed,
    const void* __restrict__ row_indices,
    std::uint16_t* __restrict__ out,
    int64_t layer_src_offset,
    int64_t T_in,
    int64_t T_copy,
    int64_t T_out,
    int C,
    int head_dim,
    int bph) {
    const int chunks_per_head = head_dim >> 3;
    const int chunks_per_row = C * chunks_per_head;
    const int64_t t_out = static_cast<int64_t>(blockIdx.x);
    const int64_t l = static_cast<int64_t>(blockIdx.y);

    uint4* out_row =
        reinterpret_cast<uint4*>(out) + (l * T_out + t_out) * static_cast<int64_t>(chunks_per_row);

    if (t_out >= T_copy) {
        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
        for (int idx = threadIdx.x; idx < chunks_per_row; idx += 256) {
            out_row[idx] = zero4;
        }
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
            const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
            for (int idx = threadIdx.x; idx < chunks_per_row; idx += 256) {
                out_row[idx] = zero4;
            }
            return;
        }
    }

    const std::uint8_t* src_row =
        packed + ((l + layer_src_offset) * T_in + src_t) * (static_cast<int64_t>(C) * bph);
    for (int idx = threadIdx.x; idx < chunks_per_row; idx += 256) {
        const int c = idx / chunks_per_head;
        const int sub = idx - c * chunks_per_head;
        const int group = sub >> 2;
        const std::uint8_t* head_ptr = src_row + static_cast<int64_t>(c) * bph;
        const float scale = engram_decode_e8m0(load_u8<COHERENT_HOST>(head_ptr + head_dim + group));
        out_row[idx] = engram_dequant_8_elems<COHERENT_HOST, ALIGN_BYTES>(head_ptr + sub * 8, scale);
    }
}

// ---------------------------------------------------------------------------
// 2. CUDA-Graph-Safe Layer-0 Hiding Wait + Zero-Copy Pinned Dequant Kernels
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// 2b. Single-CTA FusedSpec Engram Zero-Copy GPU -> CPU Handoff Publisher
// ---------------------------------------------------------------------------

constexpr std::int32_t kFusedGatherFlagDependentPos = 1 << 4;

__global__ void __launch_bounds__(32) publish_fused_engram_handoff_kernel(
    const std::int32_t* __restrict__ req_slot_ids,
    const std::int32_t* __restrict__ device_req_count,
    const std::int32_t* __restrict__ anchors,
    const std::int32_t* __restrict__ draft_tokens,
    std::int64_t draft_stride,
    const std::int32_t* __restrict__ ws_engram_lookback,
    std::int32_t lookback_depth,
    const std::int32_t* __restrict__ resolved_pos,
    const std::uint32_t* __restrict__ target_seq_ptr,
    FusedEngramHandoff* __restrict__ handoff_slab,
    std::int32_t num_slots,
    std::int32_t req_cap,
    std::int32_t max_seqs,
    std::int32_t vw,
    std::int32_t vocab_size,
    bool anchors_by_slot,
    bool drafts_by_slot,
    const std::int32_t* __restrict__ gather_flags_ptr,
    const std::int32_t* __restrict__ ws_draft_ve,
    std::int32_t* __restrict__ out_num_active_ptr) {
    const int lane = static_cast<int>(threadIdx.x);

    std::uint32_t seq = 0u;
    if (lane == 0) {
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                     : "=r"(seq)
                     : "l"(target_seq_ptr)
                     : "memory");
    }
    seq = __shfl_sync(0xffffffffu, seq, 0);
    if (seq == 0u) return;

    std::int32_t active_reqs = 0;
    if (lane == 0) {
        active_reqs = *device_req_count;
    }
    active_reqs = __shfl_sync(0xffffffffu, active_reqs, 0);
    if (active_reqs < 0) active_reqs = 0;
    if (active_reqs > req_cap) active_reqs = req_cap;
    if (active_reqs > kFusedEngramMaxReqs) active_reqs = kFusedEngramMaxReqs;

    const std::uint32_t slot_idx = seq % static_cast<std::uint32_t>(num_slots);
    FusedEngramHandoff* dst = handoff_slab + slot_idx;

    const bool dep_pos =
        (gather_flags_ptr != nullptr) &&
        (ws_draft_ve != nullptr) &&
        ((*gather_flags_ptr & kFusedGatherFlagDependentPos) != 0);

    if (lane == 0) {
        dst->num_reqs = active_reqs;
        dst->vw = vw;
        if (out_num_active_ptr != nullptr) {
            *out_num_active_ptr = active_reqs * vw;
        }
    }

    if (lane < active_reqs) {
        const std::int32_t slot = req_slot_ids[lane];
        const bool valid_slot = (slot >= 0 && slot < max_seqs);

        std::int32_t anchor = 0;
        if (anchors_by_slot) {
            anchor = valid_slot ? anchors[slot] : 0;
        } else {
            anchor = anchors[lane];
        }
        if (anchor < 0) anchor = 0;
        if (vocab_size > 0 && anchor >= vocab_size) anchor = vocab_size - 1;
        dst->tokens[lane * vw + 0] = anchor;

        const std::int32_t k_steps = vw - 1;
        const std::int32_t* d_row = nullptr;
        if (drafts_by_slot) {
            if (valid_slot) {
                d_row = draft_tokens + static_cast<std::int64_t>(slot) * draft_stride;
            }
        } else {
            d_row = draft_tokens + static_cast<std::int64_t>(lane) * draft_stride;
        }
        for (std::int32_t k = 0; k < k_steps; ++k) {
            std::int32_t dtok = (d_row != nullptr && k < draft_stride) ? d_row[k] : 0;
            if (dtok < 0) dtok = 0;
            if (vocab_size > 0 && dtok >= vocab_size) dtok = vocab_size - 1;
            dst->tokens[lane * vw + 1 + k] = dtok;
        }

        const std::int32_t pos0 = (dep_pos && valid_slot) ? ws_draft_ve[slot] : resolved_pos[lane];
        dst->positions[lane] = pos0;

        // Compact ws.engram_lookback[slot, 0..D-1] (chronological) into reverse-age order
        // [pos-1, pos-2, pos-3] expected by Record272Store::prepare_tokens_meta.
        std::int32_t rev[kFusedEngramLookbackDepth] = {-1, -1, -1};
        if (valid_slot && lookback_depth > 0) {
            const std::int32_t* src_lb =
                ws_engram_lookback + static_cast<std::int64_t>(slot) * lookback_depth;
            std::int32_t valid[kFusedEngramLookbackDepth];
            std::int32_t vcnt = 0;
            const std::int32_t eff_d =
                (lookback_depth < kFusedEngramLookbackDepth) ? lookback_depth : kFusedEngramLookbackDepth;
            for (std::int32_t i = 0; i < eff_d; ++i) {
                const std::int32_t tok = src_lb[i];
                if (tok >= 0) {
                    valid[vcnt++] = tok;
                }
            }
            for (std::int32_t j = 0; j < vcnt; ++j) {
                rev[j] = valid[vcnt - 1 - j];
            }
        }
        dst->lookback[lane * kFusedEngramLookbackDepth + 0] = rev[0];
        dst->lookback[lane * kFusedEngramLookbackDepth + 1] = rev[1];
        dst->lookback[lane * kFusedEngramLookbackDepth + 2] = rev[2];
    }

    // Flush every lane's pinned-memory payload writes to system scope before lane 0
    // publishes `dst->seq` with a system-scope release store.
    __threadfence_system();
    __syncwarp();
    if (lane == 0) {
        asm volatile("st.release.sys.global.u32 [%0], %1;"
                     :: "l"(&dst->seq), "r"(seq)
                     : "memory");
    }
}

// Single-CTA zero-event Record272 token assembly directly into host-mapped pinned memory.
__global__ void __launch_bounds__(256) gather_rec272_tokens_to_pinned_kernel(
    const std::int32_t* __restrict__ first_tokens,
    const std::int32_t* __restrict__ draft_tokens_ws,
    std::int64_t draft_stride,
    std::int32_t max_seqs,
    const std::int32_t* __restrict__ req_slot_ids,
    std::int32_t* __restrict__ out_tokens,
    std::int64_t out_row_stride,
    void* __restrict__ ready_seq_ptr,
    bool ready_is_i64,
    std::int64_t seq,
    std::int32_t num_reqs,
    std::int32_t vw) {
    const std::int32_t total = num_reqs * vw;
    for (std::int32_t idx = static_cast<std::int32_t>(threadIdx.x); idx < total; idx += 256) {
        const std::int32_t b = idx / vw;
        const std::int32_t col = idx - b * vw;
        std::int32_t tok = 0;
        if (col == 0) {
            tok = first_tokens[b];
        } else {
            const std::int32_t slot = req_slot_ids[b];
            if (slot >= 0 && slot < max_seqs) {
                tok = draft_tokens_ws[static_cast<std::int64_t>(slot) * draft_stride + (col - 1)];
            }
        }
        out_tokens[static_cast<std::int64_t>(b) * out_row_stride + col] = tok;
    }
    if (ready_seq_ptr != nullptr) {
        __syncthreads();
        __threadfence_system();
        if (threadIdx.x == 0) {
            if (ready_is_i64) {
                const std::uint64_t val = static_cast<std::uint64_t>(seq);
                asm volatile("st.release.sys.global.u64 [%0], %1;"
                             :: "l"(ready_seq_ptr), "l"(val)
                             : "memory");
            } else {
                const std::uint32_t val = static_cast<std::uint32_t>(seq);
                asm volatile("st.release.sys.global.u32 [%0], %1;"
                             :: "l"(ready_seq_ptr), "r"(val)
                             : "memory");
            }
        }
    }
}

// Single-CTA mixed host+draft & ragged Record272 token assembly directly into
// host-mapped pinned memory. Caller pre-fills host rows and column-0 anchor tokens
// in `out_tokens_pin`; this kernel fills draft tail tokens (`col = 1..row_len-1`)
// for rows where `row_is_draft[b] != 0`.
__global__ void __launch_bounds__(256) gather_rec272_tokens_mixed_to_pinned_kernel(
    const std::int32_t* __restrict__ draft_tokens_ws,
    std::int64_t draft_stride,
    std::int32_t max_seqs,
    const std::int32_t* __restrict__ req_slot_ids,
    const std::uint8_t* __restrict__ row_is_draft,
    const std::int32_t* __restrict__ qstarts,
    std::int32_t* __restrict__ out_tokens,
    std::int64_t out_numel,
    void* __restrict__ ready_seq_ptr,
    bool ready_is_i64,
    std::int64_t seq,
    std::int32_t num_reqs,
    std::int32_t max_qlen,
    std::int32_t draft_cols) {
    if (draft_cols > 0 && num_reqs > 0) {
        const std::int32_t total = num_reqs * draft_cols;
        const std::int32_t stride = static_cast<std::int32_t>(blockDim.x);
        for (std::int32_t idx = static_cast<std::int32_t>(threadIdx.x); idx < total; idx += stride) {
            const std::int32_t b = idx / draft_cols;
            const std::int32_t k = idx - b * draft_cols;
            if (ld_global_cv_u8(row_is_draft + b) == 0u) {
                continue;
            }
            std::int64_t dst_idx = 0;
            if (qstarts != nullptr) {
                const std::int64_t r0 =
                    static_cast<std::int64_t>(static_cast<std::int32_t>(ld_global_cv_u32(qstarts + b)));
                const std::int64_t r1 =
                    static_cast<std::int64_t>(static_cast<std::int32_t>(ld_global_cv_u32(qstarts + b + 1)));
                if (static_cast<std::int64_t>(k + 1) >= (r1 - r0)) {
                    continue;
                }
                dst_idx = r0 + static_cast<std::int64_t>(k + 1);
            } else {
                dst_idx = static_cast<std::int64_t>(b) * static_cast<std::int64_t>(max_qlen) +
                          static_cast<std::int64_t>(k + 1);
            }
            if (dst_idx < 0 || dst_idx >= out_numel) {
                continue;
            }
            const std::int32_t slot = req_slot_ids[b];
            std::int32_t tok = 0;
            if (slot >= 0 && slot < max_seqs) {
                tok = draft_tokens_ws[static_cast<std::int64_t>(slot) * draft_stride + k];
            }
            out_tokens[dst_idx] = tok;
        }
    }
    if (ready_seq_ptr != nullptr) {
        __syncthreads();
        __threadfence_system();
        if (threadIdx.x == 0) {
            if (ready_is_i64) {
                const std::uint64_t val = static_cast<std::uint64_t>(seq);
                asm volatile("st.release.sys.global.u64 [%0], %1;"
                             :: "l"(ready_seq_ptr), "l"(val)
                             : "memory");
            } else {
                const std::uint32_t val = static_cast<std::uint32_t>(seq);
                asm volatile("st.release.sys.global.u32 [%0], %1;"
                             :: "l"(ready_seq_ptr), "r"(val)
                             : "memory");
            }
        }
    }
}

__device__ __forceinline__ std::uint64_t read_globaltimer_ns() {
    std::uint64_t t = 0ull;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

static std::uint64_t read_engram_gpu_wait_timeout_ns() {
    constexpr std::int64_t kDefaultCpuTimeoutMs = 30000;
    constexpr std::int64_t kDefaultGpuMarginMs = 15000;
    constexpr std::int64_t kMinDefaultGpuTimeoutMs = 45000;
    const char* gpu_env = std::getenv("KEEL_DEEPSEEK_V41_ENGRAM_GPU_WAIT_TIMEOUT_MS");
    if (gpu_env && gpu_env[0]) {
        const std::int64_t ms = std::strtoll(gpu_env, nullptr, 10);
        if (ms > 0) {
            return static_cast<std::uint64_t>(ms) * 1000000ull;
        }
    }
    std::int64_t cpu_ms = kDefaultCpuTimeoutMs;
    const char* cpu_env = std::getenv("KEEL_DEEPSEEK_V41_FUSED_ENGRAM_TIMEOUT_MS");
    if (cpu_env && cpu_env[0]) {
        const std::int64_t parsed = std::strtoll(cpu_env, nullptr, 10);
        if (parsed > 0) {
            cpu_ms = parsed;
        }
    }
    const std::int64_t gpu_ms = std::max(kMinDefaultGpuTimeoutMs, cpu_ms + kDefaultGpuMarginMs);
    return static_cast<std::uint64_t>(gpu_ms) * 1000000ull;
}

__global__ void __launch_bounds__(32) engram_wait_host_flag_kernel(
    const std::uint32_t* __restrict__ ready_flag_ptr,
    const std::uint32_t* __restrict__ target_seq_ptr,
    std::uint64_t timeout_ns) {
    if (threadIdx.x != 0) return;
    std::uint32_t target = 0u;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                 : "=r"(target)
                 : "l"(target_seq_ptr)
                 : "memory");
    target &= kEngramReadyFlagSeqMask;
    if (target == 0u) return;

    std::uint64_t start_ns = 0ull;
    std::uint32_t spin_iters = 0u;
    while (true) {
        std::uint32_t raw = 0u;
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                     : "=r"(raw)
                     : "l"(ready_flag_ptr)
                     : "memory");
        const std::uint32_t seq = raw & kEngramReadyFlagSeqMask;
        const std::uint32_t delta = (seq - target) & kEngramReadyFlagSeqMask;
        if (seq != 0u && delta < 0x40000000u) {
            break;
        }
        if (timeout_ns > 0ull) {
            if (spin_iters == 0u) {
                start_ns = read_globaltimer_ns();
            } else if ((spin_iters & 1023u) == 0u) {
                if (read_globaltimer_ns() - start_ns >= timeout_ns) {
                    break;
                }
            }
            ++spin_iters;
        }
        __nanosleep(64);
    }
}

__global__ void __launch_bounds__(256) engram_dequant_pinned_dynamic_hd256_kernel(
    const std::uint8_t* __restrict__ packed_pin,
    const std::uint8_t* __restrict__ mask_pin,
    const std::uint32_t* __restrict__ ready_flag_ptr,
    const std::uint32_t* __restrict__ target_seq_ptr,
    const std::int32_t* __restrict__ num_active_ptr,
    std::uint16_t* __restrict__ out_rows,
    std::uint8_t* __restrict__ out_mask,
    const std::int32_t* __restrict__ row_map,
    const std::int32_t* __restrict__ gather_flags_ptr,
    int64_t layer_src_offset,
    int64_t T_cap,
    int64_t mask_pin_len,
    int64_t bucket_rows,
    int C) {
    constexpr int kBph = 264;
    constexpr int kChunksPerHead = 32;
    constexpr std::int32_t kAdaptiveVerifyFlag = 1 << 5;

    __shared__ int s_ready_ok;
    __shared__ std::int32_t s_n_active;
    if (threadIdx.x == 0) {
        std::uint32_t target = 0u;
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                     : "=r"(target)
                     : "l"(target_seq_ptr)
                     : "memory");
        target &= kEngramReadyFlagSeqMask;
        int ok = 1;
        if (target != 0u) {
            std::uint32_t raw_flag = 0u;
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                         : "=r"(raw_flag)
                         : "l"(ready_flag_ptr)
                         : "memory");
            const std::uint32_t flag_seq = raw_flag & kEngramReadyFlagSeqMask;
            const bool flag_err = (raw_flag & kEngramReadyFlagErrorBit) != 0u;
            ok = (!flag_err && flag_seq == target) ? 1 : 0;
        }
        s_ready_ok = ok;
        std::int32_t na = 0;
        asm volatile("ld.acquire.sys.global.s32 %0, [%1];"
                     : "=r"(na)
                     : "l"(num_active_ptr)
                     : "memory");
        if (na < 0) na = 0;
        if (na > static_cast<std::int32_t>(T_cap)) na = static_cast<std::int32_t>(T_cap);
        s_n_active = na;
    }
    __syncthreads();
    const bool ready_ok = (s_ready_ok != 0);

    const int64_t t_out = static_cast<int64_t>(blockIdx.x);
    int32_t n_active = s_n_active;
    const bool use_row_map =
        (row_map != nullptr) &&
        (gather_flags_ptr == nullptr || ((*gather_flags_ptr & kAdaptiveVerifyFlag) != 0));
    if (!use_row_map && n_active > static_cast<int32_t>(bucket_rows)) {
        n_active = static_cast<int32_t>(bucket_rows);
    }
    const int64_t t_src = use_row_map ? static_cast<int64_t>(row_map[t_out]) : t_out;
    const bool row_valid = ready_ok && (t_src >= 0 && t_src < static_cast<int64_t>(n_active));

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;

    if (threadIdx.x == 0 && out_mask != nullptr) {
        if (row_valid && mask_pin != nullptr && t_src < mask_pin_len) {
            out_mask[t_out] = (ld_global_cv_u8(mask_pin + t_src) != 0u) ? 1u : 0u;
        } else {
            out_mask[t_out] = 0u;
        }
    }

    uint4* out_row =
        reinterpret_cast<uint4*>(out_rows) + t_out * (static_cast<int64_t>(C) * kChunksPerHead);

    if (!row_valid) {
        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
        for (int c = warp_id; c < C; c += 8) {
            out_row[c * kChunksPerHead + lane] = zero4;
        }
        return;
    }

    const std::uint8_t* src_row =
        packed_pin + (layer_src_offset * T_cap + t_src) * (static_cast<int64_t>(C) * kBph);
    for (int c = warp_id; c < C; c += 8) {
        const std::uint8_t* head_ptr = src_row + static_cast<int64_t>(c) * kBph;
        const float scale = engram_load_warp_e8m0_scale_coherent(head_ptr, lane, group);
        out_row[c * kChunksPerHead + lane] =
            engram_dequant_8_elems<true, 8>(head_ptr + lane * 8, scale);
    }
}

// Fused strided pinned Record272 dequant + mask copy + pad-row zeroing in ONE kernel launch.
// Reads directly from `[L_pin, T_cap, C, 264]` pinned staging into `[L_dst, bucket_rows, C*256]`.
template <bool COHERENT_ROWS>
__global__ void __launch_bounds__(256) engram_dequant_strided_and_mask_hd256_kernel(
    const std::uint8_t* __restrict__ packed_pin,
    const std::uint8_t* __restrict__ mask_pin,
    std::uint16_t* __restrict__ out_rows,
    std::uint8_t* __restrict__ out_mask,
    int64_t T_cap,
    int64_t n_rows,
    int64_t bucket_rows,
    int C) {
    constexpr int kHeadDim = 256;
    constexpr int kBph = 264;
    constexpr int kChunksPerHead = 32;

    const int64_t t_out = static_cast<int64_t>(blockIdx.x);
    const int64_t l = static_cast<int64_t>(blockIdx.y);
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;

    if (l == 0 && threadIdx.x == 0 && out_mask != nullptr) {
        if (t_out < n_rows && mask_pin != nullptr) {
            out_mask[t_out] = (ld_global_cv_u8(mask_pin + t_out) != 0u) ? 1u : 0u;
        } else {
            out_mask[t_out] = 0u;
        }
    }

    uint4* out_row =
        reinterpret_cast<uint4*>(out_rows) + (l * bucket_rows + t_out) * (static_cast<int64_t>(C) * kChunksPerHead);

    if (t_out >= n_rows) {
        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
        for (int c = warp_id; c < C; c += 8) {
            out_row[c * kChunksPerHead + lane] = zero4;
        }
        return;
    }

    const std::uint8_t* src_row =
        packed_pin + (l * T_cap + t_out) * (static_cast<int64_t>(C) * kBph);
    for (int c = warp_id; c < C; c += 8) {
        const std::uint8_t* head_ptr = src_row + static_cast<int64_t>(c) * kBph;
        const float scale = COHERENT_ROWS
            ? engram_load_warp_e8m0_scale_coherent(head_ptr, lane, group)
            : engram_decode_e8m0(load_u8<false>(head_ptr + kHeadDim + group));
        out_row[c * kChunksPerHead + lane] =
            engram_dequant_8_elems<COHERENT_ROWS, 8>(head_ptr + lane * 8, scale);
    }
}

// Fused static staging dequant + mask copy + pad-row zeroing in ONE kernel launch.
// `packed` is `[L_eff, n_rows, C, bph]` (either pinned host when COHERENT_ROWS=true,
// or GPU device scratch when COHERENT_ROWS=false). `mask_pin` is always pinned host
// (<= 1 KB, read via ld.global.cv by thread 0 of blockIdx.y == 0).
template <bool COHERENT_ROWS>
__global__ void __launch_bounds__(256) engram_dequant_and_mask_hd256_kernel(
    const std::uint8_t* __restrict__ packed,
    const std::uint8_t* __restrict__ mask_pin,
    std::uint16_t* __restrict__ out_rows,
    std::uint8_t* __restrict__ out_mask,
    int64_t n_rows,
    int64_t bucket_rows,
    int C) {
    constexpr int kHeadDim = 256;
    constexpr int kBph = 264;
    constexpr int kChunksPerHead = 32;

    const int64_t t_out = static_cast<int64_t>(blockIdx.x);
    const int64_t l = static_cast<int64_t>(blockIdx.y);
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;

    if (l == 0 && threadIdx.x == 0 && out_mask != nullptr) {
        if (t_out < n_rows && mask_pin != nullptr) {
            out_mask[t_out] = (ld_global_cv_u8(mask_pin + t_out) != 0u) ? 1u : 0u;
        } else {
            out_mask[t_out] = 0u;
        }
    }

    uint4* out_row =
        reinterpret_cast<uint4*>(out_rows) + (l * bucket_rows + t_out) * (static_cast<int64_t>(C) * kChunksPerHead);

    if (t_out >= n_rows) {
        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
        for (int c = warp_id; c < C; c += 8) {
            out_row[c * kChunksPerHead + lane] = zero4;
        }
        return;
    }

    const std::uint8_t* src_row =
        packed + (l * n_rows + t_out) * (static_cast<int64_t>(C) * kBph);
    for (int c = warp_id; c < C; c += 8) {
        const std::uint8_t* head_ptr = src_row + static_cast<int64_t>(c) * kBph;
        const float scale = engram_decode_e8m0(load_u8<COHERENT_ROWS>(head_ptr + kHeadDim + group));
        out_row[c * kChunksPerHead + lane] =
            engram_dequant_8_elems<COHERENT_ROWS, 8>(head_ptr + lane * 8, scale);
    }
}

template <bool COHERENT_ROWS, int ALIGN_BYTES>
__global__ void __launch_bounds__(256) engram_dequant_and_mask_generic_kernel(
    const std::uint8_t* __restrict__ packed,
    const std::uint8_t* __restrict__ mask_pin,
    std::uint16_t* __restrict__ out_rows,
    std::uint8_t* __restrict__ out_mask,
    int64_t n_rows,
    int64_t bucket_rows,
    int C,
    int head_dim,
    int bph) {
    const int chunks_per_head = head_dim >> 3;
    const int chunks_per_row = C * chunks_per_head;
    const int64_t t_out = static_cast<int64_t>(blockIdx.x);
    const int64_t l = static_cast<int64_t>(blockIdx.y);

    if (l == 0 && threadIdx.x == 0 && out_mask != nullptr) {
        if (t_out < n_rows && mask_pin != nullptr) {
            out_mask[t_out] = (ld_global_cv_u8(mask_pin + t_out) != 0u) ? 1u : 0u;
        } else {
            out_mask[t_out] = 0u;
        }
    }

    uint4* out_row =
        reinterpret_cast<uint4*>(out_rows) + (l * bucket_rows + t_out) * static_cast<int64_t>(chunks_per_row);

    if (t_out >= n_rows) {
        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
        for (int idx = threadIdx.x; idx < chunks_per_row; idx += 256) {
            out_row[idx] = zero4;
        }
        return;
    }

    const std::uint8_t* src_row =
        packed + (l * n_rows + t_out) * (static_cast<int64_t>(C) * bph);
    for (int idx = threadIdx.x; idx < chunks_per_row; idx += 256) {
        const int c = idx / chunks_per_head;
        const int sub = idx - c * chunks_per_head;
        const int group = sub >> 2;
        const std::uint8_t* head_ptr = src_row + static_cast<int64_t>(c) * bph;
        const float scale = engram_decode_e8m0(load_u8<COHERENT_ROWS>(head_ptr + head_dim + group));
        out_row[idx] = engram_dequant_8_elems<COHERENT_ROWS, ALIGN_BYTES>(head_ptr + sub * 8, scale);
    }
}

// ---------------------------------------------------------------------------
// 3. Dedicated SM90a Streaming-Load W8A16 FP8 GEMV for Engram `wkv`
// ---------------------------------------------------------------------------
// Uses ld.global.cs (cache-streaming bypass) for the 157 MB FP8 weight matrix so
// side-stream Engram `wkv` NEVER evicts Layer 0 / Layers 2..13 L2 cache lines!
// Supports persistent CTA cap (`max_ctas`) for low-contention background overlap.

__device__ __forceinline__ uint4 engram_ld_global_cs_u4(const void* addr) {
    uint4 v;
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(addr));
    return v;
}

template <int T_MAX, bool IS_E8M0>
__global__ void __launch_bounds__(256) engram_wkv_fp8_gemv_kernel(
    const std::uint16_t* __restrict__ x_ptr,
    const std::uint8_t* __restrict__ w_ptr,
    ScaleDesc scale_desc,
    std::uint16_t* __restrict__ out_ptr,
    int T,
    int N,
    int K,
    int t_base,
    int total_n_tiles) {
    constexpr int kWarps = 8;
    constexpr int kRowsPerWarp = 2;
    constexpr int kBN = kWarps * kRowsPerWarp;  // 16 rows/CTA

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int row_in_warp = lane_id >> 4;  // 0..1
    const int lane_in_row = lane_id & 15;  // 0..15
    const int local_n = warp_id * kRowsPerWarp + row_in_warp;

    const int t_rem = T - t_base;
    const int t_eff = (t_rem < T_MAX) ? t_rem : T_MAX;
    const int k_steps = K >> 8;  // K / 256
    const std::uint16_t* x_tbase =
        x_ptr + static_cast<int64_t>(t_base) * K + lane_in_row * 16;

    for (int n_tile = static_cast<int>(blockIdx.x); n_tile < total_n_tiles;
         n_tile += static_cast<int>(gridDim.x)) {
        const int row = n_tile * kBN + local_n;
        const std::uint8_t* w_base =
            w_ptr + static_cast<int64_t>(row) * K + lane_in_row * 16;

        uint4 w_cur = engram_ld_global_cs_u4(w_base);
        float ws_cur = load_weight_scale<IS_E8M0>(scale_desc, row, lane_in_row * 16);

        float acc[T_MAX];
#pragma unroll
        for (int t = 0; t < T_MAX; ++t) {
            acc[t] = 0.0f;
        }

#pragma unroll 2
        for (int step = 0; step < k_steps; ++step) {
            const int k_off = step << 8;

            uint4 w_nxt;
            float ws_nxt = 0.0f;
            if (step + 1 < k_steps) {
                const int next_off = (step + 1) << 8;
                w_nxt = engram_ld_global_cs_u4(w_base + next_off);
                ws_nxt = load_weight_scale<IS_E8M0>(scale_desc, row, next_off + lane_in_row * 16);
            }

            const float2 f0 = cvt_e4m3x2_to_f32x2(static_cast<std::uint16_t>(w_cur.x));
            const float2 f1 = cvt_e4m3x2_to_f32x2(static_cast<std::uint16_t>(w_cur.x >> 16));
            const float2 f2 = cvt_e4m3x2_to_f32x2(static_cast<std::uint16_t>(w_cur.y));
            const float2 f3 = cvt_e4m3x2_to_f32x2(static_cast<std::uint16_t>(w_cur.y >> 16));
            const float2 f4 = cvt_e4m3x2_to_f32x2(static_cast<std::uint16_t>(w_cur.z));
            const float2 f5 = cvt_e4m3x2_to_f32x2(static_cast<std::uint16_t>(w_cur.z >> 16));
            const float2 f6 = cvt_e4m3x2_to_f32x2(static_cast<std::uint16_t>(w_cur.w));
            const float2 f7 = cvt_e4m3x2_to_f32x2(static_cast<std::uint16_t>(w_cur.w >> 16));

#pragma unroll
            for (int t = 0; t < T_MAX; ++t) {
                if (t < t_eff) {
                    const std::uint16_t* xr = x_tbase + static_cast<int64_t>(t) * K + k_off;
                    const uint4 x_lo = __ldg(reinterpret_cast<const uint4*>(xr));
                    const uint4 x_hi = __ldg(reinterpret_cast<const uint4*>(xr + 8));

                    float d0 = f0.x * bf16_low_to_f32(x_lo.x);
                    float d1 = f0.y * bf16_high_to_f32(x_lo.x);
                    float d2 = f1.x * bf16_low_to_f32(x_lo.y);
                    float d3 = f1.y * bf16_high_to_f32(x_lo.y);
                    d0 = fmaf(f2.x, bf16_low_to_f32(x_lo.z), d0);
                    d1 = fmaf(f2.y, bf16_high_to_f32(x_lo.z), d1);
                    d2 = fmaf(f3.x, bf16_low_to_f32(x_lo.w), d2);
                    d3 = fmaf(f3.y, bf16_high_to_f32(x_lo.w), d3);
                    d0 = fmaf(f4.x, bf16_low_to_f32(x_hi.x), d0);
                    d1 = fmaf(f4.y, bf16_high_to_f32(x_hi.x), d1);
                    d2 = fmaf(f5.x, bf16_low_to_f32(x_hi.y), d2);
                    d3 = fmaf(f5.y, bf16_high_to_f32(x_hi.y), d3);
                    d0 = fmaf(f6.x, bf16_low_to_f32(x_hi.z), d0);
                    d1 = fmaf(f6.y, bf16_high_to_f32(x_hi.z), d1);
                    d2 = fmaf(f7.x, bf16_low_to_f32(x_hi.w), d2);
                    d3 = fmaf(f7.y, bf16_high_to_f32(x_hi.w), d3);
                    acc[t] = fmaf((d0 + d1) + (d2 + d3), ws_cur, acc[t]);
                }
            }
            w_cur = w_nxt;
            ws_cur = ws_nxt;
        }

#pragma unroll
        for (int t = 0; t < T_MAX; ++t) {
            if (t < t_eff) {
                float v = acc[t];
                v += __shfl_xor_sync(0xffffffffu, v, 8);
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 2);
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                if (lane_in_row == 0) {
                    out_ptr[static_cast<int64_t>(t_base + t) * N + row] = f32_to_bf16_bits(v);
                }
            }
        }
    }
}

static const void* resolve_device_accessible_ptr(const at::Tensor& t, bool& is_pinned_host) {
    if (t.is_cuda()) {
        is_pinned_host = false;
        return t.data_ptr();
    }
    is_pinned_host = true;
    void* dev_ptr = nullptr;
    cudaError_t err = cudaHostGetDevicePointer(&dev_ptr, t.data_ptr(), 0);
    if (err != cudaSuccess || dev_ptr == nullptr) {
        (void)cudaGetLastError();
        TORCH_CHECK(
            false,
            "engram: CPU tensor must be CUDA pinned/mapped memory (cudaHostGetDevicePointer failed: ",
            cudaGetErrorString(err), ")");
    }
    return dev_ptr;
}

static const void* resolve_pinned_host_ptr(
    const at::Tensor& t, const char* op, const char* name) {
    TORCH_CHECK(
        t.device().is_cpu(),
        op, ": ", name, " must be a CPU pinned tensor");
    void* dev_ptr = nullptr;
    cudaError_t err = cudaHostGetDevicePointer(&dev_ptr, t.data_ptr(), 0);
    if (err != cudaSuccess || dev_ptr == nullptr) {
        (void)cudaGetLastError();
        TORCH_CHECK(
            false,
            op, ": ", name,
            " must be CUDA pinned/mapped memory (cudaHostGetDevicePointer failed: ",
            cudaGetErrorString(err), ")");
    }
    return dev_ptr;
}

static const void* resolve_same_device_or_pinned_ptr(
    const at::Tensor& t, int expected_device, const char* op, const char* name) {
    if (t.is_cuda()) {
        TORCH_CHECK(
            t.get_device() == expected_device,
            op, ": ", name, " must be on CUDA device ", expected_device,
            " (got device ", t.get_device(), ")");
        return t.data_ptr();
    }
    return resolve_pinned_host_ptr(t, op, name);
}

static inline void check_ptr_aligned(
    const void* ptr, std::size_t align, const char* op, const char* name) {
    TORCH_CHECK(
        (reinterpret_cast<std::uintptr_t>(ptr) & (align - 1u)) == 0u,
        op, ": ", name, " pointer must be ", align, "-byte aligned");
}

static inline bool byte_ranges_overlap(
    const void* a, std::size_t a_bytes, const void* b, std::size_t b_bytes) {
    if (a == nullptr || b == nullptr || a_bytes == 0u || b_bytes == 0u) {
        return false;
    }
    const auto a0 = reinterpret_cast<std::uintptr_t>(a);
    const auto b0 = reinterpret_cast<std::uintptr_t>(b);
    return (a0 < b0 + b_bytes) && (b0 < a0 + a_bytes);
}

}  // namespace

// ---------------------------------------------------------------------------
// Public C++ entrypoints
// ---------------------------------------------------------------------------

at::Tensor engram_dequant_fp8_e8m0_to_bf16_fast(
    const at::Tensor& packed,
    std::int64_t head_dim,
    const c10::optional<at::Tensor>& row_indices,
    const c10::optional<at::Tensor>& out,
    std::int64_t pad_rows,
    std::int64_t layer_idx) {
    TORCH_CHECK(packed.scalar_type() == at::kByte,
                "engram_dequant_fp8_e8m0_to_bf16_fast: packed must be uint8");
    TORCH_CHECK(head_dim > 0 && (head_dim % 32 == 0),
                "engram_dequant_fp8_e8m0_to_bf16_fast: head_dim must be positive multiple of 32");
    TORCH_CHECK(packed.dim() == 4,
                "engram_dequant_fp8_e8m0_to_bf16_fast: packed must be 4D [L, T, C, bph]");

    const int64_t bph = head_dim + head_dim / 32;
    TORCH_CHECK(packed.size(-1) == bph,
                "engram_dequant_fp8_e8m0_to_bf16_fast: packed last dim mismatch");

    at::Tensor packed_c = packed.contiguous();
    bool packed_is_pinned = false;
    const auto* packed_ptr =
        static_cast<const std::uint8_t*>(resolve_device_accessible_ptr(packed_c, packed_is_pinned));

    const bool has_indices = row_indices.has_value() && row_indices->defined();
    const bool has_out = out.has_value() && out->defined();
    const bool single_layer = (layer_idx >= 0);

    const int64_t L = packed_c.size(0);
    const int64_t T_in = packed_c.size(1);
    const int64_t C = packed_c.size(2);
    if (single_layer) {
        TORCH_CHECK(layer_idx < L, "engram_dequant_fp8_e8m0_to_bf16_fast: layer_idx >= L");
    }

    int device = -1;
    if (packed_c.is_cuda()) {
        device = packed_c.get_device();
    } else if (has_out && out->is_cuda()) {
        device = out->get_device();
    } else {
        device = at::cuda::current_device();
    }
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device)).stream();

    at::Tensor idx_c;
    bool idx_is_i64 = false;
    int64_t T_active = T_in;
    if (has_indices) {
        idx_c = row_indices->contiguous();
        TORCH_CHECK(idx_c.is_cuda() && idx_c.dim() == 1,
                    "engram_dequant_fp8_e8m0_to_bf16_fast: row_indices must be 1D CUDA tensor");
        TORCH_CHECK(idx_c.scalar_type() == at::kInt || idx_c.scalar_type() == at::kLong,
                    "engram_dequant_fp8_e8m0_to_bf16_fast: row_indices must be int32 or int64");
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
                    "engram_dequant_fp8_e8m0_to_bf16_fast: out must be contiguous CUDA bfloat16");
        if (single_layer && dst.dim() == 2) {
            TORCH_CHECK(dst.size(1) == C * head_dim, "out.size(1) mismatch");
            T_out = dst.size(0);
            dst_ptr = reinterpret_cast<std::uint16_t*>(dst.data_ptr());
        } else {
            TORCH_CHECK(dst.dim() == 3 || dst.dim() == 4, "out must be 2D/3D/4D");
            if (dst.dim() == 3) {
                TORCH_CHECK(dst.size(2) == C * head_dim, "out.size(2) mismatch");
            } else {
                TORCH_CHECK(dst.size(2) == C && dst.size(3) == head_dim, "out shape mismatch");
            }
            T_out = dst.size(1);
            if (single_layer) {
                const int64_t dst_slot = (dst.size(0) > layer_idx) ? layer_idx : 0;
                dst_ptr = reinterpret_cast<std::uint16_t*>(dst.data_ptr()) +
                          dst_slot * T_out * C * head_dim;
            } else {
                L_eff = std::min(L, dst.size(0));
                dst_ptr = reinterpret_cast<std::uint16_t*>(dst.data_ptr());
            }
        }
        T_copy = (pad_rows > 0)
                     ? std::max<int64_t>(0, std::min(T_active, T_out - pad_rows))
                     : std::min(T_active, T_out);
    } else {
        auto opts = at::TensorOptions().dtype(at::kBFloat16).device(at::kCUDA, device);
        dst = at::empty({L_eff, T_out, C, head_dim}, opts);
        dst_ptr = reinterpret_cast<std::uint16_t*>(dst.data_ptr());
    }

    if (L_eff == 0 || T_out == 0 || C == 0) return dst;

    const void* idx_ptr = has_indices ? idx_c.data_ptr() : nullptr;
    const dim3 grid(static_cast<unsigned>(T_out), static_cast<unsigned>(L_eff), 1u);

    const std::uintptr_t base_addr = reinterpret_cast<std::uintptr_t>(packed_ptr);
    auto dispatch = [&](auto coh_tag, auto hi_tag, auto i64_tag) {
        constexpr bool COH = decltype(coh_tag)::value;
        constexpr bool HI = decltype(hi_tag)::value;
        constexpr bool I64 = decltype(i64_tag)::value;
        if (head_dim == 256 && (base_addr & 7u) == 0u) {
            engram_dequant_hd256_kernel<COH, HI, I64><<<grid, 256, 0, stream>>>(
                packed_ptr, idx_ptr, dst_ptr, layer_src_offset, T_in, T_copy, T_out, static_cast<int>(C));
        } else if ((bph & 7) == 0 && (base_addr & 7u) == 0u) {
            engram_dequant_generic_kernel<COH, 8, HI, I64><<<grid, 256, 0, stream>>>(
                packed_ptr, idx_ptr, dst_ptr, layer_src_offset, T_in, T_copy, T_out,
                static_cast<int>(C), static_cast<int>(head_dim), static_cast<int>(bph));
        } else if ((bph & 3) == 0 && (base_addr & 3u) == 0u) {
            engram_dequant_generic_kernel<COH, 4, HI, I64><<<grid, 256, 0, stream>>>(
                packed_ptr, idx_ptr, dst_ptr, layer_src_offset, T_in, T_copy, T_out,
                static_cast<int>(C), static_cast<int>(head_dim), static_cast<int>(bph));
        } else {
            engram_dequant_generic_kernel<COH, 2, HI, I64><<<grid, 256, 0, stream>>>(
                packed_ptr, idx_ptr, dst_ptr, layer_src_offset, T_in, T_copy, T_out,
                static_cast<int>(C), static_cast<int>(head_dim), static_cast<int>(bph));
        }
    };

    if (packed_is_pinned) {
        if (!has_indices) dispatch(std::true_type{}, std::false_type{}, std::false_type{});
        else if (!idx_is_i64) dispatch(std::true_type{}, std::true_type{}, std::false_type{});
        else dispatch(std::true_type{}, std::true_type{}, std::true_type{});
    } else {
        if (!has_indices) dispatch(std::false_type{}, std::false_type{}, std::false_type{});
        else if (!idx_is_i64) dispatch(std::false_type{}, std::true_type{}, std::false_type{});
        else dispatch(std::false_type{}, std::true_type{}, std::true_type{});
    }
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "engram_dequant_fp8_e8m0_to_bf16_fast launch failed");
    return dst;
}

void engram_publish_fused_handoff(
    const at::Tensor& req_slot_ids,
    const at::Tensor& device_req_count,
    const at::Tensor& anchors,
    const at::Tensor& draft_tokens,
    const at::Tensor& ws_engram_lookback,
    const at::Tensor& resolved_pos,
    const at::Tensor& target_seq_dev,
    const at::Tensor& handoff_slab_pin,
    std::int64_t verify_width,
    std::int64_t num_slots,
    std::int64_t vocab_size,
    bool anchors_by_slot,
    bool drafts_by_slot,
    const c10::optional<at::Tensor>& gather_flags,
    const c10::optional<at::Tensor>& ws_draft_ve,
    const c10::optional<at::Tensor>& out_num_active_dev) {
    TORCH_CHECK(verify_width >= 2 && verify_width <= kFusedEngramMaxVw,
                "engram_publish_fused_handoff: verify_width must be in [2, ", kFusedEngramMaxVw,
                "], got ", verify_width);
    TORCH_CHECK(num_slots >= 1 && num_slots <= INT32_MAX,
                "engram_publish_fused_handoff: num_slots must be in [1, INT32_MAX]");
    TORCH_CHECK(vocab_size >= 0 && vocab_size <= INT32_MAX,
                "engram_publish_fused_handoff: vocab_size must be in [0, INT32_MAX]");
    TORCH_CHECK(req_slot_ids.is_cuda() && req_slot_ids.is_contiguous() &&
                    req_slot_ids.scalar_type() == at::kInt && req_slot_ids.dim() == 1,
                "engram_publish_fused_handoff: req_slot_ids must be 1D CUDA int32");
    TORCH_CHECK(device_req_count.is_cuda() && device_req_count.is_contiguous() &&
                    device_req_count.scalar_type() == at::kInt && device_req_count.numel() >= 1,
                "engram_publish_fused_handoff: device_req_count must be CUDA int32 [>=1]");
    TORCH_CHECK(anchors.is_cuda() && anchors.is_contiguous() &&
                    anchors.scalar_type() == at::kInt && anchors.dim() == 1,
                "engram_publish_fused_handoff: anchors must be 1D CUDA int32");
    TORCH_CHECK(draft_tokens.is_cuda() && draft_tokens.is_contiguous() &&
                    draft_tokens.scalar_type() == at::kInt && draft_tokens.dim() == 2,
                "engram_publish_fused_handoff: draft_tokens must be 2D CUDA int32");
    TORCH_CHECK(ws_engram_lookback.is_cuda() && ws_engram_lookback.is_contiguous() &&
                    ws_engram_lookback.scalar_type() == at::kInt && ws_engram_lookback.dim() == 2,
                "engram_publish_fused_handoff: ws_engram_lookback must be 2D CUDA int32");
    TORCH_CHECK(resolved_pos.is_cuda() && resolved_pos.is_contiguous() &&
                    resolved_pos.scalar_type() == at::kInt && resolved_pos.dim() == 1,
                "engram_publish_fused_handoff: resolved_pos must be 1D CUDA int32");
    TORCH_CHECK(target_seq_dev.is_contiguous() &&
                    (target_seq_dev.scalar_type() == at::kInt ||
                     target_seq_dev.scalar_type() == at::kUInt32) &&
                    target_seq_dev.numel() >= 1,
                "engram_publish_fused_handoff: target_seq_dev must be contiguous int32/uint32 [>=1]");
    TORCH_CHECK(handoff_slab_pin.device().is_cpu() && handoff_slab_pin.is_contiguous() &&
                    handoff_slab_pin.scalar_type() == at::kByte &&
                    handoff_slab_pin.numel() >= num_slots * kFusedEngramSlotBytes,
                "engram_publish_fused_handoff: handoff_slab_pin must be contiguous pinned CPU uint8 "
                "of >= num_slots * ", kFusedEngramSlotBytes, " bytes");

    const std::int64_t req_cap = req_slot_ids.size(0);
    const std::int64_t max_seqs = ws_engram_lookback.size(0);
    const std::int64_t lookback_depth = ws_engram_lookback.size(1);
    TORCH_CHECK(req_cap <= INT32_MAX && max_seqs <= INT32_MAX,
                "engram_publish_fused_handoff: req_cap/max_seqs exceed INT32_MAX");
    TORCH_CHECK(lookback_depth == kFusedEngramLookbackDepth,
                "engram_publish_fused_handoff: ws_engram_lookback.size(1) must be ",
                kFusedEngramLookbackDepth, ", got ", lookback_depth);
    TORCH_CHECK(resolved_pos.size(0) >= req_cap,
                "engram_publish_fused_handoff: resolved_pos length < req_cap");
    if (anchors_by_slot) {
        TORCH_CHECK(anchors.size(0) >= max_seqs,
                    "engram_publish_fused_handoff: slot-indexed anchors length < max_seqs");
    } else {
        TORCH_CHECK(anchors.size(0) >= req_cap,
                    "engram_publish_fused_handoff: anchors length < req_cap");
    }
    if (drafts_by_slot) {
        TORCH_CHECK(draft_tokens.size(0) >= max_seqs,
                    "engram_publish_fused_handoff: slot-indexed draft_tokens rows < max_seqs");
    } else {
        TORCH_CHECK(draft_tokens.size(0) >= req_cap,
                    "engram_publish_fused_handoff: draft_tokens rows < req_cap");
    }
    TORCH_CHECK(draft_tokens.size(1) >= verify_width - 1,
                "engram_publish_fused_handoff: draft_tokens stride < verify_width - 1");

    const int device = req_slot_ids.get_device();
    TORCH_CHECK(device_req_count.get_device() == device && anchors.get_device() == device &&
                    draft_tokens.get_device() == device &&
                    ws_engram_lookback.get_device() == device &&
                    resolved_pos.get_device() == device,
                "engram_publish_fused_handoff: all CUDA input tensors must be on the same device");
    TORCH_CHECK(target_seq_dev.is_cuda() ? (target_seq_dev.get_device() == device)
                                         : target_seq_dev.device().is_cpu(),
                "engram_publish_fused_handoff: target_seq_dev must be on the same CUDA device or pinned CPU");
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device)).stream();

    bool dummy_pin = false;
    const auto* target_ptr =
        static_cast<const std::uint32_t*>(resolve_device_accessible_ptr(target_seq_dev, dummy_pin));
    const void* slab_dev_ptr = resolve_device_accessible_ptr(handoff_slab_pin, dummy_pin);
    TORCH_CHECK((reinterpret_cast<std::uintptr_t>(slab_dev_ptr) & 63u) == 0u,
                "engram_publish_fused_handoff: handoff_slab_pin must be 64-byte aligned");

    const std::int32_t* gflags_ptr = nullptr;
    if (gather_flags.has_value() && gather_flags->defined()) {
        TORCH_CHECK(gather_flags->is_cuda() && gather_flags->is_contiguous() &&
                        gather_flags->scalar_type() == at::kInt &&
                        gather_flags->get_device() == device && gather_flags->numel() >= 1,
                    "engram_publish_fused_handoff: invalid gather_flags");
        gflags_ptr = gather_flags->data_ptr<std::int32_t>();
    }
    const std::int32_t* draft_ve_ptr = nullptr;
    if (ws_draft_ve.has_value() && ws_draft_ve->defined()) {
        TORCH_CHECK(ws_draft_ve->is_cuda() && ws_draft_ve->is_contiguous() &&
                        ws_draft_ve->scalar_type() == at::kInt &&
                        ws_draft_ve->dim() == 1 &&
                        ws_draft_ve->get_device() == device && ws_draft_ve->numel() >= max_seqs,
                    "engram_publish_fused_handoff: ws_draft_ve must be 1D CUDA int32 [>=max_seqs]");
        draft_ve_ptr = ws_draft_ve->data_ptr<std::int32_t>();
    }
    std::int32_t* out_nact_ptr = nullptr;
    if (out_num_active_dev.has_value() && out_num_active_dev->defined()) {
        TORCH_CHECK(out_num_active_dev->is_contiguous() &&
                        out_num_active_dev->scalar_type() == at::kInt &&
                        out_num_active_dev->numel() >= 1 &&
                        (out_num_active_dev->is_cuda() ? (out_num_active_dev->get_device() == device)
                                                       : out_num_active_dev->device().is_cpu()),
                    "engram_publish_fused_handoff: invalid out_num_active_dev");
        out_nact_ptr = const_cast<std::int32_t*>(static_cast<const std::int32_t*>(
            resolve_device_accessible_ptr(*out_num_active_dev, dummy_pin)));
    }

    publish_fused_engram_handoff_kernel<<<1, 32, 0, stream>>>(
        req_slot_ids.data_ptr<std::int32_t>(),
        device_req_count.data_ptr<std::int32_t>(),
        anchors.data_ptr<std::int32_t>(),
        draft_tokens.data_ptr<std::int32_t>(),
        draft_tokens.size(1),
        ws_engram_lookback.data_ptr<std::int32_t>(),
        static_cast<std::int32_t>(lookback_depth),
        resolved_pos.data_ptr<std::int32_t>(),
        target_ptr,
        const_cast<FusedEngramHandoff*>(static_cast<const FusedEngramHandoff*>(slab_dev_ptr)),
        static_cast<std::int32_t>(num_slots),
        static_cast<std::int32_t>(req_cap),
        static_cast<std::int32_t>(max_seqs),
        static_cast<std::int32_t>(verify_width),
        static_cast<std::int32_t>(vocab_size),
        anchors_by_slot,
        drafts_by_slot,
        gflags_ptr,
        draft_ve_ptr,
        out_nact_ptr);
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "engram_publish_fused_handoff launch failed");
}

void engram_gather_rec272_tokens_to_pinned(
    const at::Tensor& first_tokens_pin,
    const at::Tensor& draft_tokens_ws,
    const at::Tensor& req_slot_ids,
    const at::Tensor& out_tokens_pin,
    const c10::optional<at::Tensor>& ready_seq_pin,
    std::int64_t seq,
    std::int64_t num_reqs,
    std::int64_t spec_width,
    std::int64_t record_event_ptr) {
    TORCH_CHECK(draft_tokens_ws.is_cuda() && draft_tokens_ws.dim() == 2 &&
                    draft_tokens_ws.stride(1) == 1 &&
                    draft_tokens_ws.scalar_type() == at::kInt,
                "engram_gather_rec272_tokens_to_pinned: draft_tokens_ws must be row-major 2D CUDA int32");
    TORCH_CHECK(first_tokens_pin.dim() == 1 && first_tokens_pin.is_contiguous() &&
                    first_tokens_pin.scalar_type() == at::kInt,
                "engram_gather_rec272_tokens_to_pinned: first_tokens_pin must be 1D contiguous int32");
    TORCH_CHECK(req_slot_ids.dim() == 1 && req_slot_ids.is_contiguous() &&
                    req_slot_ids.scalar_type() == at::kInt,
                "engram_gather_rec272_tokens_to_pinned: req_slot_ids must be 1D contiguous int32");
    TORCH_CHECK((out_tokens_pin.dim() == 1 || out_tokens_pin.dim() == 2) &&
                    out_tokens_pin.stride(-1) == 1 &&
                    out_tokens_pin.scalar_type() == at::kInt,
                "engram_gather_rec272_tokens_to_pinned: out_tokens_pin must be 1D/2D row-major int32");

    const std::int64_t eff_reqs = (num_reqs >= 0) ? num_reqs : first_tokens_pin.size(0);
    std::int64_t eff_spec = spec_width;
    if (eff_spec < 0) {
        TORCH_CHECK(out_tokens_pin.dim() == 2 && out_tokens_pin.size(1) >= 1,
                    "engram_gather_rec272_tokens_to_pinned: spec_width must be >= 0 when out_tokens_pin is 1D");
        eff_spec = out_tokens_pin.size(1) - 1;
    }
    TORCH_CHECK(eff_reqs >= 0 && eff_spec >= 0 && eff_spec < INT32_MAX,
                "engram_gather_rec272_tokens_to_pinned: invalid request count or width");
    const std::int64_t vw = eff_spec + 1;
    // Leave room for the final signed loop increment in every CTA lane.
    TORCH_CHECK(eff_reqs <= (INT32_MAX - 255) / vw,
                "engram_gather_rec272_tokens_to_pinned: gather index overflow");

    const std::int64_t max_seqs = draft_tokens_ws.size(0);
    TORCH_CHECK(max_seqs <= INT32_MAX,
                "engram_gather_rec272_tokens_to_pinned: draft_tokens_ws.size(0) exceeds INT32_MAX");
    TORCH_CHECK(draft_tokens_ws.size(1) >= eff_spec,
                "engram_gather_rec272_tokens_to_pinned: draft_tokens_ws.size(1) < spec_width");
    TORCH_CHECK(first_tokens_pin.numel() >= eff_reqs,
                "engram_gather_rec272_tokens_to_pinned: first_tokens_pin length < num_reqs");
    TORCH_CHECK(req_slot_ids.numel() >= eff_reqs,
                "engram_gather_rec272_tokens_to_pinned: req_slot_ids length < num_reqs");

    std::int64_t out_row_stride = vw;
    if (out_tokens_pin.dim() == 2) {
        TORCH_CHECK(out_tokens_pin.size(0) >= eff_reqs && out_tokens_pin.size(1) >= vw,
                    "engram_gather_rec272_tokens_to_pinned: out_tokens_pin shape smaller than [num_reqs, vw]");
        out_row_stride = out_tokens_pin.stride(0);
        TORCH_CHECK(eff_reqs <= 1 || out_row_stride >= vw,
                    "engram_gather_rec272_tokens_to_pinned: overlapping output rows");
    } else {
        TORCH_CHECK(out_tokens_pin.numel() >= eff_reqs * vw,
                    "engram_gather_rec272_tokens_to_pinned: flat out_tokens_pin length < num_reqs * vw");
    }

    const int device = draft_tokens_ws.get_device();
    auto check_dev = [&](const at::Tensor& t, const char* name) {
        TORCH_CHECK(t.is_cuda() ? (t.get_device() == device) : t.device().is_cpu(),
                    "engram_gather_rec272_tokens_to_pinned: ", name,
                    " must be on the same CUDA device or pinned CPU");
    };
    check_dev(first_tokens_pin, "first_tokens_pin");
    check_dev(req_slot_ids, "req_slot_ids");
    check_dev(out_tokens_pin, "out_tokens_pin");

    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device)).stream();

    bool dummy_pin = false;
    const std::int32_t* first_ptr = nullptr;
    const std::int32_t* slots_ptr = nullptr;
    std::int32_t* out_ptr = nullptr;
    if (eff_reqs > 0) {
        first_ptr = static_cast<const std::int32_t*>(
            resolve_device_accessible_ptr(first_tokens_pin, dummy_pin));
        slots_ptr = static_cast<const std::int32_t*>(
            resolve_device_accessible_ptr(req_slot_ids, dummy_pin));
        out_ptr = const_cast<std::int32_t*>(static_cast<const std::int32_t*>(
            resolve_device_accessible_ptr(out_tokens_pin, dummy_pin)));
    }

    void* ready_ptr = nullptr;
    bool ready_is_i64 = true;
    if (ready_seq_pin.has_value() && ready_seq_pin->defined()) {
        const auto& rs = *ready_seq_pin;
        check_dev(rs, "ready_seq_pin");
        TORCH_CHECK(rs.is_contiguous() && rs.numel() >= 1,
                    "engram_gather_rec272_tokens_to_pinned: ready_seq_pin must be contiguous [>=1]");
        const auto st = rs.scalar_type();
        TORCH_CHECK(st == at::kLong || st == at::kInt || st == at::kUInt32,
                    "engram_gather_rec272_tokens_to_pinned: ready_seq_pin must be int64, int32, or uint32");
        ready_is_i64 = (st == at::kLong);
        if (!ready_is_i64) {
            if (st == at::kInt) {
                TORCH_CHECK(seq >= INT32_MIN && seq <= INT32_MAX,
                            "engram_gather_rec272_tokens_to_pinned: seq overflows int32 ready_seq_pin");
            } else {
                TORCH_CHECK(seq >= 0 && seq <= static_cast<std::int64_t>(UINT32_MAX),
                            "engram_gather_rec272_tokens_to_pinned: seq overflows uint32 ready_seq_pin");
            }
        }
        ready_ptr = const_cast<void*>(resolve_device_accessible_ptr(rs, dummy_pin));
    }

    if (record_event_ptr != 0) {
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        const cudaError_t cap_err = cudaStreamIsCapturing(stream, &cap_status);
        TORCH_CHECK(cap_err == cudaSuccess,
                    "engram_gather_rec272_tokens_to_pinned: cudaStreamIsCapturing failed: ",
                    cudaGetErrorString(cap_err));
        TORCH_CHECK(cap_status == cudaStreamCaptureStatusNone,
                    "engram_gather_rec272_tokens_to_pinned: non-zero record_event_ptr is not supported during CUDA graph capture");
    }

    auto record_done_event = [&]() {
        if (record_event_ptr != 0) {
            const cudaError_t ev_err = cudaEventRecord(
                reinterpret_cast<cudaEvent_t>(static_cast<std::uintptr_t>(record_event_ptr)), stream);
            if (ev_err != cudaSuccess) {
                (void)cudaStreamSynchronize(stream);
                (void)cudaGetLastError();
                TORCH_CHECK(false,
                            "engram_gather_rec272_tokens_to_pinned: cudaEventRecord failed: ",
                            cudaGetErrorString(ev_err));
            }
        }
    };

    if (eff_reqs == 0 && ready_ptr == nullptr) {
        record_done_event();
        return;
    }

    gather_rec272_tokens_to_pinned_kernel<<<1, 256, 0, stream>>>(
        first_ptr,
        draft_tokens_ws.data_ptr<std::int32_t>(),
        draft_tokens_ws.stride(0),
        static_cast<std::int32_t>(max_seqs),
        slots_ptr,
        out_ptr,
        out_row_stride,
        ready_ptr,
        ready_is_i64,
        seq,
        static_cast<std::int32_t>(eff_reqs),
        static_cast<std::int32_t>(vw));
    TORCH_CHECK(cudaGetLastError() == cudaSuccess,
                "engram_gather_rec272_tokens_to_pinned launch failed");
    record_done_event();
}

void engram_gather_rec272_tokens_mixed_to_pinned(
    const at::Tensor& draft_tokens_ws,
    const at::Tensor& req_slot_ids,
    const at::Tensor& row_is_draft_pin,
    const c10::optional<at::Tensor>& qstarts_pin,
    const at::Tensor& out_tokens_pin,
    const c10::optional<at::Tensor>& ready_seq_pin,
    std::int64_t seq,
    std::int64_t num_reqs,
    std::int64_t max_qlen,
    std::int64_t max_draft_cols) {
    constexpr const char* kOp = "engram_gather_rec272_tokens_mixed_to_pinned";
    TORCH_CHECK(draft_tokens_ws.is_cuda() && draft_tokens_ws.dim() == 2 &&
                    draft_tokens_ws.stride(1) == 1 &&
                    draft_tokens_ws.scalar_type() == at::kInt,
                kOp, ": draft_tokens_ws must be row-major 2D CUDA int32");
    TORCH_CHECK(req_slot_ids.dim() == 1 && req_slot_ids.is_contiguous() &&
                    req_slot_ids.scalar_type() == at::kInt,
                kOp, ": req_slot_ids must be 1D contiguous int32");
    TORCH_CHECK(row_is_draft_pin.device().is_cpu() &&
                    row_is_draft_pin.dim() == 1 && row_is_draft_pin.is_contiguous() &&
                    (row_is_draft_pin.scalar_type() == at::kByte || row_is_draft_pin.scalar_type() == at::kBool),
                kOp, ": row_is_draft_pin must be 1D contiguous CPU pinned uint8/bool");
    TORCH_CHECK(out_tokens_pin.device().is_cpu() &&
                    (out_tokens_pin.dim() == 1 || out_tokens_pin.dim() == 2) &&
                    out_tokens_pin.is_contiguous() &&
                    out_tokens_pin.scalar_type() == at::kInt,
                kOp, ": out_tokens_pin must be contiguous CPU pinned int32");

    const std::int64_t eff_reqs = (num_reqs >= 0) ? num_reqs : row_is_draft_pin.size(0);
    std::int64_t eff_qlen = max_qlen;
    if (eff_qlen < 0) {
        TORCH_CHECK(out_tokens_pin.dim() == 2 && out_tokens_pin.size(1) >= 1,
                    kOp, ": max_qlen must be >= 1 when out_tokens_pin is 1D");
        eff_qlen = out_tokens_pin.size(1);
    }
    TORCH_CHECK(eff_reqs >= 0 && eff_qlen >= 1 && eff_qlen <= INT32_MAX,
                kOp, ": invalid num_reqs or max_qlen");

    const std::int64_t max_seqs = draft_tokens_ws.size(0);
    TORCH_CHECK(max_seqs <= INT32_MAX,
                kOp, ": draft_tokens_ws.size(0) exceeds INT32_MAX");
    TORCH_CHECK(req_slot_ids.numel() >= eff_reqs,
                kOp, ": req_slot_ids length < num_reqs");
    TORCH_CHECK(row_is_draft_pin.numel() >= eff_reqs,
                kOp, ": row_is_draft_pin length < num_reqs");

    const int device = draft_tokens_ws.get_device();
    if (req_slot_ids.is_cuda()) {
        TORCH_CHECK(req_slot_ids.get_device() == device,
                    kOp, ": req_slot_ids device mismatch");
    }
    if (draft_tokens_ws.numel() > 0) {
        check_ptr_aligned(draft_tokens_ws.data_ptr(), 4u, kOp, "draft_tokens_ws");
    }

    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device)).stream();

    const auto* flags_host = static_cast<const std::uint8_t*>(row_is_draft_pin.data_ptr());
    std::int64_t actual_max_draft_cols = 0;
    const bool has_qstarts = qstarts_pin.has_value() && qstarts_pin->defined();
    if (has_qstarts) {
        TORCH_CHECK(qstarts_pin->device().is_cpu() &&
                        qstarts_pin->dim() == 1 && qstarts_pin->is_contiguous() &&
                        qstarts_pin->scalar_type() == at::kInt &&
                        qstarts_pin->numel() >= eff_reqs + 1,
                    kOp, ": qstarts_pin must be 1D contiguous CPU pinned int32[>=num_reqs+1]");
        check_ptr_aligned(qstarts_pin->data_ptr(), 4u, kOp, "qstarts_pin");
        const auto* q_host = qstarts_pin->data_ptr<std::int32_t>();
        TORCH_CHECK(q_host[0] == 0,
                    kOp, ": qstarts_pin[0] must be 0 (got ", q_host[0], ")");
        for (std::int64_t b = 0; b < eff_reqs; ++b) {
            const std::int64_t r0 = static_cast<std::int64_t>(q_host[b]);
            const std::int64_t r1 = static_cast<std::int64_t>(q_host[b + 1]);
            const std::int64_t seg = r1 - r0;
            TORCH_CHECK(seg >= 1 && seg <= eff_qlen,
                        kOp, ": qstarts_pin[", b + 1, "] - qstarts_pin[", b,
                        "] must be in [1, ", eff_qlen, "] (got ", seg, ")");
            if (flags_host[b] != 0u && seg - 1 > actual_max_draft_cols) {
                actual_max_draft_cols = seg - 1;
            }
        }
        const std::int64_t total_tokens = static_cast<std::int64_t>(q_host[eff_reqs]);
        TORCH_CHECK(total_tokens <= out_tokens_pin.numel(),
                    kOp, ": qstarts_pin[num_reqs] (", total_tokens,
                    ") exceeds out_tokens_pin.numel() (", out_tokens_pin.numel(), ")");
    } else {
        TORCH_CHECK(out_tokens_pin.numel() >= eff_reqs * eff_qlen,
                    kOp, ": out_tokens_pin smaller than num_reqs * max_qlen");
        for (std::int64_t b = 0; b < eff_reqs; ++b) {
            if (flags_host[b] != 0u) {
                actual_max_draft_cols = eff_qlen - 1;
                break;
            }
        }
    }

    std::int64_t draft_cols = actual_max_draft_cols;
    if (max_draft_cols >= 0) {
        TORCH_CHECK(max_draft_cols <= eff_qlen - 1,
                    kOp, ": max_draft_cols (", max_draft_cols,
                    ") exceeds max_qlen - 1 (", eff_qlen - 1, ")");
        TORCH_CHECK(max_draft_cols >= actual_max_draft_cols,
                    kOp, ": max_draft_cols (", max_draft_cols,
                    ") < actual neural draft columns (", actual_max_draft_cols, ")");
        draft_cols = max_draft_cols;
    }
    TORCH_CHECK(draft_cols == 0 || eff_reqs <= (INT32_MAX - 255) / draft_cols,
                kOp, ": gather index overflow");
    TORCH_CHECK(draft_tokens_ws.size(1) >= draft_cols,
                kOp, ": draft_tokens_ws.size(1) (", draft_tokens_ws.size(1),
                ") < max_draft_cols (", draft_cols, ")");

    void* ready_ptr = nullptr;
    bool ready_is_i64 = false;
    std::size_t ready_bytes = 0u;
    if (ready_seq_pin.has_value() && ready_seq_pin->defined()) {
        TORCH_CHECK(ready_seq_pin->device().is_cpu() &&
                        ready_seq_pin->is_contiguous() && ready_seq_pin->numel() >= 1 &&
                        (ready_seq_pin->scalar_type() == at::kInt ||
                         ready_seq_pin->scalar_type() == at::kLong ||
                         ready_seq_pin->scalar_type() == at::kUInt32 ||
                         ready_seq_pin->scalar_type() == at::kUInt64),
                    kOp, ": ready_seq_pin must be contiguous CPU pinned int32/uint32/int64/uint64");
        ready_is_i64 = (ready_seq_pin->scalar_type() == at::kLong ||
                        ready_seq_pin->scalar_type() == at::kUInt64);
        ready_bytes = ready_is_i64 ? 8u : 4u;
        ready_ptr = const_cast<void*>(resolve_pinned_host_ptr(*ready_seq_pin, kOp, "ready_seq_pin"));
        check_ptr_aligned(ready_ptr, ready_bytes, kOp, "ready_seq_pin");
    }

    // Validate host-memory byte-range disjointness BEFORE any early exit or ready publish.
    const std::size_t out_bytes =
        static_cast<std::size_t>(out_tokens_pin.numel()) * sizeof(std::int32_t);
    const std::size_t flags_bytes = static_cast<std::size_t>(row_is_draft_pin.numel());
    const std::size_t qstarts_bytes =
        has_qstarts ? static_cast<std::size_t>(qstarts_pin->numel()) * sizeof(std::int32_t) : 0u;
    const std::size_t slots_host_bytes =
        (!req_slot_ids.is_cuda())
            ? static_cast<std::size_t>(req_slot_ids.numel()) * sizeof(std::int32_t)
            : 0u;
    const void* out_host_ptr = (out_bytes > 0u) ? out_tokens_pin.data_ptr() : nullptr;
    const void* flags_host_ptr = (flags_bytes > 0u) ? row_is_draft_pin.data_ptr() : nullptr;
    const void* qstarts_host_ptr = (qstarts_bytes > 0u) ? qstarts_pin->data_ptr() : nullptr;
    const void* slots_host_ptr = (slots_host_bytes > 0u) ? req_slot_ids.data_ptr() : nullptr;
    const void* ready_host_ptr = (ready_ptr != nullptr) ? ready_seq_pin->data_ptr() : nullptr;

    TORCH_CHECK(
        !byte_ranges_overlap(out_host_ptr, out_bytes, flags_host_ptr, flags_bytes),
        kOp, ": out_tokens_pin overlaps row_is_draft_pin");
    TORCH_CHECK(
        !byte_ranges_overlap(out_host_ptr, out_bytes, qstarts_host_ptr, qstarts_bytes),
        kOp, ": out_tokens_pin overlaps qstarts_pin");
    TORCH_CHECK(
        !byte_ranges_overlap(out_host_ptr, out_bytes, slots_host_ptr, slots_host_bytes),
        kOp, ": out_tokens_pin overlaps req_slot_ids");
    TORCH_CHECK(
        !byte_ranges_overlap(out_host_ptr, out_bytes, ready_host_ptr, ready_bytes),
        kOp, ": out_tokens_pin overlaps ready_seq_pin");
    if (ready_ptr != nullptr) {
        TORCH_CHECK(
            !byte_ranges_overlap(ready_host_ptr, ready_bytes, flags_host_ptr, flags_bytes),
            kOp, ": ready_seq_pin overlaps row_is_draft_pin");
        TORCH_CHECK(
            !byte_ranges_overlap(ready_host_ptr, ready_bytes, qstarts_host_ptr, qstarts_bytes),
            kOp, ": ready_seq_pin overlaps qstarts_pin");
        TORCH_CHECK(
            !byte_ranges_overlap(ready_host_ptr, ready_bytes, slots_host_ptr, slots_host_bytes),
            kOp, ": ready_seq_pin overlaps req_slot_ids");
    }

    if (eff_reqs == 0 || draft_cols == 0) {
        // Still validate non-empty pinned inputs when provided, but skip 0-length tensors
        // that cannot be passed to cudaHostGetDevicePointer.
        if (has_qstarts) {
            (void)resolve_pinned_host_ptr(*qstarts_pin, kOp, "qstarts_pin");
        }
        if (ready_ptr == nullptr) {
            return;
        }
        gather_rec272_tokens_mixed_to_pinned_kernel<<<1, 32, 0, stream>>>(
            draft_tokens_ws.data_ptr<std::int32_t>(),
            draft_tokens_ws.stride(0),
            static_cast<std::int32_t>(max_seqs),
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            0,
            ready_ptr,
            ready_is_i64,
            seq,
            0,
            static_cast<std::int32_t>(eff_qlen),
            0);
        TORCH_CHECK(cudaGetLastError() == cudaSuccess, kOp, " launch failed");
        return;
    }

    const auto* slot_ptr = static_cast<const std::int32_t*>(
        resolve_same_device_or_pinned_ptr(req_slot_ids, device, kOp, "req_slot_ids"));
    check_ptr_aligned(slot_ptr, 4u, kOp, "req_slot_ids");
    const auto* is_draft_ptr = static_cast<const std::uint8_t*>(
        resolve_pinned_host_ptr(row_is_draft_pin, kOp, "row_is_draft_pin"));
    const std::int32_t* qstarts_ptr = nullptr;
    if (has_qstarts) {
        qstarts_ptr = static_cast<const std::int32_t*>(
            resolve_pinned_host_ptr(*qstarts_pin, kOp, "qstarts_pin"));
        check_ptr_aligned(qstarts_ptr, 4u, kOp, "qstarts_pin");
    }
    auto* out_ptr = const_cast<std::int32_t*>(static_cast<const std::int32_t*>(
        resolve_pinned_host_ptr(out_tokens_pin, kOp, "out_tokens_pin")));
    check_ptr_aligned(out_ptr, 4u, kOp, "out_tokens_pin");

    gather_rec272_tokens_mixed_to_pinned_kernel<<<1, 256, 0, stream>>>(
        draft_tokens_ws.data_ptr<std::int32_t>(),
        draft_tokens_ws.stride(0),
        static_cast<std::int32_t>(max_seqs),
        slot_ptr,
        is_draft_ptr,
        qstarts_ptr,
        out_ptr,
        out_tokens_pin.numel(),
        ready_ptr,
        ready_is_i64,
        seq,
        static_cast<std::int32_t>(eff_reqs),
        static_cast<std::int32_t>(eff_qlen),
        static_cast<std::int32_t>(draft_cols));
    TORCH_CHECK(cudaGetLastError() == cudaSuccess,
                kOp, " launch failed");
}

void engram_stage_record272_pinned_into_static(
    const at::Tensor& rows_pin,
    const c10::optional<at::Tensor>& mask_pin,
    const at::Tensor& static_rows,
    const c10::optional<at::Tensor>& static_mask,
    std::int64_t n_rows,
    std::int64_t head_dim) {
    constexpr const char* kOp = "engram_stage_record272_pinned_into_static";
    TORCH_CHECK(head_dim == 256, kOp, ": requires head_dim=256");
    TORCH_CHECK(rows_pin.device().is_cpu() && rows_pin.is_contiguous() &&
                    rows_pin.scalar_type() == at::kByte &&
                    rows_pin.dim() == 4 && rows_pin.size(3) == 264,
                kOp, ": rows_pin must be contiguous 4D CPU pinned uint8 [L, T_cap, C, 264]");
    TORCH_CHECK(static_rows.is_cuda() && static_rows.is_contiguous() &&
                    static_rows.dim() == 3 && static_rows.scalar_type() == at::kBFloat16,
                kOp, ": static_rows must be contiguous 3D CUDA bfloat16");

    const std::int64_t n_layers = static_rows.size(0);
    TORCH_CHECK(rows_pin.size(0) >= n_layers,
                kOp, ": rows_pin layers (", rows_pin.size(0),
                ") < static_rows layers (", n_layers, ")");
    const std::int64_t T_cap = rows_pin.size(1);
    const std::int64_t C = rows_pin.size(2);
    const std::int64_t bucket_rows = static_rows.size(1);
    TORCH_CHECK(static_rows.size(2) == C * head_dim,
                kOp, ": static_rows.size(2) != C * head_dim");
    TORCH_CHECK(n_rows >= 0 && n_rows <= bucket_rows && n_rows <= T_cap,
                kOp, ": n_rows (", n_rows, ") must be in [0, min(bucket_rows=",
                bucket_rows, ", T_cap=", T_cap, ")]");

    const int device = static_rows.get_device();
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device)).stream();

    const std::uint8_t* packed_ptr = nullptr;
    if (rows_pin.numel() > 0) {
        packed_ptr = static_cast<const std::uint8_t*>(
            resolve_pinned_host_ptr(rows_pin, kOp, "rows_pin"));
        if (n_rows > 0 && n_layers > 0 && C > 0) {
            check_ptr_aligned(packed_ptr, 8u, kOp, "rows_pin");
        }
    }

    const std::uint8_t* mask_pin_ptr = nullptr;
    if (mask_pin.has_value() && mask_pin->defined()) {
        TORCH_CHECK(mask_pin->device().is_cpu() && mask_pin->is_contiguous() &&
                        (mask_pin->scalar_type() == at::kBool || mask_pin->scalar_type() == at::kByte) &&
                        mask_pin->numel() >= n_rows,
                    kOp, ": invalid mask_pin");
        if (mask_pin->numel() > 0) {
            mask_pin_ptr = static_cast<const std::uint8_t*>(
                resolve_pinned_host_ptr(*mask_pin, kOp, "mask_pin"));
        }
    }

    std::uint8_t* out_mask_ptr = nullptr;
    if (static_mask.has_value() && static_mask->defined()) {
        TORCH_CHECK(static_mask->is_cuda() && static_mask->get_device() == device &&
                        static_mask->is_contiguous() &&
                        (static_mask->scalar_type() == at::kBool || static_mask->scalar_type() == at::kByte) &&
                        static_mask->numel() >= bucket_rows,
                    kOp, ": invalid static_mask");
        out_mask_ptr = static_cast<std::uint8_t*>(static_mask->data_ptr());
    }

    TORCH_CHECK(n_layers > 0 || out_mask_ptr == nullptr || static_mask->numel() == 0,
                kOp, ": static_rows has 0 layers with non-empty static_mask");
    if (n_layers <= 0 || bucket_rows <= 0) return;
    if (C > 0) {
        check_ptr_aligned(static_rows.data_ptr(), 16u, kOp, "static_rows");
    }
    if (out_mask_ptr != nullptr && C > 0) {
        TORCH_CHECK(
            !byte_ranges_overlap(
                static_rows.data_ptr(),
                static_cast<std::size_t>(static_rows.numel()) * sizeof(std::uint16_t),
                out_mask_ptr,
                static_cast<std::size_t>(bucket_rows)),
            kOp, ": static_mask overlaps static_rows");
    }

    const dim3 grid(static_cast<unsigned>(bucket_rows), static_cast<unsigned>(n_layers), 1u);
    engram_dequant_strided_and_mask_hd256_kernel<true><<<grid, 256, 0, stream>>>(
        packed_ptr,
        mask_pin_ptr,
        reinterpret_cast<std::uint16_t*>(static_rows.data_ptr()),
        out_mask_ptr,
        T_cap,
        n_rows,
        bucket_rows,
        static_cast<int>(C));
    TORCH_CHECK(cudaGetLastError() == cudaSuccess,
                kOp, " launch failed");
}

void engram_wait_and_dequant_pinned(
    const at::Tensor& packed_pin,
    const c10::optional<at::Tensor>& mask_pin,
    const at::Tensor& ready_flags_pin,
    const at::Tensor& target_seq_dev,
    const at::Tensor& num_active_dev,
    const at::Tensor& out_rows,
    const c10::optional<at::Tensor>& out_mask,
    std::int64_t head_dim,
    std::int64_t layer_idx,
    const c10::optional<at::Tensor>& row_map,
    const c10::optional<at::Tensor>& gather_flags) {
    constexpr const char* kOp = "engram_wait_and_dequant_pinned";
    TORCH_CHECK(head_dim == 256, kOp, ": requires head_dim=256");
    TORCH_CHECK(packed_pin.device().is_cpu() && packed_pin.is_contiguous() &&
                    packed_pin.scalar_type() == at::kByte && packed_pin.dim() == 4,
                kOp, ": packed_pin must be contiguous 4D CPU pinned uint8 [L, T_cap, C, 264]");
    TORCH_CHECK(packed_pin.size(3) == 264, kOp, ": packed_pin.size(3) must be 264");
    TORCH_CHECK(layer_idx >= 0 && layer_idx < packed_pin.size(0),
                kOp, ": layer_idx out of range");
    TORCH_CHECK(out_rows.is_cuda() && out_rows.is_contiguous() && out_rows.scalar_type() == at::kBFloat16,
                kOp, ": out_rows must be contiguous CUDA bfloat16");

    const int64_t T_cap = packed_pin.size(1);
    const int64_t C = packed_pin.size(2);

    std::uint16_t* dst_rows_ptr = nullptr;
    int64_t bucket_rows = 0;
    if (out_rows.dim() == 2) {
        TORCH_CHECK(out_rows.size(1) == C * head_dim, kOp, ": out_rows 2D shape mismatch");
        bucket_rows = out_rows.size(0);
        dst_rows_ptr = reinterpret_cast<std::uint16_t*>(out_rows.data_ptr());
    } else {
        TORCH_CHECK(out_rows.dim() == 3 && out_rows.size(0) >= 1 && out_rows.size(2) == C * head_dim,
                    kOp, ": out_rows must be 2D [B, C*256] or 3D [L>=1, B, C*256]");
        bucket_rows = out_rows.size(1);
        const int64_t dst_slot = (out_rows.size(0) > layer_idx) ? layer_idx : 0;
        dst_rows_ptr = reinterpret_cast<std::uint16_t*>(out_rows.data_ptr()) +
                       dst_slot * bucket_rows * C * head_dim;
    }

    const int device = out_rows.get_device();
    TORCH_CHECK(ready_flags_pin.device().is_cpu() && ready_flags_pin.is_contiguous() &&
                    (ready_flags_pin.scalar_type() == at::kInt ||
                     ready_flags_pin.scalar_type() == at::kUInt32) &&
                    ready_flags_pin.numel() > layer_idx,
                kOp, ": invalid ready_flags_pin");
    TORCH_CHECK(target_seq_dev.is_contiguous() &&
                    (target_seq_dev.scalar_type() == at::kInt ||
                     target_seq_dev.scalar_type() == at::kUInt32) &&
                    target_seq_dev.numel() >= 1 &&
                    (target_seq_dev.is_cuda() ? (target_seq_dev.get_device() == device)
                                              : target_seq_dev.device().is_cpu()),
                kOp, ": invalid target_seq_dev");
    TORCH_CHECK(num_active_dev.is_contiguous() &&
                    num_active_dev.scalar_type() == at::kInt &&
                    num_active_dev.numel() >= 1 &&
                    (num_active_dev.is_cuda() ? (num_active_dev.get_device() == device)
                                              : num_active_dev.device().is_cpu()),
                kOp, ": invalid num_active_dev");
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device)).stream();

    const std::uint8_t* packed_ptr = nullptr;
    if (packed_pin.numel() > 0) {
        packed_ptr = static_cast<const std::uint8_t*>(
            resolve_pinned_host_ptr(packed_pin, kOp, "packed_pin"));
        if (bucket_rows > 0 && C > 0) {
            check_ptr_aligned(packed_ptr, 8u, kOp, "packed_pin");
        }
    }
    if (bucket_rows > 0 && C > 0) {
        check_ptr_aligned(dst_rows_ptr, 16u, kOp, "out_rows");
    }

    const auto* flags_ptr = static_cast<const std::uint32_t*>(
        resolve_pinned_host_ptr(ready_flags_pin, kOp, "ready_flags_pin"));
    check_ptr_aligned(flags_ptr, 4u, kOp, "ready_flags_pin");
    const auto* target_ptr = static_cast<const std::uint32_t*>(
        resolve_same_device_or_pinned_ptr(target_seq_dev, device, kOp, "target_seq_dev"));
    check_ptr_aligned(target_ptr, 4u, kOp, "target_seq_dev");
    const auto* n_active_ptr = static_cast<const std::int32_t*>(
        resolve_same_device_or_pinned_ptr(num_active_dev, device, kOp, "num_active_dev"));
    check_ptr_aligned(n_active_ptr, 4u, kOp, "num_active_dev");

    const std::uint8_t* mask_pin_ptr = nullptr;
    int64_t mask_pin_len = 0;
    if (mask_pin.has_value() && mask_pin->defined()) {
        TORCH_CHECK(mask_pin->device().is_cpu() && mask_pin->is_contiguous() &&
                        (mask_pin->scalar_type() == at::kBool || mask_pin->scalar_type() == at::kByte),
                    kOp, ": mask_pin must be contiguous CPU pinned bool/uint8");
        mask_pin_len = mask_pin->numel();
        if (mask_pin_len > 0) {
            mask_pin_ptr = static_cast<const std::uint8_t*>(
                resolve_pinned_host_ptr(*mask_pin, kOp, "mask_pin"));
        }
    }

    std::uint8_t* out_mask_ptr = nullptr;
    if (out_mask.has_value() && out_mask->defined()) {
        TORCH_CHECK(out_mask->is_cuda() && out_mask->get_device() == device &&
                        out_mask->is_contiguous() &&
                        (out_mask->scalar_type() == at::kBool || out_mask->scalar_type() == at::kByte) &&
                        out_mask->numel() >= bucket_rows,
                    kOp, ": invalid out_mask");
        out_mask_ptr = static_cast<std::uint8_t*>(out_mask->data_ptr());
    }

    const std::int32_t* row_map_ptr = nullptr;
    if (row_map.has_value() && row_map->defined()) {
        TORCH_CHECK(row_map->is_cuda() && row_map->get_device() == device &&
                        row_map->is_contiguous() &&
                        row_map->scalar_type() == at::kInt && row_map->numel() >= bucket_rows,
                    kOp, ": invalid row_map");
        row_map_ptr = row_map->data_ptr<std::int32_t>();
        if (bucket_rows > 0) {
            check_ptr_aligned(row_map_ptr, 4u, kOp, "row_map");
        }
    }
    const std::int32_t* gflags_ptr = nullptr;
    if (gather_flags.has_value() && gather_flags->defined()) {
        TORCH_CHECK(gather_flags->is_cuda() && gather_flags->get_device() == device &&
                        gather_flags->is_contiguous() &&
                        gather_flags->scalar_type() == at::kInt && gather_flags->numel() >= 1,
                    kOp, ": invalid gather_flags");
        gflags_ptr = gather_flags->data_ptr<std::int32_t>();
        check_ptr_aligned(gflags_ptr, 4u, kOp, "gather_flags");
    }

    if (bucket_rows > 0) {
        const std::size_t rows_bytes =
            static_cast<std::size_t>(bucket_rows) * static_cast<std::size_t>(C) *
            static_cast<std::size_t>(head_dim) * sizeof(std::uint16_t);
        const std::size_t mask_bytes =
            (out_mask_ptr != nullptr) ? static_cast<std::size_t>(bucket_rows) : 0u;
        TORCH_CHECK(
            !byte_ranges_overlap(dst_rows_ptr, rows_bytes, out_mask_ptr, mask_bytes),
            kOp, ": out_mask overlaps out_rows");
        auto check_dev_read_disjoint = [&](const void* rptr, std::size_t rbytes, const char* rname) {
            TORCH_CHECK(
                !byte_ranges_overlap(dst_rows_ptr, rows_bytes, rptr, rbytes),
                kOp, ": out_rows overlaps ", rname);
            TORCH_CHECK(
                !byte_ranges_overlap(out_mask_ptr, mask_bytes, rptr, rbytes),
                kOp, ": out_mask overlaps ", rname);
        };
        if (target_seq_dev.is_cuda()) {
            check_dev_read_disjoint(target_ptr, sizeof(std::uint32_t), "target_seq_dev");
        }
        if (num_active_dev.is_cuda()) {
            check_dev_read_disjoint(n_active_ptr, sizeof(std::int32_t), "num_active_dev");
        }
        if (row_map_ptr != nullptr) {
            check_dev_read_disjoint(
                row_map_ptr, static_cast<std::size_t>(bucket_rows) * sizeof(std::int32_t), "row_map");
        }
        if (gflags_ptr != nullptr) {
            check_dev_read_disjoint(gflags_ptr, sizeof(std::int32_t), "gather_flags");
        }
    }

    const std::uint64_t wait_timeout_ns = read_engram_gpu_wait_timeout_ns();

    // 1. Lightweight 1-thread system-scope acquire wait on CPU worker completion flag.
    engram_wait_host_flag_kernel<<<1, 32, 0, stream>>>(
        flags_ptr + layer_idx, target_ptr, wait_timeout_ns);

    // 2. Zero-copy PCIe/C2C dequantization directly into fixed CUDA Graph static buffer.
    if (bucket_rows > 0) {
        engram_dequant_pinned_dynamic_hd256_kernel<<<static_cast<unsigned>(bucket_rows), 256, 0, stream>>>(
            packed_ptr,
            mask_pin_ptr,
            flags_ptr + layer_idx,
            target_ptr,
            n_active_ptr,
            dst_rows_ptr,
            out_mask_ptr,
            row_map_ptr,
            gflags_ptr,
            layer_idx,
            T_cap,
            mask_pin_len,
            bucket_rows,
            static_cast<int>(C));
    }
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, kOp, " launch failed");
}

void engram_stage_static_from_host(
    const at::Tensor& staging_u8,
    std::int64_t rows_offset,
    std::int64_t mask_offset,
    std::int64_t num_layers_src,
    std::int64_t num_tokens_src,
    std::int64_t n_cols,
    std::int64_t head_dim,
    std::int64_t s0,
    std::int64_t n_rows,
    const at::Tensor& static_rows,
    const c10::optional<at::Tensor>& static_mask,
    const at::Tensor& pin_rows_scratch,
    const at::Tensor& pin_mask_scratch,
    const at::Tensor& dev_packed_scratch,
    std::int64_t single_layer_idx,
    bool staging_is_pinned,
    std::int64_t h2d_stream_ptr,
    std::int64_t main_stream_ptr,
    std::int64_t reuse_ev_ptr,
    std::int64_t done_ev_ptr,
    std::int64_t slot_ev_ptr,
    bool slot_used) {
    TORCH_CHECK(staging_u8.device().is_cpu() && staging_u8.scalar_type() == at::kByte && staging_u8.is_contiguous(),
                "engram_stage_static_from_host: staging_u8 must be contiguous CPU uint8");
    TORCH_CHECK(head_dim > 0 && (head_dim % 32 == 0),
                "engram_stage_static_from_host: head_dim must be positive multiple of 32");
    TORCH_CHECK(static_rows.is_cuda() && static_rows.is_contiguous() && static_rows.scalar_type() == at::kBFloat16,
                "engram_stage_static_from_host: static_rows must be contiguous CUDA bfloat16");

    const int64_t bph = head_dim + head_dim / 32;
    const int64_t row_bytes = n_cols * bph;

    int64_t n_layers_eff = 0;
    int64_t layer_src_start = 0;
    int64_t bucket_rows = 0;
    std::uint16_t* dst_rows_ptr = nullptr;

    if (single_layer_idx >= 0) {
        TORCH_CHECK(single_layer_idx < num_layers_src, "engram_stage_static_from_host: single_layer_idx out of range");
        n_layers_eff = 1;
        layer_src_start = single_layer_idx;
        if (static_rows.dim() == 2) {
            TORCH_CHECK(static_rows.size(1) == n_cols * head_dim, "static_rows 2D shape mismatch");
            bucket_rows = static_rows.size(0);
            dst_rows_ptr = reinterpret_cast<std::uint16_t*>(static_rows.data_ptr());
        } else {
            TORCH_CHECK(static_rows.dim() == 3 && static_rows.size(2) == n_cols * head_dim,
                        "static_rows must be 2D or 3D");
            bucket_rows = static_rows.size(1);
            const int64_t dst_slot = (static_rows.size(0) > single_layer_idx) ? single_layer_idx : 0;
            dst_rows_ptr = reinterpret_cast<std::uint16_t*>(static_rows.data_ptr()) +
                           dst_slot * bucket_rows * n_cols * head_dim;
        }
    } else {
        TORCH_CHECK(static_rows.dim() == 3 && static_rows.size(2) == n_cols * head_dim,
                    "static_rows must be 3D [L, B, C*D]");
        n_layers_eff = std::min<int64_t>(static_rows.size(0), num_layers_src);
        layer_src_start = 0;
        bucket_rows = static_rows.size(1);
        dst_rows_ptr = reinterpret_cast<std::uint16_t*>(static_rows.data_ptr());
    }

    const int device = static_rows.get_device();
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    cudaStream_t stream = (h2d_stream_ptr != 0)
                              ? reinterpret_cast<cudaStream_t>(static_cast<std::uintptr_t>(h2d_stream_ptr))
                              : at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device)).stream();

    // Prevent overwriting static_rows/static_mask while prior graph replay on main_stream
    // is still reading them, and ensure this ring slot's prior DMA has finished.
    if (reuse_ev_ptr != 0 && h2d_stream_ptr != 0) {
        cudaStream_t mstream =
            (main_stream_ptr != 0)
                ? reinterpret_cast<cudaStream_t>(static_cast<std::uintptr_t>(main_stream_ptr))
                : at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device)).stream();
        cudaEvent_t rev = reinterpret_cast<cudaEvent_t>(static_cast<std::uintptr_t>(reuse_ev_ptr));
        TORCH_CHECK(cudaEventRecord(rev, mstream) == cudaSuccess, "reuse event record failed");
        TORCH_CHECK(cudaStreamWaitEvent(stream, rev, 0) == cudaSuccess, "reuse event wait failed");
    }
    if (slot_used && slot_ev_ptr != 0) {
        cudaEvent_t sev = reinterpret_cast<cudaEvent_t>(static_cast<std::uintptr_t>(slot_ev_ptr));
        cudaError_t q = cudaEventQuery(sev);
        if (q == cudaErrorNotReady) {
            TORCH_CHECK(cudaEventSynchronize(sev) == cudaSuccess, "slot event sync failed");
        } else if (q != cudaSuccess) {
            TORCH_CHECK(false, "slot event query failed: ", cudaGetErrorString(q));
        }
    }

    std::uint8_t* out_mask_ptr = nullptr;
    if (static_mask.has_value() && static_mask->defined()) {
        TORCH_CHECK(static_mask->is_cuda() && static_mask->is_contiguous() &&
                        (static_mask->scalar_type() == at::kBool || static_mask->scalar_type() == at::kByte) &&
                        static_mask->numel() >= bucket_rows,
                    "engram_stage_static_from_host: invalid static_mask");
        out_mask_ptr = static_cast<std::uint8_t*>(static_mask->data_ptr());
    }

    if (n_layers_eff <= 0 || bucket_rows <= 0) return;

    const int64_t eff_rows = std::max<int64_t>(0, std::min<int64_t>(n_rows, bucket_rows));
    const int64_t total_row_bytes = n_layers_eff * eff_rows * row_bytes;
    const auto* stg_base = static_cast<const std::uint8_t*>(staging_u8.data_ptr());

    // 1. Copy rows + mask into CUDA pinned scratch (eliminating pageable cudaMemcpy stalls!).
    const std::uint8_t* pinned_rows_host = nullptr;
    const std::uint8_t* pinned_mask_host = nullptr;

    if (eff_rows > 0) {
        TORCH_CHECK(s0 >= 0 && s0 + eff_rows <= num_tokens_src,
                    "engram_stage_static_from_host: slice [s0, s0+n_rows) out of bounds");
        const int64_t rows_end = rows_offset + (layer_src_start + n_layers_eff) * num_tokens_src * row_bytes;
        TORCH_CHECK(rows_offset >= 0 && rows_end <= staging_u8.numel(),
                    "engram_stage_static_from_host: rows slice exceeds staging buffer");

        const bool direct_contiguous_pinned =
            staging_is_pinned && (s0 == 0 && eff_rows == num_tokens_src);
        if (direct_contiguous_pinned) {
            pinned_rows_host = stg_base + rows_offset + layer_src_start * num_tokens_src * row_bytes;
        } else {
            TORCH_CHECK(pin_rows_scratch.device().is_cpu() && pin_rows_scratch.is_contiguous() &&
                            pin_rows_scratch.numel() >= total_row_bytes,
                        "engram_stage_static_from_host: pin_rows_scratch too small");
            auto* dst_pin = static_cast<std::uint8_t*>(pin_rows_scratch.data_ptr());
            if (s0 == 0 && eff_rows == num_tokens_src) {
                std::memcpy(
                    dst_pin,
                    stg_base + rows_offset + layer_src_start * num_tokens_src * row_bytes,
                    static_cast<std::size_t>(total_row_bytes));
            } else {
                const std::size_t layer_copy_bytes = static_cast<std::size_t>(eff_rows * row_bytes);
                for (int64_t l = 0; l < n_layers_eff; ++l) {
                    const std::uint8_t* src_l =
                        stg_base + rows_offset +
                        ((layer_src_start + l) * num_tokens_src + s0) * row_bytes;
                    std::memcpy(dst_pin + l * layer_copy_bytes, src_l, layer_copy_bytes);
                }
            }
            pinned_rows_host = dst_pin;
        }

        if (out_mask_ptr != nullptr) {
            TORCH_CHECK(mask_offset >= 0 && mask_offset + s0 + eff_rows <= staging_u8.numel(),
                        "engram_stage_static_from_host: mask slice exceeds staging buffer");
            if (staging_is_pinned) {
                pinned_mask_host = stg_base + mask_offset + s0;
            } else {
                TORCH_CHECK(pin_mask_scratch.device().is_cpu() && pin_mask_scratch.is_contiguous() &&
                                pin_mask_scratch.numel() >= eff_rows,
                            "engram_stage_static_from_host: pin_mask_scratch too small");
                auto* dst_m = static_cast<std::uint8_t*>(pin_mask_scratch.data_ptr());
                std::memcpy(dst_m, stg_base + mask_offset + s0, static_cast<std::size_t>(eff_rows));
                pinned_mask_host = dst_m;
            }
        }
    }

    // Resolve device-accessible pointer for mask_pin (<= 1 KB, zero-copy read inside kernel).
    const std::uint8_t* mask_dev_ptr = nullptr;
    if (pinned_mask_host != nullptr) {
        void* dp = nullptr;
        cudaError_t err = cudaHostGetDevicePointer(&dp, const_cast<std::uint8_t*>(pinned_mask_host), 0);
        TORCH_CHECK(err == cudaSuccess && dp != nullptr,
                    "engram_stage_static_from_host: pin_mask_scratch must be CUDA pinned");
        mask_dev_ptr = static_cast<const std::uint8_t*>(dp);
    }

    const dim3 grid(static_cast<unsigned>(bucket_rows), static_cast<unsigned>(n_layers_eff), 1u);

    // 2. Zero-copy direct pinned dequant for small batches (eff_rows <= 16 & head_dim == 256):
    //    1 kernel launch, 0 cudaMemcpyAsync, 0 cudaMemsetAsync.
    const bool use_zero_copy =
        (eff_rows <= 16) && (head_dim == 256) &&
        (eff_rows == 0 || (reinterpret_cast<std::uintptr_t>(pinned_rows_host) & 7u) == 0u);
    if (use_zero_copy) {
        const std::uint8_t* rows_dev_ptr = nullptr;
        if (eff_rows > 0) {
            void* dp = nullptr;
            cudaError_t err = cudaHostGetDevicePointer(&dp, const_cast<std::uint8_t*>(pinned_rows_host), 0);
            TORCH_CHECK(err == cudaSuccess && dp != nullptr,
                        "engram_stage_static_from_host: pin_rows_scratch must be CUDA pinned");
            rows_dev_ptr = static_cast<const std::uint8_t*>(dp);
        }
        engram_dequant_and_mask_hd256_kernel<true><<<grid, 256, 0, stream>>>(
            rows_dev_ptr, mask_dev_ptr, dst_rows_ptr, out_mask_ptr,
            eff_rows, bucket_rows, static_cast<int>(n_cols));
    } else {
        // True-pinned async H2D DMA + 1 fused GPU dequant+mask kernel.
        std::uint8_t* dev_packed_ptr = nullptr;
        if (eff_rows > 0) {
            TORCH_CHECK(dev_packed_scratch.is_cuda() && dev_packed_scratch.is_contiguous() &&
                            dev_packed_scratch.numel() >= total_row_bytes,
                        "engram_stage_static_from_host: dev_packed_scratch too small");
            dev_packed_ptr = static_cast<std::uint8_t*>(dev_packed_scratch.data_ptr());
            TORCH_CHECK(
                cudaMemcpyAsync(
                    dev_packed_ptr,
                    pinned_rows_host,
                    static_cast<std::size_t>(total_row_bytes),
                    cudaMemcpyHostToDevice,
                    stream) == cudaSuccess,
                "engram_stage_static_from_host: cudaMemcpyAsync H2D failed");
        }
        const std::uintptr_t base_addr = reinterpret_cast<std::uintptr_t>(dev_packed_ptr);
        if (head_dim == 256 && (base_addr & 7u) == 0u) {
            engram_dequant_and_mask_hd256_kernel<false><<<grid, 256, 0, stream>>>(
                dev_packed_ptr, mask_dev_ptr, dst_rows_ptr, out_mask_ptr,
                eff_rows, bucket_rows, static_cast<int>(n_cols));
        } else if ((bph & 7) == 0 && (base_addr & 7u) == 0u) {
            engram_dequant_and_mask_generic_kernel<false, 8><<<grid, 256, 0, stream>>>(
                dev_packed_ptr, mask_dev_ptr, dst_rows_ptr, out_mask_ptr,
                eff_rows, bucket_rows, static_cast<int>(n_cols), static_cast<int>(head_dim), static_cast<int>(bph));
        } else if ((bph & 3) == 0 && (base_addr & 3u) == 0u) {
            engram_dequant_and_mask_generic_kernel<false, 4><<<grid, 256, 0, stream>>>(
                dev_packed_ptr, mask_dev_ptr, dst_rows_ptr, out_mask_ptr,
                eff_rows, bucket_rows, static_cast<int>(n_cols), static_cast<int>(head_dim), static_cast<int>(bph));
        } else {
            engram_dequant_and_mask_generic_kernel<false, 2><<<grid, 256, 0, stream>>>(
                dev_packed_ptr, mask_dev_ptr, dst_rows_ptr, out_mask_ptr,
                eff_rows, bucket_rows, static_cast<int>(n_cols), static_cast<int>(head_dim), static_cast<int>(bph));
        }
    }
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "engram_stage_static_from_host launch failed");
    if (slot_ev_ptr != 0) {
        cudaEvent_t sev = reinterpret_cast<cudaEvent_t>(static_cast<std::uintptr_t>(slot_ev_ptr));
        TORCH_CHECK(cudaEventRecord(sev, stream) == cudaSuccess, "slot event record failed");
    }
    if (done_ev_ptr != 0) {
        cudaEvent_t dev_ev = reinterpret_cast<cudaEvent_t>(static_cast<std::uintptr_t>(done_ev_ptr));
        TORCH_CHECK(cudaEventRecord(dev_ev, stream) == cudaSuccess, "done event record failed");
    }
}

at::Tensor engram_wkv_fp8_gemv(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& weight_scale,
    const c10::optional<at::Tensor>& out,
    std::int64_t max_ctas) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda() && weight_scale.is_cuda(),
                "engram_wkv_fp8_gemv: inputs must be on CUDA");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.dim() == 2,
                "engram_wkv_fp8_gemv: x must be 2D CUDA bfloat16");
    TORCH_CHECK(weight.scalar_type() == at::kFloat8_e4m3fn && weight.dim() == 2,
                "engram_wkv_fp8_gemv: weight must be 2D CUDA float8_e4m3fn");

    const int64_t T = x.size(0);
    const int64_t K = x.size(1);
    const int64_t N = weight.size(0);
    TORCH_CHECK(weight.size(1) == K, "engram_wkv_fp8_gemv: weight K mismatch");
    TORCH_CHECK(N > 0 && (N % 16 == 0) && K > 0 && (K % 256 == 0),
                "engram_wkv_fp8_gemv: N must be divisible by 16 and K by 256");

    const int device = x.get_device();
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    at::Tensor dst = (out.has_value() && out->defined())
                         ? *out
                         : at::empty({T, N}, x.options());
    TORCH_CHECK(dst.is_cuda() && dst.is_contiguous() && dst.scalar_type() == at::kBFloat16 &&
                    dst.dim() == 2 && dst.size(0) == T && dst.size(1) == N,
                "engram_wkv_fp8_gemv: invalid out tensor");
    if (T == 0) return dst;

    at::Tensor x_c = x.contiguous();
    at::Tensor w_c = weight.contiguous();
    at::Tensor s_c = weight_scale.contiguous();

    ScaleDesc sd{};
    const bool is_e8m0 = parse_scale_desc(s_c, static_cast<int>(N), static_cast<int>(K), sd);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device)).stream();

    const int total_n_tiles = static_cast<int>(N / 16);
    const int grid_x =
        (max_ctas > 0 && max_ctas < total_n_tiles) ? static_cast<int>(max_ctas) : total_n_tiles;

    auto launch_chunk = [&](auto e8m0_tag, int t_base, int t_chunk) {
        constexpr bool E8 = decltype(e8m0_tag)::value;
        const auto* xp = reinterpret_cast<const std::uint16_t*>(x_c.data_ptr());
        const auto* wp = reinterpret_cast<const std::uint8_t*>(w_c.data_ptr());
        auto* op = reinterpret_cast<std::uint16_t*>(dst.data_ptr());
        if (t_chunk == 1) {
            engram_wkv_fp8_gemv_kernel<1, E8><<<grid_x, 256, 0, stream>>>(
                xp, wp, sd, op, static_cast<int>(T), static_cast<int>(N), static_cast<int>(K),
                t_base, total_n_tiles);
        } else if (t_chunk == 2) {
            engram_wkv_fp8_gemv_kernel<2, E8><<<grid_x, 256, 0, stream>>>(
                xp, wp, sd, op, static_cast<int>(T), static_cast<int>(N), static_cast<int>(K),
                t_base, total_n_tiles);
        } else if (t_chunk <= 4) {
            engram_wkv_fp8_gemv_kernel<4, E8><<<grid_x, 256, 0, stream>>>(
                xp, wp, sd, op, static_cast<int>(T), static_cast<int>(N), static_cast<int>(K),
                t_base, total_n_tiles);
        } else {
            engram_wkv_fp8_gemv_kernel<8, E8><<<grid_x, 256, 0, stream>>>(
                xp, wp, sd, op, static_cast<int>(T), static_cast<int>(N), static_cast<int>(K),
                t_base, total_n_tiles);
        }
    };

    for (int t_base = 0; t_base < static_cast<int>(T); t_base += 8) {
        const int t_chunk = std::min(8, static_cast<int>(T) - t_base);
        if (is_e8m0) {
            launch_chunk(std::true_type{}, t_base, t_chunk);
        } else {
            launch_chunk(std::false_type{}, t_base, t_chunk);
        }
    }
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "engram_wkv_fp8_gemv launch failed");
    return dst;
}

// ---------------------------------------------------------------------------
// 4. Hopper SM90a WGMMA FP8xFP8 Engram `wkv` Linear (K=6144 -> N=25600)
// ---------------------------------------------------------------------------

namespace {

constexpr int kEngramWkvMaxStaticT = 2048;
constexpr int kEngramWkvK = 6144;
constexpr int kEngramWkvChunks = kEngramWkvK / 128;  // 48

// Fixed-address CUDA-Graph-safe scratch for on-the-fly MXFP8 activation quantization.
// 2048 * 6144 = 12.6 MB FP8 + 48 * 2048 * 4 = 384 KB scales (~13 MB total).
__device__ std::uint8_t g_engram_act_fp8[kEngramWkvMaxStaticT * kEngramWkvK];
__device__ std::uint32_t g_engram_act_scales[kEngramWkvChunks * kEngramWkvMaxStaticT];

template <int T_PAD, int CHUNKS, int STAGES, int CLUSTER_K, bool IS_E8M0, bool BLOCK_N_GE_32>
constexpr std::size_t engram_skinny_smem_bytes() {
    constexpr std::size_t kWScaleRows = BLOCK_N_GE_32 ? 2u : 64u;
    return static_cast<std::size_t>(STAGES) * (64u * 128u + T_PAD * 128u) +
           static_cast<std::size_t>(CHUNKS) * T_PAD * 4u +
           kWScaleRows * static_cast<std::size_t>(CHUNKS) * 16u +
           static_cast<std::size_t>(T_PAD) * 64u * 4u + 2048u;
}

template <int T_PAD, int CHUNKS, int STAGES, int CLUSTER_K, bool IS_E8M0, bool BLOCK_N_GE_32>
void configure_engram_skinny_smem() {
    auto* fn = attn_proj_qgmma_skinny_kernel<
        T_PAD, CHUNKS, STAGES, CLUSTER_K, IS_E8M0, BLOCK_N_GE_32, false, 0, true, false>;
    constexpr std::size_t kSmemBytes =
        engram_skinny_smem_bytes<T_PAD, CHUNKS, STAGES, CLUSTER_K, IS_E8M0, BLOCK_N_GE_32>();
    if constexpr (kSmemBytes > 48u * 1024u) {
        (void)cudaFuncSetAttribute(
            fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmemBytes));
    }
}

template <int BM, int BN, int STAGES, bool IS_E8M0, bool BLOCK_N_GE_32, bool ACT_BLK128 = false, bool SINGLE_WG_128 = false>
void configure_engram_ws_smem() {
    auto* fn = attn_proj_qgmma_ws_kernel<
        BM, BN, STAGES, IS_E8M0, BLOCK_N_GE_32, false, 0, true, false, ACT_BLK128, false, SINGLE_WG_128>;
    constexpr std::size_t kSmemBytes = qgmma_ws_smem_bytes<BM, BN, STAGES, 0, ACT_BLK128, SINGLE_WG_128>();
    if constexpr (kSmemBytes > 48u * 1024u) {
        (void)cudaFuncSetAttribute(
            fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmemBytes));
        (void)cudaFuncSetAttribute(
            fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    }
}

template <int T_PAD, int CHUNKS, int STAGES, int CLUSTER_K, bool IS_E8M0, bool BLOCK_N_GE_32>
void launch_engram_skinny_inst(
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
    constexpr std::size_t kSmemBytes =
        engram_skinny_smem_bytes<T_PAD, CHUNKS, STAGES, CLUSTER_K, IS_E8M0, BLOCK_N_GE_32>();
    const int n_tiles = N / 64;
    const int m_tiles = (T + T_PAD - 1) / T_PAD;
    const dim3 grid(n_tiles * CLUSTER_K, m_tiles, 1);
    const dim3 block(128, 1, 1);
    auto* fn = attn_proj_qgmma_skinny_kernel<
        T_PAD, CHUNKS, STAGES, CLUSTER_K, IS_E8M0, BLOCK_N_GE_32, false, 0, true, false>;
    static bool configured = false;
    configure_max_smem_once(fn, kSmemBytes, stream, configured);
    launch_sm90_kernel(
        fn, grid, block, kSmemBytes, stream, CLUSTER_K, true,
        wmap, amap, a_scales, sd, out_ptr, nullptr, nullptr, false, nullptr,
        T, T_aligned, N, K, N, 0, 0, 0);
}

template <int BM, int BN, int STAGES, bool IS_E8M0, bool BLOCK_N_GE_32, bool ACT_BLK128 = false, bool SINGLE_WG_128 = false>
void launch_engram_ws_inst(
    const CUtensorMap& amap,
    const CUtensorMap& bmap,
    const std::uint32_t* a_scales,
    const ScaleDesc& sd,
    std::uint16_t* out_ptr,
    int T,
    int T_aligned,
    int N,
    int K,
    int max_ctas,
    bool use_pdl,
    cudaStream_t stream) {
    constexpr int kNumConsWgs = SINGLE_WG_128 ? 1 : ((BM == 128 || BN == 128) ? 2 : 1);
    constexpr std::size_t kSmemBytes = qgmma_ws_smem_bytes<BM, BN, STAGES, 0, ACT_BLK128, SINGLE_WG_128>();
    const int m_tiles = (T + BM - 1) / BM;
    const int n_tiles = N / BN;
    const int total_units = m_tiles * n_tiles;
    constexpr int kDefaultMaxCtas = ((BM == 64 && BN == 64) || SINGLE_WG_128) ? 264 : 132;
    const int cap = (max_ctas > 0 && max_ctas < kDefaultMaxCtas) ? max_ctas : kDefaultMaxCtas;
    const int num_ctas = (total_units < cap) ? total_units : cap;
    const dim3 grid(num_ctas, 1, 1);
    const dim3 block((1 + kNumConsWgs) * 128, 1, 1);
    auto* fn = attn_proj_qgmma_ws_kernel<
        BM, BN, STAGES, IS_E8M0, BLOCK_N_GE_32, false, 0, true, false, ACT_BLK128, false, SINGLE_WG_128>;
    static bool configured = false;
    configure_max_smem_once(fn, kSmemBytes, stream, configured);
    launch_sm90_kernel(
        fn, grid, block, kSmemBytes, stream, 1, use_pdl,
        amap, bmap, a_scales, sd, out_ptr, nullptr, nullptr, false, nullptr,
        T, T_aligned, N, K, N, 0, 0, 0);
}

template <bool WS_E8>
void launch_engram_ws_blk128_tiles(
    const CUtensorMap& amap,
    const CUtensorMap& wmap,
    const std::uint32_t* x_sc_ptr,
    const ScaleDesc& sd,
    std::uint16_t* out_ptr,
    int T,
    int T_aligned,
    int N,
    int K,
    int max_ctas,
    bool use_pdl,
    cudaStream_t stream) {
    if (T <= 128) {
        launch_engram_ws_inst<64, 128, 4, WS_E8, true, true, true>(
            amap, wmap, x_sc_ptr, sd, out_ptr, T, T_aligned, N, K, max_ctas, use_pdl, stream);
    } else {
        launch_engram_ws_inst<128, 128, 5, WS_E8, true, true, false>(
            amap, wmap, x_sc_ptr, sd, out_ptr, T, T_aligned, N, K, max_ctas, use_pdl, stream);
    }
}

template <bool IS_E8M0>
void prepare_engram_wkv_templates_for_scale() {
    configure_engram_skinny_smem<8, 48, 8, 1, IS_E8M0, true>();
    configure_engram_skinny_smem<16, 48, 8, 1, IS_E8M0, true>();
    configure_engram_ws_smem<64, 64, 5, IS_E8M0, true, false, false>();
    configure_engram_ws_smem<128, 64, 5, IS_E8M0, true, false, false>();
    configure_engram_ws_smem<128, 128, 5, IS_E8M0, true, false, false>();
    // ACT_BLK128=true templates (IS_E8M0=true for prealigned K128 transposed float32 scales;
    // IS_E8M0=false for native 128x128 float32 block scales).
    configure_engram_ws_smem<64, 128, 4, IS_E8M0, true, true, true>();
    configure_engram_ws_smem<128, 128, 5, IS_E8M0, true, true, false>();
    if constexpr (IS_E8M0) {
        configure_engram_skinny_smem<8, 48, 8, 1, true, false>();
        configure_engram_skinny_smem<16, 48, 8, 1, true, false>();
        configure_engram_ws_smem<64, 64, 5, true, false, false, false>();
        configure_engram_ws_smem<128, 64, 5, true, false, false, false>();
        configure_engram_ws_smem<128, 128, 5, true, false, false, false>();
    }
}

template <bool IS_E8M0>
void launch_engram_wkv_fp8_impl(
    const at::Tensor& x,
    const at::Tensor& weight,
    const ScaleDesc& sd,
    std::uint16_t* out_ptr,
    int T,
    int N,
    int K,
    int max_ctas,
    cudaStream_t stream) {
    const int T_aligned = ((T + 127) / 128) * 128;
    at::Tensor x_fp8_dyn, x_sc_dyn;
    std::uint8_t* x_fp8_ptr = nullptr;
    std::uint32_t* x_sc_ptr = nullptr;
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool is_capturing =
        (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
         cap_status != cudaStreamCaptureStatusNone);
    if (is_capturing && T <= kEngramWkvMaxStaticT && K == kEngramWkvK) {
        TORCH_CHECK(cudaGetSymbolAddress(reinterpret_cast<void**>(&x_fp8_ptr), g_engram_act_fp8) == cudaSuccess);
        TORCH_CHECK(cudaGetSymbolAddress(reinterpret_cast<void**>(&x_sc_ptr), g_engram_act_scales) == cudaSuccess);
    } else {
        x_fp8_dyn = at::empty({T, K}, x.options().dtype(at::kByte));
        x_sc_dyn = at::empty({K / 128, T_aligned}, x.options().dtype(at::kInt));
        x_fp8_ptr = reinterpret_cast<std::uint8_t*>(x_fp8_dyn.data_ptr());
        x_sc_ptr = reinterpret_cast<std::uint32_t*>(x_sc_dyn.data_ptr());
    }

    const bool prealigned = (!IS_E8M0 && sd.is_transposed_k128);
    const bool native_blk128 = (!IS_E8M0 && !sd.is_transposed_k128 && sd.bk_shift == 7 && sd.bn_shift == 7);
    const bool use_ws = (T > 16) || (K != kEngramWkvK) || (max_ctas > 0);
    const bool use_blk128 = use_ws && (prealigned || native_blk128);

    const auto* x_ptr = reinterpret_cast<const std::uint16_t*>(x.data_ptr());
    if (use_blk128) {
        if (T <= 256) {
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

    const CUtensorMap wmap = make_fp8_tma_map(weight.data_ptr(), N, K, 64, 128);
    const bool blk_ge_32 = (sd.bn_shift >= 5);

    auto dispatch = [&](auto blk_tag) {
        constexpr bool BLK = decltype(blk_tag)::value;
        if (!use_ws) {
            if (T <= 8) {
                const CUtensorMap amap = make_fp8_tma_map(x_fp8_ptr, T, K, 8, 128);
                launch_engram_skinny_inst<8, 48, 8, 1, IS_E8M0, BLK>(
                    wmap, amap, x_sc_ptr, sd, out_ptr, T, T_aligned, N, K, stream);
            } else {
                const CUtensorMap amap = make_fp8_tma_map(x_fp8_ptr, T, K, 16, 128);
                launch_engram_skinny_inst<16, 48, 8, 1, IS_E8M0, BLK>(
                    wmap, amap, x_sc_ptr, sd, out_ptr, T, T_aligned, N, K, stream);
            }
        } else {
            const CUtensorMap amap = make_fp8_tma_map(x_fp8_ptr, T, K, 64, 128);
            if constexpr (BLK) {
                if (use_blk128) {
                    if (prealigned) {
                        // Reuse kE8M0Rescale (WS_E8=true, ACT_BLK128=true) float4 transposed scale path!
                        launch_engram_ws_blk128_tiles<true>(
                            amap, wmap, x_sc_ptr, sd, out_ptr, T, T_aligned, N, K, max_ctas, true, stream);
                    } else {
                        launch_engram_ws_blk128_tiles<false>(
                            amap, wmap, x_sc_ptr, sd, out_ptr, T, T_aligned, N, K, max_ctas, true, stream);
                    }
                    return;
                }
            }
            if (T <= 128) {
                launch_engram_ws_inst<64, 64, 5, IS_E8M0, BLK, false, false>(
                    amap, wmap, x_sc_ptr, sd, out_ptr, T, T_aligned, N, K, max_ctas, true, stream);
            } else if (T >= 256) {
                launch_engram_ws_inst<128, 128, 5, IS_E8M0, BLK, false, false>(
                    amap, wmap, x_sc_ptr, sd, out_ptr, T, T_aligned, N, K, max_ctas, true, stream);
            } else {
                launch_engram_ws_inst<128, 64, 5, IS_E8M0, BLK, false, false>(
                    amap, wmap, x_sc_ptr, sd, out_ptr, T, T_aligned, N, K, max_ctas, true, stream);
            }
        }
    };

    if constexpr (IS_E8M0) {
        if (blk_ge_32) dispatch(std::true_type{});
        else dispatch(std::false_type{});
    } else {
        dispatch(std::true_type{});
    }
}

// ---------------------------------------------------------------------------
// 5. Direct Record272 Packed FP8+UE8M0 -> 1x128 FP8 + FP32 Scale Conversion
// ---------------------------------------------------------------------------
// Eliminates the redundant Prefill FP8 -> BF16 -> FP8 round-trip (~402 MB VRAM
// and ~805 MB HBM traffic per step at T=16384), converting directly in FP32
// registers from staged Record272 `[L, T, C, bph]` into `(x_fp8 [T, K], x_scales [K/128, T_aligned])`.

template <bool COHERENT_HOST, int ALIGN_BYTES>
__device__ __forceinline__ uint2 engram_load_8_fp8(const std::uint8_t* __restrict__ src_fp8) {
    if constexpr (ALIGN_BYTES >= 8) {
        if constexpr (COHERENT_HOST) {
            return ld_global_cv_u2(src_fp8);
        } else {
            return __ldg(reinterpret_cast<const uint2*>(src_fp8));
        }
    } else if constexpr (ALIGN_BYTES >= 4) {
        uint2 v;
        if constexpr (COHERENT_HOST) {
            v.x = ld_global_cv_u32(src_fp8);
            v.y = ld_global_cv_u32(src_fp8 + 4);
        } else {
            v.x = __ldg(reinterpret_cast<const std::uint32_t*>(src_fp8));
            v.y = __ldg(reinterpret_cast<const std::uint32_t*>(src_fp8 + 4));
        }
        return v;
    } else if constexpr (ALIGN_BYTES >= 2) {
        const auto* u16 = reinterpret_cast<const std::uint16_t*>(src_fp8);
        std::uint16_t p0, p1, p2, p3;
        if constexpr (COHERENT_HOST) {
            p0 = ld_global_cv_u16(u16);
            p1 = ld_global_cv_u16(u16 + 1);
            p2 = ld_global_cv_u16(u16 + 2);
            p3 = ld_global_cv_u16(u16 + 3);
        } else {
            p0 = __ldg(u16);
            p1 = __ldg(u16 + 1);
            p2 = __ldg(u16 + 2);
            p3 = __ldg(u16 + 3);
        }
        return make_uint2(
            static_cast<std::uint32_t>(p0) | (static_cast<std::uint32_t>(p1) << 16),
            static_cast<std::uint32_t>(p2) | (static_cast<std::uint32_t>(p3) << 16));
    } else {
        const std::uint32_t b0 = load_u8<COHERENT_HOST>(src_fp8 + 0);
        const std::uint32_t b1 = load_u8<COHERENT_HOST>(src_fp8 + 1);
        const std::uint32_t b2 = load_u8<COHERENT_HOST>(src_fp8 + 2);
        const std::uint32_t b3 = load_u8<COHERENT_HOST>(src_fp8 + 3);
        const std::uint32_t b4 = load_u8<COHERENT_HOST>(src_fp8 + 4);
        const std::uint32_t b5 = load_u8<COHERENT_HOST>(src_fp8 + 5);
        const std::uint32_t b6 = load_u8<COHERENT_HOST>(src_fp8 + 6);
        const std::uint32_t b7 = load_u8<COHERENT_HOST>(src_fp8 + 7);
        return make_uint2(
            b0 | (b1 << 8) | (b2 << 16) | (b3 << 24),
            b4 | (b5 << 8) | (b6 << 16) | (b7 << 24));
    }
}

template <bool COHERENT_HOST, bool HAS_INDICES, bool IDX_I64>
__global__ void __launch_bounds__(256) engram_packed_to_fp8_k128_hd256_kernel(
    const std::uint8_t* __restrict__ packed,
    const void* __restrict__ row_indices,
    std::uint8_t* __restrict__ x_fp8,
    std::uint32_t* __restrict__ x_scales,
    int64_t layer_src_offset,
    int64_t T_in,
    int64_t T_out,
    int64_t T_aligned,
    int C) {
    constexpr int kHeadDim = 256;
    constexpr int kBph = 264;
    const int64_t K = static_cast<int64_t>(C) * kHeadDim;

    const int64_t t_out = static_cast<int64_t>(blockIdx.x);
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int half = lane >> 4;        // 0 or 1 (two K=128 chunks per 256-dim head)
    const int sub_lane = lane & 15;    // 0..15 (16 lanes x 8 elems = 128 elems)
    const int group = lane >> 2;       // 0..7 (4 lanes x 8 elems = 32 elems per UE8M0 scale)
    const unsigned hw_mask = half ? 0xffff0000u : 0x0000ffffu;

    if (t_out >= T_out) {
        if (sub_lane == 0) {
            for (int c = warp_id; c < C; c += 8) {
                const int chunk = c * 2 + half;
                x_scales[static_cast<int64_t>(chunk) * T_aligned + t_out] = 0u;
            }
        }
        pdl_trigger();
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
            const uint2 z2 = make_uint2(0u, 0u);
            for (int c = warp_id; c < C; c += 8) {
                *reinterpret_cast<uint2*>(x_fp8 + t_out * K + static_cast<int64_t>(c) * kHeadDim + lane * 8) = z2;
                if (sub_lane == 0) {
                    const int chunk = c * 2 + half;
                    x_scales[static_cast<int64_t>(chunk) * T_aligned + t_out] = 0u;
                }
            }
            pdl_trigger();
            return;
        }
    }

    const std::uint8_t* src_row =
        packed + (layer_src_offset * T_in + src_t) * (static_cast<int64_t>(C) * kBph);
    std::uint8_t* dst_row = x_fp8 + t_out * K;

    for (int c = warp_id; c < C; c += 8) {
        const std::uint8_t* head_ptr = src_row + static_cast<int64_t>(c) * kBph;
        const float scale = engram_decode_e8m0(load_u8<COHERENT_HOST>(head_ptr + kHeadDim + group));
        const uint2 raw = engram_load_8_fp8<COHERENT_HOST, 8>(head_ptr + lane * 8);

        const float2 f0 = cvt_e4m3x2_to_f32x2(static_cast<std::uint16_t>(raw.x));
        const float2 f1 = cvt_e4m3x2_to_f32x2(static_cast<std::uint16_t>(raw.x >> 16));
        const float2 f2 = cvt_e4m3x2_to_f32x2(static_cast<std::uint16_t>(raw.y));
        const float2 f3 = cvt_e4m3x2_to_f32x2(static_cast<std::uint16_t>(raw.y >> 16));

        const float v0 = f0.x * scale;
        const float v1 = f0.y * scale;
        const float v2 = f1.x * scale;
        const float v3 = f1.y * scale;
        const float v4 = f2.x * scale;
        const float v5 = f2.y * scale;
        const float v6 = f3.x * scale;
        const float v7 = f3.y * scale;

        float amax = fmaxf(
            fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
            fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
        amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 8));
        amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 1));

        const float out_scale = fmaxf(amax, 1e-10f) * (1.0f / 448.0f);
        const float inv_scale = 1.0f / out_scale;

        uint2 out_u2;
        out_u2.x = cvt_f32x4_to_e4m3x4(
            v0 * inv_scale, v1 * inv_scale, v2 * inv_scale, v3 * inv_scale);
        out_u2.y = cvt_f32x4_to_e4m3x4(
            v4 * inv_scale, v5 * inv_scale, v6 * inv_scale, v7 * inv_scale);

        *reinterpret_cast<uint2*>(dst_row + static_cast<int64_t>(c) * kHeadDim + lane * 8) = out_u2;
        if (sub_lane == 0) {
            const int chunk = c * 2 + half;
            x_scales[static_cast<int64_t>(chunk) * T_aligned + t_out] = __float_as_uint(out_scale);
        }
    }
    pdl_trigger();
}

// CUDA-Graph-safe dynamic-active direct Record272 pinned -> K128 FP8 + mask kernel.
// Eliminates Record272 -> BF16 -> FP8 round-trip and 2 quant launches in static Decode/Verify.
// Grid = (bucket_rows, 1, 1); CTA 0 also zeroes padded scale tail [bucket_rows, T_aligned).
__global__ void __launch_bounds__(256) engram_packed_to_fp8_k128_pinned_dynamic_hd256_kernel(
    const std::uint8_t* __restrict__ packed_pin,
    const std::uint8_t* __restrict__ mask_pin,
    const std::uint32_t* __restrict__ ready_flag_ptr,
    const std::uint32_t* __restrict__ target_seq_ptr,
    const std::int32_t* __restrict__ num_active_ptr,
    std::uint8_t* __restrict__ x_fp8,
    std::uint32_t* __restrict__ x_scales,
    std::uint8_t* __restrict__ out_mask,
    const std::int32_t* __restrict__ row_map,
    const std::int32_t* __restrict__ gather_flags_ptr,
    int64_t layer_src_offset,
    int64_t T_cap,
    int64_t mask_pin_len,
    int64_t bucket_rows,
    int64_t T_aligned,
    int C) {
    constexpr int kHeadDim = 256;
    constexpr int kBph = 264;
    constexpr std::int32_t kAdaptiveVerifyFlag = 1 << 5;
    const int64_t K = static_cast<int64_t>(C) * kHeadDim;

    __shared__ int s_ready_ok;
    __shared__ std::int32_t s_n_active;
    if (threadIdx.x == 0) {
        std::uint32_t target = 0u;
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                     : "=r"(target)
                     : "l"(target_seq_ptr)
                     : "memory");
        target &= kEngramReadyFlagSeqMask;
        int ok = 1;
        if (target != 0u) {
            std::uint32_t raw_flag = 0u;
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                         : "=r"(raw_flag)
                         : "l"(ready_flag_ptr)
                         : "memory");
            const std::uint32_t flag_seq = raw_flag & kEngramReadyFlagSeqMask;
            const bool flag_err = (raw_flag & kEngramReadyFlagErrorBit) != 0u;
            ok = (!flag_err && flag_seq == target) ? 1 : 0;
        }
        s_ready_ok = ok;
        std::int32_t na = 0;
        asm volatile("ld.acquire.sys.global.s32 %0, [%1];"
                     : "=r"(na)
                     : "l"(num_active_ptr)
                     : "memory");
        if (na < 0) na = 0;
        if (na > static_cast<std::int32_t>(T_cap)) na = static_cast<std::int32_t>(T_cap);
        s_n_active = na;
    }
    __syncthreads();
    const bool ready_ok = (s_ready_ok != 0);

    const int64_t t_out = static_cast<int64_t>(blockIdx.x);
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int half = lane >> 4;
    const int sub_lane = lane & 15;
    const int group = lane >> 2;
    const unsigned hw_mask = half ? 0xffff0000u : 0x0000ffffu;

    if (t_out == 0 && bucket_rows < T_aligned) {
        const int64_t total_chunks = static_cast<int64_t>(C) * 2;
        const int64_t tail_rows = T_aligned - bucket_rows;
        const int64_t total_tail = total_chunks * tail_rows;
        for (int64_t idx = threadIdx.x; idx < total_tail; idx += 256) {
            const int64_t ch = idx / tail_rows;
            const int64_t r = bucket_rows + (idx - ch * tail_rows);
            x_scales[ch * T_aligned + r] = 0u;
        }
    }

    int32_t n_active = s_n_active;
    const bool use_row_map =
        (row_map != nullptr) &&
        (gather_flags_ptr == nullptr || ((*gather_flags_ptr & kAdaptiveVerifyFlag) != 0));
    if (!use_row_map && n_active > static_cast<int32_t>(bucket_rows)) {
        n_active = static_cast<int32_t>(bucket_rows);
    }
    const int64_t t_src = use_row_map ? static_cast<int64_t>(row_map[t_out]) : t_out;
    const bool row_valid = ready_ok && (t_src >= 0 && t_src < static_cast<int64_t>(n_active));

    if (threadIdx.x == 0 && out_mask != nullptr) {
        if (row_valid && mask_pin != nullptr && t_src < mask_pin_len) {
            out_mask[t_out] = (ld_global_cv_u8(mask_pin + t_src) != 0u) ? 1u : 0u;
        } else {
            out_mask[t_out] = 0u;
        }
    }

    std::uint8_t* dst_row = x_fp8 + t_out * K;
    if (!row_valid) {
        const uint2 z2 = make_uint2(0u, 0u);
        for (int c = warp_id; c < C; c += 8) {
            *reinterpret_cast<uint2*>(dst_row + static_cast<int64_t>(c) * kHeadDim + lane * 8) = z2;
            if (sub_lane == 0) {
                const int chunk = c * 2 + half;
                x_scales[static_cast<int64_t>(chunk) * T_aligned + t_out] = 0u;
            }
        }
        pdl_trigger();
        return;
    }

    const std::uint8_t* src_row =
        packed_pin + (layer_src_offset * T_cap + t_src) * (static_cast<int64_t>(C) * kBph);
    for (int c = warp_id; c < C; c += 8) {
        const std::uint8_t* head_ptr = src_row + static_cast<int64_t>(c) * kBph;
        const float scale = engram_load_warp_e8m0_scale_coherent(head_ptr, lane, group);
        const uint2 raw = engram_load_8_fp8<true, 8>(head_ptr + lane * 8);

        const float2 f0 = cvt_e4m3x2_to_f32x2(static_cast<std::uint16_t>(raw.x));
        const float2 f1 = cvt_e4m3x2_to_f32x2(static_cast<std::uint16_t>(raw.x >> 16));
        const float2 f2 = cvt_e4m3x2_to_f32x2(static_cast<std::uint16_t>(raw.y));
        const float2 f3 = cvt_e4m3x2_to_f32x2(static_cast<std::uint16_t>(raw.y >> 16));

        const float v0 = f0.x * scale;
        const float v1 = f0.y * scale;
        const float v2 = f1.x * scale;
        const float v3 = f1.y * scale;
        const float v4 = f2.x * scale;
        const float v5 = f2.y * scale;
        const float v6 = f3.x * scale;
        const float v7 = f3.y * scale;

        float amax = fmaxf(
            fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
            fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
        amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 8));
        amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 1));

        const float out_scale = fmaxf(amax, 1e-10f) * (1.0f / 448.0f);
        const float inv_scale = __fdividef(1.0f, out_scale);

        uint2 out_u2;
        out_u2.x = cvt_f32x4_to_e4m3x4(
            v0 * inv_scale, v1 * inv_scale, v2 * inv_scale, v3 * inv_scale);
        out_u2.y = cvt_f32x4_to_e4m3x4(
            v4 * inv_scale, v5 * inv_scale, v6 * inv_scale, v7 * inv_scale);

        *reinterpret_cast<uint2*>(dst_row + static_cast<int64_t>(c) * kHeadDim + lane * 8) = out_u2;
        if (sub_lane == 0) {
            const int chunk = c * 2 + half;
            x_scales[static_cast<int64_t>(chunk) * T_aligned + t_out] = __float_as_uint(out_scale);
        }
    }
    pdl_trigger();
}

template <bool COHERENT_HOST, int ALIGN_BYTES, bool HAS_INDICES, bool IDX_I64>
__global__ void __launch_bounds__(256) engram_packed_to_fp8_k128_generic_kernel(
    const std::uint8_t* __restrict__ packed,
    const void* __restrict__ row_indices,
    std::uint8_t* __restrict__ x_fp8,
    std::uint32_t* __restrict__ x_scales,
    int64_t layer_src_offset,
    int64_t T_in,
    int64_t T_out,
    int64_t T_aligned,
    int C,
    int head_dim,
    int bph) {
    const int chunks_per_head = head_dim >> 7;
    const int total_chunks = C * chunks_per_head;
    const int64_t K = static_cast<int64_t>(C) * head_dim;

    const int64_t t_out = static_cast<int64_t>(blockIdx.x);
    const int hw_id = threadIdx.x >> 4;        // 0..15 (16 half-warps per CTA)
    const int hw_lane = threadIdx.x & 15;      // 0..15 (16 lanes x 8 elems = 128 elems)
    const unsigned hw_mask = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;

    if (t_out >= T_out) {
        if (hw_lane == 0) {
            for (int ch = hw_id; ch < total_chunks; ch += 16) {
                x_scales[static_cast<int64_t>(ch) * T_aligned + t_out] = 0u;
            }
        }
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
            const uint2 z2 = make_uint2(0u, 0u);
            for (int ch = hw_id; ch < total_chunks; ch += 16) {
                *reinterpret_cast<uint2*>(x_fp8 + t_out * K + static_cast<int64_t>(ch) * 128 + hw_lane * 8) = z2;
                if (hw_lane == 0) {
                    x_scales[static_cast<int64_t>(ch) * T_aligned + t_out] = 0u;
                }
            }
            return;
        }
    }

    const std::uint8_t* src_row =
        packed + (layer_src_offset * T_in + src_t) * (static_cast<int64_t>(C) * bph);
    std::uint8_t* dst_row = x_fp8 + t_out * K;

    for (int ch = hw_id; ch < total_chunks; ch += 16) {
        const int c = ch / chunks_per_head;
        const int sub_ch = ch - c * chunks_per_head;
        const int elem_off = sub_ch * 128 + hw_lane * 8;
        const int group = elem_off >> 5;
        const std::uint8_t* head_ptr = src_row + static_cast<int64_t>(c) * bph;

        const float scale = engram_decode_e8m0(load_u8<COHERENT_HOST>(head_ptr + head_dim + group));
        const uint2 raw = engram_load_8_fp8<COHERENT_HOST, ALIGN_BYTES>(head_ptr + elem_off);

        const float2 f0 = cvt_e4m3x2_to_f32x2(static_cast<std::uint16_t>(raw.x));
        const float2 f1 = cvt_e4m3x2_to_f32x2(static_cast<std::uint16_t>(raw.x >> 16));
        const float2 f2 = cvt_e4m3x2_to_f32x2(static_cast<std::uint16_t>(raw.y));
        const float2 f3 = cvt_e4m3x2_to_f32x2(static_cast<std::uint16_t>(raw.y >> 16));

        const float v0 = f0.x * scale;
        const float v1 = f0.y * scale;
        const float v2 = f1.x * scale;
        const float v3 = f1.y * scale;
        const float v4 = f2.x * scale;
        const float v5 = f2.y * scale;
        const float v6 = f3.x * scale;
        const float v7 = f3.y * scale;

        float amax = fmaxf(
            fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
            fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
        amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 8));
        amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 1));

        const float out_scale = fmaxf(amax, 1e-10f) * (1.0f / 448.0f);
        const float inv_scale = 1.0f / out_scale;

        uint2 out_u2;
        out_u2.x = cvt_f32x4_to_e4m3x4(
            v0 * inv_scale, v1 * inv_scale, v2 * inv_scale, v3 * inv_scale);
        out_u2.y = cvt_f32x4_to_e4m3x4(
            v4 * inv_scale, v5 * inv_scale, v6 * inv_scale, v7 * inv_scale);

        *reinterpret_cast<uint2*>(dst_row + static_cast<int64_t>(ch) * 128 + hw_lane * 8) = out_u2;
        if (hw_lane == 0) {
            x_scales[static_cast<int64_t>(ch) * T_aligned + t_out] = __float_as_uint(out_scale);
        }
    }
}

// ---------------------------------------------------------------------------
// 5b. Small-T (T <= 16) Native FP8 mma.m16n8k32 Engram WKV Linear (Prequant)
// ---------------------------------------------------------------------------
// Avoids 64-row WGMMA padding and 1-CTA/SM occupancy limits at decode/spec batch
// sizes (T <= 16). Within each CTA, 4 N-warps (64 output rows) x 4 K-warps stride
// K=128 blocks (`kb = kw; kb += 4`) using native SM90 FP8 TensorCore mma.m16n8k32
// (A = W[16,32], B = X^T[32,8]), reduce across the 4 K-warps in shared memory,
// avoid Split-K and TMA descriptors, and honor `max_ctas` via persistent striding.

__device__ __forceinline__ void engram_transpose4x4_u32(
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

__device__ __forceinline__ void engram_mma_m16n8k32_e4m3(
    float (&d)[4],
    std::uint32_t a0, std::uint32_t a1, std::uint32_t a2, std::uint32_t a3,
    std::uint32_t b0, std::uint32_t b1) {
    asm(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int T_TILES, bool USE_PDL, bool CACHE_X_SMEM = false>
__global__ void __launch_bounds__(512) engram_wkv_fp8_small_t_mma_kernel(
    const std::uint8_t* __restrict__ x_fp8,
    const std::uint32_t* __restrict__ x_scales,
    const std::uint8_t* __restrict__ w_fp8,
    ScaleDesc sd,
    std::uint16_t* __restrict__ out,
    int T,
    int T_aligned,
    int N,
    int K) {
    static_assert(T_TILES == 1 || T_TILES == 2);
    static_assert(!CACHE_X_SMEM || T_TILES == 1);
    constexpr int kNW = 4;            // 4 N-warps -> 64 output rows per CTA
    constexpr int kKW = 4;            // 4 K-warps -> 16 warps (512 threads) per CTA
    constexpr int kBN = kNW * 16;     // 64 output rows per CTA

    extern __shared__ std::uint8_t dyn_smem[];
    __shared__ float s_red[kNW][kKW][8][16];

    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int nw = warp & (kNW - 1);   // 0..3
    const int kw = warp >> 2;          // 0..3
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int g = lane >> 2;           // 0..7
    const int tl = lane & 3;           // 0..3

    const int num_tiles = N / kBN;
    const int num_k_blks = K >> 7;     // K / 128

    // Prefetch first tile's first K=128 block (both K=64 halves) before pdl_wait()
    // to overlap HBM weight latency with the upstream pinned-to-FP8 producer kernel.
    const int first_tile = static_cast<int>(blockIdx.x);
    if (first_tile >= num_tiles) {
        if constexpr (USE_PDL) {
            pdl_wait();
        }
        return;
    }
    const int first_n0 = first_tile * kBN + nw * 16;
    uint4 pref_w0_0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 pref_w8_0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 pref_w0_1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 pref_w8_1 = make_uint4(0u, 0u, 0u, 0u);
    if (kw < num_k_blks) {
        const int first_k = kw << 7;
        const std::uint8_t* fw0 = w_fp8 + static_cast<std::int64_t>(first_n0 + g) * K + first_k + tl * 16;
        const std::uint8_t* fw8 = w_fp8 + static_cast<std::int64_t>(first_n0 + g + 8) * K + first_k + tl * 16;
        pref_w0_0 = engram_ld_global_cs_u4(fw0);
        pref_w8_0 = engram_ld_global_cs_u4(fw8);
        pref_w0_1 = engram_ld_global_cs_u4(fw0 + 64);
        pref_w8_1 = engram_ld_global_cs_u4(fw8 + 64);
    }

    if constexpr (USE_PDL) {
        pdl_wait();
    }

    // Cooperatively load and pre-transpose x_fp8 and x_scales once per CTA so
    // persistent tiles and N-warps read activations from SMEM without repeated
    // coherent global loads or warp shuffles.
    uint4* s_xb = reinterpret_cast<uint4*>(dyn_smem);
    float* s_xs = reinterpret_cast<float*>(dyn_smem + static_cast<std::size_t>(num_k_blks) * 2u * 32u * sizeof(uint4));
    if constexpr (CACHE_X_SMEM) {
        for (int kb = warp; kb < num_k_blks; kb += 16) {
            const int k_base = kb << 7;
            uint4 xv0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 xv1 = make_uint4(0u, 0u, 0u, 0u);
            if (g < T) {
                const std::uint8_t* xp = x_fp8 + static_cast<std::int64_t>(g) * K + k_base + tl * 16;
                xv0 = USE_PDL ? ld_global_u4_coherent(xp) : *reinterpret_cast<const uint4*>(xp);
                xv1 = USE_PDL ? ld_global_u4_coherent(xp + 64) : *reinterpret_cast<const uint4*>(xp + 64);
            }
            std::uint32_t b0, b1, b2, b3;
            engram_transpose4x4_u32(xv0.x, xv0.y, xv0.z, xv0.w, tl, b0, b1, b2, b3);
            s_xb[(kb * 2) * 32 + lane] = make_uint4(b0, b1, b2, b3);
            engram_transpose4x4_u32(xv1.x, xv1.y, xv1.z, xv1.w, tl, b0, b1, b2, b3);
            s_xb[(kb * 2 + 1) * 32 + lane] = make_uint4(b0, b1, b2, b3);
            if (lane < 8) {
                const std::uint32_t* xsc_row = x_scales + static_cast<std::int64_t>(kb) * T_aligned;
                s_xs[kb * 8 + lane] = (lane < T)
                    ? __uint_as_float(USE_PDL ? ld_global_u32_coherent(xsc_row + lane) : xsc_row[lane])
                    : 0.0f;
            }
        }
        __syncthreads();
    }

    for (int tile = first_tile; tile < num_tiles; tile += static_cast<int>(gridDim.x)) {
        const int n0 = tile * kBN + nw * 16;
        const std::uint8_t* w_row0 = w_fp8 + static_cast<std::int64_t>(n0 + g) * K + tl * 16;
        const std::uint8_t* w_row8 = w_fp8 + static_cast<std::int64_t>(n0 + g + 8) * K + tl * 16;

        float acc[T_TILES][4];
#pragma unroll
        for (int tt = 0; tt < T_TILES; ++tt) {
            acc[tt][0] = 0.0f;
            acc[tt][1] = 0.0f;
            acc[tt][2] = 0.0f;
            acc[tt][3] = 0.0f;
        }

        // Software-pipelined K-block loop: issue all 4 weight uint4 loads per K=128
        // block together for high HBM memory-level parallelism.
        uint4 cur_w0_0, cur_w8_0, cur_w0_1, cur_w8_1;
        if (kw < num_k_blks) {
            if (tile == first_tile) {
                cur_w0_0 = pref_w0_0;
                cur_w8_0 = pref_w8_0;
                cur_w0_1 = pref_w0_1;
                cur_w8_1 = pref_w8_1;
            } else {
                const int k0 = kw << 7;
                cur_w0_0 = engram_ld_global_cs_u4(w_row0 + k0);
                cur_w8_0 = engram_ld_global_cs_u4(w_row8 + k0);
                cur_w0_1 = engram_ld_global_cs_u4(w_row0 + k0 + 64);
                cur_w8_1 = engram_ld_global_cs_u4(w_row8 + k0 + 64);
            }
        }

        for (int kb = kw; kb < num_k_blks; kb += kKW) {
            const int k_base = kb << 7;
            const float w_scale = load_weight_scale<false>(sd, n0, k_base);

            const int next_kb = kb + kKW;
            uint4 nxt_w0_0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 nxt_w8_0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 nxt_w0_1 = make_uint4(0u, 0u, 0u, 0u);
            uint4 nxt_w8_1 = make_uint4(0u, 0u, 0u, 0u);
            if (next_kb < num_k_blks) {
                const int nk = next_kb << 7;
                nxt_w0_0 = engram_ld_global_cs_u4(w_row0 + nk);
                nxt_w8_0 = engram_ld_global_cs_u4(w_row8 + nk);
                nxt_w0_1 = engram_ld_global_cs_u4(w_row0 + nk + 64);
                nxt_w8_1 = engram_ld_global_cs_u4(w_row8 + nk + 64);
            }

            float sub[T_TILES][4];
#pragma unroll
            for (int tt = 0; tt < T_TILES; ++tt) {
                sub[tt][0] = 0.0f;
                sub[tt][1] = 0.0f;
                sub[tt][2] = 0.0f;
                sub[tt][3] = 0.0f;
            }

            // Half 0 (k_base .. k_base + 63)
            {
                std::uint32_t wa0_0, wa2_0, wa0_1, wa2_1;
                std::uint32_t wa1_0, wa3_0, wa1_1, wa3_1;
                engram_transpose4x4_u32(cur_w0_0.x, cur_w0_0.y, cur_w0_0.z, cur_w0_0.w, tl, wa0_0, wa2_0, wa0_1, wa2_1);
                engram_transpose4x4_u32(cur_w8_0.x, cur_w8_0.y, cur_w8_0.z, cur_w8_0.w, tl, wa1_0, wa3_0, wa1_1, wa3_1);
                if constexpr (CACHE_X_SMEM) {
                    const uint4 xb = s_xb[(kb * 2) * 32 + lane];
                    engram_mma_m16n8k32_e4m3(sub[0], wa0_0, wa1_0, wa2_0, wa3_0, xb.x, xb.y);
                    engram_mma_m16n8k32_e4m3(sub[0], wa0_1, wa1_1, wa2_1, wa3_1, xb.z, xb.w);
                } else {
#pragma unroll
                    for (int tt = 0; tt < T_TILES; ++tt) {
                        const int tok = tt * 8 + g;
                        uint4 xv = make_uint4(0u, 0u, 0u, 0u);
                        if (tok < T) {
                            const std::uint8_t* xp = x_fp8 + static_cast<std::int64_t>(tok) * K + k_base + tl * 16;
                            xv = USE_PDL ? ld_global_u4_coherent(xp)
                                         : *reinterpret_cast<const uint4*>(xp);
                        }
                        std::uint32_t xb0_0, xb1_0, xb0_1, xb1_1;
                        engram_transpose4x4_u32(xv.x, xv.y, xv.z, xv.w, tl, xb0_0, xb1_0, xb0_1, xb1_1);
                        engram_mma_m16n8k32_e4m3(sub[tt], wa0_0, wa1_0, wa2_0, wa3_0, xb0_0, xb1_0);
                        engram_mma_m16n8k32_e4m3(sub[tt], wa0_1, wa1_1, wa2_1, wa3_1, xb0_1, xb1_1);
                    }
                }
            }

            // Half 1 (k_base + 64 .. k_base + 127)
            {
                std::uint32_t wa0_0, wa2_0, wa0_1, wa2_1;
                std::uint32_t wa1_0, wa3_0, wa1_1, wa3_1;
                engram_transpose4x4_u32(cur_w0_1.x, cur_w0_1.y, cur_w0_1.z, cur_w0_1.w, tl, wa0_0, wa2_0, wa0_1, wa2_1);
                engram_transpose4x4_u32(cur_w8_1.x, cur_w8_1.y, cur_w8_1.z, cur_w8_1.w, tl, wa1_0, wa3_0, wa1_1, wa3_1);
                if constexpr (CACHE_X_SMEM) {
                    const uint4 xb = s_xb[(kb * 2 + 1) * 32 + lane];
                    engram_mma_m16n8k32_e4m3(sub[0], wa0_0, wa1_0, wa2_0, wa3_0, xb.x, xb.y);
                    engram_mma_m16n8k32_e4m3(sub[0], wa0_1, wa1_1, wa2_1, wa3_1, xb.z, xb.w);
                } else {
#pragma unroll
                    for (int tt = 0; tt < T_TILES; ++tt) {
                        const int tok = tt * 8 + g;
                        uint4 xv = make_uint4(0u, 0u, 0u, 0u);
                        if (tok < T) {
                            const std::uint8_t* xp = x_fp8 + static_cast<std::int64_t>(tok) * K + k_base + 64 + tl * 16;
                            xv = USE_PDL ? ld_global_u4_coherent(xp)
                                         : *reinterpret_cast<const uint4*>(xp);
                        }
                        std::uint32_t xb0_0, xb1_0, xb0_1, xb1_1;
                        engram_transpose4x4_u32(xv.x, xv.y, xv.z, xv.w, tl, xb0_0, xb1_0, xb0_1, xb1_1);
                        engram_mma_m16n8k32_e4m3(sub[tt], wa0_0, wa1_0, wa2_0, wa3_0, xb0_0, xb1_0);
                        engram_mma_m16n8k32_e4m3(sub[tt], wa0_1, wa1_1, wa2_1, wa3_1, xb0_1, xb1_1);
                    }
                }
            }

            if constexpr (CACHE_X_SMEM) {
                const float xs0 = s_xs[kb * 8 + 2 * tl];
                const float xs1 = s_xs[kb * 8 + 2 * tl + 1];
                const float s0 = w_scale * xs0;
                const float s1 = w_scale * xs1;
                acc[0][0] = __fmaf_rn(sub[0][0], s0, acc[0][0]);
                acc[0][1] = __fmaf_rn(sub[0][1], s1, acc[0][1]);
                acc[0][2] = __fmaf_rn(sub[0][2], s0, acc[0][2]);
                acc[0][3] = __fmaf_rn(sub[0][3], s1, acc[0][3]);
            } else {
                const std::uint32_t* xsc_row = x_scales + static_cast<std::int64_t>(kb) * T_aligned;
#pragma unroll
                for (int tt = 0; tt < T_TILES; ++tt) {
                    const int t0 = tt * 8 + 2 * tl;
                    const int t1 = t0 + 1;
                    const float xs0 = (t0 < T)
                        ? __uint_as_float(USE_PDL ? ld_global_u32_coherent(xsc_row + t0) : xsc_row[t0])
                        : 0.0f;
                    const float xs1 = (t1 < T)
                        ? __uint_as_float(USE_PDL ? ld_global_u32_coherent(xsc_row + t1) : xsc_row[t1])
                        : 0.0f;
                    const float s0 = w_scale * xs0;
                    const float s1 = w_scale * xs1;
                    acc[tt][0] = __fmaf_rn(sub[tt][0], s0, acc[tt][0]);
                    acc[tt][1] = __fmaf_rn(sub[tt][1], s1, acc[tt][1]);
                    acc[tt][2] = __fmaf_rn(sub[tt][2], s0, acc[tt][2]);
                    acc[tt][3] = __fmaf_rn(sub[tt][3], s1, acc[tt][3]);
                }
            }

            cur_w0_0 = nxt_w0_0;
            cur_w8_0 = nxt_w8_0;
            cur_w0_1 = nxt_w0_1;
            cur_w8_1 = nxt_w8_1;
        }

        // Cross-KW FP32 reduction in SMEM and coalesced BF16 output store.
#pragma unroll
        for (int tt = 0; tt < T_TILES; ++tt) {
            s_red[nw][kw][2 * tl][g] = acc[tt][0];
            s_red[nw][kw][2 * tl + 1][g] = acc[tt][1];
            s_red[nw][kw][2 * tl][g + 8] = acc[tt][2];
            s_red[nw][kw][2 * tl + 1][g + 8] = acc[tt][3];
            __syncthreads();

            // Each kw handles 2 tokens (32 lanes = 2 tokens x 16 cols).
            const int t_local = kw * 2 + (lane >> 4);
            const int col = lane & 15;
            const int t_global = tt * 8 + t_local;
            float sum = s_red[nw][0][t_local][col]
                      + s_red[nw][1][t_local][col]
                      + s_red[nw][2][t_local][col]
                      + s_red[nw][3][t_local][col];
            const std::uint32_t b_lo = static_cast<std::uint32_t>(f32_to_bf16_bits(sum));
            const std::uint32_t b_hi = __shfl_down_sync(0xffffffffu, b_lo, 1);
            if ((col & 1) == 0 && t_global < T) {
                std::uint16_t* dst_pair =
                    out + static_cast<std::int64_t>(t_global) * N + n0 + col;
                if ((reinterpret_cast<std::uintptr_t>(dst_pair) & 3u) == 0u) {
                    *reinterpret_cast<std::uint32_t*>(dst_pair) = b_lo | (b_hi << 16);
                } else {
                    dst_pair[0] = static_cast<std::uint16_t>(b_lo);
                    dst_pair[1] = static_cast<std::uint16_t>(b_hi);
                }
            }
            __syncthreads();
        }
    }
}

template <bool USE_PDL>
bool ensure_engram_small_t_smem_attr(int cur_dev) {
    static std::atomic<std::uint64_t> ready_mask{0ull};
    static std::mutex init_mu;
    const std::uint64_t dev_bit =
        (cur_dev >= 0 && cur_dev < 64) ? (1ull << static_cast<unsigned>(cur_dev)) : 0ull;
    if (dev_bit != 0ull && (ready_mask.load(std::memory_order_acquire) & dev_bit) != 0ull) {
        return true;
    }
    std::lock_guard<std::mutex> lock(init_mu);
    if (dev_bit != 0ull && (ready_mask.load(std::memory_order_relaxed) & dev_bit) != 0ull) {
        return true;
    }
    const cudaError_t err = cudaFuncSetAttribute(
        engram_wkv_fp8_small_t_mma_kernel<1, USE_PDL, true>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        65536);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (dev_bit != 0ull) {
        ready_mask.fetch_or(dev_bit, std::memory_order_release);
    }
    return true;
}

void launch_engram_wkv_fp8_small_t_mma(
    const std::uint8_t* x_fp8,
    const std::uint32_t* x_scales,
    const std::uint8_t* w_fp8,
    const ScaleDesc& sd,
    std::uint16_t* out,
    int T,
    int T_aligned,
    int N,
    int K,
    int max_ctas,
    bool use_pdl,
    cudaStream_t stream) {
    const int num_tiles = N / 64;
    const int eff_max_ctas = (max_ctas > 0) ? max_ctas : ((T <= 8 && num_tiles > 132) ? 132 : num_tiles);
    const int grid_x = (eff_max_ctas < num_tiles) ? eff_max_ctas : num_tiles;
    const dim3 grid(static_cast<unsigned>(grid_x), 1u, 1u);
    const dim3 block(512u, 1u, 1u);
    if (T <= 8) {
        const int num_k_blks = K >> 7;
        const std::size_t x_smem_bytes =
            static_cast<std::size_t>(num_k_blks) * (2u * 32u * sizeof(uint4) + 8u * sizeof(float));
        if (x_smem_bytes <= 65536u) {
            int cur_dev = -1;
            if (cudaGetDevice(&cur_dev) != cudaSuccess) {
                (void)cudaGetLastError();
                cur_dev = -1;
            }
            if (use_pdl) {
                if (ensure_engram_small_t_smem_attr<true>(cur_dev)) {
                    launch_sm90_kernel(
                        engram_wkv_fp8_small_t_mma_kernel<1, true, true>, grid, block, x_smem_bytes, stream, 1, true,
                        x_fp8, x_scales, w_fp8, sd, out, T, T_aligned, N, K);
                    return;
                }
            } else {
                if (ensure_engram_small_t_smem_attr<false>(cur_dev)) {
                    engram_wkv_fp8_small_t_mma_kernel<1, false, true><<<grid, block, x_smem_bytes, stream>>>(
                        x_fp8, x_scales, w_fp8, sd, out, T, T_aligned, N, K);
                    return;
                }
            }
        }
        if (use_pdl) {
            launch_sm90_kernel(
                engram_wkv_fp8_small_t_mma_kernel<1, true, false>, grid, block, 0, stream, 1, true,
                x_fp8, x_scales, w_fp8, sd, out, T, T_aligned, N, K);
        } else {
            engram_wkv_fp8_small_t_mma_kernel<1, false, false><<<grid, block, 0, stream>>>(
                x_fp8, x_scales, w_fp8, sd, out, T, T_aligned, N, K);
        }
    } else {
        if (use_pdl) {
            launch_sm90_kernel(
                engram_wkv_fp8_small_t_mma_kernel<2, true, false>, grid, block, 0, stream, 1, true,
                x_fp8, x_scales, w_fp8, sd, out, T, T_aligned, N, K);
        } else {
            engram_wkv_fp8_small_t_mma_kernel<2, false, false><<<grid, block, 0, stream>>>(
                x_fp8, x_scales, w_fp8, sd, out, T, T_aligned, N, K);
        }
    }
}

}  // namespace

void engram_wkv_prepare() {
    prepare_engram_wkv_templates_for_scale<true>();
    prepare_engram_wkv_templates_for_scale<false>();
    int cur_dev = -1;
    if (cudaGetDevice(&cur_dev) != cudaSuccess) {
        (void)cudaGetLastError();
        cur_dev = -1;
    }
    (void)ensure_engram_small_t_smem_attr<true>(cur_dev);
    (void)ensure_engram_small_t_smem_attr<false>(cur_dev);
    (void)cudaGetLastError();
}

std::tuple<at::Tensor, at::Tensor> engram_packed_to_fp8_k128(
    const at::Tensor& packed,
    std::int64_t head_dim,
    const c10::optional<at::Tensor>& row_indices,
    std::int64_t layer_idx) {
    TORCH_CHECK(packed.scalar_type() == at::kByte && packed.dim() == 4,
                "engram_packed_to_fp8_k128: packed must be 4D uint8 [L, T, C, bph]");
    TORCH_CHECK(head_dim > 0 && (head_dim % 128 == 0),
                "engram_packed_to_fp8_k128: head_dim must be positive multiple of 128");
    const int64_t bph = head_dim + head_dim / 32;
    TORCH_CHECK(packed.size(3) == bph,
                "engram_packed_to_fp8_k128: packed last dim mismatch");

    at::Tensor packed_c = packed.contiguous();
    const int64_t L = packed_c.size(0);
    const int64_t T_in = packed_c.size(1);
    const int64_t C = packed_c.size(2);
    TORCH_CHECK(layer_idx >= 0 && layer_idx < L,
                "engram_packed_to_fp8_k128: layer_idx out of range");

    const bool has_indices = row_indices.has_value() && row_indices->defined();
    int device = packed_c.is_cuda() ? packed_c.get_device() : at::cuda::current_device();
    if (!packed_c.is_cuda() && has_indices && row_indices->is_cuda()) {
        device = row_indices->get_device();
    }
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device)).stream();

    at::Tensor idx_c;
    bool idx_is_i64 = false;
    int64_t T_out = T_in;
    if (has_indices) {
        idx_c = row_indices->contiguous();
        TORCH_CHECK(idx_c.is_cuda() && idx_c.dim() == 1,
                    "engram_packed_to_fp8_k128: row_indices must be 1D CUDA tensor");
        TORCH_CHECK(idx_c.get_device() == device,
                    "engram_packed_to_fp8_k128: row_indices must be on same CUDA device as packed");
        TORCH_CHECK(idx_c.scalar_type() == at::kInt || idx_c.scalar_type() == at::kLong,
                    "engram_packed_to_fp8_k128: row_indices must be int32 or int64");
        idx_is_i64 = (idx_c.scalar_type() == at::kLong);
        T_out = idx_c.size(0);
    }

    const int64_t K = C * head_dim;
    const int64_t T_aligned = ((T_out + 127) / 128) * 128;
    auto u8_opts = at::TensorOptions().dtype(at::kByte).device(at::kCUDA, device);
    auto i32_opts = at::TensorOptions().dtype(at::kInt).device(at::kCUDA, device);
    at::Tensor x_fp8 = at::empty({T_out, K}, u8_opts);
    at::Tensor x_scales = at::empty({K / 128, T_aligned}, i32_opts);
    if (T_out == 0 || C == 0) {
        return std::make_tuple(x_fp8, x_scales);
    }
    if (T_in == 0) {
        x_fp8.zero_();
        x_scales.zero_();
        return std::make_tuple(x_fp8, x_scales);
    }

    bool packed_is_pinned = false;
    const auto* packed_ptr =
        static_cast<const std::uint8_t*>(resolve_device_accessible_ptr(packed_c, packed_is_pinned));

    const void* idx_ptr = has_indices ? idx_c.data_ptr() : nullptr;
    auto* x_fp8_ptr = reinterpret_cast<std::uint8_t*>(x_fp8.data_ptr());
    auto* x_sc_ptr = reinterpret_cast<std::uint32_t*>(x_scales.data_ptr());
    const dim3 grid(static_cast<unsigned>(T_aligned), 1u, 1u);
    const std::uintptr_t base_addr = reinterpret_cast<std::uintptr_t>(packed_ptr);

    auto dispatch = [&](auto coh_tag, auto hi_tag, auto i64_tag) {
        constexpr bool COH = decltype(coh_tag)::value;
        constexpr bool HI = decltype(hi_tag)::value;
        constexpr bool I64 = decltype(i64_tag)::value;
        if (head_dim == 256 && (base_addr & 7u) == 0u) {
            engram_packed_to_fp8_k128_hd256_kernel<COH, HI, I64><<<grid, 256, 0, stream>>>(
                packed_ptr, idx_ptr, x_fp8_ptr, x_sc_ptr, layer_idx, T_in, T_out, T_aligned, static_cast<int>(C));
        } else if ((bph & 7) == 0 && (base_addr & 7u) == 0u) {
            engram_packed_to_fp8_k128_generic_kernel<COH, 8, HI, I64><<<grid, 256, 0, stream>>>(
                packed_ptr, idx_ptr, x_fp8_ptr, x_sc_ptr, layer_idx, T_in, T_out, T_aligned,
                static_cast<int>(C), static_cast<int>(head_dim), static_cast<int>(bph));
        } else if ((bph & 3) == 0 && (base_addr & 3u) == 0u) {
            engram_packed_to_fp8_k128_generic_kernel<COH, 4, HI, I64><<<grid, 256, 0, stream>>>(
                packed_ptr, idx_ptr, x_fp8_ptr, x_sc_ptr, layer_idx, T_in, T_out, T_aligned,
                static_cast<int>(C), static_cast<int>(head_dim), static_cast<int>(bph));
        } else if ((bph & 1) == 0 && (base_addr & 1u) == 0u) {
            engram_packed_to_fp8_k128_generic_kernel<COH, 2, HI, I64><<<grid, 256, 0, stream>>>(
                packed_ptr, idx_ptr, x_fp8_ptr, x_sc_ptr, layer_idx, T_in, T_out, T_aligned,
                static_cast<int>(C), static_cast<int>(head_dim), static_cast<int>(bph));
        } else {
            engram_packed_to_fp8_k128_generic_kernel<COH, 1, HI, I64><<<grid, 256, 0, stream>>>(
                packed_ptr, idx_ptr, x_fp8_ptr, x_sc_ptr, layer_idx, T_in, T_out, T_aligned,
                static_cast<int>(C), static_cast<int>(head_dim), static_cast<int>(bph));
        }
    };

    if (packed_is_pinned) {
        if (!has_indices) dispatch(std::true_type{}, std::false_type{}, std::false_type{});
        else if (!idx_is_i64) dispatch(std::true_type{}, std::true_type{}, std::false_type{});
        else dispatch(std::true_type{}, std::true_type{}, std::true_type{});
    } else {
        if (!has_indices) dispatch(std::false_type{}, std::false_type{}, std::false_type{});
        else if (!idx_is_i64) dispatch(std::false_type{}, std::true_type{}, std::false_type{});
        else dispatch(std::false_type{}, std::true_type{}, std::true_type{});
    }
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "engram_packed_to_fp8_k128 launch failed");
    return std::make_tuple(x_fp8, x_scales);
}

at::Tensor engram_wkv_fp8_linear_prequant(
    const at::Tensor& x_fp8,
    const at::Tensor& x_scales,
    const at::Tensor& weight,
    const at::Tensor& weight_scale,
    const c10::optional<at::Tensor>& out,
    std::int64_t max_ctas) {
    TORCH_CHECK(x_fp8.is_cuda() && x_scales.is_cuda() && weight.is_cuda() && weight_scale.is_cuda(),
                "engram_wkv_fp8_linear_prequant: inputs must be on CUDA");
    const int device = x_fp8.get_device();
    TORCH_CHECK(x_scales.get_device() == device && weight.get_device() == device &&
                    weight_scale.get_device() == device,
                "engram_wkv_fp8_linear_prequant: all input tensors must reside on the same CUDA device");
    TORCH_CHECK(
        (x_fp8.scalar_type() == at::kByte || x_fp8.scalar_type() == at::kFloat8_e4m3fn) && x_fp8.dim() == 2,
        "engram_wkv_fp8_linear_prequant: x_fp8 must be 2D CUDA uint8 or float8_e4m3fn");
    TORCH_CHECK(
        (x_scales.scalar_type() == at::kInt || x_scales.scalar_type() == at::kFloat) && x_scales.dim() == 2,
        "engram_wkv_fp8_linear_prequant: x_scales must be 2D CUDA int32 or float32");
    TORCH_CHECK(weight.scalar_type() == at::kFloat8_e4m3fn && weight.dim() == 2,
                "engram_wkv_fp8_linear_prequant: weight must be 2D CUDA float8_e4m3fn");

    const int64_t T = x_fp8.size(0);
    const int64_t K = x_fp8.size(1);
    const int64_t N = weight.size(0);
    TORCH_CHECK(weight.size(1) == K, "engram_wkv_fp8_linear_prequant: weight K mismatch");
    TORCH_CHECK(N > 0 && (N % 128 == 0) && K > 0 && (K % 256 == 0),
                "engram_wkv_fp8_linear_prequant: N must be divisible by 128 and K by 256");

    const int64_t T_aligned = x_scales.size(1);
    TORCH_CHECK(x_scales.size(0) == K / 128 && T_aligned >= T && (T_aligned % 128 == 0),
                "engram_wkv_fp8_linear_prequant: x_scales shape mismatch");

    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    at::Tensor dst = (out.has_value() && out->defined())
                         ? *out
                         : at::empty({T, N}, at::TensorOptions().dtype(at::kBFloat16).device(at::kCUDA, device));
    TORCH_CHECK(dst.is_cuda() && dst.get_device() == device && dst.is_contiguous() &&
                    dst.scalar_type() == at::kBFloat16 && dst.dim() == 2 &&
                    dst.size(0) == T && dst.size(1) == N,
                "engram_wkv_fp8_linear_prequant: invalid out tensor");
    if (T == 0) return dst;

    at::Tensor x_c = x_fp8.contiguous();
    at::Tensor xs_c = x_scales.contiguous();
    at::Tensor w_c = weight.contiguous();
    at::Tensor ws_c = weight_scale.contiguous();
    // Ensure 16-byte TMA & vector-load alignment even for sliced contiguous views.
    if ((reinterpret_cast<std::uintptr_t>(x_c.data_ptr()) & 15u) != 0u) {
        x_c = x_c.clone();
    }
    if ((reinterpret_cast<std::uintptr_t>(w_c.data_ptr()) & 15u) != 0u) {
        w_c = w_c.clone();
    }
    if ((reinterpret_cast<std::uintptr_t>(xs_c.data_ptr()) & 15u) != 0u) {
        xs_c = xs_c.clone();
    }
    if ((reinterpret_cast<std::uintptr_t>(ws_c.data_ptr()) & 15u) != 0u) {
        ws_c = ws_c.clone();
    }

    ScaleDesc sd{};
    const bool is_e8m0 = parse_scale_desc(ws_c, static_cast<int>(N), static_cast<int>(K), sd);
    const bool prealigned = (!is_e8m0 && sd.is_transposed_k128);
    const bool native_blk128 = (!is_e8m0 && !sd.is_transposed_k128 && sd.bk_shift == 7 && sd.bn_shift == 7);
    TORCH_CHECK(
        prealigned || native_blk128,
        "engram_wkv_fp8_linear_prequant requires prealigned K128 or native 128x128 FP32 weight_scale");

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device)).stream();
    const auto* x_sc_ptr = reinterpret_cast<const std::uint32_t*>(xs_c.data_ptr());
    auto* out_ptr = reinterpret_cast<std::uint16_t*>(dst.data_ptr());

    if (T <= 16) {
        launch_engram_wkv_fp8_small_t_mma(
            reinterpret_cast<const std::uint8_t*>(x_c.data_ptr()),
            x_sc_ptr,
            reinterpret_cast<const std::uint8_t*>(w_c.data_ptr()),
            sd,
            out_ptr,
            static_cast<int>(T),
            static_cast<int>(T_aligned),
            static_cast<int>(N),
            static_cast<int>(K),
            static_cast<int>(max_ctas),
            true,
            stream);
        TORCH_CHECK(cudaGetLastError() == cudaSuccess, "engram_wkv_fp8_linear_prequant small-T launch failed");
        return dst;
    }

    const CUtensorMap amap = make_fp8_tma_map(x_c.data_ptr(), static_cast<int>(T), static_cast<int>(K), 64, 128);
    const CUtensorMap wmap = make_fp8_tma_map(w_c.data_ptr(), static_cast<int>(N), static_cast<int>(K), 64, 128);

    // WGMMA epilogue writes 16-byte vectors; stage through an aligned scratch buffer
    // if a caller supplies a contiguous BF16 view whose base pointer is not 16-byte aligned.
    const bool dst_unaligned_16 = (reinterpret_cast<std::uintptr_t>(out_ptr) & 15u) != 0u;
    at::Tensor dst_work;
    std::uint16_t* wgmma_out_ptr = out_ptr;
    if (dst_unaligned_16) {
        dst_work = at::empty({T, N}, dst.options());
        wgmma_out_ptr = reinterpret_cast<std::uint16_t*>(dst_work.data_ptr());
    }

    if (prealigned) {
        launch_engram_ws_blk128_tiles<true>(
            amap, wmap, x_sc_ptr, sd, wgmma_out_ptr,
            static_cast<int>(T), static_cast<int>(T_aligned),
            static_cast<int>(N), static_cast<int>(K),
            static_cast<int>(max_ctas), true, stream);
    } else {
        launch_engram_ws_blk128_tiles<false>(
            amap, wmap, x_sc_ptr, sd, wgmma_out_ptr,
            static_cast<int>(T), static_cast<int>(T_aligned),
            static_cast<int>(N), static_cast<int>(K),
            static_cast<int>(max_ctas), true, stream);
    }
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "engram_wkv_fp8_linear_prequant launch failed");
    if (dst_unaligned_16) {
        dst.copy_(dst_work);
    }
    return dst;
}

at::Tensor engram_wkv_fp8_linear(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& weight_scale,
    const c10::optional<at::Tensor>& out,
    std::int64_t max_ctas) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda() && weight_scale.is_cuda(),
                "engram_wkv_fp8_linear: inputs must be on CUDA");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.dim() == 2,
                "engram_wkv_fp8_linear: x must be 2D CUDA bfloat16");
    TORCH_CHECK(weight.scalar_type() == at::kFloat8_e4m3fn && weight.dim() == 2,
                "engram_wkv_fp8_linear: weight must be 2D CUDA float8_e4m3fn");

    const int64_t T = x.size(0);
    const int64_t K = x.size(1);
    const int64_t N = weight.size(0);
    TORCH_CHECK(weight.size(1) == K, "engram_wkv_fp8_linear: weight K mismatch");
    TORCH_CHECK(N > 0 && (N % 128 == 0) && K > 0 && (K % 256 == 0),
                "engram_wkv_fp8_linear: N must be divisible by 128 and K by 256");

    const int device = x.get_device();
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    at::Tensor dst = (out.has_value() && out->defined())
                         ? *out
                         : at::empty({T, N}, x.options());
    TORCH_CHECK(dst.is_cuda() && dst.is_contiguous() && dst.scalar_type() == at::kBFloat16 &&
                    dst.dim() == 2 && dst.size(0) == T && dst.size(1) == N,
                "engram_wkv_fp8_linear: invalid out tensor");
    if (T == 0) return dst;

    at::Tensor x_c = x.contiguous();
    at::Tensor w_c = weight.contiguous();
    at::Tensor s_c = weight_scale.contiguous();

    ScaleDesc sd{};
    const bool is_e8m0 = parse_scale_desc(s_c, static_cast<int>(N), static_cast<int>(K), sd);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device)).stream();
    auto* out_ptr = reinterpret_cast<std::uint16_t*>(dst.data_ptr());

    if (is_e8m0) {
        launch_engram_wkv_fp8_impl<true>(
            x_c, w_c, sd, out_ptr, static_cast<int>(T), static_cast<int>(N), static_cast<int>(K),
            static_cast<int>(max_ctas), stream);
    } else {
        launch_engram_wkv_fp8_impl<false>(
            x_c, w_c, sd, out_ptr, static_cast<int>(T), static_cast<int>(N), static_cast<int>(K),
            static_cast<int>(max_ctas), stream);
    }
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "engram_wkv_fp8_linear launch failed");
    return dst;
}

void engram_wait_and_packed_to_fp8_k128_pinned(
    const at::Tensor& packed_pin,
    const c10::optional<at::Tensor>& mask_pin,
    const at::Tensor& ready_flags_pin,
    const at::Tensor& target_seq_dev,
    const at::Tensor& num_active_dev,
    const at::Tensor& out_fp8,
    const at::Tensor& out_scales,
    const c10::optional<at::Tensor>& out_mask,
    std::int64_t head_dim,
    std::int64_t layer_idx,
    const c10::optional<at::Tensor>& row_map = c10::nullopt,
    const c10::optional<at::Tensor>& gather_flags = c10::nullopt) {
    constexpr const char* kOp = "engram_wait_and_packed_to_fp8_k128_pinned";
    TORCH_CHECK(head_dim == 256, kOp, ": requires head_dim=256");
    TORCH_CHECK(packed_pin.device().is_cpu() && packed_pin.is_contiguous() &&
                    packed_pin.scalar_type() == at::kByte && packed_pin.dim() == 4,
                kOp, ": packed_pin must be contiguous 4D CPU pinned uint8 [L, T_cap, C, 264]");
    TORCH_CHECK(packed_pin.size(3) == 264, kOp, ": packed_pin.size(3) must be 264");
    TORCH_CHECK(layer_idx >= 0 && layer_idx < packed_pin.size(0),
                kOp, ": layer_idx out of range");

    const int64_t T_cap = packed_pin.size(1);
    const int64_t C = packed_pin.size(2);
    const int64_t K = C * head_dim;

    TORCH_CHECK(out_fp8.is_cuda() && out_fp8.is_contiguous() && out_fp8.dim() == 2 &&
                    (out_fp8.scalar_type() == at::kByte || out_fp8.scalar_type() == at::kFloat8_e4m3fn) &&
                    out_fp8.size(1) == K,
                kOp, ": invalid out_fp8");
    const int64_t bucket_rows = out_fp8.size(0);
    const int64_t T_aligned = ((bucket_rows + 127) / 128) * 128;
    TORCH_CHECK(out_scales.is_cuda() && out_scales.is_contiguous() && out_scales.dim() == 2 &&
                    (out_scales.scalar_type() == at::kInt || out_scales.scalar_type() == at::kFloat) &&
                    out_scales.size(0) == K / 128 && out_scales.size(1) == T_aligned,
                kOp, ": invalid out_scales");

    const int device = out_fp8.get_device();
    TORCH_CHECK(out_scales.get_device() == device,
                kOp, ": out_scales device mismatch");
    TORCH_CHECK(ready_flags_pin.device().is_cpu() && ready_flags_pin.is_contiguous() &&
                    (ready_flags_pin.scalar_type() == at::kInt ||
                     ready_flags_pin.scalar_type() == at::kUInt32) &&
                    ready_flags_pin.numel() > layer_idx,
                kOp, ": invalid ready_flags_pin");
    TORCH_CHECK(target_seq_dev.is_contiguous() &&
                    (target_seq_dev.scalar_type() == at::kInt ||
                     target_seq_dev.scalar_type() == at::kUInt32) &&
                    target_seq_dev.numel() >= 1 &&
                    (target_seq_dev.is_cuda() ? (target_seq_dev.get_device() == device)
                                              : target_seq_dev.device().is_cpu()),
                kOp, ": invalid target_seq_dev");
    TORCH_CHECK(num_active_dev.is_contiguous() &&
                    num_active_dev.scalar_type() == at::kInt &&
                    num_active_dev.numel() >= 1 &&
                    (num_active_dev.is_cuda() ? (num_active_dev.get_device() == device)
                                              : num_active_dev.device().is_cpu()),
                kOp, ": invalid num_active_dev");
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device)).stream();

    const std::uint8_t* packed_ptr = nullptr;
    if (packed_pin.numel() > 0) {
        packed_ptr = static_cast<const std::uint8_t*>(
            resolve_pinned_host_ptr(packed_pin, kOp, "packed_pin"));
        if (bucket_rows > 0 && C > 0) {
            check_ptr_aligned(packed_ptr, 8u, kOp, "packed_pin");
        }
    }
    if (bucket_rows > 0 && K > 0) {
        check_ptr_aligned(out_fp8.data_ptr(), 8u, kOp, "out_fp8");
        check_ptr_aligned(out_scales.data_ptr(), 4u, kOp, "out_scales");
    }

    const auto* flags_ptr = static_cast<const std::uint32_t*>(
        resolve_pinned_host_ptr(ready_flags_pin, kOp, "ready_flags_pin"));
    check_ptr_aligned(flags_ptr, 4u, kOp, "ready_flags_pin");
    const auto* target_ptr = static_cast<const std::uint32_t*>(
        resolve_same_device_or_pinned_ptr(target_seq_dev, device, kOp, "target_seq_dev"));
    check_ptr_aligned(target_ptr, 4u, kOp, "target_seq_dev");
    const auto* n_active_ptr = static_cast<const std::int32_t*>(
        resolve_same_device_or_pinned_ptr(num_active_dev, device, kOp, "num_active_dev"));
    check_ptr_aligned(n_active_ptr, 4u, kOp, "num_active_dev");

    const std::uint8_t* mask_pin_ptr = nullptr;
    int64_t mask_pin_len = 0;
    if (mask_pin.has_value() && mask_pin->defined()) {
        TORCH_CHECK(mask_pin->device().is_cpu() && mask_pin->is_contiguous() &&
                        (mask_pin->scalar_type() == at::kBool || mask_pin->scalar_type() == at::kByte),
                    kOp, ": mask_pin must be contiguous CPU pinned bool/uint8");
        mask_pin_len = mask_pin->numel();
        if (mask_pin_len > 0) {
            mask_pin_ptr = static_cast<const std::uint8_t*>(
                resolve_pinned_host_ptr(*mask_pin, kOp, "mask_pin"));
        }
    }

    std::uint8_t* out_mask_ptr = nullptr;
    if (out_mask.has_value() && out_mask->defined()) {
        TORCH_CHECK(out_mask->is_cuda() && out_mask->get_device() == device &&
                        out_mask->is_contiguous() &&
                        (out_mask->scalar_type() == at::kBool || out_mask->scalar_type() == at::kByte) &&
                        out_mask->numel() >= bucket_rows,
                    kOp, ": invalid out_mask");
        out_mask_ptr = static_cast<std::uint8_t*>(out_mask->data_ptr());
    }

    const std::int32_t* row_map_ptr = nullptr;
    if (row_map.has_value() && row_map->defined()) {
        TORCH_CHECK(row_map->is_cuda() && row_map->get_device() == device &&
                        row_map->is_contiguous() &&
                        row_map->scalar_type() == at::kInt && row_map->numel() >= bucket_rows,
                    kOp, ": invalid row_map");
        row_map_ptr = row_map->data_ptr<std::int32_t>();
        if (bucket_rows > 0) {
            check_ptr_aligned(row_map_ptr, 4u, kOp, "row_map");
        }
    }
    const std::int32_t* gflags_ptr = nullptr;
    if (gather_flags.has_value() && gather_flags->defined()) {
        TORCH_CHECK(gather_flags->is_cuda() && gather_flags->get_device() == device &&
                        gather_flags->is_contiguous() &&
                        gather_flags->scalar_type() == at::kInt && gather_flags->numel() >= 1,
                    kOp, ": invalid gather_flags");
        gflags_ptr = gather_flags->data_ptr<std::int32_t>();
        check_ptr_aligned(gflags_ptr, 4u, kOp, "gather_flags");
    }

    if (bucket_rows > 0) {
        const void* fp8_ptr = out_fp8.data_ptr();
        const void* sc_ptr = out_scales.data_ptr();
        const std::size_t fp8_bytes = static_cast<std::size_t>(bucket_rows) * static_cast<std::size_t>(K);
        const std::size_t sc_bytes =
            static_cast<std::size_t>(K / 128) * static_cast<std::size_t>(T_aligned) * sizeof(std::uint32_t);
        const std::size_t mask_bytes =
            (out_mask_ptr != nullptr) ? static_cast<std::size_t>(bucket_rows) : 0u;
        TORCH_CHECK(
            !byte_ranges_overlap(fp8_ptr, fp8_bytes, sc_ptr, sc_bytes),
            kOp, ": out_fp8 overlaps out_scales");
        TORCH_CHECK(
            !byte_ranges_overlap(fp8_ptr, fp8_bytes, out_mask_ptr, mask_bytes),
            kOp, ": out_mask overlaps out_fp8");
        TORCH_CHECK(
            !byte_ranges_overlap(sc_ptr, sc_bytes, out_mask_ptr, mask_bytes),
            kOp, ": out_mask overlaps out_scales");
        auto check_dev_read_disjoint = [&](const void* rptr, std::size_t rbytes, const char* rname) {
            TORCH_CHECK(
                !byte_ranges_overlap(fp8_ptr, fp8_bytes, rptr, rbytes),
                kOp, ": out_fp8 overlaps ", rname);
            TORCH_CHECK(
                !byte_ranges_overlap(sc_ptr, sc_bytes, rptr, rbytes),
                kOp, ": out_scales overlaps ", rname);
            TORCH_CHECK(
                !byte_ranges_overlap(out_mask_ptr, mask_bytes, rptr, rbytes),
                kOp, ": out_mask overlaps ", rname);
        };
        if (target_seq_dev.is_cuda()) {
            check_dev_read_disjoint(target_ptr, sizeof(std::uint32_t), "target_seq_dev");
        }
        if (num_active_dev.is_cuda()) {
            check_dev_read_disjoint(n_active_ptr, sizeof(std::int32_t), "num_active_dev");
        }
        if (row_map_ptr != nullptr) {
            check_dev_read_disjoint(
                row_map_ptr, static_cast<std::size_t>(bucket_rows) * sizeof(std::int32_t), "row_map");
        }
        if (gflags_ptr != nullptr) {
            check_dev_read_disjoint(gflags_ptr, sizeof(std::int32_t), "gather_flags");
        }
    }

    const std::uint64_t wait_timeout_ns = read_engram_gpu_wait_timeout_ns();

    engram_wait_host_flag_kernel<<<1, 32, 0, stream>>>(
        flags_ptr + layer_idx, target_ptr, wait_timeout_ns);

    if (bucket_rows > 0) {
        engram_packed_to_fp8_k128_pinned_dynamic_hd256_kernel<<<static_cast<unsigned>(bucket_rows), 256, 0, stream>>>(
            packed_ptr,
            mask_pin_ptr,
            flags_ptr + layer_idx,
            target_ptr,
            n_active_ptr,
            reinterpret_cast<std::uint8_t*>(out_fp8.data_ptr()),
            reinterpret_cast<std::uint32_t*>(out_scales.data_ptr()),
            out_mask_ptr,
            row_map_ptr,
            gflags_ptr,
            layer_idx,
            T_cap,
            mask_pin_len,
            bucket_rows,
            T_aligned,
            static_cast<int>(C));
    }
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, kOp, " launch failed");
}

TORCH_LIBRARY_FRAGMENT(keel_deepseek_v41, m) {
    m.def(
        "engram_wait_and_packed_to_fp8_k128_pinned("
        "Tensor packed_pin, Tensor? mask_pin, Tensor ready_flags_pin, "
        "Tensor target_seq_dev, Tensor num_active_dev, Tensor(a!) out_fp8, "
        "Tensor(b!) out_scales, Tensor(c!)? out_mask, int head_dim, int layer_idx, "
        "Tensor? row_map=None, Tensor? gather_flags=None) -> ()");
    m.impl("engram_wait_and_packed_to_fp8_k128_pinned", &engram_wait_and_packed_to_fp8_k128_pinned);
}

}  // namespace keel_deepseek_v41
