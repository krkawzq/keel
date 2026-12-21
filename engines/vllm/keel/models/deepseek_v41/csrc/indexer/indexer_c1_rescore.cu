// SM90a Lightning Indexer C1 candidate-only rescore kernels.
//
// Reads vLLM's planar 68 B/token MXFP4 paged `index_k_cache` directly into registers,
// folds E2M1 nibbles to E4M3 via `prmt.b32`, scores 64 candidate positions x 32 heads
// per WGMMA (`m64n32k32.f32.e4m3.e4m3`), applies per-head ReLU + weighted sum via
// 4-lane quad shuffle, and selects deterministic top-512 logical token positions.

#include "indexer/indexer_c1_rescore.h"
#include "indexer/indexer_select.cuh"
#include "indexer/indexer_tp_exchange.h"
#include "indexer/indexer_wgmma.cuh"

#include <cuda_fp16.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <unordered_set>

namespace keel_deepseek_v41::indexer {
namespace {

inline constexpr int kMaxCachedBlocks = 2048;
inline constexpr int kMaxSplits = 128;
inline constexpr int kMergeThreads = 1024;
inline constexpr int kMergeStageCap = 16384;
inline constexpr int kMergeCollectCap = 2048;
inline constexpr int kMergeHistBins = 4096;

__host__ __device__ constexpr std::size_t align_up_bytes(std::size_t n, std::size_t a) {
    return ((n + a - 1) / a) * a;
}

__host__ __device__ inline bool is_pow2(std::int32_t v) {
    return v > 0 && (v & (v - 1)) == 0;
}

__device__ __forceinline__ int ctz_u32(std::uint32_t v) {
    return __ffs(static_cast<int>(v)) - 1;
}

__host__ inline std::int32_t split_slot_stride(std::int32_t max_cand_blocks, std::int32_t splits) {
    const std::int32_t chunk = (max_cand_blocks + splits - 1) / splits;
    const std::int32_t max_tokens_in_split = chunk * kCandidateBlockSize;
    return std::min<std::int32_t>(kTopK, std::max<std::int32_t>(1, max_tokens_in_split));
}

// Build 128B-swizzled E4M3 Q panel [32 heads x 128 channels] in shared memory
// matching `direct_slot_channel(step, slot)` and scale head weights by 2^(emax - 127).
// Called convergently by 128 threads (t in 0..127).
__device__ void build_q_smem(std::uint8_t* q_panel,
                             float* weights_smem,
                             const FoldTable& fold,
                             const IndexerC1RescoreParams& p,
                             std::int32_t row,
                             int t) {
    const int head = t >> 2;    // 0..31
    const int k_step = t & 3;   // 0..3

    const std::uint8_t* q_row = p.q_packed + static_cast<std::int64_t>(row) * p.q_packed_row_stride;
    const std::uint32_t* s_row = p.q_scales + static_cast<std::int64_t>(row) * p.q_scales_row_stride;
    const float* w_row = p.weights + static_cast<std::int64_t>(row) * p.weights_row_stride;

    const std::uint32_t sw = s_row[head];
    const std::uint32_t emax = max_scale_exp(sw);

    const std::uint8_t* q_head = q_row + head * kPackedBytesPerHead;
    uint4 all[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        all[g] = *reinterpret_cast<const uint4*>(q_head + g * 16);
    }

    auto nibble_at = [&](int channel) -> std::uint32_t {
        const int g = channel >> 5;
        uint4 v;
        if (g == 0) v = all[0];
        else if (g == 1) v = all[1];
        else if (g == 2) v = all[2];
        else v = all[3];
        const int in_group = channel & 31;
        const int wi = in_group >> 3;
        std::uint32_t word;
        if (wi == 0) word = v.x;
        else if (wi == 1) word = v.y;
        else if (wi == 2) word = v.z;
        else word = v.w;
        return (word >> (4 * (in_group & 7))) & 0xfu;
    };

    std::uint32_t out[8];
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        std::uint32_t packed = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int ch = direct_slot_channel(k_step, 4 * w + j);
            const int g = ch >> 5;
            const std::uint32_t diff = scale_diff_clamped(sw, emax, g);
            const std::uint32_t lo = fold.lo[diff];
            const std::uint32_t hi = fold.hi[diff];
            const std::uint32_t code = nibble_at(ch);
            const std::uint32_t mag = code & 7u;
            std::uint32_t byte = ((mag < 4u ? lo : hi) >> (8 * (mag & 3u))) & 0xffu;
            if (code & 8u) byte |= 0x80u;
            packed |= byte << (8 * j);
        }
        out[w] = packed;
    }

    *reinterpret_cast<uint4*>(q_panel + swizzle128(head, 32 * k_step)) =
        make_uint4(out[0], out[1], out[2], out[3]);
    *reinterpret_cast<uint4*>(q_panel + swizzle128(head, 32 * k_step + 16)) =
        make_uint4(out[4], out[5], out[6], out[7]);

    if (k_step == 0) {
        weights_smem[head] = w_row[head] * ue8m0_to_float(emax);
    }
}

struct RawTile {
    uint4 d0;
    uint4 d1;
    std::uint32_t s0;
    std::uint32_t s1;
    std::uint32_t pos0;
    std::uint32_t pos1;
    bool valid0;
    bool valid1;
};

struct Fragment {
    std::uint32_t a[4][4];
    float scale0;
    float scale1;
    std::uint32_t pos0;
    std::uint32_t pos1;
    bool valid0;
    bool valid1;
};

__device__ __forceinline__ void pin_fragment(Fragment& f) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            asm volatile("" : "+r"(f.a[i][j]) :: "memory");
        }
    }
}

__device__ __forceinline__ void pin_accum(float (&acc)[16]) {
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        asm volatile("" : "+f"(acc[i]) :: "memory");
    }
}

// Fast path for pre-resolved power-of-2 pages: avoids page-table pointer chasing in the hot loop.
__device__ __forceinline__ void load_k_block_preresolved(const IndexerC1RescoreParams& p,
                                                         std::uint32_t page_mask,
                                                         std::int64_t scale_plane_offset,
                                                         std::uint32_t blk,
                                                         std::int32_t phys,
                                                         bool blk_ok,
                                                         std::uint32_t tok_in_blk,
                                                         std::uint32_t causal_limit,
                                                         int cq,
                                                         std::uint32_t& out_pos,
                                                         bool& out_valid,
                                                         uint4& out_data,
                                                         std::uint32_t& out_scale) {
    out_pos = 0u;
    out_valid = false;
    out_data = make_uint4(0u, 0u, 0u, 0u);
    out_scale = 0u;
    if (!blk_ok) return;

    const std::uint32_t blk_base = blk * kCandidateBlockSize;
    out_pos = blk_base + tok_in_blk;
    out_valid = out_pos < causal_limit;
    if (!out_valid) return;

    const std::uint32_t in_page = (blk_base & page_mask) + tok_in_blk;
    const std::uint8_t* page_ptr =
        p.k_cache + static_cast<std::int64_t>(phys) * p.k_page_stride_bytes;
    out_data = ldcs_u4(reinterpret_cast<const uint4*>(
        page_ptr + static_cast<std::int64_t>(in_page) * kPackedBytesPerHead + cq * 16));
    out_scale = ldcs_u32(reinterpret_cast<const std::uint32_t*>(
        page_ptr + scale_plane_offset + static_cast<std::int64_t>(in_page) * 4));
}

// General path when candidates exceed SMEM cache or page size is not a power of 2 >= 8.
template <bool Pow2Page>
__device__ __forceinline__ void load_k_block_lane(const IndexerC1RescoreParams& p,
                                                  const std::int32_t* req_pages,
                                                  std::uint32_t page_shift,
                                                  std::uint32_t page_mask,
                                                  std::int64_t scale_plane_offset,
                                                  std::int32_t blk,
                                                  bool blk_ok,
                                                  std::uint32_t tok_in_blk,
                                                  std::uint32_t causal_limit,
                                                  int cq,
                                                  std::uint32_t& out_pos,
                                                  bool& out_valid,
                                                  uint4& out_data,
                                                  std::uint32_t& out_scale) {
    out_pos = 0u;
    out_valid = false;
    out_data = make_uint4(0u, 0u, 0u, 0u);
    out_scale = 0u;
    if (!blk_ok) return;

    const std::uint32_t blk_base = static_cast<std::uint32_t>(blk) * kCandidateBlockSize;
    out_pos = blk_base + tok_in_blk;
    out_valid = out_pos < causal_limit;

    if constexpr (Pow2Page) {
        const std::uint32_t page_idx = blk_base >> page_shift;
        if (page_idx >= static_cast<std::uint32_t>(p.max_pages)) {
            out_valid = false;
            return;
        }
        const std::int32_t phys = rescore_load_phys_page(req_pages, page_idx, p.max_pages);
        if (phys < 0 || phys >= p.num_pages) {
            out_valid = false;
            return;
        }
        if (!out_valid) return;
        const std::uint32_t in_page = (blk_base & page_mask) + tok_in_blk;
        const std::uint8_t* page_ptr =
            p.k_cache + static_cast<std::int64_t>(phys) * p.k_page_stride_bytes;
        out_data = ldcs_u4(reinterpret_cast<const uint4*>(
            page_ptr + static_cast<std::int64_t>(in_page) * kPackedBytesPerHead + cq * 16));
        out_scale = ldcs_u32(reinterpret_cast<const std::uint32_t*>(
            page_ptr + scale_plane_offset + static_cast<std::int64_t>(in_page) * 4));
    } else {
        if (!out_valid) return;
        const std::uint32_t page_idx = out_pos / static_cast<std::uint32_t>(p.tokens_per_page);
        if (page_idx >= static_cast<std::uint32_t>(p.max_pages)) {
            out_valid = false;
            return;
        }
        const std::int32_t phys = rescore_load_phys_page(req_pages, page_idx, p.max_pages);
        if (phys < 0 || phys >= p.num_pages) {
            out_valid = false;
            return;
        }
        const std::uint32_t in_page = out_pos % static_cast<std::uint32_t>(p.tokens_per_page);
        const std::uint8_t* page_ptr =
            p.k_cache + static_cast<std::int64_t>(phys) * p.k_page_stride_bytes;
        out_data = ldcs_u4(reinterpret_cast<const uint4*>(
            page_ptr + static_cast<std::int64_t>(in_page) * kPackedBytesPerHead + cq * 16));
        out_scale = ldcs_u32(reinterpret_cast<const std::uint32_t*>(
            page_ptr + scale_plane_offset + static_cast<std::int64_t>(in_page) * 4));
    }
}

__device__ __forceinline__ void build_fragment(const FoldTable& fold,
                                               const RawTile& raw,
                                               int cq,
                                               Fragment& f) {
    const std::uint32_t e0 = max_scale_exp(raw.s0);
    const std::uint32_t e1 = max_scale_exp(raw.s1);
    const std::uint32_t d0 = scale_diff_clamped(raw.s0, e0, cq);
    const std::uint32_t d1 = scale_diff_clamped(raw.s1, e1, cq);
    const std::uint32_t l0 = fold.lo[d0], h0 = fold.hi[d0];
    const std::uint32_t l1 = fold.lo[d1], h1 = fold.hi[d1];
    const std::uint32_t w0[4] = {raw.d0.x, raw.d0.y, raw.d0.z, raw.d0.w};
    const std::uint32_t w1[4] = {raw.d1.x, raw.d1.y, raw.d1.z, raw.d1.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint2 f0 = fold_group8(w0[j], l0, h0);
        const uint2 f1 = fold_group8(w1[j], l1, h1);
        f.a[j][0] = f0.x;
        f.a[j][1] = f1.x;
        f.a[j][2] = f0.y;
        f.a[j][3] = f1.y;
    }
    f.scale0 = ue8m0_to_float(e0);
    f.scale1 = ue8m0_to_float(e1);
    f.pos0 = raw.pos0;
    f.pos1 = raw.pos1;
    f.valid0 = raw.valid0;
    f.valid1 = raw.valid1;
}

__device__ __forceinline__ void issue_m64n32_k128(const std::uint8_t* q_panel,
                                                  const Fragment& f,
                                                  float (&acc)[16]) {
    const std::uint64_t b[4] = {
        make_q_descriptor(q_panel, 0),
        make_q_descriptor(q_panel, 1),
        make_q_descriptor(q_panel, 2),
        make_q_descriptor(q_panel, 3),
    };
    rs_issue_four_m64n32(acc, f.a, b);
}

__device__ __forceinline__ void reduce_scores(const float (&acc)[16],
                                              const float (&w_reg)[8],
                                              const Fragment& f,
                                              float& out_score0,
                                              float& out_score1) {
    float p0 = 0.0f;
    float p1 = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int base = 4 * j;
        p0 = fmaf(w_reg[2 * j], fmaxf(acc[base], 0.0f), p0);
        p0 = fmaf(w_reg[2 * j + 1], fmaxf(acc[base + 1], 0.0f), p0);
        p1 = fmaf(w_reg[2 * j], fmaxf(acc[base + 2], 0.0f), p1);
        p1 = fmaf(w_reg[2 * j + 1], fmaxf(acc[base + 3], 0.0f), p1);
    }
    p0 += __shfl_xor_sync(0xffffffffu, p0, 1);
    p1 += __shfl_xor_sync(0xffffffffu, p1, 1);
    p0 += __shfl_xor_sync(0xffffffffu, p0, 2);
    p1 += __shfl_xor_sync(0xffffffffu, p1, 2);
    // `+ 0.0f` canonicalizes -0.0f to +0.0f for monotone order_key.
    out_score0 = p0 * f.scale0 + 0.0f;
    out_score1 = p1 * f.scale1 + 0.0f;
}

// ============================================================================
// Kernel 1: Single-CTA C1 Rescore (splits == 1; 128 threads = 1 WG/CTA)
// Pre-resolves physical page IDs into SMEM for Pow2 pages and overlaps WGMMA
// execution with the next tile's direct K loads.
// ============================================================================

template <int Capacity>
struct SingleCtaShared {
    alignas(1024) std::uint8_t q[kHeads * kHeadDim];  // 4 KB, 1024B aligned
    float weights[kHeads];
    FoldTable fold;
    std::uint32_t valid_blocks[kMaxCachedBlocks];     // 8 KB
    union {
        std::int32_t valid_phys[kMaxCachedBlocks];    // 8 KB (used during scoring)
        struct {
            std::uint32_t merged[kTopK];              // 2 KB (used after scoring)
            std::uint32_t sort_scratch[kTopK];        // 2 KB
        } final_out;
    };
    std::uint32_t valid_block_count;
    float scores[Capacity];
    std::uint32_t positions[Capacity];
    std::uint32_t count;
    select::Threshold threshold;
    select::Scratch scratch;                          // 1 KB
    std::uint32_t merge_cursor;
};

template <int Capacity, int CheckEvery, int Prefetch, bool Pow2Page>
__global__ void __launch_bounds__(128, 4)
rescore_single_cta_kernel(const __grid_constant__ IndexerC1RescoreParams p) {
    constexpr int kThreads = 128;
    constexpr int kPerThread = Capacity / kThreads;
    constexpr int kCompactTrigger = Capacity - CheckEvery * kTilePositions;
    constexpr int kCompactTarget = kTopK + 64;
    static_assert(kCompactTrigger >= kCompactTarget);
    static_assert(Capacity % 128 == 0);

    using Shared = SingleCtaShared<Capacity>;
    __shared__ __align__(1024) std::uint8_t raw_shared[sizeof(Shared) + 1024];
    auto& s = *reinterpret_cast<Shared*>(
        raw_shared + ((1024u - (smem_u32(raw_shared) & 1023u)) & 1023u));

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
    const int quad = lane & 3;
    const std::uint32_t tok_in_blk = static_cast<std::uint32_t>(lane >> 2);

    const std::int32_t row = static_cast<std::int32_t>(blockIdx.x);
    if (row >= p.num_rows) return;

    std::int32_t* out_row = p.topk_indices_out + static_cast<std::int64_t>(row) * p.topk_row_stride;
    std::int32_t* packed_pos_row =
        (p.topk_positions_out != nullptr)
            ? (p.topk_positions_out + static_cast<std::int64_t>(row) * p.topk_pos_row_stride)
            : nullptr;
    std::int32_t* packed_cnt_out = (p.topk_counts_out != nullptr) ? (p.topk_counts_out + row) : nullptr;
    const std::int32_t raw_lim = p.row_causal_limits[row];
    const std::int64_t lim_cap64 =
        static_cast<std::int64_t>(p.max_pages) * static_cast<std::int64_t>(p.tokens_per_page);
    const std::int32_t lim_cap = (lim_cap64 >= static_cast<std::int64_t>(INT32_MAX))
                                     ? INT32_MAX
                                     : static_cast<std::int32_t>(lim_cap64);
    const std::int32_t causal_limit = (raw_lim <= 0 || lim_cap <= 0) ? 0 : (raw_lim > lim_cap ? lim_cap : raw_lim);
    const std::int32_t req = p.row_requests[row];

    if (causal_limit <= 0 || p.max_cand_blocks <= 0 || req < 0 || req >= p.num_reqs) {
        for (int i = tid; i < kTopK; i += kThreads) {
            out_row[i] = -1;
            if (packed_pos_row != nullptr) packed_pos_row[i] = 0;
        }
        if (tid == 0 && packed_cnt_out != nullptr) *packed_cnt_out = 0;
        return;
    }

    const std::int32_t max_valid_block = (causal_limit + kCandidateBlockSize - 1) / kCandidateBlockSize;
    const std::int32_t* cand_row = p.candidate_blocks + static_cast<std::int64_t>(row) * p.cand_row_stride;
    const std::int32_t* req_pages = rescore_resolve_page_table_row(
        p.page_table, p.page_table_row_stride, p.page_table_num_rows, p.req_slot_ids, p.num_reqs, req);
    const std::uint32_t page_shift = Pow2Page ? static_cast<std::uint32_t>(ctz_u32(static_cast<std::uint32_t>(p.tokens_per_page))) : 0u;
    const std::uint32_t page_mask = static_cast<std::uint32_t>(p.tokens_per_page - 1);
    const std::int64_t scale_plane_offset = static_cast<std::int64_t>(p.tokens_per_page) * kPackedBytesPerHead;
    const std::uint32_t lim_u32 = static_cast<std::uint32_t>(causal_limit);

    if (tid == 0) {
        s.fold = make_fold_table();
        s.valid_block_count = 0u;
        s.count = 0u;
        s.threshold = {0u, 0u};
    }
    __syncthreads();

    const bool use_cached = (p.max_cand_blocks <= kMaxCachedBlocks);
    std::uint32_t n_blocks = 0u;
    if (use_cached) {
        const int padded = (p.max_cand_blocks + kThreads - 1) / kThreads * kThreads;
        for (int i = tid; i < padded; i += kThreads) {
            std::int32_t b = -1;
            std::int32_t phys = -1;
            bool ok = false;
            if (i < p.max_cand_blocks) {
                b = cand_row[i];
                if (b >= 0 && b < max_valid_block) {
                    if constexpr (Pow2Page) {
                        const std::uint32_t page_idx =
                            (static_cast<std::uint32_t>(b) * kCandidateBlockSize) >> page_shift;
                        if (page_idx < static_cast<std::uint32_t>(p.max_pages)) {
                            phys = rescore_load_phys_page(req_pages, page_idx, p.max_pages);
                            ok = (phys >= 0 && phys < p.num_pages);
                        }
                    } else {
                        ok = true;
                    }
                }
            }
            const std::uint32_t mask = __ballot_sync(0xffffffffu, ok);
            if (mask) {
                const int leader = __ffs(mask) - 1;
                std::uint32_t base = 0u;
                if (lane == leader) base = atomicAdd(&s.valid_block_count, static_cast<std::uint32_t>(__popc(mask)));
                base = __shfl_sync(0xffffffffu, base, leader);
                if (ok) {
                    const std::uint32_t slot = base + __popc(mask & ((1u << lane) - 1u));
                    s.valid_blocks[slot] = static_cast<std::uint32_t>(b);
                    if constexpr (Pow2Page) s.valid_phys[slot] = phys;
                }
            }
        }
        __syncthreads();
        n_blocks = s.valid_block_count;

        if (n_blocks == 0u) {
            for (int i = tid; i < kTopK; i += kThreads) {
                out_row[i] = -1;
                if (packed_pos_row != nullptr) packed_pos_row[i] = 0;
            }
            if (tid == 0 && packed_cnt_out != nullptr) *packed_cnt_out = 0;
            return;
        }
        if (n_blocks <= static_cast<std::uint32_t>(kTopK / kCandidateBlockSize)) {
            if (tid == 0) s.merge_cursor = 0u;
            __syncthreads();
            const std::uint32_t total_slots = n_blocks * kCandidateBlockSize;
            const std::uint32_t padded_slots = (total_slots + kThreads - 1) / kThreads * kThreads;
            for (std::uint32_t idx = tid; idx < padded_slots; idx += kThreads) {
                std::uint32_t pos = 0u;
                bool ok = false;
                if (idx < total_slots) {
                    pos = s.valid_blocks[idx >> 3] * kCandidateBlockSize + (idx & 7u);
                    ok = pos < lim_u32;
                }
                const std::uint32_t mask = __ballot_sync(0xffffffffu, ok);
                if (mask) {
                    const int leader = __ffs(mask) - 1;
                    std::uint32_t base = 0u;
                    if (lane == leader) base = atomicAdd(&s.merge_cursor, static_cast<std::uint32_t>(__popc(mask)));
                    base = __shfl_sync(0xffffffffu, base, leader);
                    if (ok) {
                        const std::uint32_t o = base + __popc(mask & ((1u << lane) - 1u));
                        if (o < kTopK) s.final_out.merged[o] = pos;
                    }
                }
            }
            __syncthreads();
            const std::uint32_t kept = min(s.merge_cursor, static_cast<std::uint32_t>(kTopK));
            select::cta_sort<kTopK>(s.final_out.merged, s.final_out.sort_scratch, kept, tid, kThreads, 0);
            for (int i = tid; i < kTopK; i += kThreads) {
                out_row[i] = (static_cast<std::uint32_t>(i) < kept)
                                 ? static_cast<std::int32_t>(s.final_out.merged[i])
                                 : -1;
                if (packed_pos_row != nullptr) {
                    packed_pos_row[i] = (static_cast<std::uint32_t>(i) < kept)
                                            ? static_cast<std::int32_t>(s.final_out.merged[i])
                                            : 0;
                }
            }
            if (tid == 0 && packed_cnt_out != nullptr) *packed_cnt_out = static_cast<std::int32_t>(kept);
            return;
        }
    } else {
        n_blocks = static_cast<std::uint32_t>(p.max_cand_blocks);
    }

    build_q_smem(s.q, s.weights, s.fold, p, row, tid);
    fence_proxy_async_shared();
    __syncthreads();

    float w_reg[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        w_reg[2 * j] = s.weights[8 * j + 2 * quad];
        w_reg[2 * j + 1] = s.weights[8 * j + 2 * quad + 1];
    }

    const std::uint32_t total_tiles = (n_blocks + kBlocksPerTile - 1u) / kBlocksPerTile;

    auto direct_load = [&](std::uint32_t tile, RawTile& raw) {
        const std::uint32_t idx0 = tile * kBlocksPerTile + static_cast<std::uint32_t>(2 * warp);
        const std::uint32_t idx1 = idx0 + 1u;
        if constexpr (Pow2Page) {
            if (use_cached) {
                const bool ok0 = idx0 < n_blocks;
                const bool ok1 = idx1 < n_blocks;
                const std::uint32_t b0 = ok0 ? s.valid_blocks[idx0] : 0u;
                const std::int32_t ph0 = ok0 ? s.valid_phys[idx0] : 0;
                const std::uint32_t b1 = ok1 ? s.valid_blocks[idx1] : 0u;
                const std::int32_t ph1 = ok1 ? s.valid_phys[idx1] : 0;
                load_k_block_preresolved(p, page_mask, scale_plane_offset, b0, ph0, ok0,
                                         tok_in_blk, lim_u32, quad,
                                         raw.pos0, raw.valid0, raw.d0, raw.s0);
                load_k_block_preresolved(p, page_mask, scale_plane_offset, b1, ph1, ok1,
                                         tok_in_blk, lim_u32, quad,
                                         raw.pos1, raw.valid1, raw.d1, raw.s1);
                return;
            }
        }
        std::int32_t b0 = -1;
        std::int32_t b1 = -1;
        if (idx0 < n_blocks) b0 = use_cached ? static_cast<std::int32_t>(s.valid_blocks[idx0]) : __ldg(cand_row + idx0);
        if (idx1 < n_blocks) b1 = use_cached ? static_cast<std::int32_t>(s.valid_blocks[idx1]) : __ldg(cand_row + idx1);
        load_k_block_lane<Pow2Page>(p, req_pages, page_shift, page_mask, scale_plane_offset,
                                    b0, b0 >= 0 && b0 < max_valid_block, tok_in_blk, lim_u32, quad,
                                    raw.pos0, raw.valid0, raw.d0, raw.s0);
        load_k_block_lane<Pow2Page>(p, req_pages, page_shift, page_mask, scale_plane_offset,
                                    b1, b1 >= 0 && b1 < max_valid_block, tok_in_blk, lim_u32, quad,
                                    raw.pos1, raw.valid1, raw.d1, raw.s1);
    };

    RawTile raw[Prefetch];
#pragma unroll
    for (int u = 0; u < Prefetch; ++u) {
        if (static_cast<std::uint32_t>(u) < total_tiles) direct_load(static_cast<std::uint32_t>(u), raw[u]);
    }

    select::Threshold th_reg = {0u, 0u};
    Fragment frag;
    float acc[16];

    for (std::uint32_t k0 = 0u; k0 < total_tiles; k0 += Prefetch) {
#pragma unroll
        for (int u = 0; u < Prefetch; ++u) {
            const std::uint32_t k = k0 + static_cast<std::uint32_t>(u);
            if (k < total_tiles) {
                build_fragment(s.fold, raw[u], quad, frag);
                issue_m64n32_k128(s.q, frag, acc);
                // Overlap next tile's global/L2 K loads with in-flight WGMMA tensor math.
                if (k + Prefetch < total_tiles) direct_load(k + Prefetch, raw[u]);
                wgmma_wait_group<0>();
                pin_fragment(frag);
                pin_accum(acc);

                float score0, score1;
                reduce_scores(acc, w_reg, frag, score0, score1);

                const bool take0 = (quad == 0);
                const bool take1 = (quad == 1);
                const float score = take0 ? score0 : score1;
                const std::uint32_t pos = take0 ? frag.pos0 : frag.pos1;
                const bool want = ((take0 && frag.valid0) || (take1 && frag.valid1)) &&
                                  select::better(select::order_key(score), pos, th_reg);
                select::warp_append(want, score, pos, &s.count, s.scores, s.positions, lane);

                if ((k % CheckEvery) == (CheckEvery - 1u) && (k + 1u < total_tiles)) {
                    __syncthreads();
                    const bool need_compact = s.count > static_cast<std::uint32_t>(kCompactTrigger);
                    __syncthreads();
                    if (need_compact) {
                        select::compact_buffer_smem<Capacity, 128>(
                            s.scores, s.positions, s.count, s.threshold,
                            kTopK, kCompactTarget, s.scratch, tid, 0);
                        th_reg = s.threshold;
                    }
                }
            }
        }
    }
    wgmma_wait_group<0>();
    __syncthreads();

    const std::uint32_t total = s.count;
    std::uint32_t key[kPerThread];
    std::uint32_t id[kPerThread];
#pragma unroll
    for (int j = 0; j < kPerThread; ++j) {
        const std::uint32_t idx = static_cast<std::uint32_t>(tid + j * kThreads);
        key[j] = 0u;
        id[j] = 0u;
        if (idx < total) {
            key[j] = select::order_key(s.scores[idx]);
            id[j] = s.positions[idx];
        }
    }

    select::Threshold th{0u, 0xffffffffu};
    if (total > kTopK) {
        th = select::register_threshold<kPerThread>(key, id, kTopK, s.scratch, tid, kThreads, 0);
    }
    if (tid == 0) s.merge_cursor = 0u;
    __syncthreads();

#pragma unroll
    for (int j = 0; j < kPerThread; ++j) {
        const bool want = key[j] != 0u && (total <= kTopK || select::kept(key[j], id[j], th));
        const std::uint32_t mask = __ballot_sync(0xffffffffu, want);
        if (mask) {
            const int leader = __ffs(mask) - 1;
            std::uint32_t base = 0u;
            if (lane == leader) base = atomicAdd(&s.merge_cursor, static_cast<std::uint32_t>(__popc(mask)));
            base = __shfl_sync(0xffffffffu, base, leader);
            if (want) {
                const std::uint32_t o = base + __popc(mask & ((1u << lane) - 1u));
                if (o < kTopK) s.final_out.merged[o] = id[j];
            }
        }
    }
    __syncthreads();

    const std::uint32_t kept = min(s.merge_cursor, static_cast<std::uint32_t>(kTopK));
    select::cta_sort<kTopK>(s.final_out.merged, s.final_out.sort_scratch, kept, tid, kThreads, 0);
    for (int i = tid; i < kTopK; i += kThreads) {
        out_row[i] = (static_cast<std::uint32_t>(i) < kept)
                         ? static_cast<std::int32_t>(s.final_out.merged[i])
                         : -1;
        if (packed_pos_row != nullptr) {
            packed_pos_row[i] = (static_cast<std::uint32_t>(i) < kept)
                                    ? static_cast<std::int32_t>(s.final_out.merged[i])
                                    : 0;
        }
    }
    if (tid == 0 && packed_cnt_out != nullptr) *packed_cnt_out = static_cast<std::int32_t>(kept);
}

// ============================================================================
// Kernel 2A: Split-K Score + Local Top-512 (splits > 1; grid = (T, splits))
// ============================================================================

template <int Capacity>
struct SplitScoreShared {
    alignas(1024) std::uint8_t q[kHeads * kHeadDim];  // 4 KB
    float weights[kHeads];
    FoldTable fold;
    std::uint32_t valid_blocks[kMaxCachedBlocks];     // 8 KB
    std::int32_t valid_phys[kMaxCachedBlocks];        // 8 KB
    std::uint32_t valid_block_count;
    float scores[Capacity];
    std::uint32_t positions[Capacity];
    std::uint32_t count;
    select::Threshold threshold;
    select::Scratch scratch;                          // 1 KB
    std::uint32_t out_cursor;
};

template <int Capacity, int CheckEvery, int Prefetch, bool Pow2Page>
__global__ void __launch_bounds__(128, 4)
rescore_split_score_kernel(const __grid_constant__ IndexerC1RescoreParams p,
                           std::int32_t splits,
                           std::int32_t slot_stride,
                           select::Entry* split_entries,
                           std::uint32_t* split_counts) {
    constexpr int kThreads = 128;
    constexpr int kPerThread = Capacity / kThreads;
    constexpr int kCompactTrigger = Capacity - CheckEvery * kTilePositions;
    constexpr int kCompactTarget = kTopK + 64;
    static_assert(kCompactTrigger >= kCompactTarget);
    static_assert(Capacity % 128 == 0);

    using Shared = SplitScoreShared<Capacity>;
    __shared__ __align__(1024) std::uint8_t raw_shared[sizeof(Shared) + 1024];
    auto& s = *reinterpret_cast<Shared*>(
        raw_shared + ((1024u - (smem_u32(raw_shared) & 1023u)) & 1023u));

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
    const int quad = lane & 3;
    const std::uint32_t tok_in_blk = static_cast<std::uint32_t>(lane >> 2);

    const std::int32_t row = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t split = static_cast<std::int32_t>(blockIdx.y);
    if (row >= p.num_rows || split >= splits) return;

    const std::size_t slot_idx = static_cast<std::size_t>(row) * static_cast<std::size_t>(splits) +
                                 static_cast<std::size_t>(split);
    select::Entry* slot_entries = split_entries + slot_idx * static_cast<std::size_t>(slot_stride);

    const std::int32_t raw_lim = p.row_causal_limits[row];
    const std::int64_t lim_cap64 =
        static_cast<std::int64_t>(p.max_pages) * static_cast<std::int64_t>(p.tokens_per_page);
    const std::int32_t lim_cap = (lim_cap64 >= static_cast<std::int64_t>(INT32_MAX))
                                     ? INT32_MAX
                                     : static_cast<std::int32_t>(lim_cap64);
    const std::int32_t causal_limit = (raw_lim <= 0 || lim_cap <= 0) ? 0 : (raw_lim > lim_cap ? lim_cap : raw_lim);
    const std::int32_t req = p.row_requests[row];
    if (causal_limit <= 0 || p.max_cand_blocks <= 0 || req < 0 || req >= p.num_reqs) {
        if (tid == 0) split_counts[slot_idx] = 0u;
        return;
    }

    const std::int32_t chunk = (p.max_cand_blocks + splits - 1) / splits;
    const std::int32_t b_begin = split * chunk;
    const std::int32_t b_end = min(p.max_cand_blocks, b_begin + chunk);
    if (b_begin >= b_end) {
        if (tid == 0) split_counts[slot_idx] = 0u;
        return;
    }

    const std::int32_t slice_len = b_end - b_begin;
    const std::int32_t max_valid_block = (causal_limit + kCandidateBlockSize - 1) / kCandidateBlockSize;
    const std::int32_t* cand_slice =
        p.candidate_blocks + static_cast<std::int64_t>(row) * p.cand_row_stride + b_begin;
    const std::int32_t* req_pages = rescore_resolve_page_table_row(
        p.page_table, p.page_table_row_stride, p.page_table_num_rows, p.req_slot_ids, p.num_reqs, req);
    const std::uint32_t page_shift = Pow2Page ? static_cast<std::uint32_t>(ctz_u32(static_cast<std::uint32_t>(p.tokens_per_page))) : 0u;
    const std::uint32_t page_mask = static_cast<std::uint32_t>(p.tokens_per_page - 1);
    const std::int64_t scale_plane_offset = static_cast<std::int64_t>(p.tokens_per_page) * kPackedBytesPerHead;
    const std::uint32_t lim_u32 = static_cast<std::uint32_t>(causal_limit);

    if (tid == 0) {
        s.fold = make_fold_table();
        s.valid_block_count = 0u;
        s.count = 0u;
        s.threshold = {0u, 0u};
        s.out_cursor = 0u;
    }
    __syncthreads();

    const bool use_cached = (slice_len <= kMaxCachedBlocks);
    std::uint32_t n_blocks = 0u;
    if (use_cached) {
        const int padded = (slice_len + kThreads - 1) / kThreads * kThreads;
        for (int i = tid; i < padded; i += kThreads) {
            std::int32_t b = -1;
            std::int32_t phys = -1;
            bool ok = false;
            if (i < slice_len) {
                b = cand_slice[i];
                if (b >= 0 && b < max_valid_block) {
                    if constexpr (Pow2Page) {
                        const std::uint32_t page_idx =
                            (static_cast<std::uint32_t>(b) * kCandidateBlockSize) >> page_shift;
                        if (page_idx < static_cast<std::uint32_t>(p.max_pages)) {
                            phys = rescore_load_phys_page(req_pages, page_idx, p.max_pages);
                            ok = (phys >= 0 && phys < p.num_pages);
                        }
                    } else {
                        ok = true;
                    }
                }
            }
            const std::uint32_t mask = __ballot_sync(0xffffffffu, ok);
            if (mask) {
                const int leader = __ffs(mask) - 1;
                std::uint32_t base = 0u;
                if (lane == leader) base = atomicAdd(&s.valid_block_count, static_cast<std::uint32_t>(__popc(mask)));
                base = __shfl_sync(0xffffffffu, base, leader);
                if (ok) {
                    const std::uint32_t slot = base + __popc(mask & ((1u << lane) - 1u));
                    s.valid_blocks[slot] = static_cast<std::uint32_t>(b);
                    if constexpr (Pow2Page) s.valid_phys[slot] = phys;
                }
            }
        }
        __syncthreads();
        n_blocks = s.valid_block_count;
        if (n_blocks == 0u) {
            if (tid == 0) split_counts[slot_idx] = 0u;
            return;
        }
    } else {
        n_blocks = static_cast<std::uint32_t>(slice_len);
    }

    build_q_smem(s.q, s.weights, s.fold, p, row, tid);
    fence_proxy_async_shared();
    __syncthreads();

    float w_reg[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        w_reg[2 * j] = s.weights[8 * j + 2 * quad];
        w_reg[2 * j + 1] = s.weights[8 * j + 2 * quad + 1];
    }

    const std::uint32_t total_tiles = (n_blocks + kBlocksPerTile - 1u) / kBlocksPerTile;
    const bool direct_write = (n_blocks * kCandidateBlockSize <= static_cast<std::uint32_t>(slot_stride));

    auto direct_load = [&](std::uint32_t tile, RawTile& raw) {
        const std::uint32_t idx0 = tile * kBlocksPerTile + static_cast<std::uint32_t>(2 * warp);
        const std::uint32_t idx1 = idx0 + 1u;
        if constexpr (Pow2Page) {
            if (use_cached) {
                const bool ok0 = idx0 < n_blocks;
                const bool ok1 = idx1 < n_blocks;
                const std::uint32_t b0 = ok0 ? s.valid_blocks[idx0] : 0u;
                const std::int32_t ph0 = ok0 ? s.valid_phys[idx0] : 0;
                const std::uint32_t b1 = ok1 ? s.valid_blocks[idx1] : 0u;
                const std::int32_t ph1 = ok1 ? s.valid_phys[idx1] : 0;
                load_k_block_preresolved(p, page_mask, scale_plane_offset, b0, ph0, ok0,
                                         tok_in_blk, lim_u32, quad,
                                         raw.pos0, raw.valid0, raw.d0, raw.s0);
                load_k_block_preresolved(p, page_mask, scale_plane_offset, b1, ph1, ok1,
                                         tok_in_blk, lim_u32, quad,
                                         raw.pos1, raw.valid1, raw.d1, raw.s1);
                return;
            }
        }
        std::int32_t b0 = -1;
        std::int32_t b1 = -1;
        if (idx0 < n_blocks) b0 = use_cached ? static_cast<std::int32_t>(s.valid_blocks[idx0]) : __ldg(cand_slice + idx0);
        if (idx1 < n_blocks) b1 = use_cached ? static_cast<std::int32_t>(s.valid_blocks[idx1]) : __ldg(cand_slice + idx1);
        load_k_block_lane<Pow2Page>(p, req_pages, page_shift, page_mask, scale_plane_offset,
                                    b0, b0 >= 0 && b0 < max_valid_block, tok_in_blk, lim_u32, quad,
                                    raw.pos0, raw.valid0, raw.d0, raw.s0);
        load_k_block_lane<Pow2Page>(p, req_pages, page_shift, page_mask, scale_plane_offset,
                                    b1, b1 >= 0 && b1 < max_valid_block, tok_in_blk, lim_u32, quad,
                                    raw.pos1, raw.valid1, raw.d1, raw.s1);
    };

    RawTile raw[Prefetch];
#pragma unroll
    for (int u = 0; u < Prefetch; ++u) {
        if (static_cast<std::uint32_t>(u) < total_tiles) direct_load(static_cast<std::uint32_t>(u), raw[u]);
    }

    select::Threshold th_reg = {0u, 0u};
    Fragment frag;
    float acc[16];

    for (std::uint32_t k0 = 0u; k0 < total_tiles; k0 += Prefetch) {
#pragma unroll
        for (int u = 0; u < Prefetch; ++u) {
            const std::uint32_t k = k0 + static_cast<std::uint32_t>(u);
            if (k < total_tiles) {
                build_fragment(s.fold, raw[u], quad, frag);
                issue_m64n32_k128(s.q, frag, acc);
                if (k + Prefetch < total_tiles) direct_load(k + Prefetch, raw[u]);
                wgmma_wait_group<0>();
                pin_fragment(frag);
                pin_accum(acc);

                float score0, score1;
                reduce_scores(acc, w_reg, frag, score0, score1);

                const bool take0 = (quad == 0);
                const bool take1 = (quad == 1);
                const float score = take0 ? score0 : score1;
                const std::uint32_t pos = take0 ? frag.pos0 : frag.pos1;
                const bool valid_pos = (take0 && frag.valid0) || (take1 && frag.valid1);

                if (direct_write) {
                    select::warp_push_entry(valid_pos, select::Entry{score, pos}, &s.out_cursor, slot_entries, lane);
                } else {
                    const bool want = valid_pos && select::better(select::order_key(score), pos, th_reg);
                    select::warp_append(want, score, pos, &s.count, s.scores, s.positions, lane);
                    if ((k % CheckEvery) == (CheckEvery - 1u) && (k + 1u < total_tiles)) {
                        __syncthreads();
                        const bool need_compact = s.count > static_cast<std::uint32_t>(kCompactTrigger);
                        __syncthreads();
                        if (need_compact) {
                            select::compact_buffer_smem<Capacity, 128>(
                                s.scores, s.positions, s.count, s.threshold,
                                kTopK, kCompactTarget, s.scratch, tid, 0);
                            th_reg = s.threshold;
                        }
                    }
                }
            }
        }
    }
    wgmma_wait_group<0>();
    __syncthreads();

    if (direct_write) {
        if (tid == 0) split_counts[slot_idx] = min(s.out_cursor, static_cast<std::uint32_t>(slot_stride));
        return;
    }

    const std::uint32_t n = s.count;
    std::uint32_t key[kPerThread];
    std::uint32_t id[kPerThread];
    float sc[kPerThread];
#pragma unroll
    for (int j = 0; j < kPerThread; ++j) {
        const std::uint32_t idx = static_cast<std::uint32_t>(tid + j * kThreads);
        key[j] = 0u;
        id[j] = 0u;
        sc[j] = 0.0f;
        if (idx < n) {
            sc[j] = s.scores[idx];
            id[j] = s.positions[idx];
            key[j] = select::order_key(sc[j]);
        }
    }

    select::Threshold th{0u, 0xffffffffu};
    if (n > kTopK) {
        th = select::register_threshold<kPerThread>(key, id, kTopK, s.scratch, tid, kThreads, 0);
    }
    if (tid == 0) s.out_cursor = 0u;
    __syncthreads();

#pragma unroll
    for (int j = 0; j < kPerThread; ++j) {
        const bool want = key[j] != 0u && (n <= kTopK || select::kept(key[j], id[j], th));
        select::warp_push_entry(want, select::Entry{sc[j], id[j]}, &s.out_cursor, slot_entries, lane);
    }
    __syncthreads();
    if (tid == 0) split_counts[slot_idx] = min(s.out_cursor, static_cast<std::uint32_t>(slot_stride));
}

// ============================================================================
// Kernel 2B: Split-K Merge (grid = T, 1024 threads per CTA, SMEM-staged)
// Compact L1-I-cache-resident merge (`#pragma unroll 1`, zero register spills),
// 4096-bin FP16 histogram, direct bin > bin1 emit, and boundary-only tie-break.
// ============================================================================

struct SplitMergeFastShared {
    std::uint32_t split_counts_s[kMaxSplits];
    std::uint32_t split_prefix[kMaxSplits + 1];
    select::Fast256Scratch fs;                        // 3.2 KB
    std::uint32_t merged[kTopK];                      // 2 KB
    std::uint32_t sort_scratch[kTopK];                // 2 KB
    std::uint32_t key_min;
    std::uint32_t key_max_fin;
    std::uint32_t key_max_all;
    std::uint32_t key_min_gt0;
    std::uint32_t cnt_gt0;
    std::uint32_t cnt_eq0;
};

struct SplitMergeShared {
    std::uint32_t split_counts_s[kMaxSplits];
    std::uint32_t split_prefix[kMaxSplits + 1];
    std::uint32_t warp_sums[32];
    std::uint32_t stage_key[kMergeStageCap];          // 64 KB
    std::uint32_t stage_pos[kMergeStageCap];          // 64 KB
    union {
        select::Fast256Scratch fs;                    // 3.2 KB
        std::uint32_t histogram[kMergeHistBins];      // 16 KB (streaming >16384 fallback)
        struct {
            std::uint32_t keys[kMergeCollectCap];     // 8 KB
            std::uint32_t ids[kMergeCollectCap];      // 8 KB
        } collect;
    };
    select::Scratch scratch;                          // 1 KB
    std::uint32_t merged[kTopK];                      // 2 KB
    std::uint32_t sort_scratch[kTopK];                // 2 KB
    std::uint32_t merge_bin;
    std::uint32_t merge_above;
    std::uint32_t merge_cursor;
    std::uint32_t collect_cursor;
    std::uint32_t key_min;
    std::uint32_t key_max_fin;
    std::uint32_t key_max_all;
    std::uint32_t key_min_gt0;
    std::uint32_t cnt_gt0;
    std::uint32_t cnt_eq0;
};

template <bool HasStage = true>
__global__ void __launch_bounds__(kMergeThreads, 1)
rescore_split_merge_kernel(const select::Entry* split_entries,
                           const std::uint32_t* split_counts,
                           std::int32_t num_rows,
                           std::int32_t splits,
                           std::int32_t slot_stride,
                           std::int32_t* topk_indices_out,
                           std::int64_t topk_row_stride,
                           std::int32_t* topk_positions_out,
                           std::int64_t topk_pos_row_stride,
                           std::int32_t* topk_counts_out,
                           select::Entry* local_entries_out,
                           std::uint32_t* local_counts_out) {
    using Shared = typename std::conditional<HasStage, SplitMergeShared, SplitMergeFastShared>::type;
    extern __shared__ __align__(16) std::uint8_t raw_shared[];
    auto& s = *reinterpret_cast<Shared*>(raw_shared);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const std::int32_t row = static_cast<std::int32_t>(blockIdx.x);
    if (row >= num_rows) return;

    const bool to_local = (local_entries_out != nullptr && local_counts_out != nullptr);
    select::Entry* loc_row_e = to_local ? (local_entries_out + static_cast<std::size_t>(row) * kTopK) : nullptr;
    std::uint32_t* loc_cnt = to_local ? (local_counts_out + row) : nullptr;
    std::int32_t* out_row = topk_indices_out + static_cast<std::int64_t>(row) * topk_row_stride;
    std::int32_t* packed_pos_row =
        (topk_positions_out != nullptr)
            ? (topk_positions_out + static_cast<std::int64_t>(row) * topk_pos_row_stride)
            : nullptr;
    std::int32_t* packed_cnt_out = (topk_counts_out != nullptr) ? (topk_counts_out + row) : nullptr;
    const std::size_t row_split_base = static_cast<std::size_t>(row) * static_cast<std::size_t>(splits);
    const select::Entry* row_entries = split_entries + row_split_base * static_cast<std::size_t>(slot_stride);
    const std::uint32_t* row_counts = split_counts + row_split_base;

    if (tid < 32) {
        std::uint32_t running = 0u;
        for (std::int32_t p0 = 0; p0 < splits; p0 += 32) {
            const std::int32_t sp = p0 + lane;
            const std::uint32_t c = (sp < splits) ? row_counts[sp] : 0u;
            if (sp < splits) s.split_counts_s[sp] = c;
            std::uint32_t inc = c;
#pragma unroll
            for (int o = 1; o < 32; o *= 2) {
                const std::uint32_t v = __shfl_up_sync(0xffffffffu, inc, o);
                if (lane >= o) inc += v;
            }
            if (sp < splits) s.split_prefix[sp] = running + inc - c;
            running += __shfl_sync(0xffffffffu, inc, 31);
        }
        if (lane == 0) {
            s.split_prefix[splits] = running;
            s.key_min = 0xffffffffu;
            s.key_max_fin = 0u;
            s.key_max_all = 0u;
            s.key_min_gt0 = 0xffffffffu;
            s.cnt_gt0 = 0u;
            s.cnt_eq0 = 0u;
            if constexpr (HasStage) {
                s.merge_cursor = 0u;
                s.collect_cursor = 0u;
            }
        }
    }
    for (int i = tid; i < 1024; i += kMergeThreads) s.fs.hist[i] = 0u;
    __syncthreads();

    const std::uint32_t total = s.split_prefix[splits];
    if (total == 0u) {
        if (to_local) {
            if (tid == 0) *loc_cnt = 0u;
            return;
        }
        for (int i = tid; i < kTopK; i += kMergeThreads) {
            out_row[i] = -1;
            if (packed_pos_row != nullptr) packed_pos_row[i] = 0;
        }
        if (tid == 0 && packed_cnt_out != nullptr) *packed_cnt_out = 0;
        return;
    }

    const std::uint32_t total_grid = static_cast<std::uint32_t>(splits) * static_cast<std::uint32_t>(slot_stride);
    const bool packed_uniform = (total == total_grid);

    auto finish_store_n = [&](std::uint32_t kept) {
        if (to_local) {
            if (tid == 0) *loc_cnt = kept;
            return;
        }
        select::cta_sort<kTopK>(s.merged, s.sort_scratch, kept, tid, kMergeThreads, 0);
        for (int i = tid; i < kTopK; i += kMergeThreads) {
            out_row[i] = (static_cast<std::uint32_t>(i) < kept) ? static_cast<std::int32_t>(s.merged[i]) : -1;
            if (packed_pos_row != nullptr) {
                packed_pos_row[i] = (static_cast<std::uint32_t>(i) < kept) ? static_cast<std::int32_t>(s.merged[i]) : 0;
            }
        }
        if (tid == 0 && packed_cnt_out != nullptr) *packed_cnt_out = static_cast<std::int32_t>(kept);
    };

    if (total <= kTopK) {
#pragma unroll 1
        for (std::int32_t sp = 0; sp < splits; ++sp) {
            const std::uint32_t c = s.split_counts_s[sp];
            const std::uint32_t base = s.split_prefix[sp];
            const select::Entry* sp_ptr = row_entries + static_cast<std::size_t>(sp) * static_cast<std::size_t>(slot_stride);
#pragma unroll 1
            for (std::uint32_t j = static_cast<std::uint32_t>(tid); j < c; j += kMergeThreads) {
                const select::Entry e = sp_ptr[j];
                if (to_local) {
                    loc_row_e[base + j] = e;
                } else {
                    s.merged[base + j] = e.position;
                }
            }
        }
        __syncthreads();
        finish_store_n(total);
        return;
    }

    // Ultra-fast 256-bin register-resident path when total <= 4096 (always true for TP4/TP8 sharded rescore!).
    if (total <= 4096u) {
        std::uint32_t rkey[4] = {0u, 0u, 0u, 0u};
        std::uint32_t rpos[4] = {0u, 0u, 0u, 0u};
        std::uint32_t lo = 0xffffffffu;
        std::uint32_t hi_fin = 0u;
        std::uint32_t hi_all = 0u;
        std::uint32_t lo_gt0 = 0xffffffffu;
        std::uint32_t c_gt0 = 0u;
        std::uint32_t c_eq0 = 0u;
        auto track = [&](std::uint32_t k) {
            lo = min(lo, k);
            hi_all = max(hi_all, k);
            if (k < 0xff800000u) hi_fin = max(hi_fin, k);
            if (k > 0x80000000u) { lo_gt0 = min(lo_gt0, k); ++c_gt0; }
            else if (k == 0x80000000u) { ++c_eq0; }
        };
        if (packed_uniform && ((reinterpret_cast<std::uintptr_t>(row_entries) & 15u) == 0u) && ((total & 1u) == 0u)) {
            const std::uint32_t pairs = total >> 1;
            if (static_cast<std::uint32_t>(tid) < pairs) {
                const uint4 raw = *reinterpret_cast<const uint4*>(row_entries + (static_cast<std::uint32_t>(tid) << 1));
                const std::uint32_t k0 = select::order_key(__uint_as_float(raw.x));
                const std::uint32_t k1 = select::order_key(__uint_as_float(raw.z));
                rkey[0] = k0; rpos[0] = raw.y;
                rkey[1] = k1; rpos[1] = raw.w;
                track(k0); track(k1);
            }
            const std::uint32_t pi2 = static_cast<std::uint32_t>(tid) + kMergeThreads;
            if (pi2 < pairs) {
                const uint4 raw = *reinterpret_cast<const uint4*>(row_entries + (pi2 << 1));
                const std::uint32_t k0 = select::order_key(__uint_as_float(raw.x));
                const std::uint32_t k1 = select::order_key(__uint_as_float(raw.z));
                rkey[2] = k0; rpos[2] = raw.y;
                rkey[3] = k1; rpos[3] = raw.w;
                track(k0); track(k1);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const std::uint32_t idx = static_cast<std::uint32_t>(tid) + static_cast<std::uint32_t>(j) * kMergeThreads;
                if (idx < total) {
                    std::uint32_t lo_s = 0u;
                    std::uint32_t hi_s = static_cast<std::uint32_t>(splits);
                    while (hi_s - lo_s > 1u) {
                        const std::uint32_t mid = (lo_s + hi_s) >> 1;
                        if (s.split_prefix[mid] <= idx) lo_s = mid;
                        else hi_s = mid;
                    }
                    const select::Entry e =
                        row_entries[static_cast<std::size_t>(lo_s) * static_cast<std::size_t>(slot_stride) +
                                    (idx - s.split_prefix[lo_s])];
                    const std::uint32_t k = select::order_key(e.score);
                    rkey[j] = k;
                    rpos[j] = e.position;
                    track(k);
                }
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            lo = min(lo, __shfl_xor_sync(0xffffffffu, lo, o));
            hi_fin = max(hi_fin, __shfl_xor_sync(0xffffffffu, hi_fin, o));
            hi_all = max(hi_all, __shfl_xor_sync(0xffffffffu, hi_all, o));
            lo_gt0 = min(lo_gt0, __shfl_xor_sync(0xffffffffu, lo_gt0, o));
            c_gt0 += __shfl_xor_sync(0xffffffffu, c_gt0, o);
            c_eq0 += __shfl_xor_sync(0xffffffffu, c_eq0, o);
        }
        if (lane == 0) {
            atomicMin(&s.key_min, lo);
            atomicMax(&s.key_max_fin, hi_fin);
            atomicMax(&s.key_max_all, hi_all);
            atomicMin(&s.key_min_gt0, lo_gt0);
            atomicAdd(&s.cnt_gt0, c_gt0);
            atomicAdd(&s.cnt_eq0, c_eq0);
        }
        __syncthreads();

        const std::uint32_t kept = select::select_fast256_reg_t<kMergeThreads, 4>(
            rkey, rpos, kTopK,
            s.key_min, s.key_max_fin, s.key_max_all, s.key_min_gt0, s.cnt_gt0,
            s.fs, to_local ? nullptr : s.merged, to_local ? loc_row_e : nullptr, tid, true, s.cnt_eq0);
        finish_store_n(kept);
        return;
    }

    if (total <= 8192u) {
        std::uint32_t rkey[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        std::uint32_t rpos[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        std::uint32_t lo = 0xffffffffu;
        std::uint32_t hi_fin = 0u;
        std::uint32_t hi_all = 0u;
        std::uint32_t lo_gt0 = 0xffffffffu;
        std::uint32_t c_gt0 = 0u;
        std::uint32_t c_eq0 = 0u;
        auto track = [&](std::uint32_t k) {
            lo = min(lo, k);
            hi_all = max(hi_all, k);
            if (k < 0xff800000u) hi_fin = max(hi_fin, k);
            if (k > 0x80000000u) { lo_gt0 = min(lo_gt0, k); ++c_gt0; }
            else if (k == 0x80000000u) { ++c_eq0; }
        };
        if (packed_uniform && ((reinterpret_cast<std::uintptr_t>(row_entries) & 15u) == 0u) && ((total & 1u) == 0u)) {
            const std::uint32_t pairs = total >> 1;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const std::uint32_t pi = static_cast<std::uint32_t>(tid) + static_cast<std::uint32_t>(p) * kMergeThreads;
                if (pi < pairs) {
                    const uint4 raw = *reinterpret_cast<const uint4*>(row_entries + (pi << 1));
                    const std::uint32_t k0 = select::order_key(__uint_as_float(raw.x));
                    const std::uint32_t k1 = select::order_key(__uint_as_float(raw.z));
                    rkey[2 * p] = k0;     rpos[2 * p] = raw.y;
                    rkey[2 * p + 1] = k1; rpos[2 * p + 1] = raw.w;
                    track(k0); track(k1);
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const std::uint32_t idx = static_cast<std::uint32_t>(tid) + static_cast<std::uint32_t>(j) * kMergeThreads;
                if (idx < total) {
                    std::uint32_t lo_s = 0u;
                    std::uint32_t hi_s = static_cast<std::uint32_t>(splits);
                    while (hi_s - lo_s > 1u) {
                        const std::uint32_t mid = (lo_s + hi_s) >> 1;
                        if (s.split_prefix[mid] <= idx) lo_s = mid;
                        else hi_s = mid;
                    }
                    const select::Entry e =
                        row_entries[static_cast<std::size_t>(lo_s) * static_cast<std::size_t>(slot_stride) +
                                    (idx - s.split_prefix[lo_s])];
                    const std::uint32_t k = select::order_key(e.score);
                    rkey[j] = k;
                    rpos[j] = e.position;
                    track(k);
                }
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            lo = min(lo, __shfl_xor_sync(0xffffffffu, lo, o));
            hi_fin = max(hi_fin, __shfl_xor_sync(0xffffffffu, hi_fin, o));
            hi_all = max(hi_all, __shfl_xor_sync(0xffffffffu, hi_all, o));
            lo_gt0 = min(lo_gt0, __shfl_xor_sync(0xffffffffu, lo_gt0, o));
            c_gt0 += __shfl_xor_sync(0xffffffffu, c_gt0, o);
            c_eq0 += __shfl_xor_sync(0xffffffffu, c_eq0, o);
        }
        if (lane == 0) {
            atomicMin(&s.key_min, lo);
            atomicMax(&s.key_max_fin, hi_fin);
            atomicMax(&s.key_max_all, hi_all);
            atomicMin(&s.key_min_gt0, lo_gt0);
            atomicAdd(&s.cnt_gt0, c_gt0);
            atomicAdd(&s.cnt_eq0, c_eq0);
        }
        __syncthreads();

        const std::uint32_t kept = select::select_fast256_reg_t<kMergeThreads, 8>(
            rkey, rpos, kTopK,
            s.key_min, s.key_max_fin, s.key_max_all, s.key_min_gt0, s.cnt_gt0,
            s.fs, to_local ? nullptr : s.merged, to_local ? loc_row_e : nullptr, tid, true, s.cnt_eq0);
        finish_store_n(kept);
        return;
    }

    if constexpr (HasStage) {
    if (total <= static_cast<std::uint32_t>(kMergeStageCap)) {
        std::uint32_t lo = 0xffffffffu;
        std::uint32_t hi_fin = 0u;
        std::uint32_t hi_all = 0u;
        std::uint32_t lo_gt0 = 0xffffffffu;
        std::uint32_t c_gt0 = 0u;
        if (packed_uniform && ((reinterpret_cast<std::uintptr_t>(row_entries) & 15u) == 0u) && ((total & 1u) == 0u)) {
            const std::uint32_t pairs = total >> 1;
#pragma unroll 1
            for (std::uint32_t pi = static_cast<std::uint32_t>(tid); pi < pairs; pi += kMergeThreads) {
                const uint4 raw = *reinterpret_cast<const uint4*>(row_entries + (pi << 1));
                const std::uint32_t k0 = select::order_key(__uint_as_float(raw.x));
                const std::uint32_t k1 = select::order_key(__uint_as_float(raw.z));
                s.stage_key[pi] = k0;
                s.stage_pos[pi] = raw.y;
                s.stage_key[pairs + pi] = k1;
                s.stage_pos[pairs + pi] = raw.w;
                lo = min(lo, min(k0, k1));
                hi_all = max(hi_all, max(k0, k1));
                if (k0 < 0xff800000u) hi_fin = max(hi_fin, k0);
                if (k1 < 0xff800000u) hi_fin = max(hi_fin, k1);
                if (k0 > 0x80000000u) { lo_gt0 = min(lo_gt0, k0); ++c_gt0; }
                if (k1 > 0x80000000u) { lo_gt0 = min(lo_gt0, k1); ++c_gt0; }
            }
        } else {
#pragma unroll 1
            for (std::int32_t sp = 0; sp < splits; ++sp) {
                const std::uint32_t c = s.split_counts_s[sp];
                if (c == 0u) continue;
                const std::uint32_t base = s.split_prefix[sp];
                const select::Entry* sp_ptr = row_entries + static_cast<std::size_t>(sp) * static_cast<std::size_t>(slot_stride);
#pragma unroll 1
                for (std::uint32_t j = static_cast<std::uint32_t>(tid); j < c; j += kMergeThreads) {
                    const select::Entry e = sp_ptr[j];
                    const std::uint32_t k = select::order_key(e.score);
                    s.stage_key[base + j] = k;
                    s.stage_pos[base + j] = e.position;
                    lo = min(lo, k);
                    hi_all = max(hi_all, k);
                    if (k < 0xff800000u) hi_fin = max(hi_fin, k);
                    if (k > 0x80000000u) { lo_gt0 = min(lo_gt0, k); ++c_gt0; }
                }
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            lo = min(lo, __shfl_xor_sync(0xffffffffu, lo, o));
            hi_fin = max(hi_fin, __shfl_xor_sync(0xffffffffu, hi_fin, o));
            hi_all = max(hi_all, __shfl_xor_sync(0xffffffffu, hi_all, o));
            lo_gt0 = min(lo_gt0, __shfl_xor_sync(0xffffffffu, lo_gt0, o));
            c_gt0 += __shfl_xor_sync(0xffffffffu, c_gt0, o);
        }
        if (lane == 0) {
            atomicMin(&s.key_min, lo);
            atomicMax(&s.key_max_fin, hi_fin);
            atomicMax(&s.key_max_all, hi_all);
            atomicMin(&s.key_min_gt0, lo_gt0);
            atomicAdd(&s.cnt_gt0, c_gt0);
        }
        __syncthreads();

        const std::uint32_t kept = select::select_fast256_smem_t<kMergeThreads>(
            s.stage_key, s.stage_pos, total, kTopK,
            s.key_min, s.key_max_fin, s.key_max_all, s.key_min_gt0, s.cnt_gt0,
            s.fs, to_local ? nullptr : s.merged, to_local ? loc_row_e : nullptr, tid, true);
        finish_store_n(kept);
        return;
    }

    // Streaming path for total > 16384.
    for (int i = tid; i < kMergeHistBins; i += kMergeThreads) s.histogram[i] = 0u;
    __syncthreads();

    auto push_kept = [&](bool want, float score, std::uint32_t pos) {
        const std::uint32_t mask = __ballot_sync(0xffffffffu, want);
        if (mask) {
            const int leader = __ffs(static_cast<int>(mask)) - 1;
            std::uint32_t base = 0u;
            if (lane == leader) base = atomicAdd(&s.merge_cursor, static_cast<std::uint32_t>(__popc(mask)));
            base = __shfl_sync(0xffffffffu, base, leader);
            if (want) {
                const std::uint32_t o = base + __popc(mask & ((1u << lane) - 1u));
                if (o < kTopK) {
                    if (to_local) {
                        loc_row_e[o] = select::Entry{score, pos};
                    } else {
                        s.merged[o] = pos;
                    }
                }
            }
        }
    };

    auto locate = [&](std::uint32_t i) -> const select::Entry* {
        if (packed_uniform) return row_entries + i;
        std::uint32_t lo = 0u;
        std::uint32_t hi = static_cast<std::uint32_t>(splits);
        while (hi - lo > 1u) {
            const std::uint32_t mid = (lo + hi) >> 1;
            if (s.split_prefix[mid] <= i) lo = mid;
            else hi = mid;
        }
        return row_entries + static_cast<std::size_t>(lo) * static_cast<std::size_t>(slot_stride) +
               (i - s.split_prefix[lo]);
    };

    const std::uint32_t padded_t = (total + kMergeThreads - 1u) / kMergeThreads * kMergeThreads;
#pragma unroll 1
    for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < padded_t; i += kMergeThreads) {
        const bool act = (i < total);
        const std::uint32_t b = act ? select::coarse_fp16_bin(locate(i)->score) : 0u;
        select::warp_hist_add(s.histogram, act, b);
    }
    __syncthreads();

    select::find_bin_cta_1024(s.histogram, kTopK, tid, s.warp_sums, &s.merge_bin, &s.merge_above);
    __syncthreads();

    const std::uint32_t bin1 = s.merge_bin;
    const std::uint32_t in_bin1 = s.histogram[bin1];
    __syncthreads();

    if (in_bin1 <= static_cast<std::uint32_t>(kMergeCollectCap)) {
#pragma unroll 1
        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < padded_t; i += kMergeThreads) {
            bool gt = false;
            bool eq = false;
            select::Entry e{0.0f, 0u};
            if (i < total) {
                e = *locate(i);
                const std::uint32_t b = select::coarse_fp16_bin(e.score);
                gt = (b > bin1);
                eq = (b == bin1);
            }
            push_kept(gt, e.score, e.position);
            const std::uint32_t mask = __ballot_sync(0xffffffffu, eq);
            if (mask) {
                const int leader = __ffs(static_cast<int>(mask)) - 1;
                std::uint32_t base = 0u;
                if (lane == leader) base = atomicAdd(&s.collect_cursor, static_cast<std::uint32_t>(__popc(mask)));
                base = __shfl_sync(0xffffffffu, base, leader);
                if (eq) {
                    const std::uint32_t o = base + __popc(mask & ((1u << lane) - 1u));
                    if (o < static_cast<std::uint32_t>(kMergeCollectCap)) {
                        s.collect.keys[o] = select::order_key(e.score);
                        s.collect.ids[o] = e.position;
                    }
                }
            }
        }
        __syncthreads();
        const std::uint32_t rem = static_cast<std::uint32_t>(kTopK) - min(s.merge_cursor, static_cast<std::uint32_t>(kTopK));
        const std::uint32_t collected = s.collect_cursor;
        if (rem > 0u && collected > 0u) {
            select::Threshold th{0u, 0xffffffffu};
            if (collected > rem) {
                auto ck_at = [&](std::uint32_t idx) { return s.collect.keys[idx]; };
                auto cp_at = [&](std::uint32_t idx) { return s.collect.ids[idx]; };
                th = select::radix_threshold(collected, rem, ck_at, cp_at, s.scratch, tid, kMergeThreads, 0);
                __syncthreads();
            }
            const std::uint32_t cpadded = (collected + kMergeThreads - 1u) / kMergeThreads * kMergeThreads;
#pragma unroll 1
            for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < cpadded; i += kMergeThreads) {
                bool want = false;
                float sc = 0.0f;
                std::uint32_t pos = 0u;
                if (i < collected) {
                    const std::uint32_t k = s.collect.keys[i];
                    pos = s.collect.ids[i];
                    sc = select::key_score(k);
                    want = (collected <= rem) || select::kept(k, pos, th);
                }
                push_kept(want, sc, pos);
            }
        }
    } else {
        auto key_at = [&](std::uint32_t i) { return select::order_key(locate(i)->score); };
        auto pos_at = [&](std::uint32_t i) { return locate(i)->position; };
        const select::Threshold th =
            select::radix_threshold(total, kTopK, key_at, pos_at, s.scratch, tid, kMergeThreads, 0);
        __syncthreads();
#pragma unroll 1
        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < padded_t; i += kMergeThreads) {
            bool want = false;
            select::Entry e{0.0f, 0u};
            if (i < total) {
                e = *locate(i);
                want = select::kept(select::order_key(e.score), e.position, th);
            }
            push_kept(want, e.score, e.position);
        }
    }
    __syncthreads();
    finish_store_n(min(s.merge_cursor, static_cast<std::uint32_t>(kTopK)));
    }
}

cudaError_t ensure_rescore_merge_smem(cudaStream_t stream) {
    constexpr std::size_t kSmem = sizeof(SplitMergeShared) + 64u;
    int device = 0;
    cudaError_t err = cudaGetDevice(&device);
    if (err != cudaSuccess) return err;
    static std::mutex mu;
    static std::unordered_set<int> configured;
    {
        std::lock_guard<std::mutex> lock(mu);
        if (configured.count(device) != 0) return cudaSuccess;
    }
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const cudaError_t cap_err = cudaStreamIsCapturing(stream, &cap_status);
    if (cap_err == cudaErrorStreamCaptureImplicit ||
        (cap_err == cudaSuccess && cap_status != cudaStreamCaptureStatusNone)) {
        return cudaErrorStreamCaptureUnsupported;
    }
    err = cudaFuncSetAttribute(rescore_split_merge_kernel<true>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(kSmem));
    if (err != cudaSuccess) return err;
    {
        std::lock_guard<std::mutex> lock(mu);
        configured.insert(device);
    }
    return cudaSuccess;
}

}  // namespace

inline bool rescore_prefers_4wg(std::int32_t num_rows, std::int32_t max_cand_blocks) {
    if (num_rows <= 0 || max_cand_blocks <= 64) return false;
    // Large L2-resident Prefill (T >= 1024) benefits from 4 independent 1-WG CTAs/SM
    // without cross-WG compaction barriers.
    if (num_rows >= 1024) return false;
    // Decode B=128 and Verify T=160..640 saturate SMs at splits == 1 with 0 B workspace.
    if (num_rows > 66) return true;
    // For T <= 66, prefer 4-WG when floor(132/T) fills SMs cleanly (>= 124 CTAs) and either
    // splits <= 4 (low merge work: B=32, 64) or splits >= 24 (pos_direct/tiny chunks: B=1, V5).
    // Split-K keeps SMs filled at T=32..64; 1-row 4-WG fits one SM wave at T=80..128 and beats
    // MR4/MR5 there, until T > 132 where 1-row spills 2+ waves.
    const std::int32_t max_tiles = (max_cand_blocks + kBlocksPerTile - 1) / kBlocksPerTile;
    const std::int32_t max_useful = std::max<std::int32_t>(1, max_tiles / 4);
    const std::int32_t sp = std::min<std::int32_t>(std::min<std::int32_t>((num_rows == 1) ? 64 : (132 / num_rows), max_useful), 64);
    if (num_rows == 1) return sp >= 32;
    return (num_rows * sp >= 124) && (sp <= 4 || sp >= 24);
}

std::int32_t choose_rescore_splits(std::int32_t num_rows, std::int32_t max_cand_blocks) {
    if (num_rows <= 0 || max_cand_blocks <= 64) return 1;
    if (rescore_prefers_4wg(num_rows, max_cand_blocks)) {
        if (num_rows > 66) return 1;
        const std::int32_t max_tiles = (max_cand_blocks + kBlocksPerTile - 1) / kBlocksPerTile;
        const std::int32_t max_useful = std::max<std::int32_t>(1, max_tiles / 4);
        std::int32_t splits = (num_rows == 1) ? 64 : (132 / num_rows);
        splits = std::min<std::int32_t>(splits, max_useful);
        splits = std::min<std::int32_t>(splits, 64);
        return std::max<std::int32_t>(1, splits);
    }
    if (num_rows >= 128) return 1;
    const std::int32_t target_ctas = (num_rows <= 4) ? 128 : 512;
    const std::int32_t max_useful_splits = std::max<std::int32_t>(1, max_cand_blocks / 16);
    std::int32_t splits = (target_ctas + num_rows - 1) / num_rows;
    splits = std::min<std::int32_t>(splits, max_useful_splits);
    splits = std::min<std::int32_t>(splits, kMaxSplits);
    return std::max<std::int32_t>(1, splits);
}

std::size_t indexer_c1_rescore_workspace_bytes(std::int32_t max_rows, std::int32_t max_cand_blocks) {
    std::size_t mr5_split_bytes = 0;
    const char* mr5_sp_env = std::getenv("KEEL_DEEPSEEK_V41_INDEXER_RESCORE_SPLIT_MR5");
    if ((mr5_sp_env == nullptr || mr5_sp_env[0] != '0') && max_rows >= 2 && max_rows <= 330) {
        const std::int32_t min_groups = std::max<std::int32_t>(1, (max_rows + 4) / 5);
        const std::int32_t mr5_sp = std::max<std::int32_t>(1, std::min<std::int32_t>(8, 132 / min_groups));
        if (mr5_sp >= 2) {
            const std::size_t ts = static_cast<std::size_t>(max_rows) * static_cast<std::size_t>(mr5_sp);
            mr5_split_bytes =
                align_up_bytes(ts * static_cast<std::size_t>(kTopK) * sizeof(select::Entry), 256) +
                align_up_bytes(ts * sizeof(std::uint32_t), 256) +
                align_up_bytes(static_cast<std::size_t>(max_rows) * sizeof(std::uint32_t), 256);
        }
    }
    const std::int32_t splits = choose_rescore_splits(max_rows, max_cand_blocks);
    if (splits <= 1) return mr5_split_bytes;
    const std::int32_t stride = split_slot_stride(max_cand_blocks, splits);
    const std::size_t total_slots =
        static_cast<std::size_t>(max_rows) * static_cast<std::size_t>(splits);
    const std::size_t entries_bytes =
        align_up_bytes(total_slots * static_cast<std::size_t>(stride) * sizeof(select::Entry), 256);
    const std::size_t counts_bytes = align_up_bytes(total_slots * sizeof(std::uint32_t), 256);
    return std::max(mr5_split_bytes, entries_bytes + counts_bytes);
}

cudaError_t launch_indexer_c1_rescore(const IndexerC1RescoreParams& params,
                                      void* workspace,
                                      std::size_t workspace_bytes,
                                      cudaStream_t stream) {
    if (params.num_rows <= 0) return cudaSuccess;
    prepare_4wg_rescore_smem_attrs(stream);
    (void)ensure_rescore_merge_smem(stream);

    const bool pow2_ge8 = is_pow2(params.tokens_per_page) && params.tokens_per_page >= kCandidateBlockSize;
    const bool sharded = (params.shard_count > 1 && params.local_pos_entries_out != nullptr &&
                          params.local_pos_counts_out != nullptr);
    const std::int32_t shard_count = sharded ? params.shard_count : 1;
    const std::int32_t eff_cand_blocks =
        (params.max_cand_blocks + shard_count - 1) / shard_count;

    const bool use_4wg = pow2_ge8 && (params.max_cand_blocks <= kMaxCachedBlocks) &&
                         (sharded || rescore_prefers_4wg(params.num_rows, eff_cand_blocks));
    if (sharded && !use_4wg) {
        return cudaErrorInvalidValue;
    }
    // Single-kernel fused 4-WG C1 rescore + NVLink exchange-merge!
    // - For large T (T >= 16 TP8, T >= 32 TP4): splits=1 single-CTA fused (0 B workspace).
    // - For small T (B=1..2): multi-split last-CTA fused (1-2 WGMMA steps/WG + ZERO 2nd kernel launch!).
    if (sharded && use_4wg && params.tp_handle > 0 && eff_cand_blocks <= 512) {
        // Opt-in multi-row Split-K MR5 TP-fused C1 Rescore (KEEL_DEEPSEEK_V41_INDEXER_RESCORE_SPLIT_MR5=1).
        // Default auto path stays on single-split MR2/MR3 (rescore_tp_fused_mr_kernel), which avoids
        // the 5-row split-merge overhead and eliminates the T=270 performance cliff.
        const char* mr5_sp_env = std::getenv("KEEL_DEEPSEEK_V41_INDEXER_RESCORE_SPLIT_MR5");
        const bool enable_mr5_sp = (mr5_sp_env != nullptr && mr5_sp_env[0] == '1');
        if (enable_mr5_sp && workspace != nullptr && params.num_rows >= 2 && params.num_rows <= 330 &&
            params.num_rows > params.num_reqs) {
            const std::int32_t min_groups = std::max<std::int32_t>(1, (params.num_rows + 4) / 5);
            std::int32_t mr5_sp = std::min<std::int32_t>(8, 132 / min_groups);
            auto calc_mr5_ws = [&](std::int32_t sp) -> std::size_t {
                const std::size_t ts = static_cast<std::size_t>(params.num_rows) * static_cast<std::size_t>(sp);
                return align_up_bytes(ts * static_cast<std::size_t>(kTopK) * sizeof(select::Entry), 256) +
                       align_up_bytes(ts * sizeof(std::uint32_t), 256) +
                       align_up_bytes(static_cast<std::size_t>(params.num_rows) * sizeof(std::uint32_t), 256);
            };
            while (mr5_sp >= 2 && calc_mr5_ws(mr5_sp) > workspace_bytes) {
                --mr5_sp;
            }
            if (mr5_sp >= 2) {
                const cudaError_t mr5_st = launch_4wg_rescore_tp_fused_split_mr5(
                    params, mr5_sp, workspace, workspace_bytes, stream);
                if (mr5_st != cudaErrorInvalidValue) return mr5_st;
            }
        }
        const bool use_single_cta =
            (eff_cand_blocks <= 256 && params.num_rows >= 16) ||
            (eff_cand_blocks <= 512 && params.num_rows >= 32) ||
            (workspace == nullptr) || (params.num_rows > 64);
        if (use_single_cta) {
            return launch_4wg_rescore_tp_fused(params, stream, workspace, workspace_bytes);
        }
        std::int32_t f_splits =
            (eff_cand_blocks <= 256)
                ? ((params.num_rows <= 8) ? 8 : 4)
                : ((params.num_rows <= 8) ? 16 : 8);
        auto calc_f_ws = [&](std::int32_t sp, std::int32_t& st_out) -> std::size_t {
            st_out = split_slot_stride(eff_cand_blocks, sp);
            const std::size_t ts = static_cast<std::size_t>(params.num_rows) * static_cast<std::size_t>(sp);
            const std::size_t eb = align_up_bytes(ts * static_cast<std::size_t>(st_out) * sizeof(select::Entry), 256);
            const std::size_t cb = align_up_bytes(ts * sizeof(std::uint32_t), 256);
            return eb + cb;
        };
        std::int32_t f_stride = 256;
        while (f_splits > 1 &&
               (calc_f_ws(f_splits, f_stride) > workspace_bytes ||
                static_cast<std::int64_t>(f_splits) * static_cast<std::int64_t>(f_stride) > 4096 ||
                ((eff_cand_blocks + f_splits - 1) / f_splits) > 64)) {
            f_splits /= 2;
        }
        if (f_splits <= 1 || ((eff_cand_blocks + f_splits - 1) / f_splits) > 64) {
            return launch_4wg_rescore_tp_fused(params, stream, workspace, workspace_bytes);
        }
        const std::size_t total_slots =
            static_cast<std::size_t>(params.num_rows) * static_cast<std::size_t>(f_splits);
        const std::size_t entries_bytes =
            align_up_bytes(total_slots * static_cast<std::size_t>(f_stride) * sizeof(select::Entry), 256);
        auto* ws_b = static_cast<std::uint8_t*>(workspace);
        return launch_4wg_rescore_split_tp_fused(
            params, f_splits, f_stride, ws_b,
            reinterpret_cast<std::uint32_t*>(ws_b + entries_bytes), stream);
    }
    std::int32_t splits = choose_rescore_splits(params.num_rows, eff_cand_blocks);
    // For TP-sharded rescore, splits = 4 (TP8: 256 blks -> 64 blks/split = pos_direct!)
    // and splits = 8 (TP4: 512 blks -> 64 blks/split = pos_direct!) keep rescore_4wg_direct
    // fast (ZERO compaction, ZERO register_threshold) and rescore_split_merge in the
    // register-resident <= 4096 fast path. For large T, splits = 1 fills SMs cleanly.
    if (sharded && use_4wg) {
        if (eff_cand_blocks <= 256) {
            splits = (params.num_rows >= 16) ? 1 : std::min<std::int32_t>(splits, 4);
        } else if (eff_cand_blocks <= 512) {
            splits = (params.num_rows >= 32) ? 1 : std::min<std::int32_t>(splits, 8);
        }
    }

    auto calc_ws = [&](std::int32_t sp, std::int32_t& stride_out) -> std::size_t {
        stride_out = split_slot_stride(eff_cand_blocks, sp);
        const std::size_t total_slots =
            static_cast<std::size_t>(params.num_rows) * static_cast<std::size_t>(sp);
        const std::size_t eb = align_up_bytes(total_slots * static_cast<std::size_t>(stride_out) * sizeof(select::Entry), 256);
        const std::size_t cb = align_up_bytes(total_slots * sizeof(std::uint32_t), 256);
        return eb + cb;
    };
    std::int32_t stride = kTopK;
    while (splits > 1 && (workspace == nullptr || calc_ws(splits, stride) > workspace_bytes)) {
        splits /= 2;
    }

    if (splits <= 1) {
        cudaError_t st = cudaSuccess;
        bool tp1_gwide_done = false;
        if (!sharded && pow2_ge8 && params.num_rows >= 512 &&
            params.max_cand_blocks <= kMaxCachedBlocks && workspace != nullptr) {
            st = try_launch_4wg_rescore_tp1_gwide(params, workspace, workspace_bytes, stream, &tp1_gwide_done);
            if (st != cudaSuccess) return st;
        }
        if (tp1_gwide_done) {
            // Launched G=16/32 TMA Prefill rescore directly.
        } else if (use_4wg) {
            st = launch_4wg_rescore(params, 1, 0, nullptr, nullptr, stream);
        } else if (pow2_ge8) {
            rescore_single_cta_kernel<1536, 8, 2, true>
                <<<dim3(static_cast<unsigned>(params.num_rows)), dim3(128), 0, stream>>>(params);
            st = cudaGetLastError();
        } else {
            rescore_single_cta_kernel<1536, 8, 2, false>
                <<<dim3(static_cast<unsigned>(params.num_rows)), dim3(128), 0, stream>>>(params);
            st = cudaGetLastError();
        }
        if (st != cudaSuccess) return st;
        if (params.tp_handle > 0) {
            return launch_indexer_tp_exchange_merge(
                params.tp_handle, params.num_rows, false, 0,
                params.topk_indices_out, params.topk_row_stride,
                nullptr, 0,
                params.topk_positions_out, params.topk_pos_row_stride, params.topk_counts_out,
                stream);
        }
        return cudaSuccess;
    }

    const std::size_t needed = calc_ws(splits, stride);
    if (!workspace || workspace_bytes < needed) {
        return cudaErrorInvalidValue;
    }

    const std::size_t total_slots =
        static_cast<std::size_t>(params.num_rows) * static_cast<std::size_t>(splits);
    const std::size_t entries_bytes =
        align_up_bytes(total_slots * static_cast<std::size_t>(stride) * sizeof(select::Entry), 256);
    auto* ws_bytes = static_cast<std::uint8_t*>(workspace);
    auto* split_entries = reinterpret_cast<select::Entry*>(ws_bytes);
    auto* split_counts = reinterpret_cast<std::uint32_t*>(ws_bytes + entries_bytes);

    cudaError_t status = cudaSuccess;
    if (use_4wg) {
        status = launch_4wg_rescore(params, splits, stride, split_entries, split_counts, stream);
    } else if (pow2_ge8) {
        rescore_split_score_kernel<1536, 8, 2, true>
            <<<dim3(static_cast<unsigned>(params.num_rows), static_cast<unsigned>(splits)), dim3(128), 0, stream>>>(
                params, splits, stride, split_entries, split_counts);
        status = cudaGetLastError();
    } else {
        rescore_split_score_kernel<1536, 8, 2, false>
            <<<dim3(static_cast<unsigned>(params.num_rows), static_cast<unsigned>(splits)), dim3(128), 0, stream>>>(
                params, splits, stride, split_entries, split_counts);
        status = cudaGetLastError();
    }
    if (status != cudaSuccess) return status;

    if (params.tp_handle > 0 && splits <= 64) {
        return launch_indexer_tp_split_exchange_merge(
            params.tp_handle,
            split_entries, split_counts, stride,
            nullptr, nullptr, 0,
            splits, params.num_rows, false, 0,
            params.topk_indices_out, params.topk_row_stride,
            nullptr, 0,
            params.topk_positions_out, params.topk_pos_row_stride, params.topk_counts_out,
            stream);
    }

    auto* loc_e = sharded ? static_cast<select::Entry*>(params.local_pos_entries_out) : nullptr;
    auto* loc_c = sharded ? params.local_pos_counts_out : nullptr;
    if (static_cast<std::int64_t>(splits) * static_cast<std::int64_t>(stride) <= 8192) {
        constexpr std::size_t kMergeSmem = sizeof(SplitMergeFastShared) + 64u;
        rescore_split_merge_kernel<false>
            <<<dim3(static_cast<unsigned>(params.num_rows)), dim3(kMergeThreads), kMergeSmem, stream>>>(
                split_entries, split_counts, params.num_rows, splits, stride,
                params.topk_indices_out, params.topk_row_stride,
                params.topk_positions_out, params.topk_pos_row_stride, params.topk_counts_out,
                loc_e, loc_c);
    } else {
        constexpr std::size_t kMergeSmem = sizeof(SplitMergeShared) + 64u;
        cudaError_t smem_err = ensure_rescore_merge_smem(stream);
        if (smem_err != cudaSuccess) return smem_err;
        rescore_split_merge_kernel<true>
            <<<dim3(static_cast<unsigned>(params.num_rows)), dim3(kMergeThreads), kMergeSmem, stream>>>(
                split_entries, split_counts, params.num_rows, splits, stride,
                params.topk_indices_out, params.topk_row_stride,
                params.topk_positions_out, params.topk_pos_row_stride, params.topk_counts_out,
                loc_e, loc_c);
    }
    cudaError_t m_err = cudaGetLastError();
    if (m_err != cudaSuccess) return m_err;
    if (params.tp_handle > 0) {
        return launch_indexer_tp_exchange_merge(
            params.tp_handle, params.num_rows, false, 0,
            params.topk_indices_out, params.topk_row_stride,
            nullptr, 0,
            params.topk_positions_out, params.topk_pos_row_stride, params.topk_counts_out,
            stream);
    }
    return cudaSuccess;
}

}  // namespace keel_deepseek_v41::indexer
