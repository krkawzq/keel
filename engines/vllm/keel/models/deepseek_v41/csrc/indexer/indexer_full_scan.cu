// SM90a Lightning Indexer full-scan kernels for C2 plain (Layers 2/8/14) and
// C1 candidate_source (Layer 20).
//
// Reads planar 68 B/row MXFP4 paged `index_k_cache` directly into registers,
// folds E2M1 nibbles to E4M3 via `prmt.b32`, scores 64 positions x 32 heads
// (R=1: m64n32k32) or 64 positions x 128 heads (R=4 Prefill: m64n128k32),
// applies per-head ReLU + weighted sum, tracks Layer 20 8-position block maxes
// with newest-block +inf pinning, and selects exact deterministic top-512
// positions (and optional top-2048 blocks) with zero host synchronization.

#include "indexer/indexer_full_scan.h"
#include "indexer/indexer_select.cuh"
#include "indexer/indexer_tp_exchange.h"
#include "indexer/indexer_wgmma.cuh"

#include <cuda_fp16.h>

#include <atomic>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <unordered_set>
#include <vector>

namespace keel_deepseek_v41::indexer {
namespace {

inline constexpr int kMaxSplits = 128;
inline constexpr int kMergeThreads = 1024;
inline constexpr int kMergeStageCap = 16384;   // 128 KB SMEM staging (zero spills, tiny SASS!)
inline constexpr int kMergeCollectCap = 2048;  // Collects ONLY boundary bin (bin == bin1)
inline constexpr int kMergeHistBins = 4096;
inline constexpr std::uint32_t kBypassFlag = 0x80000000u;

__host__ __device__ constexpr std::size_t align_up_bytes(std::size_t n, std::size_t a) {
    return ((n + a - 1) / a) * a;
}

__host__ __device__ inline bool is_pow2(std::int32_t v) {
    return v > 0 && (v & (v - 1)) == 0;
}

__device__ __forceinline__ int ctz_u32(std::uint32_t v) {
    return __ffs(static_cast<int>(v)) - 1;
}

// Build 128B-swizzled E4M3 Q panel [32 heads x 128 channels] for `row` at N-offset `n_offset`.
// Called convergently by 128 threads (t in 0..127).
__device__ void build_q_smem_row(std::uint8_t* q_panel,
                                 float* weights_smem,
                                 const FoldTable& fold,
                                 const IndexerFullScanParams& p,
                                 std::int32_t row,
                                 int n_offset,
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
        const uint4 v = all[channel >> 5];
        const std::uint32_t words[4] = {v.x, v.y, v.z, v.w};
        const int in_group = channel & 31;
        return (words[in_group >> 3] >> (4 * (in_group & 7))) & 0xfu;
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

    const int n = n_offset + head;
    *reinterpret_cast<uint4*>(q_panel + swizzle128(n, 32 * k_step)) =
        make_uint4(out[0], out[1], out[2], out[3]);
    *reinterpret_cast<uint4*>(q_panel + swizzle128(n, 32 * k_step + 16)) =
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

template <int NAcc>
__device__ __forceinline__ void pin_accum(float (&acc)[NAcc]) {
#pragma unroll
    for (int i = 0; i < NAcc; ++i) {
        asm volatile("" : "+f"(acc[i]) :: "memory");
    }
}

template <bool Pow2Ge16>
__device__ __forceinline__ void load_k_tile_direct(const IndexerFullScanParams& p,
                                                   const std::int32_t* req_pages,
                                                   std::uint32_t page_shift,
                                                   std::uint32_t page_mask,
                                                   std::int64_t scale_plane_offset,
                                                   std::uint32_t tile,
                                                   int warp,
                                                   std::uint32_t tok_in_blk,
                                                   std::uint32_t max_vis,
                                                   int cq,
                                                   RawTile& raw) {
    const std::uint32_t pos0 = tile * kTilePositions + static_cast<std::uint32_t>(warp * 16) + tok_in_blk;
    const std::uint32_t pos1 = pos0 + 8u;
    raw.pos0 = pos0;
    raw.pos1 = pos1;
    raw.d0 = make_uint4(0u, 0u, 0u, 0u);
    raw.d1 = make_uint4(0u, 0u, 0u, 0u);
    raw.s0 = 0u;
    raw.s1 = 0u;
    raw.valid0 = pos0 < max_vis;
    raw.valid1 = pos1 < max_vis;

    if constexpr (Pow2Ge16) {
        // When rows_per_page is a power of 2 >= 16, all 16 positions owned by a warp
        // (warp * 16 .. warp * 16 + 15) lie on the exact same physical page.
        if (!raw.valid0 && !raw.valid1) return;
        const std::uint32_t page_idx = pos0 >> page_shift;
        if (page_idx >= static_cast<std::uint32_t>(p.max_pages)) {
            raw.valid0 = false;
            raw.valid1 = false;
            return;
        }
        const std::int32_t phys = load_phys_page(req_pages, page_idx, p.max_pages);
        if (phys < 0 || phys >= p.num_pages) {
            raw.valid0 = false;
            raw.valid1 = false;
            return;
        }
        const std::uint8_t* page_ptr = p.k_cache + static_cast<std::int64_t>(phys) * p.k_page_stride_bytes;
        if (raw.valid0) {
            const std::uint32_t in_page0 = pos0 & page_mask;
            raw.d0 = ldcs_u4(reinterpret_cast<const uint4*>(
                page_ptr + static_cast<std::int64_t>(in_page0) * kPackedBytesPerHead + cq * 16));
            raw.s0 = ldcs_u32(reinterpret_cast<const std::uint32_t*>(
                page_ptr + scale_plane_offset + static_cast<std::int64_t>(in_page0) * 4));
        }
        if (raw.valid1) {
            const std::uint32_t in_page1 = pos1 & page_mask;
            raw.d1 = ldcs_u4(reinterpret_cast<const uint4*>(
                page_ptr + static_cast<std::int64_t>(in_page1) * kPackedBytesPerHead + cq * 16));
            raw.s1 = ldcs_u32(reinterpret_cast<const std::uint32_t*>(
                page_ptr + scale_plane_offset + static_cast<std::int64_t>(in_page1) * 4));
        }
    } else {
        auto load_one = [&](std::uint32_t pos, bool& valid, uint4& d, std::uint32_t& sc) {
            if (!valid) return;
            const std::uint32_t page_idx = pos / static_cast<std::uint32_t>(p.rows_per_page);
            if (page_idx >= static_cast<std::uint32_t>(p.max_pages)) {
                valid = false;
                return;
            }
            const std::int32_t phys = load_phys_page(req_pages, page_idx, p.max_pages);
            if (phys < 0 || phys >= p.num_pages) {
                valid = false;
                return;
            }
            const std::uint32_t in_page = pos % static_cast<std::uint32_t>(p.rows_per_page);
            const std::uint8_t* page_ptr =
                p.k_cache + static_cast<std::int64_t>(phys) * p.k_page_stride_bytes;
            d = __ldg(reinterpret_cast<const uint4*>(
                page_ptr + static_cast<std::int64_t>(in_page) * kPackedBytesPerHead + cq * 16));
            sc = __ldg(reinterpret_cast<const std::uint32_t*>(
                page_ptr + scale_plane_offset + static_cast<std::int64_t>(in_page) * 4));
        };
        load_one(pos0, raw.valid0, raw.d0, raw.s0);
        load_one(pos1, raw.valid1, raw.d1, raw.s1);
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

__device__ __forceinline__ void issue_m64n128_k128(const std::uint8_t* q_panel,
                                                   const Fragment& f,
                                                   float (&acc)[64]) {
    wgmma_m64n128k32_e4m3_set(acc, f.a[0], make_q_descriptor(q_panel, 0));
    wgmma_m64n128k32_e4m3_add(acc, f.a[1], make_q_descriptor(q_panel, 1));
    wgmma_m64n128k32_e4m3_add(acc, f.a[2], make_q_descriptor(q_panel, 2));
    wgmma_m64n128k32_e4m3_add(acc, f.a[3], make_q_descriptor(q_panel, 3));
}

__device__ __forceinline__ void reduce_scores_offset(const float* acc_row,
                                                     const float (&w_reg)[8],
                                                     const Fragment& f,
                                                     float& out_score0,
                                                     float& out_score1) {
    float p0 = 0.0f;
    float p1 = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int base = 4 * j;
        p0 = fmaf(w_reg[2 * j], fmaxf(acc_row[base], 0.0f), p0);
        p0 = fmaf(w_reg[2 * j + 1], fmaxf(acc_row[base + 1], 0.0f), p0);
        p1 = fmaf(w_reg[2 * j], fmaxf(acc_row[base + 2], 0.0f), p1);
        p1 = fmaf(w_reg[2 * j + 1], fmaxf(acc_row[base + 3], 0.0f), p1);
    }
    p0 += __shfl_xor_sync(0xffffffffu, p0, 1);
    p1 += __shfl_xor_sync(0xffffffffu, p1, 1);
    p0 += __shfl_xor_sync(0xffffffffu, p0, 2);
    p1 += __shfl_xor_sync(0xffffffffu, p1, 2);
    out_score0 = sanitize_indexer_score(p0 * f.scale0);
    out_score1 = sanitize_indexer_score(p1 * f.scale1);
}

// Warp-reduce 8-token block max scores and append qualifying blocks (pinning newest block to +inf).
__device__ __forceinline__ void append_block_maxes(float score0,
                                                   float score1,
                                                   bool valid0,
                                                   bool valid1,
                                                   std::uint32_t pos0,
                                                   std::uint32_t pos1,
                                                   std::uint32_t last_blk,
                                                   select::Threshold bth_reg,
                                                   std::uint32_t* blk_count,
                                                   float* blk_scores,
                                                   std::uint32_t* blk_ids,
                                                   int lane) {
    float b0 = valid0 ? score0 : -INFINITY;
    float b1 = valid1 ? score1 : -INFINITY;
#pragma unroll
    for (int o = 4; o < 32; o *= 2) {
        b0 = fmaxf(b0, __shfl_xor_sync(0xffffffffu, b0, o));
        b1 = fmaxf(b1, __shfl_xor_sync(0xffffffffu, b1, o));
    }
    const bool take0 = (lane == 0);
    const bool take1 = (lane == 1);
    const std::uint32_t blk = (take0 ? pos0 : pos1) >> 3;
    float bscore = take0 ? b0 : b1;
    if (blk == last_blk) bscore = INFINITY;
    const bool bwant = (take0 || take1) && (bscore > -INFINITY) &&
                       select::better(select::order_key(bscore), blk, bth_reg);
    select::warp_append(bwant, bscore, blk, blk_count, blk_scores, blk_ids, lane);
}

// Same as above but pushes directly to global split entries when no local compaction is needed.
__device__ __forceinline__ void push_block_maxes_direct(float score0,
                                                        float score1,
                                                        bool valid0,
                                                        bool valid1,
                                                        std::uint32_t pos0,
                                                        std::uint32_t pos1,
                                                        std::uint32_t last_blk,
                                                        std::uint32_t* blk_cursor,
                                                        select::Entry* blk_entries,
                                                        int lane) {
    float b0 = valid0 ? score0 : -INFINITY;
    float b1 = valid1 ? score1 : -INFINITY;
#pragma unroll
    for (int o = 4; o < 32; o *= 2) {
        b0 = fmaxf(b0, __shfl_xor_sync(0xffffffffu, b0, o));
        b1 = fmaxf(b1, __shfl_xor_sync(0xffffffffu, b1, o));
    }
    const bool take0 = (lane == 0);
    const bool take1 = (lane == 1);
    const std::uint32_t blk = (take0 ? pos0 : pos1) >> 3;
    float bscore = take0 ? b0 : b1;
    if (blk == last_blk) bscore = INFINITY;
    const bool bwant = (take0 || take1) && (bscore > -INFINITY);
    select::warp_push_entry(bwant, select::Entry{bscore, blk}, blk_cursor, blk_entries, lane);
}

// Finalize a single-CTA candidate buffer [0..total) into sorted ascending top-`keep` int32 outputs (-1 padded).
// Marked __noinline__ with SMEM streaming when Capacity > 1536 so caller kernels stay <= 128 regs.
template <int Capacity, int SortCap>
__device__ __noinline__ void finalize_buffer_to_out(const float* scores,
                                                    const std::uint32_t* ids,
                                                    std::uint32_t total,
                                                    std::uint32_t keep,
                                                    std::int32_t* out_row,
                                                    std::int32_t* packed_pos_row,
                                                    std::int32_t* packed_cnt_out,
                                                    std::uint32_t* merged_s,
                                                    std::uint32_t* sort_scratch_s,
                                                    select::Scratch& scratch,
                                                    std::uint32_t* merge_cursor,
                                                    int tid,
                                                    int lane) {
    constexpr int kThreads = 128;
    select::Threshold th{0u, 0xffffffffu};
    if (total > keep) {
        auto key_at = [&](std::uint32_t i) { return select::order_key(scores[i]); };
        auto pos_at = [&](std::uint32_t i) { return ids[i]; };
        th = select::radix_threshold(total, keep, key_at, pos_at, scratch, tid, kThreads, 0);
    }
    if (tid == 0) *merge_cursor = 0u;
    __syncthreads();

    const std::uint32_t padded = (total + kThreads - 1u) / kThreads * kThreads;
    for (std::uint32_t idx = static_cast<std::uint32_t>(tid); idx < padded; idx += kThreads) {
        bool want = false;
        std::uint32_t cur_id = 0u;
        if (idx < total) {
            cur_id = ids[idx];
            want = (total <= keep) || select::kept(select::order_key(scores[idx]), cur_id, th);
        }
        const std::uint32_t mask = __ballot_sync(0xffffffffu, want);
        if (mask) {
            const int leader = __ffs(mask) - 1;
            std::uint32_t base = 0u;
            if (lane == leader) base = atomicAdd(merge_cursor, static_cast<std::uint32_t>(__popc(mask)));
            base = __shfl_sync(0xffffffffu, base, leader);
            if (want) {
                const std::uint32_t o = base + __popc(mask & ((1u << lane) - 1u));
                if (o < keep) merged_s[o] = cur_id;
            }
        }
    }
    __syncthreads();

    const std::uint32_t kept = min(*merge_cursor, keep);
    select::cta_sort<SortCap>(merged_s, sort_scratch_s, kept, tid, kThreads, 0);
    for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < keep; i += kThreads) {
        out_row[i] = (i < kept) ? static_cast<std::int32_t>(merged_s[i]) : -1;
        if (packed_pos_row != nullptr) {
            packed_pos_row[i] = (i < kept) ? static_cast<std::int32_t>(merged_s[i]) : 0;
        }
    }
    if (tid == 0 && packed_cnt_out != nullptr) *packed_cnt_out = static_cast<std::int32_t>(kept);
    __syncthreads();
}

// Finalize a split's local candidate buffer [0..n) into global `slot_entries` (top-`keep`).
template <int Capacity>
__device__ __noinline__ void finalize_buffer_to_split(const float* scores,
                                                      const std::uint32_t* ids,
                                                      std::uint32_t n,
                                                      std::uint32_t keep,
                                                      select::Entry* slot_entries,
                                                      std::uint32_t* slot_count_out,
                                                      select::Scratch& scratch,
                                                      std::uint32_t* out_cursor,
                                                      int tid,
                                                      int lane) {
    constexpr int kThreads = 128;
    select::Threshold th{0u, 0xffffffffu};
    if (n > keep) {
        auto key_at = [&](std::uint32_t i) { return select::order_key(scores[i]); };
        auto pos_at = [&](std::uint32_t i) { return ids[i]; };
        th = select::radix_threshold(n, keep, key_at, pos_at, scratch, tid, kThreads, 0);
    }
    if (tid == 0) *out_cursor = 0u;
    __syncthreads();

    const std::uint32_t padded = (n + kThreads - 1u) / kThreads * kThreads;
    for (std::uint32_t idx = static_cast<std::uint32_t>(tid); idx < padded; idx += kThreads) {
        bool want = false;
        float sc = 0.0f;
        std::uint32_t cur_id = 0u;
        if (idx < n) {
            sc = scores[idx];
            cur_id = ids[idx];
            want = (n <= keep) || select::kept(select::order_key(sc), cur_id, th);
        }
        select::warp_push_entry(want, select::Entry{sc, cur_id}, out_cursor, slot_entries, lane);
    }
    __syncthreads();
    if (tid == 0) *slot_count_out = min(*out_cursor, keep);
    __syncthreads();
}

// ============================================================================
// Kernel 1: Single-CTA R=1 Full Scan (128 threads, grid = T)
// ============================================================================

template <bool IsSource, int PosCap, int BlkCap>
struct R1SingleShared {
    alignas(1024) std::uint8_t q[kHeads * kHeadDim];  // 4 KB
    float weights[kHeads];
    FoldTable fold;
    float pos_scores[PosCap];
    std::uint32_t pos_ids[PosCap];
    std::uint32_t pos_count;
    select::Threshold pos_th;
    float blk_scores[IsSource ? BlkCap : 1];
    std::uint32_t blk_ids[IsSource ? BlkCap : 1];
    std::uint32_t blk_count;
    select::Threshold blk_th;
    std::uint32_t merged[IsSource ? kMaxCandidateBlocks : kTopK];
    std::uint32_t sort_scratch[IsSource ? kMaxCandidateBlocks : kTopK];
    select::Scratch scratch;
    std::uint32_t merge_cursor;
};

template <bool IsSource, bool Pow2Ge16, int PosCap, int BlkCap, int CheckEvery, int Prefetch>
__device__ void run_r1_single_row(R1SingleShared<IsSource, PosCap, BlkCap>& s,
                                  const IndexerFullScanParams& p,
                                  std::int32_t row,
                                  int tid,
                                  int warp,
                                  int lane,
                                  int quad,
                                  std::uint32_t tok_in_blk,
                                  std::uint32_t page_shift,
                                  std::uint32_t page_mask,
                                  std::int64_t scale_plane_offset) {
    constexpr int kThreads = 128;
    constexpr int kPosCompactTrigger = PosCap - CheckEvery * kTilePositions;
    constexpr int kPosCompactTarget = kTopK + 64;
    constexpr int kBlkCompactTrigger = BlkCap - CheckEvery * kBlocksPerTile;

    std::int32_t* pos_out = p.topk_indices_out + static_cast<std::int64_t>(row) * p.topk_row_stride;
    std::int32_t* packed_pos = (p.topk_positions_out != nullptr)
                                   ? (p.topk_positions_out + static_cast<std::int64_t>(row) * p.topk_pos_row_stride)
                                   : nullptr;
    std::int32_t* packed_cnt = (p.topk_counts_out != nullptr) ? (p.topk_counts_out + row) : nullptr;
    std::int32_t* blk_out =
        IsSource ? (p.candidate_blocks_out + static_cast<std::int64_t>(row) * p.cand_row_stride) : nullptr;
    const std::uint32_t max_cand = IsSource ? static_cast<std::uint32_t>(p.max_cand_blocks) : 0u;

    const std::int32_t causal_limit = clamp_causal_limit(
        p.row_causal_limits[row], p.max_pages, p.rows_per_page);
    const std::int32_t req = p.row_requests[row];

    if (causal_limit <= 0 || req < 0 || req >= p.num_reqs) {
        for (int i = tid; i < kTopK; i += kThreads) {
            pos_out[i] = -1;
            if (packed_pos != nullptr) packed_pos[i] = 0;
        }
        if (tid == 0 && packed_cnt != nullptr) *packed_cnt = 0;
        if constexpr (IsSource) {
            for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < max_cand; i += kThreads) blk_out[i] = -1;
        }
        return;
    }

    const std::uint32_t vis = static_cast<std::uint32_t>(causal_limit);
    const std::uint32_t num_vis_blocks = (vis + kCandidateBlockSize - 1u) / kCandidateBlockSize;

    // Short-context bypass: every visible position fits in top-512 (and every visible block fits in candidate_blocks).
    if (vis <= static_cast<std::uint32_t>(kTopK)) {
        for (int i = tid; i < kTopK; i += kThreads) {
            pos_out[i] = (static_cast<std::uint32_t>(i) < vis) ? i : -1;
            if (packed_pos != nullptr) packed_pos[i] = (static_cast<std::uint32_t>(i) < vis) ? i : 0;
        }
        if (tid == 0 && packed_cnt != nullptr) *packed_cnt = static_cast<std::int32_t>(vis);
        if constexpr (IsSource) {
            for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < max_cand; i += kThreads) {
                blk_out[i] = (i < num_vis_blocks) ? static_cast<std::int32_t>(i) : -1;
            }
        }
        return;
    }

    const bool need_blk_sel = IsSource && (num_vis_blocks > max_cand);
    const std::uint32_t last_blk = (vis - 1u) >> 3;

    if (tid == 0) {
        s.pos_count = 0u;
        s.pos_th = {0u, 0u};
        if constexpr (IsSource) {
            s.blk_count = 0u;
            s.blk_th = {0u, 0u};
        }
    }
    build_q_smem_row(s.q, s.weights, s.fold, p, row, 0, tid);
    fence_proxy_async_shared();
    __syncthreads();

    float w_reg[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        w_reg[2 * j] = s.weights[8 * j + 2 * quad];
        w_reg[2 * j + 1] = s.weights[8 * j + 2 * quad + 1];
    }

    const std::int32_t* req_pages = resolve_page_table_row(
        p.page_table, p.page_table_row_stride, p.page_table_num_rows, p.req_slot_ids, p.num_reqs, req);
    const std::uint32_t total_tiles = (vis + kTilePositions - 1u) / kTilePositions;

    RawTile raw[Prefetch];
#pragma unroll
    for (int u = 0; u < Prefetch; ++u) {
        if (static_cast<std::uint32_t>(u) < total_tiles) {
            load_k_tile_direct<Pow2Ge16>(p, req_pages, page_shift, page_mask, scale_plane_offset,
                                         static_cast<std::uint32_t>(u), warp, tok_in_blk, vis, quad, raw[u]);
        }
    }

    select::Threshold pos_th_reg{0u, 0u};
    select::Threshold blk_th_reg{0u, 0u};
    Fragment frag;
    float acc[16];

    for (std::uint32_t k0 = 0u; k0 < total_tiles; k0 += Prefetch) {
#pragma unroll
        for (int u = 0; u < Prefetch; ++u) {
            const std::uint32_t k = k0 + static_cast<std::uint32_t>(u);
            if (k < total_tiles) {
                build_fragment(s.fold, raw[u], quad, frag);
                issue_m64n32_k128(s.q, frag, acc);
                if (k + Prefetch < total_tiles) {
                    load_k_tile_direct<Pow2Ge16>(p, req_pages, page_shift, page_mask, scale_plane_offset,
                                                 k + Prefetch, warp, tok_in_blk, vis, quad, raw[u]);
                }
                wgmma_wait_group<0>();
                pin_fragment(frag);
                pin_accum(acc);

                float score0, score1;
                reduce_scores_offset(acc, w_reg, frag, score0, score1);

                const bool take0 = (quad == 0);
                const bool take1 = (quad == 1);
                const float score = take0 ? score0 : score1;
                const std::uint32_t pos = take0 ? frag.pos0 : frag.pos1;
                const bool want = ((take0 && frag.valid0) || (take1 && frag.valid1)) &&
                                  select::better(select::order_key(score), pos, pos_th_reg);
                select::warp_append(want, score, pos, &s.pos_count, s.pos_scores, s.pos_ids, lane);

                if constexpr (IsSource) {
                    if (need_blk_sel) {
                        append_block_maxes(score0, score1, frag.valid0, frag.valid1,
                                           frag.pos0, frag.pos1, last_blk, blk_th_reg,
                                           &s.blk_count, s.blk_scores, s.blk_ids, lane);
                    }
                }

                if ((k % CheckEvery) == (CheckEvery - 1u) && (k + 1u < total_tiles)) {
                    __syncthreads();
                    const bool need_pos_cmp = s.pos_count > static_cast<std::uint32_t>(kPosCompactTrigger);
                    const bool need_blk_cmp =
                        IsSource && need_blk_sel && (s.blk_count > static_cast<std::uint32_t>(kBlkCompactTrigger));
                    __syncthreads();
                    if (need_pos_cmp) {
                        select::compact_buffer_smem<PosCap, 128>(
                            s.pos_scores, s.pos_ids, s.pos_count, s.pos_th,
                            kTopK, kPosCompactTarget, s.scratch, tid, 0);
                        pos_th_reg = s.pos_th;
                    }
                    if constexpr (IsSource) {
                        if (need_blk_cmp) {
                            const std::uint32_t blk_target = min(max_cand + 128u, static_cast<std::uint32_t>(kBlkCompactTrigger));
                            select::compact_buffer_smem<BlkCap, 128>(
                                s.blk_scores, s.blk_ids, s.blk_count, s.blk_th,
                                max_cand, blk_target, s.scratch, tid, 0);
                            blk_th_reg = s.blk_th;
                        }
                    }
                }
            }
        }
    }
    wgmma_wait_group<0>();
    __syncthreads();

    finalize_buffer_to_out<PosCap, kTopK>(
        s.pos_scores, s.pos_ids, s.pos_count, kTopK, pos_out, packed_pos, packed_cnt,
        s.merged, s.sort_scratch, s.scratch, &s.merge_cursor, tid, lane);

    if constexpr (IsSource) {
        if (!need_blk_sel) {
            for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < max_cand; i += kThreads) {
                blk_out[i] = (i < num_vis_blocks) ? static_cast<std::int32_t>(i) : -1;
            }
        } else {
            finalize_buffer_to_out<BlkCap, kMaxCandidateBlocks>(
                s.blk_scores, s.blk_ids, s.blk_count, max_cand, blk_out, nullptr, nullptr,
                s.merged, s.sort_scratch, s.scratch, &s.merge_cursor, tid, lane);
        }
    }
}

template <bool IsSource, bool Pow2Ge16>
__global__ void __launch_bounds__(128, 4)
full_scan_r1_single_kernel(const __grid_constant__ IndexerFullScanParams p) {
    constexpr int kPosCap = 1536;
    constexpr int kBlkCap = 2560;
    using Shared = R1SingleShared<IsSource, kPosCap, kBlkCap>;

    extern __shared__ std::uint8_t raw_shared[];
    auto& s = *reinterpret_cast<Shared*>(
        raw_shared + ((1024u - (smem_u32(raw_shared) & 1023u)) & 1023u));

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
    const int quad = lane & 3;
    const std::uint32_t tok_in_blk = static_cast<std::uint32_t>(lane >> 2);
    const std::int32_t row = static_cast<std::int32_t>(blockIdx.x);
    if (row >= p.num_rows) return;

    if (tid == 0) s.fold = make_fold_table();
    __syncthreads();

    const std::uint32_t page_shift =
        Pow2Ge16 ? static_cast<std::uint32_t>(ctz_u32(static_cast<std::uint32_t>(p.rows_per_page))) : 0u;
    const std::uint32_t page_mask = static_cast<std::uint32_t>(p.rows_per_page - 1);
    const std::int64_t scale_plane_offset = static_cast<std::int64_t>(p.rows_per_page) * kPackedBytesPerHead;

    run_r1_single_row<IsSource, Pow2Ge16, kPosCap, kBlkCap, 12, 4>(
        s, p, row, tid, warp, lane, quad, tok_in_blk, page_shift, page_mask, scale_plane_offset);
}

// ============================================================================
// Kernel 2: Multi-Row R=4 Prefill Full Scan (128 threads, grid = ceil(T / 4))
// Shares each K tile load & fold across 4 consecutive rows of the same request
// via m64n128k32 WGMMA (4x K bandwidth and fold ALU reduction).
// ============================================================================

template <bool IsSource>
struct R4PrefillShared {
    static constexpr int kR = 4;
    static constexpr int kPosCap = 1024;
    static constexpr int kBlkCap = 2560;

    alignas(1024) std::uint8_t q[kR * kHeads * kHeadDim];  // 16 KB
    float weights[kR][kHeads];
    FoldTable fold;
    float pos_scores[kR][kPosCap];                         // 16 KB
    std::uint32_t pos_ids[kR][kPosCap];                    // 16 KB
    std::uint32_t pos_count[kR];
    select::Threshold pos_th[kR];
    float blk_scores[IsSource ? kR : 1][IsSource ? kBlkCap : 1];       // 40 KB if IsSource
    std::uint32_t blk_ids[IsSource ? kR : 1][IsSource ? kBlkCap : 1];  // 40 KB if IsSource
    std::uint32_t blk_count[kR];
    select::Threshold blk_th[kR];
    std::uint32_t merged[IsSource ? kMaxCandidateBlocks : kTopK];
    std::uint32_t sort_scratch[IsSource ? kMaxCandidateBlocks : kTopK];
    select::Scratch scratch;
    std::uint32_t merge_cursor;
};

template <bool IsSource, bool Pow2Ge16>
__global__ void __launch_bounds__(128, 1)
full_scan_r4_prefill_kernel(const __grid_constant__ IndexerFullScanParams p) {
    constexpr int kR = 4;
    constexpr int kThreads = 128;
    constexpr int kPosCap = R4PrefillShared<IsSource>::kPosCap;
    constexpr int kBlkCap = R4PrefillShared<IsSource>::kBlkCap;
    constexpr int kCheckEvery = 4;
    constexpr int kPrefetch = 2;
    constexpr int kPosCompactTrigger = kPosCap - kCheckEvery * kTilePositions;  // 768
    constexpr int kPosCompactTarget = kTopK + 64;                             // 576
    constexpr int kBlkCompactTrigger = kBlkCap - kCheckEvery * kBlocksPerTile;  // 2528

    using Shared = R4PrefillShared<IsSource>;
    extern __shared__ std::uint8_t raw_shared[];
    auto& s = *reinterpret_cast<Shared*>(
        raw_shared + ((1024u - (smem_u32(raw_shared) & 1023u)) & 1023u));

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
    const int quad = lane & 3;
    const std::uint32_t tok_in_blk = static_cast<std::uint32_t>(lane >> 2);

    const std::int32_t r0 = static_cast<std::int32_t>(blockIdx.x) * kR;
    if (r0 >= p.num_rows) return;
    const int r_cnt = min(kR, p.num_rows - r0);

    if (tid == 0) s.fold = make_fold_table();
    __syncthreads();

    const std::uint32_t page_shift =
        Pow2Ge16 ? static_cast<std::uint32_t>(ctz_u32(static_cast<std::uint32_t>(p.rows_per_page))) : 0u;
    const std::uint32_t page_mask = static_cast<std::uint32_t>(p.rows_per_page - 1);
    const std::int64_t scale_plane_offset = static_cast<std::int64_t>(p.rows_per_page) * kPackedBytesPerHead;
    const std::uint32_t max_cand = IsSource ? static_cast<std::uint32_t>(p.max_cand_blocks) : 0u;

    std::int32_t reqs[kR];
    std::int32_t lims[kR];
#pragma unroll
    for (int rr = 0; rr < kR; ++rr) {
        if (rr < r_cnt) {
            reqs[rr] = p.row_requests[r0 + rr];
            lims[rr] = clamp_causal_limit(p.row_causal_limits[r0 + rr], p.max_pages, p.rows_per_page);
        } else {
            reqs[rr] = -1;
            lims[rr] = 0;
        }
    }

    const bool same_req = (r_cnt == kR) && (reqs[0] >= 0 && reqs[0] < p.num_reqs) &&
                          (reqs[1] == reqs[0]) && (reqs[2] == reqs[0]) && (reqs[3] == reqs[0]);

    if (!same_req) {
        // Boundary or heterogeneous tile: process each row cleanly with R=1 WGMMA.
        for (int rr = 0; rr < r_cnt; ++rr) {
            const std::int32_t row = r0 + rr;
            std::int32_t* pos_out = p.topk_indices_out + static_cast<std::int64_t>(row) * p.topk_row_stride;
            std::int32_t* packed_out =
                p.topk_positions_out
                    ? (p.topk_positions_out + static_cast<std::int64_t>(row) * p.topk_pos_row_stride)
                    : nullptr;
            std::int32_t* count_out = p.topk_counts_out ? (p.topk_counts_out + row) : nullptr;
            std::int32_t* blk_out =
                IsSource ? (p.candidate_blocks_out + static_cast<std::int64_t>(row) * p.cand_row_stride) : nullptr;
            if (lims[rr] <= 0 || reqs[rr] < 0 || reqs[rr] >= p.num_reqs) {
                for (int i = tid; i < kTopK; i += kThreads) {
                    pos_out[i] = -1;
                    if (packed_out) packed_out[i] = -1;
                }
                if (count_out && tid == 0) *count_out = 0;
                if constexpr (IsSource) {
                    for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < max_cand; i += kThreads) blk_out[i] = -1;
                }
                __syncthreads();
                continue;
            }
            const std::uint32_t vis = static_cast<std::uint32_t>(lims[rr]);
            const std::uint32_t num_vis_blocks = (vis + kCandidateBlockSize - 1u) / kCandidateBlockSize;
            if (vis <= static_cast<std::uint32_t>(kTopK)) {
                for (int i = tid; i < kTopK; i += kThreads) {
                    const std::int32_t v = (static_cast<std::uint32_t>(i) < vis) ? i : -1;
                    pos_out[i] = v;
                    if (packed_out) packed_out[i] = v;
                }
                if (count_out && tid == 0) *count_out = static_cast<std::int32_t>(vis);
                if constexpr (IsSource) {
                    for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < max_cand; i += kThreads) {
                        blk_out[i] = (i < num_vis_blocks) ? static_cast<std::int32_t>(i) : -1;
                    }
                }
                __syncthreads();
                continue;
            }

            const bool need_blk_sel = IsSource && (num_vis_blocks > max_cand);
            const std::uint32_t last_blk = (vis - 1u) >> 3;
            if (tid == 0) {
                s.pos_count[0] = 0u;
                s.pos_th[0] = {0u, 0u};
                if constexpr (IsSource) {
                    s.blk_count[0] = 0u;
                    s.blk_th[0] = {0u, 0u};
                }
            }
            build_q_smem_row(s.q, s.weights[0], s.fold, p, row, 0, tid);
            fence_proxy_async_shared();
            __syncthreads();

            float w_reg[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                w_reg[2 * j] = s.weights[0][8 * j + 2 * quad];
                w_reg[2 * j + 1] = s.weights[0][8 * j + 2 * quad + 1];
            }

            const std::int32_t* req_pages = resolve_page_table_row(
                p.page_table, p.page_table_row_stride, p.page_table_num_rows, p.req_slot_ids, p.num_reqs, reqs[rr]);
            const std::uint32_t total_tiles = (vis + kTilePositions - 1u) / kTilePositions;
            RawTile raw[kPrefetch];
#pragma unroll
            for (int u = 0; u < kPrefetch; ++u) {
                if (static_cast<std::uint32_t>(u) < total_tiles) {
                    load_k_tile_direct<Pow2Ge16>(p, req_pages, page_shift, page_mask, scale_plane_offset,
                                                 static_cast<std::uint32_t>(u), warp, tok_in_blk, vis, quad, raw[u]);
                }
            }
            select::Threshold pos_th_reg{0u, 0u};
            select::Threshold blk_th_reg{0u, 0u};
            Fragment frag;
            float acc[16];
            for (std::uint32_t k0 = 0u; k0 < total_tiles; k0 += kPrefetch) {
#pragma unroll
                for (int u = 0; u < kPrefetch; ++u) {
                    const std::uint32_t k = k0 + static_cast<std::uint32_t>(u);
                    if (k < total_tiles) {
                        build_fragment(s.fold, raw[u], quad, frag);
                        wgmma_fence();
                        issue_m64n32_k128(s.q, frag, acc);
                        wgmma_commit_group();
                        if (k + kPrefetch < total_tiles) {
                            load_k_tile_direct<Pow2Ge16>(p, req_pages, page_shift, page_mask, scale_plane_offset,
                                                         k + kPrefetch, warp, tok_in_blk, vis, quad, raw[u]);
                        }
                        wgmma_wait_group<0>();
                        pin_fragment(frag);
                        pin_accum(acc);

                        float score0, score1;
                        reduce_scores_offset(acc, w_reg, frag, score0, score1);
                        const bool take0 = (quad == 0);
                        const bool take1 = (quad == 1);
                        const float score = take0 ? score0 : score1;
                        const std::uint32_t pos = take0 ? frag.pos0 : frag.pos1;
                        const bool want = ((take0 && frag.valid0) || (take1 && frag.valid1)) &&
                                          select::better(select::order_key(score), pos, pos_th_reg);
                        select::warp_append(want, score, pos, &s.pos_count[0], s.pos_scores[0], s.pos_ids[0], lane);

                        if constexpr (IsSource) {
                            if (need_blk_sel) {
                                append_block_maxes(score0, score1, frag.valid0, frag.valid1,
                                                   frag.pos0, frag.pos1, last_blk, blk_th_reg,
                                                   &s.blk_count[0], s.blk_scores[0], s.blk_ids[0], lane);
                            }
                        }
                        if ((k % kCheckEvery) == (kCheckEvery - 1u) && (k + 1u < total_tiles)) {
                            __syncthreads();
                            const bool nc_p = s.pos_count[0] > static_cast<std::uint32_t>(kPosCompactTrigger);
                            const bool nc_b = IsSource && need_blk_sel &&
                                              (s.blk_count[0] > static_cast<std::uint32_t>(kBlkCompactTrigger));
                            __syncthreads();
                            if (nc_p) {
                                select::compact_buffer_smem<kPosCap, 128>(
                                    s.pos_scores[0], s.pos_ids[0], s.pos_count[0], s.pos_th[0],
                                    kTopK, kPosCompactTarget, s.scratch, tid, 0);
                                pos_th_reg = s.pos_th[0];
                            }
                            if constexpr (IsSource) {
                                if (nc_b) {
                                    const std::uint32_t bt = min(max_cand + 128u, static_cast<std::uint32_t>(kBlkCompactTrigger));
                                    select::compact_buffer_smem<kBlkCap, 128>(
                                        s.blk_scores[0], s.blk_ids[0], s.blk_count[0], s.blk_th[0],
                                        max_cand, bt, s.scratch, tid, 0);
                                    blk_th_reg = s.blk_th[0];
                                }
                            }
                        }
                    }
                }
            }
            wgmma_wait_group<0>();
            __syncthreads();

            finalize_buffer_to_out<kPosCap, kTopK>(
                s.pos_scores[0], s.pos_ids[0], s.pos_count[0], kTopK, pos_out,
                packed_out, count_out,
                s.merged, s.sort_scratch, s.scratch, &s.merge_cursor, tid, lane);
            if constexpr (IsSource) {
                if (!need_blk_sel) {
                    for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < max_cand; i += kThreads) {
                        blk_out[i] = (i < num_vis_blocks) ? static_cast<std::int32_t>(i) : -1;
                    }
                } else {
                    finalize_buffer_to_out<kBlkCap, kMaxCandidateBlocks>(
                        s.blk_scores[0], s.blk_ids[0], s.blk_count[0], max_cand, blk_out,
                        nullptr, nullptr,
                        s.merged, s.sort_scratch, s.scratch, &s.merge_cursor, tid, lane);
                }
                __syncthreads();
            }
        }
        return;
    }

    // Fast path: all 4 rows share the same request.
    std::uint32_t vis[kR];
    std::uint32_t num_vis_blks[kR];
    std::uint32_t last_blk[kR];
    bool need_blk_sel[kR];
    std::uint32_t max_vis = 0u;
    bool any_blk_sel = false;
#pragma unroll
    for (int rr = 0; rr < kR; ++rr) {
        vis[rr] = lims[rr] > 0 ? static_cast<std::uint32_t>(lims[rr]) : 0u;
        num_vis_blks[rr] = (vis[rr] + kCandidateBlockSize - 1u) / kCandidateBlockSize;
        last_blk[rr] = vis[rr] > 0u ? ((vis[rr] - 1u) >> 3) : 0xffffffffu;
        need_blk_sel[rr] = IsSource && (num_vis_blks[rr] > max_cand);
        max_vis = max(max_vis, vis[rr]);
        any_blk_sel = any_blk_sel || need_blk_sel[rr];
    }

    if (max_vis <= static_cast<std::uint32_t>(kTopK)) {
#pragma unroll
        for (int rr = 0; rr < kR; ++rr) {
            const std::int32_t row = r0 + rr;
            std::int32_t* pos_out = p.topk_indices_out + static_cast<std::int64_t>(row) * p.topk_row_stride;
            std::int32_t* packed_pos =
                (p.topk_positions_out != nullptr)
                    ? (p.topk_positions_out + static_cast<std::int64_t>(row) * p.topk_pos_row_stride)
                    : nullptr;
            for (int i = tid; i < kTopK; i += kThreads) {
                pos_out[i] = (static_cast<std::uint32_t>(i) < vis[rr]) ? i : -1;
                if (packed_pos != nullptr) packed_pos[i] = (static_cast<std::uint32_t>(i) < vis[rr]) ? i : 0;
            }
            if (tid == 0 && p.topk_counts_out != nullptr) {
                p.topk_counts_out[row] = static_cast<std::int32_t>(vis[rr]);
            }
            if constexpr (IsSource) {
                std::int32_t* blk_out = p.candidate_blocks_out + static_cast<std::int64_t>(row) * p.cand_row_stride;
                for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < max_cand; i += kThreads) {
                    blk_out[i] = (i < num_vis_blks[rr]) ? static_cast<std::int32_t>(i) : -1;
                }
            }
        }
        return;
    }

    if (tid < kR) {
        s.pos_count[tid] = 0u;
        s.pos_th[tid] = {0u, 0u};
        if constexpr (IsSource) {
            s.blk_count[tid] = 0u;
            s.blk_th[tid] = {0u, 0u};
        }
    }
#pragma unroll
    for (int rr = 0; rr < kR; ++rr) {
        build_q_smem_row(s.q, s.weights[rr], s.fold, p, r0 + rr, rr * kHeads, tid);
    }
    fence_proxy_async_shared();
    __syncthreads();

    float w_reg[kR][8];
#pragma unroll
    for (int rr = 0; rr < kR; ++rr) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            w_reg[rr][2 * j] = s.weights[rr][8 * j + 2 * quad];
            w_reg[rr][2 * j + 1] = s.weights[rr][8 * j + 2 * quad + 1];
        }
    }

    const std::int32_t* req_pages = resolve_page_table_row(
        p.page_table, p.page_table_row_stride, p.page_table_num_rows, p.req_slot_ids, p.num_reqs, reqs[0]);
    const std::uint32_t total_tiles = (max_vis + kTilePositions - 1u) / kTilePositions;

    RawTile raw[kPrefetch];
#pragma unroll
    for (int u = 0; u < kPrefetch; ++u) {
        if (static_cast<std::uint32_t>(u) < total_tiles) {
            load_k_tile_direct<Pow2Ge16>(p, req_pages, page_shift, page_mask, scale_plane_offset,
                                         static_cast<std::uint32_t>(u), warp, tok_in_blk, max_vis, quad, raw[u]);
        }
    }

    select::Threshold pos_th_reg[kR];
    select::Threshold blk_th_reg[kR];
#pragma unroll
    for (int rr = 0; rr < kR; ++rr) {
        pos_th_reg[rr] = {0u, 0u};
        blk_th_reg[rr] = {0u, 0u};
    }

    Fragment frag;
    float acc[64];

    for (std::uint32_t k0 = 0u; k0 < total_tiles; k0 += kPrefetch) {
#pragma unroll
        for (int u = 0; u < kPrefetch; ++u) {
            const std::uint32_t k = k0 + static_cast<std::uint32_t>(u);
            if (k < total_tiles) {
                build_fragment(s.fold, raw[u], quad, frag);
                wgmma_fence();
                issue_m64n128_k128(s.q, frag, acc);
                wgmma_commit_group();
                if (k + kPrefetch < total_tiles) {
                    load_k_tile_direct<Pow2Ge16>(p, req_pages, page_shift, page_mask, scale_plane_offset,
                                                 k + kPrefetch, warp, tok_in_blk, max_vis, quad, raw[u]);
                }
                wgmma_wait_group<0>();
                pin_fragment(frag);
                pin_accum(acc);

                const bool take0 = (quad == 0);
                const bool take1 = (quad == 1);
                const std::uint32_t pos = take0 ? frag.pos0 : frag.pos1;

#pragma unroll
                for (int rr = 0; rr < kR; ++rr) {
                    float score0, score1;
                    reduce_scores_offset(acc + 16 * rr, w_reg[rr], frag, score0, score1);
                    const bool v0 = frag.valid0 && (frag.pos0 < vis[rr]);
                    const bool v1 = frag.valid1 && (frag.pos1 < vis[rr]);
                    const float score = take0 ? score0 : score1;
                    const bool want = ((take0 && v0) || (take1 && v1)) &&
                                      select::better(select::order_key(score), pos, pos_th_reg[rr]);
                    select::warp_append(want, score, pos, &s.pos_count[rr], s.pos_scores[rr], s.pos_ids[rr], lane);

                    if constexpr (IsSource) {
                        if (need_blk_sel[rr]) {
                            append_block_maxes(score0, score1, v0, v1,
                                               frag.pos0, frag.pos1, last_blk[rr], blk_th_reg[rr],
                                               &s.blk_count[rr], s.blk_scores[rr], s.blk_ids[rr], lane);
                        }
                    }
                }

                if ((k % kCheckEvery) == (kCheckEvery - 1u) && (k + 1u < total_tiles)) {
                    __syncthreads();
                    bool nc_p[kR];
                    bool nc_b[kR];
#pragma unroll
                    for (int rr = 0; rr < kR; ++rr) {
                        nc_p[rr] = s.pos_count[rr] > static_cast<std::uint32_t>(kPosCompactTrigger);
                        nc_b[rr] = IsSource && need_blk_sel[rr] &&
                                   (s.blk_count[rr] > static_cast<std::uint32_t>(kBlkCompactTrigger));
                    }
                    __syncthreads();
#pragma unroll 1
                    for (int rr = 0; rr < kR; ++rr) {
                        if (nc_p[rr]) {
                            select::compact_buffer_smem<kPosCap, 128>(
                                s.pos_scores[rr], s.pos_ids[rr], s.pos_count[rr], s.pos_th[rr],
                                kTopK, kPosCompactTarget, s.scratch, tid, 0);
                            pos_th_reg[rr] = s.pos_th[rr];
                        }
                        if constexpr (IsSource) {
                            if (nc_b[rr]) {
                                const std::uint32_t bt = min(max_cand + 128u, static_cast<std::uint32_t>(kBlkCompactTrigger));
                                select::compact_buffer_smem<kBlkCap, 128>(
                                    s.blk_scores[rr], s.blk_ids[rr], s.blk_count[rr], s.blk_th[rr],
                                    max_cand, bt, s.scratch, tid, 0);
                                blk_th_reg[rr] = s.blk_th[rr];
                            }
                        }
                    }
                }
            }
        }
    }
    wgmma_wait_group<0>();
    __syncthreads();

#pragma unroll 1
    for (int rr = 0; rr < kR; ++rr) {
        std::int32_t* pos_out = p.topk_indices_out + static_cast<std::int64_t>(r0 + rr) * p.topk_row_stride;
        std::int32_t* packed_pos =
            (p.topk_positions_out != nullptr)
                ? (p.topk_positions_out + static_cast<std::int64_t>(r0 + rr) * p.topk_pos_row_stride)
                : nullptr;
        std::int32_t* packed_cnt = (p.topk_counts_out != nullptr) ? (p.topk_counts_out + (r0 + rr)) : nullptr;
        if (vis[rr] == 0u) {
            for (int i = tid; i < kTopK; i += kThreads) {
                pos_out[i] = -1;
                if (packed_pos != nullptr) packed_pos[i] = 0;
            }
            if (tid == 0 && packed_cnt != nullptr) *packed_cnt = 0;
            __syncthreads();
        } else {
            finalize_buffer_to_out<kPosCap, kTopK>(
                s.pos_scores[rr], s.pos_ids[rr], s.pos_count[rr], kTopK, pos_out, packed_pos, packed_cnt,
                s.merged, s.sort_scratch, s.scratch, &s.merge_cursor, tid, lane);
        }
        if constexpr (IsSource) {
            std::int32_t* blk_out = p.candidate_blocks_out + static_cast<std::int64_t>(r0 + rr) * p.cand_row_stride;
            if (!need_blk_sel[rr]) {
                for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < max_cand; i += kThreads) {
                    blk_out[i] = (i < num_vis_blks[rr]) ? static_cast<std::int32_t>(i) : -1;
                }
                __syncthreads();
            } else {
                finalize_buffer_to_out<kBlkCap, kMaxCandidateBlocks>(
                    s.blk_scores[rr], s.blk_ids[rr], s.blk_count[rr], max_cand, blk_out, nullptr, nullptr,
                    s.merged, s.sort_scratch, s.scratch, &s.merge_cursor, tid, lane);
            }
        }
    }
}

// ============================================================================
// Kernel 3A: Split-K Score (128 threads, grid = (T, splits), splits > 1)
// ============================================================================

template <bool IsSource, int PosCap, int BlkCap>
struct SplitScoreShared {
    alignas(1024) std::uint8_t q[kHeads * kHeadDim];  // 4 KB
    float weights[kHeads];
    FoldTable fold;
    float pos_scores[PosCap];
    std::uint32_t pos_ids[PosCap];
    std::uint32_t pos_count;
    select::Threshold pos_th;
    float blk_scores[IsSource ? BlkCap : 1];
    std::uint32_t blk_ids[IsSource ? BlkCap : 1];
    std::uint32_t blk_count;
    select::Threshold blk_th;
    select::Scratch scratch;
    std::uint32_t out_cursor;
    std::uint32_t blk_out_cursor;
};

template <bool IsSource, bool Pow2Ge16>
__global__ void __launch_bounds__(128, 4)
full_scan_split_score_kernel(const __grid_constant__ IndexerFullScanParams p,
                             std::int32_t splits,
                             std::int32_t pos_slot_stride,
                             select::Entry* pos_entries,
                             std::uint32_t* pos_counts,
                             std::int32_t blk_slot_stride,
                             select::Entry* blk_entries,
                             std::uint32_t* blk_counts) {
    constexpr int kPosCap = 1536;
    constexpr int kBlkCap = 2560;
    constexpr int kCheckEvery = 12;
    constexpr int kPrefetch = 4;
    constexpr int kPosCompactTrigger = kPosCap - kCheckEvery * kTilePositions;
    constexpr int kPosCompactTarget = kTopK + 64;
    constexpr int kBlkCompactTrigger = kBlkCap - kCheckEvery * kBlocksPerTile;

    using Shared = SplitScoreShared<IsSource, kPosCap, kBlkCap>;
    extern __shared__ std::uint8_t raw_shared[];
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

    const std::size_t slot_idx =
        static_cast<std::size_t>(row) * static_cast<std::size_t>(splits) + static_cast<std::size_t>(split);
    select::Entry* row_pos_entries = pos_entries + slot_idx * static_cast<std::size_t>(pos_slot_stride);
    select::Entry* row_blk_entries =
        IsSource ? (blk_entries + slot_idx * static_cast<std::size_t>(blk_slot_stride)) : nullptr;
    const std::uint32_t max_cand = IsSource ? static_cast<std::uint32_t>(p.max_cand_blocks) : 0u;

    const std::int32_t causal_limit = clamp_causal_limit(
        p.row_causal_limits[row], p.max_pages, p.rows_per_page);
    const std::int32_t req = p.row_requests[row];

    if (causal_limit <= 0 || req < 0 || req >= p.num_reqs) {
        if (tid == 0) {
            pos_counts[slot_idx] = (split == 0) ? (kBypassFlag | 0u) : 0u;
            if constexpr (IsSource) blk_counts[slot_idx] = (split == 0) ? (kBypassFlag | 0u) : 0u;
        }
        return;
    }

    const std::uint32_t vis = static_cast<std::uint32_t>(causal_limit);
    const std::uint32_t num_vis_blocks = (vis + kCandidateBlockSize - 1u) / kCandidateBlockSize;

    // Short-context bypass: zero scoring work; merge kernel fills 0..vis-1 directly.
    if (vis <= static_cast<std::uint32_t>(kTopK)) {
        if (tid == 0) {
            pos_counts[slot_idx] = (split == 0) ? (kBypassFlag | vis) : 0u;
            if constexpr (IsSource) {
                blk_counts[slot_idx] = (split == 0) ? (kBypassFlag | num_vis_blocks) : 0u;
            }
        }
        return;
    }

    const bool need_blk_sel = IsSource && (num_vis_blocks > max_cand);
    if constexpr (IsSource) {
        if (!need_blk_sel && tid == 0) {
            blk_counts[slot_idx] = (split == 0) ? (kBypassFlag | num_vis_blocks) : 0u;
        }
    }

    const std::uint32_t total_tiles = (vis + kTilePositions - 1u) / kTilePositions;
    const std::uint32_t per_split = (total_tiles + static_cast<std::uint32_t>(splits) - 1u) /
                                    static_cast<std::uint32_t>(splits);
    const std::uint32_t tile_begin = min(total_tiles, static_cast<std::uint32_t>(split) * per_split);
    const std::uint32_t tile_end = min(total_tiles, tile_begin + per_split);
    if (tile_begin >= tile_end) {
        if (tid == 0) {
            pos_counts[slot_idx] = 0u;
            if constexpr (IsSource) {
                if (need_blk_sel) blk_counts[slot_idx] = 0u;
            }
        }
        return;
    }

    const std::uint32_t split_tiles = tile_end - tile_begin;
    const bool pos_direct = (split_tiles * kTilePositions <= static_cast<std::uint32_t>(pos_slot_stride));
    const bool blk_direct =
        IsSource && need_blk_sel && (split_tiles * kBlocksPerTile <= static_cast<std::uint32_t>(blk_slot_stride));
    const std::uint32_t last_blk = (vis - 1u) >> 3;

    if (tid == 0) {
        s.fold = make_fold_table();
        s.pos_count = 0u;
        s.pos_th = {0u, 0u};
        s.out_cursor = 0u;
        if constexpr (IsSource) {
            s.blk_count = 0u;
            s.blk_th = {0u, 0u};
            s.blk_out_cursor = 0u;
        }
    }
    __syncthreads();

    build_q_smem_row(s.q, s.weights, s.fold, p, row, 0, tid);
    fence_proxy_async_shared();
    __syncthreads();

    float w_reg[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        w_reg[2 * j] = s.weights[8 * j + 2 * quad];
        w_reg[2 * j + 1] = s.weights[8 * j + 2 * quad + 1];
    }

    const std::int32_t* req_pages = resolve_page_table_row(
        p.page_table, p.page_table_row_stride, p.page_table_num_rows, p.req_slot_ids, p.num_reqs, req);
    const std::uint32_t page_shift =
        Pow2Ge16 ? static_cast<std::uint32_t>(ctz_u32(static_cast<std::uint32_t>(p.rows_per_page))) : 0u;
    const std::uint32_t page_mask = static_cast<std::uint32_t>(p.rows_per_page - 1);
    const std::int64_t scale_plane_offset = static_cast<std::int64_t>(p.rows_per_page) * kPackedBytesPerHead;

    RawTile raw[kPrefetch];
#pragma unroll
    for (int u = 0; u < kPrefetch; ++u) {
        if (static_cast<std::uint32_t>(u) < split_tiles) {
            load_k_tile_direct<Pow2Ge16>(p, req_pages, page_shift, page_mask, scale_plane_offset,
                                         tile_begin + static_cast<std::uint32_t>(u), warp, tok_in_blk, vis, quad, raw[u]);
        }
    }

    select::Threshold pos_th_reg{0u, 0u};
    select::Threshold blk_th_reg{0u, 0u};
    Fragment frag;
    float acc[16];

    for (std::uint32_t k0 = 0u; k0 < split_tiles; k0 += kPrefetch) {
#pragma unroll
        for (int u = 0; u < kPrefetch; ++u) {
            const std::uint32_t k = k0 + static_cast<std::uint32_t>(u);
            if (k < split_tiles) {
                build_fragment(s.fold, raw[u], quad, frag);
                issue_m64n32_k128(s.q, frag, acc);
                if (k + kPrefetch < split_tiles) {
                    load_k_tile_direct<Pow2Ge16>(p, req_pages, page_shift, page_mask, scale_plane_offset,
                                                 tile_begin + k + kPrefetch, warp, tok_in_blk, vis, quad, raw[u]);
                }
                wgmma_wait_group<0>();
                pin_fragment(frag);
                pin_accum(acc);

                float score0, score1;
                reduce_scores_offset(acc, w_reg, frag, score0, score1);

                const bool take0 = (quad == 0);
                const bool take1 = (quad == 1);
                const float score = take0 ? score0 : score1;
                const std::uint32_t pos = take0 ? frag.pos0 : frag.pos1;
                const bool valid_pos = (take0 && frag.valid0) || (take1 && frag.valid1);

                if (pos_direct) {
                    select::warp_push_entry(valid_pos, select::Entry{score, pos}, &s.out_cursor, row_pos_entries, lane);
                } else {
                    const bool want = valid_pos && select::better(select::order_key(score), pos, pos_th_reg);
                    select::warp_append(want, score, pos, &s.pos_count, s.pos_scores, s.pos_ids, lane);
                }

                if constexpr (IsSource) {
                    if (need_blk_sel) {
                        if (blk_direct) {
                            push_block_maxes_direct(score0, score1, frag.valid0, frag.valid1,
                                                    frag.pos0, frag.pos1, last_blk,
                                                    &s.blk_out_cursor, row_blk_entries, lane);
                        } else {
                            append_block_maxes(score0, score1, frag.valid0, frag.valid1,
                                               frag.pos0, frag.pos1, last_blk, blk_th_reg,
                                               &s.blk_count, s.blk_scores, s.blk_ids, lane);
                        }
                    }
                }

                if ((!pos_direct || (IsSource && need_blk_sel && !blk_direct)) &&
                    (k % kCheckEvery) == (kCheckEvery - 1u) && (k + 1u < split_tiles)) {
                    __syncthreads();
                    const bool nc_p = !pos_direct && (s.pos_count > static_cast<std::uint32_t>(kPosCompactTrigger));
                    const bool nc_b = IsSource && need_blk_sel && !blk_direct &&
                                      (s.blk_count > static_cast<std::uint32_t>(kBlkCompactTrigger));
                    __syncthreads();
                    if (nc_p) {
                        select::compact_buffer_smem<kPosCap, 128>(
                            s.pos_scores, s.pos_ids, s.pos_count, s.pos_th,
                            kTopK, kPosCompactTarget, s.scratch, tid, 0);
                        pos_th_reg = s.pos_th;
                    }
                    if constexpr (IsSource) {
                        if (nc_b) {
                            const std::uint32_t bt = min(max_cand + 128u, static_cast<std::uint32_t>(kBlkCompactTrigger));
                            select::compact_buffer_smem<kBlkCap, 128>(
                                s.blk_scores, s.blk_ids, s.blk_count, s.blk_th,
                                max_cand, bt, s.scratch, tid, 0);
                            blk_th_reg = s.blk_th;
                        }
                    }
                }
            }
        }
    }
    wgmma_wait_group<0>();
    __syncthreads();

    if (pos_direct) {
        if (tid == 0) pos_counts[slot_idx] = min(s.out_cursor, static_cast<std::uint32_t>(pos_slot_stride));
    } else {
        finalize_buffer_to_split<kPosCap>(
            s.pos_scores, s.pos_ids, s.pos_count, static_cast<std::uint32_t>(pos_slot_stride),
            row_pos_entries, &pos_counts[slot_idx], s.scratch, &s.out_cursor, tid, lane);
    }

    if constexpr (IsSource) {
        if (need_blk_sel) {
            if (blk_direct) {
                if (tid == 0) blk_counts[slot_idx] = min(s.blk_out_cursor, static_cast<std::uint32_t>(blk_slot_stride));
            } else {
                finalize_buffer_to_split<kBlkCap>(
                    s.blk_scores, s.blk_ids, s.blk_count, static_cast<std::uint32_t>(blk_slot_stride),
                    row_blk_entries, &blk_counts[slot_idx], s.scratch, &s.blk_out_cursor, tid, lane);
            }
        }
    }
}

// ============================================================================
// Kernel 3B: Split-K Merge (1024 threads, grid = (T, IsSource ? 2 : 1))
// Compact L1-I-cache-resident SMEM-staged merge (`#pragma unroll 1`, ~1K SASS
// instructions, zero register spills): 1 vectorized read pass into SMEM +
// 4096-bin FP16 histogram + direct bin > bin1 emit + boundary-only tie-break.
// ============================================================================

template <int MaxKeep>
struct SplitMergeFastShared {
    std::uint32_t split_counts_s[kMaxSplits];
    std::uint32_t split_prefix[kMaxSplits + 1];
    select::Fast256Scratch fs;                     // 3.2 KB
    std::uint32_t merged[MaxKeep];                 // 2 or 8 KB
    std::uint32_t sort_scratch[MaxKeep];           // 2 or 8 KB
    std::uint32_t max_split_count;
    std::uint32_t key_min;
    std::uint32_t key_max_fin;
    std::uint32_t key_max_all;
    std::uint32_t key_min_gt0;
    std::uint32_t cnt_gt0;
    std::uint32_t cnt_eq0;
};

template <int MaxKeep>
struct SplitMergeShared {
    std::uint32_t split_counts_s[kMaxSplits];
    std::uint32_t split_prefix[kMaxSplits + 1];
    std::uint32_t warp_sums[32];
    std::uint32_t stage_key[kMergeStageCap];       // 64 KB
    std::uint32_t stage_pos[kMergeStageCap];       // 64 KB
    union {
        select::Fast256Scratch fs;                 // 3.2 KB
        std::uint32_t histogram[kMergeHistBins];   // 16 KB (streaming >16384 fallback)
        struct {
            std::uint32_t keys[kMergeCollectCap];  // 8 KB
            std::uint32_t ids[kMergeCollectCap];   // 8 KB
        } collect;
    };
    select::Scratch scratch;                       // 1 KB
    std::uint32_t merged[MaxKeep];                 // 2 or 8 KB
    std::uint32_t sort_scratch[MaxKeep];           // 2 or 8 KB
    std::uint32_t merge_bin;
    std::uint32_t merge_above;
    std::uint32_t merge_cursor;
    std::uint32_t collect_cursor;
    std::uint32_t max_split_count;
    std::uint32_t key_min;
    std::uint32_t key_max_fin;
    std::uint32_t key_max_all;
    std::uint32_t key_min_gt0;
    std::uint32_t cnt_gt0;
    std::uint32_t cnt_eq0;
};

template <int MaxKeep, bool HasStage, typename SharedT>
__device__ void run_split_merge_list(SharedT& s,
                                     const select::Entry* row_entries,
                                     const std::uint32_t* row_counts,
                                     std::int32_t splits,
                                     std::int32_t slot_stride,
                                     std::uint32_t keep,
                                     std::int32_t* out_row,
                                     std::int32_t* packed_pos_row,
                                     std::int32_t* packed_cnt_out,
                                     select::Entry* local_entries_out,
                                     std::uint32_t* local_counts_out,
                                     int tid,
                                     int lane) {
    const bool to_local = (local_entries_out != nullptr && local_counts_out != nullptr);
    const std::uint32_t c0 = row_counts[0];
    if ((c0 & kBypassFlag) != 0u) {
        if (to_local) {
            if (tid == 0) *local_counts_out = c0;
            return;
        }
        const std::uint32_t n_vis = min(c0 & 0x7fffffffu, keep);
        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < keep; i += kMergeThreads) {
            out_row[i] = (i < n_vis) ? static_cast<std::int32_t>(i) : -1;
            if (packed_pos_row != nullptr) {
                packed_pos_row[i] = (i < n_vis) ? static_cast<std::int32_t>(i) : 0;
            }
        }
        if (tid == 0 && packed_cnt_out != nullptr) *packed_cnt_out = static_cast<std::int32_t>(n_vis);
        return;
    }

    if (tid < 32) {
        std::uint32_t running = 0u;
        std::uint32_t max_c = 0u;
        for (std::int32_t p0 = 0; p0 < splits; p0 += 32) {
            const std::int32_t sp = p0 + lane;
            const std::uint32_t c = (sp < splits) ? row_counts[sp] : 0u;
            if (sp < splits) s.split_counts_s[sp] = c;
            if (c > max_c) max_c = c;
            std::uint32_t inc = c;
#pragma unroll
            for (int o = 1; o < 32; o *= 2) {
                const std::uint32_t v = __shfl_up_sync(0xffffffffu, inc, o);
                if (lane >= o) inc += v;
            }
            if (sp < splits) s.split_prefix[sp] = running + inc - c;
            running += __shfl_sync(0xffffffffu, inc, 31);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const std::uint32_t v = __shfl_xor_sync(0xffffffffu, max_c, o);
            if (v > max_c) max_c = v;
        }
        if (lane == 0) {
            s.split_prefix[splits] = running;
            s.max_split_count = max_c;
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
            if (tid == 0) *local_counts_out = 0u;
            return;
        }
        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < keep; i += kMergeThreads) {
            out_row[i] = -1;
            if (packed_pos_row != nullptr) packed_pos_row[i] = 0;
        }
        if (tid == 0 && packed_cnt_out != nullptr) *packed_cnt_out = 0;
        return;
    }

    auto sort_and_store_n = [&](std::uint32_t kept) {
        if (to_local) {
            if (tid == 0) *local_counts_out = kept;
            return;
        }
        if constexpr (MaxKeep > kTopK) {
            if (keep <= static_cast<std::uint32_t>(kTopK)) {
                select::cta_sort<kTopK>(s.merged, s.sort_scratch, kept, tid, kMergeThreads, 0);
            } else {
                select::cta_sort<MaxKeep>(s.merged, s.sort_scratch, kept, tid, kMergeThreads, 0);
            }
        } else {
            select::cta_sort<MaxKeep>(s.merged, s.sort_scratch, kept, tid, kMergeThreads, 0);
        }
        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < keep; i += kMergeThreads) {
            out_row[i] = (i < kept) ? static_cast<std::int32_t>(s.merged[i]) : -1;
            if (packed_pos_row != nullptr) {
                packed_pos_row[i] = (i < kept) ? static_cast<std::int32_t>(s.merged[i]) : 0;
            }
        }
        if (tid == 0 && packed_cnt_out != nullptr) *packed_cnt_out = static_cast<std::int32_t>(kept);
    };

    const std::uint32_t row_width = s.max_split_count;
    const std::uint32_t total_grid = static_cast<std::uint32_t>(splits) * row_width;
    const bool packed_uniform =
        (row_width == static_cast<std::uint32_t>(slot_stride)) && (total == total_grid);

    if (total <= keep) {
#pragma unroll 1
        for (std::int32_t sp = 0; sp < splits; ++sp) {
            const std::uint32_t c = s.split_counts_s[sp];
            const std::uint32_t base = s.split_prefix[sp];
            const select::Entry* sp_ptr = row_entries + static_cast<std::size_t>(sp) * static_cast<std::size_t>(slot_stride);
#pragma unroll 1
            for (std::uint32_t j = static_cast<std::uint32_t>(tid); j < c; j += kMergeThreads) {
                const select::Entry e = sp_ptr[j];
                if (to_local) {
                    local_entries_out[base + j] = e;
                } else {
                    s.merged[base + j] = e.position;
                }
            }
        }
        __syncthreads();
        sort_and_store_n(total);
        return;
    }

    // Ultra-fast 256-bin register-resident path when total <= 4096 (ZERO SMEM entry staging!).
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
            if (k > 0x80000000u) {
                lo_gt0 = min(lo_gt0, k);
                ++c_gt0;
            } else if (k == 0x80000000u) {
                ++c_eq0;
            }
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
            rkey, rpos, keep,
            s.key_min, s.key_max_fin, s.key_max_all, s.key_min_gt0, s.cnt_gt0,
            s.fs, to_local ? nullptr : s.merged, to_local ? local_entries_out : nullptr, tid, true, s.cnt_eq0);
        sort_and_store_n(kept);
        return;
    }

    // Ultra-fast 256-bin register-resident path when 4096 < total <= 8192 (e.g. 16 splits * 512)!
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
            if (k > 0x80000000u) {
                lo_gt0 = min(lo_gt0, k);
                ++c_gt0;
            } else if (k == 0x80000000u) {
                ++c_eq0;
            }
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
            rkey, rpos, keep,
            s.key_min, s.key_max_fin, s.key_max_all, s.key_min_gt0, s.cnt_gt0,
            s.fs, to_local ? nullptr : s.merged, to_local ? local_entries_out : nullptr, tid, true, s.cnt_eq0);
        sort_and_store_n(kept);
        return;
    }

    if constexpr (HasStage) {
    // Fast single-read SMEM-staged 256-bin path for 8192 < total <= 16384.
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
            s.stage_key, s.stage_pos, total, keep,
            s.key_min, s.key_max_fin, s.key_max_all, s.key_min_gt0, s.cnt_gt0,
            s.fs, to_local ? nullptr : s.merged, to_local ? local_entries_out : nullptr, tid, true);
        sort_and_store_n(kept);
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
                if (o < keep) {
                    if (to_local) {
                        local_entries_out[o] = select::Entry{score, pos};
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

    select::find_bin_cta_1024(s.histogram, keep, tid, s.warp_sums, &s.merge_bin, &s.merge_above);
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
        const std::uint32_t rem = keep - min(s.merge_cursor, keep);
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
            select::radix_threshold(total, keep, key_at, pos_at, s.scratch, tid, kMergeThreads, 0);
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
    sort_and_store_n(min(s.merge_cursor, keep));
    }
}

template <bool IsSource, bool HasStage = true>
__global__ void __launch_bounds__(kMergeThreads, 1)
full_scan_split_merge_kernel(const select::Entry* pos_entries,
                             const std::uint32_t* pos_counts,
                             std::int32_t pos_slot_stride,
                             const select::Entry* blk_entries,
                             const std::uint32_t* blk_counts,
                             std::int32_t blk_slot_stride,
                             std::int32_t num_rows,
                             std::int32_t splits,
                             std::int32_t max_cand_blocks,
                             std::int32_t* topk_indices_out,
                             std::int64_t topk_row_stride,
                             std::int32_t* candidate_blocks_out,
                             std::int64_t cand_row_stride,
                             std::int32_t* topk_positions_out,
                             std::int64_t topk_pos_row_stride,
                             std::int32_t* topk_counts_out,
                             select::Entry* local_pos_entries_out,
                             std::uint32_t* local_pos_counts_out,
                             select::Entry* local_blk_entries_out,
                             std::uint32_t* local_blk_counts_out,
                             const std::uint32_t* __restrict__ dyn_splits_ptr = nullptr) {
    constexpr int kMaxKeep = IsSource ? kMaxCandidateBlocks : kTopK;
    using Shared = typename std::conditional<HasStage, SplitMergeShared<kMaxKeep>, SplitMergeFastShared<kMaxKeep>>::type;

    extern __shared__ std::uint8_t raw_shared[];
    auto& s = *reinterpret_cast<Shared*>(
        raw_shared + ((16u - (smem_u32(raw_shared) & 15u)) & 15u));

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const std::int32_t row = static_cast<std::int32_t>(blockIdx.x);
    if (row >= num_rows) return;

    const std::int32_t eff_splits =
        (dyn_splits_ptr != nullptr) ? max(1, static_cast<std::int32_t>(__ldg(dyn_splits_ptr))) : splits;
    const std::size_t row_split_base = static_cast<std::size_t>(row) * static_cast<std::size_t>(eff_splits);
    if constexpr (IsSource) {
        if (blockIdx.y == 1) {
            select::Entry* loc_blk_e =
                (local_blk_entries_out != nullptr)
                    ? (local_blk_entries_out + static_cast<std::size_t>(row) * static_cast<std::size_t>(max_cand_blocks))
                    : nullptr;
            std::uint32_t* loc_blk_c =
                (local_blk_counts_out != nullptr) ? (local_blk_counts_out + row) : nullptr;
            run_split_merge_list<kMaxKeep, HasStage>(
                s,
                blk_entries + row_split_base * static_cast<std::size_t>(blk_slot_stride),
                blk_counts + row_split_base,
                eff_splits,
                blk_slot_stride,
                static_cast<std::uint32_t>(max_cand_blocks),
                candidate_blocks_out + static_cast<std::int64_t>(row) * cand_row_stride,
                nullptr,
                nullptr,
                loc_blk_e,
                loc_blk_c,
                tid,
                lane);
            return;
        }
    }

    std::int32_t* packed_pos = (topk_positions_out != nullptr)
                                   ? (topk_positions_out + static_cast<std::int64_t>(row) * topk_pos_row_stride)
                                   : nullptr;
    std::int32_t* packed_cnt = (topk_counts_out != nullptr) ? (topk_counts_out + row) : nullptr;
    select::Entry* loc_pos_e =
        (local_pos_entries_out != nullptr)
            ? (local_pos_entries_out + static_cast<std::size_t>(row) * static_cast<std::size_t>(kTopK))
            : nullptr;
    std::uint32_t* loc_pos_c = (local_pos_counts_out != nullptr) ? (local_pos_counts_out + row) : nullptr;
    run_split_merge_list<kMaxKeep, HasStage>(
        s,
        pos_entries + row_split_base * static_cast<std::size_t>(pos_slot_stride),
        pos_counts + row_split_base,
        eff_splits,
        pos_slot_stride,
        kTopK,
        topk_indices_out + static_cast<std::int64_t>(row) * topk_row_stride,
        packed_pos,
        packed_cnt,
        loc_pos_e,
        loc_pos_c,
        tid,
        lane);
}

inline bool is_stream_capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const cudaError_t err = cudaStreamIsCapturing(stream, &cap_status);
    if (err == cudaErrorStreamCaptureImplicit) return true;
    return (err == cudaSuccess && cap_status != cudaStreamCaptureStatusNone);
}

template <typename KernelFn>
cudaError_t ensure_dynamic_smem(KernelFn fn, std::size_t smem_bytes, cudaStream_t stream) {
    if (smem_bytes <= 48u * 1024u) return cudaSuccess;
    int device = 0;
    cudaError_t err = cudaGetDevice(&device);
    if (err != cudaSuccess) return err;

    const std::uintptr_t key =
        (reinterpret_cast<std::uintptr_t>(fn) ^ (static_cast<std::uintptr_t>(device) * 0x9e3779b97f4a7c15ull));
    static std::mutex mu;
    static std::unordered_set<std::uintptr_t> configured;
    {
        std::lock_guard<std::mutex> lock(mu);
        if (configured.count(key) != 0) return cudaSuccess;
    }

    if (is_stream_capturing(stream)) {
        return cudaErrorStreamCaptureUnsupported;
    }

    err = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes));
    if (err != cudaSuccess) return err;
    {
        std::lock_guard<std::mutex> lock(mu);
        configured.insert(key);
    }
    return cudaSuccess;
}

void prepare_all_smem_attrs_if_not_capturing(cudaStream_t stream) {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= 64) {
        return;
    }
    static std::atomic<bool> prepared[64] = {};
    if (prepared[device].load(std::memory_order_acquire)) {
        return;
    }
    if (is_stream_capturing(stream)) {
        return;
    }
    bool ok = true;
    ok &= (ensure_dynamic_smem(full_scan_r1_single_kernel<false, true>,
                               sizeof(R1SingleShared<false, 1536, 2560>) + 1024, stream) == cudaSuccess);
    ok &= (ensure_dynamic_smem(full_scan_r1_single_kernel<false, false>,
                               sizeof(R1SingleShared<false, 1536, 2560>) + 1024, stream) == cudaSuccess);
    ok &= (ensure_dynamic_smem(full_scan_r1_single_kernel<true, true>,
                               sizeof(R1SingleShared<true, 1536, 2560>) + 1024, stream) == cudaSuccess);
    ok &= (ensure_dynamic_smem(full_scan_r1_single_kernel<true, false>,
                               sizeof(R1SingleShared<true, 1536, 2560>) + 1024, stream) == cudaSuccess);
    ok &= (ensure_dynamic_smem(full_scan_r4_prefill_kernel<false, true>,
                               sizeof(R4PrefillShared<false>) + 1024, stream) == cudaSuccess);
    ok &= (ensure_dynamic_smem(full_scan_r4_prefill_kernel<false, false>,
                               sizeof(R4PrefillShared<false>) + 1024, stream) == cudaSuccess);
    ok &= (ensure_dynamic_smem(full_scan_r4_prefill_kernel<true, true>,
                               sizeof(R4PrefillShared<true>) + 1024, stream) == cudaSuccess);
    ok &= (ensure_dynamic_smem(full_scan_r4_prefill_kernel<true, false>,
                               sizeof(R4PrefillShared<true>) + 1024, stream) == cudaSuccess);
    ok &= (ensure_dynamic_smem(full_scan_split_score_kernel<false, true>,
                               sizeof(SplitScoreShared<false, 1536, 2560>) + 1024, stream) == cudaSuccess);
    ok &= (ensure_dynamic_smem(full_scan_split_score_kernel<false, false>,
                               sizeof(SplitScoreShared<false, 1536, 2560>) + 1024, stream) == cudaSuccess);
    ok &= (ensure_dynamic_smem(full_scan_split_score_kernel<true, true>,
                               sizeof(SplitScoreShared<true, 1536, 2560>) + 1024, stream) == cudaSuccess);
    ok &= (ensure_dynamic_smem(full_scan_split_score_kernel<true, false>,
                               sizeof(SplitScoreShared<true, 1536, 2560>) + 1024, stream) == cudaSuccess);
    ok &= (ensure_dynamic_smem(full_scan_split_merge_kernel<false, true>,
                               sizeof(SplitMergeShared<kTopK>) + 64, stream) == cudaSuccess);
    ok &= (ensure_dynamic_smem(full_scan_split_merge_kernel<true, true>,
                               sizeof(SplitMergeShared<kMaxCandidateBlocks>) + 64, stream) == cudaSuccess);
    prepare_tma_full_scan_smem_attrs(stream);
    prepare_tma_mr5_smem_attrs(stream);
    prepare_tma_prefill_g32_smem_attrs(stream);
    prepare_page_envelope_smem_attrs(stream);
    if (ok) {
        prepared[device].store(true, std::memory_order_release);
    }
}

inline std::int32_t resolve_g32_min_partial() {
    const char* env = std::getenv("KEEL_DEEPSEEK_V41_INDEXER_G32_MIN_PARTIAL");
    if (env == nullptr || env[0] == '\0') return kDefaultMinPartialG32;
    const int v = std::atoi(env);
    if (v < 1) return 1;
    if (v > 32) return 32;
    return static_cast<std::int32_t>(v);
}

inline std::int32_t resolve_g32_bucket_mode() {
    const char* env = std::getenv("KEEL_DEEPSEEK_V41_INDEXER_G32_BUCKETS");
    if (env == nullptr || env[0] == '\0') return 1;  // default: 8 power-of-2 buckets
    const int v = std::atoi(env);
    if (v <= 4) return 0;   // legacy 4 buckets
    if (v >= 16) return 2;  // 8 buckets + tighter 1.5x anti-bloat split
    return 1;               // 8 buckets + 2x anti-bloat split
}

inline std::size_t mr5_primary_group_buf_bytes(std::int32_t num_rows) {
    return align_up_bytes(static_cast<std::size_t>(std::max<std::int32_t>(1, num_rows)) * sizeof(uint2) + 256, 256);
}

inline std::size_t mr5_g32_group_buf_bytes(std::int32_t num_rows) {
    const std::size_t max_g32 = static_cast<std::size_t>(std::max<std::int32_t>(1, num_rows));
    return align_up_bytes(max_g32 * sizeof(uint2) + 256, 256);
}

inline std::size_t mr5_group_buf_bytes(std::int32_t num_rows) {
    return mr5_primary_group_buf_bytes(num_rows) + mr5_g32_group_buf_bytes(num_rows);
}

inline std::size_t split_entries_total_bytes(std::int32_t num_rows,
                                             std::int32_t splits,
                                             std::int32_t max_cand_blocks) {
    if (splits <= 1) return 0;
    const std::size_t total_slots =
        static_cast<std::size_t>(num_rows) * static_cast<std::size_t>(splits);
    const std::size_t pos_entries_bytes =
        align_up_bytes(total_slots * static_cast<std::size_t>(kTopK) * sizeof(select::Entry), 256);
    const std::size_t pos_counts_bytes =
        align_up_bytes(total_slots * sizeof(std::uint32_t), 256);
    if (max_cand_blocks <= 0) {
        return pos_entries_bytes + pos_counts_bytes;
    }
    const std::size_t blk_entries_bytes = align_up_bytes(
        total_slots * static_cast<std::size_t>(max_cand_blocks) * sizeof(select::Entry), 256);
    const std::size_t blk_counts_bytes =
        align_up_bytes(total_slots * sizeof(std::uint32_t), 256);
    return pos_entries_bytes + pos_counts_bytes + blk_entries_bytes + blk_counts_bytes;
}

inline bool should_use_mr5(std::int32_t num_rows, bool sharded = false) {
    // On 1-GPU, enable MR5 at T >= 33 to cut HBM K reads 5x.
    // On TP-sharded (TP4/TP8), shard_vis is 4-8x smaller so K stays L2-resident across all 5
    // rows of a request up to T <= 64 (B=1..8), where 120-CTA R1 TMA Split-K beats MR5.
    return sharded ? (num_rows >= 65) : (num_rows >= 33);
}

inline std::int32_t choose_mr5_splits(std::int32_t num_rows, std::int32_t max_visible_hint) {
    // Maximum device-side dynamic split-K factor (actual splits = clamp(132 / actual_groups, 1, max_splits)).
    // Eliminates ALL host-blind est_groups & num_rows==128 cliffs across R=1,3,4,5!
    if (num_rows <= 0 || num_rows > 330) return 1;
    const std::int64_t eff_vis = (max_visible_hint > 0) ? static_cast<std::int64_t>(max_visible_hint) : 65536;
    const std::int64_t max_tiles = (eff_vis + kTilePositions - 1) / kTilePositions;
    if (max_tiles <= 4) return 1;
    const std::int32_t min_groups = std::max<std::int32_t>(1, (num_rows + 4) / 5);
    // Relax min tiles/split from 8 -> 4 for small batches (groups <= 12) so L=16K..128K fills SMs!
    const std::int64_t tile_div = (min_groups <= 12) ? 4 : 8;
    const std::int32_t split_cap = (min_groups <= 8) ? 32 : 16;
    const std::int32_t max_useful =
        static_cast<std::int32_t>(std::min<std::int64_t>(split_cap, std::max<std::int64_t>(1, max_tiles / tile_div)));
    std::int32_t splits = 132 / min_groups;
    splits = std::min<std::int32_t>(splits, max_useful);
    splits = std::min<std::int32_t>(splits, split_cap);
    return std::max<std::int32_t>(1, splits);
}

inline std::size_t tier_a_logits_bytes(std::int32_t num_rows,
                                       std::int32_t max_possible_vis,
                                       std::int32_t max_cand_blocks,
                                       std::int32_t& pos_stride_out,
                                       std::int32_t& blk_stride_out) {
    const std::int64_t eff_vis = std::max<std::int64_t>(1, static_cast<std::int64_t>(max_possible_vis));
    const std::int32_t pos_stride = static_cast<std::int32_t>(
        align_up_bytes(static_cast<std::size_t>(eff_vis), 64));
    pos_stride_out = pos_stride;
    const std::size_t pos_bytes = align_up_bytes(
        static_cast<std::size_t>(num_rows) * static_cast<std::size_t>(pos_stride) * sizeof(float), 256);
    if (max_cand_blocks <= 0) {
        blk_stride_out = 0;
        return pos_bytes;
    }
    const std::int64_t max_blks = (eff_vis + kCandidateBlockSize - 1) / kCandidateBlockSize;
    const std::int32_t blk_stride = static_cast<std::int32_t>(
        align_up_bytes(static_cast<std::size_t>(max_blks), 64));
    blk_stride_out = blk_stride;
    const std::size_t blk_bytes = align_up_bytes(
        static_cast<std::size_t>(num_rows) * static_cast<std::size_t>(blk_stride) * sizeof(float), 256);
    return pos_bytes + blk_bytes;
}

}  // namespace

std::int32_t choose_full_scan_splits(std::int32_t num_rows, std::int32_t max_visible_hint) {
    if (num_rows <= 0 || num_rows > 66) return 1;
    const std::int64_t eff_vis = (max_visible_hint > 0) ? static_cast<std::int64_t>(max_visible_hint) : 65536;
    const std::int64_t max_tiles = (eff_vis + kTilePositions - 1) / kTilePositions;
    if (max_tiles <= 4) return 1;
    if (num_rows == 1 && max_tiles <= 16) return 1;

    // Each TMA 4-WG CTA processes 256 tokens (4 tiles of 64) per step with a 6-stage pipeline.
    // For small batches (num_rows <= 44), relax to >= 4 tiles/split so L=4K..16K fills 20..128 CTAs
    // instead of starving on 1..20 CTAs; keep >= 24 tiles/split for larger rows to cap merge width.
    const std::int64_t tile_div = (num_rows <= 44) ? 4 : 24;
    const std::int32_t max_useful =
        static_cast<std::int32_t>(std::min<std::int64_t>(32, std::max<std::int64_t>(1, max_tiles / tile_div)));
    if (num_rows == 1) {
        return std::max<std::int32_t>(1, std::min<std::int32_t>(32, max_useful));
    }
    std::int32_t splits = 132 / num_rows;
    splits = std::min<std::int32_t>(splits, max_useful);
    splits = std::min<std::int32_t>(splits, 32);
    return std::max<std::int32_t>(1, splits);
}

void prepare_indexer_full_scan_smem_attrs(cudaStream_t stream) {
    prepare_all_smem_attrs_if_not_capturing(stream);
}

std::size_t indexer_full_scan_workspace_bytes(std::int32_t max_rows,
                                              std::int32_t max_visible_hint,
                                              std::int32_t max_cand_blocks) {
    if (max_rows <= 0) return 0;

    std::size_t mr5_need = 0;
    if (max_rows >= 2) {
        const std::size_t grp_b = mr5_group_buf_bytes(max_rows);
        std::size_t need = grp_b;
        // Exact prefix maximum across ALL MR5 split breakpoints (min_groups = 1..66, r in [2..330]).
        // Within each bucket g = (r + 4) / 5, choose_mr5_splits(r, max_visible_hint) is constant,
        // so pr = min(max_rows, 5 * g) achieves the exact maximum for that bucket. Every bucket
        // term is non-decreasing in max_rows, guaranteeing strict monotonicity.
        for (std::int32_t g = 1; g <= 66; ++g) {
            const std::int32_t bucket_lo = std::max<std::int32_t>(2, 5 * g - 4);
            if (bucket_lo > max_rows) break;
            const std::int32_t pr = std::min<std::int32_t>(max_rows, 5 * g);
            const std::int32_t mr5_sp = choose_mr5_splits(pr, max_visible_hint);
            need = std::max(need, grp_b + split_entries_total_bytes(pr, mr5_sp, max_cand_blocks));
            // Reserve 4096-block DirectBlk split headroom only for pr >= 33 so small-B
            // (rows <= 32) stays within the <= 16 MiB O(1) workspace budget while keeping
            // strict monotonicity in max_rows; runtime direct_blk_fits falls back to max_cand.
            if (max_cand_blocks > 0 && mr5_sp > 1 && pr >= 33) {
                need = std::max(need, grp_b + split_entries_total_bytes(pr, mr5_sp, 4096));
            }
        }
        if (max_cand_blocks > 0) {
            // Reserve O(1)-in-context DirectBlk scratch for TP4 128K (4096 blocks/row) up to
            // chunk cap 2560 (~84 MiB); larger T chunks transparently in bindings/indexer.cpp.
            const std::size_t capped_rows = static_cast<std::size_t>(std::min<std::int32_t>(max_rows, 2560));
            const std::size_t direct_blk_b =
                align_up_bytes(capped_rows * 4096u * sizeof(select::Entry), 256) +
                align_up_bytes(capped_rows * sizeof(std::uint32_t), 256);
            need = std::max(need, grp_b + direct_blk_b);
        }
        // Reserve O(1)-in-context L2-resident MR5/G32 score scratch (<= 46.5 MiB, independent of max_visible_hint)
        // so standalone C2 & L20 callers get L2-resident scoring without shrinking wave size.
        const std::size_t l2_meta_b =
            align_up_bytes(static_cast<std::size_t>(max_rows) * sizeof(uint4), 256) +
            align_up_bytes(static_cast<std::size_t>(max_rows) * sizeof(uint2), 256) +
            align_up_bytes(static_cast<std::size_t>(kMaxL2Waves) * 2u * sizeof(uint4), 256) +
            align_up_bytes(static_cast<std::size_t>(kMaxL2Waves) * sizeof(std::uint32_t), 256) +
            align_up_bytes(sizeof(L2WavePlan), 256) +
            align_up_bytes(static_cast<std::size_t>(kMaxL2Waves) * sizeof(G32WaveDesc), 256) +
            align_up_bytes(static_cast<std::size_t>(std::max<std::int32_t>(1, max_rows)) * sizeof(uint4), 256) +
            512u;
        const std::size_t l2_score_b = std::min<std::size_t>(
            47ull * 1024ull * 1024ull,
            static_cast<std::size_t>(max_rows) * 65536u + 512u * 1024u);
        need = std::max(need, l2_meta_b + l2_score_b);
        mr5_need = need;
    }

    // Exact prefix maximum across ALL R1 split-K breakpoints (r in [1..min(max_rows, 66)]).
    // choose_full_scan_splits(r, ...) returns 1 for all r > 66.
    std::size_t split_bytes = 0;
    const std::int32_t r1_limit = std::min<std::int32_t>(max_rows, 66);
    for (std::int32_t r = 1; r <= r1_limit; ++r) {
        const std::int32_t splits = choose_full_scan_splits(r, max_visible_hint);
        split_bytes = std::max(split_bytes, split_entries_total_bytes(r, splits, max_cand_blocks));
    }

    // Reserve Tier A logits buffer up to the O(1) per-mode envelope (<= 2.5 MiB for source /
    // <= 2.0 MiB for plain), evaluated monotonically at min(max_rows, 66).
    std::size_t tier_a_bytes = 0;
    if (max_visible_hint > kTopK) {
        std::int32_t ps = 0, bs = 0;
        const std::size_t logits_b =
            tier_a_logits_bytes(r1_limit, max_visible_hint, max_cand_blocks, ps, bs);
        const std::size_t cap = (max_cand_blocks > 0) ? (2560u << 10) : (2u << 20);
        tier_a_bytes = std::min(logits_b, cap);
    }

    return std::max(mr5_need, std::max(split_bytes, tier_a_bytes));
}

cudaError_t launch_indexer_full_scan(const IndexerFullScanParams& params,
                                     void* workspace,
                                     std::size_t workspace_bytes,
                                     cudaStream_t stream) {
    if (params.num_rows <= 0) return cudaSuccess;
    prepare_all_smem_attrs_if_not_capturing(stream);

    if (params.envelope.mode != kEnvelopeModeOff) {
        bool env_handled = false;
        const cudaError_t env_err = try_launch_indexer_full_scan_with_envelope(
            params, workspace, workspace_bytes, stream, &env_handled);
        if (env_err != cudaSuccess) return env_err;
        if (env_handled) return cudaSuccess;
    }

    const bool is_source = (params.candidate_blocks_out != nullptr && params.max_cand_blocks > 0);
    if (is_source && params.max_cand_blocks > kMaxCandidateBlocks) {
        return cudaErrorInvalidValue;
    }
    const bool pow2_ge16 = is_pow2(params.rows_per_page) && params.rows_per_page >= 16;
    const std::int32_t max_cand = is_source ? params.max_cand_blocks : 0;
    const bool sharded = (params.shard_count > 1 && params.local_pos_entries_out != nullptr &&
                          params.local_pos_counts_out != nullptr);
    const std::int32_t shard_count = sharded ? params.shard_count : 1;
    const std::int32_t shard_vis_hint =
        (params.max_visible_hint > 0)
            ? static_cast<std::int32_t>((static_cast<std::int64_t>(params.max_visible_hint) + shard_count - 1) /
                                        shard_count)
            : 65536;
    auto* loc_pos_e = sharded ? static_cast<select::Entry*>(params.local_pos_entries_out) : nullptr;
    auto* loc_pos_c = sharded ? params.local_pos_counts_out : nullptr;
    auto* loc_blk_e = (sharded && is_source) ? static_cast<select::Entry*>(params.local_blk_entries_out) : nullptr;
    auto* loc_blk_c = (sharded && is_source) ? params.local_blk_counts_out : nullptr;

    // Fast SM90a Hopper TMA 4-WG multi-row (R <= 5 Verify / G = 32 L2-Tiled Prefill Super-Batch) path.
    // Unified threshold:
    // - At L <= 128K (shard_vis_hint <= 32768), TP4 shard K fits in L2 across 5 rows, so R1 TMA
    //   Split-K (T <= 64) and streaming Split-K MR5 (65 <= T < 96) beat L2-Resident MR5.
    // - At long context L > 128K (shard_vis_hint > 32768, e.g. 256K..1M+), shard K exceeds L2, so
    //   L2WavePlan FP16 MR5 eliminates 5x redundant K-cache reads even for small-B Verify (B=1..16)!
    const bool long_ctx_l2_mr5 = (shard_vis_hint > 32768);
    const char* small_mr5_env = std::getenv("KEEL_DEEPSEEK_V41_INDEXER_SMALL_B_MR5_SPLIT");
    const bool force_small_b_mr5 = (small_mr5_env != nullptr && small_mr5_env[0] == '1');
    const bool disable_small_b_mr5 = (small_mr5_env != nullptr && small_mr5_env[0] == '0');
    const bool is_multi_row =
        (params.max_rows_per_req >= 2) ||
        (params.max_rows_per_req == 0 && params.num_reqs > 0 && params.num_rows > params.num_reqs);
    // Keep multi-row MR5 entry aligned between unsharded (TP1) and TP-sharded (TP4/TP8)
    // so both use identical FP16 head reduction on rows 0..3 of a group. At short context
    // (max_visible <= 8192, T <= 64) K stays L2-resident and single-kernel R1 Split-K avoids
    // multi-kernel MR5 launch overhead on small group counts.
    const bool short_ctx_r1 =
        (params.max_visible_hint > 0 && params.max_visible_hint <= 8192 && params.num_rows <= 64);
    const bool base_mr5 = !short_ctx_r1 && should_use_mr5(params.num_rows, sharded && !is_multi_row);
    // Small-B Verify (default auto: T >= 32, i.e. B >= 7 R=5 / B >= 8 R=4 where MR5 amortizes
    // multi-kernel radix-select overhead; B=1..6 stays on 120-CTA R1 Split-K; env=1 forces T >= 2).
    const std::int32_t small_b_min_rows = force_small_b_mr5 ? 2 : 32;
    const bool small_verify_mr5 =
        !disable_small_b_mr5 && !base_mr5 && sharded && params.tp_handle > 0 &&
        params.max_rows_per_req >= 2 && params.num_rows >= small_b_min_rows && long_ctx_l2_mr5;
    const bool small_verify_stream_mr5 =
        !disable_small_b_mr5 && !base_mr5 &&
        is_multi_row && params.num_rows >= small_b_min_rows &&
        params.max_visible_hint >= 16384 && shard_vis_hint >= 4096;
    if (pow2_ge16 && (base_mr5 || small_verify_mr5 || small_verify_stream_mr5)) {
        const std::size_t grp_b = mr5_group_buf_bytes(params.num_rows);
        if (workspace != nullptr && workspace_bytes >= grp_b) {
            auto* ws = static_cast<std::uint8_t*>(workspace);
            void* groups_ptr = ws;
            auto* group_count_ptr = reinterpret_cast<std::uint32_t*>(
                ws + static_cast<std::size_t>(params.num_rows) * sizeof(uint2));
            const std::size_t primary_b = mr5_primary_group_buf_bytes(params.num_rows);
            const std::int32_t g32_min_partial = resolve_g32_min_partial();
            const std::int32_t g32_bucket_mode = resolve_g32_bucket_mode();
            const std::int32_t max_full_g32 = params.num_rows / 32;
            const std::int32_t abs_max_g32 = params.num_rows / g32_min_partial;
            const std::int32_t max_g32_groups = std::min<std::int32_t>(
                abs_max_g32,
                max_full_g32 +
                    ((g32_min_partial < 32) ? std::max<std::int32_t>(0, params.num_reqs) : 0));
            void* g32_groups_ptr = ws + primary_b;
            auto* g32_group_count_ptr = reinterpret_cast<std::uint32_t*>(
                ws + primary_b + static_cast<std::size_t>(std::max<std::int32_t>(1, params.num_rows)) * sizeof(uint2));
            const std::int32_t max_grp = resolve_mr5_max_group(params);

            std::int32_t splits = choose_mr5_splits(params.num_rows, shard_vis_hint);
            const std::size_t avail = workspace_bytes - grp_b;
            const std::int64_t max_possible_vis_64 =
                static_cast<std::int64_t>(params.max_pages) * static_cast<std::int64_t>(params.rows_per_page);
            const std::int64_t max_total_tiles = (max_possible_vis_64 + kTilePositions - 1) / kTilePositions;
            const std::int64_t max_shard_tiles = (max_total_tiles + shard_count - 1) / shard_count;

            // Unified Device-Dynamic L2-Resident MR5 + G=32 + Fused NVLink Bulk-Push + Bulk-Merge!
            // - For L <= 128K (shard_vis_hint <= 32768) & T < 96, streaming Split-K MR5 + TP Split-Exchange-Merge
            //   keeps all 132 SMs active without serializing L2 radix-select on only T CTAs.
            // - For L > 128K (long_ctx_l2_mr5) or T >= 96, L2-Resident FP16/FP32 MR5 + G=32 eliminates 5x K-reads,
            //   lifts the 1M+1 page cliff (up to 4M ctx TP4), and packs mixed short+long waves cleanly.
            if (sharded && params.tp_handle > 0 && (params.num_rows >= 96 || long_ctx_l2_mr5) && max_shard_tiles >= 1) {
                cudaStreamCaptureStatus pre_cap_st = cudaStreamCaptureStatusNone;
                const bool is_capturing_l2 =
                    (cudaStreamIsCapturing(stream, &pre_cap_st) == cudaSuccess &&
                     pre_cap_st != cudaStreamCaptureStatusNone);
                const char* fp16_rt_env = std::getenv("KEEL_DEEPSEEK_V41_INDEXER_FP16_RUNTIME");
                const bool force_runtime_fp32_check = (fp16_rt_env != nullptr && fp16_rt_env[0] == '1');
                const std::int64_t eff_vis_64 =
                    (params.max_visible_hint > 0)
                        ? std::min<std::int64_t>(max_possible_vis_64,
                                                 static_cast<std::int64_t>(params.max_visible_hint))
                        : max_possible_vis_64;
                const std::int64_t eff_total_tiles = (eff_vis_64 + kTilePositions - 1) / kTilePositions;
                const std::int64_t eff_shard_tiles =
                    std::max<std::int64_t>(1, (eff_total_tiles + shard_count - 1) / shard_count);
                const std::int64_t eff_pos_stride_64 =
                    std::max<std::int64_t>(64, eff_shard_tiles * kTilePositions);
                const std::int64_t eff_blk_stride_64 =
                    is_source ? std::max<std::int64_t>(8, eff_shard_tiles * kBlocksPerTile) : 0;

                const std::int64_t cap_pos_stride_64 =
                    std::max<std::int64_t>(64, max_shard_tiles * kTilePositions);
                const std::int64_t cap_blk_stride_64 =
                    is_source ? std::max<std::int64_t>(8, max_shard_tiles * kBlocksPerTile) : 0;
                // Always upper-bound host wave capacity from table capacity (cap_pos_stride_64)
                // so stale/underestimated max_visible_hint (e.g. eager dependent_pos verify)
                // can never under-allocate host_max_mr5_waves or overflow score_ws_f; the
                // device planner still sizes active waves dynamically from true batch_max_vis.
                const bool use_fp16_scores =
                    force_runtime_fp32_check ? (eff_pos_stride_64 > 32768) : (cap_pos_stride_64 > 32768);
                const std::int64_t worst_pos_stride_64 = cap_pos_stride_64;
                const std::int64_t worst_blk_stride_64 = cap_blk_stride_64;
                const std::size_t worst_elem_bytes = use_fp16_scores ? sizeof(std::uint16_t) : sizeof(float);
                const std::size_t worst_bytes_per_row =
                    static_cast<std::size_t>(worst_pos_stride_64 + worst_blk_stride_64) * worst_elem_bytes;

                const std::size_t mr5_grp_b =
                    align_up_bytes(static_cast<std::size_t>(params.num_rows) * sizeof(uint4), 256);
                const std::size_t mr5_meta_b =
                    align_up_bytes(static_cast<std::size_t>(params.num_rows) * sizeof(uint2), 256);
                const std::size_t wave_meta_b =
                    align_up_bytes(static_cast<std::size_t>(kMaxL2Waves) * 2u * sizeof(uint4), 256);
                const std::size_t wave_rbase_b =
                    align_up_bytes(static_cast<std::size_t>(kMaxL2Waves) * sizeof(std::uint32_t), 256);
                const std::size_t l2_plan_b = align_up_bytes(sizeof(L2WavePlan), 256);
                const std::size_t g32_wdesc_b =
                    align_up_bytes(static_cast<std::size_t>(kMaxL2Waves) * sizeof(G32WaveDesc), 256);
                const std::size_t g32_grp_b = align_up_bytes(
                    static_cast<std::size_t>(std::max<std::int32_t>(1, max_g32_groups)) * sizeof(uint4), 256);
                const std::size_t g32_cnt_b = 256u;
                const std::size_t l2_meta_total =
                    mr5_grp_b + mr5_meta_b + wave_meta_b + wave_rbase_b + l2_plan_b + g32_wdesc_b + g32_grp_b + g32_cnt_b;

                const std::int32_t min_rw_for_cap = std::max<std::int32_t>(
                    std::min<std::int32_t>(params.num_rows, max_grp),
                    (params.num_rows + kMaxL2Waves - 1) / kMaxL2Waves);
                const std::size_t min_score_bytes =
                    static_cast<std::size_t>(min_rw_for_cap + max_grp) * worst_bytes_per_row + 512u;
                if (worst_pos_stride_64 <= 1048576 && workspace_bytes >= l2_meta_total + min_score_bytes) {
                    // Strict <= 42.5 MiB L2 cap (<= 41.3 MiB score scratch + 1.13 MiB prefold Q)
                    // and <= 42 MiB MR5 cap: 100% L2-resident inside the 50 MiB L2 cache while keeping
                    // B=64 L=256K in 1 wave, L=512K in 2 waves, and L<=128K untouched!
                    constexpr std::size_t kStrictL2Cap = 42ull * 1024ull * 1024ull + 512ull * 1024ull;
                    constexpr std::size_t kStrictMr5L2Cap = 42ull * 1024ull * 1024ull;

                    const std::size_t worst_bytes_per_g32 = 32u * worst_bytes_per_row + 512u;
                    const bool want_g32_l2 =
                        params.allow_prefill_g32 && (max_g32_groups > 0) &&
                        (params.num_rows >= 256 ||
                         (params.num_rows >= 96 && params.num_reqs > 0 &&
                          params.num_rows >= params.num_reqs * g32_min_partial));
                    const std::size_t q_prefold_b = align_up_bytes(
                        static_cast<std::size_t>(kMaxPrefoldG32Groups) * kPrefoldG32GroupBytes, 1024u);
                    const std::size_t prefold_off = align_up_bytes(l2_meta_total, 1024u);
                    auto g32_min_gw_for = [&](std::size_t avail_b, std::size_t cap_b) -> std::int32_t {
                        if (!want_g32_l2 || avail_b < worst_bytes_per_g32) return 0;
                        const std::size_t budget =
                            std::min<std::size_t>(avail_b, std::max<std::size_t>(cap_b, worst_bytes_per_g32));
                        const std::int32_t max_gw = std::min<std::int32_t>(max_g32_groups, 64);
                        return std::min<std::int32_t>(
                            max_gw, static_cast<std::int32_t>(std::max<std::size_t>(1u, budget / worst_bytes_per_g32)));
                    };
                    auto g32_worst_waves_fit = [&](std::size_t avail_b, std::size_t cap_b) -> bool {
                        const std::int32_t min_gw = g32_min_gw_for(avail_b, cap_b);
                        if (min_gw <= 0) return false;
                        // Full 32-row groups must fit in kMaxL2Waves; partial groups are bounded
                        // to the remaining kMaxL2Waves * min_gw capacity on device.
                        return max_full_g32 <= kMaxL2Waves * min_gw;
                    };
                    // Only carve out the 1.13 MiB Q-prefold buffer for long-context G=32 (worst_pos_stride > 32K,
                    // where dyn_ks >= 8..66) when it leaves full score scratch headroom and still fits kMaxL2Waves.
                    const std::size_t prefold_avail =
                        (workspace_bytes > prefold_off + q_prefold_b)
                            ? (workspace_bytes - (prefold_off + q_prefold_b))
                            : 0u;
                    const bool use_prefold_q =
                        want_g32_l2 && (worst_pos_stride_64 > 32768) &&
                        (prefold_avail >= std::max(min_score_bytes, worst_bytes_per_g32)) &&
                        g32_worst_waves_fit(prefold_avail, kStrictL2Cap - q_prefold_b);
                    const std::size_t score_off = use_prefold_q ? (prefold_off + q_prefold_b) : l2_meta_total;
                    const std::size_t l2_avail = (workspace_bytes > score_off) ? (workspace_bytes - score_off) : 0u;
                    const std::size_t strict_score_cap =
                        use_prefold_q ? (kStrictL2Cap - q_prefold_b) : kStrictL2Cap;

                    // Strictly cap MR5 wave buffer to <= 34 MiB L2 (never expand to 72-80 MiB!);
                    // leaves >= 16 MiB L2 headroom for K cache + metadata.
                    const std::size_t worst_mr5_budget = std::min<std::size_t>(
                        l2_avail, std::max<std::size_t>(kStrictMr5L2Cap, min_score_bytes));
                    const std::int32_t worst_max_rows_l2 =
                        (worst_mr5_budget > 512u)
                            ? (static_cast<std::int32_t>((worst_mr5_budget - 512u) / worst_bytes_per_row) - max_grp)
                            : 0;

                    if (worst_max_rows_l2 >= min_rw_for_cap) {
                        const std::int32_t host_min_mr5_rw =
                            std::min<std::int32_t>(params.num_rows, worst_max_rows_l2);
                        const std::int32_t host_max_mr5_rw =
                            std::min<std::int32_t>(params.num_rows, std::max<std::int32_t>(host_min_mr5_rw, 2560));
                        const std::int32_t worst_mr5_waves = std::max<std::int32_t>(
                            1, (params.num_rows + host_min_mr5_rw - 1) / host_min_mr5_rw);
                        // Reserve +3 waves for 4-bucket mixed-length MR5 boundaries when capacity
                        // spans >64K per shard; unused waves are skipped by cudaGraphCondTypeIf.
                        const std::int32_t mr5_bucket_reserve =
                            (cap_pos_stride_64 > 16384 && params.num_rows > max_grp) ? 3 : 0;
                        const std::int32_t host_max_mr5_waves = std::min<std::int32_t>(
                            kMaxL2Waves,
                            std::min<std::int32_t>(params.num_rows, worst_mr5_waves + mr5_bucket_reserve));

                        // Disable G=32 when worst-case waves would exceed kMaxL2Waves (256), e.g.
                        // direct native calls with tp_row_cap=16384 at 1.5M context; all rows stay in
                        // MR5 (which is guaranteed <= kMaxL2Waves by min_rw_for_cap) with zero truncation.
                        const bool use_g32_l2 = g32_worst_waves_fit(l2_avail, strict_score_cap);

                        // 512T, 2 CTAs/SM = 264 persistent CTAs total (132 x 2 for fused L20 pos+blk, 264 x 1 for C2)!
                        const std::uint32_t max_sel_per_y = is_source ? 132u : 264u;
                        std::int32_t host_min_g32_wave = 1;
                        std::int32_t host_max_g32_wave = 1;
                        std::int32_t host_max_g32_waves = 0;
                        std::int32_t eff_max_g32_groups = 0;
                        std::int32_t g32_score_ctas = 0;
                        std::uint32_t g32_sel_ctas = 0u;
                        if (use_g32_l2) {
                            const std::size_t worst_g32_budget = std::min<std::size_t>(
                                l2_avail, std::max<std::size_t>(strict_score_cap, worst_bytes_per_g32));
                            host_max_g32_wave = std::min<std::int32_t>(max_g32_groups, 64);
                            host_min_g32_wave = static_cast<std::int32_t>(
                                std::max<std::size_t>(1u, worst_g32_budget / worst_bytes_per_g32));
                            host_min_g32_wave = std::min<std::int32_t>(host_min_g32_wave, host_max_g32_wave);
                            eff_max_g32_groups = std::min<std::int32_t>(
                                max_g32_groups, kMaxL2Waves * host_min_g32_wave);
                            const std::int32_t worst_g32_waves =
                                (eff_max_g32_groups + host_min_g32_wave - 1) / host_min_g32_wave;
                            // Reserve +4 waves for mixed short+long context bucket boundaries (capped at kMaxL2Waves).
                            host_max_g32_waves = std::min<std::int32_t>(
                                kMaxL2Waves,
                                std::min<std::int32_t>(eff_max_g32_groups, worst_g32_waves + 4));
                            g32_score_ctas = 132;
                            g32_sel_ctas = std::min<std::uint32_t>(
                                static_cast<std::uint32_t>(params.num_rows), max_sel_per_y);
                        }

                        const std::int32_t mr5_max_alloc_rows =
                            std::min<std::int32_t>(params.num_rows, host_max_mr5_rw + max_grp);
                        // Persistent 132-CTA grid (1 CTA/SM): active waves loop over all tasks
                        // with zero launch overhead, and empty waves exit in 1 SM wave.
                        const std::int32_t mr5_score_ctas = 132;
                        const std::uint32_t mr5_sel_ctas = std::min<std::uint32_t>(
                            static_cast<std::uint32_t>(mr5_max_alloc_rows), max_sel_per_y);

                        void* l2_mr5_groups = ws;
                        void* l2_mr5_meta = ws + mr5_grp_b;
                        void* l2_wave_meta = ws + mr5_grp_b + mr5_meta_b;
                        auto* l2_wave_rbase =
                            reinterpret_cast<std::uint32_t*>(ws + mr5_grp_b + mr5_meta_b + wave_meta_b);
                        auto* l2_plan = reinterpret_cast<L2WavePlan*>(
                            ws + mr5_grp_b + mr5_meta_b + wave_meta_b + wave_rbase_b);
                        auto* l2_g32_wdescs = reinterpret_cast<G32WaveDesc*>(
                            ws + mr5_grp_b + mr5_meta_b + wave_meta_b + wave_rbase_b + l2_plan_b);
                        void* l2_g32_groups =
                            ws + mr5_grp_b + mr5_meta_b + wave_meta_b + wave_rbase_b + l2_plan_b + g32_wdesc_b;
                        auto* l2_g32_cnt = reinterpret_cast<std::uint32_t*>(
                            ws + mr5_grp_b + mr5_meta_b + wave_meta_b + wave_rbase_b + l2_plan_b + g32_wdesc_b + g32_grp_b);
                        void* q_prefold_ptr = use_prefold_q ? static_cast<void*>(ws + prefold_off) : nullptr;
                        auto* score_ws_f = reinterpret_cast<float*>(ws + score_off);

                        // Check if stream is capturing a CUDA Graph with >1 worst-case MR5 waves.
                        // If so, gate waves 1..host_max_mr5_waves-1 via CUDA 12.4+/13.x IF conditional
                        // graph nodes driven directly by build_row_groups_l2_waves_kernel's dynamic
                        // num_mr5_waves — eliminating 32-56 empty wave launches at L<=128K while
                        // preserving 100% bit-exact 1M-context safety!
                        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
                        unsigned long long cap_id = 0;
                        cudaGraph_t cap_graph = nullptr;
                        bool use_graph_cond = false;
                        Mr5CondHandles cond_h{};
                        if (host_max_mr5_waves > 1 &&
                            cudaStreamGetCaptureInfo(
                                stream, &cap_status, &cap_id, &cap_graph, nullptr, nullptr, nullptr) == cudaSuccess &&
                            cap_status == cudaStreamCaptureStatusActive &&
                            cap_graph != nullptr) {
                            const int num_cond =
                                std::min<int>(host_max_mr5_waves - 1, kMaxMr5CondHandles);
                            for (int ci = 0; ci < num_cond; ++ci) {
                                const auto status = cudaGraphConditionalHandleCreate(
                                    &cond_h.handles[ci], cap_graph, 0u, cudaGraphCondAssignDefault);
                                // Partially created handles cannot be detached from the graph.
                                if (status != cudaSuccess) return status;
                            }
                            cond_h.count = num_cond;
                            use_graph_cond = true;
                        }

                        cudaError_t err = launch_build_row_groups_l2_waves(
                            params.row_requests, params.row_causal_limits,
                            params.num_rows, params.num_reqs,
                            params.max_pages, params.rows_per_page, shard_count, is_source,
                            max_grp, use_g32_l2, l2_avail,
                            host_min_mr5_rw, host_max_mr5_rw, host_max_mr5_waves,
                            host_min_g32_wave, host_max_g32_wave, host_max_g32_waves,
                            g32_sel_ctas, mr5_sel_ctas,
                            l2_mr5_groups, l2_mr5_meta, l2_wave_meta, l2_wave_rbase,
                            l2_plan, l2_g32_groups, l2_g32_cnt, stream, cond_h,
                            l2_g32_wdescs, use_prefold_q, use_fp16_scores,
                            g32_min_partial, eff_max_g32_groups, g32_bucket_mode);
                        if (err != cudaSuccess) return err;

                        if (use_g32_l2) {
                            for (std::int32_t gw = 0; gw < host_max_g32_waves; ++gw) {
                                err = launch_prefill_g32_wave(
                                    params, is_source, l2_g32_groups, l2_g32_cnt,
                                    0, 0, 0,
                                    score_ws_f, 0, nullptr, 0,
                                    true, nullptr, nullptr, nullptr, nullptr, nullptr, stream,
                                    params.tp_handle, 0u, g32_sel_ctas,
                                    l2_plan, gw, g32_score_ctas,
                                    l2_g32_wdescs, q_prefold_ptr, use_fp16_scores, l2_mr5_meta);
                                if (err != cudaSuccess) return err;
                            }
                        }

                        const bool has_row4 = (max_grp == 5);
                        if (use_graph_cond) {
                            // Wave 0 always runs unconditionally (also ensures SMEM attributes are cached).
                            err = launch_mr5_l2_wave_bulk_push(
                                params, is_source, has_row4,
                                l2_mr5_groups, l2_mr5_meta, l2_wave_meta, l2_wave_rbase,
                                l2_plan, 0, mr5_score_ctas, mr5_sel_ctas,
                                score_ws_f, stream, use_fp16_scores);
                            if (err != cudaSuccess) return err;

                            const cudaGraphNode_t* cur_deps = nullptr;
                            const cudaGraphEdgeData* cur_edges = nullptr;
                            std::size_t cur_num_deps = 0;
                            err = cudaStreamGetCaptureInfo(
                                stream, &cap_status, &cap_id, &cap_graph,
                                &cur_deps, &cur_edges, &cur_num_deps);
                            if (err != cudaSuccess) return err;

                            std::vector<cudaGraphNode_t> deps_copy(cur_deps, cur_deps + cur_num_deps);
                            std::vector<cudaGraphEdgeData> edges_copy;
                            const cudaGraphEdgeData* edges_ptr = nullptr;
                            if (cur_edges != nullptr && cur_num_deps > 0) {
                                edges_copy.assign(cur_edges, cur_edges + cur_num_deps);
                                edges_ptr = edges_copy.data();
                            }

                            // Outer IF node guarded by cond_h.handles[0] (num_mr5_waves > 1).
                            // When L<=64K (T<=512) or L<=128K (T<=320), num_mr5_waves==1 so all
                            // remaining waves are skipped in ONE conditional check!
                            cudaGraphNodeParams outer_np{};
                            outer_np.type = cudaGraphNodeTypeConditional;
                            outer_np.conditional.handle = cond_h.handles[0];
                            outer_np.conditional.type = cudaGraphCondTypeIf;
                            outer_np.conditional.size = 1u;
                            cudaGraphNode_t outer_node = nullptr;
                            err = cudaGraphAddNode(
                                &outer_node, cap_graph,
                                deps_copy.empty() ? nullptr : deps_copy.data(),
                                edges_ptr, deps_copy.size(), &outer_np);
                            if (err != cudaSuccess) return err;
                            cudaGraph_t outer_body = outer_np.conditional.phGraph_out[0];

                            // Populate conditional body graph(s) using a cached per-device helper stream
                            // under Relaxed thread capture mode (safe even under PyTorch Global capture!).
                            cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
                            err = cudaThreadExchangeStreamCaptureMode(&prev_mode);
                            if (err != cudaSuccess) return err;

                            auto restore_mode = [&]() {
                                cudaStreamCaptureMode tmp = prev_mode;
                                cudaThreadExchangeStreamCaptureMode(&tmp);
                            };

                            int dev_id = 0;
                            err = cudaGetDevice(&dev_id);
                            if (err != cudaSuccess) {
                                restore_mode();
                                return err;
                            }
                            // A helper stream can belong to only one capture at a time.
                            static std::mutex capture_mutex[16];
                            std::lock_guard<std::mutex> capture_lock(capture_mutex[dev_id % 16]);
                            static cudaStream_t s_cond_cap_streams[16] = {};
                            cudaStream_t cap_s = (dev_id >= 0 && dev_id < 16) ? s_cond_cap_streams[dev_id] : nullptr;
                            if (cap_s == nullptr) {
                                err = cudaStreamCreateWithFlags(&cap_s, cudaStreamNonBlocking);
                                if (err != cudaSuccess) {
                                    restore_mode();
                                    return err;
                                }
                                if (dev_id >= 0 && dev_id < 16) {
                                    s_cond_cap_streams[dev_id] = cap_s;
                                }
                            }

                            auto capture_waves_to_graph = [&](cudaGraph_t target_g,
                                                              std::int32_t w_begin,
                                                              std::int32_t w_end,
                                                              std::vector<cudaGraphNode_t>* leaf_out) -> cudaError_t {
                                cudaError_t cerr = cudaStreamBeginCaptureToGraph(
                                    cap_s, target_g, nullptr, nullptr, 0, cudaStreamCaptureModeRelaxed);
                                if (cerr != cudaSuccess) return cerr;
                                for (std::int32_t w = w_begin; w < w_end; ++w) {
                                    cerr = launch_mr5_l2_wave_bulk_push(
                                        params, is_source, has_row4,
                                        l2_mr5_groups, l2_mr5_meta, l2_wave_meta, l2_wave_rbase,
                                        l2_plan, w, mr5_score_ctas, mr5_sel_ctas,
                                        score_ws_f, cap_s, use_fp16_scores);
                                    if (cerr != cudaSuccess) {
                                        cudaGraph_t dummy_g = nullptr;
                                        cudaStreamEndCapture(cap_s, &dummy_g);
                                        return cerr;
                                    }
                                }
                                if (leaf_out != nullptr) {
                                    cudaStreamCaptureStatus st2 = cudaStreamCaptureStatusNone;
                                    const cudaGraphNode_t* d2 = nullptr;
                                    std::size_t nd2 = 0;
                                    cerr = cudaStreamGetCaptureInfo(
                                        cap_s, &st2, nullptr, nullptr, &d2, nullptr, &nd2);
                                    if (cerr != cudaSuccess || d2 == nullptr || nd2 == 0) {
                                        cudaGraph_t dummy_g = nullptr;
                                        cudaStreamEndCapture(cap_s, &dummy_g);
                                        return cerr != cudaSuccess ? cerr : cudaErrorInvalidValue;
                                    }
                                    leaf_out->assign(d2, d2 + nd2);
                                }
                                cudaGraph_t end_g = nullptr;
                                cerr = cudaStreamEndCapture(cap_s, &end_g);
                                return cerr;
                            };

                            // Wave 1 runs unconditionally inside outer_body (since num_mr5_waves > 1).
                            std::vector<cudaGraphNode_t> prev_leaves;
                            err = capture_waves_to_graph(outer_body, 1, 2, &prev_leaves);
                            if (err != cudaSuccess) {
                                restore_mode();
                                return err;
                            }

                            // Waves 2..host_max_mr5_waves-1: individual inner IF nodes inside outer_body
                            // (max nesting depth = 2) so 128K/256K/512K skip all unused waves too!
                            for (int ci = 1; ci < cond_h.count; ++ci) {
                                const std::int32_t w_start = ci + 1;
                                const std::int32_t w_end =
                                    (ci + 1 == cond_h.count) ? host_max_mr5_waves : (w_start + 1);
                                cudaGraphNodeParams inner_np{};
                                inner_np.type = cudaGraphNodeTypeConditional;
                                inner_np.conditional.handle = cond_h.handles[ci];
                                inner_np.conditional.type = cudaGraphCondTypeIf;
                                inner_np.conditional.size = 1u;
                                cudaGraphNode_t inner_node = nullptr;
                                err = cudaGraphAddNode(
                                    &inner_node, outer_body,
                                    prev_leaves.empty() ? nullptr : prev_leaves.data(),
                                    nullptr, prev_leaves.size(), &inner_np);
                                if (err != cudaSuccess) {
                                    restore_mode();
                                    return err;
                                }
                                cudaGraph_t inner_body = inner_np.conditional.phGraph_out[0];
                                err = capture_waves_to_graph(inner_body, w_start, w_end, nullptr);
                                if (err != cudaSuccess) {
                                    restore_mode();
                                    return err;
                                }
                                prev_leaves.assign(1, inner_node);
                            }

                            restore_mode();
                            err = cudaStreamUpdateCaptureDependencies(
                                stream, &outer_node, nullptr, 1, cudaStreamSetCaptureDependencies);
                            if (err != cudaSuccess) return err;
                        } else {
                            for (std::int32_t w = 0; w < host_max_mr5_waves; ++w) {
                                err = launch_mr5_l2_wave_bulk_push(
                                    params, is_source, has_row4,
                                    l2_mr5_groups, l2_mr5_meta, l2_wave_meta, l2_wave_rbase,
                                    l2_plan, w, mr5_score_ctas, mr5_sel_ctas,
                                    score_ws_f, stream, use_fp16_scores);
                                if (err != cudaSuccess) return err;
                            }
                        }

                        if (is_source) {
                            return launch_indexer_tp_bulk_merge_pos_blk(
                                params.tp_handle, params.num_rows, max_cand,
                                params.topk_indices_out, params.topk_row_stride,
                                params.candidate_blocks_out, params.cand_row_stride,
                                params.topk_positions_out, params.topk_pos_row_stride,
                                params.topk_counts_out, stream);
                        }
                        return launch_indexer_tp_bulk_merge_pos(
                            params.tp_handle, params.num_rows,
                            params.topk_indices_out, params.topk_row_stride,
                            params.topk_positions_out, params.topk_pos_row_stride,
                            params.topk_counts_out, stream);
                    }
                }
            }

            // Small-B Verify L>128K fallback: if L2WavePlan workspace was too small and streaming
            // Split-K MR5 is not enabled, fall through cleanly to the lean R1 TMA path.
            if (small_verify_mr5 && !small_verify_stream_mr5) {
                goto fallback_r1_path;
            }

            while (splits > 1 && split_entries_total_bytes(params.num_rows, splits, max_cand) > avail) {
                splits /= 2;
            }
            // When unsharded (TP1) matches the G=32 prefill eligibility used by sharded L2WavePlan,
            // force splits=1 so TP1 enters launch_g32_plus_mr5 (which uses its own G=32 k_splits)
            // and computes bit-identical FP16 w2 reductions on all rows (including r % 5 == 4).
            if (!sharded && splits > 1 && params.allow_prefill_g32 && (max_g32_groups > 0) &&
                (params.num_rows >= 96 && params.num_reqs > 0 &&
                 params.num_rows >= params.num_reqs * g32_min_partial)) {
                const std::int64_t pos_score_stride_64 =
                    std::max<std::int64_t>(64, max_shard_tiles * kTilePositions);
                const std::int64_t blk_score_stride_64 =
                    is_source ? std::max<std::int64_t>(8, max_shard_tiles * kBlocksPerTile) : 0;
                const std::size_t bytes_per_g32_group =
                    32u * static_cast<std::size_t>(pos_score_stride_64 + blk_score_stride_64) * sizeof(float) + 512u;
                if (pos_score_stride_64 <= 1048576 && avail >= bytes_per_g32_group) {
                    splits = 1;
                }
            }

            // Helper: run 2-stage L2-resident G=32 Prefill waves (score + fast select) for full
            // 32-row same-request runs, followed by mr5 for any < 32-row tails / Verify groups.
            auto launch_g32_plus_mr5 = [&](std::int32_t eff_splits,
                                           std::int32_t pos_stride_e,
                                           void* pos_e,
                                           std::uint32_t* pos_c,
                                           std::int32_t blk_stride_e,
                                           void* blk_e,
                                           std::uint32_t* blk_c,
                                           bool direct_blk_mode,
                                           std::uint8_t* g32_scratch,
                                           std::size_t g32_scratch_bytes,
                                           std::uint32_t* direct_blk_counts_for_g32,
                                           bool use_dyn_splits) -> cudaError_t {
                const std::int64_t pos_score_stride_64 = std::max<std::int64_t>(64, max_shard_tiles * kTilePositions);
                const std::int64_t blk_score_stride_64 =
                    is_source ? std::max<std::int64_t>(8, max_shard_tiles * kBlocksPerTile) : 0;
                const std::size_t bytes_per_g32_group =
                    32u * static_cast<std::size_t>(pos_score_stride_64 + blk_score_stride_64) * sizeof(float) + 512u;
                const bool use_g32 = params.allow_prefill_g32 && (eff_splits == 1) && (!use_dyn_splits) &&
                                     (params.num_rows >= 256 ||
                                      (params.num_rows >= 96 && params.num_reqs > 0 &&
                                       params.num_rows >= params.num_reqs * g32_min_partial)) &&
                                     (max_g32_groups > 0) &&
                                     (pos_score_stride_64 <= 1048576) && (g32_scratch != nullptr) &&
                                     (g32_scratch_bytes >= bytes_per_g32_group);

                cudaError_t err = cudaSuccess;
                if (use_g32) {
                    err = launch_build_row_groups_dual(
                        params.row_requests, params.row_causal_limits, params.num_rows, max_grp,
                        true, groups_ptr, group_count_ptr, g32_groups_ptr, g32_group_count_ptr, stream,
                        g32_min_partial, max_g32_groups);
                } else {
                    err = launch_build_row_groups(
                        params.row_requests, params.row_causal_limits, params.num_rows, max_grp,
                        groups_ptr, group_count_ptr, stream, use_dyn_splits ? eff_splits : 1);
                }
                if (err != cudaSuccess) return err;

                if (use_g32) {
                    // Cap wave score buffer to <= 40 MiB so FP32 pos_scores + blk_scores stay 100%
                    // inside the 50 MiB L2 cache (C2 16 groups = 32 MiB, L20 8 groups = 36 MiB).
                    const std::size_t l2_budget =
                        std::min<std::size_t>(g32_scratch_bytes, 40ull * 1024ull * 1024ull);
                    std::int32_t g_wave = static_cast<std::int32_t>(
                        std::max<std::size_t>(1u, l2_budget / bytes_per_g32_group));
                    g_wave = std::min<std::int32_t>(g_wave, std::min<std::int32_t>(max_g32_groups, 16));

                    const std::int32_t pos_score_stride = static_cast<std::int32_t>(pos_score_stride_64);
                    const std::int32_t blk_score_stride = static_cast<std::int32_t>(blk_score_stride_64);
                    auto* pos_scores = reinterpret_cast<float*>(g32_scratch);
                    const std::size_t pos_wave_bytes = align_up_bytes(
                        static_cast<std::size_t>(g_wave) * 32u * static_cast<std::size_t>(pos_score_stride) *
                            sizeof(float),
                        256);
                    float* blk_scores = is_source ? reinterpret_cast<float*>(g32_scratch + pos_wave_bytes) : nullptr;

                    const std::int32_t max_useful_ks =
                        std::max<std::int32_t>(1, static_cast<std::int32_t>(max_shard_tiles / 8));
                    std::int32_t k_splits = std::max<std::int32_t>(1, 132 / g_wave);
                    k_splits = std::min<std::int32_t>(k_splits, max_useful_ks);

                    for (std::int32_t g_start = 0; g_start < max_g32_groups; g_start += g_wave) {
                        const std::int32_t cur_wave = std::min<std::int32_t>(g_wave, max_g32_groups - g_start);
                        err = launch_prefill_g32_wave(
                            params, is_source, g32_groups_ptr, g32_group_count_ptr,
                            g_start, cur_wave, k_splits,
                            pos_scores, pos_score_stride, blk_scores, blk_score_stride,
                            sharded, loc_pos_e, loc_pos_c, loc_blk_e, loc_blk_c,
                            direct_blk_counts_for_g32, stream);
                        if (err != cudaSuccess) return err;
                    }
                }

                const std::uint32_t* dyn_sp_ptr = use_dyn_splits ? (group_count_ptr + 1) : nullptr;
                const std::int32_t dyn_ctas = use_dyn_splits ? std::max<std::int32_t>(132, params.num_rows) : 0;
                return launch_tma_stream_mr5(
                    params, is_source, groups_ptr, group_count_ptr, params.num_rows,
                    eff_splits, pos_stride_e, pos_e, pos_c, blk_stride_e, blk_e, blk_c,
                    stream, direct_blk_mode, dyn_sp_ptr, dyn_ctas);
            };

            if (splits <= 1) {
                const std::int64_t direct_blk_stride_64 =
                    std::max<std::int64_t>(2, (max_shard_tiles * kBlocksPerTile + 1) & ~1ll);
                if (is_source && sharded && params.tp_handle > 0 && direct_blk_stride_64 <= 8192) {
                    const std::int32_t db_stride = static_cast<std::int32_t>(direct_blk_stride_64);
                    if (db_stride <= max_cand) {
                        // Zero-workspace DirectBlk straight into TP arena local_blk!
                        cudaError_t st = launch_g32_plus_mr5(
                            1, kTopK, loc_pos_e, loc_pos_c, max_cand, loc_blk_e, loc_blk_c, true,
                            ws + grp_b, avail, nullptr, false);
                        if (st != cudaSuccess) return st;
                        return launch_indexer_tp_exchange_merge(
                            params.tp_handle, params.num_rows, true, max_cand,
                            params.topk_indices_out, params.topk_row_stride,
                            params.candidate_blocks_out, params.cand_row_stride,
                            params.topk_positions_out, params.topk_pos_row_stride, params.topk_counts_out,
                            stream);
                    }
                    const std::size_t db_counts_b =
                        align_up_bytes(static_cast<std::size_t>(params.num_rows) * sizeof(std::uint32_t), 256);
                    const std::size_t db_entries_b = align_up_bytes(
                        static_cast<std::size_t>(params.num_rows) * static_cast<std::size_t>(db_stride) *
                            sizeof(select::Entry),
                        256);
                    if (avail >= db_counts_b + db_entries_b) {
                        auto* sws = ws + grp_b;
                        // Place blk_counts FIRST so g32 score buffer (sws + db_counts_b) never overlaps it!
                        auto* blk_counts = reinterpret_cast<std::uint32_t*>(sws);
                        auto* blk_entries = reinterpret_cast<select::Entry*>(sws + db_counts_b);
                        cudaError_t st = launch_g32_plus_mr5(
                            1, kTopK, loc_pos_e, loc_pos_c, db_stride, blk_entries, blk_counts, true,
                            sws + db_counts_b, avail - db_counts_b, blk_counts, false);
                        if (st != cudaSuccess) return st;
                        return launch_indexer_tp_split_exchange_merge(
                            params.tp_handle,
                            loc_pos_e, loc_pos_c, kTopK,
                            blk_entries, blk_counts, db_stride,
                            1, params.num_rows, true, max_cand,
                            params.topk_indices_out, params.topk_row_stride,
                            params.candidate_blocks_out, params.cand_row_stride,
                            params.topk_positions_out, params.topk_pos_row_stride, params.topk_counts_out,
                            stream);
                    }
                }
                cudaError_t st = launch_g32_plus_mr5(
                    1, 0, nullptr, nullptr, 0, nullptr, nullptr, false, ws + grp_b, avail, nullptr, false);
                if (st != cudaSuccess) return st;
                if (params.tp_handle > 0) {
                    return launch_indexer_tp_exchange_merge(
                        params.tp_handle, params.num_rows, is_source, max_cand,
                        params.topk_indices_out, params.topk_row_stride,
                        params.candidate_blocks_out, params.cand_row_stride,
                        params.topk_positions_out, params.topk_pos_row_stride, params.topk_counts_out,
                        stream);
                }
                return cudaSuccess;
            }

            // Device-side dynamic split-K (`eff_splits = clamp(132 / actual_groups, 1, splits)`):
            // DirectBlk sizes per-split stride for worst-case eff_splits == 1 (all shard blocks in 1 split),
            // while total emitted blocks across all splits is ALWAYS <= max_shard_tiles * 8 <= 4096!
            const std::int64_t direct_blk_stride_64 =
                std::max<std::int64_t>(2, (max_shard_tiles * kBlocksPerTile + 1) & ~1ll);
            const bool use_direct_blk_split =
                is_source && sharded && params.tp_handle > 0 && (direct_blk_stride_64 <= 8192);
            const std::int32_t blk_slot_stride =
                is_source ? (use_direct_blk_split ? static_cast<std::int32_t>(direct_blk_stride_64) : max_cand) : 0;

            const std::size_t total_slots =
                static_cast<std::size_t>(params.num_rows) * static_cast<std::size_t>(splits);
            const std::size_t pos_entries_bytes =
                align_up_bytes(total_slots * static_cast<std::size_t>(kTopK) * sizeof(select::Entry), 256);
            const std::size_t pos_counts_bytes =
                align_up_bytes(total_slots * sizeof(std::uint32_t), 256);
            const std::size_t blk_entries_bytes = is_source
                ? align_up_bytes(total_slots * static_cast<std::size_t>(blk_slot_stride) * sizeof(select::Entry), 256)
                : 0;
            const std::size_t blk_counts_bytes = is_source
                ? align_up_bytes(total_slots * sizeof(std::uint32_t), 256)
                : 0;
            const bool direct_blk_fits =
                use_direct_blk_split &&
                (pos_entries_bytes + pos_counts_bytes + blk_entries_bytes + blk_counts_bytes <= avail);
            const std::int32_t eff_blk_stride =
                is_source ? (direct_blk_fits ? blk_slot_stride : max_cand) : 0;
            const std::size_t eff_blk_entries_bytes = is_source
                ? align_up_bytes(total_slots * static_cast<std::size_t>(eff_blk_stride) * sizeof(select::Entry), 256)
                : 0;

            auto* sws = ws + grp_b;
            auto* pos_entries = reinterpret_cast<select::Entry*>(sws);
            auto* pos_counts = reinterpret_cast<std::uint32_t*>(sws + pos_entries_bytes);
            select::Entry* blk_entries = is_source
                ? reinterpret_cast<select::Entry*>(sws + pos_entries_bytes + pos_counts_bytes)
                : nullptr;
            std::uint32_t* blk_counts = is_source
                ? reinterpret_cast<std::uint32_t*>(sws + pos_entries_bytes + pos_counts_bytes + eff_blk_entries_bytes)
                : nullptr;

            const std::uint32_t* dyn_sp_ptr = group_count_ptr + 1;
            cudaError_t st = launch_g32_plus_mr5(
                splits, kTopK, pos_entries, pos_counts, eff_blk_stride, blk_entries, blk_counts, direct_blk_fits,
                nullptr, 0, nullptr, true);
            if (st != cudaSuccess) return st;

            if (params.tp_handle > 0 && splits <= 64) {
                const std::int32_t max_blk_tot_override =
                    direct_blk_fits ? static_cast<std::int32_t>(direct_blk_stride_64) : 0;
                return launch_indexer_tp_split_exchange_merge(
                    params.tp_handle,
                    pos_entries, pos_counts, kTopK,
                    blk_entries, blk_counts, eff_blk_stride,
                    splits, params.num_rows, is_source, max_cand,
                    params.topk_indices_out, params.topk_row_stride,
                    params.candidate_blocks_out, params.cand_row_stride,
                    params.topk_positions_out, params.topk_pos_row_stride, params.topk_counts_out,
                    stream, dyn_sp_ptr, max_blk_tot_override);
            }

            const bool fit_fast = (splits * kTopK <= 8192) && (!is_source || splits * eff_blk_stride <= 8192);
            if (is_source) {
                if (fit_fast) {
                    constexpr std::size_t kMergeSmem = sizeof(SplitMergeFastShared<kMaxCandidateBlocks>) + 64;
                    full_scan_split_merge_kernel<true, false>
                        <<<dim3(static_cast<unsigned>(params.num_rows), 2u), dim3(kMergeThreads), kMergeSmem, stream>>>(
                            pos_entries, pos_counts, kTopK, blk_entries, blk_counts, eff_blk_stride,
                            params.num_rows, splits, max_cand,
                            params.topk_indices_out, params.topk_row_stride,
                            params.candidate_blocks_out, params.cand_row_stride,
                            params.topk_positions_out, params.topk_pos_row_stride, params.topk_counts_out,
                            loc_pos_e, loc_pos_c, loc_blk_e, loc_blk_c, dyn_sp_ptr);
                } else {
                    constexpr std::size_t kMergeSmem = sizeof(SplitMergeShared<kMaxCandidateBlocks>) + 64;
                    auto merge_fn = full_scan_split_merge_kernel<true, true>;
                    cudaError_t err = ensure_dynamic_smem(merge_fn, kMergeSmem, stream);
                    if (err != cudaSuccess) return err;
                    merge_fn<<<dim3(static_cast<unsigned>(params.num_rows), 2u), dim3(kMergeThreads), kMergeSmem, stream>>>(
                        pos_entries, pos_counts, kTopK, blk_entries, blk_counts, eff_blk_stride,
                        params.num_rows, splits, max_cand,
                        params.topk_indices_out, params.topk_row_stride,
                        params.candidate_blocks_out, params.cand_row_stride,
                        params.topk_positions_out, params.topk_pos_row_stride, params.topk_counts_out,
                        loc_pos_e, loc_pos_c, loc_blk_e, loc_blk_c, dyn_sp_ptr);
                }
            } else {
                if (fit_fast) {
                    constexpr std::size_t kMergeSmem = sizeof(SplitMergeFastShared<kTopK>) + 64;
                    full_scan_split_merge_kernel<false, false>
                        <<<dim3(static_cast<unsigned>(params.num_rows), 1u), dim3(kMergeThreads), kMergeSmem, stream>>>(
                            pos_entries, pos_counts, kTopK, nullptr, nullptr, 0,
                            params.num_rows, splits, 0,
                            params.topk_indices_out, params.topk_row_stride,
                            nullptr, 0,
                            params.topk_positions_out, params.topk_pos_row_stride, params.topk_counts_out,
                            loc_pos_e, loc_pos_c, nullptr, nullptr, dyn_sp_ptr);
                } else {
                    constexpr std::size_t kMergeSmem = sizeof(SplitMergeShared<kTopK>) + 64;
                    auto merge_fn = full_scan_split_merge_kernel<false, true>;
                    cudaError_t err = ensure_dynamic_smem(merge_fn, kMergeSmem, stream);
                    if (err != cudaSuccess) return err;
                    merge_fn<<<dim3(static_cast<unsigned>(params.num_rows), 1u), dim3(kMergeThreads), kMergeSmem, stream>>>(
                        pos_entries, pos_counts, kTopK, nullptr, nullptr, 0,
                        params.num_rows, splits, 0,
                        params.topk_indices_out, params.topk_row_stride,
                        nullptr, 0,
                        params.topk_positions_out, params.topk_pos_row_stride, params.topk_counts_out,
                        loc_pos_e, loc_pos_c, nullptr, nullptr, dyn_sp_ptr);
                }
            }
            cudaError_t m_err = cudaGetLastError();
            if (m_err != cudaSuccess) return m_err;
            if (params.tp_handle > 0) {
                return launch_indexer_tp_exchange_merge(
                    params.tp_handle, params.num_rows, is_source, max_cand,
                    params.topk_indices_out, params.topk_row_stride,
                    params.candidate_blocks_out, params.cand_row_stride,
                    params.topk_positions_out, params.topk_pos_row_stride, params.topk_counts_out,
                    stream);
            }
            return cudaSuccess;
        }
    }

    fallback_r1_path:
    // Fast SM90a Hopper TMA 4-WG R=1 path for Decode (power-of-2 >= 16 pages).
    if (pow2_ge16 && params.num_rows < 512) {
        const std::int64_t max_possible_vis_64 =
            static_cast<std::int64_t>(params.max_pages) * static_cast<std::int64_t>(params.rows_per_page);
        const std::int32_t max_possible_vis = static_cast<std::int32_t>(
            std::min<std::int64_t>(max_possible_vis_64, static_cast<std::int64_t>(INT32_MAX)));

        // Tier A: Direct FP32 logits + 1024-thread fast histogram top-k whenever scores fit
        // in the provided scratch arena, unsharded, and the selector stays fast (<= 16K single-read reg cap!).
        if (!sharded && workspace != nullptr && max_possible_vis > kTopK) {
            const bool selector_fast = (max_possible_vis <= 16384);
            if (selector_fast) {
                std::int32_t pos_stride = 0, blk_stride = 0;
                const std::size_t logits_need =
                    tier_a_logits_bytes(params.num_rows, max_possible_vis, max_cand, pos_stride, blk_stride);
                if (workspace_bytes >= logits_need) {
                    const std::int32_t eff_vis = (params.max_visible_hint > 0)
                                                     ? std::min(params.max_visible_hint, max_possible_vis)
                                                     : max_possible_vis;
                    const std::int32_t max_tiles = (eff_vis + kTilePositions - 1) / kTilePositions;
                    const std::int32_t target_ctas = (params.num_rows <= 4) ? 132 : 264;
                    std::int32_t key_splits = (target_ctas + params.num_rows - 1) / params.num_rows;
                    key_splits = std::min<std::int32_t>(key_splits, std::max<std::int32_t>(1, max_tiles / 4));
                    key_splits = std::max<std::int32_t>(1, std::min<std::int32_t>(key_splits, 132));

                    auto* ws = static_cast<std::uint8_t*>(workspace);
                    auto* pos_scores = reinterpret_cast<float*>(ws);
                    const std::size_t pos_bytes = align_up_bytes(
                        static_cast<std::size_t>(params.num_rows) * static_cast<std::size_t>(pos_stride) * sizeof(float),
                        256);
                    auto* blk_scores = is_source ? reinterpret_cast<float*>(ws + pos_bytes) : nullptr;

                    cudaError_t st = launch_tma_score_logits_r1(
                        params, is_source, key_splits, pos_scores, pos_stride, blk_scores, blk_stride, stream);
                    if (st != cudaSuccess) return st;
                    return launch_fast_select_from_scores(
                        params, is_source, pos_scores, pos_stride, blk_scores, blk_stride, stream);
                }
            }
        }

        // Tier B: O(1)-in-context TMA 4-WG streaming on-chip top-k.
        std::int32_t splits = choose_full_scan_splits(params.num_rows, shard_vis_hint);
        if (sharded) {
            if (params.num_rows <= 8) {
                if (!is_source) {
                    if (shard_vis_hint <= 32768) {
                        // C2 plain (TP8 8K/rank & TP4 16K/rank): splits=16 keeps
                        // TP8 pos_direct=true (512 tok/split, ZERO finalize!)
                        // and 16*512=8192 fits in last-split-CTA fused single kernel (ZERO 2nd launch!).
                        splits = 16;
                    }
                } else {
                    if (shard_vis_hint <= 8192) {
                        splits = 8;
                    } else if (shard_vis_hint <= 32768) {
                        // Layer 20 (TP8 16K/rank & TP4 32K/rank): splits=16 keeps pos
                        // <= 8192 (register-resident, ZERO 128 KB pos SMEM staging!) and on TP4
                        // keeps BOTH pos & blk in MergeSharedBlkFast (20 KB SMEM!).
                        splits = 16;
                    }
                }
            } else if (shard_vis_hint <= 16384 && params.num_rows <= 16) {
                splits = std::min<std::int32_t>(splits, 8);
            } else if (shard_vis_hint <= 32768 && params.num_rows <= 16) {
                splits = std::min<std::int32_t>(splits, 12);
            }
        }
        while (splits > 1 && workspace != nullptr &&
               split_entries_total_bytes(params.num_rows, splits, max_cand) > workspace_bytes) {
            splits /= 2;
        }
        if (splits <= 1 || workspace == nullptr) {
            cudaError_t st = launch_tma_stream_r1(
                params, is_source, 1, 0, nullptr, nullptr, 0, nullptr, nullptr, stream);
            if (st != cudaSuccess) return st;
            if (params.tp_handle > 0) {
                return launch_indexer_tp_exchange_merge(
                    params.tp_handle, params.num_rows, is_source, max_cand,
                    params.topk_indices_out, params.topk_row_stride,
                    params.candidate_blocks_out, params.cand_row_stride,
                    params.topk_positions_out, params.topk_pos_row_stride, params.topk_counts_out,
                    stream);
            }
            return cudaSuccess;
        }

        const std::int64_t max_total_tiles = (max_possible_vis_64 + kTilePositions - 1) / kTilePositions;
        const std::int64_t max_shard_tiles = (max_total_tiles + shard_count - 1) / shard_count;
        const std::int64_t max_tiles_per_split = (max_shard_tiles + splits - 1) / splits;
        const std::int32_t blk_slot_stride = is_source
            ? static_cast<std::int32_t>(std::min<std::int64_t>(
                  max_cand,
                  std::max<std::int64_t>(2, (max_tiles_per_split * kBlocksPerTile + 1) & ~1ll)))
            : 0;

        const std::size_t total_slots =
            static_cast<std::size_t>(params.num_rows) * static_cast<std::size_t>(splits);
        const std::size_t pos_entries_bytes =
            align_up_bytes(total_slots * static_cast<std::size_t>(kTopK) * sizeof(select::Entry), 256);
        const std::size_t pos_counts_bytes =
            align_up_bytes(total_slots * sizeof(std::uint32_t), 256);
        const std::size_t blk_entries_bytes = is_source
            ? align_up_bytes(total_slots * static_cast<std::size_t>(blk_slot_stride) * sizeof(select::Entry), 256)
            : 0;
        const std::size_t blk_counts_bytes = is_source
            ? align_up_bytes(total_slots * sizeof(std::uint32_t), 256)
            : 0;
        const std::size_t needed = pos_entries_bytes + pos_counts_bytes + blk_entries_bytes + blk_counts_bytes;
        if (!workspace || workspace_bytes < needed) {
            return cudaErrorInvalidValue;
        }

        auto* ws = static_cast<std::uint8_t*>(workspace);
        auto* pos_entries = reinterpret_cast<select::Entry*>(ws);
        auto* pos_counts = reinterpret_cast<std::uint32_t*>(ws + pos_entries_bytes);
        select::Entry* blk_entries = is_source
            ? reinterpret_cast<select::Entry*>(ws + pos_entries_bytes + pos_counts_bytes)
            : nullptr;
        std::uint32_t* blk_counts = is_source
            ? reinterpret_cast<std::uint32_t*>(ws + pos_entries_bytes + pos_counts_bytes + blk_entries_bytes)
            : nullptr;

        // Use single-kernel last-split-CTA fused plain C2 when splits <= 8 (total <= 4096);
        // for splits=16 (total=8192), 2-kernel 1024-thread split_exchange_merge (kPer=8, L1-cached,
        // lockstep NVLink launch) is much faster than 512T kPer=16 ld.global.cg!
        if (!is_source && params.tp_handle > 0 && splits >= 2 && splits <= 8 &&
            params.num_rows <= 64 && static_cast<std::int64_t>(splits) * kTopK <= 4096) {
            return launch_tma_stream_r1_tp_fused(
                params, splits, kTopK, pos_entries, pos_counts, stream);
        }

        cudaError_t st = launch_tma_stream_r1(
            params, is_source, splits, kTopK, pos_entries, pos_counts, blk_slot_stride, blk_entries, blk_counts, stream);
        if (st != cudaSuccess) return st;

        if (params.tp_handle > 0 && splits <= 64) {
            return launch_indexer_tp_split_exchange_merge(
                params.tp_handle,
                pos_entries, pos_counts, kTopK,
                blk_entries, blk_counts, blk_slot_stride,
                splits, params.num_rows, is_source, max_cand,
                params.topk_indices_out, params.topk_row_stride,
                params.candidate_blocks_out, params.cand_row_stride,
                params.topk_positions_out, params.topk_pos_row_stride, params.topk_counts_out,
                stream);
        }

        const std::int64_t max_blk_total =
            is_source ? (static_cast<std::int64_t>(splits) * static_cast<std::int64_t>(blk_slot_stride)) : 0;
        const bool fit_fast = (splits * kTopK <= 8192) && (!is_source || max_blk_total <= 8192);
        if (is_source) {
            if (fit_fast) {
                constexpr std::size_t kMergeSmem = sizeof(SplitMergeFastShared<kMaxCandidateBlocks>) + 64;
                full_scan_split_merge_kernel<true, false>
                    <<<dim3(static_cast<unsigned>(params.num_rows), 2u), dim3(kMergeThreads), kMergeSmem, stream>>>(
                        pos_entries, pos_counts, kTopK, blk_entries, blk_counts, blk_slot_stride,
                        params.num_rows, splits, max_cand,
                        params.topk_indices_out, params.topk_row_stride,
                        params.candidate_blocks_out, params.cand_row_stride,
                        params.topk_positions_out, params.topk_pos_row_stride, params.topk_counts_out,
                        loc_pos_e, loc_pos_c, loc_blk_e, loc_blk_c);
            } else {
                constexpr std::size_t kMergeSmem = sizeof(SplitMergeShared<kMaxCandidateBlocks>) + 64;
                auto merge_fn = full_scan_split_merge_kernel<true, true>;
                cudaError_t err = ensure_dynamic_smem(merge_fn, kMergeSmem, stream);
                if (err != cudaSuccess) return err;
                merge_fn<<<dim3(static_cast<unsigned>(params.num_rows), 2u), dim3(kMergeThreads), kMergeSmem, stream>>>(
                    pos_entries, pos_counts, kTopK, blk_entries, blk_counts, blk_slot_stride,
                    params.num_rows, splits, max_cand,
                    params.topk_indices_out, params.topk_row_stride,
                    params.candidate_blocks_out, params.cand_row_stride,
                    params.topk_positions_out, params.topk_pos_row_stride, params.topk_counts_out,
                    loc_pos_e, loc_pos_c, loc_blk_e, loc_blk_c, nullptr);
            }
        } else {
            if (fit_fast) {
                constexpr std::size_t kMergeSmem = sizeof(SplitMergeFastShared<kTopK>) + 64;
                full_scan_split_merge_kernel<false, false>
                    <<<dim3(static_cast<unsigned>(params.num_rows), 1u), dim3(kMergeThreads), kMergeSmem, stream>>>(
                        pos_entries, pos_counts, kTopK, nullptr, nullptr, 0,
                        params.num_rows, splits, 0,
                        params.topk_indices_out, params.topk_row_stride,
                        nullptr, 0,
                        params.topk_positions_out, params.topk_pos_row_stride, params.topk_counts_out,
                        loc_pos_e, loc_pos_c, nullptr, nullptr);
            } else {
                constexpr std::size_t kMergeSmem = sizeof(SplitMergeShared<kTopK>) + 64;
                auto merge_fn = full_scan_split_merge_kernel<false, true>;
                cudaError_t err = ensure_dynamic_smem(merge_fn, kMergeSmem, stream);
                if (err != cudaSuccess) return err;
                merge_fn<<<dim3(static_cast<unsigned>(params.num_rows), 1u), dim3(kMergeThreads), kMergeSmem, stream>>>(
                    pos_entries, pos_counts, kTopK, nullptr, nullptr, 0,
                    params.num_rows, splits, 0,
                    params.topk_indices_out, params.topk_row_stride,
                    nullptr, 0,
                    params.topk_positions_out, params.topk_pos_row_stride, params.topk_counts_out,
                    loc_pos_e, loc_pos_c, nullptr, nullptr, nullptr);
            }
        }
        cudaError_t m_err = cudaGetLastError();
        if (m_err != cudaSuccess) return m_err;
        if (params.tp_handle > 0) {
            return launch_indexer_tp_exchange_merge(
                params.tp_handle, params.num_rows, is_source, max_cand,
                params.topk_indices_out, params.topk_row_stride,
                params.candidate_blocks_out, params.cand_row_stride,
                params.topk_positions_out, params.topk_pos_row_stride, params.topk_counts_out,
                stream);
        }
        return cudaSuccess;
    }
    if (sharded) return cudaErrorInvalidValue;

    const std::int32_t splits = choose_full_scan_splits(params.num_rows, params.max_visible_hint);

    if (splits <= 1) {
        if (params.num_rows >= 512) {
            const unsigned grid_x = static_cast<unsigned>((params.num_rows + 3) / 4);
            if (is_source) {
                constexpr std::size_t kSmem = sizeof(R4PrefillShared<true>) + 1024;
                auto fn = pow2_ge16 ? full_scan_r4_prefill_kernel<true, true>
                                    : full_scan_r4_prefill_kernel<true, false>;
                cudaError_t err = ensure_dynamic_smem(fn, kSmem, stream);
                if (err != cudaSuccess) return err;
                fn<<<dim3(grid_x), dim3(128), kSmem, stream>>>(params);
            } else {
                constexpr std::size_t kSmem = sizeof(R4PrefillShared<false>) + 1024;
                auto fn = pow2_ge16 ? full_scan_r4_prefill_kernel<false, true>
                                    : full_scan_r4_prefill_kernel<false, false>;
                cudaError_t err = ensure_dynamic_smem(fn, kSmem, stream);
                if (err != cudaSuccess) return err;
                fn<<<dim3(grid_x), dim3(128), kSmem, stream>>>(params);
            }
            return cudaGetLastError();
        }

        const unsigned grid_x = static_cast<unsigned>(params.num_rows);
        if (is_source) {
            constexpr std::size_t kSmem = sizeof(R1SingleShared<true, 1536, 2560>) + 1024;
            auto fn = pow2_ge16 ? full_scan_r1_single_kernel<true, true>
                                : full_scan_r1_single_kernel<true, false>;
            cudaError_t err = ensure_dynamic_smem(fn, kSmem, stream);
            if (err != cudaSuccess) return err;
            fn<<<dim3(grid_x), dim3(128), kSmem, stream>>>(params);
        } else {
            constexpr std::size_t kSmem = sizeof(R1SingleShared<false, 1536, 2560>) + 1024;
            auto fn = pow2_ge16 ? full_scan_r1_single_kernel<false, true>
                                : full_scan_r1_single_kernel<false, false>;
            cudaError_t err = ensure_dynamic_smem(fn, kSmem, stream);
            if (err != cudaSuccess) return err;
            fn<<<dim3(grid_x), dim3(128), kSmem, stream>>>(params);
        }
        return cudaGetLastError();
    }

    const std::size_t needed =
        indexer_full_scan_workspace_bytes(params.num_rows, params.max_visible_hint, max_cand);
    if (!workspace || workspace_bytes < needed) {
        return cudaErrorInvalidValue;
    }

    const std::size_t total_slots =
        static_cast<std::size_t>(params.num_rows) * static_cast<std::size_t>(splits);
    const std::size_t pos_entries_bytes =
        align_up_bytes(total_slots * static_cast<std::size_t>(kTopK) * sizeof(select::Entry), 256);
    const std::size_t pos_counts_bytes =
        align_up_bytes(total_slots * sizeof(std::uint32_t), 256);

    auto* ws = static_cast<std::uint8_t*>(workspace);
    auto* pos_entries = reinterpret_cast<select::Entry*>(ws);
    auto* pos_counts = reinterpret_cast<std::uint32_t*>(ws + pos_entries_bytes);

    select::Entry* blk_entries = nullptr;
    std::uint32_t* blk_counts = nullptr;
    if (is_source) {
        const std::size_t blk_entries_bytes = align_up_bytes(
            total_slots * static_cast<std::size_t>(max_cand) * sizeof(select::Entry), 256);
        blk_entries = reinterpret_cast<select::Entry*>(ws + pos_entries_bytes + pos_counts_bytes);
        blk_counts = reinterpret_cast<std::uint32_t*>(
            ws + pos_entries_bytes + pos_counts_bytes + blk_entries_bytes);
    }

    if (is_source) {
        constexpr std::size_t kScoreSmem = sizeof(SplitScoreShared<true, 1536, 2560>) + 1024;
        auto score_fn = pow2_ge16 ? full_scan_split_score_kernel<true, true>
                                  : full_scan_split_score_kernel<true, false>;
        cudaError_t err = ensure_dynamic_smem(score_fn, kScoreSmem, stream);
        if (err != cudaSuccess) return err;
        score_fn<<<dim3(static_cast<unsigned>(params.num_rows), static_cast<unsigned>(splits)),
                   dim3(128), kScoreSmem, stream>>>(
            params, splits, kTopK, pos_entries, pos_counts, max_cand, blk_entries, blk_counts);
    } else {
        constexpr std::size_t kScoreSmem = sizeof(SplitScoreShared<false, 1536, 2560>) + 1024;
        auto score_fn = pow2_ge16 ? full_scan_split_score_kernel<false, true>
                                  : full_scan_split_score_kernel<false, false>;
        cudaError_t err = ensure_dynamic_smem(score_fn, kScoreSmem, stream);
        if (err != cudaSuccess) return err;
        score_fn<<<dim3(static_cast<unsigned>(params.num_rows), static_cast<unsigned>(splits)),
                   dim3(128), kScoreSmem, stream>>>(
            params, splits, kTopK, pos_entries, pos_counts, 0, nullptr, nullptr);
    }
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) return status;

    if (is_source) {
        constexpr std::size_t kMergeSmem = sizeof(SplitMergeShared<kMaxCandidateBlocks>) + 64;
        auto merge_fn = full_scan_split_merge_kernel<true, true>;
        cudaError_t err = ensure_dynamic_smem(merge_fn, kMergeSmem, stream);
        if (err != cudaSuccess) return err;
        merge_fn<<<dim3(static_cast<unsigned>(params.num_rows), 2u), dim3(kMergeThreads), kMergeSmem, stream>>>(
            pos_entries, pos_counts, kTopK, blk_entries, blk_counts, max_cand,
            params.num_rows, splits, max_cand,
            params.topk_indices_out, params.topk_row_stride,
            params.candidate_blocks_out, params.cand_row_stride,
            params.topk_positions_out, params.topk_pos_row_stride,
            params.topk_counts_out,
            nullptr, nullptr, nullptr, nullptr, nullptr);
    } else {
        constexpr std::size_t kMergeSmem = sizeof(SplitMergeShared<kTopK>) + 64;
        auto merge_fn = full_scan_split_merge_kernel<false, true>;
        cudaError_t err = ensure_dynamic_smem(merge_fn, kMergeSmem, stream);
        if (err != cudaSuccess) return err;
        merge_fn<<<dim3(static_cast<unsigned>(params.num_rows), 1u), dim3(kMergeThreads), kMergeSmem, stream>>>(
            pos_entries, pos_counts, kTopK, nullptr, nullptr, 0,
            params.num_rows, splits, 0,
            params.topk_indices_out, params.topk_row_stride,
            nullptr, 0,
            params.topk_positions_out, params.topk_pos_row_stride,
            params.topk_counts_out,
            nullptr, nullptr, nullptr, nullptr, nullptr);
    }
    return cudaGetLastError();
}

}  // namespace keel_deepseek_v41::indexer
