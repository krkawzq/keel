// SM90a Hopper TMA 1D bulk producer + 4 Math Warpgroups Lightning Indexer full-scan
// kernels (Tier A direct-logits + fast top-k, Tier B O(1)-workspace streaming top-k).

#include "indexer/indexer_full_scan.h"
#include "indexer/indexer_select.cuh"
#include "indexer/indexer_tp_device.cuh"
#include "indexer/indexer_wgmma.cuh"

#include <cuda_fp16.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <unordered_set>

namespace keel_deepseek_v41::indexer {
namespace {

inline constexpr int kMathWgs = 4;
inline constexpr int kMathThreads = kMathWgs * 128;  // 512
inline constexpr int kProdThreads = kMathWgs * 32;   // 128 (1 dedicated producer warp per math WG)
inline constexpr int kTmaCtaThreads = kMathThreads + kProdThreads;  // 640
inline constexpr int kTmaStages = 6;
inline constexpr int kMathBarrierId = 1;
inline constexpr std::uint32_t kInvalidScoreBits = 0xffffffffu;
inline constexpr std::uint32_t kBypassFlag = 0x80000000u;

inline constexpr int kSelThreads = 1024;
inline constexpr int kSelHistBins = 4096;
inline constexpr int kSelRegItems = 16;  // 1024 * 16 = 16384 (zero local spill at 1024 threads)
inline constexpr int kSelRegCap = kSelThreads * kSelRegItems;

__device__ __forceinline__ int ctz_u32(std::uint32_t v) {
    return __ffs(static_cast<int>(v)) - 1;
}

__device__ __forceinline__ std::uint32_t coarse_fp16_bin(float score) {
    std::uint32_t h = static_cast<std::uint32_t>(__half_as_ushort(__float2half_rn(score)));
    if (h == 0x8000u) h = 0u;
    const std::uint32_t ordered = (h & 0x8000u) ? ((~h) & 0xffffu) : (h | 0x8000u);
    return ordered >> 4;
}

__device__ __forceinline__ void find_bin_cta_1024(const std::uint32_t* histogram,
                                                  std::uint32_t need,
                                                  int tid,
                                                  std::uint32_t* warp_sums,
                                                  std::uint32_t* bin_out,
                                                  std::uint32_t* above_out) {
    constexpr int kBinsPerThread = kSelHistBins / kSelThreads;  // 4
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int base_bin = kSelHistBins - 1 - tid * kBinsPerThread;

    std::uint32_t c[kBinsPerThread];
    std::uint32_t tsum = 0u;
#pragma unroll
    for (int i = 0; i < kBinsPerThread; ++i) {
        c[i] = histogram[base_bin - i];
        tsum += c[i];
    }

    std::uint32_t winc = tsum;
#pragma unroll
    for (int o = 1; o < 32; o *= 2) {
        const std::uint32_t v = __shfl_up_sync(0xffffffffu, winc, o);
        if (lane >= o) winc += v;
    }
    if (lane == 31) warp_sums[warp] = winc;
    __syncthreads();

    if (warp == 0) {
        std::uint32_t ws = warp_sums[lane];
        std::uint32_t wscan = ws;
#pragma unroll
        for (int o = 1; o < 32; o *= 2) {
            const std::uint32_t v = __shfl_up_sync(0xffffffffu, wscan, o);
            if (lane >= o) wscan += v;
        }
        warp_sums[lane] = wscan - ws;
    }
    __syncthreads();

    const std::uint32_t before = warp_sums[warp] + (winc - tsum);
    if (before < need && need <= before + tsum) {
        std::uint32_t acc = before;
#pragma unroll
        for (int i = 0; i < kBinsPerThread; ++i) {
            if (acc < need && need <= acc + c[i]) {
                *bin_out = static_cast<std::uint32_t>(base_bin - i);
                *above_out = acc;
            }
            acc += c[i];
        }
    }
}

__device__ void build_q_smem_row_tma(std::uint8_t* q_panel,
                                     float* weights_smem,
                                     const FoldTable& fold,
                                     const IndexerFullScanParams& p,
                                     std::int32_t row,
                                     int n_offset,
                                     int t) {
    const int head = t >> 2;
    const int k_step = t & 3;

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

    const int n = n_offset + head;
    *reinterpret_cast<uint4*>(q_panel + swizzle128(n, 32 * k_step)) =
        make_uint4(out[0], out[1], out[2], out[3]);
    *reinterpret_cast<uint4*>(q_panel + swizzle128(n, 32 * k_step + 16)) =
        make_uint4(out[4], out[5], out[6], out[7]);

    if (k_step == 0) {
        weights_smem[head] = w_row[head] * ue8m0_to_float(emax);
    }
}

struct alignas(128) TmaKvTile {
    std::uint8_t data[kTilePositions * kPackedBytesPerHead];  // 4096 B
    std::uint32_t scales[kTilePositions];                     // 256 B
};

// Producer warp helper: each producer warp serves a single math WG `p_wg`.
// All 32 lanes prefetch 32 consecutive tiles' physical page IDs in parallel via __ldg,
// and lane 0 issues 1D TMA cp.async.bulk copies with zero serial page-table chases.
__device__ __forceinline__ int4 prefetch_tile_pages(const IndexerFullScanParams& p,
                                                    const std::int32_t* req_pages,
                                                    std::uint32_t page_shift,
                                                    std::uint32_t chunk_rows,
                                                    std::uint32_t num_chunks,
                                                    std::uint32_t tile,
                                                    std::uint32_t tile_end,
                                                    std::uint32_t vis) {
    int4 res = make_int4(-1, -1, -1, -1);
    if (tile >= tile_end) return res;
    const std::uint32_t tile_pos = tile * kTilePositions;
    auto load_chunk = [&](std::uint32_t c) -> std::int32_t {
        if (c >= num_chunks) return -1;
        const std::uint32_t pos_c = tile_pos + c * chunk_rows;
        if (pos_c >= vis) return -1;
        const std::uint32_t page_idx = pos_c >> page_shift;
        if (page_idx >= static_cast<std::uint32_t>(p.max_pages)) return -1;
        const std::int32_t phys = load_phys_page(req_pages, page_idx, p.max_pages);
        return (phys >= 0 && phys < p.num_pages) ? phys : -1;
    };
    res.x = load_chunk(0u);
    if (num_chunks >= 2u) res.y = load_chunk(1u);
    if (num_chunks >= 4u) {
        res.z = load_chunk(2u);
        res.w = load_chunk(3u);
    }
    return res;
}

__device__ __forceinline__ void producer_issue_tile_from_pages(TmaKvTile& dst,
                                                               std::uint64_t* full_bar,
                                                               std::uint32_t* vmask_out,
                                                               const IndexerFullScanParams& p,
                                                               int4 pages,
                                                               std::uint32_t page_mask,
                                                               std::int64_t scale_plane_offset,
                                                               std::uint32_t chunk_rows,
                                                               std::uint32_t num_chunks,
                                                               std::uint32_t tile) {
    const std::uint32_t tile_pos = tile * kTilePositions;
    const std::uint32_t data_bytes = chunk_rows * kPackedBytesPerHead;
    const std::uint32_t scale_bytes = chunk_rows * 4u;
    std::uint32_t vmask = 0u;
    std::uint32_t tx_bytes = 0u;

    auto issue_chunk = [&](std::uint32_t c, std::int32_t phys) {
        if (phys < 0) return;
        vmask |= (1u << c);
        const std::uint32_t in_page = (tile_pos + c * chunk_rows) & page_mask;
        const std::uint8_t* page_ptr =
            p.k_cache + static_cast<std::int64_t>(phys) * p.k_page_stride_bytes;
        cp_async_bulk_shared_global(
            dst.data + c * data_bytes,
            page_ptr + static_cast<std::int64_t>(in_page) * kPackedBytesPerHead,
            data_bytes,
            full_bar);
        cp_async_bulk_shared_global(
            dst.scales + c * chunk_rows,
            page_ptr + scale_plane_offset + static_cast<std::int64_t>(in_page) * 4,
            scale_bytes,
            full_bar);
        tx_bytes += data_bytes + scale_bytes;
    };

    issue_chunk(0u, pages.x);
    if (num_chunks >= 2u) issue_chunk(1u, pages.y);
    if (num_chunks >= 4u) {
        issue_chunk(2u, pages.z);
        issue_chunk(3u, pages.w);
    }

    *vmask_out = vmask;
    if (tx_bytes > 0u) {
        mbarrier_arrive_expect_tx(full_bar, tx_bytes);
    } else {
        mbarrier_arrive(full_bar);
    }
}

__device__ __forceinline__ void run_producer_warp(TmaKvTile (&kv_wg)[kTmaStages],
                                                  std::uint64_t (&full_wg)[kTmaStages],
                                                  std::uint64_t (&empty_wg)[kTmaStages],
                                                  std::uint32_t (&vmask_wg)[kTmaStages],
                                                  const IndexerFullScanParams& p,
                                                  const std::int32_t* req_pages,
                                                  std::uint32_t page_shift,
                                                  std::uint32_t page_mask,
                                                  std::int64_t scale_plane_offset,
                                                  std::uint32_t chunk_rows,
                                                  std::uint32_t num_chunks,
                                                  std::uint32_t tile_begin,
                                                  std::uint32_t tile_end,
                                                  std::uint32_t vis,
                                                  int p_wg,
                                                  int lane) {
    int4 cached_pages = make_int4(-1, -1, -1, -1);
    for (std::uint32_t step = 0u;; ++step) {
        const std::uint32_t tile = tile_begin + step * kMathWgs + static_cast<std::uint32_t>(p_wg);
        if (tile >= tile_end) break;

        if ((step & 31u) == 0u) {
            const std::uint32_t lane_tile = tile + static_cast<std::uint32_t>(lane) * kMathWgs;
            cached_pages = prefetch_tile_pages(
                p, req_pages, page_shift, chunk_rows, num_chunks, lane_tile, tile_end, vis);
        }
        const int src_lane = static_cast<int>(step & 31u);
        int4 pages;
        pages.x = __shfl_sync(0xffffffffu, cached_pages.x, src_lane);
        pages.y = (num_chunks >= 2u) ? __shfl_sync(0xffffffffu, cached_pages.y, src_lane) : -1;
        pages.z = (num_chunks >= 4u) ? __shfl_sync(0xffffffffu, cached_pages.z, src_lane) : -1;
        pages.w = (num_chunks >= 4u) ? __shfl_sync(0xffffffffu, cached_pages.w, src_lane) : -1;

        if (lane == 0) {
            const std::uint32_t stage = step % kTmaStages;
            const std::uint32_t phase = (step / kTmaStages) & 1u;
            if (step >= kTmaStages) {
                mbarrier_wait_parity(&empty_wg[stage], phase ^ 1u);
            }
            producer_issue_tile_from_pages(
                kv_wg[stage], &full_wg[stage], &vmask_wg[stage],
                p, pages, page_mask, scale_plane_offset, chunk_rows, num_chunks, tile);
        }
    }
}

__device__ __forceinline__ void score_one_tile_r1(const TmaKvTile& src,
                                                  std::uint32_t vmask,
                                                  std::uint64_t* empty_bar,
                                                  const std::uint64_t (&q_desc)[4],
                                                  const FoldTable& fold,
                                                  const float (&w_reg)[8],
                                                  std::uint32_t tile,
                                                  std::uint32_t vis,
                                                  std::uint32_t chunk_shift,
                                                  int warp_in_wg,
                                                  std::uint32_t tok_in_blk,
                                                  int quad,
                                                  float& out_score0,
                                                  float& out_score1,
                                                  std::uint32_t& out_pos0,
                                                  std::uint32_t& out_pos1,
                                                  bool& out_valid0,
                                                  bool& out_valid1) {
    const std::uint32_t local0 = static_cast<std::uint32_t>(warp_in_wg * 16) + tok_in_blk;
    const std::uint32_t local1 = local0 + 8u;
    out_pos0 = tile * kTilePositions + local0;
    out_pos1 = out_pos0 + 8u;
    out_valid0 = (out_pos0 < vis) && (((vmask >> (local0 >> chunk_shift)) & 1u) != 0u);
    out_valid1 = (out_pos1 < vis) && (((vmask >> (local1 >> chunk_shift)) & 1u) != 0u);

    uint4 d0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 d1 = make_uint4(0u, 0u, 0u, 0u);
    std::uint32_t s0 = 0u;
    std::uint32_t s1 = 0u;
    if (out_valid0) {
        d0 = *reinterpret_cast<const uint4*>(src.data + local0 * kPackedBytesPerHead + quad * 16);
        s0 = src.scales[local0];
    }
    if (out_valid1) {
        d1 = *reinterpret_cast<const uint4*>(src.data + local1 * kPackedBytesPerHead + quad * 16);
        s1 = src.scales[local1];
    }

    // Release stage back to TMA producer immediately after generic LDS completes.
    fence_proxy_async_shared();
    mbarrier_arrive(empty_bar);

    const std::uint32_t e0 = max_scale_exp(s0);
    const std::uint32_t e1 = max_scale_exp(s1);
    const std::uint32_t diff0 = scale_diff_clamped(s0, e0, quad);
    const std::uint32_t diff1 = scale_diff_clamped(s1, e1, quad);
    const std::uint32_t l0 = fold.lo[diff0], h0 = fold.hi[diff0];
    const std::uint32_t l1 = fold.lo[diff1], h1 = fold.hi[diff1];

    std::uint32_t a[4][4];
    const std::uint32_t w0[4] = {d0.x, d0.y, d0.z, d0.w};
    const std::uint32_t w1[4] = {d1.x, d1.y, d1.z, d1.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint2 f0 = fold_group8(w0[j], l0, h0);
        const uint2 f1 = fold_group8(w1[j], l1, h1);
        a[j][0] = f0.x;
        a[j][1] = f1.x;
        a[j][2] = f0.y;
        a[j][3] = f1.y;
    }

    float acc[16];
    rs_issue_four_m64n32(acc, a, q_desc);
    wgmma_wait_group<0>();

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
    out_score0 = sanitize_indexer_score(p0 * ue8m0_to_float(e0));
    out_score1 = sanitize_indexer_score(p1 * ue8m0_to_float(e1));
}

// ============================================================================
// Kernel T1: Tier A — TMA 4-WG Paged Scorer writing FP32 logits directly
// grid = (T, key_splits), block = 544 (512 math + 32 producer)
// ============================================================================

struct TmaLogitsShared {
    alignas(1024) std::uint8_t q[kHeads * kHeadDim];  // 4 KB
    alignas(128) TmaKvTile kv[kMathWgs][kTmaStages];  // 51 KB
    std::uint64_t full[kMathWgs][kTmaStages];
    std::uint64_t empty[kMathWgs][kTmaStages];
    std::uint32_t vmask[kMathWgs][kTmaStages];
    float weights[kHeads];
    FoldTable fold;
};

template <bool IsSource>
__global__ void __launch_bounds__(kTmaCtaThreads, 1)
tma4wg_score_logits_r1_kernel(const __grid_constant__ IndexerFullScanParams p,
                              std::int32_t key_splits,
                              float* __restrict__ pos_scores_out,
                              std::int32_t pos_stride,
                              float* __restrict__ blk_scores_out,
                              std::int32_t blk_stride) {
    extern __shared__ std::uint8_t raw_shared[];
    auto& s = *reinterpret_cast<TmaLogitsShared*>(
        raw_shared + ((1024u - (smem_u32(raw_shared) & 1023u)) & 1023u));

    const int tid = threadIdx.x;
    const std::int32_t row = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t split = static_cast<std::int32_t>(blockIdx.y);
    if (row >= p.num_rows || split >= key_splits) return;

    const std::int32_t causal_limit = clamp_causal_limit(p.row_causal_limits[row], p.max_pages, p.rows_per_page);
    const std::int32_t req = p.row_requests[row];
    if (causal_limit <= kTopK || req < 0 || req >= p.num_reqs) return;

    const std::uint32_t vis = static_cast<std::uint32_t>(causal_limit);
    const std::uint32_t total_tiles = (vis + kTilePositions - 1u) / kTilePositions;
    const std::uint32_t per_split = (total_tiles + static_cast<std::uint32_t>(key_splits) - 1u) /
                                    static_cast<std::uint32_t>(key_splits);
    const std::uint32_t tile_begin = min(total_tiles, static_cast<std::uint32_t>(split) * per_split);
    const std::uint32_t tile_end = min(total_tiles, tile_begin + per_split);
    if (tile_begin >= tile_end) return;

    if (tid == 0) {
        s.fold = make_fold_table();
    }
    if (tid == kMathThreads) {
#pragma unroll
        for (int w = 0; w < kMathWgs; ++w) {
#pragma unroll
            for (int st = 0; st < kTmaStages; ++st) {
                mbarrier_init(&s.full[w][st], 1u);
                mbarrier_init(&s.empty[w][st], 128u);
            }
        }
        fence_barrier_init();
    }
    __syncthreads();

    if (tid < 128) {
        build_q_smem_row_tma(s.q, s.weights, s.fold, p, row, 0, tid);
        fence_proxy_async_shared();
    }
    __syncthreads();

    const std::uint32_t rpp = static_cast<std::uint32_t>(p.rows_per_page);
    const std::uint32_t page_shift = static_cast<std::uint32_t>(ctz_u32(rpp));
    const std::uint32_t page_mask = rpp - 1u;
    const std::int64_t scale_plane_offset = static_cast<std::int64_t>(rpp) * kPackedBytesPerHead;
    const std::uint32_t chunk_rows = (rpp < static_cast<std::uint32_t>(kTilePositions))
                                         ? rpp
                                         : static_cast<std::uint32_t>(kTilePositions);
    const std::uint32_t chunk_shift = static_cast<std::uint32_t>(ctz_u32(chunk_rows));
    const std::uint32_t num_chunks = static_cast<std::uint32_t>(kTilePositions) >> chunk_shift;

    const std::uint32_t split_tiles = tile_end - tile_begin;
    (void)split_tiles;

    if (tid >= kMathThreads) {
        warpgroup_reg_dealloc<32>();
        const int p_wg = (tid - kMathThreads) >> 5;
        const int lane = tid & 31;
        const std::int32_t* req_pages = resolve_page_table_row(
            p.page_table, p.page_table_row_stride, p.page_table_num_rows, p.req_slot_ids, p.num_reqs, req);
        run_producer_warp(s.kv[p_wg], s.full[p_wg], s.empty[p_wg], s.vmask[p_wg],
                          p, req_pages, page_shift, page_mask, scale_plane_offset,
                          chunk_rows, num_chunks, tile_begin, tile_end, vis, p_wg, lane);
        return;
    }

    warpgroup_reg_alloc<104>();
    const int wg = tid >> 7;
    const int t_in_wg = tid & 127;
    const int warp_in_wg = __shfl_sync(0xffffffffu, t_in_wg >> 5, 0);
    const int lane = tid & 31;
    const int quad = lane & 3;
    const std::uint32_t tok_in_blk = static_cast<std::uint32_t>(lane >> 2);

    std::uint64_t q_desc[4];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) q_desc[ks] = make_q_descriptor(s.q, ks);

    float w_reg[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        w_reg[2 * j] = s.weights[8 * j + 2 * quad];
        w_reg[2 * j + 1] = s.weights[8 * j + 2 * quad + 1];
    }

    float* row_pos_out = pos_scores_out + static_cast<std::int64_t>(row) * pos_stride;
    float* row_blk_out = IsSource ? (blk_scores_out + static_cast<std::int64_t>(row) * blk_stride) : nullptr;
    const std::uint32_t num_vis_blocks = (vis + kCandidateBlockSize - 1u) / kCandidateBlockSize;
    const bool need_blk = IsSource && (num_vis_blocks > static_cast<std::uint32_t>(p.max_cand_blocks));
    const std::uint32_t last_blk = (vis - 1u) >> 3;

    for (std::uint32_t step = 0u;; ++step) {
        const std::uint32_t tile = tile_begin + step * kMathWgs + static_cast<std::uint32_t>(wg);
        if (tile >= tile_end) break;

        const std::uint32_t stage = step % kTmaStages;
        const std::uint32_t phase = (step / kTmaStages) & 1u;
        mbarrier_wait_parity(&s.full[wg][stage], phase);

        float score0, score1;
        std::uint32_t pos0, pos1;
        bool valid0, valid1;
        score_one_tile_r1(s.kv[wg][stage], s.vmask[wg][stage], &s.empty[wg][stage],
                          q_desc, s.fold, w_reg, tile, vis, chunk_shift,
                          warp_in_wg, tok_in_blk, quad,
                          score0, score1, pos0, pos1, valid0, valid1);

        if (quad == 0 && pos0 < vis) {
            row_pos_out[pos0] = valid0 ? score0 : __uint_as_float(kInvalidScoreBits);
        } else if (quad == 1 && pos1 < vis) {
            row_pos_out[pos1] = valid1 ? score1 : __uint_as_float(kInvalidScoreBits);
        }

        if constexpr (IsSource) {
            if (need_blk) {
                float b0 = valid0 ? score0 : -INFINITY;
                float b1 = valid1 ? score1 : -INFINITY;
#pragma unroll
                for (int o = 4; o < 32; o *= 2) {
                    b0 = fmaxf(b0, __shfl_xor_sync(0xffffffffu, b0, o));
                    b1 = fmaxf(b1, __shfl_xor_sync(0xffffffffu, b1, o));
                }
                if (lane == 0) {
                    const std::uint32_t blk0 = pos0 >> 3;
                    if (blk0 < num_vis_blocks) {
                        row_blk_out[blk0] =
                            (b0 > -INFINITY) ? ((blk0 == last_blk) ? INFINITY : b0)
                                             : __uint_as_float(kInvalidScoreBits);
                    }
                } else if (lane == 1) {
                    const std::uint32_t blk1 = pos1 >> 3;
                    if (blk1 < num_vis_blocks) {
                        row_blk_out[blk1] =
                            (b1 > -INFINITY) ? ((blk1 == last_blk) ? INFINITY : b1)
                                             : __uint_as_float(kInvalidScoreBits);
                    }
                }
            }
        }
    }
}

// ============================================================================
// Kernel T1B: Fast Top-K Selector from contiguous FP32 scores [T, stride]
// grid = (T, IsSource ? 2 : 1), block = 1024
// ============================================================================

template <int MaxKeep, int CollectCap>
struct FastSelectShared {
    std::uint32_t warp_sums[32];
    union {
        std::uint32_t histogram[kSelHistBins];  // 16 KB
        std::uint32_t collect_keys[CollectCap]; // 16 or 32 KB
    };
    std::uint32_t collect_ids[CollectCap];      // 16 or 32 KB
    select::Scratch scratch;                    // 1 KB
    std::uint32_t merged[MaxKeep];              // 2 or 8 KB
    std::uint32_t sort_scratch[MaxKeep];        // 2 or 8 KB
    std::uint32_t merge_bin;
    std::uint32_t merge_above;
    std::uint32_t merge_cursor;
    std::uint32_t collect_cursor;
    std::uint32_t valid_count;
};

template <int MaxKeep, int CollectCap>
__device__ void run_fast_select_list(FastSelectShared<MaxKeep, CollectCap>& s,
                                     const float* __restrict__ scores,
                                     std::uint32_t n,
                                     std::uint32_t keep,
                                     std::int32_t* __restrict__ out_row,
                                     std::int32_t* __restrict__ packed_pos_row,
                                     std::int32_t* __restrict__ packed_cnt_out,
                                     int tid,
                                     int lane) {
    auto emit_bypass = [&](std::uint32_t cnt) {
        const std::uint32_t kept = min(cnt, keep);
        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < keep; i += kSelThreads) {
            const std::int32_t v = (i < kept) ? static_cast<std::int32_t>(i) : -1;
            out_row[i] = v;
            if (packed_pos_row != nullptr) {
                packed_pos_row[i] = (i < kept) ? static_cast<std::int32_t>(i) : 0;
            }
        }
        if (tid == 0 && packed_cnt_out != nullptr) {
            *packed_cnt_out = static_cast<std::int32_t>(kept);
        }
    };

    if (n <= keep) {
        emit_bypass(n);
        return;
    }

    if (tid == 0) {
        s.merge_cursor = 0u;
        s.collect_cursor = 0u;
        s.valid_count = 0u;
    }
    for (int i = tid; i < kSelHistBins; i += kSelThreads) s.histogram[i] = 0u;
    __syncthreads();

    auto sort_and_store = [&]() {
        __syncthreads();
        const std::uint32_t kept = min(s.merge_cursor, keep);
        if constexpr (MaxKeep > kTopK) {
            if (keep <= static_cast<std::uint32_t>(kTopK)) {
                select::cta_sort<kTopK>(s.merged, s.sort_scratch, kept, tid, kSelThreads, 0);
            } else {
                select::cta_sort<MaxKeep>(s.merged, s.sort_scratch, kept, tid, kSelThreads, 0);
            }
        } else {
            select::cta_sort<MaxKeep>(s.merged, s.sort_scratch, kept, tid, kSelThreads, 0);
        }
        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < keep; i += kSelThreads) {
            const std::int32_t v = (i < kept) ? static_cast<std::int32_t>(s.merged[i]) : -1;
            out_row[i] = v;
            if (packed_pos_row != nullptr) {
                packed_pos_row[i] = (i < kept) ? static_cast<std::int32_t>(s.merged[i]) : 0;
            }
        }
        if (tid == 0 && packed_cnt_out != nullptr) {
            *packed_cnt_out = static_cast<std::int32_t>(kept);
        }
    };

    constexpr int kCollectPerThread = CollectCap / kSelThreads;

    // Fast single-read register path for n <= 16384 (16 floats/thread = 4 float4 loads;
    // positions are recomputed from (tid, q, e) to keep register count well under 64).
    if (n <= kSelRegCap) {
        std::uint32_t r_key[kSelRegItems];
        std::uint32_t local_valid = 0u;
        const std::uint32_t n_vec = n >> 2;
        const float4* scores4 = reinterpret_cast<const float4*>(scores);

#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const std::uint32_t vi = static_cast<std::uint32_t>(tid + q * kSelThreads);
            float vals[4];
            if (vi < n_vec) {
                const float4 fv = __ldg(scores4 + vi);
                vals[0] = fv.x;
                vals[1] = fv.y;
                vals[2] = fv.z;
                vals[3] = fv.w;
            } else {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const std::uint32_t idx = (vi << 2) + static_cast<std::uint32_t>(e);
                    vals[e] = (idx < n) ? __ldg(scores + idx) : __uint_as_float(kInvalidScoreBits);
                }
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int slot = q * 4 + e;
                const std::uint32_t idx = (vi << 2) + static_cast<std::uint32_t>(e);
                if (idx < n && __float_as_uint(vals[e]) != kInvalidScoreBits) {
                    r_key[slot] = select::order_key(vals[e]);
                    atomicAdd(&s.histogram[coarse_fp16_bin(vals[e])], 1u);
                    ++local_valid;
                } else {
                    r_key[slot] = 0u;
                }
            }
        }
        auto reg_pos_of = [&](int j) -> std::uint32_t {
            const std::uint32_t vi = static_cast<std::uint32_t>(tid + (j >> 2) * kSelThreads);
            return (vi << 2) + static_cast<std::uint32_t>(j & 3);
        };
        // Warp-reduce valid count.
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            local_valid += __shfl_xor_sync(0xffffffffu, local_valid, o);
        }
        if (lane == 0 && local_valid > 0u) atomicAdd(&s.valid_count, local_valid);
        __syncthreads();

        const std::uint32_t total_valid = s.valid_count;
        if (total_valid <= keep) {
#pragma unroll
            for (int j = 0; j < kSelRegItems; ++j) {
                const bool want = (r_key[j] != 0u);
                const std::uint32_t mask = __ballot_sync(0xffffffffu, want);
                if (mask) {
                    const int leader = __ffs(mask) - 1;
                    std::uint32_t base = 0u;
                    if (lane == leader) base = atomicAdd(&s.merge_cursor, static_cast<std::uint32_t>(__popc(mask)));
                    base = __shfl_sync(0xffffffffu, base, leader);
                    if (want) {
                        const std::uint32_t o = base + __popc(mask & ((1u << lane) - 1u));
                        if (o < keep) s.merged[o] = reg_pos_of(j);
                    }
                }
            }
            sort_and_store();
            return;
        }

        find_bin_cta_1024(s.histogram, keep, tid, s.warp_sums, &s.merge_bin, &s.merge_above);
        __syncthreads();

        const std::uint32_t bin1 = s.merge_bin;
        const std::uint32_t above1 = s.merge_above;
        const std::uint32_t in_bin1 = s.histogram[bin1];
        __syncthreads();

        if (above1 + in_bin1 <= CollectCap) {
#pragma unroll
            for (int j = 0; j < kSelRegItems; ++j) {
                const bool want = (r_key[j] != 0u) &&
                                  (coarse_fp16_bin(select::key_score(r_key[j])) >= bin1);
                const std::uint32_t mask = __ballot_sync(0xffffffffu, want);
                if (mask) {
                    const int leader = __ffs(mask) - 1;
                    std::uint32_t base = 0u;
                    if (lane == leader) base = atomicAdd(&s.collect_cursor, static_cast<std::uint32_t>(__popc(mask)));
                    base = __shfl_sync(0xffffffffu, base, leader);
                    if (want) {
                        const std::uint32_t o = base + __popc(mask & ((1u << lane) - 1u));
                        if (o < CollectCap) {
                            s.collect_keys[o] = r_key[j];
                            s.collect_ids[o] = reg_pos_of(j);
                        }
                    }
                }
            }
            __syncthreads();
            const std::uint32_t collected = s.collect_cursor;
            std::uint32_t c_key[kCollectPerThread];
            std::uint32_t c_id[kCollectPerThread];
#pragma unroll
            for (int j = 0; j < kCollectPerThread; ++j) {
                const std::uint32_t idx = static_cast<std::uint32_t>(tid + j * kSelThreads);
                if (idx < collected) {
                    c_key[j] = s.collect_keys[idx];
                    c_id[j] = s.collect_ids[idx];
                } else {
                    c_key[j] = 0u;
                    c_id[j] = 0u;
                }
            }
            select::Threshold th{0u, 0xffffffffu};
            if (collected > keep) {
                th = select::register_threshold<kCollectPerThread>(
                    c_key, c_id, keep, s.scratch, tid, kSelThreads, 0);
            }
            __syncthreads();
#pragma unroll
            for (int j = 0; j < kCollectPerThread; ++j) {
                const bool want = c_key[j] != 0u && (collected <= keep || select::kept(c_key[j], c_id[j], th));
                const std::uint32_t mask = __ballot_sync(0xffffffffu, want);
                if (mask) {
                    const int leader = __ffs(mask) - 1;
                    std::uint32_t base = 0u;
                    if (lane == leader) base = atomicAdd(&s.merge_cursor, static_cast<std::uint32_t>(__popc(mask)));
                    base = __shfl_sync(0xffffffffu, base, leader);
                    if (want) {
                        const std::uint32_t o = base + __popc(mask & ((1u << lane) - 1u));
                        if (o < keep) s.merged[o] = c_id[j];
                    }
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < kSelRegItems; ++j) {
                bool strict_above = false;
                if (r_key[j] != 0u) {
                    const std::uint32_t b = coarse_fp16_bin(select::key_score(r_key[j]));
                    if (b > bin1) {
                        strict_above = true;
                        r_key[j] = 0u;
                    } else if (b < bin1) {
                        r_key[j] = 0u;
                    }
                }
                const std::uint32_t mask = __ballot_sync(0xffffffffu, strict_above);
                if (mask) {
                    const int leader = __ffs(mask) - 1;
                    std::uint32_t base = 0u;
                    if (lane == leader) base = atomicAdd(&s.merge_cursor, static_cast<std::uint32_t>(__popc(mask)));
                    base = __shfl_sync(0xffffffffu, base, leader);
                    if (strict_above) {
                        const std::uint32_t o = base + __popc(mask & ((1u << lane) - 1u));
                        if (o < keep) s.merged[o] = reg_pos_of(j);
                    }
                }
            }
            __syncthreads();
            const std::uint32_t rem = keep - min(s.merge_cursor, keep);
            if (rem > 0u) {
                auto key_at = [&](std::uint32_t idx) -> std::uint32_t {
                    const float v = __ldg(scores + idx);
                    if (__float_as_uint(v) == kInvalidScoreBits) return 0u;
                    return (coarse_fp16_bin(v) == bin1) ? select::order_key(v) : 0u;
                };
                auto pos_at = [&](std::uint32_t idx) { return idx; };
                const select::Threshold th =
                    select::radix_threshold(n, rem, key_at, pos_at, s.scratch, tid, kSelThreads, 0);
                __syncthreads();
#pragma unroll
                for (int j = 0; j < kSelRegItems; ++j) {
                    const std::uint32_t pos = reg_pos_of(j);
                    const bool want = r_key[j] != 0u && select::kept(r_key[j], pos, th);
                    const std::uint32_t mask = __ballot_sync(0xffffffffu, want);
                    if (mask) {
                        const int leader = __ffs(mask) - 1;
                        std::uint32_t base = 0u;
                        if (lane == leader) base = atomicAdd(&s.merge_cursor, static_cast<std::uint32_t>(__popc(mask)));
                        base = __shfl_sync(0xffffffffu, base, leader);
                        if (want) {
                            const std::uint32_t o = base + __popc(mask & ((1u << lane) - 1u));
                            if (o < keep) s.merged[o] = pos;
                        }
                    }
                }
            }
        }
        sort_and_store();
        return;
    }

    // Streaming float4 path for n > 16384.
    const std::uint32_t n_vec = n >> 2;
    const float4* scores4 = reinterpret_cast<const float4*>(scores);
    std::uint32_t local_valid = 0u;

    for (std::uint32_t vi = static_cast<std::uint32_t>(tid); vi < n_vec; vi += kSelThreads) {
        const float4 fv = __ldg(scores4 + vi);
        const float vals[4] = {fv.x, fv.y, fv.z, fv.w};
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            if (__float_as_uint(vals[e]) != kInvalidScoreBits) {
                atomicAdd(&s.histogram[coarse_fp16_bin(vals[e])], 1u);
                ++local_valid;
            }
        }
    }
    const std::uint32_t tail_base = n_vec << 2;
    if (tail_base + static_cast<std::uint32_t>(tid) < n) {
        const float v = __ldg(scores + tail_base + static_cast<std::uint32_t>(tid));
        if (__float_as_uint(v) != kInvalidScoreBits) {
            atomicAdd(&s.histogram[coarse_fp16_bin(v)], 1u);
            ++local_valid;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        local_valid += __shfl_xor_sync(0xffffffffu, local_valid, o);
    }
    if (lane == 0 && local_valid > 0u) atomicAdd(&s.valid_count, local_valid);
    __syncthreads();

    const std::uint32_t total_valid = s.valid_count;
    if (total_valid == 0u) {
        emit_bypass(0u);
        return;
    }
    if (total_valid <= keep) {
        const std::uint32_t padded_n = (n + kSelThreads - 1u) / kSelThreads * kSelThreads;
        for (std::uint32_t idx = static_cast<std::uint32_t>(tid); idx < padded_n; idx += kSelThreads) {
            const bool want = (idx < n) && (__float_as_uint(__ldg(scores + idx)) != kInvalidScoreBits);
            const std::uint32_t mask = __ballot_sync(0xffffffffu, want);
            if (mask) {
                const int leader = __ffs(mask) - 1;
                std::uint32_t base = 0u;
                if (lane == leader) base = atomicAdd(&s.merge_cursor, static_cast<std::uint32_t>(__popc(mask)));
                base = __shfl_sync(0xffffffffu, base, leader);
                if (want) {
                    const std::uint32_t o = base + __popc(mask & ((1u << lane) - 1u));
                    if (o < keep) s.merged[o] = idx;
                }
            }
        }
        sort_and_store();
        return;
    }

    find_bin_cta_1024(s.histogram, keep, tid, s.warp_sums, &s.merge_bin, &s.merge_above);
    __syncthreads();

    const std::uint32_t bin1 = s.merge_bin;
    const std::uint32_t above1 = s.merge_above;
    const std::uint32_t in_bin1 = s.histogram[bin1];
    __syncthreads();

    if (above1 + in_bin1 <= CollectCap) {
        const std::uint32_t padded_v = (n_vec + kSelThreads - 1u) / kSelThreads * kSelThreads;
        for (std::uint32_t vi = static_cast<std::uint32_t>(tid); vi < padded_v; vi += kSelThreads) {
            float vals[4] = {
                __uint_as_float(kInvalidScoreBits),
                __uint_as_float(kInvalidScoreBits),
                __uint_as_float(kInvalidScoreBits),
                __uint_as_float(kInvalidScoreBits),
            };
            if (vi < n_vec) {
                const float4 fv = __ldg(scores4 + vi);
                vals[0] = fv.x;
                vals[1] = fv.y;
                vals[2] = fv.z;
                vals[3] = fv.w;
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const bool want = (vi < n_vec) &&
                                  (__float_as_uint(vals[e]) != kInvalidScoreBits) &&
                                  (coarse_fp16_bin(vals[e]) >= bin1);
                const std::uint32_t mask = __ballot_sync(0xffffffffu, want);
                if (mask) {
                    const int leader = __ffs(mask) - 1;
                    std::uint32_t base = 0u;
                    if (lane == leader) base = atomicAdd(&s.collect_cursor, static_cast<std::uint32_t>(__popc(mask)));
                    base = __shfl_sync(0xffffffffu, base, leader);
                    if (want) {
                        const std::uint32_t o = base + __popc(mask & ((1u << lane) - 1u));
                        if (o < CollectCap) {
                            s.collect_keys[o] = select::order_key(vals[e]);
                            s.collect_ids[o] = (vi << 2) + static_cast<std::uint32_t>(e);
                        }
                    }
                }
            }
        }
        if (tail_base < n) {
            const std::uint32_t idx = tail_base + static_cast<std::uint32_t>(tid);
            float v = (idx < n) ? __ldg(scores + idx) : __uint_as_float(kInvalidScoreBits);
            const bool want = (idx < n) && (__float_as_uint(v) != kInvalidScoreBits) &&
                              (coarse_fp16_bin(v) >= bin1);
            const std::uint32_t mask = __ballot_sync(0xffffffffu, want);
            if (mask) {
                const int leader = __ffs(mask) - 1;
                std::uint32_t base = 0u;
                if (lane == leader) base = atomicAdd(&s.collect_cursor, static_cast<std::uint32_t>(__popc(mask)));
                base = __shfl_sync(0xffffffffu, base, leader);
                if (want) {
                    const std::uint32_t o = base + __popc(mask & ((1u << lane) - 1u));
                    if (o < CollectCap) {
                        s.collect_keys[o] = select::order_key(v);
                        s.collect_ids[o] = idx;
                    }
                }
            }
        }
        __syncthreads();
        const std::uint32_t collected = s.collect_cursor;
        std::uint32_t c_key[kCollectPerThread];
        std::uint32_t c_id[kCollectPerThread];
#pragma unroll
        for (int j = 0; j < kCollectPerThread; ++j) {
            const std::uint32_t idx = static_cast<std::uint32_t>(tid + j * kSelThreads);
            if (idx < collected) {
                c_key[j] = s.collect_keys[idx];
                c_id[j] = s.collect_ids[idx];
            } else {
                c_key[j] = 0u;
                c_id[j] = 0u;
            }
        }
        select::Threshold th{0u, 0xffffffffu};
        if (collected > keep) {
            th = select::register_threshold<kCollectPerThread>(
                c_key, c_id, keep, s.scratch, tid, kSelThreads, 0);
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < kCollectPerThread; ++j) {
            const bool want = c_key[j] != 0u && (collected <= keep || select::kept(c_key[j], c_id[j], th));
            const std::uint32_t mask = __ballot_sync(0xffffffffu, want);
            if (mask) {
                const int leader = __ffs(mask) - 1;
                std::uint32_t base = 0u;
                if (lane == leader) base = atomicAdd(&s.merge_cursor, static_cast<std::uint32_t>(__popc(mask)));
                base = __shfl_sync(0xffffffffu, base, leader);
                if (want) {
                    const std::uint32_t o = base + __popc(mask & ((1u << lane) - 1u));
                    if (o < keep) s.merged[o] = c_id[j];
                }
            }
        }
    } else {
        auto key_at = [&](std::uint32_t i) {
            const float v = __ldg(scores + i);
            return (__float_as_uint(v) == kInvalidScoreBits) ? 0u : select::order_key(v);
        };
        auto pos_at = [&](std::uint32_t i) { return i; };
        const select::Threshold th =
            select::radix_threshold(n, keep, key_at, pos_at, s.scratch, tid, kSelThreads, 0);
        __syncthreads();
        const std::uint32_t padded_n = (n + kSelThreads - 1u) / kSelThreads * kSelThreads;
        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < padded_n; i += kSelThreads) {
            bool want = false;
            if (i < n) {
                const float v = __ldg(scores + i);
                if (__float_as_uint(v) != kInvalidScoreBits) {
                    want = select::kept(select::order_key(v), i, th);
                }
            }
            const std::uint32_t mask = __ballot_sync(0xffffffffu, want);
            if (mask) {
                const int leader = __ffs(mask) - 1;
                std::uint32_t base = 0u;
                if (lane == leader) base = atomicAdd(&s.merge_cursor, static_cast<std::uint32_t>(__popc(mask)));
                base = __shfl_sync(0xffffffffu, base, leader);
                if (want) {
                    const std::uint32_t o = base + __popc(mask & ((1u << lane) - 1u));
                    if (o < keep) s.merged[o] = i;
                }
            }
        }
    }
    sort_and_store();
}

template <bool IsSource>
__global__ void __launch_bounds__(kSelThreads, 1)
fast_select_topk_from_scores_kernel(const __grid_constant__ IndexerFullScanParams p,
                                    const float* __restrict__ pos_scores,
                                    std::int32_t pos_stride,
                                    const float* __restrict__ blk_scores,
                                    std::int32_t blk_stride) {
    constexpr int kMaxKeep = IsSource ? kMaxCandidateBlocks : kTopK;
    constexpr int kCollectCap = IsSource ? 8192 : 4096;
    using Shared = FastSelectShared<kMaxKeep, kCollectCap>;

    extern __shared__ std::uint8_t raw_shared[];
    auto& s = *reinterpret_cast<Shared*>(
        raw_shared + ((16u - (smem_u32(raw_shared) & 15u)) & 15u));

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const std::int32_t row = static_cast<std::int32_t>(blockIdx.x);
    if (row >= p.num_rows) return;

    const std::int32_t causal_limit = clamp_causal_limit(p.row_causal_limits[row], p.max_pages, p.rows_per_page);
    const std::int32_t req = p.row_requests[row];
    const bool valid_row = (causal_limit > 0 && req >= 0 && req < p.num_reqs);
    const std::uint32_t vis = valid_row ? static_cast<std::uint32_t>(causal_limit) : 0u;

    if constexpr (IsSource) {
        if (blockIdx.y == 1) {
            const std::uint32_t num_vis_blocks = (vis + kCandidateBlockSize - 1u) / kCandidateBlockSize;
            const std::uint32_t max_cand = static_cast<std::uint32_t>(p.max_cand_blocks);
            std::int32_t* blk_out = p.candidate_blocks_out + static_cast<std::int64_t>(row) * p.cand_row_stride;
            if (!valid_row || vis <= static_cast<std::uint32_t>(kTopK) || num_vis_blocks <= max_cand) {
                const std::uint32_t kept = min(num_vis_blocks, max_cand);
                for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < max_cand; i += kSelThreads) {
                    blk_out[i] = (i < kept) ? static_cast<std::int32_t>(i) : -1;
                }
                return;
            }
            run_fast_select_list<kMaxKeep, kCollectCap>(
                s,
                blk_scores + static_cast<std::int64_t>(row) * blk_stride,
                num_vis_blocks,
                max_cand,
                blk_out,
                nullptr,
                nullptr,
                tid,
                lane);
            return;
        }
    }

    std::int32_t* pos_out = p.topk_indices_out + static_cast<std::int64_t>(row) * p.topk_row_stride;
    std::int32_t* packed_pos = (p.topk_positions_out != nullptr)
                                   ? (p.topk_positions_out + static_cast<std::int64_t>(row) * p.topk_pos_row_stride)
                                   : nullptr;
    std::int32_t* packed_cnt = (p.topk_counts_out != nullptr) ? (p.topk_counts_out + row) : nullptr;

    if (!valid_row || vis <= static_cast<std::uint32_t>(kTopK)) {
        const std::uint32_t kept = min(vis, static_cast<std::uint32_t>(kTopK));
        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < kTopK; i += kSelThreads) {
            pos_out[i] = (i < kept) ? static_cast<std::int32_t>(i) : -1;
            if (packed_pos != nullptr) packed_pos[i] = (i < kept) ? static_cast<std::int32_t>(i) : 0;
        }
        if (tid == 0 && packed_cnt != nullptr) *packed_cnt = static_cast<std::int32_t>(kept);
        return;
    }

    run_fast_select_list<kMaxKeep, kCollectCap>(
        s,
        pos_scores + static_cast<std::int64_t>(row) * pos_stride,
        vis,
        kTopK,
        pos_out,
        packed_pos,
        packed_cnt,
        tid,
        lane);
}

// ============================================================================
// Kernel T2: Tier B — O(1)-workspace TMA 4-WG Streaming On-Chip Top-K
// Supports splits == 1 (direct sorted output, 0 workspace) and splits > 1.
// 512 math threads compact PosCap=2048 (4 items/thr) & BlkCap=3072 (6 items/thr)
// keeping registers <= 104 even for Layer 20 (IsSource=true).
// ============================================================================

template <bool IsSource>
struct TmaStreamShared {
    static constexpr int kPosCap = 4096;
    static constexpr int kBlkCap = 4096;

    alignas(1024) std::uint8_t q[kHeads * kHeadDim];  // 4 KB
    union {
        alignas(128) TmaKvTile kv[kMathWgs][kTmaStages];  // 51 KB (scoring phase)
        struct {
            select::Fast256Scratch fs;                    // 6.4 KB (zero extra SMEM!)
            std::uint32_t key_min;
            std::uint32_t key_max_fin;
            std::uint32_t key_max_all;
            std::uint32_t key_min_gt0;
            std::uint32_t cnt_gt0;
            std::uint32_t cnt_eq0;
            std::uint32_t merged[IsSource ? kMaxCandidateBlocks : kTopK];
            std::uint32_t sort_scratch[IsSource ? kMaxCandidateBlocks : kTopK];
        } final_sort;
        tp_dev::MergeSharedPosCompact tp;                 // ~13.5 KB (last-CTA fused TP merge!)
    };
    int is_last;
    std::uint64_t full[kMathWgs][kTmaStages];
    std::uint64_t empty[kMathWgs][kTmaStages];
    std::uint32_t vmask[kMathWgs][kTmaStages];
    float weights[kHeads];
    FoldTable fold;

    float pos_scores[kPosCap];
    std::uint32_t pos_ids[kPosCap];
    std::uint32_t pos_count;
    select::Threshold pos_th;

    float blk_scores[IsSource ? kBlkCap : 1];
    std::uint32_t blk_ids[IsSource ? kBlkCap : 1];
    std::uint32_t blk_count;
    select::Threshold blk_th;

    select::Scratch scratch;
    std::uint32_t out_cursor;
    std::uint32_t blk_out_cursor;
};

template <int Capacity, int SortCap>
__device__ void finalize_512_to_out(const float* scores,
                                    const std::uint32_t* ids,
                                    std::uint32_t total,
                                    std::uint32_t keep,
                                    std::int32_t* out_row,
                                    std::int32_t* packed_pos_row,
                                    std::int32_t* packed_cnt_out,
                                    std::uint32_t* merged_s,
                                    std::uint32_t* sort_scratch_s,
                                    select::Scratch& scratch,
                                    std::uint32_t* cursor,
                                    int tid,
                                    int lane) {
    constexpr int kPerThread = Capacity / kMathThreads;
    static_assert(Capacity % kMathThreads == 0);

    std::uint32_t key[kPerThread];
    std::uint32_t id[kPerThread];
#pragma unroll
    for (int j = 0; j < kPerThread; ++j) {
        const std::uint32_t idx = static_cast<std::uint32_t>(tid + j * kMathThreads);
        key[j] = 0u;
        id[j] = 0u;
        if (idx < total) {
            key[j] = select::order_key(scores[idx]);
            id[j] = ids[idx];
        }
    }

    select::Threshold th{0u, 0xffffffffu};
    if (total > keep) {
        th = select::register_threshold<kPerThread>(key, id, keep, scratch, tid, kMathThreads, kMathBarrierId);
    }
    if (tid == 0) *cursor = 0u;
    select::named_barrier(kMathBarrierId, kMathThreads);

#pragma unroll
    for (int j = 0; j < kPerThread; ++j) {
        const bool want = key[j] != 0u && (total <= keep || select::kept(key[j], id[j], th));
        const std::uint32_t mask = __ballot_sync(0xffffffffu, want);
        if (mask) {
            const int leader = __ffs(mask) - 1;
            std::uint32_t base = 0u;
            if (lane == leader) base = atomicAdd(cursor, static_cast<std::uint32_t>(__popc(mask)));
            base = __shfl_sync(0xffffffffu, base, leader);
            if (want) {
                const std::uint32_t o = base + __popc(mask & ((1u << lane) - 1u));
                if (o < keep) merged_s[o] = id[j];
            }
        }
    }
    select::named_barrier(kMathBarrierId, kMathThreads);

    const std::uint32_t kept = min(*cursor, keep);
    select::cta_sort<SortCap>(merged_s, sort_scratch_s, kept, tid, kMathThreads, kMathBarrierId);
    for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < keep; i += kMathThreads) {
        out_row[i] = (i < kept) ? static_cast<std::int32_t>(merged_s[i]) : -1;
        if (packed_pos_row != nullptr) {
            packed_pos_row[i] = (i < kept) ? static_cast<std::int32_t>(merged_s[i]) : 0;
        }
    }
    if (tid == 0 && packed_cnt_out != nullptr) {
        *packed_cnt_out = static_cast<std::int32_t>(kept);
    }
    select::named_barrier(kMathBarrierId, kMathThreads);
}

template <int Capacity, typename FinalSortT>
__device__ void finalize_512_to_split(const float* scores,
                                      const std::uint32_t* ids,
                                      std::uint32_t n,
                                      std::uint32_t keep,
                                      select::Entry* slot_entries,
                                      std::uint32_t* slot_count_out,
                                      FinalSortT& final_sort,
                                      int tid,
                                      int lane) {
    static_assert(Capacity % kMathThreads == 0);

    if (n <= keep) {
#pragma unroll 1
        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < n; i += kMathThreads) {
            slot_entries[i] = select::Entry{scores[i], ids[i]};
        }
        if (tid == 0) *slot_count_out = n;
        select::named_barrier(kMathBarrierId, kMathThreads);
        return;
    }

    auto run_sel = [&]<int kPer>() {
        if (tid == 0) {
            final_sort.key_min = 0xffffffffu;
            final_sort.key_max_fin = 0u;
            final_sort.key_max_all = 0u;
            final_sort.key_min_gt0 = 0xffffffffu;
            final_sort.cnt_gt0 = 0u;
            final_sort.cnt_eq0 = 0u;
        }
        final_sort.fs.hist[tid] = 0u;
        final_sort.fs.hist[tid + 512] = 0u;

        std::uint32_t key[kPer];
        std::uint32_t id[kPer];
        std::uint32_t lo = 0xffffffffu, hi_fin = 0u, hi_all = 0u, lo_gt0 = 0xffffffffu;
        std::uint32_t c_gt0 = 0u, c_eq0 = 0u;
#pragma unroll
        for (int j = 0; j < kPer; ++j) {
            const std::uint32_t idx = static_cast<std::uint32_t>(tid + j * kMathThreads);
            key[j] = 0u;
            id[j] = 0u;
            if (idx < n) {
                const std::uint32_t k = select::order_key(scores[idx]);
                key[j] = k;
                id[j] = ids[idx];
                lo = min(lo, k);
                hi_all = max(hi_all, k);
                if (k < 0xff800000u) hi_fin = max(hi_fin, k);
                if (k > 0x80000000u) { lo_gt0 = min(lo_gt0, k); ++c_gt0; }
                else if (k == 0x80000000u) { ++c_eq0; }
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
        select::named_barrier(kMathBarrierId, kMathThreads);
        if (lane == 0) {
            atomicMin(&final_sort.key_min, lo);
            atomicMax(&final_sort.key_max_fin, hi_fin);
            atomicMax(&final_sort.key_max_all, hi_all);
            atomicMin(&final_sort.key_min_gt0, lo_gt0);
            atomicAdd(&final_sort.cnt_gt0, c_gt0);
            atomicAdd(&final_sort.cnt_eq0, c_eq0);
        }
        select::named_barrier(kMathBarrierId, kMathThreads);

        const std::uint32_t kept = select::select_fast256_reg_t<kMathThreads, kPer, kMathBarrierId>(
            key, id, keep,
            final_sort.key_min, final_sort.key_max_fin, final_sort.key_max_all,
            final_sort.key_min_gt0, final_sort.cnt_gt0,
            final_sort.fs, nullptr, slot_entries, tid, true, final_sort.cnt_eq0);
        if (tid == 0) *slot_count_out = kept;
        select::named_barrier(kMathBarrierId, kMathThreads);
    };

    if (n <= 1024u) {
        run_sel.template operator()<2>();
    } else if (n <= 2048u) {
        run_sel.template operator()<4>();
    } else {
        run_sel.template operator()<Capacity / kMathThreads>();
    }
}

template <bool IsSource, bool SingleSplit>
__global__ void __launch_bounds__(kTmaCtaThreads, 1)
tma4wg_stream_r1_kernel(const __grid_constant__ IndexerFullScanParams p,
                        std::int32_t splits,
                        std::int32_t pos_slot_stride,
                        select::Entry* pos_entries,
                        std::uint32_t* pos_counts,
                        std::int32_t blk_slot_stride,
                        select::Entry* blk_entries,
                        std::uint32_t* blk_counts) {
    using Shared = TmaStreamShared<IsSource>;
    constexpr int kPosCap = Shared::kPosCap;  // 4096
    constexpr int kBlkCap = Shared::kBlkCap;  // 4096
    constexpr int kCheckSteps = 12;           // 12 steps * 4 WGs * 64 = 3072 pos max added
    constexpr int kPosCompactTrigger = kPosCap - kCheckSteps * kMathWgs * kTilePositions;  // 1024
    constexpr int kPosCompactTarget = kTopK + 64;
    constexpr int kBlkCompactTrigger = kBlkCap - kCheckSteps * kMathWgs * kBlocksPerTile;  // 3712

    extern __shared__ std::uint8_t raw_shared[];
    auto& s = *reinterpret_cast<Shared*>(
        raw_shared + ((1024u - (smem_u32(raw_shared) & 1023u)) & 1023u));

    const int tid = threadIdx.x;
    const std::int32_t row = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t split = SingleSplit ? 0 : static_cast<std::int32_t>(blockIdx.y);
    if (row >= p.num_rows || (!SingleSplit && split >= splits)) return;

    const std::size_t slot_idx = SingleSplit
                                     ? 0u
                                     : (static_cast<std::size_t>(row) * static_cast<std::size_t>(splits) +
                                        static_cast<std::size_t>(split));
    select::Entry* row_pos_entries =
        SingleSplit ? nullptr : (pos_entries + slot_idx * static_cast<std::size_t>(pos_slot_stride));
    select::Entry* row_blk_entries =
        (SingleSplit || !IsSource) ? nullptr
                                   : (blk_entries + slot_idx * static_cast<std::size_t>(blk_slot_stride));
    const std::uint32_t max_cand = IsSource ? static_cast<std::uint32_t>(p.max_cand_blocks) : 0u;

    const std::int32_t causal_limit = clamp_causal_limit(p.row_causal_limits[row], p.max_pages, p.rows_per_page);
    const std::int32_t req = p.row_requests[row];

    std::int32_t* pos_out = p.topk_indices_out + static_cast<std::int64_t>(row) * p.topk_row_stride;
    std::int32_t* packed_pos = (p.topk_positions_out != nullptr)
                                   ? (p.topk_positions_out + static_cast<std::int64_t>(row) * p.topk_pos_row_stride)
                                   : nullptr;
    std::int32_t* packed_cnt = (p.topk_counts_out != nullptr) ? (p.topk_counts_out + row) : nullptr;
    std::int32_t* blk_out =
        IsSource ? (p.candidate_blocks_out + static_cast<std::int64_t>(row) * p.cand_row_stride) : nullptr;

    if (causal_limit <= 0 || req < 0 || req >= p.num_reqs) {
        if constexpr (SingleSplit) {
            if (tid < kMathThreads) {
                for (int i = tid; i < kTopK; i += kMathThreads) {
                    pos_out[i] = -1;
                    if (packed_pos != nullptr) packed_pos[i] = 0;
                }
                if (tid == 0 && packed_cnt != nullptr) *packed_cnt = 0;
                if constexpr (IsSource) {
                    for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < max_cand; i += kMathThreads) {
                        blk_out[i] = -1;
                    }
                }
            }
        } else {
            if (tid == 0) {
                const bool emit_bypass = (split == 0) && (p.shard_count <= 1 || p.shard_rank == 0);
                pos_counts[slot_idx] = emit_bypass ? (kBypassFlag | 0u) : 0u;
                if constexpr (IsSource) blk_counts[slot_idx] = emit_bypass ? (kBypassFlag | 0u) : 0u;
            }
        }
        return;
    }

    const std::uint32_t vis = static_cast<std::uint32_t>(causal_limit);
    const std::uint32_t num_vis_blocks = (vis + kCandidateBlockSize - 1u) / kCandidateBlockSize;

    if (vis <= static_cast<std::uint32_t>(kTopK)) {
        if constexpr (SingleSplit) {
            if (tid < kMathThreads) {
                for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < kTopK; i += kMathThreads) {
                    pos_out[i] = (i < vis) ? static_cast<std::int32_t>(i) : -1;
                    if (packed_pos != nullptr) packed_pos[i] = (i < vis) ? static_cast<std::int32_t>(i) : 0;
                }
                if (tid == 0 && packed_cnt != nullptr) *packed_cnt = static_cast<std::int32_t>(vis);
                if constexpr (IsSource) {
                    for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < max_cand; i += kMathThreads) {
                        blk_out[i] = (i < num_vis_blocks) ? static_cast<std::int32_t>(i) : -1;
                    }
                }
            }
        } else {
            if (tid == 0) {
                const bool emit_bypass = (split == 0) && (p.shard_count <= 1 || p.shard_rank == 0);
                pos_counts[slot_idx] = emit_bypass ? (kBypassFlag | vis) : 0u;
                if constexpr (IsSource) blk_counts[slot_idx] = emit_bypass ? (kBypassFlag | num_vis_blocks) : 0u;
            }
        }
        return;
    }

    const bool need_blk_sel = IsSource && (num_vis_blocks > max_cand);
    if constexpr (!SingleSplit && IsSource) {
        if (!need_blk_sel && tid == 0) {
            const bool emit_bypass = (split == 0) && (p.shard_count <= 1 || p.shard_rank == 0);
            blk_counts[slot_idx] = emit_bypass ? (kBypassFlag | num_vis_blocks) : 0u;
        }
    }

    const std::uint32_t total_tiles = (vis + kTilePositions - 1u) / kTilePositions;
    const std::uint32_t shard_count = static_cast<std::uint32_t>(p.shard_count > 1 ? p.shard_count : 1);
    const std::uint32_t shard_rank = static_cast<std::uint32_t>(p.shard_count > 1 ? p.shard_rank : 0);
    const std::uint32_t tiles_per_shard = (total_tiles + shard_count - 1u) / shard_count;
    const std::uint32_t shard_begin = min(total_tiles, shard_rank * tiles_per_shard);
    const std::uint32_t shard_end = min(total_tiles, shard_begin + tiles_per_shard);
    const std::uint32_t shard_tiles = shard_end - shard_begin;
    const std::uint32_t per_split = SingleSplit
                                        ? shard_tiles
                                        : ((shard_tiles + static_cast<std::uint32_t>(splits) - 1u) /
                                           static_cast<std::uint32_t>(splits));
    const std::uint32_t tile_begin =
        SingleSplit ? shard_begin : min(shard_end, shard_begin + static_cast<std::uint32_t>(split) * per_split);
    const std::uint32_t tile_end =
        SingleSplit ? shard_end : min(shard_end, tile_begin + per_split);
    if (tile_begin >= tile_end) {
        if constexpr (!SingleSplit) {
            if (tid == 0) {
                pos_counts[slot_idx] = 0u;
                if constexpr (IsSource) {
                    if (need_blk_sel) blk_counts[slot_idx] = 0u;
                }
            }
        }
        return;
    }

    const std::uint32_t split_tiles = tile_end - tile_begin;
    const bool pos_direct = (!SingleSplit) &&
                            (split_tiles * kTilePositions <= static_cast<std::uint32_t>(pos_slot_stride));
    const bool blk_direct = (!SingleSplit) && IsSource && need_blk_sel &&
                            (split_tiles * kBlocksPerTile <= static_cast<std::uint32_t>(blk_slot_stride));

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
    if (tid == kMathThreads) {
#pragma unroll
        for (int w = 0; w < kMathWgs; ++w) {
#pragma unroll
            for (int st = 0; st < kTmaStages; ++st) {
                mbarrier_init(&s.full[w][st], 1u);
                mbarrier_init(&s.empty[w][st], 128u);
            }
        }
        fence_barrier_init();
    }
    __syncthreads();

    if (tid < 128) {
        build_q_smem_row_tma(s.q, s.weights, s.fold, p, row, 0, tid);
        fence_proxy_async_shared();
    }
    __syncthreads();

    const std::uint32_t rpp = static_cast<std::uint32_t>(p.rows_per_page);
    const std::uint32_t page_shift = static_cast<std::uint32_t>(ctz_u32(rpp));
    const std::uint32_t page_mask = rpp - 1u;
    const std::int64_t scale_plane_offset = static_cast<std::int64_t>(rpp) * kPackedBytesPerHead;
    const std::uint32_t chunk_rows = (rpp < static_cast<std::uint32_t>(kTilePositions))
                                         ? rpp
                                         : static_cast<std::uint32_t>(kTilePositions);
    const std::uint32_t chunk_shift = static_cast<std::uint32_t>(ctz_u32(chunk_rows));
    const std::uint32_t num_chunks = static_cast<std::uint32_t>(kTilePositions) >> chunk_shift;
    const std::uint32_t num_steps = (split_tiles + kMathWgs - 1u) / kMathWgs;

    if (tid >= kMathThreads) {
        warpgroup_reg_dealloc<32>();
        const int p_wg = (tid - kMathThreads) >> 5;
        const int lane = tid & 31;
        const std::int32_t* req_pages = resolve_page_table_row(
            p.page_table, p.page_table_row_stride, p.page_table_num_rows, p.req_slot_ids, p.num_reqs, req);
        run_producer_warp(s.kv[p_wg], s.full[p_wg], s.empty[p_wg], s.vmask[p_wg],
                          p, req_pages, page_shift, page_mask, scale_plane_offset,
                          chunk_rows, num_chunks, tile_begin, tile_end, vis, p_wg, lane);
        return;
    }

    warpgroup_reg_alloc<112>();
    const int wg = tid >> 7;
    const int t_in_wg = tid & 127;
    const int warp_in_wg = __shfl_sync(0xffffffffu, t_in_wg >> 5, 0);
    const int lane = tid & 31;
    const int quad = lane & 3;
    const std::uint32_t tok_in_blk = static_cast<std::uint32_t>(lane >> 2);
    const std::uint32_t local0 = static_cast<std::uint32_t>(warp_in_wg * 16) + tok_in_blk;
    const std::uint32_t local1 = local0 + 8u;
    const std::uint32_t last_blk = (vis - 1u) >> 3;

    std::uint64_t q_desc[4];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) q_desc[ks] = make_q_descriptor(s.q, ks);

    float w_reg[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        w_reg[2 * j] = s.weights[8 * j + 2 * quad];
        w_reg[2 * j + 1] = s.weights[8 * j + 2 * quad + 1];
    }

    select::Threshold pos_th_reg{0u, 0u};
    select::Threshold blk_th_reg{0u, 0u};

    const std::uint32_t first_tile = tile_begin + static_cast<std::uint32_t>(wg);
    const std::uint32_t my_steps =
        (first_tile < tile_end) ? ((tile_end - 1u - first_tile) / kMathWgs + 1u) : 0u;

    struct StageReg {
        uint4 d0;
        uint4 d1;
        std::uint32_t s0;
        std::uint32_t s1;
        std::uint32_t pos0;
        std::uint32_t pos1;
        bool valid0;
        bool valid1;
    };

    auto load_stage = [&](std::uint32_t st_step, StageReg& out) {
        const std::uint32_t stage = st_step % kTmaStages;
        const std::uint32_t phase = (st_step / kTmaStages) & 1u;
        mbarrier_wait_parity(&s.full[wg][stage], phase);
        const std::uint32_t tile = first_tile + st_step * kMathWgs;
        const std::uint32_t vmask = s.vmask[wg][stage];
        out.pos0 = tile * kTilePositions + local0;
        out.pos1 = out.pos0 + 8u;
        out.valid0 = (out.pos0 < vis) && (((vmask >> (local0 >> chunk_shift)) & 1u) != 0u);
        out.valid1 = (out.pos1 < vis) && (((vmask >> (local1 >> chunk_shift)) & 1u) != 0u);
        out.d0 = make_uint4(0u, 0u, 0u, 0u);
        out.d1 = make_uint4(0u, 0u, 0u, 0u);
        out.s0 = 0u;
        out.s1 = 0u;
        const TmaKvTile& src = s.kv[wg][stage];
        if (out.valid0) {
            out.d0 = *reinterpret_cast<const uint4*>(src.data + local0 * kPackedBytesPerHead + quad * 16);
            out.s0 = src.scales[local0];
        }
        if (out.valid1) {
            out.d1 = *reinterpret_cast<const uint4*>(src.data + local1 * kPackedBytesPerHead + quad * 16);
            out.s1 = src.scales[local1];
        }
        fence_proxy_async_shared();
        mbarrier_arrive(&s.empty[wg][stage]);
    };

    StageReg cur{};
    if (my_steps > 0u) load_stage(0u, cur);

    for (std::uint32_t step = 0u; step < num_steps; ++step) {
        if (step < my_steps) {
            const std::uint32_t e0 = max_scale_exp(cur.s0);
            const std::uint32_t e1 = max_scale_exp(cur.s1);
            const std::uint32_t diff0 = scale_diff_clamped(cur.s0, e0, quad);
            const std::uint32_t diff1 = scale_diff_clamped(cur.s1, e1, quad);
            const std::uint32_t l0 = s.fold.lo[diff0], h0 = s.fold.hi[diff0];
            const std::uint32_t l1 = s.fold.lo[diff1], h1 = s.fold.hi[diff1];

            std::uint32_t a[4][4];
            const std::uint32_t w0[4] = {cur.d0.x, cur.d0.y, cur.d0.z, cur.d0.w};
            const std::uint32_t w1[4] = {cur.d1.x, cur.d1.y, cur.d1.z, cur.d1.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint2 f0 = fold_group8(w0[j], l0, h0);
                const uint2 f1 = fold_group8(w1[j], l1, h1);
                a[j][0] = f0.x;
                a[j][1] = f1.x;
                a[j][2] = f0.y;
                a[j][3] = f1.y;
            }

            float acc[16];
            rs_issue_four_m64n32(acc, a, q_desc);

            // Overlap next stage's mbarrier wait + LDS + empty release with in-flight WGMMA.
            StageReg next{};
            if (step + 1u < my_steps) load_stage(step + 1u, next);

            wgmma_wait_group<0>();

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
            const float score0 = sanitize_indexer_score(p0 * ue8m0_to_float(e0));
            const float score1 = sanitize_indexer_score(p1 * ue8m0_to_float(e1));

            const bool take0 = (quad == 0);
            const bool take1 = (quad == 1);
            const float score = take0 ? score0 : score1;
            const std::uint32_t pos = take0 ? cur.pos0 : cur.pos1;
            const bool valid_pos = (take0 && cur.valid0) || (take1 && cur.valid1);

            if (pos_direct) {
                select::warp_push_entry(valid_pos, select::Entry{score, pos}, &s.out_cursor, row_pos_entries, lane);
            } else {
                const bool want = valid_pos && select::better(select::order_key(score), pos, pos_th_reg);
                select::warp_append(want, score, pos, &s.pos_count, s.pos_scores, s.pos_ids, lane);
            }

            if constexpr (IsSource) {
                if (need_blk_sel) {
                    float b0 = cur.valid0 ? score0 : -INFINITY;
                    float b1 = cur.valid1 ? score1 : -INFINITY;
#pragma unroll
                    for (int o = 4; o < 32; o *= 2) {
                        b0 = fmaxf(b0, __shfl_xor_sync(0xffffffffu, b0, o));
                        b1 = fmaxf(b1, __shfl_xor_sync(0xffffffffu, b1, o));
                    }
                    const bool btake0 = (lane == 0);
                    const bool btake1 = (lane == 1);
                    const std::uint32_t blk = (btake0 ? cur.pos0 : cur.pos1) >> 3;
                    float bscore = btake0 ? b0 : b1;
                    if (blk == last_blk) bscore = INFINITY;
                    if (blk_direct) {
                        const bool bwant = (btake0 || btake1) && (bscore > -INFINITY);
                        select::warp_push_entry(bwant, select::Entry{bscore, blk}, &s.blk_out_cursor, row_blk_entries, lane);
                    } else {
                        const bool bwant = (btake0 || btake1) && (bscore > -INFINITY) &&
                                           select::better(select::order_key(bscore), blk, blk_th_reg);
                        select::warp_append(bwant, bscore, blk, &s.blk_count, s.blk_scores, s.blk_ids, lane);
                    }
                }
            }
            cur = next;
        }

        // Math-only compaction barrier: TMA producer keeps streaming next stages concurrently.
        if ((!pos_direct || (IsSource && need_blk_sel && !blk_direct)) &&
            ((step % kCheckSteps) == (kCheckSteps - 1u)) && (step + 1u < num_steps)) {
            select::named_barrier(kMathBarrierId, kMathThreads);
            const bool nc_p = !pos_direct && (s.pos_count > static_cast<std::uint32_t>(kPosCompactTrigger));
            const bool nc_b = IsSource && need_blk_sel && !blk_direct &&
                              (s.blk_count > static_cast<std::uint32_t>(kBlkCompactTrigger));
            select::named_barrier(kMathBarrierId, kMathThreads);
            if (nc_p) {
                select::compact_buffer_t<kPosCap, kMathThreads>(
                    s.pos_scores, s.pos_ids, s.pos_count, s.pos_th,
                    kTopK, kPosCompactTarget, s.scratch, tid, kMathBarrierId);
                pos_th_reg = s.pos_th;
            }
            if constexpr (IsSource) {
                if (nc_b) {
                    const std::uint32_t bt = min(max_cand + 128u, static_cast<std::uint32_t>(kBlkCompactTrigger));
                    select::compact_buffer_t<kBlkCap, kMathThreads>(
                        s.blk_scores, s.blk_ids, s.blk_count, s.blk_th,
                        max_cand, bt, s.scratch, tid, kMathBarrierId);
                    blk_th_reg = s.blk_th;
                }
            }
        }
    }

    // All 4 Math WGs finished consuming every TMA stage; safe to reuse union `final_sort`.
    select::named_barrier(kMathBarrierId, kMathThreads);

    if constexpr (SingleSplit) {
        finalize_512_to_out<kPosCap, kTopK>(
            s.pos_scores, s.pos_ids, s.pos_count, kTopK,
            pos_out, packed_pos, packed_cnt,
            s.final_sort.merged, s.final_sort.sort_scratch, s.scratch, &s.out_cursor, tid, lane);
        if constexpr (IsSource) {
            if (!need_blk_sel) {
                for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < max_cand; i += kMathThreads) {
                    blk_out[i] = (i < num_vis_blocks) ? static_cast<std::int32_t>(i) : -1;
                }
            } else {
                finalize_512_to_out<kBlkCap, kMaxCandidateBlocks>(
                    s.blk_scores, s.blk_ids, s.blk_count, max_cand,
                    blk_out, nullptr, nullptr,
                    s.final_sort.merged, s.final_sort.sort_scratch, s.scratch, &s.blk_out_cursor, tid, lane);
            }
        }
    } else {
        if (pos_direct) {
            if (tid == 0) pos_counts[slot_idx] = min(s.out_cursor, static_cast<std::uint32_t>(pos_slot_stride));
        } else {
            finalize_512_to_split<kPosCap>(
                s.pos_scores, s.pos_ids, s.pos_count, static_cast<std::uint32_t>(pos_slot_stride),
                row_pos_entries, &pos_counts[slot_idx], s.final_sort, tid, lane);
        }
        if constexpr (IsSource) {
            if (need_blk_sel) {
                if (blk_direct) {
                    if (tid == 0) blk_counts[slot_idx] = min(s.blk_out_cursor, static_cast<std::uint32_t>(blk_slot_stride));
                } else {
                    finalize_512_to_split<kBlkCap>(
                        s.blk_scores, s.blk_ids, s.blk_count, static_cast<std::uint32_t>(blk_slot_stride),
                        row_blk_entries, &blk_counts[slot_idx], s.final_sort, tid, lane);
                }
            }
        }
    }
}

// ============================================================================
// Single-Kernel Last-Split-CTA Fused Plain C2 TMA Full-Scan + NVLink Merge
// Eliminates the second kernel launch and reads hot L2 split_entries via
// ld.global.cg directly in the last finishing split CTA using kMathBarrierId (512T)!
// ============================================================================

inline constexpr int kMaxFsFusedRows = 64;
__device__ std::uint32_t g_fs_tp_done[kMaxFsFusedRows];

__global__ void __launch_bounds__(kTmaCtaThreads, 1)
tma4wg_stream_r1_tp_fused_kernel(const __grid_constant__ IndexerFullScanParams p,
                                 const __grid_constant__ tp_dev::ExchangeView view,
                                 std::int32_t splits,
                                 std::int32_t pos_slot_stride,
                                 select::Entry* __restrict__ pos_entries,
                                 std::uint32_t* __restrict__ pos_counts) {
    using Shared = TmaStreamShared<false>;
    constexpr int kPosCap = Shared::kPosCap;  // 4096
    constexpr int kCheckSteps = 12;
    constexpr int kPosCompactTrigger = kPosCap - kCheckSteps * kMathWgs * kTilePositions;  // 1024
    constexpr int kPosCompactTarget = kTopK + 64;

    extern __shared__ std::uint8_t raw_shared[];
    auto& s = *reinterpret_cast<Shared*>(
        raw_shared + ((1024u - (smem_u32(raw_shared) & 1023u)) & 1023u));

    const int tid = threadIdx.x;
    const std::int32_t row = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t split = static_cast<std::int32_t>(blockIdx.y);
    if (row >= p.num_rows || split >= splits) return;

    const std::size_t row_slot_base = static_cast<std::size_t>(row) * static_cast<std::size_t>(splits);
    const std::size_t slot_idx = row_slot_base + static_cast<std::size_t>(split);
    select::Entry* row_pos_entries = pos_entries + slot_idx * static_cast<std::size_t>(pos_slot_stride);

    const std::int32_t causal_limit = clamp_causal_limit(p.row_causal_limits[row], p.max_pages, p.rows_per_page);
    const std::int32_t req = p.row_requests[row];

    bool do_scan = false;
    std::uint32_t vis = 0u;
    std::uint32_t tile_begin = 0u;
    std::uint32_t tile_end = 0u;

    if (causal_limit <= 0 || req < 0 || req >= p.num_reqs) {
        if (tid == 0) {
            const bool emit_bypass = (split == 0) && (view.rank == 0);
            pos_counts[slot_idx] = emit_bypass ? (kBypassFlag | 0u) : 0u;
        }
    } else {
        vis = static_cast<std::uint32_t>(causal_limit);
        if (vis <= static_cast<std::uint32_t>(kTopK)) {
            if (tid == 0) {
                const bool emit_bypass = (split == 0) && (view.rank == 0);
                pos_counts[slot_idx] = emit_bypass ? (kBypassFlag | vis) : 0u;
            }
        } else {
            const std::uint32_t total_tiles = (vis + kTilePositions - 1u) / kTilePositions;
            const std::uint32_t shard_count = static_cast<std::uint32_t>(view.tp_size);
            const std::uint32_t shard_rank = static_cast<std::uint32_t>(view.rank);
            const std::uint32_t tiles_per_shard = (total_tiles + shard_count - 1u) / shard_count;
            const std::uint32_t shard_begin = min(total_tiles, shard_rank * tiles_per_shard);
            const std::uint32_t shard_end = min(total_tiles, shard_begin + tiles_per_shard);
            const std::uint32_t shard_tiles = shard_end - shard_begin;
            const std::uint32_t per_split =
                (shard_tiles + static_cast<std::uint32_t>(splits) - 1u) / static_cast<std::uint32_t>(splits);
            tile_begin = min(shard_end, shard_begin + static_cast<std::uint32_t>(split) * per_split);
            tile_end = min(shard_end, tile_begin + per_split);
            if (tile_begin >= tile_end) {
                if (tid == 0) pos_counts[slot_idx] = 0u;
            } else {
                do_scan = true;
            }
        }
    }

    if (do_scan) {
        const std::uint32_t split_tiles = tile_end - tile_begin;
        const bool pos_direct = (split_tiles * kTilePositions <= static_cast<std::uint32_t>(pos_slot_stride));

        if (tid == 0) {
            s.fold = make_fold_table();
            s.pos_count = 0u;
            s.pos_th = {0u, 0u};
            s.out_cursor = 0u;
        }
        if (tid == kMathThreads) {
#pragma unroll
            for (int w = 0; w < kMathWgs; ++w) {
#pragma unroll
                for (int st = 0; st < kTmaStages; ++st) {
                    mbarrier_init(&s.full[w][st], 1u);
                    mbarrier_init(&s.empty[w][st], 128u);
                }
            }
            fence_barrier_init();
        }
        __syncthreads();

        if (tid < 128) {
            build_q_smem_row_tma(s.q, s.weights, s.fold, p, row, 0, tid);
            fence_proxy_async_shared();
        }
        __syncthreads();

        const std::uint32_t rpp = static_cast<std::uint32_t>(p.rows_per_page);
        const std::uint32_t page_shift = static_cast<std::uint32_t>(ctz_u32(rpp));
        const std::uint32_t page_mask = rpp - 1u;
        const std::int64_t scale_plane_offset = static_cast<std::int64_t>(rpp) * kPackedBytesPerHead;
        const std::uint32_t chunk_rows = (rpp < static_cast<std::uint32_t>(kTilePositions))
                                             ? rpp
                                             : static_cast<std::uint32_t>(kTilePositions);
        const std::uint32_t chunk_shift = static_cast<std::uint32_t>(ctz_u32(chunk_rows));
        const std::uint32_t num_chunks = static_cast<std::uint32_t>(kTilePositions) >> chunk_shift;
        const std::uint32_t num_steps = (split_tiles + kMathWgs - 1u) / kMathWgs;

        if (tid >= kMathThreads) {
            warpgroup_reg_dealloc<32>();
            const int p_wg = (tid - kMathThreads) >> 5;
            const int lane = tid & 31;
            const std::int32_t* req_pages = resolve_page_table_row(
                p.page_table, p.page_table_row_stride, p.page_table_num_rows, p.req_slot_ids, p.num_reqs, req);
            run_producer_warp(s.kv[p_wg], s.full[p_wg], s.empty[p_wg], s.vmask[p_wg],
                              p, req_pages, page_shift, page_mask, scale_plane_offset,
                              chunk_rows, num_chunks, tile_begin, tile_end, vis, p_wg, lane);
            return;
        }

        warpgroup_reg_alloc<112>();
        const int wg = tid >> 7;
        const int t_in_wg = tid & 127;
        const int warp_in_wg = __shfl_sync(0xffffffffu, t_in_wg >> 5, 0);
        const int lane = tid & 31;
        const int quad = lane & 3;
        const std::uint32_t tok_in_blk = static_cast<std::uint32_t>(lane >> 2);
        const std::uint32_t local0 = static_cast<std::uint32_t>(warp_in_wg * 16) + tok_in_blk;
        const std::uint32_t local1 = local0 + 8u;

        std::uint64_t q_desc[4];
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) q_desc[ks] = make_q_descriptor(s.q, ks);

        float w_reg[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            w_reg[2 * j] = s.weights[8 * j + 2 * quad];
            w_reg[2 * j + 1] = s.weights[8 * j + 2 * quad + 1];
        }

        select::Threshold pos_th_reg{0u, 0u};
        const std::uint32_t first_tile = tile_begin + static_cast<std::uint32_t>(wg);
        const std::uint32_t my_steps =
            (first_tile < tile_end) ? ((tile_end - 1u - first_tile) / kMathWgs + 1u) : 0u;

        struct StageReg {
            uint4 d0, d1;
            std::uint32_t s0, s1, pos0, pos1;
            bool valid0, valid1;
        };

        auto load_stage = [&](std::uint32_t st_step, StageReg& out) {
            const std::uint32_t stage = st_step % kTmaStages;
            const std::uint32_t phase = (st_step / kTmaStages) & 1u;
            mbarrier_wait_parity(&s.full[wg][stage], phase);
            const std::uint32_t tile = first_tile + st_step * kMathWgs;
            const std::uint32_t vmask = s.vmask[wg][stage];
            out.pos0 = tile * kTilePositions + local0;
            out.pos1 = out.pos0 + 8u;
            out.valid0 = (out.pos0 < vis) && (((vmask >> (local0 >> chunk_shift)) & 1u) != 0u);
            out.valid1 = (out.pos1 < vis) && (((vmask >> (local1 >> chunk_shift)) & 1u) != 0u);
            out.d0 = make_uint4(0u, 0u, 0u, 0u);
            out.d1 = make_uint4(0u, 0u, 0u, 0u);
            out.s0 = 0u;
            out.s1 = 0u;
            const TmaKvTile& src = s.kv[wg][stage];
            if (out.valid0) {
                out.d0 = *reinterpret_cast<const uint4*>(src.data + local0 * kPackedBytesPerHead + quad * 16);
                out.s0 = src.scales[local0];
            }
            if (out.valid1) {
                out.d1 = *reinterpret_cast<const uint4*>(src.data + local1 * kPackedBytesPerHead + quad * 16);
                out.s1 = src.scales[local1];
            }
            fence_proxy_async_shared();
            mbarrier_arrive(&s.empty[wg][stage]);
        };

        StageReg cur{};
        if (my_steps > 0u) load_stage(0u, cur);

        for (std::uint32_t step = 0u; step < num_steps; ++step) {
            if (step < my_steps) {
                const std::uint32_t e0 = max_scale_exp(cur.s0);
                const std::uint32_t e1 = max_scale_exp(cur.s1);
                const std::uint32_t diff0 = scale_diff_clamped(cur.s0, e0, quad);
                const std::uint32_t diff1 = scale_diff_clamped(cur.s1, e1, quad);
                const std::uint32_t l0 = s.fold.lo[diff0], h0 = s.fold.hi[diff0];
                const std::uint32_t l1 = s.fold.lo[diff1], h1 = s.fold.hi[diff1];

                std::uint32_t a[4][4];
                const std::uint32_t w0[4] = {cur.d0.x, cur.d0.y, cur.d0.z, cur.d0.w};
                const std::uint32_t w1[4] = {cur.d1.x, cur.d1.y, cur.d1.z, cur.d1.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint2 f0 = fold_group8(w0[j], l0, h0);
                    const uint2 f1 = fold_group8(w1[j], l1, h1);
                    a[j][0] = f0.x; a[j][1] = f1.x; a[j][2] = f0.y; a[j][3] = f1.y;
                }

                float acc[16];
                rs_issue_four_m64n32(acc, a, q_desc);

                StageReg next{};
                if (step + 1u < my_steps) load_stage(step + 1u, next);

                wgmma_wait_group<0>();

                float p0 = 0.0f, p1 = 0.0f;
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
                const float score0 = sanitize_indexer_score(p0 * ue8m0_to_float(e0));
                const float score1 = sanitize_indexer_score(p1 * ue8m0_to_float(e1));

                const bool take0 = (quad == 0);
                const bool take1 = (quad == 1);
                const float score = take0 ? score0 : score1;
                const std::uint32_t pos = take0 ? cur.pos0 : cur.pos1;
                const bool valid_pos = (take0 && cur.valid0) || (take1 && cur.valid1);

                if (pos_direct) {
                    select::warp_push_entry(valid_pos, select::Entry{score, pos}, &s.out_cursor, row_pos_entries, lane);
                } else {
                    const bool want = valid_pos && select::better(select::order_key(score), pos, pos_th_reg);
                    select::warp_append(want, score, pos, &s.pos_count, s.pos_scores, s.pos_ids, lane);
                }
                cur = next;
            }

            if (!pos_direct && ((step % kCheckSteps) == (kCheckSteps - 1u)) && (step + 1u < num_steps)) {
                select::named_barrier(kMathBarrierId, kMathThreads);
                const bool nc_p = (s.pos_count > static_cast<std::uint32_t>(kPosCompactTrigger));
                select::named_barrier(kMathBarrierId, kMathThreads);
                if (nc_p) {
                    select::compact_buffer_t<kPosCap, kMathThreads>(
                        s.pos_scores, s.pos_ids, s.pos_count, s.pos_th,
                        kTopK, kPosCompactTarget, s.scratch, tid, kMathBarrierId);
                    pos_th_reg = s.pos_th;
                }
            }
        }

        select::named_barrier(kMathBarrierId, kMathThreads);
        if (pos_direct) {
            if (tid == 0) pos_counts[slot_idx] = min(s.out_cursor, static_cast<std::uint32_t>(pos_slot_stride));
        } else {
            finalize_512_to_split<kPosCap>(
                s.pos_scores, s.pos_ids, s.pos_count, static_cast<std::uint32_t>(pos_slot_stride),
                row_pos_entries, &pos_counts[slot_idx], s.final_sort, tid, lane);
        }
    } else {
        if (tid >= kMathThreads) return;
    }

    // All 512 math threads publish split writes to L2 and arrive at GPU-scope acq_rel counter!
    __threadfence();
    select::named_barrier(kMathBarrierId, kMathThreads);
    if (tid == 0) {
        const std::uint32_t prev = tp_dev::atomic_add_acq_rel_gpu(&g_fs_tp_done[row], 1u);
        s.is_last = (prev == static_cast<std::uint32_t>(splits - 1)) ? 1 : 0;
        if (s.is_last) g_fs_tp_done[row] = 0u;
    }
    select::named_barrier(kMathBarrierId, kMathThreads);
    if (!s.is_last) return;

    // Last split CTA for this row: reduce hot L2 pos_entries via ld.global.cg -> SMEM s.tp.local_buf
    // and run NVLink exchange + deterministic global top-512 merge + sort in ONE kernel!
    const select::Entry* row_sp_e = pos_entries + row_slot_base * static_cast<std::size_t>(pos_slot_stride);
    const std::uint32_t* row_sp_c = pos_counts + row_slot_base;
    const std::uint32_t raw_my_cnt = tp_dev::reduce_splits_cg_to_smem_512<kMathBarrierId>(
        row_sp_e, row_sp_c, splits, pos_slot_stride, s.tp, tid);

    std::int32_t* pos_out = p.topk_indices_out + static_cast<std::int64_t>(row) * p.topk_row_stride;
    std::int32_t* packed_pos =
        (p.topk_positions_out != nullptr)
            ? (p.topk_positions_out + static_cast<std::int64_t>(row) * p.topk_pos_row_stride)
            : nullptr;
    std::int32_t* packed_cnt = (p.topk_counts_out != nullptr) ? (p.topk_counts_out + row) : nullptr;
    tp_dev::exchange_and_merge_pos_smem<kMathThreads, kMathBarrierId>(
        view, row, static_cast<std::uint32_t>(p.num_rows), raw_my_cnt, pos_out, packed_pos, packed_cnt, s.tp, tid);
}

template <typename KernelFn>
cudaError_t ensure_tma_smem(KernelFn fn, std::size_t smem_bytes, cudaStream_t stream) {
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

    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const cudaError_t cap_err = cudaStreamIsCapturing(stream, &cap_status);
    if (cap_err == cudaErrorStreamCaptureImplicit ||
        (cap_err == cudaSuccess && cap_status != cudaStreamCaptureStatusNone)) {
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

}  // namespace

void prepare_tma_full_scan_smem_attrs(cudaStream_t stream) {
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const cudaError_t cap_err = cudaStreamIsCapturing(stream, &cap_status);
    if (cap_err == cudaErrorStreamCaptureImplicit ||
        (cap_err == cudaSuccess && cap_status != cudaStreamCaptureStatusNone)) {
        return;
    }
    constexpr std::size_t kLogitsSmem = sizeof(TmaLogitsShared) + 1024;
    (void)ensure_tma_smem(tma4wg_score_logits_r1_kernel<false>, kLogitsSmem, stream);
    (void)ensure_tma_smem(tma4wg_score_logits_r1_kernel<true>, kLogitsSmem, stream);

    constexpr std::size_t kStreamPlainSmem = sizeof(TmaStreamShared<false>) + 1024;
    constexpr std::size_t kStreamSrcSmem = sizeof(TmaStreamShared<true>) + 1024;
    (void)ensure_tma_smem(tma4wg_stream_r1_kernel<false, true>, kStreamPlainSmem, stream);
    (void)ensure_tma_smem(tma4wg_stream_r1_kernel<false, false>, kStreamPlainSmem, stream);
    (void)ensure_tma_smem(tma4wg_stream_r1_kernel<true, true>, kStreamSrcSmem, stream);
    (void)ensure_tma_smem(tma4wg_stream_r1_kernel<true, false>, kStreamSrcSmem, stream);
    (void)ensure_tma_smem(tma4wg_stream_r1_tp_fused_kernel, kStreamPlainSmem, stream);

    constexpr std::size_t kSelPlainSmem = sizeof(FastSelectShared<kTopK, 4096>) + 64;
    constexpr std::size_t kSelSrcSmem = sizeof(FastSelectShared<kMaxCandidateBlocks, 8192>) + 64;
    (void)ensure_tma_smem(fast_select_topk_from_scores_kernel<false>, kSelPlainSmem, stream);
    (void)ensure_tma_smem(fast_select_topk_from_scores_kernel<true>, kSelSrcSmem, stream);
}

cudaError_t launch_tma_score_logits_r1(const IndexerFullScanParams& params,
                                       bool is_source,
                                       std::int32_t key_splits,
                                       float* pos_scores,
                                       std::int32_t pos_stride,
                                       float* blk_scores,
                                       std::int32_t blk_stride,
                                       cudaStream_t stream) {
    constexpr std::size_t kSmem = sizeof(TmaLogitsShared) + 1024;
    const dim3 grid(static_cast<unsigned>(params.num_rows), static_cast<unsigned>(key_splits));
    const dim3 block(kTmaCtaThreads);
    if (is_source) {
        auto fn = tma4wg_score_logits_r1_kernel<true>;
        cudaError_t err = ensure_tma_smem(fn, kSmem, stream);
        if (err != cudaSuccess) return err;
        fn<<<grid, block, kSmem, stream>>>(params, key_splits, pos_scores, pos_stride, blk_scores, blk_stride);
    } else {
        auto fn = tma4wg_score_logits_r1_kernel<false>;
        cudaError_t err = ensure_tma_smem(fn, kSmem, stream);
        if (err != cudaSuccess) return err;
        fn<<<grid, block, kSmem, stream>>>(params, key_splits, pos_scores, pos_stride, nullptr, 0);
    }
    return cudaGetLastError();
}

cudaError_t launch_tma_stream_r1(const IndexerFullScanParams& params,
                                 bool is_source,
                                 std::int32_t splits,
                                 std::int32_t pos_slot_stride,
                                 void* pos_entries,
                                 std::uint32_t* pos_counts,
                                 std::int32_t blk_slot_stride,
                                 void* blk_entries,
                                 std::uint32_t* blk_counts,
                                 cudaStream_t stream) {
    auto* pos_e = static_cast<select::Entry*>(pos_entries);
    auto* blk_e = static_cast<select::Entry*>(blk_entries);
    const bool sharded = (params.shard_count > 1 && params.local_pos_entries_out != nullptr &&
                          params.local_pos_counts_out != nullptr);
    const dim3 block(kTmaCtaThreads);
    if (splits <= 1 && !sharded) {
        if (is_source) {
            constexpr std::size_t kSmem = sizeof(TmaStreamShared<true>) + 1024;
            auto fn = tma4wg_stream_r1_kernel<true, true>;
            cudaError_t err = ensure_tma_smem(fn, kSmem, stream);
            if (err != cudaSuccess) return err;
            fn<<<dim3(static_cast<unsigned>(params.num_rows)), block, kSmem, stream>>>(
                params, 1, 0, nullptr, nullptr, 0, nullptr, nullptr);
        } else {
            constexpr std::size_t kSmem = sizeof(TmaStreamShared<false>) + 1024;
            auto fn = tma4wg_stream_r1_kernel<false, true>;
            cudaError_t err = ensure_tma_smem(fn, kSmem, stream);
            if (err != cudaSuccess) return err;
            fn<<<dim3(static_cast<unsigned>(params.num_rows)), block, kSmem, stream>>>(
                params, 1, 0, nullptr, nullptr, 0, nullptr, nullptr);
        }
        return cudaGetLastError();
    }
    if (splits <= 1 && sharded) {
        pos_e = static_cast<select::Entry*>(params.local_pos_entries_out);
        pos_counts = params.local_pos_counts_out;
        pos_slot_stride = kTopK;
        blk_e = is_source ? static_cast<select::Entry*>(params.local_blk_entries_out) : nullptr;
        blk_counts = is_source ? params.local_blk_counts_out : nullptr;
        blk_slot_stride = is_source ? params.max_cand_blocks : 0;
        splits = 1;
    }
    const dim3 grid(static_cast<unsigned>(params.num_rows), static_cast<unsigned>(splits));

    if (is_source) {
        constexpr std::size_t kSmem = sizeof(TmaStreamShared<true>) + 1024;
        auto fn = tma4wg_stream_r1_kernel<true, false>;
        cudaError_t err = ensure_tma_smem(fn, kSmem, stream);
        if (err != cudaSuccess) return err;
        fn<<<grid, block, kSmem, stream>>>(
            params, splits, pos_slot_stride, pos_e, pos_counts, blk_slot_stride, blk_e, blk_counts);
    } else {
        constexpr std::size_t kSmem = sizeof(TmaStreamShared<false>) + 1024;
        auto fn = tma4wg_stream_r1_kernel<false, false>;
        cudaError_t err = ensure_tma_smem(fn, kSmem, stream);
        if (err != cudaSuccess) return err;
        fn<<<grid, block, kSmem, stream>>>(
            params, splits, pos_slot_stride, pos_e, pos_counts, 0, nullptr, nullptr);
    }
    return cudaGetLastError();
}

cudaError_t launch_tma_stream_r1_tp_fused(const IndexerFullScanParams& params,
                                          std::int32_t splits,
                                          std::int32_t pos_slot_stride,
                                          void* pos_entries,
                                          std::uint32_t* pos_counts,
                                          cudaStream_t stream) {
    if (params.num_rows <= 0) return cudaSuccess;
    if (params.num_rows > kMaxFsFusedRows || splits <= 0 || splits > 32) {
        return cudaErrorInvalidValue;
    }
    tp_dev::ExchangeView view{};
    if (!tp_dev::get_exchange_view(params.tp_handle, params.num_rows, view) ||
        params.num_rows > view.layout.per_row_cap) {
        return cudaErrorInvalidValue;
    }
    constexpr std::size_t kSmem = sizeof(TmaStreamShared<false>) + 1024;
    cudaError_t err = ensure_tma_smem(tma4wg_stream_r1_tp_fused_kernel, kSmem, stream);
    if (err != cudaSuccess) return err;
    tma4wg_stream_r1_tp_fused_kernel<<<
        dim3(static_cast<unsigned>(params.num_rows), static_cast<unsigned>(splits)),
        dim3(kTmaCtaThreads), kSmem, stream>>>(
        params, view, splits, pos_slot_stride,
        static_cast<select::Entry*>(pos_entries), pos_counts);
    return cudaGetLastError();
}

cudaError_t launch_fast_select_from_scores(const IndexerFullScanParams& params,
                                           bool is_source,
                                           const float* pos_scores,
                                           std::int32_t pos_stride,
                                           const float* blk_scores,
                                           std::int32_t blk_stride,
                                           cudaStream_t stream) {
    if (is_source) {
        constexpr std::size_t kSmem = sizeof(FastSelectShared<kMaxCandidateBlocks, 8192>) + 64;
        auto fn = fast_select_topk_from_scores_kernel<true>;
        cudaError_t err = ensure_tma_smem(fn, kSmem, stream);
        if (err != cudaSuccess) return err;
        fn<<<dim3(static_cast<unsigned>(params.num_rows), 2u), dim3(kSelThreads), kSmem, stream>>>(
            params, pos_scores, pos_stride, blk_scores, blk_stride);
    } else {
        constexpr std::size_t kSmem = sizeof(FastSelectShared<kTopK, 4096>) + 64;
        auto fn = fast_select_topk_from_scores_kernel<false>;
        cudaError_t err = ensure_tma_smem(fn, kSmem, stream);
        if (err != cudaSuccess) return err;
        fn<<<dim3(static_cast<unsigned>(params.num_rows), 1u), dim3(kSelThreads), kSmem, stream>>>(
            params, pos_scores, pos_stride, nullptr, 0);
    }
    return cudaGetLastError();
}

}  // namespace keel_deepseek_v41::indexer
