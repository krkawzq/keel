// SM90a Hopper TMA 4-WG multi-row (R <= 4 Prefill / R <= 5 Verify / R=1 Decode fast path)
// Lightning Indexer kernel.
//
// upgrades:
// 1. Parallel 256-thread CTA `build_row_groups_kernel` at T=2560.
// 2. `DirectBlk` mode for Layer 20 TP-sharded scans (<= 8192 blocks/rank: ALL 32K..256K TP4
// and 32K..512K TP8): eliminates 92 KB SMEM blk buffers, 100% of blk compactions, and 100%
// of blk finalization, doubling pos buffer headroom (kPosCap=2560..3072, kStages=4).
// 3. 512-thread register-resident 1024-bin `compact_buffer_fast256_512` & `finalize_512_mr`
// replacing slow 128-thread 8-pass radix_threshold compaction/finalize.
// 4. Dedicated `r_cnt == 1` m64n32k32 fast path so high-T Decode (B=160..2560, 1 row/req)
// never wastes m64n128k32 + 8x m64n8k16 compute on 3 zeroed rows.
// 5. Lifted `num_rows <= 640` cap so T=1280 (B=256) and T=2560 (B=512) SpecK4 Verify keep
// full 5-row request sharing (cutting HBM index_k traffic in half!).

#include "indexer/indexer_full_scan.h"
#include "indexer/indexer_select.cuh"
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
inline constexpr int kMathThreads = kMathWgs * 128;   // 512
inline constexpr int kProdThreads = kMathWgs * 32;    // 128
inline constexpr int kMrCtaThreads = kMathThreads + kProdThreads;  // 640
inline constexpr int kMathBarrierId = 1;
inline constexpr std::uint32_t kBypassFlag = 0x80000000u;

__device__ __forceinline__ int ctz_u32(std::uint32_t v) {
    return __ffs(static_cast<int>(v)) - 1;
}

__device__ void build_q_smem_mr(std::uint8_t* q_panel,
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

__device__ void zero_q_smem_mr(std::uint8_t* q_panel, float* weights_smem, int n_offset, int t) {
    const int head = t >> 2;
    const int k_step = t & 3;
    const int n = n_offset + head;
    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(q_panel + swizzle128(n, 32 * k_step)) = z;
    *reinterpret_cast<uint4*>(q_panel + swizzle128(n, 32 * k_step + 16)) = z;
    if (k_step == 0) weights_smem[head] = 0.0f;
}

struct alignas(128) MrKvTile {
    std::uint8_t data[kTilePositions * kPackedBytesPerHead];  // 4096 B
    std::uint32_t scales[kTilePositions];                     // 256 B
};

__device__ __forceinline__ int4 mr_prefetch_pages(const IndexerFullScanParams& p,
                                                  const std::int32_t* req_pages,
                                                  std::uint32_t page_shift,
                                                  std::uint32_t chunk_rows,
                                                  std::uint32_t num_chunks,
                                                  std::uint32_t tile,
                                                  std::uint32_t tile_end,
                                                  std::uint32_t max_vis) {
    int4 res = make_int4(-1, -1, -1, -1);
    if (tile >= tile_end) return res;
    const std::uint32_t tile_pos = tile * kTilePositions;
    auto load_chunk = [&](std::uint32_t c) -> std::int32_t {
        if (c >= num_chunks) return -1;
        const std::uint32_t pos_c = tile_pos + c * chunk_rows;
        if (pos_c >= max_vis) return -1;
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

template <int Stages>
__device__ __forceinline__ void mr_run_producer_warp(MrKvTile (&kv_wg)[Stages],
                                                     std::uint64_t (&full_wg)[Stages],
                                                     std::uint64_t (&empty_wg)[Stages],
                                                     std::uint32_t (&vmask_wg)[Stages],
                                                     const IndexerFullScanParams& p,
                                                     const std::int32_t* req_pages,
                                                     std::uint32_t page_shift,
                                                     std::uint32_t page_mask,
                                                     std::int64_t scale_plane_offset,
                                                     std::uint32_t chunk_rows,
                                                     std::uint32_t num_chunks,
                                                     std::uint32_t tile_begin,
                                                     std::uint32_t tile_end,
                                                     std::uint32_t max_vis,
                                                     int p_wg,
                                                     int lane) {
    const std::uint32_t data_bytes = chunk_rows * kPackedBytesPerHead;
    const std::uint32_t scale_bytes = chunk_rows * 4u;
    int4 cached_pages = make_int4(-1, -1, -1, -1);

    for (std::uint32_t step = 0u;; ++step) {
        const std::uint32_t tile = tile_begin + step * kMathWgs + static_cast<std::uint32_t>(p_wg);
        if (tile >= tile_end) break;

        if ((step & 31u) == 0u) {
            const std::uint32_t lane_tile = tile + static_cast<std::uint32_t>(lane) * kMathWgs;
            cached_pages = mr_prefetch_pages(
                p, req_pages, page_shift, chunk_rows, num_chunks, lane_tile, tile_end, max_vis);
        }
        const int src_lane = static_cast<int>(step & 31u);
        int4 pages;
        pages.x = __shfl_sync(0xffffffffu, cached_pages.x, src_lane);
        pages.y = (num_chunks >= 2u) ? __shfl_sync(0xffffffffu, cached_pages.y, src_lane) : -1;
        pages.z = (num_chunks >= 4u) ? __shfl_sync(0xffffffffu, cached_pages.z, src_lane) : -1;
        pages.w = (num_chunks >= 4u) ? __shfl_sync(0xffffffffu, cached_pages.w, src_lane) : -1;

        if (lane == 0) {
            const std::uint32_t stage = step % Stages;
            const std::uint32_t phase = (step / Stages) & 1u;
            if (step >= static_cast<std::uint32_t>(Stages)) {
                mbarrier_wait_parity(&empty_wg[stage], phase ^ 1u);
            }
            const std::uint32_t tile_pos = tile * kTilePositions;
            std::uint32_t vmask = 0u;
            std::uint32_t tx_bytes = 0u;
            auto issue_chunk = [&](std::uint32_t c, std::int32_t phys) {
                if (phys < 0) return;
                vmask |= (1u << c);
                const std::uint32_t in_page = (tile_pos + c * chunk_rows) & page_mask;
                const std::uint8_t* page_ptr =
                    p.k_cache + static_cast<std::int64_t>(phys) * p.k_page_stride_bytes;
                cp_async_bulk_shared_global(
                    kv_wg[stage].data + c * data_bytes,
                    page_ptr + static_cast<std::int64_t>(in_page) * kPackedBytesPerHead,
                    data_bytes,
                    &full_wg[stage]);
                cp_async_bulk_shared_global(
                    kv_wg[stage].scales + c * chunk_rows,
                    page_ptr + scale_plane_offset + static_cast<std::int64_t>(in_page) * 4,
                    scale_bytes,
                    &full_wg[stage]);
                tx_bytes += data_bytes + scale_bytes;
            };
            issue_chunk(0u, pages.x);
            if (num_chunks >= 2u) issue_chunk(1u, pages.y);
            if (num_chunks >= 4u) {
                issue_chunk(2u, pages.z);
                issue_chunk(3u, pages.w);
            }
            vmask_wg[stage] = vmask;
            if (tx_bytes > 0u) {
                mbarrier_arrive_expect_tx(&full_wg[stage], tx_bytes);
            } else {
                mbarrier_arrive(&full_wg[stage]);
            }
        }
    }
}

// Parallel 256-thread CTA group builder (replaces single-thread serial loop).
// Processes arbitrary `num_rows` in 4096-row SMEM tiles, bit-exact to serial run grouping.
__global__ void __launch_bounds__(256)
build_row_groups_kernel(const std::int32_t* __restrict__ row_requests,
                        const std::int32_t* __restrict__ row_causal_limits,
                        std::int32_t num_rows,
                        std::int32_t max_group_size,
                        uint2* __restrict__ groups_out,
                        std::uint32_t* __restrict__ group_count_out,
                        std::int32_t max_dyn_splits) {
    constexpr int kThreads = 256;
    constexpr int kChunk = 16;
    constexpr int kTile = kThreads * kChunk;  // 4096

    __shared__ std::int32_t s_req[kTile];
    __shared__ std::uint8_t s_valid[kTile];
    __shared__ std::int16_t s_local_rs[kTile];
    __shared__ std::uint16_t s_gstarts[kTile];
    __shared__ std::int32_t s_warp_max[8];
    __shared__ std::uint32_t s_warp_sum[8];
    __shared__ std::uint32_t s_tile_groups;
    __shared__ std::uint32_t s_out_g;
    __shared__ std::int32_t s_carry_req;
    __shared__ std::uint32_t s_carry_valid;
    __shared__ std::uint32_t s_carry_run_len;
    __shared__ std::int32_t s_last_rs_all;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::uint32_t max_grp = static_cast<std::uint32_t>(max_group_size > 0 ? max_group_size : 1);

    if (tid == 0) {
        s_out_g = 0u;
        s_carry_req = -1;
        s_carry_valid = 0u;
        s_carry_run_len = 0u;
    }
    __syncthreads();

    for (std::int32_t tile_base = 0; tile_base < num_rows; tile_base += kTile) {
        const std::int32_t tile_n = min(kTile, num_rows - tile_base);
        const std::int32_t carry_req = s_carry_req;
        const bool carry_valid = (s_carry_valid != 0u);
        const std::uint32_t carry_run_len = s_carry_run_len;

        // 1. Coalesced parallel load of row_requests and validity.
        for (std::int32_t i = tid; i < tile_n; i += kThreads) {
            const std::int32_t req = __ldg(row_requests + tile_base + i);
            const std::int32_t lim = __ldg(row_causal_limits + tile_base + i);
            s_req[i] = req;
            s_valid[i] = (req >= 0 && lim > 0) ? 1u : 0u;
        }
        __syncthreads();

        // 2. Each thread scans its contiguous 16-row slice to find local run-starts.
        const std::int32_t c_beg = tid * kChunk;
        const std::int32_t c_end = min(tile_n, c_beg + kChunk);
        std::int32_t local_rs = -1;
        for (std::int32_t i = c_beg; i < c_end; ++i) {
            const bool v_cur = (s_valid[i] != 0u);
            const bool v_prev = (i == 0) ? carry_valid : (s_valid[i - 1] != 0u);
            const std::int32_t r_prev = (i == 0) ? carry_req : s_req[i - 1];
            const bool is_rs = (v_cur != v_prev) || (v_cur && (s_req[i] != r_prev));
            if (is_rs) local_rs = i;
            s_local_rs[i] = static_cast<std::int16_t>(local_rs);
        }

        // 3. Block-wide inclusive-max scan over `local_rs` to propagate run-start across chunks.
        std::int32_t wmax = local_rs;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const std::int32_t v = __shfl_up_sync(0xffffffffu, wmax, o);
            if (lane >= o) wmax = max(wmax, v);
        }
        if (lane == 31) s_warp_max[warp] = wmax;
        __syncthreads();
        if (warp == 0) {
            std::int32_t wm = (lane < 8) ? s_warp_max[lane] : -1;
            std::int32_t scan = wm;
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) {
                const std::int32_t v = __shfl_up_sync(0xffffffffu, scan, o);
                if (lane >= o) scan = max(scan, v);
            }
            if (lane == 7) s_last_rs_all = scan;
            // Exclusive max for each warp:
            const std::int32_t excl_w = __shfl_up_sync(0xffffffffu, scan, 1);
            if (lane < 8) s_warp_max[lane] = (lane == 0) ? -1 : excl_w;
        }
        __syncthreads();
        const std::int32_t prev_in_warp = __shfl_up_sync(0xffffffffu, wmax, 1);
        const std::int32_t carry_rs = (lane == 0) ? s_warp_max[warp] : max(s_warp_max[warp], prev_in_warp);

        // 4. Mark group starts within [c_beg, c_end) and compute exclusive prefix count.
        std::uint32_t my_gcnt = 0u;
        std::uint32_t gs_mask = 0u;
        for (std::int32_t i = c_beg; i < c_end; ++i) {
            const std::int32_t rs_i = (s_local_rs[i] >= 0) ? static_cast<std::int32_t>(s_local_rs[i]) : carry_rs;
            const std::uint32_t off =
                (rs_i >= 0) ? static_cast<std::uint32_t>(i - rs_i)
                            : (carry_run_len + static_cast<std::uint32_t>(i));
            const bool is_gs = ((off % max_grp) == 0u);
            if (is_gs) {
                gs_mask |= (1u << (i - c_beg));
                ++my_gcnt;
            }
        }

        std::uint32_t wsum = my_gcnt;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const std::uint32_t v = __shfl_up_sync(0xffffffffu, wsum, o);
            if (lane >= o) wsum += v;
        }
        if (lane == 31) s_warp_sum[warp] = wsum;
        __syncthreads();
        if (warp == 0) {
            std::uint32_t ws = (lane < 8) ? s_warp_sum[lane] : 0u;
            std::uint32_t scan = ws;
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) {
                const std::uint32_t v = __shfl_up_sync(0xffffffffu, scan, o);
                if (lane >= o) scan += v;
            }
            if (lane < 8) s_warp_sum[lane] = scan - ws;
            if (lane == 7) s_tile_groups = scan;
        }
        __syncthreads();

        std::uint32_t g_pos = s_warp_sum[warp] + (wsum - my_gcnt);
        for (std::int32_t i = c_beg; i < c_end; ++i) {
            if ((gs_mask >> (i - c_beg)) & 1u) {
                s_gstarts[g_pos++] = static_cast<std::uint16_t>(i);
            }
        }
        __syncthreads();

        const std::uint32_t tile_g = s_tile_groups;
        const std::uint32_t base_g = s_out_g;

        // If row 0 of this tile continues a partially-filled group from the previous tile,
        // extend the previous tile's final group length.
        if (tid == 0 && tile_base > 0 && tile_n > 0) {
            const std::uint32_t prefix_cont = (tile_g > 0u) ? static_cast<std::uint32_t>(s_gstarts[0])
                                                            : static_cast<std::uint32_t>(tile_n);
            if (prefix_cont > 0u) {
                groups_out[base_g - 1u].y += prefix_cont;
            }
        }

        // 5. Emit (r0, cnt) for all groups starting in this tile in parallel.
        for (std::uint32_t g = static_cast<std::uint32_t>(tid); g < tile_g; g += kThreads) {
            const std::uint32_t r0 = static_cast<std::uint32_t>(s_gstarts[g]);
            const std::uint32_t r1 = (g + 1u < tile_g) ? static_cast<std::uint32_t>(s_gstarts[g + 1u])
                                                       : static_cast<std::uint32_t>(tile_n);
            groups_out[base_g + g] = make_uint2(static_cast<std::uint32_t>(tile_base) + r0, r1 - r0);
        }
        __syncthreads();

        if (tid == 0) {
            s_out_g = base_g + tile_g;
            const std::int32_t last_i = tile_n - 1;
            const bool last_v = (s_valid[last_i] != 0u);
            s_carry_valid = last_v ? 1u : 0u;
            s_carry_req = s_req[last_i];
            if (!last_v) {
                s_carry_run_len = 0u;
            } else {
                const std::int32_t rs_last = s_last_rs_all;
                s_carry_run_len = (rs_last >= 0) ? static_cast<std::uint32_t>(tile_n - rs_last)
                                                 : (carry_run_len + static_cast<std::uint32_t>(tile_n));
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        group_count_out[0] = s_out_g;
        if (max_dyn_splits > 1) {
            const std::uint32_t g = (s_out_g > 0u) ? s_out_g : 1u;
            std::uint32_t ds = 132u / g;
            if (ds < 1u) ds = 1u;
            if (ds > static_cast<std::uint32_t>(max_dyn_splits)) {
                ds = static_cast<std::uint32_t>(max_dyn_splits);
            }
            group_count_out[1] = ds;
        } else {
            group_count_out[1] = 1u;
        }
    }
}

// 512-thread register-resident 1024-bin exact finalizer (replaces 128-thread radix_threshold!).
template <int kCap, int kSortCap, bool SingleSplit>
__device__ __noinline__ void finalize_512_mr(const float* scores,
                                             const std::uint32_t* ids,
                                             std::uint32_t total,
                                             std::uint32_t keep,
                                             std::int32_t* out_row,
                                             std::int32_t* packed_pos_row,
                                             std::int32_t* packed_cnt_out,
                                             select::Entry* slot_entries,
                                             std::uint32_t* slot_count_out,
                                             std::uint32_t* merged_s,
                                             select::Fast256Scratch& fs,
                                             int tid) {
    constexpr int kThreads = kMathThreads;  // 512
    constexpr int kPer = (kCap + kThreads - 1) / kThreads;
    const int lane = tid & 31;

    if (total == 0u) {
        if constexpr (SingleSplit) {
            for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < keep; i += kThreads) {
                out_row[i] = -1;
                if (packed_pos_row != nullptr) packed_pos_row[i] = 0;
            }
            if (tid == 0 && packed_cnt_out != nullptr) *packed_cnt_out = 0;
        } else {
            if (tid == 0) *slot_count_out = 0u;
        }
        select::named_barrier(kMathBarrierId, kThreads);
        return;
    }

    if (total <= keep) {
        if constexpr (SingleSplit) {
            for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < kSortCap; i += kThreads) {
                merged_s[i] = (i < total) ? ids[i] : 0xffffffffu;
            }
            select::named_barrier(kMathBarrierId, kThreads);
            select::cta_sort<kSortCap>(merged_s, nullptr, total, tid, kThreads, kMathBarrierId);
            for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < keep; i += kThreads) {
                const bool v = (i < total);
                out_row[i] = v ? static_cast<std::int32_t>(merged_s[i]) : -1;
                if (packed_pos_row != nullptr) {
                    packed_pos_row[i] = v ? static_cast<std::int32_t>(merged_s[i]) : 0;
                }
            }
            if (tid == 0 && packed_cnt_out != nullptr) *packed_cnt_out = static_cast<std::int32_t>(total);
        } else {
            for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < total; i += kThreads) {
                slot_entries[i] = select::Entry{scores[i], ids[i]};
            }
            if (tid == 0) *slot_count_out = total;
        }
        select::named_barrier(kMathBarrierId, kThreads);
        return;
    }

    std::uint32_t rkey[kPer];
    std::uint32_t rpos[kPer];
    std::uint32_t lo = 0xffffffffu, hi_fin = 0u, hi_all = 0u, lo_gt0 = 0xffffffffu;
    std::uint32_t c_gt0 = 0u, c_eq0 = 0u;

#pragma unroll
    for (int j = 0; j < kPer; ++j) {
        const std::uint32_t idx = static_cast<std::uint32_t>(tid + j * kThreads);
        rkey[j] = 0u;
        rpos[j] = 0u;
        if (idx < total) {
            const std::uint32_t k = select::order_key(scores[idx]);
            rkey[j] = k;
            rpos[j] = ids[idx];
            lo = min(lo, k);
            hi_all = max(hi_all, k);
            if (k < 0xff800000u) hi_fin = max(hi_fin, k);
            if (k > 0x80000000u) {
                lo_gt0 = min(lo_gt0, k);
                ++c_gt0;
            } else if (k == 0x80000000u) {
                ++c_eq0;
            }
        }
    }

    fs.hist[tid] = 0u;
    fs.hist[tid + 512] = 0u;
    if (tid == 0) {
        fs.kmin = 0xffffffffu;
        fs.kmax_fin = 0u;
        fs.kmax_all = 0u;
        fs.pmin = 0xffffffffu;
        fs.pmax = 0u;
        fs.tot_packed = 0u;
    }
    select::named_barrier(kMathBarrierId, kThreads);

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
        atomicMin(&fs.kmin, lo);
        atomicMax(&fs.kmax_fin, hi_fin);
        atomicMax(&fs.kmax_all, hi_all);
        atomicMin(&fs.pmin, lo_gt0);
        atomicAdd(&fs.pmax, c_gt0);
        atomicAdd(&fs.tot_packed, c_eq0);
    }
    select::named_barrier(kMathBarrierId, kThreads);

    const std::uint32_t kept = select::select_fast256_reg_t<kThreads, kPer, kMathBarrierId>(
        rkey, rpos, keep,
        fs.kmin, fs.kmax_fin, fs.kmax_all, fs.pmin, fs.pmax,
        fs, SingleSplit ? merged_s : nullptr, SingleSplit ? nullptr : slot_entries,
        tid, true, fs.tot_packed);

    if constexpr (SingleSplit) {
        for (std::uint32_t i = kept + static_cast<std::uint32_t>(tid); i < kSortCap; i += kThreads) {
            merged_s[i] = 0xffffffffu;
        }
        select::named_barrier(kMathBarrierId, kThreads);
        select::cta_sort<kSortCap>(merged_s, nullptr, kept, tid, kThreads, kMathBarrierId);
        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < keep; i += kThreads) {
            const bool v = (i < kept);
            out_row[i] = v ? static_cast<std::int32_t>(merged_s[i]) : -1;
            if (packed_pos_row != nullptr) {
                packed_pos_row[i] = v ? static_cast<std::int32_t>(merged_s[i]) : 0;
            }
        }
        if (tid == 0 && packed_cnt_out != nullptr) *packed_cnt_out = static_cast<std::int32_t>(kept);
    } else {
        if (tid == 0) *slot_count_out = kept;
    }
    select::named_barrier(kMathBarrierId, kThreads);
}

template <bool IsSource, bool HasRow4, bool DirectBlk>
struct TmaMrShared {
    static constexpr bool kHasSmemBlk = IsSource && !DirectBlk;
    static constexpr int kMaxR = HasRow4 ? 5 : 4;
    static constexpr int kStages = kHasSmemBlk ? (HasRow4 ? 2 : 3) : 3;
    static constexpr int kPosCap = kHasSmemBlk ? 1536 : (HasRow4 ? 3072 : 3584);
    static constexpr int kBlkCap = HasRow4 ? 2304 : 2560;
    static constexpr int kCheckSteps = kHasSmemBlk ? 2 : 8;
    static constexpr int kSortCap = kHasSmemBlk ? kMaxCandidateBlocks : kTopK;

    alignas(1024) std::uint8_t q03[4 * kHeads * kHeadDim];   // 16 KB
    alignas(1024) std::uint8_t q4[HasRow4 ? (kHeads * kHeadDim) : 16];
    alignas(256) std::uint8_t w2[4 * kHeads * 8 * 2];        // 2 KB (FP16 [8 x 128])
    union {
        alignas(128) MrKvTile kv[kMathWgs][kStages];
        std::uint32_t merged[kSortCap];
    };
    std::uint64_t full[kMathWgs][kStages];
    std::uint64_t empty[kMathWgs][kStages];
    std::uint32_t vmask[kMathWgs][kStages];
    float weights[kMaxR][kHeads];
    float w2_scale[4];
    float w2_inv[4];
    FoldTable fold;

    std::uint32_t vis[kMaxR];
    std::uint32_t num_vis_blks[kMaxR];
    std::uint32_t last_blk[kMaxR];
    std::uint8_t row_active[kMaxR];
    std::uint8_t need_blk_sel[kMaxR];

    float pos_scores[kMaxR][kPosCap];
    std::uint32_t pos_ids[kMaxR][kPosCap];
    std::uint32_t pos_count[kMaxR];
    select::Threshold pos_th[kMaxR];

    float blk_scores[kHasSmemBlk ? kMaxR : 1][kHasSmemBlk ? kBlkCap : 1];
    std::uint32_t blk_ids[kHasSmemBlk ? kMaxR : 1][kHasSmemBlk ? kBlkCap : 1];
    std::uint32_t blk_count[kMaxR];
    select::Threshold blk_th[kMaxR];

    select::Fast256Scratch fs;  // 6.4 KB shared across all 512 math threads!
    std::uint32_t blk_out_cursor[kMaxR];
    std::int32_t eff_splits;
    std::int32_t split;
    std::int32_t r0;
};

static_assert(sizeof(TmaMrShared<false, false, false>) + 1024 <= 228 * 1024, "TmaMrShared<0,0,0> exceeds 228 KiB SMEM limit");
static_assert(sizeof(TmaMrShared<false, true,  false>) + 1024 <= 228 * 1024, "TmaMrShared<0,1,0> exceeds 228 KiB SMEM limit");
static_assert(sizeof(TmaMrShared<true,  false, true>)  + 1024 <= 228 * 1024, "TmaMrShared<1,0,1> exceeds 228 KiB SMEM limit");
static_assert(sizeof(TmaMrShared<true,  true,  true>)  + 1024 <= 228 * 1024, "TmaMrShared<1,1,1> exceeds 228 KiB SMEM limit");
static_assert(sizeof(TmaMrShared<true,  false, false>) + 1024 <= 228 * 1024, "TmaMrShared<1,0,0> exceeds 228 KiB SMEM limit");
static_assert(sizeof(TmaMrShared<true,  true,  false>) + 1024 <= 228 * 1024, "TmaMrShared<1,1,0> exceeds 228 KiB SMEM limit");

// Note: omit minBlocksPerMultiprocessor so ptxas honors setmaxnreg.inc<112>/dec<32>
// instead of clamping math warpgroups to 96 static registers.
template <bool IsSource, bool SingleSplit, bool HasRow4, bool DirectBlk = false>
__global__ void __launch_bounds__(kMrCtaThreads)
tma4wg_stream_mr_kernel(const __grid_constant__ IndexerFullScanParams p,
                        const uint2* __restrict__ groups,
                        const std::uint32_t* __restrict__ group_count,
                        std::int32_t splits,
                        std::int32_t pos_slot_stride,
                        select::Entry* pos_entries,
                        std::uint32_t* pos_counts,
                        std::int32_t blk_slot_stride,
                        select::Entry* blk_entries,
                        std::uint32_t* blk_counts,
                        const std::uint32_t* __restrict__ dyn_splits_ptr) {
    using Shared = TmaMrShared<IsSource, HasRow4, DirectBlk>;
    constexpr bool kHasSmemBlk = Shared::kHasSmemBlk;
    constexpr int kMaxR = Shared::kMaxR;
    constexpr int kStages = Shared::kStages;
    constexpr int kPosCap = Shared::kPosCap;
    constexpr int kBlkCap = Shared::kBlkCap;
    constexpr int kCheckSteps = Shared::kCheckSteps;
    constexpr int kPosCompactTrigger = kPosCap - kCheckSteps * kMathWgs * kTilePositions;
    constexpr int kPosCompactTarget = kHasSmemBlk ? (kTopK + 128) : (kTopK + 64);
    constexpr int kBlkCompactTrigger = kBlkCap - kCheckSteps * kMathWgs * kBlocksPerTile;
    static_assert(kPosCompactTrigger >= kPosCompactTarget);
    static_assert(!kHasSmemBlk || kBlkCompactTrigger >= kMaxCandidateBlocks + 64);

    const std::uint32_t n_groups = __ldg(group_count);
    std::uint32_t g_idx;
    std::int32_t split;
    std::int32_t eff_splits;
    if constexpr (!SingleSplit) {
        if (dyn_splits_ptr != nullptr) {
            eff_splits = static_cast<std::int32_t>(__ldg(dyn_splits_ptr));
            if (eff_splits < 1) eff_splits = 1;
            g_idx = blockIdx.x / static_cast<std::uint32_t>(eff_splits);
            split = static_cast<std::int32_t>(blockIdx.x % static_cast<std::uint32_t>(eff_splits));
            if (g_idx >= n_groups) return;
        } else {
            eff_splits = splits;
            g_idx = blockIdx.x;
            if (g_idx >= n_groups) return;
            split = static_cast<std::int32_t>(blockIdx.y);
            if (split >= eff_splits) return;
        }
    } else {
        eff_splits = 1;
        g_idx = blockIdx.x;
        if (g_idx >= n_groups) return;
        split = 0;
    }

    const uint2 grp = __ldg(groups + g_idx);
    const std::int32_t r0 = static_cast<std::int32_t>(grp.x);
    const int r_cnt = static_cast<int>(grp.y);
    const int tid = threadIdx.x;

    const std::uint32_t max_cand = IsSource ? static_cast<std::uint32_t>(p.max_cand_blocks) : 0u;
    const std::int32_t req = p.row_requests[r0];
    const bool valid_req = (req >= 0 && req < p.num_reqs);

    extern __shared__ std::uint8_t raw_shared[];
    auto& s = *reinterpret_cast<Shared*>(
        raw_shared + ((1024u - (smem_u32(raw_shared) & 1023u)) & 1023u));

    if (tid == 0) {
        s.eff_splits = eff_splits;
        s.split = split;
        s.r0 = r0;
        s.fold = make_fold_table();
#pragma unroll
        for (int rr = 0; rr < kMaxR; ++rr) {
            s.vis[rr] = 0u;
            s.num_vis_blks[rr] = 0u;
            s.last_blk[rr] = 0u;
            s.row_active[rr] = 0u;
            s.need_blk_sel[rr] = 0u;
            s.pos_count[rr] = 0u;
            s.pos_th[rr] = {0u, 0u};
            s.blk_out_cursor[rr] = 0u;
            if constexpr (kHasSmemBlk) {
                s.blk_count[rr] = 0u;
                s.blk_th[rr] = {0u, 0u};
            }
            if (rr < r_cnt && valid_req) {
                const std::int32_t rr_req = p.row_requests[r0 + rr];
                if (rr_req >= 0 && rr_req < p.num_reqs) {
                    const std::int32_t lim = clamp_causal_limit(
                        p.row_causal_limits[r0 + rr], p.max_pages, p.rows_per_page);
                    if (lim > 0) {
                        const std::uint32_t v = static_cast<std::uint32_t>(lim);
                        const std::uint32_t nb = (v + kCandidateBlockSize - 1u) / kCandidateBlockSize;
                        s.vis[rr] = v;
                        s.num_vis_blks[rr] = nb;
                        s.last_blk[rr] = (v - 1u) >> 3;
                        if (v > static_cast<std::uint32_t>(kTopK)) {
                            s.row_active[rr] = 1u;
                            if constexpr (IsSource) {
                                s.need_blk_sel[rr] = (nb > max_cand) ? 1u : 0u;
                            }
                        }
                    }
                }
            }
        }
    }
    __syncthreads();

    std::uint32_t max_vis = 0u;
    bool any_active = false;
    bool any_need_blk = false;
#pragma unroll
    for (int rr = 0; rr < kMaxR; ++rr) {
        if (rr < r_cnt) {
            if (s.row_active[rr]) {
                any_active = true;
                if (s.vis[rr] > max_vis) max_vis = s.vis[rr];
                if constexpr (IsSource) {
                    if (s.need_blk_sel[rr]) any_need_blk = true;
                }
            } else {
                const std::int32_t row = r0 + rr;
                const std::uint32_t v = s.vis[rr];
                const std::uint32_t nb = s.num_vis_blks[rr];
                if constexpr (SingleSplit) {
                    if (tid < kMathThreads) {
                        std::int32_t* pos_out = p.topk_indices_out + static_cast<std::int64_t>(row) * p.topk_row_stride;
                        std::int32_t* packed_pos =
                            (p.topk_positions_out != nullptr)
                                ? (p.topk_positions_out + static_cast<std::int64_t>(row) * p.topk_pos_row_stride)
                                : nullptr;
                        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < kTopK; i += kMathThreads) {
                            pos_out[i] = (i < v) ? static_cast<std::int32_t>(i) : -1;
                            if (packed_pos != nullptr) packed_pos[i] = (i < v) ? static_cast<std::int32_t>(i) : 0;
                        }
                        if (tid == 0 && p.topk_counts_out != nullptr) {
                            p.topk_counts_out[row] = static_cast<std::int32_t>(v);
                        }
                        if constexpr (IsSource) {
                            std::int32_t* blk_out = p.candidate_blocks_out + static_cast<std::int64_t>(row) * p.cand_row_stride;
                            for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < max_cand; i += kMathThreads) {
                                blk_out[i] = (i < nb) ? static_cast<std::int32_t>(i) : -1;
                            }
                        }
                    }
                } else {
                    if (tid == 0) {
                        const std::size_t slot_idx =
                            static_cast<std::size_t>(row) * static_cast<std::size_t>(eff_splits) +
                            static_cast<std::size_t>(split);
                        const bool emit_bypass = (split == 0) && (p.shard_count <= 1 || p.shard_rank == 0);
                        pos_counts[slot_idx] = emit_bypass ? (kBypassFlag | v) : 0u;
                        if constexpr (IsSource) {
                            blk_counts[slot_idx] = emit_bypass ? (kBypassFlag | nb) : 0u;
                        }
                    }
                }
            }
            if constexpr (!SingleSplit && IsSource) {
                if (s.row_active[rr] && !s.need_blk_sel[rr] && tid == 0) {
                    const std::size_t slot_idx =
                        static_cast<std::size_t>(r0 + rr) * static_cast<std::size_t>(eff_splits) +
                        static_cast<std::size_t>(split);
                    const bool emit_bypass = (split == 0) && (p.shard_count <= 1 || p.shard_rank == 0);
                    blk_counts[slot_idx] = emit_bypass ? (kBypassFlag | s.num_vis_blks[rr]) : 0u;
                }
            }
        }
    }
    if (!any_active) return;

    const std::uint32_t total_tiles = (max_vis + kTilePositions - 1u) / kTilePositions;
    const std::uint32_t shard_count = static_cast<std::uint32_t>(p.shard_count > 1 ? p.shard_count : 1);
    const std::uint32_t shard_rank = static_cast<std::uint32_t>(p.shard_count > 1 ? p.shard_rank : 0);
    const std::uint32_t tiles_per_shard = (total_tiles + shard_count - 1u) / shard_count;
    const std::uint32_t shard_begin = min(total_tiles, shard_rank * tiles_per_shard);
    const std::uint32_t shard_end = min(total_tiles, shard_begin + tiles_per_shard);
    const std::uint32_t shard_tiles = shard_end - shard_begin;
    const std::uint32_t per_split = SingleSplit
                                        ? shard_tiles
                                        : ((shard_tiles + static_cast<std::uint32_t>(eff_splits) - 1u) /
                                           static_cast<std::uint32_t>(eff_splits));
    const std::uint32_t tile_begin =
        SingleSplit ? shard_begin : min(shard_end, shard_begin + static_cast<std::uint32_t>(split) * per_split);
    const std::uint32_t tile_end =
        SingleSplit ? shard_end : min(shard_end, tile_begin + per_split);
    if (tile_begin >= tile_end) {
        if constexpr (!SingleSplit) {
            if (tid == 0) {
#pragma unroll
                for (int rr = 0; rr < kMaxR; ++rr) {
                    if (rr < r_cnt && s.row_active[rr]) {
                        const std::size_t slot_idx =
                            static_cast<std::size_t>(r0 + rr) * static_cast<std::size_t>(eff_splits) +
                            static_cast<std::size_t>(split);
                        pos_counts[slot_idx] = 0u;
                        if constexpr (IsSource) {
                            if (s.need_blk_sel[rr]) blk_counts[slot_idx] = 0u;
                        }
                    }
                }
            }
        }
        return;
    }

    if (tid == kMathThreads) {
#pragma unroll
        for (int w = 0; w < kMathWgs; ++w) {
#pragma unroll
            for (int st = 0; st < kStages; ++st) {
                mbarrier_init(&s.full[w][st], 1u);
                mbarrier_init(&s.empty[w][st], 128u);
            }
        }
        fence_barrier_init();
    }
    __syncthreads();

    if (tid < kMathThreads) {
        const int q_wg = tid >> 7;
        const int q_t = tid & 127;
        if (r_cnt == 1) {
            if (q_wg == 0) {
                build_q_smem_mr(s.q03, s.weights[0], s.fold, p, r0, 0, q_t);
            }
        } else {
            if (q_wg < r_cnt && s.row_active[q_wg]) {
                build_q_smem_mr(s.q03, s.weights[q_wg], s.fold, p, r0 + q_wg, q_wg * kHeads, q_t);
            } else {
                zero_q_smem_mr(s.q03, s.weights[q_wg], q_wg * kHeads, q_t);
            }
            if constexpr (HasRow4) {
                if (r_cnt == 5 && q_wg == 0) {
                    if (s.row_active[4]) {
                        build_q_smem_mr(s.q4, s.weights[4], s.fold, p, r0 + 4, 0, q_t);
                    } else {
                        zero_q_smem_mr(s.q4, s.weights[4], 0, q_t);
                    }
                }
            }
        }
    }
    __syncthreads();

    if (r_cnt > 1) {
        if (tid < 4) {
            float m = 0.0f;
#pragma unroll
            for (int h = 0; h < kHeads; ++h) m = fmaxf(m, fabsf(s.weights[tid][h]));
            if (m > 0.0f) {
                const int e = static_cast<int>((__float_as_uint(m) >> 23) & 0xffu) - 127;
                const int shift = max(-112, min(112, 14 - e));
                s.w2_scale[tid] = __uint_as_float(static_cast<std::uint32_t>(127 + shift) << 23);
                s.w2_inv[tid] = __uint_as_float(static_cast<std::uint32_t>(127 - shift) << 23);
            } else {
                s.w2_scale[tid] = 0.0f;
                s.w2_inv[tid] = 0.0f;
            }
        }
        __syncthreads();

        if (tid < kMathThreads) {
            const std::uint32_t b = static_cast<std::uint32_t>(tid) * 4u;
            const std::uint32_t chunk = b >> 7;
            const std::uint32_t n = (b & 127u) >> 4;
            const std::uint32_t k = (chunk << 3) + ((b & 15u) >> 1);
            std::uint32_t packed = 0u;
            if (n < 4u && static_cast<int>(n) < r_cnt && s.row_active[n] && ((k >> 5) == n)) {
                const float sc = s.w2_scale[n];
                const __half2 h2 =
                    __floats2half2_rn(s.weights[n][k & 31u] * sc, s.weights[n][(k & 31u) + 1u] * sc);
                packed = *reinterpret_cast<const std::uint32_t*>(&h2);
            }
            *reinterpret_cast<std::uint32_t*>(s.w2 + b) = packed;
            fence_proxy_async_shared();
        }
    } else if (tid < 128) {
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
    const std::uint32_t num_steps = (split_tiles + kMathWgs - 1u) / kMathWgs;

    if (tid >= kMathThreads) {
        warpgroup_reg_dealloc<32>();
        const int p_wg = (tid - kMathThreads) >> 5;
        const int lane = tid & 31;
        const std::int32_t* req_pages = resolve_page_table_row(
            p.page_table, p.page_table_row_stride, p.page_table_num_rows, p.req_slot_ids, p.num_reqs, req);
        mr_run_producer_warp<kStages>(
            s.kv[p_wg], s.full[p_wg], s.empty[p_wg], s.vmask[p_wg],
            p, req_pages, page_shift, page_mask, scale_plane_offset,
            chunk_rows, num_chunks, tile_begin, tile_end, max_vis, p_wg, lane);
        return;
    }

    warpgroup_reg_alloc<112>();
    const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
    const int t_in_wg = tid & 127;
    const int warp_in_wg = __shfl_sync(0xffffffffu, t_in_wg >> 5, 0);
    const int lane = tid & 31;
    const int quad = lane & 3;
    const std::uint32_t tok_in_blk = static_cast<std::uint32_t>(lane >> 2);
    const std::uint32_t local0 = static_cast<std::uint32_t>(warp_in_wg * 16) + tok_in_blk;
    const std::uint32_t local1 = local0 + 8u;

    const std::uint32_t first_tile = tile_begin + static_cast<std::uint32_t>(wg);
    const std::uint32_t my_steps = __shfl_sync(
        0xffffffffu,
        (first_tile < tile_end) ? ((tile_end - 1u - first_tile) / kMathWgs + 1u) : 0u,
        0);

    struct StageReg {
        uint4 d0, d1;
        std::uint32_t s0, s1, pos0, pos1;
        bool v0, v1;
    };

    auto load_stage = [&](std::uint32_t st_step, StageReg& out) {
        const std::uint32_t stage = st_step % kStages;
        const std::uint32_t phase = (st_step / kStages) & 1u;
        mbarrier_wait_parity(&s.full[wg][stage], phase);
        const std::uint32_t tile = first_tile + st_step * kMathWgs;
        const std::uint32_t vmask = s.vmask[wg][stage];
        out.pos0 = tile * kTilePositions + local0;
        out.pos1 = out.pos0 + 8u;
        out.v0 = (out.pos0 < max_vis) && (((vmask >> (local0 >> chunk_shift)) & 1u) != 0u);
        out.v1 = (out.pos1 < max_vis) && (((vmask >> (local1 >> chunk_shift)) & 1u) != 0u);
        out.d0 = make_uint4(0u, 0u, 0u, 0u);
        out.d1 = make_uint4(0u, 0u, 0u, 0u);
        out.s0 = 0u;
        out.s1 = 0u;
        const MrKvTile& src = s.kv[wg][stage];
        if (out.v0) {
            out.d0 = *reinterpret_cast<const uint4*>(src.data + local0 * kPackedBytesPerHead + quad * 16);
            out.s0 = src.scales[local0];
        }
        if (out.v1) {
            out.d1 = *reinterpret_cast<const uint4*>(src.data + local1 * kPackedBytesPerHead + quad * 16);
            out.s1 = src.scales[local1];
        }
        fence_proxy_async_shared();
        mbarrier_arrive(&s.empty[wg][stage]);
    };

    // Helper for DirectBlk emission (zero SMEM blk buffering, zero blk compaction!).
    auto emit_direct_blk_pair = [&](int rr, std::uint32_t blk0, float bsc0, std::uint32_t blk1, float bsc1) {
        if constexpr (IsSource && DirectBlk) {
            if (!s.need_blk_sel[rr]) return;
            if (blk0 == s.last_blk[rr]) bsc0 = INFINITY;
            if (blk1 == s.last_blk[rr]) bsc1 = INFINITY;
            const bool ok0 = (bsc0 > -INFINITY);
            const bool ok1 = (bsc1 > -INFINITY);
            if (!ok0 && !ok1) return;
            const std::uint32_t cnt = static_cast<std::uint32_t>(ok0) + static_cast<std::uint32_t>(ok1);
            const std::size_t slot_idx =
                static_cast<std::size_t>(s.r0 + rr) * static_cast<std::size_t>(s.eff_splits) +
                static_cast<std::size_t>(s.split);
            select::Entry* row_be = blk_entries + slot_idx * static_cast<std::size_t>(blk_slot_stride);
            std::uint32_t off = atomicAdd(&s.blk_out_cursor[rr], cnt);
            if (ok0 && ok1 && ((off & 1u) == 0u) && (off + 1u < static_cast<std::uint32_t>(blk_slot_stride))) {
                *reinterpret_cast<uint4*>(row_be + off) = make_uint4(
                    __float_as_uint(bsc0), blk0, __float_as_uint(bsc1), blk1);
            } else {
                if (ok0 && off < static_cast<std::uint32_t>(blk_slot_stride)) {
                    row_be[off++] = select::Entry{bsc0, blk0};
                }
                if (ok1 && off < static_cast<std::uint32_t>(blk_slot_stride)) {
                    row_be[off] = select::Entry{bsc1, blk1};
                }
            }
        }
    };

    // =========================================================================
    // Fast Path A: r_cnt == 1 (High-T Decode: 1 row/req) — lean m64n32k32 loop!
    // =========================================================================
    if (r_cnt == 1) {
        const std::uint64_t q0_base = make_q_descriptor(s.q03, 0);
        const std::uint64_t q0_d[4] = {q0_base, q0_base + 2ull, q0_base + 4ull, q0_base + 6ull};
        float w_reg[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            w_reg[2 * j] = s.weights[0][8 * j + 2 * quad];
            w_reg[2 * j + 1] = s.weights[0][8 * j + 2 * quad + 1];
        }
        const std::uint32_t v_row = s.vis[0];
        const bool need_blk0 = IsSource && (s.need_blk_sel[0] != 0u);
        select::Threshold pos_th_reg{0u, 0u};
        select::Threshold blk_th_reg{0u, 0u};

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
                rs_issue_four_m64n32(acc, a, q0_d);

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
                const float sc0 = sanitize_indexer_score(p0 * ue8m0_to_float(e0));
                const float sc1 = sanitize_indexer_score(p1 * ue8m0_to_float(e1));

                const bool v0 = cur.v0 && (cur.pos0 < v_row);
                const bool v1 = cur.v1 && (cur.pos1 < v_row);
                const bool take0 = (quad == 0);
                const bool take1 = (quad == 1);
                const float score = take0 ? sc0 : sc1;
                const std::uint32_t pos = take0 ? cur.pos0 : cur.pos1;
                const bool want = ((take0 && v0) || (take1 && v1)) &&
                                  select::better(select::order_key(score), pos, pos_th_reg);
                select::warp_append(want, score, pos, &s.pos_count[0], s.pos_scores[0], s.pos_ids[0], lane);

                if constexpr (IsSource) {
                    if (need_blk0) {
                        float b0 = v0 ? sc0 : -INFINITY;
                        float b1 = v1 ? sc1 : -INFINITY;
#pragma unroll
                        for (int o = 4; o < 32; o *= 2) {
                            b0 = fmaxf(b0, __shfl_xor_sync(0xffffffffu, b0, o));
                            b1 = fmaxf(b1, __shfl_xor_sync(0xffffffffu, b1, o));
                        }
                        if constexpr (DirectBlk) {
                            if (lane == 0) {
                                emit_direct_blk_pair(0, cur.pos0 >> 3, b0, cur.pos1 >> 3, b1);
                            }
                        } else {
                            const bool bt0 = (lane == 0);
                            const bool bt1 = (lane == 1);
                            const std::uint32_t blk = (bt0 ? cur.pos0 : cur.pos1) >> 3;
                            float bsc = bt0 ? b0 : b1;
                            if (blk == s.last_blk[0]) bsc = INFINITY;
                            const bool bw = (bt0 || bt1) && (bsc > -INFINITY) &&
                                            select::better(select::order_key(bsc), blk, blk_th_reg);
                            select::warp_append(bw, bsc, blk, &s.blk_count[0], s.blk_scores[0], s.blk_ids[0], lane);
                        }
                    }
                }
                cur = next;
            }

            if (((step % kCheckSteps) == (kCheckSteps - 1u)) && (step + 1u < num_steps)) {
                select::named_barrier(kMathBarrierId, kMathThreads);
                const bool nc_p = (s.pos_count[0] > static_cast<std::uint32_t>(kPosCompactTrigger));
                const bool nc_b = kHasSmemBlk && need_blk0 &&
                                  (s.blk_count[0] > static_cast<std::uint32_t>(kBlkCompactTrigger));
                select::named_barrier(kMathBarrierId, kMathThreads);
                if (nc_p) {
                    select::compact_buffer_fast256_512<kPosCap, kMathBarrierId>(
                        s.pos_scores[0], s.pos_ids[0], s.pos_count[0], s.pos_th[0],
                        kTopK, kPosCompactTarget, s.fs, tid);
                    pos_th_reg = s.pos_th[0];
                }
                if constexpr (kHasSmemBlk) {
                    if (nc_b) {
                        const std::uint32_t bt = min(max_cand + 64u, static_cast<std::uint32_t>(kBlkCompactTrigger));
                        select::compact_buffer_fast256_512<kBlkCap, kMathBarrierId>(
                            s.blk_scores[0], s.blk_ids[0], s.blk_count[0], s.blk_th[0],
                            max_cand, bt, s.fs, tid);
                        blk_th_reg = s.blk_th[0];
                    }
                }
            }
        }
    } else {
        // =====================================================================
        // Fast Path B: r_cnt in 2..5 (DSpark-2/3/4 Verify & Prefill) — shared K!
        // Keep live registers minimal (ZERO spills, ZERO ptxas C7512/C7518!):
        // let raw K die before m64n128k32, and let acc03[64] die before Row-4!
        // =====================================================================
        const std::uint64_t q03_base = make_q_descriptor(s.q03, 0);
        const std::uint64_t w2_base = make_w2_descriptor(s.w2, 0);
        const float inv0 = (quad < 2) ? s.w2_inv[2 * quad] : 0.0f;
        const float inv1 = (quad < 2) ? s.w2_inv[2 * quad + 1] : 0.0f;
        const bool has_row4 = HasRow4 && (r_cnt == 5) && (s.row_active[4] != 0u);

        for (std::uint32_t step = 0u; step < num_steps; ++step) {
            if (step < my_steps) {
                const std::uint32_t stage = step % kStages;
                const std::uint32_t phase = (step / kStages) & 1u;
                mbarrier_wait_parity(&s.full[wg][stage], phase);

                const std::uint32_t tile = first_tile + step * kMathWgs;
                const std::uint32_t vmask = s.vmask[wg][stage];
                const std::uint32_t pos0 = tile * kTilePositions + local0;
                const std::uint32_t pos1 = pos0 + 8u;
                const bool v0 = (pos0 < max_vis) && (((vmask >> (local0 >> chunk_shift)) & 1u) != 0u);
                const bool v1 = (pos1 < max_vis) && (((vmask >> (local1 >> chunk_shift)) & 1u) != 0u);

                std::uint32_t a[4][4];
                float ksc0, ksc1;
                {
                    uint4 d0 = make_uint4(0u, 0u, 0u, 0u);
                    uint4 d1 = make_uint4(0u, 0u, 0u, 0u);
                    std::uint32_t s0 = 0u;
                    std::uint32_t s1 = 0u;
                    const MrKvTile& src = s.kv[wg][stage];
                    if (v0) {
                        d0 = *reinterpret_cast<const uint4*>(src.data + local0 * kPackedBytesPerHead + quad * 16);
                        s0 = src.scales[local0];
                    }
                    if (v1) {
                        d1 = *reinterpret_cast<const uint4*>(src.data + local1 * kPackedBytesPerHead + quad * 16);
                        s1 = src.scales[local1];
                    }
                    fence_proxy_async_shared();
                    mbarrier_arrive(&s.empty[wg][stage]);

                    const std::uint32_t e0 = max_scale_exp(s0);
                    const std::uint32_t e1 = max_scale_exp(s1);
                    const std::uint32_t diff0 = scale_diff_clamped(s0, e0, quad);
                    const std::uint32_t diff1 = scale_diff_clamped(s1, e1, quad);
                    const std::uint32_t l0 = s.fold.lo[diff0], h0 = s.fold.hi[diff0];
                    const std::uint32_t l1 = s.fold.lo[diff1], h1 = s.fold.hi[diff1];

                    const std::uint32_t w0[4] = {d0.x, d0.y, d0.z, d0.w};
                    const std::uint32_t w1[4] = {d1.x, d1.y, d1.z, d1.w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint2 f0 = fold_group8(w0[j], l0, h0);
                        const uint2 f1 = fold_group8(w1[j], l1, h1);
                        a[j][0] = f0.x; a[j][1] = f1.x; a[j][2] = f0.y; a[j][3] = f1.y;
                    }
                    ksc0 = ue8m0_to_float(e0);
                    ksc1 = ue8m0_to_float(e1);
                }

                // Stage 1: Score rows 0..3 via m64n128k32 + fused 8x m64n8k16 FP16 head reduction.
                float reduced[4];
                {
                    float acc03[64];
                    const std::uint64_t q03_d[4] = {q03_base, q03_base + 2ull, q03_base + 4ull, q03_base + 6ull};
                    rs_issue_four_m64n128(acc03, a, q03_d);
                    wgmma_wait_group<0>();
                    rs_relu_reduce_8x_m64n8k16(reduced, acc03, w2_base);
                    wgmma_wait_group<0>();
                }

                // Stage 2 (HasRow4 only): score row 4 after acc03[64] registers are released (ZERO spills!).
                float sc4_0 = 0.0f;
                float sc4_1 = 0.0f;
                if constexpr (HasRow4) {
                    if (has_row4) {
                        const std::uint64_t q4_base = make_q_descriptor(s.q4, 0);
                        const std::uint64_t q4_d[4] = {q4_base, q4_base + 2ull, q4_base + 4ull, q4_base + 6ull};
                        float acc4[16];
                        rs_issue_four_m64n32(acc4, a, q4_d);
                        wgmma_wait_group<0>();

                        float p0 = 0.0f;
                        float p1 = 0.0f;
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int base = 4 * j;
                            const float w_even = s.weights[4][8 * j + 2 * quad];
                            const float w_odd = s.weights[4][8 * j + 2 * quad + 1];
                            p0 = fmaf(w_even, fmaxf(acc4[base], 0.0f), p0);
                            p0 = fmaf(w_odd, fmaxf(acc4[base + 1], 0.0f), p0);
                            p1 = fmaf(w_even, fmaxf(acc4[base + 2], 0.0f), p1);
                            p1 = fmaf(w_odd, fmaxf(acc4[base + 3], 0.0f), p1);
                        }
                        p0 += __shfl_xor_sync(0xffffffffu, p0, 1);
                        p1 += __shfl_xor_sync(0xffffffffu, p1, 1);
                        p0 += __shfl_xor_sync(0xffffffffu, p0, 2);
                        p1 += __shfl_xor_sync(0xffffffffu, p1, 2);
                        sc4_0 = sanitize_indexer_score(p0 * ksc0);
                        sc4_1 = sanitize_indexer_score(p1 * ksc1);
                    }
                }

                float vals[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                bool want_p[4] = {false, false, false, false};
                if (quad < 2) {
                    vals[0] = sanitize_indexer_score(reduced[0] * inv0 * ksc0);
                    vals[1] = sanitize_indexer_score(reduced[1] * inv1 * ksc0);
                    vals[2] = sanitize_indexer_score(reduced[2] * inv0 * ksc1);
                    vals[3] = sanitize_indexer_score(reduced[3] * inv1 * ksc1);
                    const int r_even = 2 * quad;
                    const int r_odd = 2 * quad + 1;
                    if (s.row_active[r_even]) {
                        const std::uint32_t vr = s.vis[r_even];
                        const select::Threshold th = s.pos_th[r_even];
                        if (v0 && pos0 < vr) want_p[0] = select::better(select::order_key(vals[0]), pos0, th);
                        if (v1 && pos1 < vr) want_p[2] = select::better(select::order_key(vals[2]), pos1, th);
                    }
                    if (s.row_active[r_odd]) {
                        const std::uint32_t vr = s.vis[r_odd];
                        const select::Threshold th = s.pos_th[r_odd];
                        if (v0 && pos0 < vr) want_p[1] = select::better(select::order_key(vals[1]), pos0, th);
                        if (v1 && pos1 < vr) want_p[3] = select::better(select::order_key(vals[3]), pos1, th);
                    }
                }

                if (__any_sync(0xffffffffu, want_p[0] | want_p[1] | want_p[2] | want_p[3])) {
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        if (r < r_cnt && s.row_active[r]) {
                            const bool mine = (quad == (r >> 1));
                            const bool w0_r = mine && want_p[r & 1];
                            const bool w1_r = mine && want_p[2 + (r & 1)];
                            const std::uint32_t m0 = __ballot_sync(0xffffffffu, w0_r);
                            const std::uint32_t m1 = __ballot_sync(0xffffffffu, w1_r);
                            const std::uint32_t tot =
                                static_cast<std::uint32_t>(__popc(m0)) + static_cast<std::uint32_t>(__popc(m1));
                            if (tot > 0u) {
                                std::uint32_t base = 0u;
                                if (lane == 0) base = atomicAdd(&s.pos_count[r], tot);
                                base = __shfl_sync(0xffffffffu, base, 0);
                                const std::uint32_t below = (1u << lane) - 1u;
                                const std::uint32_t s0_slot = base + static_cast<std::uint32_t>(__popc(m0 & below));
                                const std::uint32_t s1_slot =
                                    base + static_cast<std::uint32_t>(__popc(m0)) +
                                    static_cast<std::uint32_t>(__popc(m1 & below));
                                if (w0_r && s0_slot < kPosCap) {
                                    s.pos_scores[r][s0_slot] = vals[r & 1];
                                    s.pos_ids[r][s0_slot] = pos0;
                                }
                                if (w1_r && s1_slot < kPosCap) {
                                    s.pos_scores[r][s1_slot] = vals[2 + (r & 1)];
                                    s.pos_ids[r][s1_slot] = pos1;
                                }
                            }
                        }
                    }
                }

                if constexpr (IsSource) {
                    if (any_need_blk) {
                        float bm[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
                        if (quad < 2) {
                            const int r_even = 2 * quad;
                            const int r_odd = 2 * quad + 1;
                            if (s.need_blk_sel[r_even]) {
                                const std::uint32_t vr = s.vis[r_even];
                                if (v0 && pos0 < vr) bm[0] = vals[0];
                                if (v1 && pos1 < vr) bm[2] = vals[2];
                            }
                            if (s.need_blk_sel[r_odd]) {
                                const std::uint32_t vr = s.vis[r_odd];
                                if (v0 && pos0 < vr) bm[1] = vals[1];
                                if (v1 && pos1 < vr) bm[3] = vals[3];
                            }
                        }
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
#pragma unroll
                            for (int o = 4; o < 32; o *= 2) {
                                bm[e] = fmaxf(bm[e], __shfl_xor_sync(0xffffffffu, bm[e], o));
                            }
                        }
                        if constexpr (DirectBlk) {
                            // 4 lanes (lane = 0..3 -> row rr = lane) emit all 4 rows in parallel in 1 call!
                            const float b0_even = __shfl_sync(0xffffffffu, bm[0], lane >> 1);
                            const float b0_odd  = __shfl_sync(0xffffffffu, bm[1], lane >> 1);
                            const float b1_even = __shfl_sync(0xffffffffu, bm[2], lane >> 1);
                            const float b1_odd  = __shfl_sync(0xffffffffu, bm[3], lane >> 1);
                            if (lane < 4) {
                                const float bsc0 = (lane & 1) ? b0_odd : b0_even;
                                const float bsc1 = (lane & 1) ? b1_odd : b1_even;
                                emit_direct_blk_pair(lane, pos0 >> 3, bsc0, pos1 >> 3, bsc1);
                            }
                        } else if (lane < 2) {
                            const int r_even = 2 * lane;
                            const int r_odd = 2 * lane + 1;
                            const std::uint32_t blk0 = pos0 >> 3;
                            const std::uint32_t blk1 = pos1 >> 3;
                            auto emit_blk = [&](int rr, std::uint32_t blk, float bsc) {
                                if (!s.need_blk_sel[rr]) return;
                                if (blk == s.last_blk[rr]) bsc = INFINITY;
                                if (bsc <= -INFINITY) return;
                                if (select::better(select::order_key(bsc), blk, s.blk_th[rr])) {
                                    const std::uint32_t slot = atomicAdd(&s.blk_count[rr], 1u);
                                    if (slot < kBlkCap) {
                                        s.blk_scores[rr][slot] = bsc;
                                        s.blk_ids[rr][slot] = blk;
                                    }
                                }
                            };
                            emit_blk(r_even, blk0, bm[0]);
                            emit_blk(r_even, blk1, bm[2]);
                            emit_blk(r_odd, blk0, bm[1]);
                            emit_blk(r_odd, blk1, bm[3]);
                        }
                    }
                }

                if constexpr (HasRow4) {
                    if (has_row4) {
                        const std::uint32_t v4 = s.vis[4];
                        const bool v4_0 = v0 && (pos0 < v4);
                        const bool v4_1 = v1 && (pos1 < v4);
                        const bool take0 = (quad == 0);
                        const bool take1 = (quad == 1);
                        const float sc = take0 ? sc4_0 : sc4_1;
                        const std::uint32_t pos = take0 ? pos0 : pos1;
                        const bool want4 = ((take0 && v4_0) || (take1 && v4_1)) &&
                                           select::better(select::order_key(sc), pos, s.pos_th[4]);
                        select::warp_append(want4, sc, pos, &s.pos_count[4], s.pos_scores[4], s.pos_ids[4], lane);

                        if constexpr (IsSource) {
                            if (s.need_blk_sel[4]) {
                                float b0 = v4_0 ? sc4_0 : -INFINITY;
                                float b1 = v4_1 ? sc4_1 : -INFINITY;
#pragma unroll
                                for (int o = 4; o < 32; o *= 2) {
                                    b0 = fmaxf(b0, __shfl_xor_sync(0xffffffffu, b0, o));
                                    b1 = fmaxf(b1, __shfl_xor_sync(0xffffffffu, b1, o));
                                }
                                if constexpr (DirectBlk) {
                                    if (lane == 0) {
                                        emit_direct_blk_pair(4, pos0 >> 3, b0, pos1 >> 3, b1);
                                    }
                                } else {
                                    const bool bt0 = (lane == 0);
                                    const bool bt1 = (lane == 1);
                                    const std::uint32_t blk = (bt0 ? pos0 : pos1) >> 3;
                                    float bsc = bt0 ? b0 : b1;
                                    if (blk == s.last_blk[4]) bsc = INFINITY;
                                    const bool bw = (bt0 || bt1) && (bsc > -INFINITY) &&
                                                    select::better(select::order_key(bsc), blk, s.blk_th[4]);
                                    select::warp_append(bw, bsc, blk, &s.blk_count[4], s.blk_scores[4], s.blk_ids[4], lane);
                                }
                            }
                        }
                    }
                }
            }

            if (((step % kCheckSteps) == (kCheckSteps - 1u)) && (step + 1u < num_steps)) {
                select::named_barrier(kMathBarrierId, kMathThreads);
#pragma unroll 1
                for (int rr = 0; rr < r_cnt; ++rr) {
                    if (s.row_active[rr] && s.pos_count[rr] > static_cast<std::uint32_t>(kPosCompactTrigger)) {
                        select::compact_buffer_fast256_512<kPosCap, kMathBarrierId>(
                            s.pos_scores[rr], s.pos_ids[rr], s.pos_count[rr], s.pos_th[rr],
                            kTopK, kPosCompactTarget, s.fs, tid);
                    }
                    if constexpr (kHasSmemBlk) {
                        if (s.need_blk_sel[rr] && s.blk_count[rr] > static_cast<std::uint32_t>(kBlkCompactTrigger)) {
                            const std::uint32_t bt = min(max_cand + 64u, static_cast<std::uint32_t>(kBlkCompactTrigger));
                            select::compact_buffer_fast256_512<kBlkCap, kMathBarrierId>(
                                s.blk_scores[rr], s.blk_ids[rr], s.blk_count[rr], s.blk_th[rr],
                                max_cand, bt, s.fs, tid);
                        }
                    }
                }
            }
        }
    }

    select::named_barrier(kMathBarrierId, kMathThreads);

    // Finalize all active rows with all 512 math threads using 1024-bin fast256.
#pragma unroll 1
    for (int rr = 0; rr < r_cnt; ++rr) {
        if (!s.row_active[rr]) continue;
        const std::int32_t row = s.r0 + rr;
        if constexpr (SingleSplit) {
            std::int32_t* pos_out = p.topk_indices_out + static_cast<std::int64_t>(row) * p.topk_row_stride;
            std::int32_t* packed_pos =
                (p.topk_positions_out != nullptr)
                    ? (p.topk_positions_out + static_cast<std::int64_t>(row) * p.topk_pos_row_stride)
                    : nullptr;
            std::int32_t* packed_cnt = (p.topk_counts_out != nullptr) ? (p.topk_counts_out + row) : nullptr;
            finalize_512_mr<kPosCap, kTopK, true>(
                s.pos_scores[rr], s.pos_ids[rr], s.pos_count[rr], kTopK,
                pos_out, packed_pos, packed_cnt, nullptr, nullptr,
                s.merged, s.fs, tid);

            if constexpr (kHasSmemBlk) {
                std::int32_t* blk_out = p.candidate_blocks_out + static_cast<std::int64_t>(row) * p.cand_row_stride;
                if (!s.need_blk_sel[rr]) {
                    const std::uint32_t nb = s.num_vis_blks[rr];
                    for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < max_cand; i += kMathThreads) {
                        blk_out[i] = (i < nb) ? static_cast<std::int32_t>(i) : -1;
                    }
                    select::named_barrier(kMathBarrierId, kMathThreads);
                } else {
                    finalize_512_mr<kBlkCap, kMaxCandidateBlocks, true>(
                        s.blk_scores[rr], s.blk_ids[rr], s.blk_count[rr], max_cand,
                        blk_out, nullptr, nullptr, nullptr, nullptr,
                        s.merged, s.fs, tid);
                }
            }
        } else {
            const std::size_t slot_idx =
                static_cast<std::size_t>(row) * static_cast<std::size_t>(s.eff_splits) +
                static_cast<std::size_t>(s.split);
            select::Entry* row_pos_entries =
                pos_entries + slot_idx * static_cast<std::size_t>(pos_slot_stride);
            finalize_512_mr<kPosCap, kTopK, false>(
                s.pos_scores[rr], s.pos_ids[rr], s.pos_count[rr],
                static_cast<std::uint32_t>(pos_slot_stride),
                nullptr, nullptr, nullptr,
                row_pos_entries, &pos_counts[slot_idx],
                nullptr, s.fs, tid);

            if constexpr (IsSource) {
                if (s.need_blk_sel[rr]) {
                    if constexpr (DirectBlk) {
                        if (tid == 0) {
                            blk_counts[slot_idx] = min(s.blk_out_cursor[rr], static_cast<std::uint32_t>(blk_slot_stride));
                        }
                    } else {
                        select::Entry* row_blk_entries =
                            blk_entries + slot_idx * static_cast<std::size_t>(blk_slot_stride);
                        finalize_512_mr<kBlkCap, kMaxCandidateBlocks, false>(
                            s.blk_scores[rr], s.blk_ids[rr], s.blk_count[rr],
                            static_cast<std::uint32_t>(blk_slot_stride),
                            nullptr, nullptr, nullptr,
                            row_blk_entries, &blk_counts[slot_idx],
                            nullptr, s.fs, tid);
                    }
                }
            }
        }
    }
}

template <typename KernelFn>
cudaError_t ensure_mr5_smem(KernelFn fn, std::size_t smem_bytes, cudaStream_t stream) {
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

template <bool IsSource, bool SingleSplit, bool HasRow4, bool DirectBlk = false>
cudaError_t launch_mr_impl(const IndexerFullScanParams& params,
                           const uint2* groups,
                           const std::uint32_t* group_count,
                           std::int32_t max_groups,
                           std::int32_t splits,
                           std::int32_t pos_slot_stride,
                           select::Entry* pos_entries,
                           std::uint32_t* pos_counts,
                           std::int32_t blk_slot_stride,
                           select::Entry* blk_entries,
                           std::uint32_t* blk_counts,
                           cudaStream_t stream,
                           const std::uint32_t* dyn_splits_ptr = nullptr,
                           std::int32_t dyn_max_ctas = 0) {
    constexpr std::size_t kSmem = sizeof(TmaMrShared<IsSource, HasRow4, DirectBlk>) + 1024;
    auto fn = tma4wg_stream_mr_kernel<IsSource, SingleSplit, HasRow4, DirectBlk>;
    cudaError_t err = ensure_mr5_smem(fn, kSmem, stream);
    if (err != cudaSuccess) return err;
    const dim3 grid = (!SingleSplit && dyn_splits_ptr != nullptr && dyn_max_ctas > 0)
                          ? dim3(static_cast<unsigned>(dyn_max_ctas), 1u)
                          : dim3(static_cast<unsigned>(max_groups), static_cast<unsigned>(splits));
    const dim3 block(kMrCtaThreads);
    fn<<<grid, block, kSmem, stream>>>(
        params, groups, group_count, splits,
        pos_slot_stride, pos_entries, pos_counts,
        blk_slot_stride, blk_entries, blk_counts,
        (!SingleSplit) ? dyn_splits_ptr : nullptr);
    return cudaGetLastError();
}

}  // namespace

void prepare_tma_mr5_smem_attrs(cudaStream_t stream) {
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const cudaError_t cap_err = cudaStreamIsCapturing(stream, &cap_status);
    if (cap_err == cudaErrorStreamCaptureImplicit ||
        (cap_err == cudaSuccess && cap_status != cudaStreamCaptureStatusNone)) {
        return;
    }
    (void)ensure_mr5_smem(tma4wg_stream_mr_kernel<false, true,  false, false>, sizeof(TmaMrShared<false, false, false>) + 1024, stream);
    (void)ensure_mr5_smem(tma4wg_stream_mr_kernel<false, false, false, false>, sizeof(TmaMrShared<false, false, false>) + 1024, stream);
    (void)ensure_mr5_smem(tma4wg_stream_mr_kernel<false, true,  true,  false>, sizeof(TmaMrShared<false, true,  false>) + 1024, stream);
    (void)ensure_mr5_smem(tma4wg_stream_mr_kernel<false, false, true,  false>, sizeof(TmaMrShared<false, true,  false>) + 1024, stream);
    (void)ensure_mr5_smem(tma4wg_stream_mr_kernel<true,  true,  false, false>, sizeof(TmaMrShared<true,  false, false>) + 1024, stream);
    (void)ensure_mr5_smem(tma4wg_stream_mr_kernel<true,  false, false, false>, sizeof(TmaMrShared<true,  false, false>) + 1024, stream);
    (void)ensure_mr5_smem(tma4wg_stream_mr_kernel<true,  true,  true,  false>, sizeof(TmaMrShared<true,  true,  false>) + 1024, stream);
    (void)ensure_mr5_smem(tma4wg_stream_mr_kernel<true,  false, true,  false>, sizeof(TmaMrShared<true,  true,  false>) + 1024, stream);
    (void)ensure_mr5_smem(tma4wg_stream_mr_kernel<true,  false, false, true>,  sizeof(TmaMrShared<true,  false, true>)  + 1024, stream);
    (void)ensure_mr5_smem(tma4wg_stream_mr_kernel<true,  false, true,  true>,  sizeof(TmaMrShared<true,  true,  true>)  + 1024, stream);
}

cudaError_t launch_build_row_groups(const std::int32_t* row_requests,
                                    const std::int32_t* row_causal_limits,
                                    std::int32_t num_rows,
                                    std::int32_t max_group_size,
                                    void* groups_out,
                                    std::uint32_t* group_count_out,
                                    cudaStream_t stream,
                                    std::int32_t max_dyn_splits) {
    build_row_groups_kernel<<<1, 256, 0, stream>>>(
        row_requests, row_causal_limits, num_rows, max_group_size,
        reinterpret_cast<uint2*>(groups_out), group_count_out, max_dyn_splits);
    return cudaGetLastError();
}

cudaError_t launch_tma_stream_mr5(const IndexerFullScanParams& params,
                                  bool is_source,
                                  const void* groups,
                                  const std::uint32_t* group_count,
                                  std::int32_t max_groups,
                                  std::int32_t splits,
                                  std::int32_t pos_slot_stride,
                                  void* pos_entries,
                                  std::uint32_t* pos_counts,
                                  std::int32_t blk_slot_stride,
                                  void* blk_entries,
                                  std::uint32_t* blk_counts,
                                  cudaStream_t stream,
                                  bool direct_blk,
                                  const std::uint32_t* dyn_splits_ptr,
                                  std::int32_t dyn_max_ctas) {
    const auto* g_ptr = reinterpret_cast<const uint2*>(groups);
    auto* pe = reinterpret_cast<select::Entry*>(pos_entries);
    auto* be = reinterpret_cast<select::Entry*>(blk_entries);
    // HasRow4=true only for R=5 Verify batches; HasRow4=false for Prefill & R<=4
    // (gives 3584-slot SMEM headroom AND 100% bit-exact FP16-w2 parity with G=32 Prefill!).
    const bool use_r5 = (resolve_mr5_max_group(params) == 5);
    const bool sharded = (params.shard_count > 1 && params.local_pos_entries_out != nullptr &&
                          params.local_pos_counts_out != nullptr);
    if (is_source && direct_blk) {
        return use_r5
                   ? launch_mr_impl<true, false, true, true>(params, g_ptr, group_count, max_groups, splits, pos_slot_stride, pe, pos_counts, blk_slot_stride, be, blk_counts, stream, dyn_splits_ptr, dyn_max_ctas)
                   : launch_mr_impl<true, false, false, true>(params, g_ptr, group_count, max_groups, splits, pos_slot_stride, pe, pos_counts, blk_slot_stride, be, blk_counts, stream, dyn_splits_ptr, dyn_max_ctas);
    }
    if (splits <= 1 && sharded && dyn_splits_ptr == nullptr) {
        pe = static_cast<select::Entry*>(params.local_pos_entries_out);
        pos_counts = params.local_pos_counts_out;
        pos_slot_stride = kTopK;
        be = is_source ? static_cast<select::Entry*>(params.local_blk_entries_out) : nullptr;
        blk_counts = is_source ? params.local_blk_counts_out : nullptr;
        blk_slot_stride = is_source ? params.max_cand_blocks : 0;
        splits = 1;
        if (is_source) {
            return use_r5
                       ? launch_mr_impl<true, false, true, false>(params, g_ptr, group_count, max_groups, 1, pos_slot_stride, pe, pos_counts, blk_slot_stride, be, blk_counts, stream)
                       : launch_mr_impl<true, false, false, false>(params, g_ptr, group_count, max_groups, 1, pos_slot_stride, pe, pos_counts, blk_slot_stride, be, blk_counts, stream);
        }
        return use_r5
                   ? launch_mr_impl<false, false, true, false>(params, g_ptr, group_count, max_groups, 1, pos_slot_stride, pe, pos_counts, 0, nullptr, nullptr, stream)
                   : launch_mr_impl<false, false, false, false>(params, g_ptr, group_count, max_groups, 1, pos_slot_stride, pe, pos_counts, 0, nullptr, nullptr, stream);
    }

    if (is_source) {
        if (splits <= 1 && dyn_splits_ptr == nullptr) {
            return use_r5
                       ? launch_mr_impl<true, true, true, false>(params, g_ptr, group_count, max_groups, 1, 0, nullptr, nullptr, 0, nullptr, nullptr, stream)
                       : launch_mr_impl<true, true, false, false>(params, g_ptr, group_count, max_groups, 1, 0, nullptr, nullptr, 0, nullptr, nullptr, stream);
        }
        return use_r5
                   ? launch_mr_impl<true, false, true, false>(params, g_ptr, group_count, max_groups, splits, pos_slot_stride, pe, pos_counts, blk_slot_stride, be, blk_counts, stream, dyn_splits_ptr, dyn_max_ctas)
                   : launch_mr_impl<true, false, false, false>(params, g_ptr, group_count, max_groups, splits, pos_slot_stride, pe, pos_counts, blk_slot_stride, be, blk_counts, stream, dyn_splits_ptr, dyn_max_ctas);
    }
    if (splits <= 1 && dyn_splits_ptr == nullptr) {
        return use_r5
                   ? launch_mr_impl<false, true, true, false>(params, g_ptr, group_count, max_groups, 1, 0, nullptr, nullptr, 0, nullptr, nullptr, stream)
                   : launch_mr_impl<false, true, false, false>(params, g_ptr, group_count, max_groups, 1, 0, nullptr, nullptr, 0, nullptr, nullptr, stream);
    }
    return use_r5
               ? launch_mr_impl<false, false, true, false>(params, g_ptr, group_count, max_groups, splits, pos_slot_stride, pe, pos_counts, 0, nullptr, nullptr, stream, dyn_splits_ptr, dyn_max_ctas)
               : launch_mr_impl<false, false, false, false>(params, g_ptr, group_count, max_groups, splits, pos_slot_stride, pe, pos_counts, 0, nullptr, nullptr, stream, dyn_splits_ptr, dyn_max_ctas);
}

}  // namespace keel_deepseek_v41::indexer
