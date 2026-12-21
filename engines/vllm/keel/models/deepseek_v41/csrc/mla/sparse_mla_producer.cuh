#pragma once

// Record gather shared by the decoded-tile families: a producer warpgroup
// issues committed SWA key transfers before the lanes for current keys wait
// and issue theirs. Then it reads the top-k count, resolves the long-range
// addresses (top-k position, page ID, row) in one parallel pass, and gathers the
// long-range tiles. bulk: one copy per record plane from the first 64
// threads and one expect_tx per tile; cp_async: two threads per key copy
// 16-byte pieces and arrive through the cp.async completion mechanism.

#include "sparse_mla_reduce.cuh"

namespace deepseek_v41::kernels::sm90a::sparse_mla {

inline constexpr int kProducerNamedBarrier = 15;

// ---- producer ---------------------------------------------------------------

// Long-range record addresses of this split: top-k position, then page ID,
// then (page, row) into the table. The count and the positions of the split's
// range for a full top-k (the common case) are read together, so a full
// top-k costs one dependent level less; otherwise the positions are re-read
// for the actual range. page_ids (request metadata, not written by the
// preceding grid) is fetched by the caller before the wait.
template <int ProducerBase, bool SwaLast = false>
__device__ void resolve_long_table(const SparseMlaInputs& in, RowPlan& plan, std::uint32_t row, std::uint32_t split,
                                   std::uint32_t splits, const std::uint32_t* page_ids, uint2* table,
                                   std::uint32_t& long_first) {
    const int pt = threadIdx.x - ProducerBase;
    constexpr std::uint32_t kFullTiles = kSparseMlaTopK / kTileKeys;
    std::uint32_t guess_begin_tile, guess_end_tile;
    split_long_tiles<SwaLast>(kFullTiles, split, splits, guess_begin_tile, guess_end_tile);
    const std::uint32_t guess_first = guess_begin_tile * kTileKeys;
    const std::uint32_t guess_end = guess_end_tile * kTileKeys;
    const std::uint32_t* topk = in.topk_positions.row(row);
    constexpr int kPerThread = kSparseMlaTopK / kWarpgroup;
    std::uint32_t position[kPerThread];
    std::uint32_t count;
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(count) : "l"(in.topk_counts + row) : "memory");
    #pragma unroll
    for (int i = 0; i < kPerThread; ++i) {
        const std::uint32_t j = guess_first + pt + kWarpgroup * i;
        position[i] = j < guess_end ? load_global(topk + j) : 0u;
    }
    const std::int32_t raw_count = static_cast<std::int32_t>(count);
    plan.long_count = raw_count > 0 ? min_u32(static_cast<std::uint32_t>(raw_count), kSparseMlaTopK) : 0u;
    const std::uint32_t long_tiles = (plan.long_count + kTileKeys - 1) / kTileKeys;
    split_long_tiles<SwaLast>(long_tiles, split, splits, plan.long_begin, plan.long_end);
    if (plan.long_end <= plan.long_begin) return;
    long_first = plan.long_begin * kTileKeys;
    const std::uint32_t last = min_u32(plan.long_end * kTileKeys, plan.long_count);
    const std::uint32_t n = last - long_first;
    if (long_first != guess_first) {
        #pragma unroll
        for (int i = 0; i < kPerThread; ++i) {
            const std::uint32_t j = pt + kWarpgroup * i;
            position[i] = j < n ? load_global(topk + long_first + j) : 0u;
        }
    }
    const std::uint32_t ratio = in.long_kv == SparseMlaLongKv::c2 ? 2u : 1u;
    const std::uint32_t rows_per_page = in.pages.tokens_per_page / ratio;
    const std::uint32_t page_count = in.pages.requests[plan.bound.request].page_count;
    std::uint32_t page[kPerThread];
    #pragma unroll
    for (int i = 0; i < kPerThread; ++i) {
        const std::uint32_t j = pt + kWarpgroup * i;
        std::uint32_t p = 0xffffffffu;
        if (j < n) {
            const std::uint32_t p_idx = position[i] / rows_per_page;
            if (p_idx < page_count) {
                const std::uint32_t cand = load_global(page_ids + p_idx);
                if (cand < in.latent.num_pages) p = cand;
            }
        }
        page[i] = p;
    }
    #pragma unroll
    for (int i = 0; i < kPerThread; ++i) {
        const std::uint32_t j = pt + kWarpgroup * i;
        if (j < n) table[j] = make_uint2(page[i], position[i] % rows_per_page);
    }
    named_barrier(kProducerNamedBarrier, kWarpgroup);
}

template <int ProducerBase, int Stages, Load Gather, bool SwaLast = false>
__device__ void gather_records(const SparseMlaInputs& in, RowPlan plan, std::uint32_t row, std::uint32_t split,
                           std::uint32_t splits, std::uint8_t* stages, uint2* table, std::uint64_t* full,
                           std::uint64_t* empty) {
    const int pt = threadIdx.x - ProducerBase;
    const auto history = in.swa_history[plan.bound.request].ring;
    const auto current = in.swa_current[plan.bound.request].ring;
    std::uint32_t long_first = 0;
    const std::uint32_t* page_ids = nullptr;
    const bool has_long = plan.bound.valid() && request_has_long_kv(in, plan.bound.request);
    if (has_long) {
        const std::uint64_t address = reinterpret_cast<std::uint64_t>(&in.pages.requests[plan.bound.request].page_ids);
        std::uint64_t v;
        asm volatile("ld.global.u64 %0, [%1];" : "=l"(v) : "l"(address) : "memory");
        page_ids = reinterpret_cast<const std::uint32_t*>(v);
    }
    for (std::uint32_t lt = 0;; ++lt) {
        if (lt == plan.swa_tiles()) {
            wait_prerequisite_grid();
            if (has_long) {
                resolve_long_table<ProducerBase, SwaLast>(in, plan, row, split, splits, page_ids, table, long_first);
            }
        }
        if (lt >= plan.tiles()) break;
        const int stage_index = lt % Stages;
        const TileInfo tile = plan.tile(lt);
        if (lt >= Stages) mbarrier_wait(empty + stage_index, ((lt / Stages) - 1) & 1);
        TRACE_POINT(pt == 0, 10, lt);
        std::uint8_t* stage = stages + stage_index * kStageBytes;
        const int stride = tile.long_range ? kLongStride : kSwaStride;
        const std::uint32_t data_bytes = tile.long_range ? kLongDataBytes : kSwaDataBytes;
        const std::uint32_t scale_bytes = tile.long_range ? kLongScaleBytes : kSwaScaleBytes;
        const int key = Gather == Load::bulk ? pt : pt / 2;
        const std::uint32_t j = tile.first + key;
        const bool valid = static_cast<std::uint32_t>(key) < tile.valid;
        const auto history_keys = plan.swa.history_count();
        const bool current_key = valid && !tile.long_range && j >= history_keys;
        const std::uint8_t* data = nullptr;
        const std::uint8_t* scales = nullptr;
        if (valid && !current_key) {
            if (tile.long_range) {
                const uint2 e = table[j - long_first];
                if (e.x < in.latent.num_pages) {
                    const auto r = in.latent.page(e.x).row(e.y);
                    data = r.data;
                    scales = r.scales;
                }
            } else {
                const auto r = history.row(history.layout.slot_for_position(plan.swa.history_begin + j));
                data = r.data;
                scales = r.scales;
            }
        }
        // Count all transfers before either set of issuing lanes runs.
        if constexpr (Gather == Load::bulk) {
            __shared__ std::uint32_t bulk_warp_tx[2];
            const bool zero_invalid = valid && !current_key && data == nullptr;
            if (zero_invalid) {
                for (std::uint32_t b = 0; b < data_bytes; b += 16) {
                    *reinterpret_cast<uint4*>(stage + key * stride + b) = make_uint4(0, 0, 0, 0);
                }
                for (std::uint32_t b = 0; b < scale_bytes; b += 16) {
                    *reinterpret_cast<uint4*>(stage + kStageDataBytes + key * kScaleStride + b) =
                        make_uint4(0, 0, 0, 0);
                }
            }
            if (tile.valid < kTileKeys) {
                for (std::uint32_t k = tile.valid + pt / 2; k < kTileKeys; k += kWarpgroup / 2) {
                    for (std::uint32_t b = (pt % 2) * 16; b < data_bytes; b += 32) {
                        *reinterpret_cast<uint4*>(stage + k * stride + b) = make_uint4(0, 0, 0, 0);
                    }
                    *reinterpret_cast<uint4*>(stage + kStageDataBytes + k * kScaleStride + 16 * (pt % 2)) =
                        make_uint4(0, 0, 0, 0);
                }
            }
            if (tile.valid < kTileKeys || __any_sync(0xffffffffu, zero_invalid)) {
                fence_proxy_async_shared();
            }
            if (pt < 64) {
                const std::uint32_t w_cnt =
                    __popc(__ballot_sync(0xffffffffu, valid && (data != nullptr || current_key)));
                if ((pt & 31) == 0) bulk_warp_tx[pt >> 5] = w_cnt;
            }
            named_barrier(kProducerNamedBarrier, kWarpgroup);
            if (pt == 0) {
                const std::uint32_t total_tx = bulk_warp_tx[0] + bulk_warp_tx[1];
                mbarrier_arrive_expect_tx(full + stage_index, total_tx * (data_bytes + scale_bytes));
            }
            named_barrier(kProducerNamedBarrier, kWarpgroup);
        }
        auto issue = [&](const std::uint8_t* src, const std::uint8_t* src_scales) {
            std::uint8_t* dst = stage + key * stride;
            std::uint8_t* scale_dst = stage + kStageDataBytes + key * kScaleStride;
            if constexpr (Gather == Load::bulk) {
                bulk_load(dst, src, data_bytes, full + stage_index);
                bulk_load(scale_dst, src_scales, scale_bytes, full + stage_index);
            } else {
                const int half = pt % 2;
                for (std::uint32_t b = half * 16; b < data_bytes; b += 32) cp_async16(dst + b, src + b);
                if (16 * half < static_cast<int>(scale_bytes)) cp_async16(scale_dst + 16 * half, src_scales + 16 * half);
                cp_async_arrive(full + stage_index);
            }
        };
        // Let committed keys issue before any lane of a mixed warp waits.
        if (data != nullptr) issue(data, scales);
        if (current_key) {
            wait_prerequisite_grid();
            const auto r = current.row(current.layout.slot_for_position(plan.swa.current_begin + j - history_keys));
            issue(r.data, r.scales);
        }
        TRACE_POINT(pt == 0, 11, lt);
        if constexpr (Gather == Load::cp_async) {
            if (!valid || (data == nullptr && !current_key)) {
                const int half = pt % 2;
                std::uint8_t* dst = stage + key * stride;
                std::uint8_t* scale_dst = stage + kStageDataBytes + key * kScaleStride;
                for (std::uint32_t b = half * 16; b < data_bytes; b += 32) {
                    *reinterpret_cast<uint4*>(dst + b) = make_uint4(0, 0, 0, 0);
                }
                *reinterpret_cast<uint4*>(scale_dst + 16 * half) = make_uint4(0, 0, 0, 0);
                mbarrier_arrive(full + stage_index);
            }
        }
    }
}

}  // namespace deepseek_v41::kernels::sm90a::sparse_mla
