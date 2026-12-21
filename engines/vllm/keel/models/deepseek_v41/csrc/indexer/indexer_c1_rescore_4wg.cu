// SM90a 4-Warpgroup Direct-Register Lightning Indexer C1 candidate-only rescore kernel.
//
// Each CTA runs 4 math warpgroups (512 threads, full 128 regs/thread, ~54 KB SMEM)
// loading sparse candidate 8-token K blocks directly from L2/HBM into registers
// with double-buffered WGMMA overlap (`m64n32k32.f32.e4m3.e4m3`), eliminating TMA
// serial-issue bottlenecks on scattered Layer-20 candidate blocks while saturating
// all 4 SM Tensor Core pipelines with zero workspace for B > 66.

#include "indexer/indexer_c1_rescore.h"
#include "indexer/indexer_select.cuh"
#include "indexer/indexer_tp_device.cuh"
#include "indexer/indexer_wgmma.cuh"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <unordered_set>

namespace keel_deepseek_v41::indexer {
namespace {

inline constexpr int kMaxCachedBlocks = 2048;
inline constexpr int kMathWgs = 4;
inline constexpr int kMathThreads = kMathWgs * 128;  // 512
inline constexpr int kPosCap = 4096;

__device__ __forceinline__ int ctz_u32(std::uint32_t v) {
    return __ffs(static_cast<int>(v)) - 1;
}

__device__ void build_q_smem_4wg(std::uint8_t* q_panel,
                                 float* weights_smem,
                                 const FoldTable& fold,
                                 const IndexerC1RescoreParams& p,
                                 std::int32_t row,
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

    *reinterpret_cast<uint4*>(q_panel + swizzle128(head, 32 * k_step)) =
        make_uint4(out[0], out[1], out[2], out[3]);
    *reinterpret_cast<uint4*>(q_panel + swizzle128(head, 32 * k_step + 16)) =
        make_uint4(out[4], out[5], out[6], out[7]);

    if (k_step == 0) {
        weights_smem[head] = w_row[head] * ue8m0_to_float(emax);
    }
}

struct Direct4WgRescoreShared {
    alignas(1024) std::uint8_t q[kHeads * kHeadDim];  // 4 KB
    float weights[kHeads];
    FoldTable fold;

    std::uint32_t valid_blocks[kMaxCachedBlocks];  // 8 KB
    union {
        std::int32_t valid_phys[kMaxCachedBlocks];  // 8 KB (scoring phase)
        struct {
            std::uint32_t merged[kTopK];            // 2 KB (finalize phase)
            std::uint32_t sort_scratch[kTopK];      // 2 KB
        } final_sort;
    };
    std::uint32_t valid_block_count;

    float pos_scores[kPosCap];        // 16 KB
    std::uint32_t pos_ids[kPosCap];   // 16 KB
    std::uint32_t pos_count;
    select::Threshold pos_th;
    select::Scratch scratch;          // 1 KB
    std::uint32_t out_cursor;
};

struct RawTile4Wg {
    uint4 d0;
    uint4 d1;
    std::uint32_t s0;
    std::uint32_t s1;
    std::uint32_t pos0;
    std::uint32_t pos1;
    bool valid0;
    bool valid1;
};

template <bool UseLdg>
__device__ __forceinline__ void load_k_block_direct(const IndexerC1RescoreParams& p,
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
    const auto* d_ptr = reinterpret_cast<const uint4*>(
        page_ptr + static_cast<std::int64_t>(in_page) * kPackedBytesPerHead + cq * 16);
    const auto* s_ptr = reinterpret_cast<const std::uint32_t*>(
        page_ptr + scale_plane_offset + static_cast<std::int64_t>(in_page) * 4);
    if constexpr (UseLdg) {
        out_data = *d_ptr;
        out_scale = *s_ptr;
    } else {
        out_data = ldcs_u4(d_ptr);
        out_scale = ldcs_u32(s_ptr);
    }
}

__device__ void finalize_4wg_to_out(const float* scores,
                                    const std::uint32_t* ids,
                                    std::uint32_t total,
                                    std::int32_t* out_row,
                                    std::int32_t* packed_pos_row,
                                    std::int32_t* packed_cnt_out,
                                    std::uint32_t* merged_s,
                                    std::uint32_t* sort_scratch_s,
                                    select::Scratch& scratch,
                                    std::uint32_t* cursor,
                                    int tid,
                                    int lane) {
    constexpr int kPerThread = kPosCap / kMathThreads;  // 8
    static_assert(kPosCap % kMathThreads == 0);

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
    if (total > kTopK) {
        th = select::register_threshold<kPerThread>(key, id, kTopK, scratch, tid, kMathThreads, 0);
    }
    if (tid == 0) *cursor = 0u;
    __syncthreads();

#pragma unroll
    for (int j = 0; j < kPerThread; ++j) {
        const bool want = key[j] != 0u && (total <= kTopK || select::kept(key[j], id[j], th));
        const std::uint32_t mask = __ballot_sync(0xffffffffu, want);
        if (mask) {
            const int leader = __ffs(mask) - 1;
            std::uint32_t base = 0u;
            if (lane == leader) base = atomicAdd(cursor, static_cast<std::uint32_t>(__popc(mask)));
            base = __shfl_sync(0xffffffffu, base, leader);
            if (want) {
                const std::uint32_t o = base + __popc(mask & ((1u << lane) - 1u));
                if (o < kTopK) merged_s[o] = id[j];
            }
        }
    }
    __syncthreads();

    const std::uint32_t kept = min(*cursor, static_cast<std::uint32_t>(kTopK));
    select::cta_sort<kTopK>(merged_s, sort_scratch_s, kept, tid, kMathThreads, 0);
    for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < kTopK; i += kMathThreads) {
        out_row[i] = (i < kept) ? static_cast<std::int32_t>(merged_s[i]) : -1;
        if (packed_pos_row != nullptr) {
            packed_pos_row[i] = (i < kept) ? static_cast<std::int32_t>(merged_s[i]) : 0;
        }
    }
    if (tid == 0 && packed_cnt_out != nullptr) {
        *packed_cnt_out = static_cast<std::int32_t>(kept);
    }
}

__device__ void finalize_4wg_to_split(const float* scores,
                                      const std::uint32_t* ids,
                                      std::uint32_t total,
                                      std::uint32_t keep,
                                      select::Entry* slot_entries,
                                      std::uint32_t* slot_count_out,
                                      select::Scratch& scratch,
                                      std::uint32_t* cursor,
                                      int tid,
                                      int lane) {
    constexpr int kPerThread = kPosCap / kMathThreads;  // 8
    static_assert(kPosCap % kMathThreads == 0);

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
        th = select::register_threshold<kPerThread>(key, id, keep, scratch, tid, kMathThreads, 0);
    }
    if (tid == 0) *cursor = 0u;
    __syncthreads();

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
                if (o < keep) slot_entries[o] = select::Entry{select::key_score(key[j]), id[j]};
            }
        }
    }
    __syncthreads();
    if (tid == 0) *slot_count_out = min(*cursor, keep);
}

template <bool SingleSplit, bool UseLdg>
__global__ void __launch_bounds__(kMathThreads, 1)
rescore_4wg_direct_kernel(const __grid_constant__ IndexerC1RescoreParams p,
                          std::int32_t splits,
                          std::int32_t split_stride,
                          select::Entry* __restrict__ split_entries,
                          std::uint32_t* __restrict__ split_counts) {
    constexpr int kCheckSteps = 8;
    constexpr int kPosCompactTrigger = kPosCap - kCheckSteps * kMathWgs * kTilePositions;  // 2048
    constexpr int kPosCompactTarget = kTopK + 128;                                       // 640
    static_assert(kPosCompactTrigger >= kPosCompactTarget);

    extern __shared__ std::uint8_t raw_shared[];
    auto& s = *reinterpret_cast<Direct4WgRescoreShared*>(
        raw_shared + ((1024u - (smem_u32(raw_shared) & 1023u)) & 1023u));

    const int tid = threadIdx.x;
    const int wg = tid >> 7;
    const int t_in_wg = tid & 127;
    const int warp_in_wg = __shfl_sync(0xffffffffu, t_in_wg >> 5, 0);
    const int lane = tid & 31;
    const int quad = lane & 3;
    const std::uint32_t tok_in_blk = static_cast<std::uint32_t>(lane >> 2);

    const std::int32_t row = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t split = SingleSplit ? 0 : static_cast<std::int32_t>(blockIdx.y);
    if (row >= p.num_rows) return;
    if constexpr (!SingleSplit) {
        if (split >= splits) return;
    }

    const std::size_t slot_idx = SingleSplit
                                     ? 0u
                                     : (static_cast<std::size_t>(row) * static_cast<std::size_t>(splits) +
                                        static_cast<std::size_t>(split));
    select::Entry* row_split_entries =
        SingleSplit ? nullptr : (split_entries + slot_idx * static_cast<std::size_t>(split_stride));

    std::int32_t* out_row =
        SingleSplit ? (p.topk_indices_out + static_cast<std::int64_t>(row) * p.topk_row_stride) : nullptr;
    std::int32_t* packed_pos_row =
        (SingleSplit && p.topk_positions_out != nullptr)
            ? (p.topk_positions_out + static_cast<std::int64_t>(row) * p.topk_pos_row_stride)
            : nullptr;
    std::int32_t* packed_cnt_out =
        (SingleSplit && p.topk_counts_out != nullptr) ? (p.topk_counts_out + row) : nullptr;

    const std::int32_t raw_lim = p.row_causal_limits[row];
    const std::int64_t lim_cap64 =
        static_cast<std::int64_t>(p.max_pages) * static_cast<std::int64_t>(p.tokens_per_page);
    const std::int32_t lim_cap = (lim_cap64 >= static_cast<std::int64_t>(INT32_MAX))
                                     ? INT32_MAX
                                     : static_cast<std::int32_t>(lim_cap64);
    const std::int32_t causal_limit = (raw_lim <= 0 || lim_cap <= 0) ? 0 : (raw_lim > lim_cap ? lim_cap : raw_lim);
    const std::int32_t req = p.row_requests[row];

    auto emit_empty = [&]() {
        if constexpr (SingleSplit) {
            for (int i = tid; i < kTopK; i += kMathThreads) {
                out_row[i] = -1;
                if (packed_pos_row != nullptr) packed_pos_row[i] = 0;
            }
            if (tid == 0 && packed_cnt_out != nullptr) *packed_cnt_out = 0;
        } else {
            if (tid == 0) split_counts[slot_idx] = 0u;
        }
    };

    if (causal_limit <= 0 || p.max_cand_blocks <= 0 || req < 0 || req >= p.num_reqs) {
        emit_empty();
        return;
    }

    const std::int32_t shard_count = (p.shard_count > 1) ? p.shard_count : 1;
    const std::int32_t shard_rank = (p.shard_count > 1) ? p.shard_rank : 0;
    const std::int32_t shard_chunk = (p.max_cand_blocks + shard_count - 1) / shard_count;
    const std::int32_t shard_begin = std::min<std::int32_t>(p.max_cand_blocks, shard_rank * shard_chunk);
    const std::int32_t shard_end = std::min<std::int32_t>(p.max_cand_blocks, shard_begin + shard_chunk);
    const std::int32_t shard_len = shard_end - shard_begin;
    const std::int32_t chunk = SingleSplit ? shard_len : ((shard_len + splits - 1) / splits);
    const std::int32_t blk_begin =
        SingleSplit ? shard_begin : std::min<std::int32_t>(shard_end, shard_begin + split * chunk);
    const std::int32_t blk_end =
        SingleSplit ? shard_end : std::min<std::int32_t>(shard_end, blk_begin + chunk);
    const std::int32_t slice_len = blk_end - blk_begin;
    if (slice_len <= 0) {
        emit_empty();
        return;
    }

    if (tid == 0) {
        s.fold = make_fold_table();
        s.valid_block_count = 0u;
        s.pos_count = 0u;
        s.pos_th = {0u, 0u};
        s.out_cursor = 0u;
    }
    __syncthreads();

    const std::uint32_t tpp = static_cast<std::uint32_t>(p.tokens_per_page);
    const std::uint32_t page_shift = static_cast<std::uint32_t>(ctz_u32(tpp));
    const std::uint32_t page_mask = tpp - 1u;
    const std::int64_t scale_plane_offset = static_cast<std::int64_t>(tpp) * kPackedBytesPerHead;
    const std::uint32_t lim_u32 = static_cast<std::uint32_t>(causal_limit);
    const std::int32_t max_valid_block = (causal_limit + kCandidateBlockSize - 1) / kCandidateBlockSize;
    const std::int32_t* cand_row = p.candidate_blocks + static_cast<std::int64_t>(row) * p.cand_row_stride;
    const std::int32_t* req_pages = rescore_resolve_page_table_row(
    p.page_table, p.page_table_row_stride, p.page_table_num_rows, p.req_slot_ids, p.num_reqs, req);

    const std::int32_t padded = (slice_len + kMathThreads - 1) / kMathThreads * kMathThreads;
    for (std::int32_t i = tid; i < padded; i += kMathThreads) {
        std::int32_t b = -1;
        std::int32_t phys = -1;
        bool ok = false;
        if (i < slice_len) {
            b = cand_row[blk_begin + i];
            if (b >= 0 && b < max_valid_block) {
                const std::uint32_t page_idx = (static_cast<std::uint32_t>(b) * kCandidateBlockSize) >> page_shift;
                if (page_idx < static_cast<std::uint32_t>(p.max_pages)) {
                    phys = rescore_load_phys_page(req_pages, page_idx, p.max_pages);
                    ok = (phys >= 0 && phys < p.num_pages);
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
                s.valid_phys[slot] = phys;
            }
        }
    }
    if (tid < 128) {
        build_q_smem_4wg(s.q, s.weights, s.fold, p, row, tid);
        fence_proxy_async_shared();
    }
    __syncthreads();

    const std::uint32_t n_blocks = s.valid_block_count;
    if (n_blocks == 0u) {
        emit_empty();
        return;
    }

    if constexpr (SingleSplit) {
        if (n_blocks <= static_cast<std::uint32_t>(kTopK / kCandidateBlockSize)) {
            const std::uint32_t total_slots = n_blocks * kCandidateBlockSize;
            const std::uint32_t padded_slots =
                (total_slots + kMathThreads - 1u) / kMathThreads * kMathThreads;
            for (std::uint32_t idx = static_cast<std::uint32_t>(tid); idx < padded_slots; idx += kMathThreads) {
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
                    if (lane == leader) base = atomicAdd(&s.out_cursor, static_cast<std::uint32_t>(__popc(mask)));
                    base = __shfl_sync(0xffffffffu, base, leader);
                    if (ok) {
                        const std::uint32_t o = base + __popc(mask & ((1u << lane) - 1u));
                        if (o < kTopK) s.final_sort.merged[o] = pos;
                    }
                }
            }
            __syncthreads();
            const std::uint32_t kept = min(s.out_cursor, static_cast<std::uint32_t>(kTopK));
            select::cta_sort<kTopK>(s.final_sort.merged, s.final_sort.sort_scratch, kept, tid, kMathThreads, 0);
            for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < kTopK; i += kMathThreads) {
                out_row[i] = (i < kept) ? static_cast<std::int32_t>(s.final_sort.merged[i]) : -1;
                if (packed_pos_row != nullptr) {
                    packed_pos_row[i] = (i < kept) ? static_cast<std::int32_t>(s.final_sort.merged[i]) : 0;
                }
            }
            if (tid == 0 && packed_cnt_out != nullptr) *packed_cnt_out = static_cast<std::int32_t>(kept);
            return;
        }
    }

    std::uint64_t q_desc[4];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) q_desc[ks] = make_q_descriptor(s.q, ks);

    float w_reg[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        w_reg[2 * j] = s.weights[8 * j + 2 * quad];
        w_reg[2 * j + 1] = s.weights[8 * j + 2 * quad + 1];
    }

    const std::uint32_t total_tiles = (n_blocks + kBlocksPerTile - 1u) / kBlocksPerTile;
    const std::uint32_t num_steps = (total_tiles + kMathWgs - 1u) / kMathWgs;
    const bool pos_direct = (!SingleSplit) &&
                            (total_tiles * kTilePositions <= static_cast<std::uint32_t>(split_stride));

    const std::uint32_t first_tile = static_cast<std::uint32_t>(wg);
    const std::uint32_t my_steps =
        (first_tile < total_tiles) ? ((total_tiles - 1u - first_tile) / kMathWgs + 1u) : 0u;

    auto direct_load = [&](std::uint32_t tile, RawTile4Wg& raw) {
        const std::uint32_t idx0 = tile * kBlocksPerTile + static_cast<std::uint32_t>(2 * warp_in_wg);
        const std::uint32_t idx1 = idx0 + 1u;
        const bool ok0 = idx0 < n_blocks;
        const bool ok1 = idx1 < n_blocks;
        const std::uint32_t b0 = ok0 ? s.valid_blocks[idx0] : 0u;
        const std::int32_t ph0 = ok0 ? s.valid_phys[idx0] : 0;
        const std::uint32_t b1 = ok1 ? s.valid_blocks[idx1] : 0u;
        const std::int32_t ph1 = ok1 ? s.valid_phys[idx1] : 0;
        load_k_block_direct<UseLdg>(p, page_mask, scale_plane_offset, b0, ph0, ok0,
                                    tok_in_blk, lim_u32, quad,
                                    raw.pos0, raw.valid0, raw.d0, raw.s0);
        load_k_block_direct<UseLdg>(p, page_mask, scale_plane_offset, b1, ph1, ok1,
                                    tok_in_blk, lim_u32, quad,
                                    raw.pos1, raw.valid1, raw.d1, raw.s1);
    };

    RawTile4Wg raw[2];
    if (my_steps > 0u) direct_load(first_tile, raw[0]);
    if (my_steps > 1u) direct_load(first_tile + kMathWgs, raw[1]);

    select::Threshold pos_th_reg{0u, 0u};

    for (std::uint32_t step0 = 0u; step0 < num_steps; step0 += 2u) {
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const std::uint32_t step = step0 + static_cast<std::uint32_t>(u);
            if (step < my_steps) {
                const RawTile4Wg& cur = raw[u];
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

                const std::uint32_t pos0_save = cur.pos0;
                const std::uint32_t pos1_save = cur.pos1;
                const bool valid0_save = cur.valid0;
                const bool valid1_save = cur.valid1;

                float acc[16];
                rs_issue_four_m64n32(acc, a, q_desc);

                if (step + 2u < my_steps) direct_load(first_tile + (step + 2u) * kMathWgs, raw[u]);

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
                const float score0 = p0 * ue8m0_to_float(e0) + 0.0f;
                const float score1 = p1 * ue8m0_to_float(e1) + 0.0f;

                const bool take0 = (quad == 0);
                const bool take1 = (quad == 1);
                const float score = take0 ? score0 : score1;
                const std::uint32_t pos = take0 ? pos0_save : pos1_save;
                const bool valid_pos = (take0 && valid0_save) || (take1 && valid1_save);

                if (pos_direct) {
                    select::warp_push_entry(valid_pos, select::Entry{score, pos}, &s.out_cursor, row_split_entries, lane);
                } else {
                    const bool want = valid_pos && select::better(select::order_key(score), pos, pos_th_reg);
                    select::warp_append(want, score, pos, &s.pos_count, s.pos_scores, s.pos_ids, lane);
                }
            }

            if (!pos_direct && ((step % kCheckSteps) == (kCheckSteps - 1u)) && (step + 1u < num_steps)) {
                __syncthreads();
                const bool need_compact = s.pos_count > static_cast<std::uint32_t>(kPosCompactTrigger);
                __syncthreads();
                if (need_compact) {
                    select::compact_buffer_t<kPosCap, kMathThreads>(
                        s.pos_scores, s.pos_ids, s.pos_count, s.pos_th,
                        kTopK, kPosCompactTarget, s.scratch, tid, 0);
                    pos_th_reg = s.pos_th;
                }
            }
        }
    }

    __syncthreads();

    if constexpr (SingleSplit) {
        finalize_4wg_to_out(
            s.pos_scores, s.pos_ids, s.pos_count,
            out_row, packed_pos_row, packed_cnt_out,
            s.final_sort.merged, s.final_sort.sort_scratch, s.scratch, &s.out_cursor, tid, lane);
    } else {
        if (pos_direct) {
            if (tid == 0) split_counts[slot_idx] = min(s.out_cursor, static_cast<std::uint32_t>(split_stride));
        } else {
            finalize_4wg_to_split(
                s.pos_scores, s.pos_ids, s.pos_count,
                static_cast<std::uint32_t>(split_stride),
                row_split_entries, &split_counts[slot_idx], s.scratch, &s.out_cursor, tid, lane);
        }
    }
}

// ============================================================================
// Single-Kernel Fused 4-WG C1 Rescore + NVLink Exchange + Global Merge
// - Triggered when tp_handle > 0 and eff_cand_blocks <= 512 (ALL TP4 & TP8!).
// - ZERO global split buffer, ZERO compaction, ZERO warp_append atomics,
// ZERO second kernel launch!
// - Fits in ~46 KB SMEM by unioning scoring state with MergeSharedPosCompact.
// ============================================================================

struct Direct4WgRescoreFusedShared {
    union {
        struct {
            alignas(1024) std::uint8_t q[kHeads * kHeadDim];  // 4 KB
            float weights[kHeads];
            FoldTable fold;
            std::uint32_t valid_blocks[512];  // 2 KB
            std::int32_t valid_phys[512];     // 2 KB
            std::uint32_t valid_block_count;
        } score;
        tp_dev::MergeSharedPosCompact tp;  // ~13 KB (reuses dead scoring state!)
    };
    float pos_scores[kPosCap];       // 16 KB
    std::uint32_t pos_ids[kPosCap];  // 16 KB
};

template <int kThreads, int kPerThread>
__device__ __forceinline__ std::uint32_t fused_rescore_local_select(
    const float* pos_scores,
    const std::uint32_t* pos_ids,
    std::uint32_t n_slots,
    tp_dev::MergeSharedPosCompact& tp,
    int tid,
    int lane,
    int warp) {
    if constexpr (kThreads == 512) {
        tp.fs.hist[tid] = 0u;
        tp.fs.hist[tid + 512] = 0u;
    } else {
        tp.fs.hist[tid] = 0u;
        tp.fs.hist[tid + 256] = 0u;
        tp.fs.hist[tid + 512] = 0u;
        tp.fs.hist[tid + 768] = 0u;
    }
    if (tid == 0) {
        tp.key_min = 0xffffffffu;
        tp.key_max_fin = 0u;
        tp.key_max_all = 0u;
        tp.key_min_gt0 = 0xffffffffu;
        tp.cnt_gt0 = 0u;
        tp.cnt_eq0 = 0u;
        tp.split_prefix[0] = 0u;  // total_valid
    }
    __syncthreads();

    std::uint32_t rkey[kPerThread];
    std::uint32_t rpos[kPerThread];
    std::uint32_t lo = 0xffffffffu, hi_fin = 0u, hi_all = 0u, lo_gt0 = 0xffffffffu;
    std::uint32_t c_gt0 = 0u, c_eq0 = 0u, my_valid = 0u;

#pragma unroll
    for (int j = 0; j < kPerThread; ++j) {
        const std::uint32_t idx = static_cast<std::uint32_t>(tid + j * kThreads);
        rkey[j] = 0u;
        rpos[j] = 0u;
        if (idx < n_slots) {
            const std::uint32_t pos = pos_ids[idx];
            if (pos != 0xffffffffu) {
                const std::uint32_t k = select::order_key(pos_scores[idx]);
                rkey[j] = k;
                rpos[j] = pos;
                ++my_valid;
                lo = min(lo, k);
                hi_all = max(hi_all, k);
                if (k < 0xff800000u) hi_fin = max(hi_fin, k);
                if (k > 0x80000000u) { lo_gt0 = min(lo_gt0, k); ++c_gt0; }
                else if (k == 0x80000000u) { ++c_eq0; }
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
        my_valid += __shfl_xor_sync(0xffffffffu, my_valid, o);
    }
    if (lane == 0) {
        atomicMin(&tp.key_min, lo);
        atomicMax(&tp.key_max_fin, hi_fin);
        atomicMax(&tp.key_max_all, hi_all);
        atomicMin(&tp.key_min_gt0, lo_gt0);
        atomicAdd(&tp.cnt_gt0, c_gt0);
        atomicAdd(&tp.cnt_eq0, c_eq0);
        atomicAdd(&tp.split_prefix[0], my_valid);
    }
    __syncthreads();

    const std::uint32_t total_valid = tp.split_prefix[0];
    if (total_valid == 0u) return 0u;

    if (total_valid <= static_cast<std::uint32_t>(kTopK)) {
        std::uint32_t my_cnt = 0u;
#pragma unroll
        for (int j = 0; j < kPerThread; ++j) {
            if (rkey[j] != 0u) ++my_cnt;
        }
        std::uint32_t tot_check = 0u;
        std::uint32_t dst = select::fast256_cta_excl_scan<kThreads, -1>(tp.fs, my_cnt, lane, warp, tot_check);
#pragma unroll
        for (int j = 0; j < kPerThread; ++j) {
            if (rkey[j] != 0u) {
                tp.local_buf[dst++] = select::Entry{select::key_score(rkey[j]), rpos[j]};
            }
        }
        __syncthreads();
        return total_valid;
    }

    const std::uint32_t kept = select::select_fast256_reg_t<kThreads, kPerThread, -1>(
        rkey, rpos, static_cast<std::uint32_t>(kTopK),
        tp.key_min, tp.key_max_fin, tp.key_max_all, tp.key_min_gt0, tp.cnt_gt0,
        tp.fs, nullptr, tp.local_buf, tid, true, tp.cnt_eq0);
    __syncthreads();
    return kept;
}

template <int kWgs, bool UseLdg, bool BulkPush = false>
__global__ void __launch_bounds__(kWgs * 128, (kWgs == 2) ? 2 : 1)
rescore_tp_fused_kernel(const __grid_constant__ IndexerC1RescoreParams p,
                        const __grid_constant__ tp_dev::ExchangeView view) {
    static_assert(kWgs == 2 || kWgs == 4);
    constexpr int kThreads = kWgs * 128;
    extern __shared__ std::uint8_t raw_shared[];
    auto& s = *reinterpret_cast<Direct4WgRescoreFusedShared*>(
        raw_shared + ((1024u - (smem_u32(raw_shared) & 1023u)) & 1023u));

    const int tid = threadIdx.x;
    const int wg = tid >> 7;
    const int t_in_wg = tid & 127;
    const int warp_in_wg = __shfl_sync(0xffffffffu, t_in_wg >> 5, 0);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int quad = lane & 3;
    const std::uint32_t tok_in_blk = static_cast<std::uint32_t>(lane >> 2);

    // For BulkPush=true, run persistent balanced contiguous row chunks per CTA:
    // - Keeps consecutive tokens (r=4..5) of the SAME request on the SAME SM for L1/L2 K-block reuse!
    // - Eliminates wave quantization tails (e.g. T=640 -> 264 persistent CTAs instead of 264+264+112!).
    // - Calls __threadfence_system() ONCE per persistent CTA instead of once per row (640x -> 264x)!
    std::uint32_t bulk_gen = 0u;
    std::size_t bulk_slot = 0u;
    std::int32_t row_begin = static_cast<std::int32_t>(blockIdx.x);
    std::int32_t row_end = row_begin + 1;
    if constexpr (BulkPush) {
        std::uint8_t* local_base = view.peers[view.rank];
        bulk_gen = tp_dev::ld_cg_u32(
                       reinterpret_cast<const std::uint32_t*>(local_base + view.layout.grid_gen_off)) +
                   1u;
        bulk_slot = static_cast<std::size_t>(bulk_gen & 1u);
        const std::int32_t n_ctas = static_cast<std::int32_t>(gridDim.x);
        const std::int32_t bid = static_cast<std::int32_t>(blockIdx.x);
        const std::int32_t base_r = p.num_rows / n_ctas;
        const std::int32_t rem_r = p.num_rows % n_ctas;
        row_begin = bid * base_r + min(bid, rem_r);
        row_end = row_begin + base_r + ((bid < rem_r) ? 1 : 0);
    } else {
        if (row_begin >= p.num_rows) return;
    }

    for (std::int32_t row = row_begin; row < row_end; ++row) {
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

    std::uint32_t n_blocks = 0u;
    if (causal_limit > 0 && p.max_cand_blocks > 0 && req >= 0 && req < p.num_reqs) {
        const std::int32_t shard_count = view.tp_size;
        const std::int32_t shard_rank = view.rank;
        const std::int32_t shard_chunk = (p.max_cand_blocks + shard_count - 1) / shard_count;
        const std::int32_t shard_begin = std::min<std::int32_t>(p.max_cand_blocks, shard_rank * shard_chunk);
        const std::int32_t shard_end = std::min<std::int32_t>(p.max_cand_blocks, shard_begin + shard_chunk);
        const std::int32_t slice_len = shard_end - shard_begin;

        if (slice_len > 0) {
            if (tid == 0) {
                s.score.fold = make_fold_table();
                s.score.valid_block_count = 0u;
            }
            __syncthreads();

            const std::uint32_t tpp = static_cast<std::uint32_t>(p.tokens_per_page);
            const std::uint32_t page_shift = static_cast<std::uint32_t>(ctz_u32(tpp));
            const std::uint32_t page_mask = tpp - 1u;
            const std::int64_t scale_plane_offset = static_cast<std::int64_t>(tpp) * kPackedBytesPerHead;
            const std::uint32_t lim_u32 = static_cast<std::uint32_t>(causal_limit);
            const std::int32_t max_valid_block = (causal_limit + kCandidateBlockSize - 1) / kCandidateBlockSize;
            const std::int32_t* cand_row = p.candidate_blocks + static_cast<std::int64_t>(row) * p.cand_row_stride;
            const std::int32_t* req_pages = rescore_resolve_page_table_row(
    p.page_table, p.page_table_row_stride, p.page_table_num_rows, p.req_slot_ids, p.num_reqs, req);

            // slice_len <= 512: 1 pass @ 512T, 2 passes @ 256T.
#pragma unroll
            for (int base_i = 0; base_i < 512; base_i += kThreads) {
                const int i = base_i + tid;
                std::int32_t b = -1;
                std::int32_t phys = -1;
                bool ok = false;
                if (i < slice_len) {
                    b = cand_row[shard_begin + i];
                    if (b >= 0 && b < max_valid_block) {
                        const std::uint32_t page_idx = (static_cast<std::uint32_t>(b) * kCandidateBlockSize) >> page_shift;
                        if (page_idx < static_cast<std::uint32_t>(p.max_pages)) {
                            phys = rescore_load_phys_page(req_pages, page_idx, p.max_pages);
                            ok = (phys >= 0 && phys < p.num_pages);
                        }
                    }
                }
                const std::uint32_t mask = __ballot_sync(0xffffffffu, ok);
                if (mask) {
                    const int leader = __ffs(mask) - 1;
                    std::uint32_t base = 0u;
                    if (lane == leader) base = atomicAdd(&s.score.valid_block_count, static_cast<std::uint32_t>(__popc(mask)));
                    base = __shfl_sync(0xffffffffu, base, leader);
                    if (ok) {
                        const std::uint32_t slot = base + __popc(mask & ((1u << lane) - 1u));
                        s.score.valid_blocks[slot] = static_cast<std::uint32_t>(b);
                        s.score.valid_phys[slot] = phys;
                    }
                }
            }
            if (tid < 128) {
                build_q_smem_4wg(s.score.q, s.score.weights, s.score.fold, p, row, tid);
                fence_proxy_async_shared();
            }
            __syncthreads();

            n_blocks = s.score.valid_block_count;
            if (n_blocks > 0u) {
                std::uint64_t q_desc[4];
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) q_desc[ks] = make_q_descriptor(s.score.q, ks);

                float w_reg[8];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    w_reg[2 * j] = s.score.weights[8 * j + 2 * quad];
                    w_reg[2 * j + 1] = s.score.weights[8 * j + 2 * quad + 1];
                }

                const std::uint32_t total_tiles = (n_blocks + kBlocksPerTile - 1u) / kBlocksPerTile;
                const std::uint32_t num_steps = (total_tiles + static_cast<std::uint32_t>(kWgs) - 1u) / static_cast<std::uint32_t>(kWgs);
                const std::uint32_t first_tile = static_cast<std::uint32_t>(wg);
                const std::uint32_t my_steps =
                    (first_tile < total_tiles) ? ((total_tiles - 1u - first_tile) / static_cast<std::uint32_t>(kWgs) + 1u) : 0u;

                auto direct_load = [&](std::uint32_t tile, RawTile4Wg& raw) {
                    const std::uint32_t idx0 = tile * kBlocksPerTile + static_cast<std::uint32_t>(2 * warp_in_wg);
                    const std::uint32_t idx1 = idx0 + 1u;
                    const bool ok0 = idx0 < n_blocks;
                    const bool ok1 = idx1 < n_blocks;
                    const std::uint32_t b0 = ok0 ? s.score.valid_blocks[idx0] : 0u;
                    const std::int32_t ph0 = ok0 ? s.score.valid_phys[idx0] : 0;
                    const std::uint32_t b1 = ok1 ? s.score.valid_blocks[idx1] : 0u;
                    const std::int32_t ph1 = ok1 ? s.score.valid_phys[idx1] : 0;
                    load_k_block_direct<UseLdg>(p, page_mask, scale_plane_offset, b0, ph0, ok0,
                                                tok_in_blk, lim_u32, quad,
                                                raw.pos0, raw.valid0, raw.d0, raw.s0);
                    load_k_block_direct<UseLdg>(p, page_mask, scale_plane_offset, b1, ph1, ok1,
                                                tok_in_blk, lim_u32, quad,
                                                raw.pos1, raw.valid1, raw.d1, raw.s1);
                };

                constexpr int kPrefetch = (kWgs == 4 && BulkPush) ? 3 : 2;
                RawTile4Wg raw[kPrefetch];
#pragma unroll
                for (int pf = 0; pf < kPrefetch; ++pf) {
                    if (static_cast<std::uint32_t>(pf) < my_steps) {
                        direct_load(first_tile + static_cast<std::uint32_t>(pf * kWgs), raw[pf]);
                    }
                }

                for (std::uint32_t step0 = 0u; step0 < num_steps; step0 += static_cast<std::uint32_t>(kPrefetch)) {
#pragma unroll
                    for (int u = 0; u < kPrefetch; ++u) {
                        const std::uint32_t step = step0 + static_cast<std::uint32_t>(u);
                        if (step < my_steps) {
                            const RawTile4Wg& cur = raw[u];
                            const std::uint32_t e0 = max_scale_exp(cur.s0);
                            const std::uint32_t e1 = max_scale_exp(cur.s1);
                            const std::uint32_t diff0 = scale_diff_clamped(cur.s0, e0, quad);
                            const std::uint32_t diff1 = scale_diff_clamped(cur.s1, e1, quad);
                            const std::uint32_t l0 = s.score.fold.lo[diff0], h0 = s.score.fold.hi[diff0];
                            const std::uint32_t l1 = s.score.fold.lo[diff1], h1 = s.score.fold.hi[diff1];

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

                            const std::uint32_t pos0_save = cur.pos0;
                            const std::uint32_t pos1_save = cur.pos1;
                            const bool valid0_save = cur.valid0;
                            const bool valid1_save = cur.valid1;

                            float acc[16];
                            rs_issue_four_m64n32(acc, a, q_desc);

                            if (step + static_cast<std::uint32_t>(kPrefetch) < my_steps) {
                                direct_load(first_tile + (step + static_cast<std::uint32_t>(kPrefetch)) * static_cast<std::uint32_t>(kWgs), raw[u]);
                            }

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
                            const float score0 = p0 * ue8m0_to_float(e0) + 0.0f;
                            const float score1 = p1 * ue8m0_to_float(e1) + 0.0f;

                            const std::uint32_t cur_tile = first_tile + step * static_cast<std::uint32_t>(kWgs);
                            const std::uint32_t idx0 = cur_tile * kBlocksPerTile + static_cast<std::uint32_t>(2 * warp_in_wg);
                            const std::uint32_t idx1 = idx0 + 1u;
                            if (quad == 0 && idx0 < n_blocks) {
                                const std::uint32_t slot = (idx0 << 3) + tok_in_blk;
                                s.pos_scores[slot] = valid0_save ? score0 : 0.0f;
                                s.pos_ids[slot] = valid0_save ? pos0_save : 0xffffffffu;
                            }
                            if (quad == 1 && idx1 < n_blocks) {
                                const std::uint32_t slot = (idx1 << 3) + tok_in_blk;
                                s.pos_scores[slot] = valid1_save ? score1 : 0.0f;
                                s.pos_ids[slot] = valid1_save ? pos1_save : 0xffffffffu;
                            }
                        }
                    }
                }
            }
        }
    }

    // All scoring finished; `s.score` is dead and safe to reuse as `s.tp`!
    __syncthreads();

    std::uint32_t raw_my_cnt = 0u;
    const std::uint32_t n_slots = n_blocks << 3;
    if (n_slots > 0u) {
        if (n_slots <= 2048u) {
            raw_my_cnt = fused_rescore_local_select<kThreads, 2048 / kThreads>(s.pos_scores, s.pos_ids, n_slots, s.tp, tid, lane, warp);
        } else {
            raw_my_cnt = fused_rescore_local_select<kThreads, 4096 / kThreads>(s.pos_scores, s.pos_ids, n_slots, s.tp, tid, lane, warp);
        }
    }

    // ALL TP ranks always participate in NVLink exchange+merge (100% deadlock-free even if n_blocks == 0!).
    if constexpr (BulkPush) {
        tp_dev::bulk_push_pos_smem_row<kThreads>(view, row, bulk_slot, raw_my_cnt, s.tp, tid);
        __syncthreads();
    } else if constexpr (kWgs == 4) {
        tp_dev::exchange_and_merge_pos_smem<kThreads, -1>(
            view, row, static_cast<std::uint32_t>(p.num_rows), raw_my_cnt, out_row, packed_pos_row, packed_cnt_out, s.tp, tid);
    }
    }  // for (row)

    if constexpr (BulkPush) {
        tp_dev::bulk_arrive_and_signal_peers_dev<kThreads, -1>(view, bulk_gen, gridDim.x, tid);
    }
}

// ============================================================================
// Multi-Split Last-CTA Fused 4-WG C1 Rescore + NVLink Exchange-Merge
// - Grid = (num_rows, splits) with 1-2 WGMMA steps/WG.
// - ZERO second kernel launch gap! Last finishing split CTA for each row
// immediately reduces hot L2 split_entries via ld.global.cg and runs
// NVLink broadcast + deterministic global top-512 merge + fast_sort_512_4warp!
// - Only ~15 KB SMEM total (ZERO pos_scores/pos_ids staging!).
// ============================================================================

inline constexpr int kMaxSplitFusedRows = 64;
__device__ std::uint32_t g_rescore_tp_done[kMaxSplitFusedRows];

struct Direct4WgRescoreSplitFusedShared {
    union {
        struct {
            alignas(1024) std::uint8_t q[kHeads * kHeadDim];  // 4 KB
            float weights[kHeads];
            FoldTable fold;
            std::uint32_t valid_blocks[64];  // <= 64 blocks per split (512 tokens)
            std::int32_t valid_phys[64];
            std::uint32_t valid_block_count;
            std::uint32_t out_cursor;
        } score;
        tp_dev::MergeSharedPosCompact tp;  // ~13.5 KB
    };
    int is_last;
};

template <bool UseLdg>
__global__ void __launch_bounds__(kMathThreads, 1)
rescore_4wg_split_tp_fused_kernel(const __grid_constant__ IndexerC1RescoreParams p,
                                  const __grid_constant__ tp_dev::ExchangeView view,
                                  std::int32_t splits,
                                  std::int32_t split_stride,
                                  select::Entry* __restrict__ split_entries,
                                  std::uint32_t* __restrict__ split_counts) {
    extern __shared__ std::uint8_t raw_shared[];
    auto& s = *reinterpret_cast<Direct4WgRescoreSplitFusedShared*>(
        raw_shared + ((1024u - (smem_u32(raw_shared) & 1023u)) & 1023u));

    const int tid = threadIdx.x;
    const int wg = tid >> 7;
    const int t_in_wg = tid & 127;
    const int warp_in_wg = __shfl_sync(0xffffffffu, t_in_wg >> 5, 0);
    const int lane = tid & 31;
    const int quad = lane & 3;
    const std::uint32_t tok_in_blk = static_cast<std::uint32_t>(lane >> 2);

    const std::int32_t row = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t split = static_cast<std::int32_t>(blockIdx.y);
    if (row >= p.num_rows || split >= splits) return;

    const std::size_t row_slot_base = static_cast<std::size_t>(row) * static_cast<std::size_t>(splits);
    const std::size_t slot_idx = row_slot_base + static_cast<std::size_t>(split);
    select::Entry* row_split_entries = split_entries + slot_idx * static_cast<std::size_t>(split_stride);

    const std::int32_t raw_lim = p.row_causal_limits[row];
    const std::int64_t lim_cap64 =
        static_cast<std::int64_t>(p.max_pages) * static_cast<std::int64_t>(p.tokens_per_page);
    const std::int32_t lim_cap = (lim_cap64 >= static_cast<std::int64_t>(INT32_MAX))
                                     ? INT32_MAX
                                     : static_cast<std::int32_t>(lim_cap64);
    const std::int32_t causal_limit = (raw_lim <= 0 || lim_cap <= 0) ? 0 : (raw_lim > lim_cap ? lim_cap : raw_lim);
    const std::int32_t req = p.row_requests[row];

    std::uint32_t written_cnt = 0u;

    if (causal_limit > 0 && p.max_cand_blocks > 0 && req >= 0 && req < p.num_reqs) {
        const std::int32_t shard_count = view.tp_size;
        const std::int32_t shard_rank = view.rank;
        const std::int32_t shard_chunk = (p.max_cand_blocks + shard_count - 1) / shard_count;
        const std::int32_t shard_begin = std::min<std::int32_t>(p.max_cand_blocks, shard_rank * shard_chunk);
        const std::int32_t shard_end = std::min<std::int32_t>(p.max_cand_blocks, shard_begin + shard_chunk);
        const std::int32_t shard_len = shard_end - shard_begin;
        const std::int32_t chunk = (shard_len + splits - 1) / splits;
        const std::int32_t blk_begin = std::min<std::int32_t>(shard_end, shard_begin + split * chunk);
        const std::int32_t blk_end = std::min<std::int32_t>(shard_end, blk_begin + chunk);
        const std::int32_t slice_len = blk_end - blk_begin;

        if (slice_len > 0) {
            if (tid == 0) {
                s.score.fold = make_fold_table();
                s.score.valid_block_count = 0u;
                s.score.out_cursor = 0u;
            }
            __syncthreads();

            const std::uint32_t tpp = static_cast<std::uint32_t>(p.tokens_per_page);
            const std::uint32_t page_shift = static_cast<std::uint32_t>(ctz_u32(tpp));
            const std::uint32_t page_mask = tpp - 1u;
            const std::int64_t scale_plane_offset = static_cast<std::int64_t>(tpp) * kPackedBytesPerHead;
            const std::uint32_t lim_u32 = static_cast<std::uint32_t>(causal_limit);
            const std::int32_t max_valid_block = (causal_limit + kCandidateBlockSize - 1) / kCandidateBlockSize;
            const std::int32_t* cand_row = p.candidate_blocks + static_cast<std::int64_t>(row) * p.cand_row_stride;
            const std::int32_t* req_pages = rescore_resolve_page_table_row(
    p.page_table, p.page_table_row_stride, p.page_table_num_rows, p.req_slot_ids, p.num_reqs, req);

            // slice_len <= 64 <= kMathThreads -> single pass!
            std::int32_t b = -1;
            std::int32_t phys = -1;
            bool ok = false;
            if (tid < slice_len) {
                b = cand_row[blk_begin + tid];
                if (b >= 0 && b < max_valid_block) {
                    const std::uint32_t page_idx = (static_cast<std::uint32_t>(b) * kCandidateBlockSize) >> page_shift;
                    if (page_idx < static_cast<std::uint32_t>(p.max_pages)) {
                        phys = rescore_load_phys_page(req_pages, page_idx, p.max_pages);
                        ok = (phys >= 0 && phys < p.num_pages);
                    }
                }
            }
            const std::uint32_t mask = __ballot_sync(0xffffffffu, ok);
            if (mask) {
                const int leader = __ffs(mask) - 1;
                std::uint32_t base = 0u;
                if (lane == leader) base = atomicAdd(&s.score.valid_block_count, static_cast<std::uint32_t>(__popc(mask)));
                base = __shfl_sync(0xffffffffu, base, leader);
                if (ok) {
                    const std::uint32_t slot = base + __popc(mask & ((1u << lane) - 1u));
                    s.score.valid_blocks[slot] = static_cast<std::uint32_t>(b);
                    s.score.valid_phys[slot] = phys;
                }
            }
            if (tid < 128) {
                build_q_smem_4wg(s.score.q, s.score.weights, s.score.fold, p, row, tid);
                fence_proxy_async_shared();
            }
            __syncthreads();

            const std::uint32_t n_blocks = s.score.valid_block_count;
            if (n_blocks > 0u) {
                std::uint64_t q_desc[4];
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) q_desc[ks] = make_q_descriptor(s.score.q, ks);

                float w_reg[8];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    w_reg[2 * j] = s.score.weights[8 * j + 2 * quad];
                    w_reg[2 * j + 1] = s.score.weights[8 * j + 2 * quad + 1];
                }

                const std::uint32_t total_tiles = (n_blocks + kBlocksPerTile - 1u) / kBlocksPerTile;
                const std::uint32_t num_steps = (total_tiles + kMathWgs - 1u) / kMathWgs;
                const std::uint32_t first_tile = static_cast<std::uint32_t>(wg);
                const std::uint32_t my_steps =
                    (first_tile < total_tiles) ? ((total_tiles - 1u - first_tile) / kMathWgs + 1u) : 0u;

                auto direct_load = [&](std::uint32_t tile, RawTile4Wg& raw) {
                    const std::uint32_t idx0 = tile * kBlocksPerTile + static_cast<std::uint32_t>(2 * warp_in_wg);
                    const std::uint32_t idx1 = idx0 + 1u;
                    const bool ok0 = idx0 < n_blocks;
                    const bool ok1 = idx1 < n_blocks;
                    const std::uint32_t b0 = ok0 ? s.score.valid_blocks[idx0] : 0u;
                    const std::int32_t ph0 = ok0 ? s.score.valid_phys[idx0] : 0;
                    const std::uint32_t b1 = ok1 ? s.score.valid_blocks[idx1] : 0u;
                    const std::int32_t ph1 = ok1 ? s.score.valid_phys[idx1] : 0;
                    load_k_block_direct<UseLdg>(p, page_mask, scale_plane_offset, b0, ph0, ok0,
                                                tok_in_blk, lim_u32, quad,
                                                raw.pos0, raw.valid0, raw.d0, raw.s0);
                    load_k_block_direct<UseLdg>(p, page_mask, scale_plane_offset, b1, ph1, ok1,
                                                tok_in_blk, lim_u32, quad,
                                                raw.pos1, raw.valid1, raw.d1, raw.s1);
                };

                RawTile4Wg raw[2];
                if (my_steps > 0u) direct_load(first_tile, raw[0]);
                if (my_steps > 1u) direct_load(first_tile + kMathWgs, raw[1]);

                for (std::uint32_t step0 = 0u; step0 < num_steps; step0 += 2u) {
#pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        const std::uint32_t step = step0 + static_cast<std::uint32_t>(u);
                        if (step < my_steps) {
                            const RawTile4Wg& cur = raw[u];
                            const std::uint32_t e0 = max_scale_exp(cur.s0);
                            const std::uint32_t e1 = max_scale_exp(cur.s1);
                            const std::uint32_t diff0 = scale_diff_clamped(cur.s0, e0, quad);
                            const std::uint32_t diff1 = scale_diff_clamped(cur.s1, e1, quad);
                            const std::uint32_t l0 = s.score.fold.lo[diff0], h0 = s.score.fold.hi[diff0];
                            const std::uint32_t l1 = s.score.fold.lo[diff1], h1 = s.score.fold.hi[diff1];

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

                            const std::uint32_t pos0_save = cur.pos0;
                            const std::uint32_t pos1_save = cur.pos1;
                            const bool valid0_save = cur.valid0;
                            const bool valid1_save = cur.valid1;

                            float acc[16];
                            rs_issue_four_m64n32(acc, a, q_desc);

                            if (step + 2u < my_steps) direct_load(first_tile + (step + 2u) * kMathWgs, raw[u]);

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
                            const float score0 = p0 * ue8m0_to_float(e0) + 0.0f;
                            const float score1 = p1 * ue8m0_to_float(e1) + 0.0f;

                            const bool take0 = (quad == 0);
                            const bool take1 = (quad == 1);
                            const float score = take0 ? score0 : score1;
                            const std::uint32_t pos = take0 ? pos0_save : pos1_save;
                            const bool valid_pos = (take0 && valid0_save) || (take1 && valid1_save);
                            select::warp_push_entry(valid_pos, select::Entry{score, pos},
                                                    &s.score.out_cursor, row_split_entries, lane);
                        }
                    }
                }
                __syncthreads();
                written_cnt = min(s.score.out_cursor, static_cast<std::uint32_t>(split_stride));
            }
        }
    }

    // Publish this split's entries & count to L2 before GPU-scope acq_rel arrival!
    if (tid == 0) {
        split_counts[slot_idx] = written_cnt;
    }
    __threadfence();
    __syncthreads();

    if (tid == 0) {
        const std::uint32_t prev = tp_dev::atomic_add_acq_rel_gpu(&g_rescore_tp_done[row], 1u);
        s.is_last = (prev == static_cast<std::uint32_t>(splits - 1)) ? 1 : 0;
        if (s.is_last) g_rescore_tp_done[row] = 0u;
    }
    __syncthreads();
    if (!s.is_last) return;

    // Last split CTA for this row: reduce hot L2 split_entries via ld.global.cg -> SMEM local_buf
    // and run NVLink exchange + deterministic global top-512 merge + sort in ONE kernel!
    const select::Entry* row_sp_e = split_entries + row_slot_base * static_cast<std::size_t>(split_stride);
    const std::uint32_t* row_sp_c = split_counts + row_slot_base;
    const std::uint32_t raw_my_cnt = tp_dev::reduce_splits_cg_to_smem_512<-1>(
        row_sp_e, row_sp_c, splits, split_stride, s.tp, tid);

    std::int32_t* out_row = p.topk_indices_out + static_cast<std::int64_t>(row) * p.topk_row_stride;
    std::int32_t* packed_pos_row =
        (p.topk_positions_out != nullptr)
            ? (p.topk_positions_out + static_cast<std::int64_t>(row) * p.topk_pos_row_stride)
            : nullptr;
    std::int32_t* packed_cnt_out = (p.topk_counts_out != nullptr) ? (p.topk_counts_out + row) : nullptr;
    tp_dev::exchange_and_merge_pos_smem<kMathThreads, -1>(
        view, row, static_cast<std::uint32_t>(p.num_rows), raw_my_cnt, out_row, packed_pos_row, packed_cnt_out, s.tp, tid);
}

// ============================================================================
// Multi-Row Request-Packed C1 Candidate Rescore (MR4/MR5: r in 1..5 rows/CTA)
//
// Groups consecutive rows belonging to the same request into 1 CTA (r <= 5):
// - Builds union of local candidate blocks (fast O(1) bypass when all rows
//   share identical candidate lists, as at L <= 16K; lock-free SMEM open-
//   addressing hash union when candidate lists diverge at L = 64K..128K).
// - Loads each unique MXFP4 K block ONCE, folds MXFP4 -> E4M3 ONCE, and scores
//   all r rows simultaneously via Hopper m64n128k32 (r=2..4) / m64n160k32 (r=5)
//   with exact FP32 FMA head reduction + per-row causal & candidate membership
//   masks -> 100% bit-exact top-K parity with 1-row rescore!
// ============================================================================

inline constexpr int kMrMaxR = 5;
inline constexpr int kG8MaxR = 8;
inline constexpr int kMrGroupTile = 1024;
inline constexpr int kMrTpMaxUnique = kMrMaxR * 512;      // 2560
inline constexpr int kMrTpHtSize = 4096;                  // load <= 62.5%
inline constexpr int kG8TpMaxUnique = 2432;               // fits <= 227 KiB SMEM; >= 4*512=2048 so 4+4 fallback never overflows
inline constexpr int kG8TpHtSize = 8192;                  // load <= 50% even for 8*512=4096 worst-case 0% overlap
inline constexpr int kMrTp1MaxUnique = kMrMaxR * 2048;    // 10240
inline constexpr int kMrTp1HtSize = 16384;                // load <= 62.5%
inline constexpr int kMrTp1PosCap = 2560;
inline constexpr std::uint32_t kMrBlockIdMask = 0x07ffffffu;  // 27-bit block ID (< 134M blocks)
inline constexpr std::uint32_t kG8BlockIdMask = 0x00ffffffu;  // 24-bit block ID (< 16.7M blocks = 134M tokens)
static_assert(kMrTpMaxUnique < kMrTpHtSize && kMrTp1MaxUnique < kMrTp1HtSize);
static_assert(kG8TpMaxUnique >= 4 * 512 && kG8TpMaxUnique < kG8TpHtSize);

__host__ inline bool mr_block_ids_fit(const IndexerC1RescoreParams& p) {
    // The all-ones block ID is reserved for an empty hash slot.
    return static_cast<std::int64_t>(p.max_pages) * p.tokens_per_page <=
           static_cast<std::int64_t>(kMrBlockIdMask) * kCandidateBlockSize;
}

__host__ inline bool mr_g8_block_ids_fit(const IndexerC1RescoreParams& p) {
    return static_cast<std::int64_t>(p.max_pages) * p.tokens_per_page <=
           static_cast<std::int64_t>(kG8BlockIdMask) * kCandidateBlockSize;
}

__device__ void build_q_smem_4wg_mr(std::uint8_t* q_panel,
                                    float* weights_smem,
                                    const FoldTable& fold,
                                    const IndexerC1RescoreParams& p,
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

// Unused helper removed (Q slots beyond r_cnt are not referenced by exact-width m64n32/m64n64 WGMMAs).

__device__ __forceinline__ void rs_issue_four_m64n64(float (&d)[32],
                                                     const std::uint32_t (&a)[4][4],
                                                     const std::uint64_t (&b)[4]) {
    asm volatile(
        "{\n\t"
        ".reg .pred p_set, p_add;\n\t"
        "setp.ne.b32 p_set, 0, 0;\n\t"
        "setp.ne.b32 p_add, 1, 0;\n\t"
        "wgmma.fence.sync.aligned;\n\t"
        "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
        "{%32,%33,%34,%35}, %48, p_set, 1, 1;\n\t"
        "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
        "{%36,%37,%38,%39}, %49, p_add, 1, 1;\n\t"
        "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
        "{%40,%41,%42,%43}, %50, p_add, 1, 1;\n\t"
        "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
        "{%44,%45,%46,%47}, %51, p_add, 1, 1;\n\t"
        "wgmma.commit_group.sync.aligned;\n\t"
        "}"
        : "=&f"(d[0]), "=&f"(d[1]), "=&f"(d[2]), "=&f"(d[3]), "=&f"(d[4]), "=&f"(d[5]), "=&f"(d[6]), "=&f"(d[7]),
          "=&f"(d[8]), "=&f"(d[9]), "=&f"(d[10]), "=&f"(d[11]), "=&f"(d[12]), "=&f"(d[13]), "=&f"(d[14]), "=&f"(d[15]),
          "=&f"(d[16]), "=&f"(d[17]), "=&f"(d[18]), "=&f"(d[19]), "=&f"(d[20]), "=&f"(d[21]), "=&f"(d[22]), "=&f"(d[23]),
          "=&f"(d[24]), "=&f"(d[25]), "=&f"(d[26]), "=&f"(d[27]), "=&f"(d[28]), "=&f"(d[29]), "=&f"(d[30]), "=&f"(d[31])
        : "r"(a[0][0]), "r"(a[0][1]), "r"(a[0][2]), "r"(a[0][3]),
          "r"(a[1][0]), "r"(a[1][1]), "r"(a[1][2]), "r"(a[1][3]),
          "r"(a[2][0]), "r"(a[2][1]), "r"(a[2][2]), "r"(a[2][3]),
          "r"(a[3][0]), "r"(a[3][1]), "r"(a[3][2]), "r"(a[3][3]),
          "l"(b[0]), "l"(b[1]), "l"(b[2]), "l"(b[3])
        : "memory");
}

struct MrGroupBuildScratch {
    std::int32_t s_req[kMrGroupTile];       // 4 KB
    std::uint8_t s_valid[kMrGroupTile];     // 1 KB
    std::int16_t s_local_rs[kMrGroupTile];  // 2 KB
    std::uint16_t s_gstarts[kMrGroupTile];  // 2 KB
    std::int32_t s_warp_max[16];
    std::uint32_t s_warp_sum[16];
};

// Parallel 512-thread in-CTA request grouper for a chunk of `tile_n <= 1024` rows.
// Packs each group into uint16_t: bits 0..9 = local r0 (0..1023), bits 10..12 = r_cnt (1..max_r), bit 13 = valid_flag.
__device__ void build_rescore_groups_smem_512(const IndexerC1RescoreParams& p,
                                              std::int32_t chunk_base,
                                              std::int32_t tile_n,
                                              std::int32_t lim_cap,
                                              int max_r,
                                              MrGroupBuildScratch& gb,
                                              std::uint16_t* packed_groups_out,
                                              std::uint32_t& num_groups_out,
                                              int tid,
                                              int warp,
                                              int lane) {
    constexpr int kChunk = kMrGroupTile / kMathThreads;  // 2
    static_assert(kChunk == 2);

    for (std::int32_t i = tid; i < tile_n; i += kMathThreads) {
        const std::int32_t req = p.row_requests[chunk_base + i];
        const std::int32_t raw_lim = p.row_causal_limits[chunk_base + i];
        gb.s_req[i] = req;
        gb.s_valid[i] = (req >= 0 && req < p.num_reqs && raw_lim > 0 && lim_cap > 0 && p.max_cand_blocks > 0) ? 1u : 0u;
    }
    __syncthreads();

    const std::int32_t c_beg = tid * kChunk;
    const std::int32_t c_end = min(tile_n, c_beg + kChunk);
    std::int32_t local_rs = -1;
    for (std::int32_t i = c_beg; i < c_end; ++i) {
        const bool v_cur = (gb.s_valid[i] != 0u);
        const bool v_prev = (i == 0) ? false : (gb.s_valid[i - 1] != 0u);
        const std::int32_t r_prev = (i == 0) ? -1 : gb.s_req[i - 1];
        const bool is_rs = (i == 0) || (v_cur != v_prev) || (v_cur && (gb.s_req[i] != r_prev));
        if (is_rs) local_rs = i;
        gb.s_local_rs[i] = static_cast<std::int16_t>(local_rs);
    }

    std::int32_t wmax = local_rs;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const std::int32_t v = __shfl_up_sync(0xffffffffu, wmax, o);
        if (lane >= o) wmax = max(wmax, v);
    }
    if (lane == 31) gb.s_warp_max[warp] = wmax;
    __syncthreads();
    if (warp == 0) {
        std::int32_t wm = (lane < 16) ? gb.s_warp_max[lane] : -1;
        std::int32_t scan = wm;
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) {
            const std::int32_t v = __shfl_up_sync(0xffffffffu, scan, o);
            if (lane >= o) scan = max(scan, v);
        }
        const std::int32_t excl_w = __shfl_up_sync(0xffffffffu, scan, 1);
        if (lane < 16) gb.s_warp_max[lane] = (lane == 0) ? -1 : excl_w;
    }
    __syncthreads();
    const std::int32_t prev_in_warp = __shfl_up_sync(0xffffffffu, wmax, 1);
    const std::int32_t carry_rs = (lane == 0) ? gb.s_warp_max[warp] : max(gb.s_warp_max[warp], prev_in_warp);

    std::uint32_t my_gcnt = 0u;
    std::uint32_t gs_mask = 0u;
    const std::uint32_t mr_u = static_cast<std::uint32_t>(max_r);
    for (std::int32_t i = c_beg; i < c_end; ++i) {
        const std::int32_t rs_i = (gb.s_local_rs[i] >= 0) ? static_cast<std::int32_t>(gb.s_local_rs[i]) : carry_rs;
        const std::uint32_t off = static_cast<std::uint32_t>(i - rs_i);
        if ((off % mr_u) == 0u) {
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
    if (lane == 31) gb.s_warp_sum[warp] = wsum;
    __syncthreads();
    if (warp == 0) {
        std::uint32_t ws = (lane < 16) ? gb.s_warp_sum[lane] : 0u;
        std::uint32_t scan = ws;
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) {
            const std::uint32_t v = __shfl_up_sync(0xffffffffu, scan, o);
            if (lane >= o) scan += v;
        }
        if (lane < 16) gb.s_warp_sum[lane] = scan - ws;
        if (lane == 15) num_groups_out = scan;
    }
    __syncthreads();

    std::uint32_t g_pos = gb.s_warp_sum[warp] + (wsum - my_gcnt);
    for (std::int32_t i = c_beg; i < c_end; ++i) {
        if ((gs_mask >> (i - c_beg)) & 1u) {
            gb.s_gstarts[g_pos++] = static_cast<std::uint16_t>(i);
        }
    }
    __syncthreads();

    const std::uint32_t ng = num_groups_out;
    for (std::uint32_t g = static_cast<std::uint32_t>(tid); g < ng; g += kMathThreads) {
        const std::uint32_t r0 = static_cast<std::uint32_t>(gb.s_gstarts[g]);
        const std::uint32_t r1 = (g + 1u < ng) ? static_cast<std::uint32_t>(gb.s_gstarts[g + 1u])
                                               : static_cast<std::uint32_t>(tile_n);
        const std::uint32_t vflag = gb.s_valid[r0] ? (1u << 14) : 0u;
        packed_groups_out[g] = static_cast<std::uint16_t>(r0 | ((r1 - r0) << 10) | vflag);
    }
    __syncthreads();
}

template <int kHtSize, int kShift = 27>
__device__ __forceinline__ void ht_insert_block_mask(std::uint32_t* ht,
                                                     std::uint32_t b,
                                                     int rr) {
    constexpr std::uint32_t kBlkMask = (1u << kShift) - 1u;
    const std::uint32_t bit = 1u << (kShift + rr);
    std::uint32_t slot = (b * 2654435761u) & static_cast<std::uint32_t>(kHtSize - 1);
    while (true) {
        // Other warps may be claiming this slot or adding row bits concurrently.
        const std::uint32_t cur = atomicCAS(&ht[slot], 0xffffffffu, b | bit);
        if (cur == 0xffffffffu) return;
        if ((cur & kBlkMask) == b) {
            if ((cur & bit) == 0u) atomicOr(&ht[slot], bit);
            return;
        }
        slot = (slot + 1u) & static_cast<std::uint32_t>(kHtSize - 1);
    }
}

struct RawTile4WgMr {
    uint4 d0;
    uint4 d1;
    std::uint32_t s0;
    std::uint32_t s1;
};

// Exact FP32 FMA head reduction for row `rr` from WGMMA accumulator slice `acc_base[0..15]`,
// matching 1-row `rescore_4wg_direct_kernel` bit-for-bit!
__device__ __forceinline__ void reduce_row_fp32_exact(const float* acc_base,
                                                      const float* weights_row,
                                                      int quad,
                                                      float ksc0,
                                                      float ksc1,
                                                      float& score0,
                                                      float& score1) {
    float p0 = 0.0f;
    float p1 = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int base = 4 * j;
        const float w_even = weights_row[8 * j + 2 * quad];
        const float w_odd = weights_row[8 * j + 2 * quad + 1];
        p0 = fmaf(w_even, fmaxf(acc_base[base], 0.0f), p0);
        p0 = fmaf(w_odd, fmaxf(acc_base[base + 1], 0.0f), p0);
        p1 = fmaf(w_even, fmaxf(acc_base[base + 2], 0.0f), p1);
        p1 = fmaf(w_odd, fmaxf(acc_base[base + 3], 0.0f), p1);
    }
    p0 += __shfl_xor_sync(0xffffffffu, p0, 1);
    p1 += __shfl_xor_sync(0xffffffffu, p1, 1);
    p0 += __shfl_xor_sync(0xffffffffu, p0, 2);
    p1 += __shfl_xor_sync(0xffffffffu, p1, 2);
    score0 = p0 * ksc0 + 0.0f;
    score1 = p1 * ksc1 + 0.0f;
}

// ============================================================================
// MR4/MR5 TP-Sharded Fused C1 Rescore + 512T Select + Bulk NVLink Push
// Fits strictly within Hopper SM90 164 KiB SMEM carveout (leaving 92 KiB L1!)
// ============================================================================

struct alignas(16) MrSelectSlot {
    std::uint32_t key_min;
    std::uint32_t key_max_fin;
    std::uint32_t key_max_all;
    std::uint32_t key_min_gt0;
    std::uint32_t cnt_gt0;
    std::uint32_t cnt_eq0;
    std::uint32_t total_valid;
    std::uint32_t pad0;
    select::Fast256Scratch fs;                             // 6304 B
    alignas(16) select::Entry local_buf[kIndexerTpTopK];   // 4096 B
};  // ~10.4 KB

template <int kShift = 27>
__device__ __noinline__ std::uint32_t mr_local_select_512(
    const float* pos_scores,
    const std::uint16_t* row_blk_to_union,
    const std::uint32_t* valid_bm,
    std::uint32_t n_slots,
    bool direct_slot,
    int rr,
    std::uint32_t rlim,
    MrSelectSlot& sl,
    int tid) {
    constexpr std::uint32_t kBlkMask = (1u << kShift) - 1u;
    constexpr int kPer = kPosCap / kMathThreads;  // 8
    const int lane = tid & 31;
    const int warp = tid >> 5;
    sl.fs.hist[tid] = 0u;
    sl.fs.hist[tid + 512] = 0u;
    if (tid == 0) {
        sl.key_min = 0xffffffffu;
        sl.key_max_fin = 0u;
        sl.key_max_all = 0u;
        sl.key_min_gt0 = 0xffffffffu;
        sl.cnt_gt0 = 0u;
        sl.cnt_eq0 = 0u;
        sl.total_valid = 0u;
    }
    __syncthreads();

    std::uint32_t rkey[kPer];
    std::uint32_t rpos[kPer];
    std::uint32_t lo = 0xffffffffu, hi_fin = 0u, hi_all = 0u, lo_gt0 = 0xffffffffu;
    std::uint32_t c_gt0 = 0u, c_eq0 = 0u, my_valid = 0u;

#pragma unroll
    for (int j = 0; j < kPer; ++j) {
        const std::uint32_t idx = static_cast<std::uint32_t>(tid + j * kMathThreads);
        rkey[j] = 0u;
        rpos[j] = 0u;
        if (idx < n_slots) {
            const std::uint32_t blk_i =
                direct_slot ? (idx >> 3) : static_cast<std::uint32_t>(row_blk_to_union[idx >> 3]);
            const std::uint32_t bm = valid_bm[blk_i];
            if (!direct_slot || (((bm >> (kShift + rr)) & 1u) != 0u)) {
                const std::uint32_t pos = ((bm & kBlkMask) << 3) | (idx & 7u);
                if (pos < rlim) {
                    const std::uint32_t k = select::order_key(pos_scores[idx]);
                    rkey[j] = k;
                    rpos[j] = pos;
                    ++my_valid;
                    lo = min(lo, k);
                    hi_all = max(hi_all, k);
                    if (k < 0xff800000u) hi_fin = max(hi_fin, k);
                    if (k > 0x80000000u) { lo_gt0 = min(lo_gt0, k); ++c_gt0; }
                    else if (k == 0x80000000u) { ++c_eq0; }
                }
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
        my_valid += __shfl_xor_sync(0xffffffffu, my_valid, o);
    }
    if (lane == 0) {
        atomicMin(&sl.key_min, lo);
        atomicMax(&sl.key_max_fin, hi_fin);
        atomicMax(&sl.key_max_all, hi_all);
        atomicMin(&sl.key_min_gt0, lo_gt0);
        atomicAdd(&sl.cnt_gt0, c_gt0);
        atomicAdd(&sl.cnt_eq0, c_eq0);
        atomicAdd(&sl.total_valid, my_valid);
    }
    __syncthreads();

    const std::uint32_t total_valid = sl.total_valid;
    if (total_valid == 0u) return 0u;

    if (total_valid <= static_cast<std::uint32_t>(kTopK)) {
        std::uint32_t my_cnt = 0u;
#pragma unroll
        for (int j = 0; j < kPer; ++j) {
            if (rkey[j] != 0u) ++my_cnt;
        }
        std::uint32_t tot_check = 0u;
        std::uint32_t dst = select::fast256_cta_excl_scan<kMathThreads, -1>(sl.fs, my_cnt, lane, warp, tot_check);
#pragma unroll
        for (int j = 0; j < kPer; ++j) {
            if (rkey[j] != 0u) {
                sl.local_buf[dst++] = select::Entry{select::key_score(rkey[j]), rpos[j]};
            }
        }
        __syncthreads();
        return total_valid;
    }

    const std::uint32_t kept = select::select_fast256_reg_t<kMathThreads, kPer, -1>(
        rkey, rpos, static_cast<std::uint32_t>(kTopK),
        sl.key_min, sl.key_max_fin, sl.key_max_all, sl.key_min_gt0, sl.cnt_gt0,
        sl.fs, nullptr, sl.local_buf, tid, true, sl.cnt_eq0);
    __syncthreads();
    return kept;
}

struct Direct4WgRescoreMrTpShared {
    // Placed first so `raw_shared` 1024B-alignment aligns `score.q` to 1024B without tail padding!
    union {
        struct {
            alignas(128) std::uint8_t q[kMrMaxR * kHeads * kHeadDim];  // 20,480 B
            float weights[kMrMaxR][kHeads];                            // 640 B
            FoldTable fold;                                            // 80 B
            std::int32_t valid_phys[kMrTpMaxUnique];                   // 10,240 B
        } score;                                                       // 31,440 B
        MrSelectSlot sel;                                              // ~10.4 KB
    };
    std::uint32_t valid_bm[kMrTpMaxUnique];                            // 10,240 B (rmask<<27 | blk_id)
    std::uint16_t packed_groups[kMrGroupTile];                         // 2,048 B
    std::uint32_t valid_block_count;
    std::uint32_t num_groups;
    std::uint32_t row_lim[kMrMaxR];
    std::int32_t max_valid_blk[kMrMaxR];
    int is_last_split;
    union {
        MrGroupBuildScratch gb;                                        // ~9 KB
        std::uint32_t ht[kMrTpHtSize];                                 // 16 KB
        struct {
            float pos_scores[kMrMaxR][kPosCap];                         // 80 KB
            std::uint16_t blk_slot_for_row[kMrMaxR][kMrTpMaxUnique];    // 25 KB (only when !direct_slot)
            std::uint16_t row_blk_to_union[kMrMaxR][512];               // 5 KB (only when !direct_slot)
            std::uint32_t row_n_blocks[kMrMaxR];
        } buf;                                                          // ~110 KB
        tp_dev::MergeSharedPosCompact tp;                               // ~10 KB (reused after split barrier)
    };
};
static_assert(sizeof(Direct4WgRescoreMrTpShared) + 1024u <= 164u * 1024u,
              "Direct4WgRescoreMrTpShared exceeds Hopper 164 KiB SMEM carveout");

template <bool UseLdg>
__global__ void __launch_bounds__(kMathThreads, 1)
rescore_tp_fused_mr_kernel(const __grid_constant__ IndexerC1RescoreParams p,
                           const __grid_constant__ tp_dev::ExchangeView view,
                           int max_r) {
    extern __shared__ std::uint8_t raw_shared[];
    auto& s = *reinterpret_cast<Direct4WgRescoreMrTpShared*>(
        raw_shared + ((1024u - (smem_u32(raw_shared) & 1023u)) & 1023u));

    const int tid = threadIdx.x;
    const int wg = tid >> 7;
    const int t_in_wg = tid & 127;
    const int warp_in_wg = __shfl_sync(0xffffffffu, t_in_wg >> 5, 0);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int quad = lane & 3;
    const std::uint32_t tok_in_blk = static_cast<std::uint32_t>(lane >> 2);

    std::uint8_t* local_base = view.peers[view.rank];
    const std::uint32_t bulk_gen =
        tp_dev::ld_cg_u32(reinterpret_cast<const std::uint32_t*>(local_base + view.layout.grid_gen_off)) + 1u;
    const std::size_t bulk_slot = static_cast<std::size_t>(bulk_gen & 1u);

    const std::int64_t lim_cap64 =
        static_cast<std::int64_t>(p.max_pages) * static_cast<std::int64_t>(p.tokens_per_page);
    const std::int32_t lim_cap = (lim_cap64 >= static_cast<std::int64_t>(INT32_MAX))
                                     ? INT32_MAX
                                     : static_cast<std::int32_t>(lim_cap64);

    const std::int32_t shard_count = view.tp_size;
    const std::int32_t shard_rank = view.rank;
    const std::int32_t shard_chunk = (p.max_cand_blocks + shard_count - 1) / shard_count;
    const std::int32_t shard_begin = std::min<std::int32_t>(p.max_cand_blocks, shard_rank * shard_chunk);
    const std::int32_t shard_end = std::min<std::int32_t>(p.max_cand_blocks, shard_begin + shard_chunk);
    const std::int32_t slice_len = shard_end - shard_begin;

    const std::uint32_t tpp = static_cast<std::uint32_t>(p.tokens_per_page);
    const std::uint32_t page_shift = static_cast<std::uint32_t>(ctz_u32(tpp));
    const std::uint32_t page_mask = tpp - 1u;
    const std::int64_t scale_plane_offset = static_cast<std::int64_t>(tpp) * kPackedBytesPerHead;

    for (std::int32_t chunk_base = 0; chunk_base < p.num_rows; chunk_base += kMrGroupTile) {
        const std::int32_t tile_n = min(kMrGroupTile, p.num_rows - chunk_base);
        build_rescore_groups_smem_512(
            p, chunk_base, tile_n, lim_cap, max_r, s.gb, s.packed_groups, s.num_groups, tid, warp, lane);

        const std::uint32_t ng = s.num_groups;
        for (std::uint32_t g = blockIdx.x; g < ng; g += gridDim.x) {
            const std::uint32_t pg = static_cast<std::uint32_t>(s.packed_groups[g]);
            const std::int32_t r0 = chunk_base + static_cast<std::int32_t>(pg & 0x3ffu);
            const int r_cnt = static_cast<int>((pg >> 10) & 0xfu);
            const bool valid_grp = ((pg >> 14) & 1u) != 0u;

            if (!valid_grp || slice_len <= 0) {
                for (int rr = 0; rr < r_cnt; ++rr) {
                    tp_dev::bulk_push_pos_smem_buf<kMathThreads>(view, r0 + rr, bulk_slot, 0u, nullptr, tid);
                    __syncthreads();
                }
                continue;
            }

            const std::int32_t req = p.row_requests[r0];
            const std::int32_t* req_pages = rescore_resolve_page_table_row(
                p.page_table, p.page_table_row_stride, p.page_table_num_rows, p.req_slot_ids, p.num_reqs, req);

            if (tid == 0) {
                s.score.fold = make_fold_table();
                s.valid_block_count = 0u;
            }
            if (tid < kMrMaxR) {
                if (tid < r_cnt) {
                    const std::int32_t raw_l = p.row_causal_limits[r0 + tid];
                    const std::int32_t cl = (raw_l <= 0) ? 0 : (raw_l > lim_cap ? lim_cap : raw_l);
                    s.row_lim[tid] = static_cast<std::uint32_t>(cl);
                    s.max_valid_blk[tid] = (cl + kCandidateBlockSize - 1) / kCandidateBlockSize;
                } else {
                    s.row_lim[tid] = 0u;
                    s.max_valid_blk[tid] = 0;
                }
            }
            __syncthreads();

            std::uint32_t max_lim_all = 0u;
            std::int32_t max_blk_all = 0;
#pragma unroll
            for (int rr = 0; rr < kMrMaxR; ++rr) {
                max_lim_all = max(max_lim_all, s.row_lim[rr]);
                max_blk_all = max(max_blk_all, s.max_valid_blk[rr]);
            }

            // Build candidate block union across rows 0..r_cnt-1.
            bool identical = (r_cnt == 1);
            std::int32_t b_row0 = -1;
            if (tid < slice_len) {
                b_row0 = p.candidate_blocks[static_cast<std::int64_t>(r0) * p.cand_row_stride + shard_begin + tid];
            }
            if (r_cnt > 1) {
                bool eq = true;
                if (tid < slice_len) {
                    for (int rr = 1; rr < r_cnt; ++rr) {
                        const std::int32_t br =
                            p.candidate_blocks[static_cast<std::int64_t>(r0 + rr) * p.cand_row_stride + shard_begin + tid];
                        if (br != b_row0) {
                            eq = false;
                            break;
                        }
                    }
                }
                identical = (__syncthreads_and(eq) != 0);
            }

            if (identical) {
                std::int32_t phys = -1;
                bool ok = false;
                if (tid < slice_len && b_row0 >= 0 && b_row0 < max_blk_all) {
                    const std::uint32_t page_idx =
                        (static_cast<std::uint32_t>(b_row0) * kCandidateBlockSize) >> page_shift;
                    if (page_idx < static_cast<std::uint32_t>(p.max_pages)) {
                        phys = rescore_load_phys_page(req_pages, page_idx, p.max_pages);
                        ok = (phys >= 0 && phys < p.num_pages);
                    }
                }
                const std::uint32_t mask = __ballot_sync(0xffffffffu, ok);
                if (mask) {
                    const int leader = __ffs(mask) - 1;
                    std::uint32_t base = 0u;
                    if (lane == leader) {
                        base = atomicAdd(&s.valid_block_count, static_cast<std::uint32_t>(__popc(mask)));
                    }
                    base = __shfl_sync(0xffffffffu, base, leader);
                    if (ok) {
                        const std::uint32_t slot = base + __popc(mask & ((1u << lane) - 1u));
                        const std::uint32_t rmask_bits = ((1u << r_cnt) - 1u) << 27;
                        s.valid_bm[slot] = static_cast<std::uint32_t>(b_row0) | rmask_bits;
                        s.score.valid_phys[slot] = phys;
                    }
                }
            } else {
#pragma unroll
                for (int k = 0; k < kMrTpHtSize / kMathThreads; ++k) {
                    s.ht[tid + k * kMathThreads] = 0xffffffffu;
                }
                __syncthreads();

                for (int rr = 0; rr < r_cnt; ++rr) {
                    if (tid < slice_len) {
                        const std::int32_t b = (rr == 0)
                            ? b_row0
                            : p.candidate_blocks[static_cast<std::int64_t>(r0 + rr) * p.cand_row_stride + shard_begin + tid];
                        if (b >= 0 && b < s.max_valid_blk[rr]) {
                            const std::uint32_t bu = static_cast<std::uint32_t>(b);
                            if (bu < kMrBlockIdMask) {
                                ht_insert_block_mask<kMrTpHtSize>(s.ht, bu, rr);
                            }
                        }
                    }
                }
                __syncthreads();

#pragma unroll
                for (int k = 0; k < kMrTpHtSize / kMathThreads; ++k) {
                    const std::uint32_t entry = s.ht[tid + k * kMathThreads];
                    std::int32_t phys = -1;
                    bool ok = false;
                    if (entry != 0xffffffffu) {
                        const std::uint32_t b = entry & kMrBlockIdMask;
                        const std::uint32_t page_idx = (b * kCandidateBlockSize) >> page_shift;
                        if (page_idx < static_cast<std::uint32_t>(p.max_pages)) {
                            phys = rescore_load_phys_page(req_pages, page_idx, p.max_pages);
                            ok = (phys >= 0 && phys < p.num_pages);
                        }
                    }
                    const std::uint32_t mask = __ballot_sync(0xffffffffu, ok);
                    if (mask) {
                        const int leader = __ffs(mask) - 1;
                        std::uint32_t base = 0u;
                        if (lane == leader) {
                            base = atomicAdd(&s.valid_block_count, static_cast<std::uint32_t>(__popc(mask)));
                        }
                        base = __shfl_sync(0xffffffffu, base, leader);
                        if (ok) {
                            const std::uint32_t slot = base + __popc(mask & ((1u << lane) - 1u));
                            s.valid_bm[slot] = entry;
                            s.score.valid_phys[slot] = phys;
                        }
                    }
                }
            }
            __syncthreads();

            if (wg < r_cnt) {
                build_q_smem_4wg_mr(s.score.q, s.score.weights[wg], s.score.fold, p, r0 + wg, wg * kHeads, t_in_wg);
            }
            if (r_cnt == 5 && wg == 0) {
                build_q_smem_4wg_mr(s.score.q, s.score.weights[4], s.score.fold, p, r0 + 4, 4 * kHeads, t_in_wg);
            }
            fence_proxy_async_shared();
            if (tid < kMrMaxR) s.buf.row_n_blocks[tid] = 0u;
            __syncthreads();

            const std::uint32_t n_blocks = s.valid_block_count;
            const bool direct_slot = (n_blocks <= 512u);

            // When !direct_slot (n_blocks > 512, e.g., L=64K..128K), precompute dense per-row
            // block indices ONCE so the WGMMA loop writes pos_scores with ZERO SMEM atomics!
            if (!direct_slot && n_blocks > 0u) {
                const std::uint32_t padded_nb =
                    ((n_blocks + kMathThreads - 1u) / kMathThreads) * kMathThreads;
                for (int rr = 0; rr < r_cnt; ++rr) {
                    for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < padded_nb; i += kMathThreads) {
                        const bool has =
                            (i < n_blocks) && (((s.valid_bm[i] >> (27 + rr)) & 1u) != 0u);
                        const std::uint32_t mask = __ballot_sync(0xffffffffu, has);
                        std::uint32_t rb = 0xffffu;
                        if (mask) {
                            const int leader = __ffs(mask) - 1;
                            std::uint32_t base = 0u;
                            if (lane == leader) {
                                base = atomicAdd(&s.buf.row_n_blocks[rr], static_cast<std::uint32_t>(__popc(mask)));
                            }
                            base = __shfl_sync(0xffffffffu, base, leader);
                            if (has) {
                                rb = base + __popc(mask & ((1u << lane) - 1u));
                                if (rb < 512u) {
                                    s.buf.row_blk_to_union[rr][rb] = static_cast<std::uint16_t>(i);
                                }
                            }
                        }
                        if (i < n_blocks) {
                            s.buf.blk_slot_for_row[rr][i] = (rb < 512u) ? static_cast<std::uint16_t>(rb) : 0xffffu;
                        }
                    }
                }
                __syncthreads();
            }

            if (n_blocks > 0u) {
                const std::uint64_t q0_base = make_q_descriptor(s.score.q, 0);
                const std::uint64_t q2_base = make_q_descriptor(s.score.q + 2 * kHeads * kHeadDim, 0);
                const std::uint64_t q4_base = make_q_descriptor(s.score.q + 4 * kHeads * kHeadDim, 0);
                const std::uint64_t q0_d[4] = {q0_base, q0_base + 2ull, q0_base + 4ull, q0_base + 6ull};
                const std::uint64_t q2_d[4] = {q2_base, q2_base + 2ull, q2_base + 4ull, q2_base + 6ull};
                const std::uint64_t q4_d[4] = {q4_base, q4_base + 2ull, q4_base + 4ull, q4_base + 6ull};

                const std::uint32_t total_tiles = (n_blocks + kBlocksPerTile - 1u) / kBlocksPerTile;
                const std::uint32_t first_tile = static_cast<std::uint32_t>(wg);
                const std::uint32_t my_steps =
                    (first_tile < total_tiles) ? ((total_tiles - 1u - first_tile) / kMathWgs + 1u) : 0u;

                auto direct_load_mr = [&](std::uint32_t tile, RawTile4WgMr& raw) {
                    const std::uint32_t idx0 = tile * kBlocksPerTile + static_cast<std::uint32_t>(2 * warp_in_wg);
                    const std::uint32_t idx1 = idx0 + 1u;
                    const bool ok0 = idx0 < n_blocks;
                    const bool ok1 = idx1 < n_blocks;
                    const std::uint32_t b0 = ok0 ? (s.valid_bm[idx0] & kMrBlockIdMask) : 0u;
                    const std::int32_t ph0 = ok0 ? s.score.valid_phys[idx0] : 0;
                    const std::uint32_t b1 = ok1 ? (s.valid_bm[idx1] & kMrBlockIdMask) : 0u;
                    const std::int32_t ph1 = ok1 ? s.score.valid_phys[idx1] : 0;
                    std::uint32_t dp0, dp1;
                    bool dv0, dv1;
                    load_k_block_direct<UseLdg>(p, page_mask, scale_plane_offset, b0, ph0, ok0,
                                                tok_in_blk, max_lim_all, quad, dp0, dv0, raw.d0, raw.s0);
                    load_k_block_direct<UseLdg>(p, page_mask, scale_plane_offset, b1, ph1, ok1,
                                                tok_in_blk, max_lim_all, quad, dp1, dv1, raw.d1, raw.s1);
                };

                auto fold_raw = [&](const RawTile4WgMr& cur, std::uint32_t (&a)[4][4], float& ksc0, float& ksc1) {
                    const std::uint32_t e0 = max_scale_exp(cur.s0);
                    const std::uint32_t e1 = max_scale_exp(cur.s1);
                    const std::uint32_t diff0 = scale_diff_clamped(cur.s0, e0, quad);
                    const std::uint32_t diff1 = scale_diff_clamped(cur.s1, e1, quad);
                    const std::uint32_t l0 = s.score.fold.lo[diff0], h0 = s.score.fold.hi[diff0];
                    const std::uint32_t l1 = s.score.fold.lo[diff1], h1 = s.score.fold.hi[diff1];
                    const std::uint32_t w0[4] = {cur.d0.x, cur.d0.y, cur.d0.z, cur.d0.w};
                    const std::uint32_t w1[4] = {cur.d1.x, cur.d1.y, cur.d1.z, cur.d1.w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint2 f0 = fold_group8(w0[j], l0, h0);
                        const uint2 f1 = fold_group8(w1[j], l1, h1);
                        a[j][0] = f0.x; a[j][1] = f1.x; a[j][2] = f0.y; a[j][3] = f1.y;
                    }
                    ksc0 = ue8m0_to_float(e0);
                    ksc1 = ue8m0_to_float(e1);
                };

                auto emit_score = [&](int rr, std::uint32_t idx0, std::uint32_t idx1, float sc0, float sc1) {
                    if (direct_slot) {
                        if (quad == 0 && idx0 < n_blocks) {
                            s.buf.pos_scores[rr][(idx0 << 3) | tok_in_blk] = sc0;
                        }
                        if (quad == 1 && idx1 < n_blocks) {
                            s.buf.pos_scores[rr][(idx1 << 3) | tok_in_blk] = sc1;
                        }
                    } else {
                        if (quad == 0 && idx0 < n_blocks) {
                            const std::uint32_t rb = static_cast<std::uint32_t>(s.buf.blk_slot_for_row[rr][idx0]);
                            if (rb < 512u) s.buf.pos_scores[rr][(rb << 3) | tok_in_blk] = sc0;
                        }
                        if (quad == 1 && idx1 < n_blocks) {
                            const std::uint32_t rb = static_cast<std::uint32_t>(s.buf.blk_slot_for_row[rr][idx1]);
                            if (rb < 512u) s.buf.pos_scores[rr][(rb << 3) | tok_in_blk] = sc1;
                        }
                    }
                };

                RawTile4WgMr raw[2];
                if (my_steps > 0u) direct_load_mr(first_tile, raw[0]);
                if (my_steps > 1u) direct_load_mr(first_tile + kMathWgs, raw[1]);

                if (r_cnt == 1) {
                    for (std::uint32_t step_pair = 0u; step_pair < my_steps; step_pair += 2u) {
#pragma unroll
                        for (int u = 0; u < 2; ++u) {
                            const std::uint32_t step = step_pair + static_cast<std::uint32_t>(u);
                            if (step >= my_steps) break;
                            std::uint32_t a[4][4];
                            float ksc0, ksc1;
                            fold_raw(raw[u], a, ksc0, ksc1);
                            float acc[16];
                            rs_issue_four_m64n32(acc, a, q0_d);
                            if (step + 2u < my_steps) direct_load_mr(first_tile + (step + 2u) * kMathWgs, raw[u]);
                            wgmma_wait_group<0>();
                            float sc0, sc1;
                            reduce_row_fp32_exact(acc, s.score.weights[0], quad, ksc0, ksc1, sc0, sc1);
                            const std::uint32_t idx0 = (first_tile + step * kMathWgs) * kBlocksPerTile + static_cast<std::uint32_t>(2 * warp_in_wg);
                            emit_score(0, idx0, idx0 + 1u, sc0, sc1);
                        }
                    }
                } else if (r_cnt == 2) {
                    for (std::uint32_t step_pair = 0u; step_pair < my_steps; step_pair += 2u) {
#pragma unroll
                        for (int u = 0; u < 2; ++u) {
                            const std::uint32_t step = step_pair + static_cast<std::uint32_t>(u);
                            if (step >= my_steps) break;
                            std::uint32_t a[4][4];
                            float ksc0, ksc1;
                            fold_raw(raw[u], a, ksc0, ksc1);
                            float acc01[32];
                            rs_issue_four_m64n64(acc01, a, q0_d);
                            if (step + 2u < my_steps) direct_load_mr(first_tile + (step + 2u) * kMathWgs, raw[u]);
                            wgmma_wait_group<0>();
                            const std::uint32_t idx0 = (first_tile + step * kMathWgs) * kBlocksPerTile + static_cast<std::uint32_t>(2 * warp_in_wg);
#pragma unroll
                            for (int rr = 0; rr < 2; ++rr) {
                                float sc0, sc1;
                                reduce_row_fp32_exact(&acc01[16 * rr], s.score.weights[rr], quad, ksc0, ksc1, sc0, sc1);
                                emit_score(rr, idx0, idx0 + 1u, sc0, sc1);
                            }
                        }
                    }
                } else {
                    for (std::uint32_t step_pair = 0u; step_pair < my_steps; step_pair += 2u) {
#pragma unroll
                        for (int u = 0; u < 2; ++u) {
                            const std::uint32_t step = step_pair + static_cast<std::uint32_t>(u);
                            if (step >= my_steps) break;
                            std::uint32_t a[4][4];
                            float ksc0, ksc1;
                            fold_raw(raw[u], a, ksc0, ksc1);
                            const std::uint32_t idx0 = (first_tile + step * kMathWgs) * kBlocksPerTile + static_cast<std::uint32_t>(2 * warp_in_wg);
                            const std::uint32_t idx1 = idx0 + 1u;

                            float acc01[32];
                            float acc23[32];
                            rs_issue_four_m64n64(acc01, a, q0_d);
                            if (r_cnt == 3) {
                                float (&acc2)[16] = *reinterpret_cast<float (*)[16]>(&acc23[0]);
                                rs_issue_four_m64n32(acc2, a, q2_d);
                                if (step + 2u < my_steps) direct_load_mr(first_tile + (step + 2u) * kMathWgs, raw[u]);
                                wgmma_wait_group<1>();
#pragma unroll
                                for (int rr = 0; rr < 2; ++rr) {
                                    float sc0, sc1;
                                    reduce_row_fp32_exact(&acc01[16 * rr], s.score.weights[rr], quad, ksc0, ksc1, sc0, sc1);
                                    emit_score(rr, idx0, idx1, sc0, sc1);
                                }
                                wgmma_wait_group<0>();
                                float sc0, sc1;
                                reduce_row_fp32_exact(acc2, s.score.weights[2], quad, ksc0, ksc1, sc0, sc1);
                                emit_score(2, idx0, idx1, sc0, sc1);
                            } else {
                                rs_issue_four_m64n64(acc23, a, q2_d);
                                if (r_cnt == 4 && step + 2u < my_steps) {
                                    direct_load_mr(first_tile + (step + 2u) * kMathWgs, raw[u]);
                                }
                                wgmma_wait_group<1>();
#pragma unroll
                                for (int rr = 0; rr < 2; ++rr) {
                                    float sc0, sc1;
                                    reduce_row_fp32_exact(&acc01[16 * rr], s.score.weights[rr], quad, ksc0, ksc1, sc0, sc1);
                                    emit_score(rr, idx0, idx1, sc0, sc1);
                                }
                                if (r_cnt == 5) {
                                    float (&acc4)[16] = *reinterpret_cast<float (*)[16]>(&acc01[0]);
                                    rs_issue_four_m64n32(acc4, a, q4_d);
                                    if (step + 2u < my_steps) direct_load_mr(first_tile + (step + 2u) * kMathWgs, raw[u]);
                                    wgmma_wait_group<1>();
#pragma unroll
                                    for (int rr = 0; rr < 2; ++rr) {
                                        float sc0, sc1;
                                        reduce_row_fp32_exact(&acc23[16 * rr], s.score.weights[2 + rr], quad, ksc0, ksc1, sc0, sc1);
                                        emit_score(2 + rr, idx0, idx1, sc0, sc1);
                                    }
                                    wgmma_wait_group<0>();
                                    float sc0, sc1;
                                    reduce_row_fp32_exact(acc4, s.score.weights[4], quad, ksc0, ksc1, sc0, sc1);
                                    emit_score(4, idx0, idx1, sc0, sc1);
                                } else {
                                    wgmma_wait_group<0>();
#pragma unroll
                                    for (int rr = 0; rr < 2; ++rr) {
                                        float sc0, sc1;
                                        reduce_row_fp32_exact(&acc23[16 * rr], s.score.weights[2 + rr], quad, ksc0, ksc1, sc0, sc1);
                                        emit_score(2 + rr, idx0, idx1, sc0, sc1);
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // All scoring finished; `s.score` is dead and safe to reuse as `s.sel`!
            __syncthreads();

            for (int rr = 0; rr < r_cnt; ++rr) {
                const std::uint32_t n_slots =
                    direct_slot ? (n_blocks << 3)
                                : (min(s.buf.row_n_blocks[rr], 512u) << 3);
                const std::uint32_t raw_my_cnt =
                    (n_slots > 0u)
                        ? mr_local_select_512(s.buf.pos_scores[rr], s.buf.row_blk_to_union[rr], s.valid_bm,
                                              n_slots, direct_slot, rr, s.row_lim[rr], s.sel, tid)
                        : 0u;
                tp_dev::bulk_push_pos_smem_buf<kMathThreads>(view, r0 + rr, bulk_slot, raw_my_cnt, s.sel.local_buf, tid);
                __syncthreads();
            }
        }
        __syncthreads();
    }

    tp_dev::bulk_arrive_and_signal_peers_dev<kMathThreads, -1>(view, bulk_gen, gridDim.x, tid);
}

// Multi-row Split-K TP-fused C1 rescore for B=1..66 (T <= 330, max_r = 5).
// Partitions the deduplicated candidate block union deterministically across `eff_splits` CTAs
// per request via `((b * 2654435761u) >> 24) % eff_splits == sp`, eliminating 2x-5x duplicate
// random K-cache gathers while keeping all 132 SMs busy.
template <bool UseLdg>
__global__ void __launch_bounds__(kMathThreads, 1)
rescore_tp_fused_split_mr5_kernel(const __grid_constant__ IndexerC1RescoreParams p,
                                  const __grid_constant__ tp_dev::ExchangeView view,
                                  int max_splits,
                                  select::Entry* __restrict__ split_entries,
                                  std::uint32_t* __restrict__ split_counts,
                                  std::uint32_t* __restrict__ split_done) {
    extern __shared__ std::uint8_t raw_shared[];
    auto& s = *reinterpret_cast<Direct4WgRescoreMrTpShared*>(
        raw_shared + ((1024u - (smem_u32(raw_shared) & 1023u)) & 1023u));

    const int tid = threadIdx.x;
    const int wg = tid >> 7;
    const int t_in_wg = tid & 127;
    const int warp_in_wg = __shfl_sync(0xffffffffu, t_in_wg >> 5, 0);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int quad = lane & 3;
    const std::uint32_t tok_in_blk = static_cast<std::uint32_t>(lane >> 2);

    std::uint8_t* local_base = view.peers[view.rank];
    const std::uint32_t bulk_gen =
        tp_dev::ld_cg_u32(reinterpret_cast<const std::uint32_t*>(local_base + view.layout.grid_gen_off)) + 1u;
    const std::size_t bulk_slot = static_cast<std::size_t>(bulk_gen & 1u);

    const std::int64_t lim_cap64 =
        static_cast<std::int64_t>(p.max_pages) * static_cast<std::int64_t>(p.tokens_per_page);
    const std::int32_t lim_cap = (lim_cap64 >= static_cast<std::int64_t>(INT32_MAX))
                                     ? INT32_MAX
                                     : static_cast<std::int32_t>(lim_cap64);

    const std::int32_t shard_count = view.tp_size;
    const std::int32_t shard_rank = view.rank;
    const std::int32_t shard_chunk = (p.max_cand_blocks + shard_count - 1) / shard_count;
    const std::int32_t shard_begin = std::min<std::int32_t>(p.max_cand_blocks, shard_rank * shard_chunk);
    const std::int32_t shard_end = std::min<std::int32_t>(p.max_cand_blocks, shard_begin + shard_chunk);
    const std::int32_t slice_len = shard_end - shard_begin;

    const std::uint32_t tpp = static_cast<std::uint32_t>(p.tokens_per_page);
    const std::uint32_t page_shift = static_cast<std::uint32_t>(ctz_u32(tpp));
    const std::uint32_t page_mask = tpp - 1u;
    const std::int64_t scale_plane_offset = static_cast<std::int64_t>(tpp) * kPackedBytesPerHead;

    build_rescore_groups_smem_512(
        p, 0, p.num_rows, lim_cap, kMrMaxR, s.gb, s.packed_groups, s.num_groups, tid, warp, lane);

    const std::uint32_t ng = s.num_groups;
    const std::uint32_t eff_splits =
        (ng > 0u) ? max(1u, min(static_cast<std::uint32_t>(max_splits), 132u / ng)) : 1u;
    const std::uint32_t total_tasks = ng * eff_splits;

    auto block_split = [&](std::uint32_t b) __attribute__((always_inline)) -> std::uint32_t {
        return ((b * 2654435761u) >> 24) % eff_splits;
    };

    for (std::uint32_t task = blockIdx.x; task < total_tasks; task += gridDim.x) {
        const std::uint32_t g = task / eff_splits;
        const std::uint32_t sp = task % eff_splits;
        const std::uint32_t pg = static_cast<std::uint32_t>(s.packed_groups[g]);
        const std::int32_t r0 = static_cast<std::int32_t>(pg & 0x3ffu);
        const int r_cnt = static_cast<int>((pg >> 10) & 0xfu);
        const bool valid_grp = ((pg >> 14) & 1u) != 0u;

        if (!valid_grp || slice_len <= 0) {
            if (sp == 0u) {
                for (int rr = 0; rr < r_cnt; ++rr) {
                    tp_dev::bulk_push_pos_smem_buf<kMathThreads>(view, r0 + rr, bulk_slot, 0u, nullptr, tid);
                    __syncthreads();
                }
            }
            continue;
        }

        const std::int32_t req = p.row_requests[r0];
        const std::int32_t* req_pages = rescore_resolve_page_table_row(
            p.page_table, p.page_table_row_stride, p.page_table_num_rows, p.req_slot_ids, p.num_reqs, req);

        if (tid == 0) {
            s.score.fold = make_fold_table();
            s.valid_block_count = 0u;
        }
        if (tid < kMrMaxR) {
            if (tid < r_cnt) {
                const std::int32_t raw_l = p.row_causal_limits[r0 + tid];
                const std::int32_t cl = (raw_l <= 0) ? 0 : (raw_l > lim_cap ? lim_cap : raw_l);
                s.row_lim[tid] = static_cast<std::uint32_t>(cl);
                s.max_valid_blk[tid] = (cl + kCandidateBlockSize - 1) / kCandidateBlockSize;
            } else {
                s.row_lim[tid] = 0u;
                s.max_valid_blk[tid] = 0;
            }
        }
        __syncthreads();

        std::uint32_t max_lim_all = 0u;
        std::int32_t max_blk_all = 0;
#pragma unroll
        for (int rr = 0; rr < kMrMaxR; ++rr) {
            max_lim_all = max(max_lim_all, s.row_lim[rr]);
            max_blk_all = max(max_blk_all, s.max_valid_blk[rr]);
        }

        bool identical = (r_cnt == 1);
        std::int32_t b_row0 = -1;
        if (tid < slice_len) {
            b_row0 = p.candidate_blocks[static_cast<std::int64_t>(r0) * p.cand_row_stride + shard_begin + tid];
        }
        if (r_cnt > 1) {
            bool eq = true;
            if (tid < slice_len) {
                for (int rr = 1; rr < r_cnt; ++rr) {
                    const std::int32_t br =
                        p.candidate_blocks[static_cast<std::int64_t>(r0 + rr) * p.cand_row_stride + shard_begin + tid];
                    if (br != b_row0) {
                        eq = false;
                        break;
                    }
                }
            }
            identical = (__syncthreads_and(eq) != 0);
        }

        if (identical) {
            std::int32_t phys = -1;
            bool ok = false;
            if (tid < slice_len && b_row0 >= 0 && b_row0 < max_blk_all) {
                const std::uint32_t bu = static_cast<std::uint32_t>(b_row0);
                if (eff_splits == 1u || block_split(bu) == sp) {
                    const std::uint32_t page_idx = (bu * kCandidateBlockSize) >> page_shift;
                    if (page_idx < static_cast<std::uint32_t>(p.max_pages)) {
                        phys = rescore_load_phys_page(req_pages, page_idx, p.max_pages);
                        ok = (phys >= 0 && phys < p.num_pages);
                    }
                }
            }
            const std::uint32_t mask = __ballot_sync(0xffffffffu, ok);
            if (mask) {
                const int leader = __ffs(mask) - 1;
                std::uint32_t base = 0u;
                if (lane == leader) {
                    base = atomicAdd(&s.valid_block_count, static_cast<std::uint32_t>(__popc(mask)));
                }
                base = __shfl_sync(0xffffffffu, base, leader);
                if (ok) {
                    const std::uint32_t slot = base + __popc(mask & ((1u << lane) - 1u));
                    const std::uint32_t rmask_bits = ((1u << r_cnt) - 1u) << 27;
                    s.valid_bm[slot] = static_cast<std::uint32_t>(b_row0) | rmask_bits;
                    s.score.valid_phys[slot] = phys;
                }
            }
        } else {
#pragma unroll
            for (int k = 0; k < kMrTpHtSize / kMathThreads; ++k) {
                s.ht[tid + k * kMathThreads] = 0xffffffffu;
            }
            __syncthreads();

            for (int rr = 0; rr < r_cnt; ++rr) {
                if (tid < slice_len) {
                    const std::int32_t b = (rr == 0)
                        ? b_row0
                        : p.candidate_blocks[static_cast<std::int64_t>(r0 + rr) * p.cand_row_stride + shard_begin + tid];
                    if (b >= 0 && b < s.max_valid_blk[rr]) {
                        const std::uint32_t bu = static_cast<std::uint32_t>(b);
                        if (bu < kMrBlockIdMask && (eff_splits == 1u || block_split(bu) == sp)) {
                            ht_insert_block_mask<kMrTpHtSize>(s.ht, bu, rr);
                        }
                    }
                }
            }
            __syncthreads();

#pragma unroll
            for (int k = 0; k < kMrTpHtSize / kMathThreads; ++k) {
                const std::uint32_t entry = s.ht[tid + k * kMathThreads];
                std::int32_t phys = -1;
                bool ok = false;
                if (entry != 0xffffffffu) {
                    const std::uint32_t b = entry & kMrBlockIdMask;
                    const std::uint32_t page_idx = (b * kCandidateBlockSize) >> page_shift;
                    if (page_idx < static_cast<std::uint32_t>(p.max_pages)) {
                        phys = rescore_load_phys_page(req_pages, page_idx, p.max_pages);
                        ok = (phys >= 0 && phys < p.num_pages);
                    }
                }
                const std::uint32_t mask = __ballot_sync(0xffffffffu, ok);
                if (mask) {
                    const int leader = __ffs(mask) - 1;
                    std::uint32_t base = 0u;
                    if (lane == leader) {
                        base = atomicAdd(&s.valid_block_count, static_cast<std::uint32_t>(__popc(mask)));
                    }
                    base = __shfl_sync(0xffffffffu, base, leader);
                    if (ok) {
                        const std::uint32_t slot = base + __popc(mask & ((1u << lane) - 1u));
                        s.valid_bm[slot] = entry;
                        s.score.valid_phys[slot] = phys;
                    }
                }
            }
        }
        __syncthreads();

        const std::uint32_t n_blocks = s.valid_block_count;
        const bool direct_slot = (n_blocks <= 512u);

        if (n_blocks > 0u) {
            if (wg < r_cnt) {
                build_q_smem_4wg_mr(s.score.q, s.score.weights[wg], s.score.fold, p, r0 + wg, wg * kHeads, t_in_wg);
            }
            if (r_cnt == 5 && wg == 0) {
                build_q_smem_4wg_mr(s.score.q, s.score.weights[4], s.score.fold, p, r0 + 4, 4 * kHeads, t_in_wg);
            }
            fence_proxy_async_shared();
            if (tid < kMrMaxR) s.buf.row_n_blocks[tid] = 0u;
            __syncthreads();

            if (!direct_slot) {
                const std::uint32_t padded_nb =
                    ((n_blocks + kMathThreads - 1u) / kMathThreads) * kMathThreads;
                for (int rr = 0; rr < r_cnt; ++rr) {
                    for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < padded_nb; i += kMathThreads) {
                        const bool has =
                            (i < n_blocks) && (((s.valid_bm[i] >> (27 + rr)) & 1u) != 0u);
                        const std::uint32_t mask = __ballot_sync(0xffffffffu, has);
                        std::uint32_t rb = 0xffffu;
                        if (mask) {
                            const int leader = __ffs(mask) - 1;
                            std::uint32_t base = 0u;
                            if (lane == leader) {
                                base = atomicAdd(&s.buf.row_n_blocks[rr], static_cast<std::uint32_t>(__popc(mask)));
                            }
                            base = __shfl_sync(0xffffffffu, base, leader);
                            if (has) {
                                rb = base + __popc(mask & ((1u << lane) - 1u));
                                if (rb < 512u) {
                                    s.buf.row_blk_to_union[rr][rb] = static_cast<std::uint16_t>(i);
                                }
                            }
                        }
                        if (i < n_blocks) {
                            s.buf.blk_slot_for_row[rr][i] = (rb < 512u) ? static_cast<std::uint16_t>(rb) : 0xffffu;
                        }
                    }
                }
                __syncthreads();
            }

            const std::uint64_t q0_base = make_q_descriptor(s.score.q, 0);
            const std::uint64_t q2_base = make_q_descriptor(s.score.q + 2 * kHeads * kHeadDim, 0);
            const std::uint64_t q4_base = make_q_descriptor(s.score.q + 4 * kHeads * kHeadDim, 0);
            const std::uint64_t q0_d[4] = {q0_base, q0_base + 2ull, q0_base + 4ull, q0_base + 6ull};
            const std::uint64_t q2_d[4] = {q2_base, q2_base + 2ull, q2_base + 4ull, q2_base + 6ull};
            const std::uint64_t q4_d[4] = {q4_base, q4_base + 2ull, q4_base + 4ull, q4_base + 6ull};

            const std::uint32_t total_tiles = (n_blocks + kBlocksPerTile - 1u) / kBlocksPerTile;
            const std::uint32_t first_tile = static_cast<std::uint32_t>(wg);
            const std::uint32_t my_steps =
                (first_tile < total_tiles) ? ((total_tiles - 1u - first_tile) / kMathWgs + 1u) : 0u;

            auto direct_load_mr = [&](std::uint32_t tile, RawTile4WgMr& raw) {
                const std::uint32_t idx0 = tile * kBlocksPerTile + static_cast<std::uint32_t>(2 * warp_in_wg);
                const std::uint32_t idx1 = idx0 + 1u;
                const bool ok0 = idx0 < n_blocks;
                const bool ok1 = idx1 < n_blocks;
                const std::uint32_t b0 = ok0 ? (s.valid_bm[idx0] & kMrBlockIdMask) : 0u;
                const std::int32_t ph0 = ok0 ? s.score.valid_phys[idx0] : 0;
                const std::uint32_t b1 = ok1 ? (s.valid_bm[idx1] & kMrBlockIdMask) : 0u;
                const std::int32_t ph1 = ok1 ? s.score.valid_phys[idx1] : 0;
                std::uint32_t dp0, dp1;
                bool dv0, dv1;
                load_k_block_direct<UseLdg>(p, page_mask, scale_plane_offset, b0, ph0, ok0,
                                            tok_in_blk, max_lim_all, quad, dp0, dv0, raw.d0, raw.s0);
                load_k_block_direct<UseLdg>(p, page_mask, scale_plane_offset, b1, ph1, ok1,
                                            tok_in_blk, max_lim_all, quad, dp1, dv1, raw.d1, raw.s1);
            };

            auto fold_raw = [&](const RawTile4WgMr& cur, std::uint32_t (&a)[4][4], float& ksc0, float& ksc1) {
                const std::uint32_t e0 = max_scale_exp(cur.s0);
                const std::uint32_t e1 = max_scale_exp(cur.s1);
                const std::uint32_t diff0 = scale_diff_clamped(cur.s0, e0, quad);
                const std::uint32_t diff1 = scale_diff_clamped(cur.s1, e1, quad);
                const std::uint32_t l0 = s.score.fold.lo[diff0], h0 = s.score.fold.hi[diff0];
                const std::uint32_t l1 = s.score.fold.lo[diff1], h1 = s.score.fold.hi[diff1];
                const std::uint32_t w0[4] = {cur.d0.x, cur.d0.y, cur.d0.z, cur.d0.w};
                const std::uint32_t w1[4] = {cur.d1.x, cur.d1.y, cur.d1.z, cur.d1.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint2 f0 = fold_group8(w0[j], l0, h0);
                    const uint2 f1 = fold_group8(w1[j], l1, h1);
                    a[j][0] = f0.x; a[j][1] = f1.x; a[j][2] = f0.y; a[j][3] = f1.y;
                }
                ksc0 = ue8m0_to_float(e0);
                ksc1 = ue8m0_to_float(e1);
            };

            auto emit_score = [&](int rr, std::uint32_t idx0, std::uint32_t idx1, float sc0, float sc1) {
                if (direct_slot) {
                    if (quad == 0 && idx0 < n_blocks) {
                        s.buf.pos_scores[rr][(idx0 << 3) | tok_in_blk] = sc0;
                    }
                    if (quad == 1 && idx1 < n_blocks) {
                        s.buf.pos_scores[rr][(idx1 << 3) | tok_in_blk] = sc1;
                    }
                } else {
                    if (quad == 0 && idx0 < n_blocks) {
                        const std::uint32_t rb = static_cast<std::uint32_t>(s.buf.blk_slot_for_row[rr][idx0]);
                        if (rb < 512u) s.buf.pos_scores[rr][(rb << 3) | tok_in_blk] = sc0;
                    }
                    if (quad == 1 && idx1 < n_blocks) {
                        const std::uint32_t rb = static_cast<std::uint32_t>(s.buf.blk_slot_for_row[rr][idx1]);
                        if (rb < 512u) s.buf.pos_scores[rr][(rb << 3) | tok_in_blk] = sc1;
                    }
                }
            };

            RawTile4WgMr raw[2];
            if (my_steps > 0u) direct_load_mr(first_tile, raw[0]);
            if (my_steps > 1u) direct_load_mr(first_tile + kMathWgs, raw[1]);

            if (r_cnt == 1) {
                for (std::uint32_t step_pair = 0u; step_pair < my_steps; step_pair += 2u) {
#pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        const std::uint32_t step = step_pair + static_cast<std::uint32_t>(u);
                        if (step >= my_steps) break;
                        std::uint32_t a[4][4];
                        float ksc0, ksc1;
                        fold_raw(raw[u], a, ksc0, ksc1);
                        float acc[16];
                        rs_issue_four_m64n32(acc, a, q0_d);
                        if (step + 2u < my_steps) direct_load_mr(first_tile + (step + 2u) * kMathWgs, raw[u]);
                        wgmma_wait_group<0>();
                        float sc0, sc1;
                        reduce_row_fp32_exact(acc, s.score.weights[0], quad, ksc0, ksc1, sc0, sc1);
                        const std::uint32_t idx0 = (first_tile + step * kMathWgs) * kBlocksPerTile + static_cast<std::uint32_t>(2 * warp_in_wg);
                        emit_score(0, idx0, idx0 + 1u, sc0, sc1);
                    }
                }
            } else if (r_cnt == 2) {
                for (std::uint32_t step_pair = 0u; step_pair < my_steps; step_pair += 2u) {
#pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        const std::uint32_t step = step_pair + static_cast<std::uint32_t>(u);
                        if (step >= my_steps) break;
                        std::uint32_t a[4][4];
                        float ksc0, ksc1;
                        fold_raw(raw[u], a, ksc0, ksc1);
                        float acc01[32];
                        rs_issue_four_m64n64(acc01, a, q0_d);
                        if (step + 2u < my_steps) direct_load_mr(first_tile + (step + 2u) * kMathWgs, raw[u]);
                        wgmma_wait_group<0>();
                        const std::uint32_t idx0 = (first_tile + step * kMathWgs) * kBlocksPerTile + static_cast<std::uint32_t>(2 * warp_in_wg);
#pragma unroll
                        for (int rr = 0; rr < 2; ++rr) {
                            float sc0, sc1;
                            reduce_row_fp32_exact(&acc01[16 * rr], s.score.weights[rr], quad, ksc0, ksc1, sc0, sc1);
                            emit_score(rr, idx0, idx0 + 1u, sc0, sc1);
                        }
                    }
                }
            } else {
                for (std::uint32_t step_pair = 0u; step_pair < my_steps; step_pair += 2u) {
#pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        const std::uint32_t step = step_pair + static_cast<std::uint32_t>(u);
                        if (step >= my_steps) break;
                        std::uint32_t a[4][4];
                        float ksc0, ksc1;
                        fold_raw(raw[u], a, ksc0, ksc1);
                        const std::uint32_t idx0 = (first_tile + step * kMathWgs) * kBlocksPerTile + static_cast<std::uint32_t>(2 * warp_in_wg);
                        const std::uint32_t idx1 = idx0 + 1u;

                        float acc01[32];
                        float acc23[32];
                        rs_issue_four_m64n64(acc01, a, q0_d);
                        if (r_cnt == 3) {
                            float (&acc2)[16] = *reinterpret_cast<float (*)[16]>(&acc23[0]);
                            rs_issue_four_m64n32(acc2, a, q2_d);
                            if (step + 2u < my_steps) direct_load_mr(first_tile + (step + 2u) * kMathWgs, raw[u]);
                            wgmma_wait_group<1>();
#pragma unroll
                            for (int rr = 0; rr < 2; ++rr) {
                                float sc0, sc1;
                                reduce_row_fp32_exact(&acc01[16 * rr], s.score.weights[rr], quad, ksc0, ksc1, sc0, sc1);
                                emit_score(rr, idx0, idx1, sc0, sc1);
                            }
                            wgmma_wait_group<0>();
                            float sc0, sc1;
                            reduce_row_fp32_exact(acc2, s.score.weights[2], quad, ksc0, ksc1, sc0, sc1);
                            emit_score(2, idx0, idx1, sc0, sc1);
                        } else {
                            rs_issue_four_m64n64(acc23, a, q2_d);
                            if (r_cnt == 4 && step + 2u < my_steps) {
                                direct_load_mr(first_tile + (step + 2u) * kMathWgs, raw[u]);
                            }
                            wgmma_wait_group<1>();
#pragma unroll
                            for (int rr = 0; rr < 2; ++rr) {
                                float sc0, sc1;
                                reduce_row_fp32_exact(&acc01[16 * rr], s.score.weights[rr], quad, ksc0, ksc1, sc0, sc1);
                                emit_score(rr, idx0, idx1, sc0, sc1);
                            }
                            if (r_cnt == 5) {
                                float (&acc4)[16] = *reinterpret_cast<float (*)[16]>(&acc01[0]);
                                rs_issue_four_m64n32(acc4, a, q4_d);
                                if (step + 2u < my_steps) direct_load_mr(first_tile + (step + 2u) * kMathWgs, raw[u]);
                                wgmma_wait_group<1>();
#pragma unroll
                                for (int rr = 0; rr < 2; ++rr) {
                                    float sc0, sc1;
                                    reduce_row_fp32_exact(&acc23[16 * rr], s.score.weights[2 + rr], quad, ksc0, ksc1, sc0, sc1);
                                    emit_score(2 + rr, idx0, idx1, sc0, sc1);
                                }
                                wgmma_wait_group<0>();
                                float sc0, sc1;
                                reduce_row_fp32_exact(acc4, s.score.weights[4], quad, ksc0, ksc1, sc0, sc1);
                                emit_score(4, idx0, idx1, sc0, sc1);
                            } else {
                                wgmma_wait_group<0>();
#pragma unroll
                                for (int rr = 0; rr < 2; ++rr) {
                                    float sc0, sc1;
                                    reduce_row_fp32_exact(&acc23[16 * rr], s.score.weights[2 + rr], quad, ksc0, ksc1, sc0, sc1);
                                    emit_score(2 + rr, idx0, idx1, sc0, sc1);
                                }
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();

        if (eff_splits == 1u) {
            for (int rr = 0; rr < r_cnt; ++rr) {
                const std::uint32_t n_slots =
                    (n_blocks == 0u) ? 0u
                                     : (direct_slot ? (n_blocks << 3)
                                                    : (min(s.buf.row_n_blocks[rr], 512u) << 3));
                const std::uint32_t raw_my_cnt =
                    (n_slots > 0u)
                        ? mr_local_select_512(s.buf.pos_scores[rr], s.buf.row_blk_to_union[rr], s.valid_bm,
                                              n_slots, direct_slot, rr, s.row_lim[rr], s.sel, tid)
                        : 0u;
                tp_dev::bulk_push_pos_smem_buf<kMathThreads>(view, r0 + rr, bulk_slot, raw_my_cnt, s.sel.local_buf, tid);
                __syncthreads();
            }
        } else {
            for (int rr = 0; rr < r_cnt; ++rr) {
                const std::uint32_t n_slots =
                    (n_blocks == 0u) ? 0u
                                     : (direct_slot ? (n_blocks << 3)
                                                    : (min(s.buf.row_n_blocks[rr], 512u) << 3));
                const std::uint32_t raw_my_cnt =
                    (n_slots > 0u)
                        ? mr_local_select_512(s.buf.pos_scores[rr], s.buf.row_blk_to_union[rr], s.valid_bm,
                                              n_slots, direct_slot, rr, s.row_lim[rr], s.sel, tid)
                        : 0u;
                const std::size_t slot_idx =
                    static_cast<std::size_t>(r0 + rr) * static_cast<std::size_t>(eff_splits) + sp;
                select::Entry* dst_e = split_entries + slot_idx * static_cast<std::size_t>(kTopK);
                if (static_cast<std::uint32_t>(tid) < raw_my_cnt) {
                    dst_e[tid] = s.sel.local_buf[tid];
                }
                if (tid == 0) {
                    split_counts[slot_idx] = raw_my_cnt;
                }
                __syncthreads();
            }
            __threadfence();
            __syncthreads();
            if (tid == 0) {
                const std::uint32_t prev = tp_dev::atomic_add_acq_rel_gpu(&split_done[g], 1u);
                s.is_last_split = (prev == eff_splits - 1u) ? 1 : 0;
            }
            __syncthreads();
            if (s.is_last_split) {
                for (int rr = 0; rr < r_cnt; ++rr) {
                    const std::size_t row_base =
                        static_cast<std::size_t>(r0 + rr) * static_cast<std::size_t>(eff_splits);
                    const select::Entry* row_sp_e = split_entries + row_base * static_cast<std::size_t>(kTopK);
                    const std::uint32_t* row_sp_c = split_counts + row_base;
                    const std::uint32_t raw_my_cnt = tp_dev::reduce_splits_cg_to_smem_512<-1>(
                        row_sp_e, row_sp_c, static_cast<std::int32_t>(eff_splits), kTopK, s.tp, tid);
                    tp_dev::bulk_push_pos_smem_buf<kMathThreads>(
                        view, r0 + rr, bulk_slot, raw_my_cnt, s.tp.local_buf, tid);
                    __syncthreads();
                }
            }
        }
        __syncthreads();
    }

    tp_dev::bulk_arrive_and_signal_peers_dev<kMathThreads, -1>(view, bulk_gen, gridDim.x, tid);
}

// ============================================================================
// Wider G = 8 Prefill TP-Sharded C1 Rescore (2x m64n128k32 WGMMA!)
// - Packs up to 8 consecutive same-request prefill tokens per CTA.
// - 1x K-load + 1x MXFP4 fold across all 8 rows; 2x full-width m64n128k32 WGMMAs
//   (2.4x fewer WGMMA chains/row vs r=5, 0 B workspace, 100% SMEM-resident <= 227 KiB).
// - Exact FP32 FMA head reduction (`reduce_row_fp32_exact`) -> 100% bit-exact parity!
// - Automatic lossless 4+4 sub-split if a group's unique block union > 2432 (even at 0% overlap!).
// ============================================================================

struct Direct4WgRescoreG8TpShared {
    union {
        struct {
            alignas(128) std::uint8_t q[kG8MaxR * kHeads * kHeadDim];  // 32,768 B
            float weights[kG8MaxR][kHeads];                            // 1,024 B
            FoldTable fold;                                            // 80 B
            std::int32_t valid_phys[kG8TpMaxUnique];                   // 9,728 B
        } score;                                                       // 43,600 B
        struct {
            MrSelectSlot sel;                                          // ~10.4 KB
            std::uint16_t row_blk_to_union[512];                       // 1,024 B (1 row at a time!)
        } post;                                                        // ~11.5 KB
    };
    std::uint32_t valid_bm[kG8TpMaxUnique];                            // 9,728 B (rmask<<24 | blk_id)
    std::uint16_t packed_groups[kMrGroupTile];                         // 2,048 B
    std::uint32_t valid_block_count;
    std::uint32_t num_groups;
    std::uint32_t row_lim[kG8MaxR];
    std::int32_t max_valid_blk[kG8MaxR];
    union {
        MrGroupBuildScratch gb;                                        // ~9 KB
        std::uint32_t ht[kG8TpHtSize];                                 // 32 KB (load <= 50% even at 0% overlap!)
        struct {
            float pos_scores[kG8MaxR][kPosCap];                        // 131,072 B (FP32 exact!)
            std::uint16_t blk_slot_for_row[kG8MaxR][kG8TpMaxUnique];   // 38,912 B
            std::uint32_t row_n_blocks[kG8MaxR];                       // 32 B
        } buf;                                                         // 170,016 B
    };
};
static_assert(sizeof(Direct4WgRescoreG8TpShared) + 1024u <= 227u * 1024u,
              "Direct4WgRescoreG8TpShared exceeds 227 KiB SMEM limit");

template <bool UseLdg>
__global__ void __launch_bounds__(kMathThreads, 1)
rescore_tp_fused_g8_kernel(const __grid_constant__ IndexerC1RescoreParams p,
                           const __grid_constant__ tp_dev::ExchangeView view) {
    extern __shared__ std::uint8_t raw_shared[];
    auto& s = *reinterpret_cast<Direct4WgRescoreG8TpShared*>(
        raw_shared + ((1024u - (smem_u32(raw_shared) & 1023u)) & 1023u));

    const int tid = threadIdx.x;
    const int wg = tid >> 7;
    const int t_in_wg = tid & 127;
    const int warp_in_wg = __shfl_sync(0xffffffffu, t_in_wg >> 5, 0);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int quad = lane & 3;
    const std::uint32_t tok_in_blk = static_cast<std::uint32_t>(lane >> 2);

    std::uint8_t* local_base = view.peers[view.rank];
    const std::uint32_t bulk_gen =
        tp_dev::ld_cg_u32(reinterpret_cast<const std::uint32_t*>(local_base + view.layout.grid_gen_off)) + 1u;
    const std::size_t bulk_slot = static_cast<std::size_t>(bulk_gen & 1u);

    const std::int64_t lim_cap64 =
        static_cast<std::int64_t>(p.max_pages) * static_cast<std::int64_t>(p.tokens_per_page);
    const std::int32_t lim_cap = (lim_cap64 >= static_cast<std::int64_t>(INT32_MAX))
                                     ? INT32_MAX
                                     : static_cast<std::int32_t>(lim_cap64);

    const std::int32_t shard_count = view.tp_size;
    const std::int32_t shard_rank = view.rank;
    const std::int32_t shard_chunk = (p.max_cand_blocks + shard_count - 1) / shard_count;
    const std::int32_t shard_begin = std::min<std::int32_t>(p.max_cand_blocks, shard_rank * shard_chunk);
    const std::int32_t shard_end = std::min<std::int32_t>(p.max_cand_blocks, shard_begin + shard_chunk);
    const std::int32_t slice_len = shard_end - shard_begin;

    const std::uint32_t tpp = static_cast<std::uint32_t>(p.tokens_per_page);
    const std::uint32_t page_shift = static_cast<std::uint32_t>(ctz_u32(tpp));
    const std::uint32_t page_mask = tpp - 1u;
    const std::int64_t scale_plane_offset = static_cast<std::int64_t>(tpp) * kPackedBytesPerHead;

    for (std::int32_t chunk_base = 0; chunk_base < p.num_rows; chunk_base += kMrGroupTile) {
        const std::int32_t tile_n = min(kMrGroupTile, p.num_rows - chunk_base);
        build_rescore_groups_smem_512(
            p, chunk_base, tile_n, lim_cap, kG8MaxR, s.gb, s.packed_groups, s.num_groups, tid, warp, lane);

        const std::uint32_t ng = s.num_groups;
        for (std::uint32_t g = blockIdx.x; g < ng; g += gridDim.x) {
            const std::uint32_t pg = static_cast<std::uint32_t>(s.packed_groups[g]);
            const std::int32_t grp_r0 = chunk_base + static_cast<std::int32_t>(pg & 0x3ffu);
            const int grp_rcnt = static_cast<int>((pg >> 10) & 0xfu);
            const bool valid_grp = ((pg >> 14) & 1u) != 0u;

            if (!valid_grp || slice_len <= 0) {
                for (int rr = 0; rr < grp_rcnt; ++rr) {
                    tp_dev::bulk_push_pos_smem_buf<kMathThreads>(view, grp_r0 + rr, bulk_slot, 0u, nullptr, tid);
                    __syncthreads();
                }
                continue;
            }

            const std::int32_t req = p.row_requests[grp_r0];
            const std::int32_t* req_pages = rescore_resolve_page_table_row(
                p.page_table, p.page_table_row_stride, p.page_table_num_rows, p.req_slot_ids, p.num_reqs, req);

            // Process full group in 1 pass; if union > kG8TpMaxUnique (2432), split cleanly into 4 + (r-4)!
            int sub_offset = 0;
            int sub_limit = grp_rcnt;
            while (sub_offset < grp_rcnt) {
                const std::int32_t r0 = grp_r0 + sub_offset;
                int r_cnt = min(sub_limit, grp_rcnt - sub_offset);

                if (tid == 0) {
                    s.score.fold = make_fold_table();
                    s.valid_block_count = 0u;
                }
                if (tid < kG8MaxR) {
                    if (tid < r_cnt) {
                        const std::int32_t raw_l = p.row_causal_limits[r0 + tid];
                        const std::int32_t cl = (raw_l <= 0) ? 0 : (raw_l > lim_cap ? lim_cap : raw_l);
                        s.row_lim[tid] = static_cast<std::uint32_t>(cl);
                        s.max_valid_blk[tid] = (cl + kCandidateBlockSize - 1) / kCandidateBlockSize;
                    } else {
                        s.row_lim[tid] = 0u;
                        s.max_valid_blk[tid] = 0;
                    }
                }
                __syncthreads();

                std::uint32_t max_lim_all = 0u;
                std::int32_t max_blk_all = 0;
#pragma unroll
                for (int rr = 0; rr < kG8MaxR; ++rr) {
                    max_lim_all = max(max_lim_all, s.row_lim[rr]);
                    max_blk_all = max(max_blk_all, s.max_valid_blk[rr]);
                }

                bool identical = (r_cnt == 1);
                std::int32_t b_row0 = -1;
                if (tid < slice_len) {
                    b_row0 = p.candidate_blocks[static_cast<std::int64_t>(r0) * p.cand_row_stride + shard_begin + tid];
                }
                if (r_cnt > 1) {
                    bool eq = true;
                    if (tid < slice_len) {
                        for (int rr = 1; rr < r_cnt; ++rr) {
                            const std::int32_t br =
                                p.candidate_blocks[static_cast<std::int64_t>(r0 + rr) * p.cand_row_stride + shard_begin + tid];
                            if (br != b_row0) {
                                eq = false;
                                break;
                            }
                        }
                    }
                    identical = (__syncthreads_and(eq) != 0);
                }

                if (identical) {
                    std::int32_t phys = -1;
                    bool ok = false;
                    if (tid < slice_len && b_row0 >= 0 && b_row0 < max_blk_all) {
                        const std::uint32_t page_idx =
                            (static_cast<std::uint32_t>(b_row0) * kCandidateBlockSize) >> page_shift;
                        if (page_idx < static_cast<std::uint32_t>(p.max_pages)) {
                            phys = rescore_load_phys_page(req_pages, page_idx, p.max_pages);
                            ok = (phys >= 0 && phys < p.num_pages);
                        }
                    }
                    const std::uint32_t mask = __ballot_sync(0xffffffffu, ok);
                    if (mask) {
                        const int leader = __ffs(mask) - 1;
                        std::uint32_t base = 0u;
                        if (lane == leader) {
                            base = atomicAdd(&s.valid_block_count, static_cast<std::uint32_t>(__popc(mask)));
                        }
                        base = __shfl_sync(0xffffffffu, base, leader);
                        if (ok) {
                            const std::uint32_t slot = base + __popc(mask & ((1u << lane) - 1u));
                            const std::uint32_t rmask_bits = ((1u << r_cnt) - 1u) << 24;
                            s.valid_bm[slot] = static_cast<std::uint32_t>(b_row0) | rmask_bits;
                            s.score.valid_phys[slot] = phys;
                        }
                    }
                } else {
#pragma unroll
                    for (int k = 0; k < kG8TpHtSize / kMathThreads; ++k) {
                        s.ht[tid + k * kMathThreads] = 0xffffffffu;
                    }
                    __syncthreads();

                    for (int rr = 0; rr < r_cnt; ++rr) {
                        if (tid < slice_len) {
                            const std::int32_t b = (rr == 0)
                                ? b_row0
                                : p.candidate_blocks[static_cast<std::int64_t>(r0 + rr) * p.cand_row_stride + shard_begin + tid];
                            if (b >= 0 && b < s.max_valid_blk[rr]) {
                                const std::uint32_t bu = static_cast<std::uint32_t>(b);
                                if (bu < kG8BlockIdMask) {
                                    ht_insert_block_mask<kG8TpHtSize, 24>(s.ht, bu, rr);
                                }
                            }
                        }
                    }
                    __syncthreads();

#pragma unroll
                    for (int k = 0; k < kG8TpHtSize / kMathThreads; ++k) {
                        const std::uint32_t entry = s.ht[tid + k * kMathThreads];
                        std::int32_t phys = -1;
                        bool ok = false;
                        if (entry != 0xffffffffu) {
                            const std::uint32_t b = entry & kG8BlockIdMask;
                            const std::uint32_t page_idx = (b * kCandidateBlockSize) >> page_shift;
                            if (page_idx < static_cast<std::uint32_t>(p.max_pages)) {
                                phys = rescore_load_phys_page(req_pages, page_idx, p.max_pages);
                                ok = (phys >= 0 && phys < p.num_pages);
                            }
                        }
                        const std::uint32_t mask = __ballot_sync(0xffffffffu, ok);
                        if (mask) {
                            const int leader = __ffs(mask) - 1;
                            std::uint32_t base = 0u;
                            if (lane == leader) {
                                base = atomicAdd(&s.valid_block_count, static_cast<std::uint32_t>(__popc(mask)));
                            }
                            base = __shfl_sync(0xffffffffu, base, leader);
                            if (ok) {
                                const std::uint32_t slot = base + __popc(mask & ((1u << lane) - 1u));
                                if (slot < static_cast<std::uint32_t>(kG8TpMaxUnique)) {
                                    s.valid_bm[slot] = entry;
                                    s.score.valid_phys[slot] = phys;
                                }
                            }
                        }
                    }
                }
                __syncthreads();

                const std::uint32_t n_blocks = s.valid_block_count;
                if (n_blocks > static_cast<std::uint32_t>(kG8TpMaxUnique) && r_cnt > 4) {
                    // Pathological low-overlap group: wait for all warps to finish reading
                    // `s.valid_block_count` before tid == 0 resets it on retry!
                    __syncthreads();
                    sub_limit = 4;
                    continue;
                }

                if (wg < r_cnt) {
                    build_q_smem_4wg_mr(s.score.q, s.score.weights[wg], s.score.fold, p, r0 + wg, wg * kHeads, t_in_wg);
                }
                if (wg + 4 < r_cnt) {
                    build_q_smem_4wg_mr(s.score.q, s.score.weights[wg + 4], s.score.fold, p, r0 + wg + 4, (wg + 4) * kHeads, t_in_wg);
                }
                fence_proxy_async_shared();
                if (tid < kG8MaxR) s.buf.row_n_blocks[tid] = 0u;
                __syncthreads();

                const bool direct_slot = (n_blocks <= 512u);
                if (!direct_slot && n_blocks > 0u) {
                    const std::uint32_t padded_nb =
                        ((n_blocks + kMathThreads - 1u) / kMathThreads) * kMathThreads;
                    for (int rr = 0; rr < r_cnt; ++rr) {
                        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < padded_nb; i += kMathThreads) {
                            const bool has =
                                (i < n_blocks) && (((s.valid_bm[i] >> (24 + rr)) & 1u) != 0u);
                            const std::uint32_t mask = __ballot_sync(0xffffffffu, has);
                            std::uint32_t rb = 0xffffu;
                            if (mask) {
                                const int leader = __ffs(mask) - 1;
                                std::uint32_t base = 0u;
                                if (lane == leader) {
                                    base = atomicAdd(&s.buf.row_n_blocks[rr], static_cast<std::uint32_t>(__popc(mask)));
                                }
                                base = __shfl_sync(0xffffffffu, base, leader);
                                if (has) {
                                    rb = base + __popc(mask & ((1u << lane) - 1u));
                                }
                            }
                            if (i < n_blocks) {
                                s.buf.blk_slot_for_row[rr][i] = (rb < 512u) ? static_cast<std::uint16_t>(rb) : 0xffffu;
                            }
                        }
                    }
                    __syncthreads();
                }

                if (n_blocks > 0u) {
                    const std::uint64_t q0_base = make_q_descriptor(s.score.q, 0);
                    const std::uint64_t q4_base = make_q_descriptor(s.score.q + 4 * kHeads * kHeadDim, 0);
                    const std::uint64_t q0_d[4] = {q0_base, q0_base + 2ull, q0_base + 4ull, q0_base + 6ull};
                    const std::uint64_t q4_d[4] = {q4_base, q4_base + 2ull, q4_base + 4ull, q4_base + 6ull};

                    const std::uint32_t total_tiles = (n_blocks + kBlocksPerTile - 1u) / kBlocksPerTile;
                    const std::uint32_t first_tile = static_cast<std::uint32_t>(wg);
                    const std::uint32_t my_steps =
                        (first_tile < total_tiles) ? ((total_tiles - 1u - first_tile) / kMathWgs + 1u) : 0u;

                    auto direct_load_g8 = [&](std::uint32_t tile, RawTile4WgMr& raw) {
                        const std::uint32_t idx0 = tile * kBlocksPerTile + static_cast<std::uint32_t>(2 * warp_in_wg);
                        const std::uint32_t idx1 = idx0 + 1u;
                        const bool ok0 = idx0 < n_blocks;
                        const bool ok1 = idx1 < n_blocks;
                        const std::uint32_t b0 = ok0 ? (s.valid_bm[idx0] & kG8BlockIdMask) : 0u;
                        const std::int32_t ph0 = ok0 ? s.score.valid_phys[idx0] : 0;
                        const std::uint32_t b1 = ok1 ? (s.valid_bm[idx1] & kG8BlockIdMask) : 0u;
                        const std::int32_t ph1 = ok1 ? s.score.valid_phys[idx1] : 0;
                        std::uint32_t dp0, dp1;
                        bool dv0, dv1;
                        load_k_block_direct<UseLdg>(p, page_mask, scale_plane_offset, b0, ph0, ok0,
                                                    tok_in_blk, max_lim_all, quad, dp0, dv0, raw.d0, raw.s0);
                        load_k_block_direct<UseLdg>(p, page_mask, scale_plane_offset, b1, ph1, ok1,
                                                    tok_in_blk, max_lim_all, quad, dp1, dv1, raw.d1, raw.s1);
                    };

                    auto fold_raw = [&](const RawTile4WgMr& cur, std::uint32_t (&a)[4][4], float& ksc0, float& ksc1) {
                        const std::uint32_t e0 = max_scale_exp(cur.s0);
                        const std::uint32_t e1 = max_scale_exp(cur.s1);
                        const std::uint32_t diff0 = scale_diff_clamped(cur.s0, e0, quad);
                        const std::uint32_t diff1 = scale_diff_clamped(cur.s1, e1, quad);
                        const std::uint32_t l0 = s.score.fold.lo[diff0], h0 = s.score.fold.hi[diff0];
                        const std::uint32_t l1 = s.score.fold.lo[diff1], h1 = s.score.fold.hi[diff1];
                        const std::uint32_t w0[4] = {cur.d0.x, cur.d0.y, cur.d0.z, cur.d0.w};
                        const std::uint32_t w1[4] = {cur.d1.x, cur.d1.y, cur.d1.z, cur.d1.w};
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const uint2 f0 = fold_group8(w0[j], l0, h0);
                            const uint2 f1 = fold_group8(w1[j], l1, h1);
                            a[j][0] = f0.x; a[j][1] = f1.x; a[j][2] = f0.y; a[j][3] = f1.y;
                        }
                        ksc0 = ue8m0_to_float(e0);
                        ksc1 = ue8m0_to_float(e1);
                    };

                    auto emit_score = [&](int rr, std::uint32_t idx0, std::uint32_t idx1, float sc0, float sc1) {
                        if (direct_slot) {
                            if (quad == 0 && idx0 < n_blocks) {
                                s.buf.pos_scores[rr][(idx0 << 3) | tok_in_blk] = sc0;
                            }
                            if (quad == 1 && idx1 < n_blocks) {
                                s.buf.pos_scores[rr][(idx1 << 3) | tok_in_blk] = sc1;
                            }
                        } else {
                            if (quad == 0 && idx0 < n_blocks) {
                                const std::uint32_t rb = static_cast<std::uint32_t>(s.buf.blk_slot_for_row[rr][idx0]);
                                if (rb < 512u) s.buf.pos_scores[rr][(rb << 3) | tok_in_blk] = sc0;
                            }
                            if (quad == 1 && idx1 < n_blocks) {
                                const std::uint32_t rb = static_cast<std::uint32_t>(s.buf.blk_slot_for_row[rr][idx1]);
                                if (rb < 512u) s.buf.pos_scores[rr][(rb << 3) | tok_in_blk] = sc1;
                            }
                        }
                    };

                    RawTile4WgMr raw[2];
                    if (my_steps > 0u) direct_load_g8(first_tile, raw[0]);
                    if (my_steps > 1u) direct_load_g8(first_tile + kMathWgs, raw[1]);

                    // Single uniform compile-time-indexed m64n128k32 loop (ZERO stack spills, ZERO C7518!):
                    // Processes rows 0..3 via 1st m64n128k32, and if r_cnt > 4 processes rows 4..7 via 2nd m64n128k32.
                    // All `acc[16 * rr]` indices are compile-time constants so `acc[64]` stays 100% in registers!
                    const bool has_hi = (r_cnt > 4);
                    for (std::uint32_t step_pair = 0u; step_pair < my_steps; step_pair += 2u) {
#pragma unroll
                        for (int u = 0; u < 2; ++u) {
                            const std::uint32_t step = step_pair + static_cast<std::uint32_t>(u);
                            if (step >= my_steps) break;
                            std::uint32_t a[4][4];
                            float ksc0, ksc1;
                            fold_raw(raw[u], a, ksc0, ksc1);
                            const std::uint32_t idx0 = (first_tile + step * kMathWgs) * kBlocksPerTile + static_cast<std::uint32_t>(2 * warp_in_wg);
                            const std::uint32_t idx1 = idx0 + 1u;

                            float acc[64];
                            rs_issue_four_m64n128(acc, a, q0_d);
                            if (!has_hi && step + 2u < my_steps) {
                                direct_load_g8(first_tile + (step + 2u) * kMathWgs, raw[u]);
                            }
                            wgmma_wait_group<0>();
#pragma unroll
                            for (int rr = 0; rr < 4; ++rr) {
                                if (rr < r_cnt) {
                                    float sc0, sc1;
                                    reduce_row_fp32_exact(&acc[16 * rr], s.score.weights[rr], quad, ksc0, ksc1, sc0, sc1);
                                    emit_score(rr, idx0, idx1, sc0, sc1);
                                }
                            }

                            if (has_hi) {
                                rs_issue_four_m64n128(acc, a, q4_d);
                                if (step + 2u < my_steps) {
                                    direct_load_g8(first_tile + (step + 2u) * kMathWgs, raw[u]);
                                }
                                wgmma_wait_group<0>();
#pragma unroll
                                for (int rr = 0; rr < 4; ++rr) {
                                    if (4 + rr < r_cnt) {
                                        float sc0, sc1;
                                        reduce_row_fp32_exact(&acc[16 * rr], s.score.weights[4 + rr], quad, ksc0, ksc1, sc0, sc1);
                                        emit_score(4 + rr, idx0, idx1, sc0, sc1);
                                    }
                                }
                            }
                        }
                    }
                }

                // Scoring finished; `s.score` is dead and safe to reuse as `s.post`!
                __syncthreads();
                for (int rr = 0; rr < r_cnt; ++rr) {
                    const std::uint32_t n_slots =
                        direct_slot ? (n_blocks << 3)
                                    : (min(s.buf.row_n_blocks[rr], 512u) << 3);
                    if (!direct_slot && n_slots > 0u) {
                        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < n_blocks; i += kMathThreads) {
                            const std::uint16_t rb = s.buf.blk_slot_for_row[rr][i];
                            if (rb < 512u) s.post.row_blk_to_union[rb] = static_cast<std::uint16_t>(i);
                        }
                        __syncthreads();
                    }
                    const std::uint32_t raw_my_cnt =
                        (n_slots > 0u)
                            ? mr_local_select_512<24>(s.buf.pos_scores[rr], s.post.row_blk_to_union, s.valid_bm,
                                                      n_slots, direct_slot, rr, s.row_lim[rr], s.post.sel, tid)
                            : 0u;
                    tp_dev::bulk_push_pos_smem_buf<kMathThreads>(view, r0 + rr, bulk_slot, raw_my_cnt, s.post.sel.local_buf, tid);
                    __syncthreads();
                }

                sub_offset += r_cnt;
            }
        }
        __syncthreads();
    }

    tp_dev::bulk_arrive_and_signal_peers_dev<kMathThreads, -1>(view, bulk_gen, gridDim.x, tid);
}

// ============================================================================
// Wider G = 16 / 32 TMA Warp-Specialized Prefill C1 Rescore
//
// - Packs 16 or 32 consecutive same-request Prefill query tokens per CTA.
// - Dedicated TMA producer warp issues 1D `cp.async.bulk` (512B data + 32B scale)
//   into a 3-stage SMEM ring buffer while 4 math warpgroups cooperatively fold
//   MXFP4 -> E4M3 ONCE per 8-block (64-token) tile and run 4x/8x parallel
//   `m64n128k32` SS-WGMMAs across all 16/32 rows.
// - Each row is owned by exactly one math warpgroup, so valid candidate scores
//   stream directly into an L2-resident per-CTA workspace slab with ZERO SMEM
//   atomics and ZERO `blk_slot_for_row` indirection table.
// - Uses exact FP32 FMA head reduction (`reduce_row_fp32_exact`) for 100%
//   bit-exact parity with 1-row and G=8 rescore.
// - Automatic lossless sub-splitting when a low-overlap group exceeds
//   `kGWideMaxUnique` (4096) unique candidate blocks.
// ============================================================================

inline constexpr int kGWideProdThreads = 128;
inline constexpr int kGWideCtaThreads = kMathThreads + kGWideProdThreads;  // 640
inline constexpr int kGWideMathBar = 1;
inline constexpr int kGWideMaxUnique = 4096;
inline constexpr int kGWideHtSize = 8192;
inline constexpr int kGWideStages = 3;

__device__ __forceinline__ void gwide_ws_barrier(int id, int threads) {
    asm volatile("barrier.sync %0, %1;" :: "r"(id), "r"(threads) : "memory");
}

struct alignas(128) GWideKvStage {
    std::uint8_t data[kTilePositions * kPackedBytesPerHead];  // 4,096 B
};

template <int GroupSize>
struct Direct4WgRescoreGWideTmaShared {
    static constexpr int kQGroups = GroupSize / 4;
    static_assert(GroupSize == 16 || GroupSize == 32);

    std::uint32_t valid_blk[kGWideMaxUnique];       // 16,384 B
    std::uint32_t valid_rmask[kGWideMaxUnique];     // 16,384 B (1 bit per row in [0..GroupSize))
    std::int32_t valid_phys[kGWideMaxUnique];       // 16,384 B
    std::uint32_t packed_groups[kMrGroupTile];      //  4,096 B

    std::uint32_t valid_block_count;
    std::uint32_t num_groups;
    std::uint32_t ht_inserted;
    std::uint32_t ht_overflow;
    std::uint32_t sub_n_blocks;
    std::uint32_t sub_done;
    std::uint32_t row_lim[GroupSize];
    std::int32_t max_valid_blk[GroupSize];
    std::uint32_t row_n_blocks[GroupSize];

    union {
        struct {
            MrGroupBuildScratch gb;                          // ~9 KB
            std::uint32_t ht_key[kGWideHtSize];              // 32 KB
            std::uint32_t ht_mask[kGWideHtSize];             // 32 KB
        } prep;                                              // ~73 KB
        struct {
            alignas(1024) std::uint8_t q[kQGroups][4 * kHeads * kHeadDim];  // 64 KB (G16) / 128 KB (G32)
            alignas(1024) std::uint8_t k_e4m3[2][kTilePositions * kHeadDim]; // 16 KB
            alignas(128) GWideKvStage kv[kGWideStages];                      // 12.0 KB
            alignas(16) float score_buf[kMathWgs][4][kTilePositions];        //  4.0 KB (4-row parallel float4 staging)
            float weights[GroupSize][kHeads];                                //  2 KB / 4 KB
            float k_scale[2][kTilePositions];                                // 512 B
            FoldTable fold;                                                  //  80 B
            std::uint64_t full[kGWideStages];
            std::uint64_t empty[kGWideStages];
        } run;                                               // ~97 KB (G16) / ~164 KB (G32)
        struct {
            MrSelectSlot sel;                                // ~10.4 KB
            std::uint32_t warp_scan[16];
            std::uint32_t out_cnt;
            std::uint32_t eq_taken;
            std::uint32_t eq_block;
            std::uint32_t chosen_bin;
            std::uint32_t merged[kTopK];                     // 2 KB
        } post;                                              // ~13 KB
    };
};
static_assert(sizeof(Direct4WgRescoreGWideTmaShared<16>) + 1024u <= 164u * 1024u,
              "Direct4WgRescoreGWideTmaShared<16> exceeds 164 KiB SMEM carveout");
static_assert(sizeof(Direct4WgRescoreGWideTmaShared<32>) + 1024u <= 227u * 1024u,
              "Direct4WgRescoreGWideTmaShared<32> exceeds 227 KiB SMEM limit");

// 512-thread request grouper for GroupSize up to 32 is handled by `build_gwide_groups_kernel`.

__device__ __forceinline__ void gwide_ht_insert(std::uint32_t* ht_key,
                                                std::uint32_t* ht_mask,
                                                std::uint32_t* ht_inserted,
                                                std::uint32_t* ht_overflow,
                                                std::uint32_t b,
                                                int rr) {
    const std::uint32_t bit = 1u << rr;
    std::uint32_t slot = (b * 2654435761u) & static_cast<std::uint32_t>(kGWideHtSize - 1);
    for (int probe = 0; probe < 128; ++probe) {
        std::uint32_t cur = ht_key[slot];
        if (cur == b) {
            atomicOr(&ht_mask[slot], bit);
            return;
        }
        if (cur == 0xffffffffu) {
            cur = atomicCAS(&ht_key[slot], 0xffffffffu, b);
            if (cur == 0xffffffffu) {
                atomicOr(&ht_mask[slot], bit);
                const std::uint32_t prev_cnt = atomicAdd(ht_inserted, 1u);
                if (prev_cnt >= static_cast<std::uint32_t>(kGWideMaxUnique)) {
                    atomicExch(ht_overflow, 1u);
                }
                return;
            }
            if (cur == b) {
                atomicOr(&ht_mask[slot], bit);
                return;
            }
        }
        slot = (slot + 1u) & static_cast<std::uint32_t>(kGWideHtSize - 1);
    }
    atomicExch(ht_overflow, 1u);
}

// Exact 512-thread selector reading up to 4096 FP32 scores from L2-resident workspace.
__device__ __noinline__ std::uint32_t gwide_select_4096_from_ws(
    const float* ws_scores,
    const std::uint32_t* ws_blks,
    std::uint32_t n_slots,
    std::uint32_t rlim,
    MrSelectSlot& sl,
    select::Entry* out_entries,
    std::uint32_t* out_merged,
    int tid) {
    constexpr int kPer = kPosCap / kMathThreads;  // 8
    const int lane = tid & 31;
    const int warp = tid >> 5;
    sl.fs.hist[tid] = 0u;
    sl.fs.hist[tid + 512] = 0u;
    if (tid == 0) {
        sl.key_min = 0xffffffffu;
        sl.key_max_fin = 0u;
        sl.key_max_all = 0u;
        sl.key_min_gt0 = 0xffffffffu;
        sl.cnt_gt0 = 0u;
        sl.cnt_eq0 = 0u;
        sl.total_valid = 0u;
    }
    select::named_barrier(kGWideMathBar, kMathThreads);

    std::uint32_t rkey[kPer];
    std::uint32_t rpos[kPer];
    std::uint32_t lo = 0xffffffffu, hi_fin = 0u, hi_all = 0u, lo_gt0 = 0xffffffffu;
    std::uint32_t c_gt0 = 0u, c_eq0 = 0u, my_valid = 0u;

#pragma unroll
    for (int j = 0; j < kPer; ++j) {
        const std::uint32_t idx = static_cast<std::uint32_t>(tid + j * kMathThreads);
        rkey[j] = 0u;
        rpos[j] = 0u;
        if (idx < n_slots) {
            const std::uint32_t blk_id = ws_blks[idx >> 3];
            const std::uint32_t pos = (blk_id << 3) | (idx & 7u);
            if (pos < rlim) {
                const std::uint32_t k = select::order_key(ws_scores[idx]);
                rkey[j] = k;
                rpos[j] = pos;
                ++my_valid;
                lo = min(lo, k);
                hi_all = max(hi_all, k);
                if (k < 0xff800000u) hi_fin = max(hi_fin, k);
                if (k > 0x80000000u) { lo_gt0 = min(lo_gt0, k); ++c_gt0; }
                else if (k == 0x80000000u) { ++c_eq0; }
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
        my_valid += __shfl_xor_sync(0xffffffffu, my_valid, o);
    }
    if (lane == 0) {
        atomicMin(&sl.key_min, lo);
        atomicMax(&sl.key_max_fin, hi_fin);
        atomicMax(&sl.key_max_all, hi_all);
        atomicMin(&sl.key_min_gt0, lo_gt0);
        atomicAdd(&sl.cnt_gt0, c_gt0);
        atomicAdd(&sl.cnt_eq0, c_eq0);
        atomicAdd(&sl.total_valid, my_valid);
    }
    select::named_barrier(kGWideMathBar, kMathThreads);

    const std::uint32_t total_valid = sl.total_valid;
    if (total_valid == 0u) return 0u;

    if (total_valid <= static_cast<std::uint32_t>(kTopK)) {
        std::uint32_t my_cnt = 0u;
#pragma unroll
        for (int j = 0; j < kPer; ++j) {
            if (rkey[j] != 0u) ++my_cnt;
        }
        std::uint32_t tot_check = 0u;
        std::uint32_t dst = select::fast256_cta_excl_scan<kMathThreads, kGWideMathBar>(
            sl.fs, my_cnt, lane, warp, tot_check);
#pragma unroll
        for (int j = 0; j < kPer; ++j) {
            if (rkey[j] != 0u) {
                if (out_entries != nullptr) {
                    out_entries[dst] = select::Entry{select::key_score(rkey[j]), rpos[j]};
                } else {
                    out_merged[dst] = rpos[j];
                }
                ++dst;
            }
        }
        select::named_barrier(kGWideMathBar, kMathThreads);
        return total_valid;
    }

    const std::uint32_t kept = select::select_fast256_reg_t<kMathThreads, kPer, kGWideMathBar>(
        rkey, rpos, static_cast<std::uint32_t>(kTopK),
        sl.key_min, sl.key_max_fin, sl.key_max_all, sl.key_min_gt0, sl.cnt_gt0,
        sl.fs, out_merged, out_entries, tid, true, sl.cnt_eq0);
    select::named_barrier(kGWideMathBar, kMathThreads);
    return kept;
}

// Single-call 1024-bin exact Top-512 selector directly over up to 16,384 FP32 scores (TP1)!
// Replaces 5 sequential 4096-chunk calls with 1 fast 1024-bin pass + deterministic smallest-pos tie-break.
__device__ __noinline__ std::uint32_t gwide_select_any_from_ws(
    const float* ws_scores,
    const std::uint32_t* ws_blks,
    std::uint32_t n_slots,
    std::uint32_t rlim,
    MrSelectSlot& sl,
    std::uint32_t* warp_scan,
    std::uint32_t* out_cnt_smem,
    std::uint32_t* eq_taken_smem,
    std::uint32_t* eq_block_smem,
    std::uint32_t* chosen_bin_smem,
    std::uint32_t* out_merged,
    int tid) {
    const int lane = tid & 31;
    if (n_slots == 0u) return 0u;

    auto scan_desc_1024 = [&](std::uint32_t rem) {
        if (tid < 32) {
            std::uint32_t sum = 0u;
#pragma unroll
            for (int i = 0; i < 32; ++i) sum += sl.fs.hist[1023 - (lane * 32 + i)];
            std::uint32_t incl = sum;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const std::uint32_t v = __shfl_up_sync(0xffffffffu, incl, o);
                if (lane >= o) incl += v;
            }
            const std::uint32_t before = incl - sum;
            if (before < rem && rem <= incl) {
                std::uint32_t acc = before;
                for (int i = 0; i < 32; ++i) {
                    const int b = 1023 - (lane * 32 + i);
                    const std::uint32_t c = sl.fs.hist[b];
                    if (acc + c >= rem) {
                        *chosen_bin_smem = static_cast<std::uint32_t>(b);
                        *out_cnt_smem = acc;
                        break;
                    }
                    acc += c;
                }
            }
        }
        select::named_barrier(kGWideMathBar, kMathThreads);
    };

    auto scan_desc_64 = [&](std::uint32_t rem) {
        if (tid < 32) {
            const std::uint32_t c0 = sl.fs.hist[63 - 2 * lane];
            const std::uint32_t c1 = sl.fs.hist[63 - 2 * lane - 1];
            const std::uint32_t sum = c0 + c1;
            std::uint32_t incl = sum;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const std::uint32_t v = __shfl_up_sync(0xffffffffu, incl, o);
                if (lane >= o) incl += v;
            }
            const std::uint32_t before = incl - sum;
            if (before < rem && rem <= incl) {
                if (before + c0 >= rem) {
                    *chosen_bin_smem = static_cast<std::uint32_t>(63 - 2 * lane);
                    *out_cnt_smem = before;
                } else {
                    *chosen_bin_smem = static_cast<std::uint32_t>(63 - 2 * lane - 1);
                    *out_cnt_smem = before + c0;
                }
            }
        }
        select::named_barrier(kGWideMathBar, kMathThreads);
    };

    sl.fs.hist[tid] = 0u;
    sl.fs.hist[tid + 512] = 0u;
    if (tid == 0) sl.total_valid = 0u;
    select::named_barrier(kGWideMathBar, kMathThreads);

    std::uint32_t my_valid = 0u;
    for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < n_slots; i += kMathThreads) {
        const std::uint32_t pos = (ws_blks[i >> 3] << 3) | (i & 7u);
        if (pos < rlim) {
            ++my_valid;
            const std::uint32_t k = select::order_key(ws_scores[i]);
            atomicAdd(&sl.fs.hist[k >> 22], 1u);
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) my_valid += __shfl_xor_sync(0xffffffffu, my_valid, o);
    if (lane == 0) atomicAdd(&sl.total_valid, my_valid);
    select::named_barrier(kGWideMathBar, kMathThreads);

    const std::uint32_t total_valid = sl.total_valid;
    if (total_valid == 0u) return 0u;
    if (total_valid <= static_cast<std::uint32_t>(kTopK)) {
        if (tid == 0) *out_cnt_smem = 0u;
        select::named_barrier(kGWideMathBar, kMathThreads);
        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < n_slots; i += kMathThreads) {
            const std::uint32_t pos = (ws_blks[i >> 3] << 3) | (i & 7u);
            if (pos < rlim) {
                const std::uint32_t dst = atomicAdd(out_cnt_smem, 1u);
                if (dst < static_cast<std::uint32_t>(kTopK)) out_merged[dst] = pos;
            }
        }
        select::named_barrier(kGWideMathBar, kMathThreads);
        return total_valid;
    }

    std::uint32_t rem = static_cast<std::uint32_t>(kTopK);
    scan_desc_1024(rem);
    rem -= *out_cnt_smem;
    std::uint32_t prefix = (*chosen_bin_smem) << 22;

    if (rem > 0u) {
        sl.fs.hist[tid] = 0u;
        sl.fs.hist[tid + 512] = 0u;
        select::named_barrier(kGWideMathBar, kMathThreads);
        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < n_slots; i += kMathThreads) {
            const std::uint32_t pos = (ws_blks[i >> 3] << 3) | (i & 7u);
            if (pos < rlim) {
                const std::uint32_t k = select::order_key(ws_scores[i]);
                if ((k & 0xffc00000u) == prefix) atomicAdd(&sl.fs.hist[(k >> 12) & 0x3ffu], 1u);
            }
        }
        select::named_barrier(kGWideMathBar, kMathThreads);
        scan_desc_1024(rem);
        rem -= *out_cnt_smem;
        prefix |= ((*chosen_bin_smem) << 12);
    }
    if (rem > 0u) {
        if (tid < 64) sl.fs.hist[tid] = 0u;
        select::named_barrier(kGWideMathBar, kMathThreads);
        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < n_slots; i += kMathThreads) {
            const std::uint32_t pos = (ws_blks[i >> 3] << 3) | (i & 7u);
            if (pos < rlim) {
                const std::uint32_t k = select::order_key(ws_scores[i]);
                if ((k & 0xfffff000u) == prefix) atomicAdd(&sl.fs.hist[(k >> 6) & 0x3fu], 1u);
            }
        }
        select::named_barrier(kGWideMathBar, kMathThreads);
        scan_desc_64(rem);
        rem -= *out_cnt_smem;
        prefix |= ((*chosen_bin_smem) << 6);
    }
    if (rem > 0u) {
        if (tid < 64) sl.fs.hist[tid] = 0u;
        select::named_barrier(kGWideMathBar, kMathThreads);
        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < n_slots; i += kMathThreads) {
            const std::uint32_t pos = (ws_blks[i >> 3] << 3) | (i & 7u);
            if (pos < rlim) {
                const std::uint32_t k = select::order_key(ws_scores[i]);
                if ((k & 0xffffffc0u) == prefix) atomicAdd(&sl.fs.hist[k & 0x3fu], 1u);
            }
        }
        select::named_barrier(kGWideMathBar, kMathThreads);
        scan_desc_64(rem);
        prefix |= (*chosen_bin_smem);
    }

    const std::uint32_t th_key = prefix;
    if (tid == 0) *out_cnt_smem = 0u;
    select::named_barrier(kGWideMathBar, kMathThreads);

    for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < n_slots; i += kMathThreads) {
        const std::uint32_t pos = (ws_blks[i >> 3] << 3) | (i & 7u);
        if (pos < rlim && select::order_key(ws_scores[i]) > th_key) {
            const std::uint32_t dst = atomicAdd(out_cnt_smem, 1u);
            if (dst < static_cast<std::uint32_t>(kTopK)) out_merged[dst] = pos;
        }
    }
    select::named_barrier(kGWideMathBar, kMathThreads);

    const std::uint32_t gt_cnt = *out_cnt_smem;
    const std::uint32_t eq_need = (static_cast<std::uint32_t>(kTopK) > gt_cnt)
                                      ? (static_cast<std::uint32_t>(kTopK) - gt_cnt)
                                      : 0u;
    if (eq_need == 0u) return static_cast<std::uint32_t>(kTopK);

    std::uint32_t p_prefix = 0u;
    std::uint32_t p_rem = eq_need;
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (tid < 256) sl.fs.hist[tid] = 0u;
        select::named_barrier(kGWideMathBar, kMathThreads);
        const std::uint32_t mask_hi = (shift == 24) ? 0u : (~((1u << (shift + 8)) - 1u));
        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < n_slots; i += kMathThreads) {
            const std::uint32_t pos = (ws_blks[i >> 3] << 3) | (i & 7u);
            if (pos < rlim && select::order_key(ws_scores[i]) == th_key && (pos & mask_hi) == p_prefix) {
                atomicAdd(&sl.fs.hist[(pos >> shift) & 0xffu], 1u);
            }
        }
        select::named_barrier(kGWideMathBar, kMathThreads);
        if (tid == 0) {
            std::uint32_t acc = 0u;
            std::uint32_t ch = 0u;
            for (int b = 0; b < 256; ++b) {
                const std::uint32_t c = sl.fs.hist[b];
                if (acc + c >= p_rem) { ch = static_cast<std::uint32_t>(b); *out_cnt_smem = acc; break; }
                acc += c;
            }
            *chosen_bin_smem = ch;
        }
        select::named_barrier(kGWideMathBar, kMathThreads);
        p_rem -= *out_cnt_smem;
        p_prefix |= ((*chosen_bin_smem) << shift);
        if (p_rem == 0u) break;
    }
    const std::uint32_t max_eq_pos = p_prefix;
    if (tid == 0) *eq_taken_smem = 0u;
    select::named_barrier(kGWideMathBar, kMathThreads);
    for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < n_slots; i += kMathThreads) {
        const std::uint32_t pos = (ws_blks[i >> 3] << 3) | (i & 7u);
        if (pos < rlim && select::order_key(ws_scores[i]) == th_key && pos <= max_eq_pos) {
            const std::uint32_t r = atomicAdd(eq_taken_smem, 1u);
            if (r < eq_need && (gt_cnt + r) < static_cast<std::uint32_t>(kTopK)) out_merged[gt_cnt + r] = pos;
        }
    }
    select::named_barrier(kGWideMathBar, kMathThreads);
    (void)warp_scan;
    (void)eq_block_smem;
    return static_cast<std::uint32_t>(kTopK);
}

// Per-row workspace bytes for G=16/32 TMA rescore:
//   RowMaxBlocks * 8 * sizeof(float) (pos_scores) + RowMaxBlocks * sizeof(uint32_t) (blk_ids)
// For RowMaxBlocks=512 (TP4/TP8): 18,432 B/row. For RowMaxBlocks=2048 (TP1): 73,728 B/row.
template <int RowMaxBlocks>
__host__ __device__ constexpr std::size_t gwide_row_ws_bytes() {
    return static_cast<std::size_t>(RowMaxBlocks) * 8u * sizeof(float) +
           static_cast<std::size_t>(RowMaxBlocks) * sizeof(std::uint32_t);
}

__global__ void __launch_bounds__(256)
build_gwide_groups_kernel(const IndexerC1RescoreParams p,
                          std::int32_t max_group_size,
                          uint2* __restrict__ groups_out,
                          std::uint32_t* __restrict__ num_groups_out) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const std::int64_t lim_cap64 =
        static_cast<std::int64_t>(p.max_pages) * static_cast<std::int64_t>(p.tokens_per_page);
    const std::int32_t lim_cap = (lim_cap64 >= static_cast<std::int64_t>(INT32_MAX))
                                     ? INT32_MAX
                                     : static_cast<std::int32_t>(lim_cap64);
    std::uint32_t ng = 0u;
    std::int32_t r = 0;
    while (r < p.num_rows) {
        const std::int32_t req = p.row_requests[r];
        const std::int32_t raw_l = p.row_causal_limits[r];
        const bool valid = (req >= 0 && req < p.num_reqs && raw_l > 0 && lim_cap > 0 && p.max_cand_blocks > 0);
        std::int32_t cnt = 1;
        while (cnt < max_group_size && (r + cnt) < p.num_rows) {
            const std::int32_t nreq = p.row_requests[r + cnt];
            const std::int32_t nl = p.row_causal_limits[r + cnt];
            const bool nv = (nreq >= 0 && nreq < p.num_reqs && nl > 0 && lim_cap > 0 && p.max_cand_blocks > 0);
            if (nv != valid || (valid && nreq != req)) break;
            ++cnt;
        }
        groups_out[ng++] = make_uint2(static_cast<std::uint32_t>(r),
                                      static_cast<std::uint32_t>(cnt) | (valid ? 0x80000000u : 0u));
        r += cnt;
    }
    *num_groups_out = ng;
}

template <int GroupSize, bool IsTpFused, int RowMaxBlocks>
__global__ void __launch_bounds__(kGWideCtaThreads, 1)
rescore_gwide_tma_kernel(const __grid_constant__ IndexerC1RescoreParams p,
                         const __grid_constant__ tp_dev::ExchangeView view,
                         const uint2* __restrict__ global_groups,
                         const std::uint32_t* __restrict__ global_num_groups,
                         std::uint8_t* __restrict__ ws_base) {
    using Shared = Direct4WgRescoreGWideTmaShared<GroupSize>;
    constexpr int kQGroups = GroupSize / 4;
    constexpr int kQGroupsPerWg = kQGroups / kMathWgs;
    constexpr int kRowsPerWg = 4 * kQGroupsPerWg;
    constexpr std::size_t kRowScoreBytes = static_cast<std::size_t>(RowMaxBlocks) * 8u * sizeof(float);
    constexpr std::size_t kRowWsBytes = gwide_row_ws_bytes<RowMaxBlocks>();

    extern __shared__ std::uint8_t raw_shared[];
    auto& s = *reinterpret_cast<Shared*>(
        raw_shared + ((1024u - (smem_u32(raw_shared) & 1023u)) & 1023u));

    const int tid = threadIdx.x;
    const std::uint32_t tpp = static_cast<std::uint32_t>(p.tokens_per_page);
    const std::uint32_t page_shift = static_cast<std::uint32_t>(ctz_u32(tpp));
    const std::uint32_t page_mask = tpp - 1u;
    const std::int64_t scale_plane_offset = static_cast<std::int64_t>(tpp) * kPackedBytesPerHead;

    const std::int32_t shard_count = IsTpFused ? view.tp_size : 1;
    const std::int32_t shard_rank = IsTpFused ? view.rank : 0;
    const std::int32_t shard_chunk = (p.max_cand_blocks + shard_count - 1) / shard_count;
    const std::int32_t shard_begin = std::min<std::int32_t>(p.max_cand_blocks, shard_rank * shard_chunk);
    const std::int32_t shard_end = std::min<std::int32_t>(p.max_cand_blocks, shard_begin + shard_chunk);
    const std::int32_t slice_len = shard_end - shard_begin;
    const std::uint32_t ng = *global_num_groups;

    // Warp-specialized non-reconverging producer vs math loops (clean Hopper setmaxnreg!).
    if (tid >= kMathThreads) {
        warpgroup_reg_dealloc<32>();
        const bool is_tma_lane0 = (tid == kMathThreads);

        for (std::uint32_t g = blockIdx.x; g < ng; g += gridDim.x) {
            const uint2 gp = global_groups[g];
            const bool valid_grp = (gp.y & 0x80000000u) != 0u;
            if (!valid_grp || slice_len <= 0) {
                continue;
            }

            while (true) {
                gwide_ws_barrier(0, kGWideCtaThreads);
                const std::uint32_t n_blocks = s.sub_n_blocks;
                const std::uint32_t sub_done = s.sub_done;

                if (n_blocks > 0u && is_tma_lane0) {
                    const std::uint32_t total_tiles = (n_blocks + kBlocksPerTile - 1u) / kBlocksPerTile;
                    for (std::uint32_t tile = 0u; tile < total_tiles; ++tile) {
                        const std::uint32_t stage = tile % kGWideStages;
                        const std::uint32_t phase = (tile / kGWideStages) & 1u;
                        if (tile >= static_cast<std::uint32_t>(kGWideStages)) {
                            mbarrier_wait_parity(&s.run.empty[stage], phase ^ 1u);
                        }
                        std::uint32_t tx_bytes = 0u;
                        const std::uint32_t b_base = tile * kBlocksPerTile;
#pragma unroll
                        for (std::uint32_t bi = 0u; bi < static_cast<std::uint32_t>(kBlocksPerTile); ++bi) {
                            const std::uint32_t b_idx = b_base + bi;
                            if (b_idx < n_blocks) {
                                const std::uint32_t blk_id = s.valid_blk[b_idx];
                                const std::int32_t phys = s.valid_phys[b_idx];
                                const std::uint32_t in_page = (blk_id * kCandidateBlockSize) & page_mask;
                                const std::uint8_t* page_ptr =
                                    p.k_cache + static_cast<std::int64_t>(phys) * p.k_page_stride_bytes;
                                cp_async_bulk_shared_global(
                                    s.run.kv[stage].data + bi * (kCandidateBlockSize * kPackedBytesPerHead),
                                    page_ptr + static_cast<std::int64_t>(in_page) * kPackedBytesPerHead,
                                    kCandidateBlockSize * kPackedBytesPerHead,
                                    &s.run.full[stage]);
                                tx_bytes += kCandidateBlockSize * kPackedBytesPerHead;
                            }
                        }
                        if (tx_bytes > 0u) {
                            mbarrier_arrive_expect_tx(&s.run.full[stage], tx_bytes);
                        } else {
                            mbarrier_arrive(&s.run.full[stage]);
                        }
                    }
                }

                gwide_ws_barrier(0, kGWideCtaThreads);
                if (n_blocks > 0u && is_tma_lane0) {
#pragma unroll
                    for (int st = 0; st < kGWideStages; ++st) {
                        mbarrier_inval(&s.run.full[st]);
                        mbarrier_inval(&s.run.empty[st]);
                    }
                }
                if (sub_done != 0u) break;
            }
        }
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

    std::uint32_t bulk_gen = 0u;
    std::size_t bulk_slot = 0u;
    if constexpr (IsTpFused) {
        std::uint8_t* local_base = view.peers[view.rank];
        bulk_gen = tp_dev::ld_cg_u32(
                       reinterpret_cast<const std::uint32_t*>(local_base + view.layout.grid_gen_off)) + 1u;
        bulk_slot = static_cast<std::size_t>(bulk_gen & 1u);
    }

    const std::int64_t lim_cap64 =
        static_cast<std::int64_t>(p.max_pages) * static_cast<std::int64_t>(p.tokens_per_page);
    const std::int32_t lim_cap = (lim_cap64 >= static_cast<std::int64_t>(INT32_MAX))
                                     ? INT32_MAX
                                     : static_cast<std::int32_t>(lim_cap64);

    std::uint8_t* cta_ws =
        ws_base + static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(GroupSize) * kRowWsBytes;

    auto emit_empty_row = [&](std::int32_t row) {
        if constexpr (IsTpFused) {
            tp_dev::bulk_push_pos_smem_buf<kMathThreads>(view, row, bulk_slot, 0u, nullptr, tid);
        } else {
            std::int32_t* out_row = p.topk_indices_out + static_cast<std::int64_t>(row) * p.topk_row_stride;
            std::int32_t* packed_pos_row =
                (p.topk_positions_out != nullptr)
                    ? (p.topk_positions_out + static_cast<std::int64_t>(row) * p.topk_pos_row_stride)
                    : nullptr;
            for (int i = tid; i < kTopK; i += kMathThreads) {
                out_row[i] = -1;
                if (packed_pos_row != nullptr) packed_pos_row[i] = 0;
            }
            if (tid == 0 && p.topk_counts_out != nullptr) p.topk_counts_out[row] = 0;
        }
        select::named_barrier(kGWideMathBar, kMathThreads);
    };

    for (std::uint32_t g = blockIdx.x; g < ng; g += gridDim.x) {
        const uint2 gp = global_groups[g];
        const std::int32_t grp_r0 = static_cast<std::int32_t>(gp.x);
        const int grp_rcnt = static_cast<int>(gp.y & 0x7fffffffu);
        const bool valid_grp = (gp.y & 0x80000000u) != 0u;

        if (!valid_grp || slice_len <= 0) {
            for (int rr = 0; rr < grp_rcnt; ++rr) emit_empty_row(grp_r0 + rr);
            continue;
        }

            const std::int32_t req = p.row_requests[grp_r0];
            const std::int32_t* req_pages = rescore_resolve_page_table_row(
                p.page_table, p.page_table_row_stride, p.page_table_num_rows, p.req_slot_ids, p.num_reqs, req);

            int sub_offset = 0;
            int sub_limit = grp_rcnt;
            while (sub_offset < grp_rcnt) {
                const std::int32_t r0 = grp_r0 + sub_offset;
                int r_cnt = min(sub_limit, grp_rcnt - sub_offset);

                if (tid == 0) {
                    s.valid_block_count = 0u;
                    s.ht_inserted = 0u;
                    s.ht_overflow = 0u;
                }
                if (tid < GroupSize) {
                    if (tid < r_cnt) {
                        const std::int32_t raw_l = p.row_causal_limits[r0 + tid];
                        const std::int32_t cl = (raw_l <= 0) ? 0 : (raw_l > lim_cap ? lim_cap : raw_l);
                        s.row_lim[tid] = static_cast<std::uint32_t>(cl);
                        s.max_valid_blk[tid] = (cl + kCandidateBlockSize - 1) / kCandidateBlockSize;
                    } else {
                        s.row_lim[tid] = 0u;
                        s.max_valid_blk[tid] = 0;
                    }
                    s.row_n_blocks[tid] = 0u;
                }
                select::named_barrier(kGWideMathBar, kMathThreads);

                std::int32_t max_blk_all = 0;
#pragma unroll
                for (int rr = 0; rr < GroupSize; ++rr) {
                    max_blk_all = max(max_blk_all, s.max_valid_blk[rr]);
                }

                // Fast identical-candidate check across all r_cnt rows (common at L <= 16K).
                bool identical = (r_cnt == 1);
                if (r_cnt > 1) {
                    bool eq = true;
                    for (std::int32_t i = tid; i < slice_len; i += kMathThreads) {
                        const std::int32_t b0 =
                            p.candidate_blocks[static_cast<std::int64_t>(r0) * p.cand_row_stride + shard_begin + i];
                        for (int rr = 1; rr < r_cnt; ++rr) {
                            const std::int32_t br =
                                p.candidate_blocks[static_cast<std::int64_t>(r0 + rr) * p.cand_row_stride + shard_begin + i];
                            if (br != b0) {
                                eq = false;
                                break;
                            }
                        }
                        if (!eq) break;
                    }
                    if (tid == 0) s.ht_overflow = 0u;
                    select::named_barrier(kGWideMathBar, kMathThreads);
                    if (!eq) atomicExch(&s.ht_overflow, 1u);
                    select::named_barrier(kGWideMathBar, kMathThreads);
                    identical = (s.ht_overflow == 0u);
                    if (tid == 0) s.ht_overflow = 0u;
                    select::named_barrier(kGWideMathBar, kMathThreads);
                }

                if (identical) {
                    const std::int32_t padded = (slice_len + kMathThreads - 1) / kMathThreads * kMathThreads;
                    const std::uint32_t all_rmask = (r_cnt == 32) ? 0xffffffffu : ((1u << r_cnt) - 1u);
                    for (std::int32_t i = tid; i < padded; i += kMathThreads) {
                        std::int32_t b = -1;
                        std::int32_t phys = -1;
                        bool ok = false;
                        if (i < slice_len) {
                            b = p.candidate_blocks[static_cast<std::int64_t>(r0) * p.cand_row_stride + shard_begin + i];
                            if (b >= 0 && b < max_blk_all) {
                                const std::uint32_t page_idx =
                                    (static_cast<std::uint32_t>(b) * kCandidateBlockSize) >> page_shift;
                                phys = rescore_load_phys_page(req_pages, page_idx, p.max_pages);
                                ok = (phys >= 0 && phys < p.num_pages);
                            }
                        }
                        const std::uint32_t mask = __ballot_sync(0xffffffffu, ok);
                        if (mask) {
                            const int leader = __ffs(mask) - 1;
                            std::uint32_t base = 0u;
                            if (lane == leader) {
                                base = atomicAdd(&s.valid_block_count, static_cast<std::uint32_t>(__popc(mask)));
                            }
                            base = __shfl_sync(0xffffffffu, base, leader);
                            if (ok) {
                                const std::uint32_t slot = base + __popc(mask & ((1u << lane) - 1u));
                                if (slot < static_cast<std::uint32_t>(kGWideMaxUnique)) {
                                    s.valid_blk[slot] = static_cast<std::uint32_t>(b);
                                    s.valid_rmask[slot] = all_rmask;
                                    s.valid_phys[slot] = phys;
                                }
                            }
                        }
                    }
                } else {
                    for (int i = tid; i < kGWideHtSize; i += kMathThreads) {
                        s.prep.ht_key[i] = 0xffffffffu;
                        s.prep.ht_mask[i] = 0u;
                    }
                    select::named_barrier(kGWideMathBar, kMathThreads);

                    for (int rr = 0; rr < r_cnt; ++rr) {
                        const std::int32_t* cand_rr =
                            p.candidate_blocks + static_cast<std::int64_t>(r0 + rr) * p.cand_row_stride + shard_begin;
                        const std::int32_t mvb = s.max_valid_blk[rr];
                        for (std::int32_t i = tid; i < slice_len; i += kMathThreads) {
                            const std::int32_t b = cand_rr[i];
                            if (b >= 0 && b < mvb) {
                                gwide_ht_insert(s.prep.ht_key, s.prep.ht_mask, &s.ht_inserted, &s.ht_overflow,
                                                static_cast<std::uint32_t>(b), rr);
                            }
                        }
                    }
                    select::named_barrier(kGWideMathBar, kMathThreads);

                    if (s.ht_overflow != 0u && r_cnt > 2) {
                        select::named_barrier(kGWideMathBar, kMathThreads);
                        sub_limit = max(2, r_cnt / 2);
                        continue;
                    }

                    for (int i = tid; i < kGWideHtSize; i += kMathThreads) {
                        const std::uint32_t key = s.prep.ht_key[i];
                        std::int32_t phys = -1;
                        bool ok = false;
                        if (key != 0xffffffffu) {
                            const std::uint32_t page_idx = (key * kCandidateBlockSize) >> page_shift;
                            phys = rescore_load_phys_page(req_pages, page_idx, p.max_pages);
                            ok = (phys >= 0 && phys < p.num_pages);
                        }
                        const std::uint32_t mask = __ballot_sync(0xffffffffu, ok);
                        if (mask) {
                            const int leader = __ffs(mask) - 1;
                            std::uint32_t base = 0u;
                            if (lane == leader) {
                                base = atomicAdd(&s.valid_block_count, static_cast<std::uint32_t>(__popc(mask)));
                            }
                            base = __shfl_sync(0xffffffffu, base, leader);
                            if (ok) {
                                const std::uint32_t slot = base + __popc(mask & ((1u << lane) - 1u));
                                if (slot < static_cast<std::uint32_t>(kGWideMaxUnique)) {
                                    s.valid_blk[slot] = key;
                                    s.valid_rmask[slot] = s.prep.ht_mask[i];
                                    s.valid_phys[slot] = phys;
                                }
                            }
                        }
                    }
                }
                select::named_barrier(kGWideMathBar, kMathThreads);

                const std::uint32_t n_blocks = s.valid_block_count;
                if (n_blocks > static_cast<std::uint32_t>(kGWideMaxUnique) && r_cnt > 2) {
                    select::named_barrier(kGWideMathBar, kMathThreads);
                    sub_limit = max(2, r_cnt / 2);
                    continue;
                }

                // Prep union is now finished -> switch SMEM union to `s.run`!
                if (tid == 0) {
                    s.run.fold = make_fold_table();
                    s.sub_n_blocks = n_blocks;
                    s.sub_done = (sub_offset + r_cnt >= grp_rcnt) ? 1u : 0u;
                    if (n_blocks > 0u) {
#pragma unroll
                        for (int st = 0; st < kGWideStages; ++st) {
                            mbarrier_init(&s.run.full[st], 1u);
                            mbarrier_init(&s.run.empty[st], static_cast<std::uint32_t>(kMathThreads));
                        }
                        fence_barrier_init();
                    }
                }
                select::named_barrier(kGWideMathBar, kMathThreads);

                // Load Q panels for all r_cnt rows in parallel across 4 math WGs!
                if (n_blocks > 0u) {
                    const int sub_r = tid >> 7;
                    const int q_t = tid & 127;
#pragma unroll
                    for (int qg = 0; qg < kQGroups; ++qg) {
                        const int rr = qg * 4 + sub_r;
                        if (rr < r_cnt) {
                            build_q_smem_4wg_mr(s.run.q[qg], s.run.weights[rr], s.run.fold, p, r0 + rr, sub_r * kHeads, q_t);
                        }
                    }
                    fence_proxy_async_shared();
                }

                // Release producer warp to begin TMA streaming for this sub-group!
                gwide_ws_barrier(0, kGWideCtaThreads);

                if (n_blocks > 0u) {
                    std::uint32_t row_blk_cursor[kRowsPerWg];
#pragma unroll
                    for (int lr = 0; lr < kRowsPerWg; ++lr) row_blk_cursor[lr] = 0u;

                    const std::uint32_t total_tiles = (n_blocks + kBlocksPerTile - 1u) / kBlocksPerTile;
                    const int fold_m = tid >> 3;
                    const int fold_jpair = (tid >> 2) & 1;
                    const int fold_c = tid & 3;
                    const int fold_bi = fold_m >> 3;

                    for (std::uint32_t tile = 0u; tile < total_tiles; ++tile) {
                        const std::uint32_t stage = tile % kGWideStages;
                        const std::uint32_t phase = (tile / kGWideStages) & 1u;
                        const std::uint32_t buf = tile & 1u;
                        mbarrier_wait_parity(&s.run.full[stage], phase);

                        const std::uint32_t b_fold = tile * kBlocksPerTile + static_cast<std::uint32_t>(fold_bi);
                        uint2 raw = make_uint2(0u, 0u);
                        std::uint32_t sc = 0u;
                        if (b_fold < n_blocks) {
                            const GWideKvStage& src = s.run.kv[stage];
                            raw = *reinterpret_cast<const uint2*>(
                                src.data + fold_m * kPackedBytesPerHead + fold_c * 16 + fold_jpair * 8);
                            const std::uint32_t blk_f = s.valid_blk[b_fold];
                            const std::int32_t phys_f = s.valid_phys[b_fold];
                            const std::uint32_t in_p = ((blk_f * kCandidateBlockSize) + static_cast<std::uint32_t>(fold_m & 7)) & page_mask;
                            sc = *reinterpret_cast<const std::uint32_t*>(
                                p.k_cache + static_cast<std::int64_t>(phys_f) * p.k_page_stride_bytes +
                                scale_plane_offset + static_cast<std::int64_t>(in_p) * 4);
                        }
                        fence_proxy_async_shared();
                        mbarrier_arrive(&s.run.empty[stage]);

                        const std::uint32_t emax = max_scale_exp(sc);
                        const std::uint32_t diff = scale_diff_clamped(sc, emax, fold_c);
                        const std::uint32_t lo = s.run.fold.lo[diff];
                        const std::uint32_t hi = s.run.fold.hi[diff];
                        const uint2 f0 = fold_group8(raw.x, lo, hi);
                        const uint2 f1 = fold_group8(raw.y, lo, hi);

                        std::uint8_t* dst_k = s.run.k_e4m3[buf];
                        *reinterpret_cast<std::uint32_t*>(dst_k + swizzle128(fold_m, 64 * fold_jpair + 0  + 4 * fold_c)) = f0.x;
                        *reinterpret_cast<std::uint32_t*>(dst_k + swizzle128(fold_m, 64 * fold_jpair + 16 + 4 * fold_c)) = f0.y;
                        *reinterpret_cast<std::uint32_t*>(dst_k + swizzle128(fold_m, 64 * fold_jpair + 32 + 4 * fold_c)) = f1.x;
                        *reinterpret_cast<std::uint32_t*>(dst_k + swizzle128(fold_m, 64 * fold_jpair + 48 + 4 * fold_c)) = f1.y;
                        if (fold_jpair == 0 && fold_c == 0) {
                            s.run.k_scale[buf][fold_m] = ue8m0_to_float(emax);
                        }
                        fence_proxy_async_shared();
                        select::named_barrier(kGWideMathBar, kMathThreads);

                        // Load the 8 block masks for this tile once across all rows owned by this WG.
                        const std::uint32_t b_base = tile * kBlocksPerTile;
                        std::uint32_t tile_rm[8];
#pragma unroll
                        for (int bi = 0; bi < 8; ++bi) {
                            tile_rm[bi] = (b_base + static_cast<std::uint32_t>(bi) < n_blocks)
                                              ? s.valid_rmask[b_base + static_cast<std::uint32_t>(bi)]
                                              : 0u;
                        }
                        const std::uint32_t b0_loc = static_cast<std::uint32_t>(2 * warp_in_wg);
                        const std::uint32_t b1_loc = b0_loc + 1u;
                        const std::uint32_t blk0_id = (b_base + b0_loc < n_blocks) ? s.valid_blk[b_base + b0_loc] : 0u;
                        const std::uint32_t blk1_id = (b_base + b1_loc < n_blocks) ? s.valid_blk[b_base + b1_loc] : 0u;
                        const float ksc0 = s.run.k_scale[buf][local0];
                        const float ksc1 = s.run.k_scale[buf][local1];

                        const std::uint64_t k_base = make_q_descriptor(s.run.k_e4m3[buf], 0);
                        const std::uint64_t k_d[4] = {k_base, k_base + 2ull, k_base + 4ull, k_base + 6ull};

#pragma unroll
                        for (int qi = 0; qi < kQGroupsPerWg; ++qi) {
                            const int qg = wg * kQGroupsPerWg + qi;
                            if (qg * 4 >= r_cnt) break;

                            const std::uint64_t q_base = make_q_descriptor(s.run.q[qg], 0);
                            const std::uint64_t q_d[4] = {q_base, q_base + 2ull, q_base + 4ull, q_base + 6ull};
                            float acc[64];
                            ss_issue_four_m64n128(acc, k_d, q_d);
                            wgmma_wait_group<0>();

                            std::uint32_t tmasks[4];
#pragma unroll
                            for (int sr = 0; sr < 4; ++sr) {
                                const int rr = qg * 4 + sr;
                                std::uint32_t tm = 0u;
                                if (rr < r_cnt) {
#pragma unroll
                                    for (int bi = 0; bi < 8; ++bi) {
                                        tm |= (((tile_rm[bi] >> rr) & 1u) << bi);
                                    }
                                    if (tm != 0u) {
                                        float sc0, sc1;
                                        reduce_row_fp32_exact(&acc[16 * sr], s.run.weights[rr], quad, ksc0, ksc1, sc0, sc1);
                                        if (quad == 0) s.run.score_buf[wg][sr][local0] = sc0;
                                        if (quad == 1) s.run.score_buf[wg][sr][local1] = sc1;
                                    }
                                }
                                tmasks[sr] = tm;
                            }
                            // ONE barrier + 64-thread parallel float4 flush across all 4 rows of this Q-group!
                            select::named_barrier(2 + wg, 128);
                            if (t_in_wg < 64) {
                                const int sr = t_in_wg >> 4;
                                const int sub = t_in_wg & 15;
                                const int bi = sub >> 1;
                                const int half_f4 = sub & 1;
                                const std::uint32_t tm = tmasks[sr];
                                if ((tm >> bi) & 1u) {
                                    const int rr = qg * 4 + sr;
                                    const std::uint32_t cur = row_blk_cursor[qi * 4 + sr];
                                    const std::uint32_t rb = cur + __popc(tm & ((1u << bi) - 1u));
                                    if (rb < static_cast<std::uint32_t>(RowMaxBlocks)) {
                                        std::uint8_t* row_ws = cta_ws + static_cast<std::size_t>(rr) * kRowWsBytes;
                                        float* ws_scores = reinterpret_cast<float*>(row_ws);
                                        std::uint32_t* ws_blks = reinterpret_cast<std::uint32_t*>(row_ws + kRowScoreBytes);
                                        const float4 v4 = reinterpret_cast<const float4*>(s.run.score_buf[wg][sr])[sub];
                                        reinterpret_cast<float4*>(ws_scores + (rb << 3))[half_f4] = v4;
                                        if (half_f4 == 0) ws_blks[rb] = s.valid_blk[b_base + static_cast<std::uint32_t>(bi)];
                                    }
                                }
                            }
                            select::named_barrier(2 + wg, 128);
#pragma unroll
                            for (int sr = 0; sr < 4; ++sr) {
                                row_blk_cursor[qi * 4 + sr] += static_cast<std::uint32_t>(__popc(tmasks[sr]));
                            }
                        }
                    }

                    if (t_in_wg == 0) {
#pragma unroll
                        for (int qi = 0; qi < kQGroupsPerWg; ++qi) {
                            const int qg = wg * kQGroupsPerWg + qi;
#pragma unroll
                            for (int sr = 0; sr < 4; ++sr) {
                                const int rr = qg * 4 + sr;
                                if (rr < r_cnt) {
                                    s.row_n_blocks[rr] = min(row_blk_cursor[qi * 4 + sr],
                                                             static_cast<std::uint32_t>(RowMaxBlocks));
                                }
                            }
                        }
                    }
                }

                // Signal producer warp that TMA consumption is complete before reusing SMEM for `s.post`!
                gwide_ws_barrier(0, kGWideCtaThreads);

                // Select Top-512 per row from L2-resident workspace!
                for (int rr = 0; rr < r_cnt; ++rr) {
                    const std::uint32_t n_blks_r = s.row_n_blocks[rr];
                    const std::uint32_t n_slots = n_blks_r << 3;
                    std::uint8_t* row_ws = cta_ws + static_cast<std::size_t>(rr) * kRowWsBytes;
                    const float* ws_scores = reinterpret_cast<const float*>(row_ws);
                    const std::uint32_t* ws_blks = reinterpret_cast<const std::uint32_t*>(row_ws + kRowScoreBytes);

                    if constexpr (IsTpFused) {
                        const std::uint32_t raw_my_cnt =
                            (n_slots > 0u)
                                ? gwide_select_4096_from_ws(
                                      ws_scores, ws_blks, n_slots, s.row_lim[rr],
                                      s.post.sel, s.post.sel.local_buf, nullptr, tid)
                                : 0u;
                        tp_dev::bulk_push_pos_smem_buf<kMathThreads>(
                            view, r0 + rr, bulk_slot, raw_my_cnt, s.post.sel.local_buf, tid);
                        select::named_barrier(kGWideMathBar, kMathThreads);
                    } else {
                        std::uint32_t kept = 0u;
                        if (n_slots == 0u) {
                            kept = 0u;
                        } else if (n_slots <= static_cast<std::uint32_t>(kPosCap)) {
                            kept = gwide_select_4096_from_ws(
                                ws_scores, ws_blks, n_slots, s.row_lim[rr],
                                s.post.sel, nullptr, s.post.merged, tid);
                        } else {
                            kept = gwide_select_any_from_ws(
                                ws_scores, ws_blks, n_slots, s.row_lim[rr],
                                s.post.sel, s.post.warp_scan, &s.post.out_cnt,
                                &s.post.eq_taken, &s.post.eq_block, &s.post.chosen_bin,
                                s.post.merged, tid);
                        }
                        if (kept > 0u) {
                            select::cta_sort<kTopK>(s.post.merged, nullptr, kept, tid, kMathThreads, kGWideMathBar);
                        }
                        const std::int32_t row = r0 + rr;
                        std::int32_t* out_row =
                            p.topk_indices_out + static_cast<std::int64_t>(row) * p.topk_row_stride;
                        std::int32_t* packed_pos_row =
                            (p.topk_positions_out != nullptr)
                                ? (p.topk_positions_out + static_cast<std::int64_t>(row) * p.topk_pos_row_stride)
                                : nullptr;
                        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < kTopK; i += kMathThreads) {
                            out_row[i] = (i < kept) ? static_cast<std::int32_t>(s.post.merged[i]) : -1;
                            if (packed_pos_row != nullptr) {
                                packed_pos_row[i] = (i < kept) ? static_cast<std::int32_t>(s.post.merged[i]) : 0;
                            }
                        }
                        if (tid == 0 && p.topk_counts_out != nullptr) {
                            p.topk_counts_out[row] = static_cast<std::int32_t>(kept);
                        }
                        select::named_barrier(kGWideMathBar, kMathThreads);
                    }
                }

                sub_offset += r_cnt;
            }
        }

    if constexpr (IsTpFused) {
        tp_dev::bulk_arrive_and_signal_peers_dev<kMathThreads, kGWideMathBar>(view, bulk_gen, gridDim.x, tid);
    }
}

__host__ inline int resolve_c1_rescore_g_override() {
    const char* env = std::getenv("KEEL_DEEPSEEK_V41_C1_RESCORE_G");
    if (env == nullptr || env[0] == '\0') return 0;
    const int v = std::atoi(env);
    if (v == 8 || v == 16 || v == 32) return v;
    return 0;
}

// ============================================================================
// MR4/MR5 TP1 (Unsharded Single-Split) C1 Rescore
// ============================================================================

struct Direct4WgRescoreMrTp1Shared {
    std::uint32_t valid_bm[kMrTp1MaxUnique];       // 40 KB (rmask<<27 | blk_id)
    std::int32_t valid_phys[kMrTp1MaxUnique];      // 40 KB
    std::uint16_t packed_groups[kMrGroupTile];     // 2 KB
    std::uint32_t valid_block_count;
    std::uint32_t num_groups;
    std::uint32_t row_lim[kMrMaxR];
    std::int32_t max_valid_blk[kMrMaxR];

    union {
        MrGroupBuildScratch gb;                    // 9 KB
        std::uint32_t ht[kMrTp1HtSize];            // 64 KB
        struct {
            alignas(1024) std::uint8_t q[kMrMaxR * kHeads * kHeadDim];  // 20 KB
            float weights[kMrMaxR][kHeads];                             // 640 B
            FoldTable fold;                                             // 80 B
            float pos_scores[kMrMaxR][kMrTp1PosCap];                    // 50 KB
            std::uint32_t pos_ids[kMrMaxR][kMrTp1PosCap];               // 50 KB
            std::uint32_t pos_count[kMrMaxR];
            select::Threshold pos_th[kMrMaxR];
            select::Fast256Scratch fs;                                  // 6.4 KB
            std::uint32_t merged[kTopK];                                // 2 KB
            std::uint32_t out_cursor;
        } run;
    };
};
static_assert(sizeof(Direct4WgRescoreMrTp1Shared) + 1024u <= 227u * 1024u,
              "Direct4WgRescoreMrTp1Shared exceeds 227 KiB SMEM limit");

__device__ __noinline__ void finalize_mr_tp1_row(const float* scores,
                                    const std::uint32_t* ids,
                                    std::uint32_t total,
                                    std::int32_t* out_row,
                                    std::int32_t* packed_pos_row,
                                    std::int32_t* packed_cnt_out,
                                    std::uint32_t* merged_s,
                                    select::Fast256Scratch& fs,
                                    int tid,
                                    int lane,
                                    int warp) {
    constexpr int kPer = kMrTp1PosCap / kMathThreads;  // 5
    if (total == 0u) {
        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < kTopK; i += kMathThreads) {
            out_row[i] = -1;
            if (packed_pos_row != nullptr) packed_pos_row[i] = 0;
        }
        if (tid == 0 && packed_cnt_out != nullptr) *packed_cnt_out = 0;
        return;
    }

    std::uint32_t kept = 0u;
    if (total <= static_cast<std::uint32_t>(kTopK)) {
        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < total; i += kMathThreads) {
            merged_s[i] = ids[i];
        }
        kept = total;
        __syncthreads();
    } else {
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
        __syncthreads();

        std::uint32_t rkey[kPer];
        std::uint32_t rpos[kPer];
        std::uint32_t lo = 0xffffffffu, hi_fin = 0u, hi_all = 0u, lo_gt0 = 0xffffffffu;
        std::uint32_t c_gt0 = 0u, c_eq0 = 0u;
#pragma unroll
        for (int j = 0; j < kPer; ++j) {
            const std::uint32_t idx = static_cast<std::uint32_t>(tid + j * kMathThreads);
            rkey[j] = 0u;
            rpos[j] = 0u;
            if (idx < total) {
                const std::uint32_t k = select::order_key(scores[idx]);
                rkey[j] = k;
                rpos[j] = ids[idx];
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
        if (lane == 0) {
            atomicMin(&fs.kmin, lo);
            atomicMax(&fs.kmax_fin, hi_fin);
            atomicMax(&fs.kmax_all, hi_all);
            atomicMin(&fs.pmin, lo_gt0);
            atomicAdd(&fs.pmax, c_gt0);
            atomicAdd(&fs.tot_packed, c_eq0);
        }
        __syncthreads();

        kept = select::select_fast256_reg_t<kMathThreads, kPer, -1>(
            rkey, rpos, static_cast<std::uint32_t>(kTopK),
            fs.kmin, fs.kmax_fin, fs.kmax_all, fs.pmin, fs.pmax,
            fs, merged_s, nullptr, tid, true, fs.tot_packed);
        __syncthreads();
    }

    select::cta_sort<kTopK>(merged_s, nullptr, kept, tid, kMathThreads, 0);
    for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < kTopK; i += kMathThreads) {
        out_row[i] = (i < kept) ? static_cast<std::int32_t>(merged_s[i]) : -1;
        if (packed_pos_row != nullptr) {
            packed_pos_row[i] = (i < kept) ? static_cast<std::int32_t>(merged_s[i]) : 0;
        }
    }
    if (tid == 0 && packed_cnt_out != nullptr) {
        *packed_cnt_out = static_cast<std::int32_t>(kept);
    }
    __syncthreads();
}

template <bool UseLdg>
__global__ void __launch_bounds__(kMathThreads, 1)
rescore_4wg_mr_direct_kernel(const __grid_constant__ IndexerC1RescoreParams p, int max_r) {
    constexpr int kCheckSteps = 6;
    constexpr int kPosCompactTrigger = kMrTp1PosCap - kCheckSteps * kMathWgs * kTilePositions;  // 1024
    constexpr int kPosCompactTarget = kTopK + 128;                                              // 640
    static_assert(kPosCompactTrigger >= kPosCompactTarget);

    extern __shared__ std::uint8_t raw_shared[];
    auto& s = *reinterpret_cast<Direct4WgRescoreMrTp1Shared*>(
        raw_shared + ((1024u - (smem_u32(raw_shared) & 1023u)) & 1023u));

    const int tid = threadIdx.x;
    const int wg = tid >> 7;
    const int t_in_wg = tid & 127;
    const int warp_in_wg = __shfl_sync(0xffffffffu, t_in_wg >> 5, 0);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int quad = lane & 3;
    const std::uint32_t tok_in_blk = static_cast<std::uint32_t>(lane >> 2);

    const std::int64_t lim_cap64 =
        static_cast<std::int64_t>(p.max_pages) * static_cast<std::int64_t>(p.tokens_per_page);
    const std::int32_t lim_cap = (lim_cap64 >= static_cast<std::int64_t>(INT32_MAX))
                                     ? INT32_MAX
                                     : static_cast<std::int32_t>(lim_cap64);

    const std::int32_t slice_len = p.max_cand_blocks;
    const std::uint32_t tpp = static_cast<std::uint32_t>(p.tokens_per_page);
    const std::uint32_t page_shift = static_cast<std::uint32_t>(ctz_u32(tpp));
    const std::uint32_t page_mask = tpp - 1u;
    const std::int64_t scale_plane_offset = static_cast<std::int64_t>(tpp) * kPackedBytesPerHead;

    auto emit_empty_row = [&](std::int32_t row) {
        std::int32_t* out_row = p.topk_indices_out + static_cast<std::int64_t>(row) * p.topk_row_stride;
        std::int32_t* packed_pos_row =
            (p.topk_positions_out != nullptr)
                ? (p.topk_positions_out + static_cast<std::int64_t>(row) * p.topk_pos_row_stride)
                : nullptr;
        for (int i = tid; i < kTopK; i += kMathThreads) {
            out_row[i] = -1;
            if (packed_pos_row != nullptr) packed_pos_row[i] = 0;
        }
        if (tid == 0 && p.topk_counts_out != nullptr) p.topk_counts_out[row] = 0;
    };

    for (std::int32_t chunk_base = 0; chunk_base < p.num_rows; chunk_base += kMrGroupTile) {
        const std::int32_t tile_n = min(kMrGroupTile, p.num_rows - chunk_base);
        build_rescore_groups_smem_512(
            p, chunk_base, tile_n, lim_cap, max_r, s.gb, s.packed_groups, s.num_groups, tid, warp, lane);

        const std::uint32_t ng = s.num_groups;
        for (std::uint32_t g = blockIdx.x; g < ng; g += gridDim.x) {
            const std::uint32_t pg = static_cast<std::uint32_t>(s.packed_groups[g]);
            const std::int32_t r0 = chunk_base + static_cast<std::int32_t>(pg & 0x3ffu);
            const int r_cnt = static_cast<int>((pg >> 10) & 0xfu);
            const bool valid_grp = ((pg >> 14) & 1u) != 0u;

            if (!valid_grp || slice_len <= 0) {
                for (int rr = 0; rr < r_cnt; ++rr) emit_empty_row(r0 + rr);
                __syncthreads();
                continue;
            }

            const std::int32_t req = p.row_requests[r0];
            const std::int32_t* req_pages = rescore_resolve_page_table_row(
                p.page_table, p.page_table_row_stride, p.page_table_num_rows, p.req_slot_ids, p.num_reqs, req);

            if (tid == 0) s.valid_block_count = 0u;
            if (tid < kMrMaxR) {
                if (tid < r_cnt) {
                    const std::int32_t raw_l = p.row_causal_limits[r0 + tid];
                    const std::int32_t cl = (raw_l <= 0) ? 0 : (raw_l > lim_cap ? lim_cap : raw_l);
                    s.row_lim[tid] = static_cast<std::uint32_t>(cl);
                    s.max_valid_blk[tid] = (cl + kCandidateBlockSize - 1) / kCandidateBlockSize;
                } else {
                    s.row_lim[tid] = 0u;
                    s.max_valid_blk[tid] = 0;
                }
            }
            __syncthreads();

            std::uint32_t max_lim_all = 0u;
            std::int32_t max_blk_all = 0;
#pragma unroll
            for (int rr = 0; rr < kMrMaxR; ++rr) {
                max_lim_all = max(max_lim_all, s.row_lim[rr]);
                max_blk_all = max(max_blk_all, s.max_valid_blk[rr]);
            }

            // Check if all rows share identical candidate lists (fast path for L <= 16K).
            bool identical = (r_cnt == 1);
            if (r_cnt > 1) {
                bool eq = true;
                for (std::int32_t i = tid; i < slice_len; i += kMathThreads) {
                    const std::int32_t b0 =
                        p.candidate_blocks[static_cast<std::int64_t>(r0) * p.cand_row_stride + i];
                    for (int rr = 1; rr < r_cnt; ++rr) {
                        const std::int32_t br =
                            p.candidate_blocks[static_cast<std::int64_t>(r0 + rr) * p.cand_row_stride + i];
                        if (br != b0) {
                            eq = false;
                            break;
                        }
                    }
                    if (!eq) break;
                }
                identical = (__syncthreads_and(eq) != 0);
            }

            if (identical) {
                const std::int32_t padded = (slice_len + kMathThreads - 1) / kMathThreads * kMathThreads;
                const std::uint32_t rmask_bits = ((1u << r_cnt) - 1u) << 27;
                for (std::int32_t i = tid; i < padded; i += kMathThreads) {
                    std::int32_t b = -1;
                    std::int32_t phys = -1;
                    bool ok = false;
                    if (i < slice_len) {
                        b = p.candidate_blocks[static_cast<std::int64_t>(r0) * p.cand_row_stride + i];
                        if (b >= 0 && b < max_blk_all) {
                            const std::uint32_t page_idx =
                                (static_cast<std::uint32_t>(b) * kCandidateBlockSize) >> page_shift;
                            if (page_idx < static_cast<std::uint32_t>(p.max_pages)) {
                                phys = rescore_load_phys_page(req_pages, page_idx, p.max_pages);
                                ok = (phys >= 0 && phys < p.num_pages);
                            }
                        }
                    }
                    const std::uint32_t mask = __ballot_sync(0xffffffffu, ok);
                    if (mask) {
                        const int leader = __ffs(mask) - 1;
                        std::uint32_t base = 0u;
                        if (lane == leader) {
                            base = atomicAdd(&s.valid_block_count, static_cast<std::uint32_t>(__popc(mask)));
                        }
                        base = __shfl_sync(0xffffffffu, base, leader);
                        if (ok) {
                            const std::uint32_t slot = base + __popc(mask & ((1u << lane) - 1u));
                            s.valid_bm[slot] = static_cast<std::uint32_t>(b) | rmask_bits;
                            s.valid_phys[slot] = phys;
                        }
                    }
                }
            } else {
                for (int i = tid; i < kMrTp1HtSize; i += kMathThreads) {
                    s.ht[i] = 0xffffffffu;
                }
                __syncthreads();

                for (int rr = 0; rr < r_cnt; ++rr) {
                    const std::int32_t* cand_rr =
                        p.candidate_blocks + static_cast<std::int64_t>(r0 + rr) * p.cand_row_stride;
                    const std::int32_t mvb = s.max_valid_blk[rr];
                    for (std::int32_t i = tid; i < slice_len; i += kMathThreads) {
                        const std::int32_t b = cand_rr[i];
                        if (b >= 0 && b < mvb) {
                            const std::uint32_t bu = static_cast<std::uint32_t>(b);
                            if (bu < kMrBlockIdMask) {
                                ht_insert_block_mask<kMrTp1HtSize>(s.ht, bu, rr);
                            }
                        }
                    }
                }
                __syncthreads();

                for (int i = tid; i < kMrTp1HtSize; i += kMathThreads) {
                    const std::uint32_t entry = s.ht[i];
                    std::int32_t phys = -1;
                    bool ok = false;
                    if (entry != 0xffffffffu) {
                        const std::uint32_t b = entry & kMrBlockIdMask;
                        const std::uint32_t page_idx = (b * kCandidateBlockSize) >> page_shift;
                        if (page_idx < static_cast<std::uint32_t>(p.max_pages)) {
                            phys = rescore_load_phys_page(req_pages, page_idx, p.max_pages);
                            ok = (phys >= 0 && phys < p.num_pages);
                        }
                    }
                    const std::uint32_t mask = __ballot_sync(0xffffffffu, ok);
                    if (mask) {
                        const int leader = __ffs(mask) - 1;
                        std::uint32_t base = 0u;
                        if (lane == leader) {
                            base = atomicAdd(&s.valid_block_count, static_cast<std::uint32_t>(__popc(mask)));
                        }
                        base = __shfl_sync(0xffffffffu, base, leader);
                        if (ok) {
                            const std::uint32_t slot = base + __popc(mask & ((1u << lane) - 1u));
                            s.valid_bm[slot] = entry;
                            s.valid_phys[slot] = phys;
                        }
                    }
                }
            }
            __syncthreads();

            const std::uint32_t n_blocks = s.valid_block_count;
            if (n_blocks == 0u) {
                for (int rr = 0; rr < r_cnt; ++rr) emit_empty_row(r0 + rr);
                __syncthreads();
                continue;
            }

            if (tid == 0) {
                s.run.fold = make_fold_table();
                s.run.out_cursor = 0u;
            }
            if (tid < kMrMaxR) {
                s.run.pos_count[tid] = 0u;
                s.run.pos_th[tid] = {0u, 0u};
            }
            __syncthreads();

            // Short-block bypass: if total union blocks <= 64 (<= 512 tokens), skip WGMMA completely!
            if (n_blocks <= static_cast<std::uint32_t>(kTopK / kCandidateBlockSize)) {
                const std::uint32_t total_slots = n_blocks * kCandidateBlockSize;
                const std::uint32_t padded_slots =
                    (total_slots + kMathThreads - 1u) / kMathThreads * kMathThreads;
                for (int rr = 0; rr < r_cnt; ++rr) {
                    if (tid == 0) s.run.out_cursor = 0u;
                    __syncthreads();
                    const std::uint32_t rlim = s.row_lim[rr];
                    for (std::uint32_t idx = static_cast<std::uint32_t>(tid); idx < padded_slots; idx += kMathThreads) {
                        std::uint32_t pos = 0u;
                        bool ok = false;
                        if (idx < total_slots) {
                            const std::uint32_t bm = s.valid_bm[idx >> 3];
                            if ((bm >> (27 + rr)) & 1u) {
                                pos = ((bm & kMrBlockIdMask) << 3) | (idx & 7u);
                                ok = pos < rlim;
                            }
                        }
                        const std::uint32_t mask = __ballot_sync(0xffffffffu, ok);
                        if (mask) {
                            const int leader = __ffs(mask) - 1;
                            std::uint32_t base = 0u;
                            if (lane == leader) {
                                base = atomicAdd(&s.run.out_cursor, static_cast<std::uint32_t>(__popc(mask)));
                            }
                            base = __shfl_sync(0xffffffffu, base, leader);
                            if (ok) {
                                const std::uint32_t o = base + __popc(mask & ((1u << lane) - 1u));
                                if (o < kTopK) s.run.merged[o] = pos;
                            }
                        }
                    }
                    __syncthreads();
                    const std::uint32_t kept = min(s.run.out_cursor, static_cast<std::uint32_t>(kTopK));
                    select::cta_sort<kTopK>(s.run.merged, nullptr, kept, tid, kMathThreads, 0);
                    const std::int32_t row = r0 + rr;
                    std::int32_t* out_row = p.topk_indices_out + static_cast<std::int64_t>(row) * p.topk_row_stride;
                    std::int32_t* packed_pos_row =
                        (p.topk_positions_out != nullptr)
                            ? (p.topk_positions_out + static_cast<std::int64_t>(row) * p.topk_pos_row_stride)
                            : nullptr;
                    for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < kTopK; i += kMathThreads) {
                        out_row[i] = (i < kept) ? static_cast<std::int32_t>(s.run.merged[i]) : -1;
                        if (packed_pos_row != nullptr) {
                            packed_pos_row[i] = (i < kept) ? static_cast<std::int32_t>(s.run.merged[i]) : 0;
                        }
                    }
                    if (tid == 0 && p.topk_counts_out != nullptr) {
                        p.topk_counts_out[row] = static_cast<std::int32_t>(kept);
                    }
                    __syncthreads();
                }
                continue;
            }

            if (wg < r_cnt) {
                build_q_smem_4wg_mr(s.run.q, s.run.weights[wg], s.run.fold, p, r0 + wg, wg * kHeads, t_in_wg);
            }
            if (r_cnt == 5 && wg == 0) {
                build_q_smem_4wg_mr(s.run.q, s.run.weights[4], s.run.fold, p, r0 + 4, 4 * kHeads, t_in_wg);
            }
            fence_proxy_async_shared();
            __syncthreads();

            const std::uint64_t q0_base = make_q_descriptor(s.run.q, 0);
            const std::uint64_t q2_base = make_q_descriptor(s.run.q + 2 * kHeads * kHeadDim, 0);
            const std::uint64_t q4_base = make_q_descriptor(s.run.q + 4 * kHeads * kHeadDim, 0);
            const std::uint64_t q0_d[4] = {q0_base, q0_base + 2ull, q0_base + 4ull, q0_base + 6ull};
            const std::uint64_t q2_d[4] = {q2_base, q2_base + 2ull, q2_base + 4ull, q2_base + 6ull};
            const std::uint64_t q4_d[4] = {q4_base, q4_base + 2ull, q4_base + 4ull, q4_base + 6ull};

            const std::uint32_t total_tiles = (n_blocks + kBlocksPerTile - 1u) / kBlocksPerTile;
            const std::uint32_t num_steps = (total_tiles + kMathWgs - 1u) / kMathWgs;
            const std::uint32_t first_tile = static_cast<std::uint32_t>(wg);
            const std::uint32_t my_steps =
                (first_tile < total_tiles) ? ((total_tiles - 1u - first_tile) / kMathWgs + 1u) : 0u;

            auto direct_load_mr = [&](std::uint32_t tile, RawTile4WgMr& raw) {
                const std::uint32_t idx0 = tile * kBlocksPerTile + static_cast<std::uint32_t>(2 * warp_in_wg);
                const std::uint32_t idx1 = idx0 + 1u;
                const bool ok0 = idx0 < n_blocks;
                const bool ok1 = idx1 < n_blocks;
                const std::uint32_t b0 = ok0 ? (s.valid_bm[idx0] & kMrBlockIdMask) : 0u;
                const std::int32_t ph0 = ok0 ? s.valid_phys[idx0] : 0;
                const std::uint32_t b1 = ok1 ? (s.valid_bm[idx1] & kMrBlockIdMask) : 0u;
                const std::int32_t ph1 = ok1 ? s.valid_phys[idx1] : 0;
                std::uint32_t dp0, dp1;
                bool dv0, dv1;
                load_k_block_direct<UseLdg>(p, page_mask, scale_plane_offset, b0, ph0, ok0,
                                            tok_in_blk, max_lim_all, quad, dp0, dv0, raw.d0, raw.s0);
                load_k_block_direct<UseLdg>(p, page_mask, scale_plane_offset, b1, ph1, ok1,
                                            tok_in_blk, max_lim_all, quad, dp1, dv1, raw.d1, raw.s1);
            };

            auto fold_raw = [&](const RawTile4WgMr& cur, std::uint32_t (&a)[4][4], float& ksc0, float& ksc1) {
                const std::uint32_t e0 = max_scale_exp(cur.s0);
                const std::uint32_t e1 = max_scale_exp(cur.s1);
                const std::uint32_t diff0 = scale_diff_clamped(cur.s0, e0, quad);
                const std::uint32_t diff1 = scale_diff_clamped(cur.s1, e1, quad);
                const std::uint32_t l0 = s.run.fold.lo[diff0], h0 = s.run.fold.hi[diff0];
                const std::uint32_t l1 = s.run.fold.lo[diff1], h1 = s.run.fold.hi[diff1];
                const std::uint32_t w0[4] = {cur.d0.x, cur.d0.y, cur.d0.z, cur.d0.w};
                const std::uint32_t w1[4] = {cur.d1.x, cur.d1.y, cur.d1.z, cur.d1.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint2 f0 = fold_group8(w0[j], l0, h0);
                    const uint2 f1 = fold_group8(w1[j], l1, h1);
                    a[j][0] = f0.x; a[j][1] = f1.x; a[j][2] = f0.y; a[j][3] = f1.y;
                }
                ksc0 = ue8m0_to_float(e0);
                ksc1 = ue8m0_to_float(e1);
            };

            auto append_row_pruned = [&](int rr, std::uint32_t idx0, std::uint32_t idx1,
                                         std::uint32_t bm0, std::uint32_t bm1,
                                         float sc0, float sc1) {
                const bool take0 = (quad == 0);
                const bool take1 = (quad == 1);
                const std::uint32_t idx = take0 ? idx0 : idx1;
                const std::uint32_t bm = take0 ? bm0 : bm1;
                const std::uint32_t pos = ((bm & kMrBlockIdMask) << 3) | tok_in_blk;
                const float score = take0 ? sc0 : sc1;
                const bool valid_pos = (take0 || take1) && (idx < n_blocks) &&
                                       (((bm >> (27 + rr)) & 1u) != 0u) && (pos < s.row_lim[rr]);
                const bool want = valid_pos && select::better(select::order_key(score), pos, s.run.pos_th[rr]);
                select::warp_append(want, score, pos, &s.run.pos_count[rr],
                                    s.run.pos_scores[rr], s.run.pos_ids[rr], lane);
            };

            auto maybe_compact_all = [&](std::uint32_t step) {
                if (((step % kCheckSteps) == (kCheckSteps - 1u)) && (step + 1u < num_steps)) {
                    __syncthreads();
                    for (int rr = 0; rr < r_cnt; ++rr) {
                        if (s.run.pos_count[rr] > static_cast<std::uint32_t>(kPosCompactTrigger)) {
                            select::compact_buffer_fast256_512<kMrTp1PosCap, -1>(
                                s.run.pos_scores[rr], s.run.pos_ids[rr],
                                s.run.pos_count[rr], s.run.pos_th[rr],
                                kTopK, kPosCompactTarget, s.run.fs, tid);
                        }
                    }
                    __syncthreads();
                }
            };

            RawTile4WgMr raw[2];
            if (my_steps > 0u) direct_load_mr(first_tile, raw[0]);
            if (my_steps > 1u) direct_load_mr(first_tile + kMathWgs, raw[1]);

            if (r_cnt == 1) {
                for (std::uint32_t step_pair = 0u; step_pair < num_steps; step_pair += 2u) {
#pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        const std::uint32_t step = step_pair + static_cast<std::uint32_t>(u);
                        if (step >= num_steps) break;
                        if (step < my_steps) {
                            std::uint32_t a[4][4];
                            float ksc0, ksc1;
                            fold_raw(raw[u], a, ksc0, ksc1);
                            float acc[16];
                            rs_issue_four_m64n32(acc, a, q0_d);
                            if (step + 2u < my_steps) direct_load_mr(first_tile + (step + 2u) * kMathWgs, raw[u]);
                            wgmma_wait_group<0>();
                            float sc0, sc1;
                            reduce_row_fp32_exact(acc, s.run.weights[0], quad, ksc0, ksc1, sc0, sc1);
                            const std::uint32_t idx0 = (first_tile + step * kMathWgs) * kBlocksPerTile + static_cast<std::uint32_t>(2 * warp_in_wg);
                            const std::uint32_t idx1 = idx0 + 1u;
                            const std::uint32_t bm0 = (idx0 < n_blocks) ? s.valid_bm[idx0] : 0u;
                            const std::uint32_t bm1 = (idx1 < n_blocks) ? s.valid_bm[idx1] : 0u;
                            append_row_pruned(0, idx0, idx1, bm0, bm1, sc0, sc1);
                        }
                        maybe_compact_all(step);
                    }
                }
            } else if (r_cnt == 2) {
                for (std::uint32_t step_pair = 0u; step_pair < num_steps; step_pair += 2u) {
#pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        const std::uint32_t step = step_pair + static_cast<std::uint32_t>(u);
                        if (step >= num_steps) break;
                        if (step < my_steps) {
                            std::uint32_t a[4][4];
                            float ksc0, ksc1;
                            fold_raw(raw[u], a, ksc0, ksc1);
                            float acc01[32];
                            rs_issue_four_m64n64(acc01, a, q0_d);
                            if (step + 2u < my_steps) direct_load_mr(first_tile + (step + 2u) * kMathWgs, raw[u]);
                            wgmma_wait_group<0>();
                            const std::uint32_t idx0 = (first_tile + step * kMathWgs) * kBlocksPerTile + static_cast<std::uint32_t>(2 * warp_in_wg);
                            const std::uint32_t idx1 = idx0 + 1u;
                            const std::uint32_t bm0 = (idx0 < n_blocks) ? s.valid_bm[idx0] : 0u;
                            const std::uint32_t bm1 = (idx1 < n_blocks) ? s.valid_bm[idx1] : 0u;
#pragma unroll
                            for (int rr = 0; rr < 2; ++rr) {
                                float sc0, sc1;
                                reduce_row_fp32_exact(&acc01[16 * rr], s.run.weights[rr], quad, ksc0, ksc1, sc0, sc1);
                                append_row_pruned(rr, idx0, idx1, bm0, bm1, sc0, sc1);
                            }
                        }
                        maybe_compact_all(step);
                    }
                }
            } else {
                for (std::uint32_t step_pair = 0u; step_pair < num_steps; step_pair += 2u) {
#pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        const std::uint32_t step = step_pair + static_cast<std::uint32_t>(u);
                        if (step >= num_steps) break;
                        if (step < my_steps) {
                            std::uint32_t a[4][4];
                            float ksc0, ksc1;
                            fold_raw(raw[u], a, ksc0, ksc1);
                            const std::uint32_t idx0 = (first_tile + step * kMathWgs) * kBlocksPerTile + static_cast<std::uint32_t>(2 * warp_in_wg);
                            const std::uint32_t idx1 = idx0 + 1u;
                            const std::uint32_t bm0 = (idx0 < n_blocks) ? s.valid_bm[idx0] : 0u;
                            const std::uint32_t bm1 = (idx1 < n_blocks) ? s.valid_bm[idx1] : 0u;

                            float acc01[32];
                            float acc23[32];
                            rs_issue_four_m64n64(acc01, a, q0_d);
                            if (r_cnt == 3) {
                                float (&acc2)[16] = *reinterpret_cast<float (*)[16]>(&acc23[0]);
                                rs_issue_four_m64n32(acc2, a, q2_d);
                                if (step + 2u < my_steps) direct_load_mr(first_tile + (step + 2u) * kMathWgs, raw[u]);
                                wgmma_wait_group<1>();
#pragma unroll
                                for (int rr = 0; rr < 2; ++rr) {
                                    float sc0, sc1;
                                    reduce_row_fp32_exact(&acc01[16 * rr], s.run.weights[rr], quad, ksc0, ksc1, sc0, sc1);
                                    append_row_pruned(rr, idx0, idx1, bm0, bm1, sc0, sc1);
                                }
                                wgmma_wait_group<0>();
                                float sc0, sc1;
                                reduce_row_fp32_exact(acc2, s.run.weights[2], quad, ksc0, ksc1, sc0, sc1);
                                append_row_pruned(2, idx0, idx1, bm0, bm1, sc0, sc1);
                            } else {
                                rs_issue_four_m64n64(acc23, a, q2_d);
                                if (r_cnt == 4 && step + 2u < my_steps) {
                                    direct_load_mr(first_tile + (step + 2u) * kMathWgs, raw[u]);
                                }
                                wgmma_wait_group<1>();
#pragma unroll
                                for (int rr = 0; rr < 2; ++rr) {
                                    float sc0, sc1;
                                    reduce_row_fp32_exact(&acc01[16 * rr], s.run.weights[rr], quad, ksc0, ksc1, sc0, sc1);
                                    append_row_pruned(rr, idx0, idx1, bm0, bm1, sc0, sc1);
                                }
                                if (r_cnt == 5) {
                                    float (&acc4)[16] = *reinterpret_cast<float (*)[16]>(&acc01[0]);
                                    rs_issue_four_m64n32(acc4, a, q4_d);
                                    if (step + 2u < my_steps) direct_load_mr(first_tile + (step + 2u) * kMathWgs, raw[u]);
                                    wgmma_wait_group<1>();
#pragma unroll
                                    for (int rr = 0; rr < 2; ++rr) {
                                        float sc0, sc1;
                                        reduce_row_fp32_exact(&acc23[16 * rr], s.run.weights[2 + rr], quad, ksc0, ksc1, sc0, sc1);
                                        append_row_pruned(2 + rr, idx0, idx1, bm0, bm1, sc0, sc1);
                                    }
                                    wgmma_wait_group<0>();
                                    float sc0, sc1;
                                    reduce_row_fp32_exact(acc4, s.run.weights[4], quad, ksc0, ksc1, sc0, sc1);
                                    append_row_pruned(4, idx0, idx1, bm0, bm1, sc0, sc1);
                                } else {
                                    wgmma_wait_group<0>();
#pragma unroll
                                    for (int rr = 0; rr < 2; ++rr) {
                                        float sc0, sc1;
                                        reduce_row_fp32_exact(&acc23[16 * rr], s.run.weights[2 + rr], quad, ksc0, ksc1, sc0, sc1);
                                        append_row_pruned(2 + rr, idx0, idx1, bm0, bm1, sc0, sc1);
                                    }
                                }
                            }
                        }
                        maybe_compact_all(step);
                    }
                }
            }

            __syncthreads();
            for (int rr = 0; rr < r_cnt; ++rr) {
                const std::int32_t row = r0 + rr;
                std::int32_t* out_row = p.topk_indices_out + static_cast<std::int64_t>(row) * p.topk_row_stride;
                std::int32_t* packed_pos_row =
                    (p.topk_positions_out != nullptr)
                        ? (p.topk_positions_out + static_cast<std::int64_t>(row) * p.topk_pos_row_stride)
                        : nullptr;
                std::int32_t* packed_cnt_out =
                    (p.topk_counts_out != nullptr) ? (p.topk_counts_out + row) : nullptr;
                finalize_mr_tp1_row(
                    s.run.pos_scores[rr], s.run.pos_ids[rr],
                    min(s.run.pos_count[rr], static_cast<std::uint32_t>(kMrTp1PosCap)),
                    out_row, packed_pos_row, packed_cnt_out,
                    s.run.merged, s.run.fs, tid, lane, warp);
            }
        }
        __syncthreads();
    }
}

__host__ inline int choose_mr_max_r(std::int32_t num_rows) {
    // Saturate all 132 SMs in 1 wave while keeping per-CTA group size minimal:
    //   T <= 220 (e.g. B=32 r=5 -> 96 CTAs):  max_r = 2 (m64n64k32)
    //   T <= 330 (e.g. B=64 r=5 -> 128 CTAs): max_r = 3 (m64n64 + m64n32 overlapped)
    //   T >  330 (e.g. B=128 r=4/5 -> 128 CTAs): max_r = 5 (m64n64 + m64n64 + m64n32 overlapped)
    if (num_rows <= 220) return 2;
    if (num_rows <= 330) return 3;
    return kMrMaxR;
}

template <typename KernelFn>
cudaError_t ensure_rescore_4wg_smem(KernelFn fn, std::size_t smem_bytes, cudaStream_t stream) {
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

void prepare_4wg_rescore_smem_attrs(cudaStream_t stream) {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= 64) {
        return;
    }
    static std::atomic<bool> prepared[64] = {};
    if (prepared[device].load(std::memory_order_acquire)) {
        return;
    }
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const cudaError_t cap_err = cudaStreamIsCapturing(stream, &cap_status);
    if (cap_err == cudaErrorStreamCaptureImplicit ||
        (cap_err == cudaSuccess && cap_status != cudaStreamCaptureStatusNone)) {
        return;
    }
    bool ok = true;
    constexpr std::size_t kSmem = sizeof(Direct4WgRescoreShared) + 1024;
    ok &= (ensure_rescore_4wg_smem(rescore_4wg_direct_kernel<true, true>, kSmem, stream) == cudaSuccess);
    ok &= (ensure_rescore_4wg_smem(rescore_4wg_direct_kernel<false, true>, kSmem, stream) == cudaSuccess);
    ok &= (ensure_rescore_4wg_smem(rescore_4wg_direct_kernel<true, false>, kSmem, stream) == cudaSuccess);
    ok &= (ensure_rescore_4wg_smem(rescore_4wg_direct_kernel<false, false>, kSmem, stream) == cudaSuccess);
    constexpr std::size_t kFusedSmem = sizeof(Direct4WgRescoreFusedShared) + 1024;
    ok &= (ensure_rescore_4wg_smem(rescore_tp_fused_kernel<4, true, false>, kFusedSmem, stream) == cudaSuccess);
    ok &= (ensure_rescore_4wg_smem(rescore_tp_fused_kernel<4, false, false>, kFusedSmem, stream) == cudaSuccess);
    ok &= (ensure_rescore_4wg_smem(rescore_tp_fused_kernel<4, true, true>, kFusedSmem, stream) == cudaSuccess);
    ok &= (ensure_rescore_4wg_smem(rescore_tp_fused_kernel<4, false, true>, kFusedSmem, stream) == cudaSuccess);
    ok &= (ensure_rescore_4wg_smem(rescore_tp_fused_kernel<2, true, true>, kFusedSmem, stream) == cudaSuccess);
    ok &= (ensure_rescore_4wg_smem(rescore_tp_fused_kernel<2, false, true>, kFusedSmem, stream) == cudaSuccess);
    constexpr std::size_t kMrTpSmem = sizeof(Direct4WgRescoreMrTpShared) + 1024;
    ok &= (ensure_rescore_4wg_smem(rescore_tp_fused_mr_kernel<true>, kMrTpSmem, stream) == cudaSuccess);
    ok &= (ensure_rescore_4wg_smem(rescore_tp_fused_split_mr5_kernel<true>, kMrTpSmem, stream) == cudaSuccess);
    constexpr std::size_t kG8TpSmem = sizeof(Direct4WgRescoreG8TpShared) + 1024;
    ok &= (ensure_rescore_4wg_smem(rescore_tp_fused_g8_kernel<true>, kG8TpSmem, stream) == cudaSuccess);
    constexpr std::size_t kG16Smem = sizeof(Direct4WgRescoreGWideTmaShared<16>) + 1024;
    constexpr std::size_t kG32Smem = sizeof(Direct4WgRescoreGWideTmaShared<32>) + 1024;
    ok &= (ensure_rescore_4wg_smem(rescore_gwide_tma_kernel<16, true, 512>, kG16Smem, stream) == cudaSuccess);
    ok &= (ensure_rescore_4wg_smem(rescore_gwide_tma_kernel<32, true, 512>, kG32Smem, stream) == cudaSuccess);
    ok &= (ensure_rescore_4wg_smem(rescore_gwide_tma_kernel<16, false, 2048>, kG16Smem, stream) == cudaSuccess);
    ok &= (ensure_rescore_4wg_smem(rescore_gwide_tma_kernel<32, false, 2048>, kG32Smem, stream) == cudaSuccess);
    constexpr std::size_t kMrTp1Smem = sizeof(Direct4WgRescoreMrTp1Shared) + 1024;
    ok &= (ensure_rescore_4wg_smem(rescore_4wg_mr_direct_kernel<true>, kMrTp1Smem, stream) == cudaSuccess);
    if (ok) {
        prepared[device].store(true, std::memory_order_release);
    }
}

cudaError_t launch_4wg_rescore_tp_fused(const IndexerC1RescoreParams& params,
                                        cudaStream_t stream,
                                        void* workspace,
                                        std::size_t workspace_bytes) {
    if (params.num_rows <= 0) return cudaSuccess;
    tp_dev::ExchangeView view{};
    if (!tp_dev::get_exchange_view(params.tp_handle, params.num_rows, view)) {
        return cudaErrorInvalidValue;
    }
    const std::int32_t shard_chunk = (params.max_cand_blocks + view.tp_size - 1) / view.tp_size;
    if (params.num_rows >= 512 && shard_chunk <= 512 && workspace != nullptr) {
        const int g_ovr = resolve_c1_rescore_g_override();
        constexpr std::size_t kG32CtaWs = 32u * gwide_row_ws_bytes<512>();
        constexpr std::size_t kG16CtaWs = 16u * gwide_row_ws_bytes<512>();
        const std::size_t hdr_bytes = ((static_cast<std::size_t>(params.num_rows) * sizeof(uint2) + 256u + 255u) & ~255ull);
        const std::size_t data_bytes = (workspace_bytes > hdr_bytes) ? (workspace_bytes - hdr_bytes) : 0u;
        const std::size_t g32_ctas_avail = data_bytes / kG32CtaWs;
        const std::size_t g16_ctas_avail = data_bytes / kG16CtaWs;
        // Roofline: in-SMEM G=8 (`rescore_tp_fused_g8_kernel`) avoids global score staging
        // and stays faster than G=16/32 at shard_chunk<=512; keep G=16/32 opt-in via env override.
        const bool try_g32 = (g_ovr == 32 && g32_ctas_avail >= 16u);
        const bool try_g16 = !try_g32 && (g_ovr == 16 && g16_ctas_avail >= 16u);
        auto* ws_u8 = static_cast<std::uint8_t*>(workspace);
        auto* g_ptr = reinterpret_cast<uint2*>(ws_u8);
        auto* ng_ptr = reinterpret_cast<std::uint32_t*>(ws_u8 + static_cast<std::size_t>(params.num_rows) * sizeof(uint2));
        std::uint8_t* cta_ws_base = ws_u8 + hdr_bytes;
        if (try_g32) {
            constexpr std::size_t kG32Smem = sizeof(Direct4WgRescoreGWideTmaShared<32>) + 1024;
            auto fn = rescore_gwide_tma_kernel<32, true, 512>;
            cudaError_t err = ensure_rescore_4wg_smem(fn, kG32Smem, stream);
            if (err != cudaSuccess) return err;
            build_gwide_groups_kernel<<<1, 256, 0, stream>>>(params, 32, g_ptr, ng_ptr);
            const unsigned est_groups = static_cast<unsigned>((params.num_rows + 31) / 32);
            const unsigned grid_x = std::min<unsigned>(
                est_groups, std::min<unsigned>(static_cast<unsigned>(g32_ctas_avail), 132u));
            fn<<<dim3(grid_x), dim3(kGWideCtaThreads), kG32Smem, stream>>>(
                params, view, g_ptr, ng_ptr, cta_ws_base);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            return launch_indexer_tp_bulk_merge_pos(
                params.tp_handle, params.num_rows,
                params.topk_indices_out, params.topk_row_stride,
                params.topk_positions_out, params.topk_pos_row_stride,
                params.topk_counts_out, stream);
        }
        if (try_g16) {
            constexpr std::size_t kG16Smem = sizeof(Direct4WgRescoreGWideTmaShared<16>) + 1024;
            auto fn = rescore_gwide_tma_kernel<16, true, 512>;
            cudaError_t err = ensure_rescore_4wg_smem(fn, kG16Smem, stream);
            if (err != cudaSuccess) return err;
            build_gwide_groups_kernel<<<1, 256, 0, stream>>>(params, 16, g_ptr, ng_ptr);
            const unsigned est_groups = static_cast<unsigned>((params.num_rows + 15) / 16);
            const unsigned grid_x = std::min<unsigned>(
                est_groups, std::min<unsigned>(static_cast<unsigned>(g16_ctas_avail), 132u));
            fn<<<dim3(grid_x), dim3(kGWideCtaThreads), kG16Smem, stream>>>(
                params, view, g_ptr, ng_ptr, cta_ws_base);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            return launch_indexer_tp_bulk_merge_pos(
                params.tp_handle, params.num_rows,
                params.topk_indices_out, params.topk_row_stride,
                params.topk_positions_out, params.topk_pos_row_stride,
                params.topk_counts_out, stream);
        }
    }
    if (params.num_rows >= 512 && mr_g8_block_ids_fit(params)) {
        constexpr std::size_t kG8TpSmem = sizeof(Direct4WgRescoreG8TpShared) + 1024;
        auto fn = rescore_tp_fused_g8_kernel<true>;
        cudaError_t err = ensure_rescore_4wg_smem(fn, kG8TpSmem, stream);
        if (err != cudaSuccess) return err;
        const unsigned grid_x = std::min<unsigned>(static_cast<unsigned>(params.num_rows), 132u);
        fn<<<dim3(grid_x), dim3(kMathThreads), kG8TpSmem, stream>>>(params, view);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
        return launch_indexer_tp_bulk_merge_pos(
            params.tp_handle, params.num_rows,
            params.topk_indices_out, params.topk_row_stride,
            params.topk_positions_out, params.topk_pos_row_stride,
            params.topk_counts_out, stream);
    }
    if (params.num_rows > view.layout.per_row_cap) {
        if (mr_block_ids_fit(params)) {
            constexpr std::size_t kMrTpSmem = sizeof(Direct4WgRescoreMrTpShared) + 1024;
            auto fn = rescore_tp_fused_mr_kernel<true>;
            cudaError_t err = ensure_rescore_4wg_smem(fn, kMrTpSmem, stream);
            if (err != cudaSuccess) return err;
            const int max_r = choose_mr_max_r(params.num_rows);
            const unsigned grid_x = std::min<unsigned>(static_cast<unsigned>(params.num_rows), 132u);
            fn<<<dim3(grid_x), dim3(kMathThreads), kMrTpSmem, stream>>>(params, view, max_r);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            return launch_indexer_tp_bulk_merge_pos(
                params.tp_handle, params.num_rows,
                params.topk_indices_out, params.topk_row_stride,
                params.topk_positions_out, params.topk_pos_row_stride,
                params.topk_counts_out, stream);
        }
        constexpr std::size_t kFusedSmem = sizeof(Direct4WgRescoreFusedShared) + 1024;
        auto fn = rescore_tp_fused_kernel<4, true, true>;
        cudaError_t err = ensure_rescore_4wg_smem(fn, kFusedSmem, stream);
        if (err != cudaSuccess) return err;
        const unsigned grid_x = std::min<unsigned>(static_cast<unsigned>(params.num_rows), 132u);
        fn<<<dim3(grid_x), dim3(kMathThreads), kFusedSmem, stream>>>(params, view);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
        return launch_indexer_tp_bulk_merge_pos(
            params.tp_handle, params.num_rows,
            params.topk_indices_out, params.topk_row_stride,
            params.topk_positions_out, params.topk_pos_row_stride,
            params.topk_counts_out, stream);
    }
    constexpr std::size_t kFusedSmem = sizeof(Direct4WgRescoreFusedShared) + 1024;
    const bool use_ldg = true;
    auto fn = use_ldg ? rescore_tp_fused_kernel<4, true, false>
                      : rescore_tp_fused_kernel<4, false, false>;
    cudaError_t err = ensure_rescore_4wg_smem(fn, kFusedSmem, stream);
    if (err != cudaSuccess) return err;
    fn<<<dim3(static_cast<unsigned>(params.num_rows)), dim3(kMathThreads), kFusedSmem, stream>>>(
        params, view);
    return cudaGetLastError();
}

cudaError_t launch_4wg_rescore_tp_fused_split_mr5(const IndexerC1RescoreParams& params,
                                                  std::int32_t max_splits,
                                                  void* workspace,
                                                  std::size_t workspace_bytes,
                                                  cudaStream_t stream) {
    if (params.num_rows <= 0) return cudaSuccess;
    if (params.num_rows > kMrGroupTile || max_splits < 2 || max_splits > 8 ||
        workspace == nullptr || !mr_block_ids_fit(params)) {
        return cudaErrorInvalidValue;
    }
    tp_dev::ExchangeView view{};
    if (!tp_dev::get_exchange_view(params.tp_handle, params.num_rows, view)) {
        return cudaErrorInvalidValue;
    }
    const std::size_t total_slots =
        static_cast<std::size_t>(params.num_rows) * static_cast<std::size_t>(max_splits);
    const std::size_t entries_bytes =
        ((total_slots * static_cast<std::size_t>(kTopK) * sizeof(select::Entry) + 255u) / 256u) * 256u;
    const std::size_t counts_bytes =
        ((total_slots * sizeof(std::uint32_t) + 255u) / 256u) * 256u;
    const std::size_t done_bytes =
        ((static_cast<std::size_t>(params.num_rows) * sizeof(std::uint32_t) + 255u) / 256u) * 256u;
    if (workspace_bytes < entries_bytes + counts_bytes + done_bytes) {
        return cudaErrorInvalidValue;
    }
    auto* ws_b = static_cast<std::uint8_t*>(workspace);
    auto* split_entries = reinterpret_cast<select::Entry*>(ws_b);
    auto* split_counts = reinterpret_cast<std::uint32_t*>(ws_b + entries_bytes);
    auto* split_done = reinterpret_cast<std::uint32_t*>(ws_b + entries_bytes + counts_bytes);

    constexpr std::size_t kMrTpSmem = sizeof(Direct4WgRescoreMrTpShared) + 1024;
    auto fn = rescore_tp_fused_split_mr5_kernel<true>;
    cudaError_t err = ensure_rescore_4wg_smem(fn, kMrTpSmem, stream);
    if (err != cudaSuccess) return err;
    err = cudaMemsetAsync(
        split_done, 0, static_cast<std::size_t>(params.num_rows) * sizeof(std::uint32_t), stream);
    if (err != cudaSuccess) return err;
    const unsigned grid_x = std::min<unsigned>(
        132u, static_cast<unsigned>(params.num_rows) * static_cast<unsigned>(max_splits));
    fn<<<dim3(grid_x), dim3(kMathThreads), kMrTpSmem, stream>>>(
        params, view, max_splits, split_entries, split_counts, split_done);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    return launch_indexer_tp_bulk_merge_pos(
        params.tp_handle, params.num_rows,
        params.topk_indices_out, params.topk_row_stride,
        params.topk_positions_out, params.topk_pos_row_stride,
        params.topk_counts_out, stream);
}

cudaError_t launch_4wg_rescore_split_tp_fused(const IndexerC1RescoreParams& params,
                                              std::int32_t splits,
                                              std::int32_t split_stride,
                                              void* split_entries,
                                              std::uint32_t* split_counts,
                                              cudaStream_t stream) {
    if (params.num_rows <= 0) return cudaSuccess;
    if (params.num_rows > kMaxSplitFusedRows || splits <= 0 || splits > 32) {
        return cudaErrorInvalidValue;
    }
    tp_dev::ExchangeView view{};
    if (!tp_dev::get_exchange_view(params.tp_handle, params.num_rows, view) ||
        params.num_rows > view.layout.per_row_cap) {
        return cudaErrorInvalidValue;
    }
    constexpr std::size_t kSplitFusedSmem = sizeof(Direct4WgRescoreSplitFusedShared) + 1024;
    const bool use_ldg = true;
    auto fn = use_ldg ? rescore_4wg_split_tp_fused_kernel<true>
                      : rescore_4wg_split_tp_fused_kernel<false>;
    cudaError_t err = ensure_rescore_4wg_smem(fn, kSplitFusedSmem, stream);
    if (err != cudaSuccess) return err;
    fn<<<dim3(static_cast<unsigned>(params.num_rows), static_cast<unsigned>(splits)),
         dim3(kMathThreads), kSplitFusedSmem, stream>>>(
        params, view, splits, split_stride,
        reinterpret_cast<select::Entry*>(split_entries), split_counts);
    return cudaGetLastError();
}

cudaError_t launch_4wg_rescore(const IndexerC1RescoreParams& params,
                               std::int32_t splits,
                               std::int32_t split_stride,
                               void* split_entries,
                               std::uint32_t* split_counts,
                               cudaStream_t stream) {
    constexpr std::size_t kSmem = sizeof(Direct4WgRescoreShared) + 1024;
    // Use L2-caching coherent global loads for Verify/Prefill/small-batch where K pages fit or repeat across tokens,
    // and streaming ld.cs for large Decode batches whose K footprint exceeds L2.
    const bool use_ldg = true;
    const bool sharded = (params.shard_count > 1 && params.local_pos_entries_out != nullptr &&
                          params.local_pos_counts_out != nullptr);
    if (splits <= 1 && !sharded) {
        // Splits == 1 launch regimes:
        // - T <= 66: Split-K fills all 132 SMs.
        // - 67 <= T <= 132: 1-row 4-WG fits in 1 SM wave, beating MR4/MR5 (only 16-32 active SMs).
        // - T > 132: 1-row spills to 2+ SM waves, whereas MR4/MR5 pack into 1 SM wave.
        if (params.num_rows > 132 &&
            params.max_cand_blocks <= kMaxCachedBlocks && mr_block_ids_fit(params)) {
            constexpr std::size_t kMrTp1Smem = sizeof(Direct4WgRescoreMrTp1Shared) + 1024;
            auto fn = rescore_4wg_mr_direct_kernel<true>;
            cudaError_t err = ensure_rescore_4wg_smem(fn, kMrTp1Smem, stream);
            if (err != cudaSuccess) return err;
            const int max_r = choose_mr_max_r(params.num_rows);
            const unsigned grid_x = std::min<unsigned>(static_cast<unsigned>(params.num_rows), 132u);
            fn<<<dim3(grid_x), dim3(kMathThreads), kMrTp1Smem, stream>>>(params, max_r);
            return cudaGetLastError();
        }
        auto fn = use_ldg ? rescore_4wg_direct_kernel<true, true>
                          : rescore_4wg_direct_kernel<true, false>;
        cudaError_t err = ensure_rescore_4wg_smem(fn, kSmem, stream);
        if (err != cudaSuccess) return err;
        fn<<<dim3(static_cast<unsigned>(params.num_rows)), dim3(kMathThreads), kSmem, stream>>>(
            params, 1, 0, nullptr, nullptr);
        return cudaGetLastError();
    }
    if (splits <= 1 && sharded) {
        splits = 1;
        split_stride = kTopK;
        split_entries = params.local_pos_entries_out;
        split_counts = params.local_pos_counts_out;
    }
    auto fn = use_ldg ? rescore_4wg_direct_kernel<false, true>
                      : rescore_4wg_direct_kernel<false, false>;
    cudaError_t err = ensure_rescore_4wg_smem(fn, kSmem, stream);
    if (err != cudaSuccess) return err;
    fn<<<dim3(static_cast<unsigned>(params.num_rows), static_cast<unsigned>(splits)),
         dim3(kMathThreads), kSmem, stream>>>(
        params, splits, split_stride,
        reinterpret_cast<select::Entry*>(split_entries), split_counts);
    return cudaGetLastError();
}

cudaError_t try_launch_4wg_rescore_tp1_gwide(const IndexerC1RescoreParams& params,
                                             void* workspace,
                                             std::size_t workspace_bytes,
                                             cudaStream_t stream,
                                             bool* launched) {
    *launched = false;
    if (params.num_rows < 512 || params.max_cand_blocks <= 0 || params.max_cand_blocks > kMaxCachedBlocks ||
        workspace == nullptr) {
        return cudaSuccess;
    }
    const int g_ovr = resolve_c1_rescore_g_override();
    if (g_ovr == 8) return cudaSuccess;
    constexpr std::size_t kG32CtaWs = 32u * gwide_row_ws_bytes<2048>();
    constexpr std::size_t kG16CtaWs = 16u * gwide_row_ws_bytes<2048>();
    const std::size_t hdr_bytes = ((static_cast<std::size_t>(params.num_rows) * sizeof(uint2) + 256u + 255u) & ~255ull);
    const std::size_t data_bytes = (workspace_bytes > hdr_bytes) ? (workspace_bytes - hdr_bytes) : 0u;
    const std::size_t g32_ctas = data_bytes / kG32CtaWs;
    const std::size_t g16_ctas = data_bytes / kG16CtaWs;
    // Keep in-SMEM MR5 default on TP1; G=16/32 TMA is opt-in via KEEL_DEEPSEEK_V41_C1_RESCORE_G=16|32.
    const bool try_g32 = (g_ovr == 32 && g32_ctas >= 16u);
    const bool try_g16 = !try_g32 && (g_ovr == 16 && g16_ctas >= 16u);
    tp_dev::ExchangeView dummy_view{};
    auto* ws_u8 = static_cast<std::uint8_t*>(workspace);
    auto* g_ptr = reinterpret_cast<uint2*>(ws_u8);
    auto* ng_ptr = reinterpret_cast<std::uint32_t*>(ws_u8 + static_cast<std::size_t>(params.num_rows) * sizeof(uint2));
    std::uint8_t* cta_ws_base = ws_u8 + hdr_bytes;
    if (try_g32) {
        constexpr std::size_t kG32Smem = sizeof(Direct4WgRescoreGWideTmaShared<32>) + 1024;
        auto fn = rescore_gwide_tma_kernel<32, false, 2048>;
        cudaError_t err = ensure_rescore_4wg_smem(fn, kG32Smem, stream);
        if (err != cudaSuccess) return err;
        build_gwide_groups_kernel<<<1, 256, 0, stream>>>(params, 32, g_ptr, ng_ptr);
        const unsigned est_groups = static_cast<unsigned>((params.num_rows + 31) / 32);
        const unsigned grid_x = std::min<unsigned>(
            est_groups, std::min<unsigned>(static_cast<unsigned>(g32_ctas), 132u));
        fn<<<dim3(grid_x), dim3(kGWideCtaThreads), kG32Smem, stream>>>(
            params, dummy_view, g_ptr, ng_ptr, cta_ws_base);
        *launched = true;
        return cudaGetLastError();
    }
    if (try_g16) {
        constexpr std::size_t kG16Smem = sizeof(Direct4WgRescoreGWideTmaShared<16>) + 1024;
        auto fn = rescore_gwide_tma_kernel<16, false, 2048>;
        cudaError_t err = ensure_rescore_4wg_smem(fn, kG16Smem, stream);
        if (err != cudaSuccess) return err;
        build_gwide_groups_kernel<<<1, 256, 0, stream>>>(params, 16, g_ptr, ng_ptr);
        const unsigned est_groups = static_cast<unsigned>((params.num_rows + 15) / 16);
        const unsigned grid_x = std::min<unsigned>(
            est_groups, std::min<unsigned>(static_cast<unsigned>(g16_ctas), 132u));
        fn<<<dim3(grid_x), dim3(kGWideCtaThreads), kG16Smem, stream>>>(
            params, dummy_view, g_ptr, ng_ptr, cta_ws_base);
        *launched = true;
        return cudaGetLastError();
    }
    return cudaSuccess;
}

}  // namespace keel_deepseek_v41::indexer
