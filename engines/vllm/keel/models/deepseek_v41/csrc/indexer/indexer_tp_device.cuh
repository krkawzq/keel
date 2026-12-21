#pragma once

// Shared device-side NVLink peer-memory exchange & deterministic top-K merge primitives
// for TP-sharded Lightning Indexer kernels (used by indexer_tp_exchange.cu, fused C1
// rescore in indexer_c1_rescore_4wg.cu, and fused full-scan kernels).

#include "indexer/indexer_select.cuh"
#include "indexer/indexer_tp_exchange.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace keel_deepseek_v41::indexer::tp_dev {

inline constexpr std::uint32_t kBypassFlag = 0x80000000u;
inline constexpr int kIndexerTpPerRowCap = 132;

__host__ __device__ constexpr std::size_t align_up_256(std::size_t n) {
    return ((n + 255u) / 256u) * 256u;
}

struct ArenaLayout {
    std::size_t local_pos_off = 0;
    std::size_t local_pos_cnt_off = 0;
    std::size_t local_blk_off = 0;
    std::size_t local_blk_cnt_off = 0;

    // Per-row exchange protocol (num_rows <= per_row_cap): completely disjoint from
    // the bulk grid_gen inbox below so alternating L2-bulk (T>=96), streaming MR5
    // (65<=T<=95), and R1 Split-K (T<=64) on the same TP handle is 100% race-free.
    std::size_t pos_inbox_off = 0;   // [2][per_row_cap][tp][512] Entry
    std::size_t pos_flags_off = 0;   // [2][per_row_cap][tp] uint64_t
    std::size_t pos_gen_off = 0;     // [per_row_cap] uint32_t

    std::size_t blk_inbox_off = 0;   // [2][per_row_cap][tp][2048] Entry
    std::size_t blk_flags_off = 0;   // [2][per_row_cap][tp] uint64_t
    std::size_t blk_gen_off = 0;     // [per_row_cap] uint32_t

    // Disjoint bulk-push inbox, per-row counts, and 1-flag grid-wide double-buffered barrier.
    std::size_t bulk_pos_inbox_off = 0;  // [2][row_cap][tp][512] Entry
    std::size_t bulk_blk_inbox_off = 0;  // [2][row_cap][tp][2048] Entry
    std::size_t bulk_pos_cnt_off = 0;    // [2][row_cap][tp] uint32_t
    std::size_t bulk_blk_cnt_off = 0;    // [2][row_cap][tp] uint32_t
    std::size_t grid_gen_off = 0;        // [1] uint32_t
    std::size_t grid_done_off = 0;       // [1] uint32_t
    std::size_t grid_flags_off = 0;      // [2][tp] uint64_t

    std::int32_t per_row_cap = 0;
    std::size_t total_bytes = 0;
};

inline ArenaLayout compute_arena_layout(int tp_size, int row_cap) {
    ArenaLayout l{};
    const std::size_t r = static_cast<std::size_t>(row_cap);
    const std::int32_t pr_cap = (row_cap < kIndexerTpPerRowCap) ? row_cap : kIndexerTpPerRowCap;
    const std::size_t pr = static_cast<std::size_t>(pr_cap);
    const std::size_t tp = static_cast<std::size_t>(tp_size);
    std::size_t off = 0;

    l.per_row_cap = pr_cap;

    l.local_pos_off = off;
    off = align_up_256(off + r * kIndexerTpTopK * sizeof(select::Entry));

    l.local_pos_cnt_off = off;
    off = align_up_256(off + r * sizeof(std::uint32_t));

    l.local_blk_off = off;
    off = align_up_256(off + r * kIndexerTpMaxCand * sizeof(select::Entry));

    l.local_blk_cnt_off = off;
    off = align_up_256(off + r * sizeof(std::uint32_t));

    l.pos_inbox_off = off;
    off = align_up_256(off + 2u * pr * tp * kIndexerTpTopK * sizeof(select::Entry));

    l.pos_flags_off = off;
    off = align_up_256(off + 2u * pr * tp * sizeof(std::uint64_t));

    l.pos_gen_off = off;
    off = align_up_256(off + pr * sizeof(std::uint32_t));

    l.blk_inbox_off = off;
    off = align_up_256(off + 2u * pr * tp * kIndexerTpMaxCand * sizeof(select::Entry));

    l.blk_flags_off = off;
    off = align_up_256(off + 2u * pr * tp * sizeof(std::uint64_t));

    l.blk_gen_off = off;
    off = align_up_256(off + pr * sizeof(std::uint32_t));

    l.bulk_pos_inbox_off = off;
    off = align_up_256(off + 2u * r * tp * kIndexerTpTopK * sizeof(select::Entry));

    l.bulk_blk_inbox_off = off;
    off = align_up_256(off + 2u * r * tp * kIndexerTpMaxCand * sizeof(select::Entry));

    l.bulk_pos_cnt_off = off;
    off = align_up_256(off + 2u * r * tp * sizeof(std::uint32_t));

    l.bulk_blk_cnt_off = off;
    off = align_up_256(off + 2u * r * tp * sizeof(std::uint32_t));

    l.grid_gen_off = off;
    off = align_up_256(off + sizeof(std::uint32_t));

    l.grid_done_off = off;
    off = align_up_256(off + sizeof(std::uint32_t));

    l.grid_flags_off = off;
    off = align_up_256(off + 2u * tp * sizeof(std::uint64_t));

    l.total_bytes = off;
    return l;
}

struct ExchangeView {
    std::uint8_t* peers[kIndexerTpMaxRanks]{};
    ArenaLayout layout{};
    std::int32_t rank = 0;
    std::int32_t tp_size = 1;
    std::int32_t row_cap = 0;
};

// Host helper implemented in indexer_tp_exchange.cu to fetch an ExchangeView for fused kernels.
bool get_exchange_view(std::int64_t handle, std::int32_t num_rows, ExchangeView& out);

__device__ __forceinline__ void st_sys_u4(void* dst, uint4 v) {
    asm volatile("st.relaxed.sys.global.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}

__device__ __forceinline__ void st_sys_u64_relaxed(void* dst, std::uint64_t v) {
    asm volatile("st.relaxed.sys.global.u64 [%0], %1;"
                 :: "l"(dst), "l"(v)
                 : "memory");
}

__device__ __forceinline__ void st_sys_u64_release(std::uint64_t* dst, std::uint64_t v) {
    asm volatile("st.release.sys.global.u64 [%0], %1;"
                 :: "l"(dst), "l"(v)
                 : "memory");
}

__device__ __forceinline__ std::uint64_t ld_sys_u64_acquire(const std::uint64_t* src) {
    std::uint64_t v;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                 : "=l"(v)
                 : "l"(src)
                 : "memory");
    return v;
}

__device__ __forceinline__ std::uint64_t ld_sys_u64_relaxed(const void* src) {
    std::uint64_t v;
    asm volatile("ld.relaxed.sys.global.u64 %0, [%1];"
                 : "=l"(v)
                 : "l"(src)
                 : "memory");
    return v;
}

__device__ __forceinline__ void st_sys_u32_relaxed(void* dst, std::uint32_t v) {
    asm volatile("st.relaxed.sys.global.u32 [%0], %1;"
                 :: "l"(dst), "r"(v)
                 : "memory");
}

__device__ __forceinline__ std::uint32_t ld_sys_u32_relaxed(const void* src) {
    std::uint32_t v;
    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];"
                 : "=r"(v)
                 : "l"(src)
                 : "memory");
    return v;
}

__device__ __forceinline__ uint4 ld_sys_u4_relaxed(const void* src) {
    uint4 v;
    asm volatile("ld.relaxed.sys.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(src)
                 : "memory");
    return v;
}

template <bool SysScope>
__device__ __forceinline__ uint4 load_u4_pair(const void* src) {
    if constexpr (SysScope) {
        return ld_sys_u4_relaxed(src);
    } else {
        return *reinterpret_cast<const uint4*>(src);
    }
}

template <bool SysScope>
__device__ __forceinline__ select::Entry load_entry_scalar(const select::Entry* src) {
    if constexpr (SysScope) {
        const std::uint64_t raw = ld_sys_u64_relaxed(src);
        select::Entry e;
        std::memcpy(&e, &raw, sizeof(e));
        return e;
    } else {
        return *src;
    }
}

// Compact ~13 KB SMEM layout for Pos exchange+merge (KeepCap = 512, total <= 4096).
// `sort_scratch` is unused by fast_sort_512_4warp, keeping SMEM tiny!
struct alignas(16) MergeSharedPosCompact {
    std::uint32_t counts[kIndexerTpMaxRanks];
    std::uint32_t split_counts[32];
    std::uint32_t split_prefix[33];
    std::uint32_t max_split_count;
    std::uint32_t key_min;
    std::uint32_t key_max_fin;
    std::uint32_t key_max_all;
    std::uint32_t key_min_gt0;
    std::uint32_t cnt_gt0;
    std::uint32_t cnt_eq0;
    std::uint32_t gen;
    select::Fast256Scratch fs;               // 6.4 KB
    std::uint32_t merged[kIndexerTpTopK];    // 2 KB
    alignas(16) select::Entry local_buf[kIndexerTpTopK];  // 4 KB
};

__device__ __forceinline__ std::uint32_t ld_cg_u32(const std::uint32_t* p) {
    std::uint32_t v;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ std::uint64_t ld_cg_u64(const void* p) {
    std::uint64_t v;
    asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint4 ld_cg_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p)
                 : "memory");
    return v;
}

__device__ __forceinline__ std::uint32_t atomic_add_acq_rel_gpu(std::uint32_t* addr, std::uint32_t val) {
    std::uint32_t prev;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
                 : "=r"(prev)
                 : "l"(addr), "r"(val)
                 : "memory");
    return prev;
}

__device__ __forceinline__ void st_gpu_u32_relaxed(std::uint32_t* dst, std::uint32_t v) {
    asm volatile("st.relaxed.gpu.global.u32 [%0], %1;"
                 :: "l"(dst), "r"(v)
                 : "memory");
}

__device__ __forceinline__ void st_gpu_u32_release(std::uint32_t* dst, std::uint32_t v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;"
                 :: "l"(dst), "r"(v)
                 : "memory");
}

// Complete one CTA of a per-row TP exchange and advance the single unified channel generation
// once the very last CTA of the launch finishes. Both bulk and per-row paths share `grid_gen`
// so `slot = gen & 1u` strictly alternates across every call regardless of path or `is_source`,
// preventing a fast rank from overwriting a slow rank's unconsumed double-buffered inbox slot.
template <int kThreads, int kBarId = -1>
__device__ __forceinline__ void per_row_exchange_complete_grid(
    const ExchangeView& view,
    std::uint32_t gen,
    std::uint32_t total_ctas,
    int tid) {
    select::fast_sync_t<kThreads, kBarId>();
    if (tid == 0) {
        std::uint8_t* local_base = view.peers[view.rank];
        auto* grid_gen_ptr = reinterpret_cast<std::uint32_t*>(local_base + view.layout.grid_gen_off);
        auto* grid_done_ptr = reinterpret_cast<std::uint32_t*>(local_base + view.layout.grid_done_off);
        const std::uint32_t prev = atomic_add_acq_rel_gpu(grid_done_ptr, 1u);
        if (prev == total_ctas - 1u) {
            st_gpu_u32_relaxed(grid_done_ptr, 0u);
            st_gpu_u32_release(grid_gen_ptr, gen);
        }
    }
}

__device__ __forceinline__ select::Entry ld_cg_entry(const select::Entry* p) {
    const std::uint64_t raw = ld_cg_u64(p);
    select::Entry e;
    std::memcpy(&e, &raw, sizeof(e));
    return e;
}

// L2-coherent (ld.global.cg) 512-thread last-CTA split reduction into SMEM `s.local_buf[512]`.
// Supports splits <= 32 and total entries across splits <= 8192 (kPer = 4, 8, or 16 @ 512T, ZERO spills!).
template <int kBarId = -1>
__device__ __forceinline__ std::uint32_t reduce_splits_cg_to_smem_512(
    const select::Entry* row_entries,
    const std::uint32_t* row_counts,
    std::int32_t splits,
    std::int32_t slot_stride,
    MergeSharedPosCompact& s,
    int tid) {
    constexpr int kThreads = 512;
    constexpr std::uint32_t keep = static_cast<std::uint32_t>(kIndexerTpTopK);
    const int lane = tid & 31;

    const std::uint32_t c0 = ld_cg_u32(row_counts);
    if ((c0 & kBypassFlag) != 0u) {
        return c0;
    }

    if (tid < 32) {
        const std::uint32_t c = (tid < splits) ? ld_cg_u32(row_counts + tid) : 0u;
        if (tid < splits) s.split_counts[tid] = c;
        std::uint32_t max_c = c;
        std::uint32_t inc = c;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const std::uint32_t v = __shfl_up_sync(0xffffffffu, inc, o);
            if (lane >= o) inc += v;
        }
        if (tid < splits) s.split_prefix[tid] = inc - c;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            max_c = max(max_c, __shfl_xor_sync(0xffffffffu, max_c, o));
        }
        const std::uint32_t tot = __shfl_sync(0xffffffffu, inc, 31);
        if (lane == 0) {
            s.split_prefix[splits] = tot;
            s.max_split_count = max_c;
            s.key_min = 0xffffffffu;
            s.key_max_fin = 0u;
            s.key_max_all = 0u;
            s.key_min_gt0 = 0xffffffffu;
            s.cnt_gt0 = 0u;
            s.cnt_eq0 = 0u;
        }
    }
    s.fs.hist[tid] = 0u;
    s.fs.hist[tid + 512] = 0u;
    select::fast_sync_t<kThreads, kBarId>();

    const std::uint32_t total = s.split_prefix[splits];
    if (total == 0u) return 0u;

    const bool contiguous_packed =
        ((splits == 1) ||
         (s.split_prefix[splits - 1] ==
          static_cast<std::uint32_t>(splits - 1) * static_cast<std::uint32_t>(slot_stride))) &&
        ((reinterpret_cast<std::uintptr_t>(row_entries) & 15u) == 0u);

    if (total <= keep) {
        if (contiguous_packed) {
            const std::uint32_t pairs = total >> 1;
            if (static_cast<std::uint32_t>(tid) < pairs) {
                reinterpret_cast<uint4*>(s.local_buf)[tid] =
                    ld_cg_u4(row_entries + (static_cast<std::uint32_t>(tid) << 1));
            }
            if ((total & 1u) != 0u && tid == 0) {
                s.local_buf[total - 1u] = ld_cg_entry(row_entries + (total - 1u));
            }
        } else {
            for (std::int32_t sp = 0; sp < splits; ++sp) {
                const std::uint32_t c = s.split_counts[sp];
                const std::uint32_t base = s.split_prefix[sp];
                const select::Entry* sp_ptr =
                    row_entries + static_cast<std::size_t>(sp) * static_cast<std::size_t>(slot_stride);
                if (static_cast<std::uint32_t>(tid) < c) {
                    s.local_buf[base + tid] = ld_cg_entry(sp_ptr + tid);
                }
            }
        }
        select::fast_sync_t<kThreads, kBarId>();
        return total;
    }

    auto run_reg_select = [&]<int kPer>() -> std::uint32_t {
        std::uint32_t rkey[kPer];
        std::uint32_t rpos[kPer];
#pragma unroll
        for (int j = 0; j < kPer; ++j) { rkey[j] = 0u; rpos[j] = 0u; }
        std::uint32_t lo = 0xffffffffu, hi_fin = 0u, hi_all = 0u, lo_gt0 = 0xffffffffu;
        std::uint32_t c_gt0 = 0u, c_eq0 = 0u;
        auto track = [&](std::uint32_t k) {
            lo = min(lo, k);
            hi_all = max(hi_all, k);
            if (k < 0xff800000u) hi_fin = max(hi_fin, k);
            if (k > 0x80000000u) { lo_gt0 = min(lo_gt0, k); ++c_gt0; }
            else if (k == 0x80000000u) { ++c_eq0; }
        };
        if (contiguous_packed) {
            const std::uint32_t pairs = total >> 1;
#pragma unroll
            for (int p = 0; p < kPer / 2; ++p) {
                const std::uint32_t pi = static_cast<std::uint32_t>(tid) + static_cast<std::uint32_t>(p) * kThreads;
                if (pi < pairs) {
                    const uint4 raw = ld_cg_u4(row_entries + (pi << 1));
                    const std::uint32_t k0 = select::order_key(__uint_as_float(raw.x));
                    const std::uint32_t k1 = select::order_key(__uint_as_float(raw.z));
                    rkey[2 * p] = k0;     rpos[2 * p] = raw.y;
                    rkey[2 * p + 1] = k1; rpos[2 * p + 1] = raw.w;
                    track(k0); track(k1);
                } else if (pi == pairs && (total & 1u) != 0u) {
                    const select::Entry e = ld_cg_entry(row_entries + (total - 1u));
                    const std::uint32_t k0 = select::order_key(e.score);
                    rkey[2 * p] = k0;
                    rpos[2 * p] = e.position;
                    track(k0);
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < kPer; ++j) {
                const std::uint32_t idx = static_cast<std::uint32_t>(tid) + static_cast<std::uint32_t>(j) * kThreads;
                if (idx < total) {
                    std::uint32_t lo_s = 0u;
                    std::uint32_t hi_s = static_cast<std::uint32_t>(splits);
                    while (hi_s - lo_s > 1u) {
                        const std::uint32_t mid = (lo_s + hi_s) >> 1;
                        if (s.split_prefix[mid] <= idx) lo_s = mid;
                        else hi_s = mid;
                    }
                    const select::Entry e = ld_cg_entry(
                        row_entries + static_cast<std::size_t>(lo_s) * static_cast<std::size_t>(slot_stride) +
                        (idx - s.split_prefix[lo_s]));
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
        select::fast_sync_t<kThreads, kBarId>();
        const std::uint32_t kept = select::select_fast256_reg_t<kThreads, kPer, kBarId>(
            rkey, rpos, keep,
            s.key_min, s.key_max_fin, s.key_max_all, s.key_min_gt0, s.cnt_gt0,
            s.fs, nullptr, s.local_buf, tid, true, s.cnt_eq0);
        select::fast_sync_t<kThreads, kBarId>();
        return kept;
    };

    if (total <= 2048u) return run_reg_select.template operator()<4>();
    if (total <= 4096u) return run_reg_select.template operator()<8>();
    return run_reg_select.template operator()<16>();
}

// Warp-coalesced parallel NVLink broadcast of `my_cnt` local entries to all (tp - 1) peers.
template <int kThreads>
__device__ __forceinline__ void broadcast_entries_nvlink(const ExchangeView& view,
                                                         int my_rank,
                                                         int tp,
                                                         const select::Entry* local_entries,
                                                         std::uint32_t my_cnt,
                                                         std::size_t my_rank_byte_off,
                                                         int tid) {
    const std::uint32_t pairs = my_cnt >> 1;
    if (pairs == 256u && kThreads == 1024) {
        const int p_grp = tid >> 8;  // 0..3
        const std::uint32_t pi = static_cast<std::uint32_t>(tid & 255);
        const uint4 v = *reinterpret_cast<const uint4*>(local_entries + (pi << 1));
        for (int step = 1 + p_grp; step < tp; step += 4) {
            const int q = (my_rank + step < tp) ? (my_rank + step) : (my_rank + step - tp);
            st_sys_u4(view.peers[q] + my_rank_byte_off + static_cast<std::size_t>(pi) * 16u, v);
        }
    } else if (pairs == 256u && kThreads == 512) {
        const int p_grp = tid >> 8;  // 0..1
        const std::uint32_t pi = static_cast<std::uint32_t>(tid & 255);
        const uint4 v = *reinterpret_cast<const uint4*>(local_entries + (pi << 1));
        for (int step = 1 + p_grp; step < tp; step += 2) {
            const int q = (my_rank + step < tp) ? (my_rank + step) : (my_rank + step - tp);
            st_sys_u4(view.peers[q] + my_rank_byte_off + static_cast<std::size_t>(pi) * 16u, v);
        }
    } else {
        const int warp_id = tid >> 5;
        const int num_peers = tp - 1;
        const int start_step = 1 + (warp_id % num_peers);
        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < pairs; i += kThreads) {
            const uint4 v = *reinterpret_cast<const uint4*>(local_entries + (i << 1));
            int step = start_step;
            for (int s = 0; s < num_peers; ++s) {
                const int q = (my_rank + step < tp) ? (my_rank + step) : (my_rank + step - tp);
                st_sys_u4(view.peers[q] + my_rank_byte_off + static_cast<std::size_t>(i) * 16u, v);
                step = (step == num_peers) ? 1 : (step + 1);
            }
        }
    }
    if ((my_cnt & 1u) != 0u && tid == 0) {
        const std::uint64_t tail = *reinterpret_cast<const std::uint64_t*>(local_entries + (my_cnt - 1u));
        for (int step = 1; step < tp; ++step) {
            const int q = (my_rank + step < tp) ? (my_rank + step) : (my_rank + step - tp);
            st_sys_u64_relaxed(view.peers[q] + my_rank_byte_off + static_cast<std::size_t>(my_cnt - 1u) * 8u, tail);
        }
    }
}

// Complete single-CTA NVLink exchange + deterministic exact top-512 merge + ascending sort
// starting from `s.local_buf[0..raw_my_cnt-1]` already resident in SMEM!
template <int kThreads, int kBarId = -1, typename SharedT>
__device__ __forceinline__ void exchange_and_merge_pos_smem_impl(
    const ExchangeView& view,
    std::int32_t row,
    std::uint32_t gen,
    std::int32_t* out_row,
    std::int32_t* packed_pos_row,
    std::int32_t* packed_cnt_out,
    SharedT& s,
    int tid) {
    static_assert(kThreads == 512 || kThreads == 1024);
    constexpr std::uint32_t keep = static_cast<std::uint32_t>(kIndexerTpTopK);
    constexpr int kMaxPerThread = (kIndexerTpTopK * kIndexerTpMaxRanks) / kThreads;
    constexpr int kSortBar = (kBarId < 0) ? 0 : kBarId;
    const int lane = tid & 31;
    const int tp = view.tp_size;
    const int my_rank = view.rank;
    const std::size_t prcap = static_cast<std::size_t>(view.layout.per_row_cap);
    std::uint8_t* local_base = view.peers[my_rank];

    const std::size_t slot = static_cast<std::size_t>(gen & 1u);
    const std::uint32_t my_raw = s.counts[my_rank];
    const std::uint32_t my_cnt = ((my_raw & kBypassFlag) != 0u) ? 0u : my_raw;
    const std::size_t inbox_row_off =
        view.layout.pos_inbox_off +
        ((slot * prcap + static_cast<std::size_t>(row)) * static_cast<std::size_t>(tp)) *
            kIndexerTpTopK * sizeof(select::Entry);
    const std::size_t my_rank_byte_off =
        inbox_row_off + static_cast<std::size_t>(my_rank) * kIndexerTpTopK * sizeof(select::Entry);
    const std::size_t flag_row_off =
        view.layout.pos_flags_off +
        ((slot * prcap + static_cast<std::size_t>(row)) * static_cast<std::size_t>(tp)) *
            sizeof(std::uint64_t);

    broadcast_entries_nvlink<kThreads>(view, my_rank, tp, s.local_buf, my_cnt, my_rank_byte_off, tid);
    select::fast_sync_t<kThreads, kBarId>();

    const std::uint64_t flag_word = (static_cast<std::uint64_t>(gen) << 32) | static_cast<std::uint64_t>(my_raw);
    if (tid < tp && tid != my_rank) {
        auto* dst_flag = reinterpret_cast<std::uint64_t*>(view.peers[tid] + flag_row_off) + my_rank;
        st_sys_u64_release(dst_flag, flag_word);
    }
    // Hide SMEM histogram zeroing & scalar init behind NVLink flag RTT!
    for (int i = tid; i < 1024; i += kThreads) s.fs.hist[i] = 0u;
    if (tid == 0) {
        s.key_min = 0xffffffffu;
        s.key_max_fin = 0u;
        s.key_max_all = 0u;
        s.key_min_gt0 = 0xffffffffu;
        s.cnt_gt0 = 0u;
        s.cnt_eq0 = 0u;
    }
    if (tid < tp && tid != my_rank) {
        const auto* src_flag = reinterpret_cast<const std::uint64_t*>(local_base + flag_row_off) + tid;
        std::uint64_t seen = 0ull;
        do {
            seen = ld_sys_u64_acquire(src_flag);
        } while (static_cast<std::uint32_t>(seen >> 32) != gen);
        s.counts[tid] = static_cast<std::uint32_t>(seen & 0xffffffffull);
    }
    select::fast_sync_t<kThreads, kBarId>();

    if ((s.counts[0] & kBypassFlag) != 0u) {
        const std::uint32_t n_vis = min(s.counts[0] & 0x7fffffffu, keep);
        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < keep; i += kThreads) {
            const bool valid = (i < n_vis);
            out_row[i] = valid ? static_cast<std::int32_t>(i) : -1;
            if (packed_pos_row != nullptr) packed_pos_row[i] = valid ? static_cast<std::int32_t>(i) : 0;
        }
        if (tid == 0 && packed_cnt_out != nullptr) *packed_cnt_out = static_cast<std::int32_t>(n_vis);
        return;
    }

    std::uint32_t total = 0u;
    for (int r = 0; r < tp; ++r) total += s.counts[r];
    if (total == 0u) {
        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < keep; i += kThreads) {
            out_row[i] = -1;
            if (packed_pos_row != nullptr) packed_pos_row[i] = 0;
        }
        if (tid == 0 && packed_cnt_out != nullptr) *packed_cnt_out = 0;
        return;
    }

    const auto* inbox_base = reinterpret_cast<const select::Entry*>(local_base + inbox_row_off);
    auto rank_ptr = [&](int r) -> const select::Entry* {
        if (r == my_rank) return s.local_buf;
        return inbox_base + static_cast<std::size_t>(r) * kIndexerTpTopK;
    };

    if (total <= keep) {
        std::uint32_t base_off = 0u;
#pragma unroll 1
        for (int r = 0; r < tp; ++r) {
            const std::uint32_t c = s.counts[r];
            const select::Entry* rp = rank_ptr(r);
            const bool is_local = (r == my_rank);
#pragma unroll 1
            for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < c; i += kThreads) {
                const select::Entry e = is_local ? rp[i] : load_entry_scalar<true>(rp + i);
                s.merged[base_off + i] = e.position;
            }
            base_off += c;
        }
        select::fast_sync_t<kThreads, kBarId>();
        select::cta_sort<kIndexerTpTopK>(s.merged, nullptr, total, tid, kThreads, kSortBar);
        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < keep; i += kThreads) {
            const bool valid = (i < total);
            out_row[i] = valid ? static_cast<std::int32_t>(s.merged[i]) : -1;
            if (packed_pos_row != nullptr) packed_pos_row[i] = valid ? static_cast<std::int32_t>(s.merged[i]) : 0;
        }
        if (tid == 0 && packed_cnt_out != nullptr) *packed_cnt_out = static_cast<std::int32_t>(total);
        return;
    }

    std::uint32_t rkey[kMaxPerThread];
    std::uint32_t rpos[kMaxPerThread];
#pragma unroll
    for (int j = 0; j < kMaxPerThread; ++j) {
        rkey[j] = 0u;
        rpos[j] = 0u;
    }
    std::uint32_t lo = 0xffffffffu, hi_fin = 0u, hi_all = 0u, lo_gt0 = 0xffffffffu;
    std::uint32_t c_gt0 = 0u, c_eq0 = 0u;
    auto track = [&](std::uint32_t k) {
        lo = min(lo, k);
        hi_all = max(hi_all, k);
        if (k < 0xff800000u) hi_fin = max(hi_fin, k);
        if (k > 0x80000000u) { lo_gt0 = min(lo_gt0, k); ++c_gt0; }
        else if (k == 0x80000000u) { ++c_eq0; }
    };

    const bool all_512 = (total == static_cast<std::uint32_t>(tp) * keep);
    if (all_512) {
        if constexpr (kThreads == 1024) {
            const int r_base_grp = tid >> 8;
            const std::uint32_t pi = static_cast<std::uint32_t>(tid & 255);
            if (r_base_grp < tp) {
                const select::Entry* rp = rank_ptr(r_base_grp);
                const bool is_local = (r_base_grp == my_rank);
                const uint4 raw = is_local ? *reinterpret_cast<const uint4*>(rp + (pi << 1))
                                           : load_u4_pair<true>(rp + (pi << 1));
                const std::uint32_t k0 = select::order_key(__uint_as_float(raw.x));
                const std::uint32_t k1 = select::order_key(__uint_as_float(raw.z));
                rkey[0] = k0; rpos[0] = raw.y;
                rkey[1] = k1; rpos[1] = raw.w;
                track(k0); track(k1);
            }
            if (r_base_grp + 4 < tp) {
                const int r2 = r_base_grp + 4;
                const select::Entry* rp = rank_ptr(r2);
                const bool is_local = (r2 == my_rank);
                const uint4 raw = is_local ? *reinterpret_cast<const uint4*>(rp + (pi << 1))
                                           : load_u4_pair<true>(rp + (pi << 1));
                const std::uint32_t k0 = select::order_key(__uint_as_float(raw.x));
                const std::uint32_t k1 = select::order_key(__uint_as_float(raw.z));
                rkey[2] = k0; rpos[2] = raw.y;
                rkey[3] = k1; rpos[3] = raw.w;
                track(k0); track(k1);
            }
        } else {
            // 512 threads: 2 ranks per pass, up to 4 passes for TP8.
            const int r_off = tid >> 8;  // 0..1
            const std::uint32_t pi = static_cast<std::uint32_t>(tid & 255);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int r = p * 2 + r_off;
                if (r < tp) {
                    const select::Entry* rp = rank_ptr(r);
                    const bool is_local = (r == my_rank);
                    const uint4 raw = is_local ? *reinterpret_cast<const uint4*>(rp + (pi << 1))
                                               : load_u4_pair<true>(rp + (pi << 1));
                    const std::uint32_t k0 = select::order_key(__uint_as_float(raw.x));
                    const std::uint32_t k1 = select::order_key(__uint_as_float(raw.z));
                    rkey[2 * p] = k0;     rpos[2 * p] = raw.y;
                    rkey[2 * p + 1] = k1; rpos[2 * p + 1] = raw.w;
                    track(k0); track(k1);
                }
            }
        }
    } else {
        if (tid == 0) {
            std::uint32_t acc = 0u;
            for (int r = 0; r < tp; ++r) {
                s.split_prefix[r] = acc;
                acc += s.counts[r];
            }
            s.split_prefix[tp] = acc;
        }
        select::fast_sync_t<kThreads, kBarId>();
#pragma unroll
        for (int j = 0; j < kMaxPerThread; ++j) {
            const std::uint32_t idx = static_cast<std::uint32_t>(tid) + static_cast<std::uint32_t>(j) * kThreads;
            if (idx < total) {
                int r = 0;
                while (r + 1 < tp && idx >= s.split_prefix[r + 1]) ++r;
                const std::uint32_t local_idx = idx - s.split_prefix[r];
                const select::Entry* rp = rank_ptr(r);
                const bool is_local = (r == my_rank);
                const select::Entry e = is_local ? rp[local_idx] : load_entry_scalar<true>(rp + local_idx);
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
    select::fast_sync_t<kThreads, kBarId>();

    const std::uint32_t kept = select::select_fast256_reg_t<kThreads, kMaxPerThread, kBarId>(
        rkey, rpos, keep,
        s.key_min, s.key_max_fin, s.key_max_all, s.key_min_gt0, s.cnt_gt0,
        s.fs, s.merged, nullptr, tid, true, s.cnt_eq0);

    select::fast_sync_t<kThreads, kBarId>();
    select::cta_sort<kIndexerTpTopK>(s.merged, nullptr, kept, tid, kThreads, kSortBar);

    for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < keep; i += kThreads) {
        const bool valid = (i < kept);
        out_row[i] = valid ? static_cast<std::int32_t>(s.merged[i]) : -1;
        if (packed_pos_row != nullptr) packed_pos_row[i] = valid ? static_cast<std::int32_t>(s.merged[i]) : 0;
    }
    if (tid == 0 && packed_cnt_out != nullptr) *packed_cnt_out = static_cast<std::int32_t>(kept);
}

template <int kThreads, int kBarId = -1, typename SharedT>
__device__ __forceinline__ void exchange_and_merge_pos_smem(
    const ExchangeView& view,
    std::int32_t row,
    std::uint32_t total_ctas,
    std::uint32_t raw_my_cnt,
    std::int32_t* out_row,
    std::int32_t* packed_pos_row,
    std::int32_t* packed_cnt_out,
    SharedT& s,
    int tid) {
    constexpr std::uint32_t keep = static_cast<std::uint32_t>(kIndexerTpTopK);
    std::uint8_t* local_base = view.peers[view.rank];
    if (tid == 0) {
        s.gen = ld_cg_u32(reinterpret_cast<const std::uint32_t*>(local_base + view.layout.grid_gen_off)) + 1u;
        s.counts[view.rank] = ((raw_my_cnt & kBypassFlag) != 0u) ? raw_my_cnt : min(raw_my_cnt, keep);
    }
    select::fast_sync_t<kThreads, kBarId>();
    const std::uint32_t gen = s.gen;
    exchange_and_merge_pos_smem_impl<kThreads, kBarId>(
        view, row, gen, out_row, packed_pos_row, packed_cnt_out, s, tid);
    per_row_exchange_complete_grid<kThreads, kBarId>(view, gen, total_ctas, tid);
}

// Push one row's SMEM buffer `buf[0..my_cnt)` to local arena + all NVLink peers (no fence).
template <int kThreads>
__device__ __forceinline__ void bulk_push_pos_smem_buf(
    const ExchangeView& view,
    std::int32_t row,
    std::size_t slot,
    std::uint32_t raw_my_cnt,
    const select::Entry* buf,
    int tid) {
    const int tp = view.tp_size;
    const int my_rank = view.rank;
    const std::size_t rcap = static_cast<std::size_t>(view.row_cap);
    std::uint8_t* local_base = view.peers[my_rank];
    const std::uint32_t my_raw =
        ((raw_my_cnt & kBypassFlag) != 0u) ? raw_my_cnt : min(raw_my_cnt, static_cast<std::uint32_t>(kIndexerTpTopK));
    const std::uint32_t my_cnt = ((my_raw & kBypassFlag) != 0u) ? 0u : my_raw;

    const std::size_t inbox_row_off =
        view.layout.bulk_pos_inbox_off +
        ((slot * rcap + static_cast<std::size_t>(row)) * static_cast<std::size_t>(tp)) *
            kIndexerTpTopK * sizeof(select::Entry);
    const std::size_t my_rank_byte_off =
        inbox_row_off + static_cast<std::size_t>(my_rank) * kIndexerTpTopK * sizeof(select::Entry);
    const std::size_t cnt_row_off =
        view.layout.bulk_pos_cnt_off +
        ((slot * rcap + static_cast<std::size_t>(row)) * static_cast<std::size_t>(tp)) *
            sizeof(std::uint32_t);

    auto* local_pos_dst = reinterpret_cast<select::Entry*>(local_base + view.layout.local_pos_off) +
                          static_cast<std::size_t>(row) * kIndexerTpTopK;
    if (my_cnt > 0u && buf != nullptr) {
        const std::uint32_t pairs = my_cnt >> 1;
        if (pairs == 256u && kThreads == 512 && tp == 4) {
            // Zero-idle parallel 4-destination push: all 512 threads issue 2x 16B stores simultaneously!
            const int p_grp = tid >> 8;  // 0 or 1
            const std::uint32_t pi = static_cast<std::uint32_t>(tid & 255);
            const uint4 v = *reinterpret_cast<const uint4*>(buf + (pi << 1));
            if (p_grp == 0) {
                *reinterpret_cast<uint4*>(local_pos_dst + (pi << 1)) = v;
                const int q1 = (my_rank + 1 < 4) ? (my_rank + 1) : (my_rank - 3);
                st_sys_u4(view.peers[q1] + my_rank_byte_off + static_cast<std::size_t>(pi) * 16u, v);
            } else {
                const int q2 = (my_rank + 2 < 4) ? (my_rank + 2) : (my_rank - 2);
                const int q3 = (my_rank + 3 < 4) ? (my_rank + 3) : (my_rank - 1);
                st_sys_u4(view.peers[q2] + my_rank_byte_off + static_cast<std::size_t>(pi) * 16u, v);
                st_sys_u4(view.peers[q3] + my_rank_byte_off + static_cast<std::size_t>(pi) * 16u, v);
            }
        } else if (pairs == 256u && kThreads == 1024 && tp == 4) {
            const int p_grp = tid >> 8;  // 0..3
            const std::uint32_t pi = static_cast<std::uint32_t>(tid & 255);
            const uint4 v = *reinterpret_cast<const uint4*>(buf + (pi << 1));
            if (p_grp == 0) {
                *reinterpret_cast<uint4*>(local_pos_dst + (pi << 1)) = v;
            } else {
                const int q = (my_rank + p_grp < 4) ? (my_rank + p_grp) : (my_rank + p_grp - 4);
                st_sys_u4(view.peers[q] + my_rank_byte_off + static_cast<std::size_t>(pi) * 16u, v);
            }
        } else {
            const int warp_id = tid >> 5;
            const int num_peers = tp - 1;
            const int start_step = (num_peers > 0) ? (1 + (warp_id % num_peers)) : 1;
            for (std::uint32_t pi = static_cast<std::uint32_t>(tid); pi < pairs; pi += kThreads) {
                const uint4 v = *reinterpret_cast<const uint4*>(buf + (pi << 1));
                *reinterpret_cast<uint4*>(local_pos_dst + (pi << 1)) = v;
                int step = start_step;
                for (int ps = 0; ps < num_peers; ++ps) {
                    const int q = (my_rank + step < tp) ? (my_rank + step) : (my_rank + step - tp);
                    st_sys_u4(view.peers[q] + my_rank_byte_off + static_cast<std::size_t>(pi) * 16u, v);
                    step = (step == num_peers) ? 1 : (step + 1);
                }
            }
        }
        if ((my_cnt & 1u) != 0u && tid == 0) {
            const std::uint64_t tail = *reinterpret_cast<const std::uint64_t*>(buf + (my_cnt - 1u));
            *reinterpret_cast<std::uint64_t*>(local_pos_dst + (my_cnt - 1u)) = tail;
            for (int step = 1; step < tp; ++step) {
                const int q = (my_rank + step < tp) ? (my_rank + step) : (my_rank + step - tp);
                st_sys_u64_relaxed(view.peers[q] + my_rank_byte_off + static_cast<std::size_t>(my_cnt - 1u) * 8u, tail);
            }
        }
    }
    if (tid < tp) {
        auto* dst_cnt = reinterpret_cast<std::uint32_t*>(view.peers[tid] + cnt_row_off) + my_rank;
        if (tid == my_rank) {
            *dst_cnt = my_raw;
        } else {
            st_sys_u32_relaxed(dst_cnt, my_raw);
        }
    }
}

// Push one row's Layer-20 candidate-block SMEM buffer `buf[0..my_cnt)` to local arena + all NVLink peers (no fence).
template <int kThreads>
__device__ __forceinline__ void bulk_push_blk_smem_buf(
    const ExchangeView& view,
    std::int32_t row,
    std::size_t slot,
    std::uint32_t raw_my_cnt,
    std::uint32_t keep,
    const select::Entry* buf,
    int tid) {
    const int tp = view.tp_size;
    const int my_rank = view.rank;
    const std::size_t rcap = static_cast<std::size_t>(view.row_cap);
    std::uint8_t* local_base = view.peers[my_rank];
    const std::uint32_t my_raw = ((raw_my_cnt & kBypassFlag) != 0u) ? raw_my_cnt : min(raw_my_cnt, keep);
    const std::uint32_t my_cnt = ((my_raw & kBypassFlag) != 0u) ? 0u : my_raw;

    const std::size_t inbox_row_off =
        view.layout.bulk_blk_inbox_off +
        ((slot * rcap + static_cast<std::size_t>(row)) * static_cast<std::size_t>(tp)) *
            kIndexerTpMaxCand * sizeof(select::Entry);
    const std::size_t my_rank_byte_off =
        inbox_row_off + static_cast<std::size_t>(my_rank) * kIndexerTpMaxCand * sizeof(select::Entry);
    const std::size_t cnt_row_off =
        view.layout.bulk_blk_cnt_off +
        ((slot * rcap + static_cast<std::size_t>(row)) * static_cast<std::size_t>(tp)) *
            sizeof(std::uint32_t);

    auto* local_blk_dst = reinterpret_cast<select::Entry*>(local_base + view.layout.local_blk_off) +
                          static_cast<std::size_t>(row) * kIndexerTpMaxCand;
    if (my_cnt > 0u && buf != nullptr) {
        const std::uint32_t pairs = my_cnt >> 1;
        if (kThreads == 512 && tp == 4 && (pairs & 255u) == 0u) {
            // Parallel 4-destination TP4 NVLink push: split 512 threads into 2 groups of 256
            // so all 3 NVLink peer links + local store issue in parallel per 512-entry chunk.
            const int p_grp = tid >> 8;  // 0 or 1
            const std::uint32_t lane256 = static_cast<std::uint32_t>(tid & 255);
            const int q1 = (my_rank + 1 < 4) ? (my_rank + 1) : (my_rank - 3);
            const int q2 = (my_rank + 2 < 4) ? (my_rank + 2) : (my_rank - 2);
            const int q3 = (my_rank + 3 < 4) ? (my_rank + 3) : (my_rank - 1);
            for (std::uint32_t base = 0u; base < pairs; base += 256u) {
                const std::uint32_t pi = base + lane256;
                const uint4 v = *reinterpret_cast<const uint4*>(buf + (pi << 1));
                if (p_grp == 0) {
                    *reinterpret_cast<uint4*>(local_blk_dst + (pi << 1)) = v;
                    st_sys_u4(view.peers[q1] + my_rank_byte_off + static_cast<std::size_t>(pi) * 16u, v);
                } else {
                    st_sys_u4(view.peers[q2] + my_rank_byte_off + static_cast<std::size_t>(pi) * 16u, v);
                    st_sys_u4(view.peers[q3] + my_rank_byte_off + static_cast<std::size_t>(pi) * 16u, v);
                }
            }
        } else if (kThreads == 1024 && tp == 4 && (pairs & 255u) == 0u) {
            const int p_grp = tid >> 8;  // 0..3
            const std::uint32_t lane256 = static_cast<std::uint32_t>(tid & 255);
            const int q = (my_rank + p_grp < 4) ? (my_rank + p_grp) : (my_rank + p_grp - 4);
            for (std::uint32_t base = 0u; base < pairs; base += 256u) {
                const std::uint32_t pi = base + lane256;
                const uint4 v = *reinterpret_cast<const uint4*>(buf + (pi << 1));
                if (p_grp == 0) {
                    *reinterpret_cast<uint4*>(local_blk_dst + (pi << 1)) = v;
                } else {
                    st_sys_u4(view.peers[q] + my_rank_byte_off + static_cast<std::size_t>(pi) * 16u, v);
                }
            }
        } else {
            const int warp_id = tid >> 5;
            const int num_peers = tp - 1;
            const int start_step = (num_peers > 0) ? (1 + (warp_id % num_peers)) : 1;
            for (std::uint32_t pi = static_cast<std::uint32_t>(tid); pi < pairs; pi += kThreads) {
                const uint4 v = *reinterpret_cast<const uint4*>(buf + (pi << 1));
                *reinterpret_cast<uint4*>(local_blk_dst + (pi << 1)) = v;
                int step = start_step;
                for (int ps = 0; ps < num_peers; ++ps) {
                    const int q = (my_rank + step < tp) ? (my_rank + step) : (my_rank + step - tp);
                    st_sys_u4(view.peers[q] + my_rank_byte_off + static_cast<std::size_t>(pi) * 16u, v);
                    step = (step == num_peers) ? 1 : (step + 1);
                }
            }
        }
        if ((my_cnt & 1u) != 0u && tid == 0) {
            const std::uint64_t tail = *reinterpret_cast<const std::uint64_t*>(buf + (my_cnt - 1u));
            *reinterpret_cast<std::uint64_t*>(local_blk_dst + (my_cnt - 1u)) = tail;
            for (int step = 1; step < tp; ++step) {
                const int q = (my_rank + step < tp) ? (my_rank + step) : (my_rank + step - tp);
                st_sys_u64_relaxed(view.peers[q] + my_rank_byte_off + static_cast<std::size_t>(my_cnt - 1u) * 8u, tail);
            }
        }
    }
    if (tid < tp) {
        auto* dst_cnt = reinterpret_cast<std::uint32_t*>(view.peers[tid] + cnt_row_off) + my_rank;
        if (tid == my_rank) {
            *dst_cnt = my_raw;
        } else {
            st_sys_u32_relaxed(dst_cnt, my_raw);
        }
    }
}

// Push one row's SMEM `s.local_buf[0..my_cnt)` to local arena + all NVLink peers (no fence).
template <int kThreads>
__device__ __forceinline__ void bulk_push_pos_smem_row(
    const ExchangeView& view,
    std::int32_t row,
    std::size_t slot,
    std::uint32_t raw_my_cnt,
    const MergeSharedPosCompact& s,
    int tid) {
    bulk_push_pos_smem_buf<kThreads>(view, row, slot, raw_my_cnt, s.local_buf, tid);
}

template <int kThreads, int kBarId = -1>
__device__ __forceinline__ void bulk_arrive_and_signal_peers_dev(
    const ExchangeView& view,
    std::uint32_t gen,
    std::uint32_t total_ctas,
    int tid,
    bool do_fence = true) {
    const int tp = view.tp_size;
    const int my_rank = view.rank;
    std::uint8_t* local_base = view.peers[my_rank];
    auto* grid_gen_ptr = reinterpret_cast<std::uint32_t*>(local_base + view.layout.grid_gen_off);
    auto* grid_done_ptr = reinterpret_cast<std::uint32_t*>(local_base + view.layout.grid_done_off);
    const std::size_t slot = static_cast<std::size_t>(gen & 1u);

    if (do_fence) {
        __threadfence_system();
    }
    select::fast_sync_t<kThreads, kBarId>();
    if (tid == 0) {
        const std::uint32_t prev = atomic_add_acq_rel_gpu(grid_done_ptr, 1u);
        if (prev == total_ctas - 1u) {
            st_gpu_u32_relaxed(grid_done_ptr, 0u);
            st_gpu_u32_release(grid_gen_ptr, gen);
            const std::size_t gflag_off =
                view.layout.grid_flags_off + (slot * static_cast<std::size_t>(tp)) * sizeof(std::uint64_t);
            for (int q = 0; q < tp; ++q) {
                if (q != my_rank) {
                    auto* dst_flag = reinterpret_cast<std::uint64_t*>(view.peers[q] + gflag_off) + my_rank;
                    st_sys_u64_release(dst_flag, static_cast<std::uint64_t>(gen));
                }
            }
        }
    }
}

// Zero-spin bulk NVLink push from SMEM `s.local_buf[0..my_cnt)` to all peers +
// local arena copy + grid-wide 1-flag arrival (eliminates multi-wave peer spin stalls!).
template <int kThreads, int kBarId = -1>
__device__ __forceinline__ void bulk_push_pos_smem_and_arrive(
    const ExchangeView& view,
    std::int32_t row,
    std::uint32_t total_ctas,
    std::uint32_t raw_my_cnt,
    MergeSharedPosCompact& s,
    int tid) {
    std::uint8_t* local_base = view.peers[view.rank];
    const std::uint32_t gen =
        ld_cg_u32(reinterpret_cast<const std::uint32_t*>(local_base + view.layout.grid_gen_off)) + 1u;
    bulk_push_pos_smem_row<kThreads>(view, row, static_cast<std::size_t>(gen & 1u), raw_my_cnt, s, tid);
    bulk_arrive_and_signal_peers_dev<kThreads, kBarId>(view, gen, total_ctas, tid);
}

}  // namespace keel_deepseek_v41::indexer::tp_dev
