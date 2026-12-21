#include "common/keel_deepseek_v41_contract.h"
#include "indexer/indexer_tp_exchange.h"
#include "indexer/indexer_select.cuh"
#include "indexer/indexer_tp_device.cuh"

#include <cuda.h>
#include <cuda_runtime.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>
#include <memory>
#include <mutex>
#include <type_traits>
#include <unordered_map>

namespace keel_deepseek_v41::indexer {
namespace {

inline constexpr std::uint32_t kBlobMagic = 0x49585450u;  // "IXTP"
inline constexpr int kMergeThreadsPosSmallT = 1024;  // Full 32-warp parallelism for T <= 64
inline constexpr int kMergeThreadsPosLargeT = 512;   // 4+ CTAs/SM for T > 64 (only ~21 KB SMEM!)
inline constexpr int kMergeThreadsSrc = 1024;        // Full 32-warp throughput for KeepCap=2048
inline constexpr std::uint32_t kBypassFlag = 0x80000000u;

using ArenaLayout = tp_dev::ArenaLayout;
using ExchangeView = tp_dev::ExchangeView;

inline ArenaLayout compute_arena_layout(int tp_size, int row_cap) {
    return tp_dev::compute_arena_layout(tp_size, row_cap);
}

struct ExchangeBlob {
    std::uint32_t magic;
    std::int32_t rank;
    std::int32_t tp_size;
    std::int32_t row_cap;
    std::int32_t device;
    std::int32_t ipc_ok;
    std::uint64_t pid;
    std::uint64_t pid_ns;
    std::uint64_t address;
    std::uint64_t offset;
    std::uint64_t total_bytes;
    cudaIpcMemHandle_t ipc_handle;
};

struct ExchangeChannel {
    int rank = 0;
    int tp_size = 1;
    int row_cap = 0;
    int device = -1;
    ArenaLayout layout{};
    std::uint8_t* local_arena = nullptr;
    std::uint8_t* peers[kIndexerTpMaxRanks]{};
    void* ipc_bases[kIndexerTpMaxRanks]{};
    bool in_process = false;
    bool ready = false;
};

std::mutex g_registry_mu;
std::int64_t g_next_handle = 1;
std::unordered_map<std::int64_t, std::unique_ptr<ExchangeChannel>> g_channels;

// ---------------------------------------------------------------------------
// Device helpers: NVLink vectorized stores, sys-scope acquire/release, and
// exact deterministic top-K selection & bitonic sort.
// ---------------------------------------------------------------------------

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

__device__ __forceinline__ uint4 ld_sys_u4_relaxed(const void* src) {
    uint4 v;
    asm volatile("ld.relaxed.sys.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(src)
                 : "memory");
    return v;
}

// Compact ~12.5 KB SMEM layout for MergePos (KeepCap = 512, total <= 4096):
// keys & positions live purely in registers (zero SMEM staging!).
struct MergeSharedPos {
    std::uint32_t counts[kIndexerTpMaxRanks];
    std::uint32_t split_counts[64];
    std::uint32_t split_prefix[65];
    std::uint32_t max_split_count;
    std::uint32_t key_min;
    std::uint32_t key_max_fin;
    std::uint32_t key_max_all;
    std::uint32_t key_min_gt0;
    std::uint32_t cnt_gt0;
    std::uint32_t cnt_eq0;
    std::uint32_t gen;
    select::Fast256Scratch fs;                    // 6.4 KB
    std::uint32_t merged[kIndexerTpTopK];         // 2 KB
    alignas(16) select::Entry local_buf[kIndexerTpTopK];  // 4 KB (zero-global SMEM local staging!)
};

// Compact ~32 KB SMEM layout for TP<=4 Source Blk (KeepCap = 2048, total <= 8192):
// Unions `merged[2048]` (merge phase) with `local_blk_buf[2048]` (16 KB SMEM staging for
// zero-global-roundtrip split_bulk_push!). Still 4-6 CTAs/SM!
struct MergeSharedBlkFast {
    std::uint32_t counts[kIndexerTpMaxRanks];
    std::uint32_t split_counts[64];
    std::uint32_t split_prefix[65];
    std::uint32_t max_split_count;
    std::uint32_t key_min;
    std::uint32_t key_max_fin;
    std::uint32_t key_max_all;
    std::uint32_t key_min_gt0;
    std::uint32_t cnt_gt0;
    std::uint32_t cnt_eq0;
    std::uint32_t gen;
    select::Fast256Scratch fs;                    // 6.4 KB
    union {
        std::uint32_t merged[kIndexerTpMaxCand];              // 8 KB (merge phase)
        alignas(16) select::Entry local_blk_buf[kIndexerTpMaxCand];  // 16 KB (push phase)
    };
};

// Compact ~83 KB SMEM layout for 8192 < total <= 16384 (keys stay in rkey[16] registers,
// ONLY stage_pos[16384] in SMEM — cuts SMEM nearly in half vs 150 KB and eliminates stage_key traffic!).
template <int KeepCap, int StageCap>
struct MergeShared {
    std::uint32_t counts[kIndexerTpMaxRanks];
    std::uint32_t split_counts[64];
    std::uint32_t split_prefix[65];
    std::uint32_t max_split_count;
    std::uint32_t key_min;
    std::uint32_t key_max_fin;
    std::uint32_t key_max_all;
    std::uint32_t key_min_gt0;
    std::uint32_t cnt_gt0;
    std::uint32_t cnt_eq0;
    std::uint32_t gen;
    std::uint32_t stage_pos[StageCap];            // 64 KB (2048 * 8)
    union {
        select::Fast256Scratch fs;                // 6.4 KB
        select::Scratch scratch;                  // 1 KB (streaming >16384 fallback)
    };
    std::uint32_t merged[KeepCap];                // 2 or 8 KB
    alignas(16) select::Entry local_buf[kIndexerTpTopK];  // 4 KB (zero-global SMEM local staging for pos!)
};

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

// Register-resident zero-SMEM-staging merge for KeepCap == 512 (total <= 4096).
template <bool SysScope, int Threads, bool HistZeroed = false, typename SharedT>
__device__ void merge_pos_shards_to_out(const select::Entry* inbox_base,
                                        std::size_t rank_stride,
                                        std::uint32_t entry_stride,
                                        const select::Entry* local_entries,
                                        int my_rank,
                                        int tp_size,
                                        std::int32_t* out_row,
                                        std::int32_t* packed_pos_row,
                                        std::int32_t* packed_cnt_out,
                                        SharedT& s,
                                        int tid) {
    constexpr std::uint32_t keep = static_cast<std::uint32_t>(kIndexerTpTopK);
    constexpr int kMaxPerThread = (kIndexerTpTopK * kIndexerTpMaxRanks) / Threads;  // 4 (1024T) or 8 (512T)
    static_assert((kIndexerTpTopK * kIndexerTpMaxRanks) % Threads == 0);
    const int lane = tid & 31;

    if ((s.counts[0] & kBypassFlag) != 0u) {
        const std::uint32_t n_vis = min(s.counts[0] & 0x7fffffffu, keep);
        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < keep; i += Threads) {
            const bool valid = (i < n_vis);
            out_row[i] = valid ? static_cast<std::int32_t>(i) : -1;
            if (packed_pos_row != nullptr) {
                packed_pos_row[i] = valid ? static_cast<std::int32_t>(i) : 0;
            }
        }
        if (tid == 0 && packed_cnt_out != nullptr) *packed_cnt_out = static_cast<std::int32_t>(n_vis);
        return;
    }

    std::uint32_t total = 0u;
    for (int r = 0; r < tp_size; ++r) total += s.counts[r];
    if constexpr (!HistZeroed) {
        for (int i = tid; i < 1024; i += Threads) s.fs.hist[i] = 0u;
        if (tid == 0) {
            s.key_min = 0xffffffffu;
            s.key_max_fin = 0u;
            s.key_max_all = 0u;
            s.key_min_gt0 = 0xffffffffu;
            s.cnt_gt0 = 0u;
            s.cnt_eq0 = 0u;
        }
        __syncthreads();
    }

    if (total == 0u) {
        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < keep; i += Threads) {
            out_row[i] = -1;
            if (packed_pos_row != nullptr) packed_pos_row[i] = 0;
        }
        if (tid == 0 && packed_cnt_out != nullptr) *packed_cnt_out = 0;
        return;
    }

    auto rank_ptr = [&](int r) -> const select::Entry* {
        if (local_entries != nullptr && r == my_rank) return local_entries;
        return inbox_base + static_cast<std::size_t>(r) * rank_stride;
    };

    if (total <= keep) {
        std::uint32_t base_off = 0u;
#pragma unroll 1
        for (int r = 0; r < tp_size; ++r) {
            const std::uint32_t c = s.counts[r];
            const select::Entry* rp = rank_ptr(r);
            const bool is_local = (local_entries != nullptr && r == my_rank);
#pragma unroll 1
            for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < c; i += Threads) {
                const select::Entry e = is_local ? rp[i] : load_entry_scalar<SysScope>(rp + i);
                s.merged[base_off + i] = e.position;
            }
            base_off += c;
        }
        for (std::uint32_t i = total + static_cast<std::uint32_t>(tid); i < kIndexerTpTopK; i += Threads) {
            s.merged[i] = 0xffffffffu;
        }
        __syncthreads();
        select::cta_sort<kIndexerTpTopK>(s.merged, nullptr, total, tid, Threads, 0);
        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < keep; i += Threads) {
            const bool valid = (i < total);
            out_row[i] = valid ? static_cast<std::int32_t>(s.merged[i]) : -1;
            if (packed_pos_row != nullptr) {
                packed_pos_row[i] = valid ? static_cast<std::int32_t>(s.merged[i]) : 0;
            }
        }
        if (tid == 0 && packed_cnt_out != nullptr) *packed_cnt_out = static_cast<std::int32_t>(total);
        return;
    }

    const bool vec_ok =
        ((entry_stride & 1u) == 0u) &&
        ((rank_stride & 1u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(inbox_base) & 15u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(local_entries) & 15u) == 0u);

    std::uint32_t rkey[kMaxPerThread];
    std::uint32_t rpos[kMaxPerThread];
#pragma unroll
    for (int j = 0; j < kMaxPerThread; ++j) {
        rkey[j] = 0u;
        rpos[j] = 0u;
    }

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

    // Fast uniform-full path (the 99.9% 128K steady-state case: every rank has 512 entries = 256 uint4 pairs!).
    bool all_512 = vec_ok && (total == static_cast<std::uint32_t>(tp_size) * keep);
    if (all_512) {
        if constexpr (Threads == 1024) {
            // 256 pairs/rank -> 1024 threads load 4 ranks simultaneously in 1 single uint4 load!
            const int r_base_grp = tid >> 8;  // 0..3
            const std::uint32_t pi = static_cast<std::uint32_t>(tid & 255);
            if (r_base_grp < tp_size) {
                const select::Entry* rp = rank_ptr(r_base_grp);
                const bool is_local = (local_entries != nullptr && r_base_grp == my_rank);
                const uint4 raw = is_local ? *reinterpret_cast<const uint4*>(rp + (pi << 1))
                                           : load_u4_pair<SysScope>(rp + (pi << 1));
                const std::uint32_t k0 = select::order_key(__uint_as_float(raw.x));
                const std::uint32_t k1 = select::order_key(__uint_as_float(raw.z));
                rkey[0] = k0; rpos[0] = raw.y;
                rkey[1] = k1; rpos[1] = raw.w;
                track(k0); track(k1);
            }
            if (r_base_grp + 4 < tp_size) {
                const int r2 = r_base_grp + 4;
                const select::Entry* rp = rank_ptr(r2);
                const bool is_local = (local_entries != nullptr && r2 == my_rank);
                const uint4 raw = is_local ? *reinterpret_cast<const uint4*>(rp + (pi << 1))
                                           : load_u4_pair<SysScope>(rp + (pi << 1));
                const std::uint32_t k0 = select::order_key(__uint_as_float(raw.x));
                const std::uint32_t k1 = select::order_key(__uint_as_float(raw.z));
                rkey[2] = k0; rpos[2] = raw.y;
                rkey[3] = k1; rpos[3] = raw.w;
                track(k0); track(k1);
            }
        } else {
            // 512 threads: 256 pairs/rank -> 2 ranks per pass, up to 4 passes for TP=8.
            const int r_off = tid >> 8;  // 0..1
            const std::uint32_t pi = static_cast<std::uint32_t>(tid & 255);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int r = p * 2 + r_off;
                if (r < tp_size) {
                    const select::Entry* rp = rank_ptr(r);
                    const bool is_local = (local_entries != nullptr && r == my_rank);
                    const uint4 raw = is_local ? *reinterpret_cast<const uint4*>(rp + (pi << 1))
                                               : load_u4_pair<SysScope>(rp + (pi << 1));
                    const std::uint32_t k0 = select::order_key(__uint_as_float(raw.x));
                    const std::uint32_t k1 = select::order_key(__uint_as_float(raw.z));
                    rkey[2 * p] = k0;     rpos[2 * p] = raw.y;
                    rkey[2 * p + 1] = k1; rpos[2 * p + 1] = raw.w;
                    track(k0); track(k1);
                }
            }
        }
    } else {
        // General irregular counts path (still 100% register-resident, zero stack!).
        if (tid == 0) {
            std::uint32_t acc = 0u;
            for (int r = 0; r < tp_size; ++r) {
                s.split_prefix[r] = acc;
                acc += s.counts[r];
            }
            s.split_prefix[tp_size] = acc;
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < kMaxPerThread; ++j) {
            const std::uint32_t idx = static_cast<std::uint32_t>(tid) + static_cast<std::uint32_t>(j) * Threads;
            if (idx < total) {
                int r = 0;
                while (r + 1 < tp_size && idx >= s.split_prefix[r + 1]) ++r;
                const std::uint32_t local_idx = idx - s.split_prefix[r];
                const select::Entry* rp = rank_ptr(r);
                const bool is_local = (local_entries != nullptr && r == my_rank);
                const select::Entry e = is_local ? rp[local_idx] : load_entry_scalar<SysScope>(rp + local_idx);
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

    const std::uint32_t kept = select::select_fast256_reg_t<Threads, kMaxPerThread>(
        rkey, rpos, keep,
        s.key_min, s.key_max_fin, s.key_max_all, s.key_min_gt0, s.cnt_gt0,
        s.fs, s.merged, nullptr, tid, true, s.cnt_eq0);

    for (std::uint32_t i = kept + static_cast<std::uint32_t>(tid); i < kIndexerTpTopK; i += Threads) {
        s.merged[i] = 0xffffffffu;
    }
    __syncthreads();
    select::cta_sort<kIndexerTpTopK>(s.merged, nullptr, kept, tid, Threads, 0);

    for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < keep; i += Threads) {
        const bool valid = (i < kept);
        out_row[i] = valid ? static_cast<std::int32_t>(s.merged[i]) : -1;
        if (packed_pos_row != nullptr) {
            packed_pos_row[i] = valid ? static_cast<std::int32_t>(s.merged[i]) : 0;
        }
    }
    if (tid == 0 && packed_cnt_out != nullptr) *packed_cnt_out = static_cast<std::int32_t>(kept);
}

template <int KeepCap, int StageCap, bool SysScope, int Threads, bool HistZeroed = false, bool HasStage = true, typename SharedT>
__device__ void merge_shards_to_out(const select::Entry* inbox_base,
                                    std::size_t rank_stride,
                                    std::uint32_t entry_stride,
                                    const select::Entry* local_entries,
                                    int my_rank,
                                    int tp_size,
                                    std::uint32_t keep,
                                    std::int32_t* out_row,
                                    std::int32_t* packed_pos_row,
                                    std::int32_t* packed_cnt_out,
                                    SharedT& s,
                                    int tid) {
    const int lane = tid & 31;
    if ((s.counts[0] & kBypassFlag) != 0u) {
        const std::uint32_t n_vis = min(s.counts[0] & 0x7fffffffu, keep);
        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < keep; i += Threads) {
            const bool valid = (i < n_vis);
            out_row[i] = valid ? static_cast<std::int32_t>(i) : -1;
            if (packed_pos_row != nullptr) {
                packed_pos_row[i] = valid ? static_cast<std::int32_t>(i) : 0;
            }
        }
        if (tid == 0 && packed_cnt_out != nullptr) *packed_cnt_out = static_cast<std::int32_t>(n_vis);
        return;
    }

    std::uint32_t total = 0u;
    for (int r = 0; r < tp_size; ++r) total += s.counts[r];
    if constexpr (!HistZeroed) {
        for (int i = tid; i < 1024; i += Threads) s.fs.hist[i] = 0u;
        if (tid == 0) {
            s.key_min = 0xffffffffu;
            s.key_max_fin = 0u;
            s.key_max_all = 0u;
            s.key_min_gt0 = 0xffffffffu;
            s.cnt_gt0 = 0u;
            s.cnt_eq0 = 0u;
        }
        __syncthreads();
    }

    if (total == 0u) {
        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < keep; i += Threads) {
            out_row[i] = -1;
            if (packed_pos_row != nullptr) packed_pos_row[i] = 0;
        }
        if (tid == 0 && packed_cnt_out != nullptr) *packed_cnt_out = 0;
        return;
    }

    auto rank_ptr = [&](int r) -> const select::Entry* {
        if (local_entries != nullptr && r == my_rank) return local_entries;
        return inbox_base + static_cast<std::size_t>(r) * rank_stride;
    };

    if (total <= keep) {
        std::uint32_t base_off = 0u;
#pragma unroll 1
        for (int r = 0; r < tp_size; ++r) {
            const std::uint32_t c = s.counts[r];
            const select::Entry* rp = rank_ptr(r);
            const bool is_local = (local_entries != nullptr && r == my_rank);
#pragma unroll 1
            for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < c; i += Threads) {
                const select::Entry e = is_local ? rp[i] : load_entry_scalar<SysScope>(rp + i);
                s.merged[base_off + i] = e.position;
            }
            base_off += c;
        }
        for (std::uint32_t i = total + static_cast<std::uint32_t>(tid); i < KeepCap; i += Threads) {
            s.merged[i] = 0xffffffffu;
        }
        __syncthreads();
        select::cta_sort<KeepCap>(s.merged, nullptr, total, tid, Threads, 0);
        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < keep; i += Threads) {
            const bool valid = (i < total);
            out_row[i] = valid ? static_cast<std::int32_t>(s.merged[i]) : -1;
            if (packed_pos_row != nullptr) {
                packed_pos_row[i] = valid ? static_cast<std::int32_t>(s.merged[i]) : 0;
            }
        }
        if (tid == 0 && packed_cnt_out != nullptr) *packed_cnt_out = static_cast<std::int32_t>(total);
        return;
    }

    const bool vec_ok =
        ((entry_stride & 1u) == 0u) &&
        ((rank_stride & 1u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(inbox_base) & 15u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(local_entries) & 15u) == 0u);

    std::uint32_t kept = 0u;

    // Fast register-resident 256-bin path for total <= 8192 (TP4 Layer 20 blk = 4 * 2048 = 8192!).
    if (Threads == 1024 && total <= 8192u) {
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
        const bool all_2048 = vec_ok && (tp_size <= 4) && (total == static_cast<std::uint32_t>(tp_size) * 2048u);
        if (all_2048) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (r < tp_size) {
                    const select::Entry* rp = rank_ptr(r);
                    const bool is_local = (local_entries != nullptr && r == my_rank);
                    const uint4 raw = is_local ? *reinterpret_cast<const uint4*>(rp + (static_cast<std::uint32_t>(tid) << 1))
                                               : load_u4_pair<SysScope>(rp + (static_cast<std::uint32_t>(tid) << 1));
                    const std::uint32_t k0 = select::order_key(__uint_as_float(raw.x));
                    const std::uint32_t k1 = select::order_key(__uint_as_float(raw.z));
                    rkey[2 * r] = k0;     rpos[2 * r] = raw.y;
                    rkey[2 * r + 1] = k1; rpos[2 * r + 1] = raw.w;
                    track(k0); track(k1);
                }
            }
        } else {
            if (tid == 0) {
                std::uint32_t acc = 0u;
                for (int r = 0; r < tp_size; ++r) {
                    s.split_prefix[r] = acc;
                    acc += s.counts[r];
                }
                s.split_prefix[tp_size] = acc;
            }
            __syncthreads();
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const std::uint32_t idx = static_cast<std::uint32_t>(tid) + static_cast<std::uint32_t>(j) * Threads;
                if (idx < total) {
                    int r = 0;
                    while (r + 1 < tp_size && idx >= s.split_prefix[r + 1]) ++r;
                    const std::uint32_t local_idx = idx - s.split_prefix[r];
                    const select::Entry* rp = rank_ptr(r);
                    const bool is_local = (local_entries != nullptr && r == my_rank);
                    const select::Entry e = is_local ? rp[local_idx] : load_entry_scalar<SysScope>(rp + local_idx);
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
        kept = select::select_fast256_reg_t<Threads, 8>(
            rkey, rpos, keep,
            s.key_min, s.key_max_fin, s.key_max_all, s.key_min_gt0, s.cnt_gt0,
            s.fs, s.merged, nullptr, tid, true, s.cnt_eq0);
    } else if constexpr (HasStage) {
        // Register-key rkey[16] + SMEM stage_pos[16384] (TP8 Layer 20 blk = 8 * 2048 = 16384).
        // Zero stage_key SMEM traffic & 5x-7x fewer SMEM ops!
        std::uint32_t rkey[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) rkey[j] = 0u;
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
        const bool all_2048_tp8 = vec_ok && (total == static_cast<std::uint32_t>(tp_size) * 2048u) &&
                                  (rank_stride == 2048u) && (Threads == 1024);
        if (all_2048_tp8) {
            const std::uint32_t pi = static_cast<std::uint32_t>(tid);
#pragma unroll
            for (int r0 = 0; r0 < kIndexerTpMaxRanks; r0 += 2) {
                uint4 raw[2];
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    const int r = r0 + q;
                    if (r < tp_size) {
                        const select::Entry* rp = rank_ptr(r);
                        const bool is_local = (local_entries != nullptr && r == my_rank);
                        raw[q] = is_local ? *reinterpret_cast<const uint4*>(rp + (pi << 1))
                                          : load_u4_pair<SysScope>(rp + (pi << 1));
                    }
                }
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    const int r = r0 + q;
                    if (r < tp_size) {
                        const std::uint32_t k0 = select::order_key(__uint_as_float(raw[q].x));
                        const std::uint32_t k1 = select::order_key(__uint_as_float(raw[q].z));
                        rkey[2 * r] = k0;
                        rkey[2 * r + 1] = k1;
                        s.stage_pos[static_cast<std::uint32_t>(2 * r) * 1024u + pi] = raw[q].y;
                        s.stage_pos[static_cast<std::uint32_t>(2 * r + 1) * 1024u + pi] = raw[q].w;
                        track(k0);
                        track(k1);
                    }
                }
            }
        } else {
            if (tid == 0) {
                std::uint32_t acc = 0u;
                for (int r = 0; r < tp_size; ++r) {
                    s.split_prefix[r] = acc;
                    acc += s.counts[r];
                }
                s.split_prefix[tp_size] = acc;
            }
            __syncthreads();
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const std::uint32_t idx = static_cast<std::uint32_t>(tid) + static_cast<std::uint32_t>(j) * Threads;
                if (idx < total) {
                    int r = 0;
                    while (r + 1 < tp_size && idx >= s.split_prefix[r + 1]) ++r;
                    const std::uint32_t local_idx = idx - s.split_prefix[r];
                    const select::Entry* rp = rank_ptr(r);
                    const bool is_local = (local_entries != nullptr && r == my_rank);
                    const select::Entry e = is_local ? rp[local_idx] : load_entry_scalar<SysScope>(rp + local_idx);
                    const std::uint32_t k = select::order_key(e.score);
                    rkey[j] = k;
                    s.stage_pos[idx] = e.position;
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

        kept = select::select_fast256_rkey_smem_pos_t<Threads, 16>(
            rkey, s.stage_pos, keep,
            s.key_min, s.key_max_fin, s.key_max_all, s.key_min_gt0, s.cnt_gt0,
            s.fs, s.merged, nullptr, tid, true, s.cnt_eq0);
    }

    for (std::uint32_t i = kept + static_cast<std::uint32_t>(tid); i < KeepCap; i += Threads) {
        s.merged[i] = 0xffffffffu;
    }
    __syncthreads();
    select::cta_sort<KeepCap>(s.merged, nullptr, kept, tid, Threads, 0);

    for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < keep; i += Threads) {
        const bool valid = (i < kept);
        out_row[i] = valid ? static_cast<std::int32_t>(s.merged[i]) : -1;
        if (packed_pos_row != nullptr) {
            packed_pos_row[i] = valid ? static_cast<std::int32_t>(s.merged[i]) : 0;
        }
    }
    if (tid == 0 && packed_cnt_out != nullptr) *packed_cnt_out = static_cast<std::int32_t>(kept);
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
        // Fast exact Pos path (512 entries = 256 uint4 pairs): 4 peers in parallel, zero div!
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
        // Large / general path (e.g. do_blk pairs=1024 == kThreads): warp-striped peer order so
        // all (tp - 1) NVLink links saturate concurrently while keeping every warp 100% coalesced!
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

template <bool IsSource, int kThreads, bool BlkHasStage = true>
__global__ void __launch_bounds__(kThreads, ((IsSource && BlkHasStage) || kThreads == 1024) ? 1 : 2)
indexer_tp_exchange_merge_kernel(
    ExchangeView view,
    std::int32_t num_rows,
    std::int32_t max_cand_blocks,
    std::int32_t* __restrict__ topk_indices_out,
    std::int64_t topk_row_stride,
    std::int32_t* __restrict__ candidate_blocks_out,
    std::int64_t cand_row_stride,
    std::int32_t* __restrict__ topk_positions_out,
    std::int64_t topk_pos_row_stride,
    std::int32_t* __restrict__ topk_counts_out) {
    const std::int32_t row = static_cast<std::int32_t>(blockIdx.x);
    if (row >= num_rows) return;
    const bool do_blk = IsSource && (blockIdx.y == 1u);
    const int tid = static_cast<int>(threadIdx.x);

    const int tp = view.tp_size;
    const int my_rank = view.rank;
    const std::size_t prcap = static_cast<std::size_t>(view.layout.per_row_cap);
    std::uint8_t* local_base = view.peers[my_rank];

    const std::uint32_t total_ctas =
        static_cast<std::uint32_t>(num_rows) * (IsSource ? 2u : 1u);
    std::uint32_t gen = 0u;
    extern __shared__ __align__(16) std::uint8_t smem_raw[];

    if (!do_blk) {
        auto& s = *reinterpret_cast<MergeSharedPos*>(smem_raw);
        const auto* local_cnts = reinterpret_cast<const std::uint32_t*>(local_base + view.layout.local_pos_cnt_off);
        const auto* local_entries = reinterpret_cast<const select::Entry*>(local_base + view.layout.local_pos_off) +
                                    static_cast<std::size_t>(row) * kIndexerTpTopK;

        if (tid == 0) {
            s.gen = tp_dev::ld_cg_u32(
                        reinterpret_cast<const std::uint32_t*>(local_base + view.layout.grid_gen_off)) +
                    1u;
            const std::uint32_t raw_c = local_cnts[row];
            s.counts[my_rank] =
                ((raw_c & kBypassFlag) != 0u) ? raw_c : min(raw_c, static_cast<std::uint32_t>(kIndexerTpTopK));
        }
        __syncthreads();

        gen = s.gen;
        const std::size_t slot = static_cast<std::size_t>(gen & 1u);
        const std::uint32_t raw_my_cnt = s.counts[my_rank];
        const std::uint32_t my_cnt = ((raw_my_cnt & kBypassFlag) != 0u) ? 0u : raw_my_cnt;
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

        broadcast_entries_nvlink<kThreads>(view, my_rank, tp, local_entries, my_cnt, my_rank_byte_off, tid);
        __syncthreads();

        const std::uint64_t flag_word = (static_cast<std::uint64_t>(gen) << 32) | static_cast<std::uint64_t>(raw_my_cnt);
        if (tid < tp && tid != my_rank) {
            auto* dst_flag = reinterpret_cast<std::uint64_t*>(view.peers[tid] + flag_row_off) + my_rank;
            st_sys_u64_release(dst_flag, flag_word);
        }
        // Hide 4 KB SMEM histogram zeroing & scalar init behind NVLink peer-flag round-trip!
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
        __syncthreads();

        const auto* local_inbox = reinterpret_cast<const select::Entry*>(local_base + inbox_row_off);
        std::int32_t* pos_out = topk_indices_out + static_cast<std::int64_t>(row) * topk_row_stride;
        std::int32_t* packed_pos =
            (topk_positions_out != nullptr)
                ? (topk_positions_out + static_cast<std::int64_t>(row) * topk_pos_row_stride)
                : nullptr;
        std::int32_t* packed_cnt = (topk_counts_out != nullptr) ? (topk_counts_out + row) : nullptr;
        merge_pos_shards_to_out<true, kThreads, true>(
            local_inbox, kIndexerTpTopK, kIndexerTpTopK, local_entries, my_rank,
            tp, pos_out, packed_pos, packed_cnt, s, tid);
    } else {
        using BlkSharedT = typename std::conditional<
            BlkHasStage,
            MergeShared<kIndexerTpMaxCand, kIndexerTpMaxCand * kIndexerTpMaxRanks>,
            MergeSharedBlkFast>::type;
        auto& s = *reinterpret_cast<BlkSharedT*>(smem_raw);
        const auto* local_cnts = reinterpret_cast<const std::uint32_t*>(local_base + view.layout.local_blk_cnt_off);
        const auto* local_entries = reinterpret_cast<const select::Entry*>(local_base + view.layout.local_blk_off) +
                                    static_cast<std::size_t>(row) * kIndexerTpMaxCand;
        const std::uint32_t keep = static_cast<std::uint32_t>(max_cand_blocks);

        if (tid == 0) {
            s.gen = tp_dev::ld_cg_u32(
                        reinterpret_cast<const std::uint32_t*>(local_base + view.layout.grid_gen_off)) +
                    1u;
            const std::uint32_t raw_c = local_cnts[row];
            s.counts[my_rank] = ((raw_c & kBypassFlag) != 0u) ? raw_c : min(raw_c, keep);
        }
        __syncthreads();

        gen = s.gen;
        const std::size_t slot = static_cast<std::size_t>(gen & 1u);
        const std::uint32_t raw_my_cnt = s.counts[my_rank];
        const std::uint32_t my_cnt = ((raw_my_cnt & kBypassFlag) != 0u) ? 0u : raw_my_cnt;
        const std::size_t inbox_row_off =
            view.layout.blk_inbox_off +
            ((slot * prcap + static_cast<std::size_t>(row)) * static_cast<std::size_t>(tp)) *
                kIndexerTpMaxCand * sizeof(select::Entry);
        const std::size_t my_rank_byte_off =
            inbox_row_off + static_cast<std::size_t>(my_rank) * kIndexerTpMaxCand * sizeof(select::Entry);
        const std::size_t flag_row_off =
            view.layout.blk_flags_off +
            ((slot * prcap + static_cast<std::size_t>(row)) * static_cast<std::size_t>(tp)) *
                sizeof(std::uint64_t);

        broadcast_entries_nvlink<kThreads>(view, my_rank, tp, local_entries, my_cnt, my_rank_byte_off, tid);
        __syncthreads();

        const std::uint64_t flag_word = (static_cast<std::uint64_t>(gen) << 32) | static_cast<std::uint64_t>(raw_my_cnt);
        if (tid < tp && tid != my_rank) {
            auto* dst_flag = reinterpret_cast<std::uint64_t*>(view.peers[tid] + flag_row_off) + my_rank;
            st_sys_u64_release(dst_flag, flag_word);
        }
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
        __syncthreads();

        const auto* local_inbox = reinterpret_cast<const select::Entry*>(local_base + inbox_row_off);
        std::int32_t* blk_out = candidate_blocks_out + static_cast<std::int64_t>(row) * cand_row_stride;
        merge_shards_to_out<kIndexerTpMaxCand, kIndexerTpMaxCand * kIndexerTpMaxRanks, true, kThreads, true, BlkHasStage>(
            local_inbox, kIndexerTpMaxCand, kIndexerTpMaxCand, local_entries, my_rank,
            tp, keep, blk_out, nullptr, nullptr, s, tid);
    }
    tp_dev::per_row_exchange_complete_grid<kThreads, -1>(view, gen, total_ctas, tid);
}

// Local split-merge directly into `local_entries` (global or SMEM!) inside the fused split+exchange+merge kernel!
// When `total <= keep && packed_uniform`, sets `src_out = row_entries` with ZERO copy (direct NVLink broadcast!).
// Returns `raw_my_cnt` (carrying `kBypassFlag` when bypassed, otherwise `min(total, keep)`).
template <int kThreads, bool HasStage, typename SharedT>
__device__ __forceinline__ std::uint32_t reduce_splits_to_local(
    const select::Entry* row_entries,
    const std::uint32_t* row_counts,
    std::int32_t splits,
    std::int32_t slot_stride,
    std::uint32_t keep,
    select::Entry* local_entries,
    const select::Entry*& src_out,
    SharedT& s,
    int tid) {
    static_assert(kThreads == 512 || kThreads == 1024);
    const int lane = tid & 31;
    src_out = local_entries;

    const std::uint32_t c0 = row_counts[0];
    if ((c0 & kBypassFlag) != 0u) {
        return c0;
    }

    if (tid < 32) {
        std::uint32_t running = 0u;
        std::uint32_t max_c = 0u;
        for (std::int32_t p0 = 0; p0 < splits; p0 += 32) {
            const std::int32_t sp = p0 + lane;
            const std::uint32_t c = (sp < splits) ? row_counts[sp] : 0u;
            if (sp < splits) s.split_counts[sp] = c;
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
        }
    }
    for (int i = tid; i < 1024; i += kThreads) s.fs.hist[i] = 0u;
    __syncthreads();

    const std::uint32_t total = s.split_prefix[splits];
    if (total == 0u) {
        return 0u;
    }

    const bool packed_uniform =
        (splits == 1) ||
        (s.split_prefix[splits - 1] ==
         static_cast<std::uint32_t>(splits - 1) * static_cast<std::uint32_t>(slot_stride));

    if (total <= keep) {
        if (packed_uniform && ((reinterpret_cast<std::uintptr_t>(row_entries) & 15u) == 0u)) {
            // Zero-copy direct pass-through (hits 100% of TP8 Layer 20 blk = 2048 <= 2048!).
            src_out = row_entries;
            return total;
        }
#pragma unroll 1
        for (std::int32_t sp = 0; sp < splits; ++sp) {
            const std::uint32_t c = s.split_counts[sp];
            const std::uint32_t base = s.split_prefix[sp];
            const select::Entry* sp_ptr =
                row_entries + static_cast<std::size_t>(sp) * static_cast<std::size_t>(slot_stride);
#pragma unroll 1
            for (std::uint32_t j = static_cast<std::uint32_t>(tid); j < c; j += kThreads) {
                local_entries[base + j] = sp_ptr[j];
            }
        }
        __syncthreads();
        return total;
    }

    // Ultra-fast 256-bin register-resident path when total <= kThreads * 4 (4096 @ 1024T, 2048 @ 512T).
    constexpr std::uint32_t kCap4 = static_cast<std::uint32_t>(kThreads) * 4u;
    if (total <= kCap4) {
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
        if (packed_uniform && ((reinterpret_cast<std::uintptr_t>(row_entries) & 15u) == 0u)) {
            const std::uint32_t pairs = total >> 1;
            if (static_cast<std::uint32_t>(tid) < pairs) {
                const uint4 raw = *reinterpret_cast<const uint4*>(row_entries + (static_cast<std::uint32_t>(tid) << 1));
                const std::uint32_t k0 = select::order_key(__uint_as_float(raw.x));
                const std::uint32_t k1 = select::order_key(__uint_as_float(raw.z));
                rkey[0] = k0; rpos[0] = raw.y;
                rkey[1] = k1; rpos[1] = raw.w;
                track(k0); track(k1);
            } else if (static_cast<std::uint32_t>(tid) == pairs && (total & 1u) != 0u) {
                const select::Entry e = row_entries[total - 1u];
                const std::uint32_t k0 = select::order_key(e.score);
                rkey[0] = k0; rpos[0] = e.position;
                track(k0);
            }
            const std::uint32_t pi2 = static_cast<std::uint32_t>(tid) + kThreads;
            if (pi2 < pairs) {
                const uint4 raw = *reinterpret_cast<const uint4*>(row_entries + (pi2 << 1));
                const std::uint32_t k0 = select::order_key(__uint_as_float(raw.x));
                const std::uint32_t k1 = select::order_key(__uint_as_float(raw.z));
                rkey[2] = k0; rpos[2] = raw.y;
                rkey[3] = k1; rpos[3] = raw.w;
                track(k0); track(k1);
            } else if (pi2 == pairs && (total & 1u) != 0u) {
                const select::Entry e = row_entries[total - 1u];
                const std::uint32_t k0 = select::order_key(e.score);
                rkey[2] = k0; rpos[2] = e.position;
                track(k0);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const std::uint32_t idx = static_cast<std::uint32_t>(tid) + static_cast<std::uint32_t>(j) * kThreads;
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
        return select::select_fast256_reg_t<kThreads, 4>(
            rkey, rpos, keep,
            s.key_min, s.key_max_fin, s.key_max_all, s.key_min_gt0, s.cnt_gt0,
            s.fs, nullptr, local_entries, tid, true, s.cnt_eq0);
    }

    // Zero-SMEM-staging register-resident path when total <= kThreads * 8 (8192 @ 1024T, 4096 @ 512T).
    constexpr std::uint32_t kCap8 = static_cast<std::uint32_t>(kThreads) * 8u;
    if (total <= kCap8) {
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
        if (packed_uniform && ((reinterpret_cast<std::uintptr_t>(row_entries) & 15u) == 0u)) {
            const std::uint32_t pairs = total >> 1;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const std::uint32_t pi = static_cast<std::uint32_t>(tid) + static_cast<std::uint32_t>(p) * kThreads;
                if (pi < pairs) {
                    const uint4 raw = *reinterpret_cast<const uint4*>(row_entries + (pi << 1));
                    const std::uint32_t k0 = select::order_key(__uint_as_float(raw.x));
                    const std::uint32_t k1 = select::order_key(__uint_as_float(raw.z));
                    rkey[2 * p] = k0;     rpos[2 * p] = raw.y;
                    rkey[2 * p + 1] = k1; rpos[2 * p + 1] = raw.w;
                    track(k0); track(k1);
                } else if (pi == pairs && (total & 1u) != 0u) {
                    const select::Entry e = row_entries[total - 1u];
                    const std::uint32_t k0 = select::order_key(e.score);
                    rkey[2 * p] = k0; rpos[2 * p] = e.position;
                    track(k0);
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const std::uint32_t idx = static_cast<std::uint32_t>(tid) + static_cast<std::uint32_t>(j) * kThreads;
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
        return select::select_fast256_reg_t<kThreads, 8>(
            rkey, rpos, keep,
            s.key_min, s.key_max_fin, s.key_max_all, s.key_min_gt0, s.cnt_gt0,
            s.fs, nullptr, local_entries, tid, true, s.cnt_eq0);
    }

    if constexpr (HasStage) {
        if (total <= static_cast<std::uint32_t>(kThreads) * 16u) {
            std::uint32_t rkey[16];
#pragma unroll
            for (int j = 0; j < 16; ++j) rkey[j] = 0u;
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
            if (packed_uniform && ((reinterpret_cast<std::uintptr_t>(row_entries) & 15u) == 0u)) {
                const std::uint32_t pairs = total >> 1;
#pragma unroll
                for (int p = 0; p < 8; ++p) {
                    const std::uint32_t pi = static_cast<std::uint32_t>(tid) + static_cast<std::uint32_t>(p) * kThreads;
                    if (pi < pairs) {
                        const uint4 raw = *reinterpret_cast<const uint4*>(row_entries + (pi << 1));
                        const std::uint32_t k0 = select::order_key(__uint_as_float(raw.x));
                        const std::uint32_t k1 = select::order_key(__uint_as_float(raw.z));
                        rkey[2 * p] = k0;
                        rkey[2 * p + 1] = k1;
                        s.stage_pos[static_cast<std::uint32_t>(2 * p) * kThreads + static_cast<std::uint32_t>(tid)] = raw.y;
                        s.stage_pos[static_cast<std::uint32_t>(2 * p + 1) * kThreads + static_cast<std::uint32_t>(tid)] = raw.w;
                        track(k0);
                        track(k1);
                    } else if (pi == pairs && (total & 1u) != 0u) {
                        const select::Entry e = row_entries[total - 1u];
                        const std::uint32_t k0 = select::order_key(e.score);
                        rkey[2 * p] = k0;
                        s.stage_pos[static_cast<std::uint32_t>(2 * p) * kThreads + static_cast<std::uint32_t>(tid)] = e.position;
                        track(k0);
                    }
                }
            } else {
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const std::uint32_t idx = static_cast<std::uint32_t>(tid) + static_cast<std::uint32_t>(j) * kThreads;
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
                        s.stage_pos[idx] = e.position;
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
            return select::select_fast256_rkey_smem_pos_t<kThreads, 16>(
                rkey, s.stage_pos, keep,
                s.key_min, s.key_max_fin, s.key_max_all, s.key_min_gt0, s.cnt_gt0,
                s.fs, nullptr, local_entries, tid, true, s.cnt_eq0);
        }

        // General streaming fallback for total > 16384 (e.g., 1M+ TP4 Layer 20): 100% exact!
        auto locate = [&](std::uint32_t idx) -> const select::Entry* {
            if (packed_uniform) return row_entries + idx;
            std::uint32_t lo_s = 0u;
            std::uint32_t hi_s = static_cast<std::uint32_t>(splits);
            while (hi_s - lo_s > 1u) {
                const std::uint32_t mid = (lo_s + hi_s) >> 1;
                if (s.split_prefix[mid] <= idx) lo_s = mid;
                else hi_s = mid;
            }
            return row_entries + static_cast<std::size_t>(lo_s) * static_cast<std::size_t>(slot_stride) +
                   (idx - s.split_prefix[lo_s]);
        };
        auto key_at = [&](std::uint32_t i) { return select::order_key(locate(i)->score); };
        auto pos_at = [&](std::uint32_t i) { return locate(i)->position; };
        const select::Threshold th =
            select::radix_threshold(total, keep, key_at, pos_at, s.scratch, tid, kThreads, 0);
        if (tid == 0) s.cnt_gt0 = 0u;
        __syncthreads();
        const std::uint32_t padded_t = (total + kThreads - 1u) / kThreads * kThreads;
#pragma unroll 1
        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < padded_t; i += kThreads) {
            bool want = false;
            select::Entry e{0.0f, 0u};
            if (i < total) {
                e = *locate(i);
                want = select::kept(select::order_key(e.score), e.position, th);
            }
            const std::uint32_t mask = __ballot_sync(0xffffffffu, want);
            if (mask) {
                const int leader = __ffs(static_cast<int>(mask)) - 1;
                std::uint32_t base = 0u;
                if (lane == leader) base = atomicAdd(&s.cnt_gt0, static_cast<std::uint32_t>(__popc(mask)));
                base = __shfl_sync(0xffffffffu, base, leader);
                if (want) {
                    const std::uint32_t o = base + __popc(mask & ((1u << lane) - 1u));
                    if (o < keep) local_entries[o] = e;
                }
            }
        }
        __syncthreads();
        return min(s.cnt_gt0, keep);
    }
    return 0u;
}

// Separate __noinline__ bodies so pos (!do_blk) and blk (do_blk) get independent 64-reg
// budgets (ZERO stack spills!) and pos ALWAYS uses SMEM local_buf (ZERO global round-trip!).
template <bool HasStage, int kThreads>
__device__ __forceinline__ void tp_split_merge_pos_body(
    const ExchangeView& view,
    std::int32_t row,
    const select::Entry* pos_split_entries,
    const std::uint32_t* pos_split_counts,
    std::int32_t pos_slot_stride,
    std::int32_t splits,
    std::int32_t* topk_indices_out,
    std::int64_t topk_row_stride,
    std::int32_t* topk_positions_out,
    std::int64_t topk_pos_row_stride,
    std::int32_t* topk_counts_out,
    std::uint8_t* smem_raw,
    int tid,
    std::uint32_t gen) {
    using SharedT = typename std::conditional<
        HasStage,
        MergeShared<kIndexerTpTopK, kIndexerTpMaxCand * kIndexerTpMaxRanks>,
        MergeSharedPos>::type;
    auto& s = *reinterpret_cast<SharedT*>(smem_raw);
    const int tp = view.tp_size;
    const int my_rank = view.rank;
    const std::size_t prcap = static_cast<std::size_t>(view.layout.per_row_cap);
    std::uint8_t* local_base = view.peers[my_rank];
    select::Entry* local_entries = s.local_buf;  // 4 KB SMEM — ZERO global memory round-trip!

    const select::Entry* row_sp_e =
        pos_split_entries + static_cast<std::size_t>(row) * static_cast<std::size_t>(splits) *
                                static_cast<std::size_t>(pos_slot_stride);
    const std::uint32_t* row_sp_c =
        pos_split_counts + static_cast<std::size_t>(row) * static_cast<std::size_t>(splits);

    const select::Entry* src_entries = local_entries;
    const std::uint32_t raw_my_cnt = reduce_splits_to_local<kThreads, HasStage>(
        row_sp_e, row_sp_c, splits, pos_slot_stride,
        static_cast<std::uint32_t>(kIndexerTpTopK), local_entries, src_entries, s, tid);

    if (tid == 0) {
        s.counts[my_rank] =
            ((raw_my_cnt & kBypassFlag) != 0u) ? raw_my_cnt : min(raw_my_cnt, static_cast<std::uint32_t>(kIndexerTpTopK));
    }
    __syncthreads();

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

    broadcast_entries_nvlink<kThreads>(view, my_rank, tp, src_entries, my_cnt, my_rank_byte_off, tid);
    __syncthreads();

    const std::uint64_t flag_word = (static_cast<std::uint64_t>(gen) << 32) | static_cast<std::uint64_t>(my_raw);
    if (tid < tp && tid != my_rank) {
        auto* dst_flag = reinterpret_cast<std::uint64_t*>(view.peers[tid] + flag_row_off) + my_rank;
        st_sys_u64_release(dst_flag, flag_word);
    }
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
    __syncthreads();

    const auto* local_inbox = reinterpret_cast<const select::Entry*>(local_base + inbox_row_off);
    std::int32_t* pos_out = topk_indices_out + static_cast<std::int64_t>(row) * topk_row_stride;
    std::int32_t* packed_pos =
        (topk_positions_out != nullptr)
            ? (topk_positions_out + static_cast<std::int64_t>(row) * topk_pos_row_stride)
            : nullptr;
    std::int32_t* packed_cnt = (topk_counts_out != nullptr) ? (topk_counts_out + row) : nullptr;
    merge_pos_shards_to_out<true, kThreads, true>(
        local_inbox, kIndexerTpTopK, kIndexerTpTopK, src_entries, my_rank,
        tp, pos_out, packed_pos, packed_cnt, s, tid);
}

template <bool HasStage, int kThreads>
__device__ __forceinline__ void tp_split_merge_blk_body(
    const ExchangeView& view,
    std::int32_t row,
    const select::Entry* blk_split_entries,
    const std::uint32_t* blk_split_counts,
    std::int32_t blk_slot_stride,
    std::int32_t splits,
    std::int32_t max_cand_blocks,
    std::int32_t* candidate_blocks_out,
    std::int64_t cand_row_stride,
    std::uint8_t* smem_raw,
    int tid,
    std::uint32_t gen) {
    using BlkSharedT = typename std::conditional<
        HasStage,
        MergeShared<kIndexerTpMaxCand, kIndexerTpMaxCand * kIndexerTpMaxRanks>,
        MergeSharedBlkFast>::type;
    auto& s = *reinterpret_cast<BlkSharedT*>(smem_raw);
    const int tp = view.tp_size;
    const int my_rank = view.rank;
    const std::size_t prcap = static_cast<std::size_t>(view.layout.per_row_cap);
    std::uint8_t* local_base = view.peers[my_rank];
    auto* local_entries = reinterpret_cast<select::Entry*>(local_base + view.layout.local_blk_off) +
                          static_cast<std::size_t>(row) * kIndexerTpMaxCand;
    const std::uint32_t keep = static_cast<std::uint32_t>(max_cand_blocks);

    const select::Entry* row_sp_e =
        blk_split_entries + static_cast<std::size_t>(row) * static_cast<std::size_t>(splits) *
                                static_cast<std::size_t>(blk_slot_stride);
    const std::uint32_t* row_sp_c =
        blk_split_counts + static_cast<std::size_t>(row) * static_cast<std::size_t>(splits);

    const select::Entry* src_entries = local_entries;
    std::uint32_t raw_my_cnt = 0u;
    if (splits == 1 && row_sp_c[0] == kIndexerTpLocalArenaReadyFlag) {
        const auto* local_cnts = reinterpret_cast<const std::uint32_t*>(local_base + view.layout.local_blk_cnt_off);
        raw_my_cnt = local_cnts[row];
    } else {
        raw_my_cnt = reduce_splits_to_local<kThreads, HasStage>(
            row_sp_e, row_sp_c, splits, blk_slot_stride, keep, local_entries, src_entries, s, tid);
    }

    if (tid == 0) {
        s.counts[my_rank] = ((raw_my_cnt & kBypassFlag) != 0u) ? raw_my_cnt : min(raw_my_cnt, keep);
    }
    __syncthreads();

    const std::size_t slot = static_cast<std::size_t>(gen & 1u);
    const std::uint32_t my_raw = s.counts[my_rank];
    const std::uint32_t my_cnt = ((my_raw & kBypassFlag) != 0u) ? 0u : my_raw;
    const std::size_t inbox_row_off =
        view.layout.blk_inbox_off +
        ((slot * prcap + static_cast<std::size_t>(row)) * static_cast<std::size_t>(tp)) *
            kIndexerTpMaxCand * sizeof(select::Entry);
    const std::size_t my_rank_byte_off =
        inbox_row_off + static_cast<std::size_t>(my_rank) * kIndexerTpMaxCand * sizeof(select::Entry);
    const std::size_t flag_row_off =
        view.layout.blk_flags_off +
        ((slot * prcap + static_cast<std::size_t>(row)) * static_cast<std::size_t>(tp)) *
            sizeof(std::uint64_t);

    broadcast_entries_nvlink<kThreads>(view, my_rank, tp, src_entries, my_cnt, my_rank_byte_off, tid);
    __syncthreads();

    const std::uint64_t flag_word = (static_cast<std::uint64_t>(gen) << 32) | static_cast<std::uint64_t>(my_raw);
    if (tid < tp && tid != my_rank) {
        auto* dst_flag = reinterpret_cast<std::uint64_t*>(view.peers[tid] + flag_row_off) + my_rank;
        st_sys_u64_release(dst_flag, flag_word);
    }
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
    __syncthreads();

    const auto* local_inbox = reinterpret_cast<const select::Entry*>(local_base + inbox_row_off);
    std::int32_t* blk_out = candidate_blocks_out + static_cast<std::int64_t>(row) * cand_row_stride;
    merge_shards_to_out<kIndexerTpMaxCand, kIndexerTpMaxCand * kIndexerTpMaxRanks, true, kThreads, true, HasStage>(
        local_inbox, kIndexerTpMaxCand, kIndexerTpMaxCand, src_entries, my_rank,
        tp, keep, blk_out, nullptr, nullptr, s, tid);
}

// FUSED single-kernel Split-Merge + NVLink Broadcast + Global TP Deterministic Merge!
// Zero-global SMEM local staging for !do_blk!
template <bool IsSource, bool HasStage, int kThreads = 1024>
__global__ void __launch_bounds__(kThreads, (IsSource || HasStage || kThreads == 1024) ? 1 : 2)
indexer_tp_split_exchange_merge_kernel(
    ExchangeView view,
    const select::Entry* __restrict__ pos_split_entries,
    const std::uint32_t* __restrict__ pos_split_counts,
    std::int32_t pos_slot_stride,
    const select::Entry* __restrict__ blk_split_entries,
    const std::uint32_t* __restrict__ blk_split_counts,
    std::int32_t blk_slot_stride,
    std::int32_t splits,
    std::int32_t num_rows,
    std::int32_t max_cand_blocks,
    std::int32_t* __restrict__ topk_indices_out,
    std::int64_t topk_row_stride,
    std::int32_t* __restrict__ candidate_blocks_out,
    std::int64_t cand_row_stride,
    std::int32_t* __restrict__ topk_positions_out,
    std::int64_t topk_pos_row_stride,
    std::int32_t* __restrict__ topk_counts_out,
    const std::uint32_t* __restrict__ dyn_splits_ptr) {
    const std::int32_t row = static_cast<std::int32_t>(blockIdx.x);
    if (row >= num_rows) return;
    const bool do_blk = IsSource && (blockIdx.y == 1u);
    const int tid = static_cast<int>(threadIdx.x);
    const std::int32_t eff_splits =
        (dyn_splits_ptr != nullptr) ? max(1, static_cast<std::int32_t>(__ldg(dyn_splits_ptr))) : splits;
    const std::uint32_t total_ctas =
        static_cast<std::uint32_t>(num_rows) * (IsSource ? 2u : 1u);
    const std::uint32_t gen =
        tp_dev::ld_cg_u32(
            reinterpret_cast<const std::uint32_t*>(view.peers[view.rank] + view.layout.grid_gen_off)) +
        1u;
    extern __shared__ __align__(16) std::uint8_t smem_raw[];

    if (!do_blk) {
        tp_split_merge_pos_body<HasStage, kThreads>(
            view, row, pos_split_entries, pos_split_counts, pos_slot_stride, eff_splits,
            topk_indices_out, topk_row_stride, topk_positions_out, topk_pos_row_stride,
            topk_counts_out, smem_raw, tid, gen);
    } else if constexpr (IsSource) {
        tp_split_merge_blk_body<HasStage, kThreads>(
            view, row, blk_split_entries, blk_split_counts, blk_slot_stride, eff_splits,
            max_cand_blocks, candidate_blocks_out, cand_row_stride, smem_raw, tid, gen);
    }
    tp_dev::per_row_exchange_complete_grid<kThreads, -1>(view, gen, total_ctas, tid);
}

// ============================================================================
// High-T (num_rows >= 128) 2-Stage Bulk NVLink Push + High-Occupancy
// Local Merge (ZERO per-row peer spin-waits across multi-wave grids!).
// ============================================================================

__device__ __forceinline__ void bulk_arrive_and_signal_peers(
    const ExchangeView& view,
    std::uint32_t gen,
    std::uint32_t total_ctas,
    int tid) {
    const int tp = view.tp_size;
    const int my_rank = view.rank;
    std::uint8_t* local_base = view.peers[my_rank];
    auto* grid_gen_ptr = reinterpret_cast<std::uint32_t*>(local_base + view.layout.grid_gen_off);
    auto* grid_done_ptr = reinterpret_cast<std::uint32_t*>(local_base + view.layout.grid_done_off);
    const std::size_t slot = static_cast<std::size_t>(gen & 1u);

    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        const std::uint32_t prev = tp_dev::atomic_add_acq_rel_gpu(grid_done_ptr, 1u);
        if (prev == total_ctas - 1u) {
            tp_dev::st_gpu_u32_relaxed(grid_done_ptr, 0u);
            tp_dev::st_gpu_u32_release(grid_gen_ptr, gen);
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

template <bool IsSource, int kThreads>
__global__ void __launch_bounds__(kThreads, (kThreads == 256) ? 6 : 4)
indexer_tp_bulk_push_kernel(ExchangeView view, std::int32_t num_rows, std::int32_t max_cand_blocks) {
    const int tid = static_cast<int>(threadIdx.x);
    const int tp = view.tp_size;
    const int my_rank = view.rank;
    const std::size_t rcap = static_cast<std::size_t>(view.row_cap);
    std::uint8_t* local_base = view.peers[my_rank];

    const std::uint32_t gen =
        tp_dev::ld_cg_u32(reinterpret_cast<const std::uint32_t*>(local_base + view.layout.grid_gen_off)) + 1u;
    const std::size_t slot = static_cast<std::size_t>(gen & 1u);
    const std::uint32_t total_tasks = static_cast<std::uint32_t>(num_rows) * (IsSource ? 2u : 1u);

    for (std::uint32_t task = blockIdx.x; task < total_tasks; task += gridDim.x) {
        const std::int32_t row =
            IsSource ? static_cast<std::int32_t>(task >> 1) : static_cast<std::int32_t>(task);
        const bool do_blk = IsSource && ((task & 1u) != 0u);
        if (!do_blk) {
            const auto* local_cnts =
                reinterpret_cast<const std::uint32_t*>(local_base + view.layout.local_pos_cnt_off);
            const auto* local_entries =
                reinterpret_cast<const select::Entry*>(local_base + view.layout.local_pos_off) +
                static_cast<std::size_t>(row) * kIndexerTpTopK;
            const std::uint32_t raw_c = local_cnts[row];
            const std::uint32_t my_raw =
                ((raw_c & kBypassFlag) != 0u) ? raw_c : min(raw_c, static_cast<std::uint32_t>(kIndexerTpTopK));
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

            broadcast_entries_nvlink<kThreads>(view, my_rank, tp, local_entries, my_cnt, my_rank_byte_off, tid);
            if (tid < tp) {
                auto* dst_cnt = reinterpret_cast<std::uint32_t*>(view.peers[tid] + cnt_row_off) + my_rank;
                if (tid == my_rank) *dst_cnt = my_raw;
                else tp_dev::st_sys_u32_relaxed(dst_cnt, my_raw);
            }
        } else {
            const auto* local_cnts =
                reinterpret_cast<const std::uint32_t*>(local_base + view.layout.local_blk_cnt_off);
            const auto* local_entries =
                reinterpret_cast<const select::Entry*>(local_base + view.layout.local_blk_off) +
                static_cast<std::size_t>(row) * kIndexerTpMaxCand;
            const std::uint32_t keep = static_cast<std::uint32_t>(max_cand_blocks);
            const std::uint32_t raw_c = local_cnts[row];
            const std::uint32_t my_raw = ((raw_c & kBypassFlag) != 0u) ? raw_c : min(raw_c, keep);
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

            broadcast_entries_nvlink<kThreads>(view, my_rank, tp, local_entries, my_cnt, my_rank_byte_off, tid);
            if (tid < tp) {
                auto* dst_cnt = reinterpret_cast<std::uint32_t*>(view.peers[tid] + cnt_row_off) + my_rank;
                if (tid == my_rank) *dst_cnt = my_raw;
                else tp_dev::st_sys_u32_relaxed(dst_cnt, my_raw);
            }
        }
    }
    bulk_arrive_and_signal_peers(view, gen, gridDim.x, tid);
}

template <bool IsSource, bool HasStage, int kThreads>
__global__ void __launch_bounds__(kThreads, (HasStage || kThreads == 1024) ? 1 : 2)
indexer_tp_split_bulk_push_kernel(
    ExchangeView view,
    const select::Entry* __restrict__ pos_split_entries,
    const std::uint32_t* __restrict__ pos_split_counts,
    std::int32_t pos_slot_stride,
    const select::Entry* __restrict__ blk_split_entries,
    const std::uint32_t* __restrict__ blk_split_counts,
    std::int32_t blk_slot_stride,
    std::int32_t splits,
    std::int32_t num_rows,
    std::int32_t max_cand_blocks,
    const std::uint32_t* __restrict__ dyn_splits_ptr) {
    const int tid = static_cast<int>(threadIdx.x);
    const std::int32_t eff_splits =
        (dyn_splits_ptr != nullptr) ? max(1, static_cast<std::int32_t>(__ldg(dyn_splits_ptr))) : splits;
    const int tp = view.tp_size;
    const int my_rank = view.rank;
    const std::size_t rcap = static_cast<std::size_t>(view.row_cap);
    std::uint8_t* local_base = view.peers[my_rank];

    const std::uint32_t gen =
        tp_dev::ld_cg_u32(reinterpret_cast<const std::uint32_t*>(local_base + view.layout.grid_gen_off)) + 1u;
    const std::size_t slot = static_cast<std::size_t>(gen & 1u);
    const std::uint32_t total_tasks = static_cast<std::uint32_t>(num_rows) * (IsSource ? 2u : 1u);

    extern __shared__ __align__(16) std::uint8_t smem_raw[];

    for (std::uint32_t task = blockIdx.x; task < total_tasks; task += gridDim.x) {
        const std::int32_t row =
            IsSource ? static_cast<std::int32_t>(task >> 1) : static_cast<std::int32_t>(task);
        const bool do_blk = IsSource && ((task & 1u) != 0u);

        if (!do_blk) {
            using SharedT = typename std::conditional<
                HasStage,
                MergeShared<kIndexerTpTopK, kIndexerTpMaxCand * kIndexerTpMaxRanks>,
                MergeSharedPos>::type;
            auto& s = *reinterpret_cast<SharedT*>(smem_raw);
            auto* local_dst = reinterpret_cast<select::Entry*>(local_base + view.layout.local_pos_off) +
                              static_cast<std::size_t>(row) * kIndexerTpTopK;
            const select::Entry* row_sp_e =
                pos_split_entries + static_cast<std::size_t>(row) * static_cast<std::size_t>(eff_splits) *
                                        static_cast<std::size_t>(pos_slot_stride);
            const std::uint32_t* row_sp_c =
                pos_split_counts + static_cast<std::size_t>(row) * static_cast<std::size_t>(eff_splits);

            const select::Entry* src_entries = local_dst;
            std::uint32_t raw_my_cnt = 0u;
            if (eff_splits == 1 && row_sp_e == local_dst) {
                raw_my_cnt = row_sp_c[0];
            } else {
                raw_my_cnt = reduce_splits_to_local<kThreads, HasStage>(
                    row_sp_e, row_sp_c, eff_splits, pos_slot_stride,
                    static_cast<std::uint32_t>(kIndexerTpTopK), local_dst, src_entries, s, tid);
                __syncthreads();
            }
            const std::uint32_t my_raw =
                ((raw_my_cnt & kBypassFlag) != 0u) ? raw_my_cnt
                                                   : min(raw_my_cnt, static_cast<std::uint32_t>(kIndexerTpTopK));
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

            if (src_entries != local_dst) {
                const std::uint32_t pairs = my_cnt >> 1;
                for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < pairs; i += kThreads) {
                    *reinterpret_cast<uint4*>(local_dst + (i << 1)) =
                        *reinterpret_cast<const uint4*>(src_entries + (i << 1));
                }
                if ((my_cnt & 1u) != 0u && tid == 0) local_dst[my_cnt - 1u] = src_entries[my_cnt - 1u];
            }
            broadcast_entries_nvlink<kThreads>(view, my_rank, tp, src_entries, my_cnt, my_rank_byte_off, tid);
            if (tid < tp) {
                auto* dst_cnt = reinterpret_cast<std::uint32_t*>(view.peers[tid] + cnt_row_off) + my_rank;
                if (tid == my_rank) *dst_cnt = my_raw;
                else tp_dev::st_sys_u32_relaxed(dst_cnt, my_raw);
            }
        } else if constexpr (IsSource) {
            using BlkSharedT = typename std::conditional<
                HasStage,
                MergeShared<kIndexerTpMaxCand, kIndexerTpMaxCand * kIndexerTpMaxRanks>,
                MergeSharedBlkFast>::type;
            auto& s = *reinterpret_cast<BlkSharedT*>(smem_raw);
            auto* local_dst = reinterpret_cast<select::Entry*>(local_base + view.layout.local_blk_off) +
                              static_cast<std::size_t>(row) * kIndexerTpMaxCand;
            const std::uint32_t keep = static_cast<std::uint32_t>(max_cand_blocks);
            const select::Entry* row_sp_e =
                blk_split_entries + static_cast<std::size_t>(row) * static_cast<std::size_t>(eff_splits) *
                                        static_cast<std::size_t>(blk_slot_stride);
            const std::uint32_t* row_sp_c =
                blk_split_counts + static_cast<std::size_t>(row) * static_cast<std::size_t>(eff_splits);

            const bool local_ready = (eff_splits == 1 && row_sp_c[0] == kIndexerTpLocalArenaReadyFlag);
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

            if (local_ready) {
                const auto* local_cnts =
                    reinterpret_cast<const std::uint32_t*>(local_base + view.layout.local_blk_cnt_off);
                const std::uint32_t raw_my_cnt = local_cnts[row];
                const std::uint32_t my_raw =
                    ((raw_my_cnt & kBypassFlag) != 0u) ? raw_my_cnt : min(raw_my_cnt, keep);
                const std::uint32_t my_cnt = ((my_raw & kBypassFlag) != 0u) ? 0u : my_raw;
                broadcast_entries_nvlink<kThreads>(view, my_rank, tp, local_dst, my_cnt, my_rank_byte_off, tid);
                if (tid < tp) {
                    auto* dst_cnt = reinterpret_cast<std::uint32_t*>(view.peers[tid] + cnt_row_off) + my_rank;
                    if (tid == my_rank) *dst_cnt = my_raw;
                    else tp_dev::st_sys_u32_relaxed(dst_cnt, my_raw);
                }
            } else {
                select::Entry* stage_dst = local_dst;
                if constexpr (!HasStage) {
                    stage_dst = s.local_blk_buf;  // 16 KB SMEM -> ZERO global write+read round-trip!
                }
                const select::Entry* src_entries = stage_dst;
                const std::uint32_t raw_my_cnt = reduce_splits_to_local<kThreads, HasStage>(
                    row_sp_e, row_sp_c, eff_splits, blk_slot_stride, keep, stage_dst, src_entries, s, tid);
                __syncthreads();
                const std::uint32_t my_raw = ((raw_my_cnt & kBypassFlag) != 0u) ? raw_my_cnt : min(raw_my_cnt, keep);
                const std::uint32_t my_cnt = ((my_raw & kBypassFlag) != 0u) ? 0u : my_raw;

                if constexpr (!HasStage) {
                    const std::uint32_t pairs = my_cnt >> 1;
                    const int warp_id = tid >> 5;
                    const int num_peers = tp - 1;
                    const int start_step = 1 + (warp_id % num_peers);
                    for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < pairs; i += kThreads) {
                        const uint4 v = *reinterpret_cast<const uint4*>(src_entries + (i << 1));
                        *reinterpret_cast<uint4*>(local_dst + (i << 1)) = v;
                        int step = start_step;
                        for (int ps = 0; ps < num_peers; ++ps) {
                            const int q = (my_rank + step < tp) ? (my_rank + step) : (my_rank + step - tp);
                            st_sys_u4(view.peers[q] + my_rank_byte_off + static_cast<std::size_t>(i) * 16u, v);
                            step = (step == num_peers) ? 1 : (step + 1);
                        }
                    }
                    if ((my_cnt & 1u) != 0u && tid == 0) {
                        const std::uint64_t tail = *reinterpret_cast<const std::uint64_t*>(src_entries + (my_cnt - 1u));
                        *reinterpret_cast<std::uint64_t*>(local_dst + (my_cnt - 1u)) = tail;
                        for (int step = 1; step < tp; ++step) {
                            const int q = (my_rank + step < tp) ? (my_rank + step) : (my_rank + step - tp);
                            st_sys_u64_relaxed(
                                view.peers[q] + my_rank_byte_off + static_cast<std::size_t>(my_cnt - 1u) * 8u, tail);
                        }
                    }
                } else {
                    if (src_entries != local_dst) {
                        const std::uint32_t pairs = my_cnt >> 1;
                        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < pairs; i += kThreads) {
                            *reinterpret_cast<uint4*>(local_dst + (i << 1)) =
                                *reinterpret_cast<const uint4*>(src_entries + (i << 1));
                        }
                        if ((my_cnt & 1u) != 0u && tid == 0) local_dst[my_cnt - 1u] = src_entries[my_cnt - 1u];
                    }
                    broadcast_entries_nvlink<kThreads>(view, my_rank, tp, src_entries, my_cnt, my_rank_byte_off, tid);
                }
                if (tid < tp) {
                    auto* dst_cnt = reinterpret_cast<std::uint32_t*>(view.peers[tid] + cnt_row_off) + my_rank;
                    if (tid == my_rank) *dst_cnt = my_raw;
                    else tp_dev::st_sys_u32_relaxed(dst_cnt, my_raw);
                }
            }
        }
        __syncthreads();
    }
    bulk_arrive_and_signal_peers(view, gen, gridDim.x, tid);
}

// Stage B1: Spill-free (2 CTAs/SM @ 512T, 64 regs/thread -> ZERO stack spill!) local Pos merge!
__global__ void __launch_bounds__(512, 2)
indexer_tp_bulk_merge_pos_kernel(
    ExchangeView view,
    std::int32_t num_rows,
    std::int32_t* __restrict__ topk_indices_out,
    std::int64_t topk_row_stride,
    std::int32_t* __restrict__ topk_positions_out,
    std::int64_t topk_pos_row_stride,
    std::int32_t* __restrict__ topk_counts_out) {
    const std::int32_t row = static_cast<std::int32_t>(blockIdx.x);
    if (row >= num_rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int tp = view.tp_size;
    const int my_rank = view.rank;
    const std::size_t rcap = static_cast<std::size_t>(view.row_cap);
    std::uint8_t* local_base = view.peers[my_rank];

    extern __shared__ __align__(16) std::uint8_t smem_raw[];
    auto& s = *reinterpret_cast<MergeSharedPos*>(smem_raw);

    const std::uint32_t gen =
        tp_dev::ld_cg_u32(reinterpret_cast<const std::uint32_t*>(local_base + view.layout.grid_gen_off));
    const std::size_t slot = static_cast<std::size_t>(gen & 1u);
    const std::size_t gflag_off =
        view.layout.grid_flags_off + (slot * static_cast<std::size_t>(tp)) * sizeof(std::uint64_t);

    s.fs.hist[tid] = 0u;
    s.fs.hist[tid + 512] = 0u;
    if (tid == 0) {
        s.key_min = 0xffffffffu;
        s.key_max_fin = 0u;
        s.key_max_all = 0u;
        s.key_min_gt0 = 0xffffffffu;
        s.cnt_gt0 = 0u;
        s.cnt_eq0 = 0u;
    }
    if (tid < tp && tid != my_rank) {
        const auto* src_flag = reinterpret_cast<const std::uint64_t*>(local_base + gflag_off) + tid;
        while (static_cast<std::uint32_t>(ld_sys_u64_acquire(src_flag)) != gen) {}
    }
    __syncthreads();

    const std::size_t cnt_row_off =
        view.layout.bulk_pos_cnt_off +
        ((slot * rcap + static_cast<std::size_t>(row)) * static_cast<std::size_t>(tp)) *
            sizeof(std::uint32_t);
    if (tid < tp) {
        const auto* cnt_ptr = reinterpret_cast<const std::uint32_t*>(local_base + cnt_row_off) + tid;
        s.counts[tid] = (tid == my_rank) ? *cnt_ptr : tp_dev::ld_sys_u32_relaxed(cnt_ptr);
    }
    __syncthreads();

    const std::size_t inbox_row_off =
        view.layout.bulk_pos_inbox_off +
        ((slot * rcap + static_cast<std::size_t>(row)) * static_cast<std::size_t>(tp)) *
            kIndexerTpTopK * sizeof(select::Entry);
    const auto* local_inbox = reinterpret_cast<const select::Entry*>(local_base + inbox_row_off);
    const auto* local_entries = reinterpret_cast<const select::Entry*>(local_base + view.layout.local_pos_off) +
                                static_cast<std::size_t>(row) * kIndexerTpTopK;
    std::int32_t* pos_out = topk_indices_out + static_cast<std::int64_t>(row) * topk_row_stride;
    std::int32_t* packed_pos =
        (topk_positions_out != nullptr)
            ? (topk_positions_out + static_cast<std::int64_t>(row) * topk_pos_row_stride)
            : nullptr;
    std::int32_t* packed_cnt = (topk_counts_out != nullptr) ? (topk_counts_out + row) : nullptr;
    merge_pos_shards_to_out<true, 512, true>(
        local_inbox, kIndexerTpTopK, kIndexerTpTopK, local_entries, my_rank,
        tp, pos_out, packed_pos, packed_cnt, s, tid);
}

// Stage B2: Spill-free (1 CTA/SM @ 1024T, 64 regs/thread -> ZERO 88B stack spill!) dedicated Blk merge kernel!
template <bool BlkHasStage>
__global__ void __launch_bounds__(1024, 1)
indexer_tp_bulk_merge_blk_kernel(
    ExchangeView view,
    std::int32_t num_rows,
    std::int32_t max_cand_blocks,
    std::int32_t* __restrict__ candidate_blocks_out,
    std::int64_t cand_row_stride) {
    const std::int32_t row = static_cast<std::int32_t>(blockIdx.x);
    if (row >= num_rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int tp = view.tp_size;
    const int my_rank = view.rank;
    const std::size_t rcap = static_cast<std::size_t>(view.row_cap);
    std::uint8_t* local_base = view.peers[my_rank];

    using BlkSharedT = typename std::conditional<
        BlkHasStage,
        MergeShared<kIndexerTpMaxCand, kIndexerTpMaxCand * kIndexerTpMaxRanks>,
        MergeSharedBlkFast>::type;
    extern __shared__ __align__(16) std::uint8_t smem_raw[];
    auto& s = *reinterpret_cast<BlkSharedT*>(smem_raw);

    const std::uint32_t gen =
        tp_dev::ld_cg_u32(reinterpret_cast<const std::uint32_t*>(local_base + view.layout.grid_gen_off));
    const std::size_t slot = static_cast<std::size_t>(gen & 1u);
    const std::size_t gflag_off =
        view.layout.grid_flags_off + (slot * static_cast<std::size_t>(tp)) * sizeof(std::uint64_t);

    s.fs.hist[tid] = 0u;
    if (tid == 0) {
        s.key_min = 0xffffffffu;
        s.key_max_fin = 0u;
        s.key_max_all = 0u;
        s.key_min_gt0 = 0xffffffffu;
        s.cnt_gt0 = 0u;
        s.cnt_eq0 = 0u;
    }
    if (tid < tp && tid != my_rank) {
        const auto* src_flag = reinterpret_cast<const std::uint64_t*>(local_base + gflag_off) + tid;
        while (static_cast<std::uint32_t>(ld_sys_u64_acquire(src_flag)) != gen) {}
    }
    __syncthreads();

    const std::size_t cnt_row_off =
        view.layout.bulk_blk_cnt_off +
        ((slot * rcap + static_cast<std::size_t>(row)) * static_cast<std::size_t>(tp)) *
            sizeof(std::uint32_t);
    if (tid < tp) {
        const auto* cnt_ptr = reinterpret_cast<const std::uint32_t*>(local_base + cnt_row_off) + tid;
        s.counts[tid] = (tid == my_rank) ? *cnt_ptr : tp_dev::ld_sys_u32_relaxed(cnt_ptr);
    }
    __syncthreads();

    const std::size_t inbox_row_off =
        view.layout.bulk_blk_inbox_off +
        ((slot * rcap + static_cast<std::size_t>(row)) * static_cast<std::size_t>(tp)) *
            kIndexerTpMaxCand * sizeof(select::Entry);
    const auto* local_inbox = reinterpret_cast<const select::Entry*>(local_base + inbox_row_off);
    const auto* local_entries = reinterpret_cast<const select::Entry*>(local_base + view.layout.local_blk_off) +
                                static_cast<std::size_t>(row) * kIndexerTpMaxCand;
    std::int32_t* blk_out = candidate_blocks_out + static_cast<std::int64_t>(row) * cand_row_stride;
    merge_shards_to_out<kIndexerTpMaxCand, kIndexerTpMaxCand * kIndexerTpMaxRanks, true, 1024, true, BlkHasStage>(
        local_inbox, kIndexerTpMaxCand, kIndexerTpMaxCand, local_entries, my_rank,
        tp, static_cast<std::uint32_t>(max_cand_blocks), blk_out, nullptr, nullptr, s, tid);
}

// FUSED Stage B (L20): Single-launch Pos (blockIdx.y==0) + Blk (blockIdx.y==1) local merge!
// Eliminates 1 launch + 1 NVLink acquire barrier + 88B stack spill!
template <bool BlkHasStage>
__global__ void __launch_bounds__(1024, 1)
indexer_tp_bulk_merge_pos_blk_kernel(
    ExchangeView view,
    std::int32_t num_rows,
    std::int32_t max_cand_blocks,
    std::int32_t* __restrict__ topk_indices_out,
    std::int64_t topk_row_stride,
    std::int32_t* __restrict__ candidate_blocks_out,
    std::int64_t cand_row_stride,
    std::int32_t* __restrict__ topk_positions_out,
    std::int64_t topk_pos_row_stride,
    std::int32_t* __restrict__ topk_counts_out) {
    const std::int32_t row = static_cast<std::int32_t>(blockIdx.x);
    if (row >= num_rows) return;
    const bool do_blk = (blockIdx.y == 1u);
    const int tid = static_cast<int>(threadIdx.x);
    const int tp = view.tp_size;
    const int my_rank = view.rank;
    const std::size_t rcap = static_cast<std::size_t>(view.row_cap);
    std::uint8_t* local_base = view.peers[my_rank];

    const std::uint32_t gen =
        tp_dev::ld_cg_u32(reinterpret_cast<const std::uint32_t*>(local_base + view.layout.grid_gen_off));
    const std::size_t slot = static_cast<std::size_t>(gen & 1u);
    const std::size_t gflag_off =
        view.layout.grid_flags_off + (slot * static_cast<std::size_t>(tp)) * sizeof(std::uint64_t);

    extern __shared__ __align__(16) std::uint8_t smem_raw[];

    if (!do_blk) {
        auto& s = *reinterpret_cast<MergeSharedPos*>(smem_raw);
        s.fs.hist[tid] = 0u;
        if (tid == 0) {
            s.key_min = 0xffffffffu;
            s.key_max_fin = 0u;
            s.key_max_all = 0u;
            s.key_min_gt0 = 0xffffffffu;
            s.cnt_gt0 = 0u;
            s.cnt_eq0 = 0u;
        }
        if (tid < tp && tid != my_rank) {
            const auto* src_flag = reinterpret_cast<const std::uint64_t*>(local_base + gflag_off) + tid;
            while (static_cast<std::uint32_t>(ld_sys_u64_acquire(src_flag)) != gen) {}
        }
        __syncthreads();

        const std::size_t cnt_row_off =
            view.layout.bulk_pos_cnt_off +
            ((slot * rcap + static_cast<std::size_t>(row)) * static_cast<std::size_t>(tp)) *
                sizeof(std::uint32_t);
        if (tid < tp) {
            const auto* cnt_ptr = reinterpret_cast<const std::uint32_t*>(local_base + cnt_row_off) + tid;
            s.counts[tid] = (tid == my_rank) ? *cnt_ptr : tp_dev::ld_sys_u32_relaxed(cnt_ptr);
        }
        __syncthreads();

        const std::size_t inbox_row_off =
            view.layout.bulk_pos_inbox_off +
            ((slot * rcap + static_cast<std::size_t>(row)) * static_cast<std::size_t>(tp)) *
                kIndexerTpTopK * sizeof(select::Entry);
        const auto* local_inbox = reinterpret_cast<const select::Entry*>(local_base + inbox_row_off);
        const auto* local_entries = reinterpret_cast<const select::Entry*>(local_base + view.layout.local_pos_off) +
                                    static_cast<std::size_t>(row) * kIndexerTpTopK;
        std::int32_t* pos_out = topk_indices_out + static_cast<std::int64_t>(row) * topk_row_stride;
        std::int32_t* packed_pos =
            (topk_positions_out != nullptr)
                ? (topk_positions_out + static_cast<std::int64_t>(row) * topk_pos_row_stride)
                : nullptr;
        std::int32_t* packed_cnt = (topk_counts_out != nullptr) ? (topk_counts_out + row) : nullptr;
        merge_pos_shards_to_out<true, 1024, true>(
            local_inbox, kIndexerTpTopK, kIndexerTpTopK, local_entries, my_rank,
            tp, pos_out, packed_pos, packed_cnt, s, tid);
    } else {
        using BlkSharedT = typename std::conditional<
            BlkHasStage,
            MergeShared<kIndexerTpMaxCand, kIndexerTpMaxCand * kIndexerTpMaxRanks>,
            MergeSharedBlkFast>::type;
        auto& s = *reinterpret_cast<BlkSharedT*>(smem_raw);
        s.fs.hist[tid] = 0u;
        if (tid == 0) {
            s.key_min = 0xffffffffu;
            s.key_max_fin = 0u;
            s.key_max_all = 0u;
            s.key_min_gt0 = 0xffffffffu;
            s.cnt_gt0 = 0u;
            s.cnt_eq0 = 0u;
        }
        if (tid < tp && tid != my_rank) {
            const auto* src_flag = reinterpret_cast<const std::uint64_t*>(local_base + gflag_off) + tid;
            while (static_cast<std::uint32_t>(ld_sys_u64_acquire(src_flag)) != gen) {}
        }
        __syncthreads();

        const std::size_t cnt_row_off =
            view.layout.bulk_blk_cnt_off +
            ((slot * rcap + static_cast<std::size_t>(row)) * static_cast<std::size_t>(tp)) *
                sizeof(std::uint32_t);
        if (tid < tp) {
            const auto* cnt_ptr = reinterpret_cast<const std::uint32_t*>(local_base + cnt_row_off) + tid;
            s.counts[tid] = (tid == my_rank) ? *cnt_ptr : tp_dev::ld_sys_u32_relaxed(cnt_ptr);
        }
        __syncthreads();

        const std::size_t inbox_row_off =
            view.layout.bulk_blk_inbox_off +
            ((slot * rcap + static_cast<std::size_t>(row)) * static_cast<std::size_t>(tp)) *
                kIndexerTpMaxCand * sizeof(select::Entry);
        const auto* local_inbox = reinterpret_cast<const select::Entry*>(local_base + inbox_row_off);
        const auto* local_entries = reinterpret_cast<const select::Entry*>(local_base + view.layout.local_blk_off) +
                                    static_cast<std::size_t>(row) * kIndexerTpMaxCand;
        std::int32_t* blk_out = candidate_blocks_out + static_cast<std::int64_t>(row) * cand_row_stride;
        merge_shards_to_out<kIndexerTpMaxCand, kIndexerTpMaxCand * kIndexerTpMaxRanks, true, 1024, true, BlkHasStage>(
            local_inbox, kIndexerTpMaxCand, kIndexerTpMaxCand, local_entries, my_rank,
            tp, static_cast<std::uint32_t>(max_cand_blocks), blk_out, nullptr, nullptr, s, tid);
    }
}

template <bool IsSource, int kThreads>
__global__ void __launch_bounds__(kThreads, (IsSource || kThreads == 1024) ? 1 : 2)
indexer_merge_gathered_kernel(
    const select::Entry* __restrict__ gathered_pos,
    const std::uint32_t* __restrict__ gathered_pos_cnt,
    std::int32_t pos_stride,
    const select::Entry* __restrict__ gathered_blk,
    const std::uint32_t* __restrict__ gathered_blk_cnt,
    std::int32_t blk_stride,
    std::int32_t tp_size,
    std::int32_t num_rows,
    std::int32_t max_cand_blocks,
    std::int32_t* __restrict__ topk_indices_out,
    std::int64_t topk_row_stride,
    std::int32_t* __restrict__ candidate_blocks_out,
    std::int64_t cand_row_stride,
    std::int32_t* __restrict__ topk_positions_out,
    std::int64_t topk_pos_row_stride,
    std::int32_t* __restrict__ topk_counts_out) {
    const std::int32_t row = static_cast<std::int32_t>(blockIdx.x);
    if (row >= num_rows) return;
    const bool do_blk = IsSource && (blockIdx.y == 1u);
    const int tid = static_cast<int>(threadIdx.x);
    extern __shared__ __align__(16) std::uint8_t smem_raw[];

    if (!do_blk) {
        auto& s = *reinterpret_cast<MergeSharedPos*>(smem_raw);
        if (tid < tp_size) {
            const std::uint32_t raw_c = gathered_pos_cnt[tid * num_rows + row];
            s.counts[tid] = ((raw_c & kBypassFlag) != 0u) ? raw_c : min(raw_c, static_cast<std::uint32_t>(pos_stride));
        }
        __syncthreads();
        std::int32_t* pos_out = topk_indices_out + static_cast<std::int64_t>(row) * topk_row_stride;
        std::int32_t* packed_pos =
            (topk_positions_out != nullptr)
                ? (topk_positions_out + static_cast<std::int64_t>(row) * topk_pos_row_stride)
                : nullptr;
        std::int32_t* packed_cnt = (topk_counts_out != nullptr) ? (topk_counts_out + row) : nullptr;
        const select::Entry* row_base = gathered_pos + static_cast<std::size_t>(row) * static_cast<std::size_t>(pos_stride);
        const std::size_t rank_stride = static_cast<std::size_t>(num_rows) * static_cast<std::size_t>(pos_stride);
        merge_pos_shards_to_out<false, kThreads>(
            row_base, rank_stride, static_cast<std::uint32_t>(pos_stride), nullptr, -1,
            tp_size, pos_out, packed_pos, packed_cnt, s, tid);
    } else {
        auto& s = *reinterpret_cast<MergeShared<kIndexerTpMaxCand, kIndexerTpMaxCand * kIndexerTpMaxRanks>*>(smem_raw);
        const std::uint32_t keep = static_cast<std::uint32_t>(max_cand_blocks);
        if (tid < tp_size) {
            const std::uint32_t raw_c = gathered_blk_cnt[tid * num_rows + row];
            s.counts[tid] = ((raw_c & kBypassFlag) != 0u) ? raw_c : min(raw_c, static_cast<std::uint32_t>(blk_stride));
        }
        __syncthreads();
        std::int32_t* blk_out = candidate_blocks_out + static_cast<std::int64_t>(row) * cand_row_stride;
        const select::Entry* row_base = gathered_blk + static_cast<std::size_t>(row) * static_cast<std::size_t>(blk_stride);
        const std::size_t rank_stride = static_cast<std::size_t>(num_rows) * static_cast<std::size_t>(blk_stride);
        merge_shards_to_out<kIndexerTpMaxCand, kIndexerTpMaxCand * kIndexerTpMaxRanks, false, kThreads, false, true>(
            row_base, rank_stride, static_cast<std::uint32_t>(blk_stride), nullptr, -1,
            tp_size, keep, blk_out, nullptr, nullptr, s, tid);
    }
}

template <typename KernelFn>
cudaError_t ensure_tp_smem(KernelFn fn, std::size_t smem_bytes, cudaStream_t stream) {
    if (smem_bytes <= 48u * 1024u) return cudaSuccess;
    int dev = 0;
    cudaError_t err = cudaGetDevice(&dev);
    if (err != cudaSuccess) return err;
    static std::mutex mu;
    static std::unordered_map<std::uintptr_t, std::size_t> configured;
    const std::uintptr_t key =
        reinterpret_cast<std::uintptr_t>(fn) ^ (static_cast<std::uintptr_t>(dev) * 0x9e3779b97f4a7c15ull);
    {
        std::lock_guard<std::mutex> lock(mu);
        auto it = configured.find(key);
        if (it != configured.end() && it->second >= smem_bytes) return cudaSuccess;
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
        configured[key] = smem_bytes;
    }
    return cudaSuccess;
}

void prepare_all_tp_smem_attrs(cudaStream_t stream) {
    constexpr std::size_t kSmemSrc =
        sizeof(MergeShared<kIndexerTpMaxCand, kIndexerTpMaxCand * kIndexerTpMaxRanks>) + 64u;
    constexpr std::size_t kSmemPosStage =
        sizeof(MergeShared<kIndexerTpTopK, kIndexerTpMaxCand * kIndexerTpMaxRanks>) + 64u;
    (void)ensure_tp_smem(indexer_tp_exchange_merge_kernel<true, kMergeThreadsSrc, true>, kSmemSrc, stream);
    (void)ensure_tp_smem(indexer_merge_gathered_kernel<true, kMergeThreadsSrc>, kSmemSrc, stream);
    (void)ensure_tp_smem(indexer_tp_split_exchange_merge_kernel<true, true, 1024>, kSmemSrc, stream);
    (void)ensure_tp_smem(indexer_tp_split_exchange_merge_kernel<false, true, 1024>, kSmemPosStage, stream);
    (void)ensure_tp_smem(indexer_tp_split_bulk_push_kernel<true, true, 1024>, kSmemSrc, stream);
    (void)ensure_tp_smem(indexer_tp_split_bulk_push_kernel<false, true, 1024>, kSmemPosStage, stream);
    (void)ensure_tp_smem(indexer_tp_bulk_merge_blk_kernel<true>, kSmemSrc, stream);
    (void)ensure_tp_smem(indexer_tp_bulk_merge_pos_blk_kernel<true>, kSmemSrc, stream);
}

}  // namespace

std::size_t indexer_tp_blob_bytes() {
    return sizeof(ExchangeBlob);
}

std::int64_t indexer_tp_create(int rank, int tp_size, int row_capacity, std::string& error_out) {
    if (tp_size < 2 || tp_size > kIndexerTpMaxRanks || rank < 0 || rank >= tp_size || row_capacity <= 0) {
        error_out = "invalid rank/tp_size/row_capacity for indexer_tp_create";
        return -1;
    }
    int dev = -1;
    cudaError_t err = cudaGetDevice(&dev);
    if (err != cudaSuccess) {
        error_out = std::string("cudaGetDevice failed: ") + cudaGetErrorString(err);
        return -1;
    }

    auto ch = std::make_unique<ExchangeChannel>();
    ch->rank = rank;
    ch->tp_size = tp_size;
    ch->row_cap = row_capacity;
    ch->device = dev;
    ch->layout = compute_arena_layout(tp_size, row_capacity);

    constexpr std::size_t kAlign2M = 2u * 1024u * 1024u;
    const std::size_t alloc_bytes = ((ch->layout.total_bytes + kAlign2M - 1u) / kAlign2M) * kAlign2M;
    err = cudaMalloc(&ch->local_arena, alloc_bytes);
    if (err != cudaSuccess) {
        error_out = std::string("cudaMalloc arena failed: ") + cudaGetErrorString(err);
        return -1;
    }
    err = cudaMemset(ch->local_arena, 0, ch->layout.total_bytes);
    if (err != cudaSuccess) {
        cudaFree(ch->local_arena);
        error_out = std::string("cudaMemset arena failed: ") + cudaGetErrorString(err);
        return -1;
    }
    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        cudaFree(ch->local_arena);
        error_out = std::string("cudaDeviceSynchronize failed: ") + cudaGetErrorString(err);
        return -1;
    }
    ch->peers[rank] = ch->local_arena;
    prepare_all_tp_smem_attrs(nullptr);

    std::lock_guard<std::mutex> lock(g_registry_mu);
    const std::int64_t handle = g_next_handle++;
    g_channels.emplace(handle, std::move(ch));
    return handle;
}

bool indexer_tp_export_blob(std::int64_t handle, std::uint8_t* blob_out, std::string& error_out) {
    ExchangeChannel* ch = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_registry_mu);
        auto it = g_channels.find(handle);
        if (it == g_channels.end()) {
            error_out = "invalid indexer_tp handle";
            return false;
        }
        ch = it->second.get();
    }

    ExchangeBlob blob{};
    blob.magic = kBlobMagic;
    blob.rank = ch->rank;
    blob.tp_size = ch->tp_size;
    blob.row_cap = ch->row_cap;
    blob.device = ch->device;
    blob.total_bytes = ch->layout.total_bytes;

    struct stat ns{};
    if (stat("/proc/self/ns/pid", &ns) != 0) {
        error_out = "stat(/proc/self/ns/pid) failed";
        return false;
    }
    blob.pid = static_cast<std::uint64_t>(getpid());
    blob.pid_ns = static_cast<std::uint64_t>(ns.st_ino);
    blob.address = reinterpret_cast<std::uintptr_t>(ch->local_arena);

    int prev_dev = -1;
    cudaGetDevice(&prev_dev);
    if (prev_dev != ch->device) cudaSetDevice(ch->device);

    CUdeviceptr base = 0;
    std::size_t range_bytes = 0;
    const CUresult cr = cuMemGetAddressRange(&base, &range_bytes, blob.address);
    if (cr != CUDA_SUCCESS) {
        if (prev_dev != ch->device) cudaSetDevice(prev_dev);
        error_out = "cuMemGetAddressRange failed";
        return false;
    }
    blob.offset = blob.address - base;
    const cudaError_t ipc_err = cudaIpcGetMemHandle(&blob.ipc_handle, reinterpret_cast<void*>(base));
    if (ipc_err != cudaSuccess) {
        cudaGetLastError();
        blob.ipc_ok = 0;
    } else {
        blob.ipc_ok = 1;
    }
    if (prev_dev != ch->device) cudaSetDevice(prev_dev);

    std::memcpy(blob_out, &blob, sizeof(blob));
    return true;
}

bool indexer_tp_import_blobs(std::int64_t handle,
                             const std::uint8_t* all_blobs,
                             std::size_t total_bytes,
                             std::string& error_out) {
    ExchangeChannel* ch = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_registry_mu);
        auto it = g_channels.find(handle);
        if (it == g_channels.end()) {
            error_out = "invalid indexer_tp handle";
            return false;
        }
        ch = it->second.get();
    }

    const std::size_t expected = static_cast<std::size_t>(ch->tp_size) * sizeof(ExchangeBlob);
    if (total_bytes != expected) {
        error_out = "blob buffer size mismatch";
        return false;
    }

    ExchangeBlob blobs[kIndexerTpMaxRanks]{};
    std::memcpy(blobs, all_blobs, expected);

    bool in_proc = true;
    for (int q = 0; q < ch->tp_size; ++q) {
        if (blobs[q].magic != kBlobMagic || blobs[q].rank != q ||
            blobs[q].tp_size != ch->tp_size || blobs[q].row_cap != ch->row_cap ||
            blobs[q].total_bytes != ch->layout.total_bytes) {
            error_out = "incompatible peer blob at rank " + std::to_string(q);
            return false;
        }
        if (q > 0) {
            in_proc = in_proc && (blobs[q].pid == blobs[0].pid && blobs[q].pid_ns == blobs[0].pid_ns);
        }
    }

    int prev_dev = -1;
    cudaGetDevice(&prev_dev);
    if (prev_dev != ch->device) cudaSetDevice(ch->device);

    ch->in_process = in_proc;
    ch->peers[ch->rank] = ch->local_arena;
    for (int q = 0; q < ch->tp_size; ++q) {
        if (q == ch->rank) continue;
        if (in_proc) {
            int can_access = 0;
            cudaDeviceCanAccessPeer(&can_access, ch->device, blobs[q].device);
            if (!can_access) {
                if (prev_dev != ch->device) cudaSetDevice(prev_dev);
                error_out = "NVLink/P2P not available between devices";
                return false;
            }
            cudaError_t pe = cudaDeviceEnablePeerAccess(blobs[q].device, 0);
            if (pe != cudaSuccess && pe != cudaErrorPeerAccessAlreadyEnabled) {
                if (prev_dev != ch->device) cudaSetDevice(prev_dev);
                error_out = std::string("cudaDeviceEnablePeerAccess failed: ") + cudaGetErrorString(pe);
                return false;
            }
            if (pe == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
            ch->peers[q] = reinterpret_cast<std::uint8_t*>(blobs[q].address);
        } else {
            if (!blobs[q].ipc_ok) {
                if (prev_dev != ch->device) cudaSetDevice(prev_dev);
                error_out = "peer IPC handle not valid at rank " + std::to_string(q);
                return false;
            }
            void* base_ptr = nullptr;
            const cudaError_t oe =
                cudaIpcOpenMemHandle(&base_ptr, blobs[q].ipc_handle, cudaIpcMemLazyEnablePeerAccess);
            if (oe != cudaSuccess) {
                if (prev_dev != ch->device) cudaSetDevice(prev_dev);
                error_out = std::string("cudaIpcOpenMemHandle failed: ") + cudaGetErrorString(oe);
                return false;
            }
            ch->ipc_bases[q] = base_ptr;
            ch->peers[q] = static_cast<std::uint8_t*>(base_ptr) + blobs[q].offset;
        }
    }
    if (prev_dev != ch->device) cudaSetDevice(prev_dev);

    ch->ready = true;
    return true;
}

void indexer_tp_close(std::int64_t handle) {
    std::unique_ptr<ExchangeChannel> ch;
    {
        std::lock_guard<std::mutex> lock(g_registry_mu);
        auto it = g_channels.find(handle);
        if (it == g_channels.end()) return;
        ch = std::move(it->second);
        g_channels.erase(it);
    }
    if (!ch) return;
    int prev_dev = -1;
    cudaGetDevice(&prev_dev);
    if (ch->device >= 0 && prev_dev != ch->device) cudaSetDevice(ch->device);
    if (!ch->in_process) {
        for (int q = 0; q < ch->tp_size; ++q) {
            if (ch->ipc_bases[q] != nullptr) {
                cudaIpcCloseMemHandle(ch->ipc_bases[q]);
                ch->ipc_bases[q] = nullptr;
            }
        }
    }
    if (ch->local_arena != nullptr) {
        cudaFree(ch->local_arena);
        ch->local_arena = nullptr;
    }
    if (ch->device >= 0 && prev_dev != ch->device) cudaSetDevice(prev_dev);
}

bool indexer_tp_get_local_ptrs(std::int64_t handle, IndexerTpArenaPointers& out) {
    std::lock_guard<std::mutex> lock(g_registry_mu);
    auto it = g_channels.find(handle);
    if (it == g_channels.end() || !it->second->ready) return false;
    const ExchangeChannel& ch = *it->second;
    out.local_pos_entries = reinterpret_cast<select::Entry*>(ch.local_arena + ch.layout.local_pos_off);
    out.local_pos_counts = reinterpret_cast<std::uint32_t*>(ch.local_arena + ch.layout.local_pos_cnt_off);
    out.local_blk_entries = reinterpret_cast<select::Entry*>(ch.local_arena + ch.layout.local_blk_off);
    out.local_blk_counts = reinterpret_cast<std::uint32_t*>(ch.local_arena + ch.layout.local_blk_cnt_off);
    out.rank = ch.rank;
    out.tp_size = ch.tp_size;
    out.row_capacity = ch.row_cap;
    return true;
}

namespace tp_dev {
bool get_exchange_view(std::int64_t handle, std::int32_t num_rows, ExchangeView& out) {
    std::lock_guard<std::mutex> lock(g_registry_mu);
    auto it = g_channels.find(handle);
    if (it == g_channels.end() || !it->second->ready) return false;
    const ExchangeChannel& ch = *it->second;
    if (num_rows > ch.row_cap) return false;
    out.layout = ch.layout;
    out.rank = ch.rank;
    out.tp_size = ch.tp_size;
    out.row_cap = ch.row_cap;
    for (int q = 0; q < ch.tp_size; ++q) out.peers[q] = ch.peers[q];
    return true;
}
}  // namespace tp_dev

cudaError_t launch_indexer_tp_exchange_merge(std::int64_t handle,
                                             std::int32_t num_rows,
                                             bool is_source,
                                             std::int32_t max_cand_blocks,
                                             std::int32_t* topk_indices_out,
                                             std::int64_t topk_row_stride,
                                             std::int32_t* candidate_blocks_out,
                                             std::int64_t cand_row_stride,
                                             std::int32_t* topk_positions_out,
                                             std::int64_t topk_pos_row_stride,
                                             std::int32_t* topk_counts_out,
                                             cudaStream_t stream) {
    if (num_rows <= 0) return cudaSuccess;
    ExchangeView view{};
    {
        std::lock_guard<std::mutex> lock(g_registry_mu);
        auto it = g_channels.find(handle);
        if (it == g_channels.end() || !it->second->ready) return cudaErrorInvalidValue;
        const ExchangeChannel& ch = *it->second;
        if (num_rows > ch.row_cap) return cudaErrorInvalidValue;
        view.layout = ch.layout;
        view.rank = ch.rank;
        view.tp_size = ch.tp_size;
        view.row_cap = ch.row_cap;
        for (int q = 0; q < ch.tp_size; ++q) view.peers[q] = ch.peers[q];
    }

    // For multi-wave high-T (num_rows > eff_per_row_cap), separate persistent line-rate Bulk NVLink Push
    // (1 __threadfence_system() per persistent CTA + 1 grid-wide release flag!) from High-Occupancy Local Merge.
    // When is_source=true, per-row exchange launches dim3(num_rows, 2) CTAs so cap at per_row_cap/2 for co-residency.
    const int eff_per_row_cap = is_source ? (view.layout.per_row_cap / 2) : view.layout.per_row_cap;
    if (num_rows > eff_per_row_cap) {
        if (is_source) {
            const unsigned total_tasks = static_cast<unsigned>(num_rows) * 2u;
            const unsigned push_ctas = std::min<unsigned>(total_tasks, 528u);
            indexer_tp_bulk_push_kernel<true, 512>
                <<<dim3(push_ctas), dim3(512), 0, stream>>>(
                    view, num_rows, max_cand_blocks);
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            return launch_indexer_tp_bulk_merge_pos_blk(
                handle, num_rows, max_cand_blocks,
                topk_indices_out, topk_row_stride,
                candidate_blocks_out, cand_row_stride,
                topk_positions_out, topk_pos_row_stride, topk_counts_out, stream);
        }
        const unsigned push_ctas = std::min<unsigned>(static_cast<unsigned>(num_rows), 792u);
        indexer_tp_bulk_push_kernel<false, 256>
            <<<dim3(push_ctas), dim3(256), 0, stream>>>(view, num_rows, 0);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return err;
        constexpr std::size_t kSmemPos = sizeof(MergeSharedPos) + 64u;
        indexer_tp_bulk_merge_pos_kernel<<<dim3(static_cast<unsigned>(num_rows)), dim3(512), kSmemPos, stream>>>(
            view, num_rows, topk_indices_out, topk_row_stride,
            topk_positions_out, topk_pos_row_stride, topk_counts_out);
        return cudaGetLastError();
    }

    if (is_source) {
        if (view.tp_size <= 4) {
            constexpr std::size_t kSmem = sizeof(MergeSharedBlkFast) + 64u;
            indexer_tp_exchange_merge_kernel<true, kMergeThreadsSrc, false>
                <<<dim3(static_cast<unsigned>(num_rows), 2u), dim3(kMergeThreadsSrc), kSmem, stream>>>(
                    view, num_rows, max_cand_blocks,
                    topk_indices_out, topk_row_stride,
                    candidate_blocks_out, cand_row_stride,
                    topk_positions_out, topk_pos_row_stride, topk_counts_out);
        } else {
            constexpr std::size_t kSmem =
                sizeof(MergeShared<kIndexerTpMaxCand, kIndexerTpMaxCand * kIndexerTpMaxRanks>) + 64u;
            cudaError_t err = ensure_tp_smem(indexer_tp_exchange_merge_kernel<true, kMergeThreadsSrc, true>, kSmem, stream);
            if (err != cudaSuccess) return err;
            indexer_tp_exchange_merge_kernel<true, kMergeThreadsSrc, true>
                <<<dim3(static_cast<unsigned>(num_rows), 2u), dim3(kMergeThreadsSrc), kSmem, stream>>>(
                    view, num_rows, max_cand_blocks,
                    topk_indices_out, topk_row_stride,
                    candidate_blocks_out, cand_row_stride,
                    topk_positions_out, topk_pos_row_stride, topk_counts_out);
        }
    } else {
        constexpr std::size_t kSmem = sizeof(MergeSharedPos) + 64u;
        if (num_rows <= 16) {
            indexer_tp_exchange_merge_kernel<false, kMergeThreadsPosSmallT, false>
                <<<dim3(static_cast<unsigned>(num_rows), 1u), dim3(kMergeThreadsPosSmallT), kSmem, stream>>>(
                    view, num_rows, 0,
                    topk_indices_out, topk_row_stride,
                    nullptr, 0,
                    topk_positions_out, topk_pos_row_stride, topk_counts_out);
        } else {
            indexer_tp_exchange_merge_kernel<false, kMergeThreadsPosLargeT, false>
                <<<dim3(static_cast<unsigned>(num_rows), 1u), dim3(kMergeThreadsPosLargeT), kSmem, stream>>>(
                    view, num_rows, 0,
                    topk_indices_out, topk_row_stride,
                    nullptr, 0,
                    topk_positions_out, topk_pos_row_stride, topk_counts_out);
        }
    }
    return cudaGetLastError();
}

cudaError_t launch_indexer_tp_split_exchange_merge(std::int64_t handle,
                                                   const void* pos_split_entries_void,
                                                   const std::uint32_t* pos_split_counts,
                                                   std::int32_t pos_slot_stride,
                                                   const void* blk_split_entries_void,
                                                   const std::uint32_t* blk_split_counts,
                                                   std::int32_t blk_slot_stride,
                                                   std::int32_t splits,
                                                   std::int32_t num_rows,
                                                   bool is_source,
                                                   std::int32_t max_cand_blocks,
                                                   std::int32_t* topk_indices_out,
                                                   std::int64_t topk_row_stride,
                                                   std::int32_t* candidate_blocks_out,
                                                   std::int64_t cand_row_stride,
                                                   std::int32_t* topk_positions_out,
                                                   std::int64_t topk_pos_row_stride,
                                                   std::int32_t* topk_counts_out,
                                                   cudaStream_t stream,
                                                   const std::uint32_t* dyn_splits_ptr,
                                                   std::int32_t max_blk_total_override) {
    if (num_rows <= 0) return cudaSuccess;
    if (splits <= 0 || splits > 64) return cudaErrorInvalidValue;
    ExchangeView view{};
    {
        std::lock_guard<std::mutex> lock(g_registry_mu);
        auto it = g_channels.find(handle);
        if (it == g_channels.end() || !it->second->ready) return cudaErrorInvalidValue;
        const ExchangeChannel& ch = *it->second;
        if (num_rows > ch.row_cap) return cudaErrorInvalidValue;
        view.layout = ch.layout;
        view.rank = ch.rank;
        view.tp_size = ch.tp_size;
        view.row_cap = ch.row_cap;
        for (int q = 0; q < ch.tp_size; ++q) view.peers[q] = ch.peers[q];
    }

    const auto* pos_e = static_cast<const select::Entry*>(pos_split_entries_void);
    const auto* blk_e = static_cast<const select::Entry*>(blk_split_entries_void);
    const std::int64_t pos_tot = static_cast<std::int64_t>(splits) * static_cast<std::int64_t>(pos_slot_stride);
    std::int64_t blk_tot =
        is_source ? (static_cast<std::int64_t>(splits) * static_cast<std::int64_t>(blk_slot_stride)) : 0;
    if (max_blk_total_override > 0 && static_cast<std::int64_t>(max_blk_total_override) < blk_tot) {
        blk_tot = static_cast<std::int64_t>(max_blk_total_override);
    }

    // High-T (num_rows > eff_per_row_cap) Persistent Bulk Split-Reduce + NVLink Push + High-Occupancy Merge.
    // When is_source=true, per-row split exchange launches dim3(num_rows, 2) CTAs so cap at per_row_cap/2 for co-residency.
    const int eff_per_row_cap = is_source ? (view.layout.per_row_cap / 2) : view.layout.per_row_cap;
    if (num_rows > eff_per_row_cap) {
        const int tbo_comm = keel_deepseek_v41::get_tbo_comm_ctas();
        const int comm_sms = (tbo_comm > 0) ? ((tbo_comm + 1) / 2 + 4) : 0;
        const int tbo_res = std::max(keel_deepseek_v41::get_tbo_reserve_sms(), comm_sms);
        const unsigned max_sms_1x = (tbo_res > 0 && tbo_res < 116) ? static_cast<unsigned>(132 - tbo_res) : 132u;
        const unsigned max_sms_2x = max_sms_1x * 2u;
        if (is_source) {
            const unsigned total_tasks = static_cast<unsigned>(num_rows) * 2u;
            if (pos_tot <= 4096 && blk_tot <= 4096) {
                constexpr std::size_t kSmem = sizeof(MergeSharedBlkFast) + 64u;
                const unsigned push_ctas = std::min<unsigned>(total_tasks, max_sms_2x);
                indexer_tp_split_bulk_push_kernel<true, false, 512>
                    <<<dim3(push_ctas), dim3(512), kSmem, stream>>>(
                        view, pos_e, pos_split_counts, pos_slot_stride,
                        blk_e, blk_split_counts, blk_slot_stride, splits, num_rows, max_cand_blocks,
                        dyn_splits_ptr);
            } else if (pos_tot <= 8192 && blk_tot <= 8192) {
                constexpr std::size_t kSmem = sizeof(MergeSharedBlkFast) + 64u;
                const unsigned push_ctas = std::min<unsigned>(total_tasks, max_sms_1x);
                indexer_tp_split_bulk_push_kernel<true, false, 1024>
                    <<<dim3(push_ctas), dim3(1024), kSmem, stream>>>(
                        view, pos_e, pos_split_counts, pos_slot_stride,
                        blk_e, blk_split_counts, blk_slot_stride, splits, num_rows, max_cand_blocks,
                        dyn_splits_ptr);
            } else {
                constexpr std::size_t kSmem =
                    sizeof(MergeShared<kIndexerTpMaxCand, kIndexerTpMaxCand * kIndexerTpMaxRanks>) + 64u;
                cudaError_t err = ensure_tp_smem(indexer_tp_split_bulk_push_kernel<true, true, 1024>, kSmem, stream);
                if (err != cudaSuccess) return err;
                const unsigned push_ctas = std::min<unsigned>(total_tasks, max_sms_1x);
                indexer_tp_split_bulk_push_kernel<true, true, 1024>
                    <<<dim3(push_ctas), dim3(1024), kSmem, stream>>>(
                        view, pos_e, pos_split_counts, pos_slot_stride,
                        blk_e, blk_split_counts, blk_slot_stride, splits, num_rows, max_cand_blocks,
                        dyn_splits_ptr);
            }
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            return launch_indexer_tp_bulk_merge_pos_blk(
                handle, num_rows, max_cand_blocks,
                topk_indices_out, topk_row_stride,
                candidate_blocks_out, cand_row_stride,
                topk_positions_out, topk_pos_row_stride, topk_counts_out, stream);
        }
        const unsigned total_tasks = static_cast<unsigned>(num_rows);
        if (pos_tot <= 4096) {
            constexpr std::size_t kSmem = sizeof(MergeSharedPos) + 64u;
            const unsigned push_ctas = std::min<unsigned>(total_tasks, max_sms_2x);
            indexer_tp_split_bulk_push_kernel<false, false, 512>
                <<<dim3(push_ctas), dim3(512), kSmem, stream>>>(
                    view, pos_e, pos_split_counts, pos_slot_stride,
                    nullptr, nullptr, 0, splits, num_rows, 0, dyn_splits_ptr);
        } else if (pos_tot <= 8192) {
            constexpr std::size_t kSmem = sizeof(MergeSharedPos) + 64u;
            const unsigned push_ctas = std::min<unsigned>(total_tasks, max_sms_1x);
            indexer_tp_split_bulk_push_kernel<false, false, 1024>
                <<<dim3(push_ctas), dim3(1024), kSmem, stream>>>(
                    view, pos_e, pos_split_counts, pos_slot_stride,
                    nullptr, nullptr, 0, splits, num_rows, 0, dyn_splits_ptr);
        } else {
            constexpr std::size_t kSmem =
                sizeof(MergeShared<kIndexerTpTopK, kIndexerTpMaxCand * kIndexerTpMaxRanks>) + 64u;
            cudaError_t err = ensure_tp_smem(indexer_tp_split_bulk_push_kernel<false, true, 1024>, kSmem, stream);
            if (err != cudaSuccess) return err;
            const unsigned push_ctas = std::min<unsigned>(total_tasks, max_sms_1x);
            indexer_tp_split_bulk_push_kernel<false, true, 1024>
                <<<dim3(push_ctas), dim3(1024), kSmem, stream>>>(
                    view, pos_e, pos_split_counts, pos_slot_stride,
                    nullptr, nullptr, 0, splits, num_rows, 0, dyn_splits_ptr);
        }
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return err;
        constexpr std::size_t kSmemPos = sizeof(MergeSharedPos) + 64u;
        indexer_tp_bulk_merge_pos_kernel<<<dim3(static_cast<unsigned>(num_rows)), dim3(512), kSmemPos, stream>>>(
            view, num_rows, topk_indices_out, topk_row_stride,
            topk_positions_out, topk_pos_row_stride, topk_counts_out);
        return cudaGetLastError();
    }

    if (is_source) {
        const bool fit_fast_src = (view.tp_size <= 4) && (pos_tot <= 8192) && (blk_tot <= 8192);
        if (fit_fast_src) {
            constexpr std::size_t kSmem = sizeof(MergeSharedBlkFast) + 64u;
            indexer_tp_split_exchange_merge_kernel<true, false, 1024>
                <<<dim3(static_cast<unsigned>(num_rows), 2u), dim3(1024), kSmem, stream>>>(
                    view, pos_e, pos_split_counts, pos_slot_stride,
                    blk_e, blk_split_counts, blk_slot_stride, splits, num_rows, max_cand_blocks,
                    topk_indices_out, topk_row_stride,
                    candidate_blocks_out, cand_row_stride,
                    topk_positions_out, topk_pos_row_stride, topk_counts_out, dyn_splits_ptr);
        } else {
            constexpr std::size_t kSmem =
                sizeof(MergeShared<kIndexerTpMaxCand, kIndexerTpMaxCand * kIndexerTpMaxRanks>) + 64u;
            cudaError_t err = ensure_tp_smem(indexer_tp_split_exchange_merge_kernel<true, true, 1024>, kSmem, stream);
            if (err != cudaSuccess) return err;
            indexer_tp_split_exchange_merge_kernel<true, true, 1024>
                <<<dim3(static_cast<unsigned>(num_rows), 2u), dim3(1024), kSmem, stream>>>(
                    view, pos_e, pos_split_counts, pos_slot_stride,
                    blk_e, blk_split_counts, blk_slot_stride, splits, num_rows, max_cand_blocks,
                    topk_indices_out, topk_row_stride,
                    candidate_blocks_out, cand_row_stride,
                    topk_positions_out, topk_pos_row_stride, topk_counts_out, dyn_splits_ptr);
        }
    } else if (pos_tot <= 4096) {
        constexpr std::size_t kSmem = sizeof(MergeSharedPos) + 64u;
        indexer_tp_split_exchange_merge_kernel<false, false, 512>
            <<<dim3(static_cast<unsigned>(num_rows), 1u), dim3(512), kSmem, stream>>>(
                view, pos_e, pos_split_counts, pos_slot_stride,
                nullptr, nullptr, 0, splits, num_rows, 0,
                topk_indices_out, topk_row_stride,
                nullptr, 0,
                topk_positions_out, topk_pos_row_stride, topk_counts_out, dyn_splits_ptr);
    } else if (pos_tot <= 8192) {
        constexpr std::size_t kSmem = sizeof(MergeSharedPos) + 64u;
        indexer_tp_split_exchange_merge_kernel<false, false, 1024>
            <<<dim3(static_cast<unsigned>(num_rows), 1u), dim3(1024), kSmem, stream>>>(
                view, pos_e, pos_split_counts, pos_slot_stride,
                nullptr, nullptr, 0, splits, num_rows, 0,
                topk_indices_out, topk_row_stride,
                nullptr, 0,
                topk_positions_out, topk_pos_row_stride, topk_counts_out, dyn_splits_ptr);
    } else {
        constexpr std::size_t kSmem =
            sizeof(MergeShared<kIndexerTpTopK, kIndexerTpMaxCand * kIndexerTpMaxRanks>) + 64u;
        cudaError_t err = ensure_tp_smem(indexer_tp_split_exchange_merge_kernel<false, true, 1024>, kSmem, stream);
        if (err != cudaSuccess) return err;
        indexer_tp_split_exchange_merge_kernel<false, true, 1024>
            <<<dim3(static_cast<unsigned>(num_rows), 1u), dim3(1024), kSmem, stream>>>(
                view, pos_e, pos_split_counts, pos_slot_stride,
                nullptr, nullptr, 0, splits, num_rows, 0,
                topk_indices_out, topk_row_stride,
                nullptr, 0,
                topk_positions_out, topk_pos_row_stride, topk_counts_out, dyn_splits_ptr);
    }
    return cudaGetLastError();
}

cudaError_t launch_indexer_tp_bulk_merge_pos(std::int64_t handle,
                                             std::int32_t num_rows,
                                             std::int32_t* topk_indices_out,
                                             std::int64_t topk_row_stride,
                                             std::int32_t* topk_positions_out,
                                             std::int64_t topk_pos_row_stride,
                                             std::int32_t* topk_counts_out,
                                             cudaStream_t stream) {
    if (num_rows <= 0) return cudaSuccess;
    ExchangeView view{};
    if (!tp_dev::get_exchange_view(handle, num_rows, view)) {
        return cudaErrorInvalidValue;
    }
    constexpr std::size_t kSmemPos = sizeof(MergeSharedPos) + 64u;
    indexer_tp_bulk_merge_pos_kernel<<<dim3(static_cast<unsigned>(num_rows)), dim3(512), kSmemPos, stream>>>(
        view, num_rows, topk_indices_out, topk_row_stride,
        topk_positions_out, topk_pos_row_stride, topk_counts_out);
    return cudaGetLastError();
}

cudaError_t launch_indexer_tp_bulk_merge_pos_blk(std::int64_t handle,
                                                 std::int32_t num_rows,
                                                 std::int32_t max_cand_blocks,
                                                 std::int32_t* topk_indices_out,
                                                 std::int64_t topk_row_stride,
                                                 std::int32_t* candidate_blocks_out,
                                                 std::int64_t cand_row_stride,
                                                 std::int32_t* topk_positions_out,
                                                 std::int64_t topk_pos_row_stride,
                                                 std::int32_t* topk_counts_out,
                                                 cudaStream_t stream) {
    if (num_rows <= 0) return cudaSuccess;
    ExchangeView view{};
    if (!tp_dev::get_exchange_view(handle, num_rows, view)) {
        return cudaErrorInvalidValue;
    }
    // Keep Pos at 512T (2 CTAs/SM = 264 CTAs/wave) and Blk at 1024T (0 stack spills) — faster than
    // forcing Pos down to 1 CTA/SM inside a 1024T fused Pos+Blk kernel!
    constexpr std::size_t kSmemPos = sizeof(MergeSharedPos) + 64u;
    indexer_tp_bulk_merge_pos_kernel<<<dim3(static_cast<unsigned>(num_rows)), dim3(512), kSmemPos, stream>>>(
        view, num_rows, topk_indices_out, topk_row_stride,
        topk_positions_out, topk_pos_row_stride, topk_counts_out);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    if (view.tp_size <= 4) {
        constexpr std::size_t kSmemBlk = sizeof(MergeSharedBlkFast) + 64u;
        indexer_tp_bulk_merge_blk_kernel<false>
            <<<dim3(static_cast<unsigned>(num_rows)), dim3(1024), kSmemBlk, stream>>>(
                view, num_rows, max_cand_blocks, candidate_blocks_out, cand_row_stride);
    } else {
        constexpr std::size_t kSmemBlk =
            sizeof(MergeShared<kIndexerTpMaxCand, kIndexerTpMaxCand * kIndexerTpMaxRanks>) + 64u;
        err = ensure_tp_smem(indexer_tp_bulk_merge_blk_kernel<true>, kSmemBlk, stream);
        if (err != cudaSuccess) return err;
        indexer_tp_bulk_merge_blk_kernel<true>
            <<<dim3(static_cast<unsigned>(num_rows)), dim3(1024), kSmemBlk, stream>>>(
                view, num_rows, max_cand_blocks, candidate_blocks_out, cand_row_stride);
    }
    return cudaGetLastError();
}

cudaError_t launch_indexer_merge_gathered_entries(const void* gathered_pos_entries_void,
                                                  const std::uint32_t* gathered_pos_counts,
                                                  std::int32_t pos_stride,
                                                  const void* gathered_blk_entries_void,
                                                  const std::uint32_t* gathered_blk_counts,
                                                  std::int32_t blk_stride,
                                                  std::int32_t tp_size,
                                                  std::int32_t num_rows,
                                                  std::int32_t max_cand_blocks,
                                                  std::int32_t* topk_indices_out,
                                                  std::int64_t topk_row_stride,
                                                  std::int32_t* candidate_blocks_out,
                                                  std::int64_t cand_row_stride,
                                                  std::int32_t* topk_positions_out,
                                                  std::int64_t topk_pos_row_stride,
                                                  std::int32_t* topk_counts_out,
                                                  cudaStream_t stream) {
    const auto* gathered_pos_entries = static_cast<const select::Entry*>(gathered_pos_entries_void);
    const auto* gathered_blk_entries = static_cast<const select::Entry*>(gathered_blk_entries_void);
    if (num_rows <= 0) return cudaSuccess;
    const bool is_source = (gathered_blk_entries != nullptr && candidate_blocks_out != nullptr && max_cand_blocks > 0);
    if (is_source) {
        constexpr std::size_t kSmem =
            sizeof(MergeShared<kIndexerTpMaxCand, kIndexerTpMaxCand * kIndexerTpMaxRanks>) + 64u;
        cudaError_t err = ensure_tp_smem(indexer_merge_gathered_kernel<true, kMergeThreadsSrc>, kSmem, stream);
        if (err != cudaSuccess) return err;
        indexer_merge_gathered_kernel<true, kMergeThreadsSrc>
            <<<dim3(static_cast<unsigned>(num_rows), 2u), dim3(kMergeThreadsSrc), kSmem, stream>>>(
                gathered_pos_entries, gathered_pos_counts, pos_stride,
                gathered_blk_entries, gathered_blk_counts, blk_stride,
                tp_size, num_rows, max_cand_blocks,
                topk_indices_out, topk_row_stride,
                candidate_blocks_out, cand_row_stride,
                topk_positions_out, topk_pos_row_stride, topk_counts_out);
    } else {
        constexpr std::size_t kSmem = sizeof(MergeSharedPos) + 64u;
        if (num_rows <= 16) {
            indexer_merge_gathered_kernel<false, kMergeThreadsPosSmallT>
                <<<dim3(static_cast<unsigned>(num_rows), 1u), dim3(kMergeThreadsPosSmallT), kSmem, stream>>>(
                    gathered_pos_entries, gathered_pos_counts, pos_stride,
                    nullptr, nullptr, 0,
                    tp_size, num_rows, 0,
                    topk_indices_out, topk_row_stride,
                    nullptr, 0,
                    topk_positions_out, topk_pos_row_stride, topk_counts_out);
        } else {
            indexer_merge_gathered_kernel<false, kMergeThreadsPosLargeT>
                <<<dim3(static_cast<unsigned>(num_rows), 1u), dim3(kMergeThreadsPosLargeT), kSmem, stream>>>(
                    gathered_pos_entries, gathered_pos_counts, pos_stride,
                    nullptr, nullptr, 0,
                    tp_size, num_rows, 0,
                    topk_indices_out, topk_row_stride,
                    nullptr, 0,
                    topk_positions_out, topk_pos_row_stride, topk_counts_out);
        }
    }
    return cudaGetLastError();
}

}  // namespace keel_deepseek_v41::indexer
