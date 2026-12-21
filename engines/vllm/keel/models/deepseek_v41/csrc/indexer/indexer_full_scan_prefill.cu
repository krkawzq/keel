// SM90a Hopper Prefill Super-Batch (G = 32) 2-Stage L2-Resident Score-Tiles
// + 1024-Thread Fast Top-K Selector for Lightning Indexer (C2 plain + L20 candidate_source).
//
// Architecture:
// 1. `build_row_groups_dual_kernel`: Splits consecutive same-request runs in a single pass:
// - Runs with length >= 32 emit full 32-row groups into `g32_groups_out`, plus any
// remainder (< 32 rows) into `mr5_groups_out`.
// - Runs with length < 32 (all Decode & Verify B=1..512 R=1..5) emit 100% into
// `mr5_groups_out` (preserving group buffer layout at offset 0).
// 2. `prefill_score_g32_kernel<IsSource>`:
// - Processes G = 32 consecutive query rows sharing one request page_table per CTA!
// - 4 Math WGs (512T) + 1 dedicated TMA producer warp (32T) = 640T CTA.
// - Cooperative 1x K-fold across all 512 math threads into ping-pong `k_e4m3[2][8 KB]`
// -> ONLY 1 named_barrier per tile across 8x `m64n128k32` WGMMA chains!
// - Zero SMEM top-k buffers, zero compaction barriers, zero atomics!
// - Writes coalesced FP32 `pos_scores` (and `blk_scores` for L20) into an L2-resident
// micro-batch wave buffer (<= 36 MB, 100% inside the 50 MB L2 cache).
// 3. `prefill_fast_select_scores_kernel<IsSource, ToLocalArena>`:
// - 1024-thread, 2-CTA/SM histogram + register-threshold selector reading L2-resident
// FP32 scores with warp-coalesced `fast_hist_add_v2`.
// - In sharded TP mode (`ToLocalArena = true`): writes unsorted top-512 `pos` and
// top-2048 `blk` straight into TP arena `local_pos_entries` / `local_blk_entries`
// (skipping `cta_sort` AND eliminating DirectBlk 4096->2048 compaction on Prefill!).
// - 100% bit-exact TP1 parity, 0 spills, 0 ptxas C7512/C7518, 100% CUDA-graph safe.

#include "indexer/indexer_full_scan.h"
#include "indexer/indexer_select.cuh"
#include "indexer/indexer_tp_device.cuh"
#include "indexer/indexer_tp_exchange.h"
#include "indexer/indexer_wgmma.cuh"

#include <cuda_fp16.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <type_traits>
#include <unordered_set>

namespace keel_deepseek_v41::indexer {
namespace {

inline constexpr int kG32Size = 32;
inline constexpr int kG32QGroups = 8;  // 8 x 4 rows = 32 rows
inline constexpr int kMathWgs = 4;
inline constexpr int kMathThreads = kMathWgs * 128;         // 512
inline constexpr int kProdThreads = 128;                    // 1 producer WG (warp 0 active TMA)
inline constexpr int kG32CtaThreads = kMathThreads + kProdThreads;  // 640
inline constexpr int kMathBarrierId = 1;
inline constexpr std::uint32_t kBypassFlag = 0x80000000u;
inline constexpr std::uint32_t kInvalidScoreBits = 0xffffffffu;
inline constexpr std::uint16_t kInvalidScoreFp16 = 0xffffu;  // canonical FP16 NaN sentinel
inline constexpr std::uint16_t kPosInfFp16 = 0x7c00u;        // +INF (strictly reserved for last_blk pin)

__device__ __forceinline__ bool is_valid_score(float v) {
    // kInvalidScoreBits (0xffffffffu) is itself a NaN; (v == v) rejects both sentinel and any NaN.
    return v == v;
}

__device__ __forceinline__ std::uint16_t encode_score_fp16(float v) {
    // Branchless-friendly IEEE FP16 encode:
    // - NaN (invalid sentinel) -> 0xffffu
    // - Finite clamped to [-65504, +65504] so +INF (0x7c00) remains strictly reserved for last_blk pin
    // - True +/-0.0f canonicalized to +0.0f (0x0000u)
    // - Tiny non-zero values that underflow to +/-0.0h ((h & 0x7fffu) == 0u) flush symmetrically to
    //   +/-min_subnormal (0x0001u for > 0, 0x8001u for < 0) so sign ordering against 0.0 is preserved.
    const float c = fminf(fmaxf(v, -65504.0f), 65504.0f) + 0.0f;
    std::uint16_t h = static_cast<std::uint16_t>(__half_as_ushort(__float2half_rn(c)));
    if ((h & 0x7fffu) == 0u) {
        h = (c == 0.0f) ? 0x0000u : ((c > 0.0f) ? 0x0001u : 0x8001u);
    }
    return (v == v) ? h : kInvalidScoreFp16;
}

__device__ __forceinline__ std::uint32_t encode_score_fp16x2(float v0, float v1) {
    const float c0 = fminf(fmaxf(v0, -65504.0f), 65504.0f) + 0.0f;
    const float c1 = fminf(fmaxf(v1, -65504.0f), 65504.0f) + 0.0f;
    const __half2 h2 = __floats2half2_rn(c0, c1);
    const std::uint32_t packed = *reinterpret_cast<const std::uint32_t*>(&h2);
    std::uint32_t lo = packed & 0xffffu;
    std::uint32_t hi = packed >> 16;
    if ((lo & 0x7fffu) == 0u) lo = (c0 == 0.0f) ? 0x0000u : ((c0 > 0.0f) ? 0x0001u : 0x8001u);
    if ((hi & 0x7fffu) == 0u) hi = (c1 == 0.0f) ? 0x0000u : ((c1 > 0.0f) ? 0x0001u : 0x8001u);
    lo = (v0 == v0) ? lo : static_cast<std::uint32_t>(kInvalidScoreFp16);
    hi = (v1 == v1) ? hi : static_cast<std::uint32_t>(kInvalidScoreFp16);
    return lo | (hi << 16);
}

__device__ __forceinline__ bool is_valid_fp16(std::uint16_t h) {
    return h != kInvalidScoreFp16 && ((h & 0x7fffu) <= 0x7c00u);
}

__device__ __forceinline__ bool is_pos_fp16(std::uint16_t h) {
    return (h > 0u) && (h <= 0x7c00u);
}

__device__ __forceinline__ bool is_neg_fp16(std::uint16_t h) {
    return ((h & 0x8000u) != 0u) && (h != 0x8000u) && (h != kInvalidScoreFp16) && ((h & 0x7fffu) <= 0x7c00u);
}

__device__ __forceinline__ std::uint32_t bin_gt0_fp16(std::uint16_t h) {
    return static_cast<std::uint32_t>(h) >> 5;  // [0..992] (992 == +inf)
}

__device__ __forceinline__ std::uint32_t bin_lt0_fp16(std::uint16_t h) {
    return static_cast<std::uint32_t>((~h) & 0x7fffu) >> 5;  // [32..1023]
}

__device__ __forceinline__ std::uint32_t sub_gt0_fp16(std::uint16_t h) {
    return static_cast<std::uint32_t>(h) & 31u;  // [0..31]
}

__device__ __forceinline__ std::uint32_t sub_lt0_fp16(std::uint16_t h) {
    return static_cast<std::uint32_t>(~h) & 31u;  // [0..31]
}

__device__ __forceinline__ float decode_score_fp16(std::uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ G32WaveDesc load_g32_wave_desc(const G32WaveDesc* ptr) {
    const uint4* p4 = reinterpret_cast<const uint4*>(ptr);
    const uint4 a = __ldg(p4);
    const uint4 b = __ldg(p4 + 1);
    const uint4 c = __ldg(p4 + 2);
    G32WaveDesc wd;
    wd.g_start = a.x;
    wd.g_count = a.y;
    wd.pos_stride = a.z;
    wd.blk_stride = a.w;
    wd.blk_offset_elems = b.x;
    wd.max_useful_ks = b.y;
    wd.flags = b.z;
    wd.wave_rows = b.w;
    wd.meta_row_base = c.x;
    wd.pad0 = c.y;
    wd.pad1 = c.z;
    wd.pad2 = c.w;
    return wd;
}

// Per-wave descriptor for bucket-sorted MR5 waves (32 bytes, 16B-aligned).
// Stored in the `wave_meta` workspace array (`kMaxL2Waves * sizeof(Mr5WaveDesc)` bytes).
struct alignas(16) Mr5WaveDesc {
    std::uint32_t g_beg;      // compacted active group start in mr5_groups
    std::uint32_t g_end;      // compacted active group end in mr5_groups
    std::uint32_t wave_rows;  // total MR5 rows in this wave (active + bypass/padding)
    std::uint32_t ks;         // split-K factor for this wave
    std::uint32_t pos_stride; // tight per-wave pos score stride (multiple of 64 elements)
    std::uint32_t blk_stride; // tight per-wave blk score stride (multiple of 8 elements, or 0)
    std::uint32_t blk_off;    // 64-aligned element offset from score_ws to blk_scores
    std::uint32_t max_uks;    // max useful split-K for this wave
};
static_assert(sizeof(Mr5WaveDesc) == 2u * sizeof(uint4), "Mr5WaveDesc must be 32 bytes");

__device__ __forceinline__ Mr5WaveDesc load_mr5_wave_desc(const Mr5WaveDesc* ptr) {
    const uint4* p4 = reinterpret_cast<const uint4*>(ptr);
    const uint4 a = __ldg(p4);
    const uint4 b = __ldg(p4 + 1);
    Mr5WaveDesc wd;
    wd.g_beg = a.x;
    wd.g_end = a.y;
    wd.wave_rows = a.z;
    wd.ks = a.w;
    wd.pos_stride = b.x;
    wd.blk_stride = b.y;
    wd.blk_off = b.z;
    wd.max_uks = b.w;
    return wd;
}

inline constexpr int kSelThreads = 512;
inline constexpr int kSelHistBins = 2048;    // Positive-only [2048..4095] shifted to [0..2047] (8 KB SMEM!)

__device__ __forceinline__ int ctz_u32(std::uint32_t v) {
    return __ffs(static_cast<int>(v)) - 1;
}

template <typename KernelFn>
cudaError_t ensure_g32_smem(KernelFn fn, std::size_t bytes, cudaStream_t stream) {
    if (bytes <= 48u * 1024u) return cudaSuccess;
    static std::mutex mu;
    static std::unordered_set<std::uint64_t> configured;
    int device = 0;
    cudaError_t err = cudaGetDevice(&device);
    if (err != cudaSuccess) return err;
    const std::uint64_t key =
        (reinterpret_cast<std::uintptr_t>(fn) << 8) ^ static_cast<std::uint64_t>(device & 0xff);
    {
        std::lock_guard<std::mutex> lock(mu);
        if (configured.find(key) != configured.end()) return cudaSuccess;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    const cudaError_t cap_err = cudaStreamIsCapturing(stream, &cap);
    if (cap_err == cudaErrorStreamCaptureImplicit ||
        (cap_err == cudaSuccess && cap != cudaStreamCaptureStatusNone)) {
        return cudaErrorStreamCaptureUnsupported;
    }
    err = cudaFuncSetAttribute(
        fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes));
    if (err != cudaSuccess) return err;
    {
        std::lock_guard<std::mutex> lock(mu);
        configured.insert(key);
    }
    return cudaSuccess;
}

// ============================================================================
// Dual Group Builder: full 32-row + masked partial (>= min_partial_g) groups
// -> g32_groups_out, small remainder (< min_partial_g) -> mr5_groups_out
// ============================================================================

__device__ __forceinline__ std::uint32_t pack_g32_r0_rcnt(std::uint32_t r0, std::uint32_t r_cnt) {
    return ((r_cnt - 1u) << 27) | (r0 & 0x07ffffffu);
}

__device__ __forceinline__ std::int32_t unpack_g32_r0(std::uint32_t packed_x) {
    return static_cast<std::int32_t>(packed_x & 0x07ffffffu);
}

__device__ __forceinline__ int unpack_g32_rcnt(std::uint32_t packed_x) {
    return static_cast<int>((packed_x >> 27) + 1u);
}

__device__ __forceinline__ bool run_wants_partial_g32(std::uint32_t run_len,
                                                      bool valid,
                                                      bool enable_g32,
                                                      std::uint32_t min_partial_g) {
    if (!valid || !enable_g32 || min_partial_g >= static_cast<std::uint32_t>(kG32Size)) return false;
    const std::uint32_t rem = run_len & static_cast<std::uint32_t>(kG32Size - 1);
    return rem >= min_partial_g;
}

__device__ __forceinline__ void count_run_groups_dual(std::uint32_t run_len,
                                                      bool valid,
                                                      std::uint32_t mr5_max,
                                                      bool enable_g32,
                                                      std::uint32_t min_partial_g,
                                                      bool allow_partial,
                                                      std::uint32_t& out_g32,
                                                      std::uint32_t& out_mr5) {
    if (!valid) {
        out_g32 = 0u;
        out_mr5 = (run_len + mr5_max - 1u) / mr5_max;
        return;
    }
    if (enable_g32) {
        const std::uint32_t full = run_len / static_cast<std::uint32_t>(kG32Size);
        const std::uint32_t rem = run_len - full * static_cast<std::uint32_t>(kG32Size);
        if (allow_partial && rem >= min_partial_g && min_partial_g < static_cast<std::uint32_t>(kG32Size)) {
            out_g32 = full + 1u;
            out_mr5 = 0u;
            return;
        }
        out_g32 = full;
        if (rem == 0u) {
            out_mr5 = 0u;
        } else {
            const std::uint32_t mg = (rem >= 8u) ? 4u : mr5_max;
            out_mr5 = (rem + mg - 1u) / mg;
        }
        return;
    }
    out_g32 = 0u;
    const std::uint32_t mg = (run_len >= 8u) ? 4u : mr5_max;
    out_mr5 = (run_len + mg - 1u) / mg;
}

__device__ __forceinline__ void emit_single_run_parallel_dual(
    std::uint32_t run_start,
    std::uint32_t run_len,
    bool valid,
    std::uint32_t mr5_max,
    bool enable_g32,
    std::uint32_t min_partial_g,
    std::uint32_t max_g32_cap,
    std::uint32_t rows_after,
    uint2* mr5_groups_out,
    std::uint32_t& mr5_base,
    uint2* g32_groups_out,
    std::uint32_t& g32_base,
    int tid,
    int threads) {
    const std::uint32_t full = (valid && enable_g32) ? (run_len / static_cast<std::uint32_t>(kG32Size)) : 0u;
    const bool allow_p =
        run_wants_partial_g32(run_len, valid, enable_g32, min_partial_g) &&
        (g32_base + full + 1u + (rows_after / static_cast<std::uint32_t>(kG32Size)) <= max_g32_cap);
    std::uint32_t ng = 0u, nm = 0u;
    count_run_groups_dual(run_len, valid, mr5_max, enable_g32, min_partial_g, allow_p, ng, nm);
    if (ng > 0u) {
        for (std::uint32_t g = static_cast<std::uint32_t>(tid); g < ng; g += static_cast<std::uint32_t>(threads)) {
            const std::uint32_t off = g * static_cast<std::uint32_t>(kG32Size);
            const std::uint32_t g_rows = min(static_cast<std::uint32_t>(kG32Size), run_len - off);
            g32_groups_out[g32_base + g] = make_uint2(run_start + off, g_rows);
        }
        g32_base += ng;
    }
    if (nm > 0u) {
        const std::uint32_t tail_start = run_start + ng * static_cast<std::uint32_t>(kG32Size);
        const std::uint32_t tail_len = run_len - ng * static_cast<std::uint32_t>(kG32Size);
        const std::uint32_t mg = (!valid) ? mr5_max : ((tail_len >= 8u) ? 4u : mr5_max);
        for (std::uint32_t g = static_cast<std::uint32_t>(tid); g < nm; g += static_cast<std::uint32_t>(threads)) {
            const std::uint32_t off = g * mg;
            mr5_groups_out[mr5_base + g] = make_uint2(tail_start + off, min(mg, tail_len - off));
        }
        mr5_base += nm;
    }
}

__global__ void __launch_bounds__(256)
build_row_groups_dual_kernel(const std::int32_t* __restrict__ row_requests,
                             const std::int32_t* __restrict__ row_causal_limits,
                             std::int32_t num_rows,
                             std::int32_t mr5_max_group_size,
                             int enable_g32_int,
                             std::int32_t g32_min_partial_in,
                             std::int32_t max_g32_groups_cap_in,
                             uint2* __restrict__ mr5_groups_out,
                             std::uint32_t* __restrict__ mr5_group_count_out,
                             uint2* __restrict__ g32_groups_out,
                             std::uint32_t* __restrict__ g32_group_count_out) {
    constexpr int kThreads = 256;
    constexpr int kChunk = 16;
    constexpr int kTile = kThreads * kChunk;  // 4096 rows per tile

    __shared__ std::int32_t s_req[kTile];
    __shared__ std::uint8_t s_valid[kTile];
    __shared__ std::uint16_t s_rstarts[kTile];
    __shared__ std::uint32_t s_warp_sum[8];
    __shared__ std::uint32_t s_warp_sum2[8];
    __shared__ std::uint32_t s_n_rs;
    __shared__ std::uint32_t s_tile_g32;
    __shared__ std::uint32_t s_tile_mr5;
    __shared__ std::uint32_t s_tile_p_budget;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::uint32_t mr5_max = static_cast<std::uint32_t>(mr5_max_group_size > 0 ? mr5_max_group_size : 1);
    const bool enable_g32 = (enable_g32_int != 0);
    const std::uint32_t min_partial_g = static_cast<std::uint32_t>(
        max(1, min(kG32Size, g32_min_partial_in)));
    const std::uint32_t max_g32_cap = static_cast<std::uint32_t>(
        max_g32_groups_cap_in > 0 ? max_g32_groups_cap_in : (num_rows / kG32Size));

    std::uint32_t mr5_base = 0u;
    std::uint32_t g32_base = 0u;
    std::uint32_t carry_start = 0u;
    std::uint32_t carry_len = 0u;
    std::int32_t carry_req = -1;
    bool carry_valid = false;

    auto block_excl_scan = [&](std::uint32_t val, std::uint32_t& total_out) -> std::uint32_t {
        std::uint32_t w = val;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const std::uint32_t v = __shfl_up_sync(0xffffffffu, w, o);
            if (lane >= o) w += v;
        }
        if (lane == 31) s_warp_sum[warp] = w;
        __syncthreads();
        if (warp == 0) {
            const std::uint32_t ws = (lane < 8) ? s_warp_sum[lane] : 0u;
            std::uint32_t scan = ws;
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) {
                const std::uint32_t v = __shfl_up_sync(0xffffffffu, scan, o);
                if (lane >= o) scan += v;
            }
            if (lane < 8) s_warp_sum[lane] = scan - ws;
            if (lane == 7) s_n_rs = scan;
        }
        __syncthreads();
        total_out = s_n_rs;
        return s_warp_sum[warp] + (w - val);
    };

    for (std::int32_t tile_base = 0; tile_base < num_rows; tile_base += kTile) {
        const std::int32_t tile_n = min(kTile, num_rows - tile_base);

        for (std::int32_t i = tid; i < tile_n; i += kThreads) {
            const std::int32_t req = __ldg(row_requests + tile_base + i);
            const std::int32_t lim = __ldg(row_causal_limits + tile_base + i);
            s_req[i] = req;
            s_valid[i] = (req >= 0 && lim > 0) ? 1u : 0u;
        }
        __syncthreads();

        const std::int32_t c_beg = tid * kChunk;
        const std::int32_t c_end = min(tile_n, c_beg + kChunk);
        std::uint32_t my_rs = 0u;
        std::uint32_t rs_mask = 0u;
        for (std::int32_t i = c_beg; i < c_end; ++i) {
            const bool v_cur = (s_valid[i] != 0u);
            const bool v_prev = (i == 0) ? carry_valid : (s_valid[i - 1] != 0u);
            const std::int32_t r_prev = (i == 0) ? carry_req : s_req[i - 1];
            const bool is_rs = (tile_base == 0 && i == 0) || (v_cur != v_prev) || (v_cur && (s_req[i] != r_prev));
            if (is_rs) {
                rs_mask |= (1u << (i - c_beg));
                ++my_rs;
            }
        }

        std::uint32_t n_rs = 0u;
        std::uint32_t rs_pos = block_excl_scan(my_rs, n_rs);
        for (std::int32_t i = c_beg; i < c_end; ++i) {
            if ((rs_mask >> (i - c_beg)) & 1u) {
                s_rstarts[rs_pos++] = static_cast<std::uint16_t>(i);
            }
        }
        __syncthreads();

        if (n_rs == 0u) {
            carry_len += static_cast<std::uint32_t>(tile_n);
            __syncthreads();
            continue;
        }

        if (carry_len > 0u) {
            const std::uint32_t ext = static_cast<std::uint32_t>(s_rstarts[0]);
            const std::uint32_t rows_after_carry =
                static_cast<std::uint32_t>(num_rows) - (static_cast<std::uint32_t>(tile_base) + ext);
            emit_single_run_parallel_dual(
                carry_start, carry_len + ext, carry_valid, mr5_max, enable_g32,
                min_partial_g, max_g32_cap, rows_after_carry,
                mr5_groups_out, mr5_base, g32_groups_out, g32_base, tid, kThreads);
            __syncthreads();
        }

        const std::uint32_t n_complete = n_rs - 1u;
        if (n_complete > 0u) {
            const std::uint32_t per_t = (n_complete + static_cast<std::uint32_t>(kThreads) - 1u) /
                                        static_cast<std::uint32_t>(kThreads);
            const std::uint32_t r_beg = static_cast<std::uint32_t>(tid) * per_t;
            const std::uint32_t r_end = min(n_complete, r_beg + per_t);

            std::uint32_t my_full = 0u;
            std::uint32_t my_cand_p = 0u;
            for (std::uint32_t k = r_beg; k < r_end; ++k) {
                const std::uint32_t s0 = static_cast<std::uint32_t>(s_rstarts[k]);
                const std::uint32_t s1 = static_cast<std::uint32_t>(s_rstarts[k + 1u]);
                const bool rv = (s_valid[s0] != 0u);
                if (rv && enable_g32) {
                    my_full += (s1 - s0) / static_cast<std::uint32_t>(kG32Size);
                    if (run_wants_partial_g32(s1 - s0, rv, enable_g32, min_partial_g)) {
                        ++my_cand_p;
                    }
                }
            }
            std::uint32_t tile_full = 0u;
            (void)block_excl_scan(my_full, tile_full);
            __syncthreads();
            std::uint32_t tile_cand_p = 0u;
            const std::uint32_t p_excl = block_excl_scan(my_cand_p, tile_cand_p);
            if (tid == 0) {
                const std::uint32_t rows_after_tile =
                    static_cast<std::uint32_t>(num_rows) -
                    (static_cast<std::uint32_t>(tile_base) + static_cast<std::uint32_t>(s_rstarts[n_complete]));
                const std::uint32_t reserved =
                    g32_base + tile_full + (rows_after_tile / static_cast<std::uint32_t>(kG32Size));
                s_tile_p_budget = (max_g32_cap > reserved) ? (max_g32_cap - reserved) : 0u;
            }
            __syncthreads();
            const std::uint32_t p_budget = s_tile_p_budget;

            std::uint32_t sum_g32 = 0u;
            std::uint32_t sum_mr5 = 0u;
            std::uint32_t cur_p = p_excl;
            for (std::uint32_t k = r_beg; k < r_end; ++k) {
                const std::uint32_t s0 = static_cast<std::uint32_t>(s_rstarts[k]);
                const std::uint32_t s1 = static_cast<std::uint32_t>(s_rstarts[k + 1u]);
                const bool rv = (s_valid[s0] != 0u);
                const bool want_p = run_wants_partial_g32(s1 - s0, rv, enable_g32, min_partial_g);
                const bool allow_p = want_p && (cur_p < p_budget);
                if (want_p) ++cur_p;
                std::uint32_t ng = 0u, nm = 0u;
                count_run_groups_dual(s1 - s0, rv, mr5_max, enable_g32, min_partial_g, allow_p, ng, nm);
                sum_g32 += ng;
                sum_mr5 += nm;
            }

            std::uint32_t wg = sum_g32;
            std::uint32_t wm = sum_mr5;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const std::uint32_t vg = __shfl_up_sync(0xffffffffu, wg, o);
                const std::uint32_t vm = __shfl_up_sync(0xffffffffu, wm, o);
                if (lane >= o) {
                    wg += vg;
                    wm += vm;
                }
            }
            if (lane == 31) {
                s_warp_sum[warp] = wg;
                s_warp_sum2[warp] = wm;
            }
            __syncthreads();
            if (warp == 0) {
                const std::uint32_t wsg = (lane < 8) ? s_warp_sum[lane] : 0u;
                const std::uint32_t wsm = (lane < 8) ? s_warp_sum2[lane] : 0u;
                std::uint32_t sg = wsg, sm = wsm;
#pragma unroll
                for (int o = 1; o < 8; o <<= 1) {
                    const std::uint32_t vg = __shfl_up_sync(0xffffffffu, sg, o);
                    const std::uint32_t vm = __shfl_up_sync(0xffffffffu, sm, o);
                    if (lane >= o) {
                        sg += vg;
                        sm += vm;
                    }
                }
                if (lane < 8) {
                    s_warp_sum[lane] = sg - wsg;
                    s_warp_sum2[lane] = sm - wsm;
                }
                if (lane == 7) {
                    s_tile_g32 = sg;
                    s_tile_mr5 = sm;
                }
            }
            __syncthreads();

            std::uint32_t cur_g = g32_base + s_warp_sum[warp] + (wg - sum_g32);
            std::uint32_t cur_m = mr5_base + s_warp_sum2[warp] + (wm - sum_mr5);
            cur_p = p_excl;
            for (std::uint32_t k = r_beg; k < r_end; ++k) {
                const std::uint32_t s0 = static_cast<std::uint32_t>(s_rstarts[k]);
                const std::uint32_t s1 = static_cast<std::uint32_t>(s_rstarts[k + 1u]);
                const std::uint32_t rlen = s1 - s0;
                const bool rv = (s_valid[s0] != 0u);
                const std::uint32_t rstart = static_cast<std::uint32_t>(tile_base) + s0;
                const bool want_p = run_wants_partial_g32(rlen, rv, enable_g32, min_partial_g);
                const bool allow_p = want_p && (cur_p < p_budget);
                if (want_p) ++cur_p;
                std::uint32_t ng = 0u, nm = 0u;
                count_run_groups_dual(rlen, rv, mr5_max, enable_g32, min_partial_g, allow_p, ng, nm);
                if (ng > 0u) {
                    for (std::uint32_t j = 0u; j < ng; ++j) {
                        const std::uint32_t off = j * static_cast<std::uint32_t>(kG32Size);
                        const std::uint32_t g_rows = min(static_cast<std::uint32_t>(kG32Size), rlen - off);
                        g32_groups_out[cur_g + j] = make_uint2(rstart + off, g_rows);
                    }
                    cur_g += ng;
                }
                if (nm > 0u) {
                    const std::uint32_t tail_start = rstart + ng * static_cast<std::uint32_t>(kG32Size);
                    const std::uint32_t tail_len = rlen - ng * static_cast<std::uint32_t>(kG32Size);
                    const std::uint32_t mg = (!rv) ? mr5_max : ((tail_len >= 8u) ? 4u : mr5_max);
                    for (std::uint32_t j = 0u; j < nm; ++j) {
                        const std::uint32_t off = j * mg;
                        mr5_groups_out[cur_m + j] = make_uint2(tail_start + off, min(mg, tail_len - off));
                    }
                    cur_m += nm;
                }
            }
            g32_base += s_tile_g32;
            mr5_base += s_tile_mr5;
        }

        const std::uint32_t last_s0 = static_cast<std::uint32_t>(s_rstarts[n_rs - 1u]);
        carry_start = static_cast<std::uint32_t>(tile_base) + last_s0;
        carry_len = static_cast<std::uint32_t>(tile_n) - last_s0;
        carry_req = s_req[tile_n - 1];
        carry_valid = (s_valid[last_s0] != 0u);
        __syncthreads();
    }

    if (carry_len > 0u) {
        emit_single_run_parallel_dual(
            carry_start, carry_len, carry_valid, mr5_max, enable_g32,
            min_partial_g, max_g32_cap, 0u,
            mr5_groups_out, mr5_base, g32_groups_out, g32_base, tid, kThreads);
    }
    __syncthreads();

    if (tid == 0) {
        *mr5_group_count_out = mr5_base;
        if (g32_group_count_out != nullptr) *g32_group_count_out = g32_base;
    }
}

// ============================================================================
// Stage 1: G = 32 Pure-WGMMA L2-Resident Score-Tiles Kernel
// grid = (g_wave, k_splits), block = 640 (512 math + 32 TMA producer)
// ============================================================================

struct alignas(128) G32KvTile {
    std::uint8_t data[kTilePositions * kPackedBytesPerHead];  // 4096 B
    std::uint32_t scales[kTilePositions];                     // 256 B
};

__device__ void build_q_smem_g32(std::uint8_t* q_panel,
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

__device__ void zero_q_smem_g32(std::uint8_t* q_panel, float* weights_smem, int n_offset, int t) {
    const int head = t >> 2;
    const int k_step = t & 3;
    const int n = n_offset + head;
    *reinterpret_cast<uint4*>(q_panel + swizzle128(n, 32 * k_step)) = make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(q_panel + swizzle128(n, 32 * k_step + 16)) = make_uint4(0u, 0u, 0u, 0u);
    if (k_step == 0) weights_smem[head] = 0.0f;
}

__device__ __forceinline__ int4 g32_prefetch_tile_pages(const IndexerFullScanParams& p,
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

template <bool EvictFirstK = false>
__device__ __forceinline__ void g32_issue_tile_from_pages(G32KvTile& dst,
                                                          std::uint64_t* full_bar,
                                                          std::uint32_t* vmask_out,
                                                          const IndexerFullScanParams& p,
                                                          int4 pages,
                                                          std::uint32_t page_mask,
                                                          std::int64_t scale_plane_offset,
                                                          std::uint32_t chunk_rows,
                                                          std::uint32_t num_chunks,
                                                          std::uint32_t tile,
                                                          std::uint64_t k_l2_hint = 0ull) {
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
        if constexpr (EvictFirstK) {
            cp_async_bulk_shared_global_hint(
                dst.data + c * data_bytes,
                page_ptr + static_cast<std::int64_t>(in_page) * kPackedBytesPerHead,
                data_bytes,
                full_bar,
                k_l2_hint);
            cp_async_bulk_shared_global_hint(
                dst.scales + c * chunk_rows,
                page_ptr + scale_plane_offset + static_cast<std::int64_t>(in_page) * 4,
                scale_bytes,
                full_bar,
                k_l2_hint);
        } else {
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
        }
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

template <int kStages>
__device__ __forceinline__ void g32_run_producer_warp(G32KvTile (&kv)[kStages],
                                                      std::uint64_t (&full)[kStages],
                                                      std::uint64_t (&empty)[kStages],
                                                      std::uint32_t (&vmask)[kStages],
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
                                                      int lane) {
    int4 cached_pages = make_int4(-1, -1, -1, -1);
    const std::uint32_t num_tiles = tile_end - tile_begin;
    for (std::uint32_t step = 0u; step < num_tiles; ++step) {
        const std::uint32_t tile = tile_begin + step;
        if ((step & 31u) == 0u) {
            cached_pages = g32_prefetch_tile_pages(
                p, req_pages, page_shift, chunk_rows, num_chunks,
                tile + static_cast<std::uint32_t>(lane), tile_end, max_vis);
        }
        const int src_lane = static_cast<int>(step & 31u);
        int4 pages;
        pages.x = __shfl_sync(0xffffffffu, cached_pages.x, src_lane);
        pages.y = (num_chunks >= 2u) ? __shfl_sync(0xffffffffu, cached_pages.y, src_lane) : -1;
        pages.z = (num_chunks >= 4u) ? __shfl_sync(0xffffffffu, cached_pages.z, src_lane) : -1;
        pages.w = (num_chunks >= 4u) ? __shfl_sync(0xffffffffu, cached_pages.w, src_lane) : -1;

        if (lane == 0) {
            const std::uint32_t stage = step % kStages;
            const std::uint32_t phase = (step / kStages) & 1u;
            if (step >= static_cast<std::uint32_t>(kStages)) {
                mbarrier_wait_parity(&empty[stage], phase ^ 1u);
            }
            // Keep default L2 caching for Prefill G=32 K-tiles: all gw=2..8 groups in a wave
            // share the SAME request's K pages and get 2x..8x L2 K-tile reuse across groups!
            g32_issue_tile_from_pages<false>(
                kv[stage], &full[stage], &vmask[stage],
                p, pages, page_mask, scale_plane_offset, chunk_rows, num_chunks, tile);
        }
    }
}

struct PrefillG32Shared {
    static constexpr int kStages = 4;

    // 8 Q-groups x 4 rows x 32 heads x 128 channels E4M3 = 128 KB (each 1024B-aligned!)
    alignas(1024) std::uint8_t q[kG32QGroups][4 * kHeads * kHeadDim];  // 131,072 B
    // 8 Q-groups x 2 KB FP16 weights = 16 KB
    alignas(1024) std::uint8_t w2[kG32QGroups][2048];                  // 16,384 B

    // Ping-pong PAIR of folded K-tiles [2][2][64 x 128] E4M3 = 32 KB -> 1 named_barrier per 2 K-tiles!
    union {
        float weights[kG32Size][kHeads];                               // 4,096 B (prologue only)
        struct {
            alignas(1024) std::uint8_t k_e4m3[2][2][kTilePositions * kHeadDim];  // 32,768 B
            float k_scale[2][2][kTilePositions];                                  // 1,024 B
            std::uint32_t k_vmask[2][2];                                          // 16 B
        } kbuf;
    };

    alignas(128) G32KvTile kv[kStages];                                // 17,408 B
    // Double-buffered per-WG 4-row x 64-pos staging (8 KB): ONLY 1 per-WG barrier per qi,
    // 100% coalesced float4 pos_scores stores + simultaneous coalesced blk_scores stores!
    alignas(16) float score_buf[kMathWgs][2][4][kTilePositions];       //  8,192 B
    std::uint64_t full[kStages];
    std::uint64_t empty[kStages];
    std::uint32_t vmask[kStages];

    float w2_scale[kG32Size];
    float w2_inv[kG32Size];
    FoldTable fold;

    std::uint32_t vis[kG32Size];
    std::uint8_t row_active[kG32Size];
};

static_assert(sizeof(PrefillG32Shared) + 1024 <= 227 * 1024, "PrefillG32Shared exceeds 227 KiB SMEM limit");

// Parallel Q-group Pre-Fold (1 CTA per (g_local, qg) -> faster than 1 CTA/group).
// Grid = (kMaxPrefoldG32Groups, kG32QGroups) = (8, 8) = 64 CTAs, block = 512 threads, ~1 KB SMEM!
// Each CTA folds 1 Q-group (4 rows x 32 heads x 4 k_steps = 512 threads -> ZERO loop over qg!).
__global__ void __launch_bounds__(kMathThreads, 1)
prefold_g32_q_wave_kernel(const __grid_constant__ IndexerFullScanParams p,
                          const uint4* __restrict__ groups,
                          const L2WavePlan* __restrict__ l2_plan,
                          const G32WaveDesc* __restrict__ g32_wave_descs,
                          std::int32_t g32_wave_idx,
                          std::uint8_t* __restrict__ q_prefold_buf) {
    if (static_cast<std::uint32_t>(g32_wave_idx) >= __ldg(&l2_plan->g32_num_waves)) return;
    const G32WaveDesc wd = load_g32_wave_desc(g32_wave_descs + g32_wave_idx);
    if ((wd.flags & kG32WaveFlagPrefoldQ) == 0u) return;
    const std::uint32_t g_local = blockIdx.x;
    if (g_local >= wd.g_count) return;
    const int qg = static_cast<int>(blockIdx.y);

    const std::uint32_t g_idx = wd.g_start + g_local;
    const uint4 grp = __ldg(groups + g_idx);
    const std::int32_t r0 = unpack_g32_r0(grp.x);
    const int r_cnt = unpack_g32_rcnt(grp.x);
    const std::int32_t req = p.row_requests[r0];
    if (req < 0 || req >= p.num_reqs) return;

    __shared__ float s_weights[4][kHeads];
    __shared__ float s_w2_scale[4];
    __shared__ FoldTable s_fold;
    __shared__ std::uint8_t s_row_active[4];

    const int tid = threadIdx.x;
    if (tid == 0) s_fold = make_fold_table();
    if (tid < 4) {
        const int rr = qg * 4 + tid;
        if (rr < r_cnt) {
            const std::int32_t lim = clamp_causal_limit(
                p.row_causal_limits[r0 + rr], p.max_pages, p.rows_per_page);
            s_row_active[tid] = (lim > kTopK) ? 1u : 0u;
        } else {
            s_row_active[tid] = 0u;
        }
    }
    __syncthreads();

    std::uint8_t* dst_base = q_prefold_buf + static_cast<std::size_t>(g_local) * kPrefoldG32GroupBytes;
    const std::uint64_t l2_hint = l2_policy_evict_last();

    const int sub_r = tid >> 7;
    const int q_t = tid & 127;
    const int head = q_t >> 2;
    const int k_step = q_t & 3;
    const int n = sub_r * kHeads + head;
    const int rr = qg * 4 + sub_r;
    std::uint8_t* q_panel = dst_base + static_cast<std::size_t>(qg) * (4 * kHeads * kHeadDim);

    if (s_row_active[sub_r]) {
        const std::int32_t row = r0 + rr;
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
                const std::uint32_t lo = s_fold.lo[diff];
                const std::uint32_t hi = s_fold.hi[diff];
                const std::uint32_t code = nibble_at(ch);
                const std::uint32_t mag = code & 7u;
                std::uint32_t byte = ((mag < 4u ? lo : hi) >> (8 * (mag & 3u))) & 0xffu;
                if (code & 8u) byte |= 0x80u;
                packed |= byte << (8 * j);
            }
            out[w] = packed;
        }
        st_global_wb_hint_u4(
            reinterpret_cast<uint4*>(q_panel + swizzle128(n, 32 * k_step)),
            make_uint4(out[0], out[1], out[2], out[3]), l2_hint);
        st_global_wb_hint_u4(
            reinterpret_cast<uint4*>(q_panel + swizzle128(n, 32 * k_step + 16)),
            make_uint4(out[4], out[5], out[6], out[7]), l2_hint);
        if (k_step == 0) {
            s_weights[sub_r][head] = w_row[head] * ue8m0_to_float(emax);
        }
    } else {
        st_global_wb_hint_u4(
            reinterpret_cast<uint4*>(q_panel + swizzle128(n, 32 * k_step)),
            make_uint4(0u, 0u, 0u, 0u), l2_hint);
        st_global_wb_hint_u4(
            reinterpret_cast<uint4*>(q_panel + swizzle128(n, 32 * k_step + 16)),
            make_uint4(0u, 0u, 0u, 0u), l2_hint);
        if (k_step == 0) s_weights[sub_r][head] = 0.0f;
    }
    __syncthreads();

    if (tid < 4) {
        float m = 0.0f;
#pragma unroll
        for (int h = 0; h < kHeads; ++h) m = fmaxf(m, fabsf(s_weights[tid][h]));
        float w_inv = 0.0f;
        if (m > 0.0f) {
            const int e = static_cast<int>((__float_as_uint(m) >> 23) & 0xffu) - 127;
            const int shift = max(-112, min(112, 14 - e));
            s_w2_scale[tid] = __uint_as_float(static_cast<std::uint32_t>(127 + shift) << 23);
            w_inv = __uint_as_float(static_cast<std::uint32_t>(127 - shift) << 23);
        } else {
            s_w2_scale[tid] = 0.0f;
        }
        float* dst_inv = reinterpret_cast<float*>(dst_base + 131072u + 16384u);
        st_global_wb_hint_f32(dst_inv + qg * 4 + tid, w_inv, l2_hint);
    }
    __syncthreads();

    const std::uint32_t b = static_cast<std::uint32_t>(tid) * 4u;
    const std::uint32_t chunk = b >> 7;
    const std::uint32_t wn = (b & 127u) >> 4;
    const std::uint32_t wk = (chunk << 3) + ((b & 15u) >> 1);
    std::uint32_t packed = 0u;
    if (wn < 4u && s_row_active[wn] && ((wk >> 5) == wn)) {
        const float sc = s_w2_scale[wn];
        const __half2 h2 = __floats2half2_rn(
            s_weights[wn][wk & 31u] * sc, s_weights[wn][(wk & 31u) + 1u] * sc);
        packed = *reinterpret_cast<const std::uint32_t*>(&h2);
    }
    std::uint8_t* dst_w2 = dst_base + 131072u + static_cast<std::size_t>(qg) * 2048u;
    *reinterpret_cast<std::uint32_t*>(dst_w2 + b) = packed;
}

// Unified Stage 1 scorer for C2 plain (EmitBlk=false) and L20 candidate_source (EmitBlk=true).
// Double-buffered score_buf[wg][qi] uses ONLY 1 per-WG barrier per qi (half of single-buffered!)
// while issuing 100% coalesced float4 (FP32 <= 32K) or uint4 (FP16 > 32K) stores to pos_scores_out
// and simultaneous coalesced 8-token block max stores to blk_scores_out!
template <bool EmitBlk, bool UseFp16 = false>
__global__ void __launch_bounds__(kG32CtaThreads, 1)
prefill_score_g32_kernel(const __grid_constant__ IndexerFullScanParams p,
                         const uint2* __restrict__ groups,
                         const std::uint32_t* __restrict__ group_count,
                         std::int32_t g_start,
                         std::int32_t k_splits,
                         float* __restrict__ pos_scores_out,
                         std::int32_t pos_stride,
                         float* __restrict__ blk_scores_out,
                         std::int32_t blk_stride,
                         const L2WavePlan* __restrict__ l2_plan = nullptr,
                         std::int32_t g32_wave_idx = 0,
                         const G32WaveDesc* __restrict__ g32_wave_descs = nullptr,
                         const std::uint8_t* __restrict__ q_prefold_buf = nullptr) {
    constexpr int kStages = PrefillG32Shared::kStages;
    std::uint32_t g_local = 0u;
    std::uint32_t g_idx = 0u;
    std::int32_t split = 0;
    bool use_prefold = false;
    std::size_t blk_offset_elems = 0u;
    if (l2_plan != nullptr) {
        const std::uint32_t g32_nw = __ldg(&l2_plan->g32_num_waves);
        if (static_cast<std::uint32_t>(g32_wave_idx) >= g32_nw) return;
        std::uint32_t gs = 0u;
        std::uint32_t cur_w = 0u;
        std::uint32_t max_uks = 1u;
        if (g32_wave_descs != nullptr) {
            const G32WaveDesc wd = load_g32_wave_desc(g32_wave_descs + g32_wave_idx);
            gs = wd.g_start;
            cur_w = wd.g_count;
            if (cur_w == 0u) return;
            max_uks = max(1u, wd.max_useful_ks);
            pos_stride = static_cast<std::int32_t>(wd.pos_stride);
            use_prefold = ((wd.flags & kG32WaveFlagPrefoldQ) != 0u) && (q_prefold_buf != nullptr);
            if constexpr (EmitBlk) {
                blk_stride = static_cast<std::int32_t>(wd.blk_stride);
                blk_offset_elems = static_cast<std::size_t>(wd.blk_offset_elems);
            }
        } else {
            const std::uint32_t gw = __ldg(&l2_plan->g32_wave);
            const std::uint32_t ng_total = __ldg(group_count);
            gs = static_cast<std::uint32_t>(g32_wave_idx) * gw;
            if (gs >= ng_total) return;
            cur_w = min(gw, ng_total - gs);
            max_uks = max(1u, __ldg(&l2_plan->g32_max_useful_ks));
            pos_stride = static_cast<std::int32_t>(__ldg(&l2_plan->pos_stride));
            if constexpr (EmitBlk) {
                blk_stride = static_cast<std::int32_t>(__ldg(&l2_plan->blk_stride));
                blk_offset_elems = static_cast<std::size_t>(__ldg(&l2_plan->g32_blk_offset_floats));
            }
        }
        const std::uint32_t dyn_ks = max(1u, min(max_uks, 132u / cur_w));
        const std::uint32_t task = blockIdx.x;
        if (task >= cur_w * dyn_ks) return;
        g_local = task / dyn_ks;
        g_idx = gs + g_local;
        split = static_cast<std::int32_t>(task % dyn_ks);
        k_splits = static_cast<std::int32_t>(dyn_ks);
        if constexpr (EmitBlk && !UseFp16) {
            blk_scores_out = pos_scores_out + blk_offset_elems;
        }
    } else {
        g_local = blockIdx.x;
        g_idx = static_cast<std::uint32_t>(g_start) + g_local;
        if (g_idx >= __ldg(group_count)) return;
        split = static_cast<std::int32_t>(blockIdx.y);
        if (split >= k_splits) return;
    }

    std::int32_t r0 = 0;
    int r_cnt = 0;
    std::int64_t slot_base = static_cast<std::int64_t>(g_local) * kG32Size;
    if (l2_plan != nullptr) {
        // In L2WavePlan mode, groups is uint4[]: x=pack(r0, r_cnt), y=max_vis, z=dense slot_in_wave.
        const uint4 grp = __ldg(reinterpret_cast<const uint4*>(groups) + g_idx);
        r0 = unpack_g32_r0(grp.x);
        r_cnt = unpack_g32_rcnt(grp.x);
        slot_base = static_cast<std::int64_t>(grp.z);
    } else {
        const uint2 grp = __ldg(groups + g_idx);
        r0 = static_cast<std::int32_t>(grp.x);
        r_cnt = static_cast<int>(grp.y);
    }
    const int tid = threadIdx.x;

    const std::int32_t req = p.row_requests[r0];
    if (req < 0 || req >= p.num_reqs) return;

    extern __shared__ std::uint8_t raw_shared[];
    auto& s = *reinterpret_cast<PrefillG32Shared*>(
        raw_shared + ((1024u - (smem_u32(raw_shared) & 1023u)) & 1023u));

    if (tid == 0) s.fold = make_fold_table();
    if (tid < kG32Size) {
        const int rr = tid;
        s.vis[rr] = 0u;
        s.row_active[rr] = 0u;
        if (rr < r_cnt) {
            const std::int32_t lim = clamp_causal_limit(
                p.row_causal_limits[r0 + rr], p.max_pages, p.rows_per_page);
            if (lim > kTopK) {
                s.vis[rr] = static_cast<std::uint32_t>(lim);
                s.row_active[rr] = 1u;
            }
        }
    }
    __syncthreads();

    std::uint32_t max_vis = 0u;
    bool any_active = false;
#pragma unroll
    for (int rr = 0; rr < kG32Size; ++rr) {
        if (s.row_active[rr]) {
            any_active = true;
            if (s.vis[rr] > max_vis) max_vis = s.vis[rr];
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
    const std::uint32_t per_split =
        (shard_tiles + static_cast<std::uint32_t>(k_splits) - 1u) / static_cast<std::uint32_t>(k_splits);
    const std::uint32_t tile_begin = min(shard_end, shard_begin + static_cast<std::uint32_t>(split) * per_split);
    const std::uint32_t tile_end = min(shard_end, tile_begin + per_split);
    if (tile_begin >= tile_end) return;

    if (tid == kMathThreads) {
#pragma unroll
        for (int st = 0; st < kStages; ++st) {
            mbarrier_init(&s.full[st], 1u);
            mbarrier_init(&s.empty[st], static_cast<std::uint32_t>(kMathThreads));
        }
        fence_barrier_init();
    }
    __syncthreads();

    if (use_prefold) {
        // Load pre-folded Q (128 KB) + W2 (16 KB) + w2_inv (128 B) straight from L2!
        if (tid < kMathThreads) {
            const std::uint8_t* src_base =
                q_prefold_buf + static_cast<std::size_t>(g_local) * kPrefoldG32GroupBytes;
            const uint4* src_q = reinterpret_cast<const uint4*>(src_base);
            uint4* dst_q = reinterpret_cast<uint4*>(s.q);
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                dst_q[tid + i * kMathThreads] = __ldg(src_q + tid + i * kMathThreads);
            }
            const uint4* src_w2 = reinterpret_cast<const uint4*>(src_base + 131072u);
            uint4* dst_w2 = reinterpret_cast<uint4*>(s.w2);
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                dst_w2[tid + i * kMathThreads] = __ldg(src_w2 + tid + i * kMathThreads);
            }
            if (tid < kG32Size) {
                const float* src_inv = reinterpret_cast<const float*>(src_base + 131072u + 16384u);
                s.w2_inv[tid] = __ldg(src_inv + tid);
            }
            fence_proxy_async_shared();
        }
        __syncthreads();
    } else {
        // Build all 8 Q-groups (32 rows) in parallel across 512 math threads.
        if (tid < kMathThreads) {
            const int sub_r = tid >> 7;
            const int q_t = tid & 127;
#pragma unroll 1
            for (int qg = 0; qg < kG32QGroups; ++qg) {
                const int rr = qg * 4 + sub_r;
                if (rr < r_cnt && s.row_active[rr]) {
                    build_q_smem_g32(s.q[qg], s.weights[rr], s.fold, p, r0 + rr, sub_r * kHeads, q_t);
                } else {
                    zero_q_smem_g32(s.q[qg], s.weights[rr], sub_r * kHeads, q_t);
                }
            }
        }
        __syncthreads();

        if (tid < kG32Size) {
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
#pragma unroll 1
            for (int qg = 0; qg < kG32QGroups; ++qg) {
                std::uint32_t packed = 0u;
                const int rr = qg * 4 + static_cast<int>(n);
                if (n < 4u && rr < r_cnt && s.row_active[rr] && ((k >> 5) == n)) {
                    const float sc = s.w2_scale[rr];
                    const __half2 h2 =
                        __floats2half2_rn(s.weights[rr][k & 31u] * sc, s.weights[rr][(k & 31u) + 1u] * sc);
                    packed = *reinterpret_cast<const std::uint32_t*>(&h2);
                }
                *reinterpret_cast<std::uint32_t*>(s.w2[qg] + b) = packed;
            }
            fence_proxy_async_shared();
        }
        __syncthreads();
    }

    const std::uint32_t rpp = static_cast<std::uint32_t>(p.rows_per_page);
    const std::uint32_t page_shift = static_cast<std::uint32_t>(ctz_u32(rpp));
    const std::uint32_t page_mask = rpp - 1u;
    const std::int64_t scale_plane_offset = static_cast<std::int64_t>(rpp) * kPackedBytesPerHead;
    const std::uint32_t chunk_rows = (rpp < static_cast<std::uint32_t>(kTilePositions))
                                         ? rpp
                                         : static_cast<std::uint32_t>(kTilePositions);
    const std::uint32_t chunk_shift = static_cast<std::uint32_t>(ctz_u32(chunk_rows));
    const std::uint32_t num_chunks = static_cast<std::uint32_t>(kTilePositions) >> chunk_shift;
    const std::uint32_t num_tiles = tile_end - tile_begin;

    if (tid >= kMathThreads) {
        warpgroup_reg_dealloc<32>();
        if (tid < kMathThreads + 32) {
            const int lane = tid & 31;
            const std::int32_t* req_pages = resolve_page_table_row(
                p.page_table, p.page_table_row_stride, p.page_table_num_rows, p.req_slot_ids, p.num_reqs, req);
            g32_run_producer_warp<kStages>(
                s.kv, s.full, s.empty, s.vmask,
                p, req_pages, page_shift, page_mask, scale_plane_offset,
                chunk_rows, num_chunks, tile_begin, tile_end, max_vis, lane);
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

    const std::uint64_t score_l2_hint = l2_policy_evict_last();
    std::uint16_t* __restrict__ pos_scores_h = reinterpret_cast<std::uint16_t*>(pos_scores_out);
    std::uint16_t* __restrict__ blk_scores_h =
        (EmitBlk && UseFp16) ? (pos_scores_h + blk_offset_elems) : nullptr;

    // Process 2 K-tiles per named_barrier (16x m64n128k32 chains per single CTA barrier!).
    for (std::uint32_t step0 = 0u; step0 < num_tiles; step0 += 2u) {
        const std::uint32_t pair_buf = (step0 >> 1) & 1u;
        const int n_pair = (step0 + 1u < num_tiles) ? 2 : 1;

        for (int ti = 0; ti < n_pair; ++ti) {
            const std::uint32_t step = step0 + static_cast<std::uint32_t>(ti);
            const std::uint32_t tile = tile_begin + step;
            const std::uint32_t stage = step % kStages;
            const std::uint32_t phase = (step / kStages) & 1u;
            mbarrier_wait_parity(&s.full[stage], phase);

            const std::uint32_t vmask = s.vmask[stage];
            const int fold_m = tid >> 3;
            const int fold_jpair = (tid >> 2) & 1;
            const int fold_c = tid & 3;
            const std::uint32_t pos_m = tile * kTilePositions + static_cast<std::uint32_t>(fold_m);
            const bool cm = (((vmask >> (static_cast<std::uint32_t>(fold_m) >> chunk_shift)) & 1u) != 0u);
            const bool vm = (pos_m < max_vis) && cm;

            uint2 raw = make_uint2(0u, 0u);
            std::uint32_t sc = 0u;
            if (cm) {
                const G32KvTile& src = s.kv[stage];
                uint2 t_raw;
                const std::uint32_t d_addr =
                    smem_u32(src.data + fold_m * kPackedBytesPerHead + fold_c * 16 + fold_jpair * 8);
                const std::uint32_t s_addr = smem_u32(&src.scales[fold_m]);
                asm volatile(
                    "ld.shared.v2.u32 {%0,%1}, [%3];\n\t"
                    "ld.shared.u32 %2, [%4];\n\t"
                    "and.b32 %2, %2, %5;"
                    : "=r"(t_raw.x), "=r"(t_raw.y), "=r"(sc)
                    : "r"(d_addr), "r"(s_addr), "r"(vm ? 0xffffffffu : 0u)
                    : "memory");
                if (vm) {
                    raw = t_raw;
                }
            }
            fence_proxy_async_shared();
            mbarrier_arrive(&s.empty[stage]);

            const std::uint32_t emax = max_scale_exp(sc);
            const std::uint32_t diff = scale_diff_clamped(sc, emax, fold_c);
            const std::uint32_t lo = s.fold.lo[diff];
            const std::uint32_t hi = s.fold.hi[diff];
            const uint2 f0 = fold_group8(raw.x, lo, hi);
            const uint2 f1 = fold_group8(raw.y, lo, hi);

            std::uint8_t* dst_k = s.kbuf.k_e4m3[pair_buf][ti];
            *reinterpret_cast<std::uint32_t*>(dst_k + swizzle128(fold_m, 64 * fold_jpair + 0  + 4 * fold_c)) = f0.x;
            *reinterpret_cast<std::uint32_t*>(dst_k + swizzle128(fold_m, 64 * fold_jpair + 16 + 4 * fold_c)) = f0.y;
            *reinterpret_cast<std::uint32_t*>(dst_k + swizzle128(fold_m, 64 * fold_jpair + 32 + 4 * fold_c)) = f1.x;
            *reinterpret_cast<std::uint32_t*>(dst_k + swizzle128(fold_m, 64 * fold_jpair + 48 + 4 * fold_c)) = f1.y;

            if (fold_jpair == 0 && fold_c == 0) {
                s.kbuf.k_scale[pair_buf][ti][fold_m] = ue8m0_to_float(emax);
            }
            if (tid == 0) s.kbuf.k_vmask[pair_buf][ti] = vmask;
        }
        fence_proxy_async_shared();
        select::named_barrier(kMathBarrierId, kMathThreads);

#pragma unroll 1
        for (int ti = 0; ti < n_pair; ++ti) {
            const std::uint32_t tile = tile_begin + step0 + static_cast<std::uint32_t>(ti);
#pragma unroll 1
            for (int qi = 0; qi < 2; ++qi) {
                const int qg = wg * 2 + qi;
                float reduced[4];
                {
                    const std::uint64_t k_base = make_q_descriptor(s.kbuf.k_e4m3[pair_buf][ti], 0);
                    const std::uint64_t q_base = make_q_descriptor(s.q[qg], 0);
                    const std::uint64_t w2_base = make_w2_descriptor(s.w2[qg], 0);
                    float acc[64];
                    const std::uint64_t k_d[4] = {k_base, k_base + 2ull, k_base + 4ull, k_base + 6ull};
                    const std::uint64_t q_d[4] = {q_base, q_base + 2ull, q_base + 4ull, q_base + 6ull};
                    ss_issue_four_m64n128(acc, k_d, q_d);
                    wgmma_wait_group<0>();
                    rs_relu_reduce_8x_m64n8k16(reduced, acc, w2_base);
                    wgmma_wait_group<0>();
                }

                const std::uint32_t local1 = local0 + 8u;
                const std::uint32_t vmask = s.kbuf.k_vmask[pair_buf][ti];
                const std::uint32_t pos0 = tile * kTilePositions + local0;
                const std::uint32_t pos1 = pos0 + 8u;
                const bool v0 = (pos0 < max_vis) && (((vmask >> (local0 >> chunk_shift)) & 1u) != 0u);
                const bool v1 = (pos1 < max_vis) && (((vmask >> (local1 >> chunk_shift)) & 1u) != 0u);
                const float invalid_f = __uint_as_float(kInvalidScoreBits);

                if (quad < 2) {
                    const float ksc0 = s.kbuf.k_scale[pair_buf][ti][local0];
                    const float ksc1 = s.kbuf.k_scale[pair_buf][ti][local1];
                    const int r_loc_e = 2 * (quad & 1);
                    const int r_loc_o = r_loc_e + 1;
                    const int r_even = qg * 4 + r_loc_e;
                    const int r_odd = r_even + 1;
                    const float inv_e = s.w2_inv[r_even];
                    const float inv_o = s.w2_inv[r_odd];
                    const float sc0_e = sanitize_indexer_score(reduced[0] * inv_e * ksc0);
                    const float sc0_o = sanitize_indexer_score(reduced[1] * inv_o * ksc0);
                    const float sc1_e = sanitize_indexer_score(reduced[2] * inv_e * ksc1);
                    const float sc1_o = sanitize_indexer_score(reduced[3] * inv_o * ksc1);
                    const std::uint32_t vr_e = s.vis[r_even];
                    const std::uint32_t vr_o = s.vis[r_odd];
                    s.score_buf[wg][qi][r_loc_e][local0] = (v0 && pos0 < vr_e) ? sc0_e : invalid_f;
                    s.score_buf[wg][qi][r_loc_e][local1] = (v1 && pos1 < vr_e) ? sc1_e : invalid_f;
                    s.score_buf[wg][qi][r_loc_o][local0] = (v0 && pos0 < vr_o) ? sc0_o : invalid_f;
                    s.score_buf[wg][qi][r_loc_o][local1] = (v1 && pos1 < vr_o) ? sc1_o : invalid_f;
                }
                select::named_barrier(2 + wg, 128);

                const int r_loc = warp_in_wg;
                const int rr = qg * 4 + r_loc;
                if (s.row_active[rr]) {
                    const std::int64_t slot_row = slot_base + rr;
                    const std::uint32_t dense_tile = tile - shard_begin;
                    if constexpr (UseFp16) {
                        if (lane < 8) {
                            const float4* sp = reinterpret_cast<const float4*>(s.score_buf[wg][qi][r_loc] + lane * 8);
                            const float4 a = sp[0];
                            const float4 b = sp[1];
                            const uint4 hv = make_uint4(
                                encode_score_fp16x2(a.x, a.y),
                                encode_score_fp16x2(a.z, a.w),
                                encode_score_fp16x2(b.x, b.y),
                                encode_score_fp16x2(b.z, b.w));
                            std::uint16_t* dst = pos_scores_h + slot_row * static_cast<std::int64_t>(pos_stride) +
                                                 static_cast<std::int64_t>(dense_tile * kTilePositions);
                            st_global_wb_hint_u4(reinterpret_cast<uint4*>(dst) + lane, hv, score_l2_hint);
                        }
                        if constexpr (EmitBlk) {
                            if (lane >= 8 && lane < 16) {
                                const int b_loc = lane - 8;
                                const float4* bp = reinterpret_cast<const float4*>(s.score_buf[wg][qi][r_loc] + b_loc * 8);
                                const float4 a = bp[0];
                                const float4 b = bp[1];
                                float mx = -INFINITY;
                                bool any_valid = false;
                                auto upd_mx = [&](float v) {
                                    if (is_valid_score(v)) {
                                        mx = any_valid ? fmaxf(mx, v) : v;
                                        any_valid = true;
                                    }
                                };
                                upd_mx(a.x); upd_mx(a.y); upd_mx(a.z); upd_mx(a.w);
                                upd_mx(b.x); upd_mx(b.y); upd_mx(b.z); upd_mx(b.w);
                                const std::uint32_t blk_global =
                                    tile * kBlocksPerTile + static_cast<std::uint32_t>(b_loc);
                                const std::uint32_t last_blk = (s.vis[rr] - 1u) >> 3;
                                const std::uint16_t b_out_h =
                                    (!any_valid) ? kInvalidScoreFp16
                                                 : ((blk_global == last_blk) ? kPosInfFp16 : encode_score_fp16(mx));
                                std::uint16_t* bdst = blk_scores_h + slot_row * static_cast<std::int64_t>(blk_stride) +
                                                      static_cast<std::int64_t>(dense_tile * kBlocksPerTile);
                                st_global_wb_hint_u16(bdst + b_loc, b_out_h, score_l2_hint);
                            }
                        }
                    } else {
                        if (lane < 16) {
                            const float4 fv = reinterpret_cast<const float4*>(s.score_buf[wg][qi][r_loc])[lane];
                            float* dst = pos_scores_out + slot_row * static_cast<std::int64_t>(pos_stride) +
                                         static_cast<std::int64_t>(dense_tile * kTilePositions);
                            st_global_wb_hint_f4(reinterpret_cast<float4*>(dst) + lane, fv, score_l2_hint);
                        }
                        if constexpr (EmitBlk) {
                            if (lane >= 16 && lane < 24) {
                                const int b_loc = lane - 16;
                                const float4* bp = reinterpret_cast<const float4*>(s.score_buf[wg][qi][r_loc] + b_loc * 8);
                                const float4 a = bp[0];
                                const float4 b = bp[1];
                                float mx = -INFINITY;
                                bool any_valid = false;
                                auto upd_mx = [&](float v) {
                                    if (is_valid_score(v)) {
                                        mx = any_valid ? fmaxf(mx, v) : v;
                                        any_valid = true;
                                    }
                                };
                                upd_mx(a.x); upd_mx(a.y); upd_mx(a.z); upd_mx(a.w);
                                upd_mx(b.x); upd_mx(b.y); upd_mx(b.z); upd_mx(b.w);
                                const std::uint32_t blk_global =
                                    tile * kBlocksPerTile + static_cast<std::uint32_t>(b_loc);
                                const std::uint32_t last_blk = (s.vis[rr] - 1u) >> 3;
                                const float b_out =
                                    (!any_valid) ? invalid_f : ((blk_global == last_blk) ? INFINITY : mx);
                                float* bdst = blk_scores_out + slot_row * static_cast<std::int64_t>(blk_stride) +
                                              static_cast<std::int64_t>(dense_tile * kBlocksPerTile);
                                st_global_wb_hint_f32(bdst + b_loc, b_out, score_l2_hint);
                            }
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// Stage 2: 512-Thread (2 CTAs/SM) Positive-Only 8KB-SMEM Fast Top-K Selector
// grid = (g_wave * 32, IsSource ? 2 : 1), block = 512
//
// Key optimizations:
// 1. Exact 0.0f AND negative (<0.0f) scores skip histogram atomics completely in Pass 1!
// Only strictly positive (>0.0f) scores touch the 2048-bin (8 KB) SMEM histogram.
// 2. n <= 4096 (L20 blk @ 128K TP4!) stays 100% register-resident (8 floats/thread)
// with ZERO L2 re-reads!
// 3. Zero-boundary rows (cnt_gt0 <= keep <= cnt_gt0 + cnt_eq0) bypass find_bin &
// radix_threshold completely, emitting all >0.0f + first (keep - cnt_gt0) zeros!
// 4. Non-zero boundary rows emit `bin > bin1` straight to output and collect ONLY
// `bin == bin1` into 1024-entry SMEM (8 KB union'd with histogram -> ~10 KB SMEM!).
// ============================================================================

__device__ __forceinline__ std::uint32_t bin_gt0_idx(float v) {
    // Caller guarantees v > 0.0f (non-NaN, strictly positive): FP16 bits are in [0x0000..0x7c00].
    return static_cast<std::uint32_t>(__half_as_ushort(__float2half_rn(v))) >> 4;  // [0..1984]
}

__device__ __forceinline__ std::uint32_t bin_lt0_idx(float v) {
    const std::uint32_t b = select::coarse_fp16_bin(v);
    return (b > 2047u) ? 2047u : b;  // [0..2047]
}

__device__ __forceinline__ std::uint32_t bin_gt0_full(float v) {
    // Caller guarantees v > 0.0f (non-NaN, strictly positive): FP16 bits are in [0x0000..0x7c00].
    return 2048u + (static_cast<std::uint32_t>(__half_as_ushort(__float2half_rn(v))) >> 4);  // [2048..4032]
}

__device__ __forceinline__ void find_bin_2048_512(const std::uint32_t* histogram,
                                                  std::uint32_t bin_hi,
                                                  std::uint32_t need,
                                                  int tid,
                                                  std::uint32_t* warp_sums,
                                                  std::uint32_t* bin_out,
                                                  std::uint32_t* above_out) {
    constexpr int kBinsPerThread = 4;  // 2048 / 512
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const std::uint32_t base_bin = bin_hi - 1u - static_cast<std::uint32_t>(tid * kBinsPerThread);
    if (tid == 0) {
        *bin_out = 0u;
        *above_out = 0u;
    }

    std::uint32_t c[kBinsPerThread];
    std::uint32_t tsum = 0u;
#pragma unroll
    for (int i = 0; i < kBinsPerThread; ++i) {
        c[i] = histogram[base_bin - static_cast<std::uint32_t>(i)];
        tsum += c[i];
    }

    std::uint32_t winc = tsum;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const std::uint32_t v = __shfl_up_sync(0xffffffffu, winc, o);
        if (lane >= o) winc += v;
    }
    if (lane == 31) warp_sums[warp] = winc;
    __syncthreads();

    if (warp == 0) {
        const std::uint32_t ws = (lane < 16) ? warp_sums[lane] : 0u;
        std::uint32_t wscan = ws;
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) {
            const std::uint32_t v = __shfl_up_sync(0xffffffffu, wscan, o);
            if (lane >= o) wscan += v;
        }
        if (lane < 16) warp_sums[lane] = wscan - ws;
    }
    __syncthreads();

    const std::uint32_t before = warp_sums[warp] + (winc - tsum);
    if (before < need && need <= before + tsum) {
        std::uint32_t acc = before;
#pragma unroll
        for (int i = 0; i < kBinsPerThread; ++i) {
            if (acc < need && need <= acc + c[i]) {
                *bin_out = base_bin - static_cast<std::uint32_t>(i);
                *above_out = acc;
            }
            acc += c[i];
        }
    }
}

template <int MaxKeep, int HistBins, int CollectCap, bool ToLocalArena>
struct PrefillSelectShared {
    std::uint32_t warp_sums[16];
    union {
        std::uint32_t histogram[HistBins];               // 8 KB (C2) or 16 KB (L20 blk)
        struct {
            std::uint32_t collect_keys[CollectCap];      // 4 KB (C2) or 8 KB (L20)
            std::uint32_t collect_ids[CollectCap];       // 4 KB (C2) or 8 KB (L20)
        } col;
    };
    select::Scratch scratch;                             // 1 KB
    std::uint32_t merged[ToLocalArena ? 1 : MaxKeep];
    std::uint32_t sort_scratch[ToLocalArena ? 1 : MaxKeep];
    std::uint32_t merge_bin;
    std::uint32_t merge_above;
    std::uint32_t merge_cursor;
    std::uint32_t collect_cursor;
    std::uint32_t valid_count;
    std::uint32_t gt0_count;
    std::uint32_t eq0_count;
    std::uint32_t eq0_emitted;
    std::uint32_t group_max_vis;
};

template <int MaxKeep, int HistBins, int CollectCap, bool ToLocalArena>
__device__ void run_prefill_fast_select(PrefillSelectShared<MaxKeep, HistBins, CollectCap, ToLocalArena>& s,
                                        const float* __restrict__ scores,
                                        std::uint32_t n,
                                        std::uint32_t id_base,
                                        std::uint32_t keep,
                                        select::Entry* __restrict__ arena_entries_out,
                                        std::uint32_t* __restrict__ arena_count_out,
                                        std::int32_t* __restrict__ out_row,
                                        std::int32_t* __restrict__ packed_pos_row,
                                        std::int32_t* __restrict__ packed_cnt_out,
                                        int tid,
                                        int lane) {
    const int warp = tid >> 5;
    if (tid == 0) {
        s.merge_cursor = 0u;
        s.collect_cursor = 0u;
        s.valid_count = 0u;
        s.gt0_count = 0u;
        s.eq0_count = 0u;
        s.eq0_emitted = 0u;
    }
    for (int i = tid; i < kSelHistBins; i += kSelThreads) s.histogram[i] = 0u;
    __syncthreads();

    auto emit_winner = [&](bool want, float score, std::uint32_t dense_id) {
        const std::uint32_t mask = __ballot_sync(0xffffffffu, want);
        if (mask) {
            const int leader = __ffs(static_cast<int>(mask)) - 1;
            std::uint32_t base = 0u;
            if (lane == leader) base = atomicAdd(&s.merge_cursor, static_cast<std::uint32_t>(__popc(mask)));
            base = __shfl_sync(0xffffffffu, base, leader);
            if (want) {
                const std::uint32_t o = base + static_cast<std::uint32_t>(__popc(mask & ((1u << lane) - 1u)));
                if (o < keep) {
                    if constexpr (ToLocalArena) {
                        arena_entries_out[o] = select::Entry{score, id_base + dense_id};
                    } else {
                        s.merged[o] = id_base + dense_id;
                    }
                }
            }
        }
    };

    auto finish_output = [&]() {
        __syncthreads();
        const std::uint32_t kept = min(s.merge_cursor, keep);
        if constexpr (ToLocalArena) {
            if (tid == 0) *arena_count_out = kept;
        } else {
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
            if (tid == 0 && packed_cnt_out != nullptr) *packed_cnt_out = static_cast<std::int32_t>(kept);
        }
    };

    const std::uint32_t n_vec = n >> 2;
    const std::uint32_t tail_base = n_vec << 2;
    const float4* scores4 = reinterpret_cast<const float4*>(scores);
    const std::uint32_t padded_v = (n_vec + kSelThreads - 1u) / kSelThreads * kSelThreads;

    // Pass 1: Coalesced float4 scan — native 1-cycle SM90 atomicAdd into lean 8 KB SMEM histogram!
    std::uint32_t local_valid = 0u;
    std::uint32_t local_gt0 = 0u;
    std::uint32_t local_eq0 = 0u;
    for (std::uint32_t vi = static_cast<std::uint32_t>(tid); vi < n_vec; vi += kSelThreads) {
        const float4 fv = __ldg(scores4 + vi);
        const float vals[4] = {fv.x, fv.y, fv.z, fv.w};
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float v = vals[e];
            if (is_valid_score(v)) {
                ++local_valid;
                if (v > 0.0f) {
                    ++local_gt0;
                    atomicAdd(&s.histogram[bin_gt0_idx(v)], 1u);
                } else if (v == 0.0f) {
                    ++local_eq0;
                }
            }
        }
    }
    if (tail_base + static_cast<std::uint32_t>(tid) < n) {
        const float v = __ldg(scores + tail_base + static_cast<std::uint32_t>(tid));
        if (is_valid_score(v)) {
            ++local_valid;
            if (v > 0.0f) {
                ++local_gt0;
                atomicAdd(&s.histogram[bin_gt0_idx(v)], 1u);
            } else if (v == 0.0f) {
                ++local_eq0;
            }
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        local_valid += __shfl_xor_sync(0xffffffffu, local_valid, o);
        local_gt0 += __shfl_xor_sync(0xffffffffu, local_gt0, o);
        local_eq0 += __shfl_xor_sync(0xffffffffu, local_eq0, o);
    }
    if (lane == 0) {
        if (local_valid) atomicAdd(&s.valid_count, local_valid);
        if (local_gt0) atomicAdd(&s.gt0_count, local_gt0);
        if (local_eq0) atomicAdd(&s.eq0_count, local_eq0);
    }
    __syncthreads();

    const std::uint32_t total_valid = s.valid_count;
    const std::uint32_t total_gt0 = s.gt0_count;
    const std::uint32_t total_eq0 = s.eq0_count;

    if (total_valid == 0u) {
        finish_output();
        return;
    }

    if (total_valid <= keep) {
        for (std::uint32_t vi = static_cast<std::uint32_t>(tid); vi < padded_v; vi += kSelThreads) {
            float vals[4] = {
                __uint_as_float(kInvalidScoreBits), __uint_as_float(kInvalidScoreBits),
                __uint_as_float(kInvalidScoreBits), __uint_as_float(kInvalidScoreBits)};
            if (vi < n_vec) {
                const float4 fv = __ldg(scores4 + vi);
                vals[0] = fv.x; vals[1] = fv.y; vals[2] = fv.z; vals[3] = fv.w;
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const bool ok = (vi < n_vec) && is_valid_score(vals[e]);
                emit_winner(ok, vals[e], (vi << 2) + static_cast<std::uint32_t>(e));
            }
        }
        if (tail_base < n) {
            const std::uint32_t idx = tail_base + static_cast<std::uint32_t>(tid);
            const float v = (idx < n) ? __ldg(scores + idx) : __uint_as_float(kInvalidScoreBits);
            emit_winner((idx < n) && is_valid_score(v), v, idx);
        }
        finish_output();
        return;
    }

    if (total_gt0 <= keep && total_gt0 + total_eq0 >= keep) {
        const std::uint32_t need_eq0 = keep - total_gt0;
        std::uint32_t eq0_done = 0u;
        constexpr std::uint32_t kStepElems = kSelThreads * 4u;
        for (std::uint32_t blk_base = 0u; blk_base < n; blk_base += kStepElems) {
            const std::uint32_t vi = (blk_base >> 2) + static_cast<std::uint32_t>(tid);
            float vals[4] = {
                __uint_as_float(kInvalidScoreBits), __uint_as_float(kInvalidScoreBits),
                __uint_as_float(kInvalidScoreBits), __uint_as_float(kInvalidScoreBits)};
            std::uint32_t eq0_mask = 0u;
            if (vi < n_vec) {
                const float4 fv = __ldg(scores4 + vi);
                vals[0] = fv.x; vals[1] = fv.y; vals[2] = fv.z; vals[3] = fv.w;
            } else {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const std::uint32_t idx = (vi << 2) + static_cast<std::uint32_t>(e);
                    if (idx < n) vals[e] = __ldg(scores + idx);
                }
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const std::uint32_t idx = (vi << 2) + static_cast<std::uint32_t>(e);
                const bool valid = (idx < n) && is_valid_score(vals[e]);
                emit_winner(valid && (vals[e] > 0.0f), vals[e], idx);
                if (valid && (vals[e] == 0.0f)) eq0_mask |= (1u << e);
            }
            if (eq0_done < need_eq0) {
                const std::uint32_t my_eq0 = static_cast<std::uint32_t>(__popc(eq0_mask));
                std::uint32_t winc = my_eq0;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const std::uint32_t v = __shfl_up_sync(0xffffffffu, winc, o);
                    if (lane >= o) winc += v;
                }
                if (lane == 31) s.warp_sums[warp] = winc;
                __syncthreads();
                if (warp == 0) {
                    const std::uint32_t ws = (lane < 16) ? s.warp_sums[lane] : 0u;
                    std::uint32_t wscan = ws;
#pragma unroll
                    for (int o = 1; o < 16; o <<= 1) {
                        const std::uint32_t v = __shfl_up_sync(0xffffffffu, wscan, o);
                        if (lane >= o) wscan += v;
                    }
                    if (lane < 16) s.warp_sums[lane] = wscan - ws;
                    if (lane == 15) s.eq0_emitted = wscan;
                }
                __syncthreads();
                const std::uint32_t blk_eq0 = s.eq0_emitted;
                if (blk_eq0 > 0u) {
                    std::uint32_t rank = eq0_done + s.warp_sums[warp] + (winc - my_eq0);
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const bool is_z = ((eq0_mask >> e) & 1u) != 0u;
                        const bool take = is_z && (rank < need_eq0);
                        emit_winner(take, 0.0f, (vi << 2) + static_cast<std::uint32_t>(e));
                        if (is_z) ++rank;
                    }
                    eq0_done += blk_eq0;
                }
                __syncthreads();
            }
        }
        finish_output();
        return;
    }

    const bool in_pos_half = (total_gt0 > keep);
    if (!in_pos_half) {
        for (int i = tid; i < kSelHistBins; i += kSelThreads) s.histogram[i] = 0u;
        __syncthreads();
        for (std::uint32_t vi = static_cast<std::uint32_t>(tid); vi < n_vec; vi += kSelThreads) {
            const float4 fv = __ldg(scores4 + vi);
            const float vals[4] = {fv.x, fv.y, fv.z, fv.w};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                if (__float_as_uint(vals[e]) != kInvalidScoreBits && vals[e] < 0.0f) {
                    atomicAdd(&s.histogram[bin_lt0_idx(vals[e])], 1u);
                }
            }
        }
        if (tail_base + static_cast<std::uint32_t>(tid) < n) {
            const float v = __ldg(scores + tail_base + static_cast<std::uint32_t>(tid));
            if (__float_as_uint(v) != kInvalidScoreBits && v < 0.0f) {
                atomicAdd(&s.histogram[bin_lt0_idx(v)], 1u);
            }
        }
        __syncthreads();
    }

    const std::uint32_t need = in_pos_half ? keep : (keep - total_gt0 - total_eq0);
    find_bin_2048_512(s.histogram, 2048u, need, tid, s.warp_sums, &s.merge_bin, &s.merge_above);
    __syncthreads();
    const std::uint32_t bin1 = s.merge_bin;
    const std::uint32_t in_bin1 = s.histogram[bin1];
    __syncthreads();

    const bool collect_boundary = (in_bin1 <= CollectCap);

    // Fast 4-element bitmask Pass 2: 1 single __any_sync skips ~95% of empty float4 iterations!
    for (std::uint32_t vi = static_cast<std::uint32_t>(tid); vi < padded_v; vi += kSelThreads) {
        float vals[4] = {
            __uint_as_float(kInvalidScoreBits), __uint_as_float(kInvalidScoreBits),
            __uint_as_float(kInvalidScoreBits), __uint_as_float(kInvalidScoreBits)};
        std::uint32_t gt_mask = 0u;
        std::uint32_t eq_mask = 0u;
        if (vi < n_vec) {
            const float4 fv = __ldg(scores4 + vi);
            vals[0] = fv.x; vals[1] = fv.y; vals[2] = fv.z; vals[3] = fv.w;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float v = vals[e];
                if (is_valid_score(v)) {
                    if (in_pos_half) {
                        if (v > 0.0f) {
                            const std::uint32_t b = bin_gt0_idx(v);
                            if (b > bin1) gt_mask |= (1u << e);
                            else if (b == bin1) eq_mask |= (1u << e);
                        }
                    } else {
                        if (v >= 0.0f) {
                            gt_mask |= (1u << e);
                        } else {
                            const std::uint32_t b = bin_lt0_idx(v);
                            if (b > bin1) gt_mask |= (1u << e);
                            else if (b == bin1) eq_mask |= (1u << e);
                        }
                    }
                }
            }
        }
        if (__any_sync(0xffffffffu, gt_mask != 0u)) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                emit_winner(((gt_mask >> e) & 1u) != 0u, vals[e], (vi << 2) + static_cast<std::uint32_t>(e));
            }
        }
        if (collect_boundary && __any_sync(0xffffffffu, eq_mask != 0u)) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const bool on_b = ((eq_mask >> e) & 1u) != 0u;
                const std::uint32_t bmask = __ballot_sync(0xffffffffu, on_b);
                if (bmask) {
                    const int leader = __ffs(static_cast<int>(bmask)) - 1;
                    std::uint32_t base = 0u;
                    if (lane == leader) base = atomicAdd(&s.collect_cursor, static_cast<std::uint32_t>(__popc(bmask)));
                    base = __shfl_sync(0xffffffffu, base, leader);
                    if (on_b) {
                        const std::uint32_t o = base + static_cast<std::uint32_t>(__popc(bmask & ((1u << lane) - 1u)));
                        if (o < CollectCap) {
                            s.col.collect_keys[o] = select::order_key(vals[e]);
                            s.col.collect_ids[o] = (vi << 2) + static_cast<std::uint32_t>(e);
                        }
                    }
                }
            }
        }
    }
    if (tail_base < n) {
        const std::uint32_t idx = tail_base + static_cast<std::uint32_t>(tid);
        const float v = (idx < n) ? __ldg(scores + idx) : __uint_as_float(kInvalidScoreBits);
        bool strict_above = false;
        bool on_boundary = false;
        if ((idx < n) && is_valid_score(v)) {
            if (in_pos_half) {
                if (v > 0.0f) {
                    const std::uint32_t b = bin_gt0_idx(v);
                    strict_above = (b > bin1);
                    on_boundary = (b == bin1);
                }
            } else {
                if (v >= 0.0f) {
                    strict_above = true;
                } else {
                    const std::uint32_t b = bin_lt0_idx(v);
                    strict_above = (b > bin1);
                    on_boundary = (b == bin1);
                }
            }
        }
        emit_winner(strict_above, v, idx);
        if (collect_boundary) {
            const std::uint32_t bmask = __ballot_sync(0xffffffffu, on_boundary);
            if (bmask) {
                const int leader = __ffs(static_cast<int>(bmask)) - 1;
                std::uint32_t base = 0u;
                if (lane == leader) base = atomicAdd(&s.collect_cursor, static_cast<std::uint32_t>(__popc(bmask)));
                base = __shfl_sync(0xffffffffu, base, leader);
                if (on_boundary) {
                    const std::uint32_t o = base + static_cast<std::uint32_t>(__popc(bmask & ((1u << lane) - 1u)));
                    if (o < CollectCap) {
                        s.col.collect_keys[o] = select::order_key(v);
                        s.col.collect_ids[o] = idx;
                    }
                }
            }
        }
    }
    __syncthreads();

    const std::uint32_t rem = keep - min(s.merge_cursor, keep);
    if (rem > 0u) {
        if (collect_boundary) {
            const std::uint32_t collected = s.collect_cursor;
            constexpr int kCollectPerThread = CollectCap / kSelThreads;
            std::uint32_t c_key[kCollectPerThread];
            std::uint32_t c_id[kCollectPerThread];
#pragma unroll
            for (int j = 0; j < kCollectPerThread; ++j) {
                const std::uint32_t idx = static_cast<std::uint32_t>(tid + j * kSelThreads);
                if (idx < collected) {
                    c_key[j] = s.col.collect_keys[idx];
                    c_id[j] = s.col.collect_ids[idx];
                } else {
                    c_key[j] = 0u;
                    c_id[j] = 0u;
                }
            }
            select::Threshold th{0u, 0xffffffffu};
            if (collected > rem) {
                th = select::register_threshold<kCollectPerThread>(
                    c_key, c_id, rem, s.scratch, tid, kSelThreads, 0);
            }
            __syncthreads();
#pragma unroll
            for (int j = 0; j < kCollectPerThread; ++j) {
                const bool want = (c_key[j] != 0u) && (collected <= rem || select::kept(c_key[j], c_id[j], th));
                emit_winner(want, want ? select::key_score(c_key[j]) : 0.0f, c_id[j]);
            }
        } else {
            auto in_bin_check = [&](float v) -> bool {
                if (!is_valid_score(v)) return false;
                if (in_pos_half) return (v > 0.0f) && (bin_gt0_idx(v) == bin1);
                return (v < 0.0f) && (bin_lt0_idx(v) == bin1);
            };
            auto key_at = [&](std::uint32_t i) -> std::uint32_t {
                const float v = __ldg(scores + i);
                return in_bin_check(v) ? select::order_key(v) : 0u;
            };
            auto pos_at = [&](std::uint32_t i) { return i; };
            const select::Threshold th =
                select::radix_threshold(n, rem, key_at, pos_at, s.scratch, tid, kSelThreads, 0);
            __syncthreads();
            const std::uint32_t padded_n = (n + kSelThreads - 1u) / kSelThreads * kSelThreads;
            for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < padded_n; i += kSelThreads) {
                bool want = false;
                float v = 0.0f;
                if (i < n) {
                    v = __ldg(scores + i);
                    if (in_bin_check(v)) {
                        want = select::kept(select::order_key(v), i, th);
                    }
                }
                emit_winner(want, v, i);
            }
        }
    }
    finish_output();
}

// Compute 8-token block max directly from L2-resident pos_scores (pinning last_blk to +INF).
__device__ __forceinline__ float load_blk_max_from_pos(const float* __restrict__ pos_scores,
                                                       std::uint32_t n_pos,
                                                       std::uint32_t b_idx,
                                                       std::uint32_t blk_base,
                                                       std::uint32_t last_blk) {
    const std::uint32_t p0 = b_idx << 3;
    float mx = -INFINITY;
    if (p0 + 8u <= n_pos) {
        const float4* p4 = reinterpret_cast<const float4*>(pos_scores + p0);
        const float4 a = __ldg(p4);
        const float4 b = __ldg(p4 + 1);
        if (is_valid_score(a.x)) mx = fmaxf(mx, a.x);
        if (is_valid_score(a.y)) mx = fmaxf(mx, a.y);
        if (is_valid_score(a.z)) mx = fmaxf(mx, a.z);
        if (is_valid_score(a.w)) mx = fmaxf(mx, a.w);
        if (is_valid_score(b.x)) mx = fmaxf(mx, b.x);
        if (is_valid_score(b.y)) mx = fmaxf(mx, b.y);
        if (is_valid_score(b.z)) mx = fmaxf(mx, b.z);
        if (is_valid_score(b.w)) mx = fmaxf(mx, b.w);
    } else {
        for (std::uint32_t e = 0u; e < 8u; ++e) {
            const std::uint32_t idx = p0 + e;
            if (idx < n_pos) {
                const float v = __ldg(pos_scores + idx);
                if (is_valid_score(v)) mx = fmaxf(mx, v);
            }
        }
    }
    if (mx == -INFINITY) return __uint_as_float(kInvalidScoreBits);
    return (blk_base + b_idx == last_blk) ? INFINITY : mx;
}

// L20 Layer-20 exact top-2048 block selector!
// When `blk_scores != nullptr` (emitted coalesced by Stage 1 from SMEM!), reads 1/8th the
// memory via 100% coalesced `float4` loads (2 loads/thread for 4096 blocks!) with warp-aggregated
// `__match_any_sync` histogramming. Falls back to `load_blk_max_from_pos` if `blk_scores == nullptr`.
template <bool ToLocalArena>
__device__ void run_prefill_fast_select_blk_from_pos(
    PrefillSelectShared<kMaxCandidateBlocks, 4096, 2048, ToLocalArena>& s,
    const float* __restrict__ pos_scores,
    const float* __restrict__ blk_scores,
    std::uint32_t n_pos,
    std::uint32_t n_blk,
    std::uint32_t blk_base,
    std::uint32_t last_blk,
    std::uint32_t keep,
    select::Entry* __restrict__ arena_entries_out,
    std::uint32_t* __restrict__ arena_count_out,
    std::int32_t* __restrict__ out_row,
    int tid,
    int lane) {
    const int warp = tid >> 5;
    if (tid == 0) {
        s.merge_cursor = 0u;
        s.collect_cursor = 0u;
        s.valid_count = 0u;
        s.gt0_count = 0u;
        s.eq0_count = 0u;
        s.eq0_emitted = 0u;
    }
    for (int i = tid; i < 4096; i += kSelThreads) s.histogram[i] = 0u;
    __syncthreads();

    auto emit_winner = [&](bool want, float score, std::uint32_t dense_blk) {
        const std::uint32_t mask = __ballot_sync(0xffffffffu, want);
        if (mask) {
            const int leader = __ffs(static_cast<int>(mask)) - 1;
            std::uint32_t base = 0u;
            if (lane == leader) base = atomicAdd(&s.merge_cursor, static_cast<std::uint32_t>(__popc(mask)));
            base = __shfl_sync(0xffffffffu, base, leader);
            if (want) {
                const std::uint32_t o = base + static_cast<std::uint32_t>(__popc(mask & ((1u << lane) - 1u)));
                if (o < keep) {
                    if constexpr (ToLocalArena) {
                        arena_entries_out[o] = select::Entry{score, blk_base + dense_blk};
                    } else {
                        s.merged[o] = blk_base + dense_blk;
                    }
                }
            }
        }
    };

    auto finish_output = [&]() {
        __syncthreads();
        const std::uint32_t kept = min(s.merge_cursor, keep);
        if constexpr (ToLocalArena) {
            if (tid == 0) *arena_count_out = kept;
        } else {
            select::cta_sort<kMaxCandidateBlocks>(s.merged, s.sort_scratch, kept, tid, kSelThreads, 0);
            for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < keep; i += kSelThreads) {
                out_row[i] = (i < kept) ? static_cast<std::int32_t>(s.merged[i]) : -1;
            }
        }
    };

    // Fast 1-pass register-resident path for n_blk <= 4096 (2 coalesced float4 loads/thread!).
    if (n_blk <= 4096u) {
        float r_val[8];
        std::uint32_t local_valid = 0u;
        std::uint32_t local_gt0 = 0u;
        std::uint32_t local_eq0 = 0u;
        const float4* blk4 = reinterpret_cast<const float4*>(blk_scores);
#pragma unroll
        for (int it4 = 0; it4 < 2; ++it4) {
            const std::uint32_t vi = static_cast<std::uint32_t>(it4 * kSelThreads + tid);
            const std::uint32_t b0 = vi << 2;
            float fv_arr[4] = {
                __uint_as_float(kInvalidScoreBits), __uint_as_float(kInvalidScoreBits),
                __uint_as_float(kInvalidScoreBits), __uint_as_float(kInvalidScoreBits)};
            if (blk_scores != nullptr) {
                if (b0 + 4u <= n_blk) {
                    const float4 fv = __ldg(blk4 + vi);
                    fv_arr[0] = fv.x; fv_arr[1] = fv.y; fv_arr[2] = fv.z; fv_arr[3] = fv.w;
                } else {
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        if (b0 + static_cast<std::uint32_t>(e) < n_blk) {
                            fv_arr[e] = __ldg(blk_scores + b0 + static_cast<std::uint32_t>(e));
                        }
                    }
                }
            } else {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const std::uint32_t bi = b0 + static_cast<std::uint32_t>(e);
                    if (bi < n_blk) {
                        fv_arr[e] = load_blk_max_from_pos(pos_scores, n_pos, bi, blk_base, last_blk);
                    }
                }
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float v = fv_arr[e];
                r_val[it4 * 4 + e] = v;
                if (is_valid_score(v)) {
                    ++local_valid;
                    if (v == 0.0f) {
                        ++local_eq0;
                    } else if (v > 0.0f) {
                        ++local_gt0;
                        atomicAdd(&s.histogram[bin_gt0_full(v)], 1u);
                    } else {
                        atomicAdd(&s.histogram[bin_lt0_idx(v)], 1u);
                    }
                }
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            local_valid += __shfl_xor_sync(0xffffffffu, local_valid, o);
            local_gt0 += __shfl_xor_sync(0xffffffffu, local_gt0, o);
            local_eq0 += __shfl_xor_sync(0xffffffffu, local_eq0, o);
        }
        if (lane == 0) {
            if (local_valid) atomicAdd(&s.valid_count, local_valid);
            if (local_gt0) atomicAdd(&s.gt0_count, local_gt0);
            if (local_eq0) atomicAdd(&s.eq0_count, local_eq0);
        }
        __syncthreads();

        const std::uint32_t total_valid = s.valid_count;
        const std::uint32_t total_gt0 = s.gt0_count;
        const std::uint32_t total_eq0 = s.eq0_count;

        if (total_valid == 0u) {
            finish_output();
            return;
        }
        if (total_valid <= keep) {
#pragma unroll
            for (int it4 = 0; it4 < 2; ++it4) {
                const std::uint32_t b0 = static_cast<std::uint32_t>(it4 * kSelThreads + tid) << 2;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float v = r_val[it4 * 4 + e];
                    emit_winner(is_valid_score(v), v, b0 + static_cast<std::uint32_t>(e));
                }
            }
            finish_output();
            return;
        }
        if (total_gt0 <= keep && total_gt0 + total_eq0 >= keep) {
            const std::uint32_t need_eq0 = keep - total_gt0;
            std::uint32_t eq0_done = 0u;
#pragma unroll
            for (int it4 = 0; it4 < 2; ++it4) {
                const std::uint32_t b0 = static_cast<std::uint32_t>(it4 * kSelThreads + tid) << 2;
                std::uint32_t eq0_mask = 0u;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float v = r_val[it4 * 4 + e];
                    const bool ok = is_valid_score(v);
                    emit_winner(ok && (v > 0.0f), v, b0 + static_cast<std::uint32_t>(e));
                    if (ok && (v == 0.0f)) eq0_mask |= (1u << e);
                }
                if (eq0_done < need_eq0) {
                    const std::uint32_t my_eq0 = static_cast<std::uint32_t>(__popc(eq0_mask));
                    std::uint32_t winc = my_eq0;
#pragma unroll
                    for (int o = 1; o < 32; o <<= 1) {
                        const std::uint32_t pv = __shfl_up_sync(0xffffffffu, winc, o);
                        if (lane >= o) winc += pv;
                    }
                    if (lane == 31) s.warp_sums[warp] = winc;
                    __syncthreads();
                    if (warp == 0) {
                        const std::uint32_t ws = (lane < 16) ? s.warp_sums[lane] : 0u;
                        std::uint32_t wscan = ws;
#pragma unroll
                        for (int o = 1; o < 16; o <<= 1) {
                            const std::uint32_t pv = __shfl_up_sync(0xffffffffu, wscan, o);
                            if (lane >= o) wscan += pv;
                        }
                        if (lane < 16) s.warp_sums[lane] = wscan - ws;
                        if (lane == 15) s.eq0_emitted = wscan;
                    }
                    __syncthreads();
                    const std::uint32_t blk_eq0 = s.eq0_emitted;
                    if (blk_eq0 > 0u) {
                        std::uint32_t rank = eq0_done + s.warp_sums[warp] + (winc - my_eq0);
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            const bool is_z = ((eq0_mask >> e) & 1u) != 0u;
                            emit_winner(is_z && (rank < need_eq0), 0.0f, b0 + static_cast<std::uint32_t>(e));
                            if (is_z) ++rank;
                        }
                        eq0_done += blk_eq0;
                    }
                    __syncthreads();
                }
            }
            finish_output();
            return;
        }

        const bool in_pos_half = (total_gt0 > keep);
        const std::uint32_t need = in_pos_half ? keep : (keep - total_gt0 - total_eq0);
        find_bin_2048_512(s.histogram, in_pos_half ? 4096u : 2048u, need, tid, s.warp_sums, &s.merge_bin, &s.merge_above);
        __syncthreads();
        const std::uint32_t bin1 = s.merge_bin;
        const std::uint32_t in_bin1 = s.histogram[bin1];
        __syncthreads();

        const bool collect_boundary = (in_bin1 <= 2048u);
#pragma unroll
        for (int it4 = 0; it4 < 2; ++it4) {
            const std::uint32_t b0 = static_cast<std::uint32_t>(it4 * kSelThreads + tid) << 2;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const std::uint32_t b_idx = b0 + static_cast<std::uint32_t>(e);
                const float v = r_val[it4 * 4 + e];
                bool strict_above = false;
                bool on_boundary = false;
                if (is_valid_score(v)) {
                    if (in_pos_half) {
                        if (v > 0.0f) {
                            const std::uint32_t b = bin_gt0_full(v);
                            strict_above = (b > bin1);
                            on_boundary = (b == bin1);
                        }
                    } else {
                        if (v >= 0.0f) {
                            strict_above = true;
                        } else {
                            const std::uint32_t b = bin_lt0_idx(v);
                            strict_above = (b > bin1);
                            on_boundary = (b == bin1);
                        }
                    }
                }
                emit_winner(strict_above, v, b_idx);
                if (collect_boundary) {
                    const std::uint32_t bmask = __ballot_sync(0xffffffffu, on_boundary);
                    if (bmask) {
                        const int leader = __ffs(static_cast<int>(bmask)) - 1;
                        std::uint32_t base = 0u;
                        if (lane == leader) base = atomicAdd(&s.collect_cursor, static_cast<std::uint32_t>(__popc(bmask)));
                        base = __shfl_sync(0xffffffffu, base, leader);
                        if (on_boundary) {
                            const std::uint32_t o = base + static_cast<std::uint32_t>(__popc(bmask & ((1u << lane) - 1u)));
                            if (o < 2048u) {
                                s.col.collect_keys[o] = select::order_key(v);
                                s.col.collect_ids[o] = b_idx;
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();

        const std::uint32_t rem = keep - min(s.merge_cursor, keep);
        if (rem > 0u) {
            if (collect_boundary) {
                const std::uint32_t collected = s.collect_cursor;
                constexpr int kPer = 4;  // 2048 / 512
                std::uint32_t c_key[kPer];
                std::uint32_t c_id[kPer];
#pragma unroll
                for (int j = 0; j < kPer; ++j) {
                    const std::uint32_t idx = static_cast<std::uint32_t>(tid + j * kSelThreads);
                    if (idx < collected) {
                        c_key[j] = s.col.collect_keys[idx];
                        c_id[j] = s.col.collect_ids[idx];
                    } else {
                        c_key[j] = 0u;
                        c_id[j] = 0u;
                    }
                }
                select::Threshold th{0u, 0xffffffffu};
                if (collected > rem) {
                    th = select::register_threshold<kPer>(c_key, c_id, rem, s.scratch, tid, kSelThreads, 0);
                }
                __syncthreads();
#pragma unroll
                for (int j = 0; j < kPer; ++j) {
                    const bool want = (c_key[j] != 0u) && (collected <= rem || select::kept(c_key[j], c_id[j], th));
                    emit_winner(want, want ? select::key_score(c_key[j]) : 0.0f, c_id[j]);
                }
            } else {
                std::uint32_t b_key[8];
                std::uint32_t b_id[8];
#pragma unroll
                for (int it4 = 0; it4 < 2; ++it4) {
                    const std::uint32_t b0 = static_cast<std::uint32_t>(it4 * kSelThreads + tid) << 2;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int slot = it4 * 4 + e;
                        const std::uint32_t b_idx = b0 + static_cast<std::uint32_t>(e);
                        const float v = r_val[slot];
                        bool ok_b = false;
                        if (is_valid_score(v)) {
                            ok_b = in_pos_half ? ((v > 0.0f) && (bin_gt0_full(v) == bin1))
                                               : ((v < 0.0f) && (bin_lt0_idx(v) == bin1));
                        }
                        b_key[slot] = ok_b ? select::order_key(v) : 0u;
                        b_id[slot] = b_idx;
                    }
                }
                const select::Threshold th =
                    select::register_threshold<8>(b_key, b_id, rem, s.scratch, tid, kSelThreads, 0);
                __syncthreads();
#pragma unroll
                for (int it = 0; it < 8; ++it) {
                    const bool want = (b_key[it] != 0u) && select::kept(b_key[it], b_id[it], th);
                    emit_winner(want, r_val[it], b_id[it]);
                }
            }
        }
        finish_output();
        return;
    }

    auto read_blk = [&](std::uint32_t b_idx) -> float {
        if (blk_scores != nullptr) return __ldg(blk_scores + b_idx);
        return load_blk_max_from_pos(pos_scores, n_pos, b_idx, blk_base, last_blk);
    };

    // Streaming fallback for n_blk > 4096 (e.g. TP1 @ 128K where n_blk = 16384).
    const std::uint32_t padded_b = (n_blk + kSelThreads - 1u) / kSelThreads * kSelThreads;
    std::uint32_t local_valid = 0u, local_gt0 = 0u, local_eq0 = 0u;
    for (std::uint32_t b_idx = static_cast<std::uint32_t>(tid); b_idx < n_blk; b_idx += kSelThreads) {
        const float v = read_blk(b_idx);
        if (is_valid_score(v)) {
            ++local_valid;
            if (v == 0.0f) ++local_eq0;
            else if (v > 0.0f) { ++local_gt0; atomicAdd(&s.histogram[bin_gt0_full(v)], 1u); }
            else atomicAdd(&s.histogram[bin_lt0_idx(v)], 1u);
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        local_valid += __shfl_xor_sync(0xffffffffu, local_valid, o);
        local_gt0 += __shfl_xor_sync(0xffffffffu, local_gt0, o);
        local_eq0 += __shfl_xor_sync(0xffffffffu, local_eq0, o);
    }
    if (lane == 0) {
        if (local_valid) atomicAdd(&s.valid_count, local_valid);
        if (local_gt0) atomicAdd(&s.gt0_count, local_gt0);
        if (local_eq0) atomicAdd(&s.eq0_count, local_eq0);
    }
    __syncthreads();

    const std::uint32_t total_valid = s.valid_count;
    const std::uint32_t total_gt0 = s.gt0_count;
    const std::uint32_t total_eq0 = s.eq0_count;
    if (total_valid == 0u) { finish_output(); return; }
    if (total_valid <= keep) {
        for (std::uint32_t b_idx = static_cast<std::uint32_t>(tid); b_idx < padded_b; b_idx += kSelThreads) {
            const float v = (b_idx < n_blk) ? read_blk(b_idx) : __uint_as_float(kInvalidScoreBits);
            emit_winner((b_idx < n_blk) && is_valid_score(v), v, b_idx);
        }
        finish_output();
        return;
    }
    if (total_gt0 <= keep && total_gt0 + total_eq0 >= keep) {
        const std::uint32_t need_eq0 = keep - total_gt0;
        std::uint32_t eq0_done = 0u;
        for (std::uint32_t base_b = 0u; base_b < n_blk; base_b += kSelThreads) {
            const std::uint32_t b_idx = base_b + static_cast<std::uint32_t>(tid);
            const float v = (b_idx < n_blk) ? read_blk(b_idx) : __uint_as_float(kInvalidScoreBits);
            const bool ok = (b_idx < n_blk) && is_valid_score(v);
            emit_winner(ok && (v > 0.0f), v, b_idx);
            if (eq0_done < need_eq0) {
                const bool is_z = ok && (v == 0.0f);
                const std::uint32_t zmask = __ballot_sync(0xffffffffu, is_z);
                if (lane == 31) s.warp_sums[warp] = static_cast<std::uint32_t>(__popc(zmask));
                __syncthreads();
                if (warp == 0) {
                    const std::uint32_t ws = (lane < 16) ? s.warp_sums[lane] : 0u;
                    std::uint32_t wscan = ws;
#pragma unroll
                    for (int o = 1; o < 16; o <<= 1) {
                        const std::uint32_t pv = __shfl_up_sync(0xffffffffu, wscan, o);
                        if (lane >= o) wscan += pv;
                    }
                    if (lane < 16) s.warp_sums[lane] = wscan - ws;
                    if (lane == 15) s.eq0_emitted = wscan;
                }
                __syncthreads();
                const std::uint32_t blk_eq0 = s.eq0_emitted;
                if (blk_eq0 > 0u) {
                    const std::uint32_t rank =
                        eq0_done + s.warp_sums[warp] + static_cast<std::uint32_t>(__popc(zmask & ((1u << lane) - 1u)));
                    emit_winner(is_z && (rank < need_eq0), 0.0f, b_idx);
                    eq0_done += blk_eq0;
                }
                __syncthreads();
            }
        }
        finish_output();
        return;
    }

    const bool in_pos_half = (total_gt0 > keep);
    const std::uint32_t need = in_pos_half ? keep : (keep - total_gt0 - total_eq0);
    find_bin_2048_512(s.histogram, in_pos_half ? 4096u : 2048u, need, tid, s.warp_sums, &s.merge_bin, &s.merge_above);
    __syncthreads();
    const std::uint32_t bin1 = s.merge_bin;
    const std::uint32_t in_bin1 = s.histogram[bin1];
    __syncthreads();
    const bool collect_boundary = (in_bin1 <= 2048u);

    for (std::uint32_t b_idx = static_cast<std::uint32_t>(tid); b_idx < padded_b; b_idx += kSelThreads) {
        const float v = (b_idx < n_blk) ? read_blk(b_idx) : __uint_as_float(kInvalidScoreBits);
        bool strict_above = false, on_boundary = false;
        if (b_idx < n_blk && is_valid_score(v)) {
            if (in_pos_half) {
                if (v > 0.0f) { const std::uint32_t b = bin_gt0_full(v); strict_above = (b > bin1); on_boundary = (b == bin1); }
            } else {
                if (v >= 0.0f) strict_above = true;
                else { const std::uint32_t b = bin_lt0_idx(v); strict_above = (b > bin1); on_boundary = (b == bin1); }
            }
        }
        emit_winner(strict_above, v, b_idx);
        if (collect_boundary) {
            const std::uint32_t bmask = __ballot_sync(0xffffffffu, on_boundary);
            if (bmask) {
                const int leader = __ffs(static_cast<int>(bmask)) - 1;
                std::uint32_t base = 0u;
                if (lane == leader) base = atomicAdd(&s.collect_cursor, static_cast<std::uint32_t>(__popc(bmask)));
                base = __shfl_sync(0xffffffffu, base, leader);
                if (on_boundary) {
                    const std::uint32_t o = base + static_cast<std::uint32_t>(__popc(bmask & ((1u << lane) - 1u)));
                    if (o < 2048u) { s.col.collect_keys[o] = select::order_key(v); s.col.collect_ids[o] = b_idx; }
                }
            }
        }
    }
    __syncthreads();
    const std::uint32_t rem = keep - min(s.merge_cursor, keep);
    if (rem > 0u) {
        if (collect_boundary) {
            const std::uint32_t collected = s.collect_cursor;
            std::uint32_t c_key[4], c_id[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const std::uint32_t idx = static_cast<std::uint32_t>(tid + j * kSelThreads);
                c_key[j] = (idx < collected) ? s.col.collect_keys[idx] : 0u;
                c_id[j] = (idx < collected) ? s.col.collect_ids[idx] : 0u;
            }
            select::Threshold th{0u, 0xffffffffu};
            if (collected > rem) th = select::register_threshold<4>(c_key, c_id, rem, s.scratch, tid, kSelThreads, 0);
            __syncthreads();
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const bool want = (c_key[j] != 0u) && (collected <= rem || select::kept(c_key[j], c_id[j], th));
                emit_winner(want, want ? select::key_score(c_key[j]) : 0.0f, c_id[j]);
            }
        } else {
            auto in_bin_check = [&](float v) -> bool {
                if (!is_valid_score(v)) return false;
                return in_pos_half ? ((v > 0.0f) && (bin_gt0_full(v) == bin1))
                                   : ((v < 0.0f) && (bin_lt0_idx(v) == bin1));
            };
            auto key_at = [&](std::uint32_t i) -> std::uint32_t {
                const float v = read_blk(i);
                return in_bin_check(v) ? select::order_key(v) : 0u;
            };
            auto pos_at = [&](std::uint32_t i) { return i; };
            const select::Threshold th = select::radix_threshold(n_blk, rem, key_at, pos_at, s.scratch, tid, kSelThreads, 0);
            __syncthreads();
            for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < padded_b; i += kSelThreads) {
                bool want = false;
                float v = 0.0f;
                if (i < n_blk) {
                    v = read_blk(i);
                    if (in_bin_check(v)) want = select::kept(select::order_key(v), i, th);
                }
                emit_winner(want, v, i);
            }
        }
    }
    finish_output();
}

template <bool BlkOnly, bool ToLocalArena>
__global__ void __launch_bounds__(kSelThreads, 2)
prefill_fast_select_scores_kernel(const __grid_constant__ IndexerFullScanParams p,
                                  const uint2* __restrict__ groups,
                                  const std::uint32_t* __restrict__ group_count,
                                  std::int32_t g_start,
                                  const float* __restrict__ pos_scores,
                                  std::int32_t pos_stride,
                                  const float* __restrict__ blk_scores,
                                  std::int32_t blk_stride,
                                  select::Entry* __restrict__ loc_pos_entries,
                                  std::uint32_t* __restrict__ loc_pos_counts,
                                  select::Entry* __restrict__ loc_blk_entries,
                                  std::uint32_t* __restrict__ loc_blk_counts,
                                  std::uint32_t* __restrict__ direct_blk_counts) {
    constexpr int kMaxKeep = BlkOnly ? kMaxCandidateBlocks : kTopK;
    constexpr int kHistBins = BlkOnly ? 4096 : 2048;
    constexpr int kColCap = BlkOnly ? 2048 : 4096;  // Avoids 9-pass radix_threshold fallback even at n=32K (L20 128K TP4)!
    using Shared = PrefillSelectShared<kMaxKeep, kHistBins, kColCap, ToLocalArena>;

    const std::uint32_t slot = blockIdx.x;
    const std::uint32_t g_local = slot >> 5;
    const int rr = static_cast<int>(slot & 31u);
    const std::uint32_t g_idx = static_cast<std::uint32_t>(g_start) + g_local;
    if (g_idx >= __ldg(group_count)) return;

    const uint2 grp = __ldg(groups + g_idx);
    const std::int32_t r0 = static_cast<std::int32_t>(grp.x);
    const int r_cnt = static_cast<int>(grp.y);
    if (rr >= r_cnt) return;

    extern __shared__ std::uint8_t raw_shared[];
    auto& s = *reinterpret_cast<Shared*>(
        raw_shared + ((16u - (smem_u32(raw_shared) & 15u)) & 15u));

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const std::int32_t row = r0 + rr;
    const std::int32_t req = p.row_requests[row];
    const std::int32_t causal_limit = clamp_causal_limit(
        p.row_causal_limits[row], p.max_pages, p.rows_per_page);
    const bool valid_row = (causal_limit > 0 && req >= 0 && req < p.num_reqs);
    const std::uint32_t vis = valid_row ? static_cast<std::uint32_t>(causal_limit) : 0u;
    const std::uint32_t num_vis_blks = (vis + kCandidateBlockSize - 1u) / kCandidateBlockSize;
    const bool emit_bypass_rank = (p.shard_count <= 1 || p.shard_rank == 0);

    if (tid < 32) {
        std::uint32_t v = 0u;
        if (tid < r_cnt && req >= 0 && req < p.num_reqs) {
            const std::int32_t l = clamp_causal_limit(
                p.row_causal_limits[r0 + tid], p.max_pages, p.rows_per_page);
            if (l > kTopK) v = static_cast<std::uint32_t>(l);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v = max(v, __shfl_xor_sync(0xffffffffu, v, o));
        if (tid == 0) s.group_max_vis = v;
    }
    __syncthreads();

    const std::uint32_t max_vis = s.group_max_vis;
    const std::uint32_t total_tiles = (max_vis + kTilePositions - 1u) / kTilePositions;
    const std::uint32_t shard_count = static_cast<std::uint32_t>(p.shard_count > 1 ? p.shard_count : 1);
    const std::uint32_t shard_rank = static_cast<std::uint32_t>(p.shard_count > 1 ? p.shard_rank : 0);
    const std::uint32_t tiles_per_shard = (total_tiles + shard_count - 1u) / shard_count;
    const std::uint32_t shard_begin = min(total_tiles, shard_rank * tiles_per_shard);
    const std::uint32_t shard_end = min(total_tiles, shard_begin + tiles_per_shard);
    const std::uint32_t shard_tiles = shard_end - shard_begin;

    if constexpr (BlkOnly) {
        const std::uint32_t max_cand = static_cast<std::uint32_t>(p.max_cand_blocks);
        if (!valid_row || vis <= static_cast<std::uint32_t>(kTopK) || num_vis_blks <= max_cand) {
            if constexpr (ToLocalArena) {
                if (tid == 0) {
                    loc_blk_counts[row] = emit_bypass_rank ? (kBypassFlag | num_vis_blks) : 0u;
                    if (direct_blk_counts != nullptr) {
                        direct_blk_counts[row] = kIndexerTpLocalArenaReadyFlag;
                    }
                }
            } else {
                std::int32_t* blk_out =
                    p.candidate_blocks_out + static_cast<std::int64_t>(row) * p.cand_row_stride;
                const std::uint32_t kept = min(num_vis_blks, max_cand);
                for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < max_cand; i += kSelThreads) {
                    blk_out[i] = (i < kept) ? static_cast<std::int32_t>(i) : -1;
                }
            }
            return;
        }
        const std::uint32_t blk_base = shard_begin * kBlocksPerTile;
        const std::uint32_t pos_base = shard_begin * kTilePositions;
        if (shard_tiles == 0u || blk_base >= num_vis_blks || pos_base >= vis) {
            if constexpr (ToLocalArena) {
                if (tid == 0) {
                    loc_blk_counts[row] = 0u;
                    if (direct_blk_counts != nullptr) {
                        direct_blk_counts[row] = kIndexerTpLocalArenaReadyFlag;
                    }
                }
            }
            return;
        }
        const std::uint32_t n_pos = min(shard_tiles * kTilePositions, vis - pos_base);
        const std::uint32_t n_blk = min(shard_tiles * kBlocksPerTile, num_vis_blks - blk_base);
        const std::uint32_t last_blk = (vis - 1u) >> 3;
        select::Entry* arena_e = ToLocalArena
                                     ? (loc_blk_entries + static_cast<std::int64_t>(row) * max_cand)
                                     : nullptr;
        std::uint32_t* arena_c = ToLocalArena ? (loc_blk_counts + row) : nullptr;
        std::int32_t* blk_out = ToLocalArena
                                    ? nullptr
                                    : (p.candidate_blocks_out + static_cast<std::int64_t>(row) * p.cand_row_stride);
        run_prefill_fast_select_blk_from_pos<ToLocalArena>(
            s,
            pos_scores + static_cast<std::int64_t>(slot) * pos_stride,
            (blk_scores != nullptr) ? (blk_scores + static_cast<std::int64_t>(slot) * blk_stride) : nullptr,
            n_pos,
            n_blk,
            blk_base,
            last_blk,
            max_cand,
            arena_e,
            arena_c,
            blk_out,
            tid,
            lane);
        if constexpr (ToLocalArena) {
            if (tid == 0 && direct_blk_counts != nullptr) {
                direct_blk_counts[row] = kIndexerTpLocalArenaReadyFlag;
            }
        }
        return;
    } else {

    if (!valid_row || vis <= static_cast<std::uint32_t>(kTopK)) {
        if constexpr (ToLocalArena) {
            if (tid == 0) {
                loc_pos_counts[row] = emit_bypass_rank ? (kBypassFlag | vis) : 0u;
            }
        } else {
            std::int32_t* pos_out = p.topk_indices_out + static_cast<std::int64_t>(row) * p.topk_row_stride;
            std::int32_t* packed_pos =
                (p.topk_positions_out != nullptr)
                    ? (p.topk_positions_out + static_cast<std::int64_t>(row) * p.topk_pos_row_stride)
                    : nullptr;
            const std::uint32_t kept = min(vis, static_cast<std::uint32_t>(kTopK));
            for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < kTopK; i += kSelThreads) {
                pos_out[i] = (i < kept) ? static_cast<std::int32_t>(i) : -1;
                if (packed_pos != nullptr) packed_pos[i] = (i < kept) ? static_cast<std::int32_t>(i) : 0;
            }
            if (tid == 0 && p.topk_counts_out != nullptr) {
                p.topk_counts_out[row] = static_cast<std::int32_t>(kept);
            }
        }
        return;
    }

    const std::uint32_t pos_base = shard_begin * kTilePositions;
    if (shard_tiles == 0u || pos_base >= vis) {
        if constexpr (ToLocalArena) {
            if (tid == 0) loc_pos_counts[row] = 0u;
        }
        return;
    }

    const std::uint32_t n_pos = min(shard_tiles * kTilePositions, vis - pos_base);
    select::Entry* arena_e = ToLocalArena ? (loc_pos_entries + static_cast<std::int64_t>(row) * kTopK) : nullptr;
    std::uint32_t* arena_c = ToLocalArena ? (loc_pos_counts + row) : nullptr;
    std::int32_t* pos_out = ToLocalArena ? nullptr
                                         : (p.topk_indices_out + static_cast<std::int64_t>(row) * p.topk_row_stride);
    std::int32_t* packed_pos =
        (!ToLocalArena && p.topk_positions_out != nullptr)
            ? (p.topk_positions_out + static_cast<std::int64_t>(row) * p.topk_pos_row_stride)
            : nullptr;
    std::int32_t* packed_cnt = (!ToLocalArena && p.topk_counts_out != nullptr) ? (p.topk_counts_out + row) : nullptr;

    run_prefill_fast_select<kMaxKeep, kHistBins, kColCap, ToLocalArena>(
        s,
        pos_scores + static_cast<std::int64_t>(slot) * pos_stride,
        n_pos,
        pos_base,
        kTopK,
        arena_e,
        arena_c,
        pos_out,
        packed_pos,
        packed_cnt,
        tid,
        lane);
    }
}

// ============================================================================
// L2-Resident MR5 (R <= 5) Wave Builder + Pure-WGMMA Scorer
//          + Unified Persistent Fast-Select & NVLink Bulk-Push (MR5 & G=32)
// ============================================================================

__global__ void __launch_bounds__(256)
build_row_groups_l2_waves_kernel(const std::int32_t* __restrict__ row_requests,
                                 const std::int32_t* __restrict__ row_causal_limits,
                                 std::int32_t num_rows,
                                 std::int32_t num_reqs,
                                 std::int32_t max_pages,
                                 std::int32_t rows_per_page,
                                 std::int32_t shard_count,
                                 int is_source_int,
                                 std::int32_t mr5_max_group_size,
                                 int enable_g32_int,
                                 std::size_t l2_avail_bytes,
                                 std::int32_t host_min_mr5_rw,
                                 std::int32_t host_max_mr5_rw,
                                 std::int32_t host_max_mr5_waves,
                                 std::int32_t host_min_g32_wave,
                                 std::int32_t host_max_g32_wave,
                                 std::int32_t host_max_g32_waves,
                                 std::uint32_t g32_sel_ctas,
                                 std::uint32_t mr5_sel_ctas,
                                 uint4* __restrict__ mr5_groups_out,
                                 uint2* __restrict__ mr5_slot_meta_out,
                                 Mr5WaveDesc* __restrict__ wave_meta_out,
                                 std::uint32_t* __restrict__ wave_row_base_out,
                                 L2WavePlan* __restrict__ l2_plan_out,
                                 uint4* __restrict__ g32_groups_out,
                                 std::uint32_t* __restrict__ g32_group_count_out,
                                 Mr5CondHandles cond_handles,
                                 G32WaveDesc* __restrict__ g32_wave_descs_out,
                                 int enable_prefold_q_int,
                                 int use_fp16_int,
                                 std::int32_t g32_min_partial_in,
                                 std::int32_t max_g32_groups_cap_in,
                                 std::int32_t g32_bucket_mode_in) {
    constexpr int kThreads = 256;
    constexpr int kChunk = 16;
    constexpr int kTile = kThreads * kChunk;  // 4096 rows per tile
    constexpr int kMaxWaves = kMaxL2Waves;    // 256

    __shared__ std::int32_t s_req[kTile];
    __shared__ std::uint8_t s_valid[kTile];
    __shared__ std::uint16_t s_rstarts[kTile];
    __shared__ uint2 s_g32_tmp[1024];
    __shared__ std::uint32_t s_warp_sum[8];
    __shared__ std::uint32_t s_warp_sum2[8];
    __shared__ std::uint32_t s_n_rs;
    __shared__ std::uint32_t s_tile_g32;
    __shared__ std::uint32_t s_tile_mr5;
    __shared__ std::uint32_t s_tile_p_budget;
    __shared__ std::uint32_t s_wave_gbeg[kMaxWaves];
    __shared__ std::uint32_t s_wave_gend[kMaxWaves];
    __shared__ std::uint32_t s_wave_row_base[kMaxWaves];
    __shared__ std::uint32_t s_dyn_nw;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::uint32_t mr5_max = static_cast<std::uint32_t>(mr5_max_group_size > 0 ? mr5_max_group_size : 1);
    const bool enable_g32 = (enable_g32_int != 0);
    const bool is_source = (is_source_int != 0);
    const bool enable_prefold_q = (enable_prefold_q_int != 0);
    const bool use_fp16_mode = (use_fp16_int != 0);
    const std::uint32_t min_partial_g = static_cast<std::uint32_t>(
        max(1, min(kG32Size, g32_min_partial_in)));
    const std::uint32_t max_g32_cap = static_cast<std::uint32_t>(
        max_g32_groups_cap_in > 0 ? max_g32_groups_cap_in : (num_rows / kG32Size));

    std::uint32_t mr5_base = 0u;
    std::uint32_t g32_base = 0u;
    std::uint32_t carry_start = 0u;
    std::uint32_t carry_len = 0u;
    std::int32_t carry_req = -1;
    bool carry_valid = false;
    std::uint32_t local_max_vis = 0u;

    auto emit_run_u4 = [&](std::uint32_t run_start, std::uint32_t run_len, bool valid, std::uint32_t rows_after) {
        const std::uint32_t full = (valid && enable_g32) ? (run_len / static_cast<std::uint32_t>(kG32Size)) : 0u;
        const bool allow_p =
            run_wants_partial_g32(run_len, valid, enable_g32, min_partial_g) &&
            (g32_base + full + 1u + (rows_after / static_cast<std::uint32_t>(kG32Size)) <= max_g32_cap);
        std::uint32_t ng = 0u, nm = 0u;
        count_run_groups_dual(run_len, valid, mr5_max, enable_g32, min_partial_g, allow_p, ng, nm);
        if (ng > 0u && g32_groups_out != nullptr) {
            for (std::uint32_t g = static_cast<std::uint32_t>(tid); g < ng; g += static_cast<std::uint32_t>(kThreads)) {
                const std::uint32_t off = g * static_cast<std::uint32_t>(kG32Size);
                const std::uint32_t g_rows = min(static_cast<std::uint32_t>(kG32Size), run_len - off);
                g32_groups_out[g32_base + g] = make_uint4(pack_g32_r0_rcnt(run_start + off, g_rows), g_rows, 0u, 0u);
            }
            g32_base += ng;
        }
        if (nm > 0u) {
            const std::uint32_t tail_start = run_start + ng * static_cast<std::uint32_t>(kG32Size);
            const std::uint32_t tail_len = run_len - ng * static_cast<std::uint32_t>(kG32Size);
            const std::uint32_t mg = (!valid) ? mr5_max : ((tail_len >= 8u) ? 4u : mr5_max);
            for (std::uint32_t g = static_cast<std::uint32_t>(tid); g < nm; g += static_cast<std::uint32_t>(kThreads)) {
                const std::uint32_t off = g * mg;
                mr5_groups_out[mr5_base + g] = make_uint4(tail_start + off, min(mg, tail_len - off), 0u, 0u);
            }
            mr5_base += nm;
        }
    };

    auto block_excl_scan = [&](std::uint32_t val, std::uint32_t& total_out) -> std::uint32_t {
        std::uint32_t w = val;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const std::uint32_t v = __shfl_up_sync(0xffffffffu, w, o);
            if (lane >= o) w += v;
        }
        if (lane == 31) s_warp_sum[warp] = w;
        __syncthreads();
        if (warp == 0) {
            const std::uint32_t ws = (lane < 8) ? s_warp_sum[lane] : 0u;
            std::uint32_t scan = ws;
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) {
                const std::uint32_t v = __shfl_up_sync(0xffffffffu, scan, o);
                if (lane >= o) scan += v;
            }
            if (lane < 8) s_warp_sum[lane] = scan - ws;
            if (lane == 7) s_n_rs = scan;
        }
        __syncthreads();
        total_out = s_n_rs;
        return s_warp_sum[warp] + (w - val);
    };

    for (std::int32_t tile_base = 0; tile_base < num_rows; tile_base += kTile) {
        const std::int32_t tile_n = min(kTile, num_rows - tile_base);
        for (std::int32_t i = tid; i < tile_n; i += kThreads) {
            const std::int32_t req = __ldg(row_requests + tile_base + i);
            const std::int32_t lim = __ldg(row_causal_limits + tile_base + i);
            s_req[i] = req;
            const bool valid = (req >= 0 && lim > 0);
            s_valid[i] = valid ? 1u : 0u;
            if (valid && req < num_reqs) {
                const std::int32_t clim = clamp_causal_limit(lim, max_pages, rows_per_page);
                if (clim > kTopK && static_cast<std::uint32_t>(clim) > local_max_vis) {
                    local_max_vis = static_cast<std::uint32_t>(clim);
                }
            }
        }
        __syncthreads();

        const std::int32_t c_beg = tid * kChunk;
        const std::int32_t c_end = min(tile_n, c_beg + kChunk);
        std::uint32_t my_rs = 0u;
        std::uint32_t rs_mask = 0u;
        for (std::int32_t i = c_beg; i < c_end; ++i) {
            const bool v_cur = (s_valid[i] != 0u);
            const bool v_prev = (i == 0) ? carry_valid : (s_valid[i - 1] != 0u);
            const std::int32_t r_prev = (i == 0) ? carry_req : s_req[i - 1];
            const bool is_rs = (tile_base == 0 && i == 0) || (v_cur != v_prev) || (v_cur && (s_req[i] != r_prev));
            if (is_rs) {
                rs_mask |= (1u << (i - c_beg));
                ++my_rs;
            }
        }

        std::uint32_t n_rs = 0u;
        std::uint32_t rs_pos = block_excl_scan(my_rs, n_rs);
        for (std::int32_t i = c_beg; i < c_end; ++i) {
            if ((rs_mask >> (i - c_beg)) & 1u) {
                s_rstarts[rs_pos++] = static_cast<std::uint16_t>(i);
            }
        }
        __syncthreads();

        if (n_rs == 0u) {
            carry_len += static_cast<std::uint32_t>(tile_n);
            __syncthreads();
            continue;
        }
        if (carry_len > 0u) {
            const std::uint32_t ext = static_cast<std::uint32_t>(s_rstarts[0]);
            const std::uint32_t rows_after_carry =
                static_cast<std::uint32_t>(num_rows) - (static_cast<std::uint32_t>(tile_base) + ext);
            emit_run_u4(carry_start, carry_len + ext, carry_valid, rows_after_carry);
            __syncthreads();
        }

        const std::uint32_t n_complete = n_rs - 1u;
        if (n_complete > 0u) {
            const std::uint32_t per_t = (n_complete + static_cast<std::uint32_t>(kThreads) - 1u) /
                                        static_cast<std::uint32_t>(kThreads);
            const std::uint32_t r_beg = static_cast<std::uint32_t>(tid) * per_t;
            const std::uint32_t r_end = min(n_complete, r_beg + per_t);

            std::uint32_t my_full = 0u;
            std::uint32_t my_cand_p = 0u;
            for (std::uint32_t k = r_beg; k < r_end; ++k) {
                const std::uint32_t s0 = static_cast<std::uint32_t>(s_rstarts[k]);
                const std::uint32_t s1 = static_cast<std::uint32_t>(s_rstarts[k + 1u]);
                const bool rv = (s_valid[s0] != 0u);
                if (rv && enable_g32) {
                    my_full += (s1 - s0) / static_cast<std::uint32_t>(kG32Size);
                    if (run_wants_partial_g32(s1 - s0, rv, enable_g32, min_partial_g)) {
                        ++my_cand_p;
                    }
                }
            }
            std::uint32_t tile_full = 0u;
            (void)block_excl_scan(my_full, tile_full);
            __syncthreads();
            std::uint32_t tile_cand_p = 0u;
            const std::uint32_t p_excl = block_excl_scan(my_cand_p, tile_cand_p);
            if (tid == 0) {
                const std::uint32_t rows_after_tile =
                    static_cast<std::uint32_t>(num_rows) -
                    (static_cast<std::uint32_t>(tile_base) + static_cast<std::uint32_t>(s_rstarts[n_complete]));
                const std::uint32_t reserved =
                    g32_base + tile_full + (rows_after_tile / static_cast<std::uint32_t>(kG32Size));
                s_tile_p_budget = (max_g32_cap > reserved) ? (max_g32_cap - reserved) : 0u;
            }
            __syncthreads();
            const std::uint32_t p_budget = s_tile_p_budget;

            std::uint32_t sum_g32 = 0u;
            std::uint32_t sum_mr5 = 0u;
            std::uint32_t cur_p = p_excl;
            for (std::uint32_t k = r_beg; k < r_end; ++k) {
                const std::uint32_t s0 = static_cast<std::uint32_t>(s_rstarts[k]);
                const std::uint32_t s1 = static_cast<std::uint32_t>(s_rstarts[k + 1u]);
                const bool rv = (s_valid[s0] != 0u);
                const bool want_p = run_wants_partial_g32(s1 - s0, rv, enable_g32, min_partial_g);
                const bool allow_p = want_p && (cur_p < p_budget);
                if (want_p) ++cur_p;
                std::uint32_t ng = 0u, nm = 0u;
                count_run_groups_dual(s1 - s0, rv, mr5_max, enable_g32, min_partial_g, allow_p, ng, nm);
                sum_g32 += ng;
                sum_mr5 += nm;
            }
            std::uint32_t wg = sum_g32;
            std::uint32_t wm = sum_mr5;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const std::uint32_t vg = __shfl_up_sync(0xffffffffu, wg, o);
                const std::uint32_t vm = __shfl_up_sync(0xffffffffu, wm, o);
                if (lane >= o) { wg += vg; wm += vm; }
            }
            if (lane == 31) { s_warp_sum[warp] = wg; s_warp_sum2[warp] = wm; }
            __syncthreads();
            if (warp == 0) {
                const std::uint32_t wsg = (lane < 8) ? s_warp_sum[lane] : 0u;
                const std::uint32_t wsm = (lane < 8) ? s_warp_sum2[lane] : 0u;
                std::uint32_t sg = wsg, sm = wsm;
#pragma unroll
                for (int o = 1; o < 8; o <<= 1) {
                    const std::uint32_t vg = __shfl_up_sync(0xffffffffu, sg, o);
                    const std::uint32_t vm = __shfl_up_sync(0xffffffffu, sm, o);
                    if (lane >= o) { sg += vg; sm += vm; }
                }
                if (lane < 8) { s_warp_sum[lane] = sg - wsg; s_warp_sum2[lane] = sm - wsm; }
                if (lane == 7) { s_tile_g32 = sg; s_tile_mr5 = sm; }
            }
            __syncthreads();

            std::uint32_t cur_g = g32_base + s_warp_sum[warp] + (wg - sum_g32);
            std::uint32_t cur_m = mr5_base + s_warp_sum2[warp] + (wm - sum_mr5);
            cur_p = p_excl;
            for (std::uint32_t k = r_beg; k < r_end; ++k) {
                const std::uint32_t s0 = static_cast<std::uint32_t>(s_rstarts[k]);
                const std::uint32_t s1 = static_cast<std::uint32_t>(s_rstarts[k + 1u]);
                const std::uint32_t rlen = s1 - s0;
                const bool rv = (s_valid[s0] != 0u);
                const std::uint32_t rstart = static_cast<std::uint32_t>(tile_base) + s0;
                const bool want_p = run_wants_partial_g32(rlen, rv, enable_g32, min_partial_g);
                const bool allow_p = want_p && (cur_p < p_budget);
                if (want_p) ++cur_p;
                std::uint32_t ng = 0u, nm = 0u;
                count_run_groups_dual(rlen, rv, mr5_max, enable_g32, min_partial_g, allow_p, ng, nm);
                if (ng > 0u && g32_groups_out != nullptr) {
                    for (std::uint32_t j = 0u; j < ng; ++j) {
                        const std::uint32_t off = j * static_cast<std::uint32_t>(kG32Size);
                        const std::uint32_t g_rows = min(static_cast<std::uint32_t>(kG32Size), rlen - off);
                        g32_groups_out[cur_g + j] = make_uint4(pack_g32_r0_rcnt(rstart + off, g_rows), g_rows, 0u, 0u);
                    }
                    cur_g += ng;
                }
                if (nm > 0u) {
                    const std::uint32_t tail_start = rstart + ng * static_cast<std::uint32_t>(kG32Size);
                    const std::uint32_t tail_len = rlen - ng * static_cast<std::uint32_t>(kG32Size);
                    const std::uint32_t mg = (!rv) ? mr5_max : ((tail_len >= 8u) ? 4u : mr5_max);
                    for (std::uint32_t j = 0u; j < nm; ++j) {
                        const std::uint32_t off = j * mg;
                        mr5_groups_out[cur_m + j] = make_uint4(tail_start + off, min(mg, tail_len - off), 0u, 0u);
                    }
                    cur_m += nm;
                }
            }
            g32_base += s_tile_g32;
            mr5_base += s_tile_mr5;
        }

        const std::uint32_t last_s0 = static_cast<std::uint32_t>(s_rstarts[n_rs - 1u]);
        carry_start = static_cast<std::uint32_t>(tile_base) + last_s0;
        carry_len = static_cast<std::uint32_t>(tile_n) - last_s0;
        carry_req = s_req[tile_n - 1];
        carry_valid = (s_valid[last_s0] != 0u);
        __syncthreads();
    }

    if (carry_len > 0u) {
        emit_run_u4(carry_start, carry_len, carry_valid, 0u);
    }
    if (tid < kMaxWaves) {
        s_wave_gbeg[tid] = 0xffffffffu;
        s_wave_gend[tid] = 0u;
        s_wave_row_base[tid] = 0u;
    }
    // Block-wide max reduction of local_max_vis across all 256 threads.
    {
        std::uint32_t mv = local_max_vis;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            mv = max(mv, __shfl_xor_sync(0xffffffffu, mv, o));
        }
        if (lane == 0) {
            s_warp_sum[warp] = mv;
            s_warp_sum2[warp] = 0u;
        }
    }
    __syncthreads();

    // Store exact per-group max_vis in g32_groups_out[g].y (1 warp per G=32 group, coalesced)
    // while keeping packed (r0, r_cnt) in g32_groups_out[g].x, and sum exact G=32 rows!
    if (g32_groups_out != nullptr && g32_base > 0u) {
        __syncthreads();
        std::uint32_t warp_g32_rows = 0u;
        for (std::uint32_t g = static_cast<std::uint32_t>(warp); g < g32_base; g += 8u) {
            const std::uint32_t packed_x = g32_groups_out[g].x;
            const std::uint32_t r0 = static_cast<std::uint32_t>(unpack_g32_r0(packed_x));
            const std::uint32_t r_cnt = static_cast<std::uint32_t>(unpack_g32_rcnt(packed_x));
            std::uint32_t v = 0u;
            if (static_cast<std::uint32_t>(lane) < r_cnt) {
                const std::int32_t req = __ldg(row_requests + r0 + static_cast<std::uint32_t>(lane));
                if (req >= 0 && req < num_reqs) {
                    const std::int32_t l = clamp_causal_limit(
                        __ldg(row_causal_limits + r0 + static_cast<std::uint32_t>(lane)),
                        max_pages, rows_per_page);
                    if (l > kTopK) v = static_cast<std::uint32_t>(l);
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                v = max(v, __shfl_xor_sync(0xffffffffu, v, o));
            }
            if (lane == 0) {
                g32_groups_out[g] = make_uint4(packed_x, v, 0u, 0u);
                warp_g32_rows += r_cnt;
            }
        }
        if (lane == 0) s_warp_sum2[warp] = warp_g32_rows;
    }

    // Compute per-group max_vis for all MR5 groups in parallel before bucketed wave planning.
    // When mr5_base <= 1024, stage group tuples in SMEM (`s_req[4*g..]` + `s_rstarts[g]`) so the
    // serial wave packer performs zero global loads/stores on group tuples and the final pass reads SMEM.
    const bool use_smem_mr5 = (mr5_base <= 1024u);
    for (std::uint32_t g = static_cast<std::uint32_t>(tid); g < mr5_base; g += static_cast<std::uint32_t>(kThreads)) {
        uint4 grp = mr5_groups_out[g];
        std::uint32_t g_max_vis = 0u;
        for (std::uint32_t rr = 0u; rr < grp.y; ++rr) {
            const std::int32_t rr_req = __ldg(row_requests + grp.x + rr);
            if (rr_req < 0 || rr_req >= num_reqs) continue;
            const std::int32_t lim = clamp_causal_limit(
                __ldg(row_causal_limits + grp.x + rr), max_pages, rows_per_page);
            if (lim > kTopK && static_cast<std::uint32_t>(lim) > g_max_vis) {
                g_max_vis = static_cast<std::uint32_t>(lim);
            }
        }
        if (use_smem_mr5) {
            s_req[4u * g + 0u] = static_cast<std::int32_t>(grp.x);
            s_req[4u * g + 1u] = static_cast<std::int32_t>(grp.y);
            s_req[4u * g + 2u] = 0;
            s_req[4u * g + 3u] = static_cast<std::int32_t>(g_max_vis);
        } else {
            grp.w = g_max_vis;
            mr5_groups_out[g] = grp;
        }
    }
    __syncthreads();

    if (tid == 0) {
        std::uint32_t batch_max_vis = 0u;
        std::uint32_t g32_total_rows = 0u;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            batch_max_vis = max(batch_max_vis, s_warp_sum[w]);
            g32_total_rows += s_warp_sum2[w];
        }
        if (g32_group_count_out != nullptr) {
            *g32_group_count_out = g32_base;
        }

        const std::uint32_t sc = static_cast<std::uint32_t>(shard_count > 1 ? shard_count : 1);
        const std::uint32_t actual_total_tiles =
            (batch_max_vis > 0u) ? ((batch_max_vis + static_cast<std::uint32_t>(kTilePositions) - 1u) /
                                    static_cast<std::uint32_t>(kTilePositions))
                                 : 1u;
        const std::uint32_t actual_shard_tiles = max(1u, (actual_total_tiles + sc - 1u) / sc);
        const std::uint32_t dyn_pos_stride =
            max(64u, actual_shard_tiles * static_cast<std::uint32_t>(kTilePositions));
        const std::uint32_t dyn_blk_stride =
            is_source ? max(8u, actual_shard_tiles * static_cast<std::uint32_t>(kBlocksPerTile)) : 0u;
        const std::uint32_t mr5_use_fp16 = use_fp16_mode ? 1u : 0u;
        const std::size_t mr5_elem_bytes = use_fp16_mode ? sizeof(std::uint16_t) : sizeof(float);
        const std::size_t dyn_bytes_per_row =
            static_cast<std::size_t>(dyn_pos_stride + dyn_blk_stride) * mr5_elem_bytes;

        const std::uint32_t total_mr5_rows =
            (static_cast<std::uint32_t>(num_rows) > g32_total_rows)
                ? (static_cast<std::uint32_t>(num_rows) - g32_total_rows)
                : 0u;
        const std::size_t strict_l2_cap =
            enable_prefold_q
                ? (42ull * 1024ull * 1024ull + 512ull * 1024ull -
                   ((static_cast<std::size_t>(kMaxPrefoldG32Groups) * kPrefoldG32GroupBytes + 1023u) & ~std::size_t(1023u)))
                : (42ull * 1024ull * 1024ull + 512ull * 1024ull);
        const std::size_t strict_mr5_cap = 42ull * 1024ull * 1024ull;
        const std::size_t mr5_min_need =
            static_cast<std::size_t>(host_min_mr5_rw + static_cast<std::int32_t>(mr5_max)) * dyn_bytes_per_row + 512u;
        const std::size_t mr5_budget =
            (l2_avail_bytes < max(strict_mr5_cap, mr5_min_need)) ? l2_avail_bytes : max(strict_mr5_cap, mr5_min_need);

        // Per-wave bucket-sorted MR5 packing:
        // 1. Stable 4-bucket counting sort by max_vis (<=64K, <=160K, <=384K, >384K) so a
        //    single long-context request never forces shorter requests onto a giant stride.
        // 2. Greedy wave packing emits tight per-wave Mr5WaveDesc entries strictly within
        //    the L2 budget and guaranteed <= host_max_mr5_waves.
        std::uint32_t dyn_nw = 0u;
        std::uint32_t mr5_blk_off_e = 0u;
        if (mr5_base > 0u && total_mr5_rows > 0u) {
            const bool sc_pow2 = ((sc & (sc - 1u)) == 0u);
            const std::uint32_t sc_shift = sc_pow2 ? static_cast<std::uint32_t>(__ffs(sc) - 1) : 0u;
            auto calc_mr5_wave_metrics = [&](std::uint32_t mv,
                                             std::uint32_t& ps_out,
                                             std::uint32_t& bs_out,
                                             std::uint32_t& st_out,
                                             std::size_t& bytes_per_row_out) {
                const std::uint32_t tt =
                    (mv > 0u) ? ((mv + static_cast<std::uint32_t>(kTilePositions) - 1u) /
                                 static_cast<std::uint32_t>(kTilePositions))
                              : 1u;
                const std::uint32_t st = max(1u, sc_pow2 ? ((tt + sc - 1u) >> sc_shift) : ((tt + sc - 1u) / sc));
                const std::uint32_t ps = max(64u, st * static_cast<std::uint32_t>(kTilePositions));
                const std::uint32_t bs =
                    is_source ? max(8u, st * static_cast<std::uint32_t>(kBlocksPerTile)) : 0u;
                ps_out = ps;
                bs_out = bs;
                st_out = st;
                bytes_per_row_out = static_cast<std::size_t>(ps + bs) * mr5_elem_bytes;
            };

            if (use_smem_mr5) {
                std::uint32_t bcnt[4] = {0u, 0u, 0u, 0u};
                auto bucket_of_mr5 = [](std::uint32_t mv) -> int {
                    if (mv <= 65536u) return 0;
                    if (mv <= 163840u) return 1;
                    if (mv <= 393216u) return 2;
                    return 3;
                };
                for (std::uint32_t g = 0u; g < mr5_base; ++g) {
                    const std::uint32_t mv = static_cast<std::uint32_t>(s_req[4u * g + 3u]);
                    ++bcnt[bucket_of_mr5(mv)];
                }
                const bool need_sort =
                    (bcnt[0] != mr5_base && bcnt[1] != mr5_base && bcnt[2] != mr5_base && bcnt[3] != mr5_base);
                if (need_sort) {
                    std::uint32_t boff[4];
                    boff[0] = 0u;
                    boff[1] = bcnt[0];
                    boff[2] = boff[1] + bcnt[1];
                    boff[3] = boff[2] + bcnt[2];
                    for (std::uint32_t g = 0u; g < mr5_base; ++g) {
                        const std::uint32_t mv = static_cast<std::uint32_t>(s_req[4u * g + 3u]);
                        const int bi = bucket_of_mr5(mv);
                        s_rstarts[boff[bi]++] = static_cast<std::uint16_t>(g);
                    }
                } else {
                    for (std::uint32_t g = 0u; g < mr5_base; ++g) {
                        s_rstarts[g] = static_cast<std::uint16_t>(g);
                    }
                }
            }

            const std::uint32_t nw_cap = static_cast<std::uint32_t>(min(host_max_mr5_waves, kMaxWaves));
            const std::uint32_t min_rw_u = static_cast<std::uint32_t>(max(1, host_min_mr5_rw));
            const std::uint32_t max_rw_u = static_cast<std::uint32_t>(max(1, host_max_mr5_rw));
            std::uint32_t gs = 0u;
            std::uint32_t row_cursor = 0u;

            while (gs < mr5_base && dyn_nw < nw_cap) {
                std::uint32_t cur_cnt = 1u;
                std::uint32_t cur_rows = 0u;
                std::uint32_t cur_mv = 0u;
                if (use_smem_mr5) {
                    const std::uint32_t og0 = static_cast<std::uint32_t>(s_rstarts[gs]);
                    cur_rows = static_cast<std::uint32_t>(s_req[4u * og0 + 1u]);
                    cur_mv = static_cast<std::uint32_t>(s_req[4u * og0 + 3u]);
                } else {
                    const uint4 g0 = mr5_groups_out[gs];
                    cur_rows = g0.y;
                    cur_mv = g0.w;
                }
                std::uint32_t cur_ps = 64u, cur_bs = 0u, cur_st = 1u;
                std::size_t cur_bpr = 0u;
                calc_mr5_wave_metrics(cur_mv, cur_ps, cur_bs, cur_st, cur_bpr);

                const bool is_last_allowed = (dyn_nw + 1u == nw_cap);
                const std::size_t lim_bytes = is_last_allowed ? l2_avail_bytes : mr5_budget;

                while (gs + cur_cnt < mr5_base) {
                    const std::uint32_t next_idx = gs + cur_cnt;
                    std::uint32_t next_rows = 0u;
                    std::uint32_t next_mv = 0u;
                    if (use_smem_mr5) {
                        const std::uint32_t ogn = static_cast<std::uint32_t>(s_rstarts[next_idx]);
                        next_rows = static_cast<std::uint32_t>(s_req[4u * ogn + 1u]);
                        next_mv = static_cast<std::uint32_t>(s_req[4u * ogn + 3u]);
                    } else {
                        const uint4 gn = mr5_groups_out[next_idx];
                        next_rows = gn.y;
                        next_mv = gn.w;
                    }
                    std::uint32_t cand_mv = cur_mv;
                    std::uint32_t cand_ps = cur_ps, cand_bs = cur_bs, cand_st = cur_st;
                    std::size_t cand_bpr = cur_bpr;
                    if (next_mv > cur_mv) {
                        cand_mv = next_mv;
                        calc_mr5_wave_metrics(cand_mv, cand_ps, cand_bs, cand_st, cand_bpr);
                    }

                    const std::uint32_t cand_rows = cur_rows + next_rows;
                    const std::size_t cand_total =
                        static_cast<std::size_t>(cand_rows) * cand_bpr + 512u;
                    if (cand_total > lim_bytes) break;

                    if (!is_last_allowed) {
                        const std::uint32_t rem_rows = total_mr5_rows - (row_cursor + cur_rows);
                        const std::uint32_t rem_waves = nw_cap - (dyn_nw + 1u);
                        const bool rem_fits = (rem_rows <= rem_waves * min_rw_u);
                        if (cand_rows > max_rw_u && rem_fits) {
                            break;
                        }
                        if (cur_mv > 0u && next_mv > 0u && cand_ps > cur_ps * 2u && rem_fits) {
                            break;
                        }
                    }

                    cur_mv = cand_mv;
                    cur_ps = cand_ps;
                    cur_bs = cand_bs;
                    cur_st = cand_st;
                    cur_bpr = cand_bpr;
                    cur_rows = cand_rows;
                    ++cur_cnt;
                }

                std::uint32_t slot_cursor = 0u;
                if (use_smem_mr5) {
                    for (std::uint32_t k = 0u; k < cur_cnt; ++k) {
                        const std::uint32_t ogk = static_cast<std::uint32_t>(s_rstarts[gs + k]);
                        const std::uint32_t rc = static_cast<std::uint32_t>(s_req[4u * ogk + 1u]);
                        const std::uint32_t z_val = (dyn_nw << 24) | (slot_cursor & 0x00ffffffu);
                        s_req[4u * ogk + 2u] = static_cast<std::int32_t>(z_val);
                        slot_cursor += rc;
                    }
                } else {
                    for (std::uint32_t k = 0u; k < cur_cnt; ++k) {
                        uint4 gk = mr5_groups_out[gs + k];
                        gk.z = (dyn_nw << 24) | (slot_cursor & 0x00ffffffu);
                        mr5_groups_out[gs + k] = gk;
                        slot_cursor += gk.y;
                    }
                }

                s_wave_row_base[dyn_nw] = row_cursor;
                wave_row_base_out[dyn_nw] = row_cursor;

                const std::size_t w_pos_elems =
                    static_cast<std::size_t>(cur_rows) * static_cast<std::size_t>(cur_ps);
                const std::uint32_t w_blk_off =
                    static_cast<std::uint32_t>((w_pos_elems + 63u) & ~static_cast<std::size_t>(63u));
                const std::uint32_t w_max_uks = max(1u, cur_st / 4u);

                Mr5WaveDesc wd{};
                wd.g_beg = 0u;
                wd.g_end = 0u;
                wd.wave_rows = cur_rows;
                wd.ks = 1u;
                wd.pos_stride = cur_ps;
                wd.blk_stride = cur_bs;
                wd.blk_off = w_blk_off;
                wd.max_uks = w_max_uks;
                wave_meta_out[dyn_nw] = wd;

                mr5_blk_off_e = w_blk_off;
                row_cursor += cur_rows;
                gs += cur_cnt;
                ++dyn_nw;
            }
            if (gs < mr5_base) {
                __trap();
            }
        }

        // Per-Wave Bucket-Sorted G=32 Wave Packing!
        // 1. Stable 4-bucket sort of g32_groups by max_vis (<=16K, <=64K, <=256K, >256K) so short
        //    requests co-packed with 512K-1M giants NEVER inherit a 262,144-element stride!
        // 2. Each wave gets its own tight G32WaveDesc (pos_stride, blk_stride, FP16 flag, prefold flag)
        //    strictly capped at <= 44 MiB L2 (100% L2-resident up to 1M+!).
        std::uint32_t dyn_gw = 1u;
        std::uint32_t dyn_g32_nw = 0u;
        std::uint32_t g32_blk_off_e = 0u;
        if (enable_g32 && g32_base > 0u && host_max_g32_waves > 0 && g32_wave_descs_out != nullptr) {
            if (g32_base <= 1024u) {
                if (g32_bucket_mode_in <= 0) {
                    std::uint32_t bcnt[4] = {0u, 0u, 0u, 0u};
                    auto bucket_of4 = [](std::uint32_t mv) -> int {
                        if (mv <= 16384u) return 0;
                        if (mv <= 65536u) return 1;
                        if (mv <= 262144u) return 2;
                        return 3;
                    };
                    for (std::uint32_t g = 0u; g < g32_base; ++g) {
                        const uint4 cur = g32_groups_out[g];
                        s_g32_tmp[g] = make_uint2(cur.x, cur.y);
                        ++bcnt[bucket_of4(cur.y)];
                    }
                    std::uint32_t boff[4];
                    boff[0] = 0u;
                    boff[1] = bcnt[0];
                    boff[2] = boff[1] + bcnt[1];
                    boff[3] = boff[2] + bcnt[2];
                    for (std::uint32_t g = 0u; g < g32_base; ++g) {
                        const uint2 cur = s_g32_tmp[g];
                        const int bi = bucket_of4(cur.y);
                        g32_groups_out[boff[bi]++] = make_uint4(cur.x, cur.y, 0u, 0u);
                    }
                } else {
                    std::uint32_t bcnt[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
                    auto bucket_of8 = [](std::uint32_t mv) -> int {
                        if (mv <= 2048u) return 0;
                        if (mv <= 4096u) return 1;
                        if (mv <= 8192u) return 2;
                        if (mv <= 16384u) return 3;
                        if (mv <= 32768u) return 4;
                        if (mv <= 65536u) return 5;
                        if (mv <= 262144u) return 6;
                        return 7;
                    };
                    for (std::uint32_t g = 0u; g < g32_base; ++g) {
                        const uint4 cur = g32_groups_out[g];
                        s_g32_tmp[g] = make_uint2(cur.x, cur.y);
                        ++bcnt[bucket_of8(cur.y)];
                    }
                    std::uint32_t boff[8];
                    boff[0] = 0u;
                    for (int bi = 1; bi < 8; ++bi) boff[bi] = boff[bi - 1] + bcnt[bi - 1];
                    for (std::uint32_t g = 0u; g < g32_base; ++g) {
                        const uint2 cur = s_g32_tmp[g];
                        const int bi = bucket_of8(cur.y);
                        g32_groups_out[boff[bi]++] = make_uint4(cur.x, cur.y, 0u, 0u);
                    }
                }
            }

            const std::size_t g32_cap = min(l2_avail_bytes, strict_l2_cap);
            const std::uint32_t max_w_cap = static_cast<std::uint32_t>(min(host_max_g32_waves, kMaxWaves));
            const std::uint32_t min_gw_u = static_cast<std::uint32_t>(max(1, host_min_g32_wave));
            const std::uint32_t max_gw_u = static_cast<std::uint32_t>(max(1, host_max_g32_wave));

            auto calc_wave_metrics = [&](std::uint32_t mv,
                                         std::uint32_t& ps_out,
                                         std::uint32_t& bs_out,
                                         std::uint32_t& st_out,
                                         bool& fp16_out,
                                         std::size_t& bytes_per_row_out) {
                const std::uint32_t tt =
                    (mv > 0u) ? ((mv + static_cast<std::uint32_t>(kTilePositions) - 1u) /
                                 static_cast<std::uint32_t>(kTilePositions))
                              : 1u;
                const std::uint32_t st = max(1u, (tt + sc - 1u) / sc);
                const std::uint32_t ps = max(64u, st * static_cast<std::uint32_t>(kTilePositions));
                const std::uint32_t bs =
                    is_source ? max(8u, st * static_cast<std::uint32_t>(kBlocksPerTile)) : 0u;
                const bool use_fp16 = use_fp16_mode;
                const std::size_t eb = use_fp16 ? sizeof(std::uint16_t) : sizeof(float);
                ps_out = ps;
                bs_out = bs;
                st_out = st;
                fp16_out = use_fp16;
                bytes_per_row_out = static_cast<std::size_t>(ps + bs) * eb;
            };

            std::uint32_t gs = 0u;
            std::uint32_t g32_meta_cursor = total_mr5_rows;
            while (gs < g32_base && dyn_g32_nw < max_w_cap) {
                std::uint32_t cur_cnt = 1u;
                const uint4 g0 = g32_groups_out[gs];
                std::uint32_t cur_rows = static_cast<std::uint32_t>(unpack_g32_rcnt(g0.x));
                std::uint32_t cur_mv = g0.y;
                std::uint32_t cur_ps = 64u, cur_bs = 0u, cur_st = 1u;
                bool cur_fp16 = false;
                std::size_t cur_bpr = 0u;
                calc_wave_metrics(cur_mv, cur_ps, cur_bs, cur_st, cur_fp16, cur_bpr);

                const bool is_last_allowed = (dyn_g32_nw + 1u == max_w_cap);
                // Scoring grid launches 132 CTAs (task = blockIdx.x < cur_cnt * dyn_ks, dyn_ks >= 1),
                // so never pack more than 132 groups into the final wave.
                const std::uint32_t cur_wave_max = is_last_allowed ? 132u : max_gw_u;
                while (gs + cur_cnt < g32_base && cur_cnt < cur_wave_max) {
                    const std::uint32_t next_idx = gs + cur_cnt;
                    const uint4 gn = g32_groups_out[next_idx];
                    const std::uint32_t next_rows = static_cast<std::uint32_t>(unpack_g32_rcnt(gn.x));
                    const std::uint32_t next_mv = gn.y;
                    const std::uint32_t cand_mv = max(cur_mv, next_mv);
                    std::uint32_t cand_ps = 64u, cand_bs = 0u, cand_st = 1u;
                    bool cand_fp16 = false;
                    std::size_t cand_bpr = 0u;
                    calc_wave_metrics(cand_mv, cand_ps, cand_bs, cand_st, cand_fp16, cand_bpr);

                    const std::size_t cand_total =
                        static_cast<std::size_t>(cur_rows + next_rows) * cand_bpr + 512u;
                    const std::size_t lim_bytes = is_last_allowed ? l2_avail_bytes : g32_cap;
                    if (cand_total > lim_bytes) break;

                    // Prevent 132-SM fast_select tail-wave blowup in long-context FP16 mode
                    // (e.g. 5 groups = 160 rows > 132 SMs, or 9 groups = 288 rows > 264 slots)
                    // while leaving L<=128K FP32 wave packing untouched!
                    if (use_fp16_mode && !is_last_allowed && (cur_cnt == 4u || cur_cnt == 8u)) {
                        const std::uint32_t rem_groups = g32_base - next_idx;
                        const std::uint32_t rem_waves = max_w_cap - (dyn_g32_nw + 1u);
                        if (rem_groups <= rem_waves * min_gw_u) {
                            const std::size_t next_clean =
                                static_cast<std::size_t>(cur_rows * 2u) * cand_bpr + 512u;
                            if (next_clean > lim_bytes) {
                                break;
                            }
                        }
                    }

                    // Anti-bloat boundary split: don't pull a longer request into a tight short wave
                    // whenever remaining waves are guaranteed to cover all remaining groups!
                    const bool bloat_split = (g32_bucket_mode_in >= 2)
                                                 ? (cand_ps > cur_ps + (cur_ps >> 1))
                                                 : (cand_ps > cur_ps * 2u);
                    if (!is_last_allowed && bloat_split) {
                        const std::uint32_t rem_groups = g32_base - next_idx;
                        const std::uint32_t rem_waves = max_w_cap - (dyn_g32_nw + 1u);
                        if (rem_groups <= rem_waves * min_gw_u) {
                            break;
                        }
                    }

                    cur_mv = cand_mv;
                    cur_ps = cand_ps;
                    cur_bs = cand_bs;
                    cur_st = cand_st;
                    cur_fp16 = cand_fp16;
                    cur_bpr = cand_bpr;
                    cur_rows += next_rows;
                    ++cur_cnt;
                }

                // Assign exact dense in-wave slot offsets (`grp.z`) and global meta offsets (`grp.w`).
                std::uint32_t slot_cursor = 0u;
                for (std::uint32_t k = 0u; k < cur_cnt; ++k) {
                    uint4 gk = g32_groups_out[gs + k];
                    const std::uint32_t r_cnt = static_cast<std::uint32_t>(unpack_g32_rcnt(gk.x));
                    gk.z = slot_cursor;
                    gk.w = g32_meta_cursor + slot_cursor;
                    g32_groups_out[gs + k] = gk;
                    slot_cursor += r_cnt;
                }

                const std::uint32_t w_max_uks = max(1u, cur_st / 8u);
                const std::uint32_t w_dyn_ks = max(1u, min(w_max_uks, 132u / cur_cnt));
                const bool w_prefold =
                    enable_prefold_q && (cur_cnt <= static_cast<std::uint32_t>(kMaxPrefoldG32Groups)) &&
                    (w_dyn_ks >= 8u);
                const std::size_t w_pos_elems =
                    static_cast<std::size_t>(cur_rows) * static_cast<std::size_t>(cur_ps);
                const std::uint32_t w_blk_off =
                    static_cast<std::uint32_t>((w_pos_elems + 63u) & ~static_cast<std::size_t>(63u));

                G32WaveDesc wd{};
                wd.g_start = gs;
                wd.g_count = cur_cnt;
                wd.pos_stride = cur_ps;
                wd.blk_stride = cur_bs;
                wd.blk_offset_elems = w_blk_off;
                wd.max_useful_ks = w_max_uks;
                wd.flags = (cur_fp16 ? kG32WaveFlagFp16 : 0u) | (w_prefold ? kG32WaveFlagPrefoldQ : 0u);
                wd.wave_rows = cur_rows;
                wd.meta_row_base = g32_meta_cursor;
                wd.pad0 = 0u;
                wd.pad1 = 0u;
                wd.pad2 = 0u;
                g32_wave_descs_out[dyn_g32_nw] = wd;

                if (cur_cnt > dyn_gw) dyn_gw = cur_cnt;
                g32_blk_off_e = w_blk_off;
                g32_meta_cursor += cur_rows;
                ++dyn_g32_nw;
                gs += cur_cnt;
            }
            // Host guarantees worst-case G=32 waves <= kMaxL2Waves; trap loudly rather than
            // silently dropping groups if that invariant is ever violated.
            if (gs < g32_base) {
                __trap();
            }
        }

        const std::uint32_t y_mul = is_source ? 2u : 1u;
        const std::uint32_t total_arr = (dyn_g32_nw * g32_sel_ctas + dyn_nw * mr5_sel_ctas) * y_mul;

        L2WavePlan plan{};
        plan.pos_stride = dyn_pos_stride;
        plan.blk_stride = dyn_blk_stride;
        plan.mr5_blk_offset_floats = mr5_blk_off_e;
        plan.g32_blk_offset_floats = g32_blk_off_e;
        plan.num_mr5_waves = dyn_nw;
        plan.g32_wave = dyn_gw;
        plan.g32_num_waves = dyn_g32_nw;
        plan.g32_max_useful_ks = max(1u, actual_shard_tiles / 8u);
        plan.total_arrival_ctas = total_arr;
        plan.mr5_use_fp16 = mr5_use_fp16;
        plan.pad1 = 0u;
        plan.pad2 = 0u;
        *l2_plan_out = plan;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        for (int ci = 0; ci < cond_handles.count; ++ci) {
            const unsigned int active = (dyn_nw > static_cast<std::uint32_t>(ci + 1)) ? 1u : 0u;
            cudaGraphSetConditional(cond_handles.handles[ci], active);
        }
#endif

        s_dyn_nw = dyn_nw;
    }
    __syncthreads();

    // Parallel fill of dense G=32 slot_meta in mr5_slot_meta_out[total_mr5_rows .. num_rows)
    // so fast_select_*_bulk_push_kernel<true> iterates strictly over live dense rows with 0 wasted slots!
    if (enable_g32 && g32_groups_out != nullptr && g32_base > 0u && g32_wave_descs_out != nullptr) {
        for (std::uint32_t g = static_cast<std::uint32_t>(tid); g < g32_base; g += static_cast<std::uint32_t>(kThreads)) {
            const uint4 grp = g32_groups_out[g];
            const std::uint32_t r0 = static_cast<std::uint32_t>(unpack_g32_r0(grp.x));
            const std::uint32_t r_cnt = static_cast<std::uint32_t>(unpack_g32_rcnt(grp.x));
            const std::uint32_t meta_off = grp.w;
            for (std::uint32_t rr = 0u; rr < r_cnt; ++rr) {
                mr5_slot_meta_out[meta_off + rr] = make_uint2(r0 + rr, grp.y);
            }
        }
    }

    // Write mr5_slot_meta_out for ALL MR5 rows (active + bypass/padding), then compact
    // active groups (g_max_vis > 0) so mr5_score_l2_kernel launches zero score CTAs for
    // dummy/bypass rows and computes per-wave k_splits from each wave's own max_uks.
    const std::uint32_t n_mr5 = mr5_base;
    const std::uint32_t nw = s_dyn_nw;
    if (nw == 0u || n_mr5 == 0u) return;

    auto load_mr5_grp = [&](std::uint32_t g) -> uint4 {
        if (use_smem_mr5) {
            const std::uint32_t og = static_cast<std::uint32_t>(s_rstarts[g]);
            return make_uint4(
                static_cast<std::uint32_t>(s_req[4u * og + 0u]),
                static_cast<std::uint32_t>(s_req[4u * og + 1u]),
                static_cast<std::uint32_t>(s_req[4u * og + 2u]),
                static_cast<std::uint32_t>(s_req[4u * og + 3u]));
        }
        return mr5_groups_out[g];
    };

    for (std::uint32_t g = static_cast<std::uint32_t>(tid); g < n_mr5; g += static_cast<std::uint32_t>(kThreads)) {
        const uint4 grp = load_mr5_grp(g);
        const std::uint32_t w = grp.z >> 24;
        const std::uint32_t slot_in_wave = grp.z & 0x00ffffffu;
        const std::uint32_t pref = s_wave_row_base[w] + slot_in_wave;
        for (std::uint32_t rr = 0u; rr < grp.y; ++rr) {
            mr5_slot_meta_out[pref + rr] = make_uint2(grp.x + rr, grp.w);
        }
    }
    if (tid < kMaxWaves) {
        s_wave_gbeg[tid] = 0xffffffffu;
        s_wave_gend[tid] = 0u;
    }
    __syncthreads();

    std::uint32_t act_base = 0u;
    for (std::uint32_t base = 0u; base < n_mr5; base += static_cast<std::uint32_t>(kThreads)) {
        const std::uint32_t g = base + static_cast<std::uint32_t>(tid);
        uint4 grp = make_uint4(0u, 0u, 0u, 0u);
        bool is_act = false;
        if (g < n_mr5) {
            grp = load_mr5_grp(g);
            is_act = (grp.w > 0u);
        }
        std::uint32_t chunk_act = 0u;
        const std::uint32_t excl = block_excl_scan(is_act ? 1u : 0u, chunk_act);
        __syncthreads();
        if (is_act) {
            const std::uint32_t dst = act_base + excl;
            const std::uint32_t w = grp.z >> 24;
            grp.z &= 0x00ffffffu;
            mr5_groups_out[dst] = grp;
            atomicMin(&s_wave_gbeg[w], dst);
            atomicMax(&s_wave_gend[w], dst + 1u);
        }
        act_base += chunk_act;
        __syncthreads();
    }

    if (static_cast<std::uint32_t>(tid) < nw) {
        const std::uint32_t gb = s_wave_gbeg[tid];
        const std::uint32_t ge = s_wave_gend[tid];
        if (gb != 0xffffffffu && gb < ge) {
            const std::uint32_t active_ng = ge - gb;
            Mr5WaveDesc wd = wave_meta_out[tid];
            std::uint32_t ks = 132u / active_ng;
            if (ks < 1u) ks = 1u;
            if (ks > wd.max_uks) {
                ks = wd.max_uks;
            }
            wd.g_beg = gb;
            wd.g_end = ge;
            wd.ks = ks;
            wave_meta_out[tid] = wd;
        }
    }
}

// ============================================================================
// Stage 1 (MR5 L2): Pure-WGMMA Multi-Row (R <= 5) L2-Resident Scorer
// 4 math WGs (512T) + 4 parallel TMA producer warps (128T) = 640T CTA.
// ZERO __noinline__, ZERO SMEM top-k / compaction, ZERO spills!
// ============================================================================

template <int kStages>
__device__ __forceinline__ void mr5_l2_run_producer_warp(G32KvTile (&kv)[kStages],
                                                         std::uint64_t (&full)[kStages],
                                                         std::uint64_t (&empty)[kStages],
                                                         std::uint32_t (&vmask)[kStages],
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
    const std::uint32_t first_tile = tile_begin + static_cast<std::uint32_t>(p_wg);
    if (first_tile >= tile_end) return;
    const std::uint32_t my_steps = (tile_end - 1u - first_tile) / kMathWgs + 1u;
    const std::uint64_t k_l2_hint = l2_policy_evict_first();
    int4 cached_pages = make_int4(-1, -1, -1, -1);
    for (std::uint32_t step = 0u; step < my_steps; ++step) {
        const std::uint32_t tile = first_tile + step * kMathWgs;
        if ((step & 31u) == 0u) {
            const std::uint32_t p_tile = first_tile + (step + static_cast<std::uint32_t>(lane)) * kMathWgs;
            cached_pages = g32_prefetch_tile_pages(
                p, req_pages, page_shift, chunk_rows, num_chunks, p_tile, tile_end, max_vis);
        }
        const int src_lane = static_cast<int>(step & 31u);
        int4 pages;
        pages.x = __shfl_sync(0xffffffffu, cached_pages.x, src_lane);
        pages.y = (num_chunks >= 2u) ? __shfl_sync(0xffffffffu, cached_pages.y, src_lane) : -1;
        pages.z = (num_chunks >= 4u) ? __shfl_sync(0xffffffffu, cached_pages.z, src_lane) : -1;
        pages.w = (num_chunks >= 4u) ? __shfl_sync(0xffffffffu, cached_pages.w, src_lane) : -1;

        if (lane == 0) {
            const std::uint32_t stage = step % kStages;
            const std::uint32_t phase = (step / kStages) & 1u;
            if (step >= static_cast<std::uint32_t>(kStages)) {
                mbarrier_wait_parity(&empty[stage], phase ^ 1u);
            }
            g32_issue_tile_from_pages<true>(
                kv[stage], &full[stage], &vmask[stage],
                p, pages, page_mask, scale_plane_offset, chunk_rows, num_chunks, tile, k_l2_hint);
        }
    }
}

template <bool HasRow4>
struct Mr5L2Shared {
    static constexpr int kStages = 4;
    static constexpr int kMaxRows = HasRow4 ? 5 : 4;
    static constexpr int kSbufSlots = 2;

    alignas(1024) std::uint8_t q[4 * kHeads * kHeadDim];                            // 16 KB (rows 0..3)
    alignas(1024) std::uint8_t q4[HasRow4 ? (kHeads * kHeadDim) : 16];              //  4 KB (row 4)
    alignas(1024) std::uint8_t w2[2048];                                            //  2 KB (rows 0..3)
    alignas(128) G32KvTile kv[kMathWgs][kStages];                                   // 34,816 B
    alignas(16) float score_buf[kMathWgs][kSbufSlots][kMaxRows][kTilePositions];    // 8 KB or 10 KB

    std::uint64_t full[kMathWgs][kStages];
    std::uint64_t empty[kMathWgs][kStages];
    std::uint32_t vmask[kMathWgs][kStages];

    float weights[kMaxRows][kHeads];
    float w2_scale[4];
    float w2_inv[4];
    FoldTable fold;

    std::uint32_t vis[kMaxRows];
    std::uint8_t row_active[kMaxRows];
    std::uint32_t cta_c_beg;
    std::uint32_t cta_c_end;
    std::uint32_t prod_i;
    std::uint32_t prod_acc;
    std::uint32_t math_i;
    std::uint32_t math_acc;
};

static_assert(sizeof(Mr5L2Shared<false>) + 1024 <= 227 * 1024, "Mr5L2Shared<false> exceeds SMEM");
static_assert(sizeof(Mr5L2Shared<true>) + 1024 <= 227 * 1024, "Mr5L2Shared<true> exceeds SMEM");

// Non-aligned named barrier for warp-specialized producer/math branches:
// PTX `bar.sync` (`.aligned`) requires uniform CTA call-site convergence across participating
// warps, whereas `barrier.sync` supports divergent warp-specialized producer/consumer call sites.
__device__ __forceinline__ void ws_named_barrier(int id, int threads) {
    asm volatile("barrier.sync %0, %1;" :: "r"(id), "r"(threads) : "memory");
}

__device__ __forceinline__ std::uint32_t mr5_group_shard_tiles(
    std::uint32_t max_vis,
    std::uint32_t shard_count,
    std::uint32_t shard_rank,
    std::uint32_t& shard_begin_out,
    std::uint32_t& shard_end_out) {
    if (max_vis == 0u) {
        shard_begin_out = 0u;
        shard_end_out = 0u;
        return 0u;
    }
    const std::uint32_t total_tiles = (max_vis + kTilePositions - 1u) / kTilePositions;
    const std::uint32_t tiles_per_shard = (total_tiles + shard_count - 1u) / shard_count;
    const std::uint32_t sb = min(total_tiles, shard_rank * tiles_per_shard);
    const std::uint32_t se = min(total_tiles, sb + tiles_per_shard);
    shard_begin_out = sb;
    shard_end_out = se;
    return se - sb;
}

template <bool EmitBlk, bool HasRow4, bool UseFp16 = false>
__global__ void __launch_bounds__(kG32CtaThreads, 1)
mr5_score_l2_kernel(const __grid_constant__ IndexerFullScanParams p,
                    const uint4* __restrict__ mr5_groups,
                    const Mr5WaveDesc* __restrict__ wave_meta,
                    const L2WavePlan* __restrict__ l2_plan,
                    std::int32_t wave_idx,
                    float* __restrict__ pos_scores_out) {
    using Shared = Mr5L2Shared<HasRow4>;
    constexpr int kStages = Shared::kStages;
    constexpr int kMaxRows = Shared::kMaxRows;

    if (static_cast<std::uint32_t>(wave_idx) >= __ldg(&l2_plan->num_mr5_waves)) return;
    const Mr5WaveDesc wd = load_mr5_wave_desc(wave_meta + wave_idx);
    const std::uint32_t g_beg = wd.g_beg;
    const std::uint32_t g_end = wd.g_end;
    if (g_beg >= g_end) return;

    const std::uint32_t ng = g_end - g_beg;
    const int tid = threadIdx.x;
    extern __shared__ std::uint8_t raw_shared[];
    auto& s = *reinterpret_cast<Shared*>(
        raw_shared + ((1024u - (smem_u32(raw_shared) & 1023u)) & 1023u));

    const std::uint32_t shard_count = static_cast<std::uint32_t>(p.shard_count > 1 ? p.shard_count : 1);
    const std::uint32_t shard_rank = static_cast<std::uint32_t>(p.shard_count > 1 ? p.shard_rank : 0);
    const std::uint32_t rpp = static_cast<std::uint32_t>(p.rows_per_page);
    const std::uint32_t page_shift = static_cast<std::uint32_t>(ctz_u32(rpp));
    const std::uint32_t page_mask = rpp - 1u;
    const std::int64_t scale_plane_offset = static_cast<std::int64_t>(rpp) * kPackedBytesPerHead;
    const std::uint32_t chunk_rows = (rpp < static_cast<std::uint32_t>(kTilePositions))
                                         ? rpp
                                         : static_cast<std::uint32_t>(kTilePositions);
    const std::uint32_t chunk_shift = static_cast<std::uint32_t>(ctz_u32(chunk_rows));
    const std::uint32_t num_chunks = static_cast<std::uint32_t>(kTilePositions) >> chunk_shift;

    // Partition all wave shard tiles in 4-tile chunks (1 tile/math-WG) evenly across gridDim.x
    // CTAs once on thread 0 and store bounds in SMEM so the 32-reg producer WG has zero spills.
    if (tid == 0) {
        std::uint32_t total_work_chunks = 0u;
        for (std::uint32_t i = 0u; i < ng; ++i) {
            const uint4 grp = __ldg(mr5_groups + (g_beg + i));
            const std::int32_t req = p.row_requests[static_cast<std::int32_t>(grp.x)];
            if (req < 0 || req >= p.num_reqs || grp.w == 0u) continue;
            std::uint32_t sb = 0u, se = 0u;
            const std::uint32_t st = mr5_group_shard_tiles(grp.w, shard_count, shard_rank, sb, se);
            total_work_chunks += (st + 3u) >> 2;
        }
        s.cta_c_beg = static_cast<std::uint32_t>(
            (static_cast<std::uint64_t>(blockIdx.x) * total_work_chunks) / gridDim.x);
        s.cta_c_end = static_cast<std::uint32_t>(
            (static_cast<std::uint64_t>(blockIdx.x + 1u) * total_work_chunks) / gridDim.x);
        s.prod_i = 0u;
        s.prod_acc = 0u;
        s.math_i = 0u;
        s.math_acc = 0u;
    }
    __syncthreads();
    if (s.cta_c_beg >= s.cta_c_end) return;

    // Split producer WG and math WGs into non-reconverging persistent loops so ptxas honors
    // setmaxnreg<32>/<112> with ZERO C7507/C7512 serialization while keeping grid = 132 CTAs!
    if (tid >= kMathThreads) {
        warpgroup_reg_dealloc<32>();
        const int p_wg = (tid - kMathThreads) >> 5;
        const int lane = tid & 31;
        const std::uint32_t c_beg = s.cta_c_beg;
        const std::uint32_t c_end = s.cta_c_end;
        std::uint32_t prod_i = 0u;
        std::uint32_t prod_acc = 0u;
        for (;;) {
            std::uint32_t i = prod_i;
            std::uint32_t acc = prod_acc;
            std::uint32_t tile_begin = 0u, tile_end = 0u, max_vis = 0u;
            std::int32_t req = -1;
            bool found = false;
            for (; i < ng && acc < c_end; ++i) {
                const uint4 grp = __ldg(mr5_groups + (g_beg + i));
                const std::int32_t r0 = static_cast<std::int32_t>(grp.x);
                max_vis = grp.w;
                req = p.row_requests[r0];
                if (req < 0 || req >= p.num_reqs || max_vis == 0u) continue;
                std::uint32_t sb = 0u, se = 0u;
                const std::uint32_t st = mr5_group_shard_tiles(max_vis, shard_count, shard_rank, sb, se);
                const std::uint32_t gc = (st + 3u) >> 2;
                const std::uint32_t next_acc = acc + gc;
                if (next_acc <= c_beg) {
                    acc = next_acc;
                    continue;
                }
                const std::uint32_t loc_beg = (c_beg > acc) ? (c_beg - acc) : 0u;
                const std::uint32_t loc_end = (c_end < next_acc) ? (c_end - acc) : gc;
                acc = next_acc;
                tile_begin = min(se, sb + (loc_beg << 2));
                tile_end = min(se, sb + (loc_end << 2));
                if (tile_begin < tile_end) {
                    found = true;
                    break;
                }
            }
            if (!found) break;
            prod_i = i + 1u;
            prod_acc = acc;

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
            // Bar 0 (640T): mbarrier init visible to math WGs.
            ws_named_barrier(0, kG32CtaThreads);

            const std::int32_t* req_pages = resolve_page_table_row(
                p.page_table, p.page_table_row_stride, p.page_table_num_rows, p.req_slot_ids, p.num_reqs, req);
            mr5_l2_run_producer_warp<kStages>(
                s.kv[p_wg], s.full[p_wg], s.empty[p_wg], s.vmask[p_wg],
                p, req_pages, page_shift, page_mask, scale_plane_offset,
                chunk_rows, num_chunks, tile_begin, tile_end, max_vis, p_wg, lane);

            // Bar 0 (640T): ensure math WGs finished consuming s.kv/s.full/s.empty before
            // invalidating mbarriers prior to the next persistent task's mbarrier_init.
            ws_named_barrier(0, kG32CtaThreads);
            if (tid == kMathThreads) {
#pragma unroll
                for (int w = 0; w < kMathWgs; ++w) {
#pragma unroll
                    for (int st = 0; st < kStages; ++st) {
                        mbarrier_inval(&s.full[w][st]);
                        mbarrier_inval(&s.empty[w][st]);
                    }
                }
            }
        }
        return;
    }

    warpgroup_reg_alloc<112>();
    if (tid == 0) s.fold = make_fold_table();
    select::named_barrier(kMathBarrierId, kMathThreads);

    const std::int32_t pos_stride = static_cast<std::int32_t>(wd.pos_stride);
    const std::int32_t blk_stride =
        EmitBlk ? static_cast<std::int32_t>(wd.blk_stride) : 0;
    const std::uint32_t blk_off_elems = EmitBlk ? wd.blk_off : 0u;

    const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
    const int t_in_wg = tid & 127;
    const int warp_in_wg = __shfl_sync(0xffffffffu, t_in_wg >> 5, 0);
    const int lane = tid & 31;
    const int quad = lane & 3;
    const std::uint32_t tok_in_blk = static_cast<std::uint32_t>(lane >> 2);
    const std::uint32_t local0 = static_cast<std::uint32_t>(warp_in_wg * 16) + tok_in_blk;
    const std::uint32_t local1 = local0 + 8u;
    const float invalid_f = __uint_as_float(kInvalidScoreBits);
    const std::uint64_t score_l2_hint = l2_policy_evict_last();

    const std::uint32_t c_beg = s.cta_c_beg;
    const std::uint32_t c_end = s.cta_c_end;
    std::uint32_t math_i = 0u;
    std::uint32_t math_acc = 0u;
    for (;;) {
    std::uint32_t i = math_i;
    std::uint32_t acc = math_acc;
    uint4 grp = make_uint4(0u, 0u, 0u, 0u);
    std::uint32_t shard_begin = 0u, tile_begin = 0u, tile_end = 0u;
    bool found = false;
    for (; i < ng && acc < c_end; ++i) {
        grp = __ldg(mr5_groups + (g_beg + i));
        const std::int32_t r0_chk = static_cast<std::int32_t>(grp.x);
        const std::uint32_t mv_chk = grp.w;
        const std::int32_t req_chk = p.row_requests[r0_chk];
        if (req_chk < 0 || req_chk >= p.num_reqs || mv_chk == 0u) continue;
        std::uint32_t shard_end = 0u;
        const std::uint32_t shard_tiles =
            mr5_group_shard_tiles(mv_chk, shard_count, shard_rank, shard_begin, shard_end);
        const std::uint32_t g_chunks = (shard_tiles + 3u) >> 2;
        const std::uint32_t next_acc = acc + g_chunks;
        if (next_acc <= c_beg) {
            acc = next_acc;
            continue;
        }
        const std::uint32_t loc_beg = (c_beg > acc) ? (c_beg - acc) : 0u;
        const std::uint32_t loc_end = (c_end < next_acc) ? (c_end - acc) : g_chunks;
        acc = next_acc;
        tile_begin = min(shard_end, shard_begin + (loc_beg << 2));
        tile_end = min(shard_end, shard_begin + (loc_end << 2));
        if (tile_begin < tile_end) {
            found = true;
            break;
        }
    }
    if (!found) break;
    math_i = i + 1u;
    math_acc = acc;
    const std::int32_t r0 = static_cast<std::int32_t>(grp.x);
    const int r_cnt = static_cast<int>(grp.y);
    const std::int64_t slot_base = static_cast<std::int64_t>(grp.z);
    const std::uint32_t max_vis = grp.w;

    if (tid < kMaxRows) {
        s.vis[tid] = 0u;
        s.row_active[tid] = 0u;
        if (tid < r_cnt) {
            const std::int32_t lim = clamp_causal_limit(
                p.row_causal_limits[r0 + tid], p.max_pages, p.rows_per_page);
            if (lim > kTopK) {
                s.vis[tid] = static_cast<std::uint32_t>(lim);
                s.row_active[tid] = 1u;
            }
        }
    }
    select::named_barrier(kMathBarrierId, kMathThreads);

    // Build Q panels for rows 0..3 (4 WGs in parallel) + row 4 (WG 0 when HasRow4).
    {
        const int sub_r = tid >> 7;
        const int q_t = tid & 127;
        if (sub_r < r_cnt && s.row_active[sub_r]) {
            build_q_smem_g32(s.q, s.weights[sub_r], s.fold, p, r0 + sub_r, sub_r * kHeads, q_t);
        } else {
            zero_q_smem_g32(s.q, s.weights[sub_r], sub_r * kHeads, q_t);
        }
        if constexpr (HasRow4) {
            if (sub_r == 0) {
                if (4 < r_cnt && s.row_active[4]) {
                    build_q_smem_g32(s.q4, s.weights[4], s.fold, p, r0 + 4, 0, q_t);
                } else {
                    zero_q_smem_g32(s.q4, s.weights[4], 0, q_t);
                }
            }
        }
    }
    select::named_barrier(kMathBarrierId, kMathThreads);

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
        select::named_barrier(kMathBarrierId, kMathThreads);

        {
            const std::uint32_t b = static_cast<std::uint32_t>(tid) * 4u;
            const std::uint32_t chunk = b >> 7;
            const std::uint32_t n = (b & 127u) >> 4;
            const std::uint32_t k = (chunk << 3) + ((b & 15u) >> 1);
            std::uint32_t packed = 0u;
            if (n < 4u && static_cast<int>(n) < r_cnt && s.row_active[n] && ((k >> 5) == n)) {
                const float sc = s.w2_scale[n];
                const __half2 h2 = __floats2half2_rn(
                    s.weights[n][k & 31u] * sc, s.weights[n][(k & 31u) + 1u] * sc);
                packed = *reinterpret_cast<const std::uint32_t*>(&h2);
            }
            *reinterpret_cast<std::uint32_t*>(s.w2 + b) = packed;
            fence_proxy_async_shared();
        }
    } else {
        fence_proxy_async_shared();
    }
    // Bar 0 (640T): wait for producer WG mbarrier_init & publish Q/w2 before starting TMA+WGMMA.
    ws_named_barrier(0, kG32CtaThreads);

    const std::uint32_t first_tile = tile_begin + static_cast<std::uint32_t>(wg);
    const std::uint32_t my_steps = __shfl_sync(
        0xffffffffu,
        (first_tile < tile_end) ? ((tile_end - 1u - first_tile) / kMathWgs + 1u) : 0u,
        0);

    auto store_row_scores = [&](int rr, int sbuf, std::uint32_t tile) {
        if (!s.row_active[rr]) return;
        const std::int64_t slot_row = slot_base + rr;
        const std::uint32_t dense_tile = tile - shard_begin;
        if constexpr (UseFp16) {
            std::uint16_t* pos_h = reinterpret_cast<std::uint16_t*>(pos_scores_out);
            if (lane < 8) {
                const float4* sp = reinterpret_cast<const float4*>(s.score_buf[wg][sbuf][rr] + lane * 8);
                const float4 a = sp[0];
                const float4 b = sp[1];
                const uint4 hv = make_uint4(
                    encode_score_fp16x2(a.x, a.y),
                    encode_score_fp16x2(a.z, a.w),
                    encode_score_fp16x2(b.x, b.y),
                    encode_score_fp16x2(b.z, b.w));
                std::uint16_t* dst = pos_h + slot_row * static_cast<std::int64_t>(pos_stride) +
                                     static_cast<std::int64_t>(dense_tile * kTilePositions);
                st_global_wb_hint_u4(reinterpret_cast<uint4*>(dst) + lane, hv, score_l2_hint);
            }
            if constexpr (EmitBlk) {
                if (lane >= 8 && lane < 16) {
                    const int b_loc = lane - 8;
                    const float4* bp = reinterpret_cast<const float4*>(s.score_buf[wg][sbuf][rr] + b_loc * 8);
                    const float4 a = bp[0];
                    const float4 b = bp[1];
                    float mx = -INFINITY;
                    bool any_valid = false;
                    auto upd_mx = [&](float v) {
                        if (is_valid_score(v)) {
                            mx = any_valid ? fmaxf(mx, v) : v;
                            any_valid = true;
                        }
                    };
                    upd_mx(a.x); upd_mx(a.y); upd_mx(a.z); upd_mx(a.w);
                    upd_mx(b.x); upd_mx(b.y); upd_mx(b.z); upd_mx(b.w);
                    const std::uint32_t blk_global =
                        tile * kBlocksPerTile + static_cast<std::uint32_t>(b_loc);
                    const std::uint32_t last_blk = (s.vis[rr] - 1u) >> 3;
                    const std::uint16_t b_out_h =
                        (!any_valid) ? kInvalidScoreFp16
                                     : ((blk_global == last_blk) ? kPosInfFp16 : encode_score_fp16(mx));
                    std::uint16_t* bdst = pos_h + static_cast<std::size_t>(blk_off_elems) +
                                          slot_row * static_cast<std::int64_t>(blk_stride) +
                                          static_cast<std::int64_t>(dense_tile * kBlocksPerTile);
                    st_global_wb_hint_u16(bdst + b_loc, b_out_h, score_l2_hint);
                }
            }
        } else {
            if (lane < 16) {
                const float4 fv = reinterpret_cast<const float4*>(s.score_buf[wg][sbuf][rr])[lane];
                float* dst = pos_scores_out + slot_row * static_cast<std::int64_t>(pos_stride) +
                             static_cast<std::int64_t>(dense_tile * kTilePositions);
                st_global_wb_hint_f4(reinterpret_cast<float4*>(dst) + lane, fv, score_l2_hint);
            }
            if constexpr (EmitBlk) {
                if (lane >= 16 && lane < 24) {
                    const int b_loc = lane - 16;
                    const float4* bp = reinterpret_cast<const float4*>(s.score_buf[wg][sbuf][rr] + b_loc * 8);
                    const float4 a = bp[0];
                    const float4 b = bp[1];
                    float mx = -INFINITY;
                    bool any_valid = false;
                    auto upd_mx = [&](float v) {
                        if (is_valid_score(v)) {
                            mx = any_valid ? fmaxf(mx, v) : v;
                            any_valid = true;
                        }
                    };
                    upd_mx(a.x); upd_mx(a.y); upd_mx(a.z); upd_mx(a.w);
                    upd_mx(b.x); upd_mx(b.y); upd_mx(b.z); upd_mx(b.w);
                    const std::uint32_t blk_global =
                        tile * kBlocksPerTile + static_cast<std::uint32_t>(b_loc);
                    const std::uint32_t last_blk = (s.vis[rr] - 1u) >> 3;
                    const float b_out =
                        (!any_valid) ? invalid_f : ((blk_global == last_blk) ? INFINITY : mx);
                    float* bdst = pos_scores_out + static_cast<std::size_t>(blk_off_elems) +
                                  slot_row * static_cast<std::int64_t>(blk_stride) +
                                  static_cast<std::int64_t>(dense_tile * kBlocksPerTile);
                    st_global_wb_hint_f32(bdst + b_loc, b_out, score_l2_hint);
                }
            }
        }
    };

    if (r_cnt == 1) {
        const std::uint64_t q0_base = make_q_descriptor(s.q, 0);
        const std::uint64_t q0_d[4] = {q0_base, q0_base + 2ull, q0_base + 4ull, q0_base + 6ull};
        float w_reg[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            w_reg[2 * j] = s.weights[0][8 * j + 2 * quad];
            w_reg[2 * j + 1] = s.weights[0][8 * j + 2 * quad + 1];
        }
        const std::uint32_t v_row = s.vis[0];
        int sbuf = 0;
        for (std::uint32_t step = 0u; step < my_steps; ++step) {
            const std::uint32_t stage = step % kStages;
            const std::uint32_t phase = (step / kStages) & 1u;
            mbarrier_wait_parity(&s.full[wg][stage], phase);

            const std::uint32_t tile = first_tile + step * kMathWgs;
            const std::uint32_t vmask = s.vmask[wg][stage];
            const std::uint32_t pos0 = tile * kTilePositions + local0;
            const std::uint32_t pos1 = pos0 + 8u;
            const bool c0 = (((vmask >> (local0 >> chunk_shift)) & 1u) != 0u);
            const bool c1 = (((vmask >> (local1 >> chunk_shift)) & 1u) != 0u);
            const bool v0 = (pos0 < max_vis) && c0;
            const bool v1 = (pos1 < max_vis) && c1;

            uint4 d0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 d1 = make_uint4(0u, 0u, 0u, 0u);
            std::uint32_t s0 = 0u, s1 = 0u;
            const G32KvTile& src = s.kv[wg][stage];
            // Consume every TMA-loaded chunk position before releasing empty[stage] so partial
            // tail pages do not leave unread async-written bytes across persistent task reuse.
            if (c0) {
                uint4 t_d0;
                const std::uint32_t d0_addr = smem_u32(src.data + local0 * kPackedBytesPerHead + quad * 16);
                const std::uint32_t s0_addr = smem_u32(&src.scales[local0]);
                asm volatile(
                    "ld.shared.v4.u32 {%0,%1,%2,%3}, [%5];\n\t"
                    "ld.shared.u32 %4, [%6];\n\t"
                    "and.b32 %4, %4, %7;"
                    : "=r"(t_d0.x), "=r"(t_d0.y), "=r"(t_d0.z), "=r"(t_d0.w), "=r"(s0)
                    : "r"(d0_addr), "r"(s0_addr), "r"(v0 ? 0xffffffffu : 0u)
                    : "memory");
                if (v0) {
                    d0 = t_d0;
                }
            }
            if (c1) {
                uint4 t_d1;
                const std::uint32_t d1_addr = smem_u32(src.data + local1 * kPackedBytesPerHead + quad * 16);
                const std::uint32_t s1_addr = smem_u32(&src.scales[local1]);
                asm volatile(
                    "ld.shared.v4.u32 {%0,%1,%2,%3}, [%5];\n\t"
                    "ld.shared.u32 %4, [%6];\n\t"
                    "and.b32 %4, %4, %7;"
                    : "=r"(t_d1.x), "=r"(t_d1.y), "=r"(t_d1.z), "=r"(t_d1.w), "=r"(s1)
                    : "r"(d1_addr), "r"(s1_addr), "r"(v1 ? 0xffffffffu : 0u)
                    : "memory");
                if (v1) {
                    d1 = t_d1;
                }
            }
            fence_proxy_async_shared();
            mbarrier_arrive(&s.empty[wg][stage]);

            const std::uint32_t e0 = max_scale_exp(s0);
            const std::uint32_t e1 = max_scale_exp(s1);
            const std::uint32_t diff0 = scale_diff_clamped(s0, e0, quad);
            const std::uint32_t diff1 = scale_diff_clamped(s1, e1, quad);
            const std::uint32_t l0 = s.fold.lo[diff0], h0 = s.fold.hi[diff0];
            const std::uint32_t l1 = s.fold.lo[diff1], h1 = s.fold.hi[diff1];

            std::uint32_t a[4][4];
            const std::uint32_t w0[4] = {d0.x, d0.y, d0.z, d0.w};
            const std::uint32_t w1[4] = {d1.x, d1.y, d1.z, d1.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint2 f0 = fold_group8(w0[j], l0, h0);
                const uint2 f1 = fold_group8(w1[j], l1, h1);
                a[j][0] = f0.x; a[j][1] = f1.x; a[j][2] = f0.y; a[j][3] = f1.y;
            }

            float acc[16];
            rs_issue_four_m64n32(acc, a, q0_d);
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

            if (quad == 0) {
                s.score_buf[wg][sbuf][0][local0] = (v0 && pos0 < v_row) ? sc0 : invalid_f;
                s.score_buf[wg][sbuf][0][local1] = (v1 && pos1 < v_row) ? sc1 : invalid_f;
            }
            select::named_barrier(2 + wg, 128);
            if (warp_in_wg == 0) {
                store_row_scores(0, sbuf, tile);
            }
            sbuf ^= 1;
        }
    } else {
        // Unified Register-A WGMMA path for r_cnt in 2..5 (single K read + single K fold shared across all rows!).
        const std::uint64_t q_base = make_q_descriptor(s.q, 0);
        const std::uint64_t w2_base = make_w2_descriptor(s.w2, 0);
        const float inv_e = (quad < 2) ? s.w2_inv[2 * quad] : 0.0f;
        const float inv_o = (quad < 2) ? s.w2_inv[2 * quad + 1] : 0.0f;
        const std::uint32_t vr_e = (quad < 2) ? s.vis[2 * quad] : 0u;
        const std::uint32_t vr_o = (quad < 2) ? s.vis[2 * quad + 1] : 0u;
        const bool has_r4 = HasRow4 && (r_cnt == 5) && (s.row_active[4] != 0u);
        float w4_reg[HasRow4 ? 8 : 1];
        if constexpr (HasRow4) {
            if (has_r4) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    w4_reg[2 * j] = s.weights[4][8 * j + 2 * quad];
                    w4_reg[2 * j + 1] = s.weights[4][8 * j + 2 * quad + 1];
                }
            }
        }
        int sbuf = 0;

        for (std::uint32_t step = 0u; step < my_steps; ++step) {
            const std::uint32_t stage = step % kStages;
            const std::uint32_t phase = (step / kStages) & 1u;
            mbarrier_wait_parity(&s.full[wg][stage], phase);

            const std::uint32_t tile = first_tile + step * kMathWgs;
            const std::uint32_t vmask = s.vmask[wg][stage];
            const std::uint32_t pos0 = tile * kTilePositions + local0;
            const std::uint32_t pos1 = pos0 + 8u;
            const bool c0 = (((vmask >> (local0 >> chunk_shift)) & 1u) != 0u);
            const bool c1 = (((vmask >> (local1 >> chunk_shift)) & 1u) != 0u);
            const bool v0 = (pos0 < max_vis) && c0;
            const bool v1 = (pos1 < max_vis) && c1;

            std::uint32_t a[4][4];
            float ksc0, ksc1;
            {
                uint4 d0 = make_uint4(0u, 0u, 0u, 0u);
                uint4 d1 = make_uint4(0u, 0u, 0u, 0u);
                std::uint32_t s0 = 0u, s1 = 0u;
                const G32KvTile& src = s.kv[wg][stage];
                if (c0) {
                    uint4 t_d0;
                    const std::uint32_t d0_addr = smem_u32(src.data + local0 * kPackedBytesPerHead + quad * 16);
                    const std::uint32_t s0_addr = smem_u32(&src.scales[local0]);
                    asm volatile(
                        "ld.shared.v4.u32 {%0,%1,%2,%3}, [%5];\n\t"
                        "ld.shared.u32 %4, [%6];\n\t"
                        "and.b32 %4, %4, %7;"
                        : "=r"(t_d0.x), "=r"(t_d0.y), "=r"(t_d0.z), "=r"(t_d0.w), "=r"(s0)
                        : "r"(d0_addr), "r"(s0_addr), "r"(v0 ? 0xffffffffu : 0u)
                        : "memory");
                    if (v0) {
                        d0 = t_d0;
                    }
                }
                if (c1) {
                    uint4 t_d1;
                    const std::uint32_t d1_addr = smem_u32(src.data + local1 * kPackedBytesPerHead + quad * 16);
                    const std::uint32_t s1_addr = smem_u32(&src.scales[local1]);
                    asm volatile(
                        "ld.shared.v4.u32 {%0,%1,%2,%3}, [%5];\n\t"
                        "ld.shared.u32 %4, [%6];\n\t"
                        "and.b32 %4, %4, %7;"
                        : "=r"(t_d1.x), "=r"(t_d1.y), "=r"(t_d1.z), "=r"(t_d1.w), "=r"(s1)
                        : "r"(d1_addr), "r"(s1_addr), "r"(v1 ? 0xffffffffu : 0u)
                        : "memory");
                    if (v1) {
                        d1 = t_d1;
                    }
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

            float reduced[4];
            {
                float acc[64];
                const std::uint64_t q_d[4] = {q_base, q_base + 2ull, q_base + 4ull, q_base + 6ull};
                rs_issue_four_m64n128(acc, a, q_d);
                wgmma_wait_group<0>();
                rs_relu_reduce_8x_m64n8k16(reduced, acc, w2_base);
                wgmma_wait_group<0>();
            }

            float sc4_0 = 0.0f;
            float sc4_1 = 0.0f;
            if constexpr (HasRow4) {
                if (has_r4) {
                    const std::uint64_t q4_base = make_q_descriptor(s.q4, 0);
                    const std::uint64_t q4_d[4] = {q4_base, q4_base + 2ull, q4_base + 4ull, q4_base + 6ull};
                    float acc4[16];
                    rs_issue_four_m64n32(acc4, a, q4_d);
                    wgmma_wait_group<0>();
                    float p0 = 0.0f, p1 = 0.0f;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int base = 4 * j;
                        p0 = fmaf(w4_reg[2 * j], fmaxf(acc4[base], 0.0f), p0);
                        p0 = fmaf(w4_reg[2 * j + 1], fmaxf(acc4[base + 1], 0.0f), p0);
                        p1 = fmaf(w4_reg[2 * j], fmaxf(acc4[base + 2], 0.0f), p1);
                        p1 = fmaf(w4_reg[2 * j + 1], fmaxf(acc4[base + 3], 0.0f), p1);
                    }
                    p0 += __shfl_xor_sync(0xffffffffu, p0, 1);
                    p1 += __shfl_xor_sync(0xffffffffu, p1, 1);
                    p0 += __shfl_xor_sync(0xffffffffu, p0, 2);
                    p1 += __shfl_xor_sync(0xffffffffu, p1, 2);
                    sc4_0 = sanitize_indexer_score(p0 * ksc0);
                    sc4_1 = sanitize_indexer_score(p1 * ksc1);
                }
            }

            if (quad < 2) {
                const int r_e = 2 * quad;
                const int r_o = r_e + 1;
                s.score_buf[wg][sbuf][r_e][local0] = (v0 && pos0 < vr_e) ? sanitize_indexer_score(reduced[0] * inv_e * ksc0) : invalid_f;
                s.score_buf[wg][sbuf][r_e][local1] = (v1 && pos1 < vr_e) ? sanitize_indexer_score(reduced[2] * inv_e * ksc1) : invalid_f;
                s.score_buf[wg][sbuf][r_o][local0] = (v0 && pos0 < vr_o) ? sanitize_indexer_score(reduced[1] * inv_o * ksc0) : invalid_f;
                s.score_buf[wg][sbuf][r_o][local1] = (v1 && pos1 < vr_o) ? sanitize_indexer_score(reduced[3] * inv_o * ksc1) : invalid_f;
            }
            if constexpr (HasRow4) {
                if (has_r4 && quad == 2) {
                    const std::uint32_t vr4 = s.vis[4];
                    s.score_buf[wg][sbuf][4][local0] = (v0 && pos0 < vr4) ? sc4_0 : invalid_f;
                    s.score_buf[wg][sbuf][4][local1] = (v1 && pos1 < vr4) ? sc4_1 : invalid_f;
                }
            }
            select::named_barrier(2 + wg, 128);
            store_row_scores(warp_in_wg, sbuf, tile);
            if constexpr (HasRow4) {
                if (has_r4 && warp_in_wg == 0) {
                    store_row_scores(4, sbuf, tile);
                }
            }
            sbuf ^= 1;
        }
    }
    // Bar 0 (640T): sync with producer WG before invalidating/re-initializing mbarriers on next task!
    ws_named_barrier(0, kG32CtaThreads);
    }  // end persistent math task loop
}

// ============================================================================
// Stage 2 (Unified MR5 + G=32): 512-Thread (2 CTAs/SM = 264 persistent CTAs)
// Lean L2-Resident Fast-Select & Fused Zero-Idle 4-Dest NVLink Bulk-Push!
// - 512T, 2 CTAs/SM overlaps __syncthreads() & NVLink P2P stores with L2 reads!
// - Ultra-lean float4 L2 streaming for Pos (REG <= 48, STACK: 0) + register-resident
//   (8 floats/thread) for Blk <= 4096 (L20 128K TP4!).
// - Fast warp/CTA bitonic sort for boundary bin (collected <= 256, faster than 8-pass radix).
// ============================================================================

inline constexpr int kBulkSelThreads = 512;
inline constexpr int kBulkCollectCap = 4096;
inline constexpr int kBulkBlkFp32CollectCap = 3072;  // keeps FastSelectBlk512Shared strictly <= 48 KiB SMEM!

struct FastSelectPos512Shared {
    std::uint32_t warp_sums[16];
    std::uint32_t sub_hist[32];  // 32-bin exact sub-histogram for 5-bit FP16 remainder [0..31]
    union {
        std::uint32_t histogram[2048];
        std::uint32_t hist4[4][1024];  // 4-way striped 1024-bin Pass-1 histogram (16 KB, ZERO extra SMEM!)
        struct {
            std::uint32_t collect_keys[kBulkCollectCap];
            std::uint32_t collect_ids[kBulkCollectCap];
        } col;
        std::uint32_t collect_packed[kBulkCollectCap];  // FP16 packed: (sub << 27) | dense_id (16 KB!)
        std::uint64_t sort_u64[256];
    };
    select::Scratch scratch;
    alignas(16) select::Entry smem_out[kTopK];
    std::uint32_t merge_bin;
    std::uint32_t merge_above;
    std::uint32_t merge_cursor;
    std::uint32_t collect_cursor;
    std::uint32_t valid_count;
    std::uint32_t gt0_count;
    std::uint32_t eq0_count;
    std::uint32_t eq0_emitted;
    std::uint32_t group_max_vis;
    std::uint32_t out_count;
    std::uint32_t sub_thresh;
    std::uint32_t sub_above;
};

struct FastSelectBlk512Shared {
    std::uint32_t warp_sums[16];
    std::uint32_t sub_hist[32];  // 32-bin exact sub-histogram for 5-bit FP16 remainder [0..31]
    union {
        std::uint32_t histogram[4096];
        std::uint32_t hist4[4][1024];  // 4-way striped 1024-bin Pass-1 histogram (16 KB, ZERO extra SMEM!)
        struct {
            std::uint32_t collect_keys[kBulkBlkFp32CollectCap];
            std::uint32_t collect_ids[kBulkBlkFp32CollectCap];
        } col;
        std::uint32_t collect_packed[kBulkCollectCap];  // FP16 packed: (sub << 27) | dense_id (16 KB!)
        std::uint64_t sort_u64[256];
    };
    select::Scratch scratch;
    alignas(16) select::Entry smem_out[kMaxCandidateBlocks];
    std::uint32_t merge_bin;
    std::uint32_t merge_above;
    std::uint32_t merge_cursor;
    std::uint32_t collect_cursor;
    std::uint32_t valid_count;
    std::uint32_t gt0_count;
    std::uint32_t eq0_count;
    std::uint32_t eq0_emitted;
    std::uint32_t group_max_vis;
    std::uint32_t out_count;
    std::uint32_t sub_thresh;
    std::uint32_t sub_above;
};

static_assert(sizeof(FastSelectPos512Shared) + 64 <= 48 * 1024, "FastSelectPos512Shared exceeds 48 KiB SMEM");
static_assert(sizeof(FastSelectBlk512Shared) + 64 <= 48 * 1024, "FastSelectBlk512Shared exceeds 48 KiB SMEM");

__device__ __forceinline__ void find_bin_1024_512(const std::uint32_t* hist1024,
                                                  std::uint32_t need,
                                                  int tid,
                                                  std::uint32_t* warp_sums,
                                                  std::uint32_t* bin_out,
                                                  std::uint32_t* above_out) {
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (tid == 0) {
        *bin_out = 0u;
        *above_out = 0u;
    }
    const std::uint32_t b0 = 1023u - static_cast<std::uint32_t>(tid * 2);
    const std::uint32_t c0 = hist1024[b0];
    const std::uint32_t c1 = hist1024[b0 - 1u];
    const std::uint32_t tsum = c0 + c1;

    std::uint32_t winc = tsum;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const std::uint32_t v = __shfl_up_sync(0xffffffffu, winc, o);
        if (lane >= o) winc += v;
    }
    if (lane == 31) warp_sums[warp] = winc;
    __syncthreads();
    if (warp == 0) {
        const std::uint32_t ws = (lane < 16) ? warp_sums[lane] : 0u;
        std::uint32_t wscan = ws;
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) {
            const std::uint32_t v = __shfl_up_sync(0xffffffffu, wscan, o);
            if (lane >= o) wscan += v;
        }
        if (lane < 16) warp_sums[lane] = wscan - ws;
    }
    __syncthreads();
    const std::uint32_t before = warp_sums[warp] + (winc - tsum);
    if (before < need && need <= before + c0) {
        *bin_out = b0;
        *above_out = before;
    } else if (before + c0 < need && need <= before + tsum) {
        *bin_out = b0 - 1u;
        *above_out = before + c0;
    }
}

template <typename SharedT>
__device__ __noinline__ void emit_collected_boundary_512(SharedT& s,
                                                            std::uint32_t collected,
                                                            std::uint32_t base_out,
                                                            std::uint32_t rem,
                                                            std::uint32_t keep,
                                                            std::uint32_t id_base,
                                                            int tid,
                                                            int lane) {
    if (collected <= rem) {
        for (std::uint32_t idx = static_cast<std::uint32_t>(tid); idx < collected; idx += kBulkSelThreads) {
            const std::uint32_t k = s.col.collect_keys[idx];
            const std::uint32_t id = s.col.collect_ids[idx];
            s.smem_out[base_out + idx] = select::Entry{select::key_score(k), id_base + id};
        }
        // Barrier before overwriting s.merge_cursor so slower warps finish reading the old value.
        __syncthreads();
        if (tid == 0) s.merge_cursor = base_out + collected;
        return;
    }
    if (collected <= 32u) {
        if (tid < 32) {
            std::uint64_t v = 0ull;
            if (static_cast<std::uint32_t>(tid) < collected) {
                const std::uint32_t k = s.col.collect_keys[tid];
                const std::uint32_t id = s.col.collect_ids[tid];
                v = (static_cast<std::uint64_t>(k) << 32) | (~static_cast<std::uint64_t>(id) & 0xffffffffull);
            }
            v = select::warp_bitonic_desc_u64(v, lane);
            if (static_cast<std::uint32_t>(tid) < rem) {
                const std::uint32_t k = static_cast<std::uint32_t>(v >> 32);
                const std::uint32_t id = ~static_cast<std::uint32_t>(v);
                s.smem_out[base_out + tid] = select::Entry{select::key_score(k), id_base + id};
            }
        }
        // Barrier before overwriting s.merge_cursor so slower warps finish reading the old value.
        __syncthreads();
        if (tid == 0) s.merge_cursor = keep;
        return;
    }
    if (collected <= 256u) {
        const std::uint32_t n_pow2 = (collected <= 64u) ? 64u : ((collected <= 128u) ? 128u : 256u);
        std::uint64_t v = 0ull;
        if (static_cast<std::uint32_t>(tid) < collected) {
            const std::uint32_t k = s.col.collect_keys[tid];
            const std::uint32_t id = s.col.collect_ids[tid];
            v = (static_cast<std::uint64_t>(k) << 32) | (~static_cast<std::uint64_t>(id) & 0xffffffffull);
        }
        __syncthreads();
        if (static_cast<std::uint32_t>(tid) < n_pow2) {
            s.sort_u64[tid] = v;
        }
        __syncthreads();
        select::cta_bitonic_desc_u64(s.sort_u64, n_pow2, tid);
        if (static_cast<std::uint32_t>(tid) < rem) {
            const std::uint64_t sv = s.sort_u64[tid];
            const std::uint32_t k = static_cast<std::uint32_t>(sv >> 32);
            const std::uint32_t id = ~static_cast<std::uint32_t>(sv);
            s.smem_out[base_out + tid] = select::Entry{select::key_score(k), id_base + id};
        }
        if (tid == 0) s.merge_cursor = keep;
        return;
    }
    if (collected <= 2048u) {
        std::uint32_t c_key[4], c_id[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const std::uint32_t idx = static_cast<std::uint32_t>(tid + j * kBulkSelThreads);
            c_key[j] = (idx < collected) ? s.col.collect_keys[idx] : 0u;
            c_id[j] = (idx < collected) ? s.col.collect_ids[idx] : 0u;
        }
        const select::Threshold th = select::register_threshold<4>(c_key, c_id, rem, s.scratch, tid, kBulkSelThreads, 0);
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const bool want = (c_key[j] != 0u) && select::kept(c_key[j], c_id[j], th);
            const std::uint32_t mask = __ballot_sync(0xffffffffu, want);
            if (mask) {
                const int leader = __ffs(static_cast<int>(mask)) - 1;
                std::uint32_t base = 0u;
                if (lane == leader) base = atomicAdd(&s.merge_cursor, static_cast<std::uint32_t>(__popc(mask)));
                base = __shfl_sync(0xffffffffu, base, leader);
                if (want) {
                    const std::uint32_t o = base + static_cast<std::uint32_t>(__popc(mask & ((1u << lane) - 1u)));
                    if (o < keep) s.smem_out[o] = select::Entry{select::key_score(c_key[j]), id_base + c_id[j]};
                }
            }
        }
        return;
    }
    std::uint32_t c_key[8], c_id[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const std::uint32_t idx = static_cast<std::uint32_t>(tid + j * kBulkSelThreads);
        c_key[j] = (idx < collected) ? s.col.collect_keys[idx] : 0u;
        c_id[j] = (idx < collected) ? s.col.collect_ids[idx] : 0u;
    }
    const select::Threshold th = select::register_threshold<8>(c_key, c_id, rem, s.scratch, tid, kBulkSelThreads, 0);
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const bool want = (c_key[j] != 0u) && select::kept(c_key[j], c_id[j], th);
        const std::uint32_t mask = __ballot_sync(0xffffffffu, want);
        if (mask) {
            const int leader = __ffs(static_cast<int>(mask)) - 1;
            std::uint32_t base = 0u;
            if (lane == leader) base = atomicAdd(&s.merge_cursor, static_cast<std::uint32_t>(__popc(mask)));
            base = __shfl_sync(0xffffffffu, base, leader);
            if (want) {
                const std::uint32_t o = base + static_cast<std::uint32_t>(__popc(mask & ((1u << lane) - 1u)));
                if (o < keep) s.smem_out[o] = select::Entry{select::key_score(c_key[j]), id_base + c_id[j]};
            }
        }
    }
}

// Compact packed FP16 boundary resolver (uses 16 KB collect_packed[4096] = (sub<<27)|dense_id,
// where sub is the exact 5-bit remainder [0..31] inside 1024-bin bin1!).
template <typename SharedT>
__device__ __noinline__ void emit_collected_boundary_fp16_512(SharedT& s,
                                                              std::uint32_t collected,
                                                              std::uint32_t base_out,
                                                              std::uint32_t rem,
                                                              std::uint32_t keep,
                                                              std::uint32_t id_base,
                                                              std::uint32_t bin1,
                                                              bool in_pos_half,
                                                              int tid,
                                                              int lane) {
    constexpr std::uint32_t kIdMask = 0x07ffffffu;
    auto decode_sub = [&](std::uint32_t sub) -> float {
        const std::uint32_t raw = (bin1 << 5) | sub;
        const std::uint16_t h = in_pos_half ? static_cast<std::uint16_t>(raw)
                                            : static_cast<std::uint16_t>((~raw) & 0xffffu);
        return decode_score_fp16(h);
    };
    if (collected <= rem) {
        for (std::uint32_t idx = static_cast<std::uint32_t>(tid); idx < collected; idx += kBulkSelThreads) {
            const std::uint32_t pk = s.collect_packed[idx];
            s.smem_out[base_out + idx] = select::Entry{decode_sub(pk >> 27), id_base + (pk & kIdMask)};
        }
        __syncthreads();
        if (tid == 0) s.merge_cursor = base_out + collected;
        return;
    }
    if (collected <= 32u) {
        if (tid < 32) {
            std::uint64_t v = 0ull;
            if (static_cast<std::uint32_t>(tid) < collected) {
                const std::uint32_t pk = s.collect_packed[tid];
                const std::uint32_t k = (pk >> 27) + 1u;
                const std::uint32_t id = pk & kIdMask;
                v = (static_cast<std::uint64_t>(k) << 32) | (~static_cast<std::uint64_t>(id) & 0xffffffffull);
            }
            v = select::warp_bitonic_desc_u64(v, lane);
            if (static_cast<std::uint32_t>(tid) < rem) {
                const std::uint32_t sub = static_cast<std::uint32_t>(v >> 32) - 1u;
                const std::uint32_t id = ~static_cast<std::uint32_t>(v);
                s.smem_out[base_out + tid] = select::Entry{decode_sub(sub), id_base + id};
            }
        }
        __syncthreads();
        if (tid == 0) s.merge_cursor = keep;
        return;
    }
    if (collected <= 256u) {
        const std::uint32_t n_pow2 = (collected <= 64u) ? 64u : ((collected <= 128u) ? 128u : 256u);
        std::uint64_t v = 0ull;
        if (static_cast<std::uint32_t>(tid) < collected) {
            const std::uint32_t pk = s.collect_packed[tid];
            const std::uint32_t k = (pk >> 27) + 1u;
            const std::uint32_t id = pk & kIdMask;
            v = (static_cast<std::uint64_t>(k) << 32) | (~static_cast<std::uint64_t>(id) & 0xffffffffull);
        }
        __syncthreads();
        if (static_cast<std::uint32_t>(tid) < n_pow2) s.sort_u64[tid] = v;
        __syncthreads();
        select::cta_bitonic_desc_u64(s.sort_u64, n_pow2, tid);
        if (static_cast<std::uint32_t>(tid) < rem) {
            const std::uint64_t sv = s.sort_u64[tid];
            const std::uint32_t sub = static_cast<std::uint32_t>(sv >> 32) - 1u;
            const std::uint32_t id = ~static_cast<std::uint32_t>(sv);
            s.smem_out[base_out + tid] = select::Entry{decode_sub(sub), id_base + id};
        }
        if (tid == 0) s.merge_cursor = keep;
        return;
    }
    // Exact 32-bin sub-histogram over collected <= 4096 items (1-warp shuffle scan!).
    if (tid < 32) s.sub_hist[tid] = 0u;
    __syncthreads();
    for (std::uint32_t idx = static_cast<std::uint32_t>(tid); idx < collected; idx += kBulkSelThreads) {
        atomicAdd(&s.sub_hist[s.collect_packed[idx] >> 27], 1u);
    }
    __syncthreads();
    if (tid < 32) {
        const std::uint32_t c = s.sub_hist[31 - tid];
        std::uint32_t winc = c;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const std::uint32_t v = __shfl_up_sync(0xffffffffu, winc, o);
            if (lane >= o) winc += v;
        }
        const std::uint32_t before = winc - c;
        if (before < rem && rem <= winc) {
            s.sub_thresh = static_cast<std::uint32_t>(31 - tid);
            s.sub_above = before;
        }
    }
    __syncthreads();
    const std::uint32_t sub_th = s.sub_thresh;
    const std::uint32_t need_ties = rem - s.sub_above;
    // Emit all collected with sub > sub_th, and resolve sub == sub_th by smallest dense_id!
    const std::uint32_t padded_c = (collected + kBulkSelThreads - 1u) / kBulkSelThreads * kBulkSelThreads;
    for (std::uint32_t idx = static_cast<std::uint32_t>(tid); idx < padded_c; idx += kBulkSelThreads) {
        const std::uint32_t pk = (idx < collected) ? s.collect_packed[idx] : 0u;
        const bool want = (idx < collected) && ((pk >> 27) > sub_th);
        const std::uint32_t mask = __ballot_sync(0xffffffffu, want);
        if (mask) {
            const int leader = __ffs(static_cast<int>(mask)) - 1;
            std::uint32_t base = 0u;
            if (lane == leader) base = atomicAdd(&s.merge_cursor, static_cast<std::uint32_t>(__popc(mask)));
            base = __shfl_sync(0xffffffffu, base, leader);
            if (want) {
                const std::uint32_t o = base + static_cast<std::uint32_t>(__popc(mask & ((1u << lane) - 1u)));
                if (o < keep) s.smem_out[o] = select::Entry{decode_sub(pk >> 27), id_base + (pk & kIdMask)};
            }
        }
    }
    if (need_ties > 0u) {
        std::uint32_t c_key[8], c_id[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const std::uint32_t idx = static_cast<std::uint32_t>(tid + j * kBulkSelThreads);
            if (idx < collected) {
                const std::uint32_t pk = s.collect_packed[idx];
                if ((pk >> 27) == sub_th) {
                    c_key[j] = 1u;
                    c_id[j] = pk & kIdMask;
                } else {
                    c_key[j] = 0u;
                    c_id[j] = 0u;
                }
            } else {
                c_key[j] = 0u;
                c_id[j] = 0u;
            }
        }
        const select::Threshold th = select::register_threshold<8>(c_key, c_id, need_ties, s.scratch, tid, kBulkSelThreads, 0);
        __syncthreads();
        const float tie_score = decode_sub(sub_th);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const bool want = (c_key[j] != 0u) && select::kept(c_key[j], c_id[j], th);
            const std::uint32_t mask = __ballot_sync(0xffffffffu, want);
            if (mask) {
                const int leader = __ffs(static_cast<int>(mask)) - 1;
                std::uint32_t base = 0u;
                if (lane == leader) base = atomicAdd(&s.merge_cursor, static_cast<std::uint32_t>(__popc(mask)));
                base = __shfl_sync(0xffffffffu, base, leader);
                if (want) {
                    const std::uint32_t o = base + static_cast<std::uint32_t>(__popc(mask & ((1u << lane) - 1u)));
                    if (o < keep) s.smem_out[o] = select::Entry{tie_score, id_base + c_id[j]};
                }
            }
        }
    }
}

// Slow-path fallback for Pass-1 FP16 uint4 containing a non-positive/zero/NaN score (out-of-line so hot SWAR loop stays tiny!).
__device__ __noinline__ void hist_fp16_u4_slow(uint4 u,
                                               std::uint32_t* my_h,
                                               std::uint32_t& local_valid,
                                               std::uint32_t& local_gt0,
                                               std::uint32_t& local_eq0) {
    const std::uint16_t hv[8] = {
        static_cast<std::uint16_t>(u.x & 0xffffu), static_cast<std::uint16_t>(u.x >> 16),
        static_cast<std::uint16_t>(u.y & 0xffffu), static_cast<std::uint16_t>(u.y >> 16),
        static_cast<std::uint16_t>(u.z & 0xffffu), static_cast<std::uint16_t>(u.z >> 16),
        static_cast<std::uint16_t>(u.w & 0xffffu), static_cast<std::uint16_t>(u.w >> 16)};
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const std::uint16_t h = hv[e];
        if (h != kInvalidScoreFp16) {
            if (is_pos_fp16(h)) {
                ++local_valid;
                ++local_gt0;
                atomicAdd(&my_h[bin_gt0_fp16(h)], 1u);
            } else if ((h & 0x7fffu) == 0u) {
                ++local_valid;
                ++local_eq0;
            } else if ((h & 0x7fffu) <= 0x7c00u) {
                ++local_valid;
            }
        }
    }
}

// 4-Way Striped 1024-Bin SWAR-Branchless FP16 L2-Resident Fast Top-K Selector!
// - Pass 1: 3-op SWAR fast-path detects 8x positive valid FP16 in one check -> 8 unconditional
//   Hopper `ATOMS.POPC.INC.32` into 4 warp-striped 1024-bin copies (`hist4[4][1024]` = 16 KB,
//   unioned with `collect_packed[4096]` -> ZERO extra SMEM, faster than branched 1x2048!).
// - Pass 2: 3-instruction `__hmax2` SIMD fast-reject skips ~98%+ of uint4 loads in 4 cycles!
// - Boundary resolution: exact 5-bit sub-bin (`0..31`) packed into `collect_packed[4096]`, or
//   1-pass `__hmax2`-filtered Pass 3 when `in_bin1 > 4096` (ZERO multi-pass HBM radix_threshold EVER!).
template <typename SharedT>
__device__ __noinline__ void run_fast_select_fp16_512(SharedT& s,
                                                      const std::uint16_t* __restrict__ scores,
                                                      std::uint32_t n,
                                                      std::uint32_t id_base,
                                                      std::uint32_t keep,
                                                      int tid,
                                                      int lane) {
    constexpr std::uint32_t kIdMask = 0x07ffffffu;
    const int warp = tid >> 5;
    if (tid == 0) {
        s.merge_cursor = 0u;
        s.collect_cursor = 0u;
        s.valid_count = 0u;
        s.gt0_count = 0u;
        s.eq0_count = 0u;
        s.eq0_emitted = 0u;
    }
    if (tid < 32) s.sub_hist[tid] = 0u;
    // Zero 4 * 1024 = 4096 uint32 hist4 entries (8 coalesced STS per thread).
#pragma unroll
    for (int i = 0; i < 8; ++i) s.collect_packed[tid + i * kBulkSelThreads] = 0u;
    __syncthreads();

    auto emit_winner = [&](bool want, std::uint16_t h, std::uint32_t dense_id) {
        const std::uint32_t mask = __ballot_sync(0xffffffffu, want);
        if (mask) {
            const int leader = __ffs(static_cast<int>(mask)) - 1;
            std::uint32_t base = 0u;
            if (lane == leader) base = atomicAdd(&s.merge_cursor, static_cast<std::uint32_t>(__popc(mask)));
            base = __shfl_sync(0xffffffffu, base, leader);
            if (want) {
                const std::uint32_t o = base + static_cast<std::uint32_t>(__popc(mask & ((1u << lane) - 1u)));
                if (o < keep) s.smem_out[o] = select::Entry{decode_score_fp16(h), id_base + dense_id};
            }
        }
    };

    auto finish_out = [&]() {
        __syncthreads();
        if (tid == 0) s.out_count = min(s.merge_cursor, keep);
    };

    auto unpack8 = [](uint4 u, std::uint16_t (&hv)[8]) {
        hv[0] = static_cast<std::uint16_t>(u.x & 0xffffu);
        hv[1] = static_cast<std::uint16_t>(u.x >> 16);
        hv[2] = static_cast<std::uint16_t>(u.y & 0xffffu);
        hv[3] = static_cast<std::uint16_t>(u.y >> 16);
        hv[4] = static_cast<std::uint16_t>(u.z & 0xffffu);
        hv[5] = static_cast<std::uint16_t>(u.z >> 16);
        hv[6] = static_cast<std::uint16_t>(u.w & 0xffffu);
        hv[7] = static_cast<std::uint16_t>(u.w >> 16);
    };

    const std::uint32_t n_vec = n >> 3;  // 8 uint16 per uint4
    const std::uint32_t tail_base = n_vec << 3;
    const uint4* scores8 = reinterpret_cast<const uint4*>(scores);
    const std::uint32_t padded_v = (n_vec + kBulkSelThreads - 1u) / kBulkSelThreads * kBulkSelThreads;

    // Pass 1: 4-way warp-striped 1024-bin SWAR-branchless Hopper ATOMS.POPC.INC.32 histogram!
    std::uint32_t* my_h = s.hist4[warp & 3];
    std::uint32_t local_valid = 0u, local_gt0 = 0u, local_eq0 = 0u;
    for (std::uint32_t vi = static_cast<std::uint32_t>(tid); vi < n_vec; vi += kBulkSelThreads) {
        const uint4 u = __ldg(scores8 + vi);
        const std::uint32_t or_all = u.x | u.y | u.z | u.w;
        const std::uint32_t ovf =
            (u.x + 0x03ff03ffu) | (u.y + 0x03ff03ffu) | (u.z + 0x03ff03ffu) | (u.w + 0x03ff03ffu);
        const std::uint32_t nz =
            ((u.x | 0x80008000u) - 0x00010001u) & ((u.y | 0x80008000u) - 0x00010001u) &
            ((u.z | 0x80008000u) - 0x00010001u) & ((u.w | 0x80008000u) - 0x00010001u);
        if ((((or_all | ovf) & 0x80008000u) == 0u) && ((nz & 0x80008000u) == 0x80008000u)) {
            local_valid += 8u;
            local_gt0 += 8u;
            atomicAdd(&my_h[(u.x & 0xffffu) >> 5], 1u);
            atomicAdd(&my_h[(u.x >> 16) >> 5], 1u);
            atomicAdd(&my_h[(u.y & 0xffffu) >> 5], 1u);
            atomicAdd(&my_h[(u.y >> 16) >> 5], 1u);
            atomicAdd(&my_h[(u.z & 0xffffu) >> 5], 1u);
            atomicAdd(&my_h[(u.z >> 16) >> 5], 1u);
            atomicAdd(&my_h[(u.w & 0xffffu) >> 5], 1u);
            atomicAdd(&my_h[(u.w >> 16) >> 5], 1u);
        } else {
            hist_fp16_u4_slow(u, my_h, local_valid, local_gt0, local_eq0);
        }
    }
    if (tail_base + static_cast<std::uint32_t>(tid) < n) {
        const std::uint16_t h = __ldg(scores + tail_base + static_cast<std::uint32_t>(tid));
        if (h != kInvalidScoreFp16) {
            if (is_pos_fp16(h)) {
                ++local_valid;
                ++local_gt0;
                atomicAdd(&my_h[bin_gt0_fp16(h)], 1u);
            } else if ((h & 0x7fffu) == 0u) {
                ++local_valid;
                ++local_eq0;
            } else if ((h & 0x7fffu) <= 0x7c00u) {
                ++local_valid;
            }
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        local_valid += __shfl_xor_sync(0xffffffffu, local_valid, o);
        local_gt0 += __shfl_xor_sync(0xffffffffu, local_gt0, o);
        local_eq0 += __shfl_xor_sync(0xffffffffu, local_eq0, o);
    }
    if (lane == 0) {
        if (local_valid) atomicAdd(&s.valid_count, local_valid);
        if (local_gt0) atomicAdd(&s.gt0_count, local_gt0);
        if (local_eq0) atomicAdd(&s.eq0_count, local_eq0);
    }
    __syncthreads();

    const std::uint32_t total_valid = s.valid_count;
    const std::uint32_t total_gt0 = s.gt0_count;
    const std::uint32_t total_eq0 = s.eq0_count;
    if (total_valid == 0u) { finish_out(); return; }

    if (total_valid <= keep) {
        for (std::uint32_t vi = static_cast<std::uint32_t>(tid); vi < padded_v; vi += kBulkSelThreads) {
            std::uint16_t hv[8] = {
                kInvalidScoreFp16, kInvalidScoreFp16, kInvalidScoreFp16, kInvalidScoreFp16,
                kInvalidScoreFp16, kInvalidScoreFp16, kInvalidScoreFp16, kInvalidScoreFp16};
            if (vi < n_vec) unpack8(__ldg(scores8 + vi), hv);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                emit_winner((vi < n_vec) && is_valid_fp16(hv[e]), hv[e], (vi << 3) + static_cast<std::uint32_t>(e));
            }
        }
        if (tail_base < n) {
            const std::uint32_t idx = tail_base + static_cast<std::uint32_t>(tid);
            const std::uint16_t h = (idx < n) ? __ldg(scores + idx) : kInvalidScoreFp16;
            emit_winner((idx < n) && is_valid_fp16(h), h, idx);
        }
        finish_out();
        return;
    }

    if (total_gt0 <= keep && total_gt0 + total_eq0 >= keep) {
        const std::uint32_t need_eq0 = keep - total_gt0;
        std::uint32_t eq0_done = 0u;
        constexpr std::uint32_t kStepElems = kBulkSelThreads * 8u;
        for (std::uint32_t blk_base = 0u; blk_base < n; blk_base += kStepElems) {
            const std::uint32_t vi = (blk_base >> 3) + static_cast<std::uint32_t>(tid);
            std::uint16_t hv[8] = {
                kInvalidScoreFp16, kInvalidScoreFp16, kInvalidScoreFp16, kInvalidScoreFp16,
                kInvalidScoreFp16, kInvalidScoreFp16, kInvalidScoreFp16, kInvalidScoreFp16};
            std::uint32_t eq0_mask = 0u;
            if (vi < n_vec) {
                unpack8(__ldg(scores8 + vi), hv);
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const std::uint32_t idx = (vi << 3) + static_cast<std::uint32_t>(e);
                    if (idx < n) hv[e] = __ldg(scores + idx);
                }
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const std::uint32_t idx = (vi << 3) + static_cast<std::uint32_t>(e);
                const bool valid = (idx < n) && is_valid_fp16(hv[e]);
                emit_winner(valid && is_pos_fp16(hv[e]), hv[e], idx);
                if (valid && ((hv[e] & 0x7fffu) == 0u)) eq0_mask |= (1u << e);
            }
            if (eq0_done < need_eq0) {
                const std::uint32_t my_eq0 = static_cast<std::uint32_t>(__popc(eq0_mask));
                std::uint32_t winc = my_eq0;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const std::uint32_t pv = __shfl_up_sync(0xffffffffu, winc, o);
                    if (lane >= o) winc += pv;
                }
                if (lane == 31) s.warp_sums[warp] = winc;
                __syncthreads();
                if (warp == 0) {
                    const std::uint32_t ws = (lane < 16) ? s.warp_sums[lane] : 0u;
                    std::uint32_t wscan = ws;
#pragma unroll
                    for (int o = 1; o < 16; o <<= 1) {
                        const std::uint32_t pv = __shfl_up_sync(0xffffffffu, wscan, o);
                        if (lane >= o) wscan += pv;
                    }
                    if (lane < 16) s.warp_sums[lane] = wscan - ws;
                    if (lane == 15) s.eq0_emitted = wscan;
                }
                __syncthreads();
                const std::uint32_t blk_eq0 = s.eq0_emitted;
                if (blk_eq0 > 0u) {
                    std::uint32_t rank = eq0_done + s.warp_sums[warp] + (winc - my_eq0);
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const bool is_z = ((eq0_mask >> e) & 1u) != 0u;
                        emit_winner(is_z && (rank < need_eq0), 0x0000u, (vi << 3) + static_cast<std::uint32_t>(e));
                        if (is_z) ++rank;
                    }
                    eq0_done += blk_eq0;
                }
                __syncthreads();
            }
        }
        finish_out();
        return;
    }

    const bool in_pos_half = (total_gt0 > keep);
    if (!in_pos_half) {
#pragma unroll
        for (int i = 0; i < 8; ++i) s.collect_packed[tid + i * kBulkSelThreads] = 0u;
        __syncthreads();
        for (std::uint32_t vi = static_cast<std::uint32_t>(tid); vi < n_vec; vi += kBulkSelThreads) {
            std::uint16_t hv[8];
            unpack8(__ldg(scores8 + vi), hv);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                if (is_neg_fp16(hv[e])) atomicAdd(&my_h[bin_lt0_fp16(hv[e])], 1u);
            }
        }
        if (tail_base + static_cast<std::uint32_t>(tid) < n) {
            const std::uint16_t h = __ldg(scores + tail_base + static_cast<std::uint32_t>(tid));
            if (is_neg_fp16(h)) atomicAdd(&my_h[bin_lt0_fp16(h)], 1u);
        }
        __syncthreads();
    }

    // In-place 4-way reduction into s.hist4[0][0..1023] (2 bins/thread, 0 extra SMEM!).
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int b = tid + i * kBulkSelThreads;
        s.hist4[0][b] += s.hist4[1][b] + s.hist4[2][b] + s.hist4[3][b];
    }
    __syncthreads();

    const std::uint32_t need = in_pos_half ? keep : (keep - total_gt0 - total_eq0);
    find_bin_1024_512(s.hist4[0], need, tid, s.warp_sums, &s.merge_bin, &s.merge_above);
    __syncthreads();
    const std::uint32_t bin1 = s.merge_bin;
    const std::uint32_t in_bin1 = s.hist4[0][bin1];
    __syncthreads();
    const bool collect_boundary = (in_bin1 <= static_cast<std::uint32_t>(kBulkCollectCap));
    const std::uint32_t lo_h = (bin1 == 0u) ? 1u : (bin1 << 5);
    const std::uint32_t hi_range = 0x7c00u - lo_h;
    const __half lo_half = __ushort_as_half(static_cast<unsigned short>(lo_h));

    // Pass 2: 3-instruction __hmax2 SIMD fast-reject skips ~98%+ of uint4 loads in 4 cycles!
    for (std::uint32_t vi = static_cast<std::uint32_t>(tid); vi < padded_v; vi += kBulkSelThreads) {
        std::uint16_t hv[8];
        std::uint32_t gt_mask = 0u, eq_mask = 0u;
        if (vi < n_vec) {
            const uint4 u = __ldg(scores8 + vi);
            if (in_pos_half) {
                const __half2 h01 = *reinterpret_cast<const __half2*>(&u.x);
                const __half2 h23 = *reinterpret_cast<const __half2*>(&u.y);
                const __half2 h45 = *reinterpret_cast<const __half2*>(&u.z);
                const __half2 h67 = *reinterpret_cast<const __half2*>(&u.w);
                const __half2 mx = __hmax2(__hmax2(h01, h23), __hmax2(h45, h67));
                if (__hge(mx.x, lo_half) || __hge(mx.y, lo_half)) {
                    unpack8(u, hv);
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const std::uint32_t hu = static_cast<std::uint32_t>(hv[e]);
                        if ((hu - lo_h) <= hi_range) {
                            const std::uint32_t b = hu >> 5;
                            if (b > bin1) gt_mask |= (1u << e);
                            else eq_mask |= (1u << e);
                        }
                    }
                }
            } else {
                unpack8(u, hv);
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const std::uint16_t h = hv[e];
                    if (is_valid_fp16(h)) {
                        if (!is_neg_fp16(h)) {
                            gt_mask |= (1u << e);
                        } else {
                            const std::uint32_t b = bin_lt0_fp16(h);
                            if (b > bin1) gt_mask |= (1u << e);
                            else if (b == bin1) eq_mask |= (1u << e);
                        }
                    }
                }
            }
        }
        if (__any_sync(0xffffffffu, gt_mask != 0u)) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                emit_winner(((gt_mask >> e) & 1u) != 0u, hv[e], (vi << 3) + static_cast<std::uint32_t>(e));
            }
        }
        if (collect_boundary) {
            if (__any_sync(0xffffffffu, eq_mask != 0u)) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const bool on_b = ((eq_mask >> e) & 1u) != 0u;
                    const std::uint32_t bmask = __ballot_sync(0xffffffffu, on_b);
                    if (bmask) {
                        const int leader = __ffs(static_cast<int>(bmask)) - 1;
                        std::uint32_t base = 0u;
                        if (lane == leader) base = atomicAdd(&s.collect_cursor, static_cast<std::uint32_t>(__popc(bmask)));
                        base = __shfl_sync(0xffffffffu, base, leader);
                        if (on_b) {
                            const std::uint32_t o = base + static_cast<std::uint32_t>(__popc(bmask & ((1u << lane) - 1u)));
                            if (o < static_cast<std::uint32_t>(kBulkCollectCap)) {
                                const std::uint32_t sub =
                                    in_pos_half ? sub_gt0_fp16(hv[e]) : sub_lt0_fp16(hv[e]);
                                s.collect_packed[o] = (sub << 27) | (((vi << 3) + static_cast<std::uint32_t>(e)) & kIdMask);
                            }
                        }
                    }
                }
            }
        } else if (eq_mask != 0u) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                if ((eq_mask >> e) & 1u) {
                    const std::uint32_t sub = in_pos_half ? sub_gt0_fp16(hv[e]) : sub_lt0_fp16(hv[e]);
                    atomicAdd(&s.sub_hist[sub], 1u);
                }
            }
        }
    }
    if (tail_base < n) {
        const std::uint32_t idx = tail_base + static_cast<std::uint32_t>(tid);
        const std::uint16_t h = (idx < n) ? __ldg(scores + idx) : kInvalidScoreFp16;
        bool strict_above = false, on_boundary = false;
        if (idx < n && is_valid_fp16(h)) {
            if (in_pos_half) {
                if (is_pos_fp16(h)) {
                    const std::uint32_t b = bin_gt0_fp16(h);
                    strict_above = (b > bin1);
                    on_boundary = (b == bin1);
                }
            } else {
                if (!is_neg_fp16(h)) strict_above = true;
                else {
                    const std::uint32_t b = bin_lt0_fp16(h);
                    strict_above = (b > bin1);
                    on_boundary = (b == bin1);
                }
            }
        }
        emit_winner(strict_above, h, idx);
        if (collect_boundary) {
            const std::uint32_t bmask = __ballot_sync(0xffffffffu, on_boundary);
            if (bmask) {
                const int leader = __ffs(static_cast<int>(bmask)) - 1;
                std::uint32_t base = 0u;
                if (lane == leader) base = atomicAdd(&s.collect_cursor, static_cast<std::uint32_t>(__popc(bmask)));
                base = __shfl_sync(0xffffffffu, base, leader);
                if (on_boundary) {
                    const std::uint32_t o = base + static_cast<std::uint32_t>(__popc(bmask & ((1u << lane) - 1u)));
                    if (o < static_cast<std::uint32_t>(kBulkCollectCap)) {
                        const std::uint32_t sub = in_pos_half ? sub_gt0_fp16(h) : sub_lt0_fp16(h);
                        s.collect_packed[o] = (sub << 27) | (idx & kIdMask);
                    }
                }
            }
        } else if (on_boundary) {
            const std::uint32_t sub = in_pos_half ? sub_gt0_fp16(h) : sub_lt0_fp16(h);
            atomicAdd(&s.sub_hist[sub], 1u);
        }
    }
    __syncthreads();

    const std::uint32_t base_out = min(s.merge_cursor, keep);
    const std::uint32_t rem = keep - base_out;
    if (rem > 0u) {
        if (collect_boundary) {
            emit_collected_boundary_fp16_512(s, s.collect_cursor, base_out, rem, keep, id_base, bin1, in_pos_half, tid, lane);
        } else {
            // Exact 1-pass 32-bin FP16 sub-bin resolution with __hmax2 SIMD fast-reject!
            if (tid < 32) {
                const std::uint32_t c = s.sub_hist[31 - tid];
                std::uint32_t winc = c;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const std::uint32_t v = __shfl_up_sync(0xffffffffu, winc, o);
                    if (lane >= o) winc += v;
                }
                const std::uint32_t before = winc - c;
                if (before < rem && rem <= winc) {
                    s.sub_thresh = static_cast<std::uint32_t>(31 - tid);
                    s.sub_above = before;
                }
            }
            __syncthreads();
            const std::uint32_t sub_th = s.sub_thresh;
            const std::uint32_t need_ties = rem - s.sub_above;
            std::uint32_t ties_done = 0u;
            const std::uint32_t lo_exact_h = in_pos_half ? ((bin1 << 5) | sub_th) : 0u;
            const __half lo_exact_half = __ushort_as_half(static_cast<unsigned short>(lo_exact_h));
            constexpr std::uint32_t kStepElems = kBulkSelThreads * 8u;
            for (std::uint32_t blk_base = 0u; blk_base < n; blk_base += kStepElems) {
                const std::uint32_t vi = (blk_base >> 3) + static_cast<std::uint32_t>(tid);
                std::uint16_t hv[8] = {
                    kInvalidScoreFp16, kInvalidScoreFp16, kInvalidScoreFp16, kInvalidScoreFp16,
                    kInvalidScoreFp16, kInvalidScoreFp16, kInvalidScoreFp16, kInvalidScoreFp16};
                std::uint32_t gt_sub_mask = 0u, eq_sub_mask = 0u;
                if (vi < n_vec) {
                    const uint4 u = __ldg(scores8 + vi);
                    if (in_pos_half) {
                        const __half2 h01 = *reinterpret_cast<const __half2*>(&u.x);
                        const __half2 h23 = *reinterpret_cast<const __half2*>(&u.y);
                        const __half2 h45 = *reinterpret_cast<const __half2*>(&u.z);
                        const __half2 h67 = *reinterpret_cast<const __half2*>(&u.w);
                        const __half2 mx = __hmax2(__hmax2(h01, h23), __hmax2(h45, h67));
                        if (__hge(mx.x, lo_exact_half) || __hge(mx.y, lo_exact_half)) {
                            unpack8(u, hv);
#pragma unroll
                            for (int e = 0; e < 8; ++e) {
                                const std::uint16_t h = hv[e];
                                if (is_pos_fp16(h) && bin_gt0_fp16(h) == bin1) {
                                    const std::uint32_t sub = sub_gt0_fp16(h);
                                    if (sub > sub_th) gt_sub_mask |= (1u << e);
                                    else if (sub == sub_th) eq_sub_mask |= (1u << e);
                                }
                            }
                        }
                    } else {
                        unpack8(u, hv);
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            const std::uint16_t h = hv[e];
                            if (is_neg_fp16(h) && bin_lt0_fp16(h) == bin1) {
                                const std::uint32_t sub = sub_lt0_fp16(h);
                                if (sub > sub_th) gt_sub_mask |= (1u << e);
                                else if (sub == sub_th) eq_sub_mask |= (1u << e);
                            }
                        }
                    }
                } else {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const std::uint32_t idx = (vi << 3) + static_cast<std::uint32_t>(e);
                        if (idx < n) {
                            const std::uint16_t h = __ldg(scores + idx);
                            hv[e] = h;
                            if (in_pos_half) {
                                if (is_pos_fp16(h) && bin_gt0_fp16(h) == bin1) {
                                    const std::uint32_t sub = sub_gt0_fp16(h);
                                    if (sub > sub_th) gt_sub_mask |= (1u << e);
                                    else if (sub == sub_th) eq_sub_mask |= (1u << e);
                                }
                            } else {
                                if (is_neg_fp16(h) && bin_lt0_fp16(h) == bin1) {
                                    const std::uint32_t sub = sub_lt0_fp16(h);
                                    if (sub > sub_th) gt_sub_mask |= (1u << e);
                                    else if (sub == sub_th) eq_sub_mask |= (1u << e);
                                }
                            }
                        }
                    }
                }
                if (__any_sync(0xffffffffu, gt_sub_mask != 0u)) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        emit_winner(((gt_sub_mask >> e) & 1u) != 0u, hv[e], (vi << 3) + static_cast<std::uint32_t>(e));
                    }
                }
                if (ties_done < need_ties) {
                    const std::uint32_t my_t = static_cast<std::uint32_t>(__popc(eq_sub_mask));
                    std::uint32_t winc = my_t;
#pragma unroll
                    for (int o = 1; o < 32; o <<= 1) {
                        const std::uint32_t pv = __shfl_up_sync(0xffffffffu, winc, o);
                        if (lane >= o) winc += pv;
                    }
                    if (lane == 31) s.warp_sums[warp] = winc;
                    __syncthreads();
                    if (warp == 0) {
                        const std::uint32_t ws = (lane < 16) ? s.warp_sums[lane] : 0u;
                        std::uint32_t wscan = ws;
#pragma unroll
                        for (int o = 1; o < 16; o <<= 1) {
                            const std::uint32_t pv = __shfl_up_sync(0xffffffffu, wscan, o);
                            if (lane >= o) wscan += pv;
                        }
                        if (lane < 16) s.warp_sums[lane] = wscan - ws;
                        if (lane == 15) s.eq0_emitted = wscan;
                    }
                    __syncthreads();
                    const std::uint32_t blk_t = s.eq0_emitted;
                    if (blk_t > 0u) {
                        std::uint32_t rank = ties_done + s.warp_sums[warp] + (winc - my_t);
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            const bool is_t = ((eq_sub_mask >> e) & 1u) != 0u;
                            emit_winner(is_t && (rank < need_ties), hv[e], (vi << 3) + static_cast<std::uint32_t>(e));
                            if (is_t) ++rank;
                        }
                        ties_done += blk_t;
                    }
                    __syncthreads();
                }
            }
        }
    }
    finish_out();
}

template <typename SharedT>
__device__ __noinline__ void run_fast_select_vec4_512(SharedT& s,
                                         const float* __restrict__ scores,
                                         std::uint32_t n,
                                         std::uint32_t id_base,
                                         std::uint32_t keep,
                                         int tid,
                                         int lane) {
    const int warp = tid >> 5;
    if (tid == 0) {
        s.merge_cursor = 0u;
        s.collect_cursor = 0u;
        s.valid_count = 0u;
        s.gt0_count = 0u;
        s.eq0_count = 0u;
        s.eq0_emitted = 0u;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) s.histogram[tid + i * kBulkSelThreads] = 0u;
    __syncthreads();

    auto emit_winner = [&](bool want, float score, std::uint32_t dense_id) {
        const std::uint32_t mask = __ballot_sync(0xffffffffu, want);
        if (mask) {
            const int leader = __ffs(static_cast<int>(mask)) - 1;
            std::uint32_t base = 0u;
            if (lane == leader) base = atomicAdd(&s.merge_cursor, static_cast<std::uint32_t>(__popc(mask)));
            base = __shfl_sync(0xffffffffu, base, leader);
            if (want) {
                const std::uint32_t o = base + static_cast<std::uint32_t>(__popc(mask & ((1u << lane) - 1u)));
                if (o < keep) s.smem_out[o] = select::Entry{score, id_base + dense_id};
            }
        }
    };

    auto finish_out = [&]() {
        __syncthreads();
        if (tid == 0) s.out_count = min(s.merge_cursor, keep);
    };

    const std::uint32_t n_vec = n >> 2;
    const std::uint32_t tail_base = n_vec << 2;
    const float4* scores4 = reinterpret_cast<const float4*>(scores);
    const std::uint32_t padded_v = (n_vec + kBulkSelThreads - 1u) / kBulkSelThreads * kBulkSelThreads;
    std::uint32_t local_valid = 0u, local_gt0 = 0u, local_eq0 = 0u;
    for (std::uint32_t vi = static_cast<std::uint32_t>(tid); vi < n_vec; vi += kBulkSelThreads) {
        const float4 fv = __ldg(scores4 + vi);
        const float vals[4] = {fv.x, fv.y, fv.z, fv.w};
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float v = vals[e];
            if (is_valid_score(v)) {
                ++local_valid;
                if (v > 0.0f) {
                    ++local_gt0;
                    atomicAdd(&s.histogram[bin_gt0_idx(v)], 1u);
                } else if (v == 0.0f) {
                    ++local_eq0;
                }
            }
        }
    }
    if (tail_base + static_cast<std::uint32_t>(tid) < n) {
        const float v = __ldg(scores + tail_base + static_cast<std::uint32_t>(tid));
        if (is_valid_score(v)) {
            ++local_valid;
            if (v > 0.0f) {
                ++local_gt0;
                atomicAdd(&s.histogram[bin_gt0_idx(v)], 1u);
            } else if (v == 0.0f) {
                ++local_eq0;
            }
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        local_valid += __shfl_xor_sync(0xffffffffu, local_valid, o);
        local_gt0 += __shfl_xor_sync(0xffffffffu, local_gt0, o);
        local_eq0 += __shfl_xor_sync(0xffffffffu, local_eq0, o);
    }
    if (lane == 0) {
        if (local_valid) atomicAdd(&s.valid_count, local_valid);
        if (local_gt0) atomicAdd(&s.gt0_count, local_gt0);
        if (local_eq0) atomicAdd(&s.eq0_count, local_eq0);
    }
    __syncthreads();

    const std::uint32_t total_valid = s.valid_count;
    const std::uint32_t total_gt0 = s.gt0_count;
    const std::uint32_t total_eq0 = s.eq0_count;
    if (total_valid == 0u) { finish_out(); return; }
    if (total_valid <= keep) {
        for (std::uint32_t vi = static_cast<std::uint32_t>(tid); vi < padded_v; vi += kBulkSelThreads) {
            float vals[4] = {
                __uint_as_float(kInvalidScoreBits), __uint_as_float(kInvalidScoreBits),
                __uint_as_float(kInvalidScoreBits), __uint_as_float(kInvalidScoreBits)};
            if (vi < n_vec) {
                const float4 fv = __ldg(scores4 + vi);
                vals[0] = fv.x; vals[1] = fv.y; vals[2] = fv.z; vals[3] = fv.w;
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                emit_winner((vi < n_vec) && is_valid_score(vals[e]),
                            vals[e], (vi << 2) + static_cast<std::uint32_t>(e));
            }
        }
        if (tail_base < n) {
            const std::uint32_t idx = tail_base + static_cast<std::uint32_t>(tid);
            const float v = (idx < n) ? __ldg(scores + idx) : __uint_as_float(kInvalidScoreBits);
            emit_winner((idx < n) && is_valid_score(v), v, idx);
        }
        finish_out();
        return;
    }
    if (total_gt0 <= keep && total_gt0 + total_eq0 >= keep) {
        const std::uint32_t need_eq0 = keep - total_gt0;
        std::uint32_t eq0_done = 0u;
        constexpr std::uint32_t kStepElems = kBulkSelThreads * 4u;
        for (std::uint32_t blk_base = 0u; blk_base < n; blk_base += kStepElems) {
            const std::uint32_t vi = (blk_base >> 2) + static_cast<std::uint32_t>(tid);
            float vals[4] = {
                __uint_as_float(kInvalidScoreBits), __uint_as_float(kInvalidScoreBits),
                __uint_as_float(kInvalidScoreBits), __uint_as_float(kInvalidScoreBits)};
            std::uint32_t eq0_mask = 0u;
            if (vi < n_vec) {
                const float4 fv = __ldg(scores4 + vi);
                vals[0] = fv.x; vals[1] = fv.y; vals[2] = fv.z; vals[3] = fv.w;
            } else {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const std::uint32_t idx = (vi << 2) + static_cast<std::uint32_t>(e);
                    if (idx < n) vals[e] = __ldg(scores + idx);
                }
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const std::uint32_t idx = (vi << 2) + static_cast<std::uint32_t>(e);
                const bool valid = (idx < n) && is_valid_score(vals[e]);
                emit_winner(valid && (vals[e] > 0.0f), vals[e], idx);
                if (valid && (vals[e] == 0.0f)) eq0_mask |= (1u << e);
            }
            if (eq0_done < need_eq0) {
                const std::uint32_t my_eq0 = static_cast<std::uint32_t>(__popc(eq0_mask));
                std::uint32_t winc = my_eq0;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const std::uint32_t pv = __shfl_up_sync(0xffffffffu, winc, o);
                    if (lane >= o) winc += pv;
                }
                if (lane == 31) s.warp_sums[warp] = winc;
                __syncthreads();
                if (warp == 0) {
                    const std::uint32_t ws = (lane < 16) ? s.warp_sums[lane] : 0u;
                    std::uint32_t wscan = ws;
#pragma unroll
                    for (int o = 1; o < 16; o <<= 1) {
                        const std::uint32_t pv = __shfl_up_sync(0xffffffffu, wscan, o);
                        if (lane >= o) wscan += pv;
                    }
                    if (lane < 16) s.warp_sums[lane] = wscan - ws;
                    if (lane == 15) s.eq0_emitted = wscan;
                }
                __syncthreads();
                const std::uint32_t blk_eq0 = s.eq0_emitted;
                if (blk_eq0 > 0u) {
                    std::uint32_t rank = eq0_done + s.warp_sums[warp] + (winc - my_eq0);
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const bool is_z = ((eq0_mask >> e) & 1u) != 0u;
                        emit_winner(is_z && (rank < need_eq0), 0.0f, (vi << 2) + static_cast<std::uint32_t>(e));
                        if (is_z) ++rank;
                    }
                    eq0_done += blk_eq0;
                }
                __syncthreads();
            }
        }
        finish_out();
        return;
    }

    const bool in_pos_half = (total_gt0 > keep);
    if (!in_pos_half) {
#pragma unroll
        for (int i = 0; i < 4; ++i) s.histogram[tid + i * kBulkSelThreads] = 0u;
        __syncthreads();
        for (std::uint32_t vi = static_cast<std::uint32_t>(tid); vi < n_vec; vi += kBulkSelThreads) {
            const float4 fv = __ldg(scores4 + vi);
            const float vals[4] = {fv.x, fv.y, fv.z, fv.w};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                if (is_valid_score(vals[e]) && vals[e] < 0.0f) {
                    atomicAdd(&s.histogram[bin_lt0_idx(vals[e])], 1u);
                }
            }
        }
        if (tail_base + static_cast<std::uint32_t>(tid) < n) {
            const float v = __ldg(scores + tail_base + static_cast<std::uint32_t>(tid));
            if (is_valid_score(v) && v < 0.0f) {
                atomicAdd(&s.histogram[bin_lt0_idx(v)], 1u);
            }
        }
        __syncthreads();
    }

    const std::uint32_t need = in_pos_half ? keep : (keep - total_gt0 - total_eq0);
    find_bin_2048_512(s.histogram, 2048u, need, tid, s.warp_sums, &s.merge_bin, &s.merge_above);
    __syncthreads();
    constexpr std::uint32_t kColCap = sizeof(s.col.collect_keys) / sizeof(std::uint32_t);
    const std::uint32_t bin1 = s.merge_bin;
    const std::uint32_t in_bin1 = s.histogram[bin1];
    __syncthreads();
    const bool collect_boundary = (in_bin1 <= kColCap);
    // Exact monotonic FP32 lower bound below `bin1` (for in_pos_half):
    // any v <= lo_safe (including NaN/kInvalidScoreBits and <=0) has bin < bin1 and skips FP16 conversion!
    const float lo_safe =
        (in_pos_half && bin1 > 0u)
            ? __half2float(__ushort_as_half(static_cast<std::uint16_t>((bin1 << 4) - 1u)))
            : 0.0f;

    for (std::uint32_t vi = static_cast<std::uint32_t>(tid); vi < padded_v; vi += kBulkSelThreads) {
        float vals[4] = {
            __uint_as_float(kInvalidScoreBits), __uint_as_float(kInvalidScoreBits),
            __uint_as_float(kInvalidScoreBits), __uint_as_float(kInvalidScoreBits)};
        std::uint32_t gt_mask = 0u, eq_mask = 0u;
        if (vi < n_vec) {
            const float4 fv = __ldg(scores4 + vi);
            if (in_pos_half) {
                if (fv.x > lo_safe || fv.y > lo_safe || fv.z > lo_safe || fv.w > lo_safe) {
                    vals[0] = fv.x; vals[1] = fv.y; vals[2] = fv.z; vals[3] = fv.w;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float v = vals[e];
                        if (v > lo_safe) {
                            const std::uint32_t b = bin_gt0_idx(v);
                            if (b > bin1) gt_mask |= (1u << e);
                            else if (b == bin1) eq_mask |= (1u << e);
                        }
                    }
                }
            } else {
                vals[0] = fv.x; vals[1] = fv.y; vals[2] = fv.z; vals[3] = fv.w;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float v = vals[e];
                    if (is_valid_score(v)) {
                        if (v >= 0.0f) gt_mask |= (1u << e);
                        else { const std::uint32_t b = bin_lt0_idx(v); if (b > bin1) gt_mask |= (1u << e); else if (b == bin1) eq_mask |= (1u << e); }
                    }
                }
            }
        }
        if (__any_sync(0xffffffffu, gt_mask != 0u)) {
#pragma unroll
            for (int e = 0; e < 4; ++e) emit_winner(((gt_mask >> e) & 1u) != 0u, vals[e], (vi << 2) + static_cast<std::uint32_t>(e));
        }
        if (collect_boundary && __any_sync(0xffffffffu, eq_mask != 0u)) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const bool on_b = ((eq_mask >> e) & 1u) != 0u;
                const std::uint32_t bmask = __ballot_sync(0xffffffffu, on_b);
                if (bmask) {
                    const int leader = __ffs(static_cast<int>(bmask)) - 1;
                    std::uint32_t base = 0u;
                    if (lane == leader) base = atomicAdd(&s.collect_cursor, static_cast<std::uint32_t>(__popc(bmask)));
                    base = __shfl_sync(0xffffffffu, base, leader);
                    if (on_b) {
                        const std::uint32_t o = base + static_cast<std::uint32_t>(__popc(bmask & ((1u << lane) - 1u)));
                        if (o < kColCap) { s.col.collect_keys[o] = select::order_key(vals[e]); s.col.collect_ids[o] = (vi << 2) + static_cast<std::uint32_t>(e); }
                    }
                }
            }
        }
    }
    if (tail_base < n) {
        const std::uint32_t idx = tail_base + static_cast<std::uint32_t>(tid);
        const float v = (idx < n) ? __ldg(scores + idx) : __uint_as_float(kInvalidScoreBits);
        bool strict_above = false, on_boundary = false;
        if (idx < n && is_valid_score(v)) {
            if (in_pos_half) { if (v > 0.0f) { const std::uint32_t b = bin_gt0_idx(v); strict_above = (b > bin1); on_boundary = (b == bin1); } }
            else { if (v >= 0.0f) strict_above = true; else { const std::uint32_t b = bin_lt0_idx(v); strict_above = (b > bin1); on_boundary = (b == bin1); } }
        }
        emit_winner(strict_above, v, idx);
        if (collect_boundary) {
            const std::uint32_t bmask = __ballot_sync(0xffffffffu, on_boundary);
            if (bmask) {
                const int leader = __ffs(static_cast<int>(bmask)) - 1;
                std::uint32_t base = 0u;
                if (lane == leader) base = atomicAdd(&s.collect_cursor, static_cast<std::uint32_t>(__popc(bmask)));
                base = __shfl_sync(0xffffffffu, base, leader);
                if (on_boundary) {
                    const std::uint32_t o = base + static_cast<std::uint32_t>(__popc(bmask & ((1u << lane) - 1u)));
                    if (o < kColCap) { s.col.collect_keys[o] = select::order_key(v); s.col.collect_ids[o] = idx; }
                }
            }
        }
    }
    __syncthreads();

    const std::uint32_t base_out = min(s.merge_cursor, keep);
    const std::uint32_t rem = keep - base_out;
    if (rem > 0u) {
        if (collect_boundary) {
            emit_collected_boundary_512(s, s.collect_cursor, base_out, rem, keep, id_base, tid, lane);
        } else {
            auto in_bin_check = [&](float v) -> bool {
                if (!is_valid_score(v)) return false;
                return in_pos_half ? ((v > 0.0f) && (bin_gt0_idx(v) == bin1)) : ((v < 0.0f) && (bin_lt0_idx(v) == bin1));
            };
            auto key_at = [&](std::uint32_t i) -> std::uint32_t {
                const float v = __ldg(scores + i);
                return in_bin_check(v) ? select::order_key(v) : 0u;
            };
            auto pos_at = [&](std::uint32_t i) { return i; };
            const select::Threshold th = select::radix_threshold(n, rem, key_at, pos_at, s.scratch, tid, kBulkSelThreads, 0);
            __syncthreads();
            const std::uint32_t padded_n = (n + kBulkSelThreads - 1u) / kBulkSelThreads * kBulkSelThreads;
            for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < padded_n; i += kBulkSelThreads) {
                bool want = false;
                float v = 0.0f;
                if (i < n) { v = __ldg(scores + i); if (in_bin_check(v)) want = select::kept(select::order_key(v), i, th); }
                emit_winner(want, v, i);
            }
        }
    }
    finish_out();
}

__device__ __noinline__ void run_fast_select_blk_512(FastSelectBlk512Shared& s,
                                        const float* __restrict__ pos_scores,
                                        const float* __restrict__ blk_scores,
                                        std::uint32_t n_pos,
                                        std::uint32_t n_blk,
                                        std::uint32_t blk_base,
                                        std::uint32_t last_blk,
                                        std::uint32_t keep,
                                        int tid,
                                        int lane) {
    // Fast vectorized float4 + positive-only 2048-bin histogram + lo_safe fast-reject path
    // for long-context blk_scores (n_blk > 4096, i.e., ctx > 128K on TP4: 192K/256K/512K/1M!).
    if (n_blk > 4096u && blk_scores != nullptr) {
        run_fast_select_vec4_512(s, blk_scores, n_blk, blk_base, keep, tid, lane);
        return;
    }

    const int warp = tid >> 5;
    if (tid == 0) {
        s.merge_cursor = 0u;
        s.collect_cursor = 0u;
        s.valid_count = 0u;
        s.gt0_count = 0u;
        s.eq0_count = 0u;
        s.eq0_emitted = 0u;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) s.histogram[tid + i * kBulkSelThreads] = 0u;
    __syncthreads();

    auto emit_winner = [&](bool want, float score, std::uint32_t dense_blk) {
        const std::uint32_t mask = __ballot_sync(0xffffffffu, want);
        if (mask) {
            const int leader = __ffs(static_cast<int>(mask)) - 1;
            std::uint32_t base = 0u;
            if (lane == leader) base = atomicAdd(&s.merge_cursor, static_cast<std::uint32_t>(__popc(mask)));
            base = __shfl_sync(0xffffffffu, base, leader);
            if (want) {
                const std::uint32_t o = base + static_cast<std::uint32_t>(__popc(mask & ((1u << lane) - 1u)));
                if (o < keep) s.smem_out[o] = select::Entry{score, blk_base + dense_blk};
            }
        }
    };

    auto finish_out = [&]() {
        __syncthreads();
        if (tid == 0) s.out_count = min(s.merge_cursor, keep);
    };

    if (n_blk <= 4096u) {
        // 2 coalesced float4 loads per thread (8 floats/thread @ 512T = 4096 blocks, ZERO 2nd read!).
        float r_val[8];
        std::uint32_t local_valid = 0u, local_gt0 = 0u, local_eq0 = 0u;
#pragma unroll
        for (int it4 = 0; it4 < 2; ++it4) {
            const std::uint32_t vi = static_cast<std::uint32_t>(it4 * kBulkSelThreads + tid);
            const std::uint32_t b0 = vi << 2;
            float fv_arr[4] = {
                __uint_as_float(kInvalidScoreBits), __uint_as_float(kInvalidScoreBits),
                __uint_as_float(kInvalidScoreBits), __uint_as_float(kInvalidScoreBits)};
            if (blk_scores != nullptr) {
                if (b0 + 4u <= n_blk) {
                    const float4 fv = __ldg(reinterpret_cast<const float4*>(blk_scores) + vi);
                    fv_arr[0] = fv.x; fv_arr[1] = fv.y; fv_arr[2] = fv.z; fv_arr[3] = fv.w;
                } else {
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        if (b0 + static_cast<std::uint32_t>(e) < n_blk) fv_arr[e] = __ldg(blk_scores + b0 + e);
                    }
                }
            } else {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    if (b0 + static_cast<std::uint32_t>(e) < n_blk) {
                        fv_arr[e] = load_blk_max_from_pos(pos_scores, n_pos, b0 + e, blk_base, last_blk);
                    }
                }
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float v = fv_arr[e];
                r_val[it4 * 4 + e] = v;
                if (is_valid_score(v)) {
                    ++local_valid;
                    if (v == 0.0f) ++local_eq0;
                    else if (v > 0.0f) { ++local_gt0; atomicAdd(&s.histogram[bin_gt0_full(v)], 1u); }
                    else atomicAdd(&s.histogram[bin_lt0_idx(v)], 1u);
                }
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            local_valid += __shfl_xor_sync(0xffffffffu, local_valid, o);
            local_gt0 += __shfl_xor_sync(0xffffffffu, local_gt0, o);
            local_eq0 += __shfl_xor_sync(0xffffffffu, local_eq0, o);
        }
        if (lane == 0) {
            if (local_valid) atomicAdd(&s.valid_count, local_valid);
            if (local_gt0) atomicAdd(&s.gt0_count, local_gt0);
            if (local_eq0) atomicAdd(&s.eq0_count, local_eq0);
        }
        __syncthreads();

        const std::uint32_t total_valid = s.valid_count;
        const std::uint32_t total_gt0 = s.gt0_count;
        const std::uint32_t total_eq0 = s.eq0_count;
        if (total_valid == 0u) { finish_out(); return; }
        if (total_valid <= keep) {
#pragma unroll
            for (int it4 = 0; it4 < 2; ++it4) {
                const std::uint32_t b0 = static_cast<std::uint32_t>(it4 * kBulkSelThreads + tid) << 2;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float v = r_val[it4 * 4 + e];
                    emit_winner(is_valid_score(v), v, b0 + static_cast<std::uint32_t>(e));
                }
            }
            finish_out();
            return;
        }
        if (total_gt0 <= keep && total_gt0 + total_eq0 >= keep) {
            const std::uint32_t need_eq0 = keep - total_gt0;
            std::uint32_t eq0_done = 0u;
#pragma unroll
            for (int it4 = 0; it4 < 2; ++it4) {
                const std::uint32_t b0 = static_cast<std::uint32_t>(it4 * kBulkSelThreads + tid) << 2;
                std::uint32_t eq0_mask = 0u;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float v = r_val[it4 * 4 + e];
                    const bool ok = is_valid_score(v);
                    emit_winner(ok && (v > 0.0f), v, b0 + static_cast<std::uint32_t>(e));
                    if (ok && (v == 0.0f)) eq0_mask |= (1u << e);
                }
                if (eq0_done < need_eq0) {
                    const std::uint32_t my_eq0 = static_cast<std::uint32_t>(__popc(eq0_mask));
                    std::uint32_t winc = my_eq0;
#pragma unroll
                    for (int o = 1; o < 32; o <<= 1) {
                        const std::uint32_t pv = __shfl_up_sync(0xffffffffu, winc, o);
                        if (lane >= o) winc += pv;
                    }
                    if (lane == 31) s.warp_sums[warp] = winc;
                    __syncthreads();
                    if (warp == 0) {
                        const std::uint32_t ws = (lane < 16) ? s.warp_sums[lane] : 0u;
                        std::uint32_t wscan = ws;
#pragma unroll
                        for (int o = 1; o < 16; o <<= 1) {
                            const std::uint32_t pv = __shfl_up_sync(0xffffffffu, wscan, o);
                            if (lane >= o) wscan += pv;
                        }
                        if (lane < 16) s.warp_sums[lane] = wscan - ws;
                        if (lane == 15) s.eq0_emitted = wscan;
                    }
                    __syncthreads();
                    const std::uint32_t blk_eq0 = s.eq0_emitted;
                    if (blk_eq0 > 0u) {
                        std::uint32_t rank = eq0_done + s.warp_sums[warp] + (winc - my_eq0);
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            const bool is_z = ((eq0_mask >> e) & 1u) != 0u;
                            emit_winner(is_z && (rank < need_eq0), 0.0f, b0 + static_cast<std::uint32_t>(e));
                            if (is_z) ++rank;
                        }
                        eq0_done += blk_eq0;
                    }
                    __syncthreads();
                }
            }
            finish_out();
            return;
        }

        const bool in_pos_half = (total_gt0 > keep);
        const std::uint32_t need = in_pos_half ? keep : (keep - total_gt0 - total_eq0);
        find_bin_2048_512(s.histogram, in_pos_half ? 4096u : 2048u, need, tid, s.warp_sums, &s.merge_bin, &s.merge_above);
        __syncthreads();
        const std::uint32_t bin1 = s.merge_bin;
        const std::uint32_t in_bin1 = s.histogram[bin1];
        __syncthreads();

        const bool collect_boundary = (in_bin1 <= static_cast<std::uint32_t>(kBulkBlkFp32CollectCap));
#pragma unroll
        for (int it4 = 0; it4 < 2; ++it4) {
            const std::uint32_t b0 = static_cast<std::uint32_t>(it4 * kBulkSelThreads + tid) << 2;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const std::uint32_t b_idx = b0 + static_cast<std::uint32_t>(e);
                const float v = r_val[it4 * 4 + e];
                bool strict_above = false, on_boundary = false;
                if (is_valid_score(v)) {
                    if (in_pos_half) {
                        if (v > 0.0f) { const std::uint32_t b = bin_gt0_full(v); strict_above = (b > bin1); on_boundary = (b == bin1); }
                    } else {
                        if (v >= 0.0f) strict_above = true;
                        else { const std::uint32_t b = bin_lt0_idx(v); strict_above = (b > bin1); on_boundary = (b == bin1); }
                    }
                }
                emit_winner(strict_above, v, b_idx);
                if (collect_boundary) {
                    const std::uint32_t bmask = __ballot_sync(0xffffffffu, on_boundary);
                    if (bmask) {
                        const int leader = __ffs(static_cast<int>(bmask)) - 1;
                        std::uint32_t base = 0u;
                        if (lane == leader) base = atomicAdd(&s.collect_cursor, static_cast<std::uint32_t>(__popc(bmask)));
                        base = __shfl_sync(0xffffffffu, base, leader);
                        if (on_boundary) {
                            const std::uint32_t o = base + static_cast<std::uint32_t>(__popc(bmask & ((1u << lane) - 1u)));
                            if (o < static_cast<std::uint32_t>(kBulkBlkFp32CollectCap)) { s.col.collect_keys[o] = select::order_key(v); s.col.collect_ids[o] = b_idx; }
                        }
                    }
                }
            }
        }
        __syncthreads();

        const std::uint32_t base_out = min(s.merge_cursor, keep);
        const std::uint32_t rem = keep - base_out;
        if (rem > 0u) {
            if (collect_boundary) {
                emit_collected_boundary_512(s, s.collect_cursor, base_out, rem, keep, blk_base, tid, lane);
            } else {
                std::uint32_t b_key[8], b_id[8];
#pragma unroll
                for (int it4 = 0; it4 < 2; ++it4) {
                    const std::uint32_t b0 = static_cast<std::uint32_t>(it4 * kBulkSelThreads + tid) << 2;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int slot = it4 * 4 + e;
                        const float v = r_val[slot];
                        bool ok_b = false;
                        if (is_valid_score(v)) {
                            ok_b = in_pos_half ? ((v > 0.0f) && (bin_gt0_full(v) == bin1)) : ((v < 0.0f) && (bin_lt0_idx(v) == bin1));
                        }
                        b_key[slot] = ok_b ? select::order_key(v) : 0u;
                        b_id[slot] = b0 + static_cast<std::uint32_t>(e);
                    }
                }
                const select::Threshold th = select::register_threshold<8>(b_key, b_id, rem, s.scratch, tid, kBulkSelThreads, 0);
                __syncthreads();
#pragma unroll
                for (int it = 0; it < 8; ++it) {
                    emit_winner((b_key[it] != 0u) && select::kept(b_key[it], b_id[it], th), r_val[it], b_id[it]);
                }
            }
        }
        finish_out();
        return;
    }

    auto read_blk = [&](std::uint32_t b_idx) -> float {
        if (blk_scores != nullptr) return __ldg(blk_scores + b_idx);
        return load_blk_max_from_pos(pos_scores, n_pos, b_idx, blk_base, last_blk);
    };
    const std::uint32_t padded_b = (n_blk + kBulkSelThreads - 1u) / kBulkSelThreads * kBulkSelThreads;
    std::uint32_t local_valid = 0u, local_gt0 = 0u, local_eq0 = 0u;
    for (std::uint32_t b_idx = static_cast<std::uint32_t>(tid); b_idx < n_blk; b_idx += kBulkSelThreads) {
        const float v = read_blk(b_idx);
        if (is_valid_score(v)) {
            ++local_valid;
            if (v == 0.0f) ++local_eq0;
            else if (v > 0.0f) { ++local_gt0; atomicAdd(&s.histogram[bin_gt0_full(v)], 1u); }
            else atomicAdd(&s.histogram[bin_lt0_idx(v)], 1u);
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        local_valid += __shfl_xor_sync(0xffffffffu, local_valid, o);
        local_gt0 += __shfl_xor_sync(0xffffffffu, local_gt0, o);
        local_eq0 += __shfl_xor_sync(0xffffffffu, local_eq0, o);
    }
    if (lane == 0) {
        if (local_valid) atomicAdd(&s.valid_count, local_valid);
        if (local_gt0) atomicAdd(&s.gt0_count, local_gt0);
        if (local_eq0) atomicAdd(&s.eq0_count, local_eq0);
    }
    __syncthreads();
    const std::uint32_t total_valid = s.valid_count;
    const std::uint32_t total_gt0 = s.gt0_count;
    const std::uint32_t total_eq0 = s.eq0_count;
    if (total_valid == 0u) { finish_out(); return; }
    if (total_valid <= keep) {
        for (std::uint32_t b_idx = static_cast<std::uint32_t>(tid); b_idx < padded_b; b_idx += kBulkSelThreads) {
            const float v = (b_idx < n_blk) ? read_blk(b_idx) : __uint_as_float(kInvalidScoreBits);
            emit_winner((b_idx < n_blk) && is_valid_score(v), v, b_idx);
        }
        finish_out();
        return;
    }
    if (total_gt0 <= keep && total_gt0 + total_eq0 >= keep) {
        const std::uint32_t need_eq0 = keep - total_gt0;
        std::uint32_t eq0_done = 0u;
        for (std::uint32_t base_b = 0u; base_b < n_blk; base_b += kBulkSelThreads) {
            const std::uint32_t b_idx = base_b + static_cast<std::uint32_t>(tid);
            const float v = (b_idx < n_blk) ? read_blk(b_idx) : __uint_as_float(kInvalidScoreBits);
            const bool ok = (b_idx < n_blk) && is_valid_score(v);
            emit_winner(ok && (v > 0.0f), v, b_idx);
            if (eq0_done < need_eq0) {
                const bool is_z = ok && (v == 0.0f);
                const std::uint32_t zmask = __ballot_sync(0xffffffffu, is_z);
                if (lane == 31) s.warp_sums[warp] = static_cast<std::uint32_t>(__popc(zmask));
                __syncthreads();
                if (warp == 0) {
                    const std::uint32_t ws = (lane < 16) ? s.warp_sums[lane] : 0u;
                    std::uint32_t wscan = ws;
#pragma unroll
                    for (int o = 1; o < 16; o <<= 1) {
                        const std::uint32_t pv = __shfl_up_sync(0xffffffffu, wscan, o);
                        if (lane >= o) wscan += pv;
                    }
                    if (lane < 16) s.warp_sums[lane] = wscan - ws;
                    if (lane == 15) s.eq0_emitted = wscan;
                }
                __syncthreads();
                const std::uint32_t blk_eq0 = s.eq0_emitted;
                if (blk_eq0 > 0u) {
                    const std::uint32_t rank =
                        eq0_done + s.warp_sums[warp] + static_cast<std::uint32_t>(__popc(zmask & ((1u << lane) - 1u)));
                    emit_winner(is_z && (rank < need_eq0), 0.0f, b_idx);
                    eq0_done += blk_eq0;
                }
                __syncthreads();
            }
        }
        finish_out();
        return;
    }
    const bool in_pos_half = (total_gt0 > keep);
    const std::uint32_t need = in_pos_half ? keep : (keep - total_gt0 - total_eq0);
    find_bin_2048_512(s.histogram, in_pos_half ? 4096u : 2048u, need, tid, s.warp_sums, &s.merge_bin, &s.merge_above);
    __syncthreads();
    const std::uint32_t bin1 = s.merge_bin;
    const std::uint32_t in_bin1 = s.histogram[bin1];
    __syncthreads();
    const bool collect_boundary = (in_bin1 <= static_cast<std::uint32_t>(kBulkBlkFp32CollectCap));
    for (std::uint32_t b_idx = static_cast<std::uint32_t>(tid); b_idx < padded_b; b_idx += kBulkSelThreads) {
        const float v = (b_idx < n_blk) ? read_blk(b_idx) : __uint_as_float(kInvalidScoreBits);
        bool strict_above = false, on_boundary = false;
        if (b_idx < n_blk && is_valid_score(v)) {
            if (in_pos_half) { if (v > 0.0f) { const std::uint32_t b = bin_gt0_full(v); strict_above = (b > bin1); on_boundary = (b == bin1); } }
            else { if (v >= 0.0f) strict_above = true; else { const std::uint32_t b = bin_lt0_idx(v); strict_above = (b > bin1); on_boundary = (b == bin1); } }
        }
        emit_winner(strict_above, v, b_idx);
        if (collect_boundary) {
            const std::uint32_t bmask = __ballot_sync(0xffffffffu, on_boundary);
            if (bmask) {
                const int leader = __ffs(static_cast<int>(bmask)) - 1;
                std::uint32_t base = 0u;
                if (lane == leader) base = atomicAdd(&s.collect_cursor, static_cast<std::uint32_t>(__popc(bmask)));
                base = __shfl_sync(0xffffffffu, base, leader);
                if (on_boundary) {
                    const std::uint32_t o = base + static_cast<std::uint32_t>(__popc(bmask & ((1u << lane) - 1u)));
                    if (o < static_cast<std::uint32_t>(kBulkBlkFp32CollectCap)) { s.col.collect_keys[o] = select::order_key(v); s.col.collect_ids[o] = b_idx; }
                }
            }
        }
    }
    __syncthreads();
    const std::uint32_t base_out = min(s.merge_cursor, keep);
    const std::uint32_t rem = keep - base_out;
    if (rem > 0u) {
        if (collect_boundary) {
            emit_collected_boundary_512(s, s.collect_cursor, base_out, rem, keep, blk_base, tid, lane);
        } else {
            auto in_bin_check = [&](float v) -> bool {
                if (!is_valid_score(v)) return false;
                return in_pos_half ? ((v > 0.0f) && (bin_gt0_full(v) == bin1)) : ((v < 0.0f) && (bin_lt0_idx(v) == bin1));
            };
            auto key_at = [&](std::uint32_t i) -> std::uint32_t {
                const float v = read_blk(i);
                return in_bin_check(v) ? select::order_key(v) : 0u;
            };
            auto pos_at = [&](std::uint32_t i) { return i; };
            const select::Threshold th = select::radix_threshold(n_blk, rem, key_at, pos_at, s.scratch, tid, kBulkSelThreads, 0);
            __syncthreads();
            for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < padded_b; i += kBulkSelThreads) {
                bool want = false; float v = 0.0f;
                if (i < n_blk) { v = read_blk(i); if (in_bin_check(v)) want = select::kept(select::order_key(v), i, th); }
                emit_winner(want, v, i);
            }
        }
    }
    finish_out();
}

template <bool IsG32, bool UseFp16 = false>
__global__ void __launch_bounds__(kBulkSelThreads, 2)
fast_select_pos_bulk_push_kernel(const __grid_constant__ IndexerFullScanParams p,
                                 tp_dev::ExchangeView view,
                                 const L2WavePlan* __restrict__ l2_plan,
                                 const uint2* __restrict__ g32_groups,
                                 const std::uint32_t* __restrict__ g32_group_count,
                                 const uint2* __restrict__ mr5_slot_meta,
                                 const Mr5WaveDesc* __restrict__ wave_meta,
                                 const std::uint32_t* __restrict__ wave_row_base,
                                 std::int32_t wave_idx,
                                 const float* __restrict__ pos_scores,
                                 const G32WaveDesc* __restrict__ g32_wave_descs = nullptr) {
    if constexpr (IsG32) {
        if (static_cast<std::uint32_t>(wave_idx) >= __ldg(&l2_plan->g32_num_waves)) return;
    } else {
        if (static_cast<std::uint32_t>(wave_idx) >= __ldg(&l2_plan->num_mr5_waves)) return;
    }
    const std::uint32_t total_arrival_ctas = __ldg(&l2_plan->total_arrival_ctas);
    std::int32_t pos_stride = static_cast<std::int32_t>(__ldg(&l2_plan->pos_stride));
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    std::uint8_t* local_base = view.peers[view.rank];
    const std::uint32_t gen = tp_dev::ld_cg_u32(
                                  reinterpret_cast<const std::uint32_t*>(local_base + view.layout.grid_gen_off)) +
                              1u;
    const std::size_t slot_buf = static_cast<std::size_t>(gen & 1u);

    std::uint32_t cur_rows = 0u, row_base = 0u;
    std::int32_t g32_g_start = 0;
    if constexpr (IsG32) {
        if (g32_wave_descs != nullptr) {
            const G32WaveDesc wd = load_g32_wave_desc(g32_wave_descs + wave_idx);
            g32_g_start = static_cast<std::int32_t>(wd.g_start);
            cur_rows = wd.wave_rows;
            row_base = wd.meta_row_base;
            pos_stride = static_cast<std::int32_t>(wd.pos_stride);
        } else {
            const std::uint32_t gw = __ldg(&l2_plan->g32_wave);
            const std::uint32_t ng_total = __ldg(g32_group_count);
            const std::uint32_t gs = static_cast<std::uint32_t>(wave_idx) * gw;
            g32_g_start = static_cast<std::int32_t>(gs);
            if (ng_total > gs) {
                cur_rows = min(gw, ng_total - gs) * static_cast<std::uint32_t>(kG32Size);
            }
        }
    } else {
        const Mr5WaveDesc wd = load_mr5_wave_desc(wave_meta + wave_idx);
        cur_rows = wd.wave_rows;
        row_base = __ldg(wave_row_base + wave_idx);
        pos_stride = static_cast<std::int32_t>(wd.pos_stride);
    }

    extern __shared__ __align__(16) std::uint8_t raw_shared[];
    auto& s = *reinterpret_cast<FastSelectPos512Shared*>(raw_shared);
    const std::uint16_t* __restrict__ pos_scores_h = reinterpret_cast<const std::uint16_t*>(pos_scores);

    const std::uint32_t shard_count = static_cast<std::uint32_t>(p.shard_count > 1 ? p.shard_count : 1);
    const std::uint32_t shard_rank = static_cast<std::uint32_t>(p.shard_count > 1 ? p.shard_rank : 0);
    const bool emit_bypass_rank = (p.shard_count <= 1 || p.shard_rank == 0);

    bool did_work = false;
    for (std::uint32_t slot = blockIdx.x; slot < cur_rows; slot += gridDim.x) {
        std::int32_t row = -1;
        std::uint32_t max_vis = 0u;
        if constexpr (IsG32) {
            if (mr5_slot_meta != nullptr) {
                const uint2 meta = __ldg(mr5_slot_meta + row_base + slot);
                row = static_cast<std::int32_t>(meta.x);
                max_vis = meta.y;
            } else {
                const std::uint32_t g_local = slot >> 5;
                const int rr = static_cast<int>(slot & 31u);
                const uint4 grp = __ldg(reinterpret_cast<const uint4*>(g32_groups) + g32_g_start + g_local);
                const int r_cnt = unpack_g32_rcnt(grp.x);
                if (rr >= r_cnt) continue;
                row = unpack_g32_r0(grp.x) + rr;
                max_vis = grp.y;
            }
        } else {
            const uint2 meta = __ldg(mr5_slot_meta + row_base + slot);
            row = static_cast<std::int32_t>(meta.x);
            max_vis = meta.y;
        }
        did_work = true;

        const std::int32_t req = p.row_requests[row];
        const std::int32_t causal_limit = clamp_causal_limit(
            p.row_causal_limits[row], p.max_pages, p.rows_per_page);
        const bool valid_row = (causal_limit > 0 && req >= 0 && req < p.num_reqs);
        const std::uint32_t vis = valid_row ? static_cast<std::uint32_t>(causal_limit) : 0u;

        if (!valid_row || vis <= static_cast<std::uint32_t>(kTopK)) {
            const std::uint32_t raw_cnt = emit_bypass_rank ? (kBypassFlag | vis) : 0u;
            tp_dev::bulk_push_pos_smem_buf<kBulkSelThreads>(view, row, slot_buf, raw_cnt, nullptr, tid);
            __syncthreads();
            continue;
        }

        const std::uint32_t total_tiles = (max_vis + kTilePositions - 1u) / kTilePositions;
        const std::uint32_t tiles_per_shard = (total_tiles + shard_count - 1u) / shard_count;
        const std::uint32_t shard_begin = min(total_tiles, shard_rank * tiles_per_shard);
        const std::uint32_t shard_end = min(total_tiles, shard_begin + tiles_per_shard);
        const std::uint32_t shard_tiles = shard_end - shard_begin;
        const std::uint32_t pos_base = shard_begin * kTilePositions;
        if (shard_tiles == 0u || pos_base >= vis) {
            tp_dev::bulk_push_pos_smem_buf<kBulkSelThreads>(view, row, slot_buf, 0u, nullptr, tid);
            __syncthreads();
            continue;
        }

        const std::uint32_t n_pos = min(shard_tiles * kTilePositions, vis - pos_base);
        if constexpr (UseFp16) {
            run_fast_select_fp16_512(
                s, pos_scores_h + static_cast<std::int64_t>(slot) * pos_stride, n_pos, pos_base,
                static_cast<std::uint32_t>(kTopK), tid, lane);
        } else {
            run_fast_select_vec4_512(
                s, pos_scores + static_cast<std::int64_t>(slot) * pos_stride, n_pos, pos_base,
                static_cast<std::uint32_t>(kTopK), tid, lane);
        }
        __syncthreads();
        tp_dev::bulk_push_pos_smem_buf<kBulkSelThreads>(view, row, slot_buf, s.out_count, s.smem_out, tid);
        __syncthreads();
    }

    tp_dev::bulk_arrive_and_signal_peers_dev<kBulkSelThreads>(view, gen, total_arrival_ctas, tid, did_work);
}

// Fused single-launch L20 Pos (blockIdx.x == 0) + Blk (blockIdx.x == 1) selector & NVLink bulk-push!
// Grid = dim3(2, sel_ctas): interleaves Pos and Blk CTAs across SMs so L2 pos_scores reads overlap
// with 16 KiB/row NVLink P2P blk writes, doubles active occupancy on 128-192 row waves, and halves
// kernel launches across both Decode and Prefill!
template <bool IsG32, bool UseFp16 = false>
__global__ void __launch_bounds__(kBulkSelThreads, 2)
fast_select_pos_blk_bulk_push_kernel(const __grid_constant__ IndexerFullScanParams p,
                                     tp_dev::ExchangeView view,
                                     const L2WavePlan* __restrict__ l2_plan,
                                     const uint2* __restrict__ g32_groups,
                                     const std::uint32_t* __restrict__ g32_group_count,
                                     const uint2* __restrict__ mr5_slot_meta,
                                     const Mr5WaveDesc* __restrict__ wave_meta,
                                     const std::uint32_t* __restrict__ wave_row_base,
                                     std::int32_t wave_idx,
                                     const float* __restrict__ pos_scores,
                                     const G32WaveDesc* __restrict__ g32_wave_descs = nullptr) {
    if constexpr (IsG32) {
        if (static_cast<std::uint32_t>(wave_idx) >= __ldg(&l2_plan->g32_num_waves)) return;
    } else {
        if (static_cast<std::uint32_t>(wave_idx) >= __ldg(&l2_plan->num_mr5_waves)) return;
    }
    const std::uint32_t total_arrival_ctas = __ldg(&l2_plan->total_arrival_ctas);
    std::int32_t pos_stride = static_cast<std::int32_t>(__ldg(&l2_plan->pos_stride));
    std::int32_t blk_stride = static_cast<std::int32_t>(__ldg(&l2_plan->blk_stride));
    std::size_t blk_off = static_cast<std::size_t>(
        IsG32 ? __ldg(&l2_plan->g32_blk_offset_floats) : __ldg(&l2_plan->mr5_blk_offset_floats));
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    std::uint8_t* local_base = view.peers[view.rank];
    const std::uint32_t gen = tp_dev::ld_cg_u32(
                                  reinterpret_cast<const std::uint32_t*>(local_base + view.layout.grid_gen_off)) +
                              1u;
    const std::size_t slot_buf = static_cast<std::size_t>(gen & 1u);

    std::uint32_t cur_rows = 0u, row_base = 0u;
    std::int32_t g32_g_start = 0;
    if constexpr (IsG32) {
        if (g32_wave_descs != nullptr) {
            const G32WaveDesc wd = load_g32_wave_desc(g32_wave_descs + wave_idx);
            g32_g_start = static_cast<std::int32_t>(wd.g_start);
            cur_rows = wd.wave_rows;
            row_base = wd.meta_row_base;
            pos_stride = static_cast<std::int32_t>(wd.pos_stride);
            blk_stride = static_cast<std::int32_t>(wd.blk_stride);
            blk_off = static_cast<std::size_t>(wd.blk_offset_elems);
        } else {
            const std::uint32_t gw = __ldg(&l2_plan->g32_wave);
            const std::uint32_t ng_total = __ldg(g32_group_count);
            const std::uint32_t gs = static_cast<std::uint32_t>(wave_idx) * gw;
            g32_g_start = static_cast<std::int32_t>(gs);
            if (ng_total > gs) {
                cur_rows = min(gw, ng_total - gs) * static_cast<std::uint32_t>(kG32Size);
            }
        }
    } else {
        const Mr5WaveDesc wd = load_mr5_wave_desc(wave_meta + wave_idx);
        cur_rows = wd.wave_rows;
        row_base = __ldg(wave_row_base + wave_idx);
        pos_stride = static_cast<std::int32_t>(wd.pos_stride);
        blk_stride = static_cast<std::int32_t>(wd.blk_stride);
        blk_off = static_cast<std::size_t>(wd.blk_off);
    }

    extern __shared__ __align__(16) std::uint8_t raw_shared[];
    const std::uint16_t* __restrict__ pos_scores_h = reinterpret_cast<const std::uint16_t*>(pos_scores);
    const std::uint32_t shard_count = static_cast<std::uint32_t>(p.shard_count > 1 ? p.shard_count : 1);
    const std::uint32_t shard_rank = static_cast<std::uint32_t>(p.shard_count > 1 ? p.shard_rank : 0);
    const bool emit_bypass_rank = (p.shard_count <= 1 || p.shard_rank == 0);

    bool did_work = false;
    if (blockIdx.x == 0u) {
        auto& s = *reinterpret_cast<FastSelectPos512Shared*>(raw_shared);
        for (std::uint32_t slot = blockIdx.y; slot < cur_rows; slot += gridDim.y) {
            std::int32_t row = -1;
            std::uint32_t max_vis = 0u;
            if constexpr (IsG32) {
                if (mr5_slot_meta != nullptr) {
                    const uint2 meta = __ldg(mr5_slot_meta + row_base + slot);
                    row = static_cast<std::int32_t>(meta.x);
                    max_vis = meta.y;
                } else {
                    const std::uint32_t g_local = slot >> 5;
                    const int rr = static_cast<int>(slot & 31u);
                    const uint4 grp = __ldg(reinterpret_cast<const uint4*>(g32_groups) + g32_g_start + g_local);
                    const int r_cnt = unpack_g32_rcnt(grp.x);
                    if (rr >= r_cnt) continue;
                    row = unpack_g32_r0(grp.x) + rr;
                    max_vis = grp.y;
                }
            } else {
                const uint2 meta = __ldg(mr5_slot_meta + row_base + slot);
                row = static_cast<std::int32_t>(meta.x);
                max_vis = meta.y;
            }
            did_work = true;

            const std::int32_t req = p.row_requests[row];
            const std::int32_t causal_limit = clamp_causal_limit(
                p.row_causal_limits[row], p.max_pages, p.rows_per_page);
            const bool valid_row = (causal_limit > 0 && req >= 0 && req < p.num_reqs);
            const std::uint32_t vis = valid_row ? static_cast<std::uint32_t>(causal_limit) : 0u;

            if (!valid_row || vis <= static_cast<std::uint32_t>(kTopK)) {
                const std::uint32_t raw_cnt = emit_bypass_rank ? (kBypassFlag | vis) : 0u;
                tp_dev::bulk_push_pos_smem_buf<kBulkSelThreads>(view, row, slot_buf, raw_cnt, nullptr, tid);
                __syncthreads();
                continue;
            }

            const std::uint32_t total_tiles = (max_vis + kTilePositions - 1u) / kTilePositions;
            const std::uint32_t tiles_per_shard = (total_tiles + shard_count - 1u) / shard_count;
            const std::uint32_t shard_begin = min(total_tiles, shard_rank * tiles_per_shard);
            const std::uint32_t shard_end = min(total_tiles, shard_begin + tiles_per_shard);
            const std::uint32_t shard_tiles = shard_end - shard_begin;
            const std::uint32_t pos_base = shard_begin * kTilePositions;
            if (shard_tiles == 0u || pos_base >= vis) {
                tp_dev::bulk_push_pos_smem_buf<kBulkSelThreads>(view, row, slot_buf, 0u, nullptr, tid);
                __syncthreads();
                continue;
            }

            const std::uint32_t n_pos = min(shard_tiles * kTilePositions, vis - pos_base);
            if constexpr (UseFp16) {
                run_fast_select_fp16_512(
                    s, pos_scores_h + static_cast<std::int64_t>(slot) * pos_stride, n_pos, pos_base,
                    static_cast<std::uint32_t>(kTopK), tid, lane);
            } else {
                run_fast_select_vec4_512(
                    s, pos_scores + static_cast<std::int64_t>(slot) * pos_stride, n_pos, pos_base,
                    static_cast<std::uint32_t>(kTopK), tid, lane);
            }
            __syncthreads();
            tp_dev::bulk_push_pos_smem_buf<kBulkSelThreads>(view, row, slot_buf, s.out_count, s.smem_out, tid);
            __syncthreads();
        }
    } else {
        const float* __restrict__ blk_scores = (!UseFp16 && blk_stride > 0) ? (pos_scores + blk_off) : nullptr;
        const std::uint16_t* __restrict__ blk_scores_h =
            (UseFp16 && blk_stride > 0) ? (pos_scores_h + blk_off) : nullptr;
        const std::uint32_t max_cand = static_cast<std::uint32_t>(p.max_cand_blocks);
        auto& s = *reinterpret_cast<FastSelectBlk512Shared*>(raw_shared);
        for (std::uint32_t slot = blockIdx.y; slot < cur_rows; slot += gridDim.y) {
            std::int32_t row = -1;
            std::uint32_t max_vis = 0u;
            if constexpr (IsG32) {
                if (mr5_slot_meta != nullptr) {
                    const uint2 meta = __ldg(mr5_slot_meta + row_base + slot);
                    row = static_cast<std::int32_t>(meta.x);
                    max_vis = meta.y;
                } else {
                    const std::uint32_t g_local = slot >> 5;
                    const int rr = static_cast<int>(slot & 31u);
                    const uint4 grp = __ldg(reinterpret_cast<const uint4*>(g32_groups) + g32_g_start + g_local);
                    const int r_cnt = unpack_g32_rcnt(grp.x);
                    if (rr >= r_cnt) continue;
                    row = unpack_g32_r0(grp.x) + rr;
                    max_vis = grp.y;
                }
            } else {
                const uint2 meta = __ldg(mr5_slot_meta + row_base + slot);
                row = static_cast<std::int32_t>(meta.x);
                max_vis = meta.y;
            }
            did_work = true;

            const std::int32_t req = p.row_requests[row];
            const std::int32_t causal_limit = clamp_causal_limit(
                p.row_causal_limits[row], p.max_pages, p.rows_per_page);
            const bool valid_row = (causal_limit > 0 && req >= 0 && req < p.num_reqs);
            const std::uint32_t vis = valid_row ? static_cast<std::uint32_t>(causal_limit) : 0u;
            const std::uint32_t num_vis_blks = (vis + kCandidateBlockSize - 1u) / kCandidateBlockSize;

            if (!valid_row || vis <= static_cast<std::uint32_t>(kTopK) || num_vis_blks <= max_cand) {
                const std::uint32_t raw_cnt = emit_bypass_rank ? (kBypassFlag | num_vis_blks) : 0u;
                tp_dev::bulk_push_blk_smem_buf<kBulkSelThreads>(view, row, slot_buf, raw_cnt, max_cand, nullptr, tid);
                __syncthreads();
                continue;
            }

            const std::uint32_t total_tiles = (max_vis + kTilePositions - 1u) / kTilePositions;
            const std::uint32_t tiles_per_shard = (total_tiles + shard_count - 1u) / shard_count;
            const std::uint32_t shard_begin = min(total_tiles, shard_rank * tiles_per_shard);
            const std::uint32_t shard_end = min(total_tiles, shard_begin + tiles_per_shard);
            const std::uint32_t shard_tiles = shard_end - shard_begin;
            const std::uint32_t blk_base = shard_begin * kBlocksPerTile;
            const std::uint32_t pos_base = shard_begin * kTilePositions;
            if (shard_tiles == 0u || blk_base >= num_vis_blks || pos_base >= vis) {
                tp_dev::bulk_push_blk_smem_buf<kBulkSelThreads>(view, row, slot_buf, 0u, max_cand, nullptr, tid);
                __syncthreads();
                continue;
            }

            const std::uint32_t n_pos = min(shard_tiles * kTilePositions, vis - pos_base);
            const std::uint32_t n_blk = min(shard_tiles * kBlocksPerTile, num_vis_blks - blk_base);
            const std::uint32_t last_blk = (vis - 1u) >> 3;
            if constexpr (UseFp16) {
                run_fast_select_fp16_512(
                    s, blk_scores_h + static_cast<std::int64_t>(slot) * blk_stride,
                    n_blk, blk_base, max_cand, tid, lane);
            } else {
                run_fast_select_blk_512(
                    s,
                    pos_scores + static_cast<std::int64_t>(slot) * pos_stride,
                    (blk_scores != nullptr) ? (blk_scores + static_cast<std::int64_t>(slot) * blk_stride) : nullptr,
                    n_pos, n_blk, blk_base, last_blk, max_cand, tid, lane);
            }
            __syncthreads();
            tp_dev::bulk_push_blk_smem_buf<kBulkSelThreads>(view, row, slot_buf, s.out_count, max_cand, s.smem_out, tid);
            __syncthreads();
        }
    }

    tp_dev::bulk_arrive_and_signal_peers_dev<kBulkSelThreads>(view, gen, total_arrival_ctas, tid, did_work);
}

}  // namespace

void prepare_tma_prefill_g32_smem_attrs(cudaStream_t stream) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    const cudaError_t cap_err = cudaStreamIsCapturing(stream, &cap);
    if (cap_err == cudaErrorStreamCaptureImplicit ||
        (cap_err == cudaSuccess && cap != cudaStreamCaptureStatusNone)) {
        return;
    }
    constexpr std::size_t kScoreSmem = sizeof(PrefillG32Shared) + 1024;
    (void)ensure_g32_smem(prefill_score_g32_kernel<false, false>, kScoreSmem, stream);
    (void)ensure_g32_smem(prefill_score_g32_kernel<true, false>, kScoreSmem, stream);
    (void)ensure_g32_smem(prefill_score_g32_kernel<false, true>, kScoreSmem, stream);
    (void)ensure_g32_smem(prefill_score_g32_kernel<true, true>, kScoreSmem, stream);

    constexpr std::size_t kMr5Smem0 = sizeof(Mr5L2Shared<false>) + 1024;
    constexpr std::size_t kMr5Smem1 = sizeof(Mr5L2Shared<true>) + 1024;
    (void)ensure_g32_smem(mr5_score_l2_kernel<false, false, false>, kMr5Smem0, stream);
    (void)ensure_g32_smem(mr5_score_l2_kernel<true, false, false>, kMr5Smem0, stream);
    (void)ensure_g32_smem(mr5_score_l2_kernel<false, true, false>, kMr5Smem1, stream);
    (void)ensure_g32_smem(mr5_score_l2_kernel<true, true, false>, kMr5Smem1, stream);
    (void)ensure_g32_smem(mr5_score_l2_kernel<false, false, true>, kMr5Smem0, stream);
    (void)ensure_g32_smem(mr5_score_l2_kernel<true, false, true>, kMr5Smem0, stream);
    (void)ensure_g32_smem(mr5_score_l2_kernel<false, true, true>, kMr5Smem1, stream);
    (void)ensure_g32_smem(mr5_score_l2_kernel<true, true, true>, kMr5Smem1, stream);

    constexpr std::size_t kSel00 = sizeof(PrefillSelectShared<kTopK, 2048, 4096, false>) + 64;
    constexpr std::size_t kSel01 = sizeof(PrefillSelectShared<kTopK, 2048, 4096, true>) + 64;
    constexpr std::size_t kSel10 = sizeof(PrefillSelectShared<kMaxCandidateBlocks, 4096, 2048, false>) + 64;
    constexpr std::size_t kSel11 = sizeof(PrefillSelectShared<kMaxCandidateBlocks, 4096, 2048, true>) + 64;
    (void)ensure_g32_smem(prefill_fast_select_scores_kernel<false, false>, kSel00, stream);
    (void)ensure_g32_smem(prefill_fast_select_scores_kernel<false, true>, kSel01, stream);
    (void)ensure_g32_smem(prefill_fast_select_scores_kernel<true, false>, kSel10, stream);
    (void)ensure_g32_smem(prefill_fast_select_scores_kernel<true, true>, kSel11, stream);
}

cudaError_t launch_build_row_groups_dual(const std::int32_t* row_requests,
                                         const std::int32_t* row_causal_limits,
                                         std::int32_t num_rows,
                                         std::int32_t mr5_max_group_size,
                                         bool enable_g32,
                                         void* mr5_groups_out,
                                         std::uint32_t* mr5_group_count_out,
                                         void* g32_groups_out,
                                         std::uint32_t* g32_group_count_out,
                                         cudaStream_t stream,
                                         std::int32_t g32_min_partial,
                                         std::int32_t max_g32_groups_cap) {
    if (num_rows <= 0) return cudaSuccess;
    build_row_groups_dual_kernel<<<dim3(1u), dim3(256u), 0, stream>>>(
        row_requests,
        row_causal_limits,
        num_rows,
        mr5_max_group_size,
        enable_g32 ? 1 : 0,
        g32_min_partial,
        max_g32_groups_cap,
        static_cast<uint2*>(mr5_groups_out),
        mr5_group_count_out,
        static_cast<uint2*>(g32_groups_out),
        g32_group_count_out);
    return cudaGetLastError();
}

cudaError_t launch_build_row_groups_l2_waves(const std::int32_t* row_requests,
                                             const std::int32_t* row_causal_limits,
                                             std::int32_t num_rows,
                                             std::int32_t num_reqs,
                                             std::int32_t max_pages,
                                             std::int32_t rows_per_page,
                                             std::int32_t shard_count,
                                             bool is_source,
                                             std::int32_t mr5_max_group_size,
                                             bool enable_g32,
                                             std::size_t l2_avail_bytes,
                                             std::int32_t host_min_mr5_rw,
                                             std::int32_t host_max_mr5_rw,
                                             std::int32_t host_max_mr5_waves,
                                             std::int32_t host_min_g32_wave,
                                             std::int32_t host_max_g32_wave,
                                             std::int32_t host_max_g32_waves,
                                             std::uint32_t g32_sel_ctas,
                                             std::uint32_t mr5_sel_ctas,
                                             void* mr5_groups_out,
                                             void* mr5_slot_meta_out,
                                             void* wave_meta_out,
                                             std::uint32_t* wave_row_base_out,
                                             L2WavePlan* l2_plan_out,
                                             void* g32_groups_out,
                                             std::uint32_t* g32_group_count_out,
                                             cudaStream_t stream,
                                             Mr5CondHandles cond_handles,
                                             G32WaveDesc* g32_wave_descs_out,
                                             bool enable_prefold_q,
                                             bool use_fp16_scores,
                                             std::int32_t g32_min_partial,
                                             std::int32_t max_g32_groups_cap,
                                             std::int32_t g32_bucket_mode) {
    if (num_rows <= 0) return cudaSuccess;
    build_row_groups_l2_waves_kernel<<<dim3(1u), dim3(256u), 0, stream>>>(
        row_requests,
        row_causal_limits,
        num_rows,
        num_reqs,
        max_pages,
        rows_per_page,
        shard_count,
        is_source ? 1 : 0,
        mr5_max_group_size,
        enable_g32 ? 1 : 0,
        l2_avail_bytes,
        host_min_mr5_rw,
        host_max_mr5_rw,
        host_max_mr5_waves,
        host_min_g32_wave,
        host_max_g32_wave,
        host_max_g32_waves,
        g32_sel_ctas,
        mr5_sel_ctas,
        static_cast<uint4*>(mr5_groups_out),
        static_cast<uint2*>(mr5_slot_meta_out),
        static_cast<Mr5WaveDesc*>(wave_meta_out),
        wave_row_base_out,
        l2_plan_out,
        static_cast<uint4*>(g32_groups_out),
        g32_group_count_out,
        cond_handles,
        g32_wave_descs_out,
        enable_prefold_q ? 1 : 0,
        use_fp16_scores ? 1 : 0,
        g32_min_partial,
        max_g32_groups_cap,
        g32_bucket_mode);
    return cudaGetLastError();
}

cudaError_t launch_mr5_l2_wave_bulk_push(const IndexerFullScanParams& params,
                                         bool is_source,
                                         bool has_row4,
                                         const void* mr5_groups,
                                         const void* mr5_slot_meta,
                                         const void* wave_meta,
                                         const std::uint32_t* wave_row_base,
                                         const L2WavePlan* l2_plan,
                                         std::int32_t wave_idx,
                                         std::int32_t score_ctas,
                                         std::uint32_t sel_ctas,
                                         float* score_ws,
                                         cudaStream_t stream,
                                         bool use_fp16_scores) {
    if (score_ctas <= 0 || sel_ctas == 0u || l2_plan == nullptr) return cudaSuccess;
    tp_dev::ExchangeView view{};
    if (!tp_dev::get_exchange_view(params.tp_handle, params.num_rows, view)) {
        return cudaErrorInvalidValue;
    }
    auto dispatch_mr5 = [&](auto fp16_tag) -> cudaError_t {
        constexpr bool kFp16 = decltype(fp16_tag)::value;
        cudaError_t err = cudaSuccess;
        const auto* wave_descs = static_cast<const Mr5WaveDesc*>(wave_meta);
        if (has_row4) {
            constexpr std::size_t kScoreSmem = sizeof(Mr5L2Shared<true>) + 1024;
            if (is_source) {
                err = ensure_g32_smem(mr5_score_l2_kernel<true, true, kFp16>, kScoreSmem, stream);
                if (err != cudaSuccess) return err;
                mr5_score_l2_kernel<true, true, kFp16><<<dim3(static_cast<unsigned>(score_ctas)), dim3(kG32CtaThreads), kScoreSmem, stream>>>(
                    params, static_cast<const uint4*>(mr5_groups), wave_descs,
                    l2_plan, wave_idx, score_ws);
            } else {
                err = ensure_g32_smem(mr5_score_l2_kernel<false, true, kFp16>, kScoreSmem, stream);
                if (err != cudaSuccess) return err;
                mr5_score_l2_kernel<false, true, kFp16><<<dim3(static_cast<unsigned>(score_ctas)), dim3(kG32CtaThreads), kScoreSmem, stream>>>(
                    params, static_cast<const uint4*>(mr5_groups), wave_descs,
                    l2_plan, wave_idx, score_ws);
            }
        } else {
            constexpr std::size_t kScoreSmem = sizeof(Mr5L2Shared<false>) + 1024;
            if (is_source) {
                err = ensure_g32_smem(mr5_score_l2_kernel<true, false, kFp16>, kScoreSmem, stream);
                if (err != cudaSuccess) return err;
                mr5_score_l2_kernel<true, false, kFp16><<<dim3(static_cast<unsigned>(score_ctas)), dim3(kG32CtaThreads), kScoreSmem, stream>>>(
                    params, static_cast<const uint4*>(mr5_groups), wave_descs,
                    l2_plan, wave_idx, score_ws);
            } else {
                err = ensure_g32_smem(mr5_score_l2_kernel<false, false, kFp16>, kScoreSmem, stream);
                if (err != cudaSuccess) return err;
                mr5_score_l2_kernel<false, false, kFp16><<<dim3(static_cast<unsigned>(score_ctas)), dim3(kG32CtaThreads), kScoreSmem, stream>>>(
                    params, static_cast<const uint4*>(mr5_groups), wave_descs,
                    l2_plan, wave_idx, score_ws);
            }
        }
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;

        constexpr std::size_t kPosSelSmem = sizeof(FastSelectPos512Shared) + 64;
        constexpr std::size_t kBlkSelSmem = sizeof(FastSelectBlk512Shared) + 64;
        if (is_source) {
            fast_select_pos_blk_bulk_push_kernel<false, kFp16>
                <<<dim3(2u, sel_ctas), dim3(kBulkSelThreads), kBlkSelSmem, stream>>>(
                    params, view, l2_plan,
                    nullptr, nullptr,
                    static_cast<const uint2*>(mr5_slot_meta), wave_descs,
                    wave_row_base, wave_idx, score_ws, nullptr);
        } else {
            fast_select_pos_bulk_push_kernel<false, kFp16>
                <<<dim3(sel_ctas), dim3(kBulkSelThreads), kPosSelSmem, stream>>>(
                    params, view, l2_plan,
                    nullptr, nullptr,
                    static_cast<const uint2*>(mr5_slot_meta), wave_descs,
                    wave_row_base, wave_idx, score_ws, nullptr);
        }
        return cudaGetLastError();
    };
    return use_fp16_scores ? dispatch_mr5(std::true_type{}) : dispatch_mr5(std::false_type{});
}

cudaError_t launch_prefill_g32_wave(const IndexerFullScanParams& params,
                                    bool is_source,
                                    const void* groups,
                                    const std::uint32_t* group_count,
                                    std::int32_t g_start,
                                    std::int32_t g_wave,
                                    std::int32_t k_splits,
                                    float* pos_scores,
                                    std::int32_t pos_stride,
                                    float* blk_scores,
                                    std::int32_t blk_stride,
                                    bool to_local_arena,
                                    void* loc_pos_entries,
                                    std::uint32_t* loc_pos_counts,
                                    void* loc_blk_entries,
                                    std::uint32_t* loc_blk_counts,
                                    std::uint32_t* direct_blk_counts,
                                    cudaStream_t stream,
                                    std::int64_t tp_handle,
                                    std::uint32_t total_arrival_ctas,
                                    std::uint32_t bulk_sel_ctas,
                                    const L2WavePlan* l2_plan,
                                    std::int32_t g32_wave_idx,
                                    std::int32_t g32_score_ctas,
                                    const G32WaveDesc* g32_wave_descs,
                                    void* q_prefold_buf,
                                    bool use_fp16_scores,
                                    const void* slot_meta) {
    constexpr std::size_t kScoreSmem = sizeof(PrefillG32Shared) + 1024;
    if (l2_plan != nullptr) {
        if (g32_score_ctas <= 0 || bulk_sel_ctas == 0u || tp_handle <= 0) return cudaSuccess;
        tp_dev::ExchangeView view{};
        if (!tp_dev::get_exchange_view(tp_handle, params.num_rows, view)) {
            return cudaErrorInvalidValue;
        }
        cudaError_t err = cudaSuccess;
        if (q_prefold_buf != nullptr && g32_wave_descs != nullptr) {
            prefold_g32_q_wave_kernel<<<dim3(static_cast<unsigned>(kMaxPrefoldG32Groups), static_cast<unsigned>(kG32QGroups)), dim3(kMathThreads), 0, stream>>>(
                params, static_cast<const uint4*>(groups), l2_plan, g32_wave_descs,
                g32_wave_idx, static_cast<std::uint8_t*>(q_prefold_buf));
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
        }
        const auto* q_pf_const = static_cast<const std::uint8_t*>(q_prefold_buf);
        auto dispatch_g32 = [&](auto fp16_tag) -> cudaError_t {
            constexpr bool kFp16 = decltype(fp16_tag)::value;
            cudaError_t e = cudaSuccess;
            if (is_source) {
                e = ensure_g32_smem(prefill_score_g32_kernel<true, kFp16>, kScoreSmem, stream);
                if (e != cudaSuccess) return e;
                prefill_score_g32_kernel<true, kFp16><<<dim3(static_cast<unsigned>(g32_score_ctas)), dim3(kG32CtaThreads), kScoreSmem, stream>>>(
                    params, static_cast<const uint2*>(groups), group_count,
                    0, 1, pos_scores, 0, nullptr, 0, l2_plan, g32_wave_idx, g32_wave_descs, q_pf_const);
            } else {
                e = ensure_g32_smem(prefill_score_g32_kernel<false, kFp16>, kScoreSmem, stream);
                if (e != cudaSuccess) return e;
                prefill_score_g32_kernel<false, kFp16><<<dim3(static_cast<unsigned>(g32_score_ctas)), dim3(kG32CtaThreads), kScoreSmem, stream>>>(
                    params, static_cast<const uint2*>(groups), group_count,
                    0, 1, pos_scores, 0, nullptr, 0, l2_plan, g32_wave_idx, g32_wave_descs, q_pf_const);
            }
            e = cudaGetLastError();
            if (e != cudaSuccess) return e;

            constexpr std::size_t kPosSelSmem = sizeof(FastSelectPos512Shared) + 64;
            constexpr std::size_t kBlkSelSmem = sizeof(FastSelectBlk512Shared) + 64;
            if (is_source) {
                fast_select_pos_blk_bulk_push_kernel<true, kFp16>
                    <<<dim3(2u, bulk_sel_ctas), dim3(kBulkSelThreads), kBlkSelSmem, stream>>>(
                        params, view, l2_plan,
                        static_cast<const uint2*>(groups), group_count,
                        static_cast<const uint2*>(slot_meta), nullptr, nullptr, g32_wave_idx, pos_scores, g32_wave_descs);
            } else {
                fast_select_pos_bulk_push_kernel<true, kFp16>
                    <<<dim3(bulk_sel_ctas), dim3(kBulkSelThreads), kPosSelSmem, stream>>>(
                        params, view, l2_plan,
                        static_cast<const uint2*>(groups), group_count,
                        static_cast<const uint2*>(slot_meta), nullptr, nullptr, g32_wave_idx, pos_scores, g32_wave_descs);
            }
            return cudaGetLastError();
        };
        return use_fp16_scores ? dispatch_g32(std::true_type{}) : dispatch_g32(std::false_type{});
    }

    if (g_wave <= 0 || k_splits <= 0) return cudaSuccess;

    const dim3 score_grid(static_cast<unsigned>(g_wave), static_cast<unsigned>(k_splits));
    const dim3 sel_grid(static_cast<unsigned>(g_wave * kG32Size), 1u);
    const bool emit_blk = is_source && (blk_scores != nullptr) && (blk_stride > 0);

    cudaError_t err = cudaSuccess;
    if (emit_blk) {
        err = ensure_g32_smem(prefill_score_g32_kernel<true>, kScoreSmem, stream);
        if (err != cudaSuccess) return err;
        prefill_score_g32_kernel<true><<<score_grid, dim3(kG32CtaThreads), kScoreSmem, stream>>>(
            params, static_cast<const uint2*>(groups), group_count,
            g_start, k_splits, pos_scores, pos_stride, blk_scores, blk_stride);
    } else {
        err = ensure_g32_smem(prefill_score_g32_kernel<false>, kScoreSmem, stream);
        if (err != cudaSuccess) return err;
        prefill_score_g32_kernel<false><<<score_grid, dim3(kG32CtaThreads), kScoreSmem, stream>>>(
            params, static_cast<const uint2*>(groups), group_count,
            g_start, k_splits, pos_scores, pos_stride, nullptr, 0);
    }
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    (void)tp_handle;
    (void)total_arrival_ctas;
    (void)bulk_sel_ctas;

    // Always run 4096-boundary-cap pos selector for BOTH C2 and L20 (ZERO 9-pass radix fallback!).
    if (to_local_arena) {
        constexpr std::size_t kSelSmemPos = sizeof(PrefillSelectShared<kTopK, 2048, 4096, true>) + 64;
        err = ensure_g32_smem(prefill_fast_select_scores_kernel<false, true>, kSelSmemPos, stream);
        if (err != cudaSuccess) return err;
        prefill_fast_select_scores_kernel<false, true><<<sel_grid, dim3(kSelThreads), kSelSmemPos, stream>>>(
            params, static_cast<const uint2*>(groups), group_count,
            g_start, pos_scores, pos_stride, nullptr, 0,
            static_cast<select::Entry*>(loc_pos_entries), loc_pos_counts,
            nullptr, nullptr, nullptr);
    } else {
        constexpr std::size_t kSelSmemPos = sizeof(PrefillSelectShared<kTopK, 2048, 4096, false>) + 64;
        err = ensure_g32_smem(prefill_fast_select_scores_kernel<false, false>, kSelSmemPos, stream);
        if (err != cudaSuccess) return err;
        prefill_fast_select_scores_kernel<false, false><<<sel_grid, dim3(kSelThreads), kSelSmemPos, stream>>>(
            params, static_cast<const uint2*>(groups), group_count,
            g_start, pos_scores, pos_stride, nullptr, 0,
            nullptr, nullptr, nullptr, nullptr, nullptr);
    }
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    if (is_source) {
        if (to_local_arena) {
            constexpr std::size_t kSelSmemBlk = sizeof(PrefillSelectShared<kMaxCandidateBlocks, 4096, 2048, true>) + 64;
            err = ensure_g32_smem(prefill_fast_select_scores_kernel<true, true>, kSelSmemBlk, stream);
            if (err != cudaSuccess) return err;
            prefill_fast_select_scores_kernel<true, true><<<sel_grid, dim3(kSelThreads), kSelSmemBlk, stream>>>(
                params, static_cast<const uint2*>(groups), group_count,
                g_start, pos_scores, pos_stride,
                emit_blk ? blk_scores : nullptr, emit_blk ? blk_stride : 0,
                nullptr, nullptr,
                static_cast<select::Entry*>(loc_blk_entries), loc_blk_counts,
                direct_blk_counts);
        } else {
            constexpr std::size_t kSelSmemBlk = sizeof(PrefillSelectShared<kMaxCandidateBlocks, 4096, 2048, false>) + 64;
            err = ensure_g32_smem(prefill_fast_select_scores_kernel<true, false>, kSelSmemBlk, stream);
            if (err != cudaSuccess) return err;
            prefill_fast_select_scores_kernel<true, false><<<sel_grid, dim3(kSelThreads), kSelSmemBlk, stream>>>(
                params, static_cast<const uint2*>(groups), group_count,
                g_start, pos_scores, pos_stride,
                emit_blk ? blk_scores : nullptr, emit_blk ? blk_stride : 0,
                nullptr, nullptr, nullptr, nullptr, nullptr);
        }
    }
    return cudaGetLastError();
}

}  // namespace keel_deepseek_v41::indexer

#include "indexer/indexer_page_envelope_scan.cuh"
