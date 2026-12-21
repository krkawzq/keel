#pragma once

// Decode routed experts, fused persistent form.
//
// One persistent grid (one CTA per SM) runs both expert GEMMs of one MoE call. The unit of work distribution
// is the consumer warpgroup ("worker", WGS per CTA):
// phase 1 (w13) the w13 weight blocks of every active expert, linearized as (expert, 64-row tile, K window),
// are split evenly over the workers (stream-K over blocks). A tile cut by a worker boundary is
// completed by its first segment: later segments (at the start of the following workers'
// ranges) publish FP32 partials, the first segment adds them in worker order (fixed order, no
// float atomics). The tile owner applies clamp/SwiGLU/routing weight, quantizes h per 32
// channels (one tile = 32 channels) and publishes the tile with a release increment of the
// expert's ready counter.
// phase 2 (w2) (expert, 64-row output tile) items over the full K slice, in chunks of up to kMaxChunk row tiles
// of one expert taken dynamically from a global counter in expert order, so a worker that
// finishes phase 1 early takes more of phase 2 (every item is computed the same way whoever
// takes it). Chunks shrink when there are few items per worker. The worker's weight-stream warp
// streams the chunk's weight blocks, then gathers its h once the expert's counter is complete.
// Outputs are FP32 slot partials (SlotPartials).
// Every CTA is resident (grid <= SMs); phase-2 waits depend only on phase-1 work, which never waits on phase 2.
//
// CTA = producer warpgroup + WGS consumer warpgroups. Producer warp k (k < WGS) streams worker k's weight blocks
// (both phases) through worker k's own ring of bulk copies and gathers h of its phase-2 chunks into a per-worker
// double buffer whose header carries the chunk id (-1 ends phase 2). A worker copies its block (A words and scales) to registers, frees the
// ring slot and then decodes (B1), issues RS-wgmma per k32 group and promotes per group.
//
// Activations, two modes:
// resident (T <= NT): every live row of x sits in shared memory as the B operand (N = NT, columns = token
// rows, unused columns ignored), loaded per K window before griddepcontrol.wait (x is produced two
// kernels upstream of the experts in the A2F -> router -> experts chain).
// gather: an expert's routed rows are cut into chunks of at most NT rows ("virtual experts"; a chunk of a
// larger expert re-reads that expert's weights). The weight-stream warp gathers the chunk's rows of x
// for the block's K window into the ring slot next to the weights (cp.async from L2) and converts
// their scales.
//
// Counters live in the workspace and are restored to zero inside the launch: a split tile's counter by its
// owner, the experts' ready counters by the last worker to finish (one counter increment per worker).
//
// mbarrier rings:
// full/empty[k][RING] worker k's weight ring, both phases in one sequence j. Producer: warp k of the producer
// warpgroup (lane 0 bulk copy + expect_tx; in gather mode also 32 cp.async noinc arrivals
// and 32 arrivals after the scale table, kFullArrivals = 65). One consumer, worker k's
// warpgroup, whose 128 threads wait every j in order: rule 1 (a) with one consumer
// (Stages % 1 == 0). Rule 2: empty counts 128 and every consumer thread arrives after its
// own last read of the slot (resident and phase 2: after loading its words; gather, B
// tile in the slot: after wgmma.wait_group 0). The slot is refilled by cp.async.bulk
// (async proxy) after generic reads, so each consumer thread executes the bidirectional
// proxy fence before its arrive (rule 2, cross-proxy reuse). Each slot has its own barrier
// and byte count, so no completion order of the copies is assumed (rule 3).
// B operands written by cp.async (resident x, gathered x, phase-2 h) are read by wgmma through the async proxy:
// every consumer thread executes fence.proxy.async after the wait that covers them.
// hfull/hfree[k][2] worker k's phase-2 h double buffer, chunk sequence q. Producer warp k (32 cp.async noinc
// + 32 arrivals after the scale table and header = 64); consumer worker k, 128 threads,
// every q in order: rule 1 (a) with one consumer. hfree counts 128, each thread after its
// chunk's last MMA retired and its last scale read (rule 2).
// xbar[WIN] resident x, one phase per launch (parity 0), all 128 * WGS consumer threads arrive via
// cp.async noinc; not a ring.
// rbar routing table built by warp 0, one phase per launch, 32 lane arrivals after __syncwarp.
// Large-group form (FORM 1):
// full/empty[k][RING] weights only. Producer: weight warp k (lane 0 bulk copy + expect_tx, kFullArrivals = 1).
// One consumer, worker k, 128 threads waiting every j in order: rule 1 (a). Rule 2: empty
// counts 128 and every thread arrives right after copying its A words and scale bytes to
// registers, behind fence.proxy.async: the next bulk copy (async proxy) rewrites the slot at
// once, and without the fence the generic-proxy reads are not ordered before that write
// (a warp can then compute its rows from the next block's weights).
// hfull/hfree[k][2] B-tile ring, sequence kb = phase-1 units then phase-2 chunks. Producer: gather warp
// WGS + k (32 cp.async noinc + 32 lane arrivals after __syncwarp = 64). One consumer,
// worker k, 128 threads waiting every kb in order: rule 1 (a); each thread fences the proxies
// after the wait (cp.async writes, wgmma reads). hfree counts 128, each thread after its MMAs
// on the tile retired (wait_group 0) and its last scale read (rule 2).
// cfull/cempty[k][2] phase-2 chunk-id mailbox from gather warp WGS + k to weight warp k, sequence q. Producer
// lane 0 writes the id and arrives (count 1); one consumer warp waits every q in order:
// rule 1 (a). cempty counts 32: every lane arrives after its own read (rule 2).

#include "common/sm90_tma.cuh"
#include "moe/fp4_experts/common.cuh"
#include "moe/fp4_experts/contract.h"
#include "moe/fp4_experts/w4a8.cuh"
#include "moe/fp4_experts/w4a8_layout.h"
#include "moe/fp4_experts/w4a8_wgmma.cuh"

#include <cuda_fp8.h>

#include <cstdint>

namespace deepseek_v41::kernels::sm90a::moe::fp4 {

using fp4_common::smem_u32;
namespace w4 = deepseek_v41::kernels::sm90a::moe::w4a8;
namespace wgm = deepseek_v41::kernels::sm90a::wgmma;

inline constexpr int kRowTiles = kHidden / 64;  // 80 output tiles of w2
inline constexpr int kHsStride = 32;             // bytes per h scale row in the workspace
inline constexpr int kMaxExperts = 384;
inline constexpr int kMaxChunk = 8;  // phase-2 row tiles per dynamic chunk (one expert), at most

__host__ __device__ constexpr int block_bytes(int groups) { return groups * 1024 + (groups + 3) / 4 * 256; }

// KB is the number of k32 groups per batch of RS-wgmma in flight in mma_block (two batches in flight: 2 * KB * NT / 2
// partial floats and 2 * KB * 4 A registers per thread). The batch only changes how far the MMAs run ahead of the
// promotion; partials are fresh per group and promoted in group order, so the result does not depend on KB. With
// three consumer warpgroups (152 registers each) KB = 8 does not fit and ptxas serializes every wgmma (C7512).
// FORM selects the shape of the gather path:
// 0 virtual experts listed in a shared-memory table of kMaxV entries (capacity bounded by the table), x of a
// gathered block in the ring slot next to its weights.
// 1 large groups (NT >= 16): the virtual expert of an index is found by a search over the prefix sums of the
// chunk counts in active-list order, so the capacity is bounded only by the workspace (sized from the Graph
// capacity). The B tiles (phase-1 x windows, then phase-2 h chunks) have their own 2-deep ring in the worker's
// h buffers, filled by a second producer warp per worker; the weight ring holds weights only and a slot is
// freed as soon as the worker copied its words to registers, so up to RING weight blocks per worker stay in
// flight while the worker computes. The gathers write whole 512-byte core-matrix runs per warp instruction
// (conflict-free) and read each scale row once per column. Requires WGS <= 2 (two producer warps per worker).
template <int D_, int NT_, int W1_, int RING_, int WGS_, bool GATHER_ = false, int KB_ = 0, int FORM_ = 0>
struct Cfg {
    static constexpr bool GATHER = GATHER_;
    static constexpr int FORM = FORM_;
    static constexpr bool LG = FORM_ == 1;
    static constexpr int D = D_;            // rank-local intermediate width (576 TP4, 288 TP8)
    static constexpr int NT = NT_;          // MMA N (resident tokens)
    static constexpr int W1 = W1_;          // k32 groups per w13 block
    static constexpr int RING = RING_;      // ring slots per worker
    static constexpr int WGS = WGS_;        // consumer warpgroups (workers) per CTA
    static constexpr int KB = KB_ ? KB_ : (NT_ <= 8 ? 8 : 4);
    static constexpr int kThreads = 128 * (WGS + 1);
    static constexpr int TILES = 2 * D / 64;  // w13 tiles per expert (gate/up interleaved, 32 channels each)
    static constexpr int WIN = kHiddenGroups / W1;
    static constexpr int G2 = D / 32;         // k32 groups of the w2 slice
    static constexpr int B13 = block_bytes(W1);
    static constexpr int B2 = block_bytes(G2);
    static constexpr int NA = NT / 2;         // accumulator floats per thread
    static constexpr int kHTile = G2 * NT * 32;          // h B operand bytes
    static constexpr int kB13r = (B13 + 127) / 128 * 128;
    static constexpr int kGx = W1 * NT * 32;                 // gather: x B tile of one window
    static constexpr int kGxs = W1 * NT * 4;                 // gather: its scale table [W1][NT]
    static constexpr int kHBufH = kHTile + G2 * NT * 4;      // h B tile + float scales [G2][NT]
    // h B tile + scales + chunk header (16 bytes at the end); LG: also holds a phase-1 x tile and its scales.
    static constexpr int kHBuf = LG ? ((kHBufH > kGx + kGxs ? kHBufH : kGx + kGxs) + 16 + 127) / 128 * 128 : kHBufH + 16;
    static constexpr int kStageW13 = GATHER ? (LG ? kB13r : kB13r + kGx + kGxs) : B13;
    static constexpr int kStageBytes = ((kStageW13 > B2 ? kStageW13 : B2) + 127) / 128 * 128;
    static constexpr int kXBytes = GATHER ? 16 : kHiddenGroups * NT * 32;  // resident x, B layout
    static constexpr int kXsBytes = GATHER ? 16 : NT * kHiddenGroups;
    static constexpr int kXsf = GATHER ? 4 : kHiddenGroups * NT;
    // Virtual experts: active experts (resident) or chunks of <= NT routed rows (gather). LG keeps no table: the
    // shared-memory area holds the int prefix sums of the active list instead.
    static constexpr int kMaxV = GATHER ? 1024 : kMaxExperts;
    static constexpr int kVinfoSmem = LG ? kMaxExperts / 2 : kMaxV;
    static constexpr int kFullArrivals = GATHER && !LG ? 65 : 1;  // bulk tx + 32 cp.async + 32 after the scale table
    static constexpr int kTokPerLane = (NT + 31) / 32;     // gather: token rows a producer lane holds
    // Register split (setmaxnreg): producer warpgroup / each consumer warpgroup, 512 per thread slot in total. The
    // large-group producer keeps more addresses in flight than 40 registers allow; ptxas drops a setmaxnreg.dec
    // it cannot honour, so the split must cover the producer code.
    static constexpr int kProdRegs = LG ? 56 : 40;
    static constexpr int kConsRegs = LG ? (WGS == 1 ? 248 : (WGS == 2 ? 224 : 152)) : (WGS == 2 ? 232 : 152);
    static_assert(kProdRegs + WGS * kConsRegs <= 512, "register split exceeds the CTA pool");
    static_assert(kHiddenGroups % W1 == 0, "window must divide K");
    static_assert(W1 % 2 == 0, "w13 windows hold whole group pairs");
    static_assert(WGS >= 1 && WGS <= 3, "producer warps 0..WGS-1 stream, warp 3 gathers h");
    static_assert(WIN <= 32, "per-worker window bitmask");
    static_assert(!LG || (GATHER && WGS <= 2 && NT % 16 == 0 && NT <= 64 && W1 == 16), "large-group form");
    static constexpr std::size_t kExpertW13 = static_cast<std::size_t>(TILES) * WIN * B13;
    static constexpr std::size_t kExpertW2 = static_cast<std::size_t>(kRowTiles) * B2;
    // Upper bound of the virtual experts of any routing at this capacity (LG workspace sizing; FORM 0: kMaxV).
    static constexpr long long max_virtual(int capacity, int top_k) {
        return LG ? (top_k == 6 ? 384 : 128) + static_cast<long long>(capacity) * top_k / NT : kMaxV;
    }
};

struct Params {
    const std::uint8_t* x_fp8 = nullptr;
    const std::uint8_t* x_scale = nullptr;
    int rows = 0;
    int top_k = 6;
    int experts = 384;
    const std::int32_t* expert_count = nullptr;
    const std::int32_t* expert_offset = nullptr;
    const std::int32_t* sorted_slot = nullptr;
    const std::int32_t* active_experts = nullptr;
    const std::int32_t* num_active = nullptr;
    const float* topk_weight = nullptr;
    const std::uint8_t* w13 = nullptr;  // [E][TILES][WIN] blocks
    const std::uint8_t* w2 = nullptr;   // [E][80] blocks
    float* slots = nullptr;             // [cap * k][5120]
    std::uint8_t* h_fp8 = nullptr;      // [cap * k][D], sorted-slot order
    std::uint8_t* h_scale = nullptr;    // [cap * k][kHsStride]
    float* part = nullptr;              // [workers][128 * NA] split-tile partials (one per worker)
    int* tile_cnt = nullptr;            // [max virtual experts * TILES]
    int* ready = nullptr;               // [max virtual experts] per virtual expert
    int* workers_done = nullptr;        // [1]
    int* p2_next = nullptr;             // [1] next phase-2 chunk
    int* rt_done = nullptr;             // [80] per-row-tile arrival counter for fused combine (zero-once, self-reset)
    const std::int32_t* topk_idx = nullptr;  // [rows, top_k] for fused combine
    const void* shared_out = nullptr;   // optional [rows, 5120] BF16 or FP32
    void* combined_out = nullptr;       // optional [rows, 5120] BF16 or FP32 (non-null enables fused combine)
    int combine_flags = 0;              // bit 0: has_shared, bit 1: shared_is_fp32, bit 2: out_is_fp32
    unsigned long long* span = nullptr; // optional {min start, max end} (globaltimer)
    unsigned long long* trace = nullptr; // optional [grid * WGS][kTrCount] globaltimer marks per worker
    int x_before_wait = 1;              // load resident x before griddepcontrol.wait
    int probe = 0;                      // attribution probes: 1 = consumers skip the MMA work, 2 = no phase 2
    const std::uint32_t* row_count = nullptr;  // immutable C8 descriptor

    __device__ __forceinline__ int live_rows() const {
        return row_count ? static_cast<int>(*row_count) : rows;
    }
};

// Trace marks per worker (start / routing on the CTA's first worker slot).
enum : int { kTrStart = 0, kTrRouting, kTrFirstFull, kTrP1Last, kTrP1Done, kTrP2First, kTrEnd, kTrX, kTrCount = 8 };

template <class C>
struct Smem {
    alignas(1024) std::uint8_t ring[C::WGS][C::RING][C::kStageBytes];
    alignas(128) std::uint8_t x[C::kXBytes];
    alignas(128) std::uint8_t hbuf[C::WGS][2][C::kHBuf];
    alignas(16) std::uint8_t xs[C::kXsBytes];
    alignas(16) float xsf[C::WGS][C::kXsf];  // resident: 2^(e - 121) per (group, column), per worker
    int colpos[C::WGS][C::NT];  // h row (sorted position) of a resident column, -1 if the token skips the expert
    float colw[C::WGS][C::NT];  // routing weight of that column
    float amax[C::WGS][4][C::NT];
    int bcast[4];
    int done_old[C::WGS];
    int2 vinfo[C::kVinfoSmem];  // {expert | rows << 16, first sorted position}; LG: int prefix sums
    int act[kMaxExperts];   // routing tables staged for the virtual-expert build
    int cnt[kMaxExperts];
    int offs[kMaxExperts];
    std::uint64_t full[C::WGS][C::RING];
    std::uint64_t empty[C::WGS][C::RING];
    std::uint64_t hfull[C::WGS][2];
    std::uint64_t hfree[C::WGS][2];
    std::uint64_t xbar[C::WIN];
    std::uint64_t rbar;
};

// Large-group form only, placed after Smem<C> so the other forms keep their layout: phase-2 chunk ids from worker
// k's B-tile warp (lane 0 writes and arrives on cfull) to its weight warp (all 32 lanes read, then arrive on cempty).
struct LgExtra {
    std::uint64_t cfull[2][2];
    std::uint64_t cempty[2][2];
    int cid[2][2];
};
template <class C>
__device__ __forceinline__ LgExtra& lg_extra(std::uint8_t* smem) {
    return *reinterpret_cast<LgExtra*>(smem + sizeof(Smem<C>));
}

// Partition of `units` over `workers`: [lo(w), lo(w + 1)).
__device__ __forceinline__ int part_lo(int units, int grid, int c) {
    return static_cast<int>((static_cast<long long>(units) * c) / grid);
}
// Worker whose range holds unit u.
__device__ __forceinline__ int part_owner(int units, int grid, int u) {
    return static_cast<int>(((static_cast<long long>(u) + 1) * grid - 1) / units);
}

__device__ __forceinline__ void cp_async16(std::uint32_t dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async16z(std::uint32_t dst, const void* src, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_all;" ::: "memory"); }
__device__ __forceinline__ void red_release_add(int* p, int v) {
    asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }

// Canonical ascending-expert-id order packing (up to K=6) for deterministic fused combine.
__device__ __forceinline__ std::uint32_t fp4_row_order_word(const std::int32_t* idx, int K) {
    int key[6];
    int order[6];
#pragma unroll
    for (int j = 0; j < 6; ++j) {
        key[j] = (j < K) ? __ldcg(idx + j) : 0x7fffffff;
        order[j] = j;
    }
#pragma unroll
    for (int pass = 0; pass < 6; ++pass) {
#pragma unroll
        for (int i = pass & 1; i + 1 < 6; i += 2) {
            if (key[i] > key[i + 1]) {
                const int tk = key[i];
                key[i] = key[i + 1];
                key[i + 1] = tk;
                const int to = order[i];
                order[i] = order[i + 1];
                order[i + 1] = to;
            }
        }
    }
    std::uint32_t word = 0u;
#pragma unroll
    for (int i = 0; i < 6; ++i) {
        word |= static_cast<std::uint32_t>(order[i]) << (4 * i);
    }
    return word;
}

// Cooperative grid-wide canonical ascending-expert-id combine (+ optional shared_out) executed after all
// workers reach the end-of-kernel grid barrier. Marked __noinline__ so combine registers NEVER inflate
// Phase 1 / Phase 2 WGMMA register pressure in experts_fp4_mid_t_kernel / experts_fp4_low_lat_kernel!
static __device__ __noinline__ void fp4_grid_fused_combine(
    const Params& p,
    int rows,
    int wk,
    int workers,
    int t,
    const std::uint32_t* row_orders = nullptr) {
    const int warp = t >> 5;
    const int lane = t & 31;
    const int warp_global = wk * 4 + warp;
    const int total_warps = workers * 4;
    const int total_tasks = rows * 40;
    const int K = p.top_k;
    const bool has_shared = (p.combine_flags & 1) != 0;
    const bool shared_f32 = (p.combine_flags & 2) != 0;
    const bool out_f32 = (p.combine_flags & 4) != 0;
    const bool stream_store = (rows >= 128);

    for (int task = warp_global; task < total_tasks; task += total_warps) {
        const int r = task / 40;
        const int blk = task - r * 40;
        const int dim = blk * 128 + lane * 4;

        std::uint32_t order = 0u;
        if (row_orders != nullptr) {
            order = row_orders[r];
        } else {
            if (lane == 0) {
                order = fp4_row_order_word(p.topk_idx + static_cast<std::size_t>(r) * K, K);
            }
            order = __shfl_sync(0xffffffffu, order, 0);
        }

        float4 part[6];
        if (K == 6) {
#pragma unroll
            for (int i = 0; i < 6; ++i) {
                const int j = static_cast<int>((order >> (4 * i)) & 0xfu);
                const float* src = p.slots + (static_cast<std::size_t>(r) * 6 + j) * kHidden + dim;
                asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
                             : "=f"(part[i].x), "=f"(part[i].y), "=f"(part[i].z), "=f"(part[i].w)
                             : "l"(src) : "memory");
            }
        } else {
#pragma unroll
            for (int i = 0; i < 3; ++i) {
                const int j = static_cast<int>((order >> (4 * i)) & 0xfu);
                const float* src = p.slots + (static_cast<std::size_t>(r) * 3 + j) * kHidden + dim;
                asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
                             : "=f"(part[i].x), "=f"(part[i].y), "=f"(part[i].z), "=f"(part[i].w)
                             : "l"(src) : "memory");
            }
        }

        float4 sh = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (has_shared) {
            if (shared_f32) {
                const float* sptr =
                    static_cast<const float*>(p.shared_out) + static_cast<std::size_t>(r) * kHidden + dim;
                asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
                             : "=f"(sh.x), "=f"(sh.y), "=f"(sh.z), "=f"(sh.w)
                             : "l"(sptr) : "memory");
            } else {
                const __nv_bfloat16* sptr =
                    static_cast<const __nv_bfloat16*>(p.shared_out) + static_cast<std::size_t>(r) * kHidden + dim;
                uint2 raw;
                asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];"
                             : "=r"(raw.x), "=r"(raw.y) : "l"(sptr) : "memory");
                sh = make_float4(
                    __uint_as_float(raw.x << 16),
                    __uint_as_float(raw.x & 0xffff0000u),
                    __uint_as_float(raw.y << 16),
                    __uint_as_float(raw.y & 0xffff0000u));
            }
        }

        float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (K == 6) {
#pragma unroll
            for (int i = 0; i < 6; ++i) {
                sum.x = __fadd_rn(sum.x, part[i].x);
                sum.y = __fadd_rn(sum.y, part[i].y);
                sum.z = __fadd_rn(sum.z, part[i].z);
                sum.w = __fadd_rn(sum.w, part[i].w);
            }
        } else {
#pragma unroll
            for (int i = 0; i < 3; ++i) {
                sum.x = __fadd_rn(sum.x, part[i].x);
                sum.y = __fadd_rn(sum.y, part[i].y);
                sum.z = __fadd_rn(sum.z, part[i].z);
                sum.w = __fadd_rn(sum.w, part[i].w);
            }
        }
        if (has_shared) {
            sum.x = __fadd_rn(sum.x, sh.x);
            sum.y = __fadd_rn(sum.y, sh.y);
            sum.z = __fadd_rn(sum.z, sh.z);
            sum.w = __fadd_rn(sum.w, sh.w);
        }

        if (out_f32) {
            float* dst = static_cast<float*>(p.combined_out) + static_cast<std::size_t>(r) * kHidden + dim;
            if (stream_store) {
                asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                             :: "l"(dst), "f"(sum.x), "f"(sum.y), "f"(sum.z), "f"(sum.w) : "memory");
            } else {
                *reinterpret_cast<float4*>(dst) = sum;
            }
        } else {
            __nv_bfloat16* dst =
                static_cast<__nv_bfloat16*>(p.combined_out) + static_cast<std::size_t>(r) * kHidden + dim;
            const __nv_bfloat162 lo = __floats2bfloat162_rn(sum.x, sum.y);
            const __nv_bfloat162 hi = __floats2bfloat162_rn(sum.z, sum.w);
            const std::uint32_t u0 = *reinterpret_cast<const std::uint32_t*>(&lo);
            const std::uint32_t u1 = *reinterpret_cast<const std::uint32_t*>(&hi);
            if (stream_store) {
                asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};"
                             :: "l"(dst), "r"(u0), "r"(u1) : "memory");
            } else {
                *reinterpret_cast<uint2*>(dst) = make_uint2(u0, u1);
            }
        }
    }
}

// B operand byte offset of (column, k byte kb) inside a group-major tile of NT columns.
template <int NT>
__device__ __forceinline__ int b_off(int col, int kb) {
    return (kb / 32) * NT * 32 + (col / 8) * 256 + ((kb % 32) / 16) * 128 + (col % 8) * 16 + (kb % 16);
}

template <class C>
__device__ __forceinline__ wgm::SharedDescriptor bdesc(const std::uint8_t* tile, int g) {
    return wgm::make_shared_descriptor(tile + g * C::NT * 32, 128, 256, wgm::Swizzle::none);
}

// One weight block of G groups against B (groups g_b0.. of the B tile). The thread's A words and E8M0 bytes are
// copied to registers first and `release()` is called, then B1 decode, RS-wgmma per group into fresh partials and
// promotion with w scale * activation scale. `xsf` is the activation scale table of the B tile, [group][NT] floats
// holding 2^(e - 121) (the 2^6 of the B1 weight placement folded in), so the weight scale is the bare 2^(ew - 127).
// Returns after all MMAs retired.
template <class C, int G, int Probe = 0, class Release>
__device__ __forceinline__ void mma_block(const std::uint8_t* blk, const std::uint8_t* btile, int g_b0, int t,
                                          float (&acc)[C::NA], Release&& release, const float* xsf) {
    constexpr int NT = C::NT, NA = C::NA;
    constexpr int KB = C::KB;
    constexpr int NBT = (G + KB - 1) / KB;
    constexpr int NP = G / 2, NM = (G + 3) / 4;
    uint4 wv[NP];
    uint2 wt = make_uint2(0, 0);
    uint2 mv[NM];
#pragma unroll
    for (int i = 0; i < NP; ++i) wv[i] = *reinterpret_cast<const uint4*>(blk + i * 2048 + t * 16);
    if constexpr (G % 2) wt = *reinterpret_cast<const uint2*>(blk + NP * 2048 + t * 8);
#pragma unroll
    for (int i = 0; i < NM; ++i) mv[i] = *reinterpret_cast<const uint2*>(blk + G * 1024 + w4::meta_index(0, 4 * i, G, t, 0));
    release();
    if constexpr (Probe & 8) {  // attribution: block loads only
        std::uint32_t x = 0;
#pragma unroll
        for (int i = 0; i < NP; ++i) x ^= wv[i].x ^ wv[i].y ^ wv[i].z ^ wv[i].w;
#pragma unroll
        for (int i = 0; i < NM; ++i) x ^= mv[i].x ^ mv[i].y;
        acc[0] += __uint_as_float(x & 0x3fffffu);
        return;
    }
    auto word = [&](int g, int h) -> std::uint32_t {
        if (g < 2 * NP) {
            const uint4 v = wv[g / 2];
            return (g & 1) ? (h ? v.w : v.z) : (h ? v.y : v.x);
        }
        return h ? wt.y : wt.x;
    };
    const wgm::SharedDescriptor d0 = bdesc<C>(btile, 0);
    const int quad = t % 4;
    float part[2][KB][NA];
#pragma unroll
    for (int x = 0; x < 2; ++x)
#pragma unroll
        for (int j = 0; j < KB; ++j)
#pragma unroll
            for (int i = 0; i < NA; ++i) part[x][j][i] = 0.0f;
    std::uint32_t a[2][KB][4];
#pragma unroll
    for (int bt = 0; bt <= NBT; ++bt) {
        if (bt < NBT) {
            const int cb = bt & 1;
#pragma unroll
            for (int j = 0; j < KB; ++j) {
                const int g = bt * KB + j;
                if (g < G) {
                    const uint2 dl = w4::decode_b1(word(g, 0));
                    const uint2 dh = w4::decode_b1(word(g, 1));
                    a[cb][j][0] = dl.x;
                    a[cb][j][1] = dh.x;
                    a[cb][j][2] = dl.y;
                    a[cb][j][3] = dh.y;
                }
            }
            fp4_common::wgmma_fence();
#pragma unroll
            for (int j = 0; j < KB; ++j) {
                const int g = bt * KB + j;
                if (g < G) {
                    wgm::SharedDescriptor d = d0;
                    d.bits += static_cast<std::uint64_t>((g_b0 + g) * (NT * 32 / 16));
                    w4::MmaRs<NT>::e4m3(a[cb][j], d, part[cb][j], 0);
                }
            }
            fp4_common::wgmma_commit();
        }
        if (bt > 0) {
            if (bt < NBT)
                fp4_common::wgmma_wait<1>();
            else
                fp4_common::wgmma_wait<0>();
            const int pb = (bt - 1) & 1;
#pragma unroll
            for (int j = 0; j < KB; ++j) {
                const int g = (bt - 1) * KB + j;
                if (g >= G) continue;
                fp4_common::fence_regs(part[pb][j]);
#pragma unroll
                for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a[pb][j][r]);
                if constexpr (Probe & 4) {  // attribution: no promotion
#pragma unroll
                    for (int i = 0; i < NA; ++i) acc[i] += part[pb][j][i];
                    continue;
                }
                // E8M0 byte of row lo / hi moved to bits 24..31 and shifted into the FP32 exponent field.
                const std::uint32_t mw = (g & 3) < 2 ? mv[g / 4].x : mv[g / 4].y;
                const std::uint32_t b0 = 2 * (g & 1);
                const float ws[2] = {__uint_as_float(w4::prmt(mw, 0u, 0x0444u | (b0 << 12)) >> 1),
                                     __uint_as_float(w4::prmt(mw, 0u, 0x0444u | ((b0 + 1) << 12)) >> 1)};
                float xsv[NT / 4];
                const float* xr = xsf + (g_b0 + g) * NT + 2 * quad;
#pragma unroll
                for (int c = 0; c < NT / 8; ++c) {
                    const float2 v = *reinterpret_cast<const float2*>(xr + 8 * c);
                    xsv[2 * c] = v.x;
                    xsv[2 * c + 1] = v.y;
                }
                w4::promote_b1<NT>(acc, part[pb][j], ws, xsv);
            }
        }
    }
}

template <class C, int Probe = 0, bool FusedCombine = false>
__global__ void __launch_bounds__(C::kThreads, 1) experts_fp4_mid_t_kernel(const __grid_constant__ Params p) {
    constexpr int NT = C::NT, NA = C::NA, RD = C::RING, TILES = C::TILES, WIN = C::WIN, G2 = C::G2, WGS = C::WGS;
    extern __shared__ __align__(1024) std::uint8_t smem_raw[];
    Smem<C>& sm = *reinterpret_cast<Smem<C>*>(smem_raw);
    const int tid = threadIdx.x;
    const int cta = blockIdx.x;
    const int workers = gridDim.x * WGS;
    DEEPSEEK_V41_TL_MARK(kExperts, kEntry);

    if (p.span && tid == 0) atomicMin(p.span, fp4_common::global_ns());
    auto mark = [&](int k) {
        if (p.trace) p.trace[(cta * WGS + (tid >= 128 ? tid / 128 - 1 : 0)) * kTrCount + k] = fp4_common::global_ns();
    };
    if (tid == 0) {
        mark(kTrStart);
        for (int k = 0; k < WGS; ++k) {
            for (int s = 0; s < RD; ++s) {
                fp4_common::mbar_init(&sm.full[k][s], C::kFullArrivals);
                fp4_common::mbar_init(&sm.empty[k][s], 128);  // every thread of the worker (branch-free arrive, C7519)
            }
            for (int b = 0; b < 2; ++b) {
                fp4_common::mbar_init(&sm.hfull[k][b], 64);  // 32 cp.async arrivals + 32 after the scale table
                fp4_common::mbar_init(&sm.hfree[k][b], 128);
            }
        }
        for (int w = 0; w < WIN; ++w) fp4_common::mbar_init(&sm.xbar[w], 128 * WGS);
        if constexpr (C::LG) {
            LgExtra& lx = lg_extra<C>(smem_raw);
            for (int k = 0; k < WGS; ++k)
                for (int m = 0; m < 2; ++m) {
                    fp4_common::mbar_init(&lx.cfull[k][m], 1);
                    fp4_common::mbar_init(&lx.cempty[k][m], 32);
                }
        }
        fp4_common::mbar_init(&sm.rbar, 32);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    // Resident x: 160 groups x NT columns in the B layout (rows >= T zero-filled) and the UE8M0 bytes [NT][160],
    // one barrier per K window. Each CTA starts at a different window so the CTAs do not request the same lines
    // of x at once.
    const int resident_rows = C::GATHER ? 0 : p.live_rows();
    auto load_x = [&]() {
        if (C::GATHER || tid < 128 || resident_rows == 0) return;
        constexpr int kChunks = C::W1 * 2;  // 16-byte chunks of one row per window
        for (int k = 0; k < WIN; ++k) {
            const int w = (cta + k) % WIN;
            for (int i = tid - 128; i < NT * kChunks + NT; i += 128 * WGS) {
                if (i < NT * kChunks) {
                    const int col = i / kChunks, kb = (w * kChunks + i % kChunks) * 16;
                    cp_async16z(smem_u32(sm.x + b_off<NT>(col, kb)), p.x_fp8 + static_cast<std::size_t>(col < resident_rows ? col : 0) * kHidden + kb,
                                col < resident_rows);
                } else {
                    const int col = i - NT * kChunks;
                    cp_async16z(smem_u32(sm.xs + col * kHiddenGroups + w * C::W1),
                                p.x_scale + static_cast<std::size_t>(col < resident_rows ? col : 0) * kHiddenGroups + w * C::W1, col < resident_rows);
                }
            }
            asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(smem_u32(&sm.xbar[w])) : "memory");
        }
    };
    if (p.x_before_wait) load_x();
    fp4_common::pdl_wait();
    DEEPSEEK_V41_TL_MARK(kExperts, kWaited);
    DEEPSEEK_V41_TL_MARK(kExperts, kTriggered);
    fp4_common::pdl_trigger();

    // Every CTA skips the counters for an empty step. Nonempty steps keep all workers in the exit election.
    const int rows = C::GATHER ? p.live_rows() : resident_rows;
    if (rows == 0) return;
    if (!p.x_before_wait) load_x();

    // Routing: the count, the active list and every expert's count and offset in one round of independent
    // loads (counts and offsets are indexed by expert id, so they do not wait for the list), then the virtual
    // experts by a warp prefix sum in active-list order.
    if (tid < 32) {
        const int na = *p.num_active;
        for (int i = tid; i < p.experts; i += 32) {
            sm.act[i] = p.active_experts[i];
            sm.cnt[i] = p.expert_count[i];
            sm.offs[i] = p.expert_offset[i];
        }
        __syncwarp();
        int base = 0;
        for (int i0 = 0; i0 < na; i0 += 32) {
            const int i = i0 + tid;
            int e = 0, n = 0, off = 0, nv = 0;
            if (i < na) {
                e = sm.act[i];
                n = sm.cnt[e];
                off = sm.offs[e];
                nv = C::GATHER ? (n + NT - 1) / NT : 1;
            }
            int incl = nv;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const int o = __shfl_up_sync(0xffffffffu, incl, d);
                if (tid >= d) incl += o;
            }
            if constexpr (C::LG) {
                if (i < na) reinterpret_cast<int*>(sm.vinfo)[i] = base + incl;
            } else {
                for (int c = 0; c < nv; ++c) {
                    const int rows = C::GATHER ? min(NT, n - c * NT) : n;
                    const int idx = base + incl - nv + c;
                    if (idx < C::kMaxV) sm.vinfo[idx] = make_int2(e | (rows << 16), off + c * NT);
                }
            }
            base += __shfl_sync(0xffffffffu, incl, 31);
        }
        if (tid == 0) {
            if constexpr (C::LG) {
                sm.bcast[2] = base;
                sm.bcast[3] = na;
            } else
                sm.bcast[2] = min(base, C::kMaxV);
            mark(kTrRouting);
        }
        __syncwarp();
        fp4_common::mbar_arrive(&sm.rbar);  // every lane releases its own table entries
    }
    if (tid >= 32) fp4_common::mbar_wait(&sm.rbar, 0);
    const int A = sm.bcast[2];  // virtual experts
    // LG: virtual expert v is chunk c of active expert i, the first i whose inclusive chunk prefix exceeds v.
    auto vfind = [&](int v) -> int2 {
        const int* pre = reinterpret_cast<const int*>(sm.vinfo);
        int lo = 0, hi = sm.bcast[3] - 1;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (pre[mid] > v) hi = mid;
            else lo = mid + 1;
        }
        const int c = v - (lo > 0 ? pre[lo - 1] : 0);
        const int e = sm.act[lo];
        return make_int2(e | (min(NT, sm.cnt[e] - c * NT) << 16), sm.offs[e] + c * NT);
    };
    auto vinfo = [&](int v) -> int2 {
        if constexpr (C::LG) return vfind(v);
        else return sm.vinfo[v];
    };
    auto vexp = [&](int v) { return vinfo(v).x & 0xffff; };
    auto vrows = [&](int v) { return vinfo(v).x >> 16; };
    auto vpos = [&](int v) { return vinfo(v).y; };
    const int U13 = A * TILES * WIN;
    // Phase-2 chunk: amortize h-gather across row tiles (kCkDiv=2 for TP8, 4 for TP4).
    constexpr int kCkDiv = (C::D <= 288) ? 2 : 4;
    const int ck = max(1, min(kMaxChunk, (A * kRowTiles) / (workers * kCkDiv)));
    const int cpe = (kRowTiles + ck - 1) / ck;  // chunks per virtual expert
    auto range13 = [&](int wk, int& lo, int& hi) {
        lo = part_lo(U13, workers, wk);
        hi = part_lo(U13, workers, wk + 1);
    };

    // Warp-uniform warpgroup index (broadcast so the compiler sees a uniform branch around the wgmma code).
    const int wg = __shfl_sync(0xffffffffu, tid / 128, 0);
    if (wg == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(C::kProdRegs) : "memory");
        if constexpr (C::LG) {
            // Large-group form: per worker k, producer warp k streams the weight blocks (both phases) and producer
            // warp WGS + k fills the worker's B tiles (phase-1 x windows, then phase-2 h chunks) in the 2-deep ring
            // of h buffers and hands the phase-2 chunk ids to warp k through a 2-entry mailbox.
            const int warp = tid / 32, lane = tid & 31;
            LgExtra& lx = lg_extra<C>(smem_raw);
            const int chunks = (p.probe & 2) ? 0 : A * cpe;
            if (warp < WGS) {
                const int wk = cta * WGS + warp;
                int lo, hi;
                range13(wk, lo, hi);
                int j = 0, gv = -1, ge = 0;
                bool ge_evict = true;
                const std::uint64_t evict = fp4_common::policy_evict_first();
                auto issue = [&](const std::uint8_t* src, int bytes, bool evict_w) {
                    const int s = j % RD;
                    if (j >= RD) fp4_common::mbar_wait(&sm.empty[warp][s], ((j / RD) - 1) & 1);
                    if (lane == 0) {
                        fp4_common::mbar_arrive_tx(&sm.full[warp][s], bytes);
                        if (evict_w)
                            fp4_common::bulk_g2s(sm.ring[warp][s], src, bytes, &sm.full[warp][s], evict);
                        else
                            fp4_common::bulk_g2s_plain(sm.ring[warp][s], src, bytes, &sm.full[warp][s]);
                    }
                    __syncwarp();
                    ++j;
                };
                for (int u = lo; u < hi; ++u) {
                    const int v = u / (TILES * WIN);
                    if (v != gv) {
                        gv = v;
                        ge = vexp(v);
                        ge_evict = (sm.cnt[ge] <= NT);
                    }
                    issue(p.w13 + (static_cast<std::size_t>(ge) * TILES * WIN + (u % (TILES * WIN))) * C::B13, C::B13, ge_evict);
                }
                for (int q = 0;; ++q) {
                    const int m = q & 1;
                    fp4_common::mbar_wait(&lx.cfull[warp][m], (q >> 1) & 1);
                    const int cid = lx.cid[warp][m];
                    fp4_common::mbar_arrive(&lx.cempty[warp][m]);  // every lane after its own read
                    if (cid < 0) break;
                    const int vv = cid / cpe, rt0 = (cid % cpe) * ck, nrt = min(ck, kRowTiles - rt0);
                    const int e = vexp(vv);
                    const bool e_evict = (sm.cnt[e] <= NT);
                    for (int r = 0; r < nrt; ++r) issue(p.w2 + (static_cast<std::size_t>(e) * kRowTiles + rt0 + r) * C::B2, C::B2, e_evict);
                }
            } else if (warp < 2 * WGS) {
                const int k = warp - WGS;
                const int wk = cta * WGS + k;
                int lo, hi;
                range13(wk, lo, hi);
                // Lane l holds the token rows of chunk columns l, l + 32, ...; for a 16-column group it copies 16
                // bytes (column cg + lc, k half hk) of every k32 group, so a warp instruction fills one contiguous
                // 512-byte run of the B layout.
                const int lc = (lane & 7) + ((lane >> 4) << 3), hk = (lane >> 3) & 1;
                int kb = 0;  // B tile sequence: phase-1 units, then phase-2 chunks
                auto take = [&]() -> std::uint8_t* {
                    const int b = kb & 1;
                    if (kb >= 2) fp4_common::mbar_wait(&sm.hfree[k][b], ((kb >> 1) - 1) & 1);
                    return sm.hbuf[k][b];
                };
                auto publish = [&]() {
                    __syncwarp();
                    fp4_common::mbar_arrive(&sm.hfull[k][kb & 1]);
                    ++kb;
                };
                int gv = -1, grows = 0;
                int toks[C::kTokPerLane];
                for (int u = lo; u < hi; ++u) {
                    const int v = u / (TILES * WIN);
                    if (v != gv) {
                        gv = v;
                        const int2 vi = vfind(v);
                        grows = vi.x >> 16;
#pragma unroll
                        for (int i = 0; i < C::kTokPerLane; ++i) {
                            const int c = lane + 32 * i;
                            toks[i] = c < grows ? p.sorted_slot[vi.y + c] / p.top_k : 0;
                        }
                    }
                    std::uint8_t* gx = take();
                    float* gxs = reinterpret_cast<float*>(gx + C::kGx);
                    const int w = u % WIN;
                    for (int cg = 0; cg < grows; cg += 16) {
                        const int col = cg + lc;
                        int tk = toks[0];
#pragma unroll
                        for (int i = 1; i < C::kTokPerLane; ++i) tk = (cg >> 5) == i ? toks[i] : tk;
                        const int tr = __shfl_sync(0xffffffffu, tk, col & 31);
                        if (col < grows) {
                            const std::uint8_t* src = p.x_fp8 + static_cast<std::size_t>(tr) * kHidden + w * C::W1 * 32 + hk * 16;
#pragma unroll 4
                            for (int g = 0; g < C::W1; ++g) cp_async16(smem_u32(gx + b_off<NT>(col, g * 32 + hk * 16)), src + g * 32);
                        }
                    }
                    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(smem_u32(&sm.hfull[k][kb & 1])) : "memory");
#pragma unroll
                    for (int i = 0; i < C::kTokPerLane; ++i) {
                        const int c = lane + 32 * i;
                        if (c >= NT) break;
                        std::uint32_t sc[C::W1 / 4] = {};
                        if (c < grows) {
                            const auto* row = reinterpret_cast<const std::uint32_t*>(p.x_scale + static_cast<std::size_t>(toks[i]) * kHiddenGroups + w * C::W1);
#pragma unroll
                            for (int q4 = 0; q4 < C::W1 / 4; ++q4) sc[q4] = row[q4];
                        }
#pragma unroll
                        for (int g = 0; g < C::W1; ++g) {
                            const std::uint32_t bb = (sc[g / 4] >> (8 * (g % 4))) & 0xffu;
                            gxs[g * NT + c] = c < grows ? __uint_as_float((bb + 6) << 23) : 0.0f;
                        }
                    }
                    publish();
                }
                for (int q = 0;; ++q) {
                    const int m = q & 1;
                    int cid = 0;
                    if (lane == 0) cid = atomicAdd(p.p2_next, 1);
                    cid = __shfl_sync(0xffffffffu, cid, 0);
                    if (cid >= chunks) cid = -1;
                    if (q >= 2) fp4_common::mbar_wait(&lx.cempty[k][m], ((q >> 1) - 1) & 1);
                    if (lane == 0) {
                        lx.cid[k][m] = cid;
                        fp4_common::mbar_arrive(&lx.cfull[k][m]);
                    }
                    std::uint8_t* ht = take();
                    int* hdr = reinterpret_cast<int*>(ht + C::kHBuf - 16);
                    if (cid < 0) {
                        if (lane == 0) hdr[0] = -1;
                        asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(smem_u32(&sm.hfull[k][kb & 1])) : "memory");
                        publish();
                        break;
                    }
                    const int vv = cid / cpe;
                    while (fp4_common::ld_acquire(p.ready + vv) < TILES) {
                    }
                    const int off = vpos(vv), n = vrows(vv);
                    for (int cg = 0; cg < n; cg += 16) {
                        const int col = cg + lc;
                        if (col < n) {
                            const std::uint8_t* src = p.h_fp8 + static_cast<std::size_t>(off + col) * C::D + hk * 16;
#pragma unroll 3
                            for (int g = 0; g < G2; ++g) cp_async16(smem_u32(ht + b_off<NT>(col, g * 32 + hk * 16)), src + g * 32);
                        }
                    }
                    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(smem_u32(&sm.hfull[k][kb & 1])) : "memory");
                    float* hsf = reinterpret_cast<float*>(ht + C::kHTile);
#pragma unroll
                    for (int i = 0; i < C::kTokPerLane; ++i) {
                        const int c = lane + 32 * i;
                        if (c >= NT) break;
                        std::uint32_t sc[(G2 + 3) / 4] = {};
                        if (c < n) {
                            const auto* row = reinterpret_cast<const std::uint32_t*>(p.h_scale + static_cast<std::size_t>(off + c) * kHsStride);
#pragma unroll
                            for (int q4 = 0; q4 < (G2 + 3) / 4; ++q4) sc[q4] = row[q4];
                        }
#pragma unroll
                        for (int g = 0; g < G2; ++g) {
                            const std::uint32_t bb = (sc[g / 4] >> (8 * (g % 4))) & 0xffu;
                            hsf[g * NT + c] = c < n ? __uint_as_float((bb + 6) << 23) : 0.0f;
                        }
                    }
                    if (lane == 0) hdr[0] = cid;
                    publish();
                }
            }
            return;
        } else {
        const int warp = tid / 32, lane = tid & 31;
        if (warp < WGS) {
            // Weight stream of worker `warp`, both phases; never waits on other CTAs.
            const int wk = cta * WGS + warp;
            int lo, hi;
            range13(wk, lo, hi);
            const std::uint64_t evict = fp4_common::policy_evict_first();
            int j = 0;
            int gv = -1, tok = 0, grows = 0;  // gather: current virtual expert, this lane's token row
            for (int u = lo; u < hi; ++u, ++j) {
                const int s = j % RD;
                if (j >= RD) fp4_common::mbar_wait(&sm.empty[warp][s], ((j / RD) - 1) & 1);
                const int v = u / (TILES * WIN);
                if (lane == 0) {
                    const int e = vexp(v);
                    const bool use_evict = (sm.cnt[e] <= NT);
                    const std::uint8_t* src = p.w13 + (static_cast<std::size_t>(e) * TILES * WIN + (u % (TILES * WIN))) * C::B13;
                    fp4_common::mbar_arrive_tx(&sm.full[warp][s], C::B13);
                    if (use_evict)
                        fp4_common::bulk_g2s(sm.ring[warp][s], src, C::B13, &sm.full[warp][s], evict);
                    else
                        fp4_common::bulk_g2s_plain(sm.ring[warp][s], src, C::B13, &sm.full[warp][s]);
                }
                if constexpr (C::GATHER) {
                    if (v != gv) {
                        gv = v;
                        grows = vrows(v);
                        tok = lane < grows ? p.sorted_slot[vpos(v) + lane] / p.top_k : 0;
                    }
                    const int w = u % WIN;
                    std::uint8_t* gx = sm.ring[warp][s] + C::kB13r;
                    float* gxs = reinterpret_cast<float*>(gx + C::kGx);
                    // x rows of the chunk for this window: lane = 16-byte chunk of the 512-byte row slice.
                    static_assert(C::W1 * 32 / 16 == 32, "one 16-byte chunk per lane");
                    for (int r = 0; r < grows; ++r) {
                        const int tr = __shfl_sync(0xffffffffu, tok, r);
                        cp_async16(smem_u32(gx + b_off<NT>(r, lane * 16)), p.x_fp8 + static_cast<std::size_t>(tr) * kHidden + w * C::W1 * 32 + lane * 16);
                    }
                    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(smem_u32(&sm.full[warp][s])) : "memory");
                    for (int i = lane; i < C::W1 * NT; i += 32) {
                        const int g = i / NT, col = i % NT;
                        const int tr = __shfl_sync(0xffffffffu, tok, col);
                        gxs[i] = col < grows ? __uint_as_float(static_cast<std::uint32_t>(p.x_scale[static_cast<std::size_t>(tr) * kHiddenGroups + w * C::W1 + g] + 6) << 23)
                                             : 0.0f;
                    }
                    fp4_common::mbar_arrive(&sm.full[warp][s]);
                }
                __syncwarp();
            }
            // Phase 2: dynamic chunks. Up to RING of the chunk's weight blocks first (they do not depend on phase 1),
            // then its h, then the rest of its blocks. The consumer frees a slot of chunk q only after the chunk's
            // hfull, so a block that has to wait for a slot holding an earlier block of the same chunk can only
            // be issued after hfull is published.
            const int chunks = (p.probe & 2) ? 0 : A * cpe;
            auto issue_w2 = [&](int e, int rt) {
                const int s = j % RD;
                if (j >= RD) fp4_common::mbar_wait(&sm.empty[warp][s], ((j / RD) - 1) & 1);
                if (lane == 0) {
                    const bool use_evict = (sm.cnt[e] <= NT);
                    fp4_common::mbar_arrive_tx(&sm.full[warp][s], C::B2);
                    if (use_evict)
                        fp4_common::bulk_g2s(sm.ring[warp][s], p.w2 + (static_cast<std::size_t>(e) * kRowTiles + rt) * C::B2, C::B2,
                                         &sm.full[warp][s], evict);
                    else
                        fp4_common::bulk_g2s_plain(sm.ring[warp][s], p.w2 + (static_cast<std::size_t>(e) * kRowTiles + rt) * C::B2, C::B2,
                                               &sm.full[warp][s]);
                }
                if constexpr (C::GATHER) {
                    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(smem_u32(&sm.full[warp][s])) : "memory");
                    fp4_common::mbar_arrive(&sm.full[warp][s]);
                }
                __syncwarp();
                ++j;
            };
            for (int q = 0;; ++q) {
                int cid = 0;
                if (lane == 0) cid = atomicAdd(p.p2_next, 1);
                cid = __shfl_sync(0xffffffffu, cid, 0);
                const int b = q & 1;
                std::uint8_t* ht = sm.hbuf[warp][b];
                int* hdr = reinterpret_cast<int*>(ht + C::kHBuf - 16);
                if (cid >= chunks) {
                    if (q >= 2) fp4_common::mbar_wait(&sm.hfree[warp][b], ((q >> 1) - 1) & 1);
                    if (lane == 0) hdr[0] = -1;
                    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(smem_u32(&sm.hfull[warp][b])) : "memory");
                    __syncwarp();
                    fp4_common::mbar_arrive(&sm.hfull[warp][b]);
                    break;
                }
                const int vv = cid / cpe, rt0 = (cid % cpe) * ck, nrt = min(ck, kRowTiles - rt0);
                const int e = vexp(vv);
                const int pre = min(nrt, RD);
                for (int r = 0; r < pre; ++r) issue_w2(e, rt0 + r);
                if (q >= 2) fp4_common::mbar_wait(&sm.hfree[warp][b], ((q >> 1) - 1) & 1);
                while (fp4_common::ld_acquire(p.ready + vv) < TILES) {
                }
                const int off = vpos(vv), n = vrows(vv);
                constexpr int kHChunks = C::D / 16;
                for (int i = lane; i < n * kHChunks; i += 32) {
                    const int rr = i / kHChunks, c = i % kHChunks;
                    cp_async16(smem_u32(ht + b_off<NT>(rr, c * 16)), p.h_fp8 + static_cast<std::size_t>(off + rr) * C::D + c * 16);
                }
                asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(smem_u32(&sm.hfull[warp][b])) : "memory");
                float* hsf = reinterpret_cast<float*>(ht + C::kHTile);
                for (int i = lane; i < G2 * NT; i += 32) {
                    const int g = i / NT, col = i % NT;
                    hsf[i] = col < n ? __uint_as_float(static_cast<std::uint32_t>(p.h_scale[static_cast<std::size_t>(off + col) * kHsStride + g] + 6) << 23)
                                     : 0.0f;
                }
                if (lane == 0) hdr[0] = cid;
                __syncwarp();
                fp4_common::mbar_arrive(&sm.hfull[warp][b]);
                for (int r = pre; r < nrt; ++r) issue_w2(e, rt0 + r);
            }
        }
        return;
        }
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(C::kConsRegs) : "memory");
    const int cw = wg - 1;  // worker index inside the CTA
    const int wk = cta * WGS + cw;
    const int t = tid & 127;
    const int warp = t / 32, lane = t % 32, quad = lane % 4;
    const int bar = 1 + cw;  // named barrier of this worker
    int lo, hi;
    range13(wk, lo, hi);
    float* xsf = sm.xsf[cw];
    std::uint32_t win_ready = 0;  // windows whose scale table this worker has built

    float acc[NA];
    int cur_e = -1;
    int j = 0;
    for (int u = lo; u < hi; ++u, ++j) {
        const int w = u % WIN;
        const int tile_g = u / WIN;  // global tile index (expert slot a, tile)
        if (u == lo || w == 0) {
#pragma unroll
            for (int i = 0; i < NA; ++i) acc[i] = 0.0f;
        }
        if (!C::GATHER && !((win_ready >> w) & 1u)) {
            fp4_common::mbar_wait(&sm.xbar[w], 0);
            fp4_common::fence_proxy_async();  // x arrived by cp.async (generic proxy); the wgmma reads it as B (async proxy)
            for (int i = t; i < C::W1 * NT; i += 128) {
                const int g = w * C::W1 + i / NT, col = i % NT;
                xsf[g * NT + col] = col < resident_rows ? __uint_as_float(static_cast<std::uint32_t>(sm.xs[col * kHiddenGroups + g] + 6) << 23) : 0.0f;
            }
            named_bar(bar, 128);
            win_ready |= 1u << w;
            if (j == 0 && t == 0) mark(kTrX);
        }
        const int s = j % RD;
        fp4_common::mbar_wait(&sm.full[cw][s], (j / RD) & 1);
        // gathered x rows in the slot: cp.async writes, wgmma B reads (LG: the slot holds weights only)
        if constexpr (C::GATHER && !C::LG) fp4_common::fence_proxy_async();
        if (j == 0 && t == 0) mark(kTrFirstFull);
        auto release = [&]() {
            fp4_common::fence_proxy_async();
            fp4_common::mbar_arrive(&sm.empty[cw][s]);
        };
        if (!(p.probe & 1)) {
            if constexpr (C::LG) {
                // Weights leave the slot at the register copy; the B tile (B-tile sequence = phase-1 unit j) is
                // freed after the MMAs retired.
                const int b = j & 1;
                fp4_common::mbar_wait(&sm.hfull[cw][b], (j >> 1) & 1);
                fp4_common::fence_proxy_async();  // x window: cp.async writes, wgmma B reads
                mma_block<C, C::W1, Probe>(sm.ring[cw][s], sm.hbuf[cw][b], 0, t, acc, release,
                                           reinterpret_cast<const float*>(sm.hbuf[cw][b] + C::kGx));
                fp4_common::mbar_arrive(&sm.hfree[cw][b]);
            } else if constexpr (C::GATHER) {
                // The B tile shares the slot: free it only after the MMAs retired.
                mma_block<C, C::W1, Probe>(sm.ring[cw][s], sm.ring[cw][s] + C::kB13r, 0, t, acc, [] {},
                                           reinterpret_cast<const float*>(sm.ring[cw][s] + C::kB13r + C::kGx));
                release();
            } else
                mma_block<C, C::W1, Probe>(sm.ring[cw][s], sm.x, w * C::W1, t, acc, release, xsf);
        }
        else {
            release();
            if constexpr (C::LG) {
                fp4_common::mbar_wait(&sm.hfull[cw][j & 1], (j >> 1) & 1);
                fp4_common::mbar_arrive(&sm.hfree[cw][j & 1]);
            }
        }
        if (u == hi - 1 && t == 0) mark(kTrP1Last);
        if (!(u == hi - 1 || w == WIN - 1)) continue;

        const int a = tile_g / TILES, tl = tile_g % TILES;
        const int e = a;  // counters are per virtual expert
        const int tile_lo = tile_g * WIN;
        if (tile_lo < lo) {
            // Later segment of a split tile (start of this worker's range): publish it for the tile's first segment.
            float* dst = p.part + static_cast<std::size_t>(wk) * 128 * NA + t * NA;
#pragma unroll
            for (int i = 0; i < NA; i += 4) *reinterpret_cast<float4*>(dst + i) = make_float4(acc[i], acc[i + 1], acc[i + 2], acc[i + 3]);
            named_bar(bar, 128);
            if (t == 0) red_release_add(p.tile_cnt + e * TILES + tl, 1);
            continue;
        }
        if (tile_lo + WIN > hi) {
            // First segment of a split tile (end of this worker's range): it owns the tile. The later segments sit
            // at the start of the following workers' ranges and are normally published already.
            // With fewer units than workers some ranges are empty: those workers hold no segment and publish nothing.
            const int w1 = part_owner(U13, workers, tile_lo + WIN - 1);
            auto holds_segment = [&](int c) { return part_lo(U13, workers, c) < part_lo(U13, workers, c + 1); };
            if (t == 0) {
                int segments = 0;
                for (int c = wk + 1; c <= w1; ++c) segments += holds_segment(c) ? 1 : 0;
                while (fp4_common::ld_acquire(p.tile_cnt + e * TILES + tl) < segments) {
                }
                p.tile_cnt[e * TILES + tl] = 0;
            }
            named_bar(bar, 128);
            for (int c = wk + 1; c <= w1; ++c) {
                if (!holds_segment(c)) continue;
                const float* src = p.part + static_cast<std::size_t>(c) * 128 * NA + t * NA;
#pragma unroll
                for (int i = 0; i < NA; i += 4) {
                    const float4 v = __ldcg(reinterpret_cast<const float4*>(src + i));
                    acc[i] += v.x;
                    acc[i + 1] += v.y;
                    acc[i + 2] += v.z;
                    acc[i + 3] += v.w;
                }
            }
        }

        // Column map of virtual expert a (resident: columns = token rows; gather: columns = chunk rows).
        if (a != cur_e) {
            named_bar(bar, 128);
            if (t < NT) {
                sm.colpos[cw][t] = -1;
                sm.colw[cw][t] = 0.0f;
            }
            named_bar(bar, 128);
            const int off = vpos(a), n = vrows(a);
            if (t < n) {
                const int slot = p.sorted_slot[off + t];
                const int col = C::GATHER ? t : slot / p.top_k;
                sm.colpos[cw][col] = off + t;
                sm.colw[cw][col] = p.topk_weight[slot];
            }
            named_bar(bar, 128);
            cur_e = a;
        }

        // Epilogue: clamp, SwiGLU, routing weight (BF16), per-token amax over the tile's 32 channels, E4M3 + UE8M0.
        float hv[NA / 2];
#pragma unroll
        for (int jj = 0; jj < NT / 8; ++jj) {
#pragma unroll
            for (int qq = 0; qq < 2; ++qq) {
                const int col = 8 * jj + 2 * quad + qq;
                float gv = fp4_common::bf16_round(acc[4 * jj + qq]);
                float uv = fp4_common::bf16_round(acc[4 * jj + 2 + qq]);
                uv = fminf(fmaxf(uv, -kSwigluLimit), kSwigluLimit);
                gv = fminf(gv, kSwigluLimit);
                const float sl = __fdiv_rn(gv, __fadd_rn(1.0f, expf(-gv)));
                float v = __fmul_rn(sl, uv);
                v = __fmul_rn(sm.colw[cw][col], v);
                hv[2 * jj + qq] = fp4_common::bf16_round(v);
            }
        }
#pragma unroll
        for (int i = 0; i < NA / 2; ++i) {
            float m = fabsf(hv[i]);
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 4));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 8));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 16));
            if (lane < 4) sm.amax[cw][warp][8 * (i / 2) + 2 * quad + (i % 2)] = m;
        }
        named_bar(bar, 128);
        const int ch = 8 * warp + lane / 4;  // channel inside the tile
#pragma unroll
        for (int i = 0; i < NA / 2; ++i) {
            const int col = 8 * (i / 2) + 2 * quad + (i % 2);
            const int pos = sm.colpos[cw][col];
            if (pos < 0) continue;
            float am = fmaxf(fmaxf(sm.amax[cw][0][col], sm.amax[cw][1][col]), fmaxf(sm.amax[cw][2][col], sm.amax[cw][3][col]));
            am = fmaxf(am, 1e-4f);
            const std::uint32_t bits = __float_as_uint(am * (1.0f / 448.0f));
            const int ex = static_cast<int>((bits >> 23) & 0xffu) - 127 + ((bits & 0x7fffffu) != 0 ? 1 : 0);
            float y = hv[i] * __int_as_float((127 - ex) << 23);
            y = fminf(fmaxf(y, -448.0f), 448.0f);
            p.h_fp8[static_cast<std::size_t>(pos) * C::D + tl * 32 + ch] = __nv_cvt_float_to_fp8(y, __NV_SATFINITE, __NV_E4M3);
            if (warp == 0 && lane < 4) p.h_scale[static_cast<std::size_t>(pos) * kHsStride + tl] = static_cast<std::uint8_t>(ex + 127);
        }
        named_bar(bar, 128);
        if (t == 0) red_release_add(p.ready + e, 1);
    }
    if (t == 0) mark(kTrP1Done);

    // Phase 2: chunks as the weight-stream warp announces them in the h buffer header.
    for (int q = 0;; ++q) {
        // B-tile sequence: chunk q (LG: after this worker's phase-1 units).
        const int qb = C::LG ? hi - lo + q : q;
        const int b = qb & 1;
        fp4_common::mbar_wait(&sm.hfull[cw][b], (qb >> 1) & 1);
        fp4_common::fence_proxy_async();  // h rows: cp.async writes, wgmma B reads
        const int cid = reinterpret_cast<const int*>(sm.hbuf[cw][b] + C::kHBuf - 16)[0];
        if (cid < 0) break;
        const int vv = cid / cpe, rt0 = (cid % cpe) * ck, nrt = min(ck, kRowTiles - rt0);
        const int off = vpos(vv), n = vrows(vv);
        if (q == 0 && t == 0) mark(kTrP2First);
        for (int r = 0; r < nrt; ++r, ++j) {
            const int s = j % RD;
            const int rt = rt0 + r;
            fp4_common::mbar_wait(&sm.full[cw][s], (j / RD) & 1);
            float o[NA];
#pragma unroll
            for (int i = 0; i < NA; ++i) o[i] = 0.0f;
            auto release = [&]() {
                fp4_common::fence_proxy_async();
                fp4_common::mbar_arrive(&sm.empty[cw][s]);
            };
            if (!(p.probe & 1))
                mma_block<C, G2>(sm.ring[cw][s], sm.hbuf[cw][b], 0, t, o, release,
                                 reinterpret_cast<const float*>(sm.hbuf[cw][b] + C::kHTile));
            else
                release();
#pragma unroll
            for (int jj = 0; jj < NT / 8; ++jj) {
#pragma unroll
                for (int qq = 0; qq < 2; ++qq) {
                    const int col = 8 * jj + 2 * quad + qq;
                    if (col >= n) continue;
                    const int slot = p.sorted_slot[off + col];
                    if (p.combine_flags & 8) {
                        auto* out16 = reinterpret_cast<__nv_bfloat16*>(p.slots) +
                                      static_cast<std::size_t>(slot) * kHidden + rt * 64 + 16 * warp + lane / 4;
                        out16[0] = __float2bfloat16_rn(o[4 * jj + qq]);
                        out16[8] = __float2bfloat16_rn(o[4 * jj + 2 + qq]);
                    } else {
                        float* out = p.slots + static_cast<std::size_t>(slot) * kHidden + rt * 64 + 16 * warp + lane / 4;
                        out[0] = o[4 * jj + qq];
                        out[8] = o[4 * jj + 2 + qq];
                    }
                }
            }
        }
        fp4_common::mbar_arrive(&sm.hfree[cw][b]);
    }

    // The last CTA out restores the ready counters of this call's experts.
    // When FusedCombine=true: CTA-hierarchical arrival (132 global atomics instead of 396!) +
    // partial-spin combine: ONLY the first `comb_ctas` CTAs spin on `gen` and execute combine,
    // while all remaining CTAs exit immediately so downstream PDL kernels can launch on freed SMs!
    if constexpr (FusedCombine) {
        constexpr int kCtaBar = 8;
        const int grid = static_cast<int>(gridDim.x);
        const int comb_ctas = min(grid, (rows * 40 + (WGS * 4) - 1) / (WGS * 4));
        const int gen = (cw == 0 && t == 0) ? fp4_common::ld_acquire(p.rt_done + 1) : 0;
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        named_bar(kCtaBar, 128 * WGS);
        if (cw == 0 && t == 0) {
            sm.done_old[0] = fp4_common::atom_add_acq_rel(p.workers_done, 1);
        }
        named_bar(kCtaBar, 128 * WGS);
        if (sm.done_old[0] == grid - 1) {
            for (int a = cw * 128 + t; a < A; a += 128 * WGS) p.ready[a] = 0;
            named_bar(kCtaBar, 128 * WGS);
            if (cw == 0 && t == 0) {
                *p.workers_done = 0;
                *p.p2_next = 0;
                fp4_common::st_release(p.rt_done + 1, gen + 1);
            }
        } else if (cta < comb_ctas) {
            if (cw == 0 && t == 0) {
                while (fp4_common::ld_acquire(p.rt_done + 1) == gen) {
                }
            }
            named_bar(kCtaBar, 128 * WGS);
        }
        if (cta < comb_ctas) {
            fp4_grid_fused_combine(p, rows, wk, comb_ctas * WGS, t, nullptr);
        }
    } else {
        named_bar(bar, 128);
        if (t == 0) {
            __threadfence();
            sm.done_old[cw] = fp4_common::atom_add_acq_rel(p.workers_done, 1);
        }
        named_bar(bar, 128);
        if (sm.done_old[cw] == workers - 1) {
            for (int a = t; a < A; a += 128) p.ready[a] = 0;
            if (t == 0) {
                *p.workers_done = 0;
                *p.p2_next = 0;
            }
        }
    }
    if (t == 0) mark(kTrEnd);
    if (p.span && t == 0) atomicMax(p.span + 1, fp4_common::global_ns());
    if (cta == 0 && tid == 128) DEEPSEEK_V41_TL_MARK_ONE(kExperts, kExit);
}

template <class C>
constexpr std::size_t smem_bytes() {
    return sizeof(Smem<C>) + (C::LG ? sizeof(LgExtra) : 0) + 1024;
}

}  // namespace deepseek_v41::kernels::sm90a::moe::fp4
