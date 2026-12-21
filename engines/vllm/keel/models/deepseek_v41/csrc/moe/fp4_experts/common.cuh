#pragma once

// Decode routed-expert kernels: shared device components.
//
// Weights are streamed as 64-row x 32-k "units" (one m64 x k32 RS-wgmma A operand plus its 64 per-row
// E8M0 scales). Unit bytes: FP4 1024 data + 64 scale = 1088; FP8 (shared expert) 2048 + 64 = 2112.
// A CTA is one consumer warpgroup (swap-AB: weights are M, tokens are N) plus one producer warp that
// streams stages through a shared-memory ring: bulk copies for the weight units, cp.async for the
// gathered activation rows (B operand) and their scales, and a small header describing the item.

#include "moe/fp4_experts/wgmma.cuh"
#include "moe/fp4_experts/contract.h"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>

namespace deepseek_v41::kernels::sm90a::moe::fp4_common {

enum class Path : int { b1 = 1, b2 = 2, b3 = 3 };

inline constexpr int kRowTiles = kHidden / 64;  // 80 output row tiles of w2
inline constexpr int kFp4UnitData = 1024;
inline constexpr int kFp8UnitData = 2048;
inline constexpr int kUnitScale = 64;
inline constexpr int kFp4Unit = kFp4UnitData + kUnitScale;  // 1088
inline constexpr int kFp8Unit = kFp8UnitData + kUnitScale;  // 2112
inline constexpr int kConsumerThreads = 128;
inline constexpr int kThreads = kConsumerThreads + 32;

// Scale byte position of unit row r (0..63): thread (warp w, lane l) reads the u16 at w*16 + (l/4)*2,
// low byte = row 16w + l/4, high byte = row 16w + l/4 + 8.
__host__ __device__ constexpr int unit_scale_index(int r) { return (r / 16) * 16 + (r % 8) * 2 + (r % 16) / 8; }

// ------------------------------------------------------------------------------------------------
// PTX helpers

__device__ __forceinline__ std::uint32_t smem_u32(const void* p) {
    return static_cast<std::uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ uint4 lds128(std::uint32_t a) {
    uint4 v;
    asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
    return v;
}
__device__ __forceinline__ uint2 lds64(std::uint32_t a) {
    uint2 v;
    asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a) : "memory");
    return v;
}
__device__ __forceinline__ std::uint32_t lds16(std::uint32_t a) {
    unsigned short v;
    asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(a) : "memory");
    return v;
}
__device__ __forceinline__ void mbar_init(std::uint64_t* b, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(b)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive_tx(std::uint64_t* b, std::uint32_t tx) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(b)), "r"(tx) : "memory");
}
__device__ __forceinline__ void mbar_arrive(std::uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ bool mbar_try_wait(std::uint64_t* b, std::uint32_t parity) {
    std::uint32_t ok;
    asm volatile(
        "{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
        : "=r"(ok)
        : "r"(smem_u32(b)), "r"(parity)
        : "memory");
    return ok != 0;
}
// Non-suspending probe (try_wait may suspend the thread up to a hardware time limit).
__device__ __forceinline__ bool mbar_test(std::uint64_t* b, std::uint32_t parity) {
    std::uint32_t ok;
    asm volatile(
        "{ .reg .pred p; mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
        : "=r"(ok)
        : "r"(smem_u32(b)), "r"(parity)
        : "memory");
    return ok != 0;
}
__device__ __forceinline__ void mbar_wait(std::uint64_t* b, std::uint32_t parity) {
#ifdef DEEPSEEK_V41_DECODE_WATCHDOG
    long long n = 0;
    while (!mbar_try_wait(b, parity)) {
        if (++n == (1ll << 22)) {
            printf("watchdog: block %d thread %d waits on mbarrier smem 0x%x parity %u\n", static_cast<int>(blockIdx.x),
                   static_cast<int>(threadIdx.x), smem_u32(b), parity);
        }
        if (n == (1ll << 24)) __trap();
    }
#else
    while (!mbar_try_wait(b, parity)) {
    }
#endif
}
__device__ __forceinline__ std::uint64_t policy_evict_first() {
    std::uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, std::uint32_t bytes, std::uint64_t* bar,
                                         std::uint64_t policy) {
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::
            "r"(smem_u32(dst)),
        "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(policy)
        : "memory");
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(smem_u32(dst)), "l"(src), "r"(valid ? 16 : 0)
                 : "memory");
}
__device__ __forceinline__ void cp_async4(void* dst, const void* src, bool valid) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(smem_u32(dst)), "l"(src), "r"(valid ? 4 : 0)
                 : "memory");
}
__device__ __forceinline__ void cp_async_arrive(std::uint64_t* b) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(smem_u32(b)) : "memory");
}
// Bidirectional generic <-> async proxy fence on shared::cta. Two uses: after a wait that covers cp.async
// writes, before wgmma reads them; and, for a slot read (or written) through the generic proxy and then
// rewritten by cp.async.bulk, in every accessing thread before its empty arrive -- the fence composes with
// the arrive/wait that hands the slot to the bulk-issuing thread (PTX ISA 9.5 sections 9.7.15.4, 9.7.15.18).
// The mbarrier release/acquire alone orders generic accesses only.
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ unsigned long long global_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ void consumer_bar() { asm volatile("bar.sync 1, 128;" ::: "memory"); }
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wgmma_wait() {
    asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}
__device__ __forceinline__ int ld_acquire(const int* p) {
    int v;
    asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void st_release(int* p, int v) {
    asm volatile("st.release.gpu.global.b32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ int atom_add_acq_rel(int* p, int v) {
    int old;
    asm volatile("atom.add.acq_rel.gpu.global.s32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
}
__device__ __forceinline__ void tma_2d(void* dst, const CUtensorMap* map, int c0, int c1, std::uint64_t* bar) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(
            smem_u32(dst)),
        "l"(map), "r"(c0), "r"(c1), "r"(smem_u32(bar))
        : "memory");
}
__device__ __forceinline__ void bulk_g2s_plain(void* dst, const void* src, std::uint32_t bytes, std::uint64_t* bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(smem_u32(dst)),
                 "l"(src), "r"(bytes), "r"(smem_u32(bar))
                 : "memory");
}
__device__ __forceinline__ std::uint64_t smem_desc(const void* tile, std::uint32_t lbo, std::uint32_t sbo) {
    const std::uint64_t start = (smem_u32(tile) & 0x3ffffu) >> 4;
    return start | (static_cast<std::uint64_t>((lbo & 0x3ffffu) >> 4) << 16) |
           (static_cast<std::uint64_t>((sbo & 0x3ffffu) >> 4) << 32);
}

// 2^(e - 127 + bias) as float from an E8M0/UE8M0 byte (valid for 1 <= e + bias <= 254).
__device__ __forceinline__ float e8m0_float(std::uint32_t e, int bias = 0) {
    return __int_as_float(static_cast<int>(e + bias) << 23);
}
__device__ __forceinline__ float bf16_round(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

// ------------------------------------------------------------------------------------------------
// B operand layout (FP8, K-major, no swizzle): per k32 group, [NT/8][2 halves of k16][8 rows][16 B].
// LBO = 128 (next core matrix along K), SBO = 256 (next 8-row group along N).
template <int NT>
__device__ __forceinline__ int b_offset(int col, int piece /*16-byte piece along K, 0..1 within k32*/) {
    return (col / 8) * 256 + piece * 128 + (col % 8) * 16;
}
inline constexpr std::uint32_t kBLbo = 128;
inline constexpr std::uint32_t kBSbo = 256;

// ------------------------------------------------------------------------------------------------
// B1 decoder. Packed word p holds two E4M3 fragment registers: register x from bits {7 sign, 4..2 mag}
// of every byte, register y from bits {5 sign, 6, 1, 0 mag}. Values are E2M1 x 2^-6 (exact E4M3).
__device__ __forceinline__ void b1_decode(std::uint32_t p, std::uint32_t& x, std::uint32_t& y) {
    x = p & 0x9C9C9C9Cu;
    std::uint32_t lo = (p >> 2) & 0x10101010u;
    std::uint32_t hi = p << 2;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(y) : "r"(hi), "r"(0x8C8C8C8Cu), "r"(lo));  // (a & b) | c
}

// B3 decoder. Packed word q holds 8 E2M1 values of one row; register j is a BF16 pair equal to
// value x 2^-126 (exact, subnormal for 0.5).
__device__ __forceinline__ void b3_decode(std::uint32_t q, std::uint32_t (&r)[4]) {
    constexpr std::uint32_t M = 0x81C081C0u;
    r[0] = q & M;
    r[1] = (q << 3) & M;
    r[2] = (q << 6) & M;
    const std::uint32_t s4 = q >> 4, s5 = q >> 5, s1 = q << 1;
    std::uint32_t t;
    // t = (s4 & 0x00C000C0) | (s5 & 0x01000100); r3 = t | (s1 & 0x80008000)
    asm("lop3.b32 %0, %1, %2, %3, 0xCA;" : "=r"(t) : "r"(0x00C000C0u), "r"(s4), "r"(s5));  // a ? b : c
    t &= 0x01C001C0u;
    r[3] = t | (s1 & 0x80008000u);
}
__device__ __forceinline__ std::uint32_t bf16x2_mul(std::uint32_t a, std::uint32_t b) {
    std::uint32_t d;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}
// FP8 pair (two bytes of `v` selected by `hi`) times 2^(e-127) as a BF16 pair, exact.
__device__ __forceinline__ std::uint32_t fp8x2_to_bf16x2_scaled(std::uint16_t v, float scale) {
    __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(v), __NV_E4M3);
    const float lo = __half2float(__ushort_as_half(h.x)) * scale;
    const float hi = __half2float(__ushort_as_half(h.y)) * scale;
    __nv_bfloat162 b = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<std::uint32_t*>(&b);
}

// ------------------------------------------------------------------------------------------------
// Ownership of experts on this rank (contract.h ParallelConfig).
struct Ownership {
    int groups = 1;       // EP groups; 1 = expert_tp (every expert, sliced)
    int group = 0;        // this rank's group
    int round_robin = 0;  // placement
    int per_group = 384;  // experts per group
    __host__ __device__ int local(int e) const {
        if (groups == 1) return e;
        if (round_robin) return (e % groups == group) ? e / groups : -1;
        return (e / per_group == group) ? e - group * per_group : -1;
    }
};

struct DecodeParams {
    // TMA maps (v2): x rows (box {128 B, NT rows} resident or {128 B, 1 row} gather, 128B swizzle),
    // h and hs rows (box {32 B, NT rows}, 32B swizzle).
    CUtensorMap xmap;
    CUtensorMap hmap;
    CUtensorMap hsmap;
    // Activations.
    const std::uint8_t* x_fp8 = nullptr;
    const std::uint8_t* x_scale = nullptr;
    int rows = 0;
    // Routing (contract.h MoeRouting).
    const std::int32_t* topk_idx = nullptr;
    const float* topk_weight = nullptr;
    const std::int32_t* expert_count = nullptr;
    const std::int32_t* expert_offset = nullptr;
    const std::int32_t* sorted_slot = nullptr;
    const std::int32_t* active_experts = nullptr;
    const std::int32_t* num_active = nullptr;
    Ownership own;
    // Packed weights.
    const std::uint8_t* w13 = nullptr;
    const std::uint8_t* w2 = nullptr;
    std::uint64_t expert_w13_bytes = 0;
    std::uint64_t expert_w2_bytes = 0;
    const std::uint8_t* sh13 = nullptr;
    const std::uint8_t* sh2 = nullptr;
    // Intermediate h (sorted order for routed experts, row order for the shared expert).
    std::uint8_t* h_fp8 = nullptr;
    std::uint8_t* h_scale = nullptr;
    std::uint8_t* hs_fp8 = nullptr;
    std::uint8_t* hs_scale = nullptr;
    // Outputs.
    float* slot_out = nullptr;  // SlotPartials [cap * k, 5120]
    float* out = nullptr;       // MoeOutput partial [cap, 5120]
    // Workspace.
    float* red = nullptr;     // K-split partial fragments
    int* red_cnt = nullptr;   // per item group, self-resetting
    float* ws2 = nullptr;     // chain w2 partials [pos or shared row][hb][5120]
    int* ws2_cnt = nullptr;   // chain reduction counters, self-resetting
    int* inv_pos = nullptr;   // chain direct: slot -> sorted position
    int* grid_bar = nullptr;  // {count, generation}
    int debug = 0;            // bench diagnostics: 1 = skip B loads, 2 = skip weight bulk copies
    long long* prof = nullptr;  // bench diagnostics: per-CTA cycle counters
    unsigned long long* span = nullptr;  // bench: {min start, max end} globaltimer over all CTAs
    volatile int* progress = nullptr;    // bench diagnostics: per-warpgroup (stage << 24 | item << 12 | block)
};

// ------------------------------------------------------------------------------------------------
// Stage header written by the producer before the stage's B loads and mbarrier arrive.
enum StageFlags : int {
    kFirst = 1,       // first stage of an item chunk: start a fresh accumulator
    kLast = 2,        // last stage of an item chunk: run the epilogue
    kDone = 4,        // no more items
    kShared = 8,      // weights are the FP8 shared expert
    kPhaseB = 16,     // chain: w2 units against the on-chip h
    kExpertEnd = 32,  // direct w2: last stage of one expert inside an item
    kSplit = 64,      // K-split item chunk: reduce partials across the split
    kExpertBegin = 128,  // direct w2: first stage of one expert inside an item
};

// B source kinds for the producer's activation loads.
enum BSource : int { kSrcX = 0, kSrcH = 1, kSrcHs = 2, kSrcNone = 3 };

template <int NT>
struct StageHeader {
    int flags;
    int units;      // weight units in this stage
    int group0;     // k32 group of unit 0 inside the stage's scale row
    int kgroup;     // first k32 group of the stage along K (B source column offset / 32)
    int src;        // BSource
    int ig;         // item group id (K-split / chain counters)
    int ks;         // split index
    int hb;         // h-block (stage 1, chain) or row tile (w2)
    int rt0;        // chain phase B: first row tile of the stage
    int a;          // owned active index, -1 for the shared expert
    int n_valid;    // live columns
    int count;      // routed: expert token count (chain chunk bookkeeping)
    int nv;           // columns with a B source row
    int vcol[NT];     // those columns, compacted
    int src_row[NT];  // B source row per column (x row, h position, hs row); -1 = zero
    int out_row[NT];  // output row per column: slot (routed) or row (shared / direct); -1 = none
    float wt[NT];     // routing weight per column (1 for the shared expert)
};

template <int NT>
__device__ __forceinline__ void zero_acc(float (&a)[NT / 2]) {
#pragma unroll
    for (int i = 0; i < NT / 2; ++i) a[i] = 0.0f;
}

}  // namespace deepseek_v41::kernels::sm90a::moe::fp4_common
