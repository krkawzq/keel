// SM90a 5-step resident Markov draft sampler (H2-M).
//
// Hopper optimizations:
// - 256 threads/CTA (2 warpgroups) issuing native SS-WGMMA HGMMA.64x{8,16,32}x16.F32.BF16
// against 128B-swizzled W2 (loaded via TMA 2D before pdl_wait -> zero SMEM bank conflicts).
// - TP4 & TP8 pin W2 shard slices in SMEM across 120 CTAs (C8x15); TP1 & TP2 stream W2 via
// 2-stage TMA 2D double-buffered SMEM tiles into the same HGMMA core.
// - Two-level hierarchical HX exchange: local GPU clusters reduce into cluster 0 via L2
// (slots 1..clusters-1), cluster 0 sends/receives only 1 word/req over NVLink (slot 0),
// and broadcasts chosen tokens to local clusters via L2 (slot 15) + cluster DSM ->
// 15x less NVLink traffic and >1000x fewer sys-scoped global loads.

#include "sample_markov.h"
#include "sample_markov.cuh"
#include "sample_exchange.cuh"

#include <cuda.h>

#include <algorithm>

namespace deepseek_v41::kernels::sm90a::sample {
namespace {

namespace cg = cooperative_groups;

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;  // 8
constexpr int kTileRows = 64;          // WGMMA M = 64 per warpgroup
constexpr int kBK = 64;                // 64 BF16 = 128 bytes (exact SWIZZLE_128B)
constexpr int kKChunks = kMarkovRank / kBK;  // 4
constexpr int kTileBytes = kTileRows * kMarkovRank * sizeof(std::uint16_t);  // 32768 B (4 x 8 KiB)
constexpr int kMaxTileBatchGreedy = 64;   // Max requests per WGMMA pass for greedy (N in {8, 16, 32, 64})
constexpr int kMaxTileBatchTemp = 64;     // Max requests per WGMMA pass for stochastic (matches greedy 1x WGMMA passes!)
template <bool Temperature>
constexpr unsigned kEmbeddingBytes =
    static_cast<unsigned>(Temperature ? kMaxTileBatchTemp : kMaxTileBatchGreedy) * kMarkovRank * sizeof(std::uint16_t);
static_assert(kEmbeddingBytes<false> % 1024 == 0 && kEmbeddingBytes<true> % 1024 == 0);
constexpr int kBroadcastSlot = kMarkovExchangeEntries - 1;  // slot 15
constexpr int kQStageStride = 20;         // 80B stride (16B aligned for float4, 0 bank conflicts on warp write)
constexpr int kDynamicBanWidth = 4;       // 4 dynamic control ban slots per request (-1 padded)
constexpr int kPlanDescCacheCap = 16;     // SMEM Plan descriptor cache slots (direct for B<=16, deduped for B>16)
constexpr int kFiltHistBins = 64;         // 64-bin log-delta histogram for top_p / top_k draft support alignment
constexpr float kFiltHistBinWidth = 0.1875f;  // Covers delta in [0, 12.0]; bin 63 is catch-all tail
constexpr float kFiltHistInvBinWidth = 1.0f / kFiltHistBinWidth;
constexpr std::size_t kMarkovFiltHistWorkspaceBytes =
    8u * static_cast<std::size_t>(kMarkovExchangeEntries) * kFiltHistBins * sizeof(std::uint64_t);  // 64 KiB

template <int Tp>
constexpr unsigned kTargetCtas = 128;  // C8 x 16 clusters = 128 CTAs (TP4: exact 4 tiles/CTA 2+2 balanced! TP8: exact 2 tiles/CTA 1+1 balanced!)

template <int Tp>
constexpr int kVocabTiles64 = (shard_width(Tp) + kTileRows - 1) / kTileRows;
static_assert(shard_width(1) % 32 == 0 && shard_width(2) % 32 == 0 &&
                  shard_width(4) % 32 == 0 && shard_width(8) % 32 == 0,
              "shard widths must be word-aligned for global Plan bitmasks");

// TP4 (W=32320 -> 505 tiles, max 5 tiles/CTA = 160 KiB) & TP8 (W=16160 -> 253 tiles, max 3 tiles/CTA = 96 KiB)
// pin W2 in SMEM. TP1/TP2 stream W2 through 2-stage per-WG double-buffered TMA tiles (4 * 32 KiB = 128 KiB).
template <int Tp>
constexpr bool kResidentWeights = (Tp >= 4);

// Per-CTA grammar bitmask SMEM cache width in uint32 words (2 words per 64-token tile):
// TP8 (120 CTAs -> <=3 tiles/CTA -> 6 words = 24 B/req = 1.5 KiB/chunk),
// TP4 (120 CTAs -> <=5 tiles/CTA -> 10 words = 40 B/req = 2.5 KiB/chunk),
// TP1/TP2 stream directly overlapped with WGMMA. Aliased with warp_keys union (+ s_draw) for 0 B SMEM growth!
template <int Tp>
constexpr int kGramCacheWords = (Tp == 8) ? 6 : ((Tp == 4) ? 10 : 0);

template <int Tp>
constexpr bool resident_gram_cache_fits(unsigned ctas) {
    if constexpr (!kResidentWeights<Tp>) {
        return true;
    } else {
        if (ctas == 0u) return false;
        const unsigned max_tiles = (kVocabTiles64<Tp> + ctas - 1u) / ctas;
        return max_tiles * 2u <= static_cast<unsigned>(kGramCacheWords<Tp>);
    }
}

template <int Tp>
constexpr unsigned shared_weight_bytes(unsigned ctas) {
    if constexpr (kResidentWeights<Tp>) {
        const unsigned max_tiles = (kVocabTiles64<Tp> + ctas - 1) / ctas;
        return max_tiles * kTileBytes;
    } else {
        // 2 warpgroups x 2 double-buffer stages x 32 KiB = 128 KiB
        return 4u * kTileBytes;
    }
}

__device__ __forceinline__ unsigned smem_address(const void* ptr) {
    return static_cast<unsigned>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void mbarrier_init(std::uint64_t* bar, std::uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
                 :: "r"(smem_address(bar)), "r"(count) : "memory");
}

__device__ __forceinline__ void mbarrier_arrive_expect_tx(std::uint64_t* bar, std::uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(smem_address(bar)), "r"(bytes) : "memory");
}

__device__ __forceinline__ void mbarrier_wait_parity(std::uint64_t* bar, std::uint32_t parity) {
    const unsigned addr = smem_address(bar);
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "MWAIT%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
        "@!p bra MWAIT%=;\n"
        "}\n"
        :: "r"(addr), "r"(parity) : "memory");
}

__device__ __forceinline__ void tma_load_w2_tile64(
    std::uint8_t* dst, const CUtensorMap* map, int row0, std::uint64_t* bar) {
#pragma unroll
    for (int kc = 0; kc < kKChunks; ++kc) {
        asm volatile(
            "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
            "[%0], [%1, {%2, %3}], [%4];"
            :: "r"(smem_address(dst + kc * 8192)), "l"(map), "r"(kc * kBK), "r"(row0), "r"(smem_address(bar))
            : "memory");
    }
}

// K-major 128B-swizzled WGMMA descriptor (SBO = 1024 B, LBO = 16 B, SWIZZLE_128B).
__device__ __forceinline__ std::uint64_t make_wgmma_desc_128b(const void* tile) {
    const std::uint64_t start = (smem_address(tile) & 0x3ffffu) >> 4;
    return start | (1ull << 16) | (64ull << 32) | (1ull << 62);
}

__device__ __forceinline__ int swizzle_128b(int row, int col_byte) {
    return row * 128 + (col_byte ^ ((row & 7) << 4));
}

__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wgmma_wait() {
    asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory");
}

template <int SCALE_D>
__device__ __forceinline__ void wgmma_ss_m64n8k16(std::uint64_t da, std::uint64_t db, float* c) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3}, %4, %5, %6, 1, 1, 0, 0;"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "l"(da), "l"(db), "n"(SCALE_D));
}

template <int SCALE_D>
__device__ __forceinline__ void wgmma_ss_m64n16k16(std::uint64_t da, std::uint64_t db, float* c) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, %10, 1, 1, 0, 0;"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]),
          "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
        : "l"(da), "l"(db), "n"(SCALE_D));
}

template <int SCALE_D>
__device__ __forceinline__ void wgmma_ss_m64n32k16(std::uint64_t da, std::uint64_t db, float* c) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, %18, 1, 1, 0, 0;"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]),
          "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]),
          "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]),
          "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15])
        : "l"(da), "l"(db), "n"(SCALE_D));
}

template <int SCALE_D>
__device__ __forceinline__ void wgmma_ss_m64n64k16(std::uint64_t da, std::uint64_t db, float* c) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, %34, 1, 1, 0, 0;"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]),
          "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]),
          "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]),
          "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]),
          "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]),
          "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23]),
          "+f"(c[24]), "+f"(c[25]), "+f"(c[26]), "+f"(c[27]),
          "+f"(c[28]), "+f"(c[29]), "+f"(c[30]), "+f"(c[31])
        : "l"(da), "l"(db), "n"(SCALE_D));
}

template <int BN, int SCALE_D>
__device__ __forceinline__ void wgmma_ss_markov(std::uint64_t da, std::uint64_t db, float* c) {
    if constexpr (BN == 8) {
        wgmma_ss_m64n8k16<SCALE_D>(da, db, c);
    } else if constexpr (BN == 16) {
        wgmma_ss_m64n16k16<SCALE_D>(da, db, c);
    } else if constexpr (BN == 32) {
        wgmma_ss_m64n32k16<SCALE_D>(da, db, c);
    } else {
        wgmma_ss_m64n64k16<SCALE_D>(da, db, c);
    }
}

using markov_detail::LogSumExp;

struct __align__(16) QPartial {
    LogSumExp lse;
    float selected;
    TokenId token;
};

struct QAccum {
    LogSumExp lse;
    float selected;
};

struct MarkovKernelParams {
    MarkovParams p;
    const std::int32_t* q_logits_slot_ids = nullptr;  // optional [request_capacity] -> workspace slab slot
};

__device__ __forceinline__ float ex2_approx(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// 100% branchless base-2 LSE pair merge.
// Relies on Hopper hardware ex2.approx.ftz.f32(-inf) == 0.0f and ex2.approx.ftz.f32(< -126) == 0.0f.
__device__ __forceinline__ LogSumExp fast_merge_lse_pair_base2(LogSumExp a, LogSumExp b) {
    const bool a_ge = (a.max >= b.max);
    const float hi_m = a_ge ? a.max : b.max;
    const float lo_m = a_ge ? b.max : a.max;
    const float hi_s = a_ge ? a.sumexp : b.sumexp;
    const float lo_s = a_ge ? b.sumexp : a.sumexp;
    const bool any_nan = isnan(a.max) || isnan(b.max) || isnan(a.sumexp) || isnan(b.sumexp);
    const bool both_pinf = (lo_m == CUDART_INF_F);
    const float scale = both_pinf ? 1.0f : (isfinite(hi_m) ? ex2_approx(lo_m - hi_m) : 0.0f);
    return {
        any_nan ? CUDART_NAN_F : hi_m,
        any_nan ? CUDART_NAN_F : __fmaf_rn(lo_s, scale, hi_s),
    };
}

// 100% branchless single-step base-2 LSE accumulation of two scaled logits (s0, s1) where
// invalid/masked lanes are passed as -inf. Exact across finite, -inf, +inf, and NaN.
__device__ __forceinline__ void accumulate_lse_pair_base2(
    LogSumExp& acc, bool first_tile, float s0, float s1) {
    const bool s0_ge = (s0 >= s1);
    const float pm = s0_ge ? s0 : s1;
    const float plo = s0_ge ? s1 : s0;
    const bool any_nan = isnan(s0) || isnan(s1);
    const bool both_pinf = (plo == CUDART_INF_F);
    const float p_scale = both_pinf ? 1.0f : (isfinite(pm) ? ex2_approx(plo - pm) : 0.0f);
    const float p_base = (pm == -CUDART_INF_F) ? 0.0f : 1.0f;
    const LogSumExp tlse{
        any_nan ? CUDART_NAN_F : pm,
        any_nan ? CUDART_NAN_F : __fadd_rn(p_base, p_scale),
    };
    acc = first_tile ? tlse : fast_merge_lse_pair_base2(acc, tlse);
}

// Ultra-fast 100% TP-invariant per-token bijection keyed from a per-request Philox4x32-10 draw.
// Eliminates per-tile 10-round Philox & 16 warp shuffles while preserving full 32-bit avalanche.
__device__ __forceinline__ std::uint32_t fast_draft_word(
    std::uint32_t tok, std::uint32_t k0, std::uint32_t k1, std::uint32_t k2) {
    std::uint32_t x = (tok ^ k0) * 0x85ebca6bu;
    x = ((x >> 16) ^ x ^ k1) * 0xc2b2ae35u;
    x ^= (x >> 13) ^ k2;
    return x ^ (x >> 16);
}

// Exact Gumbel(0, 1) * log2(e) + const = -log2(-log2(u)) via 2 raw Hopper MUFU.LG2 instructions.
constexpr float kLog2e = 1.4426950408889634f;
constexpr float kLn2 = 0.6931471805599453f;

__device__ __forceinline__ float lg2_approx(float x) {
    float y;
    asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float fast_gumbel_base2_from_word(std::uint32_t word) {
    constexpr float kTwoM32 = 2.3283064365386963e-10f;  // 2^-32
    const float u = fminf(__fmaf_rn(static_cast<float>(word), kTwoM32, 0.5f * kTwoM32), 0.99999994f);
    return -lg2_approx(-lg2_approx(u));
}

__device__ __forceinline__ float request_draft_temperature(const MarkovParams& p, unsigned req) {
    const float requested = p.temperatures ? p.temperatures[req] : 0.0f;
    const float draft = p.draft_temperatures ? p.draft_temperatures[req] : -1.0f;
    return markov_detail::effective_temperature(requested, draft);
}

__device__ __forceinline__ bool request_has_draft_filter(const MarkovParams& p, unsigned req) {
    if (p.top_k == nullptr && p.top_p == nullptr && p.min_p == nullptr) return false;
    const std::int32_t tk = p.top_k ? p.top_k[req] : 0;
    const float tp = p.top_p ? p.top_p[req] : 1.0f;
    const float mp = p.min_p ? p.min_p[req] : 0.0f;
    return (tk > 0 && tk < kVocab) || (tp > 0.0f && tp < 1.0f) || (mp > 0.0f && mp < 1.0f);
}

__device__ __forceinline__ float filt_delta_from_min_p(float mp_val) {
    if (mp_val > 0.0f && mp_val < 1.0f) {
        return static_cast<float>(-log(static_cast<double>(mp_val)));
    }
    return 1e9f;
}

__device__ __forceinline__ bool is_token_dynamically_banned(
    const MarkovParams& p, unsigned req, TokenId tok) {
    if (p.dynamic_banned_tokens == nullptr || tok < 0) return false;
    const std::int32_t* bp =
        p.dynamic_banned_tokens + static_cast<std::size_t>(req) * kDynamicBanWidth;
    return tok == markov_detail::ld_global_s32_coherent(bp + 0) ||
           tok == markov_detail::ld_global_s32_coherent(bp + 1) ||
           tok == markov_detail::ld_global_s32_coherent(bp + 2) ||
           tok == markov_detail::ld_global_s32_coherent(bp + 3);
}

__device__ __forceinline__ const markov_detail::PlanTableDesc* fetch_plan_desc(
    const MarkovParams& p,
    const markov_detail::PlanTableDesc* s_plan_desc,
    const std::int8_t* s_plan_slot,
    unsigned req,
    markov_detail::PlanTableDesc& tmp_desc) {
    const int idx = static_cast<int>(s_plan_slot[req]);
    if (__builtin_expect(idx >= 0, 1)) {
        return s_plan_desc + idx;
    }
    if (idx <= -2) {
        return nullptr;
    }
    std::int32_t dummy_st = -1;
    std::uint64_t dummy_stk = 0ull;
    if (!markov_detail::plan_load_desc_from_global(
            p.constraint_requests, p.constraint_forced, req, tmp_desc, dummy_st, dummy_stk) ||
        tmp_desc.masks == nullptr) {
        return nullptr;
    }
    return &tmp_desc;
}

// Single authoritative per-request forced token resolver for `step`.
// Enforces dynamic_banned_tokens as a hard mask and resolves forced_draft_tokens vs active Plan
// mask conflicts (rejecting disallowed forced tokens), then checks optional device singleton hints.
__device__ __forceinline__ TokenId resolve_step_forced_token(
    const MarkovParams& p,
    const markov_detail::PlanTableDesc* desc,
    std::int32_t eff_row,
    std::int32_t mask_id,
    std::uint64_t stack,
    unsigned req,
    int step) {
    TokenId cand = -1;
    const bool has_plan = (desc != nullptr && desc->masks != nullptr && eff_row >= 0 && mask_id >= 0);
    if (p.forced_draft_tokens != nullptr) {
        const TokenId raw = markov_detail::ld_global_s32_coherent(
            p.forced_draft_tokens + static_cast<std::size_t>(req) * kDraftBlock + step);
        if (raw >= 0 && raw < kVocab && !is_token_dynamically_banned(p, req, raw)) {
            if (!has_plan || markov_detail::plan_mask_allows_token(*desc, eff_row, mask_id, stack, raw)) {
                cand = raw;
            }
        }
    }
    if (cand < 0 && has_plan && desc->forced != nullptr &&
        !markov_detail::plan_bitmap_row_has_guards(desc->bitmap_ext, eff_row)) {
        const TokenId hint = __ldg(desc->forced + mask_id);
        if (hint >= 0 && hint < kVocab && !is_token_dynamically_banned(p, req, hint) &&
            markov_detail::plan_mask_allows_token(*desc, eff_row, mask_id, stack, hint)) {
            cand = hint;
        }
    }
    return cand;
}

// Combines per-thread step bitflags across all 8 warps in one __syncthreads().
// Bit 0: any active Plan (eff_row >= 0), Bit 1: any forced req, Bit 2: any unforced req.
__device__ __forceinline__ unsigned reduce_step_flags(
    unsigned local_bits, unsigned* s_step_warp_flags) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const unsigned wf = __reduce_or_sync(kFullMask, local_bits);
    if (lane == 0) s_step_warp_flags[warp] = wf;
    __syncthreads();
    unsigned all_bits = 0u;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        all_bits |= s_step_warp_flags[w];
    }
    return all_bits;
}

HOST_DEVICE __forceinline__ int effective_grammar_steps(const MarkovParams& p) {
    if (p.step0_grammar_bitmask == nullptr) return 0;
    return (p.grammar_bitmask_steps == 0u) ? 1 : static_cast<int>(p.grammar_bitmask_steps);
}

__device__ __forceinline__ std::uint32_t effective_grammar_capacity(const MarkovParams& p) {
    return (p.step0_grammar_capacity > 0u) ? p.step0_grammar_capacity : p.request_capacity;
}

__device__ __forceinline__ bool is_req_grammar_active(
    const MarkovParams& p, unsigned req, int step, int eff_gram_steps, std::uint32_t gram_cap) {
    if (req >= gram_cap) return false;
    if (p.step0_grammar_active == nullptr) return true;
    const std::size_t gram_row =
        static_cast<std::size_t>(req) * static_cast<std::size_t>(eff_gram_steps) + static_cast<std::size_t>(step);
    std::uint32_t act = 0u;
    asm("ld.global.u8 %0, [%1];" : "=r"(act) : "l"(p.step0_grammar_active + gram_row));
    return act != 0u;
}

struct __align__(16) PrefetchGramRow {
    const std::uint32_t* ptr;
    std::int32_t avail;
    std::uint32_t mode;  // 0 = inactive, 1 = step0 bitmask, 2 = unguarded Plan, 3 = bitmap-guarded Plan
};
static_assert(sizeof(PrefetchGramRow) == sizeof(int4));

// Prefetch per-request grammar flags, pre-resolved Plan row pointers, and (for TP4/TP8 cached slices)
// CTA-local bitmask words into SMEM. For cached TP4/TP8 slices, each request's mask row pointer is
// resolved once into aliased `s_pf` (`s_ban`), plain chunks exit immediately after one `__syncthreads_or`,
// and active chunks cooperatively load only `tiles * 2` words with zero division and zero bank conflicts.
template <int GramCacheWords, int TileBatchCap>
__device__ __forceinline__ unsigned prefetch_grammar_chunk(
    const MarkovParams& p,
    const markov_detail::PlanTableDesc* s_plan_desc,
    const std::int8_t* s_plan_slot,
    const std::int32_t* s_plan_eff_row,
    const std::uint64_t* s_plan_stack,
    const TokenId* s_step_forced,
    bool step_any_forced,
    int tile_begin, int tiles, int req_base, int requests, int chunk_cap,
    int step, int eff_gram_steps, bool use_gram_smem,
    std::uint8_t* s_gram_active, const std::uint32_t** s_plan_mask_row, std::int32_t* s_plan_avail_words,
    int4* s_ban_scratch,
    std::uint32_t* s_gram_bm) {
    const int tid = static_cast<int>(threadIdx.x);
    const int active_b = min(chunk_cap, requests - req_base);
    const std::uint32_t gram_cap = effective_grammar_capacity(p);
    const int base_word = (p.base.vocab_begin >> 5) + tile_begin * 2;
    const int col_begin = tile_begin * kTileRows;
    const int col_end = min((tile_begin + tiles) * kTileRows, p.base.width);
    const int valid_words = (col_end > col_begin) ? ((col_end - col_begin + 31) >> 5) : 0;

    bool my_act = false;
    if constexpr (GramCacheWords > 0) {
        if (use_gram_smem) {
            const int cta_words = tiles * 2;
            if (chunk_cap <= 16) {
                // Single-barrier direct wave for B<=16 (16 reqs x <=10 words <= 160 threads, 0 division).
                const int local_req = tid & 15;
                const int w_local = tid >> 4;
                if (tiles > 0 && local_req < chunk_cap && w_local < cta_words) {
                    std::uint32_t word = 0xffffffffu;
                    if (local_req < active_b) {
                        const unsigned r = static_cast<unsigned>(req_base + local_req);
                        const bool is_forced = step_any_forced && (s_step_forced[r] >= 0);
                        if (!is_forced) {
                            const bool plan_managed =
                                (p.constraint_requests != nullptr) && (s_plan_slot[r] > -2);
                            const std::int32_t eff =
                                (p.constraint_requests != nullptr) ? s_plan_eff_row[r] : -1;
                            if (eff >= 0) {
                                markov_detail::PlanTableDesc tmp_desc;
                                const auto* desc = fetch_plan_desc(p, s_plan_desc, s_plan_slot, r, tmp_desc);
                                if (desc != nullptr) {
                                    const std::int32_t mid = __ldg(desc->mask_ids + eff);
                                    if (mid >= 0) {
                                        const int gw = base_word + w_local;
                                        word = (w_local < valid_words && gw < desc->global_mask_words)
                                                   ? __ldg(desc->masks +
                                                           static_cast<std::size_t>(mid) *
                                                               static_cast<std::size_t>(desc->global_mask_words) +
                                                           static_cast<std::size_t>(gw))
                                                   : 0u;
                                        if (w_local < valid_words && desc->bitmap_ext != nullptr) {
                                            word |= markov_detail::plan_bitmap_overlay_word(
                                                desc->bitmap_ext, eff, s_plan_stack[r], gw);
                                        }
                                        my_act = true;
                                    }
                                }
                            } else if (!plan_managed && step < eff_gram_steps &&
                                       is_req_grammar_active(p, r, step, eff_gram_steps, gram_cap)) {
                                const std::size_t step0_word_base =
                                    (p.step0_bitmask_is_sharded
                                         ? 0ull
                                         : static_cast<std::size_t>(p.base.vocab_begin >> 5)) +
                                    static_cast<std::size_t>(tile_begin) * 2ull;
                                const std::size_t gram_row =
                                    static_cast<std::size_t>(r) * static_cast<std::size_t>(eff_gram_steps) +
                                    static_cast<std::size_t>(step);
                                const std::uint32_t* row_ptr =
                                    p.step0_grammar_bitmask +
                                    gram_row * static_cast<std::size_t>(p.step0_bitmask_stride) +
                                    step0_word_base;
                                word = 0u;
                                if (w_local < valid_words) {
                                    asm("ld.global.u32 %0, [%1];" : "=r"(word) : "l"(row_ptr + w_local));
                                }
                                my_act = true;
                            }
                        }
                    }
                    s_gram_bm[w_local * TileBatchCap + local_req] = word;
                }
                return static_cast<unsigned>(__syncthreads_or(my_act));
            }
            auto* s_pf = reinterpret_cast<PrefetchGramRow*>(s_ban_scratch);
            if (tiles > 0 && tid < chunk_cap) {
                PrefetchGramRow pf{nullptr, 0, 0u};
                if (tid < active_b) {
                    const unsigned r = static_cast<unsigned>(req_base + tid);
                    const bool is_forced = step_any_forced && (s_step_forced[r] >= 0);
                    if (!is_forced) {
                        const bool plan_managed =
                            (p.constraint_requests != nullptr) && (s_plan_slot[r] > -2);
                        const std::int32_t eff =
                            (p.constraint_requests != nullptr) ? s_plan_eff_row[r] : -1;
                        if (eff >= 0) {
                            markov_detail::PlanTableDesc tmp_desc;
                            const auto* desc = fetch_plan_desc(p, s_plan_desc, s_plan_slot, r, tmp_desc);
                            if (desc != nullptr) {
                                const std::int32_t mid = __ldg(desc->mask_ids + eff);
                                if (mid >= 0) {
                                    const int avail = min(valid_words, desc->global_mask_words - base_word);
                                    if (avail > 0) {
                                        pf.ptr = desc->masks +
                                                 static_cast<std::size_t>(mid) *
                                                     static_cast<std::size_t>(desc->global_mask_words) +
                                                 static_cast<std::size_t>(base_word);
                                        pf.avail = avail;
                                    }
                                    pf.mode = markov_detail::plan_bitmap_row_has_guards(desc->bitmap_ext, eff)
                                                  ? 3u
                                                  : 2u;
                                    my_act = true;
                                }
                            }
                        } else if (!plan_managed && step < eff_gram_steps &&
                                   is_req_grammar_active(p, r, step, eff_gram_steps, gram_cap)) {
                            const std::size_t step0_word_base =
                                (p.step0_bitmask_is_sharded
                                     ? 0ull
                                     : static_cast<std::size_t>(p.base.vocab_begin >> 5)) +
                                static_cast<std::size_t>(tile_begin) * 2ull;
                            const std::size_t gram_row =
                                static_cast<std::size_t>(r) * static_cast<std::size_t>(eff_gram_steps) +
                                static_cast<std::size_t>(step);
                            pf.ptr = p.step0_grammar_bitmask +
                                     gram_row * static_cast<std::size_t>(p.step0_bitmask_stride) +
                                     step0_word_base;
                            pf.avail = valid_words;
                            pf.mode = 1u;
                            my_act = true;
                        }
                    }
                }
                s_pf[tid] = pf;
            }
            if (__syncthreads_or(my_act) == 0) {
                return 0u;
            }
            const int local_req = tid & (TileBatchCap - 1);
            const int w_base = tid >> 6;  // 0..3 for 256 threads, TileBatchCap == 64
            if (local_req < chunk_cap) {
                const PrefetchGramRow pf = s_pf[local_req];
                const markov_detail::PlanTableDesc* desc_g = nullptr;
                markov_detail::PlanTableDesc tmp_desc_g;
                std::int32_t eff_g = -1;
                std::uint64_t stk_g = 0ull;
                if (pf.mode == 3u) {
                    const unsigned r = static_cast<unsigned>(req_base + local_req);
                    desc_g = fetch_plan_desc(p, s_plan_desc, s_plan_slot, r, tmp_desc_g);
                    eff_g = s_plan_eff_row[r];
                    stk_g = s_plan_stack[r];
                }
                for (int w_local = w_base; w_local < cta_words; w_local += 4) {
                    std::uint32_t word = 0xffffffffu;
                    if (pf.mode >= 2u) {
                        word = (w_local < pf.avail) ? __ldg(pf.ptr + w_local) : 0u;
                        if (pf.mode == 3u && desc_g != nullptr && w_local < valid_words) {
                            word |= markov_detail::plan_bitmap_overlay_word(
                                desc_g->bitmap_ext, eff_g, stk_g, base_word + w_local);
                        }
                    } else if (pf.mode == 1u) {
                        word = 0u;
                        if (w_local < pf.avail) {
                            asm("ld.global.u32 %0, [%1];" : "=r"(word) : "l"(pf.ptr + w_local));
                        }
                    }
                    s_gram_bm[w_local * TileBatchCap + local_req] = word;
                }
            }
            __syncthreads();
            return 1u;
        }
    }

    if (tid < active_b) {
        const unsigned r = static_cast<unsigned>(req_base + tid);
        std::uint8_t mode = 0u;
        const std::uint32_t* plan_row = nullptr;
        int plan_avail = 0;
        const bool is_forced = step_any_forced && (s_step_forced[r] >= 0);
        if (tiles > 0 && !is_forced) {
            const bool plan_managed =
                (p.constraint_requests != nullptr) && (s_plan_slot[r] > -2);
            const std::int32_t eff =
                (p.constraint_requests != nullptr) ? s_plan_eff_row[r] : -1;
            if (eff >= 0) {
                markov_detail::PlanTableDesc tmp_desc;
                const auto* desc = fetch_plan_desc(p, s_plan_desc, s_plan_slot, r, tmp_desc);
                if (desc != nullptr) {
                    const std::int32_t mid = __ldg(desc->mask_ids + eff);
                    if (mid >= 0) {
                        const int avail = desc->global_mask_words - base_word;
                        if (avail > 0) {
                            plan_row = desc->masks +
                                       static_cast<std::size_t>(mid) *
                                           static_cast<std::size_t>(desc->global_mask_words) +
                                       static_cast<std::size_t>(base_word);
                            plan_avail = avail;
                        }
                        mode = markov_detail::plan_bitmap_row_has_guards(desc->bitmap_ext, eff) ? 3u : 2u;
                    }
                }
            } else if (!plan_managed && step < eff_gram_steps &&
                       is_req_grammar_active(p, r, step, eff_gram_steps, gram_cap)) {
                mode = 1u;
            }
        }
        s_gram_active[tid] = mode;
        s_plan_mask_row[tid] = plan_row;
        s_plan_avail_words[tid] = plan_avail;
        if (mode != 0u) my_act = true;
    }
    return static_cast<unsigned>(__syncthreads_or(my_act));
}

// Exact Dirac-delta q(v) = 1_{v == ftok} representation for Verify rejection sampling:
// - Owning shard: lse = {max=0.0f, sumexp=1.0f}, selected = 0.0f
// - Non-owning shards: lse = {max=-inf, sumexp=0.0f}, selected = -inf
// After TP allgather + merge_lse, global_lse_q = {0.0f, 1.0f}, q(ftok) = 1.0f, q(v != ftok) = 0.0f.
__device__ __forceinline__ void store_forced_q_stats(
    const MarkovParams& p, unsigned req, int step, TokenId ftok) {
    const bool owns = (ftok >= p.base.vocab_begin && ftok < p.base.vocab_begin + p.base.width);
    const LogSumExp lse = owns ? LogSumExp{0.0f, 1.0f} : markov_detail::empty_lse();
    const float sel = owns ? 0.0f : -CUDART_INF_F;
    markov_detail::store_q_stats(p.q_stats + (req * kDraftBlock + step) * 3, lse, sel);
}

struct __align__(16) DraftDrawKey {
    std::uint32_t k0;
    std::uint32_t k1;
    std::uint32_t k2;
    float inv_t_log2e;    // > 0: random (inv_temp * kLog2e); 0: greedy; < 0: forced random (q_logits only)
};
static_assert(sizeof(DraftDrawKey) == 16);

__device__ __forceinline__ DraftDrawKey load_draft_draw_key(
    const MarkovParams& p, const std::int32_t* q_logits_slot_ids, unsigned req, unsigned step,
    std::int32_t& out_q_slot) {
    out_q_slot = -1;
    const float temperature = request_draft_temperature(p, req);
    if (temperature == 0.0f) return {0u, 0u, 0u, 0.0f};
    const std::uint64_t seed = p.rng_seeds ? p.rng_seeds[req] : p.rng[req].seed;
    const std::uint64_t counter = p.rng_counters ? p.rng_counters[req] : p.rng[req].counter;
    const std::uint32_t anchor_pos = p.anchor_positions ? p.anchor_positions[req] : 0u;
    const Philox4 kw = philox4x32_10(0u, anchor_pos + 1u + step, kDomainDraft, static_cast<std::uint32_t>(counter), seed);
    std::int32_t q_slot = static_cast<std::int32_t>(req);
    if (q_logits_slot_ids != nullptr) {
        asm volatile("ld.global.s32 %0, [%1];" : "=r"(q_slot) : "l"(q_logits_slot_ids + req) : "memory");
    }
    if (q_slot < 0 || static_cast<std::uint32_t>(q_slot) >= p.q_logits_slab_capacity) {
        q_slot = -1;
    }
    out_q_slot = q_slot;
    const float inv_t_log2e = __fmul_rn(__fdiv_rn(1.0f, temperature), kLog2e);
    return {kw.v[0], kw.v[1], kw.v[2], inv_t_log2e};
}

__device__ __forceinline__ QPartial* cluster_partial(const MarkovParams& p, unsigned req,
                                                     unsigned cluster, unsigned use) {
    const auto half = (use & 1u) * static_cast<std::size_t>(p.request_capacity);
    return static_cast<QPartial*>(p.q_workspace) + (half + req) * kMarkovExchangeEntries + cluster;
}

__device__ __forceinline__ std::uint64_t* filt_hist_partial(
    const MarkovParams& p, unsigned slot_ci, unsigned cluster) {
    const std::size_t q_bytes =
        2u * static_cast<std::size_t>(markov_exchange_rows(p.request_capacity)) * sizeof(QPartial);
    auto* base = reinterpret_cast<std::uint64_t*>(static_cast<std::uint8_t*>(p.q_workspace) + q_bytes);
    return base + (static_cast<std::size_t>(slot_ci) * kMarkovExchangeEntries + cluster) * kFiltHistBins;
}

__device__ __forceinline__ std::int32_t resolve_req_q_slot(
    const MarkovParams& p, const std::int32_t* q_logits_slot_ids, unsigned req) {
    if (!p.write_q_logits || p.q_logits == nullptr) return -1;
    std::int32_t q_slot = static_cast<std::int32_t>(req);
    if (q_logits_slot_ids != nullptr) {
        asm volatile("ld.global.s32 %0, [%1];" : "=r"(q_slot) : "l"(q_logits_slot_ids + req) : "memory");
    }
    if (q_slot < 0 || static_cast<std::uint32_t>(q_slot) >= p.q_logits_slab_capacity) {
        return -1;
    }
    return q_slot;
}

// Load up to BN request embeddings from W1 into 128B-swizzled SMEM: 4 chunks of [BN, 64] BF16.
template <int BN>
__device__ __forceinline__ void load_embedding_swizzled(
    const MarkovParams& p, const TokenId* previous, unsigned req_base, unsigned batch, std::uint8_t* emb_smem) {
    // Only load active rows (unused padded WGMMA columns are never read!).
    const int active_b = min(BN, static_cast<int>(batch) - static_cast<int>(req_base));
    const int total_u4 = active_b * 32;
    for (int idx = static_cast<int>(threadIdx.x); idx < total_u4; idx += kThreads) {
        const int b = idx >> 5;           // 0..active_b-1
        const int vec = idx & 31;         // 0..31
        const int kc = vec >> 3;          // 0..3
        const int col16 = vec & 7;        // 0..7
        const unsigned r_idx = req_base + static_cast<unsigned>(b);
        const uint4 v =
            __ldg(reinterpret_cast<const uint4*>(p.w1 + static_cast<std::size_t>(previous[r_idx]) * kMarkovRank) + vec);
        *reinterpret_cast<uint4*>(emb_smem + kc * BN * 128 + swizzle_128b(b, col16 * 16)) = v;
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
}

// Compute W2[tiles64] @ E[BN]^T + base_logits -> cta_keys[req_base..req_base+BN-1] (+ cta_q).
template <int BN, bool Resident, bool Temperature, int GramCacheWords>
__device__ __forceinline__ void score_tiles_wgmma(
    const MarkovParams& p, const std::int32_t* q_logits_slot_ids,
    const markov_detail::PlanTableDesc* s_plan_desc, const std::int8_t* s_plan_slot,
    const std::int32_t* s_plan_eff_row, const std::uint64_t* s_plan_stack,
    const TokenId* s_step_forced, bool step_any_forced,
    const CUtensorMap& w2_map,
    std::uint8_t* w2_smem, std::uint64_t* stream_bars,
    const std::uint8_t* emb_smem, DraftDrawKey* s_draw_key, std::int32_t* s_draw_qslot, float* q_stage,
    int4* s_ban,
    std::uint8_t* s_gram_active, const std::uint32_t** s_plan_mask_row, std::int32_t* s_plan_avail_words,
    bool step_has_gram, bool gram_prefetched, bool prefetched_chunk_has_gram,
    bool has_more_chunks,
    unsigned* s_meta_flags, int* s_step_any_random,
    int tile_begin, int tiles, int req_base, int requests,
    int step, std::uint64_t* warp_keys, std::uint64_t* cta_keys, QAccum* warp_q, QAccum* cta_q) {
    const int tid = static_cast<int>(threadIdx.x);
    const int wg = tid >> 7;        // 0 or 1
    const int wg_tid = tid & 127;
    const int warp = tid >> 5;      // 0..7
    const int wg_warp = wg_tid >> 5;  // 0..3
    const int lane = tid & 31;
    const int g = lane >> 2;        // 0..7
    const int tl = lane & 3;        // 0..3
    const int r0 = wg_warp * 16 + g;

    constexpr int kTileBatchCap = Temperature ? kMaxTileBatchTemp : kMaxTileBatchGreedy;
    constexpr int kGroups = BN / 8;              // 1, 2, 4, or 8
    constexpr int kRegsPerThread = BN / 2;       // 4, 8, 16, or 32
    constexpr int kReqsPerThread = 2 * kGroups;  // 2, 4, 8, or 16

    auto* s_gram_bm = reinterpret_cast<std::uint32_t*>(warp_keys);
    const bool use_gram_smem = (GramCacheWords > 0) && (tiles * 2 <= GramCacheWords);
    bool chunk_has_gram = false;
    if (step_has_gram) {
        if (gram_prefetched) {
            chunk_has_gram = prefetched_chunk_has_gram;
        } else {
            chunk_has_gram = prefetch_grammar_chunk<GramCacheWords, kTileBatchCap>(
                p, s_plan_desc, s_plan_slot, s_plan_eff_row, s_plan_stack,
                s_step_forced, step_any_forced, tile_begin, tiles, req_base, requests, BN, step,
                effective_grammar_steps(p), use_gram_smem, s_gram_active, s_plan_mask_row, s_plan_avail_words,
                s_ban, s_gram_bm) != 0u;
        }
    }

    bool chunk_random = false;
    bool chunk_pure_random_no_ban = false;
    bool chunk_has_ban = false;
    bool chunk_has_ban_overflow = false;
    unsigned tile_ban_mask = 0u;
    bool chunk_has_forced = false;
    const bool want_q_global = Temperature && (p.q_stats != nullptr);
    const bool need_chunk_meta =
        Temperature || (p.dynamic_banned_tokens != nullptr) || step_any_forced;
    if (need_chunk_meta) {
        unsigned my_flags = 0u;
        if (tid < BN) {
            const int r = req_base + tid;
            TokenId ftok = -1;
            if (step_any_forced) {
                ftok = (r < requests) ? s_step_forced[r] : -1;
                if (ftok >= 0) my_flags |= 1u;
            }
            if (p.dynamic_banned_tokens != nullptr) {
                int4 b4 = make_int4(-1, -1, -1, -1);
                if (r < requests && ftok < 0 && tiles > 0) {
                    const std::int32_t* bp = p.dynamic_banned_tokens + static_cast<std::size_t>(r) * kDynamicBanWidth;
                    b4.x = markov_detail::ld_global_s32_coherent(bp + 0);
                    b4.y = markov_detail::ld_global_s32_coherent(bp + 1);
                    b4.z = markov_detail::ld_global_s32_coherent(bp + 2);
                    b4.w = markov_detail::ld_global_s32_coherent(bp + 3);
                    // Track exact per-tile ban bits (bits 16..31) so tiles without a banned token
                    // skip s_ban loads/compares and run the zero-overhead pure-random/greedy path.
                    const int cta_tok_begin = p.base.vocab_begin + tile_begin * kTileRows;
                    const int cta_tok_end = p.base.vocab_begin + min((tile_begin + tiles) * kTileRows, p.base.width);
                    auto mark_ban = [&](std::int32_t btok) {
                        if (btok >= cta_tok_begin && btok < cta_tok_end) {
                            const int rel_tile = (btok - cta_tok_begin) >> 6;
                            if (rel_tile < 16) {
                                my_flags |= (1u << (16 + rel_tile));
                            } else {
                                my_flags |= 2u;
                            }
                        }
                    };
                    mark_ban(b4.x);
                    mark_ban(b4.y);
                    mark_ban(b4.z);
                    mark_ban(b4.w);
                }
                s_ban[tid] = b4;
            }
            if constexpr (Temperature) {
                DraftDrawKey dk{0u, 0u, 0u, 0.0f};
                std::int32_t q_slot = -1;
                if (r < requests) {
                    if (ftok >= 0) {
                        if (p.write_q_logits && request_draft_temperature(p, static_cast<unsigned>(r)) != 0.0f) {
                            std::int32_t qs = r;
                            if (q_logits_slot_ids != nullptr) {
                                asm volatile("ld.global.s32 %0, [%1];"
                                             : "=r"(qs) : "l"(q_logits_slot_ids + r) : "memory");
                            }
                            if (qs < 0 || static_cast<std::uint32_t>(qs) >= p.q_logits_slab_capacity) {
                                qs = -1;
                            }
                            dk.inv_t_log2e = -1.0f;
                            q_slot = qs;
                        }
                    } else {
                        dk = load_draft_draw_key(p, q_logits_slot_ids, static_cast<unsigned>(r),
                                                 static_cast<unsigned>(step), q_slot);
                        if (dk.inv_t_log2e == 0.0f) {
                            my_flags |= 16u;
                        }
                    }
                }
                s_draw_key[tid] = dk;
                s_draw_qslot[tid] = q_slot;
                if (dk.inv_t_log2e != 0.0f) {
                    my_flags |= 4u;
                    if (ftok < 0) my_flags |= 8u;
                }
            }
        }
        // Race-free warp-level reduction into disjoint per-warp SMEM slots (BN <= 64 -> warps 0..1).
        if (warp < 2) {
            const unsigned w_flags = __reduce_or_sync(kFullMask, my_flags);
            if (lane == 0) s_meta_flags[warp] = w_flags;
        }
        __syncthreads();
        const unsigned all_flags = s_meta_flags[0] | ((BN > 32) ? s_meta_flags[1] : 0u);
        if constexpr (Temperature) {
            chunk_random = (all_flags & 4u) != 0u;
            if (tid == 0 && (all_flags & 8u) != 0u) *s_step_any_random = 1;
        }
        if (p.dynamic_banned_tokens != nullptr) {
            tile_ban_mask = all_flags >> 16;
            chunk_has_ban_overflow = (all_flags & 2u) != 0u;
            chunk_has_ban = (tile_ban_mask != 0u) || chunk_has_ban_overflow;
        }
        if (step_any_forced) chunk_has_forced = (all_flags & 1u) != 0u;
        if constexpr (Temperature) {
            chunk_pure_random_no_ban = chunk_random && !chunk_has_forced &&
                                       !chunk_has_gram && ((all_flags & 16u) == 0u);
        }
    }
    const bool want_q = want_q_global && chunk_random;

    float best_v[kReqsPerThread];
    int best_id[kReqsPerThread];
    std::uint32_t need_shift_mask = 0u;
    QAccum stats[Temperature ? kReqsPerThread : 1];
#pragma unroll
    for (int i = 0; i < kReqsPerThread; ++i) {
        best_v[i] = -CUDART_INF_F;
        best_id[i] = -1;
        if constexpr (Temperature) {
            stats[i] = {markov_detail::empty_lse(), -CUDART_INF_F};
        }
    }

    // Precompute embedding WGMMA base descriptors for the 4 K-chunks.
    std::uint64_t db_base[kKChunks];
#pragma unroll
    for (int kc = 0; kc < kKChunks; ++kc) {
        db_base[kc] = make_wgmma_desc_128b(emb_smem + kc * BN * 128);
    }

    // Streaming double-buffer state for TP1/TP2 (each WG owns 2 stages of 32 KiB).
    std::uint8_t* wg_buf = w2_smem + wg * 2 * kTileBytes;
    std::uint64_t* wg_bars = stream_bars + wg * 2;
    std::uint32_t bar_phase[2] = {0u, 0u};

    if constexpr (!Resident) {
        if (wg_tid == 0) {
            mbarrier_init(&wg_bars[0], 1u);
            mbarrier_init(&wg_bars[1], 1u);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
            if (wg < tiles) {
                mbarrier_arrive_expect_tx(&wg_bars[0], static_cast<std::uint32_t>(kTileBytes));
                tma_load_w2_tile64(wg_buf, &w2_map, (tile_begin + wg) * kTileRows, &wg_bars[0]);
            }
        }
        if (wg == 0) asm volatile("bar.sync 1, 128;" ::: "memory");
        else asm volatile("bar.sync 2, 128;" ::: "memory");
    }

    const int base_stride_rows = (p.base_req_stride_rows > 0) ? p.base_req_stride_rows : kDraftBlock;
    int iter = 0;
    for (int tile = wg; tile < tiles; tile += 2, ++iter) {
        const int cur_s = iter & 1;
        const std::uint8_t* tile_ptr = nullptr;
        if constexpr (Resident) {
            tile_ptr = w2_smem + tile * kTileBytes;
        } else {
            mbarrier_wait_parity(&wg_bars[cur_s], bar_phase[cur_s]);
            bar_phase[cur_s] ^= 1u;
            const int next_tile = tile + 2;
            if (next_tile < tiles && wg_tid == 0) {
                const int nxt_s = cur_s ^ 1;
                mbarrier_arrive_expect_tx(&wg_bars[nxt_s], static_cast<std::uint32_t>(kTileBytes));
                tma_load_w2_tile64(wg_buf + nxt_s * kTileBytes, &w2_map, (tile_begin + next_tile) * kTileRows,
                                   &wg_bars[nxt_s]);
            }
            tile_ptr = wg_buf + cur_s * kTileBytes;
        }

        float acc[kRegsPerThread];
        wgmma_fence();
#pragma unroll
        for (int kc = 0; kc < kKChunks; ++kc) {
            const std::uint64_t da = make_wgmma_desc_128b(tile_ptr + kc * 8192);
            const std::uint64_t db = db_base[kc];
            if (kc == 0) {
                wgmma_ss_markov<BN, 0>(da, db, acc);
            } else {
                wgmma_ss_markov<BN, 1>(da, db, acc);
            }
            wgmma_ss_markov<BN, 1>(da + 2, db + 2, acc);
            wgmma_ss_markov<BN, 1>(da + 4, db + 4, acc);
            wgmma_ss_markov<BN, 1>(da + 6, db + 6, acc);
        }
        wgmma_commit();

        const int col0 = (tile_begin + tile) * kTileRows + r0;
        const int col1 = col0 + 8;
        const bool ok0 = (col0 < p.base.width);
        const bool ok1 = (col1 < p.base.width);
        const int tok0 = p.base.vocab_begin + col0;
        const int tok1 = p.base.vocab_begin + col1;

        // 1) Compute 1-register 32-bit grammar mask BEFORE base_lo/base_hi become live
        //    (runs overlapped with in-flight WGMMA!).
        std::uint32_t gram_allow_bits = 0xffffffffu;
        if (chunk_has_gram && (ok0 || ok1)) {
            const int w_local = tile * 2 + (wg_warp >> 1);
            const int bit0 = r0 & 31;
            if constexpr (GramCacheWords > 0) {
                if (use_gram_smem) {
                    const std::uint32_t* smem_row = s_gram_bm + w_local * kTileBatchCap;
#pragma unroll
                    for (int idx = 0; idx < kReqsPerThread; ++idx) {
                        const int local_req = (idx >> 1) * 8 + tl * 2 + (idx & 1);
                        const std::uint32_t bm_word = smem_row[local_req];
                        const std::uint32_t allow2 =
                            ((bm_word >> bit0) & 1u) | (((bm_word >> (bit0 + 8)) & 1u) << 1);
                        gram_allow_bits &= ~((allow2 ^ 3u) << (idx * 2));
                    }
                } else {
                    const std::uint32_t* bm_step_base = nullptr;
                    std::size_t gram_step_stride = 0;
                    if (p.step0_grammar_bitmask != nullptr) {
                        const std::size_t eff_gs = static_cast<std::size_t>(effective_grammar_steps(p));
                        const std::size_t word_base =
                            (p.step0_bitmask_is_sharded ? 0ull : static_cast<std::size_t>(p.base.vocab_begin >> 5)) +
                            static_cast<std::size_t>(tile_begin) * 2ull;
                        gram_step_stride = eff_gs * static_cast<std::size_t>(p.step0_bitmask_stride);
                        bm_step_base =
                            p.step0_grammar_bitmask +
                            static_cast<std::size_t>(step) * static_cast<std::size_t>(p.step0_bitmask_stride) +
                            word_base + static_cast<std::size_t>(w_local);
                    }
#pragma unroll 1
                    for (int idx = 0; idx < kReqsPerThread; ++idx) {
                        const int local_req = (idx >> 1) * 8 + tl * 2 + (idx & 1);
                        const int req = req_base + local_req;
                        const std::uint8_t gmode = (req < requests) ? s_gram_active[local_req] : 0u;
                        if (gmode != 0u) {
                            std::uint32_t bm_word = 0u;
                            if (gmode >= 2u) {
                                if (w_local < s_plan_avail_words[local_req]) {
                                    bm_word = __ldg(s_plan_mask_row[local_req] + w_local);
                                }
                                if (gmode == 3u) {
                                    markov_detail::PlanTableDesc tmp_desc;
                                    const auto* desc = fetch_plan_desc(
                                        p, s_plan_desc, s_plan_slot, static_cast<unsigned>(req), tmp_desc);
                                    if (desc != nullptr) {
                                        const int gw = (p.base.vocab_begin >> 5) + tile_begin * 2 + w_local;
                                        bm_word |= markov_detail::plan_bitmap_overlay_word(
                                            desc->bitmap_ext, s_plan_eff_row[req], s_plan_stack[req], gw);
                                    }
                                }
                            } else {
                                asm("ld.global.u32 %0, [%1];"
                                    : "=r"(bm_word)
                                    : "l"(bm_step_base + static_cast<std::size_t>(req) * gram_step_stride));
                            }
                            const std::uint32_t allow2 =
                                ((bm_word >> bit0) & 1u) | (((bm_word >> (bit0 + 8)) & 1u) << 1);
                            gram_allow_bits &= ~((allow2 ^ 3u) << (idx * 2));
                        }
                    }
                }
            } else {
                const std::uint32_t* bm_step_base = nullptr;
                std::size_t gram_step_stride = 0;
                if (p.step0_grammar_bitmask != nullptr) {
                    const std::size_t eff_gs = static_cast<std::size_t>(effective_grammar_steps(p));
                    const std::size_t word_base =
                        (p.step0_bitmask_is_sharded ? 0ull : static_cast<std::size_t>(p.base.vocab_begin >> 5)) +
                        static_cast<std::size_t>(tile_begin) * 2ull;
                    gram_step_stride = eff_gs * static_cast<std::size_t>(p.step0_bitmask_stride);
                    bm_step_base = p.step0_grammar_bitmask +
                                   static_cast<std::size_t>(step) * static_cast<std::size_t>(p.step0_bitmask_stride) +
                                   word_base + static_cast<std::size_t>(w_local);
                }
#pragma unroll 2
                for (int idx = 0; idx < kReqsPerThread; ++idx) {
                    const int local_req = (idx >> 1) * 8 + tl * 2 + (idx & 1);
                    const int req = req_base + local_req;
                    const std::uint8_t gmode = (req < requests) ? s_gram_active[local_req] : 0u;
                    if (gmode != 0u) {
                        std::uint32_t bm_word = 0u;
                        if (gmode >= 2u) {
                            if (w_local < s_plan_avail_words[local_req]) {
                                bm_word = __ldg(s_plan_mask_row[local_req] + w_local);
                            }
                            if (gmode == 3u) {
                                markov_detail::PlanTableDesc tmp_desc;
                                const auto* desc = fetch_plan_desc(
                                    p, s_plan_desc, s_plan_slot, static_cast<unsigned>(req), tmp_desc);
                                if (desc != nullptr) {
                                    const int gw = (p.base.vocab_begin >> 5) + tile_begin * 2 + w_local;
                                    bm_word |= markov_detail::plan_bitmap_overlay_word(
                                        desc->bitmap_ext, s_plan_eff_row[req], s_plan_stack[req], gw);
                                }
                            }
                        } else {
                            asm("ld.global.u32 %0, [%1];"
                                : "=r"(bm_word)
                                : "l"(bm_step_base + static_cast<std::size_t>(req) * gram_step_stride));
                        }
                        const std::uint32_t allow2 =
                            ((bm_word >> bit0) & 1u) | (((bm_word >> (bit0 + 8)) & 1u) << 1);
                        gram_allow_bits &= ~((allow2 ^ 3u) << (idx * 2));
                    }
                }
            }
        }

        // 2) Overlap streaming coherent base_logits global loads directly with in-flight WGMMA!
        //    (Already ordered strictly after griddepcontrol.wait with memory clobber; .cs avoids L1/L2 pollution.)
        float base_lo[kReqsPerThread];
        float base_hi[kReqsPerThread];
#pragma unroll
        for (int grp = 0; grp < kGroups; ++grp) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int idx = grp * 2 + j;
                const int local_req = grp * 8 + tl * 2 + j;
                const int req = req_base + local_req;
                const std::uint32_t ab = (gram_allow_bits >> (idx * 2)) & 3u;
                if (req < requests && !(chunk_has_forced && s_step_forced[req] >= 0) && ab != 0u) {
                    const float* base =
                        p.base.data + static_cast<std::size_t>(req * base_stride_rows + step) * p.base.row_stride;
                    float v0 = -CUDART_INF_F;
                    float v1 = -CUDART_INF_F;
                    if (ok0 && (ab & 1u)) {
                        asm("ld.global.cs.f32 %0, [%1];" : "=f"(v0) : "l"(base + col0));
                    }
                    if (ok1 && (ab & 2u)) {
                        asm("ld.global.cs.f32 %0, [%1];" : "=f"(v1) : "l"(base + col1));
                    }
                    base_lo[idx] = v0;
                    base_hi[idx] = v1;
                } else {
                    base_lo[idx] = -CUDART_INF_F;
                    base_hi[idx] = -CUDART_INF_F;
                }
            }
        }
        wgmma_wait<0>();

        const bool tile_has_ban =
            chunk_has_ban && ((tile < 16) ? (((tile_ban_mask >> tile) & 1u) != 0u) : chunk_has_ban_overflow);

        if constexpr (Temperature) {
            if (chunk_pure_random_no_ban && !tile_has_ban) {
                float* w_stage = q_stage + warp * (8 * kQStageStride);
#pragma unroll
                for (int grp = 0; grp < kGroups; ++grp) {
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int idx = grp * 2 + j;
                        const int local_req = grp * 8 + tl * 2 + j;
                        const int req = req_base + local_req;
                        if (req < requests) {
                            const DraftDrawKey dk = s_draw_key[local_req];
                            const float lo = ok0 ? __fadd_rn(base_lo[idx], acc[grp * 4 + j]) : -CUDART_INF_F;
                            const float hi = ok1 ? __fadd_rn(base_hi[idx], acc[grp * 4 + j + 2]) : -CUDART_INF_F;
                            const float slo2 = ok0 ? __fmul_rn(lo, dk.inv_t_log2e) : -CUDART_INF_F;
                            const float shi2 = ok1 ? __fmul_rn(hi, dk.inv_t_log2e) : -CUDART_INF_F;
                            constexpr float kUnshiftedGumbelLimitBase2 = kUnshiftedGumbelLimit * kLog2e;
                            if ((ok0 && isfinite(lo) &&
                                 (!isfinite(slo2) || fabsf(slo2) > kUnshiftedGumbelLimitBase2)) ||
                                (ok1 && isfinite(hi) &&
                                 (!isfinite(shi2) || fabsf(shi2) > kUnshiftedGumbelLimitBase2))) {
                                need_shift_mask |= (1u << idx);
                            }
                            const bool v0 = ok0 && (slo2 != -CUDART_INF_F);
                            const bool v1 = ok1 && (shi2 != -CUDART_INF_F);
                            if (p.write_q_logits) {
                                const int r_off = (tl * 2 + j) * kQStageStride;
                                w_stage[r_off + g] = lo;
                                w_stage[r_off + g + 8] = hi;
                            }
                            if (want_q) {
                                accumulate_lse_pair_base2(stats[idx].lse, iter == 0,
                                                          v0 ? slo2 : -CUDART_INF_F,
                                                          v1 ? shi2 : -CUDART_INF_F);
                            }
                            const float g0 = fast_gumbel_base2_from_word(
                                fast_draft_word(static_cast<std::uint32_t>(tok0), dk.k0, dk.k1, dk.k2));
                            const float g1 = fast_gumbel_base2_from_word(
                                fast_draft_word(static_cast<std::uint32_t>(tok1), dk.k0, dk.k1, dk.k2));
                            const float sc0 = isfinite(slo2) ? __fadd_rn(slo2, g0) : slo2;
                            const float sc1 = isfinite(shi2) ? __fadd_rn(shi2, g1) : shi2;
                            if (v0 && (best_id[idx] < 0 || (!isnan(best_v[idx]) && !(sc0 <= best_v[idx])))) {
                                best_v[idx] = sc0;
                                best_id[idx] = tok0;
                                if (want_q) stats[idx].selected = slo2;
                            }
                            if (v1 && (best_id[idx] < 0 || (!isnan(best_v[idx]) && !(sc1 <= best_v[idx])))) {
                                best_v[idx] = sc1;
                                best_id[idx] = tok1;
                                if (want_q) stats[idx].selected = shi2;
                            }
                        }
                    }
                    if (p.write_q_logits) {
                        __syncwarp();
                        const int r_loc = lane >> 2;  // 0..7
                        const int q_loc = lane & 3;   // 0..3
                        const int local_req_s = grp * 8 + r_loc;
                        const int req_s = req_base + local_req_s;
                        if (req_s < requests) {
                            const std::int32_t q_slot_s = s_draw_qslot[local_req_s];
                            if (q_slot_s >= 0 &&
                                static_cast<std::uint32_t>(q_slot_s) < p.q_logits_slab_capacity) {
                                const int col_v4 = (tile_begin + tile) * kTileRows + wg_warp * 16 + q_loc * 4;
                                float* q_dst =
                                    p.q_logits +
                                    (static_cast<std::size_t>(q_slot_s) * kDraftBlock + step) * p.q_logits_stride +
                                    col_v4;
                                const float4 v4 =
                                    *reinterpret_cast<const float4*>(w_stage + r_loc * kQStageStride + q_loc * 4);
                                if (col_v4 + 3 < p.base.width) {
                                    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                                                 :: "l"(q_dst), "f"(v4.x), "f"(v4.y), "f"(v4.z), "f"(v4.w)
                                                 : "memory");
                                } else {
                                    if (col_v4 + 0 < p.base.width) asm volatile("st.global.cs.f32 [%0], %1;" :: "l"(q_dst + 0), "f"(v4.x) : "memory");
                                    if (col_v4 + 1 < p.base.width) asm volatile("st.global.cs.f32 [%0], %1;" :: "l"(q_dst + 1), "f"(v4.y) : "memory");
                                    if (col_v4 + 2 < p.base.width) asm volatile("st.global.cs.f32 [%0], %1;" :: "l"(q_dst + 2), "f"(v4.z) : "memory");
                                }
                            }
                        }
                        __syncwarp();
                    }
                }
            } else if (chunk_random) {
                float* w_stage = q_stage + warp * (8 * kQStageStride);
#pragma unroll
                for (int grp = 0; grp < kGroups; ++grp) {
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int idx = grp * 2 + j;
                        const int local_req = grp * 8 + tl * 2 + j;
                        const int req = req_base + local_req;
                        if (req < requests) {
                            const TokenId ftok = chunk_has_forced ? s_step_forced[req] : -1;
                            const DraftDrawKey dk = s_draw_key[local_req];
                            const bool is_dm_random = (dk.inv_t_log2e != 0.0f);
                            if (ftok >= 0) {
                                if (p.write_q_logits && is_dm_random) {
                                    const int r_off = (tl * 2 + j) * kQStageStride;
                                    w_stage[r_off + g] = (ok0 && tok0 == ftok) ? 0.0f : -CUDART_INF_F;
                                    w_stage[r_off + g + 8] = (ok1 && tok1 == ftok) ? 0.0f : -CUDART_INF_F;
                                }
                            } else {
                                bool ban0 = false;
                                bool ban1 = false;
                                if (tile_has_ban) {
                                    const int4 b4 = s_ban[local_req];
                                    ban0 = (tok0 == b4.x || tok0 == b4.y || tok0 == b4.z || tok0 == b4.w);
                                    ban1 = (tok1 == b4.x || tok1 == b4.y || tok1 == b4.z || tok1 == b4.w);
                                }
                                const bool eok0 = ok0 && !ban0 && (((gram_allow_bits >> (idx * 2)) & 1u) != 0u);
                                const bool eok1 = ok1 && !ban1 && (((gram_allow_bits >> (idx * 2 + 1)) & 1u) != 0u);
                                if (chunk_has_gram && !eok0 && !eok1) {
                                    if (p.write_q_logits && is_dm_random) {
                                        const int r_off = (tl * 2 + j) * kQStageStride;
                                        w_stage[r_off + g] = -CUDART_INF_F;
                                        w_stage[r_off + g + 8] = -CUDART_INF_F;
                                    }
                                } else {
                                    const float lo = eok0 ? __fadd_rn(base_lo[idx], acc[grp * 4 + j]) : -CUDART_INF_F;
                                    const float hi = eok1 ? __fadd_rn(base_hi[idx], acc[grp * 4 + j + 2]) : -CUDART_INF_F;
                                    if (is_dm_random) {
                                        const float slo2 = eok0 ? __fmul_rn(lo, dk.inv_t_log2e) : -CUDART_INF_F;
                                        const float shi2 = eok1 ? __fmul_rn(hi, dk.inv_t_log2e) : -CUDART_INF_F;
                                        constexpr float kUnshiftedGumbelLimitBase2 = kUnshiftedGumbelLimit * kLog2e;
                                        if ((eok0 && isfinite(lo) &&
                                             (!isfinite(slo2) || fabsf(slo2) > kUnshiftedGumbelLimitBase2)) ||
                                            (eok1 && isfinite(hi) &&
                                             (!isfinite(shi2) || fabsf(shi2) > kUnshiftedGumbelLimitBase2))) {
                                            need_shift_mask |= (1u << idx);
                                        }
                                        const bool v0 = eok0 && (slo2 != -CUDART_INF_F);
                                        const bool v1 = eok1 && (shi2 != -CUDART_INF_F);
                                        if (p.write_q_logits) {
                                            const int r_off = (tl * 2 + j) * kQStageStride;
                                            w_stage[r_off + g] = lo;
                                            w_stage[r_off + g + 8] = hi;
                                        }
                                        if (want_q) {
                                            accumulate_lse_pair_base2(stats[idx].lse, iter == 0,
                                                                      v0 ? slo2 : -CUDART_INF_F,
                                                                      v1 ? shi2 : -CUDART_INF_F);
                                        }
                                        // Branchless ILP-friendly Gumbel-max (zero BSSY/BSYNC warp divergence!).
                                        const float g0 = fast_gumbel_base2_from_word(
                                            fast_draft_word(static_cast<std::uint32_t>(tok0), dk.k0, dk.k1, dk.k2));
                                        const float g1 = fast_gumbel_base2_from_word(
                                            fast_draft_word(static_cast<std::uint32_t>(tok1), dk.k0, dk.k1, dk.k2));
                                        const float sc0 = isfinite(slo2) ? __fadd_rn(slo2, g0) : slo2;
                                        const float sc1 = isfinite(shi2) ? __fadd_rn(shi2, g1) : shi2;
                                        if (v0 && (best_id[idx] < 0 || (!isnan(best_v[idx]) && !(sc0 <= best_v[idx])))) {
                                            best_v[idx] = sc0;
                                            best_id[idx] = tok0;
                                            if (want_q) stats[idx].selected = slo2;
                                        }
                                        if (v1 && (best_id[idx] < 0 || (!isnan(best_v[idx]) && !(sc1 <= best_v[idx])))) {
                                            best_v[idx] = sc1;
                                            best_id[idx] = tok1;
                                            if (want_q) stats[idx].selected = shi2;
                                        }
                                    } else {
                                        const bool v0 = eok0 && (lo != -CUDART_INF_F);
                                        const bool v1 = eok1 && (hi != -CUDART_INF_F);
                                        if (v0 && (best_id[idx] < 0 || (!isnan(best_v[idx]) && !(lo <= best_v[idx])))) {
                                            best_v[idx] = lo;
                                            best_id[idx] = tok0;
                                        }
                                        if (v1 && (best_id[idx] < 0 || (!isnan(best_v[idx]) && !(hi <= best_v[idx])))) {
                                            best_v[idx] = hi;
                                            best_id[idx] = tok1;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if (p.write_q_logits) {
                        __syncwarp();
                        const int r_loc = lane >> 2;  // 0..7
                        const int q_loc = lane & 3;   // 0..3
                        const int local_req_s = grp * 8 + r_loc;
                        const int req_s = req_base + local_req_s;
                        if (req_s < requests) {
                            const float inv_s = s_draw_key[local_req_s].inv_t_log2e;
                            const std::int32_t q_slot_s = s_draw_qslot[local_req_s];
                            if (inv_s != 0.0f && q_slot_s >= 0 &&
                                static_cast<std::uint32_t>(q_slot_s) < p.q_logits_slab_capacity) {
                                const int col_v4 = (tile_begin + tile) * kTileRows + wg_warp * 16 + q_loc * 4;
                                float* q_dst =
                                    p.q_logits +
                                    (static_cast<std::size_t>(q_slot_s) * kDraftBlock + step) * p.q_logits_stride +
                                    col_v4;
                                const float4 v4 =
                                    *reinterpret_cast<const float4*>(w_stage + r_loc * kQStageStride + q_loc * 4);
                                if (col_v4 + 3 < p.base.width) {
                                    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                                                 :: "l"(q_dst), "f"(v4.x), "f"(v4.y), "f"(v4.z), "f"(v4.w)
                                                 : "memory");
                                } else {
                                    if (col_v4 + 0 < p.base.width) asm volatile("st.global.cs.f32 [%0], %1;" :: "l"(q_dst + 0), "f"(v4.x) : "memory");
                                    if (col_v4 + 1 < p.base.width) asm volatile("st.global.cs.f32 [%0], %1;" :: "l"(q_dst + 1), "f"(v4.y) : "memory");
                                    if (col_v4 + 2 < p.base.width) asm volatile("st.global.cs.f32 [%0], %1;" :: "l"(q_dst + 2), "f"(v4.z) : "memory");
                                }
                            }
                        }
                        __syncwarp();
                    }
                }
            } else {
                // Zero-overhead greedy fast loop inside Temperature kernel when all chunk requests are greedy/dg1!
#pragma unroll
                for (int grp = 0; grp < kGroups; ++grp) {
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int idx = grp * 2 + j;
                        const int local_req = grp * 8 + tl * 2 + j;
                        const int req = req_base + local_req;
                        if (req < requests) {
                            if (chunk_has_forced && s_step_forced[req] >= 0) continue;
                            bool ban0 = false;
                            bool ban1 = false;
                            if (tile_has_ban) {
                                const int4 b4 = s_ban[local_req];
                                ban0 = (tok0 == b4.x || tok0 == b4.y || tok0 == b4.z || tok0 == b4.w);
                                ban1 = (tok1 == b4.x || tok1 == b4.y || tok1 == b4.z || tok1 == b4.w);
                            }
                            const bool eok0 = ok0 && !ban0 && (((gram_allow_bits >> (idx * 2)) & 1u) != 0u);
                            const bool eok1 = ok1 && !ban1 && (((gram_allow_bits >> (idx * 2 + 1)) & 1u) != 0u);
                            const float lo = eok0 ? __fadd_rn(base_lo[idx], acc[grp * 4 + j]) : -CUDART_INF_F;
                            const float hi = eok1 ? __fadd_rn(base_hi[idx], acc[grp * 4 + j + 2]) : -CUDART_INF_F;
                            const bool v0 = eok0 && (lo != -CUDART_INF_F);
                            const bool v1 = eok1 && (hi != -CUDART_INF_F);
                            if (v0 && (best_id[idx] < 0 || (!isnan(best_v[idx]) && !(lo <= best_v[idx])))) {
                                best_v[idx] = lo;
                                best_id[idx] = tok0;
                            }
                            if (v1 && (best_id[idx] < 0 || (!isnan(best_v[idx]) && !(hi <= best_v[idx])))) {
                                best_v[idx] = hi;
                                best_id[idx] = tok1;
                            }
                        }
                    }
                }
            }
        } else {
#pragma unroll
            for (int grp = 0; grp < kGroups; ++grp) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int idx = grp * 2 + j;
                    const int local_req = grp * 8 + tl * 2 + j;
                    const int req = req_base + local_req;
                    if (req < requests) {
                        if (chunk_has_forced && s_step_forced[req] >= 0) continue;
                        bool ban0 = false;
                        bool ban1 = false;
                        if (tile_has_ban) {
                            const int4 b4 = s_ban[local_req];
                            ban0 = (tok0 == b4.x || tok0 == b4.y || tok0 == b4.z || tok0 == b4.w);
                            ban1 = (tok1 == b4.x || tok1 == b4.y || tok1 == b4.z || tok1 == b4.w);
                        }
                        const bool eok0 = ok0 && !ban0 && (((gram_allow_bits >> (idx * 2)) & 1u) != 0u);
                        const bool eok1 = ok1 && !ban1 && (((gram_allow_bits >> (idx * 2 + 1)) & 1u) != 0u);
                        const float lo = eok0 ? __fadd_rn(base_lo[idx], acc[grp * 4 + j]) : -CUDART_INF_F;
                        const float hi = eok1 ? __fadd_rn(base_hi[idx], acc[grp * 4 + j + 2]) : -CUDART_INF_F;
                        const bool v0 = eok0 && (lo != -CUDART_INF_F);
                        const bool v1 = eok1 && (hi != -CUDART_INF_F);
                        if (v0 && (best_id[idx] < 0 || (!isnan(best_v[idx]) && !(lo <= best_v[idx])))) {
                            best_v[idx] = lo;
                            best_id[idx] = tok0;
                        }
                        if (v1 && (best_id[idx] < 0 || (!isnan(best_v[idx]) && !(hi <= best_v[idx])))) {
                            best_v[idx] = hi;
                            best_id[idx] = tok1;
                        }
                    }
                }
            }
        }
    }

    // s_gram_bm & s_draw share SMEM with warp_keys, and q_stage & s_ban share SMEM with warp_q:
    // synchronize before warp_keys / warp_q writes whenever any aliased tile buffer was used.
    const bool need_alias_sync =
        ((GramCacheWords > 0) && chunk_has_gram && use_gram_smem) ||
        (Temperature && (chunk_random || (chunk_has_ban && want_q)));
    if (need_alias_sync) {
        __syncthreads();
    }
    // Note: q_logits GPU fence for all-masked fallback is issued once per step right before
    // cluster.sync() ONLY when at least one active request has cta_keys[req] == kEmptyKey.

    std::uint64_t best[kReqsPerThread];
#pragma unroll
    for (int i = 0; i < kReqsPerThread; ++i) {
        std::uint64_t k = (best_id[i] >= 0)
                              ? make_key(__float_as_uint(best_v[i]), static_cast<std::uint32_t>(best_id[i]))
                              : kEmptyKey;
        if constexpr (Temperature) {
            if ((need_shift_mask & (1u << i)) != 0u) {
                k = key_max(k, kShiftNeededKey);
            }
        }
        best[i] = k;
    }

    // Warp reduction across g = 0..7 (offsets 16, 8, 4).
    // Keep outer offset loop rolled (#pragma unroll 1) to slash L1 I-cache footprint by 3x while
    // keeping register arrays compile-time indexed in the inner loop.
    if (want_q) {
#pragma unroll 1
        for (int offset = 16; offset >= 4; offset >>= 1) {
#pragma unroll
            for (int i = 0; i < kReqsPerThread; ++i) {
                const auto other_key = __shfl_xor_sync(kFullMask, best[i], offset);
                const float sel = __shfl_xor_sync(kFullMask, stats[i].selected, offset);
                const float mx = __shfl_xor_sync(kFullMask, stats[i].lse.max, offset);
                const float se = __shfl_xor_sync(kFullMask, stats[i].lse.sumexp, offset);
                stats[i].lse = fast_merge_lse_pair_base2(stats[i].lse, {mx, se});
                if (other_key > best[i]) stats[i].selected = sel;
                best[i] = key_max(best[i], other_key);
            }
        }
    } else {
#pragma unroll
        for (int offset = 16; offset >= 4; offset >>= 1) {
#pragma unroll
            for (int i = 0; i < kReqsPerThread; ++i) {
                const auto other_key = __shfl_xor_sync(kFullMask, best[i], offset);
                best[i] = key_max(best[i], other_key);
            }
        }
    }

    if (g == 0) {
#pragma unroll
        for (int grp = 0; grp < kGroups; ++grp) {
            const int c0 = grp * 8 + tl * 2;
            warp_keys[warp * BN + c0] = best[grp * 2 + 0];
            warp_keys[warp * BN + c0 + 1] = best[grp * 2 + 1];
            if (want_q) {
                warp_q[warp * BN + c0] = stats[grp * 2 + 0];
                warp_q[warp * BN + c0 + 1] = stats[grp * 2 + 1];
            }
        }
    }
    __syncthreads();

    if (tid < BN && req_base + tid < requests) {
        std::uint64_t key = warp_keys[tid];
        if (want_q) {
            QAccum q = warp_q[tid];
#pragma unroll
            for (int w = 1; w < kWarps; ++w) {
                const int local = w * BN + tid;
                const auto other_key = warp_keys[local];
                const auto other_q = warp_q[local];
                q.lse = fast_merge_lse_pair_base2(q.lse, other_q.lse);
                if (other_key > key) q.selected = other_q.selected;
                key = key_max(key, other_key);
            }
            cta_q[req_base + tid] = q;
        } else {
#pragma unroll
            for (int w = 1; w < kWarps; ++w) {
                key = key_max(key, warp_keys[w * BN + tid]);
            }
        }
        cta_keys[req_base + tid] = key;
    }
    if (has_more_chunks) {
        __syncthreads();
    }
}

struct ShiftGramRow {
    const std::uint32_t* mask_ptr;
    const std::int32_t* bitmap_ext;
    int avail_words;
    std::uint8_t mode;
};

// Shifted rescan chunk helper (BN = 8) used when Pass 1 detects scaling overflow or
// |scaled_logit| > kUnshiftedGumbelLimit. Recomputes exact W2 @ E^T + base_logits with
// identical grammar/ban masks to find global finite raw_max (Pass 2) and then execute
// shifted Gumbel-max + shifted Q-LSE accumulation (Pass 3).
template <bool Resident>
__device__ __noinline__ void score_shifted_wgmma_chunk(
    const MarkovParams& p, const std::int32_t* q_logits_slot_ids,
    const markov_detail::PlanTableDesc* s_plan_desc, const std::int8_t* s_plan_slot,
    const std::int32_t* s_plan_eff_row, const std::uint64_t* s_plan_stack,
    const CUtensorMap& w2_map, std::uint8_t* w2_smem, std::uint64_t* stream_bars,
    std::uint8_t* emb_smem, const TokenId* previous,
    const std::uint16_t* req_list, int chunk_count,
    bool find_raw_max, const float* s_raw_shift,
    bool step_has_gram, int eff_gram_steps,
    int tile_begin, int tiles, int step,
    DraftDrawKey* s_draw_key, int4* s_ban, ShiftGramRow* s_sgram,
    std::uint64_t* warp_keys, std::uint64_t* cta_keys, QAccum* warp_q, QAccum* cta_q,
    bool want_q,
    const float* filt_delta_cut = nullptr, const std::uint8_t* filt_use_shift = nullptr,
    float* filt_hist_sum = nullptr, std::uint32_t* filt_hist_cnt = nullptr,
    float hist_delta_min_p = 1e9f) {
    constexpr int BN = 8;
    constexpr int kRegsPerThread = 4;
    constexpr int kReqsPerThread = 2;

    const int tid = static_cast<int>(threadIdx.x);
    const int wg = tid >> 7;
    const int wg_tid = tid & 127;
    const int warp = tid >> 5;
    const int wg_warp = wg_tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tl = lane & 3;
    const int r0 = wg_warp * 16 + g;

    // 1) Load 128B-swizzled embeddings for the <= 8 shifted requests in this chunk.
    const int total_u4 = chunk_count * 32;
    for (int idx = tid; idx < total_u4; idx += kThreads) {
        const int b = idx >> 5;
        const int vec = idx & 31;
        const int kc = vec >> 3;
        const int col16 = vec & 7;
        const unsigned r_idx = static_cast<unsigned>(req_list[b]);
        const uint4 v =
            __ldg(reinterpret_cast<const uint4*>(p.w1 + static_cast<std::size_t>(previous[r_idx]) * kMarkovRank) + vec);
        *reinterpret_cast<uint4*>(emb_smem + kc * BN * 128 + swizzle_128b(b, col16 * 16)) = v;
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");

    // 2) Load per-request dynamic bans, draw keys, and grammar row descriptors.
    if (tid < BN) {
        int4 b4 = make_int4(-1, -1, -1, -1);
        DraftDrawKey dk{0u, 0u, 0u, 0.0f};
        ShiftGramRow gr{nullptr, nullptr, 0, 0u};
        if (tid < chunk_count) {
            const unsigned r = static_cast<unsigned>(req_list[tid]);
            if (p.dynamic_banned_tokens != nullptr) {
                const std::int32_t* bp = p.dynamic_banned_tokens + static_cast<std::size_t>(r) * kDynamicBanWidth;
                b4.x = markov_detail::ld_global_s32_coherent(bp + 0);
                b4.y = markov_detail::ld_global_s32_coherent(bp + 1);
                b4.z = markov_detail::ld_global_s32_coherent(bp + 2);
                b4.w = markov_detail::ld_global_s32_coherent(bp + 3);
            }
            if (!find_raw_max) {
                std::int32_t dummy_qslot = -1;
                dk = load_draft_draw_key(p, q_logits_slot_ids, r, static_cast<unsigned>(step), dummy_qslot);
            }
            if (step_has_gram && tiles > 0) {
                const int base_word = (p.base.vocab_begin >> 5) + tile_begin * 2;
                const int valid_words = max(0, ((p.base.width + 31) >> 5) - tile_begin * 2);
                const std::uint32_t gram_cap = effective_grammar_capacity(p);
                const bool plan_managed = (p.constraint_requests != nullptr) && (s_plan_slot[r] > -2);
                const std::int32_t eff = (p.constraint_requests != nullptr) ? s_plan_eff_row[r] : -1;
                if (eff >= 0) {
                    markov_detail::PlanTableDesc tmp_desc;
                    const auto* desc = fetch_plan_desc(p, s_plan_desc, s_plan_slot, r, tmp_desc);
                    if (desc != nullptr) {
                        const std::int32_t mid = __ldg(desc->mask_ids + eff);
                        if (mid >= 0) {
                            const int avail = desc->global_mask_words - base_word;
                            if (avail > 0) {
                                gr.mask_ptr = desc->masks +
                                              static_cast<std::size_t>(mid) *
                                                  static_cast<std::size_t>(desc->global_mask_words) +
                                              static_cast<std::size_t>(base_word);
                                gr.avail_words = avail;
                            }
                            gr.bitmap_ext = desc->bitmap_ext;
                            gr.mode = markov_detail::plan_bitmap_row_has_guards(desc->bitmap_ext, eff) ? 3u : 2u;
                        }
                    }
                } else if (!plan_managed && step < eff_gram_steps &&
                           is_req_grammar_active(p, r, step, eff_gram_steps, gram_cap)) {
                    const std::size_t word_base =
                        (p.step0_bitmask_is_sharded ? 0ull : static_cast<std::size_t>(p.base.vocab_begin >> 5)) +
                        static_cast<std::size_t>(tile_begin) * 2ull;
                    const std::size_t gram_row =
                        static_cast<std::size_t>(r) * static_cast<std::size_t>(eff_gram_steps) +
                        static_cast<std::size_t>(step);
                    gr.mask_ptr = p.step0_grammar_bitmask +
                                  gram_row * static_cast<std::size_t>(p.step0_bitmask_stride) +
                                  word_base;
                    gr.avail_words = valid_words;
                    gr.mode = 1u;
                }
            }
        }
        s_ban[tid] = b4;
        s_draw_key[tid] = dk;
        s_sgram[tid] = gr;
    }
    __syncthreads();

    float best_v[kReqsPerThread];
    int best_id[kReqsPerThread];
    QAccum stats[kReqsPerThread];
#pragma unroll
    for (int i = 0; i < kReqsPerThread; ++i) {
        best_v[i] = -CUDART_INF_F;
        best_id[i] = -1;
        stats[i] = {markov_detail::empty_lse(), -CUDART_INF_F};
    }

    std::uint64_t db_base[kKChunks];
#pragma unroll
    for (int kc = 0; kc < kKChunks; ++kc) {
        db_base[kc] = make_wgmma_desc_128b(emb_smem + kc * BN * 128);
    }

    std::uint8_t* wg_buf = w2_smem + wg * 2 * kTileBytes;
    std::uint64_t* wg_bars = stream_bars + wg * 2;
    std::uint32_t bar_phase[2] = {0u, 0u};

    if constexpr (!Resident) {
        if (wg_tid == 0) {
            mbarrier_init(&wg_bars[0], 1u);
            mbarrier_init(&wg_bars[1], 1u);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
            if (wg < tiles) {
                mbarrier_arrive_expect_tx(&wg_bars[0], static_cast<std::uint32_t>(kTileBytes));
                tma_load_w2_tile64(wg_buf, &w2_map, (tile_begin + wg) * kTileRows, &wg_bars[0]);
            }
        }
        if (wg == 0) asm volatile("bar.sync 1, 128;" ::: "memory");
        else asm volatile("bar.sync 2, 128;" ::: "memory");
    }

    const int base_stride_rows = (p.base_req_stride_rows > 0) ? p.base_req_stride_rows : kDraftBlock;
    int iter = 0;
    for (int tile = wg; tile < tiles; tile += 2, ++iter) {
        const int cur_s = iter & 1;
        const std::uint8_t* tile_ptr = nullptr;
        if constexpr (Resident) {
            tile_ptr = w2_smem + tile * kTileBytes;
        } else {
            mbarrier_wait_parity(&wg_bars[cur_s], bar_phase[cur_s]);
            bar_phase[cur_s] ^= 1u;
            const int next_tile = tile + 2;
            if (next_tile < tiles && wg_tid == 0) {
                const int nxt_s = cur_s ^ 1;
                mbarrier_arrive_expect_tx(&wg_bars[nxt_s], static_cast<std::uint32_t>(kTileBytes));
                tma_load_w2_tile64(wg_buf + nxt_s * kTileBytes, &w2_map, (tile_begin + next_tile) * kTileRows,
                                   &wg_bars[nxt_s]);
            }
            tile_ptr = wg_buf + cur_s * kTileBytes;
        }

        float acc[kRegsPerThread];
        wgmma_fence();
#pragma unroll
        for (int kc = 0; kc < kKChunks; ++kc) {
            const std::uint64_t da = make_wgmma_desc_128b(tile_ptr + kc * 8192);
            const std::uint64_t db = db_base[kc];
            if (kc == 0) wgmma_ss_markov<BN, 0>(da, db, acc);
            else wgmma_ss_markov<BN, 1>(da, db, acc);
            wgmma_ss_markov<BN, 1>(da + 2, db + 2, acc);
            wgmma_ss_markov<BN, 1>(da + 4, db + 4, acc);
            wgmma_ss_markov<BN, 1>(da + 6, db + 6, acc);
        }
        wgmma_commit();

        const int col0 = (tile_begin + tile) * kTileRows + r0;
        const int col1 = col0 + 8;
        const bool ok0 = (col0 < p.base.width);
        const bool ok1 = (col1 < p.base.width);
        const int tok0 = p.base.vocab_begin + col0;
        const int tok1 = p.base.vocab_begin + col1;
        const int w_local = tile * 2 + (wg_warp >> 1);
        const int bit0 = r0 & 31;

        float base_lo[kReqsPerThread];
        float base_hi[kReqsPerThread];
        std::uint32_t allow_mask = 0u;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int local_req = tl * 2 + j;
            bool g0 = ok0;
            bool g1 = ok1;
            if (local_req < chunk_count) {
                const unsigned req = static_cast<unsigned>(req_list[local_req]);
                const ShiftGramRow gr = s_sgram[local_req];
                if (gr.mode != 0u && (ok0 || ok1)) {
                    std::uint32_t bm_word = 0u;
                    if (gr.mode >= 2u) {
                        if (w_local < gr.avail_words) bm_word = __ldg(gr.mask_ptr + w_local);
                        if (gr.mode == 3u && gr.bitmap_ext != nullptr) {
                            const int gw = (p.base.vocab_begin >> 5) + tile_begin * 2 + w_local;
                            bm_word |= markov_detail::plan_bitmap_overlay_word(
                                gr.bitmap_ext, s_plan_eff_row[req], s_plan_stack[req], gw);
                        }
                    } else if (w_local < gr.avail_words) {
                        asm("ld.global.u32 %0, [%1];" : "=r"(bm_word) : "l"(gr.mask_ptr + w_local));
                    }
                    g0 = g0 && (((bm_word >> bit0) & 1u) != 0u);
                    g1 = g1 && (((bm_word >> (bit0 + 8)) & 1u) != 0u);
                }
                const int4 b4 = s_ban[local_req];
                if (tok0 == b4.x || tok0 == b4.y || tok0 == b4.z || tok0 == b4.w) g0 = false;
                if (tok1 == b4.x || tok1 == b4.y || tok1 == b4.z || tok1 == b4.w) g1 = false;
                if (g0) allow_mask |= (1u << (j * 2));
                if (g1) allow_mask |= (1u << (j * 2 + 1));
                const float* base =
                    p.base.data + static_cast<std::size_t>(req * base_stride_rows + step) * p.base.row_stride;
                float v0 = -CUDART_INF_F;
                float v1 = -CUDART_INF_F;
                if (g0) asm("ld.global.cs.f32 %0, [%1];" : "=f"(v0) : "l"(base + col0));
                if (g1) asm("ld.global.cs.f32 %0, [%1];" : "=f"(v1) : "l"(base + col1));
                base_lo[j] = v0;
                base_hi[j] = v1;
            } else {
                base_lo[j] = -CUDART_INF_F;
                base_hi[j] = -CUDART_INF_F;
            }
        }
        wgmma_wait<0>();

#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int local_req = tl * 2 + j;
            if (local_req >= chunk_count) continue;
            const bool eok0 = ((allow_mask >> (j * 2)) & 1u) != 0u;
            const bool eok1 = ((allow_mask >> (j * 2 + 1)) & 1u) != 0u;
            const float lo = eok0 ? __fadd_rn(base_lo[j], acc[j]) : -CUDART_INF_F;
            const float hi = eok1 ? __fadd_rn(base_hi[j], acc[j + 2]) : -CUDART_INF_F;
            if (find_raw_max) {
                if (eok0 && isfinite(lo) && (best_id[j] < 0 || lo > best_v[j])) {
                    best_v[j] = lo;
                    best_id[j] = tok0;
                }
                if (eok1 && isfinite(hi) && (best_id[j] < 0 || hi > best_v[j])) {
                    best_v[j] = hi;
                    best_id[j] = tok1;
                }
            } else if (filt_hist_sum != nullptr) {
                const unsigned req = static_cast<unsigned>(req_list[local_req]);
                const float raw_max = s_raw_shift[req];
                const DraftDrawKey dk = s_draw_key[local_req];
                const float inv_t = __fmul_rn(dk.inv_t_log2e, kLn2);
                if (eok0 && isfinite(lo)) {
                    const float delta = fmaxf(0.0f, __fmul_rn(__fsub_rn(raw_max, lo), inv_t));
                    if (delta <= hist_delta_min_p || lo >= raw_max) {
                        const int bin = min(kFiltHistBins - 1, max(0, static_cast<int>(delta * kFiltHistInvBinWidth)));
                        const float w = ex2_approx(-__fmul_rn(delta, kLog2e));
                        atomicAdd(filt_hist_sum + bin, w);
                        atomicAdd(filt_hist_cnt + bin, 1u);
                    }
                }
                if (eok1 && isfinite(hi)) {
                    const float delta = fmaxf(0.0f, __fmul_rn(__fsub_rn(raw_max, hi), inv_t));
                    if (delta <= hist_delta_min_p || hi >= raw_max) {
                        const int bin = min(kFiltHistBins - 1, max(0, static_cast<int>(delta * kFiltHistInvBinWidth)));
                        const float w = ex2_approx(-__fmul_rn(delta, kLog2e));
                        atomicAdd(filt_hist_sum + bin, w);
                        atomicAdd(filt_hist_cnt + bin, 1u);
                    }
                }
            } else {
                const unsigned req = static_cast<unsigned>(req_list[local_req]);
                const float raw_shift = s_raw_shift[req];
                const DraftDrawKey dk = s_draw_key[local_req];
                bool k0 = eok0;
                bool k1 = eok1;
                bool do_shift = true;
                if (filt_delta_cut != nullptr) {
                    const float dcut = filt_delta_cut[local_req];
                    const float inv_t = __fmul_rn(dk.inv_t_log2e, kLn2);
                    k0 = eok0 && isfinite(lo) && (lo >= raw_shift || __fmul_rn(__fsub_rn(raw_shift, lo), inv_t) <= dcut);
                    k1 = eok1 && isfinite(hi) && (hi >= raw_shift || __fmul_rn(__fsub_rn(raw_shift, hi), inv_t) <= dcut);
                    do_shift = (filt_use_shift == nullptr) || (filt_use_shift[local_req] != 0u);
                    const std::int32_t q_slot = resolve_req_q_slot(p, q_logits_slot_ids, req);
                    if (q_slot >= 0) {
                        float* q_row = p.q_logits +
                                       (static_cast<std::size_t>(q_slot) * kDraftBlock + step) * p.q_logits_stride;
                        if (!k0 && col0 < p.base.width) q_row[col0] = -CUDART_INF_F;
                        if (!k1 && col1 < p.base.width) q_row[col1] = -CUDART_INF_F;
                    }
                }
                const float slo2 =
                    k0 ? (isfinite(lo) ? (do_shift ? __fmul_rn(__fsub_rn(lo, raw_shift), dk.inv_t_log2e)
                                                   : __fmul_rn(lo, dk.inv_t_log2e))
                                       : lo)
                       : -CUDART_INF_F;
                const float shi2 =
                    k1 ? (isfinite(hi) ? (do_shift ? __fmul_rn(__fsub_rn(hi, raw_shift), dk.inv_t_log2e)
                                                   : __fmul_rn(hi, dk.inv_t_log2e))
                                       : hi)
                       : -CUDART_INF_F;
                const bool v0 = k0 && (slo2 != -CUDART_INF_F);
                const bool v1 = k1 && (shi2 != -CUDART_INF_F);
                if (want_q) {
                    accumulate_lse_pair_base2(stats[j].lse, iter == 0,
                                              v0 ? slo2 : -CUDART_INF_F,
                                              v1 ? shi2 : -CUDART_INF_F);
                }
                const float g0 = fast_gumbel_base2_from_word(
                    fast_draft_word(static_cast<std::uint32_t>(tok0), dk.k0, dk.k1, dk.k2));
                const float g1 = fast_gumbel_base2_from_word(
                    fast_draft_word(static_cast<std::uint32_t>(tok1), dk.k0, dk.k1, dk.k2));
                const float sc0 = isfinite(slo2) ? __fadd_rn(slo2, g0) : slo2;
                const float sc1 = isfinite(shi2) ? __fadd_rn(shi2, g1) : shi2;
                if (v0 && (best_id[j] < 0 || (!isnan(best_v[j]) && !(sc0 <= best_v[j])))) {
                    best_v[j] = sc0;
                    best_id[j] = tok0;
                    if (want_q) stats[j].selected = slo2;
                }
                if (v1 && (best_id[j] < 0 || (!isnan(best_v[j]) && !(sc1 <= best_v[j])))) {
                    best_v[j] = sc1;
                    best_id[j] = tok1;
                    if (want_q) stats[j].selected = shi2;
                }
            }
        }
    }

    __syncthreads();
    if (filt_hist_sum != nullptr) {
        return;
    }

    std::uint64_t best[kReqsPerThread];
#pragma unroll
    for (int i = 0; i < kReqsPerThread; ++i) {
        best[i] = (best_id[i] >= 0)
                      ? make_key(__float_as_uint(best_v[i]), static_cast<std::uint32_t>(best_id[i]))
                      : kEmptyKey;
    }

    const bool reduce_q = (!find_raw_max) && want_q;
    if (reduce_q) {
#pragma unroll 1
        for (int offset = 16; offset >= 4; offset >>= 1) {
#pragma unroll
            for (int i = 0; i < kReqsPerThread; ++i) {
                const auto other_key = __shfl_xor_sync(kFullMask, best[i], offset);
                const float sel = __shfl_xor_sync(kFullMask, stats[i].selected, offset);
                const float mx = __shfl_xor_sync(kFullMask, stats[i].lse.max, offset);
                const float se = __shfl_xor_sync(kFullMask, stats[i].lse.sumexp, offset);
                stats[i].lse = fast_merge_lse_pair_base2(stats[i].lse, {mx, se});
                if (other_key > best[i]) stats[i].selected = sel;
                best[i] = key_max(best[i], other_key);
            }
        }
    } else {
#pragma unroll
        for (int offset = 16; offset >= 4; offset >>= 1) {
#pragma unroll
            for (int i = 0; i < kReqsPerThread; ++i) {
                const auto other_key = __shfl_xor_sync(kFullMask, best[i], offset);
                best[i] = key_max(best[i], other_key);
            }
        }
    }

    if (g == 0) {
        const int c0 = tl * 2;
        warp_keys[warp * BN + c0] = best[0];
        warp_keys[warp * BN + c0 + 1] = best[1];
        if (reduce_q) {
            warp_q[warp * BN + c0] = stats[0];
            warp_q[warp * BN + c0 + 1] = stats[1];
        }
    }
    __syncthreads();

    if (tid < chunk_count) {
        const unsigned req = static_cast<unsigned>(req_list[tid]);
        std::uint64_t key = warp_keys[tid];
        if (reduce_q) {
            QAccum q = warp_q[tid];
#pragma unroll
            for (int w = 1; w < kWarps; ++w) {
                const int local = w * BN + tid;
                const auto other_key = warp_keys[local];
                const auto other_q = warp_q[local];
                q.lse = fast_merge_lse_pair_base2(q.lse, other_q.lse);
                if (other_key > key) q.selected = other_q.selected;
                key = key_max(key, other_key);
            }
            cta_q[req] = q;
        } else {
#pragma unroll
            for (int w = 1; w < kWarps; ++w) {
                key = key_max(key, warp_keys[w * BN + tid]);
            }
        }
        cta_keys[req] = key;
    }
    __syncthreads();
}

// Fast L2-resident float4 scan of CTA's disjoint q_logits slice for filtered draft sampling.
__device__ __noinline__ void filt_qlogits_find_raw_max(
    const MarkovParams& p, std::int32_t q_slot, unsigned req, int step,
    int tile_begin, int tiles, std::uint64_t* warp_keys, std::uint64_t* cta_keys) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col_beg = tile_begin * kTileRows;
    const int col_end = min(p.base.width, (tile_begin + tiles) * kTileRows);
    const float* row = p.q_logits +
                       (static_cast<std::size_t>(q_slot) * kDraftBlock + step) * p.q_logits_stride;
    float best_v = -CUDART_INF_F;
    int best_id = -1;
    const int v_beg = col_beg >> 2;
    const int v_end = col_end >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(row);
    for (int v = v_beg + tid; v < v_end; v += kThreads) {
        const float4 x = row4[v];
        const int tok0 = p.base.vocab_begin + (v << 2);
        const float vals[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (isfinite(vals[i]) && (best_id < 0 || vals[i] > best_v)) {
                best_v = vals[i];
                best_id = tok0 + i;
            }
        }
    }
    std::uint64_t key =
        (best_id >= 0) ? make_key(__float_as_uint(best_v), static_cast<std::uint32_t>(best_id)) : kEmptyKey;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        key = key_max(key, __shfl_xor_sync(kFullMask, key, off));
    }
    if (lane == 0) warp_keys[warp] = key;
    __syncthreads();
    if (tid == 0) {
        std::uint64_t bk = warp_keys[0];
#pragma unroll
        for (int w = 1; w < kWarps; ++w) bk = key_max(bk, warp_keys[w]);
        cta_keys[req] = bk;
    }
    __syncthreads();
}

__device__ __noinline__ void filt_qlogits_hist64(
    const MarkovParams& p, std::int32_t q_slot, int step,
    int tile_begin, int tiles, float raw_max, float inv_t, float delta_min_p,
    float* s_h_sum, std::uint32_t* s_h_cnt) {
    const int tid = static_cast<int>(threadIdx.x);
    const int col_beg = tile_begin * kTileRows;
    const int col_end = min(p.base.width, (tile_begin + tiles) * kTileRows);
    const float* row = p.q_logits +
                       (static_cast<std::size_t>(q_slot) * kDraftBlock + step) * p.q_logits_stride;
    const int v_beg = col_beg >> 2;
    const int v_end = col_end >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(row);
    constexpr float kTailDelta = static_cast<float>(kFiltHistBins - 1) * kFiltHistBinWidth;
    float b63_sum = 0.0f;
    std::uint32_t b63_cnt = 0u;
    for (int v = v_beg + tid; v < v_end; v += kThreads) {
        const float4 x = row4[v];
        const float vals[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float raw = vals[i];
            if (isfinite(raw)) {
                const float delta = fmaxf(0.0f, __fmul_rn(__fsub_rn(raw_max, raw), inv_t));
                if (delta <= delta_min_p || raw >= raw_max) {
                    const float w = ex2_approx(-__fmul_rn(delta, kLog2e));
                    if (delta >= kTailDelta) {
                        b63_sum += w;
                        b63_cnt += 1u;
                    } else {
                        const int bin = max(0, static_cast<int>(delta * kFiltHistInvBinWidth));
                        atomicAdd(s_h_sum + bin, w);
                        atomicAdd(s_h_cnt + bin, 1u);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        b63_sum += __shfl_xor_sync(kFullMask, b63_sum, off);
        b63_cnt += __shfl_xor_sync(kFullMask, b63_cnt, off);
    }
    if ((tid & 31) == 0 && b63_cnt != 0u) {
        atomicAdd(s_h_sum + (kFiltHistBins - 1), b63_sum);
        atomicAdd(s_h_cnt + (kFiltHistBins - 1), b63_cnt);
    }
    __syncthreads();
}

__device__ __noinline__ void filt_qlogits_resample(
    const MarkovParams& p, std::int32_t q_slot, unsigned req, int step,
    int tile_begin, int tiles, float raw_max, float delta_cut, bool use_shift,
    const DraftDrawKey& dk, bool want_q,
    std::uint64_t* warp_keys, std::uint64_t* cta_keys, QAccum* warp_q, QAccum* cta_q) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col_beg = tile_begin * kTileRows;
    const int col_end = min(p.base.width, (tile_begin + tiles) * kTileRows);
    float* row = p.q_logits +
                 (static_cast<std::size_t>(q_slot) * kDraftBlock + step) * p.q_logits_stride;
    const int v_beg = col_beg >> 2;
    const int v_end = col_end >> 2;
    float4* row4 = reinterpret_cast<float4*>(row);
    const float inv_t = __fmul_rn(dk.inv_t_log2e, kLn2);

    float best_v = -CUDART_INF_F;
    int best_id = -1;
    QAccum qa{markov_detail::empty_lse(), -CUDART_INF_F};
    bool first = true;

    for (int v = v_beg + tid; v < v_end; v += kThreads) {
        const float4 orig = row4[v];
        float vals[4] = {orig.x, orig.y, orig.z, orig.w};
        bool modified = false;
        const int tok0 = p.base.vocab_begin + (v << 2);
        float sc2[4];
        bool keep[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float raw = vals[i];
            const bool ok =
                isfinite(raw) && (raw >= raw_max || __fmul_rn(__fsub_rn(raw_max, raw), inv_t) <= delta_cut);
            keep[i] = ok;
            if (!ok) {
                if (raw != -CUDART_INF_F) {
                    vals[i] = -CUDART_INF_F;
                    modified = true;
                }
                sc2[i] = -CUDART_INF_F;
            } else {
                sc2[i] = use_shift ? __fmul_rn(__fsub_rn(raw, raw_max), dk.inv_t_log2e)
                                   : __fmul_rn(raw, dk.inv_t_log2e);
            }
        }
        if (modified) {
            row4[v] = make_float4(vals[0], vals[1], vals[2], vals[3]);
        }
        if (want_q) {
            accumulate_lse_pair_base2(qa.lse, first, sc2[0], sc2[1]);
            first = false;
            accumulate_lse_pair_base2(qa.lse, false, sc2[2], sc2[3]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (keep[i] && sc2[i] != -CUDART_INF_F) {
                const int tok = tok0 + i;
                const float g = fast_gumbel_base2_from_word(
                    fast_draft_word(static_cast<std::uint32_t>(tok), dk.k0, dk.k1, dk.k2));
                const float sc = isfinite(sc2[i]) ? __fadd_rn(sc2[i], g) : sc2[i];
                if (best_id < 0 || (!isnan(best_v) && !(sc <= best_v))) {
                    best_v = sc;
                    best_id = tok;
                    if (want_q) qa.selected = sc2[i];
                }
            }
        }
    }

    std::uint64_t key =
        (best_id >= 0) ? make_key(__float_as_uint(best_v), static_cast<std::uint32_t>(best_id)) : kEmptyKey;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const auto ok = __shfl_xor_sync(kFullMask, key, off);
        if (want_q) {
            const float om = __shfl_xor_sync(kFullMask, qa.lse.max, off);
            const float os = __shfl_xor_sync(kFullMask, qa.lse.sumexp, off);
            const float osel = __shfl_xor_sync(kFullMask, qa.selected, off);
            qa.lse = fast_merge_lse_pair_base2(qa.lse, {om, os});
            if (ok > key) qa.selected = osel;
        }
        key = key_max(key, ok);
    }
    if (lane == 0) {
        warp_keys[warp] = key;
        if (want_q) warp_q[warp] = qa;
    }
    __syncthreads();
    if (tid == 0) {
        std::uint64_t bk = warp_keys[0];
        QAccum bq = want_q ? warp_q[0] : QAccum{markov_detail::empty_lse(), -CUDART_INF_F};
#pragma unroll
        for (int w = 1; w < kWarps; ++w) {
            const auto ok = warp_keys[w];
            if (want_q) {
                const auto oq = warp_q[w];
                bq.lse = fast_merge_lse_pair_base2(bq.lse, oq.lse);
                if (ok > bk) bq.selected = oq.selected;
            }
            bk = key_max(bk, ok);
        }
        cta_keys[req] = bk;
        if (want_q) cta_q[req] = bq;
    }
    __syncthreads();
}

// ------------------------------------------------------------ Two-level distributed hierarchical HX
// Supports up to 16 clusters within kMarkovExchangeEntries = 16 slots per request!
// Each request `req` is owned by cluster `owner = req % clusters` (all clusters work in parallel):
// - TP == 1 (local):
// slots 0..clusters-2 (word 0) : non-owner cluster -> owner local reduction
// slot 15 (word 0) : owner -> all other CTAs chosen token broadcast
// - TP >= 2 (NVLink):
// slot 0 (words 0..tp-1): cross-rank NVLink exchange between owner clusters
// slots 1..15 (word 0) : non-owner cluster -> owner local reduction (15 non-owners max)
// slot 15 (word 1) : owner -> all other CTAs chosen token broadcast

__device__ __forceinline__ std::size_t hx_slot_offset(const HeadExchangeView& view, unsigned req,
                                                      unsigned slot_id, unsigned use) {
    const auto row = req * kMarkovExchangeEntries + slot_id;
    return ((use & 1u) * static_cast<std::size_t>(view.row_capacity) + row) * view.tp;
}

__device__ __forceinline__ std::uint64_t* local_partial_ptr(const HeadExchangeView& view, unsigned req,
                                                            unsigned src_cluster, unsigned owner, unsigned use) {
    const unsigned c_idx = (src_cluster < owner) ? src_cluster : (src_cluster - 1u);
    const unsigned slot_id = (view.tp == 1) ? c_idx : (1u + c_idx);
    return view.inbox[view.rank] + hx_slot_offset(view, req, slot_id, use);
}

__device__ __forceinline__ std::uint64_t* bcast_slot_ptr(const HeadExchangeView& view, unsigned req, unsigned use) {
    const unsigned word_off = (view.tp == 1) ? 0u : 1u;
    return view.inbox[view.rank] + hx_slot_offset(view, req, kBroadcastSlot, use) + word_off;
}

__device__ __forceinline__ std::uint64_t pack_chosen_word(TokenId chosen, unsigned use) {
    const unsigned tag = use & ((1u << kExchangeTagBits) - 1u);
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(chosen)) << 32) | static_cast<std::uint64_t>(tag);
}

__device__ __forceinline__ TokenId unpack_chosen_word(std::uint64_t word) {
    return static_cast<TokenId>(static_cast<std::uint32_t>(word >> 32));
}

template <bool AcquireGpu>
__device__ __forceinline__ std::uint64_t poll_local_slot(
    const HeadExchangeView& view, const std::uint64_t* addr, unsigned req, unsigned tag) {
    // Spin with relaxed loads (no repeated L1 invalidations); issue a single acquire fence once ready.
#pragma unroll 1
    for (int attempt = 0; attempt < 256; ++attempt) {
        std::uint64_t seen;
        asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(seen) : "l"(addr) : "memory");
        if (exchange_tag(seen) == tag) {
            if constexpr (AcquireGpu) {
                asm volatile("fence.acq_rel.gpu;" ::: "memory");
            }
            return seen;
        }
    }
    junction::xchg::SpinWatch watch;
    std::uint64_t seen;
    for (;;) {
        asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(seen) : "l"(addr) : "memory");
        if (exchange_tag(seen) == tag) {
            if constexpr (AcquireGpu) {
                asm volatile("fence.acq_rel.gpu;" ::: "memory");
            }
            return seen;
        }
        watch.check(view.arena, [&](bool timeout, unsigned long long now, unsigned long long elapsed) {
            if (timeout) {
                junction::xchg::wait_timeout(view.arena, junction::kWaitHeadExchange, view.rank, tag,
                                             view.rank, req, exchange_tag(seen), now, elapsed);
            }
        });
    }
}

__device__ __forceinline__ std::uint64_t poll_remote_peer_slot(
    const HeadExchangeView& view, const std::uint64_t* src0, unsigned req, unsigned tag, unsigned peer) {
    std::uint64_t seen = 0ull;
#pragma unroll 1
    for (int attempt = 0; attempt < 256; ++attempt) {
        asm volatile("ld.relaxed.sys.global.u64 %0, [%1];"
                     : "=l"(seen) : "l"(src0) : "memory");
        if (exchange_tag(seen) == tag) return seen;
    }
    junction::xchg::SpinWatch watch;
    for (;;) {
        asm volatile("ld.relaxed.sys.global.u64 %0, [%1];"
                     : "=l"(seen) : "l"(src0) : "memory");
        if (exchange_tag(seen) == tag) return seen;
        watch.check(view.arena, [&](bool timeout, unsigned long long now, unsigned long long elapsed) {
            if (timeout) {
                junction::xchg::wait_timeout(view.arena, junction::kWaitHeadExchange, view.rank,
                                             tag, peer, req, exchange_tag(seen), now, elapsed);
            }
        });
    }
}

template <bool Temperature>
__device__ __forceinline__ TokenId poll_cross_rank_slot0(
    const HeadExchangeView& view, unsigned req, unsigned use) {
    const auto* local0 = view.inbox[view.rank] + hx_slot_offset(view, req, 0u, use);
    const unsigned tag = use & ((1u << kExchangeTagBits) - 1u);
    std::uint64_t best = kEmptyKey;
    for (int peer = 0; peer < view.tp; ++peer) {
        junction::xchg::SpinWatch watch;
        std::uint64_t seen;
        for (;;) {
            if constexpr (Temperature) {
                asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                             : "=l"(seen) : "l"(local0 + peer) : "memory");
            } else {
                asm volatile("ld.relaxed.sys.global.u64 %0, [%1];"
                             : "=l"(seen) : "l"(local0 + peer) : "memory");
            }
            if (exchange_tag(seen) == tag) break;
            watch.check(view.arena, [&](bool timeout, unsigned long long now, unsigned long long elapsed) {
                if (timeout) {
                    junction::xchg::wait_timeout(view.arena, junction::kWaitHeadExchange, view.rank, tag,
                                                 peer, req, exchange_tag(seen), now, elapsed);
                }
            });
        }
        best = key_max(best, seen);
    }
    return static_cast<TokenId>(exchange_token(best));
}

template <int Tp, int C, bool Temperature>
__global__ void __launch_bounds__(kThreads, 1) markov_kernel(
    const __grid_constant__ CUtensorMap w2_map,
    const __grid_constant__ MarkovKernelParams kp) {
    const MarkovParams& p = kp.p;
    const std::int32_t* q_logits_slot_ids = kp.q_logits_slot_ids;
    constexpr bool kResident = kResidentWeights<Tp>;
    constexpr int kGramWords = kGramCacheWords<Tp>;
    constexpr int kTileBatchCap = Temperature ? kMaxTileBatchTemp : kMaxTileBatchGreedy;
    // Both WGMMA operands need 1 KiB alignment and share the opt-in dynamic SMEM allocation:
    // [0, kEmbeddingBytes<Temperature>) -> embedding, [kEmbeddingBytes<Temperature>, ...) -> w2_smem.
    extern __shared__ __align__(1024) std::uint8_t embedding[];
    auto* w2_smem = embedding + kEmbeddingBytes<Temperature>;
    __shared__ std::uint64_t w2_bar;
    __shared__ std::uint64_t stream_bars[kResident ? 1 : 4];
    // Disjoint lifetimes: gram_bm + s_draw_key + s_draw_qslot are used only inside the tile loop,
    // warp_keys only after (protected by __syncthreads() whenever either is active) -> 0 B SMEM growth!
    struct KeysGramTile {
        std::uint32_t gram_bm[(kGramWords > 0) ? (kTileBatchCap * kGramWords) : 1];
        __align__(16) DraftDrawKey draw_key[Temperature ? kMaxTileBatchTemp : 1];
        std::int32_t draw_qslot[Temperature ? kMaxTileBatchTemp : 1];
    };
    union __align__(16) KeysGramUnion {
        std::uint64_t warp_keys[kWarps * kTileBatchCap];
        KeysGramTile tile;
    };
    __shared__ KeysGramUnion smem_keys_gram;
    static_assert(sizeof(smem_keys_gram.tile) <= sizeof(smem_keys_gram.warp_keys),
                  "gram_bm + s_draw must fit inside warp_keys union");
    auto* warp_keys = smem_keys_gram.warp_keys;
    auto* s_gram_bm = smem_keys_gram.tile.gram_bm;
    auto* s_draw_key = smem_keys_gram.tile.draw_key;
    auto* s_draw_qslot = smem_keys_gram.tile.draw_qslot;
    __shared__ __align__(16) std::uint64_t cta_keys[kMarkovMaxRequests];
    __shared__ TokenId previous[kMarkovMaxRequests];
    __shared__ unsigned uses[kMarkovMaxRequests];
    __shared__ std::int32_t s_plan_eff_row[kMarkovMaxRequests];
    __shared__ __align__(8) std::uint64_t s_plan_stack[kMarkovMaxRequests];
    // s_plan_slot[req]: -2 => unmanaged (masks_ptr==0), -1 => managed uncached, 0..15 => cached slot.
    __shared__ std::int8_t s_plan_slot[kMarkovMaxRequests];
    __shared__ markov_detail::PlanTableDesc s_plan_desc[kPlanDescCacheCap];
    __shared__ TokenId s_step_forced[kMarkovMaxRequests];
    // Disjoint lifetimes: q_stage + s_ban are used only inside the tile loop, warp_q only after
    // (protected by __syncthreads() whenever aliased) -> -6 KiB SMEM!
    struct QStageTile {
        float q_stage[Temperature ? (kWarps * 8 * kQStageStride) : 1];
        __align__(16) int4 ban[kTileBatchCap];
    };
    struct QShiftLayout {
        union {
            QAccum warp_q_shift[kWarps * 8];
            __align__(16) int4 ban_shift[8];
        } lo;
        float raw_shift[kMarkovMaxRequests];
        std::uint16_t shift_list[kMarkovMaxRequests];
        std::uint8_t shift_req[kMarkovMaxRequests];
        ShiftGramRow shift_gram[8];
        float filt_hist_sum[kFiltHistBins];
        std::uint32_t filt_hist_cnt[kFiltHistBins];
        float filt_delta_cut[8];
        std::uint8_t filt_use_shift[8];
        std::uint16_t filt_sub_list[8];
        float filt_sub_dcut[8];
        std::uint8_t filt_sub_use_shift[8];
    };
    union __align__(16) QStageWarpUnion {
        QAccum warp_q[Temperature ? (kWarps * kMaxTileBatchTemp) : 1];
        QStageTile tile;
        std::conditional_t<Temperature, QShiftLayout, std::uint32_t> shift;
    };
    __shared__ QStageWarpUnion smem_q_stage_warp;
    if constexpr (Temperature) {
        static_assert(sizeof(QShiftLayout) <= sizeof(smem_q_stage_warp.warp_q),
                      "QShiftLayout must fit inside warp_q union");
    }
    auto* warp_q = smem_q_stage_warp.warp_q;
    auto* q_stage = smem_q_stage_warp.tile.q_stage;
    auto* s_ban = smem_q_stage_warp.tile.ban;
    __shared__ QAccum cta_q[Temperature ? kMarkovMaxRequests : 1];
    __shared__ std::uint8_t s_gram_active[kResident ? 1 : kTileBatchCap];
    __shared__ const std::uint32_t* s_plan_mask_row[kResident ? 1 : kTileBatchCap];
    __shared__ std::int32_t s_plan_avail_words[kResident ? 1 : kTileBatchCap];
    __shared__ unsigned s_meta_flags[kWarps];
    __shared__ int s_step_any_random;
    __shared__ unsigned s_shift_count;

    auto cluster = cg::this_cluster();
    const unsigned cluster_id = blockIdx.x / C;
    const unsigned cluster_rank = cluster.block_rank();
    const auto& view = p.exchange.hx;
    const unsigned clusters = p.exchange.geometry.clusters;
    const unsigned ctas = clusters * C;
    const int tile_begin = static_cast<int>(blockIdx.x) * kVocabTiles64<Tp> / static_cast<int>(ctas);
    const int tiles = static_cast<int>(blockIdx.x + 1) * kVocabTiles64<Tp> / static_cast<int>(ctas) - tile_begin;

    if constexpr (kResident) {
        if (threadIdx.x == 0 && tiles > 0) {
            mbarrier_init(&w2_bar, 1u);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
            mbarrier_arrive_expect_tx(&w2_bar, static_cast<std::uint32_t>(tiles * kTileBytes));
            for (int t = 0; t < tiles; ++t) {
                tma_load_w2_tile64(w2_smem + t * kTileBytes, &w2_map, (tile_begin + t) * kTileRows, &w2_bar);
            }
        }
    }

    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

    std::uint32_t batch_u32 = 0u;
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(batch_u32) : "l"(p.request_count) : "memory");
    const auto batch = batch_u32;
    if (batch > p.request_capacity) __trap();

    const int eff_gram_steps = effective_grammar_steps(p);
    const bool use_gram_smem = (kGramWords > 0) && (tiles * 2 <= kGramWords);
    const bool has_explicit_forced = (p.forced_draft_tokens != nullptr);
    const bool has_singleton_hints = (p.constraint_forced != nullptr && p.constraint_requests != nullptr);
    bool step0_chunk0_has_gram = false;
    bool w2_waited = false;

    // Overlap anchors + uses + cached Plan descriptor init + step-0 forced resolution
    // (+ W1 embedding & step-0 grammar bitmask!) WITH in-flight W2 TMA transfer!
    unsigned init_local_bits = 0u;
    for (unsigned req = threadIdx.x; req < batch; req += kThreads) {
        TokenId anc;
        asm volatile("ld.global.s32 %0, [%1];" : "=r"(anc) : "l"(p.anchors + req) : "memory");
        previous[req] = anc;
        uses[req] = view.uses[req * kMarkovExchangeEntries + cluster_id];

        markov_detail::PlanTableDesc desc{};
        std::int32_t eff_row = -1;
        std::int32_t mask_id = -1;
        std::uint64_t init_stk = 0ull;
        if (p.constraint_requests != nullptr) {
            std::int32_t init_st = -1;
            const bool managed = markov_detail::plan_load_desc_from_global(
                p.constraint_requests, p.constraint_forced, req, desc, init_st, init_stk);
            s_plan_slot[req] = managed ? static_cast<std::int8_t>(-1) : static_cast<std::int8_t>(-2);
            if (managed && init_st >= 0) {
                markov_detail::plan_resolve_eff_and_mask(desc, init_st, init_stk, eff_row, mask_id);
                if (eff_row >= 0) {
                    init_local_bits |= 1u;
                    if (batch <= static_cast<std::uint32_t>(kPlanDescCacheCap)) {
                        s_plan_desc[req] = desc;
                        s_plan_slot[req] = static_cast<std::int8_t>(req);
                    }
                }
            }
            s_plan_eff_row[req] = eff_row;
            s_plan_stack[req] = init_stk;
        }
        if (has_explicit_forced || (has_singleton_hints && eff_row >= 0)) {
            const TokenId ftok = resolve_step_forced_token(
                p, (eff_row >= 0) ? &desc : nullptr, eff_row, mask_id, init_stk, req, 0);
            s_step_forced[req] = ftok;
            init_local_bits |= (ftok >= 0) ? 2u : 4u;
        } else if (has_singleton_hints) {
            s_step_forced[req] = -1;
            init_local_bits |= 4u;
        }
    }
    bool step_any_plan = false;
    bool step_any_forced = false;
    bool step_all_forced = false;
    if (p.constraint_requests != nullptr || has_explicit_forced) {
        const unsigned all_bits = reduce_step_flags(init_local_bits, s_meta_flags);
        step_any_plan = (all_bits & 1u) != 0u;
        const bool step_forced_src = has_explicit_forced || (has_singleton_hints && step_any_plan);
        step_any_forced = step_forced_src && ((all_bits & 2u) != 0u);
        step_all_forced = step_forced_src && (batch > 0u) && ((all_bits & 4u) == 0u);
    } else {
        __syncthreads();
    }

    // For B > 16 with active Plans, deduplicate immutable PlanTableDescs into the 16-slot SMEM cache.
    if (step_any_plan && batch > static_cast<std::uint32_t>(kPlanDescCacheCap)) {
        if (threadIdx.x < static_cast<unsigned>(kPlanDescCacheCap)) {
            s_plan_desc[threadIdx.x].masks = nullptr;
        }
        __syncthreads();
        int claimed_slot[2] = {-1, -1};
        int iter_i = 0;
        for (unsigned req = threadIdx.x; req < batch; req += kThreads, ++iter_i) {
            if (s_plan_eff_row[req] >= 0) {
                std::int32_t dummy_st = -1;
                std::uint64_t dummy_stk = 0ull;
                markov_detail::PlanTableDesc desc{};
                if (markov_detail::plan_load_desc_from_global(
                        p.constraint_requests, p.constraint_forced, req, desc, dummy_st, dummy_stk) &&
                    desc.masks != nullptr) {
                    const auto masks_u64 =
                        static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(desc.masks));
                    const auto forced_u64 =
                        static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(desc.forced));
                    const unsigned h0 =
                        static_cast<unsigned>(((masks_u64 >> 6) ^ (masks_u64 >> 17) ^ (forced_u64 >> 5))) &
                        static_cast<unsigned>(kPlanDescCacheCap - 1);
                    for (unsigned probe = 0u; probe < static_cast<unsigned>(kPlanDescCacheCap); ++probe) {
                        const unsigned slot = (h0 + probe) & static_cast<unsigned>(kPlanDescCacheCap - 1);
                        auto* key_ptr = reinterpret_cast<unsigned long long*>(&s_plan_desc[slot].masks);
                        const unsigned long long prev = atomicCAS(key_ptr, 0ull, masks_u64);
                        if (prev == 0ull) {
                            s_plan_desc[slot].mask_ids = desc.mask_ids;
                            s_plan_desc[slot].offsets = desc.offsets;
                            s_plan_desc[slot].tokens = desc.tokens;
                            s_plan_desc[slot].targets = desc.targets;
                            s_plan_desc[slot].defaults = desc.defaults;
                            s_plan_desc[slot].effects = desc.effects;
                            s_plan_desc[slot].contexts = desc.contexts;
                            s_plan_desc[slot].forced = desc.forced;
                            s_plan_desc[slot].bitmap_ext = desc.bitmap_ext;
                            s_plan_desc[slot].total_states = desc.total_states;
                            s_plan_desc[slot].global_mask_words = desc.global_mask_words;
                            claimed_slot[iter_i] = static_cast<int>(slot);
                            break;
                        }
                        if (prev == masks_u64) {
                            claimed_slot[iter_i] = static_cast<int>(slot);
                            break;
                        }
                    }
                }
            }
        }
        __syncthreads();
        iter_i = 0;
        for (unsigned req = threadIdx.x; req < batch; req += kThreads, ++iter_i) {
            const int slot = claimed_slot[iter_i];
            if (slot >= 0) {
                std::int32_t dummy_st = -1;
                std::uint64_t dummy_stk = 0ull;
                markov_detail::PlanTableDesc d{};
                if (markov_detail::plan_load_desc_from_global(
                        p.constraint_requests, p.constraint_forced, req, d, dummy_st, dummy_stk)) {
                    const auto& c = s_plan_desc[slot];
                    if (c.masks == d.masks && c.mask_ids == d.mask_ids && c.offsets == d.offsets &&
                        c.tokens == d.tokens && c.targets == d.targets && c.defaults == d.defaults &&
                        c.effects == d.effects && c.contexts == d.contexts && c.forced == d.forced &&
                        c.bitmap_ext == d.bitmap_ext &&
                        c.total_states == d.total_states && c.global_mask_words == d.global_mask_words) {
                        s_plan_slot[req] = static_cast<std::int8_t>(slot);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (!step_all_forced) {
        if (batch <= 8) {
            load_embedding_swizzled<8>(p, previous, 0u, batch, embedding);
        } else if (batch <= 16) {
            load_embedding_swizzled<16>(p, previous, 0u, batch, embedding);
        } else if (batch <= 32) {
            load_embedding_swizzled<32>(p, previous, 0u, batch, embedding);
        } else {
            load_embedding_swizzled<64>(p, previous, 0u, batch, embedding);
        }
        if (eff_gram_steps > 0 || step_any_plan) {
            const int chunk0_cap = (batch <= 8u) ? 8 : ((batch <= 16u) ? 16 : ((batch <= 32u) ? 32 : 64));
            step0_chunk0_has_gram = prefetch_grammar_chunk<kGramWords, kTileBatchCap>(
                p, s_plan_desc, s_plan_slot, s_plan_eff_row, s_plan_stack,
                s_step_forced, step_any_forced, tile_begin, tiles, 0, static_cast<int>(batch), chunk0_cap,
                0, eff_gram_steps, use_gram_smem, s_gram_active, s_plan_mask_row, s_plan_avail_words,
                s_ban, s_gram_bm) != 0u;
        }
    }

    const int active_steps = (p.active_steps > 0)
                                 ? p.active_steps
                                 : ((!Temperature && p.skip_last_proposal) ? (kDraftBlock - 1) : kDraftBlock);

    bool batch_any_filter = false;
    if constexpr (Temperature) {
        bool local_has_filt = false;
        if (p.top_k != nullptr || p.top_p != nullptr || p.min_p != nullptr) {
            for (unsigned req = threadIdx.x; req < batch; req += kThreads) {
                if (request_draft_temperature(p, req) != 0.0f && request_has_draft_filter(p, req)) {
                    local_has_filt = true;
                    break;
                }
            }
        }
        batch_any_filter = (__syncthreads_or(local_has_filt) != 0);
    }

    for (int step = 0; step < active_steps; ++step) {
        const bool has_next_step = (step + 1 < active_steps);

        // Whole-step fast path when every active request has a deterministic forced/singleton token.
        if (step_all_forced) {
            if (cluster_rank == 0) {
                for (unsigned req = cluster_id + threadIdx.x * clusters; req < batch; req += kThreads * clusters) {
                    const TokenId ftok = s_step_forced[req];
                    p.draft_tokens.row(req)[step] = ftok;
                    if constexpr (Temperature) {
                        if (p.q_stats != nullptr && request_draft_temperature(p, req) != 0.0f) {
                            store_forced_q_stats(p, req, step, ftok);
                        }
                    }
                }
            }
            if constexpr (Temperature) {
                if (p.write_q_logits && tiles > 0) {
                    const int col_begin = tile_begin * kTileRows;
                    const int col_end = min((tile_begin + tiles) * kTileRows, p.base.width);
                    const int n_cols = col_end - col_begin;
                    const bool vec4_stride_ok =
                        ((reinterpret_cast<std::uintptr_t>(p.q_logits) & 15u) == 0u) &&
                        ((p.q_logits_stride & 3u) == 0u) &&
                        ((col_begin & 3) == 0) && ((n_cols & 3) == 0);
                    if (vec4_stride_ok) {
                        const int n_vec4 = n_cols >> 2;
                        const unsigned sub = threadIdx.x >> 6;  // 0..3 (4 requests in parallel per CTA)
                        const int lane64 = static_cast<int>(threadIdx.x & 63u);
                        for (unsigned rbase = 0u; rbase < batch; rbase += 4u) {
                            const unsigned req = rbase + sub;
                            if (req >= batch) continue;
                            if (request_draft_temperature(p, req) == 0.0f) continue;
                            std::int32_t q_slot = static_cast<std::int32_t>(req);
                            if (q_logits_slot_ids != nullptr) {
                                asm volatile("ld.global.s32 %0, [%1];"
                                             : "=r"(q_slot) : "l"(q_logits_slot_ids + req) : "memory");
                            }
                            if (q_slot < 0 || static_cast<std::uint32_t>(q_slot) >= p.q_logits_slab_capacity) {
                                continue;
                            }
                            const TokenId ftok = s_step_forced[req];
                            float* q_dst =
                                p.q_logits +
                                (static_cast<std::size_t>(q_slot) * kDraftBlock + step) * p.q_logits_stride +
                                col_begin;
                            const int tok_base = p.base.vocab_begin + col_begin;
                            for (int v = lane64; v < n_vec4; v += 64) {
                                const int t0 = tok_base + (v << 2);
                                const float f0 = (t0 + 0 == ftok) ? 0.0f : -CUDART_INF_F;
                                const float f1 = (t0 + 1 == ftok) ? 0.0f : -CUDART_INF_F;
                                const float f2 = (t0 + 2 == ftok) ? 0.0f : -CUDART_INF_F;
                                const float f3 = (t0 + 3 == ftok) ? 0.0f : -CUDART_INF_F;
                                asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                                             :: "l"(q_dst + (v << 2)), "f"(f0), "f"(f1), "f"(f2), "f"(f3)
                                             : "memory");
                            }
                        }
                    } else {
                        for (unsigned req = 0u; req < batch; ++req) {
                            if (request_draft_temperature(p, req) == 0.0f) continue;
                            std::int32_t q_slot = static_cast<std::int32_t>(req);
                            if (q_logits_slot_ids != nullptr) {
                                asm volatile("ld.global.s32 %0, [%1];"
                                             : "=r"(q_slot) : "l"(q_logits_slot_ids + req) : "memory");
                            }
                            if (q_slot < 0 || static_cast<std::uint32_t>(q_slot) >= p.q_logits_slab_capacity) {
                                continue;
                            }
                            const TokenId ftok = s_step_forced[req];
                            float* q_dst = p.q_logits +
                                           (static_cast<std::size_t>(q_slot) * kDraftBlock + step) * p.q_logits_stride;
                            for (int col = col_begin + static_cast<int>(threadIdx.x); col < col_end; col += kThreads) {
                                const float val = (p.base.vocab_begin + col == ftok) ? 0.0f : -CUDART_INF_F;
                                asm volatile("st.global.cs.f32 [%0], %1;" :: "l"(q_dst + col), "f"(val) : "memory");
                            }
                        }
                    }
                }
            }
            if (has_next_step) {
                // Ensure all reads of current step's s_step_forced[] finish before mutating for step+1.
                __syncthreads();
                unsigned next_local_bits = 0u;
                if (step_any_plan && batch <= 16u) {
                    const unsigned warp_id = threadIdx.x >> 5;
                    const unsigned lane_id = threadIdx.x & 31u;
                    for (unsigned req = warp_id; req < batch; req += kWarps) {
                        const TokenId ftok = s_step_forced[req];
                        if (lane_id == 0u) previous[req] = ftok;
                        std::int32_t eff_row = s_plan_eff_row[req];
                        std::int32_t mask_id = -1;
                        std::uint64_t stk = 0ull;
                        const markov_detail::PlanTableDesc* desc = nullptr;
                        markov_detail::PlanTableDesc tmp_desc;
                        if (eff_row >= 0) {
                            stk = s_plan_stack[req];
                            desc = fetch_plan_desc(p, s_plan_desc, s_plan_slot, req, tmp_desc);
                            if (desc != nullptr) {
                                mask_id = __ldg(desc->mask_ids + eff_row);
                                markov_detail::plan_step_and_resolve_warp(
                                    *desc, eff_row, mask_id, stk, ftok, static_cast<int>(lane_id));
                            } else {
                                eff_row = -1;
                                mask_id = -1;
                            }
                            if (lane_id == 0u) {
                                s_plan_eff_row[req] = eff_row;
                                s_plan_stack[req] = stk;
                                if (eff_row >= 0) next_local_bits |= 1u;
                            }
                        }
                        if (lane_id == 0u) {
                            const TokenId nft = resolve_step_forced_token(
                                p, desc, eff_row, mask_id, stk, req, step + 1);
                            s_step_forced[req] = nft;
                            next_local_bits |= (nft >= 0) ? 2u : 4u;
                        }
                    }
                } else {
                    for (unsigned req = threadIdx.x; req < batch; req += kThreads) {
                        const TokenId ftok = s_step_forced[req];
                        previous[req] = ftok;
                        std::int32_t eff_row = -1;
                        std::int32_t mask_id = -1;
                        std::uint64_t stk = 0ull;
                        const markov_detail::PlanTableDesc* desc = nullptr;
                        markov_detail::PlanTableDesc tmp_desc;
                        if (step_any_plan) {
                            eff_row = s_plan_eff_row[req];
                            if (eff_row >= 0) {
                                stk = s_plan_stack[req];
                                desc = fetch_plan_desc(p, s_plan_desc, s_plan_slot, req, tmp_desc);
                                if (desc != nullptr) {
                                    mask_id = __ldg(desc->mask_ids + eff_row);
                                    markov_detail::plan_step_and_resolve_thread(
                                        *desc, eff_row, mask_id, stk, ftok);
                                } else {
                                    eff_row = -1;
                                    mask_id = -1;
                                }
                                s_plan_eff_row[req] = eff_row;
                                s_plan_stack[req] = stk;
                                if (eff_row >= 0) next_local_bits |= 1u;
                            }
                        }
                        const TokenId nft = resolve_step_forced_token(
                            p, desc, eff_row, mask_id, stk, req, step + 1);
                        s_step_forced[req] = nft;
                        next_local_bits |= (nft >= 0) ? 2u : 4u;
                    }
                }
                const unsigned all_bits = reduce_step_flags(next_local_bits, s_meta_flags);
                step_any_plan = (all_bits & 1u) != 0u;
                step_any_forced = (all_bits & 2u) != 0u;
                step_all_forced = (batch > 0u) && ((all_bits & 4u) == 0u);
            }
            continue;
        }

        if constexpr (kResident) {
            if (tiles > 0 && !w2_waited) {
                mbarrier_wait_parity(&w2_bar, 0u);
                w2_waited = true;
            }
        }

        const bool step_has_gram = (step < eff_gram_steps) || step_any_plan;
        if constexpr (Temperature) {
            if (threadIdx.x == 0) s_step_any_random = 0;
            __syncthreads();
        }
        // Unified dynamic WGMMA N-tile loop: N=8 (rem<=8), N=16 (rem<=16), N=32 (rem<=32), N=64 (rem>32)
        // for BOTH greedy and stochastic (single copy of each BN specialization -> 2x smaller I-cache).
        for (unsigned req = 0u; req < batch; req += 64u) {
            const unsigned rem = batch - req;
            const bool chunk0_prefetched = (step == 0 && req == 0u);
            const bool has_more_chunks = (req + 64u < batch);
            if (rem <= 8u) {
                if (!chunk0_prefetched) load_embedding_swizzled<8>(p, previous, req, batch, embedding);
                score_tiles_wgmma<8, kResident, Temperature, kGramWords>(
                    p, q_logits_slot_ids, s_plan_desc, s_plan_slot, s_plan_eff_row, s_plan_stack,
                    s_step_forced, step_any_forced,
                    w2_map, w2_smem, stream_bars, embedding, s_draw_key, s_draw_qslot, q_stage,
                    s_ban, s_gram_active, s_plan_mask_row, s_plan_avail_words,
                    step_has_gram, chunk0_prefetched,
                    chunk0_prefetched && step0_chunk0_has_gram, has_more_chunks,
                    s_meta_flags, &s_step_any_random,
                    tile_begin, tiles, static_cast<int>(req), static_cast<int>(batch), step,
                    warp_keys, cta_keys, warp_q, cta_q);
            } else if (rem <= 16u) {
                if (!chunk0_prefetched) load_embedding_swizzled<16>(p, previous, req, batch, embedding);
                score_tiles_wgmma<16, kResident, Temperature, kGramWords>(
                    p, q_logits_slot_ids, s_plan_desc, s_plan_slot, s_plan_eff_row, s_plan_stack,
                    s_step_forced, step_any_forced,
                    w2_map, w2_smem, stream_bars, embedding, s_draw_key, s_draw_qslot, q_stage,
                    s_ban, s_gram_active, s_plan_mask_row, s_plan_avail_words,
                    step_has_gram, chunk0_prefetched,
                    chunk0_prefetched && step0_chunk0_has_gram, has_more_chunks,
                    s_meta_flags, &s_step_any_random,
                    tile_begin, tiles, static_cast<int>(req), static_cast<int>(batch), step,
                    warp_keys, cta_keys, warp_q, cta_q);
            } else if (rem <= 32u) {
                if (!chunk0_prefetched) load_embedding_swizzled<32>(p, previous, req, batch, embedding);
                score_tiles_wgmma<32, kResident, Temperature, kGramWords>(
                    p, q_logits_slot_ids, s_plan_desc, s_plan_slot, s_plan_eff_row, s_plan_stack,
                    s_step_forced, step_any_forced,
                    w2_map, w2_smem, stream_bars, embedding, s_draw_key, s_draw_qslot, q_stage,
                    s_ban, s_gram_active, s_plan_mask_row, s_plan_avail_words,
                    step_has_gram, chunk0_prefetched,
                    chunk0_prefetched && step0_chunk0_has_gram, has_more_chunks,
                    s_meta_flags, &s_step_any_random,
                    tile_begin, tiles, static_cast<int>(req), static_cast<int>(batch), step,
                    warp_keys, cta_keys, warp_q, cta_q);
            } else {
                if (!chunk0_prefetched) load_embedding_swizzled<64>(p, previous, req, batch, embedding);
                score_tiles_wgmma<64, kResident, Temperature, kGramWords>(
                    p, q_logits_slot_ids, s_plan_desc, s_plan_slot, s_plan_eff_row, s_plan_stack,
                    s_step_forced, step_any_forced,
                    w2_map, w2_smem, stream_bars, embedding, s_draw_key, s_draw_qslot, q_stage,
                    s_ban, s_gram_active, s_plan_mask_row, s_plan_avail_words,
                    step_has_gram, chunk0_prefetched,
                    chunk0_prefetched && step0_chunk0_has_gram, has_more_chunks,
                    s_meta_flags, &s_step_any_random,
                    tile_begin, tiles, static_cast<int>(req), static_cast<int>(batch), step,
                    warp_keys, cta_keys, warp_q, cta_q);
            }
        }

        const bool step_want_q = Temperature && (p.q_stats != nullptr) && (s_step_any_random != 0);
        bool step_any_empty_for_qlogits = false;
        if constexpr (Temperature) {
            if (s_step_any_random != 0) {
                __syncthreads();
                for (unsigned req = threadIdx.x; req < batch; req += kThreads) {
                    smem_q_stage_warp.shift.shift_req[req] = 0u;
                }
            }
            if (p.write_q_logits && (s_step_any_random != 0)) {
                bool local_empty = false;
                for (unsigned req = threadIdx.x; req < batch; req += kThreads) {
                    if (!(step_any_forced && s_step_forced[req] >= 0) && cta_keys[req] == kEmptyKey) {
                        local_empty = true;
                        break;
                    }
                }
                step_any_empty_for_qlogits = (__syncthreads_or(local_empty) != 0);
                if (step_any_empty_for_qlogits) {
                    asm volatile("fence.acq_rel.gpu;" ::: "memory");
                }
            } else if (s_step_any_random != 0) {
                __syncthreads();
            }
        }
        const bool step_need_release = step_want_q || step_any_empty_for_qlogits;

        // 1) Intra-cluster DSM reduction -> cluster_rank 0 owns cluster key per request.
        // Non-owner clusters publish to `owner = req % clusters` using a single CTA-wide GPU fence
        // followed by relaxed stores (eliminating per-request release stalls).
        cluster.sync();
        if (cluster_rank == 0) {
            constexpr int kMaxPublishPerThread = (kMarkovMaxRequests + kThreads - 1) / kThreads;
            static_assert(kMaxPublishPerThread == 2);
            std::uint64_t* pub_dst[kMaxPublishPerThread];
            std::uint64_t pub_word[kMaxPublishPerThread];
            int pub_n = 0;

            if (batch <= 16u) {
                const unsigned warp_id = threadIdx.x >> 5;
                const unsigned lane_id = threadIdx.x & 31u;
                for (unsigned req = warp_id; req < batch; req += kWarps) {
                    if (step_any_forced && s_step_forced[req] >= 0) continue;
                    std::uint64_t lane_key = kEmptyKey;
                    QAccum lane_q;
                    if (step_want_q) lane_q = {markov_detail::empty_lse(), -CUDART_INF_F};
                    if (lane_id == 0u) {
                        lane_key = cta_keys[req];
                        if (step_want_q) lane_q = cta_q[req];
                    } else if (lane_id < static_cast<unsigned>(C)) {
                        lane_key = *cluster.map_shared_rank(&cta_keys[req], lane_id);
                        if (step_want_q) lane_q = *cluster.map_shared_rank(&cta_q[req], lane_id);
                    }
                    std::uint64_t key = lane_key;
                    QAccum q;
                    if (step_want_q) q = lane_q;
#pragma unroll
                    for (int off = C >> 1; off > 0; off >>= 1) {
                        const auto other_key = __shfl_xor_sync(kFullMask, key, off);
                        if (step_want_q) {
                            const float om = __shfl_xor_sync(kFullMask, q.lse.max, off);
                            const float os = __shfl_xor_sync(kFullMask, q.lse.sumexp, off);
                            const float osel = __shfl_xor_sync(kFullMask, q.selected, off);
                            q.lse = fast_merge_lse_pair_base2(q.lse, {om, os});
                            if (other_key > key) q.selected = osel;
                        }
                        key = key_max(key, other_key);
                    }
                    if (lane_id == 0u) {
                        const unsigned use = uses[req] + 1u;
                        const unsigned owner = req % clusters;
                        if (step_want_q) {
                            const uint4 qp4 = make_uint4(
                                __float_as_uint(q.lse.max),
                                __float_as_uint(q.lse.sumexp),
                                __float_as_uint(q.selected),
                                static_cast<std::uint32_t>(key_token(key)));
                            *reinterpret_cast<uint4*>(cluster_partial(p, req, cluster_id, use)) = qp4;
                        }
                        const std::uint64_t word = exchange_word(key, use);
                        if (cluster_id != owner) {
                            pub_dst[pub_n] = local_partial_ptr(view, req, cluster_id, owner, use);
                            pub_word[pub_n] = word;
                            ++pub_n;
                        } else {
                            cta_keys[req] = word;
                        }
                    }
                }
            } else {
                for (unsigned req = threadIdx.x; req < batch; req += kThreads) {
                    if (step_any_forced && s_step_forced[req] >= 0) continue;
                    std::uint64_t key = cta_keys[req];
                    QAccum q;
                    if (step_want_q) q = cta_q[req];
#pragma unroll
                    for (unsigned block = 1; block < C; ++block) {
                        const auto other_key = *cluster.map_shared_rank(&cta_keys[req], block);
                        if (step_want_q) {
                            const auto other_q = *cluster.map_shared_rank(&cta_q[req], block);
                            q.lse = fast_merge_lse_pair_base2(q.lse, other_q.lse);
                            if (other_key > key) q.selected = other_q.selected;
                        }
                        key = key_max(key, other_key);
                    }
                    const unsigned use = uses[req] + 1u;
                    const unsigned owner = req % clusters;
                    if (step_want_q) {
                        const uint4 qp4 = make_uint4(
                            __float_as_uint(q.lse.max),
                            __float_as_uint(q.lse.sumexp),
                            __float_as_uint(q.selected),
                            static_cast<std::uint32_t>(key_token(key)));
                        *reinterpret_cast<uint4*>(cluster_partial(p, req, cluster_id, use)) = qp4;
                    }
                    const std::uint64_t word = exchange_word(key, use);
                    if (cluster_id != owner) {
                        pub_dst[pub_n] = local_partial_ptr(view, req, cluster_id, owner, use);
                        pub_word[pub_n] = word;
                        ++pub_n;
                    } else {
                        cta_keys[req] = word;
                    }
                }
            }
            if (step_need_release) {
                asm volatile("fence.acq_rel.gpu;" ::: "memory");
            }
#pragma unroll
            for (int i = 0; i < kMaxPublishPerThread; ++i) {
                if (i < pub_n) {
                    asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                                 :: "l"(pub_dst[i]), "l"(pub_word[i]) : "memory");
                }
            }
            __syncthreads();
        }
        // Keep sibling CTAs from overwriting cta_keys/cta_q on step+1 (or exiting on the final step)
        // until cluster_rank 0 finishes all DSM reads of their cta_keys/cta_q.
        cluster.sync();
        // 1b) Distributed across ALL `clusters` leader CTAs (cluster_rank == 0):
        // each leader handles its owned slice `req = cluster_id, cluster_id + clusters, ...` in parallel!
        if (cluster_rank == 0 && cluster_id < batch) {
            const unsigned warp_id = threadIdx.x >> 5;
            const unsigned lane_id = threadIdx.x & 31u;

            auto poll_remote_peer = [&](const std::uint64_t* src0, unsigned req, unsigned tag) -> std::uint64_t {
                // Cross-rank NVLink exchange transfers only the self-contained 64-bit rank_key word
                // (no sideband global memory is read across GPUs), so relaxed.sys is exact and avoids
                // draining L2 caches on every request.
                std::uint64_t seen = 0ull;
#pragma unroll 1
                for (int attempt = 0; attempt < 256; ++attempt) {
                    asm volatile("ld.relaxed.sys.global.u64 %0, [%1];"
                                 : "=l"(seen) : "l"(src0) : "memory");
                    if (exchange_tag(seen) == tag) return seen;
                }
                junction::xchg::SpinWatch watch;
                for (;;) {
                    asm volatile("ld.relaxed.sys.global.u64 %0, [%1];"
                                 : "=l"(seen) : "l"(src0) : "memory");
                    if (exchange_tag(seen) == tag) return seen;
                    watch.check(view.arena, [&](bool timeout, unsigned long long now, unsigned long long elapsed) {
                        if (timeout) {
                            junction::xchg::wait_timeout(view.arena, junction::kWaitHeadExchange, view.rank,
                                                         tag, lane_id, req, exchange_tag(seen), now, elapsed);
                        }
                    });
                }
            };

            auto finalize_forced_req = [&](unsigned req, TokenId ftok) {
                if (lane_id == 0u) {
                    if constexpr (Temperature) {
                        if (p.q_stats != nullptr && request_draft_temperature(p, req) != 0.0f) {
                            store_forced_q_stats(p, req, step, ftok);
                        }
                    }
                    previous[req] = ftok;
                    p.draft_tokens.row(req)[step] = ftok;
                }
            };

            auto finalize_req = [&](unsigned req, unsigned use, std::uint64_t final_key, bool need_fence) {
                if constexpr (Temperature) {
                    if (__builtin_expect(exchange_score(final_key) == kShiftNeededScore, 0)) {
                        if (lane_id == 0u) {
                            smem_q_stage_warp.shift.shift_req[req] = 1u;
                            if (ctas > 1u) {
                                auto* bcast_dst = bcast_slot_ptr(view, req, use);
                                const std::uint64_t bword = pack_chosen_word(-1, use);
                                asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                                             :: "l"(bcast_dst), "l"(bword) : "memory");
                            }
                        }
                        return;
                    }
                }
                // All-masked safety: exchange_score(final_key) == 0 iff every CTA across all TP ranks
                // had kEmptyKey (empty intersection of grammar bitmask & dynamic bans, or all -inf).
                // Fall back deterministically across all TP ranks to valid unbanned previous[req]
                // (or smallest unbanned token in 0..4) with exact Dirac-delta q_stats / q_logits.
                const bool all_masked = (exchange_score(final_key) == 0u);
                TokenId chosen = 0;
                if (__builtin_expect(all_masked, 0)) {
                    if (lane_id == 0u) {
                        TokenId cand = previous[req];
                        if (cand < 0 || cand >= kVocab || is_token_dynamically_banned(p, req, cand)) {
                            cand = 0;
                            for (TokenId t = 0; t <= kDynamicBanWidth; ++t) {
                                if (!is_token_dynamically_banned(p, req, t)) {
                                    cand = t;
                                    break;
                                }
                            }
                        }
                        chosen = cand;
                    }
                } else {
                    chosen = static_cast<TokenId>(exchange_token(final_key));
                }
                if constexpr (Temperature) {
                    const bool req_is_random = (request_draft_temperature(p, req) != 0.0f);
                    bool did_fence = false;
                    if (req_is_random && (step_want_q || (all_masked && p.q_stats != nullptr))) {
                        if (need_fence) {
                            asm volatile("fence.acq_rel.gpu;" ::: "memory");
                            did_fence = true;
                        }
                        if (__builtin_expect(all_masked, 0)) {
                            if (lane_id == 0u) {
                                store_forced_q_stats(p, req, step, chosen);
                            }
                        } else {
                            LogSumExp lse = markov_detail::empty_lse();
                            float sel = -CUDART_INF_F;
                            if (lane_id < clusters) {
                                const uint4 qp4 = *reinterpret_cast<const uint4*>(
                                    cluster_partial(p, req, lane_id, use));
                                lse = {__uint_as_float(qp4.x), __uint_as_float(qp4.y)};
                                if (static_cast<TokenId>(qp4.w) == chosen) sel = __uint_as_float(qp4.z);
                            }
#pragma unroll
                            for (int off = 16; off > 0; off >>= 1) {
                                const float om = __shfl_xor_sync(kFullMask, lse.max, off);
                                const float os = __shfl_xor_sync(kFullMask, lse.sumexp, off);
                                const float osel = __shfl_xor_sync(kFullMask, sel, off);
                                lse = fast_merge_lse_pair_base2(lse, {om, os});
                                sel = fmaxf(sel, osel);
                            }
                            if (lane_id == 0u) {
                                if (isfinite(lse.max)) lse.max = __fmul_rn(lse.max, kLn2);
                                if (isfinite(sel)) sel = __fmul_rn(sel, kLn2);
                                markov_detail::store_q_stats(p.q_stats + (req * kDraftBlock + step) * 3, lse, sel);
                            }
                        }
                    }
                    if (__builtin_expect(all_masked && p.write_q_logits && req_is_random, 0)) {
                        if (need_fence && !did_fence) {
                            asm volatile("fence.acq_rel.gpu;" ::: "memory");
                        }
                        if (lane_id == 0u && chosen >= p.base.vocab_begin &&
                            chosen < p.base.vocab_begin + p.base.width) {
                            std::int32_t q_slot = static_cast<std::int32_t>(req);
                            if (q_logits_slot_ids != nullptr) {
                                asm volatile("ld.global.s32 %0, [%1];"
                                             : "=r"(q_slot) : "l"(q_logits_slot_ids + req) : "memory");
                            }
                            if (q_slot >= 0 && static_cast<std::uint32_t>(q_slot) < p.q_logits_slab_capacity) {
                                float* q_dst = p.q_logits +
                                               (static_cast<std::size_t>(q_slot) * kDraftBlock + step) *
                                                   p.q_logits_stride +
                                               (chosen - p.base.vocab_begin);
                                asm volatile("st.global.cs.f32 [%0], %1;" :: "l"(q_dst), "f"(0.0f) : "memory");
                            }
                        }
                    }
                }
                if (lane_id == 0u) {
                    if (ctas > 1u) {
                        // Always advance bcast slot parity tag on every executed exchange (including
                        // final step) so consecutive writes to each double-buffered parity slot
                        // strictly advance tag by +2 (preventing 15-bit tag wraparound matches).
                        auto* bcast_dst = bcast_slot_ptr(view, req, use);
                        const std::uint64_t bword = pack_chosen_word(chosen, use);
                        // Self-contained chosen token word; no sideband data requires release.
                        asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" :: "l"(bcast_dst), "l"(bword) : "memory");
                    }
                    const bool defer_filtered =
                        Temperature && batch_any_filter &&
                        (request_draft_temperature(p, req) != 0.0f) &&
                        request_has_draft_filter(p, req);
                    if (!defer_filtered) {
                        previous[req] = chosen;
                        p.draft_tokens.row(req)[step] = chosen;
                    }
                }
            };

            const unsigned owned_stride = kWarps * clusters;
            const bool single_wave = (cluster_id + owned_stride >= batch);
            if (single_wave) {
                // Single-pass warp-parallel (1 warp/req when owned <= kWarps).
                for (unsigned req = cluster_id + warp_id * clusters; req < batch; req += owned_stride) {
                    const TokenId ftok = step_any_forced ? s_step_forced[req] : -1;
                    if (ftok >= 0) {
                        finalize_forced_req(req, ftok);
                        continue;
                    }
                    const unsigned use = uses[req] + 1u;
                    const unsigned tag = use & ((1u << kExchangeTagBits) - 1u);
                    std::uint64_t my_k = kEmptyKey;
                    if (lane_id == cluster_id) {
                        my_k = cta_keys[req];
                    } else if (lane_id < clusters) {
                        const auto* src = local_partial_ptr(view, req, lane_id, cluster_id, use);
                        my_k = poll_local_slot<false>(view, src, req, tag);
                    }
                    const std::uint64_t rank_key = warp_key_max(my_k);

                    std::uint64_t final_key;
                    if (view.tp == 1) {
                        final_key = rank_key;
                    } else {
                        const auto off0 = hx_slot_offset(view, req, 0u, use);
                        if (lane_id < static_cast<unsigned>(view.tp) &&
                            lane_id != static_cast<unsigned>(view.rank)) {
                            auto* dst = view.inbox[lane_id] + off0 + view.rank;
                            asm volatile("st.relaxed.sys.global.u64 [%0], %1;" :: "l"(dst), "l"(rank_key) : "memory");
                        }
                        std::uint64_t peer_k = kEmptyKey;
                        if (lane_id == static_cast<unsigned>(view.rank)) {
                            peer_k = rank_key;
                        } else if (lane_id < static_cast<unsigned>(view.tp)) {
                            const auto* src0 = view.inbox[view.rank] + off0 + lane_id;
                            peer_k = poll_remote_peer(src0, req, tag);
                        }
                        final_key = warp_key_max(peer_k);
                    }
                    finalize_req(req, use, final_key, true);
                }
            } else {
                // Pipelined 2-phase exchange when this cluster owns > kWarps requests:
                // Phase A polls all local partials, fires all remote NVLink writes, and amortizes
                // a single GPU acquire fence across all requests owned by this warp.
                for (unsigned req = cluster_id + warp_id * clusters; req < batch; req += owned_stride) {
                    if (step_any_forced && s_step_forced[req] >= 0) continue;
                    const unsigned use = uses[req] + 1u;
                    const unsigned tag = use & ((1u << kExchangeTagBits) - 1u);
                    std::uint64_t my_k = kEmptyKey;
                    if (lane_id == cluster_id) {
                        my_k = cta_keys[req];
                    } else if (lane_id < clusters) {
                        const auto* src = local_partial_ptr(view, req, lane_id, cluster_id, use);
                        my_k = poll_local_slot<false>(view, src, req, tag);
                    }
                    const std::uint64_t rank_key = warp_key_max(my_k);
                    if (lane_id == static_cast<unsigned>(view.rank)) {
                        cta_keys[req] = rank_key;
                    } else if (view.tp > 1 && lane_id < static_cast<unsigned>(view.tp)) {
                        const auto off0 = hx_slot_offset(view, req, 0u, use);
                        auto* dst = view.inbox[lane_id] + off0 + view.rank;
                        asm volatile("st.relaxed.sys.global.u64 [%0], %1;" :: "l"(dst), "l"(rank_key) : "memory");
                    }
                }
                // One single GPU acquire fence covers ALL cluster_partial / q_logits reads for this warp's requests!
                if constexpr (Temperature) {
                    if (step_need_release) {
                        asm volatile("fence.acq_rel.gpu;" ::: "memory");
                    }
                }
                for (unsigned req = cluster_id + warp_id * clusters; req < batch; req += owned_stride) {
                    const TokenId ftok = step_any_forced ? s_step_forced[req] : -1;
                    if (ftok >= 0) {
                        finalize_forced_req(req, ftok);
                        continue;
                    }
                    const unsigned use = uses[req] + 1u;
                    std::uint64_t final_key;
                    if (view.tp == 1) {
                        final_key = cta_keys[req];
                    } else {
                        const unsigned tag = use & ((1u << kExchangeTagBits) - 1u);
                        const auto off0 = hx_slot_offset(view, req, 0u, use);
                        std::uint64_t peer_k = kEmptyKey;
                        if (lane_id == static_cast<unsigned>(view.rank)) {
                            peer_k = cta_keys[req];
                        } else if (lane_id < static_cast<unsigned>(view.tp)) {
                            const auto* src0 = view.inbox[view.rank] + off0 + lane_id;
                            peer_k = poll_remote_peer(src0, req, tag);
                        }
                        final_key = warp_key_max(peer_k);
                    }
                    finalize_req(req, use, final_key, false);
                }
            }
        }

        // 2) Direct L2 broadcast receive on all non-owner CTAs, optional shifted rescan
        //    (Pass 2 global finite raw_max + Pass 3 shifted Gumbel-max & Q-stats) for any
        //    stochastic row whose unshifted scaled logits overflowed or exceeded kUnshiftedGumbelLimit,
        //    then advance per-request native Plan + next-step forced token.
        bool handled_temp_step = false;
        if constexpr (Temperature) {
            if (s_step_any_random != 0) {
                auto* s_shift_req = smem_q_stage_warp.shift.shift_req;
                auto* s_shift_list = smem_q_stage_warp.shift.shift_list;
                auto* s_raw_shift = smem_q_stage_warp.shift.raw_shift;
                auto* s_shift_gram = smem_q_stage_warp.shift.shift_gram;
                auto* s_ban_shift = smem_q_stage_warp.shift.lo.ban_shift;
                auto* warp_q_shift = smem_q_stage_warp.shift.lo.warp_q_shift;
                auto* s_filt_h_sum = smem_q_stage_warp.shift.filt_hist_sum;
                auto* s_filt_h_cnt = smem_q_stage_warp.shift.filt_hist_cnt;
                auto* s_filt_dcut = smem_q_stage_warp.shift.filt_delta_cut;
                auto* s_filt_use_sh = smem_q_stage_warp.shift.filt_use_shift;
                auto* s_filt_sub = smem_q_stage_warp.shift.filt_sub_list;
                auto* s_filt_sub_dcut = smem_q_stage_warp.shift.filt_sub_dcut;
                auto* s_filt_sub_sh = smem_q_stage_warp.shift.filt_sub_use_shift;
                handled_temp_step = true;
                if (cluster_rank == 0) __syncthreads();
                bool local_shift = false;
                bool local_filt = false;
                for (unsigned req = threadIdx.x; req < batch; req += kThreads) {
                    const TokenId ftok = step_any_forced ? s_step_forced[req] : -1;
                    if (ftok >= 0) {
                        if (cluster_rank > 0 || (req % clusters) != cluster_id) {
                            previous[req] = ftok;
                        }
                        s_shift_req[req] = 0u;
                        continue;
                    }
                    const bool is_filt_req =
                        batch_any_filter &&
                        (request_draft_temperature(p, req) != 0.0f) &&
                        request_has_draft_filter(p, req);
                    const unsigned use1 = uses[req] + 1u;
                    if (cluster_rank > 0 || (req % clusters) != cluster_id) {
                        const unsigned tag1 = use1 & ((1u << kExchangeTagBits) - 1u);
                        const auto* bcast_ptr = bcast_slot_ptr(view, req, use1);
                        const std::uint64_t bword = poll_local_slot<false>(view, bcast_ptr, req, tag1);
                        const TokenId tok = unpack_chosen_word(bword);
                        if (is_filt_req) {
                            s_shift_req[req] = (tok < 0) ? 3u : 2u;
                            local_filt = true;
                        } else if (tok < 0) {
                            s_shift_req[req] = 1u;
                            local_shift = true;
                        } else {
                            s_shift_req[req] = 0u;
                            if (has_next_step) previous[req] = tok;
                        }
                    } else {
                        if (is_filt_req) {
                            s_shift_req[req] = (s_shift_req[req] != 0u) ? 3u : 2u;
                            local_filt = true;
                        } else if (s_shift_req[req] != 0u) {
                            local_shift = true;
                        }
                    }
                    uses[req] = use1;
                }
                const bool step_any_shift = (__syncthreads_or(local_shift) != 0);
                const bool step_any_filt = batch_any_filter && (__syncthreads_or(local_filt) != 0);
                if (__builtin_expect(step_any_shift, 0)) {
                    if (threadIdx.x == 0) {
                        unsigned n_sh = 0u;
                        for (unsigned r = 0u; r < batch; ++r) {
                            if (s_shift_req[r] == 1u) {
                                s_shift_list[n_sh++] = static_cast<std::uint16_t>(r);
                            }
                        }
                        s_shift_count = n_sh;
                    }
                    __syncthreads();
                    const unsigned n_shift = s_shift_count;

                    // Pass 2: cross-CTA / cross-TP global finite raw_max reduction for shifted rows.
                    for (unsigned c0 = 0u; c0 < n_shift; c0 += 8u) {
                        const int chunk_cnt = static_cast<int>(min(8u, n_shift - c0));
                        score_shifted_wgmma_chunk<kResident>(
                            p, q_logits_slot_ids, s_plan_desc, s_plan_slot, s_plan_eff_row, s_plan_stack,
                            w2_map, w2_smem, stream_bars, embedding, previous,
                            s_shift_list + c0, chunk_cnt,
                            /*find_raw_max=*/true, s_raw_shift,
                            step_has_gram, eff_gram_steps, tile_begin, tiles, step,
                            s_draw_key, s_ban_shift, s_shift_gram,
                            warp_keys, cta_keys, warp_q_shift, cta_q, false);
                    }

                    cluster.sync();
                    if (cluster_rank == 0) {
                        for (unsigned si = threadIdx.x; si < n_shift; si += kThreads) {
                            const unsigned req = static_cast<unsigned>(s_shift_list[si]);
                            std::uint64_t key = cta_keys[req];
#pragma unroll
                            for (unsigned block = 1; block < C; ++block) {
                                key = key_max(key, *cluster.map_shared_rank(&cta_keys[req], block));
                            }
                            const unsigned use2 = uses[req] + 1u;
                            const unsigned owner = req % clusters;
                            const std::uint64_t word = exchange_word(key, use2);
                            if (cluster_id != owner) {
                                auto* dst = local_partial_ptr(view, req, cluster_id, owner, use2);
                                asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" :: "l"(dst), "l"(word) : "memory");
                            } else {
                                cta_keys[req] = word;
                            }
                        }
                        __syncthreads();
                    }
                    cluster.sync();

                    if (cluster_rank == 0) {
                        const unsigned warp_id = threadIdx.x >> 5;
                        const unsigned lane_id = threadIdx.x & 31u;
                        unsigned owned_idx = 0u;
                        for (unsigned si = 0u; si < n_shift; ++si) {
                            const unsigned req = static_cast<unsigned>(s_shift_list[si]);
                            if ((req % clusters) != cluster_id) continue;
                            if ((owned_idx++ % kWarps) != warp_id) continue;
                            const unsigned use2 = uses[req] + 1u;
                            const unsigned tag2 = use2 & ((1u << kExchangeTagBits) - 1u);
                            std::uint64_t my_k = kEmptyKey;
                            if (lane_id == cluster_id) {
                                my_k = cta_keys[req];
                            } else if (lane_id < clusters) {
                                const auto* src = local_partial_ptr(view, req, lane_id, cluster_id, use2);
                                my_k = poll_local_slot<false>(view, src, req, tag2);
                            }
                            const std::uint64_t rank_key = warp_key_max(my_k);
                            std::uint64_t final_key;
                            if (view.tp == 1) {
                                final_key = rank_key;
                            } else {
                                const auto off0 = hx_slot_offset(view, req, 0u, use2);
                                if (lane_id < static_cast<unsigned>(view.tp) &&
                                    lane_id != static_cast<unsigned>(view.rank)) {
                                    auto* dst = view.inbox[lane_id] + off0 + view.rank;
                                    asm volatile("st.relaxed.sys.global.u64 [%0], %1;"
                                                 :: "l"(dst), "l"(rank_key) : "memory");
                                }
                                std::uint64_t peer_k = kEmptyKey;
                                if (lane_id == static_cast<unsigned>(view.rank)) {
                                    peer_k = rank_key;
                                } else if (lane_id < static_cast<unsigned>(view.tp)) {
                                    const auto* src0 = view.inbox[view.rank] + off0 + lane_id;
                                    peer_k = poll_remote_peer_slot(view, src0, req, tag2, lane_id);
                                }
                                final_key = warp_key_max(peer_k);
                            }
                            if (lane_id == 0u) {
                                const std::uint32_t r_ord = exchange_score(final_key);
                                const float raw_max =
                                    (r_ord > 0u && r_ord < 0xffffffffu) ? unorder_score_bits(r_ord) : 0.0f;
                                s_raw_shift[req] = raw_max;
                                if (ctas > 1u) {
                                    auto* bcast_dst = bcast_slot_ptr(view, req, use2);
                                    const std::uint64_t bword =
                                        pack_chosen_word(static_cast<TokenId>(__float_as_uint(raw_max)), use2);
                                    asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                                                 :: "l"(bcast_dst), "l"(bword) : "memory");
                                }
                            }
                        }
                        __syncthreads();
                    }
                    for (unsigned si = threadIdx.x; si < n_shift; si += kThreads) {
                        const unsigned req = static_cast<unsigned>(s_shift_list[si]);
                        const unsigned use2 = uses[req] + 1u;
                        if (cluster_rank > 0 || (req % clusters) != cluster_id) {
                            const unsigned tag2 = use2 & ((1u << kExchangeTagBits) - 1u);
                            const auto* bcast_ptr = bcast_slot_ptr(view, req, use2);
                            const std::uint64_t bword = poll_local_slot<false>(view, bcast_ptr, req, tag2);
                            s_raw_shift[req] =
                                __uint_as_float(static_cast<std::uint32_t>(unpack_chosen_word(bword)));
                        }
                        uses[req] = use2;
                    }
                    __syncthreads();

                    // Pass 3: shifted Gumbel-max and shifted Q-LSE accumulation using global raw_max.
                    for (unsigned c0 = 0u; c0 < n_shift; c0 += 8u) {
                        const int chunk_cnt = static_cast<int>(min(8u, n_shift - c0));
                        score_shifted_wgmma_chunk<kResident>(
                            p, q_logits_slot_ids, s_plan_desc, s_plan_slot, s_plan_eff_row, s_plan_stack,
                            w2_map, w2_smem, stream_bars, embedding, previous,
                            s_shift_list + c0, chunk_cnt,
                            /*find_raw_max=*/false, s_raw_shift,
                            step_has_gram, eff_gram_steps, tile_begin, tiles, step,
                            s_draw_key, s_ban_shift, s_shift_gram,
                            warp_keys, cta_keys, warp_q_shift, cta_q, step_want_q);
                    }

                    cluster.sync();
                    if (cluster_rank == 0) {
                        constexpr int kMaxShiftPub = (kMarkovMaxRequests + kThreads - 1) / kThreads;
                        static_assert(kMaxShiftPub == 2);
                        std::uint64_t* pub_dst3[kMaxShiftPub];
                        std::uint64_t pub_word3[kMaxShiftPub];
                        int pub_n3 = 0;
                        for (unsigned si = threadIdx.x; si < n_shift; si += kThreads) {
                            const unsigned req = static_cast<unsigned>(s_shift_list[si]);
                            std::uint64_t key = cta_keys[req];
                            QAccum q;
                            if (step_want_q) q = cta_q[req];
#pragma unroll
                            for (unsigned block = 1; block < C; ++block) {
                                const auto other_key = *cluster.map_shared_rank(&cta_keys[req], block);
                                if (step_want_q) {
                                    const auto other_q = *cluster.map_shared_rank(&cta_q[req], block);
                                    q.lse = fast_merge_lse_pair_base2(q.lse, other_q.lse);
                                    if (other_key > key) q.selected = other_q.selected;
                                }
                                key = key_max(key, other_key);
                            }
                            const unsigned use3 = uses[req] + 1u;
                            const unsigned owner = req % clusters;
                            if (step_want_q) {
                                const uint4 qp4 = make_uint4(
                                    __float_as_uint(q.lse.max),
                                    __float_as_uint(q.lse.sumexp),
                                    __float_as_uint(q.selected),
                                    static_cast<std::uint32_t>(key_token(key)));
                                *reinterpret_cast<uint4*>(cluster_partial(p, req, cluster_id, use3)) = qp4;
                            }
                            const std::uint64_t word = exchange_word(key, use3);
                            if (cluster_id != owner) {
                                pub_dst3[pub_n3] = local_partial_ptr(view, req, cluster_id, owner, use3);
                                pub_word3[pub_n3] = word;
                                ++pub_n3;
                            } else {
                                cta_keys[req] = word;
                            }
                        }
                        if (step_want_q) {
                            asm volatile("fence.acq_rel.gpu;" ::: "memory");
                        }
#pragma unroll
                        for (int pi = 0; pi < kMaxShiftPub; ++pi) {
                            if (pi < pub_n3) {
                                asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                                             :: "l"(pub_dst3[pi]), "l"(pub_word3[pi]) : "memory");
                            }
                        }
                        __syncthreads();
                    }
                    cluster.sync();

                    if (cluster_rank == 0) {
                        const unsigned warp_id = threadIdx.x >> 5;
                        const unsigned lane_id = threadIdx.x & 31u;
                        unsigned owned_idx = 0u;
                        for (unsigned si = 0u; si < n_shift; ++si) {
                            const unsigned req = static_cast<unsigned>(s_shift_list[si]);
                            if ((req % clusters) != cluster_id) continue;
                            if ((owned_idx++ % kWarps) != warp_id) continue;
                            const unsigned use3 = uses[req] + 1u;
                            const unsigned tag3 = use3 & ((1u << kExchangeTagBits) - 1u);
                            std::uint64_t my_k = kEmptyKey;
                            if (lane_id == cluster_id) {
                                my_k = cta_keys[req];
                            } else if (lane_id < clusters) {
                                const auto* src = local_partial_ptr(view, req, lane_id, cluster_id, use3);
                                my_k = poll_local_slot<false>(view, src, req, tag3);
                            }
                            const std::uint64_t rank_key = warp_key_max(my_k);
                            std::uint64_t final_key;
                            if (view.tp == 1) {
                                final_key = rank_key;
                            } else {
                                const auto off0 = hx_slot_offset(view, req, 0u, use3);
                                if (lane_id < static_cast<unsigned>(view.tp) &&
                                    lane_id != static_cast<unsigned>(view.rank)) {
                                    auto* dst = view.inbox[lane_id] + off0 + view.rank;
                                    asm volatile("st.relaxed.sys.global.u64 [%0], %1;"
                                                 :: "l"(dst), "l"(rank_key) : "memory");
                                }
                                std::uint64_t peer_k = kEmptyKey;
                                if (lane_id == static_cast<unsigned>(view.rank)) {
                                    peer_k = rank_key;
                                } else if (lane_id < static_cast<unsigned>(view.tp)) {
                                    const auto* src0 = view.inbox[view.rank] + off0 + lane_id;
                                    peer_k = poll_remote_peer_slot(view, src0, req, tag3, lane_id);
                                }
                                final_key = warp_key_max(peer_k);
                            }
                            const bool all_masked = (exchange_score(final_key) == 0u);
                            TokenId chosen = 0;
                            if (__builtin_expect(all_masked, 0)) {
                                if (lane_id == 0u) {
                                    TokenId cand = previous[req];
                                    if (cand < 0 || cand >= kVocab || is_token_dynamically_banned(p, req, cand)) {
                                        cand = 0;
                                        for (TokenId t = 0; t <= kDynamicBanWidth; ++t) {
                                            if (!is_token_dynamically_banned(p, req, t)) {
                                                cand = t;
                                                break;
                                            }
                                        }
                                    }
                                    chosen = cand;
                                }
                            } else {
                                chosen = static_cast<TokenId>(exchange_token(final_key));
                            }
                            if (step_want_q || (all_masked && p.q_stats != nullptr)) {
                                asm volatile("fence.acq_rel.gpu;" ::: "memory");
                                if (__builtin_expect(all_masked, 0)) {
                                    if (lane_id == 0u) store_forced_q_stats(p, req, step, chosen);
                                } else {
                                    LogSumExp lse = markov_detail::empty_lse();
                                    float sel = -CUDART_INF_F;
                                    if (lane_id < clusters) {
                                        const uint4 qp4 = *reinterpret_cast<const uint4*>(
                                            cluster_partial(p, req, lane_id, use3));
                                        lse = {__uint_as_float(qp4.x), __uint_as_float(qp4.y)};
                                        if (static_cast<TokenId>(qp4.w) == chosen) sel = __uint_as_float(qp4.z);
                                    }
#pragma unroll
                                    for (int off = 16; off > 0; off >>= 1) {
                                        const float om = __shfl_xor_sync(kFullMask, lse.max, off);
                                        const float os = __shfl_xor_sync(kFullMask, lse.sumexp, off);
                                        const float osel = __shfl_xor_sync(kFullMask, sel, off);
                                        lse = fast_merge_lse_pair_base2(lse, {om, os});
                                        sel = fmaxf(sel, osel);
                                    }
                                    if (lane_id == 0u) {
                                        if (isfinite(lse.max)) lse.max = __fmul_rn(lse.max, kLn2);
                                        if (isfinite(sel)) sel = __fmul_rn(sel, kLn2);
                                        // Canonicalize shifted max == 0.0f to -0.0f so Verify rescans raw
                                        // q_logits with the matching shift while q_stats-only consumers keep
                                        // exact exp(sel - max) / sumexp probabilities.
                                        if (lse.max == 0.0f) lse.max = __uint_as_float(0x80000000u);
                                        markov_detail::store_q_stats(
                                            p.q_stats + (req * kDraftBlock + step) * 3, lse, sel);
                                    }
                                }
                            }
                            if (lane_id == 0u) {
                                if (ctas > 1u) {
                                    auto* bcast_dst = bcast_slot_ptr(view, req, use3);
                                    const std::uint64_t bword = pack_chosen_word(chosen, use3);
                                    asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                                                 :: "l"(bcast_dst), "l"(bword) : "memory");
                                }
                                previous[req] = chosen;
                                p.draft_tokens.row(req)[step] = chosen;
                            }
                        }
                        __syncthreads();
                    }
                    for (unsigned si = threadIdx.x; si < n_shift; si += kThreads) {
                        const unsigned req = static_cast<unsigned>(s_shift_list[si]);
                        const unsigned use3 = uses[req] + 1u;
                        if (cluster_rank > 0 || (req % clusters) != cluster_id) {
                            const unsigned tag3 = use3 & ((1u << kExchangeTagBits) - 1u);
                            const auto* bcast_ptr = bcast_slot_ptr(view, req, use3);
                            const std::uint64_t bword = poll_local_slot<false>(view, bcast_ptr, req, tag3);
                            if (has_next_step) previous[req] = unpack_chosen_word(bword);
                        }
                        uses[req] = use3;
                    }
                    __syncthreads();
                }

                // Filtered-support lossless draft sampling for active requests with top_k / top_p / min_p.
                // Aligns draft proposal support to target sampling filter while writing exact -inf pruned
                // q_logits and exact q_stats over the surviving support so Verify remains strictly lossless.
                if (__builtin_expect(step_any_filt, 0)) {
                    if (threadIdx.x == 0) {
                        unsigned n_fl = 0u;
                        for (unsigned r = 0u; r < batch; ++r) {
                            if (s_shift_req[r] >= 2u) {
                                s_shift_list[n_fl++] = static_cast<std::uint16_t>(r);
                            }
                        }
                        s_shift_count = n_fl;
                    }
                    __syncthreads();
                    const unsigned n_filt = s_shift_count;

                    // Pass A: exact unscaled finite raw_max for every filtered request.
                    // Partition per request so valid q_logits slots scan L2 float4 directly
                    // and missing slots run WGMMA without round-trip precision loss.
                    for (unsigned c0 = 0u; c0 < n_filt; c0 += 8u) {
                        const int chunk_cnt = static_cast<int>(min(8u, n_filt - c0));
                        int wgmma_cnt = 0;
                        for (int ci = 0; ci < chunk_cnt; ++ci) {
                            const unsigned req = static_cast<unsigned>(s_shift_list[c0 + ci]);
                            const std::int32_t q_slot = resolve_req_q_slot(p, q_logits_slot_ids, req);
                            if (q_slot >= 0) {
                                filt_qlogits_find_raw_max(
                                    p, q_slot, req, step, tile_begin, tiles, warp_keys, cta_keys);
                            } else {
                                if (threadIdx.x == 0) {
                                    s_filt_sub[wgmma_cnt] = static_cast<std::uint16_t>(req);
                                }
                                ++wgmma_cnt;
                            }
                        }
                        if (wgmma_cnt > 0) {
                            __syncthreads();
                            score_shifted_wgmma_chunk<kResident>(
                                p, q_logits_slot_ids, s_plan_desc, s_plan_slot, s_plan_eff_row, s_plan_stack,
                                w2_map, w2_smem, stream_bars, embedding, previous,
                                s_filt_sub, wgmma_cnt,
                                /*find_raw_max=*/true, s_raw_shift,
                                step_has_gram, eff_gram_steps, tile_begin, tiles, step,
                                s_draw_key, s_ban_shift, s_shift_gram,
                                warp_keys, cta_keys, warp_q_shift, cta_q, false);
                        }
                    }

                    cluster.sync();
                    if (cluster_rank == 0) {
                        for (unsigned si = threadIdx.x; si < n_filt; si += kThreads) {
                            const unsigned req = static_cast<unsigned>(s_shift_list[si]);
                            std::uint64_t key = cta_keys[req];
#pragma unroll
                            for (unsigned block = 1; block < C; ++block) {
                                key = key_max(key, *cluster.map_shared_rank(&cta_keys[req], block));
                            }
                            const unsigned use_a = uses[req] + 1u;
                            const unsigned owner = req % clusters;
                            const std::uint64_t word = exchange_word(key, use_a);
                            if (cluster_id != owner) {
                                auto* dst = local_partial_ptr(view, req, cluster_id, owner, use_a);
                                asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" :: "l"(dst), "l"(word) : "memory");
                            } else {
                                cta_keys[req] = word;
                            }
                        }
                        __syncthreads();
                    }
                    cluster.sync();

                    if (cluster_rank == 0) {
                        const unsigned warp_id = threadIdx.x >> 5;
                        const unsigned lane_id = threadIdx.x & 31u;
                        unsigned owned_idx = 0u;
                        for (unsigned si = 0u; si < n_filt; ++si) {
                            const unsigned req = static_cast<unsigned>(s_shift_list[si]);
                            if ((req % clusters) != cluster_id) continue;
                            if ((owned_idx++ % kWarps) != warp_id) continue;
                            const unsigned use_a = uses[req] + 1u;
                            const unsigned tag_a = use_a & ((1u << kExchangeTagBits) - 1u);
                            std::uint64_t my_k = kEmptyKey;
                            if (lane_id == cluster_id) {
                                my_k = cta_keys[req];
                            } else if (lane_id < clusters) {
                                const auto* src = local_partial_ptr(view, req, lane_id, cluster_id, use_a);
                                my_k = poll_local_slot<false>(view, src, req, tag_a);
                            }
                            const std::uint64_t rank_key = warp_key_max(my_k);
                            std::uint64_t final_key;
                            if (view.tp == 1) {
                                final_key = rank_key;
                            } else {
                                const auto off0 = hx_slot_offset(view, req, 0u, use_a);
                                if (lane_id < static_cast<unsigned>(view.tp) &&
                                    lane_id != static_cast<unsigned>(view.rank)) {
                                    auto* dst = view.inbox[lane_id] + off0 + view.rank;
                                    asm volatile("st.relaxed.sys.global.u64 [%0], %1;"
                                                 :: "l"(dst), "l"(rank_key) : "memory");
                                }
                                std::uint64_t peer_k = kEmptyKey;
                                if (lane_id == static_cast<unsigned>(view.rank)) {
                                    peer_k = rank_key;
                                } else if (lane_id < static_cast<unsigned>(view.tp)) {
                                    const auto* src0 = view.inbox[view.rank] + off0 + lane_id;
                                    peer_k = poll_remote_peer_slot(view, src0, req, tag_a, lane_id);
                                }
                                final_key = warp_key_max(peer_k);
                            }
                            if (lane_id == 0u) {
                                const std::uint32_t r_ord = exchange_score(final_key);
                                const float raw_max =
                                    (r_ord > 0u && r_ord < 0xffffffffu) ? unorder_score_bits(r_ord) : -CUDART_INF_F;
                                s_raw_shift[req] = raw_max;
                                if (ctas > 1u) {
                                    auto* bcast_dst = bcast_slot_ptr(view, req, use_a);
                                    const std::uint64_t bword =
                                        pack_chosen_word(static_cast<TokenId>(__float_as_uint(raw_max)), use_a);
                                    asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                                                 :: "l"(bcast_dst), "l"(bword) : "memory");
                                }
                            }
                        }
                        __syncthreads();
                    }
                    for (unsigned si = threadIdx.x; si < n_filt; si += kThreads) {
                        const unsigned req = static_cast<unsigned>(s_shift_list[si]);
                        const unsigned use_a = uses[req] + 1u;
                        if (cluster_rank > 0 || (req % clusters) != cluster_id) {
                            const unsigned tag_a = use_a & ((1u << kExchangeTagBits) - 1u);
                            const auto* bcast_ptr = bcast_slot_ptr(view, req, use_a);
                            const std::uint64_t bword = poll_local_slot<false>(view, bcast_ptr, req, tag_a);
                            s_raw_shift[req] =
                                __uint_as_float(static_cast<std::uint32_t>(unpack_chosen_word(bword)));
                        }
                        uses[req] = use_a;
                    }
                    __syncthreads();

                    // Process filtered requests in chunks of <= 8 (Pass B cutoff + Pass C resample/mask).
                    for (unsigned fc0 = 0u; fc0 < n_filt; fc0 += 8u) {
                        const int chunk_cnt = static_cast<int>(min(8u, n_filt - fc0));

                        // Pass B: resolve exact delta_cut per request in chunk.
                        // Parallelize TP bulk_inbox exchanges across distinct owner clusters (1 RTT for B<=16).
                        std::uint32_t hist_mask = 0u;
                        std::uint32_t owner_seen_mask = 0u;
                        bool owners_distinct = (clusters <= 32u);
                        for (int ci = 0; ci < chunk_cnt; ++ci) {
                            const unsigned req = static_cast<unsigned>(s_shift_list[fc0 + ci]);
                            const float raw_max = s_raw_shift[req];
                            const float t_draft = request_draft_temperature(p, req);
                            const float inv_t = __fdiv_rn(1.0f, t_draft);
                            const std::int32_t tk = p.top_k ? p.top_k[req] : 0;
                            const float tp_val = p.top_p ? p.top_p[req] : 1.0f;
                            const float mp_val = p.min_p ? p.min_p[req] : 0.0f;
                            const float delta_min_p = filt_delta_from_min_p(mp_val);
                            const bool can_bulk_tp =
                                (view.tp == 1) ||
                                (view.bulk_inbox[0] != nullptr && (req % clusters) < view.bulk_slot_capacity);
                            const bool need_hist =
                                isfinite(raw_max) && (tk != 1) && can_bulk_tp &&
                                ((tk > 1 && tk < kVocab) || (tp_val > 0.0f && tp_val < 1.0f));
                            if (threadIdx.x == 0) {
                                const float s_rm = __fmul_rn(raw_max, inv_t);
                                s_filt_use_sh[ci] =
                                    (!isfinite(raw_max) || !isfinite(s_rm) || fabsf(s_rm) > kUnshiftedGumbelLimit)
                                        ? 1u
                                        : 0u;
                                if (!isfinite(raw_max) || tk == 1) {
                                    s_filt_dcut[ci] = 0.0f;
                                } else if (!need_hist) {
                                    s_filt_dcut[ci] = fmaxf(0.0f, delta_min_p);
                                }
                            }
                            if (need_hist) {
                                hist_mask |= (1u << ci);
                                const unsigned ow = req % clusters;
                                if ((owner_seen_mask & (1u << ow)) != 0u) owners_distinct = false;
                                owner_seen_mask |= (1u << ow);
                            }
                        }
                        __syncthreads();

                        if (hist_mask != 0u && owners_distinct) {
                            // Parallel Pass B across all distinct-owner requests in this chunk (1 NVLink RTT!).
                            for (int ci = 0; ci < chunk_cnt; ++ci) {
                                if (((hist_mask >> ci) & 1u) == 0u) continue;
                                const unsigned req = static_cast<unsigned>(s_shift_list[fc0 + ci]);
                                const float raw_max = s_raw_shift[req];
                                const float t_draft = request_draft_temperature(p, req);
                                const float inv_t = __fdiv_rn(1.0f, t_draft);
                                const float mp_val = p.min_p ? p.min_p[req] : 0.0f;
                                const float delta_min_p = filt_delta_from_min_p(mp_val);

                                if (threadIdx.x < static_cast<unsigned>(kFiltHistBins)) {
                                    s_filt_h_sum[threadIdx.x] = 0.0f;
                                    s_filt_h_cnt[threadIdx.x] = 0u;
                                }
                                __syncthreads();

                                const std::int32_t q_slot = resolve_req_q_slot(p, q_logits_slot_ids, req);
                                if (q_slot >= 0) {
                                    filt_qlogits_hist64(
                                        p, q_slot, step, tile_begin, tiles, raw_max, inv_t, delta_min_p,
                                        s_filt_h_sum, s_filt_h_cnt);
                                } else {
                                    const std::uint16_t one_req = static_cast<std::uint16_t>(req);
                                    score_shifted_wgmma_chunk<kResident>(
                                        p, q_logits_slot_ids, s_plan_desc, s_plan_slot, s_plan_eff_row, s_plan_stack,
                                        w2_map, w2_smem, stream_bars, embedding, previous,
                                        &one_req, 1,
                                        /*find_raw_max=*/false, s_raw_shift,
                                        step_has_gram, eff_gram_steps, tile_begin, tiles, step,
                                        s_draw_key, s_ban_shift, s_shift_gram,
                                        warp_keys, cta_keys, warp_q_shift, cta_q, false,
                                        nullptr, nullptr, s_filt_h_sum, s_filt_h_cnt, delta_min_p);
                                }

                                cluster.sync();
                                if (cluster_rank == 0) {
                                    if (threadIdx.x < static_cast<unsigned>(kFiltHistBins)) {
                                        float hs = s_filt_h_sum[threadIdx.x];
                                        std::uint32_t hc = s_filt_h_cnt[threadIdx.x];
#pragma unroll
                                        for (unsigned block = 1; block < C; ++block) {
                                            hs += *cluster.map_shared_rank(&s_filt_h_sum[threadIdx.x], block);
                                            hc += *cluster.map_shared_rank(&s_filt_h_cnt[threadIdx.x], block);
                                        }
                                        const std::uint64_t hw =
                                            (static_cast<std::uint64_t>(__float_as_uint(hs)) << 32) |
                                            static_cast<std::uint64_t>(hc);
                                        filt_hist_partial(p, static_cast<unsigned>(ci), cluster_id)[threadIdx.x] = hw;
                                    }
                                    __syncthreads();
                                }
                                cluster.sync();
                            }

                            if (cluster_rank == 0) {
                                if (threadIdx.x == 0) {
                                    asm volatile("fence.acq_rel.gpu;" ::: "memory");
                                    for (int ci = 0; ci < chunk_cnt; ++ci) {
                                        if (((hist_mask >> ci) & 1u) == 0u) continue;
                                        const unsigned req = static_cast<unsigned>(s_shift_list[fc0 + ci]);
                                        const unsigned owner = req % clusters;
                                        if (cluster_id != owner) {
                                            const unsigned use_h = uses[req] + 1u;
                                            auto* dst = local_partial_ptr(view, req, cluster_id, owner, use_h);
                                            const std::uint64_t word = exchange_word(kEmptyKey, use_h);
                                            asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                                                         :: "l"(dst), "l"(word) : "memory");
                                        }
                                    }
                                }
                                __syncthreads();

                                // Find the unique ci (if any) owned by this cluster_id.
                                int my_ci = -1;
                                for (int ci = 0; ci < chunk_cnt; ++ci) {
                                    if (((hist_mask >> ci) & 1u) != 0u &&
                                        (static_cast<unsigned>(s_shift_list[fc0 + ci]) % clusters) == cluster_id) {
                                        my_ci = ci;
                                        break;
                                    }
                                }
                                if (my_ci >= 0) {
                                    const unsigned req = static_cast<unsigned>(s_shift_list[fc0 + my_ci]);
                                    const unsigned use_h = uses[req] + 1u;
                                    const unsigned tag_h = use_h & ((1u << kExchangeTagBits) - 1u);
                                    const std::int32_t tk = p.top_k ? p.top_k[req] : 0;
                                    const float tp_val = p.top_p ? p.top_p[req] : 1.0f;
                                    const float mp_val = p.min_p ? p.min_p[req] : 0.0f;
                                    const float delta_min_p = filt_delta_from_min_p(mp_val);

                                    if (threadIdx.x < clusters && threadIdx.x != cluster_id) {
                                        const auto* src = local_partial_ptr(view, req, threadIdx.x, cluster_id, use_h);
                                        (void)poll_local_slot<false>(view, src, req, tag_h);
                                    }
                                    __syncthreads();
                                    if (threadIdx.x == 0) {
                                        asm volatile("fence.acq_rel.gpu;" ::: "memory");
                                    }
                                    __syncthreads();
                                    if (threadIdx.x < static_cast<unsigned>(kFiltHistBins)) {
                                        float rs = 0.0f;
                                        std::uint32_t rc = 0u;
                                        for (unsigned c = 0u; c < clusters; ++c) {
                                            const std::uint64_t hw =
                                                filt_hist_partial(p, static_cast<unsigned>(my_ci), c)[threadIdx.x];
                                            rs += __uint_as_float(static_cast<std::uint32_t>(hw >> 32));
                                            rc += static_cast<std::uint32_t>(hw);
                                        }
                                        s_filt_h_sum[threadIdx.x] = rs;
                                        s_filt_h_cnt[threadIdx.x] = rc;
                                    }
                                    __syncthreads();

                                    if (view.tp > 1) {
                                        const std::uint32_t buse = view.bulk_uses[cluster_id] + 1u;
                                        const std::uint32_t btag = buse & ((1u << kExchangeTagBits) - 1u);
                                        const std::size_t phase_slot =
                                            (buse & 1u) * static_cast<std::size_t>(view.bulk_slot_capacity) + cluster_id;
                                        const std::size_t my_peer_off =
                                            (phase_slot * static_cast<std::size_t>(view.tp) +
                                             static_cast<std::size_t>(view.rank)) *
                                            kHeadExchangeBulkStrideWords;
                                        if (threadIdx.x < static_cast<unsigned>(kFiltHistBins)) {
                                            const std::uint64_t hw =
                                                (static_cast<std::uint64_t>(__float_as_uint(s_filt_h_sum[threadIdx.x])) << 32) |
                                                static_cast<std::uint64_t>(s_filt_h_cnt[threadIdx.x]);
                                            for (int q = 0; q < view.tp; ++q) {
                                                if (q != view.rank) {
                                                    auto* dst = view.bulk_inbox[q] + my_peer_off + threadIdx.x;
                                                    asm volatile("st.relaxed.sys.global.u64 [%0], %1;"
                                                                 :: "l"(dst), "l"(hw) : "memory");
                                                }
                                            }
                                        }
                                        __syncthreads();
                                        if (threadIdx.x == 0) {
                                            const std::uint64_t fw = static_cast<std::uint64_t>(btag);
                                            for (int q = 0; q < view.tp; ++q) {
                                                if (q != view.rank) {
                                                    auto* fdst = view.bulk_inbox[q] + my_peer_off +
                                                                 (kHeadExchangeBulkStrideWords - 1u);
                                                    asm volatile("st.release.sys.global.u64 [%0], %1;"
                                                                 :: "l"(fdst), "l"(fw) : "memory");
                                                }
                                            }
                                            junction::xchg::SpinWatch watch;
                                            for (int q = 0; q < view.tp; ++q) {
                                                if (q == view.rank) continue;
                                                const std::size_t q_off =
                                                    (phase_slot * static_cast<std::size_t>(view.tp) +
                                                     static_cast<std::size_t>(q)) *
                                                    kHeadExchangeBulkStrideWords;
                                                const auto* fsrc = view.bulk_inbox[view.rank] + q_off +
                                                                   (kHeadExchangeBulkStrideWords - 1u);
                                                std::uint64_t seen;
                                                for (;;) {
                                                    asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                                                                 : "=l"(seen) : "l"(fsrc) : "memory");
                                                    if (exchange_tag(seen) == btag) break;
                                                    watch.check(view.arena, [&](bool timeout, unsigned long long now,
                                                                                unsigned long long elapsed) {
                                                        if (timeout) {
                                                            junction::xchg::wait_timeout(
                                                                view.arena, junction::kWaitHeadExchange, view.rank,
                                                                btag, q, cluster_id, exchange_tag(seen), now, elapsed);
                                                        }
                                                    });
                                                }
                                            }
                                            view.bulk_uses[cluster_id] = buse;
                                        }
                                        __syncthreads();
                                        if (threadIdx.x < static_cast<unsigned>(kFiltHistBins)) {
                                            const float local_s = s_filt_h_sum[threadIdx.x];
                                            const std::uint32_t local_c = s_filt_h_cnt[threadIdx.x];
                                            float gs = 0.0f;
                                            std::uint32_t gc = 0u;
                                            for (int q = 0; q < view.tp; ++q) {
                                                if (q == view.rank) {
                                                    gs += local_s;
                                                    gc += local_c;
                                                } else {
                                                    const std::size_t q_off =
                                                        (phase_slot * static_cast<std::size_t>(view.tp) +
                                                         static_cast<std::size_t>(q)) *
                                                        kHeadExchangeBulkStrideWords;
                                                    std::uint64_t rw;
                                                    asm volatile("ld.relaxed.sys.global.u64 %0, [%1];"
                                                                 : "=l"(rw)
                                                                 : "l"(view.bulk_inbox[view.rank] + q_off + threadIdx.x)
                                                                 : "memory");
                                                    gs += __uint_as_float(static_cast<std::uint32_t>(rw >> 32));
                                                    gc += static_cast<std::uint32_t>(rw);
                                                }
                                            }
                                            s_filt_h_sum[threadIdx.x] = gs;
                                            s_filt_h_cnt[threadIdx.x] = gc;
                                        }
                                        __syncthreads();
                                    }

                                    if (threadIdx.x == 0) {
                                        float total_z = 0.0f;
                                        for (int b = 0; b < kFiltHistBins; ++b) total_z += s_filt_h_sum[b];
                                        float d_p = 1e9f;
                                        if (tp_val > 0.0f && tp_val < 1.0f && total_z > 0.0f) {
                                            const float target_z = tp_val * total_z;
                                            float cs = 0.0f;
                                            for (int b = 0; b < kFiltHistBins; ++b) {
                                                cs += s_filt_h_sum[b];
                                                if (cs >= target_z) {
                                                    if (b < kFiltHistBins - 1) {
                                                        d_p = static_cast<float>(b + 1) * kFiltHistBinWidth;
                                                    }
                                                    break;
                                                }
                                            }
                                        }
                                        float d_k = 1e9f;
                                        if (tk > 0 && tk < kVocab) {
                                            std::uint32_t cc = 0u;
                                            for (int b = 0; b < kFiltHistBins; ++b) {
                                                cc += s_filt_h_cnt[b];
                                                if (cc >= static_cast<std::uint32_t>(tk)) {
                                                    if (b < kFiltHistBins - 1) {
                                                        d_k = static_cast<float>(b + 1) * kFiltHistBinWidth;
                                                    }
                                                    break;
                                                }
                                            }
                                        }
                                        const float d_cut = fmaxf(0.0f, fminf(delta_min_p, fminf(d_p, d_k)));
                                        s_filt_dcut[my_ci] = d_cut;
                                        if (ctas > 1u) {
                                            auto* bcast_dst = bcast_slot_ptr(view, req, use_h);
                                            const std::uint64_t bword =
                                                pack_chosen_word(static_cast<TokenId>(__float_as_uint(d_cut)), use_h);
                                            asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                                                         :: "l"(bcast_dst), "l"(bword) : "memory");
                                        }
                                    }
                                    __syncthreads();
                                }
                            }
                            for (int ci = static_cast<int>(threadIdx.x); ci < chunk_cnt; ci += kThreads) {
                                if (((hist_mask >> ci) & 1u) == 0u) continue;
                                const unsigned req = static_cast<unsigned>(s_shift_list[fc0 + ci]);
                                const unsigned use_h = uses[req] + 1u;
                                if (cluster_rank > 0 || (req % clusters) != cluster_id) {
                                    const unsigned tag_h = use_h & ((1u << kExchangeTagBits) - 1u);
                                    const auto* bcast_ptr = bcast_slot_ptr(view, req, use_h);
                                    const std::uint64_t bword = poll_local_slot<false>(view, bcast_ptr, req, tag_h);
                                    s_filt_dcut[ci] =
                                        __uint_as_float(static_cast<std::uint32_t>(unpack_chosen_word(bword)));
                                }
                                uses[req] = use_h;
                            }
                            __syncthreads();
                        } else if (hist_mask != 0u) {
                            // Sequential fallback when two requests in a chunk share an owner cluster (B > 16).
                            for (int ci = 0; ci < chunk_cnt; ++ci) {
                                if (((hist_mask >> ci) & 1u) == 0u) continue;
                                const unsigned req = static_cast<unsigned>(s_shift_list[fc0 + ci]);
                                const float raw_max = s_raw_shift[req];
                                const float t_draft = request_draft_temperature(p, req);
                                const float inv_t = __fdiv_rn(1.0f, t_draft);
                                const std::int32_t tk = p.top_k ? p.top_k[req] : 0;
                                const float tp_val = p.top_p ? p.top_p[req] : 1.0f;
                                const float mp_val = p.min_p ? p.min_p[req] : 0.0f;
                                const float delta_min_p = filt_delta_from_min_p(mp_val);

                                if (threadIdx.x < static_cast<unsigned>(kFiltHistBins)) {
                                    s_filt_h_sum[threadIdx.x] = 0.0f;
                                    s_filt_h_cnt[threadIdx.x] = 0u;
                                }
                                __syncthreads();

                                const std::int32_t q_slot = resolve_req_q_slot(p, q_logits_slot_ids, req);
                                if (q_slot >= 0) {
                                    filt_qlogits_hist64(
                                        p, q_slot, step, tile_begin, tiles, raw_max, inv_t, delta_min_p,
                                        s_filt_h_sum, s_filt_h_cnt);
                                } else {
                                    const std::uint16_t one_req = static_cast<std::uint16_t>(req);
                                    score_shifted_wgmma_chunk<kResident>(
                                        p, q_logits_slot_ids, s_plan_desc, s_plan_slot, s_plan_eff_row, s_plan_stack,
                                        w2_map, w2_smem, stream_bars, embedding, previous,
                                        &one_req, 1,
                                        /*find_raw_max=*/false, s_raw_shift,
                                        step_has_gram, eff_gram_steps, tile_begin, tiles, step,
                                        s_draw_key, s_ban_shift, s_shift_gram,
                                        warp_keys, cta_keys, warp_q_shift, cta_q, false,
                                        nullptr, nullptr, s_filt_h_sum, s_filt_h_cnt, delta_min_p);
                                }

                                cluster.sync();
                                const unsigned use_h = uses[req] + 1u;
                                const unsigned tag_h = use_h & ((1u << kExchangeTagBits) - 1u);
                                const unsigned owner = req % clusters;
                                if (cluster_rank == 0) {
                                    if (threadIdx.x < static_cast<unsigned>(kFiltHistBins)) {
                                        float hs = s_filt_h_sum[threadIdx.x];
                                        std::uint32_t hc = s_filt_h_cnt[threadIdx.x];
#pragma unroll
                                        for (unsigned block = 1; block < C; ++block) {
                                            hs += *cluster.map_shared_rank(&s_filt_h_sum[threadIdx.x], block);
                                            hc += *cluster.map_shared_rank(&s_filt_h_cnt[threadIdx.x], block);
                                        }
                                        const std::uint64_t hw =
                                            (static_cast<std::uint64_t>(__float_as_uint(hs)) << 32) |
                                            static_cast<std::uint64_t>(hc);
                                        filt_hist_partial(p, 0u, cluster_id)[threadIdx.x] = hw;
                                    }
                                    __syncthreads();
                                    if (threadIdx.x == 0) {
                                        asm volatile("fence.acq_rel.gpu;" ::: "memory");
                                        if (cluster_id != owner) {
                                            auto* dst = local_partial_ptr(view, req, cluster_id, owner, use_h);
                                            const std::uint64_t word = exchange_word(kEmptyKey, use_h);
                                            asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                                                         :: "l"(dst), "l"(word) : "memory");
                                        }
                                    }
                                    __syncthreads();
                                }
                                cluster.sync();

                                if (cluster_rank == 0 && cluster_id == owner) {
                                    if (threadIdx.x < clusters && threadIdx.x != cluster_id) {
                                        const auto* src = local_partial_ptr(view, req, threadIdx.x, cluster_id, use_h);
                                        (void)poll_local_slot<false>(view, src, req, tag_h);
                                    }
                                    __syncthreads();
                                    if (threadIdx.x == 0) {
                                        asm volatile("fence.acq_rel.gpu;" ::: "memory");
                                    }
                                    __syncthreads();
                                    if (threadIdx.x < static_cast<unsigned>(kFiltHistBins)) {
                                        float rs = 0.0f;
                                        std::uint32_t rc = 0u;
                                        for (unsigned c = 0u; c < clusters; ++c) {
                                            const std::uint64_t hw = filt_hist_partial(p, 0u, c)[threadIdx.x];
                                            rs += __uint_as_float(static_cast<std::uint32_t>(hw >> 32));
                                            rc += static_cast<std::uint32_t>(hw);
                                        }
                                        s_filt_h_sum[threadIdx.x] = rs;
                                        s_filt_h_cnt[threadIdx.x] = rc;
                                    }
                                    __syncthreads();

                                    if (view.tp > 1) {
                                        const std::uint32_t buse = view.bulk_uses[cluster_id] + 1u;
                                        const std::uint32_t btag = buse & ((1u << kExchangeTagBits) - 1u);
                                        const std::size_t phase_slot =
                                            (buse & 1u) * static_cast<std::size_t>(view.bulk_slot_capacity) + cluster_id;
                                        const std::size_t my_peer_off =
                                            (phase_slot * static_cast<std::size_t>(view.tp) +
                                             static_cast<std::size_t>(view.rank)) *
                                            kHeadExchangeBulkStrideWords;
                                        if (threadIdx.x < static_cast<unsigned>(kFiltHistBins)) {
                                            const std::uint64_t hw =
                                                (static_cast<std::uint64_t>(__float_as_uint(s_filt_h_sum[threadIdx.x])) << 32) |
                                                static_cast<std::uint64_t>(s_filt_h_cnt[threadIdx.x]);
                                            for (int q = 0; q < view.tp; ++q) {
                                                if (q != view.rank) {
                                                    auto* dst = view.bulk_inbox[q] + my_peer_off + threadIdx.x;
                                                    asm volatile("st.relaxed.sys.global.u64 [%0], %1;"
                                                                 :: "l"(dst), "l"(hw) : "memory");
                                                }
                                            }
                                        }
                                        __syncthreads();
                                        if (threadIdx.x == 0) {
                                            const std::uint64_t fw = static_cast<std::uint64_t>(btag);
                                            for (int q = 0; q < view.tp; ++q) {
                                                if (q != view.rank) {
                                                    auto* fdst = view.bulk_inbox[q] + my_peer_off +
                                                                 (kHeadExchangeBulkStrideWords - 1u);
                                                    asm volatile("st.release.sys.global.u64 [%0], %1;"
                                                                 :: "l"(fdst), "l"(fw) : "memory");
                                                }
                                            }
                                            junction::xchg::SpinWatch watch;
                                            for (int q = 0; q < view.tp; ++q) {
                                                if (q == view.rank) continue;
                                                const std::size_t q_off =
                                                    (phase_slot * static_cast<std::size_t>(view.tp) +
                                                     static_cast<std::size_t>(q)) *
                                                    kHeadExchangeBulkStrideWords;
                                                const auto* fsrc = view.bulk_inbox[view.rank] + q_off +
                                                                   (kHeadExchangeBulkStrideWords - 1u);
                                                std::uint64_t seen;
                                                for (;;) {
                                                    asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                                                                 : "=l"(seen) : "l"(fsrc) : "memory");
                                                    if (exchange_tag(seen) == btag) break;
                                                    watch.check(view.arena, [&](bool timeout, unsigned long long now,
                                                                                unsigned long long elapsed) {
                                                        if (timeout) {
                                                            junction::xchg::wait_timeout(
                                                                view.arena, junction::kWaitHeadExchange, view.rank,
                                                                btag, q, cluster_id, exchange_tag(seen), now, elapsed);
                                                        }
                                                    });
                                                }
                                            }
                                            view.bulk_uses[cluster_id] = buse;
                                        }
                                        __syncthreads();
                                        if (threadIdx.x < static_cast<unsigned>(kFiltHistBins)) {
                                            const float local_s = s_filt_h_sum[threadIdx.x];
                                            const std::uint32_t local_c = s_filt_h_cnt[threadIdx.x];
                                            float gs = 0.0f;
                                            std::uint32_t gc = 0u;
                                            for (int q = 0; q < view.tp; ++q) {
                                                if (q == view.rank) {
                                                    gs += local_s;
                                                    gc += local_c;
                                                } else {
                                                    const std::size_t q_off =
                                                        (phase_slot * static_cast<std::size_t>(view.tp) +
                                                         static_cast<std::size_t>(q)) *
                                                        kHeadExchangeBulkStrideWords;
                                                    std::uint64_t rw;
                                                    asm volatile("ld.relaxed.sys.global.u64 %0, [%1];"
                                                                 : "=l"(rw)
                                                                 : "l"(view.bulk_inbox[view.rank] + q_off + threadIdx.x)
                                                                 : "memory");
                                                    gs += __uint_as_float(static_cast<std::uint32_t>(rw >> 32));
                                                    gc += static_cast<std::uint32_t>(rw);
                                                }
                                            }
                                            s_filt_h_sum[threadIdx.x] = gs;
                                            s_filt_h_cnt[threadIdx.x] = gc;
                                        }
                                        __syncthreads();
                                    }

                                    if (threadIdx.x == 0) {
                                        float total_z = 0.0f;
                                        for (int b = 0; b < kFiltHistBins; ++b) total_z += s_filt_h_sum[b];
                                        float d_p = 1e9f;
                                        if (tp_val > 0.0f && tp_val < 1.0f && total_z > 0.0f) {
                                            const float target_z = tp_val * total_z;
                                            float cs = 0.0f;
                                            for (int b = 0; b < kFiltHistBins; ++b) {
                                                cs += s_filt_h_sum[b];
                                                if (cs >= target_z) {
                                                    if (b < kFiltHistBins - 1) {
                                                        d_p = static_cast<float>(b + 1) * kFiltHistBinWidth;
                                                    }
                                                    break;
                                                }
                                            }
                                        }
                                        float d_k = 1e9f;
                                        if (tk > 0 && tk < kVocab) {
                                            std::uint32_t cc = 0u;
                                            for (int b = 0; b < kFiltHistBins; ++b) {
                                                cc += s_filt_h_cnt[b];
                                                if (cc >= static_cast<std::uint32_t>(tk)) {
                                                    if (b < kFiltHistBins - 1) {
                                                        d_k = static_cast<float>(b + 1) * kFiltHistBinWidth;
                                                    }
                                                    break;
                                                }
                                            }
                                        }
                                        const float d_cut = fmaxf(0.0f, fminf(delta_min_p, fminf(d_p, d_k)));
                                        s_filt_dcut[ci] = d_cut;
                                        if (ctas > 1u) {
                                            auto* bcast_dst = bcast_slot_ptr(view, req, use_h);
                                            const std::uint64_t bword =
                                                pack_chosen_word(static_cast<TokenId>(__float_as_uint(d_cut)), use_h);
                                            asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                                                         :: "l"(bcast_dst), "l"(bword) : "memory");
                                        }
                                    }
                                    __syncthreads();
                                } else {
                                    if (threadIdx.x == 0) {
                                        const auto* bcast_ptr = bcast_slot_ptr(view, req, use_h);
                                        const std::uint64_t bword = poll_local_slot<false>(view, bcast_ptr, req, tag_h);
                                        s_filt_dcut[ci] =
                                            __uint_as_float(static_cast<std::uint32_t>(unpack_chosen_word(bword)));
                                    }
                                    __syncthreads();
                                }
                                if (threadIdx.x == 0) {
                                    uses[req] = use_h;
                                }
                                __syncthreads();
                            }
                        }

                        // Pass C: filtered resample + in-place q_logits pruning + exact q_stats.
                        // Partition per request so every valid q_slot prunes q_logits to -inf in place
                        // while only missing-slot requests fall back to WGMMA rescoring.
                        int wgmma_cnt = 0;
                        for (int ci = 0; ci < chunk_cnt; ++ci) {
                            const unsigned req = static_cast<unsigned>(s_shift_list[fc0 + ci]);
                            const std::int32_t q_slot = resolve_req_q_slot(p, q_logits_slot_ids, req);
                            if (q_slot >= 0) {
                                std::int32_t dummy_qs = -1;
                                const DraftDrawKey dk =
                                    load_draft_draw_key(p, q_logits_slot_ids, req, static_cast<unsigned>(step), dummy_qs);
                                filt_qlogits_resample(
                                    p, q_slot, req, step, tile_begin, tiles,
                                    s_raw_shift[req], s_filt_dcut[ci], s_filt_use_sh[ci] != 0u,
                                    dk, step_want_q, warp_keys, cta_keys, warp_q_shift, cta_q);
                            } else {
                                if (threadIdx.x == 0) {
                                    s_filt_sub[wgmma_cnt] = static_cast<std::uint16_t>(req);
                                    s_filt_sub_dcut[wgmma_cnt] = s_filt_dcut[ci];
                                    s_filt_sub_sh[wgmma_cnt] = s_filt_use_sh[ci];
                                }
                                ++wgmma_cnt;
                            }
                        }
                        if (wgmma_cnt > 0) {
                            __syncthreads();
                            score_shifted_wgmma_chunk<kResident>(
                                p, q_logits_slot_ids, s_plan_desc, s_plan_slot, s_plan_eff_row, s_plan_stack,
                                w2_map, w2_smem, stream_bars, embedding, previous,
                                s_filt_sub, wgmma_cnt,
                                /*find_raw_max=*/false, s_raw_shift,
                                step_has_gram, eff_gram_steps, tile_begin, tiles, step,
                                s_draw_key, s_ban_shift, s_shift_gram,
                                warp_keys, cta_keys, warp_q_shift, cta_q, step_want_q,
                                s_filt_sub_dcut, s_filt_sub_sh);
                        }

                        cluster.sync();
                        if (cluster_rank == 0) {
                            std::uint64_t* pub_dst_f[8];
                            std::uint64_t pub_word_f[8];
                            int pub_n_f = 0;
                            for (int ci = static_cast<int>(threadIdx.x); ci < chunk_cnt; ci += kThreads) {
                                const unsigned req = static_cast<unsigned>(s_shift_list[fc0 + ci]);
                                std::uint64_t key = cta_keys[req];
                                QAccum q;
                                if (step_want_q) q = cta_q[req];
#pragma unroll
                                for (unsigned block = 1; block < C; ++block) {
                                    const auto other_key = *cluster.map_shared_rank(&cta_keys[req], block);
                                    if (step_want_q) {
                                        const auto other_q = *cluster.map_shared_rank(&cta_q[req], block);
                                        q.lse = fast_merge_lse_pair_base2(q.lse, other_q.lse);
                                        if (other_key > key) q.selected = other_q.selected;
                                    }
                                    key = key_max(key, other_key);
                                }
                                const unsigned use_c = uses[req] + 1u;
                                const unsigned owner = req % clusters;
                                if (step_want_q) {
                                    const uint4 qp4 = make_uint4(
                                        __float_as_uint(q.lse.max),
                                        __float_as_uint(q.lse.sumexp),
                                        __float_as_uint(q.selected),
                                        static_cast<std::uint32_t>(key_token(key)));
                                    *reinterpret_cast<uint4*>(cluster_partial(p, req, cluster_id, use_c)) = qp4;
                                }
                                const std::uint64_t word = exchange_word(key, use_c);
                                if (cluster_id != owner) {
                                    pub_dst_f[pub_n_f] = local_partial_ptr(view, req, cluster_id, owner, use_c);
                                    pub_word_f[pub_n_f] = word;
                                    ++pub_n_f;
                                } else {
                                    cta_keys[req] = word;
                                }
                            }
                            if (step_want_q) {
                                asm volatile("fence.acq_rel.gpu;" ::: "memory");
                            }
                            for (int pi = 0; pi < pub_n_f; ++pi) {
                                asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                                             :: "l"(pub_dst_f[pi]), "l"(pub_word_f[pi]) : "memory");
                            }
                            __syncthreads();
                        }
                        cluster.sync();

                        if (cluster_rank == 0) {
                            const unsigned warp_id = threadIdx.x >> 5;
                            const unsigned lane_id = threadIdx.x & 31u;
                            unsigned owned_idx = 0u;
                            for (int ci = 0; ci < chunk_cnt; ++ci) {
                                const unsigned req = static_cast<unsigned>(s_shift_list[fc0 + ci]);
                                if ((req % clusters) != cluster_id) continue;
                                if ((owned_idx++ % kWarps) != warp_id) continue;
                                const unsigned use_c = uses[req] + 1u;
                                const unsigned tag_c = use_c & ((1u << kExchangeTagBits) - 1u);
                                std::uint64_t my_k = kEmptyKey;
                                if (lane_id == cluster_id) {
                                    my_k = cta_keys[req];
                                } else if (lane_id < clusters) {
                                    const auto* src = local_partial_ptr(view, req, lane_id, cluster_id, use_c);
                                    my_k = poll_local_slot<false>(view, src, req, tag_c);
                                }
                                const std::uint64_t rank_key = warp_key_max(my_k);
                                std::uint64_t final_key;
                                if (view.tp == 1) {
                                    final_key = rank_key;
                                } else {
                                    const auto off0 = hx_slot_offset(view, req, 0u, use_c);
                                    if (lane_id < static_cast<unsigned>(view.tp) &&
                                        lane_id != static_cast<unsigned>(view.rank)) {
                                        auto* dst = view.inbox[lane_id] + off0 + view.rank;
                                        asm volatile("st.relaxed.sys.global.u64 [%0], %1;"
                                                     :: "l"(dst), "l"(rank_key) : "memory");
                                    }
                                    std::uint64_t peer_k = kEmptyKey;
                                    if (lane_id == static_cast<unsigned>(view.rank)) {
                                        peer_k = rank_key;
                                    } else if (lane_id < static_cast<unsigned>(view.tp)) {
                                        const auto* src0 = view.inbox[view.rank] + off0 + lane_id;
                                        peer_k = poll_remote_peer_slot(view, src0, req, tag_c, lane_id);
                                    }
                                    final_key = warp_key_max(peer_k);
                                }
                                const bool all_masked = (exchange_score(final_key) == 0u);
                                TokenId chosen = 0;
                                if (__builtin_expect(all_masked, 0)) {
                                    if (lane_id == 0u) {
                                        TokenId cand = previous[req];
                                        if (cand < 0 || cand >= kVocab || is_token_dynamically_banned(p, req, cand)) {
                                            cand = 0;
                                            for (TokenId t = 0; t <= kDynamicBanWidth; ++t) {
                                                if (!is_token_dynamically_banned(p, req, t)) {
                                                    cand = t;
                                                    break;
                                                }
                                            }
                                        }
                                        chosen = cand;
                                    }
                                } else {
                                    chosen = static_cast<TokenId>(exchange_token(final_key));
                                }
                                if (step_want_q || (all_masked && p.q_stats != nullptr)) {
                                    asm volatile("fence.acq_rel.gpu;" ::: "memory");
                                    if (__builtin_expect(all_masked, 0)) {
                                        if (lane_id == 0u) store_forced_q_stats(p, req, step, chosen);
                                    } else {
                                        LogSumExp lse = markov_detail::empty_lse();
                                        float sel = -CUDART_INF_F;
                                        if (lane_id < clusters) {
                                            const uint4 qp4 = *reinterpret_cast<const uint4*>(
                                                cluster_partial(p, req, lane_id, use_c));
                                            lse = {__uint_as_float(qp4.x), __uint_as_float(qp4.y)};
                                            if (static_cast<TokenId>(qp4.w) == chosen) sel = __uint_as_float(qp4.z);
                                        }
#pragma unroll
                                        for (int off = 16; off > 0; off >>= 1) {
                                            const float om = __shfl_xor_sync(kFullMask, lse.max, off);
                                            const float os = __shfl_xor_sync(kFullMask, lse.sumexp, off);
                                            const float osel = __shfl_xor_sync(kFullMask, sel, off);
                                            lse = fast_merge_lse_pair_base2(lse, {om, os});
                                            sel = fmaxf(sel, osel);
                                        }
                                        if (lane_id == 0u) {
                                            if (isfinite(lse.max)) lse.max = __fmul_rn(lse.max, kLn2);
                                            if (isfinite(sel)) sel = __fmul_rn(sel, kLn2);
                                            if (s_filt_use_sh[ci] != 0u && lse.max == 0.0f) {
                                                lse.max = __uint_as_float(0x80000000u);
                                            }
                                            markov_detail::store_q_stats(
                                                p.q_stats + (req * kDraftBlock + step) * 3, lse, sel);
                                        }
                                    }
                                }
                                if (__builtin_expect(all_masked && p.write_q_logits, 0)) {
                                    if (lane_id == 0u && chosen >= p.base.vocab_begin &&
                                        chosen < p.base.vocab_begin + p.base.width) {
                                        const std::int32_t q_slot = resolve_req_q_slot(p, q_logits_slot_ids, req);
                                        if (q_slot >= 0) {
                                            float* q_dst = p.q_logits +
                                                           (static_cast<std::size_t>(q_slot) * kDraftBlock + step) *
                                                               p.q_logits_stride +
                                                           (chosen - p.base.vocab_begin);
                                            asm volatile("st.global.cs.f32 [%0], %1;" :: "l"(q_dst), "f"(0.0f) : "memory");
                                        }
                                    }
                                }
                                if (lane_id == 0u) {
                                    if (ctas > 1u) {
                                        auto* bcast_dst = bcast_slot_ptr(view, req, use_c);
                                        const std::uint64_t bword = pack_chosen_word(chosen, use_c);
                                        asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                                                     :: "l"(bcast_dst), "l"(bword) : "memory");
                                    }
                                    previous[req] = chosen;
                                    p.draft_tokens.row(req)[step] = chosen;
                                }
                            }
                            __syncthreads();
                        }
                        for (int ci = static_cast<int>(threadIdx.x); ci < chunk_cnt; ci += kThreads) {
                            const unsigned req = static_cast<unsigned>(s_shift_list[fc0 + ci]);
                            const unsigned use_c = uses[req] + 1u;
                            if (cluster_rank > 0 || (req % clusters) != cluster_id) {
                                const unsigned tag_c = use_c & ((1u << kExchangeTagBits) - 1u);
                                const auto* bcast_ptr = bcast_slot_ptr(view, req, use_c);
                                const std::uint64_t bword = poll_local_slot<false>(view, bcast_ptr, req, tag_c);
                                if (has_next_step) previous[req] = unpack_chosen_word(bword);
                            }
                            uses[req] = use_c;
                        }
                        __syncthreads();
                    }
                }

                if (has_next_step) {
                    const bool next_forced_possible =
                        has_explicit_forced || (has_singleton_hints && step_any_plan);
                    unsigned next_local_bits = 0u;
                    if (step_any_plan && batch <= 16u) {
                        const unsigned warp_id = threadIdx.x >> 5;
                        const unsigned lane_id = threadIdx.x & 31u;
                        for (unsigned req = warp_id; req < batch; req += kWarps) {
                            const TokenId chosen = previous[req];
                            std::int32_t eff_row = s_plan_eff_row[req];
                            std::int32_t mask_id = -1;
                            std::uint64_t stk = 0ull;
                            const markov_detail::PlanTableDesc* desc = nullptr;
                            markov_detail::PlanTableDesc tmp_desc;
                            if (eff_row >= 0) {
                                stk = s_plan_stack[req];
                                desc = fetch_plan_desc(p, s_plan_desc, s_plan_slot, req, tmp_desc);
                                if (desc != nullptr) {
                                    mask_id = __ldg(desc->mask_ids + eff_row);
                                    markov_detail::plan_step_and_resolve_warp(
                                        *desc, eff_row, mask_id, stk, chosen, static_cast<int>(lane_id));
                                } else {
                                    eff_row = -1;
                                    mask_id = -1;
                                }
                                if (lane_id == 0u) {
                                    s_plan_eff_row[req] = eff_row;
                                    s_plan_stack[req] = stk;
                                    if (eff_row >= 0) next_local_bits |= 1u;
                                }
                            }
                            if (lane_id == 0u && next_forced_possible) {
                                const TokenId nft = resolve_step_forced_token(
                                    p, desc, eff_row, mask_id, stk, req, step + 1);
                                s_step_forced[req] = nft;
                                next_local_bits |= (nft >= 0) ? 2u : 4u;
                            }
                        }
                    } else if (step_any_plan || next_forced_possible) {
                        for (unsigned req = threadIdx.x; req < batch; req += kThreads) {
                            const TokenId chosen = previous[req];
                            std::int32_t eff_row = -1;
                            std::int32_t mask_id = -1;
                            std::uint64_t stk = 0ull;
                            const markov_detail::PlanTableDesc* desc = nullptr;
                            markov_detail::PlanTableDesc tmp_desc;
                            if (step_any_plan) {
                                eff_row = s_plan_eff_row[req];
                                if (eff_row >= 0) {
                                    stk = s_plan_stack[req];
                                    desc = fetch_plan_desc(p, s_plan_desc, s_plan_slot, req, tmp_desc);
                                    if (desc != nullptr) {
                                        mask_id = __ldg(desc->mask_ids + eff_row);
                                        markov_detail::plan_step_and_resolve_thread(
                                            *desc, eff_row, mask_id, stk, chosen);
                                    } else {
                                        eff_row = -1;
                                        mask_id = -1;
                                    }
                                    s_plan_eff_row[req] = eff_row;
                                    s_plan_stack[req] = stk;
                                    if (eff_row >= 0) next_local_bits |= 1u;
                                }
                            }
                            if (next_forced_possible) {
                                const TokenId nft = resolve_step_forced_token(
                                    p, desc, eff_row, mask_id, stk, req, step + 1);
                                s_step_forced[req] = nft;
                                next_local_bits |= (nft >= 0) ? 2u : 4u;
                            }
                        }
                    }
                    if (step_any_plan || next_forced_possible) {
                        const unsigned all_bits = reduce_step_flags(next_local_bits, s_meta_flags);
                        step_any_plan = (all_bits & 1u) != 0u;
                        step_any_forced = next_forced_possible && ((all_bits & 2u) != 0u);
                        step_all_forced = next_forced_possible && (batch > 0u) && ((all_bits & 4u) == 0u);
                    } else {
                        __syncthreads();
                    }
                }
            }
        }
        if (!handled_temp_step && has_next_step) {
            if (cluster_rank == 0) __syncthreads();
            const bool next_forced_possible =
                has_explicit_forced || (has_singleton_hints && step_any_plan);
            unsigned next_local_bits = 0u;
            if (step_any_plan && batch <= 16u) {
                const unsigned warp_id = threadIdx.x >> 5;
                const unsigned lane_id = threadIdx.x & 31u;
                for (unsigned req = warp_id; req < batch; req += kWarps) {
                    TokenId chosen = 0;
                    if (lane_id == 0u) {
                        const TokenId ftok = step_any_forced ? s_step_forced[req] : -1;
                        if (cluster_rank > 0 || (req % clusters) != cluster_id) {
                            if (ftok >= 0) {
                                chosen = ftok;
                                previous[req] = ftok;
                            } else {
                                const unsigned use = uses[req] + 1u;
                                const unsigned tag = use & ((1u << kExchangeTagBits) - 1u);
                                const auto* bcast_ptr = bcast_slot_ptr(view, req, use);
                                const std::uint64_t bword = poll_local_slot<false>(view, bcast_ptr, req, tag);
                                chosen = unpack_chosen_word(bword);
                                previous[req] = chosen;
                            }
                        } else {
                            chosen = previous[req];
                        }
                        if (ftok < 0) {
                            uses[req] += 1u;
                        }
                    }
                    chosen = __shfl_sync(kFullMask, chosen, 0);
                    std::int32_t eff_row = s_plan_eff_row[req];
                    std::int32_t mask_id = -1;
                    std::uint64_t stk = 0ull;
                    const markov_detail::PlanTableDesc* desc = nullptr;
                    markov_detail::PlanTableDesc tmp_desc;
                    if (eff_row >= 0) {
                        stk = s_plan_stack[req];
                        desc = fetch_plan_desc(p, s_plan_desc, s_plan_slot, req, tmp_desc);
                        if (desc != nullptr) {
                            mask_id = __ldg(desc->mask_ids + eff_row);
                            markov_detail::plan_step_and_resolve_warp(
                                *desc, eff_row, mask_id, stk, chosen, static_cast<int>(lane_id));
                        } else {
                            eff_row = -1;
                            mask_id = -1;
                        }
                        if (lane_id == 0u) {
                            s_plan_eff_row[req] = eff_row;
                            s_plan_stack[req] = stk;
                            if (eff_row >= 0) next_local_bits |= 1u;
                        }
                    }
                    if (lane_id == 0u && next_forced_possible) {
                        const TokenId nft = resolve_step_forced_token(
                            p, desc, eff_row, mask_id, stk, req, step + 1);
                        s_step_forced[req] = nft;
                        next_local_bits |= (nft >= 0) ? 2u : 4u;
                    }
                }
            } else {
                for (unsigned req = threadIdx.x; req < batch; req += kThreads) {
                    const TokenId ftok = step_any_forced ? s_step_forced[req] : -1;
                    TokenId chosen;
                    if (cluster_rank > 0 || (req % clusters) != cluster_id) {
                        if (ftok >= 0) {
                            chosen = ftok;
                            previous[req] = ftok;
                        } else {
                            const unsigned use = uses[req] + 1u;
                            const unsigned tag = use & ((1u << kExchangeTagBits) - 1u);
                            const auto* bcast_ptr = bcast_slot_ptr(view, req, use);
                            const std::uint64_t bword = poll_local_slot<false>(view, bcast_ptr, req, tag);
                            chosen = unpack_chosen_word(bword);
                            previous[req] = chosen;
                        }
                    } else {
                        chosen = previous[req];
                    }
                    if (ftok < 0) {
                        uses[req] += 1u;
                    }
                    std::int32_t eff_row = -1;
                    std::int32_t mask_id = -1;
                    std::uint64_t stk = 0ull;
                    const markov_detail::PlanTableDesc* desc = nullptr;
                    markov_detail::PlanTableDesc tmp_desc;
                    if (step_any_plan) {
                        eff_row = s_plan_eff_row[req];
                        if (eff_row >= 0) {
                            stk = s_plan_stack[req];
                            desc = fetch_plan_desc(p, s_plan_desc, s_plan_slot, req, tmp_desc);
                            if (desc != nullptr) {
                                mask_id = __ldg(desc->mask_ids + eff_row);
                                markov_detail::plan_step_and_resolve_thread(
                                    *desc, eff_row, mask_id, stk, chosen);
                            } else {
                                eff_row = -1;
                                mask_id = -1;
                            }
                            s_plan_eff_row[req] = eff_row;
                            s_plan_stack[req] = stk;
                            if (eff_row >= 0) next_local_bits |= 1u;
                        }
                    }
                    if (next_forced_possible) {
                        const TokenId nft = resolve_step_forced_token(
                            p, desc, eff_row, mask_id, stk, req, step + 1);
                        s_step_forced[req] = nft;
                        next_local_bits |= (nft >= 0) ? 2u : 4u;
                    }
                }
            }
            if (step_any_plan || next_forced_possible) {
                const unsigned all_bits = reduce_step_flags(next_local_bits, s_meta_flags);
                step_any_plan = (all_bits & 1u) != 0u;
                step_any_forced = next_forced_possible && ((all_bits & 2u) != 0u);
                step_all_forced = next_forced_possible && (batch > 0u) && ((all_bits & 4u) == 0u);
            } else {
                __syncthreads();
            }
        } else if (!handled_temp_step && cluster_rank == 0) {
            __syncthreads();
            for (unsigned req = threadIdx.x; req < batch; req += kThreads) {
                if (!(step_any_forced && s_step_forced[req] >= 0)) {
                    uses[req] += 1u;
                }
            }
            __syncthreads();
        }
    }

    if constexpr (kResident) {
        if (tiles > 0 && !w2_waited) {
            mbarrier_wait_parity(&w2_bar, 0u);
        }
    }

    if (cluster_rank == 0) {
        if (active_steps < kDraftBlock) {
            // Fill trailing unused draft slots with anchor token per owner cluster.
            for (unsigned req = cluster_id + threadIdx.x * clusters; req < batch; req += kThreads * clusters) {
                const TokenId anchor = p.anchors[req];
                for (int s = active_steps; s < kDraftBlock; ++s) {
                    p.draft_tokens.row(req)[s] = anchor;
                }
            }
        }
        for (unsigned req = threadIdx.x; req < batch; req += kThreads) {
            view.uses[req * kMarkovExchangeEntries + cluster_id] = uses[req];
        }
    }
}

// 1-block PDL-chained zero-bubble pinned draft publish kernel (< 2 us, static CUDA-Graph capturable).
// Supports both direct single-slot buffers (num_slots == 1, ring_slot_idx_dev == nullptr) and
// device-indexed ping-pong ring buffers (`slot = (*ring_slot_idx_dev) % num_slots`) so static
// SPEC_DRAFT CUDA Graphs never need re-capture or pointer updates across ping-pong ring slots.
// Chains PDL entry (`griddepcontrol.wait`) and exit (`griddepcontrol.launch_dependents`) so downstream
// kernels (e.g. `scatter_mtp_workspace_state`) overlap cleanly without breaking graph PDL chains.
__global__ void __launch_bounds__(kThreads, 1) publish_draft_ready_kernel(
    const TokenId* draft_tokens, std::size_t src_stride,
    const std::uint32_t* request_count, std::uint32_t request_capacity, int width,
    TokenId* pinned_draft_ring, std::size_t dst_row_stride, std::size_t dst_slot_stride,
    std::uint64_t* pinned_ready_seq_ring, std::size_t seq_slot_stride,
    const std::uint32_t* ring_slot_idx_dev, std::uint32_t num_slots,
    const std::uint64_t* draft_step_seq_dev) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

    std::uint32_t batch = request_capacity;
    if (request_count != nullptr) {
        asm volatile("ld.global.u32 %0, [%1];" : "=r"(batch) : "l"(request_count) : "memory");
        if (batch > request_capacity) __trap();
    }

    std::uint32_t slot = 0u;
    if (ring_slot_idx_dev != nullptr && num_slots > 1u) {
        std::uint32_t raw_slot = 0u;
        asm volatile("ld.global.u32 %0, [%1];" : "=r"(raw_slot) : "l"(ring_slot_idx_dev) : "memory");
        slot = raw_slot % num_slots;
    }

    TokenId* pinned_draft_out =
        (pinned_draft_ring != nullptr)
            ? (pinned_draft_ring + static_cast<std::size_t>(slot) * dst_slot_stride)
            : nullptr;
    std::uint64_t* pinned_draft_ready_seq =
        (pinned_ready_seq_ring != nullptr)
            ? (pinned_ready_seq_ring + static_cast<std::size_t>(slot) * seq_slot_stride)
            : nullptr;

    if (pinned_draft_out != nullptr && draft_tokens != nullptr && width > 0 && batch > 0u) {
        const std::size_t w_sz = static_cast<std::size_t>(width);
        const std::size_t total = static_cast<std::size_t>(batch) * w_sz;
        if (src_stride == w_sz && dst_row_stride == w_sz) {
            for (std::size_t idx = threadIdx.x; idx < total; idx += kThreads) {
                TokenId tok;
                asm volatile("ld.global.s32 %0, [%1];" : "=r"(tok) : "l"(draft_tokens + idx) : "memory");
                pinned_draft_out[idx] = tok;
            }
        } else {
            for (std::size_t idx = threadIdx.x; idx < total; idx += kThreads) {
                const std::size_t req = idx / w_sz;
                const std::size_t col = idx - req * w_sz;
                TokenId tok;
                asm volatile("ld.global.s32 %0, [%1];"
                             : "=r"(tok)
                             : "l"(draft_tokens + req * src_stride + col)
                             : "memory");
                pinned_draft_out[req * dst_row_stride + col] = tok;
            }
        }
        __threadfence_system();
        __syncthreads();
    }

    if (threadIdx.x == 0 && pinned_draft_ready_seq != nullptr && draft_step_seq_dev != nullptr) {
        std::uint64_t seq = 0ull;
        asm volatile("ld.global.u64 %0, [%1];" : "=l"(seq) : "l"(draft_step_seq_dev) : "memory");
        asm volatile("st.release.sys.global.u64 [%0], %1;"
                     :: "l"(pinned_draft_ready_seq), "l"(seq) : "memory");
    }
}

cudaError_t launch_publish_draft_ready_ring(
    const TokenId* draft_tokens, std::size_t src_stride,
    const std::uint32_t* request_count, std::uint32_t request_capacity, int width,
    TokenId* pinned_draft_ring, std::size_t dst_row_stride, std::size_t dst_slot_stride,
    std::uint64_t* pinned_ready_seq_ring, std::size_t seq_slot_stride,
    const std::uint32_t* ring_slot_idx_dev, std::uint32_t num_slots,
    const std::uint64_t* draft_step_seq_dev,
    bool pdl, cudaStream_t stream) {
    if (width < 0 || num_slots == 0u) return cudaErrorInvalidValue;
    if (num_slots > 1u && ring_slot_idx_dev == nullptr) return cudaErrorInvalidValue;
    if (ring_slot_idx_dev != nullptr &&
        reinterpret_cast<std::uintptr_t>(ring_slot_idx_dev) % alignof(std::uint32_t) != 0) {
        return cudaErrorInvalidValue;
    }
    if (pinned_draft_ring != nullptr &&
        (!draft_tokens || width == 0 || src_stride < static_cast<std::size_t>(width) ||
         dst_row_stride < static_cast<std::size_t>(width) ||
         (num_slots > 1u && dst_slot_stride < static_cast<std::size_t>(request_capacity) * dst_row_stride))) {
        return cudaErrorInvalidValue;
    }
    if (pinned_ready_seq_ring != nullptr &&
        (!draft_step_seq_dev || seq_slot_stride == 0 ||
         reinterpret_cast<std::uintptr_t>(pinned_ready_seq_ring) % alignof(std::uint64_t) != 0 ||
         reinterpret_cast<std::uintptr_t>(draft_step_seq_dev) % alignof(std::uint64_t) != 0)) {
        return cudaErrorInvalidValue;
    }
    if (pinned_draft_ring == nullptr && pinned_ready_seq_ring == nullptr) {
        return cudaSuccess;
    }

    cudaLaunchConfig_t config{};
    config.gridDim = dim3(1);
    config.blockDim = dim3(kThreads);
    config.dynamicSmemBytes = 0;
    config.stream = stream;
    cudaLaunchAttribute attr{};
    if (pdl) {
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        config.attrs = &attr;
        config.numAttrs = 1;
    }
    return cudaLaunchKernelEx(&config, publish_draft_ready_kernel, draft_tokens, src_stride, request_count,
                              request_capacity, width, pinned_draft_ring, dst_row_stride, dst_slot_stride,
                              pinned_ready_seq_ring, seq_slot_stride, ring_slot_idx_dev, num_slots,
                              draft_step_seq_dev);
}

template <int Tp, int C, bool Temperature>
cudaLaunchConfig_t launch_config(unsigned clusters, cudaLaunchAttribute (&attrs)[2], bool pdl, cudaStream_t stream) {
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(clusters * C);
    config.blockDim = dim3(kThreads);
    config.dynamicSmemBytes = kEmbeddingBytes<Temperature> + shared_weight_bytes<Tp>(config.gridDim.x);
    config.stream = stream;
    attrs[0].id = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim = {C, 1, 1};
    attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[1].val.programmaticStreamSerializationAllowed = 1;
    config.attrs = attrs;
    config.numAttrs = pdl ? 2 : 1;
    return config;
}

template <int Tp, int C, bool Temperature>
cudaError_t prepare_geometry(MarkovPlan& plan, unsigned first, unsigned last, unsigned shared_limit) {
    const auto kernel = markov_kernel<Tp, C, Temperature>;
    if constexpr (C > 8) {
        const auto status = cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        if (status == cudaErrorInvalidValue || status == cudaErrorNotSupported) return cudaSuccess;
        if (status != cudaSuccess) return status;
    }
    cudaFuncAttributes fn{};
    auto status = cudaFuncGetAttributes(&fn, kernel);
    if (status != cudaSuccess) return status;

    for (unsigned clusters = first; clusters >= last; --clusters) {
        if (!resident_gram_cache_fits<Tp>(clusters * C)) break;
        cudaLaunchAttribute attrs[2]{};
        auto config = launch_config<Tp, C, Temperature>(clusters, attrs, false, nullptr);
        if (config.dynamicSmemBytes + fn.sharedSizeBytes > shared_limit) continue;
        status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      config.dynamicSmemBytes);
        if (status != cudaSuccess) return status;
        (void)cudaFuncSetAttribute(
            kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        int active = 0;
        status = cudaOccupancyMaxActiveClusters(&active, kernel, &config);
        if constexpr (C > 8) {
            if (status == cudaErrorInvalidValue || status == cudaErrorNotSupported) return cudaSuccess;
        }
        if (status != cudaSuccess) return status;
        if (active >= static_cast<int>(clusters)) {
            plan.geometry = {Tp, C, clusters, Temperature};
            plan.active_clusters = active;
            return cudaSuccess;
        }
    }
    return cudaSuccess;
}

template <int Tp, bool Temperature>
cudaError_t prepare_tp(MarkovPlan& plan) {
    int shared_limit = 0;
    auto status = cudaDeviceGetAttribute(&shared_limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, plan.device);
    if (status != cudaSuccess) return status;
    // Distributed cluster ownership supports up to kMarkovExchangeEntries (16) clusters cleanly.
    // Prefer C=8 x 16 = 128 CTAs on a 132-SM device: fills 128/132 SMs (vs 112 for C=16 x 7),
    // achieves exact balanced 4 tiles/CTA (2+2 WG) for TP4 and 2 tiles/CTA (1+1 WG) for TP8,
    // halves intra-cluster DSM reduction (7 vs 15), and drops W2 dynamic SMEM to 128 KiB (160 KiB incl. embedding)!
    constexpr unsigned kMaxClusters = kMarkovExchangeEntries;  // 16
    constexpr unsigned kPreferredC8 = std::min(kTargetCtas<Tp> / 8u, kMaxClusters);  // 16 (128 CTAs!)
    status = prepare_geometry<Tp, 8, Temperature>(plan, kPreferredC8, 1u, shared_limit);
    if (status != cudaSuccess || plan.geometry.clusters != 0) return status;
    constexpr unsigned kFallbackC16 = std::min(kTargetCtas<Tp> / 16u, kMaxClusters);  // 8 (128 CTAs)
    status = prepare_geometry<Tp, 16, Temperature>(plan, kFallbackC16, 1u, shared_limit);
    if (status != cudaSuccess) return status;
    return plan.geometry.clusters ? cudaSuccess : cudaErrorInvalidConfiguration;
}

inline cudaError_t encode_w2_tma(CUtensorMap* out, const std::uint16_t* w2, int rows) {
    *out = {};
    const std::uint64_t gdim[2] = {static_cast<std::uint64_t>(kMarkovRank), static_cast<std::uint64_t>(rows)};
    const std::uint64_t gstr[1] = {static_cast<std::uint64_t>(kMarkovRank) * sizeof(std::uint16_t)};
    const std::uint32_t bdim[2] = {static_cast<std::uint32_t>(kBK), static_cast<std::uint32_t>(kTileRows)};
    const std::uint32_t estr[2] = {1u, 1u};
    const CUresult res = cuTensorMapEncodeTiled(
        out,
        CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        2,
        const_cast<std::uint16_t*>(w2),
        gdim,
        gstr,
        bdim,
        estr,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    return (res == CUDA_SUCCESS) ? cudaSuccess : cudaErrorInvalidValue;
}

template <int Tp, int C, bool Temperature>
cudaError_t launch_tp(const MarkovParams& p, const std::int32_t* q_logits_slot_ids, bool pdl, cudaStream_t stream) {
    if (!resident_gram_cache_fits<Tp>(p.exchange.geometry.clusters * C)) {
        return cudaErrorInvalidConfiguration;
    }
    CUtensorMap w2_map{};
    const auto enc = encode_w2_tma(&w2_map, p.w2, shard_width(Tp));
    if (enc != cudaSuccess) return enc;

    cudaLaunchAttribute attrs[2]{};
    const auto config = launch_config<Tp, C, Temperature>(p.exchange.geometry.clusters, attrs, pdl, stream);
    MarkovKernelParams kp{p, q_logits_slot_ids};
    if constexpr (Temperature) {
        if (kp.p.q_logits_stride == 0) kp.p.q_logits_stride = p.base.width;
        if (kp.p.q_logits_slab_capacity == 0) kp.p.q_logits_slab_capacity = p.request_capacity;
        return cudaLaunchKernelEx(&config, markov_kernel<Tp, C, true>, w2_map, kp);
    }
    return cudaLaunchKernelEx(&config, markov_kernel<Tp, C, Temperature>, w2_map, kp);
}

template <int Tp, bool Temperature>
cudaError_t dispatch_geometry(const MarkovPlan& plan, const MarkovParams& p, const std::int32_t* q_logits_slot_ids,
                              bool pdl, cudaStream_t stream) {
    switch (plan.geometry.cluster_ctas) {
        case 8: return launch_tp<Tp, 8, Temperature>(p, q_logits_slot_ids, pdl, stream);
        case 16: return launch_tp<Tp, 16, Temperature>(p, q_logits_slot_ids, pdl, stream);
        default: return cudaErrorInvalidConfiguration;
    }
}

template <bool Temperature>
cudaError_t dispatch(const MarkovPlan& plan, const MarkovParams& p, const std::int32_t* q_logits_slot_ids,
                     bool local, bool pdl, cudaStream_t stream) {
    const int tp = plan.geometry.tp;
    if ((tp != 1 && tp != 2 && tp != 4 && tp != 8) || p.base.width != shard_width(tp) ||
        p.exchange.geometry != plan.geometry || p.exchange.geometry.clusters == 0 ||
        p.exchange.geometry.clusters > kMarkovExchangeEntries ||
        p.base.row_stride < static_cast<std::size_t>(p.base.width) || p.base.row_stride % 4 != 0 ||
        p.base.vocab_begin < 0 || p.base.vocab_begin > kVocab - p.base.width || p.base.vocab_begin % p.base.width != 0 ||
        !p.base.data || reinterpret_cast<std::uintptr_t>(p.base.data) % 16 != 0 ||
        !p.w1 || reinterpret_cast<std::uintptr_t>(p.w1) % 16 != 0 ||
        !p.w2 || reinterpret_cast<std::uintptr_t>(p.w2) % 16 != 0 ||
        !p.request_count || p.request_capacity == 0 || p.request_capacity > kMarkovMaxRequests ||
        !p.anchors || !p.draft_tokens.data || p.draft_tokens.row_stride < kDraftBlock) {
        return cudaErrorInvalidValue;
    }
    if (plan.geometry.temperature != Temperature ||
        (p.active_steps == 0 && Temperature && p.skip_last_proposal) ||
        p.active_steps < 0 || p.active_steps > kDraftBlock) {
        return cudaErrorInvalidValue;
    }
    const int eff_steps = (p.active_steps > 0)
                              ? p.active_steps
                              : ((!Temperature && p.skip_last_proposal) ? (kDraftBlock - 1) : kDraftBlock);
    const int base_stride_rows = (p.base_req_stride_rows > 0) ? p.base_req_stride_rows : kDraftBlock;
    if (base_stride_rows < eff_steps || base_stride_rows > kDraftBlock) {
        return cudaErrorInvalidValue;
    }
    if constexpr (Temperature) {
        const bool has_rng = (p.rng != nullptr) || (p.rng_seeds != nullptr && p.rng_counters != nullptr);
        const bool needs_rng = (p.temperatures != nullptr || p.draft_temperatures != nullptr);
        if ((needs_rng && !has_rng) || !p.q_workspace ||
            p.q_workspace_bytes < markov_q_workspace_bytes(p.request_capacity) ||
            reinterpret_cast<std::uintptr_t>(p.q_workspace) % alignof(QPartial) != 0 ||
            (p.write_q_logits && (!p.q_logits ||
             (q_logits_slot_ids != nullptr && p.q_logits_slab_capacity == 0) ||
             (p.q_logits_stride != 0 && p.q_logits_stride < static_cast<std::size_t>(p.base.width))))) {
            return cudaErrorInvalidValue;
        }
    }
    const auto& view = p.exchange.hx;
    if (view.tp != (local ? 1 : tp) || view.rank < 0 || view.rank >= view.tp ||
        (!local && p.base.vocab_begin != view.rank * p.base.width) ||
        !view.uses || !view.arena || view.row_capacity < markov_exchange_rows(p.request_capacity)) {
        return cudaErrorInvalidValue;
    }
    for (int peer = 0; peer < view.tp; ++peer) {
        if (!view.inbox[peer]) return cudaErrorInvalidValue;
    }
    if (p.step0_grammar_bitmask != nullptr) {
        if (p.grammar_bitmask_steps > static_cast<std::uint32_t>(kDraftBlock) ||
            reinterpret_cast<std::uintptr_t>(p.step0_grammar_bitmask) % alignof(std::uint32_t) != 0) {
            return cudaErrorInvalidValue;
        }
        const std::uint32_t min_words =
            p.step0_bitmask_is_sharded
                ? static_cast<std::uint32_t>((p.base.width + 31) / 32)
                : static_cast<std::uint32_t>((p.base.vocab_begin + p.base.width + 31) / 32);
        if (p.step0_bitmask_stride < min_words) {
            return cudaErrorInvalidValue;
        }
    }
    if (p.constraint_requests != nullptr &&
        reinterpret_cast<std::uintptr_t>(p.constraint_requests) % alignof(std::int64_t) != 0) {
        return cudaErrorInvalidValue;
    }
    if (p.constraint_forced != nullptr &&
        reinterpret_cast<std::uintptr_t>(p.constraint_forced) % alignof(std::int64_t) != 0) {
        return cudaErrorInvalidValue;
    }
    const std::uint32_t ring_slots = (p.pinned_draft_ring_slots == 0u) ? 1u : p.pinned_draft_ring_slots;
    const std::uint32_t ring_max_reqs =
        (p.pinned_draft_ring_max_reqs > 0u) ? p.pinned_draft_ring_max_reqs : p.request_capacity;
    const std::size_t seq_slot_stride =
        (p.pinned_draft_ready_seq_slot_stride > 0) ? p.pinned_draft_ready_seq_slot_stride : 1;
    if (p.pinned_draft_out != nullptr || p.pinned_draft_ready_seq != nullptr) {
        if ((ring_slots > 1u && p.pinned_draft_ring_slot_idx_dev == nullptr) ||
            (p.pinned_draft_ring_slot_idx_dev != nullptr &&
             reinterpret_cast<std::uintptr_t>(p.pinned_draft_ring_slot_idx_dev) % alignof(std::uint32_t) != 0) ||
            (p.pinned_draft_out != nullptr && ring_max_reqs < p.request_capacity)) {
            return cudaErrorInvalidValue;
        }
        if (p.pinned_draft_ready_seq != nullptr &&
            (!p.draft_step_seq_dev ||
             reinterpret_cast<std::uintptr_t>(p.pinned_draft_ready_seq) % alignof(std::uint64_t) != 0 ||
             reinterpret_cast<std::uintptr_t>(p.draft_step_seq_dev) % alignof(std::uint64_t) != 0)) {
            return cudaErrorInvalidValue;
        }
    }
    int device = -1;
    const auto status = cudaGetDevice(&device);
    if (status != cudaSuccess) return status;
    if (plan.device != device) return cudaErrorInvalidDevice;
    cudaError_t launch_status = cudaErrorInvalidValue;
    switch (tp) {
        case 1: launch_status = dispatch_geometry<1, Temperature>(plan, p, q_logits_slot_ids, pdl, stream); break;
        case 2: launch_status = dispatch_geometry<2, Temperature>(plan, p, q_logits_slot_ids, pdl, stream); break;
        case 4: launch_status = dispatch_geometry<4, Temperature>(plan, p, q_logits_slot_ids, pdl, stream); break;
        case 8: launch_status = dispatch_geometry<8, Temperature>(plan, p, q_logits_slot_ids, pdl, stream); break;
        default: return cudaErrorInvalidValue;
    }
    if (launch_status != cudaSuccess) return launch_status;
    if (p.pinned_draft_out != nullptr || p.pinned_draft_ready_seq != nullptr) {
        return launch_publish_draft_ready_ring(
            p.draft_tokens.data, p.draft_tokens.row_stride, p.request_count, p.request_capacity, kDraftBlock,
            p.pinned_draft_out, kDraftBlock, static_cast<std::size_t>(ring_max_reqs) * kDraftBlock,
            p.pinned_draft_ready_seq, seq_slot_stride, p.pinned_draft_ring_slot_idx_dev, ring_slots,
            p.draft_step_seq_dev, pdl, stream);
    }
    return cudaSuccess;
}

}  // namespace

cudaError_t prepare_markov(int tp, MarkovPlan* out, bool temperature) {
    if (!out) return cudaErrorInvalidValue;
    *out = {};
    MarkovPlan plan{};
    auto status = cudaGetDevice(&plan.device);
    if (status != cudaSuccess) return status;
    switch (tp) {
        case 1: status = temperature ? prepare_tp<1, true>(plan) : prepare_tp<1, false>(plan); break;
        case 2: status = temperature ? prepare_tp<2, true>(plan) : prepare_tp<2, false>(plan); break;
        case 4: status = temperature ? prepare_tp<4, true>(plan) : prepare_tp<4, false>(plan); break;
        case 8: status = temperature ? prepare_tp<8, true>(plan) : prepare_tp<8, false>(plan); break;
        default: return cudaErrorInvalidValue;
    }
    if (status == cudaSuccess) *out = plan;
    return status;
}

cudaError_t prepare_markov(int tp, MarkovPlan* out) { return prepare_markov(tp, out, false); }

cudaError_t bind_markov_exchange(const MarkovPlan& plan, const HeadExchangeView& hx,
                                 const MarkovGeometry* rank_geometries, std::size_t rank_count,
                                 MarkovExchangeView* out) {
    if (!out) return cudaErrorInvalidValue;
    *out = {};
    int current = -1;
    const auto status = cudaGetDevice(&current);
    if (status != cudaSuccess) return status;
    if (current != plan.device) return cudaErrorInvalidDevice;
    if ((hx.tp != 2 && hx.tp != 4 && hx.tp != 8) || hx.tp != plan.geometry.tp || hx.rank < 0 || hx.rank >= hx.tp ||
        !hx.arena || !hx.uses || !rank_geometries || rank_count != static_cast<std::size_t>(hx.tp) ||
        !plan.geometry.clusters) {
        return cudaErrorInvalidValue;
    }
    for (std::size_t rank = 0; rank < rank_count; ++rank) {
        if (rank_geometries[rank] != plan.geometry || !hx.inbox[rank]) return cudaErrorInvalidConfiguration;
    }
    *out = {hx, plan.geometry};
    return cudaSuccess;
}

cudaError_t markov_greedy(const MarkovPlan& plan, const MarkovParams& p, bool pdl, cudaStream_t stream) {
    return dispatch<false>(plan, p, nullptr, plan.geometry.tp == 1, pdl, stream);
}

std::size_t markov_local_workspace_bytes(std::uint32_t capacity) {
    const std::size_t rows = markov_exchange_rows(capacity);
    return junction::kWaitHeaderBytes + rows * (2 * sizeof(std::uint64_t) + sizeof(std::uint32_t));
}

MarkovExchangeView bind_markov_local_workspace(const MarkovPlan& plan, void* workspace, std::uint32_t capacity) {
    if (!workspace) return {};
    HeadExchangeView view{};
    auto* bytes = static_cast<unsigned char*>(workspace);
    view.row_capacity = markov_exchange_rows(capacity);
    view.arena = bytes;
    view.inbox[0] = reinterpret_cast<std::uint64_t*>(bytes + junction::kWaitHeaderBytes);
    view.uses = reinterpret_cast<std::uint32_t*>(view.inbox[0] + 2 * view.row_capacity);
    view.rank = 0;
    view.tp = 1;
    return {view, plan.geometry};
}

cudaError_t markov_greedy_local(const MarkovPlan& plan, const MarkovParams& p, bool pdl, cudaStream_t stream) {
    return dispatch<false>(plan, p, nullptr, true, pdl, stream);
}

std::size_t markov_q_workspace_bytes(std::uint32_t capacity) {
    return 2 * static_cast<std::size_t>(markov_exchange_rows(capacity)) * sizeof(QPartial) +
           kMarkovFiltHistWorkspaceBytes;
}

cudaError_t markov_sample(const MarkovPlan& plan, const MarkovParams& p, bool pdl, cudaStream_t stream) {
    return dispatch<true>(plan, p, nullptr, plan.geometry.tp == 1, pdl, stream);
}

cudaError_t markov_sample_local(const MarkovPlan& plan, const MarkovParams& p, bool pdl, cudaStream_t stream) {
    return dispatch<true>(plan, p, nullptr, true, pdl, stream);
}

cudaError_t markov_sample_ex(const MarkovPlan& plan, const MarkovParams& p, const std::int32_t* q_logits_slot_ids,
                             bool local, bool pdl, cudaStream_t stream) {
    return dispatch<true>(plan, p, q_logits_slot_ids, local || (plan.geometry.tp == 1), pdl, stream);
}

cudaError_t publish_draft_ready(const TokenId* draft_tokens, const std::uint32_t* request_count,
                                std::uint32_t request_capacity, int width, TokenId* pinned_draft_out,
                                std::uint64_t* pinned_draft_ready_seq, const std::uint64_t* draft_step_seq_dev,
                                bool pdl, cudaStream_t stream) {
    return launch_publish_draft_ready_ring(
        draft_tokens, static_cast<std::size_t>(width), request_count, request_capacity, width, pinned_draft_out,
        static_cast<std::size_t>(width), 0, pinned_draft_ready_seq, 1, nullptr, 1u, draft_step_seq_dev, pdl, stream);
}

cudaError_t publish_draft_ready_ring(const TokenId* draft_tokens, const std::uint32_t* request_count,
                                     std::uint32_t request_capacity, int width,
                                     TokenId* pinned_draft_ring, std::uint32_t ring_max_reqs,
                                     std::uint64_t* pinned_ready_seq_ring, std::size_t ready_seq_slot_stride,
                                     const std::uint32_t* ring_slot_idx_dev, std::uint32_t num_slots,
                                     const std::uint64_t* draft_step_seq_dev,
                                     bool pdl, cudaStream_t stream) {
    if (num_slots == 0u) return cudaErrorInvalidValue;
    const std::uint32_t eff_ring_max_reqs = (ring_max_reqs > 0u) ? ring_max_reqs : request_capacity;
    if (pinned_draft_ring != nullptr && eff_ring_max_reqs < request_capacity) {
        return cudaErrorInvalidValue;
    }
    const std::size_t eff_seq_stride = (ready_seq_slot_stride > 0) ? ready_seq_slot_stride : 1;
    const std::size_t dst_slot_stride =
        (width > 0) ? (static_cast<std::size_t>(eff_ring_max_reqs) * static_cast<std::size_t>(width)) : 0;
    return launch_publish_draft_ready_ring(
        draft_tokens, static_cast<std::size_t>(width), request_count, request_capacity, width, pinned_draft_ring,
        static_cast<std::size_t>(width), dst_slot_stride, pinned_ready_seq_ring, eff_seq_stride, ring_slot_idx_dev,
        num_slots, draft_step_seq_dev, pdl, stream);
}

}  // namespace deepseek_v41::kernels::sm90a::sample
