#pragma once

#include "sample_device.cuh"
#include "sample_markov.h"

#include <math_constants.h>

#include <cstddef>
#include <cstdint>

namespace deepseek_v41::kernels::sm90a::sample::markov_detail {

struct LogSumExp {
    float max;
    float sumexp;
};

__device__ __forceinline__ LogSumExp empty_lse() { return {-CUDART_INF_F, 0.0f}; }

__device__ __forceinline__ LogSumExp merge_lse(LogSumExp left, LogSumExp right) {
    if (isnan(left.max) || isnan(right.max)) return {CUDART_NAN_F, CUDART_NAN_F};
    if (left.sumexp == 0) return right;
    if (right.sumexp == 0) return left;
    if (left.max == right.max) return {left.max, __fadd_rn(left.sumexp, right.sumexp)};
    if (left.max < right.max) {
        const auto smaller = left;
        left = right;
        right = smaller;
    }
    return {left.max, __fadd_rn(left.sumexp, __fmul_rn(right.sumexp, expf(right.max - left.max)))};
}

__device__ __forceinline__ float prob_from_lse(float s, LogSumExp lse) {
    if (isnan(lse.max) || isnan(s)) return CUDART_NAN_F;
    if (lse.sumexp <= 0.0f) return 0.0f;
    if (isinf(lse.max) && lse.max > 0.0f) {
        return (isinf(s) && s > 0.0f) ? __fdiv_rn(1.0f, lse.sumexp) : 0.0f;
    }
    if (s == -CUDART_INF_F) return 0.0f;
    return __fdiv_rn(expf(s - lse.max), lse.sumexp);
}

__device__ __forceinline__ float effective_temperature(float request, float draft) {
    const float temperature = draft < 0.0f ? request : draft;
    return temperature > 0.0f ? fmaxf(temperature, kMinTemperature) : 0.0f;
}

__device__ __forceinline__ RowScore draft_draw(float temperature, std::uint64_t seed, std::uint64_t counter,
                                               std::uint32_t anchor_position, unsigned step) {
    return {true, temperature, seed, anchor_position + 1u + step, kDomainDraft,
            static_cast<std::uint32_t>(counter)};
}

__device__ __forceinline__ Philox4 draft_words(const RowScore& draw, unsigned token) {
    return philox4x32_10(token >> 2, draw.position, draw.domain, draw.round, draw.seed);
}

__device__ __forceinline__ float scale_and_accumulate(float logit, const RowScore& draw, LogSumExp& lse) {
    const float scaled = __fdiv_rn(logit, draw.temperature);
    lse = merge_lse(lse, {scaled, scaled == -CUDART_INF_F ? 0.0f : 1.0f});
    return scaled;
}

__device__ __forceinline__ std::uint64_t draft_key(float scaled, unsigned word, unsigned token) {
    const float score = isfinite(scaled) ? __fadd_rn(scaled, gumbel_from_word(word)) : scaled;
    return make_key(__float_as_uint(score), token);
}

__device__ __forceinline__ void store_q_stats(float* out, LogSumExp lse, float selected) {
    out[0] = lse.max;
    out[1] = lse.sumexp;
    out[2] = selected;
}

template <typename T>
__device__ __forceinline__ const T* i64_to_ptr(std::int64_t raw) {
    return reinterpret_cast<const T*>(static_cast<std::uintptr_t>(static_cast<std::uint64_t>(raw)));
}

// Coherent 32-bit global load for per-wave updated control arrays (bans, forced tokens).
__device__ __forceinline__ std::int32_t ld_global_s32_coherent(const std::int32_t* ptr) {
    std::int32_t val = 0;
    asm("ld.global.s32 %0, [%1];" : "=r"(val) : "l"(ptr));
    return val;
}

// Coherent 64-bit global load for per-wave updated `constraint_requests` / `constraint_forced`.
// Ordered after the kernel's `griddepcontrol.wait` volatile memory barrier while
// allowing Hopper LSU memory-level parallelism across descriptor fields.
__device__ __forceinline__ std::int64_t ld_global_s64_coherent(const std::int64_t* ptr) {
    std::int64_t val = 0ll;
    asm("ld.global.s64 %0, [%1];" : "=l"(val) : "l"(ptr));
    return val;
}

inline constexpr std::int32_t kPlanBitmapExtMagic = 0x4B424D50;  // "KBMP"
inline constexpr std::uint32_t kPlanBitmapEffectFlag = 0x8000u;

// Cached immutable table descriptor for one Plan (plus optional device singleton table
// and optional seen-field bitmap guard/effect extension).
struct __align__(8) PlanTableDesc {
    const std::uint32_t* masks;      // [M, global_mask_words]
    const std::int32_t* mask_ids;    // [S]
    const std::int32_t* offsets;     // [S + 1]
    const std::int32_t* tokens;      // [E] sorted ascending per row
    const std::int32_t* targets;     // [E]
    const std::int32_t* defaults;    // [S]
    const std::int32_t* effects;     // [E] nullable
    const std::int32_t* contexts;    // [S] nullable
    const std::int32_t* forced;      // [M] nullable device singleton hints
    const std::int32_t* bitmap_ext;  // nullable 8B-aligned KBMP extension header
    std::int32_t total_states;       // S
    std::int32_t global_mask_words;  // ceil(V / 32)
};

__device__ __forceinline__ bool plan_bitmap_eval_guard(
    const std::int32_t* __restrict__ ext,
    std::int32_t gid,
    std::uint64_t seen) {
    if (gid < 0) return true;
    if (ext == nullptr) return false;
    const std::int32_t ng = __ldg(ext + 1);
    if (gid >= ng) return false;
    const auto* guards = reinterpret_cast<const std::uint64_t*>(ext + __ldg(ext + 3));
    const std::size_t base = static_cast<std::size_t>(gid) * 3u;
    const std::uint64_t m0 = __ldg(guards + base + 0u);
    const std::uint64_t m1 = __ldg(guards + base + 1u);
    const std::uint64_t a0 = __ldg(guards + base + 2u);
    return ((seen & m0) == 0ull) && ((seen & m1) == m1) && (a0 == 0ull || (seen & a0) != a0);
}

__device__ __forceinline__ bool plan_bitmap_row_has_guards(
    const std::int32_t* __restrict__ ext,
    std::int32_t eff_row) {
    if (ext == nullptr || eff_row < 0) return false;
    const std::int32_t* g_offsets = ext + __ldg(ext + 6);
    return __ldg(g_offsets + eff_row) < __ldg(g_offsets + eff_row + 1);
}

__device__ __forceinline__ std::uint32_t plan_bitmap_overlay_word(
    const std::int32_t* __restrict__ ext,
    std::int32_t eff_row,
    std::uint64_t seen,
    std::int32_t gw) {
    if (ext == nullptr || eff_row < 0 || gw < 0) return 0u;
    const std::int32_t* g_offsets = ext + __ldg(ext + 6);
    const std::int32_t lo = __ldg(g_offsets + eff_row);
    const std::int32_t hi = __ldg(g_offsets + eff_row + 1);
    if (lo >= hi) return 0u;
    const std::int32_t* g_words = ext + __ldg(ext + 7);
    std::int32_t l = lo;
    std::int32_t r = hi;
    while (l < r) {
        const std::int32_t mid = l + ((r - l) >> 1);
        if (__ldg(g_words + mid) < gw) {
            l = mid + 1;
        } else {
            r = mid;
        }
    }
    if (l >= hi || __ldg(g_words + l) != gw) return 0u;
    const auto* g_bits = reinterpret_cast<const std::uint32_t*>(ext + __ldg(ext + 8));
    const std::int32_t* g_guards = ext + __ldg(ext + 9);
    std::uint32_t acc = 0u;
    for (std::int32_t i = l; i < hi && __ldg(g_words + i) == gw; ++i) {
        if (plan_bitmap_eval_guard(ext, __ldg(g_guards + i), seen)) {
            acc |= __ldg(g_bits + i);
        }
    }
    return acc;
}

__device__ __forceinline__ void plan_apply_stack_effect(
    std::uint64_t& stack,
    std::uint32_t eff,
    const std::int32_t* __restrict__ ext) {
    if (eff == 0u) return;
    if ((eff & kPlanBitmapEffectFlag) != 0u) {
        if (ext == nullptr) return;
        const std::uint32_t idx = ((eff >> 16) << 15) | (eff & 0x7fffu);
        const std::uint32_t nf = static_cast<std::uint32_t>(__ldg(ext + 2));
        if (idx < nf) {
            const auto* effects = reinterpret_cast<const std::uint64_t*>(ext + __ldg(ext + 4));
            const std::size_t base = static_cast<std::size_t>(idx) * 2u;
            const std::uint64_t clr = __ldg(effects + base + 0u);
            const std::uint64_t set = __ldg(effects + base + 1u);
            stack = (stack & ~clr) | set;
        }
        return;
    }
    const std::uint32_t pop_bits = (eff & 0xffu) << 1;
    const std::uint32_t push_bits = ((eff >> 8) & 0xffu) << 1;
    const std::uint64_t pushed = static_cast<std::uint64_t>(eff >> 16);
    stack = (pop_bits < 64u) ? (stack >> pop_bits) : 0ull;
    stack = ((push_bits < 64u) ? (stack << push_bits) : 0ull) | pushed;
}

__device__ __forceinline__ std::int32_t plan_effective_row(
    std::int32_t state,
    std::uint64_t stack,
    const std::int32_t* contexts_ptr,
    std::int32_t total_states) {
    if (state < 0 || state >= total_states) return -1;
    if (contexts_ptr == nullptr) return state;
    const std::int32_t ctx_mask = __ldg(contexts_ptr + state);
    if (ctx_mask == 0) return state;
    const std::uint64_t ctx_bits = stack & static_cast<std::uint64_t>(static_cast<std::uint32_t>(ctx_mask));
    const std::int64_t eff64 = static_cast<std::int64_t>(state) + static_cast<std::int64_t>(ctx_bits);
    return (eff64 >= 0ll && eff64 < static_cast<std::int64_t>(total_states)) ? static_cast<std::int32_t>(eff64) : -1;
}

__device__ __forceinline__ bool plan_mask_allows_token(
    const PlanTableDesc& desc,
    std::int32_t eff_row,
    std::int32_t mask_id,
    std::uint64_t stack,
    TokenId tok) {
    if (desc.masks == nullptr || mask_id < 0 || tok < 0) return false;
    const std::int32_t word_idx = tok >> 5;
    if (word_idx >= desc.global_mask_words) return false;
    std::uint32_t word = __ldg(
        desc.masks + static_cast<std::size_t>(mask_id) * static_cast<std::size_t>(desc.global_mask_words) +
        static_cast<std::size_t>(word_idx));
    if (desc.bitmap_ext != nullptr && eff_row >= 0) {
        word |= plan_bitmap_overlay_word(desc.bitmap_ext, eff_row, stack, word_idx);
    }
    return ((word >> (tok & 31)) & 1u) != 0u;
}

// Loads a request's immutable Plan descriptor and initial (base_state, stack) from global memory.
// Returns true iff masks_ptr != 0 (i.e. request is plan-managed and must not fall back to step0 bitmask).
__device__ __forceinline__ bool plan_load_desc_from_global(
    const std::int64_t* constraint_requests,
    const std::int64_t* constraint_forced,
    unsigned req,
    PlanTableDesc& out_desc,
    std::int32_t& out_init_state,
    std::uint64_t& out_init_stack) {
    out_desc = {};
    out_init_state = -1;
    out_init_stack = 0ull;
    if (constraint_requests == nullptr) return false;
    const std::int64_t* rdesc =
        constraint_requests + static_cast<std::size_t>(req) * kMarkovConstraintReqStride;
    const std::int64_t masks_raw = ld_global_s64_coherent(rdesc + kMarkovConstraintReqMasksPtr);
    if (masks_raw == 0ll) return false;

    const std::int64_t mask_ids_raw = ld_global_s64_coherent(rdesc + kMarkovConstraintReqMaskIdsPtr);
    const std::int64_t offsets_raw = ld_global_s64_coherent(rdesc + kMarkovConstraintReqOffsetsPtr);
    const std::int64_t tokens_raw = ld_global_s64_coherent(rdesc + kMarkovConstraintReqTokensPtr);
    const std::int64_t targets_raw = ld_global_s64_coherent(rdesc + kMarkovConstraintReqTargetsPtr);
    const std::int64_t defaults_raw = ld_global_s64_coherent(rdesc + kMarkovConstraintReqDefaultsPtr);
    const std::int64_t effects_raw = ld_global_s64_coherent(rdesc + kMarkovConstraintReqEffectsPtr);
    const std::int64_t contexts_raw = ld_global_s64_coherent(rdesc + kMarkovConstraintReqContextsPtr);
    const std::int64_t init_st64 = ld_global_s64_coherent(rdesc + kMarkovConstraintReqInitialState);
    const std::int64_t init_stk64 = ld_global_s64_coherent(rdesc + kMarkovConstraintReqInitialStack);
    const std::int64_t total_st64 = ld_global_s64_coherent(rdesc + kMarkovConstraintReqTotalStates);
    const std::int64_t gwords64 = ld_global_s64_coherent(rdesc + kMarkovConstraintReqGlobalMaskWords);
    const std::int64_t forced_raw =
        (constraint_forced != nullptr) ? ld_global_s64_coherent(constraint_forced + req) : 0ll;

    out_init_stack = static_cast<std::uint64_t>(init_stk64);
    const std::uint64_t gwords_u64 = (gwords64 > 0ll) ? static_cast<std::uint64_t>(gwords64) : 0ull;
    const std::int32_t gwords = static_cast<std::int32_t>(gwords_u64 & 0x7fffffffu);
    const std::uint32_t ext_off = static_cast<std::uint32_t>(gwords_u64 >> 32);
    if (mask_ids_raw != 0ll && offsets_raw != 0ll && defaults_raw != 0ll &&
        total_st64 > 0ll && total_st64 <= 0x7fffffffll && gwords > 0) {
        out_desc.masks = i64_to_ptr<std::uint32_t>(masks_raw);
        out_desc.mask_ids = i64_to_ptr<std::int32_t>(mask_ids_raw);
        out_desc.offsets = i64_to_ptr<std::int32_t>(offsets_raw);
        out_desc.tokens = i64_to_ptr<std::int32_t>(tokens_raw);
        out_desc.targets = i64_to_ptr<std::int32_t>(targets_raw);
        out_desc.defaults = i64_to_ptr<std::int32_t>(defaults_raw);
        out_desc.effects = i64_to_ptr<std::int32_t>(effects_raw);
        out_desc.contexts = i64_to_ptr<std::int32_t>(contexts_raw);
        out_desc.forced = i64_to_ptr<std::int32_t>(forced_raw);
        if (ext_off > 0u) {
            const std::int32_t* cand =
                reinterpret_cast<const std::int32_t*>(out_desc.masks) + static_cast<std::size_t>(ext_off);
            out_desc.bitmap_ext = (__ldg(cand) == kPlanBitmapExtMagic) ? cand : nullptr;
        }
        out_desc.total_states = static_cast<std::int32_t>(total_st64);
        out_desc.global_mask_words = gwords;
        if (init_st64 >= 0ll && init_st64 < total_st64) {
            out_init_state = static_cast<std::int32_t>(init_st64);
        }
    }
    return true;
}

// Fuses effective-row computation and mask_id resolution from a cached PlanTableDesc.
__device__ __forceinline__ void plan_resolve_eff_and_mask(
    const PlanTableDesc& desc,
    std::int32_t base_state,
    std::uint64_t stack,
    std::int32_t& out_eff_row,
    std::int32_t& out_mask_id) {
    out_eff_row = -1;
    out_mask_id = -1;
    if (desc.masks == nullptr || desc.mask_ids == nullptr) return;
    const std::int32_t eff = plan_effective_row(base_state, stack, desc.contexts, desc.total_states);
    if (eff < 0) return;
    out_eff_row = eff;
    out_mask_id = __ldg(desc.mask_ids + eff);
}

// Warp-cooperative 32-ary search in sorted ascending `tokens[lo..hi)`.
// All 32 lanes must execute in lockstep with uniform arguments.
__device__ __forceinline__ std::int32_t plan_warp_find_token(
    const std::int32_t* __restrict__ tokens,
    std::int32_t lo,
    std::int32_t hi,
    std::int32_t tok,
    int lane) {
    while (hi - lo > 32) {
        const std::int32_t len = hi - lo;
        const std::int32_t step = (len + 31) >> 5;
        const std::int64_t off =
            static_cast<std::int64_t>(lane) * static_cast<std::int64_t>(step);
        const bool in_bounds = (off < static_cast<std::int64_t>(len));
        const std::int32_t idx = lo + static_cast<std::int32_t>(off);
        const std::int32_t key = in_bounds ? __ldg(tokens + idx) : 0;

        const std::uint32_t eq_mask = __ballot_sync(kFullMask, in_bounds && key == tok);
        if (eq_mask != 0u) {
            return lo + (__ffs(eq_mask) - 1) * step;
        }
        const std::uint32_t lt_mask = __ballot_sync(kFullMask, in_bounds && key < tok);
        if (lt_mask == 0u) {
            return -1;
        }
        const int last_lt = 31 - __clz(lt_mask);
        const std::int64_t next_off =
            static_cast<std::int64_t>(last_lt + 1) * static_cast<std::int64_t>(step);
        lo = lo + last_lt * step + 1;
        if (next_off < static_cast<std::int64_t>(len)) {
            hi = lo + step - 1;
        }
    }
    const std::int32_t idx = lo + lane;
    const bool in_bounds = (idx < hi);
    const std::int32_t key = in_bounds ? __ldg(tokens + idx) : 0;
    const std::uint32_t eq_mask = __ballot_sync(kFullMask, in_bounds && key == tok);
    if (eq_mask != 0u) {
        return lo + (__ffs(eq_mask) - 1);
    }
    return -1;
}

// Per-thread fused step + next-mask resolution.
// Invalidates the Plan (eff_row = -1, mask_id = -1) whenever `chosen` is outside the active mask.
__device__ __forceinline__ void plan_step_and_resolve_thread(
    const PlanTableDesc& desc,
    std::int32_t& eff_row,
    std::int32_t& mask_id,
    std::uint64_t& stack,
    TokenId chosen) {
    if (eff_row < 0 || desc.masks == nullptr || desc.offsets == nullptr ||
        desc.defaults == nullptr || eff_row >= desc.total_states) {
        eff_row = -1;
        mask_id = -1;
        return;
    }
    if (mask_id >= 0 && !plan_mask_allows_token(desc, eff_row, mask_id, stack, chosen)) {
        eff_row = -1;
        mask_id = -1;
        return;
    }
    const std::int32_t lo_init = __ldg(desc.offsets + eff_row);
    const std::int32_t hi_init = __ldg(desc.offsets + eff_row + 1);
    std::int32_t hit = -1;
    if (hi_init > lo_init && desc.tokens != nullptr && desc.targets != nullptr) {
        const std::int32_t deg = hi_init - lo_init;
        if (deg == 1) {
            if (__ldg(desc.tokens + lo_init) == chosen) hit = lo_init;
        } else if (deg <= 4) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (i < deg && __ldg(desc.tokens + lo_init + i) == chosen) {
                    hit = lo_init + i;
                    break;
                }
            }
        } else {
            std::int32_t lo = lo_init;
            std::int32_t hi = hi_init;
            while (lo < hi) {
                const std::int32_t mid = lo + ((hi - lo) >> 1);
                const std::int32_t key = __ldg(desc.tokens + mid);
                if (key < chosen) {
                    lo = mid + 1;
                } else if (key > chosen) {
                    hi = mid;
                } else {
                    hit = mid;
                    break;
                }
            }
        }
    }
    std::int32_t next_base = -1;
    if (hit >= 0) {
        bool guard_ok = true;
        if (desc.bitmap_ext != nullptr) {
            const std::int32_t* edge_guards = desc.bitmap_ext + __ldg(desc.bitmap_ext + 5);
            guard_ok = plan_bitmap_eval_guard(desc.bitmap_ext, __ldg(edge_guards + hit), stack);
        }
        if (guard_ok) {
            if (desc.effects != nullptr) {
                const std::uint32_t eff = static_cast<std::uint32_t>(__ldg(desc.effects + hit));
                plan_apply_stack_effect(stack, eff, desc.bitmap_ext);
            }
            next_base = __ldg(desc.targets + hit);
        }
    } else {
        next_base = __ldg(desc.defaults + eff_row);
    }
    plan_resolve_eff_and_mask(desc, next_base, stack, eff_row, mask_id);
}

// Warp-cooperative fused step + next-mask resolution for low-batch regimes (1 warp per request).
// Outputs (`eff_row`, `mask_id`, `stack`) are authoritative on `lane == 0`.
__device__ __forceinline__ void plan_step_and_resolve_warp(
    const PlanTableDesc& desc,
    std::int32_t& eff_row,
    std::int32_t& mask_id,
    std::uint64_t& stack,
    TokenId chosen,
    int lane) {
    if (eff_row < 0 || desc.masks == nullptr || desc.offsets == nullptr ||
        desc.defaults == nullptr || eff_row >= desc.total_states) {
        eff_row = -1;
        mask_id = -1;
        return;
    }
    if (mask_id >= 0 && !plan_mask_allows_token(desc, eff_row, mask_id, stack, chosen)) {
        eff_row = -1;
        mask_id = -1;
        return;
    }
    const std::int32_t lo_init = __ldg(desc.offsets + eff_row);
    const std::int32_t hi_init = __ldg(desc.offsets + eff_row + 1);
    std::int32_t hit = -1;
    if (hi_init > lo_init && desc.tokens != nullptr && desc.targets != nullptr) {
        const std::int32_t deg = hi_init - lo_init;
        if (deg == 1) {
            if (__ldg(desc.tokens + lo_init) == chosen) hit = lo_init;
        } else {
            hit = plan_warp_find_token(desc.tokens, lo_init, hi_init, chosen, lane);
        }
    }
    if (lane == 0) {
        std::int32_t next_base = -1;
        if (hit >= 0) {
            bool guard_ok = true;
            if (desc.bitmap_ext != nullptr) {
                const std::int32_t* edge_guards = desc.bitmap_ext + __ldg(desc.bitmap_ext + 5);
                guard_ok = plan_bitmap_eval_guard(desc.bitmap_ext, __ldg(edge_guards + hit), stack);
            }
            if (guard_ok) {
                if (desc.effects != nullptr) {
                    const std::uint32_t eff = static_cast<std::uint32_t>(__ldg(desc.effects + hit));
                    plan_apply_stack_effect(stack, eff, desc.bitmap_ext);
                }
                next_base = __ldg(desc.targets + hit);
            }
        } else {
            next_base = __ldg(desc.defaults + eff_row);
        }
        plan_resolve_eff_and_mask(desc, next_base, stack, eff_row, mask_id);
    }
}

}  // namespace deepseek_v41::kernels::sm90a::sample::markov_detail
