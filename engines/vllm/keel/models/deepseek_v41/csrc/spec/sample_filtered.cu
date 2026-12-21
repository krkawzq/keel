// SM90a HX distributed filtered sampling (top_k / top_p / min_p),
// local-shard logits preprocessing (banned tokens / grammar bitmask / penalties),
// HX greedy argmax merge & verify, sharded logprob, and MTP/Verify workspace helpers.

#include "sample_filtered.h"
#include "sample_device.cuh"
#include "sample_exchange.cuh"
#include "sample_markov.cuh"

#include <cooperative_groups.h>
#include <math_constants.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

namespace deepseek_v41::kernels::sm90a::sample {
namespace {

namespace cg = cooperative_groups;

using markov_detail::LogSumExp;
using markov_detail::empty_lse;
using markov_detail::merge_lse;
using markov_detail::prob_from_lse;

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kUnroll = 4;
constexpr int kTargetCtas = 1056;
constexpr int kMaxCompactCands = 512;
constexpr int kFastTopKMax = static_cast<int>(kHeadExchangeBulkMaxTopK);  // 128
constexpr int kFastCandSlots =
    (kHeadExchangeMaxTp * kFastTopKMax > kMaxCompactCands) ? (kHeadExchangeMaxTp * kFastTopKMax) : kMaxCompactCands;
static_assert(kFastTopKMax <= 255, "kFastTopKMax must fit in 8-bit meta0 cand_count field");
constexpr float kLog2e = 1.4426950408889634f;
constexpr float kLn2 = 0.6931471805599453f;

struct FastKeptItem {
    std::uint32_t tok;
    float scaled_s;
    float prob;
};

__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ void cluster_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
__device__ __forceinline__ void cluster_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }

constexpr TokenId kEmptySupportSentinel = -1;
inline constexpr std::uint32_t kMaxExchangeVocab = 1u << kExchangeIdBits;

__device__ __forceinline__ float scaled_logit_shifted(float raw, bool has_shift, float shift, float temp) {
    if (!isfinite(raw)) return raw;
    const float diff = has_shift ? __fsub_rn(raw, shift) : raw;
    const float s = __fdiv_rn(diff, temp);
    return isfinite(s) ? s : ((diff < 0.0f) ? -3.402823466e+38f : 3.402823466e+38f);
}

__device__ __forceinline__ float unorder_score(std::uint32_t ord) {
    if (ord == 0xffffffffu) return CUDART_NAN_F;
    const std::uint32_t bits = (ord & 0x80000000u) ? (ord & 0x7fffffffu) : ~ord;
    return __uint_as_float(bits);
}

__device__ __forceinline__ std::uint64_t make_local_argmax_key(
    float val, std::int32_t id, std::uint32_t vocab_limit = kMaxExchangeVocab) {
    if (id < 0 || static_cast<std::uint32_t>(id) >= vocab_limit || !isfinite(val)) return kEmptyKey;
    return make_key(__float_as_uint(val), static_cast<std::uint32_t>(id));
}

__device__ __forceinline__ TokenId decode_key_token_strict(
    std::uint64_t key, std::uint32_t vocab_limit = kMaxExchangeVocab) {
    const std::uint32_t sc = static_cast<std::uint32_t>(key >> 32);
    if (sc <= ordered_score(0xff800000u) || sc >= ordered_score(0x7f800000u)) {
        return kEmptySupportSentinel;
    }
    const std::uint32_t tok = key_token(key);
    return (tok < vocab_limit) ? static_cast<TokenId>(tok) : kEmptySupportSentinel;
}

__device__ __forceinline__ TokenId decode_exchange_token_strict(
    std::uint64_t word, std::uint32_t vocab_limit = kMaxExchangeVocab) {
    const std::uint32_t sc = exchange_score(word);
    if (sc <= ordered_score(0xff800000u) || sc >= ordered_score(0x7f800000u)) {
        return kEmptySupportSentinel;
    }
    const std::uint32_t tok = exchange_token(word);
    return (tok < vocab_limit) ? static_cast<TokenId>(tok) : kEmptySupportSentinel;
}

// ------------------------------------------------ Extended HX scalar exchanges

// Packs (float val [32b], uint32_t aux [17b], tag [15b]) into one 64-bit HX word.
template <int Tp>
__device__ __forceinline__ void exchange_float_u17_allgather(
    const HeadExchangeView& view, std::uint32_t row, float local_f, std::uint32_t local_u17,
    float (&out_f)[Tp], std::uint32_t (&out_u17)[Tp]) {
    if constexpr (Tp == 1) {
        out_f[0] = local_f;
        out_u17[0] = local_u17;
    } else {
        const std::uint32_t use = view.uses[row] + 1u;
        const std::uint32_t tag = use & ((1u << kExchangeTagBits) - 1u);
        const std::uint32_t u17 = local_u17 & ((1u << kExchangeIdBits) - 1u);
        const std::uint64_t word =
            (static_cast<std::uint64_t>(__float_as_uint(local_f)) << 32) |
            (static_cast<std::uint64_t>(u17) << kExchangeTagBits) |
            static_cast<std::uint64_t>(tag);
        const std::size_t offset = ((use & 1u) * static_cast<std::size_t>(view.row_capacity) + row) * Tp;
#pragma unroll
        for (int q = 0; q < Tp; ++q) {
            auto* slot = view.inbox[q] + offset + view.rank;
            asm volatile("st.relaxed.sys.global.u64 [%0], %1;" ::"l"(slot), "l"(word) : "memory");
        }
        junction::xchg::SpinWatch watch;
        const auto* local = view.inbox[view.rank] + offset;
        for (int q = 0; q < Tp; ++q) {
            std::uint64_t seen;
            for (;;) {
                asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(seen) : "l"(local + q) : "memory");
                if (exchange_tag(seen) == tag) break;
                watch.check(view.arena, [&](bool timeout, unsigned long long now, unsigned long long elapsed) {
                    if (timeout) {
                        junction::xchg::wait_timeout(view.arena, junction::kWaitHeadExchange, view.rank, tag, q, row,
                                                     exchange_tag(seen), now, elapsed);
                    }
                });
            }
            out_f[q] = __uint_as_float(static_cast<std::uint32_t>(seen >> 32));
            out_u17[q] = (static_cast<std::uint32_t>(seen) >> kExchangeTagBits) & ((1u << kExchangeIdBits) - 1u);
        }
        view.uses[row] = use;
    }
}

// Packs three 16-bit counts + 15-bit tag in 1 HX word when W <= 65535;
// uses two 64-bit HX words with 24-bit counts when W >= 65536 to prevent 16-bit wrap.
template <int Tp>
__device__ __forceinline__ void exchange_3counts_sum(
    const HeadExchangeView& view, std::uint32_t row,
    std::uint32_t c0, std::uint32_t c1, std::uint32_t c2,
    std::uint32_t& sum0, std::uint32_t& sum1, std::uint32_t& sum2,
    bool wide_counts = false) {
    if constexpr (Tp == 1) {
        sum0 = c0;
        sum1 = c1;
        sum2 = c2;
    } else if (!wide_counts) {
        const std::uint32_t use = view.uses[row] + 1u;
        const std::uint32_t tag = use & ((1u << kExchangeTagBits) - 1u);
        const std::uint64_t word =
            (static_cast<std::uint64_t>(c2 & 0xffffu) << 47) |
            (static_cast<std::uint64_t>(c1 & 0xffffu) << 31) |
            (static_cast<std::uint64_t>(c0 & 0xffffu) << 15) |
            static_cast<std::uint64_t>(tag);
        const std::size_t offset = ((use & 1u) * static_cast<std::size_t>(view.row_capacity) + row) * Tp;
#pragma unroll
        for (int q = 0; q < Tp; ++q) {
            auto* slot = view.inbox[q] + offset + view.rank;
            asm volatile("st.relaxed.sys.global.u64 [%0], %1;" ::"l"(slot), "l"(word) : "memory");
        }
        junction::xchg::SpinWatch watch;
        const auto* local = view.inbox[view.rank] + offset;
        std::uint32_t s0 = 0, s1 = 0, s2 = 0;
        for (int q = 0; q < Tp; ++q) {
            std::uint64_t seen;
            for (;;) {
                asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(seen) : "l"(local + q) : "memory");
                if (exchange_tag(seen) == tag) break;
                watch.check(view.arena, [&](bool timeout, unsigned long long now, unsigned long long elapsed) {
                    if (timeout) {
                        junction::xchg::wait_timeout(view.arena, junction::kWaitHeadExchange, view.rank, tag, q, row,
                                                     exchange_tag(seen), now, elapsed);
                    }
                });
            }
            s0 += static_cast<std::uint32_t>((seen >> 15) & 0xffffu);
            s1 += static_cast<std::uint32_t>((seen >> 31) & 0xffffu);
            s2 += static_cast<std::uint32_t>((seen >> 47) & 0xffffu);
        }
        view.uses[row] = use;
        sum0 = s0;
        sum1 = s1;
        sum2 = s2;
    } else {
        auto exchange_pair = [&](std::uint32_t a, std::uint32_t b, std::uint32_t& sa, std::uint32_t& sb) {
            const std::uint32_t use = view.uses[row] + 1u;
            const std::uint32_t tag = use & ((1u << kExchangeTagBits) - 1u);
            const std::uint64_t word =
                (static_cast<std::uint64_t>(b & 0xffffffu) << 39) |
                (static_cast<std::uint64_t>(a & 0xffffffu) << 15) |
                static_cast<std::uint64_t>(tag);
            const std::size_t offset = ((use & 1u) * static_cast<std::size_t>(view.row_capacity) + row) * Tp;
#pragma unroll
            for (int q = 0; q < Tp; ++q) {
                auto* slot = view.inbox[q] + offset + view.rank;
                asm volatile("st.relaxed.sys.global.u64 [%0], %1;" ::"l"(slot), "l"(word) : "memory");
            }
            junction::xchg::SpinWatch watch;
            const auto* local = view.inbox[view.rank] + offset;
            std::uint32_t ra = 0, rb = 0;
            for (int q = 0; q < Tp; ++q) {
                std::uint64_t seen;
                for (;;) {
                    asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(seen) : "l"(local + q) : "memory");
                    if (exchange_tag(seen) == tag) break;
                    watch.check(view.arena, [&](bool timeout, unsigned long long now, unsigned long long elapsed) {
                        if (timeout) {
                            junction::xchg::wait_timeout(view.arena, junction::kWaitHeadExchange, view.rank, tag, q, row,
                                                         exchange_tag(seen), now, elapsed);
                        }
                    });
                }
                ra += static_cast<std::uint32_t>((seen >> 15) & 0xffffffu);
                rb += static_cast<std::uint32_t>((seen >> 39) & 0xffffffu);
            }
            view.uses[row] = use;
            sa = ra;
            sb = rb;
        };
        std::uint32_t dummy = 0u;
        exchange_pair(c0, c1, sum0, sum1);
        exchange_pair(c2, 0u, sum2, dummy);
    }
}

template <int Tp>
__device__ __forceinline__ void exchange_u32_allgather(
    const HeadExchangeView& view, std::uint32_t row, std::uint32_t local_u, std::uint32_t (&out_u)[Tp]) {
    if constexpr (Tp == 1) {
        out_u[0] = local_u;
    } else {
        float tmp_f[Tp];
        std::uint32_t tmp_u[Tp];
        exchange_float_u17_allgather<Tp>(view, row, __uint_as_float(local_u), 0u, tmp_f, tmp_u);
#pragma unroll
        for (int q = 0; q < Tp; ++q) out_u[q] = __float_as_uint(tmp_f[q]);
    }
}

__device__ __forceinline__ std::uint64_t ld_sys_u64(const std::uint64_t* ptr) {
    std::uint64_t val;
    asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(val) : "l"(ptr) : "memory");
    return val;
}

// Single-RTT 2-word HX key-max exchange (merges best_res + best_fb in 1 NVLink RTT via bulk_inbox).
// All Tp ranks MUST enter in lockstep on the same cluster_id. Falls back cleanly to sequential
// merge_row_key_word when bulk_inbox is unavailable.
template <int Tp>
__device__ __forceinline__ void merge_row_key_word_pair(
    const HeadExchangeView& view, std::uint32_t row, std::uint32_t cluster_id,
    std::uint64_t key0, std::uint64_t key1,
    std::uint64_t& out0, std::uint64_t& out1) {
    if constexpr (Tp == 1) {
        out0 = exchange_word(key0, 1u);
        out1 = exchange_word(key1, 1u);
    } else if (view.bulk_inbox[0] != nullptr && cluster_id < view.bulk_slot_capacity) {
        const std::uint32_t use = view.bulk_uses[cluster_id] + 1u;
        const std::uint32_t tag = use & ((1u << kExchangeTagBits) - 1u);
        const std::size_t phase_slot =
            (use & 1u) * static_cast<std::size_t>(view.bulk_slot_capacity) + cluster_id;
        const std::size_t my_off = (phase_slot * Tp + view.rank) * kHeadExchangeBulkStrideWords;
        const std::uint64_t w0 = exchange_word(key0, tag);
        const std::uint64_t w1 = exchange_word(key1, tag);
#pragma unroll
        for (int q = 0; q < Tp; ++q) {
            if (q != view.rank) {
                auto* dst = view.bulk_inbox[q] + my_off;
                asm volatile("st.relaxed.sys.global.u64 [%0], %1;" ::"l"(dst + 0), "l"(w0) : "memory");
                asm volatile("st.release.sys.global.u64 [%0], %1;"
                             ::"l"(dst + (kHeadExchangeBulkStrideWords - 1u)), "l"(w1) : "memory");
            }
        }
        junction::xchg::SpinWatch watch;
        std::uint64_t best0 = w0;
        std::uint64_t best1 = w1;
        for (int q = 0; q < Tp; ++q) {
            if (q == view.rank) continue;
            const std::size_t q_off = (phase_slot * Tp + q) * kHeadExchangeBulkStrideWords;
            const auto* qsrc = view.bulk_inbox[view.rank] + q_off;
            std::uint64_t seen1;
            for (;;) {
                asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                             : "=l"(seen1) : "l"(qsrc + (kHeadExchangeBulkStrideWords - 1u)) : "memory");
                if (exchange_tag(seen1) == tag) break;
                watch.check(view.arena, [&](bool timeout, unsigned long long now, unsigned long long elapsed) {
                    if (timeout) {
                        junction::xchg::wait_timeout(view.arena, junction::kWaitHeadExchange, view.rank, tag, q,
                                                     cluster_id, exchange_tag(seen1), now, elapsed);
                    }
                });
            }
            const std::uint64_t seen0 = ld_sys_u64(qsrc + 0);
            if (seen0 > best0) best0 = seen0;
            if (seen1 > best1) best1 = seen1;
        }
        view.bulk_uses[cluster_id] = use;
        out0 = best0;
        out1 = best1;
    } else {
        out0 = merge_row_key_word<Tp>(view, row, key0);
        out1 = merge_row_key_word<Tp>(view, row, key1);
    }
}

// Single-RTT key-max + forced-token vote exchange via bulk_inbox.
// Returns 0 for unforced consensus (out_word valid), 1 for forced consensus
// (out_forced >= 0), and 2 for cross-rank disagreement (caller falls back unforced).
template <int Tp>
__device__ __forceinline__ int merge_row_key_with_forced_vote(
    const HeadExchangeView& view, std::uint32_t cluster_id,
    std::uint64_t key, TokenId local_ftok,
    std::uint64_t& out_word, TokenId& out_forced) {
    if constexpr (Tp == 1) {
        if (local_ftok >= 0) {
            out_forced = local_ftok;
            return 1;
        }
        out_word = exchange_word(key, 1u);
        out_forced = -1;
        return 0;
    } else {
        const std::uint32_t use = view.bulk_uses[cluster_id] + 1u;
        const std::uint32_t tag = use & ((1u << kExchangeTagBits) - 1u);
        const std::size_t phase_slot =
            (use & 1u) * static_cast<std::size_t>(view.bulk_slot_capacity) + cluster_id;
        const std::size_t my_off = (phase_slot * Tp + view.rank) * kHeadExchangeBulkStrideWords;
        const std::uint64_t w0 = exchange_word(key, tag);
        const std::uint32_t my_vote =
            (local_ftok >= 0) ? static_cast<std::uint32_t>(local_ftok) : 0xffffffffu;
        const std::uint64_t fw = (static_cast<std::uint64_t>(my_vote) << 32) | static_cast<std::uint64_t>(tag);
#pragma unroll
        for (int q = 0; q < Tp; ++q) {
            if (q != view.rank) {
                auto* dst = view.bulk_inbox[q] + my_off;
                asm volatile("st.relaxed.sys.global.u64 [%0], %1;" ::"l"(dst + 0), "l"(w0) : "memory");
                asm volatile("st.release.sys.global.u64 [%0], %1;"
                             ::"l"(dst + (kHeadExchangeBulkStrideWords - 1u)), "l"(fw) : "memory");
            }
        }
        junction::xchg::SpinWatch watch;
        std::uint64_t best0 = w0;
        bool all_same_vote = true;
        for (int q = 0; q < Tp; ++q) {
            if (q == view.rank) continue;
            const std::size_t q_off = (phase_slot * Tp + q) * kHeadExchangeBulkStrideWords;
            const auto* qsrc = view.bulk_inbox[view.rank] + q_off;
            std::uint64_t seen_fw;
            for (;;) {
                asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                             : "=l"(seen_fw) : "l"(qsrc + (kHeadExchangeBulkStrideWords - 1u)) : "memory");
                if (exchange_tag(seen_fw) == tag) break;
                watch.check(view.arena, [&](bool timeout, unsigned long long now, unsigned long long elapsed) {
                    if (timeout) {
                        junction::xchg::wait_timeout(view.arena, junction::kWaitHeadExchange, view.rank, tag, q,
                                                     cluster_id, exchange_tag(seen_fw), now, elapsed);
                    }
                });
            }
            if (static_cast<std::uint32_t>(seen_fw >> 32) != my_vote) all_same_vote = false;
            const std::uint64_t seen0 = ld_sys_u64(qsrc + 0);
            if (seen0 > best0) best0 = seen0;
        }
        view.bulk_uses[cluster_id] = use;
        if (!all_same_vote) {
            out_forced = -1;
            return 2;
        }
        if (my_vote != 0xffffffffu) {
            out_forced = local_ftok;
            return 1;
        }
        out_word = best0;
        out_forced = -1;
        return 0;
    }
}

// Single-RTT 2-word key-max + forced-token vote exchange via bulk_inbox.
template <int Tp>
__device__ __forceinline__ int merge_row_key_pair_with_forced_vote(
    const HeadExchangeView& view, std::uint32_t cluster_id,
    std::uint64_t key0, std::uint64_t key1, TokenId local_ftok,
    std::uint64_t& out0, std::uint64_t& out1, TokenId& out_forced) {
    if constexpr (Tp == 1) {
        if (local_ftok >= 0) {
            out_forced = local_ftok;
            return 1;
        }
        out0 = exchange_word(key0, 1u);
        out1 = exchange_word(key1, 1u);
        out_forced = -1;
        return 0;
    } else {
        const std::uint32_t use = view.bulk_uses[cluster_id] + 1u;
        const std::uint32_t tag = use & ((1u << kExchangeTagBits) - 1u);
        const std::size_t phase_slot =
            (use & 1u) * static_cast<std::size_t>(view.bulk_slot_capacity) + cluster_id;
        const std::size_t my_off = (phase_slot * Tp + view.rank) * kHeadExchangeBulkStrideWords;
        const std::uint64_t w0 = exchange_word(key0, tag);
        const std::uint64_t w1 = exchange_word(key1, tag);
        const std::uint32_t my_vote =
            (local_ftok >= 0) ? static_cast<std::uint32_t>(local_ftok) : 0xffffffffu;
        const std::uint64_t fw = (static_cast<std::uint64_t>(my_vote) << 32) | static_cast<std::uint64_t>(tag);
#pragma unroll
        for (int q = 0; q < Tp; ++q) {
            if (q != view.rank) {
                auto* dst = view.bulk_inbox[q] + my_off;
                asm volatile("st.relaxed.sys.global.u64 [%0], %1;" ::"l"(dst + 0), "l"(w0) : "memory");
                asm volatile("st.relaxed.sys.global.u64 [%0], %1;" ::"l"(dst + 1), "l"(w1) : "memory");
                asm volatile("st.release.sys.global.u64 [%0], %1;"
                             ::"l"(dst + (kHeadExchangeBulkStrideWords - 1u)), "l"(fw) : "memory");
            }
        }
        junction::xchg::SpinWatch watch;
        std::uint64_t best0 = w0;
        std::uint64_t best1 = w1;
        bool all_same_vote = true;
        for (int q = 0; q < Tp; ++q) {
            if (q == view.rank) continue;
            const std::size_t q_off = (phase_slot * Tp + q) * kHeadExchangeBulkStrideWords;
            const auto* qsrc = view.bulk_inbox[view.rank] + q_off;
            std::uint64_t seen_fw;
            for (;;) {
                asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                             : "=l"(seen_fw) : "l"(qsrc + (kHeadExchangeBulkStrideWords - 1u)) : "memory");
                if (exchange_tag(seen_fw) == tag) break;
                watch.check(view.arena, [&](bool timeout, unsigned long long now, unsigned long long elapsed) {
                    if (timeout) {
                        junction::xchg::wait_timeout(view.arena, junction::kWaitHeadExchange, view.rank, tag, q,
                                                     cluster_id, exchange_tag(seen_fw), now, elapsed);
                    }
                });
            }
            if (static_cast<std::uint32_t>(seen_fw >> 32) != my_vote) all_same_vote = false;
            const std::uint64_t seen0 = ld_sys_u64(qsrc + 0);
            const std::uint64_t seen1 = ld_sys_u64(qsrc + 1);
            if (seen0 > best0) best0 = seen0;
            if (seen1 > best1) best1 = seen1;
        }
        view.bulk_uses[cluster_id] = use;
        if (!all_same_vote) {
            out_forced = -1;
            return 2;
        }
        if (my_vote != 0xffffffffu) {
            out_forced = local_ftok;
            return 1;
        }
        out0 = best0;
        out1 = best1;
        out_forced = -1;
        return 0;
    }
}

// ------------------------------------------------ Warp / CTA reduction helpers

__device__ __forceinline__ std::uint32_t warp_sum_u32(std::uint32_t v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_xor_sync(kFullMask, v, offset);
    return v;
}

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_xor_sync(kFullMask, v, offset);
    return v;
}

__device__ __forceinline__ std::uint32_t warp_max_u32(std::uint32_t v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) v = max(v, __shfl_xor_sync(kFullMask, v, offset));
    return v;
}

__device__ __forceinline__ LogSumExp warp_merge_lse(LogSumExp v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float o_max = __shfl_xor_sync(kFullMask, v.max, offset);
        const float o_sum = __shfl_xor_sync(kFullMask, v.sumexp, offset);
        v = merge_lse(v, {o_max, o_sum});
    }
    return v;
}

template <int Threads>
__device__ __forceinline__ LogSumExp cta_merge_lse(LogSumExp v, LogSumExp* scratch) {
    constexpr int W = Threads / 32;
    v = warp_merge_lse(v);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    if ((threadIdx.x & 31) == 0) scratch[warp] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
#pragma unroll
        for (int w = 1; w < W; ++w) v = merge_lse(v, scratch[w]);
    }
    __syncthreads();
    return v;
}

template <int Threads>
__device__ __forceinline__ void cta_sum_3u32(
    std::uint32_t a, std::uint32_t b, std::uint32_t c,
    std::uint32_t* scratch, std::uint32_t& out_a, std::uint32_t& out_b, std::uint32_t& out_c) {
    constexpr int W = Threads / 32;
    a = warp_sum_u32(a);
    b = warp_sum_u32(b);
    c = warp_sum_u32(c);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    if ((threadIdx.x & 31) == 0) {
        scratch[warp * 3 + 0] = a;
        scratch[warp * 3 + 1] = b;
        scratch[warp * 3 + 2] = c;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < W; ++w) {
            a += scratch[w * 3 + 0];
            b += scratch[w * 3 + 1];
            c += scratch[w * 3 + 2];
        }
        out_a = a;
        out_b = b;
        out_c = c;
    }
    __syncthreads();
}

template <int Threads>
__device__ __forceinline__ void cta_sum_f32_u32(
    float f, std::uint32_t u, float* f_scratch, std::uint32_t* u_scratch,
    float& out_f, std::uint32_t& out_u) {
    constexpr int W = Threads / 32;
    f = warp_sum_f32(f);
    u = warp_sum_u32(u);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    if ((threadIdx.x & 31) == 0) {
        f_scratch[warp] = f;
        u_scratch[warp] = u;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < W; ++w) {
            f += f_scratch[w];
            u += u_scratch[w];
        }
        out_f = f;
        out_u = u;
    }
    __syncthreads();
}

// ------------------------------------------------ Shared Support Discovery (top_k + min_p + top_p)

struct SupportInfo {
    float s_max;
    float z_final;
    float min_p;
    float raw_shift;
    std::uint32_t cutoff_ord;      // Keep finite s with ord(s) >= cutoff_ord (and min_p)
    std::uint32_t tie_ord;         // Valid iff has_tie != 0
    std::uint32_t tie_keep_count;  // Global count of tied tokens at tie_ord to keep
    std::uint32_t rank_tie_prefix; // Number of tied tokens on ranks < my_rank
    std::uint32_t cta_tie_prefix;  // Number of tied tokens on CTAs < c_rank within my_rank
    std::uint32_t cta_tie_count;   // Number of tied tokens in this CTA
    std::uint8_t use_min_p;
    std::uint8_t has_tie;
    std::uint8_t all_nonfinite;
    std::uint8_t has_shift;
};

struct Pass1Stats {
    std::uint32_t max_ord;
    std::uint32_t min_ord;
    std::uint32_t finite_cnt;
    std::uint32_t raw_max_ord;
    LogSumExp lse;
};

struct U32Triple {
    std::uint32_t v[3];
};

struct F32U32Pair {
    float f;
    std::uint32_t u;
};

struct SearchBroadcast {
    std::uint64_t lo;
    std::uint64_t hi;
    std::uint64_t u0;
    std::uint64_t u1;
    std::uint64_t u2;
    std::uint32_t c_lo;
    std::uint32_t c_hi;
    float s_lo;
    float s_hi;
    int done;
};

struct FastCtaSummary {
    std::uint32_t finite_cnt;
    std::uint32_t dropped_max_raw_ord;
    std::uint32_t cand_count;
    std::uint32_t overflow_flag;
    LogSumExp lse;
};

template <int C>
struct FilteredSharedMem {
    std::uint64_t warp_keys[kWarps];
    std::uint64_t warp_keys2[kWarps];
    std::uint64_t cta_keys[C];
    std::uint64_t cta_keys2[C];
    LogSumExp warp_lse[kWarps];
    LogSumExp cta_lse[C];
    std::uint32_t warp_u32[kWarps * 4];
    float warp_f32[kWarps];
    Pass1Stats cta_p1[C];
    U32Triple cta_u3[C];
    F32U32Pair cta_fu[C];
    std::uint32_t cta_eq[C];
    std::uint32_t cta_eq_prefix[C];
    SearchBroadcast bcast;
    SupportInfo sup;
    // Per-CTA compacted candidates once local count in [lo, hi) <= kMaxCompactCands.
    // Also shared with the single-pass fast Top-K / nucleus path (cand_keys[kFastCandSlots] overlays cand_ord+cand_id).
    union {
        struct {
            std::uint32_t cand_ord[kMaxCompactCands];
            std::uint32_t cand_id[kMaxCompactCands];
        };
        std::uint64_t cand_keys[kFastCandSlots];
    };
    float cand_w[kFastCandSlots];
    std::uint32_t cand_count;
    std::uint32_t compact_lo;
    std::uint32_t above_count;
    float above_sum;
    std::uint8_t local_compacted;
    // Single-pass fast Top-K / nucleus state.
    std::uint32_t tau_ord;
    std::uint32_t dropped_max_raw_ord;
    std::uint32_t overflow_flag;
    std::uint32_t lse_overflow_flag;
    FastCtaSummary cta_fast[C];
    // Precomputed 128-bin log-delta histogram fused into anchored Pass 1 (2 KiB).
    float fast_hist_sum[128];
    std::uint32_t fast_hist_cnt[128];
    std::uint64_t fast_edge_ord[129];
    std::uint64_t peer_meta0[kHeadExchangeMaxTp];
    std::uint64_t peer_meta1[kHeadExchangeMaxTp];
    std::uint64_t peer_meta2[kHeadExchangeMaxTp];
    float peer_sq_x[kHeadExchangeMaxTp];
    std::uint32_t peer_prefix[kHeadExchangeMaxTp + 1];
    std::uint32_t bm_warp_pop[kWarps];
    std::uint32_t fast_n_kept;
    std::uint8_t fast_fallback;
    std::uint8_t fast_all_nonfinite;
    float fast_s_max;
    float fast_z_final;
    float fast_px;
    float fast_qx;
    // Auxiliary per-request state for Verify & grammar fence.
    int v_done;
    std::uint32_t v_accepted;
    TokenId v_forced_tok;
    TokenId row_forced_tok;
    std::uint32_t row_gram_active;
    std::uint32_t gram_fence_flag;
    LogSumExp v_lse_q;
    float v_px;
    int v_has_shift_q;
    float v_raw_shift_q;
    int v_q_shift_state;
    float v_q_tmp_shift;
    // Tie prefix-sum scratch for the ultra-rare partial-tie CTA case.
    std::uint32_t tie_warp_totals[kWarps];
};

static_assert(std::is_trivially_default_constructible_v<SupportInfo>);
static_assert(std::is_trivially_default_constructible_v<FilteredSharedMem<8>>);

// ------------------------------------------------ Fused Grammar Bitmask, Dynamic Ban & Acquire Fence

template <int C, int Tp>
constexpr int bitmask_smem_words() {
    constexpr int max_shard = static_cast<int>(kMaxExchangeVocab) / Tp;
    constexpr int max_cta_toks = (max_shard + C - 1) / C + 4;
    constexpr int raw_words = (max_cta_toks + 31) / 32 + 1 + 4;
    return (raw_words + 3) & ~3;
}

__device__ __forceinline__ std::int32_t ld_acquire_sys_i32(const std::int32_t* ptr) {
    std::int32_t v;
    asm volatile("ld.acquire.sys.global.s32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ std::uint64_t ld_acquire_sys_u64(const std::uint64_t* ptr) {
    std::uint64_t v;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ bool acquire_grammar_bitmask_fence(
    const std::uint64_t* bitmask_ready_seq,
    std::uint64_t bitmask_expected_seq,
    const std::uint64_t* bitmask_expected_seq_dev,
    const std::int32_t* any_grammar_active_dev,
    const HeadExchangeView& hx,
    std::uint32_t& smem_flag) {
    if (any_grammar_active_dev == nullptr && bitmask_ready_seq == nullptr) {
        return true;
    }
    if (threadIdx.x == 0) {
        const bool active =
            (any_grammar_active_dev == nullptr) || (ld_acquire_sys_i32(any_grammar_active_dev) != 0);
        if (active && bitmask_ready_seq != nullptr) {
            const std::uint64_t expected =
                (bitmask_expected_seq_dev != nullptr) ? ld_acquire_sys_u64(bitmask_expected_seq_dev)
                                                      : bitmask_expected_seq;
            if (expected > 0ull) {
                junction::xchg::SpinWatch watch;
                for (;;) {
                    const std::uint64_t seen = ld_acquire_sys_u64(bitmask_ready_seq);
                    if (seen >= expected) break;
                    asm volatile("nanosleep.u32 64;" ::: "memory");
                    watch.check(hx.arena, [&](bool timeout, unsigned long long now, unsigned long long elapsed) {
                        if (timeout) {
                            junction::xchg::wait_timeout(
                                hx.arena, junction::kWaitHeadExchange, hx.rank,
                                static_cast<std::uint32_t>(expected), 0u, blockIdx.x,
                                static_cast<std::uint32_t>(seen), now, elapsed);
                        }
                    });
                }
            }
        }
        smem_flag = active ? 1u : 0u;
    }
    __syncthreads();
    const bool res = (smem_flag != 0u);
    __syncthreads();
    return res;
}

__device__ __forceinline__ std::uint32_t resolve_grammar_idx(
    const std::int32_t* grammar_row_map, std::uint32_t base_idx) {
    if (grammar_row_map == nullptr) return base_idx;
    const std::int32_t mapped = grammar_row_map[base_idx];
    return (mapped >= 0) ? static_cast<std::uint32_t>(mapped) : 0xffffffffu;
}

struct RowMaskCtx {
    const std::uint32_t* bm_ptr = nullptr;
    std::int32_t bm_word_offset = 0;
    std::int32_t bm_valid_words = 0;
    std::int32_t bm_base_tok = 0;
    std::uint32_t cta_allowed_cnt = 0xffffffffu;  // exact grammar popcount in this CTA's slice (0xffffffffu = unconstrained/dense)
    bool do_grammar = false;
    bool has_dyn_ban = false;
    bool has_any_dyn_ban = false;
    std::int32_t ban0 = -1;
    std::int32_t ban1 = -1;
    std::int32_t ban2 = -1;
    std::int32_t ban3 = -1;
};

__device__ __forceinline__ bool row_mask_active(const RowMaskCtx& m) {
    return m.do_grammar || m.has_dyn_ban;
}

// Uniform scalar validation for forced tokens: validates [0, total_vocab), checks optional
// grammar_active[g_idx], and rejects tokens banned by dynamic_banned_tokens[req].
__device__ __forceinline__ TokenId validate_forced_token_scalar(
    bool any_gram_active,
    const std::int32_t* forced_tokens,
    std::uint32_t forced_tokens_capacity,
    const std::uint8_t* grammar_active,
    std::uint32_t grammar_active_capacity,
    std::uint32_t g_idx,
    std::int32_t total_vocab,
    const std::int32_t* dynamic_banned_tokens,
    std::uint32_t dynamic_banned_capacity,
    std::uint32_t req) {
    if (!any_gram_active || forced_tokens == nullptr || g_idx >= forced_tokens_capacity) {
        return -1;
    }
    if (grammar_active != nullptr && (g_idx >= grammar_active_capacity || grammar_active[g_idx] == 0u)) {
        return -1;
    }
    const TokenId ftok = forced_tokens[g_idx];
    if (ftok < 0 || ftok >= total_vocab) {
        return -1;
    }
    if (dynamic_banned_tokens != nullptr && req < dynamic_banned_capacity) {
        const std::int32_t* dban = dynamic_banned_tokens + static_cast<std::size_t>(req) * 4;
        if (ftok == dban[0] || ftok == dban[1] || ftok == dban[2] || ftok == dban[3]) {
            return -1;
        }
    }
    return ftok;
}

// CTA-local validated forced token load (no NVLink or cluster sync).
// Used by fast paths that piggyback TP forced-token consensus onto their existing bulk HX RTT.
__device__ __forceinline__ TokenId load_local_forced_token(
    bool any_gram_active,
    const std::int32_t* forced_tokens,
    std::uint32_t forced_tokens_capacity,
    const std::uint8_t* grammar_active,
    std::uint32_t grammar_active_capacity,
    std::uint32_t g_idx,
    std::int32_t total_vocab,
    const std::int32_t* dynamic_banned_tokens,
    std::uint32_t dynamic_banned_capacity,
    std::uint32_t req,
    TokenId& smem_forced_slot) {
    if (forced_tokens == nullptr || !any_gram_active) {
        return -1;
    }
    if (threadIdx.x == 0) {
        smem_forced_slot = validate_forced_token_scalar(
            any_gram_active, forced_tokens, forced_tokens_capacity,
            grammar_active, grammar_active_capacity, g_idx, total_vocab,
            dynamic_banned_tokens, dynamic_banned_capacity, req);
    }
    __syncthreads();
    const TokenId val = smem_forced_slot;
    __syncthreads();
    return val;
}

// Single-thread UVA read + SMEM broadcast of validated forced token.
// On Tp > 1, performs a lockstep HX consensus check across all ranks so a rank-local
// timeout/fallback can NEVER cause cross-rank HX divergence or deadlock.
template <int C, int Tp>
__device__ __forceinline__ TokenId load_valid_forced_token(
    cg::cluster_group& cluster,
    const HeadExchangeView& hx,
    std::uint32_t hx_row,
    bool any_gram_active,
    const std::int32_t* forced_tokens,
    std::uint32_t forced_tokens_capacity,
    const std::uint8_t* grammar_active,
    std::uint32_t grammar_active_capacity,
    std::uint32_t g_idx,
    std::int32_t total_vocab,
    const std::int32_t* dynamic_banned_tokens,
    std::uint32_t dynamic_banned_capacity,
    std::uint32_t req,
    TokenId& smem_forced_slot) {
    if (forced_tokens == nullptr) {
        return -1;
    }
    if constexpr (Tp == 1) {
        if (!any_gram_active) {
            return -1;
        }
        if (threadIdx.x == 0) {
            smem_forced_slot = validate_forced_token_scalar(
                any_gram_active, forced_tokens, forced_tokens_capacity,
                grammar_active, grammar_active_capacity, g_idx, total_vocab,
                dynamic_banned_tokens, dynamic_banned_capacity, req);
        }
        __syncthreads();
        const TokenId val = smem_forced_slot;
        __syncthreads();
        return val;
    } else {
        // On Tp > 1 with forced_tokens != nullptr, EVERY rank must unconditionally enter
        // exchange_u32_allgather<Tp> even if !any_gram_active locally (e.g., rank-local
        // timeout/degradation), voting UINT32_MAX when inactive or locally invalid.
        const bool is_leader = (cluster.block_rank() == 0);
        if (is_leader && threadIdx.x == 0) {
            const TokenId local_ftok = any_gram_active
                ? validate_forced_token_scalar(
                    any_gram_active, forced_tokens, forced_tokens_capacity,
                    grammar_active, grammar_active_capacity, g_idx, total_vocab,
                    dynamic_banned_tokens, dynamic_banned_capacity, req)
                : -1;
            const std::uint32_t vote =
                (local_ftok >= 0) ? static_cast<std::uint32_t>(local_ftok) : 0xffffffffu;
            std::uint32_t gathered[Tp];
            exchange_u32_allgather<Tp>(hx, hx_row, vote, gathered);
            TokenId consensus = (vote != 0xffffffffu) ? local_ftok : -1;
            if (consensus >= 0) {
#pragma unroll
                for (int q = 0; q < Tp; ++q) {
                    if (gathered[q] != vote) {
                        consensus = -1;
                    }
                }
            }
            smem_forced_slot = consensus;
        }
        __syncthreads();
        if constexpr (C > 1) {
            cluster.sync();
            asm volatile("" ::: "memory");
            const TokenId val =
                is_leader ? smem_forced_slot : *cluster.map_shared_rank(&smem_forced_slot, 0);
            __syncthreads();
            cluster.sync();
            return val;
        }
        const TokenId val = smem_forced_slot;
        __syncthreads();
        return val;
    }
}

__device__ __forceinline__ void load_dynamic_bans_into(
    RowMaskCtx& ctx,
    const std::int32_t* dynamic_banned_tokens,
    std::uint32_t dynamic_banned_capacity,
    std::uint32_t req,
    std::int32_t vocab_begin,
    std::int32_t width) {
    if (dynamic_banned_tokens != nullptr && req < dynamic_banned_capacity) {
        const std::int32_t* dban = dynamic_banned_tokens + static_cast<std::size_t>(req) * 4;
        if ((reinterpret_cast<std::uintptr_t>(dban) & 15u) == 0u) {
            const int4 b4 = *reinterpret_cast<const int4*>(dban);
            ctx.ban0 = b4.x;
            ctx.ban1 = b4.y;
            ctx.ban2 = b4.z;
            ctx.ban3 = b4.w;
        } else {
            ctx.ban0 = dban[0];
            ctx.ban1 = dban[1];
            ctx.ban2 = dban[2];
            ctx.ban3 = dban[3];
        }
        const std::int32_t v_beg = vocab_begin;
        const std::int32_t v_end = vocab_begin + width;
        ctx.has_any_dyn_ban = (ctx.ban0 >= 0) || (ctx.ban1 >= 0) || (ctx.ban2 >= 0) || (ctx.ban3 >= 0);
        ctx.has_dyn_ban = (ctx.ban0 >= v_beg && ctx.ban0 < v_end) ||
                          (ctx.ban1 >= v_beg && ctx.ban1 < v_end) ||
                          (ctx.ban2 >= v_beg && ctx.ban2 < v_end) ||
                          (ctx.ban3 >= v_beg && ctx.ban3 < v_end);
    }
}

__device__ __forceinline__ RowMaskCtx prepare_row_mask_ctx(
    bool any_gram_active,
    const std::int32_t* grammar_bitmask,
    std::int32_t bitmask_stride_words,
    bool bitmask_is_sharded,
    std::uint32_t grammar_capacity,
    const std::uint8_t* grammar_active,
    std::uint32_t grammar_active_capacity,
    std::uint32_t g_idx,
    const std::int32_t* dynamic_banned_tokens,
    std::uint32_t dynamic_banned_capacity,
    std::uint32_t req,
    int vec_begin,
    int vec_end,
    std::int32_t vocab_begin,
    std::int32_t width,
    std::uint32_t* smem_bm,
    int smem_bm_cap_words,
    std::uint32_t& smem_gram_active,
    std::uint32_t* smem_warp_pop) {
    RowMaskCtx ctx{};
    bool gram_on = false;
    if (any_gram_active && grammar_bitmask != nullptr && g_idx < grammar_capacity) {
        if (grammar_active == nullptr) {
            gram_on = true;
        } else {
            // Single-thread UVA read + SMEM broadcast instead of 256 redundant host-pinned reads.
            if (threadIdx.x == 0) {
                smem_gram_active = (g_idx < grammar_active_capacity && grammar_active[g_idx] != 0u) ? 1u : 0u;
            }
            __syncthreads();
            gram_on = (smem_gram_active != 0u);
            __syncthreads();
        }
    }
    if (gram_on) {
        ctx.do_grammar = true;
        ctx.bm_base_tok = bitmask_is_sharded ? 0 : vocab_begin;
        const std::int32_t* g_row = grammar_bitmask + static_cast<std::size_t>(g_idx) * bitmask_stride_words;
        const int bit_begin = ctx.bm_base_tok + (vec_begin << 2);
        const int bit_end = ctx.bm_base_tok + (vec_end << 2);
        const int w_begin = bit_begin >> 5;
        const int w_end = (bit_end + 31) >> 5;
        const int w_count = max(0, w_end - w_begin);
        const int avail = (w_begin < bitmask_stride_words) ? min(w_count, bitmask_stride_words - w_begin) : 0;
        if (w_count == 0) {
            ctx.bm_ptr = smem_bm;
            ctx.bm_word_offset = w_begin;
            ctx.bm_valid_words = 0;
            ctx.cta_allowed_cnt = 0u;
        } else if (w_count + 4 <= smem_bm_cap_words) {
            const auto* src = reinterpret_cast<const std::uint32_t*>(g_row + w_begin);
            const int pad = static_cast<int>((reinterpret_cast<std::uintptr_t>(src) >> 2) & 3u);
            const int lead = (4 - pad) & 3;
            const int tid = static_cast<int>(threadIdx.x);
            const int lo_bit = bit_begin & 31;
            const int hi_bit = bit_end & 31;
            const std::uint32_t first_mask = (~0u) << lo_bit;
            const std::uint32_t last_mask = (hi_bit == 0) ? (~0u) : ((1u << hi_bit) - 1u);
            const int last_wi = w_count - 1;
            std::uint32_t my_pop = 0u;

            if (tid < min(lead, avail)) {
                std::uint32_t w = src[tid];
                if (tid == 0) w &= first_mask;
                if (tid == last_wi) w &= last_mask;
                smem_bm[pad + tid] = w;
                my_pop += static_cast<std::uint32_t>(__popc(w));
            }
            const int rem = max(0, avail - lead);
            const int n4 = rem >> 2;
            const auto* s4 = reinterpret_cast<const uint4*>(src + lead);
            auto* d4 = reinterpret_cast<uint4*>(smem_bm + pad + lead);
            for (int i = tid; i < n4; i += kThreads) {
                uint4 v = s4[i];
                const int wi0 = lead + (i << 2);
                if (wi0 == 0) v.x &= first_mask;
                if (wi0 + 3 >= last_wi) {
                    if (wi0 + 0 == last_wi) v.x &= last_mask;
                    if (wi0 + 1 == last_wi) v.y &= last_mask;
                    if (wi0 + 2 == last_wi) v.z &= last_mask;
                    if (wi0 + 3 == last_wi) v.w &= last_mask;
                }
                d4[i] = v;
                my_pop += static_cast<std::uint32_t>(__popc(v.x) + __popc(v.y) + __popc(v.z) + __popc(v.w));
            }
            const int tail_start = (avail >= lead) ? (lead + (n4 << 2)) : avail;
            for (int i = tail_start + tid; i < w_count; i += kThreads) {
                std::uint32_t w = (i < avail) ? src[i] : 0u;
                if (i == 0) w &= first_mask;
                if (i == last_wi) w &= last_mask;
                smem_bm[pad + i] = w;
                my_pop += static_cast<std::uint32_t>(__popc(w));
            }

            // Piggyback exact CTA allowed-bit popcount onto the single SMEM bitmask sync (0 extra syncs!).
            my_pop = warp_sum_u32(my_pop);
            if ((tid & 31) == 0) {
                smem_warp_pop[tid >> 5] = my_pop;
            }
            __syncthreads();
            std::uint32_t total_pop = 0u;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) total_pop += smem_warp_pop[w];
            __syncthreads();
            ctx.bm_ptr = smem_bm + pad;
            ctx.bm_word_offset = w_begin;
            ctx.bm_valid_words = w_count;
            ctx.cta_allowed_cnt = total_pop;
        } else {
            ctx.bm_ptr = reinterpret_cast<const std::uint32_t*>(g_row);
            ctx.bm_word_offset = 0;
            ctx.bm_valid_words = bitmask_stride_words;
            ctx.cta_allowed_cnt = 0xffffffffu;
        }
    }
    load_dynamic_bans_into(ctx, dynamic_banned_tokens, dynamic_banned_capacity, req, vocab_begin, width);
    return ctx;
}

__device__ __forceinline__ bool is_token_allowed(
    const RowMaskCtx& m, int local_col, std::int32_t global_tok) {
    if (m.do_grammar) {
        const int bit_idx = m.bm_base_tok + local_col;
        const int w_idx = (bit_idx >> 5) - m.bm_word_offset;
        const bool gram_ok = (static_cast<std::uint32_t>(w_idx) < static_cast<std::uint32_t>(m.bm_valid_words)) &&
                             (((m.bm_ptr[w_idx] >> (bit_idx & 31)) & 1u) != 0u);
        if (!gram_ok) return false;
    }
    if (m.has_dyn_ban) {
        if (global_tok == m.ban0 || global_tok == m.ban1 || global_tok == m.ban2 || global_tok == m.ban3) {
            return false;
        }
    }
    return true;
}

// Leader-CTA direct global-bitmask check for arbitrary draft_x owned by this TP rank
// (safe across multi-CTA clusters C > 1 where draft_x may lie outside CTA 0's smem_bm slice).
__device__ __forceinline__ bool is_global_token_allowed_direct(
    const std::int32_t* grammar_bitmask, std::int32_t bitmask_stride_words, bool bitmask_is_sharded,
    std::uint32_t g_idx, std::int32_t vocab_begin, TokenId tok, const RowMaskCtx& m) {
    if (m.do_grammar) {
        const std::int32_t* g_row = grammar_bitmask + static_cast<std::size_t>(g_idx) * bitmask_stride_words;
        const int bit_idx = bitmask_is_sharded ? (tok - vocab_begin) : tok;
        const int w_idx = bit_idx >> 5;
        const bool gram_ok = (bit_idx >= 0) && (w_idx < bitmask_stride_words) &&
                             (((static_cast<std::uint32_t>(g_row[w_idx]) >> (bit_idx & 31)) & 1u) != 0u);
        if (!gram_ok) return false;
    }
    if (m.has_dyn_ban) {
        if (tok == m.ban0 || tok == m.ban1 || tok == m.ban2 || tok == m.ban3) {
            return false;
        }
    }
    return true;
}

__device__ __forceinline__ std::uint32_t load_logits_masked_with_mask(
    const float4* row_f4, int vec, std::int32_t vocab_begin, const RowMaskCtx& m, float4& out_v) {
    if (!m.do_grammar && !m.has_dyn_ban) {
        out_v = load_logits(row_f4 + vec);
        return 0xfu;
    }
    std::uint32_t keep = 0xfu;
    if (m.do_grammar) {
        const int bit_idx0 = m.bm_base_tok + (vec << 2);
        const int w_idx = (bit_idx0 >> 5) - m.bm_word_offset;
        const std::uint32_t w =
            (static_cast<std::uint32_t>(w_idx) < static_cast<std::uint32_t>(m.bm_valid_words))
                ? m.bm_ptr[w_idx]
                : 0u;
        keep = (w >> (bit_idx0 & 31)) & 0xfu;
        if (keep == 0u) {
            out_v = make_float4(-CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F);
            return 0u;
        }
    }
    if (m.has_dyn_ban) {
        const std::int32_t gt0 = vocab_begin + (vec << 2);
        if (gt0 + 0 == m.ban0 || gt0 + 0 == m.ban1 || gt0 + 0 == m.ban2 || gt0 + 0 == m.ban3) keep &= ~1u;
        if (gt0 + 1 == m.ban0 || gt0 + 1 == m.ban1 || gt0 + 1 == m.ban2 || gt0 + 1 == m.ban3) keep &= ~2u;
        if (gt0 + 2 == m.ban0 || gt0 + 2 == m.ban1 || gt0 + 2 == m.ban2 || gt0 + 2 == m.ban3) keep &= ~4u;
        if (gt0 + 3 == m.ban0 || gt0 + 3 == m.ban1 || gt0 + 3 == m.ban2 || gt0 + 3 == m.ban3) keep &= ~8u;
        if (keep == 0u) {
            out_v = make_float4(-CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F);
            return 0u;
        }
    }
    float4 v = load_logits(row_f4 + vec);
    if (keep != 0xfu) {
        if (!(keep & 1u)) v.x = -CUDART_INF_F;
        if (!(keep & 2u)) v.y = -CUDART_INF_F;
        if (!(keep & 4u)) v.z = -CUDART_INF_F;
        if (!(keep & 8u)) v.w = -CUDART_INF_F;
    }
    out_v = v;
    return keep;
}

__device__ __forceinline__ float4 load_logits_masked(
    const float4* row_f4, int vec, std::int32_t vocab_begin, const RowMaskCtx& m) {
    float4 v;
    (void)load_logits_masked_with_mask(row_f4, vec, vocab_begin, m, v);
    return v;
}

template <int Threads, int Unroll>
__device__ __forceinline__ std::uint64_t scan_row_masked(
    const float4* row, int vec_begin, int vec_end, std::int32_t first_id,
    const RowScore& score, const RowMaskCtx& mask) {
    if (!row_mask_active(mask)) {
        std::uint64_t best = kEmptyKey;
        for (int base = vec_begin; base < vec_end; base += Threads * Unroll) {
            float4 v[Unroll];
#pragma unroll
            for (int u = 0; u < Unroll; ++u) {
                const int vec = base + u * Threads + static_cast<int>(threadIdx.x);
                if (vec < vec_end) v[u] = load_logits(row + vec);
            }
#pragma unroll
            for (int u = 0; u < Unroll; ++u) {
                const int vec = base + u * Threads + static_cast<int>(threadIdx.x);
                if (vec < vec_end) {
                    const std::uint32_t id0 = static_cast<std::uint32_t>(first_id + 4 * vec);
                    const float s[4] = {v[u].x, v[u].y, v[u].z, v[u].w};
                    if (score.random) {
                        const Philox4 words = philox4x32_10(id0 >> 2, score.position, score.domain, score.round, score.seed);
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            if (isfinite(s[i])) {
                                if (!score.has_shift) {
                                    const float scaled = __fdiv_rn(s[i], score.temperature);
                                    if (!isfinite(scaled) || fabsf(scaled) > kUnshiftedGumbelLimit) {
                                        best = kShiftNeededKey;
                                    } else {
                                        const float sc = __fadd_rn(scaled, gumbel_from_word(words.v[i]));
                                        if (isfinite(sc)) best = key_max(best, make_key(__float_as_uint(sc), id0 + i));
                                        else best = kShiftNeededKey;
                                    }
                                } else {
                                    const float scaled = scaled_logit_shifted(s[i], true, score.raw_shift, score.temperature);
                                    const float sc = __fadd_rn(scaled, gumbel_from_word(words.v[i]));
                                    if (isfinite(sc)) best = key_max(best, make_key(__float_as_uint(sc), id0 + i));
                                }
                            }
                        }
                    } else {
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            if (isfinite(s[i])) {
                                best = key_max(best, make_key(__float_as_uint(s[i]), id0 + i));
                            }
                        }
                    }
                }
            }
        }
        return best;
    }
    if (mask.do_grammar && mask.cta_allowed_cnt == 0u) {
        return kEmptyKey;
    }
    // Sparse Allowed-Set Fast-Path (1 <= cta_allowed_cnt <= 64):
    // Gather ONLY the <= 64 scalar logits allowed by smem_bm (250x-10,000x less HBM traffic!).
    if (mask.do_grammar && mask.cta_allowed_cnt <= 64u) {
        const float* row_f = reinterpret_cast<const float*>(row);
        const int n_words = mask.bm_valid_words;
        const int base_col = (mask.bm_word_offset << 5) - mask.bm_base_tok;
        std::uint64_t best = kEmptyKey;
        for (int wi = static_cast<int>(threadIdx.x); wi < n_words; wi += Threads) {
            std::uint32_t w = mask.bm_ptr[wi];
            while (w != 0u) {
                const int bit = __ffs(static_cast<int>(w)) - 1;
                w &= (w - 1u);
                const int local_col = base_col + (wi << 5) + bit;
                const std::int32_t gt = first_id + local_col;
                if (mask.has_dyn_ban &&
                    (gt == mask.ban0 || gt == mask.ban1 || gt == mask.ban2 || gt == mask.ban3)) {
                    continue;
                }
                const float x = __ldcs(row_f + local_col);
                if (!isfinite(x)) continue;
                float sc = x;
                if (score.random) {
                    const Philox4 words = philox4x32_10(
                        static_cast<std::uint32_t>(gt) >> 2, score.position, score.domain, score.round, score.seed);
                    if (!score.has_shift) {
                        const float scaled = __fdiv_rn(x, score.temperature);
                        if (!isfinite(scaled) || fabsf(scaled) > kUnshiftedGumbelLimit) {
                            best = kShiftNeededKey;
                            continue;
                        }
                        sc = __fadd_rn(scaled, gumbel_from_word(words.v[gt & 3]));
                        if (!isfinite(sc)) {
                            best = kShiftNeededKey;
                            continue;
                        }
                    } else {
                        const float scaled = scaled_logit_shifted(x, true, score.raw_shift, score.temperature);
                        sc = __fadd_rn(scaled, gumbel_from_word(words.v[gt & 3]));
                        if (!isfinite(sc)) continue;
                    }
                }
                best = key_max(best, make_key(__float_as_uint(sc), static_cast<std::uint32_t>(gt)));
            }
        }
        return best;
    }
    // Dense Grammar Word-Level 0-Skip: warp skips 4 empty words (128 tokens / 32 float4s) in 1 branch,
    // while keeping 100% coalesced float4 HBM loads + 1 Philox per 4 tokens on active nibbles.
    if (mask.do_grammar && mask.cta_allowed_cnt != 0xffffffffu) {
        const int n_words = mask.bm_valid_words;
        const int base_vec = ((mask.bm_word_offset << 5) - mask.bm_base_tok) >> 2;
        const int warp = static_cast<int>(threadIdx.x) >> 5;
        const int lane = static_cast<int>(threadIdx.x) & 31;
        constexpr int kNumWarps = Threads / 32;
        std::uint64_t best = kEmptyKey;
        for (int wi = warp * 4; wi < n_words; wi += kNumWarps * 4) {
            const std::uint32_t w0 = mask.bm_ptr[wi + 0];
            const std::uint32_t w1 = (wi + 1 < n_words) ? mask.bm_ptr[wi + 1] : 0u;
            const std::uint32_t w2 = (wi + 2 < n_words) ? mask.bm_ptr[wi + 2] : 0u;
            const std::uint32_t w3 = (wi + 3 < n_words) ? mask.bm_ptr[wi + 3] : 0u;
            if ((w0 | w1 | w2 | w3) == 0u) continue;
            const std::uint32_t w_sel = (lane < 8) ? w0 : ((lane < 16) ? w1 : ((lane < 24) ? w2 : w3));
            std::uint32_t keep = (w_sel >> ((lane & 7) << 2)) & 0xfu;
            if (keep == 0u) continue;
            const int vec = base_vec + (wi << 3) + lane;
            const std::int32_t gt0 = first_id + (vec << 2);
            if (mask.has_dyn_ban) {
                if (gt0 + 0 == mask.ban0 || gt0 + 0 == mask.ban1 || gt0 + 0 == mask.ban2 || gt0 + 0 == mask.ban3) keep &= ~1u;
                if (gt0 + 1 == mask.ban0 || gt0 + 1 == mask.ban1 || gt0 + 1 == mask.ban2 || gt0 + 1 == mask.ban3) keep &= ~2u;
                if (gt0 + 2 == mask.ban0 || gt0 + 2 == mask.ban1 || gt0 + 2 == mask.ban2 || gt0 + 2 == mask.ban3) keep &= ~4u;
                if (gt0 + 3 == mask.ban0 || gt0 + 3 == mask.ban1 || gt0 + 3 == mask.ban2 || gt0 + 3 == mask.ban3) keep &= ~8u;
                if (keep == 0u) continue;
            }
            const float4 v = load_logits(row + vec);
            const float s[4] = {v.x, v.y, v.z, v.w};
            const std::uint32_t id0 = static_cast<std::uint32_t>(gt0);
            if (score.random) {
                const Philox4 words = philox4x32_10(id0 >> 2, score.position, score.domain, score.round, score.seed);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if ((keep & (1u << i)) && isfinite(s[i])) {
                        if (!score.has_shift) {
                            const float scaled = __fdiv_rn(s[i], score.temperature);
                            if (!isfinite(scaled) || fabsf(scaled) > kUnshiftedGumbelLimit) {
                                best = kShiftNeededKey;
                            } else {
                                const float sc = __fadd_rn(scaled, gumbel_from_word(words.v[i]));
                                if (isfinite(sc)) best = key_max(best, make_key(__float_as_uint(sc), id0 + i));
                                else best = kShiftNeededKey;
                            }
                        } else {
                            const float scaled = scaled_logit_shifted(s[i], true, score.raw_shift, score.temperature);
                            const float sc = __fadd_rn(scaled, gumbel_from_word(words.v[i]));
                            if (isfinite(sc)) best = key_max(best, make_key(__float_as_uint(sc), id0 + i));
                        }
                    }
                }
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if ((keep & (1u << i)) && isfinite(s[i])) {
                        best = key_max(best, make_key(__float_as_uint(s[i]), id0 + i));
                    }
                }
            }
        }
        return best;
    }
    std::uint64_t best = kEmptyKey;
    for (int base = vec_begin; base < vec_end; base += Threads * Unroll) {
        float4 v[Unroll];
        std::uint32_t km[Unroll];
#pragma unroll
        for (int u = 0; u < Unroll; ++u) {
            const int vec = base + u * Threads + static_cast<int>(threadIdx.x);
            if (vec < vec_end) {
                km[u] = load_logits_masked_with_mask(row, vec, first_id, mask, v[u]);
            } else {
                km[u] = 0u;
            }
        }
#pragma unroll
        for (int u = 0; u < Unroll; ++u) {
            const int vec = base + u * Threads + static_cast<int>(threadIdx.x);
            if (vec < vec_end && km[u] != 0u) {
                const std::uint32_t id0 = static_cast<std::uint32_t>(first_id + 4 * vec);
                const float s[4] = {v[u].x, v[u].y, v[u].z, v[u].w};
                if (score.random) {
                    const Philox4 words = philox4x32_10(id0 >> 2, score.position, score.domain, score.round, score.seed);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        if ((km[u] & (1u << i)) && isfinite(s[i])) {
                            if (!score.has_shift) {
                                const float scaled = __fdiv_rn(s[i], score.temperature);
                                if (!isfinite(scaled) || fabsf(scaled) > kUnshiftedGumbelLimit) {
                                    best = kShiftNeededKey;
                                } else {
                                    const float sc = __fadd_rn(scaled, gumbel_from_word(words.v[i]));
                                    if (isfinite(sc)) best = key_max(best, make_key(__float_as_uint(sc), id0 + i));
                                    else best = kShiftNeededKey;
                                }
                            } else {
                                const float scaled = scaled_logit_shifted(s[i], true, score.raw_shift, score.temperature);
                                const float sc = __fadd_rn(scaled, gumbel_from_word(words.v[i]));
                                if (isfinite(sc)) best = key_max(best, make_key(__float_as_uint(sc), id0 + i));
                            }
                        }
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        if ((km[u] & (1u << i)) && isfinite(s[i])) {
                            best = key_max(best, make_key(__float_as_uint(s[i]), id0 + i));
                        }
                    }
                }
            }
        }
    }
    return best;
}

__device__ __forceinline__ float ex2_approx_f32(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ LogSumExp fast_merge_lse_base2_finite(LogSumExp acc, float s2) {
    if (acc.sumexp == 0.0f) return {s2, 1.0f};
    if (s2 == acc.max) return {acc.max, __fadd_rn(acc.sumexp, 1.0f)};
    if (s2 > acc.max) {
        const float diff = acc.max - s2;
        const float scaled = (diff >= -126.0f) ? __fmul_rn(acc.sumexp, ex2_approx_f32(diff)) : 0.0f;
        return {s2, __fadd_rn(scaled, 1.0f)};
    }
    const float diff = s2 - acc.max;
    if (diff < -36.0f) return acc;
    return {acc.max, __fadd_rn(acc.sumexp, ex2_approx_f32(diff))};
}

template <int N>
__device__ __noinline__ void smem_bitonic_sort_desc(std::uint64_t* keys) {
    static_assert(N >= 64 && (N % 32) == 0);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const unsigned lane = static_cast<unsigned>(tid & 31);
    constexpr int kChunks = N >> 5;

    // Stages k=2..32 stay within 32-element chunks: execute entirely in warp registers (1 sync total).
    for (int chunk = warp; chunk < kChunks; chunk += kWarps) {
        std::uint64_t val = keys[(chunk << 5) | static_cast<int>(lane)];
        const bool chunk_desc = ((chunk & 1) == 0);
#pragma unroll
        for (unsigned k = 2u; k <= 32u; k <<= 1) {
            const bool dir_desc = (k == 32u) ? chunk_desc : ((lane & k) == 0u);
#pragma unroll
            for (unsigned j = k >> 1; j > 0u; j >>= 1) {
                const std::uint64_t other = __shfl_xor_sync(kFullMask, val, static_cast<int>(j));
                const bool is_hi = ((lane & j) != 0u);
                const bool take_max = (dir_desc != is_hi);
                val = take_max ? (val > other ? val : other) : (val < other ? val : other);
            }
        }
        keys[(chunk << 5) | static_cast<int>(lane)] = val;
    }
    __syncthreads();

    // Stages k=64..N: SMEM compare-swap for j>=32, then fuse j=16..1 in warp registers (1 sync per k).
    for (int k = 64; k <= N; k <<= 1) {
        for (int j = k >> 1; j >= 32; j >>= 1) {
            const int lo_mask = j - 1;
            for (int pair = tid; pair < (N >> 1); pair += kThreads) {
                const int i = ((pair & ~lo_mask) << 1) | (pair & lo_mask);
                const int ixj = i | j;
                const bool desc = ((i & k) == 0);
                const std::uint64_t a = keys[i];
                const std::uint64_t b = keys[ixj];
                if (desc ? (a < b) : (a > b)) {
                    keys[i] = b;
                    keys[ixj] = a;
                }
            }
            __syncthreads();
        }
        for (int chunk = warp; chunk < kChunks; chunk += kWarps) {
            std::uint64_t val = keys[(chunk << 5) | static_cast<int>(lane)];
            const bool dir_desc = (((chunk << 5) & k) == 0);
#pragma unroll
            for (unsigned j = 16u; j > 0u; j >>= 1) {
                const std::uint64_t other = __shfl_xor_sync(kFullMask, val, static_cast<int>(j));
                const bool is_hi = ((lane & j) != 0u);
                const bool take_max = (dir_desc != is_hi);
                val = take_max ? (val > other ? val : other) : (val < other ? val : other);
            }
            keys[(chunk << 5) | static_cast<int>(lane)] = val;
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void push_cand_warp_agg(
    std::uint32_t& cand_count, std::uint64_t* cand_keys, bool push, std::uint64_t key) {
    const unsigned mask = __ballot_sync(kFullMask, push);
    if (mask == 0u) return;
    const unsigned lane = threadIdx.x & 31u;
    const int leader = __ffs(static_cast<int>(mask)) - 1;
    std::uint32_t base = 0u;
    if (static_cast<int>(lane) == leader) {
        base = atomicAdd(&cand_count, static_cast<std::uint32_t>(__popc(mask)));
    }
    base = __shfl_sync(kFullMask, base, leader);
    if (push) {
        const std::uint32_t pos = base + static_cast<std::uint32_t>(__popc(mask & ((1u << lane) - 1u)));
        if (pos < 512u) cand_keys[pos] = key;
    }
}

__device__ __noinline__ void warp_bitonic_sort_desc_32(std::uint64_t* keys, std::uint32_t n) {
    if (threadIdx.x < 32u) {
        const unsigned lane = threadIdx.x;
        std::uint64_t val = (lane < n) ? keys[lane] : kEmptyKey;
#pragma unroll
        for (unsigned k = 2u; k <= 32u; k <<= 1) {
#pragma unroll
            for (unsigned j = k >> 1; j > 0u; j >>= 1) {
                const std::uint64_t other = __shfl_xor_sync(kFullMask, val, static_cast<int>(j));
                const bool dir_desc = ((lane & k) == 0u);
                const bool is_hi = ((lane & j) != 0u);
                const bool take_max = (dir_desc != is_hi);
                val = take_max ? (val > other ? val : other) : (val < other ? val : other);
            }
        }
        keys[lane] = val;
    }
    __syncthreads();
}

__device__ __noinline__ void smem_sort_desc_dynamic(std::uint64_t* keys, std::uint32_t n) {
    if (n <= 1u) return;
    const int tid = static_cast<int>(threadIdx.x);
    if (n <= 32u) {
        warp_bitonic_sort_desc_32(keys, n);
    } else if (n <= 64u) {
        if (tid >= static_cast<int>(n) && tid < 64) keys[tid] = kEmptyKey;
        __syncthreads();
        smem_bitonic_sort_desc<64>(keys);
    } else if (n <= 128u) {
        if (tid >= static_cast<int>(n) && tid < 128) keys[tid] = kEmptyKey;
        __syncthreads();
        smem_bitonic_sort_desc<128>(keys);
    } else if (n <= 256u) {
        if (tid >= static_cast<int>(n) && tid < 256) keys[tid] = kEmptyKey;
        __syncthreads();
        smem_bitonic_sort_desc<256>(keys);
    } else if (n <= 512u) {
        for (int idx = static_cast<int>(n) + tid; idx < 512; idx += kThreads) keys[idx] = kEmptyKey;
        __syncthreads();
        smem_bitonic_sort_desc<512>(keys);
    } else {
        for (int idx = static_cast<int>(n) + tid; idx < 1024; idx += kThreads) keys[idx] = kEmptyKey;
        __syncthreads();
        smem_bitonic_sort_desc<1024>(keys);
    }
}

template <int C, class T>
__device__ __forceinline__ void cluster_write_leader_slot(
    cg::cluster_group& cluster, int c_rank, T* arr, const T& val) {
    if (c_rank == 0) {
        arr[0] = val;
    } else if constexpr (C > 1) {
        cluster.map_shared_rank(arr, 0)[c_rank] = val;
    }
}

template <int C, class T>
__device__ __forceinline__ T cluster_read_from_leader(
    cg::cluster_group& cluster, bool is_leader, const T* ptr) {
    if constexpr (C > 1) {
        if (!is_leader) return *cluster.map_shared_rank(ptr, 0);
    }
    return *ptr;
}

__device__ __forceinline__ bool q_stats_needs_rescan(LogSumExp gq, float sq_x) {
    return !isfinite(gq.max) || !isfinite(gq.sumexp) || gq.sumexp <= 0.0f ||
           __float_as_uint(gq.max) == 0x80000000u ||
           fabsf(gq.max) > kUnshiftedGumbelLimit ||
           isnan(sq_x) || (isinf(sq_x) && sq_x > 0.0f);
}

// Single-pass exact local Top-M (M <= 128) + single-RTT Dynamic Bulk HX merge + in-SMEM global
// top_k / min_p / top_p resolution! Returns true iff fast path succeeded (all ranks agree 100%).
// Kept __noinline__ so hot entry kernels (sample_rows_filtered / verify_filtered_phase1) avoid
// register spills and maintain 2 CTAs/SM occupancy (<= 128 regs).
template <int C, int Tp>
__device__ __noinline__ bool try_fast_filtered_support(
    cg::cluster_group& cluster, FilteredSharedMem<C>& smem,
    const HeadExchangeView& hx, std::uint32_t cluster_id,
    const float4* row_f4, int vec_begin, int vec_end, std::int32_t vocab_begin,
    float temperature, std::int32_t top_k_raw, float top_p_raw, float min_p_raw,
    bool is_draft_row, bool has_draft_q, LogSumExp local_lse_q, float local_sq_x,
    TokenId draft_x, int draft_owner, const RowMaskCtx& mask,
    TokenId local_ftok = -1, std::uint32_t precomp_raw_max_ord = 0u) {
    const int c_rank = static_cast<int>(cluster.block_rank());
    const bool is_leader = (c_rank == 0);
    const int tid = static_cast<int>(threadIdx.x);
    const bool use_top_k = (top_k_raw > 0);
    const bool use_min_p = (min_p_raw > 0.0f && min_p_raw < 1.0f);
    const bool use_top_p = (top_p_raw > 0.0f && top_p_raw < 1.0f);
    const std::uint32_t M = use_top_k ? static_cast<std::uint32_t>(top_k_raw) : static_cast<std::uint32_t>(kFastTopKMax);
    const bool need_lse = !use_top_k;

    const float inv_t = __fdiv_rn(1.0f, temperature);
    const float inv_t_log2e = __fmul_rn(inv_t, kLog2e);
    const float pre_raw_max = (precomp_raw_max_ord != 0u) ? unorder_score(precomp_raw_max_ord) : -CUDART_INF_F;
    const float g_s_max = (precomp_raw_max_ord != 0u) ? __fdiv_rn(pre_raw_max, temperature) : -CUDART_INF_F;
    const float g_s2_max = (precomp_raw_max_ord != 0u) ? __fmul_rn(pre_raw_max, inv_t_log2e) : -CUDART_INF_F;
    const bool anchored_ok =
        (precomp_raw_max_ord != 0u) && !use_top_k && !mask.do_grammar && !mask.has_any_dyn_ban &&
        (local_ftok < 0) && isfinite(pre_raw_max) && isfinite(g_s_max) && isfinite(g_s2_max);
    const bool do_fused_hist = anchored_ok && !use_min_p && use_top_p;

    if (tid == 0) {
        smem.cand_count = 0u;
        smem.tau_ord = 0u;
        smem.dropped_max_raw_ord = 0u;
        smem.overflow_flag = 0u;
        smem.lse_overflow_flag = 0u;
        smem.fast_fallback = 0u;
        smem.fast_all_nonfinite = 0u;
        smem.fast_n_kept = 0u;
        smem.row_forced_tok = -1;
    }
    __syncthreads();

    std::uint32_t my_finite_cnt = 0u;
    std::uint32_t my_dropped_max_ord = 0u;
    LogSumExp my_lse2 = empty_lse();
    bool my_lse_ovf = false;
    bool anchored_lse_nat = false;
    std::uint32_t cta_fin = 0u;
    LogSumExp cta_lse_nat = empty_lse();
    std::uint32_t sorted_count = 0xffffffffu;

    if (local_ftok < 0) {
        if (mask.do_grammar && mask.cta_allowed_cnt == 0u) {
            // Empty local grammar shard: 0 HBM loads, 0 Bitonic Sorts, 0 atomics!
        } else if (mask.do_grammar && mask.cta_allowed_cnt <= 64u) {
            // ---- Sparse Allowed-Set Fast-Path (1 <= cta_allowed_cnt <= 64) ----
            const float* row_f = reinterpret_cast<const float*>(row_f4);
            const int n_words = mask.bm_valid_words;
            const int base_col = (mask.bm_word_offset << 5) - mask.bm_base_tok;
            for (int wi = tid; wi < n_words; wi += kThreads) {
                std::uint32_t w = mask.bm_ptr[wi];
                while (w != 0u) {
                    const int bit = __ffs(static_cast<int>(w)) - 1;
                    w &= (w - 1u);
                    const int local_col = base_col + (wi << 5) + bit;
                    const std::int32_t gt = vocab_begin + local_col;
                    if (mask.has_dyn_ban &&
                        (gt == mask.ban0 || gt == mask.ban1 || gt == mask.ban2 || gt == mask.ban3)) {
                        continue;
                    }
                    const float x = __ldcs(row_f + local_col);
                    if (isfinite(x)) {
                        my_finite_cnt += 1u;
                        if (need_lse) {
                            const float s2 = __fmul_rn(x, inv_t_log2e);
                            if (isfinite(s2)) my_lse2 = fast_merge_lse_base2_finite(my_lse2, s2);
                            else my_lse_ovf = true;
                        }
                        const std::uint32_t pos = atomicAdd(&smem.cand_count, 1u);
                        if (pos < 512u) smem.cand_keys[pos] = make_key(__float_as_uint(x), static_cast<std::uint32_t>(gt));
                    }
                }
            }
            __syncthreads();
        } else if (mask.do_grammar && mask.cta_allowed_cnt != 0xffffffffu &&
                   mask.cta_allowed_cnt <= static_cast<std::uint32_t>(max(0, vec_end - vec_begin) >> 1)) {
            // ---- Medium-Sparse Grammar Word-Level 0-Skip Streaming Scan (64 < popcount <= 12.5%) ----
            const int n_words = mask.bm_valid_words;
            const int base_vec = ((mask.bm_word_offset << 5) - mask.bm_base_tok) >> 2;
            const int warp = tid >> 5;
            const int lane = tid & 31;
            bool seeded_once = false;
            for (int w_base = 0; w_base < n_words; ) {
                const std::uint32_t cur_tau = smem.tau_ord;
                const bool ovf = (smem.overflow_flag != 0u);
                const int chunk_words = ovf ? 128 : ((cur_tau == 0u) ? 12 : (seeded_once ? 128 : 64));
                const int w_lim = min(n_words, w_base + chunk_words);
                for (int wi = w_base + warp * 4; wi < w_lim; wi += kWarps * 4) {
                    const std::uint32_t w0 = mask.bm_ptr[wi + 0];
                    const std::uint32_t w1 = (wi + 1 < w_lim) ? mask.bm_ptr[wi + 1] : 0u;
                    const std::uint32_t w2 = (wi + 2 < w_lim) ? mask.bm_ptr[wi + 2] : 0u;
                    const std::uint32_t w3 = (wi + 3 < w_lim) ? mask.bm_ptr[wi + 3] : 0u;
                    if ((w0 | w1 | w2 | w3) == 0u) continue;
                    const std::uint32_t w_sel = (lane < 8) ? w0 : ((lane < 16) ? w1 : ((lane < 24) ? w2 : w3));
                    std::uint32_t keep = (w_sel >> ((lane & 7) << 2)) & 0xfu;
                    if (keep == 0u) continue;
                    const int vec = base_vec + (wi << 3) + lane;
                    const std::int32_t gt0 = vocab_begin + (vec << 2);
                    if (mask.has_dyn_ban) {
                        if (gt0 + 0 == mask.ban0 || gt0 + 0 == mask.ban1 || gt0 + 0 == mask.ban2 || gt0 + 0 == mask.ban3) keep &= ~1u;
                        if (gt0 + 1 == mask.ban0 || gt0 + 1 == mask.ban1 || gt0 + 1 == mask.ban2 || gt0 + 1 == mask.ban3) keep &= ~2u;
                        if (gt0 + 2 == mask.ban0 || gt0 + 2 == mask.ban1 || gt0 + 2 == mask.ban2 || gt0 + 2 == mask.ban3) keep &= ~4u;
                        if (gt0 + 3 == mask.ban0 || gt0 + 3 == mask.ban1 || gt0 + 3 == mask.ban2 || gt0 + 3 == mask.ban3) keep &= ~8u;
                        if (keep == 0u) continue;
                    }
                    const float4 v = load_logits(row_f4 + vec);
                    const float vals[4] = {v.x, v.y, v.z, v.w};
                    const std::uint32_t id0 = static_cast<std::uint32_t>(gt0);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        if (keep & (1u << i)) {
                            const float x = vals[i];
                            if (isfinite(x)) {
                                my_finite_cnt += 1u;
                                if (need_lse) {
                                    const float s2 = __fmul_rn(x, inv_t_log2e);
                                    if (isfinite(s2)) my_lse2 = fast_merge_lse_base2_finite(my_lse2, s2);
                                    else my_lse_ovf = true;
                                }
                                if (!ovf) {
                                    const std::uint32_t r_ord = ordered_score(__float_as_uint(x));
                                    if (r_ord >= cur_tau) {
                                        const std::uint32_t pos = atomicAdd(&smem.cand_count, 1u);
                                        if (pos < 512u) smem.cand_keys[pos] = make_key(__float_as_uint(x), id0 + i);
                                    } else if (r_ord > my_dropped_max_ord) {
                                        my_dropped_max_ord = r_ord;
                                    }
                                }
                            }
                        }
                    }
                }
                w_base = w_lim;
                if (!ovf) {
                    __syncthreads();
                    const std::uint32_t cur_n = smem.cand_count;
                    __syncthreads();
                    if (cur_n > 512u) {
                        if (tid == 0) smem.overflow_flag = 1u;
                        __syncthreads();
                    } else if (w_base < n_words &&
                               ((cur_tau == 0u && cur_n >= M) || (!seeded_once && cur_n > M) || cur_n > 256u)) {
                        smem_sort_desc_dynamic(smem.cand_keys, cur_n);
                        if (tid == 0) {
                            if (cur_n > M && smem.cand_keys[M] != kEmptyKey) {
                                const std::uint32_t d = static_cast<std::uint32_t>(smem.cand_keys[M] >> 32);
                                if (d > smem.dropped_max_raw_ord) smem.dropped_max_raw_ord = d;
                            }
                            const std::uint32_t mth_ord = static_cast<std::uint32_t>(smem.cand_keys[M - 1u] >> 32);
                            smem.tau_ord = (mth_ord > 1u) ? (mth_ord - 1u) : 0u;
                            smem.cand_count = M;
                        }
                        seeded_once = true;
                        sorted_count = M;
                        __syncthreads();
                    } else if (cur_tau != 0u) {
                        seeded_once = true;
                    }
                }
            }
        } else if (anchored_ok) {
            // ---- Anchored Single-Pass Scan (precomputed global raw max):
            // 1) Eliminates Pass 1a 256-elem bitonic sort (seeds tau_ord directly from pre_raw_max).
            // 2) Eliminates per-vector dynamic LSE max-tracking/rescaling (fixed anchor g_s2_max).
            // 3) For top_p-only, fuses the exact h_pass==0 128-bin log-delta histogram into the same HBM pass.
            if (tid == 0) {
                const float delta_s = use_min_p
                    ? fminf(12.0f, fmaxf(0.5f, -logf(min_p_raw) + 0.05f))
                    : fminf(11.0f, fmaxf(6.5f, -logf(fmaxf((1.0f - top_p_raw) * 0.002f, 1e-6f))));
                const float tau_raw = pre_raw_max - delta_s * temperature;
                smem.tau_ord = isfinite(tau_raw) ? ordered_score(__float_as_uint(tau_raw)) : 0u;
            }
            if (do_fused_hist) {
                const std::uint64_t edge0 = static_cast<std::uint64_t>(ordered_score(__float_as_uint(g_s_max))) + 1ull;
                if (tid < 128) {
                    smem.fast_hist_sum[tid] = 0.0f;
                    smem.fast_hist_cnt[tid] = 0u;
                }
                if (tid == 0) {
                    smem.fast_edge_ord[0] = edge0;
                    smem.fast_edge_ord[128] = 0ull;
                } else if (tid < 128) {
                    const float sb = g_s_max - static_cast<float>(tid) * 0.125f;
                    std::uint64_t eo = isfinite(sb) ? static_cast<std::uint64_t>(ordered_score(__float_as_uint(sb))) : 0ull;
                    if (eo > edge0) eo = edge0;
                    smem.fast_edge_ord[tid] = eo;
                }
            }
            __syncthreads();

            const std::uint64_t e127 = do_fused_hist ? smem.fast_edge_ord[127] : 0ull;
            float my_sum2 = 0.0f;
            float bin127_sum = 0.0f;
            std::uint32_t bin127_cnt = 0u;

            for (int base = vec_begin; base < vec_end; base += 4 * kThreads) {
                const std::uint32_t cur_tau = smem.tau_ord;
                const bool ovf = (smem.overflow_flag != 0u);
                for (int u0 = 0; u0 < 4; u0 += 2) {
                    const int vec0 = base + u0 * kThreads + tid;
                    const int vec1 = base + (u0 + 1) * kThreads + tid;
                    const bool in0 = (vec0 < vec_end);
                    const bool in1 = (vec1 < vec_end);
                    float4 v0 = in0 ? load_logits(row_f4 + vec0)
                                    : make_float4(-CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F);
                    float4 v1 = in1 ? load_logits(row_f4 + vec1)
                                    : make_float4(-CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F);

                    auto process_anchored = [&](bool in_b, int vec, const float4& vv) {
                        const std::uint32_t id0 = static_cast<std::uint32_t>(vocab_begin + 4 * vec);
                        const float vals[4] = {vv.x, vv.y, vv.z, vv.w};
                        std::uint32_t pmask = 0u;
                        std::uint64_t pkeys[4];
                        if (in_b) {
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                const float x = vals[i];
                                if (!isfinite(x)) continue;
                                my_finite_cnt += 1u;
                                const float s2 = __fmul_rn(x, inv_t_log2e);
                                if (!isfinite(s2)) {
                                    my_lse_ovf = true;
                                } else {
                                    const float d2 = s2 - g_s2_max;
                                    const float w2 = (d2 >= -36.0f) ? ex2_approx_f32(d2) : 0.0f;
                                    my_sum2 = __fadd_rn(my_sum2, w2);
                                    if (do_fused_hist) {
                                        if (d2 < -23.0f) {
                                            bin127_sum = __fadd_rn(bin127_sum, w2);
                                            bin127_cnt += 1u;
                                        } else {
                                            const float s = __fdiv_rn(x, temperature);
                                            if (!isfinite(s)) {
                                                my_lse_ovf = true;
                                            } else {
                                                const std::uint32_t s_ord = ordered_score(__float_as_uint(s));
                                                if (static_cast<std::uint64_t>(s_ord) < e127) {
                                                    bin127_sum = __fadd_rn(bin127_sum, w2);
                                                    bin127_cnt += 1u;
                                                } else {
                                                    int hb = min(126, max(0, static_cast<int>((g_s_max - s) * 8.0f)));
                                                    while (hb > 0 && static_cast<std::uint64_t>(s_ord) >= smem.fast_edge_ord[hb]) --hb;
                                                    while (hb < 126 && static_cast<std::uint64_t>(s_ord) < smem.fast_edge_ord[hb + 1]) ++hb;
                                                    const float hw = expf(s - g_s_max);
                                                    atomicAdd(&smem.fast_hist_sum[hb], hw);
                                                    atomicAdd(&smem.fast_hist_cnt[hb], 1u);
                                                }
                                            }
                                        }
                                    }
                                }
                                if (!ovf) {
                                    const std::uint32_t r_ord = ordered_score(__float_as_uint(x));
                                    if (r_ord >= cur_tau) {
                                        pmask |= (1u << i);
                                        pkeys[i] = make_key(__float_as_uint(x), id0 + i);
                                    } else if (r_ord > my_dropped_max_ord) {
                                        my_dropped_max_ord = r_ord;
                                    }
                                }
                            }
                        }
                        if (!ovf && __any_sync(kFullMask, pmask != 0u)) {
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                if (__any_sync(kFullMask, (pmask & (1u << i)) != 0u)) {
                                    push_cand_warp_agg(smem.cand_count, smem.cand_keys,
                                                       (pmask & (1u << i)) != 0u, pkeys[i]);
                                }
                            }
                        }
                    };
                    process_anchored(in0, vec0, v0);
                    process_anchored(in1, vec1, v1);
                }
                if (!ovf) {
                    __syncthreads();
                    const std::uint32_t cur_n = smem.cand_count;
                    __syncthreads();
                    if (cur_n > 512u) {
                        if (tid == 0) smem.overflow_flag = 1u;
                        __syncthreads();
                    } else if (base + 4 * kThreads < vec_end && cur_n > 256u) {
                        smem_sort_desc_dynamic(smem.cand_keys, cur_n);
                        if (tid == 0) {
                            if (smem.cand_keys[M] != kEmptyKey) {
                                const std::uint32_t d = static_cast<std::uint32_t>(smem.cand_keys[M] >> 32);
                                if (d > smem.dropped_max_raw_ord) smem.dropped_max_raw_ord = d;
                            }
                            const std::uint32_t mth_ord = static_cast<std::uint32_t>(smem.cand_keys[M - 1u] >> 32);
                            smem.tau_ord = (mth_ord > 1u) ? (mth_ord - 1u) : 0u;
                            smem.cand_count = M;
                        }
                        sorted_count = M;
                        __syncthreads();
                    }
                }
            }

            if (do_fused_hist) {
                bin127_sum = warp_sum_f32(bin127_sum);
                bin127_cnt = warp_sum_u32(bin127_cnt);
                if ((tid & 31) == 0 && bin127_cnt != 0u) {
                    atomicAdd(&smem.fast_hist_sum[127], bin127_sum);
                    atomicAdd(&smem.fast_hist_cnt[127], bin127_cnt);
                }
            }
            my_lse2 = (my_finite_cnt > 0u) ? LogSumExp{g_s_max, my_sum2} : empty_lse();
            anchored_lse_nat = true;
        } else {
            // ---- Pass 1a: Seed threshold from first 1024 elements via 256-elem per-thread max sort (ZERO 512-sort!) ----
            const int seed_vec = vec_begin + tid;
            const bool seed_in = (seed_vec < vec_end);
            float4 seed_v = seed_in
                ? load_logits_masked(row_f4, seed_vec, vocab_begin, mask)
                : make_float4(-CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F);
            const std::uint32_t seed_id0 = static_cast<std::uint32_t>(vocab_begin + 4 * seed_vec);
            const float sv[4] = {seed_v.x, seed_v.y, seed_v.z, seed_v.w};

            std::uint32_t my_tmax_ord = 0u;
            std::uint32_t my_tmax_bits = 0u;
            if (seed_in) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float x = sv[i];
                    if (isfinite(x)) {
                        my_finite_cnt += 1u;
                        if (need_lse) {
                            const float s2 = __fmul_rn(x, inv_t_log2e);
                            if (isfinite(s2)) my_lse2 = fast_merge_lse_base2_finite(my_lse2, s2);
                            else my_lse_ovf = true;
                        }
                        const std::uint32_t bits = __float_as_uint(x);
                        const std::uint32_t ord = ordered_score(bits);
                        if (ord > my_tmax_ord) {
                            my_tmax_ord = ord;
                            my_tmax_bits = bits;
                        }
                    }
                }
            }
            smem.cand_keys[tid] = (my_tmax_ord != 0u)
                ? make_key(my_tmax_bits, static_cast<std::uint32_t>(tid))
                : kEmptyKey;
            __syncthreads();
            smem_bitonic_sort_desc<256>(smem.cand_keys);

            if (tid == 0) {
                if (smem.cand_keys[M - 1u] != kEmptyKey) {
                    const std::uint32_t mth_ord = static_cast<std::uint32_t>(smem.cand_keys[M - 1u] >> 32);
                    smem.tau_ord = (mth_ord > 1u) ? (mth_ord - 1u) : 0u;
                } else {
                    smem.tau_ord = 0u;
                }
                smem.cand_count = 0u;
            }
            __syncthreads();
            const std::uint32_t cur_tau_seed = smem.tau_ord;
            __syncthreads();

            // Push surviving lanes from seed_v against seeded threshold (warp-gated).
            {
                std::uint32_t pmask = 0u;
                std::uint64_t pkeys[4];
                if (seed_in) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float x = sv[i];
                        if (isfinite(x)) {
                            const std::uint32_t r_ord = ordered_score(__float_as_uint(x));
                            if (r_ord >= cur_tau_seed) {
                                pmask |= (1u << i);
                                pkeys[i] = make_key(__float_as_uint(x), seed_id0 + i);
                            } else if (r_ord > my_dropped_max_ord) {
                                my_dropped_max_ord = r_ord;
                            }
                        }
                    }
                }
                if (__any_sync(kFullMask, pmask != 0u)) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        if (__any_sync(kFullMask, (pmask & (1u << i)) != 0u)) {
                            push_cand_warp_agg(smem.cand_count, smem.cand_keys, (pmask & (1u << i)) != 0u, pkeys[i]);
                        }
                    }
                }
                __syncthreads();
                const std::uint32_t seed_n = smem.cand_count;
                __syncthreads();
                const std::uint32_t compact_thresh = (M > 64u) ? M : 256u;
                if (seed_n > 512u) {
                    if (tid == 0) smem.overflow_flag = 1u;
                    __syncthreads();
                } else if (vec_begin + kThreads < vec_end && seed_n > compact_thresh) {
                    smem_sort_desc_dynamic(smem.cand_keys, seed_n);
                    if (tid == 0) {
                        if (smem.cand_keys[M] != kEmptyKey) {
                            const std::uint32_t d = static_cast<std::uint32_t>(smem.cand_keys[M] >> 32);
                            if (d > smem.dropped_max_raw_ord) smem.dropped_max_raw_ord = d;
                        }
                        const std::uint32_t mth_ord = static_cast<std::uint32_t>(smem.cand_keys[M - 1u] >> 32);
                        smem.tau_ord = (mth_ord > 1u) ? (mth_ord - 1u) : 0u;
                        smem.cand_count = M;
                    }
                    sorted_count = M;
                    __syncthreads();
                }
            }

            // ---- Pass 1b: Streaming scan over remaining [vec_begin + kThreads, vec_end) ----
            // Uses 2-wide unroll (halves live float4 register footprint) + 4-wide LSE update + warp-gated push.
            int chunk_idx = 0;
            for (int base = vec_begin + kThreads; base < vec_end; ++chunk_idx) {
                const int stride_u = (M > 64u)
                    ? ((chunk_idx == 0) ? 1 : ((chunk_idx == 1) ? 2 : 4))
                    : ((chunk_idx == 0) ? 2 : 4);
                const std::uint32_t cur_tau = smem.tau_ord;
                const bool ovf = (smem.overflow_flag != 0u);
                for (int u0 = 0; u0 < stride_u; u0 += 2) {
                    const int vec0 = base + u0 * kThreads + tid;
                    const int vec1 = base + (u0 + 1) * kThreads + tid;
                    const bool in0 = (vec0 < vec_end);
                    const bool in1 = ((u0 + 1) < stride_u) && (vec1 < vec_end);
                    float4 v0 = in0 ? load_logits_masked(row_f4, vec0, vocab_begin, mask)
                                    : make_float4(-CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F);
                    float4 v1 = in1 ? load_logits_masked(row_f4, vec1, vocab_begin, mask)
                                    : make_float4(-CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F);

                    auto process_vec = [&](bool in_b, int vec, const float4& vv) {
                        const std::uint32_t id0 = static_cast<std::uint32_t>(vocab_begin + 4 * vec);
                        const float vals[4] = {vv.x, vv.y, vv.z, vv.w};
                        std::uint32_t pmask = 0u;
                        std::uint64_t pkeys[4];
                        if (in_b) {
                            if (need_lse) {
                                float m4 = -CUDART_INF_F;
                                std::uint32_t fmask = 0u;
#pragma unroll
                                for (int i = 0; i < 4; ++i) {
                                    const float x = vals[i];
                                    if (isfinite(x)) {
                                        fmask |= (1u << i);
                                        if (x > m4) m4 = x;
                                    }
                                }
                                if (fmask != 0u) {
                                    my_finite_cnt += __popc(fmask);
                                    const float m4_s2 = __fmul_rn(m4, inv_t_log2e);
                                    if (!isfinite(m4_s2)) {
                                        my_lse_ovf = true;
                                    } else {
                                        if (my_lse2.sumexp == 0.0f) {
                                            my_lse2.max = m4_s2;
                                        } else if (m4_s2 > my_lse2.max) {
                                            const float rdiff = my_lse2.max - m4_s2;
                                            my_lse2.sumexp = (rdiff >= -126.0f)
                                                ? __fmul_rn(my_lse2.sumexp, ex2_approx_f32(rdiff))
                                                : 0.0f;
                                            my_lse2.max = m4_s2;
                                        }
                                        const float cur_m = my_lse2.max;
                                        float add_s = 0.0f;
#pragma unroll
                                        for (int i = 0; i < 4; ++i) {
                                            if (fmask & (1u << i)) {
                                                const float s2 = __fmul_rn(vals[i], inv_t_log2e);
                                                if (isfinite(s2)) {
                                                    const float d = s2 - cur_m;
                                                    if (d >= -36.0f) add_s = __fadd_rn(add_s, ex2_approx_f32(d));
                                                } else {
                                                    my_lse_ovf = true;
                                                }
                                            }
                                        }
                                        my_lse2.sumexp = __fadd_rn(my_lse2.sumexp, add_s);
                                    }
                                }
                            }
                            if (!ovf) {
#pragma unroll
                                for (int i = 0; i < 4; ++i) {
                                    const float x = vals[i];
                                    if (isfinite(x)) {
                                        if (!need_lse) my_finite_cnt += 1u;
                                        const std::uint32_t r_ord = ordered_score(__float_as_uint(x));
                                        if (r_ord >= cur_tau) {
                                            pmask |= (1u << i);
                                            pkeys[i] = make_key(__float_as_uint(x), id0 + i);
                                        } else if (r_ord > my_dropped_max_ord) {
                                            my_dropped_max_ord = r_ord;
                                        }
                                    }
                                }
                            } else if (!need_lse) {
#pragma unroll
                                for (int i = 0; i < 4; ++i) {
                                    if (isfinite(vals[i])) my_finite_cnt += 1u;
                                }
                            }
                        }
                        if (!ovf && __any_sync(kFullMask, pmask != 0u)) {
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                if (__any_sync(kFullMask, (pmask & (1u << i)) != 0u)) {
                                    push_cand_warp_agg(smem.cand_count, smem.cand_keys,
                                                       (pmask & (1u << i)) != 0u, pkeys[i]);
                                }
                            }
                        }
                    };
                    process_vec(in0, vec0, v0);
                    if ((u0 + 1) < stride_u) process_vec(in1, vec1, v1);
                }
                base += stride_u * kThreads;
                if (!ovf) {
                    __syncthreads();
                    const std::uint32_t cur_n = smem.cand_count;
                    __syncthreads();
                    const bool tighten = (M > 64u) ? (chunk_idx <= 1) : (chunk_idx == 0);
                    if (cur_n > 512u) {
                        if (tid == 0) smem.overflow_flag = 1u;
                        __syncthreads();
                    } else if (base < vec_end && ((tighten && cur_n > M) || cur_n > 256u)) {
                        smem_sort_desc_dynamic(smem.cand_keys, cur_n);
                        if (tid == 0) {
                            if (smem.cand_keys[M] != kEmptyKey) {
                                const std::uint32_t d = static_cast<std::uint32_t>(smem.cand_keys[M] >> 32);
                                if (d > smem.dropped_max_raw_ord) smem.dropped_max_raw_ord = d;
                            }
                            const std::uint32_t mth_ord = static_cast<std::uint32_t>(smem.cand_keys[M - 1u] >> 32);
                            smem.tau_ord = (mth_ord > 1u) ? (mth_ord - 1u) : 0u;
                            smem.cand_count = M;
                        }
                        sorted_count = M;
                        __syncthreads();
                    }
                }
            }
        }

        // Propagate any base-2 LSE overflow separately from candidate-buffer overflow so
        // fused-histogram top_p rows can still reuse Pass-1 LSE + 128-bin histogram when cand_count > 512.
        if (my_lse_ovf) atomicOr(&smem.lse_overflow_flag, 1u);
        __syncthreads();

        // Final CTA sort of surviving candidates down to at most M (skip if already sorted).
        const std::uint32_t final_ovf = smem.overflow_flag | smem.lse_overflow_flag;
        const std::uint32_t final_n = smem.cand_count;
        __syncthreads();
        if (final_ovf == 0u) {
            if (final_n > 512u) {
                if (tid == 0) smem.overflow_flag = 1u;
            } else if (final_n > 0u && final_n != sorted_count) {
                smem_sort_desc_dynamic(smem.cand_keys, final_n);
                if (tid == 0) {
                    if (final_n > M) {
                        if (smem.cand_keys[M] != kEmptyKey) {
                            const std::uint32_t d = static_cast<std::uint32_t>(smem.cand_keys[M] >> 32);
                            if (d > smem.dropped_max_raw_ord) smem.dropped_max_raw_ord = d;
                        }
                        smem.cand_count = M;
                    }
                }
            }
        }
        __syncthreads();

        // CTA reduce dropped_max_raw_ord, finite_cnt, and natural-log LSE.
        my_dropped_max_ord = warp_max_u32(my_dropped_max_ord);
        if ((tid & 31) == 0) smem.warp_u32[kWarps + (tid >> 5)] = my_dropped_max_ord;
        if (need_lse && !anchored_lse_nat && isfinite(my_lse2.max)) my_lse2.max = __fmul_rn(my_lse2.max, kLn2);
        float dummy_f = 0.0f;
        cta_sum_f32_u32<kThreads>(0.0f, my_finite_cnt, smem.warp_f32, smem.warp_u32, dummy_f, cta_fin);
        if (tid == 0) {
            std::uint32_t cta_drop = smem.dropped_max_raw_ord;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) {
                if (smem.warp_u32[kWarps + w] > cta_drop) cta_drop = smem.warp_u32[kWarps + w];
            }
            smem.dropped_max_raw_ord = cta_drop;
        }
        cta_lse_nat = need_lse ? cta_merge_lse<kThreads>(my_lse2, smem.warp_lse) : empty_lse();

        // ---- Intra-cluster DSM merge when C > 1 ----
        if constexpr (C > 1) {
            const std::uint32_t c_stride = M;
            cluster.sync();
            if (tid == 0) {
                const std::uint32_t packed_ovf =
                    (smem.overflow_flag ? 1u : 0u) | (smem.lse_overflow_flag ? 2u : 0u);
                const std::uint32_t eff_cnt = (packed_ovf == 0u) ? smem.cand_count : 0u;
                FastCtaSummary fs{cta_fin, smem.dropped_max_raw_ord, eff_cnt, packed_ovf, cta_lse_nat};
                cluster_write_leader_slot<C>(cluster, c_rank, smem.cta_fast, fs);
            }
            if (!is_leader) {
                if ((smem.overflow_flag | smem.lse_overflow_flag) == 0u && tid < static_cast<int>(smem.cand_count)) {
                    cluster.map_shared_rank(smem.cand_keys, 0)[static_cast<std::uint32_t>(c_rank) * c_stride + tid] =
                        smem.cand_keys[tid];
                }
            }
            __syncthreads();
            cluster.sync();
            asm volatile("" ::: "memory");

            if (is_leader) {
                if (tid == 0) {
                    std::uint32_t r_fin = smem.cta_fast[0].finite_cnt;
                    std::uint32_t r_drop = smem.cta_fast[0].dropped_max_raw_ord;
                    std::uint32_t r_ovf = smem.cta_fast[0].overflow_flag;
                    LogSumExp r_lse = smem.cta_fast[0].lse;
                    std::uint32_t run = smem.cta_fast[0].cand_count;
                    smem.cta_eq_prefix[0] = 0u;
#pragma unroll
                    for (int k = 1; k < C; ++k) {
                        r_fin += smem.cta_fast[k].finite_cnt;
                        if (smem.cta_fast[k].dropped_max_raw_ord > r_drop) r_drop = smem.cta_fast[k].dropped_max_raw_ord;
                        r_ovf |= smem.cta_fast[k].overflow_flag;
                        if (need_lse) r_lse = merge_lse(r_lse, smem.cta_fast[k].lse);
                        smem.cta_eq_prefix[k] = run;
                        run += smem.cta_fast[k].cand_count;
                    }
                    cta_fin = r_fin;
                    cta_lse_nat = r_lse;
                    smem.dropped_max_raw_ord = r_drop;
                    smem.overflow_flag = (r_ovf & 1u);
                    smem.lse_overflow_flag = ((r_ovf >> 1) & 1u);
                    smem.cand_count = run;
                }
                __syncthreads();
                if ((smem.overflow_flag | smem.lse_overflow_flag) == 0u) {
                    const std::uint32_t total_cands = smem.cand_count;
                    if (total_cands > 0u && total_cands != smem.cta_fast[0].cand_count) {
                        std::uint64_t reg[4];
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const std::uint32_t pos = static_cast<std::uint32_t>(tid) + static_cast<std::uint32_t>(j * kThreads);
                            if (pos < total_cands) {
                                int owner = C - 1;
#pragma unroll
                                for (int k = 0; k < C - 1; ++k) {
                                    if (pos < smem.cta_eq_prefix[k + 1]) {
                                        owner = k;
                                        break;
                                    }
                                }
                                const std::uint32_t local_idx = pos - smem.cta_eq_prefix[owner];
                                reg[j] = smem.cand_keys[static_cast<std::uint32_t>(owner) * c_stride + local_idx];
                            }
                        }
                        __syncthreads();
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const std::uint32_t pos = static_cast<std::uint32_t>(tid) + static_cast<std::uint32_t>(j * kThreads);
                            if (pos < total_cands) smem.cand_keys[pos] = reg[j];
                        }
                        __syncthreads();
                        smem_sort_desc_dynamic(smem.cand_keys, total_cands);
                        if (tid == 0) {
                            if (total_cands > M && smem.cand_keys[M] != kEmptyKey) {
                                const std::uint32_t d = static_cast<std::uint32_t>(smem.cand_keys[M] >> 32);
                                if (d > smem.dropped_max_raw_ord) smem.dropped_max_raw_ord = d;
                            }
                            std::uint32_t cnt = min(total_cands, M);
                            while (cnt > 0u && smem.cand_keys[cnt - 1u] == kEmptyKey) --cnt;
                            smem.cand_count = cnt;
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

    // ---- Leader CTA: Exact temperature division on <= M survivors + 1-RTT Dynamic Bulk HX + SMEM resolution ----
    if (is_leader) {
        const bool pre_ovf = ((smem.overflow_flag | smem.lse_overflow_flag) != 0u);
        const std::uint32_t local_cnt_div = smem.cand_count;
        __syncthreads();
        if (local_ftok < 0 && !pre_ovf) {
            if (tid < static_cast<int>(local_cnt_div)) {
                const std::uint64_t raw_k = smem.cand_keys[tid];
                const float raw_f = unorder_score(static_cast<std::uint32_t>(raw_k >> 32));
                const std::uint32_t tok = key_token(raw_k);
                const float sc = __fdiv_rn(raw_f, temperature);
                if (!isfinite(sc)) {
                    atomicOr(&smem.lse_overflow_flag, 1u);
                    smem.cand_keys[tid] = kEmptyKey;
                } else {
                    smem.cand_keys[tid] = make_key(__float_as_uint(sc), tok);
                }
            }
        }
        __syncthreads();

        // Prepare rank metadata words (pack forced-token vote into unused peer_meta0 bits [31:10];
        // signal LSE overflow via negative sumexp (-1.0f) in peer_meta1 low 32 bits).
        std::uint64_t my_meta0 = 0ull, my_meta1 = 0ull, my_meta2 = 0ull;
        if (tid == 0) {
            std::uint32_t drop_sc_ord = 0u;
            std::uint32_t flags = 0u;
            if (local_ftok >= 0) {
                smem.cand_count = 0u;
                flags = 0x400u | (static_cast<std::uint32_t>(local_ftok) << 11);
            } else {
                if (smem.dropped_max_raw_ord != 0u) {
                    const float d_sc = __fdiv_rn(unorder_score(smem.dropped_max_raw_ord), temperature);
                    if (!isfinite(d_sc)) {
                        smem.lse_overflow_flag = 1u;
                    } else {
                        drop_sc_ord = ordered_score(__float_as_uint(d_sc));
                    }
                }
                if (smem.lse_overflow_flag != 0u) {
                    smem.overflow_flag = 1u;
                    cta_lse_nat.sumexp = -1.0f;
                }
                if (smem.overflow_flag != 0u) smem.cand_count = 0u;
                flags = (smem.cand_count & 0xffu) | (smem.overflow_flag ? 0x100u : 0u) |
                        (cta_fin > 0u ? 0x200u : 0u);
            }
            my_meta0 = (static_cast<std::uint64_t>(drop_sc_ord) << 32) | static_cast<std::uint64_t>(flags);
            my_meta1 = (static_cast<std::uint64_t>(__float_as_uint(cta_lse_nat.max)) << 32) |
                       static_cast<std::uint64_t>(__float_as_uint(cta_lse_nat.sumexp));
            my_meta2 = (static_cast<std::uint64_t>(__float_as_uint(local_lse_q.max)) << 32) |
                       static_cast<std::uint64_t>(__float_as_uint(local_lse_q.sumexp));
            smem.peer_meta0[Tp == 1 ? 0 : hx.rank] = my_meta0;
            smem.peer_meta1[Tp == 1 ? 0 : hx.rank] = my_meta1;
            smem.peer_meta2[Tp == 1 ? 0 : hx.rank] = my_meta2;
            smem.peer_sq_x[Tp == 1 ? 0 : hx.rank] = local_sq_x;
        }
        __syncthreads();

        if constexpr (Tp > 1) {
            const std::uint32_t use = hx.bulk_uses[cluster_id] + 1u;
            const std::uint32_t tag = use & ((1u << kExchangeTagBits) - 1u);
            const std::size_t phase_slot = (use & 1u) * static_cast<std::size_t>(hx.bulk_slot_capacity) + cluster_id;
            const std::size_t my_peer_off = (phase_slot * Tp + hx.rank) * kHeadExchangeBulkStrideWords;
            const std::uint32_t local_cnt = min(smem.cand_count, static_cast<std::uint32_t>(kFastTopKMax));

            const std::uint64_t my_cand_reg =
                (tid < static_cast<int>(local_cnt)) ? smem.cand_keys[tid] : kEmptyKey;

            if (tid < static_cast<int>(local_cnt) ||
                (tid >= kFastTopKMax && tid < static_cast<int>(kFastTopKMax + 3))) {
                std::uint64_t w = my_cand_reg;
                if (tid == kFastTopKMax) {
                    w = smem.peer_meta0[hx.rank];
                } else if (tid == kFastTopKMax + 1) {
                    w = smem.peer_meta1[hx.rank];
                } else if (tid == kFastTopKMax + 2) {
                    w = smem.peer_meta2[hx.rank];
                }
#pragma unroll
                for (int q = 0; q < Tp; ++q) {
                    if (q != hx.rank) {
                        auto* dst = hx.bulk_inbox[q] + my_peer_off + tid;
                        asm volatile("st.relaxed.sys.global.u64 [%0], %1;" ::"l"(dst), "l"(w) : "memory");
                    }
                }
            }
            __syncthreads();

            if (tid == 0) {
                const std::uint64_t flag_word =
                    (static_cast<std::uint64_t>(__float_as_uint(local_sq_x)) << 32) | static_cast<std::uint64_t>(tag);
#pragma unroll
                for (int q = 0; q < Tp; ++q) {
                    if (q != hx.rank) {
                        auto* fdst = hx.bulk_inbox[q] + my_peer_off + (kHeadExchangeBulkStrideWords - 1u);
                        asm volatile("st.release.sys.global.u64 [%0], %1;" ::"l"(fdst), "l"(flag_word) : "memory");
                    }
                }
                junction::xchg::SpinWatch watch;
                for (int q = 0; q < Tp; ++q) {
                    if (q == hx.rank) continue;
                    const std::size_t q_off = (phase_slot * Tp + q) * kHeadExchangeBulkStrideWords;
                    const auto* fsrc = hx.bulk_inbox[hx.rank] + q_off + (kHeadExchangeBulkStrideWords - 1u);
                    std::uint64_t seen;
                    for (;;) {
                        asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(seen) : "l"(fsrc) : "memory");
                        if (exchange_tag(seen) == tag) break;
                        watch.check(hx.arena, [&](bool timeout, unsigned long long now, unsigned long long elapsed) {
                            if (timeout) {
                                junction::xchg::wait_timeout(hx.arena, junction::kWaitHeadExchange, hx.rank, tag, q,
                                                             cluster_id, exchange_tag(seen), now, elapsed);
                            }
                        });
                    }
                    smem.peer_sq_x[q] = __uint_as_float(static_cast<std::uint32_t>(seen >> 32));
                    const auto* msrc = hx.bulk_inbox[hx.rank] + q_off + kFastTopKMax;
                    smem.peer_meta0[q] = ld_sys_u64(msrc + 0);
                    smem.peer_meta1[q] = ld_sys_u64(msrc + 1);
                    smem.peer_meta2[q] = ld_sys_u64(msrc + 2);
                }
                hx.bulk_uses[cluster_id] = use;

                const std::uint32_t forced0 = static_cast<std::uint32_t>(smem.peer_meta0[0]) >> 10;
                bool all_same_forced = true;
                bool any_cand_ovf = false;
                bool any_lse_ovf = false;
                bool any_fin = false;
                std::uint32_t run = 0u;
#pragma unroll
                for (int q = 0; q < Tp; ++q) {
                    const std::uint32_t fl = static_cast<std::uint32_t>(smem.peer_meta0[q]);
                    if ((fl >> 10) != forced0) all_same_forced = false;
                    if (fl & 0x100u) any_cand_ovf = true;
                    if (need_lse && __uint_as_float(static_cast<std::uint32_t>(smem.peer_meta1[q])) < 0.0f) {
                        any_lse_ovf = true;
                    }
                    if (fl & 0x200u) any_fin = true;
                    const std::uint32_t q_cnt = min(fl & 0xffu, static_cast<std::uint32_t>(kFastTopKMax));
                    smem.peer_prefix[q] = run;
                    run += q_cnt;
                }
                smem.peer_prefix[Tp] = run;
                if (!all_same_forced) {
                    smem.row_forced_tok = -1;
                    smem.fast_fallback = 1u;
                } else if (forced0 != 0u) {
                    smem.row_forced_tok = static_cast<TokenId>(forced0 >> 1);
                    smem.fast_fallback = 0u;
                } else if (!any_fin || any_lse_ovf) {
                    smem.fast_fallback = 1u;
                } else if (any_cand_ovf) {
                    if (do_fused_hist) {
                        LogSumExp g_lse_full = empty_lse();
#pragma unroll
                        for (int q = 0; q < Tp; ++q) {
                            const float lm = __uint_as_float(static_cast<std::uint32_t>(smem.peer_meta1[q] >> 32));
                            const float ls = __uint_as_float(static_cast<std::uint32_t>(smem.peer_meta1[q]));
                            g_lse_full = merge_lse(g_lse_full, {lm, ls});
                        }
                        const float z_full =
                            (g_lse_full.sumexp > 0.0f) ? (g_lse_full.sumexp * expf(g_lse_full.max - g_s_max)) : 0.0f;
                        if (isfinite(z_full) && z_full > 0.0f) {
                            smem.fast_s_max = g_s_max;
                            smem.fast_z_final = z_full;
                            smem.fast_fallback = 3u;
                        } else {
                            smem.fast_fallback = 1u;
                        }
                    } else {
                        smem.fast_fallback = 1u;
                    }
                }
            }
            __syncthreads();

            if (smem.fast_fallback == 0u && smem.row_forced_tok < 0) {
                if (tid < static_cast<int>(local_cnt)) {
                    smem.cand_keys[smem.peer_prefix[hx.rank] + tid] = my_cand_reg;
                }
#pragma unroll
                for (int q = 0; q < Tp; ++q) {
                    if (q != hx.rank) {
                        const std::uint32_t q_off_smem = smem.peer_prefix[q];
                        const std::uint32_t q_cnt = smem.peer_prefix[q + 1] - q_off_smem;
                        if (tid < static_cast<int>(q_cnt)) {
                            const std::size_t q_off = (phase_slot * Tp + q) * kHeadExchangeBulkStrideWords;
                            smem.cand_keys[q_off_smem + tid] = ld_sys_u64(hx.bulk_inbox[hx.rank] + q_off + tid);
                        }
                    }
                }
                __syncthreads();
            }
        } else {
            if (tid == 0) {
                const std::uint32_t fl = static_cast<std::uint32_t>(smem.peer_meta0[0]);
                const std::uint32_t forced0 = fl >> 10;
                const bool any_cand_ovf = (fl & 0x100u) != 0u;
                const bool any_lse_ovf =
                    need_lse && (__uint_as_float(static_cast<std::uint32_t>(smem.peer_meta1[0])) < 0.0f);
                const bool any_fin = (fl & 0x200u) != 0u;
                smem.peer_prefix[0] = 0u;
                smem.peer_prefix[1] = min(fl & 0xffu, static_cast<std::uint32_t>(kFastTopKMax));
                if (forced0 != 0u) {
                    smem.row_forced_tok = static_cast<TokenId>(forced0 >> 1);
                } else if (!any_fin || any_lse_ovf) {
                    smem.fast_fallback = 1u;
                } else if (any_cand_ovf) {
                    if (do_fused_hist) {
                        const float lm = __uint_as_float(static_cast<std::uint32_t>(smem.peer_meta1[0] >> 32));
                        const float ls = __uint_as_float(static_cast<std::uint32_t>(smem.peer_meta1[0]));
                        const float z_full = (ls > 0.0f) ? (ls * expf(lm - g_s_max)) : 0.0f;
                        if (isfinite(z_full) && z_full > 0.0f) {
                            smem.fast_s_max = g_s_max;
                            smem.fast_z_final = z_full;
                            smem.fast_fallback = 3u;
                        } else {
                            smem.fast_fallback = 1u;
                        }
                    } else {
                        smem.fast_fallback = 1u;
                    }
                }
            }
            __syncthreads();
        }

        const bool run_resolve =
            (smem.fast_fallback == 0u && smem.fast_all_nonfinite == 0u && smem.row_forced_tok < 0);
        const std::uint32_t global_cands = smem.peer_prefix[Tp];
        __syncthreads();
        if (run_resolve) {
            // Dynamic global exact sort of ONLY the actual global_cands candidates (<= 32 -> 1-warp register sort!).
            smem_sort_desc_dynamic(smem.cand_keys, global_cands);

            // Parallel expf() over top <= kFastTopKMax candidates (eliminates 128 serial expf on thread 0!).
            const std::uint32_t par_lim = min(global_cands, static_cast<std::uint32_t>(kFastTopKMax));
            if (par_lim > 0u) {
                const std::uint64_t top_k0 = smem.cand_keys[0];
                if (top_k0 != kEmptyKey && tid < static_cast<int>(par_lim)) {
                    const float s_max_p = unorder_score(static_cast<std::uint32_t>(top_k0 >> 32));
                    const std::uint64_t ki = smem.cand_keys[tid];
                    smem.cand_w[tid] = (ki != kEmptyKey)
                        ? expf(unorder_score(static_cast<std::uint32_t>(ki >> 32)) - s_max_p)
                        : 0.0f;
                }
            }
            __syncthreads();

            if (tid == 0) {
                std::uint32_t g_drop_ord = 0u;
                LogSumExp g_lse_full = empty_lse();
#pragma unroll
                for (int q = 0; q < Tp; ++q) {
                    const std::uint32_t dr = static_cast<std::uint32_t>(smem.peer_meta0[q] >> 32);
                    if (dr > g_drop_ord) g_drop_ord = dr;
                    if (need_lse) {
                        const float lm = __uint_as_float(static_cast<std::uint32_t>(smem.peer_meta1[q] >> 32));
                        const float ls = __uint_as_float(static_cast<std::uint32_t>(smem.peer_meta1[q]));
                        g_lse_full = merge_lse(g_lse_full, {lm, ls});
                    }
                }
                int total_valid = 0;
                const int max_valid = static_cast<int>(global_cands);
                while (total_valid < max_valid && smem.cand_keys[total_valid] != kEmptyKey) ++total_valid;

                if (total_valid == 0) {
                    smem.fast_all_nonfinite = 1u;
                    smem.fast_fallback = 1u;
                } else {
                    const float s_max = unorder_score(static_cast<std::uint32_t>(smem.cand_keys[0] >> 32));
                    const bool large_score_shift =
                        !isfinite(s_max) || fabsf(s_max) > kUnshiftedScoreLimit ||
                        (need_lse && g_lse_full.sumexp > 0.0f &&
                         (!isfinite(g_lse_full.max) || fabsf(g_lse_full.max) > kUnshiftedScoreLimit));
                    bool fallback = large_score_shift;
                    bool can_reuse_p1 = false;
                    float z_full_saved = 0.0f;
                    int n_kept = 0;
                    float z_final = 0.0f;

                    if (fallback) {
                        // Force full shifted recomputation; never reuse unshifted LSE or scores.
                    } else if (use_top_k) {
                        const int K = min(static_cast<int>(M), total_valid);
                        const std::uint32_t cutoff_ord = static_cast<std::uint32_t>(smem.cand_keys[K - 1] >> 32);
                        if (g_drop_ord >= cutoff_ord) {
                            fallback = true;
                        } else {
                            int n_tk = K;
                            while (n_tk < total_valid &&
                                   static_cast<std::uint32_t>(smem.cand_keys[n_tk] >> 32) == cutoff_ord) {
                                ++n_tk;
                            }
                            if (n_tk > kFastTopKMax) {
                                fallback = true;
                            } else {
                                float z_act = 0.0f;
                                int n_mp = 0;
                                for (int i = 0; i < n_tk; ++i) {
                                    const float wi = smem.cand_w[i];
                                    if (use_min_p && i > 0 && wi < min_p_raw) break;
                                    z_act += wi;
                                    n_mp = i + 1;
                                }
                                if (use_top_p && n_mp > 1) {
                                    const float tgt = top_p_raw * z_act;
                                    float cum = 0.0f;
                                    for (int i = 0; i < n_mp; ++i) {
                                        if (i > 0 && cum > tgt) break;
                                        cum += smem.cand_w[i];
                                        n_kept = i + 1;
                                    }
                                    z_final = cum;
                                } else {
                                    n_kept = n_mp;
                                    z_final = z_act;
                                }
                            }
                        }
                    } else {
                        // top_k == 0, use_top_p || use_min_p
                        const float z_full =
                            (g_lse_full.sumexp > 0.0f) ? (g_lse_full.sumexp * expf(g_lse_full.max - s_max)) : 0.0f;
                        if (use_min_p) {
                            if (g_drop_ord != 0u && expf(unorder_score(g_drop_ord) - s_max) >= min_p_raw) {
                                fallback = true;
                            } else {
                                float z_act = 0.0f;
                                int n_mp = 0;
                                for (int i = 0; i < total_valid; ++i) {
                                    if (i >= kFastTopKMax) {
                                        fallback = true;
                                        break;
                                    }
                                    const float wi = smem.cand_w[i];
                                    if (i > 0 && wi < min_p_raw) break;
                                    z_act += wi;
                                    n_mp = i + 1;
                                }
                                if (!fallback) {
                                    if (use_top_p && n_mp > 1) {
                                        const float tgt = top_p_raw * z_act;
                                        float cum = 0.0f;
                                        for (int i = 0; i < n_mp; ++i) {
                                            if (i > 0 && cum > tgt) break;
                                            cum += smem.cand_w[i];
                                            n_kept = i + 1;
                                        }
                                        z_final = cum;
                                    } else {
                                        n_kept = n_mp;
                                        z_final = z_act;
                                    }
                                }
                            }
                        } else {
                            // top_p only (no top_k, no min_p)
                            if (!isfinite(z_full) || z_full <= 0.0f) {
                                fallback = true;
                            } else {
                                z_full_saved = z_full;
                                const float tgt = top_p_raw * z_full;
                                float cum = 0.0f;
                                bool closed = false;
                                for (int i = 0; i < total_valid; ++i) {
                                    const std::uint32_t oi = static_cast<std::uint32_t>(smem.cand_keys[i] >> 32);
                                    if (g_drop_ord != 0u && oi <= g_drop_ord) {
                                        fallback = true;
                                        break;
                                    }
                                    if (i >= kFastTopKMax) {
                                        fallback = true;
                                        break;
                                    }
                                    const float wi = smem.cand_w[i];
                                    cum += wi;
                                    n_kept = i + 1;
                                    if (cum > tgt) {
                                        closed = true;
                                        break;
                                    }
                                }
                                if (!fallback && !closed) {
                                    if (g_drop_ord != 0u) fallback = true;
                                }
                                if (fallback) can_reuse_p1 = true;
                                z_final = cum;
                            }
                        }
                    }

                    if (fallback || !isfinite(z_final) || z_final <= 0.0f || n_kept <= 0) {
                        if (can_reuse_p1 && isfinite(s_max) && isfinite(z_full_saved) && z_full_saved > 0.0f) {
                            smem.fast_s_max = s_max;
                            smem.fast_z_final = z_full_saved;
                            smem.fast_fallback = (do_fused_hist && s_max == g_s_max) ? 3u : 2u;
                        } else {
                            smem.fast_fallback = 1u;
                        }
                    } else {
                        smem.fast_n_kept = static_cast<std::uint32_t>(n_kept);
                        smem.fast_s_max = s_max;
                        smem.fast_z_final = z_final;
                        // Compute exact p_j(x) and q_j(x) directly in SMEM (ZERO extra NVLink!).
                        if (is_draft_row) {
                            float px = 0.0f;
                            const float inv_z = __fdiv_rn(1.0f, z_final);
                            for (int i = 0; i < n_kept; ++i) {
                                if (static_cast<TokenId>(key_token(smem.cand_keys[i])) == draft_x) {
                                    px = __fmul_rn(smem.cand_w[i], inv_z);
                                    break;
                                }
                            }
                            smem.fast_px = px;
                            if (has_draft_q) {
                                LogSumExp g_lse_q = empty_lse();
#pragma unroll
                                for (int q = 0; q < Tp; ++q) {
                                    const float qm = __uint_as_float(static_cast<std::uint32_t>(smem.peer_meta2[q] >> 32));
                                    const float qs = __uint_as_float(static_cast<std::uint32_t>(smem.peer_meta2[q]));
                                    g_lse_q = merge_lse(g_lse_q, {qm, qs});
                                }
                                const float s_q_x =
                                    (draft_owner >= 0 && draft_owner < Tp) ? smem.peer_sq_x[draft_owner] : -CUDART_INF_F;
                                if (q_stats_needs_rescan(g_lse_q, s_q_x)) {
                                    smem.fast_fallback = 1u;
                                } else {
                                    smem.v_lse_q = g_lse_q;
                                    smem.fast_qx = prob_from_lse(s_q_x, g_lse_q);
                                }
                            } else {
                                smem.v_lse_q = empty_lse();
                                smem.fast_qx = 1.0f;
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if constexpr (C > 1) {
        cluster.sync();
        asm volatile("" ::: "memory");
        const std::uint8_t fb = cluster_read_from_leader<C>(cluster, is_leader, &smem.fast_fallback);
        if (!is_leader && tid == 0) smem.fast_fallback = fb;
        __syncthreads();
        cluster.sync();
        if (fb == 3u) {
            if (!is_leader && tid < 128 && smem.fast_hist_cnt[tid] != 0u) {
                atomicAdd(&cluster.map_shared_rank(smem.fast_hist_sum, 0)[tid], smem.fast_hist_sum[tid]);
                atomicAdd(&cluster.map_shared_rank(smem.fast_hist_cnt, 0)[tid], smem.fast_hist_cnt[tid]);
            }
            __syncthreads();
            cluster.sync();
            asm volatile("" ::: "memory");
        }
        return fb == 0u;
    }
    return smem.fast_fallback == 0u;
}

__device__ __forceinline__ LogSumExp fast_merge_lse_finite(LogSumExp acc, float s) {
    if (acc.sumexp == 0.0f) return {s, 1.0f};
    if (s == acc.max) return {acc.max, __fadd_rn(acc.sumexp, 1.0f)};
    if (s > acc.max) {
        const float diff = acc.max - s;
        const float scaled = (diff >= -88.0f) ? __fmul_rn(acc.sumexp, expf(diff)) : 0.0f;
        return {s, __fadd_rn(scaled, 1.0f)};
    }
    const float diff = s - acc.max;
    if (diff < -25.0f) return acc;  // expf(-25) = 1.4e-11 << FP32 ULP when acc.sumexp >= 1.0
    return {acc.max, __fadd_rn(acc.sumexp, expf(diff))};
}

// Distributed exact support discovery for a single row across C cluster CTAs and Tp HX ranks.
// All CTAs and all Tp ranks execute identical control flow -> 100% HX lockstep safe.
// Kept __noinline__ so hot single-pass fast kernels maintain high SM occupancy (<= 128 regs).
template <int C, int Tp>
__device__ __noinline__ SupportInfo find_filtered_support(
    cg::cluster_group& cluster, FilteredSharedMem<C>& smem,
    const HeadExchangeView& hx, std::uint32_t hx_row,
    const float4* row_f4, int vec_begin, int vec_end, std::int32_t vocab_begin,
    int shard_width,
    float temperature, std::int32_t top_k_raw, float top_p_raw, float min_p_raw,
    const RowMaskCtx& mask,
    std::uint32_t cluster_id = 0xffffffffu, bool reuse_fast_p1 = false,
    bool precomputed_hist0 = false) {
    const int c_rank = static_cast<int>(cluster.block_rank());
    const bool is_leader = (c_rank == 0);
    const bool use_top_k = (top_k_raw > 0);
    const bool use_min_p = (min_p_raw > 0.0f && min_p_raw < 1.0f);
    const bool use_top_p = (top_p_raw > 0.0f && top_p_raw < 1.0f);
    const bool can_hist_bulk =
        (cluster_id != 0xffffffffu) &&
        ((Tp == 1) || (hx.bulk_inbox[0] != nullptr && cluster_id < hx.bulk_slot_capacity));
    const bool skip_p1 = reuse_fast_p1 && can_hist_bulk && use_top_p && !use_top_k && !use_min_p;
    const bool use_precomp_hist0 = precomputed_hist0 && skip_p1;
    if (threadIdx.x == 0) {
        smem.local_compacted = 0u;
        smem.cand_count = 0u;
        smem.compact_lo = 0u;
    }

    if (skip_p1) {
        if (is_leader && threadIdx.x == 0) {
            SupportInfo sup{};
            sup.s_max = smem.fast_s_max;
            sup.z_final = smem.fast_z_final;
            sup.cutoff_ord = 0u;
            smem.sup = sup;
            const std::uint32_t g_max_ord = ordered_score(__float_as_uint(sup.s_max));
            smem.bcast.lo = 0ull;
            smem.bcast.hi = static_cast<std::uint64_t>(g_max_ord) + 1ull;
            smem.bcast.c_lo = static_cast<std::uint32_t>(shard_width) * static_cast<std::uint32_t>(Tp);
            smem.bcast.c_hi = 0u;
            smem.bcast.s_lo = sup.z_final;
            smem.bcast.s_hi = 0.0f;
            smem.bcast.done = 0;
        }
        __syncthreads();
        if constexpr (C > 1) cluster.sync();
        asm volatile("" ::: "memory");
    } else {
        // ---- Pass 1: local max_ord, finite_cnt, and full-row base-2 LSE (no min_ord HX round needed!) ----
        std::uint32_t my_max_ord = 0u;
        std::uint32_t my_raw_max_ord = 0u;
        std::uint32_t my_finite_cnt = 0u;
        LogSumExp my_lse2 = empty_lse();
        bool my_lse2_ovf = false;
        bool my_scale_ovf = false;
        const float inv_t_log2e = __fmul_rn(__fdiv_rn(1.0f, temperature), kLog2e);
        const bool do_p1_lse = (!use_top_k && !use_min_p);

        for (int base = vec_begin; base < vec_end; base += kThreads * kUnroll) {
            float4 v[kUnroll];
#pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                const int vec = base + u * kThreads + static_cast<int>(threadIdx.x);
                if (vec < vec_end) v[u] = load_logits_masked(row_f4, vec, vocab_begin, mask);
            }
#pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                const int vec = base + u * kThreads + static_cast<int>(threadIdx.x);
                if (vec < vec_end) {
                    const float vals[4] = {v[u].x, v[u].y, v[u].z, v[u].w};
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        if (isfinite(vals[i])) {
                            const std::uint32_t raw_ord = ordered_score(__float_as_uint(vals[i]));
                            my_raw_max_ord = max(my_raw_max_ord, raw_ord);
                            my_finite_cnt += 1u;
                            const float s = __fdiv_rn(vals[i], temperature);
                            if (isfinite(s)) {
                                const std::uint32_t ord = ordered_score(__float_as_uint(s));
                                my_max_ord = max(my_max_ord, ord);
                                if (do_p1_lse) {
                                    const float s2 = __fmul_rn(vals[i], inv_t_log2e);
                                    if (isfinite(s2)) {
                                        my_lse2 = fast_merge_lse_base2_finite(my_lse2, s2);
                                    } else {
                                        my_lse2_ovf = true;
                                    }
                                }
                            } else {
                                my_scale_ovf = true;
                                my_lse2_ovf = true;
                            }
                        }
                    }
                }
            }
        }
        if (do_p1_lse && isfinite(my_lse2.max)) my_lse2.max = __fmul_rn(my_lse2.max, kLn2);
        if (my_scale_ovf) my_max_ord = ordered_score(0x7f800000u);

        // CTA reduce Pass 1 stats.
        my_max_ord = warp_max_u32(my_max_ord);
        my_raw_max_ord = warp_max_u32(my_raw_max_ord);
        std::uint32_t my_ovf = __any_sync(0xffffffffu, my_lse2_ovf) ? 1u : 0u;
        my_finite_cnt = warp_sum_u32(my_finite_cnt);
        if (do_p1_lse) my_lse2 = warp_merge_lse(my_lse2);
        const int warp = static_cast<int>(threadIdx.x) >> 5;
        if ((threadIdx.x & 31) == 0) {
            smem.warp_u32[warp * 4 + 0] = my_max_ord;
            smem.warp_u32[warp * 4 + 1] = my_ovf;
            smem.warp_u32[warp * 4 + 2] = my_finite_cnt;
            smem.warp_u32[warp * 4 + 3] = my_raw_max_ord;
            smem.warp_lse[warp] = my_lse2;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            for (int w = 1; w < kWarps; ++w) {
                my_max_ord = max(my_max_ord, smem.warp_u32[w * 4 + 0]);
                my_ovf |= smem.warp_u32[w * 4 + 1];
                my_finite_cnt += smem.warp_u32[w * 4 + 2];
                my_raw_max_ord = max(my_raw_max_ord, smem.warp_u32[w * 4 + 3]);
                if (do_p1_lse) my_lse2 = merge_lse(my_lse2, smem.warp_lse[w]);
            }
            Pass1Stats st{my_max_ord, my_ovf, my_finite_cnt, my_raw_max_ord, my_lse2};
            cluster_write_leader_slot<C>(cluster, c_rank, smem.cta_p1, st);
        }
        __syncthreads();
        if constexpr (C > 1) cluster.sync();
        asm volatile("" ::: "memory");

        if (is_leader && threadIdx.x == 0) {
            Pass1Stats r = smem.cta_p1[0];
#pragma unroll
            for (int k = 1; k < C; ++k) {
                r.max_ord = max(r.max_ord, smem.cta_p1[k].max_ord);
                r.min_ord |= smem.cta_p1[k].min_ord;
                r.finite_cnt += smem.cta_p1[k].finite_cnt;
                r.raw_max_ord = max(r.raw_max_ord, smem.cta_p1[k].raw_max_ord);
                if (do_p1_lse) r.lse = merge_lse(r.lse, smem.cta_p1[k].lse);
            }

            // Exchange (max_ord, finite_cnt) across Tp ranks in 1 HX round.
            float max_f_arr[Tp];
            std::uint32_t cnt_arr[Tp];
            exchange_float_u17_allgather<Tp>(hx, hx_row, __uint_as_float(r.max_ord), r.finite_cnt, max_f_arr, cnt_arr);

            std::uint32_t g_max_ord = 0u;
            std::uint32_t g_finite_cnt = 0u;
#pragma unroll
            for (int q = 0; q < Tp; ++q) {
                if (cnt_arr[q] > 0u) g_max_ord = max(g_max_ord, __float_as_uint(max_f_arr[q]));
                g_finite_cnt += cnt_arr[q];
            }

            SupportInfo sup{};
            sup.use_min_p = use_min_p ? 1u : 0u;
            sup.min_p = min_p_raw;

            if (g_finite_cnt == 0u) {
                sup.all_nonfinite = 1u;
                smem.sup = sup;
                smem.bcast.done = 1;
            } else {
                const float g_s_max_cand = unorder_score(g_max_ord);
                if (g_max_ord == ordered_score(0x7f800000u) || !isfinite(g_s_max_cand) ||
                    fabsf(g_s_max_cand) > kUnshiftedScoreLimit) {
                    // Large or overflowing scaled score; shift by cross-shard finite max raw logit before / temp.
                    float raw_f_arr[Tp];
                    std::uint32_t raw_cnt_arr[Tp];
                    exchange_float_u17_allgather<Tp>(
                        hx, hx_row, __uint_as_float(r.raw_max_ord), r.finite_cnt, raw_f_arr, raw_cnt_arr);
                    std::uint32_t g_raw_max_ord = 0u;
#pragma unroll
                    for (int q = 0; q < Tp; ++q) {
                        if (raw_cnt_arr[q] > 0u) g_raw_max_ord = max(g_raw_max_ord, __float_as_uint(raw_f_arr[q]));
                    }
                    sup.has_shift = 1u;
                    sup.raw_shift = unorder_score(g_raw_max_ord);
                    sup.s_max = 0.0f;
                    g_max_ord = ordered_score(__float_as_uint(0.0f));
                    sup.z_final = -1.0f;
                } else {
                    sup.s_max = unorder_score(g_max_ord);
                    if (do_p1_lse) {
                        const float local_z =
                            (r.min_ord != 0u)
                                ? -1.0f
                                : ((r.finite_cnt > 0u) ? (r.lse.sumexp * expf(r.lse.max - sup.s_max)) : 0.0f);
                        float z_arr[Tp];
                        exchange_float_allgather<Tp>(hx, hx_row, local_z, z_arr);
                        bool any_ovf = false;
                        float gz = 0.0f;
#pragma unroll
                        for (int q = 0; q < Tp; ++q) {
                            if (z_arr[q] < 0.0f) any_ovf = true;
                            else gz += z_arr[q];
                        }
                        sup.z_final = any_ovf ? -1.0f : gz;
                    }
                }
                sup.cutoff_ord = 0u;
                smem.sup = sup;
                smem.bcast.lo = 0ull;
                smem.bcast.hi = static_cast<std::uint64_t>(g_max_ord) + 1ull;
                smem.bcast.c_lo = g_finite_cnt;
                smem.bcast.c_hi = 0u;
                smem.bcast.s_lo = sup.z_final;
                smem.bcast.s_hi = 0.0f;
                smem.bcast.done = 0;
            }
        }
        __syncthreads();
        if constexpr (C > 1) cluster.sync();
        asm volatile("" ::: "memory");
    }

    SupportInfo sup = cluster_read_from_leader<C>(cluster, is_leader, &smem.sup);
    SearchBroadcast bcast = cluster_read_from_leader<C>(cluster, is_leader, &smem.bcast);
    __syncthreads();
    if constexpr (C > 1) cluster.sync();

    if (sup.all_nonfinite) return sup;

    // ---- Stage 1: Distributed 4-way Top-K threshold search ----
    if (use_top_k && static_cast<std::uint32_t>(top_k_raw) < bcast.c_lo) {
        const std::uint32_t K = static_cast<std::uint32_t>(top_k_raw);
        bool compacted = false;
        std::uint64_t snap_lo = 0ull, snap_hi = 0ull;

        for (int iter = 0; iter < 20; ++iter) {
            if (bcast.lo + 1ull >= bcast.hi || bcast.c_lo == K) break;

            // Choose 3 strictly ordered pivots u0 < u1 < u2 inside (lo, hi).
            std::uint64_t u0, u1, u2;
            const std::uint64_t span = bcast.hi - bcast.lo;
            if (iter == 0 && span > 16ull) {
                // Smart initial bracket near s_max (usually converges on iter 0).
                const std::uint64_t p0 = static_cast<std::uint64_t>(ordered_score(__float_as_uint(sup.s_max - 15.0f)));
                const std::uint64_t p1 = static_cast<std::uint64_t>(ordered_score(__float_as_uint(sup.s_max - 5.0f)));
                const std::uint64_t p2 = static_cast<std::uint64_t>(ordered_score(__float_as_uint(sup.s_max - 1.5f)));
                u0 = (p0 > bcast.lo && p0 < bcast.hi) ? p0 : (bcast.lo + (span >> 2));
                u1 = (p1 > u0 && p1 < bcast.hi) ? p1 : (bcast.lo + (span >> 1));
                u2 = (p2 > u1 && p2 < bcast.hi) ? p2 : (bcast.lo + ((span * 3ull) >> 2));
                if (u0 <= bcast.lo) u0 = bcast.lo + 1ull;
                if (u1 <= u0) u1 = min(bcast.hi - 1ull, u0 + 1ull);
                if (u2 <= u1) u2 = min(bcast.hi - 1ull, u1 + 1ull);
            } else if (span >= 4ull) {
                u0 = bcast.lo + (span >> 2);
                u1 = bcast.lo + (span >> 1);
                u2 = bcast.lo + ((span * 3ull) >> 2);
            } else {
                u0 = bcast.lo + 1ull;
                u1 = min(bcast.hi - 1ull, bcast.lo + 2ull);
                u2 = bcast.hi - 1ull;
            }

            std::uint32_t lc0 = 0u, lc1 = 0u, lc2 = 0u;
            if (compacted) {
                const std::uint32_t n_c = smem.cand_count;
                for (std::uint32_t idx = threadIdx.x; idx < n_c; idx += kThreads) {
                    const std::uint64_t ord = static_cast<std::uint64_t>(smem.cand_ord[idx]);
                    if (ord >= u0) {
                        lc0 += 1u;
                        if (ord >= u1) {
                            lc1 += 1u;
                            if (ord >= u2) lc2 += 1u;
                        }
                    }
                }
                if (threadIdx.x == 0) {
                    lc0 += smem.above_count;
                    lc1 += smem.above_count;
                    lc2 += smem.above_count;
                }
            } else {
                // Check if global window count is small enough that this CTA's local window fits in smem.
                const bool try_compact = (iter >= 1 && (bcast.c_lo - bcast.c_hi) <= kMaxCompactCands);
                if (try_compact && threadIdx.x == 0) {
                    smem.cand_count = 0u;
                    smem.above_count = 0u;
                }
                if (try_compact) __syncthreads();

                std::uint32_t my_above = 0u;
                bool local_ovf = false;
                for (int base = vec_begin; base < vec_end; base += kThreads * kUnroll) {
                    float4 v[kUnroll];
#pragma unroll
                    for (int u = 0; u < kUnroll; ++u) {
                        const int vec = base + u * kThreads + static_cast<int>(threadIdx.x);
                        if (vec < vec_end) v[u] = load_logits_masked(row_f4, vec, vocab_begin, mask);
                    }
#pragma unroll
                    for (int u = 0; u < kUnroll; ++u) {
                        const int vec = base + u * kThreads + static_cast<int>(threadIdx.x);
                        if (vec < vec_end) {
                            const float vals[4] = {v[u].x, v[u].y, v[u].z, v[u].w};
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                const float s = scaled_logit_shifted(vals[i], sup.has_shift != 0u, sup.raw_shift, temperature);
                                if (isfinite(s)) {
                                    const std::uint32_t ord32 = ordered_score(__float_as_uint(s));
                                    const std::uint64_t ord = static_cast<std::uint64_t>(ord32);
                                    if (ord >= u0) {
                                        lc0 += 1u;
                                        if (ord >= u1) {
                                            lc1 += 1u;
                                            if (ord >= u2) lc2 += 1u;
                                        }
                                    }
                                    if (try_compact) {
                                        if (ord >= bcast.hi) {
                                            my_above += 1u;
                                        } else if (ord >= bcast.lo && !local_ovf) {
                                            const std::uint32_t pos = atomicAdd(&smem.cand_count, 1u);
                                            if (pos < kMaxCompactCands) smem.cand_ord[pos] = ord32;
                                            else local_ovf = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if (try_compact) {
                    my_above = warp_sum_u32(my_above);
                    if ((threadIdx.x & 31) == 0) atomicAdd(&smem.above_count, my_above);
                    __syncthreads();
                    if (smem.cand_count <= kMaxCompactCands) {
                        compacted = true;
                        snap_lo = bcast.lo;
                        snap_hi = bcast.hi;
                    }
                }
            }

            std::uint32_t cta_c0 = 0u, cta_c1 = 0u, cta_c2 = 0u;
            cta_sum_3u32<kThreads>(lc0, lc1, lc2, smem.warp_u32, cta_c0, cta_c1, cta_c2);
            if (threadIdx.x == 0) {
                U32Triple tr{{cta_c0, cta_c1, cta_c2}};
                cluster_write_leader_slot<C>(cluster, c_rank, smem.cta_u3, tr);
            }
            __syncthreads();
            if constexpr (C > 1) cluster.sync();
            asm volatile("" ::: "memory");

            if (is_leader && threadIdx.x == 0) {
                std::uint32_t r0 = smem.cta_u3[0].v[0];
                std::uint32_t r1 = smem.cta_u3[0].v[1];
                std::uint32_t r2 = smem.cta_u3[0].v[2];
#pragma unroll
                for (int k = 1; k < C; ++k) {
                    r0 += smem.cta_u3[k].v[0];
                    r1 += smem.cta_u3[k].v[1];
                    r2 += smem.cta_u3[k].v[2];
                }
                std::uint32_t g0 = 0u, g1 = 0u, g2 = 0u;
                exchange_3counts_sum<Tp>(hx, hx_row, r0, r1, r2, g0, g1, g2, shard_width >= 65536);

                SearchBroadcast nb = bcast;
                if (g2 >= K) {
                    nb.lo = u2;
                    nb.c_lo = g2;
                } else if (g1 >= K) {
                    nb.lo = u1;
                    nb.c_lo = g1;
                    nb.hi = u2;
                    nb.c_hi = g2;
                } else if (g0 >= K) {
                    nb.lo = u0;
                    nb.c_lo = g0;
                    nb.hi = u1;
                    nb.c_hi = g1;
                } else {
                    nb.hi = u0;
                    nb.c_hi = g0;
                }
                smem.bcast = nb;
            }
            __syncthreads();
            if constexpr (C > 1) cluster.sync();
            asm volatile("" ::: "memory");
            bcast = cluster_read_from_leader<C>(cluster, is_leader, &smem.bcast);
            __syncthreads();
            if constexpr (C > 1) cluster.sync();
            (void)snap_lo;
            (void)snap_hi;
        }
        sup.cutoff_ord = static_cast<std::uint32_t>(bcast.lo);
    }

    // ---- Stage 2: Recompute exact active (Z_active, cnt_active) after top_k / min_p or base-2 LSE overflow ----
    if (use_top_k || use_min_p || !isfinite(sup.z_final) || sup.z_final <= 0.0f) {
        if (threadIdx.x == 0) {
            smem.cand_count = 0u;
            smem.above_count = 0u;
            smem.above_sum = 0.0f;
            smem.compact_lo = sup.cutoff_ord;
            smem.local_compacted = 0u;
        }
        __syncthreads();
        float my_z = 0.0f;
        std::uint32_t my_cnt = 0u;
        bool local_ovf = false;
        for (int base = vec_begin; base < vec_end; base += kThreads * kUnroll) {
            float4 v[kUnroll];
#pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                const int vec = base + u * kThreads + static_cast<int>(threadIdx.x);
                if (vec < vec_end) v[u] = load_logits_masked(row_f4, vec, vocab_begin, mask);
            }
#pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                const int vec = base + u * kThreads + static_cast<int>(threadIdx.x);
                if (vec < vec_end) {
                    const std::uint32_t id0 = static_cast<std::uint32_t>(vocab_begin + 4 * vec);
                    const float vals[4] = {v[u].x, v[u].y, v[u].z, v[u].w};
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float s = scaled_logit_shifted(vals[i], sup.has_shift != 0u, sup.raw_shift, temperature);
                        if (isfinite(s)) {
                            const std::uint32_t ord = ordered_score(__float_as_uint(s));
                            if (ord >= sup.cutoff_ord) {
                                const float w = expf(s - sup.s_max);
                                if (!use_min_p || w >= min_p_raw) {
                                    my_z += w;
                                    my_cnt += 1u;
                                    if (!local_ovf) {
                                        const std::uint32_t pos = atomicAdd(&smem.cand_count, 1u);
                                        if (pos < kMaxCompactCands) {
                                            smem.cand_ord[pos] = ord;
                                            smem.cand_w[pos] = w;
                                            smem.cand_id[pos] = id0 + i;
                                        } else {
                                            local_ovf = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
        if (threadIdx.x == 0 && smem.cand_count <= kMaxCompactCands) {
            smem.local_compacted = 1u;
        }
        float cta_z = 0.0f;
        std::uint32_t cta_cnt = 0u;
        cta_sum_f32_u32<kThreads>(my_z, my_cnt, smem.warp_f32, smem.warp_u32, cta_z, cta_cnt);
        if (threadIdx.x == 0) {
            F32U32Pair pr{cta_z, cta_cnt};
            cluster_write_leader_slot<C>(cluster, c_rank, smem.cta_fu, pr);
        }
        __syncthreads();
        if constexpr (C > 1) cluster.sync();
        asm volatile("" ::: "memory");

        if (is_leader && threadIdx.x == 0) {
            float rz = smem.cta_fu[0].f;
            std::uint32_t rc = smem.cta_fu[0].u;
#pragma unroll
            for (int k = 1; k < C; ++k) {
                rz += smem.cta_fu[k].f;
                rc += smem.cta_fu[k].u;
            }
            float z_arr[Tp];
            std::uint32_t c_arr[Tp];
            exchange_float_u17_allgather<Tp>(hx, hx_row, rz, rc, z_arr, c_arr);
            float gz = 0.0f;
            std::uint32_t gc = 0u;
#pragma unroll
            for (int q = 0; q < Tp; ++q) {
                gz += z_arr[q];
                gc += c_arr[q];
            }
            if (gc == 0u || !isfinite(gz) || gz <= 0.0f) {
                sup.all_nonfinite = 1u;
            }
            sup.z_final = gz;
            smem.sup = sup;
            smem.bcast.lo = static_cast<std::uint64_t>(sup.cutoff_ord);
            smem.bcast.hi = static_cast<std::uint64_t>(ordered_score(__float_as_uint(sup.s_max))) + 1ull;
            smem.bcast.c_lo = gc;
            smem.bcast.c_hi = 0u;
            smem.bcast.s_lo = gz;
            smem.bcast.s_hi = 0.0f;
        }
        __syncthreads();
        if constexpr (C > 1) cluster.sync();
        asm volatile("" ::: "memory");
        sup = cluster_read_from_leader<C>(cluster, is_leader, &smem.sup);
        bcast = cluster_read_from_leader<C>(cluster, is_leader, &smem.bcast);
        __syncthreads();
        if constexpr (C > 1) cluster.sync();
        if (sup.all_nonfinite) return sup;
    }

    // ---- Stage 3: Distributed Top-P (nucleus) threshold search ----
    if (use_top_p && bcast.c_lo > 1u) {
        const float target_sum = top_p_raw * sup.z_final;
        if (bcast.s_lo > target_sum) {
            bool compacted = (smem.local_compacted != 0u);
            std::uint64_t comp_lo = compacted ? static_cast<std::uint64_t>(smem.compact_lo) : 0ull;

            // ---- 128-Bin Log-Delta Histogram Zoom (1-2 HBM passes + 1-2 Bulk NVLink RTTs) ----
            // Narrows high-entropy top_p rows from 129,280 tokens to <= 512 tokens before Stage 3 search,
            // replacing 14-20 full-vocab binary-search passes with 1-2 passes + SMEM compaction!
            if (!compacted && can_hist_bulk && (bcast.c_lo - bcast.c_hi) > kMaxCompactCands &&
                bcast.lo + 1ull < bcast.hi) {
                const int tid = static_cast<int>(threadIdx.x);
                std::uint32_t* h_cnt = smem.cand_ord;  // [128]
                std::uint64_t* edge_ord = reinterpret_cast<std::uint64_t*>(smem.cand_ord + 128);  // [129]
                float* h_sum = smem.cand_w;  // [128]
                for (int h_pass = 0; h_pass < 2; ++h_pass) {
                    if ((bcast.c_lo - bcast.c_hi) <= kMaxCompactCands || bcast.lo + 1ull >= bcast.hi) break;
                    float hi_s = sup.s_max;
                    float step = 0.125f;
                    if (h_pass == 1) {
                        hi_s = unorder_score(static_cast<std::uint32_t>(bcast.hi - 1ull));
                        const float lo_s = (bcast.lo > 0ull)
                                               ? unorder_score(static_cast<std::uint32_t>(bcast.lo))
                                               : (hi_s - 10.0f);
                        if (!isfinite(hi_s) || !isfinite(lo_s) || hi_s <= lo_s) break;
                        step = (hi_s - lo_s) * (1.0f / 127.0f);
                        if (!isfinite(step) || step <= 1e-6f) break;
                    }
                    if (tid < 128) {
                        h_cnt[tid] = 0u;
                        h_sum[tid] = 0.0f;
                    }
                    if (tid == 0) {
                        edge_ord[0] = bcast.hi;
                        edge_ord[128] = bcast.lo;
                    } else if (tid < 128) {
                        const float sb = hi_s - static_cast<float>(tid) * step;
                        std::uint64_t eo = isfinite(sb)
                            ? static_cast<std::uint64_t>(ordered_score(__float_as_uint(sb)))
                            : bcast.lo;
                        if (eo < bcast.lo) eo = bcast.lo;
                        if (eo > bcast.hi) eo = bcast.hi;
                        edge_ord[tid] = eo;
                    }
                    __syncthreads();

                    if (use_precomp_hist0 && h_pass == 0) {
                        // Consume local-shard 128-bin histogram already fused into Pass 1 (zero HBM scan!).
                        if (is_leader && tid < 128) {
                            h_sum[tid] = smem.fast_hist_sum[tid];
                            h_cnt[tid] = smem.fast_hist_cnt[tid];
                        }
                        __syncthreads();
                    } else {
                        const float inv_step = 1.0f / step;
                        const std::uint64_t e127 = edge_ord[127];
                        float bin127_sum = 0.0f;
                        std::uint32_t bin127_cnt = 0u;

                        for (int base = vec_begin; base < vec_end; base += kThreads * 2) {
                            const int vec0 = base + tid;
                            const int vec1 = base + kThreads + tid;
                            const bool in0 = (vec0 < vec_end);
                            const bool in1 = (vec1 < vec_end);
                            float4 v0 = in0 ? load_logits_masked(row_f4, vec0, vocab_begin, mask)
                                            : make_float4(-CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F);
                            float4 v1 = in1 ? load_logits_masked(row_f4, vec1, vocab_begin, mask)
                                            : make_float4(-CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F);
                            auto accum_vec = [&](bool in_b, const float4& vv) {
                                if (!in_b) return;
                                const float vals[4] = {vv.x, vv.y, vv.z, vv.w};
#pragma unroll
                                for (int i = 0; i < 4; ++i) {
                                    const float s = scaled_logit_shifted(vals[i], sup.has_shift != 0u, sup.raw_shift, temperature);
                                    if (!isfinite(s)) continue;
                                    const std::uint32_t ord32 = ordered_score(__float_as_uint(s));
                                    const std::uint64_t ord = static_cast<std::uint64_t>(ord32);
                                    if (ord32 < sup.cutoff_ord || ord < bcast.lo || ord >= bcast.hi) continue;
                                    const float diff = s - sup.s_max;
                                    const float w = (diff >= -88.0f) ? expf(diff) : 0.0f;
                                    if (use_min_p && w < min_p_raw) continue;
                                    if (ord < e127) {
                                        bin127_sum += w;
                                        bin127_cnt += 1u;
                                    } else {
                                        int b = min(126, max(0, static_cast<int>((hi_s - s) * inv_step)));
                                        while (b > 0 && ord >= edge_ord[b]) --b;
                                        while (b < 126 && ord < edge_ord[b + 1]) ++b;
                                        atomicAdd(&h_sum[b], w);
                                        atomicAdd(&h_cnt[b], 1u);
                                    }
                                }
                            };
                            accum_vec(in0, v0);
                            accum_vec(in1, v1);
                        }
                        bin127_sum = warp_sum_f32(bin127_sum);
                        bin127_cnt = warp_sum_u32(bin127_cnt);
                        if ((tid & 31) == 0 && bin127_cnt != 0u) {
                            atomicAdd(&h_sum[127], bin127_sum);
                            atomicAdd(&h_cnt[127], bin127_cnt);
                        }
                        __syncthreads();

                        if constexpr (C > 1) {
                            cluster.sync();
                            if (!is_leader && tid < 128 && h_cnt[tid] != 0u) {
                                atomicAdd(&cluster.map_shared_rank(h_sum, 0)[tid], h_sum[tid]);
                                atomicAdd(&cluster.map_shared_rank(h_cnt, 0)[tid], h_cnt[tid]);
                            }
                            __syncthreads();
                            cluster.sync();
                            asm volatile("" ::: "memory");
                        }
                    }

                    if (is_leader) {
                        if constexpr (Tp > 1) {
                            const std::uint32_t use = hx.bulk_uses[cluster_id] + 1u;
                            const std::uint32_t tag = use & ((1u << kExchangeTagBits) - 1u);
                            const std::size_t phase_slot =
                                (use & 1u) * static_cast<std::size_t>(hx.bulk_slot_capacity) + cluster_id;
                            const std::size_t my_peer_off = (phase_slot * Tp + hx.rank) * kHeadExchangeBulkStrideWords;
                            if (tid < 128) {
                                const std::uint64_t hw =
                                    (static_cast<std::uint64_t>(__float_as_uint(h_sum[tid])) << 32) |
                                    static_cast<std::uint64_t>(h_cnt[tid]);
#pragma unroll
                                for (int q = 0; q < Tp; ++q) {
                                    if (q != hx.rank) {
                                        auto* dst = hx.bulk_inbox[q] + my_peer_off + tid;
                                        asm volatile("st.relaxed.sys.global.u64 [%0], %1;" ::"l"(dst), "l"(hw) : "memory");
                                    }
                                }
                            }
                            __syncthreads();
                            if (tid == 0) {
                                const std::uint64_t fw = static_cast<std::uint64_t>(tag);
#pragma unroll
                                for (int q = 0; q < Tp; ++q) {
                                    if (q != hx.rank) {
                                        auto* fdst = hx.bulk_inbox[q] + my_peer_off + (kHeadExchangeBulkStrideWords - 1u);
                                        asm volatile("st.release.sys.global.u64 [%0], %1;" ::"l"(fdst), "l"(fw) : "memory");
                                    }
                                }
                                junction::xchg::SpinWatch watch;
                                for (int q = 0; q < Tp; ++q) {
                                    if (q == hx.rank) continue;
                                    const std::size_t q_off = (phase_slot * Tp + q) * kHeadExchangeBulkStrideWords;
                                    const auto* fsrc = hx.bulk_inbox[hx.rank] + q_off + (kHeadExchangeBulkStrideWords - 1u);
                                    std::uint64_t seen;
                                    for (;;) {
                                        asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(seen) : "l"(fsrc) : "memory");
                                        if (exchange_tag(seen) == tag) break;
                                        watch.check(hx.arena, [&](bool timeout, unsigned long long now, unsigned long long elapsed) {
                                            if (timeout) {
                                                junction::xchg::wait_timeout(hx.arena, junction::kWaitHeadExchange, hx.rank, tag, q,
                                                                             cluster_id, exchange_tag(seen), now, elapsed);
                                            }
                                        });
                                    }
                                }
                                hx.bulk_uses[cluster_id] = use;
                            }
                            __syncthreads();
                            if (tid < 128) {
                                const float local_s = h_sum[tid];
                                const std::uint32_t local_c = h_cnt[tid];
                                float gs = 0.0f;
                                std::uint32_t gc = 0u;
#pragma unroll
                                for (int q = 0; q < Tp; ++q) {
                                    if (q == hx.rank) {
                                        gs += local_s;
                                        gc += local_c;
                                    } else {
                                        const std::size_t q_off = (phase_slot * Tp + q) * kHeadExchangeBulkStrideWords;
                                        const std::uint64_t rw = ld_sys_u64(hx.bulk_inbox[hx.rank] + q_off + tid);
                                        gs += __uint_as_float(static_cast<std::uint32_t>(rw >> 32));
                                        gc += static_cast<std::uint32_t>(rw);
                                    }
                                }
                                h_sum[tid] = gs;
                                h_cnt[tid] = gc;
                            }
                            __syncthreads();
                        }

                        if (tid == 0) {
                            float cum_s = bcast.s_hi;
                            std::uint32_t cum_c = bcast.c_hi;
                            SearchBroadcast nb = bcast;
                            nb.done = 0;
                            bool narrowed = false;
                            for (int b = 0; b < 128; ++b) {
                                const float bs = h_sum[b];
                                const std::uint32_t bc = h_cnt[b];
                                if (cum_s + bs > target_sum) {
                                    if (edge_ord[b + 1] < edge_ord[b]) {
                                        nb.lo = edge_ord[b + 1];
                                        nb.hi = edge_ord[b];
                                        nb.s_hi = cum_s;
                                        nb.c_hi = cum_c;
                                        nb.s_lo = cum_s + bs;
                                        nb.c_lo = cum_c + bc;
                                        narrowed = true;
                                    }
                                    break;
                                }
                                cum_s += bs;
                                cum_c += bc;
                            }
                            if (!narrowed) {
                                // All 128 bins sum <= target_sum (e.g. skip_p1 rounding): sync exact total count/sum.
                                if (skip_p1 && h_pass == 0) {
                                    nb.s_lo = cum_s;
                                    nb.c_lo = cum_c;
                                }
                                nb.done = 1;
                            }
                            smem.bcast = nb;
                        }
                    }
                    __syncthreads();
                    if constexpr (C > 1) cluster.sync();
                    asm volatile("" ::: "memory");
                    bcast = cluster_read_from_leader<C>(cluster, is_leader, &smem.bcast);
                    __syncthreads();
                    if constexpr (C > 1) cluster.sync();
                    if (bcast.done != 0) break;
                }
            }

            const std::uint64_t p_raw8 =
                static_cast<std::uint64_t>(ordered_score(__float_as_uint(sup.s_max - 8.5f)));
            const std::uint64_t p_hi_m1 = bcast.hi - 1ull;
            const std::uint64_t p_clamped = (p_raw8 < p_hi_m1) ? p_raw8 : p_hi_m1;
            const std::uint64_t p_compact_init = (p_clamped > bcast.lo) ? p_clamped : bcast.lo;
            const float tail_mass = fmaxf(sup.z_final - target_sum, 1e-6f);
            const float delta_probe = fminf(12.0f, fmaxf(3.0f, -logf(fmaxf(tail_mass * 0.02f, 1e-6f))));
            const std::uint64_t p_probe_init =
                static_cast<std::uint64_t>(ordered_score(__float_as_uint(sup.s_max - delta_probe)));

            for (int iter = 0; iter < 34; ++iter) {
                if (bcast.lo + 1ull >= bcast.hi) break;
                if (bcast.c_lo <= bcast.c_hi + 1u) break;

                std::uint64_t mid;
                if (iter == 0 && (bcast.c_lo - bcast.c_hi) > kMaxCompactCands) {
                    mid = (p_probe_init > bcast.lo && p_probe_init < bcast.hi)
                              ? p_probe_init
                              : (bcast.lo + ((bcast.hi - bcast.lo) >> 1));
                } else if (iter == 1 && bcast.lo == 0ull && p_compact_init > bcast.lo && p_compact_init < bcast.hi) {
                    mid = p_compact_init;
                } else {
                    const float s_lo_f = (bcast.lo > 0ull) ? unorder_score(static_cast<std::uint32_t>(bcast.lo)) : -CUDART_INF_F;
                    const float s_hi_f = unorder_score(static_cast<std::uint32_t>(bcast.hi - 1ull));
                    if (iter < 8 && isfinite(s_lo_f) && isfinite(s_hi_f) && (s_hi_f - s_lo_f) > 1e-4f) {
                        const std::uint64_t fmid =
                            static_cast<std::uint64_t>(ordered_score(__float_as_uint(0.5f * (s_lo_f + s_hi_f))));
                        mid = (fmid > bcast.lo && fmid < bcast.hi)
                                  ? fmid
                                  : (bcast.lo + ((bcast.hi - bcast.lo) >> 1));
                    } else {
                        mid = bcast.lo + ((bcast.hi - bcast.lo) >> 1);
                    }
                }

                float l_sum = 0.0f;
                std::uint32_t l_cnt = 0u;
                // Use compacted SMEM whenever mid >= comp_lo (zero global logit reads!).
                if (compacted && mid >= comp_lo) {
                    const std::uint32_t n_c = smem.cand_count;
                    for (std::uint32_t idx = threadIdx.x; idx < n_c; idx += kThreads) {
                        if (static_cast<std::uint64_t>(smem.cand_ord[idx]) >= mid) {
                            l_sum += smem.cand_w[idx];
                            l_cnt += 1u;
                        }
                    }
                    if (threadIdx.x == 0) {
                        l_sum += smem.above_sum;
                        l_cnt += smem.above_count;
                    }
                } else {
                    // On iter 0, speculatively compact everything >= p_compact_init only when window > kMaxCompactCands;
                    // when Histogram Zoom already narrowed the window to <= kMaxCompactCands, use win_compact directly.
                    const bool win_compact = ((bcast.c_lo - bcast.c_hi) <= kMaxCompactCands);
                    const bool spec_compact = (!win_compact && iter == 0 && !compacted && p_compact_init <= mid);
                    const bool try_compact = spec_compact || win_compact;
                    const std::uint64_t c_lo_thresh = spec_compact ? p_compact_init : bcast.lo;
                    const std::uint64_t c_hi_thresh = spec_compact ? (static_cast<std::uint64_t>(0xffffffffu) + 1ull) : bcast.hi;
                    const std::uint64_t min_work_ord =
                        try_compact ? ((mid < c_lo_thresh) ? mid : c_lo_thresh) : mid;

                    if (try_compact && threadIdx.x == 0) {
                        smem.cand_count = 0u;
                        smem.above_count = 0u;
                        smem.above_sum = 0.0f;
                    }
                    if (try_compact) __syncthreads();

                    float my_abv_sum = 0.0f;
                    std::uint32_t my_abv_cnt = 0u;
                    bool local_ovf = false;
                    for (int base = vec_begin; base < vec_end; base += kThreads * kUnroll) {
                        float4 v[kUnroll];
#pragma unroll
                        for (int u = 0; u < kUnroll; ++u) {
                            const int vec = base + u * kThreads + static_cast<int>(threadIdx.x);
                            if (vec < vec_end) v[u] = load_logits_masked(row_f4, vec, vocab_begin, mask);
                        }
#pragma unroll
                        for (int u = 0; u < kUnroll; ++u) {
                            const int vec = base + u * kThreads + static_cast<int>(threadIdx.x);
                            if (vec < vec_end) {
                                const std::uint32_t id0 = static_cast<std::uint32_t>(vocab_begin + 4 * vec);
                                const float vals[4] = {v[u].x, v[u].y, v[u].z, v[u].w};
#pragma unroll
                                for (int i = 0; i < 4; ++i) {
                                    const float s = scaled_logit_shifted(vals[i], sup.has_shift != 0u, sup.raw_shift, temperature);
                                    if (isfinite(s)) {
                                        const std::uint32_t ord32 = ordered_score(__float_as_uint(s));
                                        const std::uint64_t ord = static_cast<std::uint64_t>(ord32);
                                        // Skip expf() completely for tokens below min(mid, compact_lo)!
                                        if (ord32 >= sup.cutoff_ord && ord >= min_work_ord) {
                                            const float w = expf(s - sup.s_max);
                                            if (!use_min_p || w >= min_p_raw) {
                                                if (ord >= mid) {
                                                    l_sum += w;
                                                    l_cnt += 1u;
                                                }
                                                if (try_compact) {
                                                    if (ord >= c_hi_thresh) {
                                                        my_abv_sum += w;
                                                        my_abv_cnt += 1u;
                                                    } else if (ord >= c_lo_thresh && !local_ovf) {
                                                        const std::uint32_t pos = atomicAdd(&smem.cand_count, 1u);
                                                        if (pos < kMaxCompactCands) {
                                                            smem.cand_ord[pos] = ord32;
                                                            smem.cand_w[pos] = w;
                                                            smem.cand_id[pos] = id0 + i;
                                                        } else {
                                                            local_ovf = true;
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if (try_compact) {
                        if (!spec_compact) {
                            my_abv_sum = warp_sum_f32(my_abv_sum);
                            my_abv_cnt = warp_sum_u32(my_abv_cnt);
                            if ((threadIdx.x & 31) == 0) {
                                atomicAdd(&smem.above_sum, my_abv_sum);
                                atomicAdd(&smem.above_count, my_abv_cnt);
                            }
                        }
                        __syncthreads();
                        if (smem.cand_count <= kMaxCompactCands) {
                            compacted = true;
                            comp_lo = c_lo_thresh;
                            if (threadIdx.x == 0) {
                                // Only mark reusable for final sampling if smem holds ALL tokens >= comp_lo
                                // (i.e., spec_compact with above_count == 0).
                                if (spec_compact) {
                                    smem.local_compacted = 1u;
                                    smem.compact_lo = static_cast<std::uint32_t>(comp_lo);
                                } else {
                                    smem.local_compacted = 0u;
                                }
                            }
                        } else if (threadIdx.x == 0) {
                            smem.local_compacted = 0u;
                        }
                        __syncthreads();
                    }
                }

                float cta_s = 0.0f;
                std::uint32_t cta_c = 0u;
                cta_sum_f32_u32<kThreads>(l_sum, l_cnt, smem.warp_f32, smem.warp_u32, cta_s, cta_c);
                if (threadIdx.x == 0) {
                    F32U32Pair pr{cta_s, cta_c};
                    cluster_write_leader_slot<C>(cluster, c_rank, smem.cta_fu, pr);
                }
                __syncthreads();
                if constexpr (C > 1) cluster.sync();
                asm volatile("" ::: "memory");

                if (is_leader && threadIdx.x == 0) {
                    float rs = smem.cta_fu[0].f;
                    std::uint32_t rc = smem.cta_fu[0].u;
#pragma unroll
                    for (int k = 1; k < C; ++k) {
                        rs += smem.cta_fu[k].f;
                        rc += smem.cta_fu[k].u;
                    }
                    float s_arr[Tp];
                    std::uint32_t c_arr[Tp];
                    exchange_float_u17_allgather<Tp>(hx, hx_row, rs, rc, s_arr, c_arr);
                    float gs = 0.0f;
                    std::uint32_t gc = 0u;
#pragma unroll
                    for (int q = 0; q < Tp; ++q) {
                        gs += s_arr[q];
                        gc += c_arr[q];
                    }
                    SearchBroadcast nb = bcast;
                    if (gs > target_sum) {
                        nb.lo = mid;
                        nb.s_lo = gs;
                        nb.c_lo = gc;
                    } else {
                        nb.hi = mid;
                        nb.s_hi = gs;
                        nb.c_hi = gc;
                    }
                    smem.bcast = nb;
                }
                __syncthreads();
                if constexpr (C > 1) cluster.sync();
                asm volatile("" ::: "memory");
                bcast = cluster_read_from_leader<C>(cluster, is_leader, &smem.bcast);
                __syncthreads();
                if constexpr (C > 1) cluster.sync();
            }

            // Finalize top_p cutoff and exact tie handling at bcast.lo.
            sup.cutoff_ord = static_cast<std::uint32_t>(bcast.lo);
            const std::uint32_t c_eq = (bcast.c_lo > bcast.c_hi) ? (bcast.c_lo - bcast.c_hi) : 0u;
            if (c_eq > 1u && bcast.lo + 1ull >= bcast.hi) {
                const float w_each = expf(unorder_score(sup.cutoff_ord) - sup.s_max);
                std::uint32_t m_tie = 0u;
                if (w_each <= 0.0f) {
                    m_tie = c_eq;
                } else {
                    while (m_tie < c_eq && ((bcast.c_hi == 0u && m_tie == 0u) ||
                                            (bcast.s_hi + static_cast<float>(m_tie) * w_each <= target_sum))) {
                        ++m_tie;
                    }
                }
                if (m_tie < c_eq) {
                    sup.has_tie = 1u;
                    sup.tie_ord = sup.cutoff_ord;
                    sup.tie_keep_count = m_tie;
                    sup.z_final = bcast.s_hi + static_cast<float>(m_tie) * w_each;

                    // Compute per-CTA and per-rank prefix of tied tokens at tie_ord.
                    std::uint32_t my_eq = 0u;
                    for (int base = vec_begin; base < vec_end; base += kThreads * kUnroll) {
                        float4 v[kUnroll];
#pragma unroll
                        for (int u = 0; u < kUnroll; ++u) {
                            const int vec = base + u * kThreads + static_cast<int>(threadIdx.x);
                            if (vec < vec_end) v[u] = load_logits_masked(row_f4, vec, vocab_begin, mask);
                        }
#pragma unroll
                        for (int u = 0; u < kUnroll; ++u) {
                            const int vec = base + u * kThreads + static_cast<int>(threadIdx.x);
                            if (vec < vec_end) {
                                const float vals[4] = {v[u].x, v[u].y, v[u].z, v[u].w};
#pragma unroll
                                for (int i = 0; i < 4; ++i) {
                                    const float s = scaled_logit_shifted(vals[i], sup.has_shift != 0u, sup.raw_shift, temperature);
                                    if (isfinite(s) && ordered_score(__float_as_uint(s)) == sup.tie_ord) {
                                        if (!use_min_p || expf(s - sup.s_max) >= min_p_raw) my_eq += 1u;
                                    }
                                }
                            }
                        }
                    }
                    float dummy_f = 0.0f;
                    std::uint32_t cta_eq = 0u;
                    cta_sum_f32_u32<kThreads>(0.0f, my_eq, smem.warp_f32, smem.warp_u32, dummy_f, cta_eq);
                    if (threadIdx.x == 0) {
                        cluster_write_leader_slot<C>(cluster, c_rank, smem.cta_eq, cta_eq);
                    }
                    __syncthreads();
                    if constexpr (C > 1) cluster.sync();
                    asm volatile("" ::: "memory");

                    if (is_leader && threadIdx.x == 0) {
                        std::uint32_t run = 0u;
#pragma unroll
                        for (int k = 0; k < C; ++k) {
                            smem.cta_eq_prefix[k] = run;
                            run += smem.cta_eq[k];
                        }
                        std::uint32_t eq_arr[Tp];
                        exchange_u32_allgather<Tp>(hx, hx_row, run, eq_arr);
                        std::uint32_t r_pref = 0u;
                        for (int q = 0; q < hx.rank; ++q) r_pref += eq_arr[q];
                        sup.rank_tie_prefix = r_pref;
                        smem.sup = sup;
                    }
                    __syncthreads();
                    if constexpr (C > 1) cluster.sync();
                    asm volatile("" ::: "memory");
                    sup = cluster_read_from_leader<C>(cluster, is_leader, &smem.sup);
                    sup.cta_tie_prefix = cluster_read_from_leader<C>(cluster, is_leader, &smem.cta_eq_prefix[c_rank]);
                    sup.cta_tie_count = cluster_read_from_leader<C>(cluster, is_leader, &smem.cta_eq[c_rank]);
                    __syncthreads();
                    if constexpr (C > 1) cluster.sync();
                } else {
                    sup.z_final = bcast.s_lo;
                }
            } else {
                sup.z_final = bcast.s_lo;
            }
        }
    }
    return sup;
}

// Compute per-element keep mask (4 bits) inside a CTA handling exact partial ties if needed.
// For the common case (!has_tie, or CTA tie budget covers 0 or all of CTA's ties), zero extra syncs!
template <int C>
__device__ __forceinline__ std::uint32_t cta_partial_tie_prefix(
    FilteredSharedMem<C>& smem, std::uint32_t my_eq_cnt, std::uint32_t& chunk_total) {
    // Inclusive warp scan of my_eq_cnt, then CTA exclusive prefix across warps.
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    std::uint32_t x = my_eq_cnt;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const std::uint32_t up = __shfl_up_sync(kFullMask, x, offset);
        if (lane >= offset) x += up;
    }
    if (lane == 31) smem.tie_warp_totals[warp] = x;
    __syncthreads();
    std::uint32_t warp_pref = 0u;
    std::uint32_t tot = 0u;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        const std::uint32_t wt = smem.tie_warp_totals[w];
        if (w < warp) warp_pref += wt;
        tot += wt;
    }
    __syncthreads();
    chunk_total = tot;
    return warp_pref + x - my_eq_cnt;  // exclusive prefix before this thread
}

// ------------------------------------------------ Kernel 1: Local-Shard Logits Preprocessing

__global__ void __launch_bounds__(kThreads)
apply_banned_only_kernel(const __grid_constant__ LogitsPreprocessParams p) {
    pdl_wait();
    pdl_trigger();
    const std::int32_t eff_banned = (p.device_banned_count != nullptr)
        ? min(p.max_banned, max(0, *p.device_banned_count))
        : p.max_banned;
    if (eff_banned <= 0) return;
    const std::uint32_t rows = min(*p.row_count, p.row_capacity);
    const int v_beg = p.vocab_begin;
    const int v_end = v_beg + p.width;
    const float fill = p.banned_fill_value;
    const bool vec4_ok = ((p.max_banned & 3) == 0) && ((reinterpret_cast<std::uintptr_t>(p.banned_tokens) & 15u) == 0);
    for (std::uint32_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const std::uint32_t req = p.row_requests ? p.row_requests[row] : row;
        if (static_cast<std::int32_t>(req) < 0) continue;
        if ((p.request_capacity > 0u && req >= p.request_capacity) ||
            (p.query_spans_capacity > 0u && req >= p.query_spans_capacity)) {
            __trap();
        }
        if (p.query_spans != nullptr && p.draft_tokens.data != nullptr) {
            const QuerySpan sp = p.query_spans[req];
            const std::uint32_t max_span_rows =
                1u + min(static_cast<std::uint32_t>(kMaxVerifySpec),
                         static_cast<std::uint32_t>(p.draft_tokens.row_stride));
            if (sp.row_count > max_span_rows) {
                __trap();
            }
        }
        float* row_ptr = p.logits + static_cast<std::size_t>(row) * p.row_stride;
        const std::int32_t* b_row = p.banned_tokens + static_cast<std::size_t>(req) * p.max_banned;
        if (vec4_ok && (eff_banned & 3) == 0) {
            const int n4 = (eff_banned + 3) >> 2;
            const auto* b4 = reinterpret_cast<const int4*>(b_row);
            for (int i = static_cast<int>(threadIdx.x); i < n4; i += static_cast<int>(blockDim.x)) {
                const int4 t = __ldg(b4 + i);
                if (t.x >= v_beg && t.x < v_end) row_ptr[t.x - v_beg] = fill;
                if (t.y >= v_beg && t.y < v_end) row_ptr[t.y - v_beg] = fill;
                if (t.z >= v_beg && t.z < v_end) row_ptr[t.z - v_beg] = fill;
                if (t.w >= v_beg && t.w < v_end) row_ptr[t.w - v_beg] = fill;
            }
        } else {
            for (int i = static_cast<int>(threadIdx.x); i < eff_banned; i += static_cast<int>(blockDim.x)) {
                const std::int32_t tok = __ldg(b_row + i);
                if (tok >= v_beg && tok < v_end) {
                    row_ptr[tok - v_beg] = fill;
                }
            }
        }
    }
}

__global__ void __launch_bounds__(kThreads)
apply_logits_preprocess_kernel(const __grid_constant__ LogitsPreprocessParams p) {
    constexpr int kPreprocBmWords = 4096 + 4;
    __shared__ alignas(16) std::uint32_t smem_bm[kPreprocBmWords];

    pdl_wait();
    pdl_trigger();
    const std::uint32_t rows = min(*p.row_count, p.row_capacity);
    const int vectors = p.width / 4;

    for (std::uint32_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const std::uint32_t req = p.row_requests ? p.row_requests[row] : row;
        if (static_cast<std::int32_t>(req) < 0) continue;
        if ((p.request_capacity > 0u && req >= p.request_capacity) ||
            (p.query_spans_capacity > 0u && req >= p.query_spans_capacity)) {
            __trap();
        }
        if (p.query_spans != nullptr && p.draft_tokens.data != nullptr) {
            const QuerySpan sp = p.query_spans[req];
            const std::uint32_t max_span_rows =
                1u + min(static_cast<std::uint32_t>(kMaxVerifySpec),
                         static_cast<std::uint32_t>(p.draft_tokens.row_stride));
            if (sp.row_count > max_span_rows) {
                __trap();
            }
        }
        const float rp = p.repetition_penalties ? p.repetition_penalties[req] : 1.0f;
        const float pp = p.presence_penalties ? p.presence_penalties[req] : 0.0f;
        const float fp = p.frequency_penalties ? p.frequency_penalties[req] : 0.0f;
        const bool do_rp = (rp != 1.0f && rp > 0.0f);
        const bool do_pf = (pp != 0.0f || fp != 0.0f);

        const std::uint32_t g_idx = p.bitmask_per_row ? row : req;
        const bool do_grammar =
            (p.grammar_bitmask != nullptr) &&
            (p.grammar_active == nullptr || p.grammar_active[g_idx] != 0u);

        float* row_f = p.logits + static_cast<std::size_t>(row) * p.row_stride;
        float4* row_f4 = reinterpret_cast<float4*>(row_f);

        if (!do_rp && !do_pf && do_grammar) {
            // Write-only sparse masking with vectorized SMEM bitmask caching:
            //   w == 0xffffffffu -> skip 32 tokens (0 reads, 0 writes)
            //   w == 0u          -> write 8 float4(-inf) directly (0 reads)
            //   mixed w          -> __ffs loop writes only masked lanes (0 reads)
            const std::int32_t* g_row = p.grammar_bitmask + static_cast<std::size_t>(g_idx) * p.bitmask_stride_words;
            const int bm_base_tok = p.bitmask_is_sharded ? 0 : p.vocab_begin;
            const int w_begin = bm_base_tok >> 5;
            const int w_end = (bm_base_tok + p.width + 31) >> 5;
            const int w_count = max(0, w_end - w_begin);
            const int avail = (w_begin < p.bitmask_stride_words) ? min(w_count, p.bitmask_stride_words - w_begin) : 0;

            const std::uint32_t* bm_ptr = nullptr;
            int bm_word_offset = 0;
            int bm_valid_words = 0;
            if (w_count + 4 <= kPreprocBmWords) {
                const auto* src = reinterpret_cast<const std::uint32_t*>(g_row + w_begin);
                const int pad = static_cast<int>((reinterpret_cast<std::uintptr_t>(src) >> 2) & 3u);
                const int lead = (4 - pad) & 3;
                const int tid = static_cast<int>(threadIdx.x);
                if (tid < min(lead, avail)) {
                    smem_bm[pad + tid] = src[tid];
                }
                const int rem = max(0, avail - lead);
                const int n4 = rem >> 2;
                const auto* s4 = reinterpret_cast<const uint4*>(src + lead);
                auto* d4 = reinterpret_cast<uint4*>(smem_bm + pad + lead);
                for (int i = tid; i < n4; i += kThreads) {
                    d4[i] = s4[i];
                }
                const int tail_start = (avail >= lead) ? (lead + (n4 << 2)) : avail;
                for (int i = tail_start + tid; i < w_count; i += kThreads) {
                    smem_bm[pad + i] = (i < avail) ? src[i] : 0u;
                }
                __syncthreads();
                bm_ptr = smem_bm + pad;
                bm_word_offset = w_begin;
                bm_valid_words = w_count;
            } else {
                bm_ptr = reinterpret_cast<const std::uint32_t*>(g_row);
                bm_word_offset = 0;
                bm_valid_words = p.bitmask_stride_words;
            }

            const float4 neg_inf4 = make_float4(-CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F);
            if (((bm_base_tok & 31) == 0) && ((p.width & 31) == 0)) {
                const int num_words = p.width >> 5;
                for (int wi = static_cast<int>(threadIdx.x); wi < num_words; wi += kThreads) {
                    const int idx = (w_begin + wi) - bm_word_offset;
                    const std::uint32_t w =
                        (static_cast<std::uint32_t>(idx) < static_cast<std::uint32_t>(bm_valid_words))
                            ? bm_ptr[idx]
                            : 0u;
                    if (w == 0xffffffffu) continue;
                    if (w == 0u) {
                        const int vbase = wi << 3;
#pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            row_f4[vbase + k] = neg_inf4;
                        }
                    } else {
                        const int base = wi << 5;
                        std::uint32_t m = ~w;
                        while (m != 0u) {
                            const int bit = __ffs(static_cast<int>(m)) - 1;
                            row_f[base + bit] = -CUDART_INF_F;
                            m &= (m - 1u);
                        }
                    }
                }
            } else {
                for (int vec = static_cast<int>(threadIdx.x); vec < vectors; vec += kThreads) {
                    const int bit_idx0 = bm_base_tok + (vec << 2);
                    const int idx = (bit_idx0 >> 5) - bm_word_offset;
                    const std::uint32_t w =
                        (static_cast<std::uint32_t>(idx) < static_cast<std::uint32_t>(bm_valid_words))
                            ? bm_ptr[idx]
                            : 0u;
                    const std::uint32_t nibble = (w >> (bit_idx0 & 31)) & 0xfu;
                    if (nibble == 0xfu) continue;
                    if (nibble == 0u) {
                        row_f4[vec] = neg_inf4;
                    } else {
                        const int base = vec << 2;
                        if (!(nibble & 1u)) row_f[base + 0] = -CUDART_INF_F;
                        if (!(nibble & 2u)) row_f[base + 1] = -CUDART_INF_F;
                        if (!(nibble & 4u)) row_f[base + 2] = -CUDART_INF_F;
                        if (!(nibble & 8u)) row_f[base + 3] = -CUDART_INF_F;
                    }
                }
            }
            __syncthreads();
        } else if (do_rp || do_pf) {
            // Cache up to kMaxVerifySpec prior draft tokens for Verify rows.
            int n_extra = 0;
            TokenId extra_toks[kMaxVerifySpec];
#pragma unroll
            for (int j = 0; j < kMaxVerifySpec; ++j) extra_toks[j] = -1;
            if (p.query_spans != nullptr && p.draft_tokens.data != nullptr) {
                const QuerySpan sp = p.query_spans[req];
                if (row > sp.row_begin && row < sp.row_begin + sp.row_count) {
                    const int max_cols = min(static_cast<int>(kMaxVerifySpec),
                                             static_cast<int>(p.draft_tokens.row_stride));
                    const int k = min(max_cols, static_cast<int>(row - sp.row_begin));
                    const TokenId* drow = p.draft_tokens.row(req);
                    n_extra = k;
                    for (int j = 0; j < k; ++j) extra_toks[j] = drow[j];
                }
            }

            const std::int32_t* g_row = do_grammar
                ? (p.grammar_bitmask + static_cast<std::size_t>(g_idx) * p.bitmask_stride_words)
                : nullptr;
            const std::int32_t* pr_row = (do_rp && p.prompt_bitmask != nullptr)
                ? (p.prompt_bitmask + static_cast<std::size_t>(req) * p.prompt_bitmask_stride_words)
                : nullptr;
            const std::int32_t* gc_row = (p.gen_counts != nullptr)
                ? (p.gen_counts + static_cast<std::size_t>(req) * p.gen_counts_stride)
                : nullptr;

            for (int vec = static_cast<int>(threadIdx.x); vec < vectors; vec += kThreads) {
                float4 val = row_f4[vec];
                float s[4] = {val.x, val.y, val.z, val.w};
                const int local_col0 = vec * 4;
                const int global_tok0 = p.vocab_begin + local_col0;

#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int lc = local_col0 + i;
                    const int gt = global_tok0 + i;
                    int gcnt = gc_row ? gc_row[lc] : 0;
                    for (int j = 0; j < n_extra; ++j) {
                        if (extra_toks[j] == gt) ++gcnt;
                    }
                    if (do_rp) {
                        bool seen = (gcnt > 0);
                        if (!seen && pr_row != nullptr) {
                            const int bit_idx = p.prompt_bitmask_is_sharded ? lc : gt;
                            const int w_idx = bit_idx >> 5;
                            if (w_idx < p.prompt_bitmask_stride_words) {
                                seen = ((static_cast<std::uint32_t>(pr_row[w_idx]) >> (bit_idx & 31)) & 1u) != 0u;
                            }
                        }
                        if (seen) {
                            s[i] = (s[i] > 0.0f) ? __fdiv_rn(s[i], rp) : __fmul_rn(s[i], rp);
                        }
                    }
                    if (do_pf && gcnt > 0) {
                        s[i] -= (pp + fp * static_cast<float>(gcnt));
                    }
                    if (g_row != nullptr) {
                        const int bit_idx = p.bitmask_is_sharded ? lc : gt;
                        const int w_idx = bit_idx >> 5;
                        const bool allowed = (w_idx < p.bitmask_stride_words) &&
                                             (((static_cast<std::uint32_t>(g_row[w_idx]) >> (bit_idx & 31)) & 1u) != 0u);
                        if (!allowed) s[i] = -CUDART_INF_F;
                    }
                }
                row_f4[vec] = make_float4(s[0], s[1], s[2], s[3]);
            }
        }

        if (p.banned_tokens != nullptr && p.max_banned > 0) {
            const std::int32_t eff_banned = (p.device_banned_count != nullptr)
                ? min(p.max_banned, max(0, *p.device_banned_count))
                : p.max_banned;
            if (eff_banned > 0) {
                __syncthreads();
                const std::int32_t* b_row = p.banned_tokens + static_cast<std::size_t>(req) * p.max_banned;
                for (int i = static_cast<int>(threadIdx.x); i < eff_banned; i += kThreads) {
                    const std::int32_t tok = b_row[i];
                    if (tok >= p.vocab_begin && tok < p.vocab_begin + p.width) {
                        row_f[tok - p.vocab_begin] = p.banned_fill_value;
                    }
                }
            }
        }
    }
}

// ------------------------------------------------ Kernel 2: Sharded Filtered Decode/Prefill Sampling

template <int C, int Tp>
__global__ void __launch_bounds__(kThreads, 2)
sample_rows_filtered_kernel(const __grid_constant__ SampleRowsFilteredParams p) {
    constexpr int kBmWords = bitmask_smem_words<C, Tp>();
    __shared__ FilteredSharedMem<C> smem;
    __shared__ alignas(16) std::uint32_t smem_bm[kBmWords];
    cg::cluster_group cluster = cg::this_cluster();
    const int c_rank = static_cast<int>(cluster.block_rank());
    const bool is_leader = (c_rank == 0);
    const std::uint32_t cluster_id = blockIdx.x / C;

    if constexpr (C > 1) cluster_arrive();
    pdl_wait();
    pdl_trigger();
    if constexpr (C > 1) cluster_wait();

    const bool any_gram_active = acquire_grammar_bitmask_fence(
        p.bitmask_ready_seq, p.bitmask_expected_seq, p.bitmask_expected_seq_dev,
        p.any_grammar_active_dev, p.exchange, smem.gram_fence_flag);

    const std::uint32_t rows = min(*p.row_count, p.row_capacity);
    const std::uint32_t num_clusters = gridDim.x / C;
    const int vectors = p.logits.width / 4;
    const int vec_begin = static_cast<int>(static_cast<long long>(vectors) * c_rank / C);
    const int vec_end = static_cast<int>(static_cast<long long>(vectors) * (c_rank + 1) / C);
    const std::int32_t total_vocab = p.logits.width * Tp;
    const std::uint32_t gram_cap = p.grammar_capacity ? p.grammar_capacity : p.row_capacity;
    const std::uint32_t gram_act_cap = p.grammar_active_capacity ? p.grammar_active_capacity : p.row_capacity;
    const std::uint32_t forced_cap = p.forced_tokens_capacity ? p.forced_tokens_capacity : p.row_capacity;
    const std::uint32_t dban_cap = p.dynamic_banned_capacity ? p.dynamic_banned_capacity : p.row_capacity;

    for (std::uint32_t row = blockIdx.x / C; row < rows; row += num_clusters) {
        const std::uint32_t req = p.row_requests ? p.row_requests[row] : row;
        const std::uint32_t g_idx = resolve_grammar_idx(p.grammar_row_map, p.bitmask_per_row ? row : req);
        float* prob_row = (p.filtered_probs_out != nullptr)
            ? (p.filtered_probs_out + static_cast<std::size_t>(row) * p.filtered_probs_stride)
            : nullptr;

        const float t_raw = p.temperatures ? p.temperatures[req] : 0.0f;
        const std::int32_t tk = p.top_k ? p.top_k[req] : 0;
        const float tp_val = p.top_p ? p.top_p[req] : 1.0f;
        const float mp_val = p.min_p ? p.min_p[req] : 0.0f;

        const bool greedy = (t_raw <= 0.0f) || (tk == 1);
        const bool any_filter =
            !greedy && ((tk > 0 && tk < p.logits.width * Tp) || (tp_val > 0.0f && tp_val < 1.0f) ||
                        (mp_val > 0.0f && mp_val < 1.0f));
        const bool has_bulk =
            (Tp == 1) || (p.exchange.bulk_inbox[0] != nullptr && cluster_id < p.exchange.bulk_slot_capacity);
        const bool can_fast =
            any_filter && (prob_row == nullptr) &&
            ((tk > 0 && tk <= kFastTopKMax) ||
             (tk <= 0 && ((tp_val > 0.0f && tp_val < 1.0f) || (mp_val > 0.0f && mp_val < 1.0f)))) &&
            has_bulk;
        const bool can_fuse_forced =
            (Tp == 1) || (has_bulk && ((!any_filter && prob_row == nullptr) || can_fast));

        TokenId local_ftok = -1;
        if (p.forced_tokens != nullptr) {
            if (!can_fuse_forced) {
                const TokenId forced_tok = load_valid_forced_token<C, Tp>(
                    cluster, p.exchange, row, any_gram_active, p.forced_tokens, forced_cap,
                    p.grammar_active, gram_act_cap, g_idx, total_vocab,
                    p.dynamic_banned_tokens, dban_cap, req, smem.row_forced_tok);
                if (forced_tok >= 0) {
                    if (is_leader && threadIdx.x == 0) {
                        p.next_tokens[row] = forced_tok;
                    }
                    if (prob_row != nullptr) {
                        for (int vec = vec_begin + static_cast<int>(threadIdx.x); vec < vec_end; vec += kThreads) {
                            const int id0 = p.logits.vocab_begin + 4 * vec;
                            reinterpret_cast<float4*>(prob_row)[vec] = make_float4(
                                (id0 + 0 == forced_tok) ? 1.0f : 0.0f, (id0 + 1 == forced_tok) ? 1.0f : 0.0f,
                                (id0 + 2 == forced_tok) ? 1.0f : 0.0f, (id0 + 3 == forced_tok) ? 1.0f : 0.0f);
                        }
                    }
                    __syncthreads();
                    if constexpr (C > 1) cluster.sync();
                    continue;
                }
            } else {
                local_ftok = load_local_forced_token(
                    any_gram_active, p.forced_tokens, forced_cap, p.grammar_active, gram_act_cap, g_idx,
                    total_vocab, p.dynamic_banned_tokens, dban_cap, req, smem.row_forced_tok);
                if constexpr (Tp == 1) {
                    if (local_ftok >= 0) {
                        if (is_leader && threadIdx.x == 0) {
                            p.next_tokens[row] = local_ftok;
                        }
                        if (prob_row != nullptr) {
                            for (int vec = vec_begin + static_cast<int>(threadIdx.x); vec < vec_end; vec += kThreads) {
                                const int id0 = p.logits.vocab_begin + 4 * vec;
                                reinterpret_cast<float4*>(prob_row)[vec] = make_float4(
                                    (id0 + 0 == local_ftok) ? 1.0f : 0.0f, (id0 + 1 == local_ftok) ? 1.0f : 0.0f,
                                    (id0 + 2 == local_ftok) ? 1.0f : 0.0f, (id0 + 3 == local_ftok) ? 1.0f : 0.0f);
                            }
                        }
                        __syncthreads();
                        if constexpr (C > 1) cluster.sync();
                        continue;
                    }
                }
            }
        }

        RowMaskCtx mask{};
        bool mask_prepared = false;
        if (local_ftok < 0) {
            mask = prepare_row_mask_ctx(
                any_gram_active, p.grammar_bitmask, p.bitmask_stride_words, p.bitmask_is_sharded, gram_cap,
                p.grammar_active, gram_act_cap, g_idx, p.dynamic_banned_tokens, dban_cap, req,
                vec_begin, vec_end, p.logits.vocab_begin, p.logits.width, smem_bm, kBmWords,
                smem.row_gram_active, smem.bm_warp_pop);
            mask_prepared = true;
        }

        const float4* row_f4 =
            reinterpret_cast<const float4*>(p.logits.data + static_cast<std::size_t>(row) * p.logits.row_stride);

        if (!any_filter && prob_row == nullptr) {
            RowScore score{};
            if (!greedy) {
                score.random = true;
                score.temperature = fmaxf(t_raw, kMinTemperature);
                score.seed = p.rng_seeds ? p.rng_seeds[req] : 0ull;
                score.round = p.rng_counters ? static_cast<std::uint32_t>(p.rng_counters[req]) : 0u;
                score.position = p.positions ? p.positions[req] : 0u;
                score.domain = kDomainTarget;
            }
            std::uint64_t key = kEmptyKey;
            if (local_ftok < 0) {
                key = scan_row_masked<kThreads, kUnroll>(row_f4, vec_begin, vec_end, p.logits.vocab_begin, score, mask);
                key = cta_key_max<kThreads>(key, smem.warp_keys);
                if constexpr (C > 1) {
                    if (threadIdx.x == 0) cluster.map_shared_rank(smem.cta_keys, 0)[c_rank] = key;
                    __syncwarp();
                    cluster.sync();
                    if (is_leader && threadIdx.x == 0) {
#pragma unroll
                        for (int k = 1; k < C; ++k) key = key_max(key, smem.cta_keys[k]);
                    }
                }
            }
            if (is_leader && threadIdx.x == 0) {
                if (Tp > 1 && p.forced_tokens != nullptr && has_bulk) {
                    std::uint64_t g_word = 0ull;
                    TokenId ftok = -1;
                    const int st = merge_row_key_with_forced_vote<Tp>(
                        p.exchange, cluster_id, key, local_ftok, g_word, ftok);
                    if (st == 1) {
                        p.next_tokens[row] = ftok;
                        smem.v_done = 0;
                    } else if (st == 2) {
                        smem.v_done = 2;
                    } else if (gumbel_word_needs_shift(g_word)) {
                        smem.v_done = 3;
                    } else {
                        p.next_tokens[row] = decode_exchange_token_strict(g_word, total_vocab);
                        smem.v_done = 0;
                    }
                } else {
                    const std::uint64_t g_word = merge_row_key_word<Tp>(p.exchange, row, key);
                    if (gumbel_word_needs_shift(g_word)) {
                        smem.v_done = 3;
                    } else {
                        p.next_tokens[row] = decode_exchange_token_strict(g_word, total_vocab);
                        smem.v_done = 0;
                    }
                }
            }
            __syncthreads();
            if constexpr (C > 1) cluster.sync();
            const int action = cluster_read_from_leader<C>(cluster, is_leader, &smem.v_done);
            __syncthreads();
            if constexpr (C > 1) cluster.sync();
            if (action == 2) {
                if (!mask_prepared) {
                    mask = prepare_row_mask_ctx(
                        any_gram_active, p.grammar_bitmask, p.bitmask_stride_words, p.bitmask_is_sharded, gram_cap,
                        p.grammar_active, gram_act_cap, g_idx, p.dynamic_banned_tokens, dban_cap, req,
                        vec_begin, vec_end, p.logits.vocab_begin, p.logits.width, smem_bm, kBmWords,
                        smem.row_gram_active, smem.bm_warp_pop);
                    mask_prepared = true;
                }
                if (local_ftok >= 0) {
                    key = scan_row_masked<kThreads, kUnroll>(
                        row_f4, vec_begin, vec_end, p.logits.vocab_begin, score, mask);
                    key = cta_key_max<kThreads>(key, smem.warp_keys);
                    if constexpr (C > 1) {
                        if (threadIdx.x == 0) cluster.map_shared_rank(smem.cta_keys, 0)[c_rank] = key;
                        __syncwarp();
                        cluster.sync();
                        if (is_leader && threadIdx.x == 0) {
#pragma unroll
                            for (int k = 1; k < C; ++k) key = key_max(key, smem.cta_keys[k]);
                        }
                    }
                }
                if (is_leader && threadIdx.x == 0) {
                    const std::uint64_t g_word = merge_row_key_word<Tp>(p.exchange, row, key);
                    if (gumbel_word_needs_shift(g_word)) {
                        smem.v_done = 3;
                    } else {
                        p.next_tokens[row] = decode_exchange_token_strict(g_word, total_vocab);
                        smem.v_done = 0;
                    }
                }
                __syncthreads();
                if constexpr (C > 1) cluster.sync();
            }
            const int shift_action = (action == 3)
                ? 3
                : ((action == 2) ? cluster_read_from_leader<C>(cluster, is_leader, &smem.v_done) : 0);
            if (action == 2) {
                __syncthreads();
                if constexpr (C > 1) cluster.sync();
            }
            if (shift_action == 3) {
                const RowScore raw_score{};
                std::uint64_t rkey = scan_row_masked<kThreads, kUnroll>(
                    row_f4, vec_begin, vec_end, p.logits.vocab_begin, raw_score, mask);
                rkey = cta_key_max<kThreads>(rkey, smem.warp_keys);
                if constexpr (C > 1) {
                    if (threadIdx.x == 0) cluster.map_shared_rank(smem.cta_keys, 0)[c_rank] = rkey;
                    __syncwarp();
                    cluster.sync();
                    if (is_leader && threadIdx.x == 0) {
#pragma unroll
                        for (int k = 1; k < C; ++k) rkey = key_max(rkey, smem.cta_keys[k]);
                    }
                }
                if (is_leader && threadIdx.x == 0) {
                    const std::uint64_t g_rword = merge_row_key_word<Tp>(p.exchange, row, rkey);
                    const TokenId rtok = decode_exchange_token_strict(g_rword, total_vocab);
                    smem.fast_s_max = (rtok >= 0)
                        ? unorder_score(static_cast<std::uint32_t>(g_rword >> 32))
                        : -CUDART_INF_F;
                    smem.v_done = (rtok >= 0) ? 1 : 0;
                }
                __syncthreads();
                if constexpr (C > 1) cluster.sync();
                const int has_rmax = cluster_read_from_leader<C>(cluster, is_leader, &smem.v_done);
                const float rmax = cluster_read_from_leader<C>(cluster, is_leader, &smem.fast_s_max);
                __syncthreads();
                if constexpr (C > 1) cluster.sync();
                if (has_rmax == 0) {
                    if (is_leader && threadIdx.x == 0) p.next_tokens[row] = kEmptySupportSentinel;
                } else {
                    score.has_shift = true;
                    score.raw_shift = rmax;
                    std::uint64_t skey = scan_row_masked<kThreads, kUnroll>(
                        row_f4, vec_begin, vec_end, p.logits.vocab_begin, score, mask);
                    skey = cta_key_max<kThreads>(skey, smem.warp_keys);
                    if constexpr (C > 1) {
                        if (threadIdx.x == 0) cluster.map_shared_rank(smem.cta_keys, 0)[c_rank] = skey;
                        __syncwarp();
                        cluster.sync();
                        if (is_leader && threadIdx.x == 0) {
#pragma unroll
                            for (int k = 1; k < C; ++k) skey = key_max(skey, smem.cta_keys[k]);
                        }
                    }
                    if (is_leader && threadIdx.x == 0) {
                        const std::uint64_t g_sword = merge_row_key_word<Tp>(p.exchange, row, skey);
                        p.next_tokens[row] = decode_exchange_token_strict(g_sword, total_vocab);
                    }
                }
                __syncthreads();
                if constexpr (C > 1) cluster.sync();
            }
            continue;
        }

        if (greedy) {
            // Greedy with optional filtered_probs_out (one-hot at argmax).
            const RowScore gscore{};
            std::uint64_t key = scan_row_masked<kThreads, kUnroll>(row_f4, vec_begin, vec_end, p.logits.vocab_begin, gscore, mask);
            key = cta_key_max<kThreads>(key, smem.warp_keys);
            if constexpr (C > 1) {
                if (threadIdx.x == 0) cluster.map_shared_rank(smem.cta_keys, 0)[c_rank] = key;
                __syncwarp();
                cluster.sync();
                if (is_leader && threadIdx.x == 0) {
#pragma unroll
                    for (int k = 1; k < C; ++k) key = key_max(key, smem.cta_keys[k]);
                }
            }
            if (is_leader && threadIdx.x == 0) {
                const std::uint64_t g_word = merge_row_key_word<Tp>(p.exchange, row, key);
                const TokenId tok = decode_exchange_token_strict(g_word);
                p.next_tokens[row] = tok;
                smem.v_accepted = static_cast<std::uint32_t>(tok);
            }
            __syncthreads();
            if constexpr (C > 1) cluster.sync();
            if (prob_row != nullptr) {
                const TokenId chosen = static_cast<TokenId>(
                    (C > 1 && !is_leader) ? *cluster.map_shared_rank(&smem.v_accepted, 0) : smem.v_accepted);
                for (int vec = vec_begin + static_cast<int>(threadIdx.x); vec < vec_end; vec += kThreads) {
                    const int id0 = p.logits.vocab_begin + 4 * vec;
                    reinterpret_cast<float4*>(prob_row)[vec] = make_float4(
                        (id0 + 0 == chosen) ? 1.0f : 0.0f, (id0 + 1 == chosen) ? 1.0f : 0.0f,
                        (id0 + 2 == chosen) ? 1.0f : 0.0f, (id0 + 3 == chosen) ? 1.0f : 0.0f);
                }
            }
            __syncthreads();
            if constexpr (C > 1) cluster.sync();
            continue;
        }

        // Filtered stochastic sampling (top_k / min_p / top_p).
        const float temp = fmaxf(t_raw, kMinTemperature);
        const std::uint64_t seed = p.rng_seeds ? p.rng_seeds[req] : 0ull;
        const std::uint32_t round = p.rng_counters ? static_cast<std::uint32_t>(p.rng_counters[req]) : 0u;
        const std::uint32_t pos = p.positions ? p.positions[req] : 0u;

        // Single-pass fast Top-K / nucleus path (1 HBM read + 1 Bulk HX RTT, fused forced-token vote).
        if (can_fast &&
            try_fast_filtered_support<C, Tp>(
                cluster, smem, p.exchange, cluster_id, row_f4, vec_begin, vec_end, p.logits.vocab_begin,
                temp, tk, tp_val, mp_val, false, false, empty_lse(), -CUDART_INF_F, 0, -1, mask, local_ftok)) {
            if (is_leader) {
                if (smem.row_forced_tok >= 0) {
                    if (threadIdx.x == 0) p.next_tokens[row] = smem.row_forced_tok;
                } else {
                    const std::uint32_t n_kept = smem.fast_n_kept;
                    const float fast_s_max = smem.fast_s_max;
                    std::uint64_t best = kEmptyKey;
                    if (threadIdx.x < n_kept) {
                        const std::uint64_t ck = smem.cand_keys[threadIdx.x];
                        const std::uint32_t tok = key_token(ck);
                        const float s = unorder_score(static_cast<std::uint32_t>(ck >> 32));
                        const Philox4 words = philox4x32_10(tok >> 2, pos, kDomainTarget, round, seed);
                        const float gs = __fadd_rn(__fsub_rn(s, fast_s_max), gumbel_from_word(words.v[tok & 3u]));
                        best = make_key(__float_as_uint(gs), tok);
                    }
                    best = cta_key_max<kThreads>(best, smem.warp_keys);
                    if (threadIdx.x == 0) {
                        p.next_tokens[row] = decode_key_token_strict(best, total_vocab);
                    }
                }
            }
            __syncthreads();
            if constexpr (C > 1) cluster.sync();
            continue;
        }
        if (!mask_prepared) {
            mask = prepare_row_mask_ctx(
                any_gram_active, p.grammar_bitmask, p.bitmask_stride_words, p.bitmask_is_sharded, gram_cap,
                p.grammar_active, gram_act_cap, g_idx, p.dynamic_banned_tokens, dban_cap, req,
                vec_begin, vec_end, p.logits.vocab_begin, p.logits.width, smem_bm, kBmWords,
                smem.row_gram_active, smem.bm_warp_pop);
            mask_prepared = true;
        }

        const bool reuse_fast_p1 = can_fast && (smem.fast_fallback == 2u);
        const SupportInfo sup = find_filtered_support<C, Tp>(
            cluster, smem, p.exchange, row, row_f4, vec_begin, vec_end, p.logits.vocab_begin, p.logits.width,
            temp, tk, tp_val, mp_val, mask, cluster_id, reuse_fast_p1);

        if (sup.all_nonfinite) {
            if (is_leader && threadIdx.x == 0) {
                p.next_tokens[row] = kEmptySupportSentinel;
            }
            if (prob_row != nullptr) {
                for (int vec = vec_begin + static_cast<int>(threadIdx.x); vec < vec_end; vec += kThreads) {
                    reinterpret_cast<float4*>(prob_row)[vec] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
            __syncthreads();
            if constexpr (C > 1) cluster.sync();
            continue;
        }

        const std::uint32_t base_tie = sup.rank_tie_prefix + sup.cta_tie_prefix;
        const std::uint32_t tie_budget = (sup.has_tie && sup.tie_keep_count > base_tie)
            ? (sup.tie_keep_count - base_tie)
            : 0u;
        const bool partial_tie_cta = (sup.has_tie != 0u) && (tie_budget > 0u) && (tie_budget < sup.cta_tie_count);
        const bool keep_all_ties_cta = (sup.has_tie == 0u) || (tie_budget >= sup.cta_tie_count);
        const float inv_z = (sup.z_final > 0.0f) ? __fdiv_rn(1.0f, sup.z_final) : 0.0f;

        std::uint64_t best = kEmptyKey;
        if (smem.local_compacted && !partial_tie_cta && prob_row == nullptr && sup.cutoff_ord >= smem.compact_lo) {
            // Fast SMEM-only Gumbel sampling over compacted candidates (zero global logit reads!).
            const std::uint32_t n_c = smem.cand_count;
            for (std::uint32_t idx = threadIdx.x; idx < n_c; idx += kThreads) {
                const std::uint32_t ord = smem.cand_ord[idx];
                if (ord >= sup.cutoff_ord && (!sup.has_tie || ord > sup.tie_ord || keep_all_ties_cta)) {
                    const float w = smem.cand_w[idx];
                    if (!sup.use_min_p || w >= sup.min_p) {
                        const std::uint32_t tok = smem.cand_id[idx];
                        const float s = unorder_score(ord);
                        const Philox4 words = philox4x32_10(tok >> 2, pos, kDomainTarget, round, seed);
                        const float g_score = __fadd_rn(__fsub_rn(s, sup.s_max), gumbel_from_word(words.v[tok & 3u]));
                        best = key_max(best, make_key(__float_as_uint(g_score), tok));
                    }
                }
            }
        } else if (!partial_tie_cta) {
            for (int base = vec_begin; base < vec_end; base += kThreads * kUnroll) {
                float4 v[kUnroll];
#pragma unroll
                for (int u = 0; u < kUnroll; ++u) {
                    const int vec = base + u * kThreads + static_cast<int>(threadIdx.x);
                    if (vec < vec_end) v[u] = load_logits_masked(row_f4, vec, p.logits.vocab_begin, mask);
                }
#pragma unroll
                for (int u = 0; u < kUnroll; ++u) {
                    const int vec = base + u * kThreads + static_cast<int>(threadIdx.x);
                    if (vec < vec_end) {
                        const std::uint32_t id0 = static_cast<std::uint32_t>(p.logits.vocab_begin + 4 * vec);
                        const float vals[4] = {v[u].x, v[u].y, v[u].z, v[u].w};
                        float s_arr[4];
                        std::uint32_t kept_mask = 0u;
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float s = scaled_logit_shifted(vals[i], sup.has_shift != 0u, sup.raw_shift, temp);
                            s_arr[i] = s;
                            if (isfinite(s)) {
                                const std::uint32_t ord = ordered_score(__float_as_uint(s));
                                if (ord >= sup.cutoff_ord &&
                                    (!sup.has_tie || ord > sup.tie_ord || keep_all_ties_cta)) {
                                    if (!sup.use_min_p || expf(s - sup.s_max) >= sup.min_p) {
                                        kept_mask |= (1u << i);
                                    }
                                }
                            }
                        }
                        if (kept_mask != 0u) {
                            const Philox4 words = philox4x32_10(id0 >> 2, pos, kDomainTarget, round, seed);
                            float pr[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                if (kept_mask & (1u << i)) {
                                    const float g_score = __fadd_rn(__fsub_rn(s_arr[i], sup.s_max), gumbel_from_word(words.v[i]));
                                    best = key_max(best, make_key(__float_as_uint(g_score), id0 + i));
                                    if (prob_row != nullptr) pr[i] = expf(s_arr[i] - sup.s_max) * inv_z;
                                }
                            }
                            if (prob_row != nullptr) {
                                reinterpret_cast<float4*>(prob_row)[vec] = make_float4(pr[0], pr[1], pr[2], pr[3]);
                            }
                        } else if (prob_row != nullptr) {
                            reinterpret_cast<float4*>(prob_row)[vec] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        }
                    }
                }
            }
        } else {
            // Exact ascending tie budget inside this single CTA.
            std::uint32_t running_ties = 0u;
            for (int base = vec_begin; base < vec_end; base += kThreads) {
                const int vec = base + static_cast<int>(threadIdx.x);
                const bool valid = (vec < vec_end);
                float4 val = valid ? load_logits_masked(row_f4, vec, p.logits.vocab_begin, mask)
                                   : make_float4(-CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F);
                const float vals[4] = {val.x, val.y, val.z, val.w};
                std::uint32_t eq_mask = 0u;
                std::uint32_t my_eq = 0u;
                float s_arr[4];
                std::uint32_t ord_arr[4];
                if (valid) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        s_arr[i] = scaled_logit_shifted(vals[i], sup.has_shift != 0u, sup.raw_shift, temp);
                        ord_arr[i] = isfinite(s_arr[i]) ? ordered_score(__float_as_uint(s_arr[i])) : 0u;
                        if (isfinite(s_arr[i]) && ord_arr[i] == sup.tie_ord &&
                            (!sup.use_min_p || expf(s_arr[i] - sup.s_max) >= sup.min_p)) {
                            eq_mask |= (1u << i);
                            my_eq += 1u;
                        }
                    }
                }
                std::uint32_t chunk_total = 0u;
                const std::uint32_t pref = running_ties + cta_partial_tie_prefix<C>(smem, my_eq, chunk_total);
                running_ties += chunk_total;
                if (valid) {
                    const std::uint32_t id0 = static_cast<std::uint32_t>(p.logits.vocab_begin + 4 * vec);
                    const Philox4 words = philox4x32_10(id0 >> 2, pos, kDomainTarget, round, seed);
                    std::uint32_t tie_idx = pref;
                    float pr[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        bool kept = false;
                        if (eq_mask & (1u << i)) {
                            kept = (tie_idx < tie_budget);
                            tie_idx += 1u;
                        } else if (isfinite(s_arr[i]) && ord_arr[i] > sup.tie_ord &&
                                   (!sup.use_min_p || expf(s_arr[i] - sup.s_max) >= sup.min_p)) {
                            kept = true;
                        }
                        if (kept) {
                            const float g_score = __fadd_rn(__fsub_rn(s_arr[i], sup.s_max), gumbel_from_word(words.v[i]));
                            best = key_max(best, make_key(__float_as_uint(g_score), id0 + i));
                            if (prob_row != nullptr) pr[i] = expf(s_arr[i] - sup.s_max) * inv_z;
                        }
                    }
                    if (prob_row != nullptr) {
                        reinterpret_cast<float4*>(prob_row)[vec] = make_float4(pr[0], pr[1], pr[2], pr[3]);
                    }
                }
            }
        }

        best = cta_key_max<kThreads>(best, smem.warp_keys);
        if constexpr (C > 1) {
            if (threadIdx.x == 0) cluster.map_shared_rank(smem.cta_keys, 0)[c_rank] = best;
            __syncwarp();
            cluster.sync();
            if (is_leader && threadIdx.x == 0) {
#pragma unroll
                for (int k = 1; k < C; ++k) best = key_max(best, smem.cta_keys[k]);
            }
        }
        if (is_leader && threadIdx.x == 0) {
            p.next_tokens[row] = decode_exchange_token_strict(merge_row_key_word<Tp>(p.exchange, row, best));
        }
        __syncthreads();
        if constexpr (C > 1) cluster.sync();
    }
    if constexpr (C > 1) cluster.sync();
}

// ------------------------------------------------ Kernel 3: Sharded Filtered SpecVerify

__device__ __forceinline__ bool verify_row_is_constrained(
    const VerifyFilteredParams& p, bool any_gram_active, std::uint32_t row, std::uint32_t b,
    std::int32_t total_vocab) {
    if (!any_gram_active) return false;
    const std::uint32_t g_idx = resolve_grammar_idx(p.grammar_row_map, p.bitmask_per_row ? row : b);
    const std::uint32_t base_gram_cap = p.bitmask_per_row ? p.row_capacity : p.request_capacity;
    const std::uint32_t gram_cap = p.grammar_capacity ? p.grammar_capacity : base_gram_cap;
    const std::uint32_t dban_cap = p.dynamic_banned_capacity ? p.dynamic_banned_capacity : p.request_capacity;
    const bool gram_on = (p.grammar_bitmask != nullptr) && (g_idx < gram_cap) &&
                         (p.grammar_active == nullptr || p.grammar_active[g_idx] != 0u);
    const bool forced_on =
        validate_forced_token_scalar(
            any_gram_active, p.forced_tokens, gram_cap, p.grammar_active, gram_cap,
            g_idx, total_vocab, p.dynamic_banned_tokens, dban_cap, b) >= 0;
    return gram_on || forced_on;
}

template <int C, int Tp>
__device__ __noinline__ void rescan_q_logits_shifted(
    cg::cluster_group& cluster, FilteredSharedMem<C>& smem,
    const HeadExchangeView& hx, std::uint32_t row,
    const float* q_row_f, int vec_begin, int vec_end,
    std::int32_t vocab_begin, float t_draft,
    bool owns_x, std::int32_t x_local, int owner,
    LogSumExp& io_global_lse_q, float& io_q_x,
    bool& out_has_shift_q, float& out_raw_shift_q) {
    const int c_rank = static_cast<int>(cluster.block_rank());
    const bool is_leader = (c_rank == 0);
    const float4* q_row_f4 = reinterpret_cast<const float4*>(q_row_f);

    std::uint64_t rkey = scan_row_finite_raw_max<kThreads, 2>(q_row_f4, vec_begin, vec_end, vocab_begin);
    rkey = cta_key_max<kThreads>(rkey, smem.warp_keys);
    if constexpr (C > 1) {
        if (threadIdx.x == 0) cluster.map_shared_rank(smem.cta_keys, 0)[c_rank] = rkey;
        __syncwarp();
        cluster.sync();
        if (is_leader && threadIdx.x == 0) {
#pragma unroll
            for (int k = 1; k < C; ++k) rkey = key_max(rkey, smem.cta_keys[k]);
        }
    }
    if (is_leader && threadIdx.x == 0) {
        const std::uint64_t g_rword = merge_row_key_word<Tp>(hx, row, rkey);
        const std::uint32_t r_ord = exchange_score(g_rword);
        if (r_ord > 0u && r_ord < 0xffffffffu) {
            smem.v_q_tmp_shift = unorder_score(r_ord);
            smem.v_q_shift_state = 2;
        } else {
            smem.v_q_tmp_shift = 0.0f;
            smem.v_q_shift_state = 0;
        }
    }
    __syncthreads();
    if constexpr (C > 1) cluster.sync();
    const int do_rescan = cluster_read_from_leader<C>(cluster, is_leader, &smem.v_q_shift_state);
    const float raw_shift_q = cluster_read_from_leader<C>(cluster, is_leader, &smem.v_q_tmp_shift);
    __syncthreads();
    if constexpr (C > 1) cluster.sync();
    if (do_rescan == 2) {
        out_has_shift_q = true;
        out_raw_shift_q = raw_shift_q;
        LogSumExp mine_q = empty_lse();
        for (int base = vec_begin; base < vec_end; base += kThreads * 2) {
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int vec = base + u * kThreads + static_cast<int>(threadIdx.x);
                if (vec < vec_end) {
                    const float4 vq = load_logits(q_row_f4 + vec);
                    const float vals[4] = {vq.x, vq.y, vq.z, vq.w};
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float sq = scaled_logit_shifted(vals[i], true, raw_shift_q, t_draft);
                        mine_q = merge_lse(mine_q, {sq, sq == -CUDART_INF_F ? 0.0f : 1.0f});
                    }
                }
            }
        }
        LogSumExp local_lse_q = cta_merge_lse<kThreads>(mine_q, smem.warp_lse);
        if constexpr (C > 1) {
            if (threadIdx.x == 0 && !is_leader) {
                cluster.map_shared_rank(smem.cta_lse, 0)[c_rank] = local_lse_q;
            }
            __syncwarp();
            cluster.sync();
            asm volatile("" ::: "memory");
            if (is_leader && threadIdx.x == 0) {
#pragma unroll
                for (int k = 1; k < C; ++k) local_lse_q = merge_lse(local_lse_q, smem.cta_lse[k]);
            }
        }
        if (is_leader && threadIdx.x == 0) {
            const float local_sq_x = owns_x
                ? scaled_logit_shifted(q_row_f[x_local], true, raw_shift_q, t_draft)
                : -CUDART_INF_F;
            LogSumExp g_lse_q = empty_lse();
            if constexpr (Tp > 1) {
                float max_q_arr[Tp], sum_q_arr[Tp], sq_arr[Tp];
                exchange_float_allgather<Tp>(hx, row, local_lse_q.max, max_q_arr);
                exchange_float_allgather<Tp>(hx, row, local_lse_q.sumexp, sum_q_arr);
                exchange_float_allgather<Tp>(hx, row, local_sq_x, sq_arr);
#pragma unroll
                for (int q = 0; q < Tp; ++q) g_lse_q = merge_lse(g_lse_q, {max_q_arr[q], sum_q_arr[q]});
                const float s_q_x = (owner >= 0 && owner < Tp) ? sq_arr[owner] : -CUDART_INF_F;
                io_global_lse_q = g_lse_q;
                io_q_x = prob_from_lse(s_q_x, g_lse_q);
            } else {
                io_global_lse_q = local_lse_q;
                io_q_x = prob_from_lse(local_sq_x, local_lse_q);
            }
        }
        __syncthreads();
        if constexpr (C > 1) cluster.sync();
    }
}

template <int C, int Tp>
__global__ void __launch_bounds__(kThreads)
verify_stochastic_filtered_kernel(const __grid_constant__ VerifyFilteredParams p) {
    constexpr int kBmWords = bitmask_smem_words<C, Tp>();
    __shared__ FilteredSharedMem<C> smem;
    __shared__ alignas(16) std::uint32_t smem_bm[kBmWords];
    cg::cluster_group cluster = cg::this_cluster();
    const int c_rank = static_cast<int>(cluster.block_rank());
    const bool is_leader = (c_rank == 0);
    const std::uint32_t cluster_id = blockIdx.x / C;

    if constexpr (C > 1) cluster_arrive();
    pdl_wait();
    pdl_trigger();
    if constexpr (C > 1) cluster_wait();

    const bool any_gram_active = acquire_grammar_bitmask_fence(
        p.bitmask_ready_seq, p.bitmask_expected_seq, p.bitmask_expected_seq_dev,
        p.any_grammar_active_dev, p.exchange, smem.gram_fence_flag);

    const std::uint32_t raw_req_count = *p.request_count;
    if (raw_req_count > p.request_capacity) __trap();
    const std::uint32_t req_count = raw_req_count;
    // Deterministically clear padded request slots so every [0, request_capacity) entry is written each step.
    if (blockIdx.x == 0 && p.trigger_fired_out != nullptr) {
        for (std::uint32_t b = req_count + threadIdx.x; b < p.request_capacity; b += kThreads) {
            p.trigger_fired_out[b] = 0u;
        }
    }
    const std::uint32_t num_clusters = gridDim.x / C;
    const int vectors = p.logits.width / 4;
    const int vec_begin = static_cast<int>(static_cast<long long>(vectors) * c_rank / C);
    const int vec_end = static_cast<int>(static_cast<long long>(vectors) * (c_rank + 1) / C);
    const std::int32_t total_vocab = p.logits.width * Tp;
    const std::uint32_t base_gram_cap = p.bitmask_per_row ? p.row_capacity : p.request_capacity;
    const std::uint32_t gram_cap = p.grammar_capacity ? p.grammar_capacity : base_gram_cap;
    const std::uint32_t dban_cap = p.dynamic_banned_capacity ? p.dynamic_banned_capacity : p.request_capacity;
    const std::uint32_t q_slab_cap = p.q_logits_slab_capacity ? p.q_logits_slab_capacity : p.request_capacity;
    const std::size_t q_row_stride =
        p.q_logits_row_stride ? p.q_logits_row_stride : static_cast<std::size_t>(p.logits.width);

    for (std::uint32_t b = blockIdx.x / C; b < req_count; b += num_clusters) {
        if (p.active_req_mask != nullptr && p.active_req_mask[b] == 0) continue;
        const QuerySpan span = p.query_spans[b];
        if (span.row_count == 0u) {
            if (is_leader && threadIdx.x == 0 && p.trigger_fired_out != nullptr) p.trigger_fired_out[b] = 0u;
            continue;
        }
        if (span.row_begin >= p.row_capacity || span.row_count > p.row_capacity - span.row_begin) __trap();
        const std::uint32_t m = span.row_count - 1u;
        if (m > p.draft_tokens.row_stride) __trap();
        const float t_req_raw = p.temperatures ? p.temperatures[b] : 0.0f;
        const std::int32_t tk = p.top_k ? p.top_k[b] : 0;
        const float tp_val = p.top_p ? p.top_p[b] : 1.0f;
        const float mp_val = p.min_p ? p.min_p[b] : 0.0f;
        const bool is_greedy = (t_req_raw <= 0.0f) || (tk == 1);
        const float t_req = is_greedy ? 0.0f : fmaxf(t_req_raw, kMinTemperature);
        const TokenId guard = (p.trigger_guard_tokens != nullptr) ? p.trigger_guard_tokens[b] : -1;

        if (is_leader && threadIdx.x == 0) {
            smem.v_done = 0;
            smem.v_accepted = m;
            smem.v_forced_tok = -1;
            smem.v_lse_q = empty_lse();
            smem.v_has_shift_q = 0;
            smem.v_raw_shift_q = 0.0f;
            smem.v_q_shift_state = 0;
            smem.v_q_tmp_shift = 0.0f;
        }
        __syncthreads();
        if constexpr (C > 1) cluster.sync();

        if (is_greedy) {
            const RowScore greedy{};
            TokenId chosen = 0;
            std::uint32_t accepted = m;
            std::uint8_t fired = 0u;
            for (std::uint32_t j = 0; j <= m; ++j) {
                const std::uint32_t row = span.row_begin + j;
                const std::uint32_t g_idx = resolve_grammar_idx(p.grammar_row_map, p.bitmask_per_row ? row : b);
                const TokenId forced_tok = load_valid_forced_token<C, Tp>(
                    cluster, p.exchange, row, any_gram_active, p.forced_tokens, gram_cap,
                    p.grammar_active, gram_cap, g_idx, total_vocab,
                    p.dynamic_banned_tokens, dban_cap, b, smem.row_forced_tok);
                TokenId y_j = forced_tok;
                if (forced_tok < 0) {
                    const RowMaskCtx mask = prepare_row_mask_ctx(
                        any_gram_active, p.grammar_bitmask, p.bitmask_stride_words, p.bitmask_is_sharded, gram_cap,
                        p.grammar_active, gram_cap, g_idx, p.dynamic_banned_tokens, dban_cap, b,
                        vec_begin, vec_end, p.logits.vocab_begin, p.logits.width, smem_bm, kBmWords,
                        smem.row_gram_active, smem.bm_warp_pop);
                    const float4* row_f4 = reinterpret_cast<const float4*>(
                        p.logits.data + static_cast<std::size_t>(row) * p.logits.row_stride);
                    std::uint64_t key =
                        scan_row_masked<kThreads, kUnroll>(row_f4, vec_begin, vec_end, p.logits.vocab_begin, greedy, mask);
                    key = cta_key_max<kThreads>(key, smem.warp_keys);
                    if constexpr (C > 1) {
                        if (threadIdx.x == 0) cluster.map_shared_rank(smem.cta_keys, 0)[c_rank] = key;
                        __syncwarp();
                        cluster.sync();
                        if (is_leader && threadIdx.x == 0) {
#pragma unroll
                            for (int k = 1; k < C; ++k) key = key_max(key, smem.cta_keys[k]);
                        }
                    }
                    if (is_leader && threadIdx.x == 0) {
                        const std::uint64_t g_word = merge_row_key_word<Tp>(p.exchange, row, key);
                        y_j = decode_exchange_token_strict(g_word);
                    }
                    __syncthreads();
                    if constexpr (C > 1) cluster.sync();
                }
                if (is_leader && threadIdx.x == 0) {
                    const bool row_gram =
                        (forced_tok >= 0) || verify_row_is_constrained(p, any_gram_active, row, b, total_vocab);
                    if (j < m) {
                        if (y_j < 0 || y_j != p.draft_tokens.row(b)[j]) {
                            accepted = j;
                            chosen = y_j;
                            fired = (guard >= 0 && y_j == guard && !row_gram) ? 1u : 0u;
                            smem.v_done = 1;
                        } else if (guard >= 0 && y_j == guard && !row_gram) {
                            accepted = j;
                            chosen = guard;
                            fired = 1u;
                            smem.v_done = 1;
                        }
                    } else {
                        accepted = m;
                        chosen = y_j;
                        fired = (guard >= 0 && y_j == guard && !row_gram) ? 1u : 0u;
                        smem.v_done = 1;
                    }
                }
                __syncthreads();
                if constexpr (C > 1) cluster.sync();
                const int done = (C > 1 && !is_leader) ? *cluster.map_shared_rank(&smem.v_done, 0) : smem.v_done;
                __syncthreads();
                if constexpr (C > 1) cluster.sync();
                if (done != 0) break;
            }
            if (is_leader && threadIdx.x == 0) {
                p.accepted_counts[b] = accepted;
                p.sampled_tokens[b] = chosen;
                if (p.trigger_fired_out != nullptr) p.trigger_fired_out[b] = fired;
                if (p.rng_counters != nullptr) p.rng_counters[b] += 1ull;
            }
            __syncthreads();
            if constexpr (C > 1) cluster.sync();
            continue;
        }

        // Filtered stochastic speculative verify.
        // Without accessible q_logits, full-vocab residual q(v) is unavailable; degrade cleanly to
        // Dirac-delta draft distribution (t_draft = 0.0f) matching ops.py reference behavior.
        const float t_draft_raw = p.draft_temperatures ? p.draft_temperatures[b] : -1.0f;
        const bool has_valid_q_logits = (p.q_logits != nullptr) && (b < q_slab_cap);
        const float t_draft =
            has_valid_q_logits ? markov_detail::effective_temperature(t_req_raw, t_draft_raw) : 0.0f;
        if (t_draft > 0.0f) {
            if (m > p.q_logits_req_stride_steps) __trap();
            if (p.q_stats != nullptr && m > p.q_stats_req_stride_steps) __trap();
        }
        const std::uint64_t seed = p.rng_seeds ? p.rng_seeds[b] : 0ull;
        const std::uint32_t round = p.rng_counters ? static_cast<std::uint32_t>(p.rng_counters[b]) : 0u;

        SupportInfo rej_sup{};
        RowMaskCtx rej_mask{};
        for (std::uint32_t j = 0; j < m; ++j) {
            const std::uint32_t row = span.row_begin + j;
            const std::uint32_t g_idx = resolve_grammar_idx(p.grammar_row_map, p.bitmask_per_row ? row : b);
            const TokenId x = p.draft_tokens.row(b)[j];

            // Forced-token fast-path on draft step j: validated bounds + dynamic bans + TP consensus!
            const TokenId forced_tok = load_valid_forced_token<C, Tp>(
                cluster, p.exchange, row, any_gram_active, p.forced_tokens, gram_cap,
                p.grammar_active, gram_cap, g_idx, total_vocab,
                p.dynamic_banned_tokens, dban_cap, b, smem.row_forced_tok);
            if (forced_tok >= 0) {
                if (x == forced_tok) {
                    __syncthreads();
                    if constexpr (C > 1) cluster.sync();
                    continue;
                }
                if (is_leader && threadIdx.x == 0) {
                    smem.v_done = 3;
                    smem.v_accepted = j;
                    smem.v_forced_tok = forced_tok;
                }
                __syncthreads();
                if constexpr (C > 1) cluster.sync();
                break;
            }

            const RowMaskCtx mask = prepare_row_mask_ctx(
                any_gram_active, p.grammar_bitmask, p.bitmask_stride_words, p.bitmask_is_sharded, gram_cap,
                p.grammar_active, gram_cap, g_idx, p.dynamic_banned_tokens, dban_cap, b,
                vec_begin, vec_end, p.logits.vocab_begin, p.logits.width, smem_bm, kBmWords,
                smem.row_gram_active, smem.bm_warp_pop);
            const float* p_row_f = p.logits.data + static_cast<std::size_t>(row) * p.logits.row_stride;
            const float4* p_row_f4 = reinterpret_cast<const float4*>(p_row_f);

            const SupportInfo sup = find_filtered_support<C, Tp>(
                cluster, smem, p.exchange, row, p_row_f4, vec_begin, vec_end, p.logits.vocab_begin, p.logits.width, t_req, tk, tp_val, mp_val, mask);

            // Compute exact p_j(x) on the owning rank.
            const bool owns_x = (x >= p.logits.vocab_begin && x < p.logits.vocab_begin + p.logits.width);
            const bool x_allowed =
                owns_x && is_global_token_allowed_direct(
                              p.grammar_bitmask, p.bitmask_stride_words, p.bitmask_is_sharded,
                              g_idx, p.logits.vocab_begin, x, mask);
            std::uint32_t local_ties_before_x = 0u;
            if (x_allowed && sup.has_tie && !sup.all_nonfinite) {
                const float sx = scaled_logit_shifted(p_row_f[x - p.logits.vocab_begin], sup.has_shift != 0u, sup.raw_shift, t_req);
                if (isfinite(sx) && ordered_score(__float_as_uint(sx)) == sup.tie_ord) {
                    const int x_local = x - p.logits.vocab_begin;
                    const int col_begin = vec_begin * 4;
                    const int col_end = min(vec_end * 4, x_local);
                    std::uint32_t my_cnt = 0u;
                    for (int c = col_begin + static_cast<int>(threadIdx.x); c < col_end; c += kThreads) {
                        if (!is_token_allowed(mask, c, p.logits.vocab_begin + c)) continue;
                        const float sv = scaled_logit_shifted(p_row_f[c], sup.has_shift != 0u, sup.raw_shift, t_req);
                        if (isfinite(sv) && ordered_score(__float_as_uint(sv)) == sup.tie_ord &&
                            (!sup.use_min_p || expf(sv - sup.s_max) >= sup.min_p)) {
                            my_cnt += 1u;
                        }
                    }
                    float df = 0.0f;
                    std::uint32_t cta_c = 0u;
                    cta_sum_f32_u32<kThreads>(0.0f, my_cnt, smem.warp_f32, smem.warp_u32, df, cta_c);
                    if (threadIdx.x == 0) {
                        cluster_write_leader_slot<C>(cluster, c_rank, smem.cta_eq, cta_c);
                    }
                    __syncthreads();
                    if constexpr (C > 1) cluster.sync();
                    asm volatile("" ::: "memory");
                    if (is_leader && threadIdx.x == 0) {
                        for (int k = 0; k < C; ++k) local_ties_before_x += smem.cta_eq[k];
                    }
                    __syncthreads();
                    if constexpr (C > 1) cluster.sync();
                }
            }

            // Compute draft q LSE if needed.
            LogSumExp local_lse_q = empty_lse();
            float local_sq_x = -CUDART_INF_F;
            if (t_draft > 0.0f) {
                if (p.q_stats != nullptr) {
                    if (is_leader && threadIdx.x == 0) {
                        const float* qs = p.q_stats + (static_cast<std::size_t>(b) * p.q_stats_req_stride_steps + j) * 3;
                        local_lse_q = {qs[0], qs[1]};
                        local_sq_x = qs[2];
                    }
                } else if (p.q_logits != nullptr) {
                    const float* q_row_f =
                        p.q_logits + (static_cast<std::size_t>(b) * p.q_logits_req_stride_steps + j) * q_row_stride;
                    const float4* q_row_f4 = reinterpret_cast<const float4*>(q_row_f);
                    LogSumExp mine_q = empty_lse();
                    int my_q_ovf = 0;
                    for (int base = vec_begin; base < vec_end; base += kThreads * kUnroll) {
                        float4 vq[kUnroll];
#pragma unroll
                        for (int u = 0; u < kUnroll; ++u) {
                            const int vec = base + u * kThreads + static_cast<int>(threadIdx.x);
                            if (vec < vec_end) vq[u] = load_logits(q_row_f4 + vec);
                        }
#pragma unroll
                        for (int u = 0; u < kUnroll; ++u) {
                            const int vec = base + u * kThreads + static_cast<int>(threadIdx.x);
                            if (vec < vec_end) {
                                const float vals[4] = {vq[u].x, vq[u].y, vq[u].z, vq[u].w};
#pragma unroll
                                for (int i = 0; i < 4; ++i) {
                                    const float xv = vals[i];
                                    const float sq = isfinite(xv) ? __fdiv_rn(xv, t_draft) : xv;
                                    if (isfinite(xv) && !isfinite(sq)) {
                                        my_q_ovf = 1;
                                    } else {
                                        mine_q = merge_lse(mine_q, {sq, sq == -CUDART_INF_F ? 0.0f : 1.0f});
                                    }
                                }
                            }
                        }
                    }
                    const int cta_q_ovf = __syncthreads_or(my_q_ovf);
                    local_lse_q = cta_merge_lse<kThreads>(mine_q, smem.warp_lse);
                    if (threadIdx.x == 0 && cta_q_ovf != 0) local_lse_q = {-CUDART_INF_F, -1.0f};
                    if constexpr (C > 1) {
                        if (threadIdx.x == 0 && !is_leader) {
                            cluster.map_shared_rank(smem.cta_lse, 0)[c_rank] = local_lse_q;
                        }
                        __syncwarp();
                        cluster.sync();
                        asm volatile("" ::: "memory");
                        if (is_leader && threadIdx.x == 0) {
                            bool any_q_ovf_c = (local_lse_q.sumexp < 0.0f);
#pragma unroll
                            for (int k = 1; k < C; ++k) {
                                if (smem.cta_lse[k].sumexp < 0.0f) {
                                    any_q_ovf_c = true;
                                } else if (!any_q_ovf_c) {
                                    local_lse_q = merge_lse(local_lse_q, smem.cta_lse[k]);
                                }
                            }
                            if (any_q_ovf_c) local_lse_q = {-CUDART_INF_F, -1.0f};
                        }
                    }
                    if (is_leader && threadIdx.x == 0 && owns_x) {
                        const float raw_qx = q_row_f[x - p.logits.vocab_begin];
                        local_sq_x = isfinite(raw_qx) ? __fdiv_rn(raw_qx, t_draft) : raw_qx;
                    }
                }
            }

            float p_x = 0.0f;
            LogSumExp global_lse_q = empty_lse();
            float q_x = 1.0f;
            const int owner = (Tp == 1)
                ? (owns_x ? 0 : -1)
                : ((x >= 0 && x < p.logits.width * Tp) ? (x / p.logits.width) : -1);
            if (is_leader && threadIdx.x == 0) {
                float local_px = 0.0f;
                if (x_allowed && !sup.all_nonfinite && sup.z_final > 0.0f) {
                    const float sx = scaled_logit_shifted(p_row_f[x - p.logits.vocab_begin], sup.has_shift != 0u, sup.raw_shift, t_req);
                    if (isfinite(sx)) {
                        const std::uint32_t ordx = ordered_score(__float_as_uint(sx));
                        bool kept = false;
                        if (ordx >= sup.cutoff_ord) {
                            const float wx = expf(sx - sup.s_max);
                            if (!sup.use_min_p || wx >= sup.min_p) {
                                if (!sup.has_tie || ordx > sup.tie_ord) {
                                    kept = true;
                                } else {
                                    kept = (sup.rank_tie_prefix + local_ties_before_x < sup.tie_keep_count);
                                }
                                if (kept) local_px = __fdiv_rn(wx, sup.z_final);
                            }
                        }
                    }
                }

                float px_arr[Tp];
                exchange_float_allgather<Tp>(p.exchange, row, local_px, px_arr);
                p_x = (owner >= 0 && owner < Tp) ? px_arr[owner] : 0.0f;

                bool any_q_ovf = false;
                float s_q_x = -CUDART_INF_F;
                if (t_draft > 0.0f) {
                    float max_q_arr[Tp], sum_q_arr[Tp], sq_arr[Tp];
                    exchange_float_allgather<Tp>(p.exchange, row, local_lse_q.max, max_q_arr);
                    exchange_float_allgather<Tp>(p.exchange, row, local_lse_q.sumexp, sum_q_arr);
                    exchange_float_allgather<Tp>(p.exchange, row, local_sq_x, sq_arr);
#pragma unroll
                    for (int q = 0; q < Tp; ++q) {
                        if (sum_q_arr[q] < 0.0f) {
                            any_q_ovf = true;
                        } else if (!any_q_ovf) {
                            global_lse_q = merge_lse(global_lse_q, {max_q_arr[q], sum_q_arr[q]});
                        }
                    }
                    s_q_x = (owner >= 0 && owner < Tp) ? sq_arr[owner] : -CUDART_INF_F;
                    q_x = prob_from_lse(s_q_x, global_lse_q);
                }

                const bool need_q_shift =
                    (t_draft > 0.0f && p.q_logits != nullptr) &&
                    (any_q_ovf ||
                     (p.q_stats != nullptr
                          ? q_stats_needs_rescan(global_lse_q, s_q_x)
                          : ((global_lse_q.sumexp > 0.0f) &&
                             (!isfinite(global_lse_q.max) || fabsf(global_lse_q.max) > kUnshiftedGumbelLimit))));
                smem.v_q_shift_state = need_q_shift ? 1 : 0;
            }
            __syncthreads();
            if constexpr (C > 1) cluster.sync();
            const int need_q_shift = cluster_read_from_leader<C>(cluster, is_leader, &smem.v_q_shift_state);
            __syncthreads();
            if constexpr (C > 1) cluster.sync();
            bool row_has_shift_q = false;
            float row_raw_shift_q = 0.0f;
            if (need_q_shift != 0) {
                const float* q_row_f =
                    p.q_logits + (static_cast<std::size_t>(b) * p.q_logits_req_stride_steps + j) * q_row_stride;
                rescan_q_logits_shifted<C, Tp>(
                    cluster, smem, p.exchange, row, q_row_f, vec_begin, vec_end,
                    p.logits.vocab_begin, t_draft, owns_x, x - p.logits.vocab_begin, owner,
                    global_lse_q, q_x, row_has_shift_q, row_raw_shift_q);
            }
            if (is_leader && threadIdx.x == 0) {
                const Philox4 coin_words =
                    philox4x32_10(j, span.first_position + 1u + j, kDomainAccept, round, seed);
                const float u = uniform_from_word(coin_words.v[0]);
                const bool accept = !sup.all_nonfinite && (u * q_x < p_x);
                if (!accept) {
                    smem.v_done = 1;
                    smem.v_accepted = j;
                    smem.v_lse_q = global_lse_q;
                    smem.v_has_shift_q = row_has_shift_q ? 1 : 0;
                    smem.v_raw_shift_q = row_raw_shift_q;
                } else if (guard >= 0 && x == guard && !verify_row_is_constrained(p, any_gram_active, row, b, total_vocab)) {
                    smem.v_done = 2;
                    smem.v_accepted = j;
                }
            }
            __syncthreads();
            if constexpr (C > 1) cluster.sync();
            const int done = (C > 1 && !is_leader) ? *cluster.map_shared_rank(&smem.v_done, 0) : smem.v_done;
            __syncthreads();
            if constexpr (C > 1) cluster.sync();
            if (done != 0) {
                rej_sup = sup;
                rej_mask = mask;
                break;
            }
        }

        // Round 2: correction (residual max(p_a - q_a, 0) with filtered target fallback) or bonus token.
        const int v_done_final =
            (C > 1 && !is_leader) ? *cluster.map_shared_rank(&smem.v_done, 0) : smem.v_done;
        const std::uint32_t accepted =
            (C > 1 && !is_leader) ? *cluster.map_shared_rank(&smem.v_accepted, 0) : smem.v_accepted;
        if constexpr (C > 1) cluster.sync();

        if (v_done_final == 2) {
            if (is_leader && threadIdx.x == 0) {
                p.accepted_counts[b] = accepted;
                p.sampled_tokens[b] = guard;
                if (p.trigger_fired_out != nullptr) p.trigger_fired_out[b] = 1u;
                if (p.rng_counters != nullptr) p.rng_counters[b] += 1ull;
            }
            __syncthreads();
            if constexpr (C > 1) cluster.sync();
            continue;
        }
        if (v_done_final == 3) {
            if (is_leader && threadIdx.x == 0) {
                p.accepted_counts[b] = accepted;
                p.sampled_tokens[b] = smem.v_forced_tok;
                if (p.trigger_fired_out != nullptr) p.trigger_fired_out[b] = 0u;
                if (p.rng_counters != nullptr) p.rng_counters[b] += 1ull;
            }
            __syncthreads();
            if constexpr (C > 1) cluster.sync();
            continue;
        }

        const std::uint32_t row_a = span.row_begin + accepted;
        const std::uint32_t pos_a = span.first_position + 1u + accepted;
        const float4* p_row = reinterpret_cast<const float4*>(
            p.logits.data + static_cast<std::size_t>(row_a) * p.logits.row_stride);

        if (accepted < m) {
            const LogSumExp lse_q =
                (C > 1 && !is_leader) ? *cluster.map_shared_rank(&smem.v_lse_q, 0) : smem.v_lse_q;
            const bool has_shift_q =
                (((C > 1 && !is_leader) ? *cluster.map_shared_rank(&smem.v_has_shift_q, 0) : smem.v_has_shift_q) != 0);
            const float raw_shift_q =
                (C > 1 && !is_leader) ? *cluster.map_shared_rank(&smem.v_raw_shift_q, 0) : smem.v_raw_shift_q;
            if constexpr (C > 1) cluster.sync();
            const TokenId x_a = p.draft_tokens.row(b)[accepted];
            const float4* q_row = (t_draft > 0.0f && p.q_logits != nullptr)
                ? reinterpret_cast<const float4*>(
                      p.q_logits + (static_cast<std::size_t>(b) * p.q_logits_req_stride_steps + accepted) * q_row_stride)
                : nullptr;

            const SupportInfo& sup = rej_sup;
            if (sup.all_nonfinite) {
                if (is_leader && threadIdx.x == 0) {
                    p.accepted_counts[b] = accepted;
                    p.sampled_tokens[b] = kEmptySupportSentinel;
                    if (p.trigger_fired_out != nullptr) p.trigger_fired_out[b] = 0u;
                    if (p.rng_counters != nullptr) p.rng_counters[b] += 1ull;
                }
                __syncthreads();
                if constexpr (C > 1) cluster.sync();
                continue;
            }
            const std::uint32_t base_tie = sup.rank_tie_prefix + sup.cta_tie_prefix;
            const std::uint32_t tie_budget = (sup.has_tie && sup.tie_keep_count > base_tie)
                ? (sup.tie_keep_count - base_tie)
                : 0u;
            const bool partial_tie_cta = (sup.has_tie != 0u) && (tie_budget > 0u) && (tie_budget < sup.cta_tie_count);
            const bool keep_all_ties_cta = (sup.has_tie == 0u) || (tie_budget >= sup.cta_tie_count);
            const float inv_z = (sup.z_final > 0.0f) ? __fdiv_rn(1.0f, sup.z_final) : 0.0f;

            std::uint64_t best_res = kEmptyKey;
            std::uint64_t best_fb = kEmptyKey;

            if (!partial_tie_cta) {
                for (int base = vec_begin; base < vec_end; base += kThreads * kUnroll) {
                    float4 vp[kUnroll], vq[kUnroll];
#pragma unroll
                    for (int u = 0; u < kUnroll; ++u) {
                        const int vec = base + u * kThreads + static_cast<int>(threadIdx.x);
                        if (vec < vec_end) {
                            vp[u] = load_logits_masked(p_row, vec, p.logits.vocab_begin, rej_mask);
                            vq[u] = (q_row != nullptr) ? load_logits(q_row + vec)
                                                       : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        }
                    }
#pragma unroll
                    for (int u = 0; u < kUnroll; ++u) {
                        const int vec = base + u * kThreads + static_cast<int>(threadIdx.x);
                        if (vec < vec_end) {
                            const std::uint32_t id0 = static_cast<std::uint32_t>(p.logits.vocab_begin + 4 * vec);
                            const Philox4 words = philox4x32_10(id0 >> 2, pos_a, kDomainTarget, round, seed);
                            const float lp[4] = {vp[u].x, vp[u].y, vp[u].z, vp[u].w};
                            const float lq[4] = {vq[u].x, vq[u].y, vq[u].z, vq[u].w};
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                const std::uint32_t tok = id0 + i;
                                const float g = gumbel_from_word(words.v[i]);
                                const float sp = scaled_logit_shifted(lp[i], sup.has_shift != 0u, sup.raw_shift, t_req);
                                bool kept = false;
                                float pv = 0.0f;
                                if (!sup.all_nonfinite && isfinite(sp)) {
                                    const std::uint32_t ord = ordered_score(__float_as_uint(sp));
                                    if (ord >= sup.cutoff_ord &&
                                        (!sup.has_tie || ord > sup.tie_ord || keep_all_ties_cta)) {
                                        const float wv = expf(sp - sup.s_max);
                                        if (!sup.use_min_p || wv >= sup.min_p) {
                                            kept = true;
                                            pv = wv * inv_z;
                                        }
                                    }
                                }
                                float qv = 0.0f;
                                if (t_draft == 0.0f) {
                                    qv = (static_cast<TokenId>(tok) == x_a) ? 1.0f : 0.0f;
                                } else if (q_row != nullptr) {
                                    qv = prob_from_lse(scaled_logit_shifted(lq[i], has_shift_q, raw_shift_q, t_draft), lse_q);
                                }
                                const float diff = pv - qv;
                                const float res_score = (diff > 0.0f) ? __fadd_rn(logf(diff), g) : -CUDART_INF_F;
                                const float fb_score = kept ? __fadd_rn(__fsub_rn(sp, sup.s_max), g) : -CUDART_INF_F;
                                best_res = key_max(best_res, make_key(__float_as_uint(res_score), tok));
                                best_fb = key_max(best_fb, make_key(__float_as_uint(fb_score), tok));
                            }
                        }
                    }
                }
            } else {
                std::uint32_t running_ties = 0u;
                for (int base = vec_begin; base < vec_end; base += kThreads) {
                    const int vec = base + static_cast<int>(threadIdx.x);
                    const bool valid = (vec < vec_end);
                    float4 vp = valid ? load_logits_masked(p_row, vec, p.logits.vocab_begin, rej_mask)
                                      : make_float4(-CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F);
                    float4 vq = (valid && q_row != nullptr) ? load_logits(q_row + vec) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    const float lp[4] = {vp.x, vp.y, vp.z, vp.w};
                    const float lq[4] = {vq.x, vq.y, vq.z, vq.w};
                    std::uint32_t eq_mask = 0u, my_eq = 0u;
                    float s_arr[4];
                    std::uint32_t ord_arr[4];
                    if (valid) {
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            s_arr[i] = scaled_logit_shifted(lp[i], sup.has_shift != 0u, sup.raw_shift, t_req);
                            ord_arr[i] = isfinite(s_arr[i]) ? ordered_score(__float_as_uint(s_arr[i])) : 0u;
                            if (isfinite(s_arr[i]) && ord_arr[i] == sup.tie_ord &&
                                (!sup.use_min_p || expf(s_arr[i] - sup.s_max) >= sup.min_p)) {
                                eq_mask |= (1u << i);
                                my_eq += 1u;
                            }
                        }
                    }
                    std::uint32_t chunk_total = 0u;
                    const std::uint32_t pref = running_ties + cta_partial_tie_prefix<C>(smem, my_eq, chunk_total);
                    running_ties += chunk_total;
                    if (valid) {
                        const std::uint32_t id0 = static_cast<std::uint32_t>(p.logits.vocab_begin + 4 * vec);
                        const Philox4 words = philox4x32_10(id0 >> 2, pos_a, kDomainTarget, round, seed);
                        std::uint32_t tie_idx = pref;
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const std::uint32_t tok = id0 + i;
                            const float g = gumbel_from_word(words.v[i]);
                            bool kept = false;
                            if (eq_mask & (1u << i)) {
                                kept = (tie_idx < tie_budget);
                                tie_idx += 1u;
                            } else if (isfinite(s_arr[i]) && ord_arr[i] > sup.tie_ord &&
                                       (!sup.use_min_p || expf(s_arr[i] - sup.s_max) >= sup.min_p)) {
                                kept = true;
                            }
                            const float pv = kept ? (expf(s_arr[i] - sup.s_max) * inv_z) : 0.0f;
                            float qv = 0.0f;
                            if (t_draft == 0.0f) {
                                qv = (static_cast<TokenId>(tok) == x_a) ? 1.0f : 0.0f;
                            } else if (q_row != nullptr) {
                                qv = prob_from_lse(scaled_logit_shifted(lq[i], has_shift_q, raw_shift_q, t_draft), lse_q);
                            }
                            const float diff = pv - qv;
                            const float res_score = (diff > 0.0f) ? __fadd_rn(logf(diff), g) : -CUDART_INF_F;
                            const float fb_score = kept ? __fadd_rn(__fsub_rn(s_arr[i], sup.s_max), g) : -CUDART_INF_F;
                            best_res = key_max(best_res, make_key(__float_as_uint(res_score), tok));
                            best_fb = key_max(best_fb, make_key(__float_as_uint(fb_score), tok));
                        }
                    }
                }
            }

            best_res = cta_key_max<kThreads>(best_res, smem.warp_keys);
            best_fb = cta_key_max<kThreads>(best_fb, smem.warp_keys2);
            if constexpr (C > 1) {
                if (threadIdx.x == 0) {
                    cluster.map_shared_rank(smem.cta_keys, 0)[c_rank] = best_res;
                    cluster.map_shared_rank(smem.cta_keys2, 0)[c_rank] = best_fb;
                }
                __syncwarp();
                cluster.sync();
                if (is_leader && threadIdx.x == 0) {
#pragma unroll
                    for (int k = 1; k < C; ++k) {
                        best_res = key_max(best_res, smem.cta_keys[k]);
                        best_fb = key_max(best_fb, smem.cta_keys2[k]);
                    }
                }
            }
            if (is_leader && threadIdx.x == 0) {
                std::uint64_t res_word = 0ull, fb_word = 0ull;
                merge_row_key_word_pair<Tp>(p.exchange, row_a, cluster_id, best_res, best_fb, res_word, fb_word);
                TokenId chosen = decode_exchange_token_strict(res_word);
                if (chosen < 0) chosen = decode_exchange_token_strict(fb_word);
                p.accepted_counts[b] = accepted;
                p.sampled_tokens[b] = chosen;
                if (p.trigger_fired_out != nullptr) {
                    p.trigger_fired_out[b] =
                        (guard >= 0 && chosen == guard &&
                         !verify_row_is_constrained(p, any_gram_active, row_a, b, total_vocab))
                            ? 1u
                            : 0u;
                }
                if (p.rng_counters != nullptr) p.rng_counters[b] += 1ull;
            }
        } else {
            // Bonus token from filtered target distribution on row_a = span.row_begin + m.
            const std::uint32_t g_idx_a = resolve_grammar_idx(p.grammar_row_map, p.bitmask_per_row ? row_a : b);
            const TokenId forced_bonus = load_valid_forced_token<C, Tp>(
                cluster, p.exchange, row_a, any_gram_active, p.forced_tokens, gram_cap,
                p.grammar_active, gram_cap, g_idx_a, total_vocab,
                p.dynamic_banned_tokens, dban_cap, b, smem.row_forced_tok);
            if (forced_bonus >= 0) {
                if (is_leader && threadIdx.x == 0) {
                    p.accepted_counts[b] = m;
                    p.sampled_tokens[b] = forced_bonus;
                    if (p.trigger_fired_out != nullptr) p.trigger_fired_out[b] = 0u;
                    if (p.rng_counters != nullptr) p.rng_counters[b] += 1ull;
                }
                __syncthreads();
                if constexpr (C > 1) cluster.sync();
                continue;
            }
            const RowMaskCtx b_mask = prepare_row_mask_ctx(
                any_gram_active, p.grammar_bitmask, p.bitmask_stride_words, p.bitmask_is_sharded, gram_cap,
                p.grammar_active, gram_cap, g_idx_a, p.dynamic_banned_tokens, dban_cap, b,
                vec_begin, vec_end, p.logits.vocab_begin, p.logits.width, smem_bm, kBmWords,
                smem.row_gram_active, smem.bm_warp_pop);
            const SupportInfo b_sup = find_filtered_support<C, Tp>(
                cluster, smem, p.exchange, row_a, p_row, vec_begin, vec_end, p.logits.vocab_begin, p.logits.width, t_req, tk, tp_val, mp_val, b_mask);
            if (b_sup.all_nonfinite) {
                if (is_leader && threadIdx.x == 0) {
                    p.accepted_counts[b] = m;
                    p.sampled_tokens[b] = kEmptySupportSentinel;
                    if (p.trigger_fired_out != nullptr) p.trigger_fired_out[b] = 0u;
                    if (p.rng_counters != nullptr) p.rng_counters[b] += 1ull;
                }
                __syncthreads();
                if constexpr (C > 1) cluster.sync();
                continue;
            }
            std::uint64_t best = kEmptyKey;
            {
                const std::uint32_t base_tie = b_sup.rank_tie_prefix + b_sup.cta_tie_prefix;
                const std::uint32_t tie_budget = (b_sup.has_tie && b_sup.tie_keep_count > base_tie)
                    ? (b_sup.tie_keep_count - base_tie)
                    : 0u;
                const bool partial_tie_cta =
                    (b_sup.has_tie != 0u) && (tie_budget > 0u) && (tie_budget < b_sup.cta_tie_count);
                const bool keep_all_ties_cta = (b_sup.has_tie == 0u) || (tie_budget >= b_sup.cta_tie_count);
                if (!partial_tie_cta) {
                    for (int base = vec_begin; base < vec_end; base += kThreads * kUnroll) {
                        float4 v[kUnroll];
#pragma unroll
                        for (int u = 0; u < kUnroll; ++u) {
                            const int vec = base + u * kThreads + static_cast<int>(threadIdx.x);
                            if (vec < vec_end) v[u] = load_logits_masked(p_row, vec, p.logits.vocab_begin, b_mask);
                        }
#pragma unroll
                        for (int u = 0; u < kUnroll; ++u) {
                            const int vec = base + u * kThreads + static_cast<int>(threadIdx.x);
                            if (vec < vec_end) {
                                const std::uint32_t id0 = static_cast<std::uint32_t>(p.logits.vocab_begin + 4 * vec);
                                const Philox4 words = philox4x32_10(id0 >> 2, pos_a, kDomainTarget, round, seed);
                                const float vals[4] = {v[u].x, v[u].y, v[u].z, v[u].w};
#pragma unroll
                                for (int i = 0; i < 4; ++i) {
                                    const float s = scaled_logit_shifted(vals[i], b_sup.has_shift != 0u, b_sup.raw_shift, t_req);
                                    if (isfinite(s)) {
                                        const std::uint32_t ord = ordered_score(__float_as_uint(s));
                                        if (ord >= b_sup.cutoff_ord &&
                                            (!b_sup.has_tie || ord > b_sup.tie_ord || keep_all_ties_cta) &&
                                            (!b_sup.use_min_p || expf(s - b_sup.s_max) >= b_sup.min_p)) {
                                            const float gs = __fadd_rn(__fsub_rn(s, b_sup.s_max), gumbel_from_word(words.v[i]));
                                            best = key_max(best, make_key(__float_as_uint(gs), id0 + i));
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else {
                    std::uint32_t running_ties = 0u;
                    for (int base = vec_begin; base < vec_end; base += kThreads) {
                        const int vec = base + static_cast<int>(threadIdx.x);
                        const bool valid = (vec < vec_end);
                        float4 val = valid ? load_logits_masked(p_row, vec, p.logits.vocab_begin, b_mask)
                                           : make_float4(-CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F);
                        const float vals[4] = {val.x, val.y, val.z, val.w};
                        std::uint32_t eq_mask = 0u, my_eq = 0u;
                        float s_arr[4];
                        std::uint32_t ord_arr[4];
                        if (valid) {
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                s_arr[i] = scaled_logit_shifted(vals[i], b_sup.has_shift != 0u, b_sup.raw_shift, t_req);
                                ord_arr[i] = isfinite(s_arr[i]) ? ordered_score(__float_as_uint(s_arr[i])) : 0u;
                                if (isfinite(s_arr[i]) && ord_arr[i] == b_sup.tie_ord &&
                                    (!b_sup.use_min_p || expf(s_arr[i] - b_sup.s_max) >= b_sup.min_p)) {
                                    eq_mask |= (1u << i);
                                    my_eq += 1u;
                                }
                            }
                        }
                        std::uint32_t chunk_total = 0u;
                        const std::uint32_t pref = running_ties + cta_partial_tie_prefix<C>(smem, my_eq, chunk_total);
                        running_ties += chunk_total;
                        if (valid) {
                            const std::uint32_t id0 = static_cast<std::uint32_t>(p.logits.vocab_begin + 4 * vec);
                            const Philox4 words = philox4x32_10(id0 >> 2, pos_a, kDomainTarget, round, seed);
                            std::uint32_t tie_idx = pref;
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                bool kept = false;
                                if (eq_mask & (1u << i)) {
                                    kept = (tie_idx < tie_budget);
                                    tie_idx += 1u;
                                } else if (isfinite(s_arr[i]) && ord_arr[i] > b_sup.tie_ord &&
                                           (!b_sup.use_min_p || expf(s_arr[i] - b_sup.s_max) >= b_sup.min_p)) {
                                    kept = true;
                                }
                                if (kept) {
                                    const float gs = __fadd_rn(__fsub_rn(s_arr[i], b_sup.s_max), gumbel_from_word(words.v[i]));
                                    best = key_max(best, make_key(__float_as_uint(gs), id0 + i));
                                }
                            }
                        }
                    }
                }
            }
            best = cta_key_max<kThreads>(best, smem.warp_keys);
            if constexpr (C > 1) {
                if (threadIdx.x == 0) cluster.map_shared_rank(smem.cta_keys, 0)[c_rank] = best;
                __syncwarp();
                cluster.sync();
                if (is_leader && threadIdx.x == 0) {
#pragma unroll
                    for (int k = 1; k < C; ++k) best = key_max(best, smem.cta_keys[k]);
                }
            }
            if (is_leader && threadIdx.x == 0) {
                const TokenId chosen = decode_exchange_token_strict(merge_row_key_word<Tp>(p.exchange, row_a, best));
                p.accepted_counts[b] = m;
                p.sampled_tokens[b] = chosen;
                if (p.trigger_fired_out != nullptr) {
                    p.trigger_fired_out[b] =
                        (guard >= 0 && chosen == guard &&
                         !verify_row_is_constrained(p, any_gram_active, row_a, b, total_vocab))
                            ? 1u
                            : 0u;
                }
                if (p.rng_counters != nullptr) p.rng_counters[b] += 1ull;
            }
        }
        __syncthreads();
        if constexpr (C > 1) cluster.sync();
    }
    if constexpr (C > 1) cluster.sync();
}

// ------------------------------------------------ Kernel 3B: 2-Phase Parallel B*(K+1) Filtered SpecVerify

struct alignas(16) VerifyRowSummary {
    SupportInfo sup;
    LogSumExp lse_q;
    TokenId bonus_tok;
    std::uint8_t accept;
    std::uint8_t forced;            // 1 => deterministic forced_tok in bonus_tok (skip Phase 2 residual!)
    std::uint16_t fast_kept_count;  // > 0 => Phase 2 uses ep.fast_kept[task * kFastTopKMax] (ZERO target_logits reads!)
    float raw_shift_q;
    std::uint8_t has_shift_q;
    std::uint8_t pad[3];
};

struct VerifyFilteredExParams {
    VerifyFilteredParams p;
    std::uint32_t max_qlen = kMaxVerifyWidth;
    const std::int32_t* q_logits_slot_ids = nullptr;  // optional [request_capacity] -> workspace slab slot
    VerifyRowSummary* row_summaries = nullptr;        // [request_capacity * max_qlen]
    FastKeptItem* fast_kept = nullptr;                // [request_capacity * max_qlen * kFastTopKMax]
    // Precomputed global finite row max ordered_score [row_capacity] (optional, 0 = none).
    const std::uint32_t* g_raw_max_ord = nullptr;
    std::uint32_t* g_raw_max_ord_buf = nullptr;
    std::uint32_t g_raw_max_cap = 0u;
    // Decoupled fallback buffers (used when C=1 Phase 1 defers slow rows to a C=4 DSM cluster kernel).
    std::uint32_t* fallback_flags = nullptr;          // [total_tasks]: 0=done, 1=full, 2=reuse_p1, 3=reuse_p1+hist0
    std::uint32_t* fallback_tasks = nullptr;          // [total_tasks]: ascending compacted task IDs
    std::uint32_t* fallback_count = nullptr;          // [1]: compacted count F
    float* fallback_s_max = nullptr;                  // [total_tasks]
    float* fallback_z_final = nullptr;                // [total_tasks]
    float* fallback_hist_sum = nullptr;               // [total_tasks * 128]
    std::uint32_t* fallback_hist_cnt = nullptr;       // [total_tasks * 128]
};

// 1-shot TP AllGather of per-row finite max ordered_score [row_capacity] over HX bulk_inbox.
// Packs 2 rows per uint64_t (128 threads -> 256 rows/CTA; <= 3 CTAs for T <= 640).
template <int Tp>
__global__ void __launch_bounds__(128)
allgather_row_max_ord_kernel(const __grid_constant__ VerifyFilteredExParams ep) {
    const HeadExchangeView& hx = ep.p.exchange;
    const std::uint32_t row_cap = min(ep.p.row_capacity, ep.g_raw_max_cap);
    const std::uint32_t cid = blockIdx.x;
    const std::uint32_t tid = threadIdx.x;

    pdl_wait();

    for (std::uint32_t base = cid * 256u; base < row_cap; base += gridDim.x * 256u) {
        const std::uint32_t r0 = base + tid * 2u;
        const std::uint32_t r1 = r0 + 1u;
        const std::uint32_t lv0 = (r0 < row_cap) ? ep.p.local_row_max_ord[r0] : 0u;
        const std::uint32_t lv1 = (r1 < row_cap) ? ep.p.local_row_max_ord[r1] : 0u;
        const std::uint64_t my_w = (static_cast<std::uint64_t>(lv1) << 32) | static_cast<std::uint64_t>(lv0);

        const std::uint32_t use = hx.bulk_uses[cid] + 1u;
        const std::uint32_t tag = use & ((1u << kExchangeTagBits) - 1u);
        const std::size_t phase_slot = (use & 1u) * static_cast<std::size_t>(hx.bulk_slot_capacity) + cid;
        const std::size_t my_off = (phase_slot * Tp + hx.rank) * kHeadExchangeBulkStrideWords;

#pragma unroll
        for (int q = 0; q < Tp; ++q) {
            if (q != hx.rank) {
                auto* dst = hx.bulk_inbox[q] + my_off + tid;
                asm volatile("st.relaxed.sys.global.u64 [%0], %1;" ::"l"(dst), "l"(my_w) : "memory");
            }
        }
        __syncthreads();

        if (tid == 0u) {
            const std::uint64_t fw = static_cast<std::uint64_t>(tag);
#pragma unroll
            for (int q = 0; q < Tp; ++q) {
                if (q != hx.rank) {
                    auto* fdst = hx.bulk_inbox[q] + my_off + (kHeadExchangeBulkStrideWords - 1u);
                    asm volatile("st.release.sys.global.u64 [%0], %1;" ::"l"(fdst), "l"(fw) : "memory");
                }
            }
            junction::xchg::SpinWatch watch;
            for (int q = 0; q < Tp; ++q) {
                if (q == hx.rank) continue;
                const std::size_t q_off = (phase_slot * Tp + q) * kHeadExchangeBulkStrideWords;
                const auto* fsrc = hx.bulk_inbox[hx.rank] + q_off + (kHeadExchangeBulkStrideWords - 1u);
                std::uint64_t seen;
                for (;;) {
                    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(seen) : "l"(fsrc) : "memory");
                    if (exchange_tag(seen) == tag) break;
                    watch.check(hx.arena, [&](bool timeout, unsigned long long now, unsigned long long elapsed) {
                        if (timeout) {
                            junction::xchg::wait_timeout(hx.arena, junction::kWaitHeadExchange, hx.rank, tag, q,
                                                         cid, exchange_tag(seen), now, elapsed);
                        }
                    });
                }
            }
            hx.bulk_uses[cid] = use;
        }
        __syncthreads();

        std::uint32_t g0 = 0u;
        std::uint32_t g1 = 0u;
#pragma unroll
        for (int q = 0; q < Tp; ++q) {
            std::uint64_t rw = my_w;
            if (q != hx.rank) {
                const std::size_t q_off = (phase_slot * Tp + q) * kHeadExchangeBulkStrideWords;
                rw = ld_sys_u64(hx.bulk_inbox[hx.rank] + q_off + tid);
            }
            const std::uint32_t q0 = static_cast<std::uint32_t>(rw);
            const std::uint32_t q1 = static_cast<std::uint32_t>(rw >> 32);
            if (q0 > g0) g0 = q0;
            if (q1 > g1) g1 = q1;
        }
        if (r0 < row_cap) ep.g_raw_max_ord_buf[r0] = g0;
        if (r1 < row_cap) ep.g_raw_max_ord_buf[r1] = g1;
        __syncthreads();
    }
    pdl_trigger();
}

// 1-CTA deterministic ascending compaction of deferred fallback tasks (identical order across all Tp ranks).
__global__ void __launch_bounds__(256)
compact_fallback_tasks_kernel(const __grid_constant__ VerifyFilteredExParams ep) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    pdl_wait();
    if (ep.p.active_req_mask != nullptr && ep.p.active_req_mask[ep.p.request_capacity] == 0) {
        if (tid == 0) *ep.fallback_count = 0u;
        return;
    }

    std::uint32_t raw_req_count = 0u;
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(raw_req_count) : "l"(ep.p.request_count) : "memory");
    const std::uint32_t req_count = min(raw_req_count, ep.p.request_capacity);
    const std::uint32_t total_tasks = req_count * ep.max_qlen;

    __shared__ std::uint32_t s_warp_cnt[8];
    __shared__ std::uint32_t s_warp_off[8];
    __shared__ std::uint32_t s_chunk_tot;

    std::uint32_t running = 0u;
    for (std::uint32_t base = 0u; base < total_tasks; base += 256u) {
        const std::uint32_t task = base + static_cast<std::uint32_t>(tid);
        const bool active = (task < total_tasks) && (ep.fallback_flags[task] != 0u);
        const unsigned mask = __ballot_sync(0xffffffffu, active);
        const std::uint32_t w_cnt = static_cast<std::uint32_t>(__popc(mask));
        const std::uint32_t l_off = static_cast<std::uint32_t>(__popc(mask & ((1u << lane) - 1u)));
        if (lane == 0) s_warp_cnt[warp] = w_cnt;
        __syncthreads();
        if (tid == 0) {
            std::uint32_t acc = 0u;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                s_warp_off[w] = acc;
                acc += s_warp_cnt[w];
            }
            s_chunk_tot = acc;
        }
        __syncthreads();
        if (active) {
            ep.fallback_tasks[running + s_warp_off[warp] + l_off] = task;
        }
        running += s_chunk_tot;
        __syncthreads();
    }
    if (tid == 0) {
        *ep.fallback_count = running;
    }
    __syncthreads();
    pdl_trigger();
}

// Outlined slow fallback path for verify_filtered_phase1_kernel (keeps hot entry kernel <= 128 regs
// so 2 CTAs/SM = 264 resident CTAs execute with zero stack spills).
template <int C, int Tp>
__device__ __noinline__ void verify_phase1_fallback_row(
    cg::cluster_group& cluster, FilteredSharedMem<C>& smem,
    const VerifyFilteredExParams& ep, std::uint32_t cluster_id,
    std::uint32_t task, std::uint32_t b, std::uint32_t j, std::uint32_t m,
    std::uint32_t row, std::uint32_t g_idx, const QuerySpan& span,
    const float* p_row_f, const float4* p_row_f4, int vec_begin, int vec_end,
    float t_req, std::int32_t tk, float tp_val, float mp_val,
    float t_draft, std::int32_t q_slot_b, bool has_valid_q_logits, std::size_t q_row_stride,
    std::uint64_t seed, std::uint32_t round, const RowMaskCtx& mask,
    bool has_bulk, bool reuse_fast_p1, bool precomputed_hist0 = false) {
    const VerifyFilteredParams& p = ep.p;
    const int c_rank = static_cast<int>(cluster.block_rank());
    const bool is_leader = (c_rank == 0);

    const SupportInfo sup = find_filtered_support<C, Tp>(
        cluster, smem, p.exchange, row, p_row_f4, vec_begin, vec_end, p.logits.vocab_begin, p.logits.width,
        t_req, tk, tp_val, mp_val, mask, cluster_id, reuse_fast_p1, precomputed_hist0);

    if (j < m) {
        const TokenId x = p.draft_tokens.row(b)[j];
        const bool owns_x = (x >= p.logits.vocab_begin && x < p.logits.vocab_begin + p.logits.width);
        const bool x_allowed =
            owns_x && is_global_token_allowed_direct(
                          p.grammar_bitmask, p.bitmask_stride_words, p.bitmask_is_sharded,
                          g_idx, p.logits.vocab_begin, x, mask);
        std::uint32_t local_ties_before_x = 0u;
        if (x_allowed && sup.has_tie && !sup.all_nonfinite) {
            const float sx = scaled_logit_shifted(p_row_f[x - p.logits.vocab_begin], sup.has_shift != 0u, sup.raw_shift, t_req);
            if (isfinite(sx) && ordered_score(__float_as_uint(sx)) == sup.tie_ord) {
                const int x_local = x - p.logits.vocab_begin;
                const int col_begin = vec_begin * 4;
                const int col_end = min(vec_end * 4, x_local);
                std::uint32_t my_cnt = 0u;
                for (int c = col_begin + static_cast<int>(threadIdx.x); c < col_end; c += kThreads) {
                    if (!is_token_allowed(mask, c, p.logits.vocab_begin + c)) continue;
                    const float sv = scaled_logit_shifted(p_row_f[c], sup.has_shift != 0u, sup.raw_shift, t_req);
                    if (isfinite(sv) && ordered_score(__float_as_uint(sv)) == sup.tie_ord &&
                        (!sup.use_min_p || expf(sv - sup.s_max) >= sup.min_p)) {
                        my_cnt += 1u;
                    }
                }
                float df = 0.0f;
                std::uint32_t cta_c = 0u;
                cta_sum_f32_u32<kThreads>(0.0f, my_cnt, smem.warp_f32, smem.warp_u32, df, cta_c);
                if (threadIdx.x == 0) {
                    cluster_write_leader_slot<C>(cluster, c_rank, smem.cta_eq, cta_c);
                }
                __syncthreads();
                if constexpr (C > 1) cluster.sync();
                asm volatile("" ::: "memory");
                if (is_leader && threadIdx.x == 0) {
                    for (int k = 0; k < C; ++k) local_ties_before_x += smem.cta_eq[k];
                }
                __syncthreads();
                if constexpr (C > 1) cluster.sync();
            }
        }

        LogSumExp local_lse_q = empty_lse();
        float local_sq_x = -CUDART_INF_F;
        if (t_draft > 0.0f) {
            if (p.q_stats != nullptr) {
                if (is_leader && threadIdx.x == 0) {
                    const float* qs = p.q_stats + (static_cast<std::size_t>(b) * p.q_stats_req_stride_steps + j) * 3;
                    local_lse_q = {qs[0], qs[1]};
                    local_sq_x = qs[2];
                }
            } else if (has_valid_q_logits) {
                const std::int32_t q_slot = q_slot_b;
                if (q_slot >= 0) {
                    const float* q_row_f =
                        p.q_logits + (static_cast<std::size_t>(q_slot) * p.q_logits_req_stride_steps + j) * q_row_stride;
                    const float4* q_row_f4 = reinterpret_cast<const float4*>(q_row_f);
                    LogSumExp mine_q = empty_lse();
                    int my_q_ovf = 0;
                    for (int base = vec_begin; base < vec_end; base += kThreads * 2) {
                        for (int u = 0; u < 2; ++u) {
                            const int vec = base + u * kThreads + static_cast<int>(threadIdx.x);
                            if (vec < vec_end) {
                                const float4 vq = load_logits(q_row_f4 + vec);
                                const float vals[4] = {vq.x, vq.y, vq.z, vq.w};
#pragma unroll
                                for (int i = 0; i < 4; ++i) {
                                    const float xv = vals[i];
                                    const float sq = isfinite(xv) ? __fdiv_rn(xv, t_draft) : xv;
                                    if (isfinite(xv) && !isfinite(sq)) {
                                        my_q_ovf = 1;
                                    } else if (sq != -CUDART_INF_F) {
                                        if (isnan(sq) || isinf(sq)) {
                                            mine_q = merge_lse(mine_q, {sq, 1.0f});
                                        } else {
                                            mine_q = fast_merge_lse_finite(mine_q, sq);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    const int cta_q_ovf = __syncthreads_or(my_q_ovf);
                    local_lse_q = cta_merge_lse<kThreads>(mine_q, smem.warp_lse);
                    if (threadIdx.x == 0 && cta_q_ovf != 0) local_lse_q = {-CUDART_INF_F, -1.0f};
                    if constexpr (C > 1) {
                        if (threadIdx.x == 0 && !is_leader) {
                            cluster.map_shared_rank(smem.cta_lse, 0)[c_rank] = local_lse_q;
                        }
                        __syncwarp();
                        cluster.sync();
                        asm volatile("" ::: "memory");
                        if (is_leader && threadIdx.x == 0) {
                            bool any_q_ovf_c = (local_lse_q.sumexp < 0.0f);
#pragma unroll
                            for (int k = 1; k < C; ++k) {
                                if (smem.cta_lse[k].sumexp < 0.0f) {
                                    any_q_ovf_c = true;
                                } else if (!any_q_ovf_c) {
                                    local_lse_q = merge_lse(local_lse_q, smem.cta_lse[k]);
                                }
                            }
                            if (any_q_ovf_c) local_lse_q = {-CUDART_INF_F, -1.0f};
                        }
                    }
                    if (is_leader && threadIdx.x == 0 && owns_x) {
                        const float raw_qx = q_row_f[x - p.logits.vocab_begin];
                        local_sq_x = isfinite(raw_qx) ? __fdiv_rn(raw_qx, t_draft) : raw_qx;
                    }
                }
            }
        }

        const int owner = (Tp == 1)
            ? (owns_x ? 0 : -1)
            : ((x >= 0 && x < p.logits.width * Tp) ? (x / p.logits.width) : -1);
        float p_x = 0.0f;
        LogSumExp global_lse_q = empty_lse();
        float q_x = 1.0f;
        if (is_leader && threadIdx.x == 0) {
            float local_px = 0.0f;
            if (x_allowed && !sup.all_nonfinite && sup.z_final > 0.0f) {
                const float sx = scaled_logit_shifted(p_row_f[x - p.logits.vocab_begin], sup.has_shift != 0u, sup.raw_shift, t_req);
                if (isfinite(sx)) {
                    const std::uint32_t ordx = ordered_score(__float_as_uint(sx));
                    bool kept = false;
                    if (ordx >= sup.cutoff_ord) {
                        const float wx = expf(sx - sup.s_max);
                        if (!sup.use_min_p || wx >= sup.min_p) {
                            if (!sup.has_tie || ordx > sup.tie_ord) {
                                kept = true;
                            } else {
                                kept = (sup.rank_tie_prefix + local_ties_before_x < sup.tie_keep_count);
                            }
                            if (kept) local_px = __fdiv_rn(wx, sup.z_final);
                        }
                    }
                }
            }

            p_x = (owner == p.exchange.rank || Tp == 1) ? local_px : 0.0f;

            bool any_q_ovf = false;
            float eff_sq_x = -CUDART_INF_F;
            if constexpr (Tp > 1) {
                if (has_bulk) {
                    // Single-RTT Bulk exchange of (local_px, local_sq_x, local_lse_q.max, local_lse_q.sumexp)!
                    const std::uint32_t use = p.exchange.bulk_uses[cluster_id] + 1u;
                    const std::uint32_t tag = use & ((1u << kExchangeTagBits) - 1u);
                    const std::size_t phase_slot =
                        (use & 1u) * static_cast<std::size_t>(p.exchange.bulk_slot_capacity) + cluster_id;
                    const std::size_t my_off = (phase_slot * Tp + p.exchange.rank) * kHeadExchangeBulkStrideWords;
                    const std::uint64_t w0 = (static_cast<std::uint64_t>(__float_as_uint(local_px)) << 32) |
                                             static_cast<std::uint64_t>(__float_as_uint(local_sq_x));
                    const std::uint64_t w1 = (static_cast<std::uint64_t>(__float_as_uint(local_lse_q.max)) << 32) |
                                             static_cast<std::uint64_t>(__float_as_uint(local_lse_q.sumexp));
                    const std::uint64_t fw = static_cast<std::uint64_t>(tag);
                    smem.peer_meta1[p.exchange.rank] = w1;
                    float g_sq_x = owns_x ? local_sq_x : -CUDART_INF_F;
#pragma unroll
                    for (int q = 0; q < Tp; ++q) {
                        if (q != p.exchange.rank) {
                            auto* dst = p.exchange.bulk_inbox[q] + my_off;
                            asm volatile("st.relaxed.sys.global.u64 [%0], %1;" ::"l"(dst + 0), "l"(w0) : "memory");
                            asm volatile("st.relaxed.sys.global.u64 [%0], %1;" ::"l"(dst + 1), "l"(w1) : "memory");
                            asm volatile("st.release.sys.global.u64 [%0], %1;" ::"l"(dst + (kHeadExchangeBulkStrideWords - 1u)),
                                         "l"(fw) : "memory");
                        }
                    }
                    junction::xchg::SpinWatch watch;
                    for (int q = 0; q < Tp; ++q) {
                        if (q == p.exchange.rank) continue;
                        const std::size_t q_off = (phase_slot * Tp + q) * kHeadExchangeBulkStrideWords;
                        const auto* qsrc = p.exchange.bulk_inbox[p.exchange.rank] + q_off;
                        std::uint64_t seen;
                        for (;;) {
                            asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                                         : "=l"(seen) : "l"(qsrc + (kHeadExchangeBulkStrideWords - 1u)) : "memory");
                            if (exchange_tag(seen) == tag) break;
                            watch.check(p.exchange.arena, [&](bool timeout, unsigned long long now, unsigned long long elapsed) {
                                if (timeout) {
                                    junction::xchg::wait_timeout(p.exchange.arena, junction::kWaitHeadExchange,
                                                                 p.exchange.rank, tag, q, cluster_id,
                                                                 exchange_tag(seen), now, elapsed);
                                }
                            });
                        }
                        const std::uint64_t rw0 = ld_sys_u64(qsrc + 0);
                        smem.peer_meta1[q] = ld_sys_u64(qsrc + 1);
                        if (q == owner) {
                            p_x = __uint_as_float(static_cast<std::uint32_t>(rw0 >> 32));
                            g_sq_x = __uint_as_float(static_cast<std::uint32_t>(rw0));
                        }
                    }
                    p.exchange.bulk_uses[cluster_id] = use;
                    if (owner < 0 || owner >= Tp) p_x = 0.0f;
                    if (t_draft > 0.0f) {
#pragma unroll
                        for (int q = 0; q < Tp; ++q) {
                            const std::uint64_t rw1 = smem.peer_meta1[q];
                            const float qs = __uint_as_float(static_cast<std::uint32_t>(rw1));
                            if (qs < 0.0f) {
                                any_q_ovf = true;
                            } else if (!any_q_ovf) {
                                global_lse_q = merge_lse(global_lse_q, {__uint_as_float(static_cast<std::uint32_t>(rw1 >> 32)), qs});
                            }
                        }
                        eff_sq_x = (owner >= 0 && owner < Tp) ? g_sq_x : -CUDART_INF_F;
                        q_x = prob_from_lse(eff_sq_x, global_lse_q);
                    }
                } else {
                    float px_arr[Tp];
                    exchange_float_allgather<Tp>(p.exchange, row, local_px, px_arr);
                    p_x = (owner >= 0 && owner < Tp) ? px_arr[owner] : 0.0f;
                    if (t_draft > 0.0f) {
                        float max_q_arr[Tp], sum_q_arr[Tp], sq_arr[Tp];
                        exchange_float_allgather<Tp>(p.exchange, row, local_lse_q.max, max_q_arr);
                        exchange_float_allgather<Tp>(p.exchange, row, local_lse_q.sumexp, sum_q_arr);
                        exchange_float_allgather<Tp>(p.exchange, row, local_sq_x, sq_arr);
#pragma unroll
                        for (int q = 0; q < Tp; ++q) {
                            if (sum_q_arr[q] < 0.0f) {
                                any_q_ovf = true;
                            } else if (!any_q_ovf) {
                                global_lse_q = merge_lse(global_lse_q, {max_q_arr[q], sum_q_arr[q]});
                            }
                        }
                        eff_sq_x = (owner >= 0 && owner < Tp) ? sq_arr[owner] : -CUDART_INF_F;
                        q_x = prob_from_lse(eff_sq_x, global_lse_q);
                    }
                }
            } else {
                if (t_draft > 0.0f) {
                    if (local_lse_q.sumexp < 0.0f) {
                        any_q_ovf = true;
                    } else {
                        global_lse_q = local_lse_q;
                    }
                    eff_sq_x = owns_x ? local_sq_x : -CUDART_INF_F;
                    q_x = prob_from_lse(eff_sq_x, global_lse_q);
                }
            }

            const bool need_q_shift =
                (t_draft > 0.0f && has_valid_q_logits && q_slot_b >= 0) &&
                (any_q_ovf ||
                 (p.q_stats != nullptr
                      ? q_stats_needs_rescan(global_lse_q, eff_sq_x)
                      : ((global_lse_q.sumexp > 0.0f) &&
                         (!isfinite(global_lse_q.max) || fabsf(global_lse_q.max) > kUnshiftedGumbelLimit))));
            smem.v_q_shift_state = need_q_shift ? 1 : 0;
        }
        __syncthreads();
        if constexpr (C > 1) cluster.sync();
        const int need_q_shift = cluster_read_from_leader<C>(cluster, is_leader, &smem.v_q_shift_state);
        __syncthreads();
        if constexpr (C > 1) cluster.sync();
        bool row_has_shift_q = false;
        float row_raw_shift_q = 0.0f;
        if (need_q_shift != 0) {
            const float* q_row_f =
                p.q_logits + (static_cast<std::size_t>(q_slot_b) * p.q_logits_req_stride_steps + j) * q_row_stride;
            rescan_q_logits_shifted<C, Tp>(
                cluster, smem, p.exchange, row, q_row_f, vec_begin, vec_end,
                p.logits.vocab_begin, t_draft, owns_x, x - p.logits.vocab_begin, owner,
                global_lse_q, q_x, row_has_shift_q, row_raw_shift_q);
        }
        if (is_leader && threadIdx.x == 0) {
            const Philox4 coin_words =
                philox4x32_10(j, span.first_position + 1u + j, kDomainAccept, round, seed);
            const float u = uniform_from_word(coin_words.v[0]);
            const std::uint8_t accept = (!sup.all_nonfinite && (u * q_x < p_x)) ? 1u : 0u;
            VerifyRowSummary out{};
            out.sup = sup;
            out.lse_q = global_lse_q;
            out.bonus_tok = sup.all_nonfinite ? kEmptySupportSentinel : 0;
            out.accept = accept;
            out.raw_shift_q = row_raw_shift_q;
            out.has_shift_q = row_has_shift_q ? 1u : 0u;
            ep.row_summaries[task] = out;
        }
    } else {
        // Bonus row (j == m): sample bonus token in parallel right now!
        const std::uint32_t pos_a = span.first_position + 1u + m;
        if (sup.all_nonfinite) {
            if (is_leader && threadIdx.x == 0) {
                VerifyRowSummary out{};
                out.sup = sup;
                out.bonus_tok = kEmptySupportSentinel;
                ep.row_summaries[task] = out;
            }
            return;
        }
        std::uint64_t best = kEmptyKey;
        {
            const std::uint32_t base_tie = sup.rank_tie_prefix + sup.cta_tie_prefix;
            const std::uint32_t tie_budget = (sup.has_tie && sup.tie_keep_count > base_tie)
                ? (sup.tie_keep_count - base_tie)
                : 0u;
            const bool partial_tie_cta =
                (sup.has_tie != 0u) && (tie_budget > 0u) && (tie_budget < sup.cta_tie_count);
            const bool keep_all_ties_cta = (sup.has_tie == 0u) || (tie_budget >= sup.cta_tie_count);

            if (smem.local_compacted && !partial_tie_cta && sup.cutoff_ord >= smem.compact_lo) {
                const std::uint32_t n_c = smem.cand_count;
                for (std::uint32_t idx = threadIdx.x; idx < n_c; idx += kThreads) {
                    const std::uint32_t ord = smem.cand_ord[idx];
                    if (ord >= sup.cutoff_ord && (!sup.has_tie || ord > sup.tie_ord || keep_all_ties_cta)) {
                        const float w = smem.cand_w[idx];
                        if (!sup.use_min_p || w >= sup.min_p) {
                            const std::uint32_t tok = smem.cand_id[idx];
                            const float s = unorder_score(ord);
                            const Philox4 words = philox4x32_10(tok >> 2, pos_a, kDomainTarget, round, seed);
                            const float gs = __fadd_rn(__fsub_rn(s, sup.s_max), gumbel_from_word(words.v[tok & 3u]));
                            best = key_max(best, make_key(__float_as_uint(gs), tok));
                        }
                    }
                }
            } else if (!partial_tie_cta) {
                for (int base = vec_begin; base < vec_end; base += kThreads * 2) {
                    for (int u = 0; u < 2; ++u) {
                        const int vec = base + u * kThreads + static_cast<int>(threadIdx.x);
                        if (vec < vec_end) {
                            const float4 v = load_logits_masked(p_row_f4, vec, p.logits.vocab_begin, mask);
                            const std::uint32_t id0 = static_cast<std::uint32_t>(p.logits.vocab_begin + 4 * vec);
                            const float vals[4] = {v.x, v.y, v.z, v.w};
                            float s_arr[4];
                            std::uint32_t kept_mask = 0u;
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                const float s = scaled_logit_shifted(vals[i], sup.has_shift != 0u, sup.raw_shift, t_req);
                                s_arr[i] = s;
                                if (isfinite(s)) {
                                    const std::uint32_t ord = ordered_score(__float_as_uint(s));
                                    if (ord >= sup.cutoff_ord &&
                                        (!sup.has_tie || ord > sup.tie_ord || keep_all_ties_cta) &&
                                        (!sup.use_min_p || expf(s - sup.s_max) >= sup.min_p)) {
                                        kept_mask |= (1u << i);
                                    }
                                }
                            }
                            if (kept_mask != 0u) {
                                const Philox4 words = philox4x32_10(id0 >> 2, pos_a, kDomainTarget, round, seed);
#pragma unroll
                                for (int i = 0; i < 4; ++i) {
                                    if (kept_mask & (1u << i)) {
                                        const float gs = __fadd_rn(__fsub_rn(s_arr[i], sup.s_max), gumbel_from_word(words.v[i]));
                                        best = key_max(best, make_key(__float_as_uint(gs), id0 + i));
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                std::uint32_t running_ties = 0u;
                for (int base = vec_begin; base < vec_end; base += kThreads) {
                    const int vec = base + static_cast<int>(threadIdx.x);
                    const bool valid = (vec < vec_end);
                    float4 val = valid ? load_logits_masked(p_row_f4, vec, p.logits.vocab_begin, mask)
                                       : make_float4(-CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F);
                    const float vals[4] = {val.x, val.y, val.z, val.w};
                    std::uint32_t eq_mask = 0u, my_eq = 0u;
                    float s_arr[4];
                    std::uint32_t ord_arr[4];
                    if (valid) {
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            s_arr[i] = scaled_logit_shifted(vals[i], sup.has_shift != 0u, sup.raw_shift, t_req);
                            ord_arr[i] = isfinite(s_arr[i]) ? ordered_score(__float_as_uint(s_arr[i])) : 0u;
                            if (isfinite(s_arr[i]) && ord_arr[i] == sup.tie_ord &&
                                (!sup.use_min_p || expf(s_arr[i] - sup.s_max) >= sup.min_p)) {
                                eq_mask |= (1u << i);
                                my_eq += 1u;
                            }
                        }
                    }
                    std::uint32_t chunk_total = 0u;
                    const std::uint32_t pref = running_ties + cta_partial_tie_prefix<C>(smem, my_eq, chunk_total);
                    running_ties += chunk_total;
                    if (valid) {
                        const std::uint32_t id0 = static_cast<std::uint32_t>(p.logits.vocab_begin + 4 * vec);
                        const Philox4 words = philox4x32_10(id0 >> 2, pos_a, kDomainTarget, round, seed);
                        std::uint32_t tie_idx = pref;
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            bool kept = false;
                            if (eq_mask & (1u << i)) {
                                kept = (tie_idx < tie_budget);
                                tie_idx += 1u;
                            } else if (isfinite(s_arr[i]) && ord_arr[i] > sup.tie_ord &&
                                       (!sup.use_min_p || expf(s_arr[i] - sup.s_max) >= sup.min_p)) {
                                kept = true;
                            }
                            if (kept) {
                                const float gs = __fadd_rn(__fsub_rn(s_arr[i], sup.s_max), gumbel_from_word(words.v[i]));
                                best = key_max(best, make_key(__float_as_uint(gs), id0 + i));
                            }
                        }
                    }
                }
            }
        }
        best = cta_key_max<kThreads>(best, smem.warp_keys);
        if constexpr (C > 1) {
            if (threadIdx.x == 0) cluster.map_shared_rank(smem.cta_keys, 0)[c_rank] = best;
            __syncwarp();
            cluster.sync();
            if (is_leader && threadIdx.x == 0) {
#pragma unroll
                for (int k = 1; k < C; ++k) best = key_max(best, smem.cta_keys[k]);
            }
        }
        if (is_leader && threadIdx.x == 0) {
            const TokenId chosen = decode_exchange_token_strict(merge_row_key_word<Tp>(p.exchange, row, best));
            VerifyRowSummary out{};
            out.bonus_tok = chosen;
            ep.row_summaries[task] = out;
        }
    }
}

// Phase 1: Launches up to B * max_qlen parallel clusters so ALL draft rows j=0..m-1 and bonus row j=m
// compute support, p_j(x_j), accept coin, and bonus candidate completely IN PARALLEL!
// When DeferFallback=true (C=1 large-T path), rare slow/high-entropy fallback rows record their
// precomputed Pass-1 metadata/histogram and defer to a dedicated C=4 DSM cluster kernel so they
// never head-of-line block fast waves.
template <int C, int Tp, bool DeferFallback = false>
__global__ void __launch_bounds__(kThreads, 2)
verify_filtered_phase1_kernel(const __grid_constant__ VerifyFilteredExParams ep) {
    constexpr int kBmWords = bitmask_smem_words<C, Tp>();
    __shared__ FilteredSharedMem<C> smem;
    __shared__ alignas(16) std::uint32_t smem_bm[kBmWords];
    const VerifyFilteredParams& p = ep.p;
    cg::cluster_group cluster = cg::this_cluster();
    const int c_rank = static_cast<int>(cluster.block_rank());
    const bool is_leader = (c_rank == 0);
    const std::uint32_t cluster_id = blockIdx.x / C;

    if constexpr (C > 1) cluster_arrive();
    pdl_wait();
    // PDL Iron Rule: NEVER call pdl_trigger() in prologue of Phase 1 (multi-wave / feeds Phase 2).
    if constexpr (C > 1) cluster_wait();
    if (p.active_req_mask != nullptr && p.active_req_mask[p.request_capacity] == 0) return;

    const bool any_gram_active = acquire_grammar_bitmask_fence(
        p.bitmask_ready_seq, p.bitmask_expected_seq, p.bitmask_expected_seq_dev,
        p.any_grammar_active_dev, p.exchange, smem.gram_fence_flag);

    std::uint32_t raw_req_count = 0u;
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(raw_req_count) : "l"(p.request_count) : "memory");
    if (raw_req_count > p.request_capacity) __trap();
    const std::uint32_t req_count = raw_req_count;
    const std::uint32_t max_qlen = ep.max_qlen;
    const std::uint32_t total_tasks = req_count * max_qlen;
    const std::uint32_t num_clusters = gridDim.x / C;
    const int vectors = p.logits.width / 4;
    const int vec_begin = static_cast<int>(static_cast<long long>(vectors) * c_rank / C);
    const int vec_end = static_cast<int>(static_cast<long long>(vectors) * (c_rank + 1) / C);
    const std::int32_t total_vocab = p.logits.width * Tp;
    const std::uint32_t base_gram_cap = p.bitmask_per_row ? p.row_capacity : p.request_capacity;
    const std::uint32_t gram_cap = p.grammar_capacity ? p.grammar_capacity : base_gram_cap;
    const std::uint32_t dban_cap = p.dynamic_banned_capacity ? p.dynamic_banned_capacity : p.request_capacity;
    const std::uint32_t q_slab_cap = p.q_logits_slab_capacity ? p.q_logits_slab_capacity : p.request_capacity;
    const std::size_t q_row_stride =
        p.q_logits_row_stride ? p.q_logits_row_stride : static_cast<std::size_t>(p.logits.width);

    for (std::uint32_t task = blockIdx.x / C; task < total_tasks; task += num_clusters) {
        if constexpr (DeferFallback) {
            if (is_leader && threadIdx.x == 0) ep.fallback_flags[task] = 0u;
        }
        const std::uint32_t b = task / max_qlen;
        if (p.active_req_mask != nullptr && p.active_req_mask[b] == 0) continue;
        const std::uint32_t j = task % max_qlen;
        const QuerySpan span = p.query_spans[b];
        if (span.row_count == 0u) continue;
        if (span.row_begin >= p.row_capacity || span.row_count > p.row_capacity - span.row_begin) __trap();
        const std::uint32_t raw_m = span.row_count - 1u;
        if (raw_m > p.draft_tokens.row_stride || span.row_count > max_qlen) __trap();
        if (j >= span.row_count) continue;
        const std::uint32_t m = raw_m;
        const std::uint32_t row = span.row_begin + j;
        const std::uint32_t g_idx = resolve_grammar_idx(p.grammar_row_map, p.bitmask_per_row ? row : b);

        const float t_req_raw = p.temperatures ? p.temperatures[b] : 0.0f;
        const std::int32_t tk = p.top_k ? p.top_k[b] : 0;
        const float tp_val = p.top_p ? p.top_p[b] : 1.0f;
        const float mp_val = p.min_p ? p.min_p[b] : 0.0f;
        const bool is_greedy = (t_req_raw <= 0.0f) || (tk == 1);

        const float t_req = is_greedy ? 0.0f : fmaxf(t_req_raw, kMinTemperature);
        const float t_draft_raw = p.draft_temperatures ? p.draft_temperatures[b] : -1.0f;
        const std::int32_t q_slot_b = ep.q_logits_slot_ids ? ep.q_logits_slot_ids[b] : static_cast<std::int32_t>(b);
        const bool has_valid_q_logits =
            (p.q_logits != nullptr) && (q_slot_b >= 0) &&
            (static_cast<std::uint32_t>(q_slot_b) < q_slab_cap);
        const float t_draft =
            (!is_greedy && has_valid_q_logits) ? markov_detail::effective_temperature(t_req_raw, t_draft_raw) : 0.0f;
        if (t_draft > 0.0f) {
            if (raw_m > p.q_logits_req_stride_steps) __trap();
            if (p.q_stats != nullptr && raw_m > p.q_stats_req_stride_steps) __trap();
        }
        const bool is_unfiltered_stoch =
            !is_greedy && (tk <= 0) && !(tp_val > 0.0f && tp_val < 1.0f) && !(mp_val > 0.0f && mp_val < 1.0f);
        const bool is_draft_row = (j < m);
        const bool has_draft_q = is_draft_row && (t_draft > 0.0f);
        const bool q_meta_ready = (!has_draft_q) || (p.q_stats != nullptr);
        const bool has_bulk =
            (Tp == 1) || (p.exchange.bulk_inbox[0] != nullptr && cluster_id < p.exchange.bulk_slot_capacity);
        const bool can_fast =
            !is_greedy && !is_unfiltered_stoch && q_meta_ready && (ep.fast_kept != nullptr) &&
            ((tk > 0 && tk <= kFastTopKMax) ||
             (tk <= 0 && ((tp_val > 0.0f && tp_val < 1.0f) || (mp_val > 0.0f && mp_val < 1.0f)))) &&
            has_bulk;
        const bool can_fuse_forced =
            (Tp == 1) || (has_bulk && (is_greedy || (is_unfiltered_stoch && q_meta_ready) || can_fast));

        TokenId local_ftok = -1;
        if (p.forced_tokens != nullptr) {
            if (!can_fuse_forced) {
                const TokenId forced_tok = load_valid_forced_token<C, Tp>(
                    cluster, p.exchange, row, any_gram_active, p.forced_tokens, gram_cap,
                    p.grammar_active, gram_cap, g_idx, total_vocab,
                    p.dynamic_banned_tokens, dban_cap, b, smem.row_forced_tok);
                if (forced_tok >= 0) {
                    if (is_leader && threadIdx.x == 0) {
                        VerifyRowSummary out{};
                        out.bonus_tok = forced_tok;
                        out.accept = (j < m && p.draft_tokens.row(b)[j] == forced_tok) ? 1u : 0u;
                        out.forced = 1u;
                        ep.row_summaries[task] = out;
                    }
                    __syncthreads();
                    if constexpr (C > 1) cluster.sync();
                    continue;
                }
            } else {
                local_ftok = load_local_forced_token(
                    any_gram_active, p.forced_tokens, gram_cap, p.grammar_active, gram_cap, g_idx,
                    total_vocab, p.dynamic_banned_tokens, dban_cap, b, smem.row_forced_tok);
                if constexpr (Tp == 1) {
                    if (local_ftok >= 0) {
                        if (is_leader && threadIdx.x == 0) {
                            VerifyRowSummary out{};
                            out.bonus_tok = local_ftok;
                            out.accept = (j < m && p.draft_tokens.row(b)[j] == local_ftok) ? 1u : 0u;
                            out.forced = 1u;
                            ep.row_summaries[task] = out;
                        }
                        __syncthreads();
                        if constexpr (C > 1) cluster.sync();
                        continue;
                    }
                }
            }
        }

        RowMaskCtx mask{};
        bool mask_prepared = false;
        if (local_ftok < 0) {
            mask = prepare_row_mask_ctx(
                any_gram_active, p.grammar_bitmask, p.bitmask_stride_words, p.bitmask_is_sharded, gram_cap,
                p.grammar_active, gram_cap, g_idx, p.dynamic_banned_tokens, dban_cap, b,
                vec_begin, vec_end, p.logits.vocab_begin, p.logits.width, smem_bm, kBmWords,
                smem.row_gram_active, smem.bm_warp_pop);
            mask_prepared = true;
        }

        const float* p_row_f = p.logits.data + static_cast<std::size_t>(row) * p.logits.row_stride;
        const float4* p_row_f4 = reinterpret_cast<const float4*>(p_row_f);

        if (is_greedy) {
            const RowScore greedy{};
            std::uint64_t key = kEmptyKey;
            if (local_ftok < 0) {
                key = scan_row_masked<kThreads, kUnroll>(
                    p_row_f4, vec_begin, vec_end, p.logits.vocab_begin, greedy, mask);
                key = cta_key_max<kThreads>(key, smem.warp_keys);
                if constexpr (C > 1) {
                    if (threadIdx.x == 0) cluster.map_shared_rank(smem.cta_keys, 0)[c_rank] = key;
                    __syncwarp();
                    cluster.sync();
                    if (is_leader && threadIdx.x == 0) {
#pragma unroll
                        for (int k = 1; k < C; ++k) key = key_max(key, smem.cta_keys[k]);
                    }
                }
            }
            if (is_leader && threadIdx.x == 0) {
                if (Tp > 1 && p.forced_tokens != nullptr && has_bulk) {
                    std::uint64_t g_word = 0ull;
                    TokenId ftok = -1;
                    const int st = merge_row_key_with_forced_vote<Tp>(
                        p.exchange, cluster_id, key, local_ftok, g_word, ftok);
                    if (st == 1) {
                        VerifyRowSummary out{};
                        out.bonus_tok = ftok;
                        out.accept = (j < m && p.draft_tokens.row(b)[j] == ftok) ? 1u : 0u;
                        out.forced = 1u;
                        ep.row_summaries[task] = out;
                        smem.v_done = 0;
                    } else if (st == 2) {
                        smem.v_done = 2;
                    } else {
                        const TokenId y_j = decode_exchange_token_strict(g_word);
                        VerifyRowSummary out{};
                        out.bonus_tok = y_j;
                        out.accept = (j < m && y_j >= 0 && y_j == p.draft_tokens.row(b)[j]) ? 1u : 0u;
                        ep.row_summaries[task] = out;
                        smem.v_done = 0;
                    }
                } else {
                    const std::uint64_t g_word = merge_row_key_word<Tp>(p.exchange, row, key);
                    const TokenId y_j = decode_exchange_token_strict(g_word);
                    VerifyRowSummary out{};
                    out.bonus_tok = y_j;
                    out.accept = (j < m && y_j >= 0 && y_j == p.draft_tokens.row(b)[j]) ? 1u : 0u;
                    ep.row_summaries[task] = out;
                    smem.v_done = 0;
                }
            }
            __syncthreads();
            if constexpr (C > 1) cluster.sync();
            const int action = cluster_read_from_leader<C>(cluster, is_leader, &smem.v_done);
            __syncthreads();
            if constexpr (C > 1) cluster.sync();
            if (action == 2) {
                if (!mask_prepared) {
                    mask = prepare_row_mask_ctx(
                        any_gram_active, p.grammar_bitmask, p.bitmask_stride_words, p.bitmask_is_sharded, gram_cap,
                        p.grammar_active, gram_cap, g_idx, p.dynamic_banned_tokens, dban_cap, b,
                        vec_begin, vec_end, p.logits.vocab_begin, p.logits.width, smem_bm, kBmWords,
                        smem.row_gram_active, smem.bm_warp_pop);
                    mask_prepared = true;
                }
                if (local_ftok >= 0) {
                    key = scan_row_masked<kThreads, kUnroll>(
                        p_row_f4, vec_begin, vec_end, p.logits.vocab_begin, greedy, mask);
                    key = cta_key_max<kThreads>(key, smem.warp_keys);
                    if constexpr (C > 1) {
                        if (threadIdx.x == 0) cluster.map_shared_rank(smem.cta_keys, 0)[c_rank] = key;
                        __syncwarp();
                        cluster.sync();
                        if (is_leader && threadIdx.x == 0) {
#pragma unroll
                            for (int k = 1; k < C; ++k) key = key_max(key, smem.cta_keys[k]);
                        }
                    }
                }
                if (is_leader && threadIdx.x == 0) {
                    const std::uint64_t g_word = merge_row_key_word<Tp>(p.exchange, row, key);
                    const TokenId y_j = decode_exchange_token_strict(g_word);
                    VerifyRowSummary out{};
                    out.bonus_tok = y_j;
                    out.accept = (j < m && y_j >= 0 && y_j == p.draft_tokens.row(b)[j]) ? 1u : 0u;
                    ep.row_summaries[task] = out;
                }
                __syncthreads();
                if constexpr (C > 1) cluster.sync();
            }
            continue;
        }

        const std::uint64_t seed = p.rng_seeds ? p.rng_seeds[b] : 0ull;
        const std::uint32_t round = p.rng_counters ? static_cast<std::uint32_t>(p.rng_counters[b]) : 0u;

        // ---- Fast Single-Pass Unfiltered Stochastic Path (1 HBM read + 1 NVLink RTT!) ----
        if (is_unfiltered_stoch && q_meta_ready && has_bulk) {
            if (!is_draft_row) {
                const std::uint32_t pos_a = span.first_position + 1u + m;
                auto scan_unfilt_bonus = [&](std::uint64_t& out_fin, std::uint64_t& out_raw, bool shifted, float rshift) {
                    std::uint64_t best_fin = kEmptyKey;
                    std::uint64_t best_raw = kEmptyKey;
                    if (mask.do_grammar && mask.cta_allowed_cnt == 0u) {
                    } else if (mask.do_grammar && mask.cta_allowed_cnt <= 64u) {
                        const int n_words = mask.bm_valid_words;
                        const int base_col = (mask.bm_word_offset << 5) - mask.bm_base_tok;
                        for (int wi = static_cast<int>(threadIdx.x); wi < n_words; wi += kThreads) {
                            std::uint32_t w = mask.bm_ptr[wi];
                            while (w != 0u) {
                                const int bit = __ffs(static_cast<int>(w)) - 1;
                                w &= (w - 1u);
                                const int local_col = base_col + (wi << 5) + bit;
                                const std::int32_t gt = p.logits.vocab_begin + local_col;
                                if (mask.has_dyn_ban &&
                                    (gt == mask.ban0 || gt == mask.ban1 || gt == mask.ban2 || gt == mask.ban3)) {
                                    continue;
                                }
                                const float x = __ldcs(p_row_f + local_col);
                                if (!isfinite(x)) continue;
                                const float s = scaled_logit_shifted(x, shifted, rshift, t_req);
                                if (!shifted && (!isfinite(s) || fabsf(s) > kUnshiftedGumbelLimit)) {
                                    best_fin = kShiftNeededKey;
                                } else if (isfinite(s)) {
                                    const Philox4 words = philox4x32_10(
                                        static_cast<std::uint32_t>(gt) >> 2, pos_a, kDomainTarget, round, seed);
                                    const float gs = __fadd_rn(s, gumbel_from_word(words.v[gt & 3]));
                                    if (isfinite(gs)) {
                                        best_fin = key_max(best_fin, make_key(__float_as_uint(gs), static_cast<std::uint32_t>(gt)));
                                    } else {
                                        best_raw = key_max(best_raw, make_key(__float_as_uint(x), static_cast<std::uint32_t>(gt)));
                                    }
                                } else {
                                    best_raw = key_max(best_raw, make_key(__float_as_uint(x), static_cast<std::uint32_t>(gt)));
                                }
                            }
                        }
                    } else {
                        for (int base = vec_begin; base < vec_end; base += kThreads * kUnroll) {
                            float4 v[kUnroll];
                            std::uint32_t km[kUnroll];
#pragma unroll
                            for (int u = 0; u < kUnroll; ++u) {
                                const int vec = base + u * kThreads + static_cast<int>(threadIdx.x);
                                if (vec < vec_end) {
                                    km[u] = load_logits_masked_with_mask(p_row_f4, vec, p.logits.vocab_begin, mask, v[u]);
                                } else {
                                    km[u] = 0u;
                                }
                            }
#pragma unroll
                            for (int u = 0; u < kUnroll; ++u) {
                                const int vec = base + u * kThreads + static_cast<int>(threadIdx.x);
                                if (vec < vec_end && km[u] != 0u) {
                                    const std::uint32_t id0 = static_cast<std::uint32_t>(p.logits.vocab_begin + 4 * vec);
                                    const float vals[4] = {v[u].x, v[u].y, v[u].z, v[u].w};
                                    float s_arr[4];
                                    std::uint32_t fin_mask = 0u;
#pragma unroll
                                    for (int i = 0; i < 4; ++i) {
                                        if ((km[u] & (1u << i)) && isfinite(vals[i])) {
                                            const float s = scaled_logit_shifted(vals[i], shifted, rshift, t_req);
                                            s_arr[i] = s;
                                            if (!shifted && (!isfinite(s) || fabsf(s) > kUnshiftedGumbelLimit)) {
                                                best_fin = kShiftNeededKey;
                                            } else if (isfinite(s)) {
                                                fin_mask |= (1u << i);
                                            } else {
                                                best_raw = key_max(best_raw, make_key(__float_as_uint(vals[i]), id0 + i));
                                            }
                                        }
                                    }
                                    if (fin_mask != 0u && best_fin != kShiftNeededKey) {
                                        const Philox4 words = philox4x32_10(id0 >> 2, pos_a, kDomainTarget, round, seed);
#pragma unroll
                                        for (int i = 0; i < 4; ++i) {
                                            if (fin_mask & (1u << i)) {
                                                const float gs = __fadd_rn(s_arr[i], gumbel_from_word(words.v[i]));
                                                if (isfinite(gs)) {
                                                    best_fin = key_max(best_fin, make_key(__float_as_uint(gs), id0 + i));
                                                } else {
                                                    best_raw = key_max(best_raw, make_key(__float_as_uint(vals[i]), id0 + i));
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    best_fin = cta_key_max<kThreads>(best_fin, smem.warp_keys);
                    best_raw = cta_key_max<kThreads>(best_raw, smem.warp_keys2);
                    if constexpr (C > 1) {
                        if (threadIdx.x == 0) {
                            cluster.map_shared_rank(smem.cta_keys, 0)[c_rank] = best_fin;
                            cluster.map_shared_rank(smem.cta_keys2, 0)[c_rank] = best_raw;
                        }
                        __syncwarp();
                        cluster.sync();
                        if (is_leader && threadIdx.x == 0) {
#pragma unroll
                            for (int k = 1; k < C; ++k) {
                                best_fin = key_max(best_fin, smem.cta_keys[k]);
                                best_raw = key_max(best_raw, smem.cta_keys2[k]);
                            }
                        }
                    }
                    out_fin = best_fin;
                    out_raw = best_raw;
                };

                std::uint64_t best_fin = kEmptyKey;
                std::uint64_t best_raw = kEmptyKey;
                if (local_ftok < 0) scan_unfilt_bonus(best_fin, best_raw, false, 0.0f);

                if (is_leader && threadIdx.x == 0) {
                    if (Tp > 1 && p.forced_tokens != nullptr) {
                        std::uint64_t g_fin = 0ull, g_raw = 0ull;
                        TokenId ftok = -1;
                        const int st = merge_row_key_pair_with_forced_vote<Tp>(
                            p.exchange, cluster_id, best_fin, best_raw, local_ftok, g_fin, g_raw, ftok);
                        if (st == 1) {
                            VerifyRowSummary out{};
                            out.bonus_tok = ftok;
                            out.forced = 1u;
                            ep.row_summaries[task] = out;
                            smem.v_done = 0;
                        } else if (st == 2) {
                            smem.v_done = 2;
                        } else if (gumbel_word_needs_shift(g_fin)) {
                            smem.v_done = 3;
                        } else {
                            TokenId chosen = decode_exchange_token_strict(g_fin, total_vocab);
                            if (chosen < 0) chosen = decode_exchange_token_strict(g_raw, total_vocab);
                            VerifyRowSummary out{};
                            out.bonus_tok = chosen;
                            ep.row_summaries[task] = out;
                            smem.v_done = 0;
                        }
                    } else {
                        std::uint64_t g_fin = 0ull, g_raw = 0ull;
                        merge_row_key_word_pair<Tp>(p.exchange, row, cluster_id, best_fin, best_raw, g_fin, g_raw);
                        if (gumbel_word_needs_shift(g_fin)) {
                            smem.v_done = 3;
                        } else {
                            TokenId chosen = decode_exchange_token_strict(g_fin, total_vocab);
                            if (chosen < 0) chosen = decode_exchange_token_strict(g_raw, total_vocab);
                            VerifyRowSummary out{};
                            out.bonus_tok = chosen;
                            ep.row_summaries[task] = out;
                            smem.v_done = 0;
                        }
                    }
                }
                __syncthreads();
                if constexpr (C > 1) cluster.sync();
                const int action = cluster_read_from_leader<C>(cluster, is_leader, &smem.v_done);
                __syncthreads();
                if constexpr (C > 1) cluster.sync();
                if (action == 2) {
                    if (!mask_prepared) {
                        mask = prepare_row_mask_ctx(
                            any_gram_active, p.grammar_bitmask, p.bitmask_stride_words, p.bitmask_is_sharded, gram_cap,
                            p.grammar_active, gram_cap, g_idx, p.dynamic_banned_tokens, dban_cap, b,
                            vec_begin, vec_end, p.logits.vocab_begin, p.logits.width, smem_bm, kBmWords,
                            smem.row_gram_active, smem.bm_warp_pop);
                        mask_prepared = true;
                    }
                    if (local_ftok >= 0) scan_unfilt_bonus(best_fin, best_raw, false, 0.0f);
                    if (is_leader && threadIdx.x == 0) {
                        std::uint64_t g_fin = 0ull, g_raw = 0ull;
                        merge_row_key_word_pair<Tp>(p.exchange, row, cluster_id, best_fin, best_raw, g_fin, g_raw);
                        if (gumbel_word_needs_shift(g_fin)) {
                            smem.v_done = 3;
                        } else {
                            TokenId chosen = decode_exchange_token_strict(g_fin, total_vocab);
                            if (chosen < 0) chosen = decode_exchange_token_strict(g_raw, total_vocab);
                            VerifyRowSummary out{};
                            out.bonus_tok = chosen;
                            ep.row_summaries[task] = out;
                            smem.v_done = 0;
                        }
                    }
                    __syncthreads();
                    if constexpr (C > 1) cluster.sync();
                }
                const int shift_action = (action == 3)
                    ? 3
                    : ((action == 2) ? cluster_read_from_leader<C>(cluster, is_leader, &smem.v_done) : 0);
                if (action == 2) {
                    __syncthreads();
                    if constexpr (C > 1) cluster.sync();
                }
                if (shift_action == 3) {
                    const RowScore raw_score{};
                    std::uint64_t rkey = scan_row_masked<kThreads, kUnroll>(
                        p_row_f4, vec_begin, vec_end, p.logits.vocab_begin, raw_score, mask);
                    rkey = cta_key_max<kThreads>(rkey, smem.warp_keys);
                    if constexpr (C > 1) {
                        if (threadIdx.x == 0) cluster.map_shared_rank(smem.cta_keys, 0)[c_rank] = rkey;
                        __syncwarp();
                        cluster.sync();
                        if (is_leader && threadIdx.x == 0) {
#pragma unroll
                            for (int k = 1; k < C; ++k) rkey = key_max(rkey, smem.cta_keys[k]);
                        }
                    }
                    if (is_leader && threadIdx.x == 0) {
                        const std::uint64_t g_rword = merge_row_key_word<Tp>(p.exchange, row, rkey);
                        const TokenId rtok = decode_exchange_token_strict(g_rword, total_vocab);
                        smem.fast_s_max = (rtok >= 0)
                            ? unorder_score(static_cast<std::uint32_t>(g_rword >> 32))
                            : -CUDART_INF_F;
                        smem.v_done = (rtok >= 0) ? 1 : 0;
                    }
                    __syncthreads();
                    if constexpr (C > 1) cluster.sync();
                    const int has_rmax = cluster_read_from_leader<C>(cluster, is_leader, &smem.v_done);
                    const float rmax = cluster_read_from_leader<C>(cluster, is_leader, &smem.fast_s_max);
                    __syncthreads();
                    if constexpr (C > 1) cluster.sync();
                    if (has_rmax == 0) {
                        if (is_leader && threadIdx.x == 0) {
                            VerifyRowSummary out{};
                            out.bonus_tok = kEmptySupportSentinel;
                            ep.row_summaries[task] = out;
                        }
                    } else {
                        scan_unfilt_bonus(best_fin, best_raw, true, rmax);
                        if (is_leader && threadIdx.x == 0) {
                            std::uint64_t g_fin = 0ull, g_raw = 0ull;
                            merge_row_key_word_pair<Tp>(p.exchange, row, cluster_id, best_fin, best_raw, g_fin, g_raw);
                            TokenId chosen = decode_exchange_token_strict(g_fin, total_vocab);
                            if (chosen < 0) chosen = decode_exchange_token_strict(g_raw, total_vocab);
                            VerifyRowSummary out{};
                            out.bonus_tok = chosen;
                            ep.row_summaries[task] = out;
                        }
                    }
                    __syncthreads();
                    if constexpr (C > 1) cluster.sync();
                }
                continue;
            } else {
                // Draft row: sparse allowed-set fast-path (<=64) or streaming base-2 LSE + 1-RTT 4-word Bulk HX!
                const float inv_t_log2e = __fmul_rn(__fdiv_rn(1.0f, t_req), kLog2e);
                auto scan_unfilt_draft_lse = [&]() -> LogSumExp {
                    LogSumExp my_lse2 = empty_lse();
                    std::uint32_t my_ovf = 0u;
                    if (mask.do_grammar && mask.cta_allowed_cnt == 0u) {
                    } else if (mask.do_grammar && mask.cta_allowed_cnt <= 64u) {
                        const int n_words = mask.bm_valid_words;
                        const int base_col = (mask.bm_word_offset << 5) - mask.bm_base_tok;
                        for (int wi = static_cast<int>(threadIdx.x); wi < n_words; wi += kThreads) {
                            std::uint32_t w = mask.bm_ptr[wi];
                            while (w != 0u) {
                                const int bit = __ffs(static_cast<int>(w)) - 1;
                                w &= (w - 1u);
                                const int local_col = base_col + (wi << 5) + bit;
                                const std::int32_t gt = p.logits.vocab_begin + local_col;
                                if (mask.has_dyn_ban &&
                                    (gt == mask.ban0 || gt == mask.ban1 || gt == mask.ban2 || gt == mask.ban3)) {
                                    continue;
                                }
                                const float x = __ldcs(p_row_f + local_col);
                                if (isfinite(x)) {
                                    const float s2 = __fmul_rn(x, inv_t_log2e);
                                    if (isfinite(s2)) {
                                        my_lse2 = fast_merge_lse_base2_finite(my_lse2, s2);
                                    } else {
                                        my_ovf = 1u;
                                    }
                                }
                            }
                        }
                    } else {
                        for (int base = vec_begin; base < vec_end; base += kThreads * kUnroll) {
                            float4 v[kUnroll];
#pragma unroll
                            for (int u = 0; u < kUnroll; ++u) {
                                const int vec = base + u * kThreads + static_cast<int>(threadIdx.x);
                                if (vec < vec_end) v[u] = load_logits_masked(p_row_f4, vec, p.logits.vocab_begin, mask);
                            }
#pragma unroll
                            for (int u = 0; u < kUnroll; ++u) {
                                const int vec = base + u * kThreads + static_cast<int>(threadIdx.x);
                                if (vec < vec_end) {
                                    const float vals[4] = {v[u].x, v[u].y, v[u].z, v[u].w};
#pragma unroll
                                    for (int i = 0; i < 4; ++i) {
                                        if (isfinite(vals[i])) {
                                            const float s2 = __fmul_rn(vals[i], inv_t_log2e);
                                            if (isfinite(s2)) {
                                                my_lse2 = fast_merge_lse_base2_finite(my_lse2, s2);
                                            } else {
                                                my_ovf = 1u;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    float df_ovf = 0.0f;
                    std::uint32_t cta_ovf = 0u;
                    cta_sum_f32_u32<kThreads>(0.0f, my_ovf, smem.warp_f32, smem.warp_u32, df_ovf, cta_ovf);
                    if (isfinite(my_lse2.max)) my_lse2.max = __fmul_rn(my_lse2.max, kLn2);
                    LogSumExp local_lse = cta_merge_lse<kThreads>(my_lse2, smem.warp_lse);
                    if (threadIdx.x == 0 && cta_ovf > 0u) local_lse = {-CUDART_INF_F, -1.0f};
                    if constexpr (C > 1) {
                        if (threadIdx.x == 0 && !is_leader) {
                            cluster.map_shared_rank(smem.cta_lse, 0)[c_rank] = local_lse;
                        }
                        __syncwarp();
                        cluster.sync();
                        asm volatile("" ::: "memory");
                        if (is_leader && threadIdx.x == 0) {
                            bool any_ovf = (local_lse.sumexp < 0.0f);
#pragma unroll
                            for (int k = 1; k < C; ++k) {
                                if (smem.cta_lse[k].sumexp < 0.0f) any_ovf = true;
                                else if (!any_ovf) local_lse = merge_lse(local_lse, smem.cta_lse[k]);
                            }
                            if (any_ovf) local_lse = {-CUDART_INF_F, -1.0f};
                        }
                    }
                    return local_lse;
                };

                LogSumExp local_lse_p = (local_ftok < 0) ? scan_unfilt_draft_lse() : empty_lse();

                auto resolve_unfilt_draft = [&](TokenId vote_ftok) -> int {
                    const TokenId draft_x = p.draft_tokens.row(b)[j];
                    const bool owns_x = (draft_x >= p.logits.vocab_begin && draft_x < p.logits.vocab_begin + p.logits.width);
                    const bool x_allowed =
                        (vote_ftok < 0) && owns_x &&
                        is_global_token_allowed_direct(
                            p.grammar_bitmask, p.bitmask_stride_words, p.bitmask_is_sharded,
                            g_idx, p.logits.vocab_begin, draft_x, mask);
                    const int owner = (Tp == 1)
                        ? (owns_x ? 0 : -1)
                        : ((draft_x >= 0 && draft_x < p.logits.width * Tp) ? (draft_x / p.logits.width) : -1);
                    const float local_sp_x = x_allowed ? __fdiv_rn(p_row_f[draft_x - p.logits.vocab_begin], t_req) : -CUDART_INF_F;
                    LogSumExp local_lse_q = empty_lse();
                    float local_sq_x = -CUDART_INF_F;
                    if (has_draft_q && p.q_stats != nullptr) {
                        const float* qs = p.q_stats + (static_cast<std::size_t>(b) * p.q_stats_req_stride_steps + j) * 3;
                        local_lse_q = {qs[0], qs[1]};
                        local_sq_x = qs[2];
                    }

                    LogSumExp g_lse_p = empty_lse();
                    LogSumExp g_lse_q = empty_lse();
                    float g_sp_x = owns_x ? local_sp_x : -CUDART_INF_F;
                    float g_sq_x = owns_x ? local_sq_x : -CUDART_INF_F;
                    bool any_scale_ovf = (local_lse_p.sumexp < 0.0f);

                    if constexpr (Tp > 1) {
                        const std::uint32_t use = p.exchange.bulk_uses[cluster_id] + 1u;
                        const std::uint32_t tag = use & ((1u << kExchangeTagBits) - 1u);
                        const std::size_t phase_slot =
                            (use & 1u) * static_cast<std::size_t>(p.exchange.bulk_slot_capacity) + cluster_id;
                        const std::size_t my_off = (phase_slot * Tp + p.exchange.rank) * kHeadExchangeBulkStrideWords;
                        const std::uint32_t my_vote =
                            (vote_ftok >= 0) ? static_cast<std::uint32_t>(vote_ftok) : 0xffffffffu;
                        const std::uint64_t w0 = (static_cast<std::uint64_t>(__float_as_uint(local_lse_p.max)) << 32) |
                                                 static_cast<std::uint64_t>(__float_as_uint(local_lse_p.sumexp));
                        const std::uint64_t w1 = (static_cast<std::uint64_t>(__float_as_uint(local_lse_q.max)) << 32) |
                                                 static_cast<std::uint64_t>(__float_as_uint(local_lse_q.sumexp));
                        const std::uint64_t w2 = (static_cast<std::uint64_t>(my_vote) << 32) |
                                                 static_cast<std::uint64_t>(__float_as_uint(local_sp_x));
                        const std::uint64_t fw = (static_cast<std::uint64_t>(__float_as_uint(local_sq_x)) << 32) |
                                                 static_cast<std::uint64_t>(tag);
                        smem.peer_meta0[p.exchange.rank] = w0;
                        smem.peer_meta1[p.exchange.rank] = w1;
#pragma unroll
                        for (int q = 0; q < Tp; ++q) {
                            if (q != p.exchange.rank) {
                                auto* dst = p.exchange.bulk_inbox[q] + my_off;
                                asm volatile("st.relaxed.sys.global.u64 [%0], %1;" ::"l"(dst + 0), "l"(w0) : "memory");
                                asm volatile("st.relaxed.sys.global.u64 [%0], %1;" ::"l"(dst + 1), "l"(w1) : "memory");
                                asm volatile("st.relaxed.sys.global.u64 [%0], %1;" ::"l"(dst + 2), "l"(w2) : "memory");
                                asm volatile("st.release.sys.global.u64 [%0], %1;" ::"l"(dst + (kHeadExchangeBulkStrideWords - 1u)),
                                             "l"(fw) : "memory");
                            }
                        }
                        junction::xchg::SpinWatch watch;
                        bool all_same_vote = true;
                        for (int q = 0; q < Tp; ++q) {
                            if (q == p.exchange.rank) continue;
                            const std::size_t q_off = (phase_slot * Tp + q) * kHeadExchangeBulkStrideWords;
                            const auto* qsrc = p.exchange.bulk_inbox[p.exchange.rank] + q_off;
                            std::uint64_t seen;
                            for (;;) {
                                asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                                             : "=l"(seen) : "l"(qsrc + (kHeadExchangeBulkStrideWords - 1u)) : "memory");
                                if (exchange_tag(seen) == tag) break;
                                watch.check(p.exchange.arena, [&](bool timeout, unsigned long long now, unsigned long long elapsed) {
                                    if (timeout) {
                                        junction::xchg::wait_timeout(p.exchange.arena, junction::kWaitHeadExchange,
                                                                     p.exchange.rank, tag, q, cluster_id,
                                                                     exchange_tag(seen), now, elapsed);
                                    }
                                });
                            }
                            smem.peer_meta0[q] = ld_sys_u64(qsrc + 0);
                            smem.peer_meta1[q] = ld_sys_u64(qsrc + 1);
                            const std::uint64_t rw2 = ld_sys_u64(qsrc + 2);
                            if (static_cast<std::uint32_t>(rw2 >> 32) != my_vote) all_same_vote = false;
                            if (q == owner) {
                                g_sp_x = __uint_as_float(static_cast<std::uint32_t>(rw2));
                                g_sq_x = __uint_as_float(static_cast<std::uint32_t>(seen >> 32));
                            }
                        }
                        p.exchange.bulk_uses[cluster_id] = use;
                        if (!all_same_vote) return 2;
                        if (my_vote != 0xffffffffu) {
                            VerifyRowSummary out{};
                            out.bonus_tok = vote_ftok;
                            out.accept = (draft_x == vote_ftok) ? 1u : 0u;
                            out.forced = 1u;
                            ep.row_summaries[task] = out;
                            return 0;
                        }
#pragma unroll
                        for (int q = 0; q < Tp; ++q) {
                            const std::uint64_t rw0 = smem.peer_meta0[q];
                            const float qs = __uint_as_float(static_cast<std::uint32_t>(rw0));
                            if (qs < 0.0f) any_scale_ovf = true;
                            else g_lse_p = merge_lse(g_lse_p, {__uint_as_float(static_cast<std::uint32_t>(rw0 >> 32)), qs});
                            if (has_draft_q) {
                                const std::uint64_t rw1 = smem.peer_meta1[q];
                                g_lse_q = merge_lse(g_lse_q, {__uint_as_float(static_cast<std::uint32_t>(rw1 >> 32)),
                                                              __uint_as_float(static_cast<std::uint32_t>(rw1))});
                            }
                        }
                    } else {
                        g_lse_p = local_lse_p;
                        g_lse_q = local_lse_q;
                    }
                    if (any_scale_ovf ||
                        (g_lse_p.sumexp > 0.0f &&
                         (!isfinite(g_lse_p.max) || fabsf(g_lse_p.max) > kUnshiftedScoreLimit)) ||
                        (has_draft_q && q_stats_needs_rescan(g_lse_q, g_sq_x))) {
                        return 3;
                    }

                    SupportInfo sup{};
                    if (g_lse_p.sumexp <= 0.0f || !isfinite(g_lse_p.max)) {
                        sup.all_nonfinite = 1u;
                    } else {
                        sup.s_max = g_lse_p.max;
                        sup.z_final = g_lse_p.sumexp;
                        sup.cutoff_ord = 0u;
                    }
                    const float p_x = (!sup.all_nonfinite && isfinite(g_sp_x)) ? prob_from_lse(g_sp_x, g_lse_p) : 0.0f;
                    const float q_x = has_draft_q ? prob_from_lse(g_sq_x, g_lse_q) : 1.0f;
                    const Philox4 coin_words =
                        philox4x32_10(j, span.first_position + 1u + j, kDomainAccept, round, seed);
                    const float u = uniform_from_word(coin_words.v[0]);
                    const std::uint8_t accept = (!sup.all_nonfinite && (u * q_x < p_x)) ? 1u : 0u;
                    VerifyRowSummary out{};
                    out.sup = sup;
                    out.lse_q = has_draft_q ? g_lse_q : empty_lse();
                    out.bonus_tok = sup.all_nonfinite ? kEmptySupportSentinel : 0;
                    out.accept = accept;
                    ep.row_summaries[task] = out;
                    return 0;
                };

                if (is_leader && threadIdx.x == 0) {
                    smem.v_done = resolve_unfilt_draft(local_ftok);
                }
                __syncthreads();
                if constexpr (C > 1) cluster.sync();
                int action = cluster_read_from_leader<C>(cluster, is_leader, &smem.v_done);
                __syncthreads();
                if constexpr (C > 1) cluster.sync();
                if (action == 2) {
                    if (!mask_prepared) {
                        mask = prepare_row_mask_ctx(
                            any_gram_active, p.grammar_bitmask, p.bitmask_stride_words, p.bitmask_is_sharded, gram_cap,
                            p.grammar_active, gram_cap, g_idx, p.dynamic_banned_tokens, dban_cap, b,
                            vec_begin, vec_end, p.logits.vocab_begin, p.logits.width, smem_bm, kBmWords,
                            smem.row_gram_active, smem.bm_warp_pop);
                        mask_prepared = true;
                    }
                    if (local_ftok >= 0) local_lse_p = scan_unfilt_draft_lse();
                    if (is_leader && threadIdx.x == 0) {
                        smem.v_done = resolve_unfilt_draft(-1);
                    }
                    __syncthreads();
                    if constexpr (C > 1) cluster.sync();
                    action = cluster_read_from_leader<C>(cluster, is_leader, &smem.v_done);
                    __syncthreads();
                    if constexpr (C > 1) cluster.sync();
                }
                if (action != 3) continue;
                // Scale overflow in unfiltered LSE: fall through to exact shifted find_filtered_support.
                if (!mask_prepared) {
                    mask = prepare_row_mask_ctx(
                        any_gram_active, p.grammar_bitmask, p.bitmask_stride_words, p.bitmask_is_sharded, gram_cap,
                        p.grammar_active, gram_cap, g_idx, p.dynamic_banned_tokens, dban_cap, b,
                        vec_begin, vec_end, p.logits.vocab_begin, p.logits.width, smem_bm, kBmWords,
                        smem.row_gram_active, smem.bm_warp_pop);
                    mask_prepared = true;
                }
            }
        }

        // ---- Fast Single-Pass Top-K / Nucleus Path (1 HBM read + 1 Bulk NVLink RTT, fused forced-token vote) ----
        if (can_fast) {
            const TokenId draft_x = is_draft_row ? p.draft_tokens.row(b)[j] : 0;
            const int draft_owner = is_draft_row
                ? ((Tp == 1) ? ((draft_x >= p.logits.vocab_begin && draft_x < p.logits.vocab_begin + p.logits.width) ? 0 : -1)
                             : ((draft_x >= 0 && draft_x < p.logits.width * Tp) ? (draft_x / p.logits.width) : -1))
                : -1;
            LogSumExp pre_lse_q = empty_lse();
            float pre_sq_x = -CUDART_INF_F;
            if (has_draft_q && p.q_stats != nullptr && is_leader && threadIdx.x == 0) {
                const float* qs = p.q_stats + (static_cast<std::size_t>(b) * p.q_stats_req_stride_steps + j) * 3;
                pre_lse_q = {qs[0], qs[1]};
                pre_sq_x = qs[2];
            }
            const std::uint32_t precomp_raw_max =
                (ep.g_raw_max_ord != nullptr && row < ep.g_raw_max_cap) ? ep.g_raw_max_ord[row] : 0u;
            if (try_fast_filtered_support<C, Tp>(
                    cluster, smem, p.exchange, cluster_id, p_row_f4, vec_begin, vec_end, p.logits.vocab_begin,
                    t_req, tk, tp_val, mp_val, is_draft_row, has_draft_q && (p.q_stats != nullptr),
                    pre_lse_q, pre_sq_x, draft_x, draft_owner, mask, local_ftok, precomp_raw_max)) {
                if (is_leader) {
                    if (smem.row_forced_tok >= 0) {
                        if (threadIdx.x == 0) {
                            const TokenId ftok = smem.row_forced_tok;
                            VerifyRowSummary out{};
                            out.bonus_tok = ftok;
                            out.accept = (is_draft_row && p.draft_tokens.row(b)[j] == ftok) ? 1u : 0u;
                            out.forced = 1u;
                            ep.row_summaries[task] = out;
                        }
                    } else {
                        const std::uint32_t n_kept = smem.fast_n_kept;
                        const float fast_s_max = smem.fast_s_max;
                        if (is_draft_row) {
                            const float inv_z = __fdiv_rn(1.0f, smem.fast_z_final);
                            FastKeptItem* dst_kept = ep.fast_kept + static_cast<std::size_t>(task) * kFastTopKMax;
                            if (threadIdx.x < n_kept) {
                                const std::uint64_t ck = smem.cand_keys[threadIdx.x];
                                dst_kept[threadIdx.x] = {
                                    key_token(ck),
                                    __fsub_rn(unorder_score(static_cast<std::uint32_t>(ck >> 32)), fast_s_max),
                                    __fmul_rn(smem.cand_w[threadIdx.x], inv_z),
                                };
                            }
                            if (threadIdx.x == 0) {
                                const Philox4 coin_words =
                                    philox4x32_10(j, span.first_position + 1u + j, kDomainAccept, round, seed);
                                const float u = uniform_from_word(coin_words.v[0]);
                                const std::uint8_t accept = (u * smem.fast_qx < smem.fast_px) ? 1u : 0u;
                                VerifyRowSummary out{};
                                out.lse_q = smem.v_lse_q;
                                out.bonus_tok = 0;
                                out.accept = accept;
                                out.fast_kept_count = static_cast<std::uint16_t>(n_kept);
                                ep.row_summaries[task] = out;
                            }
                        } else {
                            const std::uint32_t pos_a = span.first_position + 1u + m;
                            std::uint64_t best = kEmptyKey;
                            if (threadIdx.x < n_kept) {
                                const std::uint64_t ck = smem.cand_keys[threadIdx.x];
                                const std::uint32_t tok = key_token(ck);
                                const float s = unorder_score(static_cast<std::uint32_t>(ck >> 32));
                                const Philox4 words = philox4x32_10(tok >> 2, pos_a, kDomainTarget, round, seed);
                                const float gs = __fadd_rn(__fsub_rn(s, fast_s_max), gumbel_from_word(words.v[tok & 3u]));
                                best = make_key(__float_as_uint(gs), tok);
                            }
                            best = cta_key_max<kThreads>(best, smem.warp_keys);
                            if (threadIdx.x == 0) {
                                VerifyRowSummary out{};
                                out.bonus_tok = decode_key_token_strict(best, total_vocab);
                                ep.row_summaries[task] = out;
                            }
                        }
                    }
                }
                __syncthreads();
                if constexpr (C > 1) cluster.sync();
                continue;
            }
        }
        if constexpr (DeferFallback) {
            const std::uint32_t fb_mode = can_fast ? static_cast<std::uint32_t>(smem.fast_fallback) : 1u;
            if (is_leader) {
                if (fb_mode == 3u && threadIdx.x < 128) {
                    const std::size_t hoff = static_cast<std::size_t>(task) * 128u + threadIdx.x;
                    ep.fallback_hist_sum[hoff] = smem.fast_hist_sum[threadIdx.x];
                    ep.fallback_hist_cnt[hoff] = smem.fast_hist_cnt[threadIdx.x];
                }
                if (threadIdx.x == 0) {
                    if (fb_mode >= 2u) {
                        ep.fallback_s_max[task] = smem.fast_s_max;
                        ep.fallback_z_final[task] = smem.fast_z_final;
                    }
                    ep.fallback_flags[task] = (fb_mode >= 1u && fb_mode <= 3u) ? fb_mode : 1u;
                }
            }
            __syncthreads();
            if constexpr (C > 1) cluster.sync();
            continue;
        } else {
            if (!mask_prepared) {
                mask = prepare_row_mask_ctx(
                    any_gram_active, p.grammar_bitmask, p.bitmask_stride_words, p.bitmask_is_sharded, gram_cap,
                    p.grammar_active, gram_cap, g_idx, p.dynamic_banned_tokens, dban_cap, b,
                    vec_begin, vec_end, p.logits.vocab_begin, p.logits.width, smem_bm, kBmWords,
                    smem.row_gram_active, smem.bm_warp_pop);
                mask_prepared = true;
            }

            const bool reuse_fast_p1 = can_fast && (smem.fast_fallback >= 2u);
            const bool precomp_hist0 = can_fast && (smem.fast_fallback == 3u);
            verify_phase1_fallback_row<C, Tp>(
                cluster, smem, ep, cluster_id, task, b, j, m, row, g_idx, span,
                p_row_f, p_row_f4, vec_begin, vec_end, t_req, tk, tp_val, mp_val,
                t_draft, q_slot_b, has_valid_q_logits, q_row_stride, seed, round, mask,
                has_bulk, reuse_fast_p1, precomp_hist0);
            __syncthreads();
            if constexpr (C > 1) cluster.sync();
        }
    }
    if constexpr (C > 1) cluster.sync();
    // Epilogue PDL trigger: releases downstream kernel after all Phase 1 CTAs complete their work.
    pdl_trigger();
}

// Phase 1b: Dedicated C-CTA DSM cluster fallback kernel for rare deferred high-entropy / full-fallback rows.
// Exits immediately when fallback_count == 0; otherwise processes each deferred row with C=4x HBM BW
// and consumes the Pass-1 precomputed 128-bin histogram directly when fb_mode == 3.
template <int C, int Tp>
__global__ void __launch_bounds__(kThreads, 2)
verify_filtered_phase1_fallback_kernel(const __grid_constant__ VerifyFilteredExParams ep) {
    constexpr int kBmWords = bitmask_smem_words<C, Tp>();
    __shared__ FilteredSharedMem<C> smem;
    __shared__ alignas(16) std::uint32_t smem_bm[kBmWords];
    const VerifyFilteredParams& p = ep.p;
    cg::cluster_group cluster = cg::this_cluster();
    const int c_rank = static_cast<int>(cluster.block_rank());
    const bool is_leader = (c_rank == 0);
    const std::uint32_t cluster_id = blockIdx.x / C;

    if constexpr (C > 1) cluster_arrive();
    pdl_wait();
    if constexpr (C > 1) cluster_wait();

    std::uint32_t fb_count = 0u;
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(fb_count) : "l"(ep.fallback_count) : "memory");
    if (fb_count == 0u) {
        if constexpr (C > 1) cluster.sync();
        pdl_trigger();
        return;
    }

    const bool any_gram_active =
        (p.any_grammar_active_dev != nullptr) ? (ld_acquire_sys_i32(p.any_grammar_active_dev) != 0) : true;
    const std::uint32_t max_qlen = ep.max_qlen;
    const std::uint32_t num_clusters = gridDim.x / C;
    const int vectors = p.logits.width / 4;
    const int vec_begin = static_cast<int>(static_cast<long long>(vectors) * c_rank / C);
    const int vec_end = static_cast<int>(static_cast<long long>(vectors) * (c_rank + 1) / C);
    const std::uint32_t base_gram_cap = p.bitmask_per_row ? p.row_capacity : p.request_capacity;
    const std::uint32_t gram_cap = p.grammar_capacity ? p.grammar_capacity : base_gram_cap;
    const std::uint32_t dban_cap = p.dynamic_banned_capacity ? p.dynamic_banned_capacity : p.request_capacity;
    const std::uint32_t q_slab_cap = p.q_logits_slab_capacity ? p.q_logits_slab_capacity : p.request_capacity;
    const std::size_t q_row_stride =
        p.q_logits_row_stride ? p.q_logits_row_stride : static_cast<std::size_t>(p.logits.width);
    const bool has_bulk =
        (Tp == 1) || (p.exchange.bulk_inbox[0] != nullptr && cluster_id < p.exchange.bulk_slot_capacity);

    for (std::uint32_t fi = cluster_id; fi < fb_count; fi += num_clusters) {
        const std::uint32_t task = ep.fallback_tasks[fi];
        const std::uint32_t fb_mode = ep.fallback_flags[task];
        const std::uint32_t b = task / max_qlen;
        if (p.active_req_mask != nullptr && p.active_req_mask[b] == 0) continue;
        const std::uint32_t j = task % max_qlen;
        const QuerySpan span = p.query_spans[b];
        const std::uint32_t eff_rows = min(span.row_count, min(max_qlen, p.row_capacity - span.row_begin));
        const std::uint32_t m = eff_rows - 1u;
        const std::uint32_t row = span.row_begin + j;
        const std::uint32_t g_idx = resolve_grammar_idx(p.grammar_row_map, p.bitmask_per_row ? row : b);

        const float t_req_raw = p.temperatures ? p.temperatures[b] : 0.0f;
        const std::int32_t tk = p.top_k ? p.top_k[b] : 0;
        const float tp_val = p.top_p ? p.top_p[b] : 1.0f;
        const float mp_val = p.min_p ? p.min_p[b] : 0.0f;
        const float t_req = fmaxf(t_req_raw, kMinTemperature);
        const float t_draft_raw = p.draft_temperatures ? p.draft_temperatures[b] : -1.0f;
        const std::int32_t q_slot_b = ep.q_logits_slot_ids ? ep.q_logits_slot_ids[b] : static_cast<std::int32_t>(b);
        const bool has_valid_q_logits =
            (p.q_logits != nullptr) && (q_slot_b >= 0) &&
            (static_cast<std::uint32_t>(q_slot_b) < q_slab_cap);
        const float t_draft = has_valid_q_logits ? markov_detail::effective_temperature(t_req_raw, t_draft_raw) : 0.0f;
        const std::uint64_t seed = p.rng_seeds ? p.rng_seeds[b] : 0ull;
        const std::uint32_t round = p.rng_counters ? static_cast<std::uint32_t>(p.rng_counters[b]) : 0u;

        const RowMaskCtx mask = prepare_row_mask_ctx(
            any_gram_active, p.grammar_bitmask, p.bitmask_stride_words, p.bitmask_is_sharded, gram_cap,
            p.grammar_active, gram_cap, g_idx, p.dynamic_banned_tokens, dban_cap, b,
            vec_begin, vec_end, p.logits.vocab_begin, p.logits.width, smem_bm, kBmWords,
            smem.row_gram_active, smem.bm_warp_pop);

        if (fb_mode >= 2u && is_leader) {
            if (threadIdx.x == 0) {
                smem.fast_s_max = ep.fallback_s_max[task];
                smem.fast_z_final = ep.fallback_z_final[task];
            }
            if (fb_mode == 3u && threadIdx.x < 128) {
                const std::size_t hoff = static_cast<std::size_t>(task) * 128u + threadIdx.x;
                smem.fast_hist_sum[threadIdx.x] = ep.fallback_hist_sum[hoff];
                smem.fast_hist_cnt[threadIdx.x] = ep.fallback_hist_cnt[hoff];
            }
        }
        if (fb_mode >= 2u) __syncthreads();

        const float* p_row_f = p.logits.data + static_cast<std::size_t>(row) * p.logits.row_stride;
        const float4* p_row_f4 = reinterpret_cast<const float4*>(p_row_f);
        verify_phase1_fallback_row<C, Tp>(
            cluster, smem, ep, cluster_id, task, b, j, m, row, g_idx, span,
            p_row_f, p_row_f4, vec_begin, vec_end, t_req, tk, tp_val, mp_val,
            t_draft, q_slot_b, has_valid_q_logits, q_row_stride, seed, round, mask,
            has_bulk, fb_mode >= 2u, fb_mode == 3u);
        __syncthreads();
        if constexpr (C > 1) cluster.sync();
    }
    if constexpr (C > 1) cluster.sync();
    pdl_trigger();
}

// Phase 2: Lightweight B-cluster accept decision & residual resampling ONLY for rejected stochastic requests.
// Uses direct q_logits_slab[slot_ids[b], a, :] indexing (ZERO gather copy!) and skips q_logits loads +
// Philox + logf/expf on the vast majority of vocab tokens outside the filtered support!
template <int C, int Tp>
__global__ void __launch_bounds__(kThreads, 2)
verify_filtered_phase2_kernel(const __grid_constant__ VerifyFilteredExParams ep) {
    constexpr int kBmWords = bitmask_smem_words<C, Tp>();
    __shared__ std::uint64_t warp_keys[kWarps];
    __shared__ std::uint64_t warp_keys2[kWarps];
    __shared__ std::uint64_t cta_keys[C];
    __shared__ std::uint64_t cta_keys2[C];
    __shared__ std::uint32_t cta_eq[C];
    __shared__ std::uint32_t cta_eq_prefix[C];
    __shared__ std::uint32_t warp_u32[kWarps * 3];
    __shared__ float warp_f32[kWarps];
    __shared__ std::uint32_t tie_warp_totals[kWarps];
    __shared__ std::uint32_t bm_warp_pop[kWarps];
    __shared__ std::uint32_t gram_fence_flag;
    __shared__ std::uint32_t row_gram_active;
    __shared__ std::uint32_t phase2_meta[3];  // [0]=raw_accepted, [1]=truncated, [2]=trunc_j
    __shared__ alignas(16) std::uint32_t smem_bm[kBmWords];

    const VerifyFilteredParams& p = ep.p;
    cg::cluster_group cluster = cg::this_cluster();
    const int c_rank = static_cast<int>(cluster.block_rank());
    const bool is_leader = (c_rank == 0);
    const std::uint32_t cluster_id = blockIdx.x / C;

    if constexpr (C > 1) cluster_arrive();
    pdl_wait();
    if constexpr (C > 1) cluster_wait();
    if (p.active_req_mask != nullptr && p.active_req_mask[p.request_capacity] == 0) return;

    // Phase 2 is launched ONLY immediately after verify_filtered_phase1_kernel on the exact same
    // stream inside dispatch_verify_filtered_ex_tp. Phase 1 already executed acquire_grammar_bitmask_fence
    // (establishing host-pinned UVA mask visibility), so Phase 2 skips the redundant UVA spin-fence
    // and reads only any_grammar_active_dev once via thread 0 -> SMEM.
    bool any_gram_active = true;
    if (p.any_grammar_active_dev != nullptr) {
        if (threadIdx.x == 0) {
            gram_fence_flag = (*p.any_grammar_active_dev != 0) ? 1u : 0u;
        }
        __syncthreads();
        any_gram_active = (gram_fence_flag != 0u);
    }

    const std::uint32_t raw_req_count = *p.request_count;
    if (raw_req_count > p.request_capacity) __trap();
    const std::uint32_t req_count = raw_req_count;
    // Deterministically clear padded request slots so every [0, request_capacity) entry is written each step.
    if (blockIdx.x == 0 && p.trigger_fired_out != nullptr) {
        for (std::uint32_t b = req_count + threadIdx.x; b < p.request_capacity; b += kThreads) {
            p.trigger_fired_out[b] = 0u;
        }
    }
    const std::uint32_t max_qlen = ep.max_qlen;
    const std::uint32_t num_clusters = gridDim.x / C;
    const int vectors = p.logits.width / 4;
    const int vec_begin = static_cast<int>(static_cast<long long>(vectors) * c_rank / C);
    const int vec_end = static_cast<int>(static_cast<long long>(vectors) * (c_rank + 1) / C);
    const std::int32_t total_vocab = p.logits.width * Tp;
    const std::uint32_t base_gram_cap = p.bitmask_per_row ? p.row_capacity : p.request_capacity;
    const std::uint32_t gram_cap = p.grammar_capacity ? p.grammar_capacity : base_gram_cap;
    const std::uint32_t dban_cap = p.dynamic_banned_capacity ? p.dynamic_banned_capacity : p.request_capacity;
    const std::uint32_t q_slab_cap = p.q_logits_slab_capacity ? p.q_logits_slab_capacity : p.request_capacity;
    const std::size_t q_row_stride =
        p.q_logits_row_stride ? p.q_logits_row_stride : static_cast<std::size_t>(p.logits.width);

    for (std::uint32_t b = blockIdx.x / C; b < req_count; b += num_clusters) {
        if (p.active_req_mask != nullptr && p.active_req_mask[b] == 0) continue;
        const QuerySpan span = p.query_spans[b];
        if (span.row_count == 0u) {
            if (is_leader && threadIdx.x == 0 && p.trigger_fired_out != nullptr) p.trigger_fired_out[b] = 0u;
            continue;
        }
        if (span.row_begin >= p.row_capacity || span.row_count > p.row_capacity - span.row_begin ||
            span.row_count > max_qlen || (span.row_count - 1u) > p.draft_tokens.row_stride) {
            __trap();
        }
        const std::uint32_t m = span.row_count - 1u;
        const std::uint32_t base_task = b * max_qlen;
        const float t_req_raw = p.temperatures ? p.temperatures[b] : 0.0f;
        const std::int32_t tk = p.top_k ? p.top_k[b] : 0;
        const bool is_greedy = (t_req_raw <= 0.0f) || (tk == 1);
        const TokenId guard = (p.trigger_guard_tokens != nullptr) ? p.trigger_guard_tokens[b] : -1;

        // Compute raw_accepted and optional GPU-side trigger guard truncation ONCE per CTA (thread 0 -> SMEM)
        // instead of all 256 threads redundantly polling row_summaries and UVA grammar_active!
        if (threadIdx.x == 0) {
            std::uint32_t raw_acc = m;
            for (std::uint32_t j = 0; j < m; ++j) {
                if (ep.row_summaries[base_task + j].accept == 0u) {
                    raw_acc = j;
                    break;
                }
            }
            std::uint32_t trunc = 0u;
            std::uint32_t trunc_j = raw_acc;
            if (guard >= 0) {
                const TokenId* drafts = p.draft_tokens.row(b);
                for (std::uint32_t j = 0; j < raw_acc; ++j) {
                    const bool row_gram =
                        (ep.row_summaries[base_task + j].forced != 0u) ||
                        verify_row_is_constrained(p, any_gram_active, span.row_begin + j, b, total_vocab);
                    if (drafts[j] == guard && !row_gram) {
                        trunc = 1u;
                        trunc_j = j;
                        break;
                    }
                }
            }
            phase2_meta[0] = raw_acc;
            phase2_meta[1] = trunc;
            phase2_meta[2] = trunc_j;
        }
        __syncthreads();
        const std::uint32_t raw_accepted = phase2_meta[0];
        if (phase2_meta[1] != 0u) {
            if (is_leader && threadIdx.x == 0) {
                p.accepted_counts[b] = phase2_meta[2];
                p.sampled_tokens[b] = guard;
                if (p.trigger_fired_out != nullptr) p.trigger_fired_out[b] = 1u;
                if (p.rng_counters != nullptr) p.rng_counters[b] += 1ull;
            }
            __syncthreads();
            continue;
        }

        const std::uint32_t accepted = raw_accepted;
        const VerifyRowSummary& summ = ep.row_summaries[base_task + accepted];
        const std::uint32_t row_a = span.row_begin + accepted;

        if (is_greedy || accepted == m || summ.forced != 0u) {
            if (is_leader && threadIdx.x == 0) {
                const TokenId chosen = summ.bonus_tok;
                p.accepted_counts[b] = accepted;
                p.sampled_tokens[b] = chosen;
                if (p.trigger_fired_out != nullptr) {
                    const bool row_gram =
                        (summ.forced != 0u) || verify_row_is_constrained(p, any_gram_active, row_a, b, total_vocab);
                    p.trigger_fired_out[b] = (guard >= 0 && chosen == guard && !row_gram) ? 1u : 0u;
                }
                if (p.rng_counters != nullptr) p.rng_counters[b] += 1ull;
            }
            __syncthreads();
            continue;
        }

        // Rejected stochastic request at position a < m -> residual max(p_filt - q, 0) with fallback p_filt.
        const LogSumExp lse_q = summ.lse_q;
        const bool has_shift_q = (summ.has_shift_q != 0u);
        const float raw_shift_q = summ.raw_shift_q;
        const float t_req = fmaxf(t_req_raw, kMinTemperature);
        const float t_draft_raw = p.draft_temperatures ? p.draft_temperatures[b] : -1.0f;
        const std::uint64_t seed = p.rng_seeds ? p.rng_seeds[b] : 0ull;
        const std::uint32_t round = p.rng_counters ? static_cast<std::uint32_t>(p.rng_counters[b]) : 0u;
        const std::uint32_t pos_a = span.first_position + 1u + accepted;
        if (accepted >= p.draft_tokens.row_stride) __trap();
        const TokenId x_a = p.draft_tokens.row(b)[accepted];
        const std::int32_t q_slot = ep.q_logits_slot_ids ? ep.q_logits_slot_ids[b] : static_cast<std::int32_t>(b);
        const bool has_valid_q_logits =
            (p.q_logits != nullptr) && (q_slot >= 0) &&
            (static_cast<std::uint32_t>(q_slot) < q_slab_cap);
        const float t_draft =
            has_valid_q_logits ? markov_detail::effective_temperature(t_req_raw, t_draft_raw) : 0.0f;
        if (t_draft > 0.0f && has_valid_q_logits && accepted >= p.q_logits_req_stride_steps) __trap();
        const float* q_row_f = (t_draft > 0.0f && has_valid_q_logits)
            ? (p.q_logits + (static_cast<std::size_t>(q_slot) * p.q_logits_req_stride_steps + accepted) * q_row_stride)
            : nullptr;

        // ---- Fast Phase 2 Path: ZERO target_logits reads! Only <= 128 kept tokens from Phase 1! ----
        if (summ.fast_kept_count > 0u && ep.fast_kept != nullptr) {
            if (is_leader) {
                const int n_k = static_cast<int>(summ.fast_kept_count);
                const FastKeptItem* kept = ep.fast_kept + static_cast<std::size_t>(base_task + accepted) * kFastTopKMax;
                std::uint64_t best_res = kEmptyKey;
                std::uint64_t best_fb = kEmptyKey;
                const bool local_only_q = (t_draft > 0.0f && q_row_f != nullptr && Tp > 1);
                if (static_cast<int>(threadIdx.x) < n_k) {
                    const FastKeptItem item = kept[threadIdx.x];
                    const std::uint32_t tok = item.tok;
                    const bool take = (!local_only_q) ||
                                      (static_cast<int>(tok) >= p.logits.vocab_begin &&
                                       static_cast<int>(tok) < p.logits.vocab_begin + p.logits.width);
                    if (take) {
                        const Philox4 words = philox4x32_10(tok >> 2, pos_a, kDomainTarget, round, seed);
                        const float g = gumbel_from_word(words.v[tok & 3u]);
                        float qv = 0.0f;
                        if (t_draft == 0.0f) {
                            qv = (static_cast<TokenId>(tok) == x_a) ? 1.0f : 0.0f;
                        } else if (q_row_f != nullptr) {
                            const float lq = q_row_f[static_cast<int>(tok) - p.logits.vocab_begin];
                            qv = prob_from_lse(scaled_logit_shifted(lq, has_shift_q, raw_shift_q, t_draft), lse_q);
                        }
                        const float diff = item.prob - qv;
                        const float res_score = (diff > 0.0f) ? __fadd_rn(logf(diff), g) : -CUDART_INF_F;
                        const float fb_score = __fadd_rn(item.scaled_s, g);
                        if (isfinite(res_score)) best_res = make_key(__float_as_uint(res_score), tok);
                        if (isfinite(fb_score)) best_fb = make_key(__float_as_uint(fb_score), tok);
                    }
                }
                best_res = cta_key_max<kThreads>(best_res, warp_keys);
                best_fb = cta_key_max<kThreads>(best_fb, warp_keys2);
                if (threadIdx.x == 0) {
                    TokenId chosen = kEmptySupportSentinel;
                    if (local_only_q) {
                        std::uint64_t res_word = 0ull, fb_word = 0ull;
                        merge_row_key_word_pair<Tp>(p.exchange, row_a, cluster_id, best_res, best_fb, res_word, fb_word);
                        chosen = decode_exchange_token_strict(res_word);
                        if (chosen < 0) chosen = decode_exchange_token_strict(fb_word);
                    } else {
                        // dg1 or TP==1: every rank already evaluated ALL n_k global kept tokens -> ZERO NVLink!
                        chosen = decode_key_token_strict(best_res);
                        if (chosen < 0) chosen = decode_key_token_strict(best_fb);
                    }
                    p.accepted_counts[b] = accepted;
                    p.sampled_tokens[b] = chosen;
                    if (p.trigger_fired_out != nullptr) {
                        p.trigger_fired_out[b] =
                            (guard >= 0 && chosen == guard &&
                             !verify_row_is_constrained(p, any_gram_active, row_a, b, total_vocab))
                                ? 1u
                                : 0u;
                    }
                    if (p.rng_counters != nullptr) p.rng_counters[b] += 1ull;
                }
            }
            __syncthreads();
            if constexpr (C > 1) cluster.sync();
            continue;
        }

        SupportInfo sup = summ.sup;
        const float4* p_row = reinterpret_cast<const float4*>(
            p.logits.data + static_cast<std::size_t>(row_a) * p.logits.row_stride);
        const float4* q_row = reinterpret_cast<const float4*>(q_row_f);

        if (sup.all_nonfinite) {
            if (is_leader && threadIdx.x == 0) {
                p.accepted_counts[b] = accepted;
                p.sampled_tokens[b] = kEmptySupportSentinel;
                if (p.trigger_fired_out != nullptr) p.trigger_fired_out[b] = 0u;
                if (p.rng_counters != nullptr) p.rng_counters[b] += 1ull;
            }
            __syncthreads();
            if constexpr (C > 1) cluster.sync();
            continue;
        }

        const std::uint32_t g_idx_a = resolve_grammar_idx(p.grammar_row_map, p.bitmask_per_row ? row_a : b);
        const RowMaskCtx mask = prepare_row_mask_ctx(
            any_gram_active, p.grammar_bitmask, p.bitmask_stride_words, p.bitmask_is_sharded, gram_cap,
            p.grammar_active, gram_cap, g_idx_a, p.dynamic_banned_tokens, dban_cap, b,
            vec_begin, vec_end, p.logits.vocab_begin, p.logits.width, smem_bm, kBmWords,
            row_gram_active, bm_warp_pop);

        // Recompute CTA-local tie prefix/count for C2 cluster in the ultra-rare partial-tie case.
        if (sup.has_tie != 0u && !sup.all_nonfinite) {
            std::uint32_t my_eq = 0u;
            for (int base = vec_begin; base < vec_end; base += kThreads * kUnroll) {
                float4 v[kUnroll];
#pragma unroll
                for (int u = 0; u < kUnroll; ++u) {
                    const int vec = base + u * kThreads + static_cast<int>(threadIdx.x);
                    if (vec < vec_end) v[u] = load_logits_masked(p_row, vec, p.logits.vocab_begin, mask);
                }
#pragma unroll
                for (int u = 0; u < kUnroll; ++u) {
                    const int vec = base + u * kThreads + static_cast<int>(threadIdx.x);
                    if (vec < vec_end) {
                        const float vals[4] = {v[u].x, v[u].y, v[u].z, v[u].w};
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float s = scaled_logit_shifted(vals[i], sup.has_shift != 0u, sup.raw_shift, t_req);
                            if (isfinite(s) && ordered_score(__float_as_uint(s)) == sup.tie_ord &&
                                (!sup.use_min_p || expf(s - sup.s_max) >= sup.min_p)) {
                                my_eq += 1u;
                            }
                        }
                    }
                }
            }
            float df = 0.0f;
            std::uint32_t c_eq = 0u;
            cta_sum_f32_u32<kThreads>(0.0f, my_eq, warp_f32, warp_u32, df, c_eq);
            if (threadIdx.x == 0) cluster_write_leader_slot<C>(cluster, c_rank, cta_eq, c_eq);
            __syncthreads();
            if constexpr (C > 1) cluster.sync();
            asm volatile("" ::: "memory");
            if (is_leader && threadIdx.x == 0) {
                std::uint32_t run = 0u;
#pragma unroll
                for (int k = 0; k < C; ++k) {
                    cta_eq_prefix[k] = run;
                    run += cta_eq[k];
                }
            }
            __syncthreads();
            if constexpr (C > 1) cluster.sync();
            asm volatile("" ::: "memory");
            sup.cta_tie_prefix = cluster_read_from_leader<C>(cluster, is_leader, &cta_eq_prefix[c_rank]);
            sup.cta_tie_count = cluster_read_from_leader<C>(cluster, is_leader, &cta_eq[c_rank]);
            __syncthreads();
            if constexpr (C > 1) cluster.sync();
        }

        const std::uint32_t base_tie = sup.rank_tie_prefix + sup.cta_tie_prefix;
        const std::uint32_t tie_budget = (sup.has_tie && sup.tie_keep_count > base_tie)
            ? (sup.tie_keep_count - base_tie)
            : 0u;
        const bool partial_tie_cta = (sup.has_tie != 0u) && (tie_budget > 0u) && (tie_budget < sup.cta_tie_count);
        const bool keep_all_ties_cta = (sup.has_tie == 0u) || (tie_budget >= sup.cta_tie_count);
        const float inv_z = (sup.z_final > 0.0f) ? __fdiv_rn(1.0f, sup.z_final) : 0.0f;

        std::uint64_t best_res = kEmptyKey;
        std::uint64_t best_fb = kEmptyKey;

        if (!sup.all_nonfinite) {
            if (!partial_tie_cta && mask.do_grammar && mask.cta_allowed_cnt == 0u) {
                // Empty local grammar shard: 0 HBM reads of p_row or q_row!
            } else if (!partial_tie_cta && mask.do_grammar && mask.cta_allowed_cnt <= 64u) {
                // Sparse allowed-set fast-path for Phase 2 fallback residual (<= 64 scalar gathers!).
                const float* p_row_f = reinterpret_cast<const float*>(p_row);
                const int n_words = mask.bm_valid_words;
                const int base_col = (mask.bm_word_offset << 5) - mask.bm_base_tok;
                for (int wi = static_cast<int>(threadIdx.x); wi < n_words; wi += kThreads) {
                    std::uint32_t w = mask.bm_ptr[wi];
                    while (w != 0u) {
                        const int bit = __ffs(static_cast<int>(w)) - 1;
                        w &= (w - 1u);
                        const int local_col = base_col + (wi << 5) + bit;
                        const std::int32_t gt = p.logits.vocab_begin + local_col;
                        if (mask.has_dyn_ban &&
                            (gt == mask.ban0 || gt == mask.ban1 || gt == mask.ban2 || gt == mask.ban3)) {
                            continue;
                        }
                        const float sp = scaled_logit_shifted(__ldcs(p_row_f + local_col), sup.has_shift != 0u, sup.raw_shift, t_req);
                        if (isfinite(sp)) {
                            const std::uint32_t ord = ordered_score(__float_as_uint(sp));
                            if (ord >= sup.cutoff_ord &&
                                (!sup.has_tie || ord > sup.tie_ord || keep_all_ties_cta)) {
                                const float wv = expf(sp - sup.s_max);
                                if (!sup.use_min_p || wv >= sup.min_p) {
                                    const std::uint32_t tok = static_cast<std::uint32_t>(gt);
                                    const Philox4 words = philox4x32_10(tok >> 2, pos_a, kDomainTarget, round, seed);
                                    const float g = gumbel_from_word(words.v[tok & 3u]);
                                    float qv = 0.0f;
                                    if (t_draft == 0.0f) {
                                        qv = (static_cast<TokenId>(tok) == x_a) ? 1.0f : 0.0f;
                                    } else if (q_row_f != nullptr) {
                                        qv = prob_from_lse(scaled_logit_shifted(q_row_f[local_col], has_shift_q, raw_shift_q, t_draft), lse_q);
                                    }
                                    const float diff = wv * inv_z - qv;
                                    const float res_score =
                                        (diff > 0.0f) ? __fadd_rn(logf(diff), g) : -CUDART_INF_F;
                                    const float fb_score = __fadd_rn(__fsub_rn(sp, sup.s_max), g);
                                    best_res = key_max(best_res, make_key(__float_as_uint(res_score), tok));
                                    best_fb = key_max(best_fb, make_key(__float_as_uint(fb_score), tok));
                                }
                            }
                        }
                    }
                }
            } else if (!partial_tie_cta) {
                for (int base = vec_begin; base < vec_end; base += kThreads * kUnroll) {
                    float4 vp[kUnroll];
#pragma unroll
                    for (int u = 0; u < kUnroll; ++u) {
                        const int vec = base + u * kThreads + static_cast<int>(threadIdx.x);
                        if (vec < vec_end) vp[u] = load_logits_masked(p_row, vec, p.logits.vocab_begin, mask);
                    }
#pragma unroll
                    for (int u = 0; u < kUnroll; ++u) {
                        const int vec = base + u * kThreads + static_cast<int>(threadIdx.x);
                        if (vec < vec_end) {
                            const float lp[4] = {vp[u].x, vp[u].y, vp[u].z, vp[u].w};
                            float sp_arr[4];
                            float pv_arr[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            std::uint32_t kept_mask = 0u;
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                const float sp = scaled_logit_shifted(lp[i], sup.has_shift != 0u, sup.raw_shift, t_req);
                                sp_arr[i] = sp;
                                if (isfinite(sp)) {
                                    const std::uint32_t ord = ordered_score(__float_as_uint(sp));
                                    if (ord >= sup.cutoff_ord &&
                                        (!sup.has_tie || ord > sup.tie_ord || keep_all_ties_cta)) {
                                        const float wv = expf(sp - sup.s_max);
                                        if (!sup.use_min_p || wv >= sup.min_p) {
                                            kept_mask |= (1u << i);
                                            pv_arr[i] = wv * inv_z;
                                        }
                                    }
                                }
                            }
                            // Only touch q_row + Philox + logf/expf for quads with >=1 token in filtered support!
                            if (kept_mask != 0u) {
                                const std::uint32_t id0 = static_cast<std::uint32_t>(p.logits.vocab_begin + 4 * vec);
                                const Philox4 words = philox4x32_10(id0 >> 2, pos_a, kDomainTarget, round, seed);
                                const float4 vq = (q_row != nullptr)
                                    ? load_logits(q_row + vec)
                                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                                const float lq[4] = {vq.x, vq.y, vq.z, vq.w};
#pragma unroll
                                for (int i = 0; i < 4; ++i) {
                                    if (kept_mask & (1u << i)) {
                                        const std::uint32_t tok = id0 + i;
                                        const float g = gumbel_from_word(words.v[i]);
                                        float qv = 0.0f;
                                        if (t_draft == 0.0f) {
                                            qv = (static_cast<TokenId>(tok) == x_a) ? 1.0f : 0.0f;
                                        } else if (q_row != nullptr) {
                                            qv = prob_from_lse(scaled_logit_shifted(lq[i], has_shift_q, raw_shift_q, t_draft), lse_q);
                                        }
                                        const float diff = pv_arr[i] - qv;
                                        const float res_score =
                                            (diff > 0.0f) ? __fadd_rn(logf(diff), g) : -CUDART_INF_F;
                                        const float fb_score = __fadd_rn(__fsub_rn(sp_arr[i], sup.s_max), g);
                                        best_res = key_max(best_res, make_key(__float_as_uint(res_score), tok));
                                        best_fb = key_max(best_fb, make_key(__float_as_uint(fb_score), tok));
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                std::uint32_t running_ties = 0u;
                for (int base = vec_begin; base < vec_end; base += kThreads) {
                    const int vec = base + static_cast<int>(threadIdx.x);
                    const bool valid = (vec < vec_end);
                    float4 vp = valid ? load_logits_masked(p_row, vec, p.logits.vocab_begin, mask)
                                      : make_float4(-CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F);
                    const float lp[4] = {vp.x, vp.y, vp.z, vp.w};
                    std::uint32_t eq_mask = 0u, my_eq = 0u;
                    float s_arr[4];
                    std::uint32_t ord_arr[4];
                    if (valid) {
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            s_arr[i] = scaled_logit_shifted(lp[i], sup.has_shift != 0u, sup.raw_shift, t_req);
                            ord_arr[i] = isfinite(s_arr[i]) ? ordered_score(__float_as_uint(s_arr[i])) : 0u;
                            if (isfinite(s_arr[i]) && ord_arr[i] == sup.tie_ord &&
                                (!sup.use_min_p || expf(s_arr[i] - sup.s_max) >= sup.min_p)) {
                                eq_mask |= (1u << i);
                                my_eq += 1u;
                            }
                        }
                    }
                    // CTA exclusive prefix of ties.
                    const int lane = static_cast<int>(threadIdx.x) & 31;
                    const int warp = static_cast<int>(threadIdx.x) >> 5;
                    std::uint32_t tx = my_eq;
#pragma unroll
                    for (int offset = 1; offset < 32; offset <<= 1) {
                        const std::uint32_t up = __shfl_up_sync(kFullMask, tx, offset);
                        if (lane >= offset) tx += up;
                    }
                    if (lane == 31) tie_warp_totals[warp] = tx;
                    __syncthreads();
                    std::uint32_t wpref = 0u;
                    for (int w = 0; w < warp; ++w) wpref += tie_warp_totals[w];
                    const std::uint32_t pref = running_ties + wpref + tx - my_eq;
                    const std::uint32_t chunk_tot =
                        tie_warp_totals[0] + tie_warp_totals[1] + tie_warp_totals[2] + tie_warp_totals[3] +
                        tie_warp_totals[4] + tie_warp_totals[5] + tie_warp_totals[6] + tie_warp_totals[7];
                    __syncthreads();
                    running_ties += chunk_tot;

                    if (valid) {
                        std::uint32_t kept_mask = 0u;
                        std::uint32_t tie_idx = pref;
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            bool kept = false;
                            if (eq_mask & (1u << i)) {
                                kept = (tie_idx < tie_budget);
                                tie_idx += 1u;
                            } else if (isfinite(s_arr[i]) && ord_arr[i] > sup.tie_ord &&
                                       (!sup.use_min_p || expf(s_arr[i] - sup.s_max) >= sup.min_p)) {
                                kept = true;
                            }
                            if (kept) kept_mask |= (1u << i);
                        }
                        if (kept_mask != 0u) {
                            const std::uint32_t id0 = static_cast<std::uint32_t>(p.logits.vocab_begin + 4 * vec);
                            const Philox4 words = philox4x32_10(id0 >> 2, pos_a, kDomainTarget, round, seed);
                            const float4 vq = (q_row != nullptr)
                                ? load_logits(q_row + vec)
                                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                            const float lq[4] = {vq.x, vq.y, vq.z, vq.w};
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                if (kept_mask & (1u << i)) {
                                    const std::uint32_t tok = id0 + i;
                                    const float g = gumbel_from_word(words.v[i]);
                                    const float pv = expf(s_arr[i] - sup.s_max) * inv_z;
                                    float qv = 0.0f;
                                    if (t_draft == 0.0f) {
                                        qv = (static_cast<TokenId>(tok) == x_a) ? 1.0f : 0.0f;
                                    } else if (q_row != nullptr) {
                                        qv = prob_from_lse(scaled_logit_shifted(lq[i], has_shift_q, raw_shift_q, t_draft), lse_q);
                                    }
                                    const float diff = pv - qv;
                                    const float res_score =
                                        (diff > 0.0f) ? __fadd_rn(logf(diff), g) : -CUDART_INF_F;
                                    const float fb_score = __fadd_rn(__fsub_rn(s_arr[i], sup.s_max), g);
                                    best_res = key_max(best_res, make_key(__float_as_uint(res_score), tok));
                                    best_fb = key_max(best_fb, make_key(__float_as_uint(fb_score), tok));
                                }
                            }
                        }
                    }
                }
            }
        }

        best_res = cta_key_max<kThreads>(best_res, warp_keys);
        best_fb = cta_key_max<kThreads>(best_fb, warp_keys2);
        if constexpr (C > 1) {
            if (threadIdx.x == 0) {
                cluster.map_shared_rank(cta_keys, 0)[c_rank] = best_res;
                cluster.map_shared_rank(cta_keys2, 0)[c_rank] = best_fb;
            }
            __syncwarp();
            cluster.sync();
            if (is_leader && threadIdx.x == 0) {
#pragma unroll
                for (int k = 1; k < C; ++k) {
                    best_res = key_max(best_res, cta_keys[k]);
                    best_fb = key_max(best_fb, cta_keys2[k]);
                }
            }
        }
        if (is_leader && threadIdx.x == 0) {
            std::uint64_t res_word = 0ull, fb_word = 0ull;
            merge_row_key_word_pair<Tp>(p.exchange, row_a, cluster_id, best_res, best_fb, res_word, fb_word);
            TokenId chosen = decode_exchange_token_strict(res_word);
            if (chosen < 0) chosen = decode_exchange_token_strict(fb_word);
            p.accepted_counts[b] = accepted;
            p.sampled_tokens[b] = chosen;
            if (p.trigger_fired_out != nullptr) {
                p.trigger_fired_out[b] =
                    (guard >= 0 && chosen == guard &&
                     !verify_row_is_constrained(p, any_gram_active, row_a, b, total_vocab))
                        ? 1u
                        : 0u;
            }
            if (p.rng_counters != nullptr) p.rng_counters[b] += 1ull;
        }
        __syncthreads();
        if constexpr (C > 1) cluster.sync();
    }
    if constexpr (C > 1) cluster.sync();
    // Epilogue PDL trigger: releases downstream consumers after all Phase 2 CTAs complete.
    pdl_trigger();
}

// ------------------------------------------------ Kernel 4 & 5: HX Greedy Argmax Merge & Verify (C4)

template <int Tp>
__global__ void __launch_bounds__(32)
hx_merge_row_argmax_kernel(const __grid_constant__ HxMergeRowArgmaxParams p) {
    pdl_wait();
    pdl_trigger();
    if (threadIdx.x != 0) return;
    const std::uint32_t rows = min(*p.row_count, p.row_capacity);
    for (std::uint32_t r = blockIdx.x; r < rows; r += gridDim.x) {
        const std::uint64_t key = make_local_argmax_key(p.local_vals[r], p.local_ids[r]);
        const std::uint64_t word = merge_row_key_word<Tp>(p.exchange, r, key);
        p.tokens_out[r] = decode_exchange_token_strict(word);
    }
}

template <int Tp>
__global__ void __launch_bounds__(32)
verify_greedy_from_argmax_kernel(const __grid_constant__ VerifyGreedyFromArgmaxParams p) {
    pdl_wait();
    pdl_trigger();
    const unsigned lane = threadIdx.x;
    const std::uint32_t raw_reqs = *p.request_count;
    if (raw_reqs > p.request_capacity) __trap();
    for (std::uint32_t b = blockIdx.x; b < raw_reqs; b += gridDim.x) {
        const QuerySpan span = p.query_spans[b];
        if (span.row_count == 0u) continue;
        if (span.row_begin >= p.row_capacity ||
            span.row_count > p.row_capacity - span.row_begin ||
            static_cast<std::size_t>(span.row_count - 1u) > p.draft_tokens.row_stride) {
            __trap();
        }
        const std::uint32_t m = span.row_count - 1u;
        const TokenId* drafts = p.draft_tokens.row(b);
        std::uint32_t accepted = m;
        TokenId chosen = kEmptySupportSentinel;
        bool done = false;
        // Process up to 32 rows per warp iteration in parallel so K+1 verify rows share 1 NVLink RTT.
        for (std::uint32_t base = 0u; base <= m; base += 32u) {
            const std::uint32_t j = base + lane;
            const bool active = (j <= m);
            TokenId y_j = kEmptySupportSentinel;
            if constexpr (Tp == 1) {
                if (active) {
                    const std::uint32_t row = span.row_begin + j;
                    const std::uint64_t key = make_local_argmax_key(p.local_vals[row], p.local_ids[row]);
                    y_j = decode_key_token_strict(key);
                }
            } else {
                std::uint32_t row = 0u;
                std::uint32_t use = 0u;
                std::uint32_t tag = 0u;
                std::size_t offset = 0u;
                std::uint64_t best = kEmptyKey;
                if (active) {
                    row = span.row_begin + j;
                    const std::uint64_t key = make_local_argmax_key(p.local_vals[row], p.local_ids[row]);
                    use = p.exchange.uses[row] + 1u;
                    const std::uint64_t word = exchange_word(key, use);
                    tag = exchange_tag(word);
                    offset = ((use & 1u) * static_cast<std::size_t>(p.exchange.row_capacity) + row) * Tp;
                    best = word;
#pragma unroll
                    for (int q = 0; q < Tp; ++q) {
                        if (q != p.exchange.rank) {
                            auto* slot = p.exchange.inbox[q] + offset + p.exchange.rank;
                            asm volatile("st.relaxed.sys.global.u64 [%0], %1;" ::"l"(slot), "l"(word) : "memory");
                        }
                    }
                }
                __syncwarp();
                if (active) {
                    junction::xchg::SpinWatch watch;
                    const auto* local = p.exchange.inbox[p.exchange.rank] + offset;
                    for (int q = 0; q < Tp; ++q) {
                        if (q == p.exchange.rank) continue;
                        std::uint64_t seen;
                        for (;;) {
                            asm volatile("ld.relaxed.sys.global.u64 %0, [%1];"
                                         : "=l"(seen) : "l"(local + q) : "memory");
                            if (exchange_tag(seen) == tag) break;
                            watch.check(p.exchange.arena,
                                        [&](bool timeout, unsigned long long now, unsigned long long elapsed) {
                                            if (timeout) {
                                                junction::xchg::wait_timeout(p.exchange.arena,
                                                                             junction::kWaitHeadExchange,
                                                                             p.exchange.rank, tag, q, row,
                                                                             exchange_tag(seen), now, elapsed);
                                            }
                                        });
                        }
                        if (seen > best) best = seen;
                    }
                    p.exchange.uses[row] = use;
                    y_j = decode_exchange_token_strict(best);
                }
            }
            const bool mismatch = active && (j < m) && (y_j < 0 || y_j != drafts[j]);
            const unsigned mm_mask = __ballot_sync(kFullMask, mismatch);
            if (mm_mask != 0u) {
                const int first_lane = __ffs(static_cast<int>(mm_mask)) - 1;
                accepted = base + static_cast<std::uint32_t>(first_lane);
                chosen = __shfl_sync(kFullMask, y_j, first_lane);
                done = true;
                break;
            }
            if (base + 32u > m) {
                const int last_lane = static_cast<int>(m - base);
                accepted = m;
                chosen = __shfl_sync(kFullMask, y_j, last_lane);
                done = true;
                break;
            }
        }
        if (lane == 0u && done) {
            p.accepted_counts[b] = accepted;
            p.sampled_tokens[b] = chosen;
            if (p.rng_counters != nullptr) p.rng_counters[b] += 1ull;
        }
    }
}

// ------------------------------------------------ Kernel 6: Sharded Token Logprob via HX LSE

template <int Tp>
__global__ void __launch_bounds__(kThreads)
sharded_token_logprob_kernel(const __grid_constant__ ShardedTokenLogprobParams p) {
    __shared__ LogSumExp warp_lse[kWarps];
    pdl_wait();
    pdl_trigger();
    const int vectors = p.logits.width / 4;
    for (std::uint32_t row = blockIdx.x; row < p.row_capacity; row += gridDim.x) {
        const float* row_f = p.logits.data + static_cast<std::size_t>(row) * p.logits.row_stride;
        const float4* row_f4 = reinterpret_cast<const float4*>(row_f);
        LogSumExp mine = empty_lse();
        for (int vec = static_cast<int>(threadIdx.x); vec < vectors; vec += kThreads) {
            const float4 v = load_logits(row_f4 + vec);
            const float vals[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                mine = merge_lse(mine, {vals[i], vals[i] == -CUDART_INF_F ? 0.0f : 1.0f});
            }
        }
        const LogSumExp local_lse = cta_merge_lse<kThreads>(mine, warp_lse);
        if (threadIdx.x == 0) {
            const TokenId tok = p.token_ids[row];
            const bool owns = (tok >= p.logits.vocab_begin && tok < p.logits.vocab_begin + p.logits.width);
            const float local_s = owns ? row_f[tok - p.logits.vocab_begin] : -CUDART_INF_F;
            float max_arr[Tp], sum_arr[Tp], s_arr[Tp];
            exchange_float_allgather<Tp>(p.exchange, row, local_lse.max, max_arr);
            exchange_float_allgather<Tp>(p.exchange, row, local_lse.sumexp, sum_arr);
            exchange_float_allgather<Tp>(p.exchange, row, local_s, s_arr);
            LogSumExp g_lse = empty_lse();
#pragma unroll
            for (int q = 0; q < Tp; ++q) g_lse = merge_lse(g_lse, {max_arr[q], sum_arr[q]});
            const int owner = (Tp == 1)
                ? (owns ? 0 : -1)
                : ((tok >= 0 && tok < p.logits.width * Tp) ? (tok / p.logits.width) : -1);
            const float s_tok = (owner >= 0 && owner < Tp) ? s_arr[owner] : -CUDART_INF_F;
            p.logprobs_out[row] = (s_tok == -CUDART_INF_F || g_lse.sumexp <= 0.0f)
                ? -CUDART_INF_F
                : (s_tok - (g_lse.max + logf(g_lse.sumexp)));
        }
        __syncthreads();
    }
}

struct TopKLogprobSharedMem {
    std::uint64_t cands[1024];  // <=256+768 during local scan, <=8*128 during TP merge
    LogSumExp warp_lse[kWarps];
    std::uint32_t cand_count;
    std::uint64_t kth_key;
    float peer_max[kHeadExchangeMaxTp];
    float peer_sumexp[kHeadExchangeMaxTp];
    float peer_s[kHeadExchangeMaxTp];
    std::uint32_t peer_k[kHeadExchangeMaxTp];
    std::uint32_t peer_off[kHeadExchangeMaxTp];
    std::uint32_t total_cands;
    float lse_val;
    float g_sumexp;
};

template <int Tp>
__global__ void __launch_bounds__(kThreads, 4)
sharded_token_logprob_topk_kernel(const __grid_constant__ ShardedTokenLogprobTopKParams p) {
    __shared__ TopKLogprobSharedMem smem;
    pdl_wait();
    pdl_trigger();

    const int tid = static_cast<int>(threadIdx.x);
    const std::uint32_t cta_id = static_cast<std::uint32_t>(blockIdx.x);
    const int vectors = p.logits.width / 4;
    const int k = min(max(0, p.top_k), min(p.logits.width * Tp, kFastTopKMax));
    const int local_k = min(k, p.logits.width);
    const bool verify_mode = (p.query_spans != nullptr);
    const std::uint32_t req_limit =
        (verify_mode && p.request_count != nullptr) ? min(*p.request_count, p.request_capacity) : p.request_capacity;

    for (std::uint32_t row = cta_id; row < p.row_capacity; row += gridDim.x) {
        TokenId tok = -1;
        if (verify_mode) {
            const std::uint32_t b = p.row_requests[row];
            if (b >= req_limit) continue;
            if (p.req_score_mask != nullptr && p.req_score_mask[b] == 0u) continue;
            const QuerySpan span = p.query_spans[b];
            if (span.row_count == 0u || row < span.row_begin) continue;
            const std::uint32_t j = row - span.row_begin;
            const std::uint32_t acc = min(p.accepted_counts[b], span.row_count - 1u);
            if (j > acc) continue;
            tok = (j < acc && j < p.draft_tokens.row_stride) ? p.draft_tokens.row(b)[j] : p.next_tokens[b];
        } else {
            tok = p.token_ids[row];
        }

        const float* row_f = p.logits.data + static_cast<std::size_t>(row) * p.logits.row_stride;
        const float4* row_f4 = reinterpret_cast<const float4*>(row_f);
        LogSumExp mine = empty_lse();

        if (local_k > 0) {
            if (tid == 0) {
                smem.cand_count = 0u;
                smem.kth_key = kEmptyKey;
            }
            __syncthreads();

            // 192 float4 vectors = 768 elements max per chunk; invariant cand_count <= 256 guarantees <= 1024.
            for (int vec_base = 0; vec_base < vectors; vec_base += 192) {
                const int vec_lim = min(vectors, vec_base + 192);
                const std::uint64_t cur_kth = smem.kth_key;
                for (int vec = vec_base + tid; vec < vec_lim; vec += kThreads) {
                    const float4 v = load_logits(row_f4 + vec);
                    const float vals[4] = {v.x, v.y, v.z, v.w};
                    const std::uint32_t id0 = static_cast<std::uint32_t>(p.logits.vocab_begin + (vec << 2));
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float x = vals[i];
                        mine = merge_lse(mine, {x, x == -CUDART_INF_F ? 0.0f : 1.0f});
                        const std::uint64_t key = make_key(__float_as_uint(x), id0 + i);
                        if (key > cur_kth) {
                            const std::uint32_t pos = atomicAdd(&smem.cand_count, 1u);
                            if (pos < 1024u) smem.cands[pos] = key;
                        }
                    }
                }
                __syncthreads();
                const std::uint32_t cur_n = min(smem.cand_count, 1024u);
                if (cur_n > 256u) {
                    smem_sort_desc_dynamic(smem.cands, cur_n);
                    if (tid == 0) {
                        smem.kth_key = smem.cands[local_k - 1];
                        smem.cand_count = static_cast<std::uint32_t>(local_k);
                    }
                    __syncthreads();
                }
            }
            const std::uint32_t final_n = min(smem.cand_count, 1024u);
            if (final_n > 1u) {
                smem_sort_desc_dynamic(smem.cands, final_n);
            }
            if (final_n < static_cast<std::uint32_t>(local_k)) {
                for (int i = static_cast<int>(final_n) + tid; i < local_k; i += kThreads) {
                    smem.cands[i] = kEmptyKey;
                }
                __syncthreads();
            }
        } else {
            for (int vec = tid; vec < vectors; vec += kThreads) {
                const float4 v = load_logits(row_f4 + vec);
                const float vals[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    mine = merge_lse(mine, {vals[i], vals[i] == -CUDART_INF_F ? 0.0f : 1.0f});
                }
            }
        }

        const LogSumExp local_lse = cta_merge_lse<kThreads>(mine, smem.warp_lse);
        const bool owns = (tok >= p.logits.vocab_begin && tok < p.logits.vocab_begin + p.logits.width);
        const float local_s = (tid == 0 && owns) ? row_f[tok - p.logits.vocab_begin] : -CUDART_INF_F;

        if constexpr (Tp == 1) {
            if (tid == 0) {
                const float lse_v = (local_lse.sumexp > 0.0f)
                    ? (local_lse.max + logf(local_lse.sumexp))
                    : -CUDART_INF_F;
                smem.lse_val = lse_v;
                smem.g_sumexp = local_lse.sumexp;
                smem.total_cands = static_cast<std::uint32_t>(local_k);
                p.logprobs_out[row] = (local_s == -CUDART_INF_F || local_lse.sumexp <= 0.0f)
                    ? -CUDART_INF_F
                    : (local_s - lse_v);
            }
            __syncthreads();
        } else {
            const HeadExchangeView& hx = p.exchange;
            if (tid == 0) {
                smem.peer_max[hx.rank] = local_lse.max;
                smem.peer_sumexp[hx.rank] = local_lse.sumexp;
                smem.peer_s[hx.rank] = local_s;
                smem.peer_k[hx.rank] = static_cast<std::uint32_t>(local_k);
            }
            __syncthreads();

            const std::uint32_t use = hx.bulk_uses[cta_id] + 1u;
            const std::uint32_t tag = use & ((1u << kExchangeTagBits) - 1u);
            const std::size_t phase_slot =
                (use & 1u) * static_cast<std::size_t>(hx.bulk_slot_capacity) + cta_id;
            const std::size_t my_off = (phase_slot * Tp + hx.rank) * kHeadExchangeBulkStrideWords;

            if (tid < local_k || tid == kFastTopKMax || tid == kFastTopKMax + 1) {
                std::uint64_t w = kEmptyKey;
                if (tid < local_k) {
                    w = smem.cands[tid];
                } else if (tid == kFastTopKMax) {
                    w = (static_cast<std::uint64_t>(__float_as_uint(smem.peer_max[hx.rank])) << 32) |
                        static_cast<std::uint64_t>(__float_as_uint(smem.peer_sumexp[hx.rank]));
                } else {
                    w = (static_cast<std::uint64_t>(__float_as_uint(smem.peer_s[hx.rank])) << 32) |
                        static_cast<std::uint64_t>(smem.peer_k[hx.rank]);
                }
#pragma unroll
                for (int q = 0; q < Tp; ++q) {
                    if (q != hx.rank) {
                        auto* dst = hx.bulk_inbox[q] + my_off + tid;
                        asm volatile("st.relaxed.sys.global.u64 [%0], %1;" ::"l"(dst), "l"(w) : "memory");
                    }
                }
            }
            __syncthreads();

            if (tid == 0) {
                const std::uint64_t flag_w = static_cast<std::uint64_t>(tag);
#pragma unroll
                for (int q = 0; q < Tp; ++q) {
                    if (q != hx.rank) {
                        auto* fdst = hx.bulk_inbox[q] + my_off + (kHeadExchangeBulkStrideWords - 1u);
                        asm volatile("st.release.sys.global.u64 [%0], %1;" ::"l"(fdst), "l"(flag_w) : "memory");
                    }
                }
                junction::xchg::SpinWatch watch;
                for (int q = 0; q < Tp; ++q) {
                    if (q == hx.rank) continue;
                    const std::size_t q_off = (phase_slot * Tp + q) * kHeadExchangeBulkStrideWords;
                    const auto* fsrc = hx.bulk_inbox[hx.rank] + q_off + (kHeadExchangeBulkStrideWords - 1u);
                    std::uint64_t seen;
                    for (;;) {
                        asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(seen) : "l"(fsrc) : "memory");
                        if (exchange_tag(seen) == tag) break;
                        watch.check(hx.arena, [&](bool timeout, unsigned long long now, unsigned long long elapsed) {
                            if (timeout) {
                                junction::xchg::wait_timeout(hx.arena, junction::kWaitHeadExchange, hx.rank, tag, q,
                                                             cta_id, exchange_tag(seen), now, elapsed);
                            }
                        });
                    }
                    const auto* msrc = hx.bulk_inbox[hx.rank] + q_off + kFastTopKMax;
                    const std::uint64_t m0 = ld_sys_u64(msrc + 0);
                    const std::uint64_t m1 = ld_sys_u64(msrc + 1);
                    smem.peer_max[q] = __uint_as_float(static_cast<std::uint32_t>(m0 >> 32));
                    smem.peer_sumexp[q] = __uint_as_float(static_cast<std::uint32_t>(m0));
                    smem.peer_s[q] = __uint_as_float(static_cast<std::uint32_t>(m1 >> 32));
                    smem.peer_k[q] = min(static_cast<std::uint32_t>(m1), static_cast<std::uint32_t>(kFastTopKMax));
                }
                hx.bulk_uses[cta_id] = use;

                LogSumExp g_lse = empty_lse();
#pragma unroll
                for (int q = 0; q < Tp; ++q) {
                    g_lse = merge_lse(g_lse, {smem.peer_max[q], smem.peer_sumexp[q]});
                }
                const int owner = (tok >= 0 && tok < p.logits.width * Tp) ? (tok / p.logits.width) : -1;
                const float s_tok = (owner >= 0 && owner < Tp) ? smem.peer_s[owner] : -CUDART_INF_F;
                const float lse_v = (g_lse.sumexp > 0.0f)
                    ? (g_lse.max + logf(g_lse.sumexp))
                    : -CUDART_INF_F;
                smem.lse_val = lse_v;
                smem.g_sumexp = g_lse.sumexp;
                p.logprobs_out[row] = (s_tok == -CUDART_INF_F || g_lse.sumexp <= 0.0f)
                    ? -CUDART_INF_F
                    : (s_tok - lse_v);

                // Keep own rank's candidates at smem.cands[0..local_k-1] and append peers.
                std::uint32_t run = static_cast<std::uint32_t>(local_k);
                smem.peer_off[hx.rank] = 0u;
#pragma unroll
                for (int q = 0; q < Tp; ++q) {
                    if (q != hx.rank) {
                        smem.peer_off[q] = run;
                        run += smem.peer_k[q];
                    }
                }
                smem.total_cands = min(run, 1024u);
            }
            __syncthreads();

            if (k > 0) {
#pragma unroll
                for (int q = 0; q < Tp; ++q) {
                    if (q != hx.rank && tid < static_cast<int>(smem.peer_k[q])) {
                        const std::size_t q_off = (phase_slot * Tp + q) * kHeadExchangeBulkStrideWords;
                        const std::uint32_t dst_i = smem.peer_off[q] + static_cast<std::uint32_t>(tid);
                        if (dst_i < 1024u) {
                            smem.cands[dst_i] = ld_sys_u64(hx.bulk_inbox[hx.rank] + q_off + tid);
                        }
                    }
                }
                __syncthreads();
                if (smem.total_cands > 1u) {
                    smem_sort_desc_dynamic(smem.cands, smem.total_cands);
                }
            }
        }

        if (k > 0 && tid < k) {
            const std::uint64_t key = (static_cast<std::uint32_t>(tid) < smem.total_cands)
                ? smem.cands[tid]
                : kEmptyKey;
            const float val = (key != kEmptyKey)
                ? unorder_score(static_cast<std::uint32_t>(key >> 32))
                : -CUDART_INF_F;
            const TokenId id = (key != kEmptyKey)
                ? static_cast<TokenId>(key_token(key))
                : -1;
            const float lp = (val == -CUDART_INF_F || smem.g_sumexp <= 0.0f)
                ? -CUDART_INF_F
                : (val - smem.lse_val);
            const std::size_t out_idx = static_cast<std::size_t>(row) * static_cast<std::size_t>(k) + tid;
            p.top_logprobs_out[out_idx] = lp;
            p.top_ids_out[out_idx] = id;
        }
        __syncthreads();
    }
}

// ------------------------------------------------ Kernel 7 & 8: MTP Scatter & Verify Q-Logits Gather

__global__ void __launch_bounds__(kThreads)
scatter_mtp_workspace_kernel(const __grid_constant__ ScatterMtpWorkspaceParams p) {
    const std::uint32_t reqs = min(*p.request_count, p.request_capacity);
    for (std::uint32_t b = blockIdx.x; b < reqs; b += gridDim.x) {
        const std::int32_t slot = p.req_slot_ids[b];
        if (slot < 0) continue;

        if (p.draft_tokens_src != nullptr && p.draft_tokens_dst != nullptr) {
            if (static_cast<int>(threadIdx.x) < p.copy_width) {
                p.draft_tokens_dst[static_cast<std::size_t>(slot) * p.draft_dst_stride + threadIdx.x] =
                    p.draft_tokens_src[static_cast<std::size_t>(b) * p.draft_src_stride + threadIdx.x];
            }
        }
        if (p.q_stats_src != nullptr && p.q_stats_dst != nullptr) {
            constexpr int kQStatsElems = kDraftBlock * 3;
            if (static_cast<int>(threadIdx.x) < kQStatsElems) {
                p.q_stats_dst[static_cast<std::size_t>(slot) * kQStatsElems + threadIdx.x] =
                    p.q_stats_src[static_cast<std::size_t>(b) * kQStatsElems + threadIdx.x];
            }
        }
        if (p.q_logits_src != nullptr && p.q_logits_dst != nullptr && p.local_vocab_width > 0) {
            const std::size_t row_elems = static_cast<std::size_t>(kDraftBlock) * p.local_vocab_width;
            const std::size_t vecs = row_elems / 4;
            const auto* src4 = reinterpret_cast<const float4*>(p.q_logits_src + static_cast<std::size_t>(b) * row_elems);
            auto* dst4 = reinterpret_cast<float4*>(p.q_logits_dst + static_cast<std::size_t>(slot) * row_elems);
            for (std::size_t i = threadIdx.x; i < vecs; i += kThreads) dst4[i] = src4[i];
        }
    }
}

__global__ void __launch_bounds__(kThreads)
gather_q_logits_slab_kernel(const __grid_constant__ GatherQLogitsSlabParams p) {
    const std::uint32_t reqs = min(*p.request_count, p.request_capacity);
    const std::int32_t src_steps = (p.src_steps > 0) ? p.src_steps : kDraftBlock;
    const std::int32_t dst_steps = (p.dst_steps > 0) ? p.dst_steps : kDraftBlock;
    const std::int32_t copy_steps = min(src_steps, dst_steps);
    if (copy_steps <= 0 || reqs == 0u) return;
    const std::uint32_t total_rows = reqs * static_cast<std::uint32_t>(copy_steps);
    const std::size_t w = static_cast<std::size_t>(p.local_vocab_width);
    const std::size_t vecs = w / 4;
    for (std::uint32_t row = blockIdx.x; row < total_rows; row += gridDim.x) {
        const std::uint32_t b = row / static_cast<std::uint32_t>(copy_steps);
        const std::uint32_t s = row % static_cast<std::uint32_t>(copy_steps);
        const std::int32_t slot = p.req_slot_ids[b];
        if (slot < 0) continue;
        const std::size_t src_off = (static_cast<std::size_t>(slot) * src_steps + s) * w;
        const std::size_t dst_off = (static_cast<std::size_t>(b) * dst_steps + s) * w;
        const auto* src4 = reinterpret_cast<const float4*>(p.q_logits_slab + src_off);
        auto* dst4 = reinterpret_cast<float4*>(p.q_logits_dst + dst_off);
        for (std::size_t i = threadIdx.x; i < vecs; i += kThreads) {
            __stcs(dst4 + i, __ldcs(src4 + i));
        }
    }
}

// ------------------------------------------------ Kernel 9 & 10: 1-CTA Gatekeeper & Device Ring Staging (P0-1)

__device__ __forceinline__ bool single_thread_wait_bitmask_ready(
    const std::uint64_t* bitmask_ready_seq,
    std::uint64_t bitmask_expected_seq,
    const std::uint64_t* bitmask_expected_seq_dev,
    const std::int32_t* any_grammar_active_dev,
    const unsigned char* hx_arena,
    int rank) {
    const bool active =
        (any_grammar_active_dev == nullptr) || (ld_acquire_sys_i32(any_grammar_active_dev) != 0);
    if (active && bitmask_ready_seq != nullptr) {
        const std::uint64_t expected =
            (bitmask_expected_seq_dev != nullptr) ? ld_acquire_sys_u64(bitmask_expected_seq_dev)
                                                  : bitmask_expected_seq;
        if (expected > 0ull) {
            junction::xchg::SpinWatch watch;
            for (;;) {
                const std::uint64_t seen = ld_acquire_sys_u64(bitmask_ready_seq);
                if (seen >= expected) break;
                asm volatile("nanosleep.u32 64;" ::: "memory");
                watch.check(hx_arena, [&](bool timeout, unsigned long long now, unsigned long long elapsed) {
                    if (timeout) {
                        junction::xchg::wait_timeout(
                            hx_arena, junction::kWaitHeadExchange, rank,
                            static_cast<std::uint32_t>(expected), 0u, blockIdx.x,
                            static_cast<std::uint32_t>(seen), now, elapsed);
                    }
                });
            }
        }
    }
    return active;
}

__device__ __forceinline__ void copy_bitmask_row_coop(
    const std::uint32_t* src, std::uint32_t* dst, int w_count) {
    const int tid = static_cast<int>(threadIdx.x);
    const std::uintptr_t src_addr = reinterpret_cast<std::uintptr_t>(src);
    const std::uintptr_t dst_addr = reinterpret_cast<std::uintptr_t>(dst);
    if (((src_addr ^ dst_addr) & 15u) == 0u) {
        const int pad = static_cast<int>((src_addr >> 2) & 3u);
        const int lead = min((4 - pad) & 3, w_count);
        if (tid < lead) {
            dst[tid] = src[tid];
        }
        const int rem = w_count - lead;
        const int n4 = rem >> 2;
        const auto* s4 = reinterpret_cast<const uint4*>(src + lead);
        auto* d4 = reinterpret_cast<uint4*>(dst + lead);
        for (int i = tid; i < n4; i += kThreads) {
            d4[i] = s4[i];
        }
        const int tail = lead + (n4 << 2);
        for (int i = tail + tid; i < w_count; i += kThreads) {
            dst[i] = src[i];
        }
    } else {
        for (int i = tid; i < w_count; i += kThreads) {
            dst[i] = src[i];
        }
    }
}

__global__ void __launch_bounds__(32, 1)
wait_grammar_bitmask_ready_kernel(const __grid_constant__ WaitGrammarBitmaskReadyParams p) {
    pdl_wait();
    if (threadIdx.x == 0) {
        (void)single_thread_wait_bitmask_ready(
            p.bitmask_ready_seq, p.bitmask_expected_seq, p.bitmask_expected_seq_dev,
            p.any_grammar_active_dev, p.hx_arena, p.rank);
    }
    __syncwarp();
    pdl_trigger();
}

__device__ __forceinline__ void stage_grammar_rows_loop(
    const StageGrammarBitmaskParams& p, std::uint32_t rows, std::uint32_t src_cap, std::uint32_t& s_act) {
    for (std::uint32_t r = blockIdx.x; r < rows; r += gridDim.x) {
        const std::int32_t src_row = (p.row_index_map != nullptr) ? p.row_index_map[r] : static_cast<std::int32_t>(r);
        const bool valid_src = (src_row >= 0) && (static_cast<std::uint32_t>(src_row) < src_cap);
        if (threadIdx.x == 0) {
            const std::uint8_t act =
                valid_src ? ((p.grammar_active_src != nullptr) ? p.grammar_active_src[src_row] : 1u) : 0u;
            if (p.grammar_active_dst != nullptr) p.grammar_active_dst[r] = act;
            if (p.forced_tokens_dst != nullptr) {
                p.forced_tokens_dst[r] =
                    (valid_src && p.forced_tokens_src != nullptr) ? p.forced_tokens_src[src_row] : -1;
            }
            s_act = (act != 0u && valid_src) ? 1u : 0u;
        }
        __syncthreads();
        const bool do_copy = (s_act != 0u);
        if (do_copy && p.bitmask_src != nullptr && p.bitmask_dst != nullptr && p.bitmask_stride_words > 0) {
            const auto* src = reinterpret_cast<const std::uint32_t*>(
                p.bitmask_src + static_cast<std::size_t>(src_row) * p.bitmask_stride_words);
            auto* dst = reinterpret_cast<std::uint32_t*>(
                p.bitmask_dst + static_cast<std::size_t>(r) * p.bitmask_stride_words);
            copy_bitmask_row_coop(src, dst, p.bitmask_stride_words);
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(kThreads, 2)
stage_grammar_bitmask_1cta_kernel(const __grid_constant__ StageGrammarBitmaskParams p) {
    __shared__ std::uint32_t s_flags[2];  // [0]=any_active, [1]=row_active
    pdl_wait();
    if (threadIdx.x == 0) {
        const bool active = single_thread_wait_bitmask_ready(
            p.bitmask_ready_seq, p.bitmask_expected_seq, p.bitmask_expected_seq_dev,
            p.any_grammar_active_dev, p.hx_arena, p.rank);
        if (p.any_grammar_active_dst != nullptr) {
            *p.any_grammar_active_dst = active ? 1 : 0;
        }
        s_flags[0] = active ? 1u : 0u;
    }
    __syncthreads();
    if (s_flags[0] != 0u) {
        const std::uint32_t rows = (p.row_count != nullptr) ? min(*p.row_count, p.row_capacity) : p.row_capacity;
        const std::uint32_t src_cap = p.src_row_capacity ? p.src_row_capacity : p.row_capacity;
        stage_grammar_rows_loop(p, rows, src_cap, s_flags[1]);
    }
    pdl_trigger();
}

__global__ void __launch_bounds__(kThreads, 2)
stage_grammar_bitmask_copy_kernel(const __grid_constant__ StageGrammarBitmaskParams p) {
    __shared__ std::uint32_t s_flags[2];  // [0]=any_active, [1]=row_active
    pdl_wait();
    if (threadIdx.x == 0) {
        const bool active =
            (p.any_grammar_active_dev == nullptr) || (ld_acquire_sys_i32(p.any_grammar_active_dev) != 0);
        if (blockIdx.x == 0 && p.any_grammar_active_dst != nullptr) {
            *p.any_grammar_active_dst = active ? 1 : 0;
        }
        s_flags[0] = active ? 1u : 0u;
    }
    __syncthreads();
    if (s_flags[0] != 0u) {
        const std::uint32_t rows = (p.row_count != nullptr) ? min(*p.row_count, p.row_capacity) : p.row_capacity;
        const std::uint32_t src_cap = p.src_row_capacity ? p.src_row_capacity : p.row_capacity;
        stage_grammar_rows_loop(p, rows, src_cap, s_flags[1]);
    }
    pdl_trigger();
}

// ------------------------------------------------ Launch infrastructure

template <class Params>
cudaError_t launch_ex(void (*kernel)(Params), const Params& p, unsigned ctas, unsigned threads,
                      int cluster, bool pdl, cudaStream_t stream, bool explicit_cluster = false) {
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(ctas);
    config.blockDim = dim3(threads);
    config.stream = stream;
    cudaLaunchAttribute attributes[2]{};
    int count = 0;
    if (cluster > 1 || explicit_cluster) {
        attributes[count].id = cudaLaunchAttributeClusterDimension;
        attributes[count].val.clusterDim.x = static_cast<unsigned>(cluster);
        attributes[count].val.clusterDim.y = 1;
        attributes[count].val.clusterDim.z = 1;
        ++count;
    }
    if (pdl) {
        attributes[count].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attributes[count].val.programmaticStreamSerializationAllowed = 1;
        ++count;
    }
    config.attrs = attributes;
    config.numAttrs = count;
    return cudaLaunchKernelEx(&config, kernel, p);
}

template <int C, class Kernel>
cudaError_t max_resident_clusters(Kernel kernel, unsigned& limit) {
    if constexpr (C > 8) {
        auto st = cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        if (st != cudaSuccess) return st;
    }
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim = {C, 1, 1};
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(kTargetCtas / C * C);
    config.blockDim = dim3(kThreads);
    config.attrs = &attr;
    config.numAttrs = 1;
    int active = 0;
    auto st = cudaOccupancyMaxActiveClusters(&active, kernel, &config);
    if (st != cudaSuccess) return st;
    if (active <= 0) return cudaErrorInvalidConfiguration;
    limit = static_cast<unsigned>(active);
    return cudaSuccess;
}

template <class Kernel>
cudaError_t max_resident_blocks(Kernel kernel, unsigned threads, unsigned& limit) {
    int dev = 0;
    (void)cudaGetDevice(&dev);
    int sm_count = 0;
    auto st = cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev);
    if (st != cudaSuccess) return st;
    int per_sm = 0;
    st = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, static_cast<int>(threads), 0);
    if (st != cudaSuccess) return st;
    if (per_sm <= 0 || sm_count <= 0) return cudaErrorInvalidConfiguration;
    limit = static_cast<unsigned>(sm_count * per_sm);
    return cudaSuccess;
}

template <int C, class Kernel>
cudaError_t cached_resident_clusters(Kernel kernel, std::atomic<unsigned> (&cache)[64], unsigned& limit) {
    int dev = 0;
    (void)cudaGetDevice(&dev);
    limit = (dev >= 0 && dev < 64) ? cache[dev].load(std::memory_order_acquire) : 0u;
    if (limit == 0u) {
        auto st = max_resident_clusters<C>(kernel, limit);
        if (st != cudaSuccess) return st;
        if (dev >= 0 && dev < 64) cache[dev].store(limit, std::memory_order_release);
    }
    return cudaSuccess;
}

template <class Kernel>
cudaError_t cached_resident_blocks(Kernel kernel, unsigned threads, std::atomic<unsigned> (&cache)[64], unsigned& limit) {
    int dev = 0;
    (void)cudaGetDevice(&dev);
    limit = (dev >= 0 && dev < 64) ? cache[dev].load(std::memory_order_acquire) : 0u;
    if (limit == 0u) {
        auto st = max_resident_blocks(kernel, threads, limit);
        if (st != cudaSuccess) return st;
        if (dev >= 0 && dev < 64) cache[dev].store(limit, std::memory_order_release);
    }
    return cudaSuccess;
}

bool shard_ok(const LogitsShard& s) {
    return s.data != nullptr && s.width > 0 && s.width % 4 == 0 && s.row_stride % 4 == 0 && s.vocab_begin >= 0 &&
           s.vocab_begin % 4 == 0 &&
           (static_cast<std::int64_t>(s.vocab_begin) + static_cast<std::int64_t>(s.width) <=
            static_cast<std::int64_t>(kMaxExchangeVocab)) &&
           (reinterpret_cast<std::uintptr_t>(s.data) & 15u) == 0;
}

bool hx_ok(const HeadExchangeView& view, int tp, std::uint32_t needed_rows) {
    if (tp == 1) return true;
    if (view.tp != tp || view.rank < 0 || view.rank >= tp || view.uses == nullptr || view.arena == nullptr ||
        needed_rows > view.row_capacity) {
        return false;
    }
    for (int q = 0; q < tp; ++q) {
        if (view.inbox[q] == nullptr) return false;
    }
    return true;
}

template <int C, int Tp>
cudaError_t launch_sample_filtered_c(const SampleRowsFilteredParams& p, bool pdl, cudaStream_t stream) {
    const auto kernel = sample_rows_filtered_kernel<C, Tp>;
    static std::atomic<unsigned> cached_limits[64]{};
    unsigned limit = 0u;
    if (auto st = cached_resident_clusters<C>(kernel, cached_limits, limit); st != cudaSuccess) return st;
    unsigned clusters = std::max(1u, std::min(p.row_capacity, static_cast<unsigned>(kTargetCtas / C)));
    clusters = std::min(clusters, limit);
    if constexpr (Tp > 1) {
        if (p.exchange.bulk_slot_capacity > 0u) clusters = std::min(clusters, p.exchange.bulk_slot_capacity);
    }
    return launch_ex(kernel, p, clusters * C, kThreads, C, pdl, stream, Tp > 1);
}

template <int Tp>
cudaError_t dispatch_sample_filtered_tp(const SampleRowsFilteredParams& p, bool pdl, cudaStream_t stream) {
    if (!hx_ok(p.exchange, Tp, p.row_capacity)) return cudaErrorInvalidValue;
    if (p.row_capacity <= 16) return launch_sample_filtered_c<8, Tp>(p, pdl, stream);
    if (p.row_capacity <= 48) return launch_sample_filtered_c<4, Tp>(p, pdl, stream);
    if (p.row_capacity <= 96) return launch_sample_filtered_c<2, Tp>(p, pdl, stream);
    return launch_sample_filtered_c<1, Tp>(p, pdl, stream);
}

bool verify_decoupled_fallback_enabled() {
    static const bool v = []() {
        const char* env = std::getenv("KEEL_DEEPSEEK_V41_VERIFY_DECOUPLED_FALLBACK");
        if (env == nullptr || env[0] == '\0') return false;
        return std::atoi(env) != 0;
    }();
    return v;
}

template <int C, int Tp, bool DeferFallback = false>
cudaError_t launch_verify_phase1_c(const VerifyFilteredExParams& ep, unsigned total_tasks, bool pdl, cudaStream_t stream) {
    const auto kernel = verify_filtered_phase1_kernel<C, Tp, DeferFallback>;
    static std::atomic<unsigned> cached_limits[64]{};
    unsigned limit = 0u;
    if (auto st = cached_resident_clusters<C>(kernel, cached_limits, limit); st != cudaSuccess) return st;
    unsigned clusters = std::max(1u, std::min(total_tasks, static_cast<unsigned>(kTargetCtas / C)));
    clusters = std::min(clusters, limit);
    if constexpr (Tp > 1) {
        if (ep.p.exchange.bulk_slot_capacity > 0u) clusters = std::min(clusters, ep.p.exchange.bulk_slot_capacity);
    }
    return launch_ex(kernel, ep, clusters * C, kThreads, C, pdl, stream, Tp > 1);
}

template <int C, int Tp>
cudaError_t launch_verify_phase1_fallback_c(const VerifyFilteredExParams& ep, unsigned total_tasks, bool pdl,
                                            cudaStream_t stream) {
    const auto kernel = verify_filtered_phase1_fallback_kernel<C, Tp>;
    static std::atomic<unsigned> cached_limits[64]{};
    unsigned limit = 0u;
    if (auto st = cached_resident_clusters<C>(kernel, cached_limits, limit); st != cudaSuccess) return st;
    unsigned clusters = std::max(1u, std::min(total_tasks, static_cast<unsigned>(kTargetCtas / C)));
    clusters = std::min(clusters, limit);
    if constexpr (Tp > 1) {
        if (ep.p.exchange.bulk_slot_capacity > 0u) clusters = std::min(clusters, ep.p.exchange.bulk_slot_capacity);
    }
    return launch_ex(kernel, ep, clusters * C, kThreads, C, pdl, stream, Tp > 1);
}

template <int C, int Tp>
cudaError_t launch_verify_phase2_c(const VerifyFilteredExParams& ep, bool pdl, cudaStream_t stream) {
    const auto kernel = verify_filtered_phase2_kernel<C, Tp>;
    static std::atomic<unsigned> cached_limits[64]{};
    unsigned limit = 0u;
    if (auto st = cached_resident_clusters<C>(kernel, cached_limits, limit); st != cudaSuccess) return st;
    unsigned clusters = std::max(1u, std::min(ep.p.request_capacity, static_cast<unsigned>(kTargetCtas / C)));
    clusters = std::min(clusters, limit);
    if constexpr (Tp > 1) {
        if (ep.p.exchange.bulk_slot_capacity > 0u) clusters = std::min(clusters, ep.p.exchange.bulk_slot_capacity);
    }
    return launch_ex(kernel, ep, clusters * C, kThreads, C, pdl, stream, Tp > 1);
}

template <int Tp>
cudaError_t dispatch_verify_filtered_ex_tp(VerifyFilteredExParams ep, bool pdl, cudaStream_t stream) {
    if (!hx_ok(ep.p.exchange, Tp, ep.p.row_capacity)) return cudaErrorInvalidValue;
    const unsigned total_tasks = std::max(1u, ep.p.request_capacity * ep.max_qlen);
    cudaError_t st = cudaSuccess;

    // 1-shot precomputed global raw row-max AllGather (no exchange on TP1; one HX bulk_inbox pass on TP4).
    if (ep.p.local_row_max_ord != nullptr && ep.p.row_capacity <= ep.g_raw_max_cap) {
        if constexpr (Tp == 1) {
            ep.g_raw_max_ord = ep.p.local_row_max_ord;
        } else if (ep.p.exchange.bulk_inbox[0] != nullptr && ep.p.exchange.bulk_slot_capacity > 0u &&
                   ep.g_raw_max_ord_buf != nullptr) {
            const unsigned need_ctas = std::max(1u, (ep.p.row_capacity + 255u) / 256u);
            const unsigned ag_ctas = std::min(need_ctas, ep.p.exchange.bulk_slot_capacity);
            st = launch_ex(allgather_row_max_ord_kernel<Tp>, ep, ag_ctas, 128u, 1, pdl, stream, true);
            if (st != cudaSuccess) return st;
            ep.g_raw_max_ord = ep.g_raw_max_ord_buf;
        }
    }

    if (total_tasks <= 16u) {
        st = launch_verify_phase1_c<8, Tp, false>(ep, total_tasks, pdl, stream);
    } else if (total_tasks <= 48u) {
        st = launch_verify_phase1_c<4, Tp, false>(ep, total_tasks, pdl, stream);
    } else if (total_tasks <= 96u) {
        st = launch_verify_phase1_c<2, Tp, false>(ep, total_tasks, pdl, stream);
    } else if (verify_decoupled_fallback_enabled() && ep.fallback_flags != nullptr) {
        st = launch_verify_phase1_c<1, Tp, true>(ep, total_tasks, pdl, stream);
        if (st != cudaSuccess) return st;
        st = launch_ex(compact_fallback_tasks_kernel, ep, 1u, 256u, 1, pdl, stream, false);
        if (st != cudaSuccess) return st;
        st = launch_verify_phase1_fallback_c<4, Tp>(ep, total_tasks, pdl, stream);
    } else {
        st = launch_verify_phase1_c<1, Tp, false>(ep, total_tasks, pdl, stream);
    }
    if (st != cudaSuccess) return st;

    if (ep.p.request_capacity <= 16u) {
        return launch_verify_phase2_c<4, Tp>(ep, pdl, stream);
    }
    if (ep.p.request_capacity <= 64u) {
        return launch_verify_phase2_c<2, Tp>(ep, pdl, stream);
    }
    return launch_verify_phase2_c<1, Tp>(ep, pdl, stream);
}

template <int C, int Tp>
cudaError_t launch_verify_filtered_c(const VerifyFilteredParams& p, bool pdl, cudaStream_t stream) {
    const auto kernel = verify_stochastic_filtered_kernel<C, Tp>;
    static std::atomic<unsigned> cached_limits[64]{};
    unsigned limit = 0u;
    if (auto st = cached_resident_clusters<C>(kernel, cached_limits, limit); st != cudaSuccess) return st;
    unsigned clusters = std::max(1u, std::min(p.request_capacity, static_cast<unsigned>(kTargetCtas / C)));
    clusters = std::min(clusters, limit);
    return launch_ex(kernel, p, clusters * C, kThreads, C, pdl, stream, Tp > 1);
}

template <int Tp>
cudaError_t dispatch_verify_filtered_tp(const VerifyFilteredParams& p, bool pdl, cudaStream_t stream) {
    if (!hx_ok(p.exchange, Tp, p.row_capacity)) return cudaErrorInvalidValue;
    if (p.request_capacity <= 4) return launch_verify_filtered_c<4, Tp>(p, pdl, stream);
    if (p.request_capacity <= 8) return launch_verify_filtered_c<2, Tp>(p, pdl, stream);
    return launch_verify_filtered_c<1, Tp>(p, pdl, stream);
}

template <int Tp>
cudaError_t launch_hx_merge_tp(const HxMergeRowArgmaxParams& p, bool pdl, cudaStream_t stream) {
    if (!hx_ok(p.exchange, Tp, p.row_capacity)) return cudaErrorInvalidValue;
    const auto kernel = hx_merge_row_argmax_kernel<Tp>;
    static std::atomic<unsigned> cached_limits[64]{};
    unsigned limit = 0u;
    if (auto st = cached_resident_blocks(kernel, 32u, cached_limits, limit); st != cudaSuccess) return st;
    const unsigned blocks = std::max(1u, std::min(p.row_capacity, limit));
    return launch_ex(kernel, p, blocks, 32u, 1, pdl, stream, false);
}

template <int Tp>
cudaError_t launch_verify_argmax_tp(const VerifyGreedyFromArgmaxParams& p, bool pdl, cudaStream_t stream) {
    if (!hx_ok(p.exchange, Tp, p.row_capacity)) return cudaErrorInvalidValue;
    const auto kernel = verify_greedy_from_argmax_kernel<Tp>;
    static std::atomic<unsigned> cached_limits[64]{};
    unsigned limit = 0u;
    if (auto st = cached_resident_blocks(kernel, 32u, cached_limits, limit); st != cudaSuccess) return st;
    const unsigned blocks = std::max(1u, std::min(p.request_capacity, limit));
    return launch_ex(kernel, p, blocks, 32u, 1, pdl, stream, false);
}

template <int Tp>
cudaError_t launch_sharded_logprob_tp(const ShardedTokenLogprobParams& p, bool pdl, cudaStream_t stream) {
    if (!hx_ok(p.exchange, Tp, p.row_capacity)) return cudaErrorInvalidValue;
    const auto kernel = sharded_token_logprob_kernel<Tp>;
    static std::atomic<unsigned> cached_limits[64]{};
    unsigned limit = 0u;
    if (auto st = cached_resident_blocks(kernel, kThreads, cached_limits, limit); st != cudaSuccess) return st;
    const unsigned blocks = std::max(1u, std::min(p.row_capacity, limit));
    return launch_ex(kernel, p, blocks, kThreads, 1, pdl, stream, false);
}

template <int Tp>
cudaError_t launch_sharded_logprob_topk_tp(const ShardedTokenLogprobTopKParams& p, bool pdl, cudaStream_t stream) {
    if (!hx_ok(p.exchange, Tp, 1u)) return cudaErrorInvalidValue;
    if constexpr (Tp > 1) {
        if (p.exchange.bulk_slot_capacity == 0u || p.exchange.bulk_uses == nullptr) {
            return cudaErrorInvalidValue;
        }
        for (int q = 0; q < Tp; ++q) {
            if (p.exchange.bulk_inbox[q] == nullptr) return cudaErrorInvalidValue;
        }
    }
    const auto kernel = sharded_token_logprob_topk_kernel<Tp>;
    static std::atomic<unsigned> cached_limits[64]{};
    unsigned limit = 0u;
    if (auto st = cached_resident_blocks(kernel, kThreads, cached_limits, limit); st != cudaSuccess) return st;
    unsigned blocks = std::max(1u, std::min(p.row_capacity, limit));
    if constexpr (Tp > 1) {
        blocks = std::min(blocks, p.exchange.bulk_slot_capacity);
    }
    return launch_ex(kernel, p, blocks, kThreads, 1, pdl, stream, false);
}

// Fast-path Verify consuming [T, local_k] from rmsnorm_lm_head_local_topk_lse (ZERO [T, W] logits reads!).
// Supports greedy + stochastic top_k <= local_k (with optional min_p, top_p) under draft_greedy (q = delta_x).
template <int Tp>
__global__ void __launch_bounds__(kThreads, 2)
verify_accept_from_local_topk_kernel(const __grid_constant__ VerifyFromLocalTopKParams p) {
    constexpr int kMaxLocalK = 64;
    constexpr int kMaxGlobalK = (Tp * kMaxLocalK > 64) ? (Tp * kMaxLocalK) : 64;
    __shared__ std::uint64_t s_keys[kMaxGlobalK];
    __shared__ float s_w[kMaxGlobalK];
    __shared__ std::uint64_t s_warp_keys[kWarps];
    __shared__ std::uint64_t s_warp_keys2[kWarps];
    __shared__ int s_action;  // 0 = continue, 1 = done
    __shared__ int s_n_kept;
    __shared__ float s_z_final;
    __shared__ float s_raw_max;
    __shared__ std::uint32_t s_shard_drop_ub;

    const int tid = static_cast<int>(threadIdx.x);
    const std::uint32_t cta_id = static_cast<std::uint32_t>(blockIdx.x);
    const std::uint32_t num_ctas = static_cast<std::uint32_t>(gridDim.x);

    pdl_wait();
    pdl_trigger();

    std::uint32_t raw_req_count = 0u;
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(raw_req_count) : "l"(p.request_count) : "memory");
    if (raw_req_count > p.request_capacity) __trap();
    const std::uint32_t req_count = raw_req_count;
    const int local_k = p.local_k;
    const std::uint32_t global_k = static_cast<std::uint32_t>(Tp * local_k);

    for (std::uint32_t b = cta_id; b < req_count; b += num_ctas) {
        const QuerySpan span = p.query_spans[b];
        if (span.row_count == 0u) continue;
        if (span.row_begin >= p.row_capacity ||
            span.row_count > p.row_capacity - span.row_begin ||
            span.row_count > static_cast<std::uint32_t>(kMaxVerifyWidth) ||
            static_cast<std::size_t>(span.row_count - 1u) > p.draft_tokens.row_stride) {
            __trap();
        }
        const std::uint32_t eff_rows = span.row_count;
        const std::uint32_t m = eff_rows - 1u;

        const float t_req_raw = p.temperatures ? p.temperatures[b] : 0.0f;
        const std::int32_t tk_raw = p.top_k ? p.top_k[b] : local_k;
        const float tp_val = p.top_p ? p.top_p[b] : 1.0f;
        const float mp_val = p.min_p ? p.min_p[b] : 0.0f;
        const bool is_greedy = (t_req_raw <= 0.0f) || (tk_raw == 1);
        const float t_req = is_greedy ? 1.0f : fmaxf(t_req_raw, kMinTemperature);
        const int eff_tk = (tk_raw > 0 && tk_raw <= local_k) ? tk_raw : local_k;
        const bool use_min_p = !is_greedy && (mp_val > 0.0f && mp_val < 1.0f);
        const bool use_top_p = !is_greedy && (tp_val > 0.0f && tp_val < 1.0f);
        const std::uint64_t seed = p.rng_seeds ? p.rng_seeds[b] : 0ull;
        const std::uint32_t round = p.rng_counters ? static_cast<std::uint32_t>(p.rng_counters[b]) : 0u;

        for (std::uint32_t j = 0u; j < eff_rows; ++j) {
            const std::uint32_t row = span.row_begin + j;
            const std::size_t row_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(local_k);

            std::uint64_t my_key = kEmptyKey;
            if (tid < local_k) {
                const float raw_v = p.local_vals[row_off + tid];
                const std::int32_t tok = p.local_ids[row_off + tid];
                if (tok >= 0 && isfinite(raw_v)) {
                    my_key = make_key(__float_as_uint(raw_v), static_cast<std::uint32_t>(tok));
                }
            }

            if constexpr (Tp > 1) {
                const std::uint32_t use = p.exchange.bulk_uses[cta_id] + 1u;
                const std::uint32_t tag = use & ((1u << kExchangeTagBits) - 1u);
                const std::size_t phase_slot =
                    (use & 1u) * static_cast<std::size_t>(p.exchange.bulk_slot_capacity) + cta_id;
                const std::size_t my_peer_off = (phase_slot * Tp + p.exchange.rank) * kHeadExchangeBulkStrideWords;
                if (tid < local_k) {
#pragma unroll
                    for (int q = 0; q < Tp; ++q) {
                        if (q != p.exchange.rank) {
                            auto* dst = p.exchange.bulk_inbox[q] + my_peer_off + tid;
                            asm volatile("st.relaxed.sys.global.u64 [%0], %1;" ::"l"(dst), "l"(my_key) : "memory");
                        }
                    }
                    s_keys[p.exchange.rank * local_k + tid] = my_key;
                }
                __syncthreads();
                if (tid == 0) {
                    const std::uint64_t fw = static_cast<std::uint64_t>(tag);
#pragma unroll
                    for (int q = 0; q < Tp; ++q) {
                        if (q != p.exchange.rank) {
                            auto* fdst = p.exchange.bulk_inbox[q] + my_peer_off + (kHeadExchangeBulkStrideWords - 1u);
                            asm volatile("st.release.sys.global.u64 [%0], %1;" ::"l"(fdst), "l"(fw) : "memory");
                        }
                    }
                    junction::xchg::SpinWatch watch;
                    for (int q = 0; q < Tp; ++q) {
                        if (q == p.exchange.rank) continue;
                        const std::size_t q_off = (phase_slot * Tp + q) * kHeadExchangeBulkStrideWords;
                        const auto* fsrc = p.exchange.bulk_inbox[p.exchange.rank] + q_off + (kHeadExchangeBulkStrideWords - 1u);
                        std::uint64_t seen;
                        for (;;) {
                            asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(seen) : "l"(fsrc) : "memory");
                            if (exchange_tag(seen) == tag) break;
                            watch.check(p.exchange.arena, [&](bool timeout, unsigned long long now, unsigned long long elapsed) {
                                if (timeout) {
                                    junction::xchg::wait_timeout(p.exchange.arena, junction::kWaitHeadExchange,
                                                                 p.exchange.rank, tag, q, cta_id,
                                                                 exchange_tag(seen), now, elapsed);
                                }
                            });
                        }
                    }
                    p.exchange.bulk_uses[cta_id] = use;
                }
                __syncthreads();
                if (tid < local_k) {
#pragma unroll
                    for (int q = 0; q < Tp; ++q) {
                        if (q != p.exchange.rank) {
                            const std::size_t q_off = (phase_slot * Tp + q) * kHeadExchangeBulkStrideWords;
                            s_keys[q * local_k + tid] = ld_sys_u64(p.exchange.bulk_inbox[p.exchange.rank] + q_off + tid);
                        }
                    }
                }
                __syncthreads();
            } else {
                if (tid < local_k) s_keys[tid] = my_key;
                __syncthreads();
            }

            if (tid == 0) {
                // Upper bound on any discarded score across all shards: if a shard filled all local_k
                // slots with finite tokens, its smallest returned score bounds every discarded token on it.
                std::uint32_t max_shard_min = 0u;
                for (int q = 0; q < Tp; ++q) {
                    std::uint32_t shard_min = 0xffffffffu;
                    bool has_empty = false;
                    for (int i = 0; i < local_k; ++i) {
                        const std::uint64_t kq = s_keys[q * local_k + i];
                        if (kq == kEmptyKey) {
                            has_empty = true;
                            break;
                        }
                        const std::uint32_t ord = static_cast<std::uint32_t>(kq >> 32);
                        if (ord < shard_min) shard_min = ord;
                    }
                    if (!has_empty && shard_min > max_shard_min) max_shard_min = shard_min;
                }
                s_shard_drop_ub = max_shard_min;
            }
            __syncthreads();

            smem_sort_desc_dynamic(s_keys, global_k);

            if (is_greedy) {
                if (tid == 0) {
                    const TokenId y_j = decode_key_token_strict(s_keys[0]);
                    if (j < m && y_j >= 0 && y_j == p.draft_tokens.row(b)[j]) {
                        s_action = 0;
                    } else {
                        p.accepted_counts[b] = j;
                        p.sampled_tokens[b] = y_j;
                        if (p.rng_counters != nullptr) p.rng_counters[b] += 1ull;
                        s_action = 1;
                    }
                }
                __syncthreads();
                if (s_action != 0) break;
                continue;
            }

            // Stochastic: shift by cross-shard finite raw max before / t_req to avoid overflow or ULP loss,
            // and evaluate all global_k entries so boundary ties at eff_tk are never truncated.
            const std::uint64_t top0 = s_keys[0];
            if (top0 != kEmptyKey) {
                const float raw_max = unorder_score(static_cast<std::uint32_t>(top0 >> 32));
                if (tid == 0) s_raw_max = raw_max;
                for (int idx = tid; idx < static_cast<int>(global_k); idx += kThreads) {
                    const std::uint64_t ki = s_keys[idx];
                    if (ki != kEmptyKey) {
                        const float sc = scaled_logit_shifted(
                            unorder_score(static_cast<std::uint32_t>(ki >> 32)), true, raw_max, t_req);
                        s_w[idx] = isfinite(sc) ? expf(sc) : 0.0f;
                    } else {
                        s_w[idx] = 0.0f;
                    }
                }
            }
            __syncthreads();

            if (tid == 0) {
                if (top0 == kEmptyKey) {
                    p.accepted_counts[b] = j;
                    p.sampled_tokens[b] = kEmptySupportSentinel;
                    if (p.rng_counters != nullptr) p.rng_counters[b] += 1ull;
                    s_action = 1;
                    s_n_kept = 0;
                    s_z_final = 0.0f;
                } else {
                    int n_valid = 0;
                    while (n_valid < eff_tk && s_keys[n_valid] != kEmptyKey) ++n_valid;
                    bool tie_trunc_fallback = false;
                    if (n_valid == eff_tk && eff_tk > 0) {
                        const std::uint32_t cut_ord = static_cast<std::uint32_t>(s_keys[eff_tk - 1] >> 32);
                        if (p.fallback_flags != nullptr && s_shard_drop_ub >= cut_ord) {
                            tie_trunc_fallback = true;
                        } else {
                            while (n_valid < static_cast<int>(global_k) && s_keys[n_valid] != kEmptyKey &&
                                   static_cast<std::uint32_t>(s_keys[n_valid] >> 32) == cut_ord) {
                                ++n_valid;
                            }
                        }
                    }
                    if (tie_trunc_fallback) {
                        p.fallback_flags[b] = 1;
                        atomicAdd(&p.fallback_flags[p.request_capacity], 1);
                        s_action = 1;
                        s_n_kept = 0;
                        s_z_final = 0.0f;
                    } else {
                        float z_act = 0.0f;
                        int n_mp = 0;
                        for (int i = 0; i < n_valid; ++i) {
                            const float wi = s_w[i];
                            if (use_min_p && i > 0 && wi < mp_val) break;
                            z_act += wi;
                            n_mp = i + 1;
                        }
                        int n_kept = n_mp;
                        float z_final = z_act;
                        if (use_top_p && n_mp > 1) {
                            const float tgt = tp_val * z_act;
                            float cum = 0.0f;
                            n_kept = 0;
                            for (int i = 0; i < n_mp; ++i) {
                                if (i > 0 && cum > tgt) break;
                                cum += s_w[i];
                                n_kept = i + 1;
                            }
                            z_final = cum;
                        }
                        s_n_kept = n_kept;
                        s_z_final = z_final;
                        if (j < m) {
                            const TokenId x_j = p.draft_tokens.row(b)[j];
                            float px = 0.0f;
                            const float inv_z = (z_final > 0.0f) ? __fdiv_rn(1.0f, z_final) : 0.0f;
                            for (int i = 0; i < n_kept; ++i) {
                                if (static_cast<TokenId>(key_token(s_keys[i])) == x_j) {
                                    px = __fmul_rn(s_w[i], inv_z);
                                    break;
                                }
                            }
                            const Philox4 coin = philox4x32_10(j, span.first_position + 1u + j, kDomainAccept, round, seed);
                            const float u = uniform_from_word(coin.v[0]);
                            s_action = (u < px) ? 0 : 2;  // 0 = accept, 2 = reject & resample here
                        } else {
                            s_action = 3;  // bonus sample
                        }
                    }
                }
            }
            __syncthreads();
            if (s_action == 0) continue;
            if (s_action == 1) break;

            const int n_kept = s_n_kept;
            const float inv_z = (s_z_final > 0.0f) ? __fdiv_rn(1.0f, s_z_final) : 0.0f;
            const float raw_max = s_raw_max;
            const std::uint32_t pos_a = span.first_position + 1u + j;
            if (s_action == 3) {
                // Bonus token sampling.
                std::uint64_t best = kEmptyKey;
                for (int idx = tid; idx < n_kept; idx += kThreads) {
                    const std::uint64_t ck = s_keys[idx];
                    const std::uint32_t tok = key_token(ck);
                    const float s = scaled_logit_shifted(
                        unorder_score(static_cast<std::uint32_t>(ck >> 32)), true, raw_max, t_req);
                    const Philox4 words = philox4x32_10(tok >> 2, pos_a, kDomainTarget, round, seed);
                    const float gs = __fadd_rn(s, gumbel_from_word(words.v[tok & 3u]));
                    best = key_max(best, make_key(__float_as_uint(gs), tok));
                }
                best = cta_key_max<kThreads>(best, s_warp_keys);
                if (tid == 0) {
                    p.accepted_counts[b] = m;
                    p.sampled_tokens[b] = decode_key_token_strict(best);
                    if (p.rng_counters != nullptr) p.rng_counters[b] += 1ull;
                }
                __syncthreads();
                break;
            } else {
                // Rejected at j < m under draft_greedy: q(x_j) = 1, q(y != x_j) = 0.
                const TokenId x_j = p.draft_tokens.row(b)[j];
                std::uint64_t best_res = kEmptyKey;
                std::uint64_t best_fb = kEmptyKey;
                for (int idx = tid; idx < n_kept; idx += kThreads) {
                    const std::uint64_t ck = s_keys[idx];
                    const std::uint32_t tok = key_token(ck);
                    const float s = scaled_logit_shifted(
                        unorder_score(static_cast<std::uint32_t>(ck >> 32)), true, raw_max, t_req);
                    const float prob = __fmul_rn(s_w[idx], inv_z);
                    const Philox4 words = philox4x32_10(tok >> 2, pos_a, kDomainTarget, round, seed);
                    const float g = gumbel_from_word(words.v[tok & 3u]);
                    const float qv = (static_cast<TokenId>(tok) == x_j) ? 1.0f : 0.0f;
                    const float diff = prob - qv;
                    const float res_sc = (diff > 0.0f) ? __fadd_rn(logf(diff), g) : -CUDART_INF_F;
                    const float fb_sc = __fadd_rn(s, g);
                    if (isfinite(res_sc)) best_res = key_max(best_res, make_key(__float_as_uint(res_sc), tok));
                    if (isfinite(fb_sc)) best_fb = key_max(best_fb, make_key(__float_as_uint(fb_sc), tok));
                }
                best_res = cta_key_max<kThreads>(best_res, s_warp_keys);
                best_fb = cta_key_max<kThreads>(best_fb, s_warp_keys2);
                if (tid == 0) {
                    TokenId chosen = decode_key_token_strict(best_res);
                    if (chosen < 0) chosen = decode_key_token_strict(best_fb);
                    p.accepted_counts[b] = j;
                    p.sampled_tokens[b] = chosen;
                    if (p.rng_counters != nullptr) p.rng_counters[b] += 1ull;
                }
                __syncthreads();
                break;
            }
        }
    }
}

template <int Tp>
cudaError_t launch_verify_from_local_topk_tp(const VerifyFromLocalTopKParams& p, bool pdl, cudaStream_t stream) {
    if (!hx_ok(p.exchange, Tp, 1u)) return cudaErrorInvalidValue;
    if constexpr (Tp > 1) {
        if (p.exchange.bulk_slot_capacity == 0u || p.exchange.bulk_uses == nullptr) {
            return cudaErrorInvalidValue;
        }
        for (int q = 0; q < Tp; ++q) {
            if (p.exchange.bulk_inbox[q] == nullptr) return cudaErrorInvalidValue;
        }
    }
    const auto kernel = verify_accept_from_local_topk_kernel<Tp>;
    static std::atomic<unsigned> cached_limits[64]{};
    unsigned limit = 0u;
    if (auto st = cached_resident_blocks(kernel, kThreads, cached_limits, limit); st != cudaSuccess) return st;
    unsigned blocks = std::max(1u, std::min(p.request_capacity, limit));
    if constexpr (Tp > 1) {
        blocks = std::min(blocks, p.exchange.bulk_slot_capacity);
    }
    return launch_ex(kernel, p, blocks, kThreads, 1, pdl, stream, Tp > 1);
}

}  // namespace

cudaError_t verify_accept_from_local_topk(const VerifyFromLocalTopKParams& p, bool pdl, cudaStream_t stream) {
    if (p.local_vals == nullptr || p.local_ids == nullptr || p.local_k < 1 || p.local_k > 64 ||
        p.request_count == nullptr || p.query_spans == nullptr || p.draft_tokens.data == nullptr ||
        p.accepted_counts == nullptr || p.sampled_tokens == nullptr ||
        p.request_capacity == 0 || p.row_capacity == 0) {
        return cudaErrorInvalidValue;
    }
    if (p.fallback_flags != nullptr) {
        const cudaError_t zerr = cudaMemsetAsync(
            p.fallback_flags, 0, static_cast<std::size_t>(p.request_capacity + 1u) * sizeof(std::int32_t), stream);
        if (zerr != cudaSuccess) return zerr;
    }
    switch (p.tp) {
        case 1: return launch_verify_from_local_topk_tp<1>(p, pdl, stream);
        case 2: return launch_verify_from_local_topk_tp<2>(p, pdl, stream);
        case 4: return launch_verify_from_local_topk_tp<4>(p, pdl, stream);
        case 8: return launch_verify_from_local_topk_tp<8>(p, pdl, stream);
        default: return cudaErrorInvalidValue;
    }
}

cudaError_t apply_logits_mask_penalties_sharded(const LogitsPreprocessParams& p, bool pdl, cudaStream_t stream) {
    if (p.logits == nullptr || p.width <= 0 || (p.width % 4) != 0 || (p.row_stride % 4) != 0 ||
        p.row_count == nullptr || p.row_capacity == 0) {
        return cudaErrorInvalidValue;
    }
    const bool has_full_pass = (p.grammar_bitmask != nullptr) || (p.repetition_penalties != nullptr) ||
                               (p.presence_penalties != nullptr) || (p.frequency_penalties != nullptr);
    const bool has_banned = (p.banned_tokens != nullptr && p.max_banned > 0);
    if (!has_full_pass && !has_banned) return cudaSuccess;
    const unsigned blocks = std::max(1u, std::min(p.row_capacity, static_cast<unsigned>(kTargetCtas)));
    if (!has_full_pass) {
        const unsigned threads = (p.max_banned <= 64) ? 32u : ((p.max_banned <= 256) ? 128u : 256u);
        return launch_ex(apply_banned_only_kernel, p, blocks, threads, 1, pdl, stream, false);
    }
    return launch_ex(apply_logits_preprocess_kernel, p, blocks, kThreads, 1, pdl, stream, false);
}

cudaError_t sample_rows_filtered(const SampleRowsFilteredParams& p, bool pdl, cudaStream_t stream) {
    if (!shard_ok(p.logits) || p.row_count == nullptr || p.next_tokens == nullptr || p.row_capacity == 0) {
        return cudaErrorInvalidValue;
    }
    switch (p.tp) {
        case 1: return dispatch_sample_filtered_tp<1>(p, pdl, stream);
        case 2: return dispatch_sample_filtered_tp<2>(p, pdl, stream);
        case 4: return dispatch_sample_filtered_tp<4>(p, pdl, stream);
        case 8: return dispatch_sample_filtered_tp<8>(p, pdl, stream);
        default: return cudaErrorInvalidValue;
    }
}

std::size_t verify_stochastic_filtered_workspace_bytes(std::uint32_t request_capacity, std::uint32_t max_qlen) {
    auto align64 = [](std::size_t n) -> std::size_t { return (n + 63u) & ~std::size_t{63u}; };
    const std::uint32_t qlen = std::max(1u, std::min(max_qlen, static_cast<std::uint32_t>(kMaxVerifyWidth)));
    const std::size_t total_tasks = static_cast<std::size_t>(request_capacity) * qlen;
    const std::size_t g_max_cap = std::max<std::size_t>(total_tasks, 4096u);
    std::size_t off = 0u;
    off += align64(total_tasks * sizeof(VerifyRowSummary));
    off += align64(total_tasks * kFastTopKMax * sizeof(FastKeptItem));
    off += align64(g_max_cap * sizeof(std::uint32_t));          // g_raw_max_ord_buf
    off += align64(total_tasks * sizeof(std::uint32_t));        // fallback_flags
    off += align64(total_tasks * sizeof(std::uint32_t));        // fallback_tasks
    off += align64(sizeof(std::uint32_t));                      // fallback_count
    off += align64(total_tasks * sizeof(float));                // fallback_s_max
    off += align64(total_tasks * sizeof(float));                // fallback_z_final
    off += align64(total_tasks * 128u * sizeof(float));         // fallback_hist_sum
    off += align64(total_tasks * 128u * sizeof(std::uint32_t)); // fallback_hist_cnt
    return off;
}

cudaError_t verify_stochastic_filtered_ex(const VerifyFilteredParams& p, std::uint32_t max_qlen,
                                          const std::int32_t* q_logits_slot_ids, void* workspace,
                                          std::size_t workspace_bytes, bool pdl, cudaStream_t stream) {
    if (!shard_ok(p.logits) || p.request_count == nullptr || p.query_spans == nullptr ||
        p.draft_tokens.data == nullptr || p.accepted_counts == nullptr || p.sampled_tokens == nullptr ||
        p.request_capacity == 0 || p.row_capacity == 0) {
        return cudaErrorInvalidValue;
    }
    if (p.q_logits != nullptr &&
        ((reinterpret_cast<std::uintptr_t>(p.q_logits) & 15u) != 0u ||
         p.q_logits_req_stride_steps == 0 || (p.q_logits_row_stride % 4) != 0)) {
        return cudaErrorInvalidValue;
    }
    if (p.q_stats != nullptr && p.q_stats_req_stride_steps == 0) {
        return cudaErrorInvalidValue;
    }
    if (p.q_logits != nullptr && q_logits_slot_ids != nullptr && p.q_logits_slab_capacity == 0) {
        return cudaErrorInvalidValue;
    }
    const std::uint32_t eff_qlen = std::max(1u, std::min(max_qlen, static_cast<std::uint32_t>(kMaxVerifyWidth)));
    const std::size_t needed = verify_stochastic_filtered_workspace_bytes(p.request_capacity, eff_qlen);
    if (workspace == nullptr || workspace_bytes < needed) {
        return cudaErrorInvalidValue;
    }
    auto align64 = [](std::size_t n) -> std::size_t { return (n + 63u) & ~std::size_t{63u}; };
    const std::size_t total_tasks = static_cast<std::size_t>(p.request_capacity) * eff_qlen;
    const std::size_t g_max_cap = std::max<std::size_t>(total_tasks, 4096u);
    auto* ws_bytes = static_cast<std::uint8_t*>(workspace);
    std::size_t off = 0u;
    VerifyFilteredExParams ep{};
    ep.p = p;
    if (ep.p.q_logits != nullptr && ep.p.q_logits_slab_capacity == 0) {
        ep.p.q_logits_slab_capacity = p.request_capacity;
    }
    if (ep.p.dynamic_banned_tokens != nullptr && ep.p.dynamic_banned_capacity == 0) {
        ep.p.dynamic_banned_capacity = p.request_capacity;
    }
    ep.max_qlen = eff_qlen;
    ep.q_logits_slot_ids = q_logits_slot_ids;
    ep.row_summaries = reinterpret_cast<VerifyRowSummary*>(ws_bytes + off);
    off += align64(total_tasks * sizeof(VerifyRowSummary));
    ep.fast_kept = reinterpret_cast<FastKeptItem*>(ws_bytes + off);
    off += align64(total_tasks * kFastTopKMax * sizeof(FastKeptItem));
    ep.g_raw_max_ord_buf = reinterpret_cast<std::uint32_t*>(ws_bytes + off);
    ep.g_raw_max_cap = static_cast<std::uint32_t>(g_max_cap);
    off += align64(g_max_cap * sizeof(std::uint32_t));
    ep.fallback_flags = reinterpret_cast<std::uint32_t*>(ws_bytes + off);
    off += align64(total_tasks * sizeof(std::uint32_t));
    ep.fallback_tasks = reinterpret_cast<std::uint32_t*>(ws_bytes + off);
    off += align64(total_tasks * sizeof(std::uint32_t));
    ep.fallback_count = reinterpret_cast<std::uint32_t*>(ws_bytes + off);
    off += align64(sizeof(std::uint32_t));
    ep.fallback_s_max = reinterpret_cast<float*>(ws_bytes + off);
    off += align64(total_tasks * sizeof(float));
    ep.fallback_z_final = reinterpret_cast<float*>(ws_bytes + off);
    off += align64(total_tasks * sizeof(float));
    ep.fallback_hist_sum = reinterpret_cast<float*>(ws_bytes + off);
    off += align64(total_tasks * 128u * sizeof(float));
    ep.fallback_hist_cnt = reinterpret_cast<std::uint32_t*>(ws_bytes + off);
    switch (p.tp) {
        case 1: return dispatch_verify_filtered_ex_tp<1>(ep, pdl, stream);
        case 2: return dispatch_verify_filtered_ex_tp<2>(ep, pdl, stream);
        case 4: return dispatch_verify_filtered_ex_tp<4>(ep, pdl, stream);
        case 8: return dispatch_verify_filtered_ex_tp<8>(ep, pdl, stream);
        default: return cudaErrorInvalidValue;
    }
}

cudaError_t verify_stochastic_filtered(const VerifyFilteredParams& p, bool pdl, cudaStream_t stream) {
    if (!shard_ok(p.logits) || p.request_count == nullptr || p.query_spans == nullptr ||
        p.draft_tokens.data == nullptr || p.accepted_counts == nullptr || p.sampled_tokens == nullptr ||
        p.request_capacity == 0 || p.row_capacity == 0) {
        return cudaErrorInvalidValue;
    }
    if (p.q_logits != nullptr &&
        ((reinterpret_cast<std::uintptr_t>(p.q_logits) & 15u) != 0u ||
         p.q_logits_req_stride_steps == 0 || (p.q_logits_row_stride % 4) != 0)) {
        return cudaErrorInvalidValue;
    }
    if (p.q_stats != nullptr && p.q_stats_req_stride_steps == 0) {
        return cudaErrorInvalidValue;
    }
    VerifyFilteredParams p_eff = p;
    if (p_eff.q_logits != nullptr && p_eff.q_logits_slab_capacity == 0) {
        p_eff.q_logits_slab_capacity = p.request_capacity;
    }
    if (p_eff.dynamic_banned_tokens != nullptr && p_eff.dynamic_banned_capacity == 0) {
        p_eff.dynamic_banned_capacity = p.request_capacity;
    }
    switch (p.tp) {
        case 1: return dispatch_verify_filtered_tp<1>(p_eff, pdl, stream);
        case 2: return dispatch_verify_filtered_tp<2>(p_eff, pdl, stream);
        case 4: return dispatch_verify_filtered_tp<4>(p_eff, pdl, stream);
        case 8: return dispatch_verify_filtered_tp<8>(p_eff, pdl, stream);
        default: return cudaErrorInvalidValue;
    }
}

cudaError_t wait_grammar_bitmask_ready(const WaitGrammarBitmaskReadyParams& p, bool pdl, cudaStream_t stream) {
    if (p.bitmask_ready_seq == nullptr) return cudaSuccess;
    return launch_ex(wait_grammar_bitmask_ready_kernel, p, 1u, 32u, 1, pdl, stream, false);
}

cudaError_t stage_grammar_bitmask_to_device(const StageGrammarBitmaskParams& p, bool pdl, cudaStream_t stream) {
    if (p.row_capacity == 0u) return cudaErrorInvalidValue;
    if (p.bitmask_src != nullptr && (p.bitmask_dst == nullptr || p.bitmask_stride_words <= 0)) {
        return cudaErrorInvalidValue;
    }
    const bool has_copy = (p.bitmask_src != nullptr && p.bitmask_dst != nullptr) ||
                          (p.grammar_active_dst != nullptr) ||
                          (p.forced_tokens_dst != nullptr) ||
                          (p.any_grammar_active_dst != nullptr);
    if (!has_copy && p.bitmask_ready_seq == nullptr) return cudaSuccess;

    if (p.bitmask_ready_seq != nullptr) {
        if (!has_copy) {
            WaitGrammarBitmaskReadyParams wp{};
            wp.bitmask_ready_seq = p.bitmask_ready_seq;
            wp.bitmask_expected_seq = p.bitmask_expected_seq;
            wp.bitmask_expected_seq_dev = p.bitmask_expected_seq_dev;
            wp.any_grammar_active_dev = p.any_grammar_active_dev;
            wp.hx_arena = p.hx_arena;
            wp.rank = p.rank;
            return launch_ex(wait_grammar_bitmask_ready_kernel, wp, 1u, 32u, 1, pdl, stream, false);
        }
        if (p.row_capacity <= 1u) {
            return launch_ex(stage_grammar_bitmask_1cta_kernel, p, 1u, kThreads, 1, pdl, stream, false);
        }
        // 1-CTA gatekeeper polls host-pinned ready_seq with 1 single thread (0 PCIe spin storm!),
        // then PDL-chains into a lightweight multi-CTA vectorized copy kernel into Device Ring.
        WaitGrammarBitmaskReadyParams wp{};
        wp.bitmask_ready_seq = p.bitmask_ready_seq;
        wp.bitmask_expected_seq = p.bitmask_expected_seq;
        wp.bitmask_expected_seq_dev = p.bitmask_expected_seq_dev;
        wp.any_grammar_active_dev = p.any_grammar_active_dev;
        wp.hx_arena = p.hx_arena;
        wp.rank = p.rank;
        const auto st = launch_ex(wait_grammar_bitmask_ready_kernel, wp, 1u, 32u, 1, pdl, stream, false);
        if (st != cudaSuccess) return st;
    }
    const unsigned blocks = std::max(1u, std::min(p.row_capacity, 32u));
    return launch_ex(stage_grammar_bitmask_copy_kernel, p, blocks, kThreads, 1, pdl, stream, false);
}

cudaError_t hx_merge_row_argmax(const HxMergeRowArgmaxParams& p, bool pdl, cudaStream_t stream) {
    if (p.local_vals == nullptr || p.local_ids == nullptr || p.row_count == nullptr ||
        p.tokens_out == nullptr || p.row_capacity == 0) {
        return cudaErrorInvalidValue;
    }
    switch (p.tp) {
        case 1: return launch_hx_merge_tp<1>(p, pdl, stream);
        case 2: return launch_hx_merge_tp<2>(p, pdl, stream);
        case 4: return launch_hx_merge_tp<4>(p, pdl, stream);
        case 8: return launch_hx_merge_tp<8>(p, pdl, stream);
        default: return cudaErrorInvalidValue;
    }
}

cudaError_t verify_greedy_from_argmax(const VerifyGreedyFromArgmaxParams& p, bool pdl, cudaStream_t stream) {
    if (p.local_vals == nullptr || p.local_ids == nullptr || p.request_count == nullptr ||
        p.query_spans == nullptr || p.draft_tokens.data == nullptr || p.accepted_counts == nullptr ||
        p.sampled_tokens == nullptr || p.request_capacity == 0 || p.row_capacity == 0) {
        return cudaErrorInvalidValue;
    }
    switch (p.tp) {
        case 1: return launch_verify_argmax_tp<1>(p, pdl, stream);
        case 2: return launch_verify_argmax_tp<2>(p, pdl, stream);
        case 4: return launch_verify_argmax_tp<4>(p, pdl, stream);
        case 8: return launch_verify_argmax_tp<8>(p, pdl, stream);
        default: return cudaErrorInvalidValue;
    }
}

cudaError_t sharded_token_logprob(const ShardedTokenLogprobParams& p, bool pdl, cudaStream_t stream) {
    if (!shard_ok(p.logits) || p.token_ids == nullptr || p.logprobs_out == nullptr || p.row_capacity == 0) {
        return cudaErrorInvalidValue;
    }
    switch (p.tp) {
        case 1: return launch_sharded_logprob_tp<1>(p, pdl, stream);
        case 2: return launch_sharded_logprob_tp<2>(p, pdl, stream);
        case 4: return launch_sharded_logprob_tp<4>(p, pdl, stream);
        case 8: return launch_sharded_logprob_tp<8>(p, pdl, stream);
        default: return cudaErrorInvalidValue;
    }
}

cudaError_t sharded_token_logprob_topk(const ShardedTokenLogprobTopKParams& p, bool pdl, cudaStream_t stream) {
    if (!shard_ok(p.logits) || p.logprobs_out == nullptr || p.row_capacity == 0 ||
        p.top_k < 0 || p.top_k > kFastTopKMax) {
        return cudaErrorInvalidValue;
    }
    if (p.top_k > 0 && (p.top_logprobs_out == nullptr || p.top_ids_out == nullptr)) {
        return cudaErrorInvalidValue;
    }
    if (p.query_spans != nullptr) {
        if (p.request_capacity == 0 || p.row_requests == nullptr || p.draft_tokens.data == nullptr ||
            p.accepted_counts == nullptr || p.next_tokens == nullptr) {
            return cudaErrorInvalidValue;
        }
    } else if (p.token_ids == nullptr) {
        return cudaErrorInvalidValue;
    }
    switch (p.tp) {
        case 1: return launch_sharded_logprob_topk_tp<1>(p, pdl, stream);
        case 2: return launch_sharded_logprob_topk_tp<2>(p, pdl, stream);
        case 4: return launch_sharded_logprob_topk_tp<4>(p, pdl, stream);
        case 8: return launch_sharded_logprob_topk_tp<8>(p, pdl, stream);
        default: return cudaErrorInvalidValue;
    }
}

cudaError_t scatter_mtp_workspace_state(const ScatterMtpWorkspaceParams& p, cudaStream_t stream) {
    if (p.req_slot_ids == nullptr || p.request_count == nullptr || p.request_capacity == 0) {
        return cudaErrorInvalidValue;
    }
    const unsigned blocks = std::max(1u, std::min(p.request_capacity, static_cast<unsigned>(kTargetCtas)));
    scatter_mtp_workspace_kernel<<<blocks, kThreads, 0, stream>>>(p);
    return cudaGetLastError();
}

cudaError_t gather_q_logits_from_slab(const GatherQLogitsSlabParams& p, cudaStream_t stream) {
    if (p.req_slot_ids == nullptr || p.request_count == nullptr || p.q_logits_slab == nullptr ||
        p.q_logits_dst == nullptr || p.request_capacity == 0 || p.local_vocab_width <= 0 ||
        (p.local_vocab_width % 4) != 0) {
        return cudaErrorInvalidValue;
    }
    const std::int32_t src_steps = (p.src_steps > 0) ? p.src_steps : kDraftBlock;
    const std::int32_t dst_steps = (p.dst_steps > 0) ? p.dst_steps : kDraftBlock;
    const std::int32_t copy_steps = std::min(src_steps, dst_steps);
    if (copy_steps <= 0) return cudaErrorInvalidValue;
    const unsigned total_rows = p.request_capacity * static_cast<unsigned>(copy_steps);
    const unsigned blocks = std::max(1u, std::min(total_rows, static_cast<unsigned>(kTargetCtas)));
    gather_q_logits_slab_kernel<<<blocks, kThreads, 0, stream>>>(p);
    return cudaGetLastError();
}

}  // namespace deepseek_v41::kernels::sm90a::sample
