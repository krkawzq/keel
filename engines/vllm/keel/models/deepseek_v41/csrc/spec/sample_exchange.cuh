#pragma once

#include "hx_wait.cuh"
#include "sample_contract.h"
#include "sample_exchange.h"

namespace deepseek_v41::kernels::sm90a::sample {

// One leader per row. Returns the winning tagged exchange word (score in hi32,
// inverted token id in bits [31:15], use tag in bits [14:0]).
template <int Tp>
__device__ __forceinline__ std::uint64_t merge_row_key_word(const HeadExchangeView& view, std::uint32_t row,
                                                            std::uint64_t key) {
    if constexpr (Tp == 1) {
        return exchange_word(key, 1u);
    } else {
        const std::uint32_t use = view.uses[row] + 1u;
        const std::uint64_t word = exchange_word(key, use);
        const std::uint32_t tag = exchange_tag(word);
        const std::size_t offset = ((use & 1u) * static_cast<std::size_t>(view.row_capacity) + row) * Tp;
#pragma unroll
        for (int q = 0; q < Tp; ++q) {
            auto* slot = view.inbox[q] + offset + view.rank;
            asm volatile("st.relaxed.sys.global.u64 [%0], %1;" ::"l"(slot), "l"(word) : "memory");
        }

        junction::xchg::SpinWatch watch;
        const auto* local = view.inbox[view.rank] + offset;
        std::uint64_t best = kEmptyKey;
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
            if (seen > best) best = seen;
        }
        view.uses[row] = use;
        return best;
    }
}

template <int Tp>
__device__ __forceinline__ std::uint32_t merge_row_key(const HeadExchangeView& view, std::uint32_t row,
                                                       std::uint64_t key) {
    if constexpr (Tp == 1) {
        return key_token(key);
    } else {
        return exchange_token(merge_row_key_word<Tp>(view, row, key));
    }
}

// All-gathers one FP32 value per rank over the same tagged HX row slot so all
// ranks merge statistics in deterministic rank order 0..Tp-1.
template <int Tp>
__device__ __forceinline__ void exchange_float_allgather(const HeadExchangeView& view, std::uint32_t row, float local_v,
                                                         float (&gathered)[Tp]) {
    if constexpr (Tp == 1) {
        gathered[0] = local_v;
    } else {
        const std::uint32_t use = view.uses[row] + 1u;
        const std::uint32_t tag = use & ((1u << kExchangeTagBits) - 1u);
        const std::uint64_t word =
            (static_cast<std::uint64_t>(__float_as_uint(local_v)) << 32) | static_cast<std::uint64_t>(tag);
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
            gathered[q] = __uint_as_float(static_cast<std::uint32_t>(seen >> 32));
        }
        view.uses[row] = use;
    }
}

}  // namespace deepseek_v41::kernels::sm90a::sample
