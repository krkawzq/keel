#include "constraint_rollout.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace {

constexpr int kNumWarps = 6;
constexpr int kBlockThreads = kNumWarps * 32;  // 192 threads: covers K=4 (5 rows) & K=5 (6 rows) in 1 wave
constexpr int kMaxChunkSteps = 8;
constexpr int kFinalizeThreads = 256;
constexpr std::int32_t kBitmapExtMagic = 0x4B424D50;  // "KBMP"
constexpr std::uint32_t kBitmapEffectFlag = 0x8000u;

template <typename T>
__device__ __forceinline__ const T* i64_to_ptr(std::int64_t raw) {
    return reinterpret_cast<const T*>(
        static_cast<std::uintptr_t>(static_cast<std::uint64_t>(raw)));
}

// Warp-cooperative 32-ary search in sorted ascending `tokens[lo..hi)`.
// All 32 lanes of warp 0 execute in lockstep with uniform arguments.
// Returns the matched edge index in [lo, hi), or -1 if absent.
__device__ __forceinline__ std::int32_t warp_find_token(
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

        const std::uint32_t eq_mask =
            __ballot_sync(0xffffffffu, in_bounds && key == tok);
        if (eq_mask != 0u) {
            return lo + (__ffs(eq_mask) - 1) * step;
        }
        const std::uint32_t lt_mask =
            __ballot_sync(0xffffffffu, in_bounds && key < tok);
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
    const std::uint32_t eq_mask =
        __ballot_sync(0xffffffffu, in_bounds && key == tok);
    if (eq_mask != 0u) {
        return lo + (__ffs(eq_mask) - 1);
    }
    return -1;
}

__device__ __forceinline__ const std::int32_t* unpack_bitmap_ext(
    const std::int32_t* __restrict__ masks_ptr,
    std::int64_t gw64) {
    if (masks_ptr == nullptr || gw64 <= 0ll) {
        return nullptr;
    }
    const std::uint32_t ext_off =
        static_cast<std::uint32_t>(static_cast<std::uint64_t>(gw64) >> 32);
    if (ext_off == 0u) {
        return nullptr;
    }
    const std::int32_t* ext = masks_ptr + static_cast<std::size_t>(ext_off);
    return (__ldg(ext) == kBitmapExtMagic) ? ext : nullptr;
}

__device__ __forceinline__ bool bitmap_eval_guard(
    const std::int32_t* __restrict__ ext,
    std::int32_t gid,
    std::uint64_t seen) {
    if (gid < 0) {
        return true;
    }
    if (ext == nullptr) {
        return false;
    }
    const std::int32_t ng = __ldg(ext + 1);
    if (gid >= ng) {
        return false;
    }
    const auto* guards =
        reinterpret_cast<const std::uint64_t*>(ext + __ldg(ext + 3));
    const std::size_t base = static_cast<std::size_t>(gid) * 3u;
    const std::uint64_t m0 = __ldg(guards + base + 0u);
    const std::uint64_t m1 = __ldg(guards + base + 1u);
    const std::uint64_t a0 = __ldg(guards + base + 2u);
    return ((seen & m0) == 0ull) && ((seen & m1) == m1) &&
           (a0 == 0ull || (seen & a0) != a0);
}

__device__ __forceinline__ bool bitmap_row_has_guards(
    const std::int32_t* __restrict__ ext,
    std::int32_t eff_row) {
    if (ext == nullptr || eff_row < 0) {
        return false;
    }
    const std::int32_t* g_offsets = ext + __ldg(ext + 6);
    return __ldg(g_offsets + eff_row) < __ldg(g_offsets + eff_row + 1);
}

__device__ __forceinline__ void apply_stack_effect(
    std::uint64_t& stack,
    std::uint32_t eff,
    const std::int32_t* __restrict__ ext) {
    if (eff == 0u) {
        return;
    }
    if ((eff & kBitmapEffectFlag) != 0u) {
        if (ext == nullptr) {
            return;
        }
        const std::uint32_t idx = ((eff >> 16) << 15) | (eff & 0x7fffu);
        const std::uint32_t nf = static_cast<std::uint32_t>(__ldg(ext + 2));
        if (idx < nf) {
            const auto* effects =
                reinterpret_cast<const std::uint64_t*>(ext + __ldg(ext + 4));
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

// Single-row aligned copy parameterized by team width (`Stride`: 32 for 1 warp,
// or `kBlockThreads` for full CTA). Automatically peels leading words to use
// 128-bit `uint4`, 64-bit `uint2`, or 32-bit coalesced loads/stores.
template <int Stride>
__device__ __forceinline__ void copy_row_aligned_words(
    const std::int32_t* __restrict__ src,
    std::int32_t* __restrict__ dst,
    int slice_len,
    int avail,
    int tid) {
    const std::uintptr_t s_addr = reinterpret_cast<std::uintptr_t>(src);
    const std::uintptr_t d_addr = reinterpret_cast<std::uintptr_t>(dst);

    if (avail > 0) {
        if (((s_addr ^ d_addr) & 15u) == 0u) {
            const int lead = static_cast<int>(((16u - (d_addr & 15u)) & 15u) >> 2);
            const int pre = min(lead, avail);
            if (tid < pre) {
                dst[tid] = __ldg(src + tid);
            }
            const int rem = avail - pre;
            const int n4 = rem >> 2;
            const auto* s4 = reinterpret_cast<const uint4*>(src + pre);
            auto* d4 = reinterpret_cast<uint4*>(dst + pre);
            for (int i = tid; i < n4; i += Stride) {
                d4[i] = __ldg(s4 + i);
            }
            const int tail_start = pre + (n4 << 2);
            for (int i = tail_start + tid; i < avail; i += Stride) {
                dst[i] = __ldg(src + i);
            }
        } else if (((s_addr ^ d_addr) & 7u) == 0u) {
            const int lead = static_cast<int>(((8u - (d_addr & 7u)) & 7u) >> 2);
            const int pre = min(lead, avail);
            if (tid < pre) {
                dst[tid] = __ldg(src + tid);
            }
            const int rem = avail - pre;
            const int n2 = rem >> 1;
            const auto* s2 = reinterpret_cast<const uint2*>(src + pre);
            auto* d2 = reinterpret_cast<uint2*>(dst + pre);
            for (int i = tid; i < n2; i += Stride) {
                d2[i] = __ldg(s2 + i);
            }
            const int tail_start = pre + (n2 << 1);
            if (tail_start < avail && tid == 0) {
                dst[tail_start] = __ldg(src + tail_start);
            }
        } else {
            for (int i = tid; i < avail; i += Stride) {
                dst[i] = __ldg(src + i);
            }
        }
    }

    for (int i = avail + tid; i < slice_len; i += Stride) {
        dst[i] = 0;
    }
}

// Broadcast-copy a shared mask row into `run_len` contiguous destination rows
// across the whole CTA with a single load per vector/word.
__device__ __forceinline__ void copy_run_aligned_words(
    const std::int32_t* __restrict__ src,
    std::int32_t* __restrict__ dst0,
    int run_len,
    int local_words,
    int slice_len,
    int avail,
    int tid) {
    const std::uintptr_t s_addr = reinterpret_cast<std::uintptr_t>(src);
    const std::uintptr_t d_addr = reinterpret_cast<std::uintptr_t>(dst0);
    const std::uintptr_t stride_bytes =
        static_cast<std::uintptr_t>(local_words) << 2;
    const std::uintptr_t align_or = s_addr | d_addr | stride_bytes;

    if (avail > 0) {
        if ((align_or & 15u) == 0u) {
            const int n4 = avail >> 2;
            const std::size_t row_stride4 = static_cast<std::size_t>(local_words >> 2);
            const auto* s4 = reinterpret_cast<const uint4*>(src);
            auto* d4 = reinterpret_cast<uint4*>(dst0);
            for (int i = tid; i < n4; i += kBlockThreads) {
                const uint4 v = __ldg(s4 + i);
                for (int r = 0; r < run_len; ++r) {
                    d4[static_cast<std::size_t>(r) * row_stride4 + i] = v;
                }
            }
            const int tail_start = n4 << 2;
            for (int i = tail_start + tid; i < avail; i += kBlockThreads) {
                const std::int32_t v = __ldg(src + i);
                for (int r = 0; r < run_len; ++r) {
                    dst0[static_cast<std::size_t>(r) * static_cast<std::size_t>(local_words) + i] = v;
                }
            }
        } else if ((align_or & 7u) == 0u) {
            const int n2 = avail >> 1;
            const std::size_t row_stride2 = static_cast<std::size_t>(local_words >> 1);
            const auto* s2 = reinterpret_cast<const uint2*>(src);
            auto* d2 = reinterpret_cast<uint2*>(dst0);
            for (int i = tid; i < n2; i += kBlockThreads) {
                const uint2 v = __ldg(s2 + i);
                for (int r = 0; r < run_len; ++r) {
                    d2[static_cast<std::size_t>(r) * row_stride2 + i] = v;
                }
            }
            const int tail_start = n2 << 1;
            if (tail_start < avail && tid == 0) {
                const std::int32_t v = __ldg(src + tail_start);
                for (int r = 0; r < run_len; ++r) {
                    dst0[static_cast<std::size_t>(r) * static_cast<std::size_t>(local_words) + tail_start] = v;
                }
            }
        } else {
            for (int i = tid; i < avail; i += kBlockThreads) {
                const std::int32_t v = __ldg(src + i);
                for (int r = 0; r < run_len; ++r) {
                    dst0[static_cast<std::size_t>(r) * static_cast<std::size_t>(local_words) + i] = v;
                }
            }
        }
    }

    for (int i = avail + tid; i < slice_len; i += kBlockThreads) {
        for (int r = 0; r < run_len; ++r) {
            dst0[static_cast<std::size_t>(r) * static_cast<std::size_t>(local_words) + i] = 0;
        }
    }
}

__device__ __forceinline__ void copy_row_shifted_bits_warp(
    const std::int32_t* __restrict__ src_row_base,
    int global_words,
    int word_begin,
    int bit_shift,
    std::int32_t* __restrict__ dst,
    int slice_begin,
    int slice_len,
    int lane) {
    const int base_gw = word_begin + slice_begin;
    for (int i = lane; i < slice_len; i += 32) {
        const int gw = base_gw + i;
        const std::uint32_t lo = (gw >= 0 && gw < global_words)
            ? static_cast<std::uint32_t>(__ldg(src_row_base + gw))
            : 0u;
        const std::uint32_t hi = (gw + 1 >= 0 && gw + 1 < global_words)
            ? static_cast<std::uint32_t>(__ldg(src_row_base + gw + 1))
            : 0u;
        dst[i] = static_cast<std::int32_t>(__funnelshift_r(lo, hi, bit_shift));
    }
}

template <bool AlignedShard>
__global__ void __launch_bounds__(kBlockThreads, 4)
constraint_rollout_kernel(
    const std::int64_t* __restrict__ requests,
    int batch,
    const std::int32_t* __restrict__ spans,
    const std::int32_t* __restrict__ drafts,
    int draft_stride,
    std::int32_t* __restrict__ out_masks,
    std::uint8_t* __restrict__ out_active,
    std::int32_t* __restrict__ out_forced,
    int row_cap,
    int shard_begin,
    int local_words,
    const std::int64_t* __restrict__ forced_tables,
    std::int32_t* __restrict__ any_unforced,
    const std::int32_t* __restrict__ live_rows) {
    const int req_idx = static_cast<int>(blockIdx.x);
    if (req_idx >= batch) {
        return;
    }
    const int cta_sub = static_cast<int>(blockIdx.y);
    const int ctas_per_req = static_cast<int>(gridDim.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const std::int64_t* req =
        requests + static_cast<std::size_t>(req_idx) * KEEL_CONSTRAINT_REQ_STRIDE;
    const std::int32_t* masks_ptr =
        i64_to_ptr<std::int32_t>(__ldg(req + KEEL_CONSTRAINT_REQ_MASKS_PTR));
    if (masks_ptr == nullptr) {
        return;
    }

    int eff_row_cap = row_cap;
    if (live_rows != nullptr) {
        const std::int32_t raw_live = *live_rows;
        eff_row_cap =
            (raw_live <= 0) ? 0 : ((raw_live < row_cap) ? raw_live : row_cap);
        if (eff_row_cap == 0) {
            return;
        }
    }

    __shared__ std::int64_t smem_req[KEEL_CONSTRAINT_REQ_STRIDE];
    __shared__ std::int32_t smem_mask_id[kMaxChunkSteps];
    __shared__ std::int32_t smem_eff_row[kMaxChunkSteps];
    __shared__ std::uint64_t smem_seen[kMaxChunkSteps];
    __shared__ std::int32_t smem_span[2];
    __shared__ int smem_any_guarded;

    std::int32_t row_begin = 0;
    std::int32_t row_count = 0;
    std::int32_t total_states = 0;
    std::int32_t state = -1;
    std::uint64_t stack = 0ull;
    const std::int32_t* mask_forced_ptr = nullptr;
    bool req_unforced = false;

    if (warp_id == 0) {
        if (lane < KEEL_CONSTRAINT_REQ_STRIDE) {
            smem_req[lane] = __ldg(req + lane);
        } else if (lane < KEEL_CONSTRAINT_REQ_STRIDE + 2) {
            smem_span[lane - KEEL_CONSTRAINT_REQ_STRIDE] =
                __ldg(spans + static_cast<std::size_t>(req_idx) * 3 +
                      (lane - KEEL_CONSTRAINT_REQ_STRIDE));
        }
        if (lane == 0 && cta_sub == 0 && forced_tables != nullptr) {
            mask_forced_ptr =
                i64_to_ptr<std::int32_t>(__ldg(forced_tables + req_idx));
        }
        __syncwarp();

        if (lane == 0) {
            const std::int32_t rb0 = smem_span[0];
            std::int32_t rc0 = smem_span[1];
            if (rc0 <= 0 || rb0 >= eff_row_cap) {
                rc0 = 0;
            } else {
                const std::int64_t span_end =
                    static_cast<std::int64_t>(rb0) +
                    static_cast<std::int64_t>(rc0);
                if (span_end <= 0) {
                    rc0 = 0;
                } else if (span_end > static_cast<std::int64_t>(eff_row_cap)) {
                    rc0 = static_cast<std::int32_t>(
                        static_cast<std::int64_t>(eff_row_cap) -
                        static_cast<std::int64_t>(rb0));
                }
            }
            smem_span[1] = rc0;
        }
        __syncwarp();

        row_begin = smem_span[0];
        row_count = smem_span[1];
        const std::int64_t total_states_64 = smem_req[KEEL_CONSTRAINT_REQ_TOTAL_STATES];
        const std::int64_t init_state_64 = smem_req[KEEL_CONSTRAINT_REQ_INITIAL_STATE];
        stack = static_cast<std::uint64_t>(smem_req[KEEL_CONSTRAINT_REQ_INITIAL_STACK]);
        if (smem_req[KEEL_CONSTRAINT_REQ_MASK_IDS_PTR] != 0 &&
            smem_req[KEEL_CONSTRAINT_REQ_OFFSETS_PTR] != 0 &&
            smem_req[KEEL_CONSTRAINT_REQ_DEFAULTS_PTR] != 0 &&
            total_states_64 > 0 && total_states_64 <= 0x7fffffffll) {
            total_states = static_cast<std::int32_t>(total_states_64);
            if (init_state_64 >= 0 && init_state_64 < total_states_64) {
                state = static_cast<std::int32_t>(init_state_64);
            }
        }
    }

    int slice_begin = 0;
    int slice_len = 0;
    if (local_words > 0 && out_masks != nullptr) {
        if (ctas_per_req == 1) {
            slice_begin = 0;
            slice_len = local_words;
        } else {
            const int words_per_cta =
                (((local_words + ctas_per_req - 1) / ctas_per_req) + 3) & ~3;
            slice_begin = cta_sub * words_per_cta;
            const int slice_end = min(local_words, slice_begin + words_per_cta);
            slice_len = max(0, slice_end - slice_begin);
        }
    }
    const int word_begin = shard_begin >> 5;
    const int bit_shift = shard_begin & 31;

    for (std::int32_t step_base = 0;; step_base += kMaxChunkSteps) {
        if (warp_id == 0 && step_base < row_count) {
            const int chunk_len = min(kMaxChunkSteps, row_count - step_base);
            const auto* mask_ids_ptr =
                i64_to_ptr<std::int32_t>(smem_req[KEEL_CONSTRAINT_REQ_MASK_IDS_PTR]);
            const auto* offsets_ptr =
                i64_to_ptr<std::int32_t>(smem_req[KEEL_CONSTRAINT_REQ_OFFSETS_PTR]);
            const auto* tokens_ptr =
                i64_to_ptr<std::int32_t>(smem_req[KEEL_CONSTRAINT_REQ_TOKENS_PTR]);
            const auto* targets_ptr =
                i64_to_ptr<std::int32_t>(smem_req[KEEL_CONSTRAINT_REQ_TARGETS_PTR]);
            const auto* defaults_ptr =
                i64_to_ptr<std::int32_t>(smem_req[KEEL_CONSTRAINT_REQ_DEFAULTS_PTR]);
            const auto* effects_ptr =
                i64_to_ptr<std::int32_t>(smem_req[KEEL_CONSTRAINT_REQ_EFFECTS_PTR]);
            const auto* contexts_ptr =
                i64_to_ptr<std::int32_t>(smem_req[KEEL_CONSTRAINT_REQ_CONTEXTS_PTR]);
            const std::int32_t* ext_ptr =
                unpack_bitmap_ext(masks_ptr, smem_req[KEEL_CONSTRAINT_REQ_GLOBAL_MASK_WORDS]);
            const std::int32_t* edge_guards_ptr =
                (ext_ptr != nullptr) ? (ext_ptr + __ldg(ext_ptr + 5)) : nullptr;
            const std::int32_t* draft_row =
                (drafts != nullptr && draft_stride > 0)
                    ? (drafts + static_cast<std::size_t>(req_idx) *
                                    static_cast<std::size_t>(draft_stride))
                    : nullptr;
            bool chunk_any_guarded = false;

            for (int c = 0; c < chunk_len; ++c) {
                const std::int32_t step = step_base + c;
                const std::int32_t row = row_begin + step;
                const bool row_valid = (row >= 0 && row < eff_row_cap);

                std::int32_t eff_row = -1;
                std::int32_t mask_id = -1;
                if (state >= 0 && state < total_states) {
                    std::int32_t candidate = state;
                    if (contexts_ptr != nullptr) {
                        const std::int32_t ctx_mask = __ldg(contexts_ptr + state);
                        if (ctx_mask != 0) {
                            const std::uint64_t ctx_bits =
                                stack & static_cast<std::uint64_t>(
                                            static_cast<std::uint32_t>(ctx_mask));
                            const std::int64_t eff64 =
                                static_cast<std::int64_t>(state) +
                                static_cast<std::int64_t>(ctx_bits);
                            candidate = (eff64 >= 0 && eff64 < total_states)
                                ? static_cast<std::int32_t>(eff64)
                                : -1;
                        }
                    }
                    if (candidate >= 0 && candidate < total_states) {
                        eff_row = candidate;
                        const std::int32_t mid = __ldg(mask_ids_ptr + eff_row);
                        if (mid >= 0) {
                            mask_id = mid;
                        }
                    }
                }

                if (lane == 0) {
                    const bool row_guarded =
                        (row_valid && mask_id >= 0 && bitmap_row_has_guards(ext_ptr, eff_row));
                    smem_mask_id[c] = row_valid ? mask_id : -1;
                    smem_eff_row[c] = row_guarded ? eff_row : -1;
                    smem_seen[c] = stack;
                    if (row_guarded) {
                        chunk_any_guarded = true;
                    }
                    if (cta_sub == 0 && row_valid) {
                        std::int32_t forced_tok = -1;
                        if (mask_id >= 0 && !row_guarded && mask_forced_ptr != nullptr) {
                            const std::int32_t hint = __ldg(mask_forced_ptr + mask_id);
                            if (hint >= 0) {
                                forced_tok = hint;
                            }
                        }
                        if (out_active != nullptr) {
                            out_active[row] = (mask_id >= 0) ? 1u : 0u;
                        }
                        if (out_forced != nullptr) {
                            out_forced[row] = forced_tok;
                        }
                        if (forced_tok < 0) {
                            req_unforced = true;
                        }
                    }
                }

                if (step + 1 < row_count) {
                    if (eff_row >= 0 && draft_row != nullptr && step < draft_stride) {
                        const std::int32_t tok = __ldg(draft_row + step);
                        const std::int32_t lo = __ldg(offsets_ptr + eff_row);
                        const std::int32_t hi = __ldg(offsets_ptr + eff_row + 1);
                        std::int32_t hit = -1;
                        if (hi > lo && tokens_ptr != nullptr && targets_ptr != nullptr) {
                            if (hi - lo == 1) {
                                if (__ldg(tokens_ptr + lo) == tok) {
                                    hit = lo;
                                }
                            } else {
                                hit = warp_find_token(tokens_ptr, lo, hi, tok, lane);
                            }
                        }
                        std::int32_t next_state = -1;
                        if (hit >= 0) {
                            bool guard_ok = true;
                            if (edge_guards_ptr != nullptr) {
                                guard_ok = bitmap_eval_guard(
                                    ext_ptr, __ldg(edge_guards_ptr + hit), stack);
                            }
                            if (guard_ok) {
                                if (effects_ptr != nullptr) {
                                    const std::uint32_t eff =
                                        static_cast<std::uint32_t>(__ldg(effects_ptr + hit));
                                    apply_stack_effect(stack, eff, ext_ptr);
                                }
                                next_state = __ldg(targets_ptr + hit);
                            }
                        } else {
                            next_state = __ldg(defaults_ptr + eff_row);
                        }
                        state = (next_state >= 0 && next_state < total_states)
                            ? next_state
                            : -1;
                    } else {
                        state = -1;
                    }
                }
            }
            if (lane == 0) {
                smem_any_guarded = chunk_any_guarded ? 1 : 0;
            }
        }

        __syncthreads();

        const std::int32_t rb = smem_span[0];
        const std::int32_t rc = smem_span[1];
        if (step_base >= rc) {
            break;
        }
        const int chunk_len = min(kMaxChunkSteps, rc - step_base);

        if (slice_len > 0) {
            const std::int64_t gw64 = smem_req[KEEL_CONSTRAINT_REQ_GLOBAL_MASK_WORDS];
            const int global_words =
                (gw64 > 0ll) ? static_cast<int>(static_cast<std::uint64_t>(gw64) & 0x7fffffffu) : 0;

            if constexpr (AlignedShard) {
                const int src_word_base = word_begin + slice_begin;
                const int avail =
                    (src_word_base < global_words)
                        ? max(0, min(slice_len, global_words - src_word_base))
                        : 0;

                // Fast check for single-row (Decode) or shared-mask self-loop (all valid rows identical).
                int valid_count = 0;
                int first_valid = -1;
                std::int32_t shared_mid = -1;
                bool all_same = true;
                bool contiguous = true;
                for (int c = 0; c < chunk_len; ++c) {
                    const std::int32_t m = smem_mask_id[c];
                    if (m >= 0) {
                        if (first_valid < 0) {
                            first_valid = c;
                            shared_mid = m;
                        } else {
                            if (c != first_valid + valid_count) {
                                contiguous = false;
                            }
                            if (m != shared_mid) {
                                all_same = false;
                            }
                        }
                        ++valid_count;
                    }
                }

                if (valid_count == 1) {
                    const std::int32_t* src_ptr =
                        masks_ptr +
                        static_cast<std::size_t>(shared_mid) *
                            static_cast<std::size_t>(global_words) +
                        src_word_base;
                    std::int32_t* dst =
                        out_masks +
                        static_cast<std::size_t>(rb + step_base + first_valid) *
                            static_cast<std::size_t>(local_words) +
                        slice_begin;
                    copy_row_aligned_words<kBlockThreads>(
                        src_ptr, dst, slice_len, avail, tid);
                } else if (valid_count > 1 && all_same && contiguous) {
                    const std::int32_t* src_ptr =
                        masks_ptr +
                        static_cast<std::size_t>(shared_mid) *
                            static_cast<std::size_t>(global_words) +
                        src_word_base;
                    std::int32_t* dst0 =
                        out_masks +
                        static_cast<std::size_t>(rb + step_base + first_valid) *
                            static_cast<std::size_t>(local_words) +
                        slice_begin;
                    copy_run_aligned_words(
                        src_ptr,
                        dst0,
                        valid_count,
                        local_words,
                        slice_len,
                        avail,
                        tid);
                } else if (valid_count > 1) {
                    // Warp-per-row parallel copy: all 6 warps copy distinct rows
                    // concurrently with 100% coalesced per-row alignment peeling.
                    for (int c = warp_id; c < chunk_len; c += kNumWarps) {
                        const std::int32_t mid = smem_mask_id[c];
                        if (mid >= 0) {
                            const std::int32_t* src_ptr =
                                masks_ptr +
                                static_cast<std::size_t>(mid) *
                                    static_cast<std::size_t>(global_words) +
                                src_word_base;
                            std::int32_t* dst =
                                out_masks +
                                static_cast<std::size_t>(rb + step_base + c) *
                                    static_cast<std::size_t>(local_words) +
                                slice_begin;
                            copy_row_aligned_words<32>(
                                src_ptr, dst, slice_len, avail, lane);
                        }
                    }
                }
            } else {
                for (int c = warp_id; c < chunk_len; c += kNumWarps) {
                    const std::int32_t mid = smem_mask_id[c];
                    if (mid >= 0) {
                        const std::int32_t* src_row_base =
                            masks_ptr +
                            static_cast<std::size_t>(mid) *
                                static_cast<std::size_t>(global_words);
                        std::int32_t* dst =
                            out_masks +
                            static_cast<std::size_t>(rb + step_base + c) *
                                static_cast<std::size_t>(local_words) +
                            slice_begin;
                        copy_row_shifted_bits_warp(
                            src_row_base,
                            global_words,
                            word_begin,
                            bit_shift,
                            dst,
                            slice_begin,
                            slice_len,
                            lane);
                    }
                }
            }

            if (smem_any_guarded != 0) {
                __syncthreads();
                const std::int32_t* ext_ptr = unpack_bitmap_ext(masks_ptr, gw64);
                if (ext_ptr != nullptr) {
                    const std::int32_t* g_offsets = ext_ptr + __ldg(ext_ptr + 6);
                    const std::int32_t* g_words = ext_ptr + __ldg(ext_ptr + 7);
                    const auto* g_bits =
                        reinterpret_cast<const std::uint32_t*>(ext_ptr + __ldg(ext_ptr + 8));
                    const std::int32_t* g_guards = ext_ptr + __ldg(ext_ptr + 9);
                    const int slice_end = slice_begin + slice_len;
                    for (int c = 0; c < chunk_len; ++c) {
                        const std::int32_t erow = smem_eff_row[c];
                        if (erow < 0 || smem_mask_id[c] < 0) {
                            continue;
                        }
                        const std::int32_t glo = __ldg(g_offsets + erow);
                        const std::int32_t ghi = __ldg(g_offsets + erow + 1);
                        const std::uint64_t seen = smem_seen[c];
                        std::int32_t* dst_row =
                            out_masks +
                            static_cast<std::size_t>(rb + step_base + c) *
                                static_cast<std::size_t>(local_words);
                        for (std::int32_t i = glo + tid; i < ghi; i += kBlockThreads) {
                            const std::int32_t gw = __ldg(g_words + i);
                            if constexpr (AlignedShard) {
                                const int lw = gw - word_begin;
                                if (lw >= slice_begin && lw < slice_end &&
                                    bitmap_eval_guard(ext_ptr, __ldg(g_guards + i), seen)) {
                                    const std::uint32_t bits = __ldg(g_bits + i);
                                    if (bits != 0u) {
                                        atomicOr(
                                            reinterpret_cast<unsigned int*>(dst_row + lw),
                                            static_cast<unsigned int>(bits));
                                    }
                                }
                            } else {
                                const int lw0 = gw - word_begin;
                                const int lw1 = lw0 - 1;
                                const bool in0 = (lw0 >= slice_begin && lw0 < slice_end);
                                const bool in1 = (lw1 >= slice_begin && lw1 < slice_end);
                                if ((in0 || in1) &&
                                    bitmap_eval_guard(ext_ptr, __ldg(g_guards + i), seen)) {
                                    const std::uint32_t bits = __ldg(g_bits + i);
                                    if (bits != 0u) {
                                        if (in0) {
                                            const unsigned int b0 =
                                                static_cast<unsigned int>(bits >> bit_shift);
                                            if (b0 != 0u) {
                                                atomicOr(
                                                    reinterpret_cast<unsigned int*>(dst_row + lw0),
                                                    b0);
                                            }
                                        }
                                        if (in1) {
                                            const unsigned int b1 =
                                                static_cast<unsigned int>(bits << (32 - bit_shift));
                                            if (b1 != 0u) {
                                                atomicOr(
                                                    reinterpret_cast<unsigned int*>(dst_row + lw1),
                                                    b1);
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

        if (step_base + kMaxChunkSteps >= rc) {
            break;
        }
        __syncthreads();
    }

    if (tid == 0 && cta_sub == 0 && req_unforced && any_unforced != nullptr) {
        atomicExch(any_unforced, 1);
    }
}

// Standalone 1-CTA reduction over live rows `[0, eff_rows)` launched in stream
// order behind `constraint_rollout_kernel` when `live_rows != nullptr` and
// `any_unforced != nullptr`. Stream ordering guarantees all prior host-staged
// and device-rolled-out writes to `out_active` and `out_forced` are visible
// with zero data races while padding `[eff_rows, row_cap)` is never read.
__global__ void __launch_bounds__(kFinalizeThreads, 1)
finalize_any_unforced_kernel(
    const std::uint8_t* __restrict__ out_active,
    const std::int32_t* __restrict__ out_forced,
    int row_cap,
    const std::int32_t* __restrict__ live_rows,
    std::int32_t* __restrict__ any_unforced) {
    const int tid = static_cast<int>(threadIdx.x);
    const std::int32_t raw_live = *live_rows;
    const int eff_rows =
        (raw_live <= 0) ? 0 : ((raw_live < row_cap) ? raw_live : row_cap);
    if (eff_rows <= 0 || out_forced == nullptr) {
        if (tid == 0) {
            *any_unforced = 1;
        }
        return;
    }

    // Check the first 256 live rows in one barrier so plain waves and small
    // batches exit immediately without reading the remainder of the buffer.
    bool unforced = false;
    if (tid < eff_rows) {
        if (out_active != nullptr && out_active[tid] == 0u) {
            unforced = true;
        } else if (out_forced[tid] < 0) {
            unforced = true;
        }
    }
    if (__syncthreads_or(unforced)) {
        if (tid == 0) {
            *any_unforced = 1;
        }
        return;
    }

    if (eff_rows > kFinalizeThreads) {
        for (int r = kFinalizeThreads + tid; r < eff_rows; r += kFinalizeThreads) {
            if ((out_active != nullptr && out_active[r] == 0u) ||
                out_forced[r] < 0) {
                unforced = true;
                break;
            }
        }
        if (__syncthreads_or(unforced)) {
            if (tid == 0) {
                *any_unforced = 1;
            }
            return;
        }
    }

    if (tid == 0) {
        *any_unforced = 0;
    }
}

// Warp-cooperative single-token transition for a Device Plan. All 32 lanes
// enter and exit in lockstep with uniform `(state, stack, tok)`.
__device__ __forceinline__ void plan_step_token_warp(
    std::int32_t& state,
    std::uint64_t& stack,
    std::int32_t tok,
    std::int32_t total_states,
    std::int32_t eos_token_id,
    const std::int32_t* __restrict__ offsets_ptr,
    const std::int32_t* __restrict__ tokens_ptr,
    const std::int32_t* __restrict__ targets_ptr,
    const std::int32_t* __restrict__ defaults_ptr,
    const std::int32_t* __restrict__ effects_ptr,
    const std::int32_t* __restrict__ contexts_ptr,
    const std::int32_t* __restrict__ ext_ptr,
    const std::int32_t* __restrict__ edge_guards_ptr,
    int lane) {
    if (state < 0 || state >= total_states || tok < 0 ||
        (eos_token_id >= 0 && tok == eos_token_id)) {
        state = -1;
        return;
    }
    std::int32_t eff_row = state;
    if (contexts_ptr != nullptr) {
        const std::int32_t ctx_mask = __ldg(contexts_ptr + state);
        if (ctx_mask != 0) {
            const std::uint64_t ctx_bits =
                stack & static_cast<std::uint64_t>(static_cast<std::uint32_t>(ctx_mask));
            const std::int64_t eff64 =
                static_cast<std::int64_t>(state) + static_cast<std::int64_t>(ctx_bits);
            eff_row = (eff64 >= 0 && eff64 < static_cast<std::int64_t>(total_states))
                ? static_cast<std::int32_t>(eff64)
                : -1;
        }
    }
    if (eff_row < 0 || eff_row >= total_states) {
        state = -1;
        return;
    }
    const std::int32_t lo = __ldg(offsets_ptr + eff_row);
    const std::int32_t hi = __ldg(offsets_ptr + eff_row + 1);
    std::int32_t hit = -1;
    if (hi > lo && tokens_ptr != nullptr && targets_ptr != nullptr) {
        if (hi - lo == 1) {
            if (__ldg(tokens_ptr + lo) == tok) {
                hit = lo;
            }
        } else {
            hit = warp_find_token(tokens_ptr, lo, hi, tok, lane);
        }
    }
    std::int32_t next_state = -1;
    if (hit >= 0) {
        bool guard_ok = true;
        if (edge_guards_ptr != nullptr) {
            guard_ok = bitmap_eval_guard(ext_ptr, __ldg(edge_guards_ptr + hit), stack);
        }
        if (guard_ok) {
            if (effects_ptr != nullptr) {
                const std::uint32_t eff =
                    static_cast<std::uint32_t>(__ldg(effects_ptr + hit));
                apply_stack_effect(stack, eff, ext_ptr);
            }
            next_state = __ldg(targets_ptr + hit);
        }
    } else {
        next_state = __ldg(defaults_ptr + eff_row);
    }
    state = (next_state >= 0 && next_state < total_states) ? next_state : -1;
}

__global__ void __launch_bounds__(32, 8)
constraint_advance_verify_kernel(
    const std::int64_t* __restrict__ requests,
    int batch,
    const std::int32_t* __restrict__ device_req_count,
    const std::int32_t* __restrict__ req_slot_ids,
    const std::int32_t* __restrict__ drafts,
    int draft_stride,
    const std::int32_t* __restrict__ accepted_counts,
    const std::int32_t* __restrict__ next_tokens,
    std::int64_t* __restrict__ out_slot_states,
    std::int64_t* __restrict__ out_slot_stacks,
    int max_seqs,
    std::int32_t eos_token_id) {
    const int req_idx = static_cast<int>(blockIdx.x);
    if (req_idx >= batch) {
        return;
    }
    if (device_req_count != nullptr) {
        const std::int32_t live = *device_req_count;
        if (req_idx >= live) {
            return;
        }
    }
    const int lane = static_cast<int>(threadIdx.x);
    const std::int64_t* req =
        requests + static_cast<std::size_t>(req_idx) * KEEL_CONSTRAINT_REQ_STRIDE;
    const std::int32_t* masks_ptr =
        i64_to_ptr<std::int32_t>(__ldg(req + KEEL_CONSTRAINT_REQ_MASKS_PTR));
    if (masks_ptr == nullptr) {
        return;
    }
    const std::int32_t slot = __ldg(req_slot_ids + req_idx);
    if (slot < 0 || slot >= max_seqs) {
        return;
    }

    const auto* offsets_ptr =
        i64_to_ptr<std::int32_t>(__ldg(req + KEEL_CONSTRAINT_REQ_OFFSETS_PTR));
    const auto* tokens_ptr =
        i64_to_ptr<std::int32_t>(__ldg(req + KEEL_CONSTRAINT_REQ_TOKENS_PTR));
    const auto* targets_ptr =
        i64_to_ptr<std::int32_t>(__ldg(req + KEEL_CONSTRAINT_REQ_TARGETS_PTR));
    const auto* defaults_ptr =
        i64_to_ptr<std::int32_t>(__ldg(req + KEEL_CONSTRAINT_REQ_DEFAULTS_PTR));
    const auto* effects_ptr =
        i64_to_ptr<std::int32_t>(__ldg(req + KEEL_CONSTRAINT_REQ_EFFECTS_PTR));
    const auto* contexts_ptr =
        i64_to_ptr<std::int32_t>(__ldg(req + KEEL_CONSTRAINT_REQ_CONTEXTS_PTR));
    const std::int64_t total_states_64 = __ldg(req + KEEL_CONSTRAINT_REQ_TOTAL_STATES);
    const std::int64_t init_state_64 = __ldg(req + KEEL_CONSTRAINT_REQ_INITIAL_STATE);
    std::uint64_t stack =
        static_cast<std::uint64_t>(__ldg(req + KEEL_CONSTRAINT_REQ_INITIAL_STACK));
    const std::int32_t* ext_ptr =
        unpack_bitmap_ext(masks_ptr, __ldg(req + KEEL_CONSTRAINT_REQ_GLOBAL_MASK_WORDS));
    const std::int32_t* edge_guards_ptr =
        (ext_ptr != nullptr) ? (ext_ptr + __ldg(ext_ptr + 5)) : nullptr;

    std::int32_t state = -1;
    std::int32_t total_states = 0;
    if (offsets_ptr != nullptr && defaults_ptr != nullptr &&
        total_states_64 > 0 && total_states_64 <= 0x7fffffffll) {
        total_states = static_cast<std::int32_t>(total_states_64);
        if (init_state_64 >= 0 && init_state_64 < total_states_64) {
            state = static_cast<std::int32_t>(init_state_64);
        }
    }

    int accepted = static_cast<int>(accepted_counts[req_idx]);
    if (accepted < 0) {
        accepted = 0;
    }
    if (drafts == nullptr || draft_stride <= 0) {
        accepted = 0;
    } else if (accepted > draft_stride) {
        accepted = draft_stride;
    }
    const std::int32_t* draft_row =
        (drafts != nullptr && draft_stride > 0)
            ? (drafts + static_cast<std::size_t>(req_idx) *
                            static_cast<std::size_t>(draft_stride))
            : nullptr;

    for (int s = 0; s < accepted; ++s) {
        const std::int32_t tok = __ldg(draft_row + s);
        plan_step_token_warp(
            state,
            stack,
            tok,
            total_states,
            eos_token_id,
            offsets_ptr,
            tokens_ptr,
            targets_ptr,
            defaults_ptr,
            effects_ptr,
            contexts_ptr,
            ext_ptr,
            edge_guards_ptr,
            lane);
    }
    const std::int32_t next_tok = next_tokens[req_idx];
    plan_step_token_warp(
        state,
        stack,
        next_tok,
        total_states,
        eos_token_id,
        offsets_ptr,
        tokens_ptr,
        targets_ptr,
        defaults_ptr,
        effects_ptr,
        contexts_ptr,
        ext_ptr,
        edge_guards_ptr,
        lane);

    if (lane == 0) {
        out_slot_states[slot] = static_cast<std::int64_t>(state);
        out_slot_stacks[slot] = static_cast<std::int64_t>(stack);
    }
}

__global__ void __launch_bounds__(256, 4)
constraint_gather_draft_state_kernel(
    std::int64_t* __restrict__ requests,
    int batch,
    const std::int32_t* __restrict__ device_req_count,
    const std::int32_t* __restrict__ req_slot_ids,
    const std::int32_t* __restrict__ use_workspace_flag,
    const std::int64_t* __restrict__ slot_states,
    const std::int64_t* __restrict__ slot_stacks,
    int max_seqs) {
    if (use_workspace_flag != nullptr && *use_workspace_flag == 0) {
        return;
    }
    const int req_idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    int live = batch;
    if (device_req_count != nullptr) {
        const std::int32_t raw_live = *device_req_count;
        live = (raw_live <= 0) ? 0 : ((raw_live < batch) ? raw_live : batch);
    }
    if (req_idx >= live) {
        return;
    }
    std::int64_t* req =
        requests + static_cast<std::size_t>(req_idx) * KEEL_CONSTRAINT_REQ_STRIDE;
    if (req[KEEL_CONSTRAINT_REQ_MASKS_PTR] == 0ll) {
        return;
    }
    const std::int32_t slot = req_slot_ids[req_idx];
    if (slot < 0 || slot >= max_seqs) {
        return;
    }
    req[KEEL_CONSTRAINT_REQ_INITIAL_STATE] = slot_states[slot];
    req[KEEL_CONSTRAINT_REQ_INITIAL_STACK] = slot_stacks[slot];
}

}  // namespace

extern "C" KEEL_CONSTRAINT_EXPORT int keel_constraint_rollout(
    const int64_t* requests,
    int batch,
    const int32_t* spans,
    const int32_t* drafts,
    int draft_stride,
    int32_t* out_masks,
    uint8_t* out_active,
    int32_t* out_forced,
    int row_cap,
    int shard_begin,
    int local_words,
    const int64_t* forced_tables,
    int32_t* any_unforced,
    cudaStream_t stream,
    const int32_t* live_rows) {
    if (batch < 0 || row_cap < 0 || local_words < 0 || shard_begin < 0 ||
        draft_stride < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const bool exact_any_unforced =
        (live_rows != nullptr && any_unforced != nullptr);
    if (batch == 0 || row_cap == 0) {
        if (exact_any_unforced) {
            finalize_any_unforced_kernel<<<1, kFinalizeThreads, 0, stream>>>(
                out_active, out_forced, row_cap, live_rows, any_unforced);
            return static_cast<int>(cudaGetLastError());
        }
        return static_cast<int>(cudaSuccess);
    }
    if (requests == nullptr || spans == nullptr ||
        (local_words > 0 && out_masks == nullptr)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    int ctas_per_req = 1;
    if (local_words >= 512 && batch < 128) {
        const int by_sm = 128 / batch;
        const int by_work = local_words / 256;
        ctas_per_req = std::max(1, std::min({by_sm, by_work, 16}));
    }

    std::int32_t* rollout_any_unforced =
        exact_any_unforced ? nullptr : any_unforced;
    const dim3 grid(
        static_cast<unsigned int>(batch),
        static_cast<unsigned int>(ctas_per_req));
    const dim3 block(static_cast<unsigned int>(kBlockThreads));
    if ((shard_begin & 31) == 0) {
        constraint_rollout_kernel<true><<<grid, block, 0, stream>>>(
            requests,
            batch,
            spans,
            drafts,
            draft_stride,
            out_masks,
            out_active,
            out_forced,
            row_cap,
            shard_begin,
            local_words,
            forced_tables,
            rollout_any_unforced,
            live_rows);
    } else {
        constraint_rollout_kernel<false><<<grid, block, 0, stream>>>(
            requests,
            batch,
            spans,
            drafts,
            draft_stride,
            out_masks,
            out_active,
            out_forced,
            row_cap,
            shard_begin,
            local_words,
            forced_tables,
            rollout_any_unforced,
            live_rows);
    }
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return static_cast<int>(err);
    }
    if (exact_any_unforced) {
        finalize_any_unforced_kernel<<<1, kFinalizeThreads, 0, stream>>>(
            out_active, out_forced, row_cap, live_rows, any_unforced);
        return static_cast<int>(cudaGetLastError());
    }
    return static_cast<int>(cudaSuccess);
}

extern "C" KEEL_CONSTRAINT_EXPORT int keel_constraint_advance_verify(
    const int64_t* requests,
    int batch,
    const int32_t* device_req_count,
    const int32_t* req_slot_ids,
    const int32_t* drafts,
    int draft_stride,
    const int32_t* accepted_counts,
    const int32_t* next_tokens,
    int64_t* out_slot_states,
    int64_t* out_slot_stacks,
    int max_seqs,
    int32_t eos_token_id,
    cudaStream_t stream) {
    if (batch < 0 || max_seqs < 0 || draft_stride < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (batch == 0 || max_seqs == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (requests == nullptr || req_slot_ids == nullptr ||
        accepted_counts == nullptr || next_tokens == nullptr ||
        out_slot_states == nullptr || out_slot_stacks == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constraint_advance_verify_kernel<<<
        static_cast<unsigned int>(batch), 32u, 0, stream>>>(
        requests,
        batch,
        device_req_count,
        req_slot_ids,
        drafts,
        draft_stride,
        accepted_counts,
        next_tokens,
        out_slot_states,
        out_slot_stacks,
        max_seqs,
        eos_token_id);
    return static_cast<int>(cudaGetLastError());
}

extern "C" KEEL_CONSTRAINT_EXPORT int keel_constraint_gather_draft_state(
    int64_t* requests,
    int batch,
    const int32_t* device_req_count,
    const int32_t* req_slot_ids,
    const int32_t* use_workspace_flag,
    const int64_t* slot_states,
    const int64_t* slot_stacks,
    int max_seqs,
    cudaStream_t stream) {
    if (batch < 0 || max_seqs < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (batch == 0 || max_seqs == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (requests == nullptr || req_slot_ids == nullptr ||
        slot_states == nullptr || slot_stacks == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr unsigned int kThreads = 256u;
    const unsigned int blocks =
        (static_cast<unsigned int>(batch) + kThreads - 1u) / kThreads;
    constraint_gather_draft_state_kernel<<<blocks, kThreads, 0, stream>>>(
        requests,
        batch,
        device_req_count,
        req_slot_ids,
        use_workspace_flag,
        slot_states,
        slot_stacks,
        max_seqs);
    return static_cast<int>(cudaGetLastError());
}
