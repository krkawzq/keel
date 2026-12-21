#pragma once

// Exact deterministic top-k selection and CTA sorting utilities for Lightning Indexer.
// Total order: score descending, logical token position ascending.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace keel_deepseek_v41::indexer::select {

struct alignas(8) Entry {
    float score;
    std::uint32_t position;
};

// Monotone map of non-NaN IEEE float32 to uint32 (larger float -> larger key).
// Callers canonicalize -0.0f to +0.0f (via `+ 0.0f`). All finite floats and -inf
// map to nonzero keys (>= 0x007fffff), leaving 0u free as an empty-slot sentinel.
__device__ __forceinline__ std::uint32_t order_key(float score) {
    const std::uint32_t bits = __float_as_uint(score);
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

__device__ __forceinline__ float key_score(std::uint32_t key) {
    return __uint_as_float((key & 0x80000000u) ? (key & 0x7fffffffu) : ~key);
}

struct Threshold {
    std::uint32_t key;
    std::uint32_t position;
};

__device__ __forceinline__ bool better(std::uint32_t key, std::uint32_t position, Threshold t) {
    return key > t.key || (key == t.key && position < t.position);
}

__device__ __forceinline__ bool kept(std::uint32_t key, std::uint32_t position, Threshold t) {
    return key > t.key || (key == t.key && position <= t.position);
}

__device__ __forceinline__ void named_barrier(int id, int threads) {
    __syncwarp();
    asm volatile("barrier.sync %0, %1;" :: "r"(id), "r"(threads) : "memory");
}

// Ultra-fast uniform-warp histogram increment:
// Collapses all-same-bin warps (ReLU zeros, equal ties, shared upper radix byte)
// into 1 atomic while keeping distinct-bin warps at 1 atomicAdd + zero divergence!
__device__ __forceinline__ void fast_hist_add(std::uint32_t* histogram, bool active, std::uint32_t bin) {
    const std::uint32_t b0 = __shfl_sync(0xffffffffu, bin, 0);
    if (__all_sync(0xffffffffu, active && (bin == b0))) {
        if ((static_cast<int>(threadIdx.x) & 31) == 0) {
            atomicAdd(&histogram[b0], 32u);
        }
    } else if (active) {
        atomicAdd(&histogram[bin], 1u);
    }
}

// Fast warp-convergent histogram increment.
__device__ __forceinline__ void warp_hist_add(std::uint32_t* histogram, bool active, std::uint32_t bin) {
    fast_hist_add(histogram, active, bin);
}

// Ultra-fast 3-instruction warp-coalesced histogram increment for Fast256/Fast1024:
// Collapses all-same-bin warps AND partial ReLU-zero ties (>=4 matching lane 0) into 1 atomic.
__device__ __forceinline__ void fast_hist_add_v2(std::uint32_t* histogram, bool active, std::uint32_t bin) {
    const std::uint32_t b0 = __shfl_sync(0xffffffffu, bin, 0);
    const std::uint32_t same0 = __ballot_sync(0xffffffffu, active && (bin == b0));
    const std::uint32_t cnt0 = static_cast<std::uint32_t>(__popc(same0));
    if (cnt0 >= 4u) {
        const int leader = __ffs(static_cast<int>(same0)) - 1;
        if ((static_cast<int>(threadIdx.x) & 31) == leader) {
            atomicAdd(&histogram[b0], cnt0);
        }
        if (active && bin != b0) {
            atomicAdd(&histogram[bin], 1u);
        }
    } else if (active) {
        atomicAdd(&histogram[bin], 1u);
    }
}

// Monotone 12-bit FP16 coarse bin (0..4095) for any non-NaN IEEE float32 score.
// Guarantees: coarse_fp16_bin(a) > coarse_fp16_bin(b) => a > b strictly.
__device__ __forceinline__ std::uint32_t coarse_fp16_bin(float score) {
    std::uint32_t h = static_cast<std::uint32_t>(__half_as_ushort(__float2half_rn(score)));
    if (h == 0x8000u) h = 0u;
    const std::uint32_t ordered = (h & 0x8000u) ? ((~h) & 0xffffu) : (h | 0x8000u);
    return ordered >> 4;
}

// Parallel CTA-wide descending prefix scan over 4096 bins using Threads (512 or 1024) threads.
template <int Threads>
__device__ __forceinline__ void find_bin_cta_t(const std::uint32_t* histogram,
                                               std::uint32_t need,
                                               int tid,
                                               std::uint32_t* warp_sums,
                                               std::uint32_t* bin_out,
                                               std::uint32_t* above_out) {
    static_assert(Threads == 512 || Threads == 1024);
    constexpr int kBins = 4096;
    constexpr int kBinsPerThread = kBins / Threads;
    constexpr int kWarps = Threads / 32;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int base_bin = kBins - 1 - tid * kBinsPerThread;

    std::uint32_t c[kBinsPerThread];
    std::uint32_t tsum = 0u;
#pragma unroll
    for (int i = 0; i < kBinsPerThread; ++i) {
        c[i] = histogram[base_bin - i];
        tsum += c[i];
    }

    std::uint32_t winc = tsum;
#pragma unroll
    for (int o = 1; o < 32; o *= 2) {
        const std::uint32_t v = __shfl_up_sync(0xffffffffu, winc, o);
        if (lane >= o) winc += v;
    }
    if (lane == 31) warp_sums[warp] = winc;
    __syncthreads();

    if (warp == 0) {
        std::uint32_t ws = (lane < kWarps) ? warp_sums[lane] : 0u;
        std::uint32_t wscan = ws;
#pragma unroll
        for (int o = 1; o < kWarps; o *= 2) {
            const std::uint32_t v = __shfl_up_sync(0xffffffffu, wscan, o);
            if (lane >= o) wscan += v;
        }
        if (lane < kWarps) warp_sums[lane] = wscan - ws;
    }
    __syncthreads();

    const std::uint32_t before = warp_sums[warp] + (winc - tsum);
    if (before < need && need <= before + tsum) {
        std::uint32_t acc = before;
#pragma unroll
        for (int i = 0; i < kBinsPerThread; ++i) {
            if (acc < need && need <= acc + c[i]) {
                *bin_out = static_cast<std::uint32_t>(base_bin - i);
                *above_out = acc;
            }
            acc += c[i];
        }
    }
}

__device__ __forceinline__ void find_bin_cta_1024(const std::uint32_t* histogram,
                                                  std::uint32_t need,
                                                  int tid,
                                                  std::uint32_t* warp_sums,
                                                  std::uint32_t* bin_out,
                                                  std::uint32_t* above_out) {
    find_bin_cta_t<1024>(histogram, need, tid, warp_sums, bin_out, above_out);
}

// Monotone 12-bit subtraction-based adaptive bin (0..4095) spanning [kmin_s, kmax_s]
// at full 4096-bin resolution (up to 16x sharper than XOR when kmin_s/kmax_s straddle a
// high bit!). Keys >= kmax_s (including +inf) clamp into bin 4095.
__device__ __forceinline__ std::uint32_t adaptive_bin_sub_4096(std::uint32_t key,
                                                               std::uint32_t kmin_s,
                                                               std::uint32_t kmax_s,
                                                               int shift) {
    return (key >= kmax_s) ? 4095u : ((key - kmin_s) >> shift);
}

// Single-warp descending bitonic sort of 32 packed (key << 32 | ~pos) uint64 values.
// Empty slots pass 0ull. After return, lanes 0..rem-1 hold the exact top-rem items.
__device__ __forceinline__ std::uint64_t warp_bitonic_desc_u64(std::uint64_t v, int lane) {
#pragma unroll
    for (int size = 2; size <= 32; size *= 2) {
#pragma unroll
        for (int stride = size / 2; stride > 0; stride /= 2) {
            const std::uint32_t lo = static_cast<std::uint32_t>(v);
            const std::uint32_t hi = static_cast<std::uint32_t>(v >> 32);
            const std::uint32_t olo = __shfl_xor_sync(0xffffffffu, lo, stride);
            const std::uint32_t ohi = __shfl_xor_sync(0xffffffffu, hi, stride);
            const std::uint64_t other = (static_cast<std::uint64_t>(ohi) << 32) | olo;
            const bool descending = (lane & size) == 0 || size == 32;
            const bool lower = (lane & stride) == 0;
            v = (lower == descending) ? max(v, other) : min(v, other);
        }
    }
    return v;
}

// Fast multi-warp CTA descending bitonic sort of `n_pow2` in {64, 128, 256} packed
// uint64 values in SMEM `buf[0..n_pow2-1]`. All threads in CTA must enter (for __syncthreads).
__device__ __forceinline__ void cta_bitonic_desc_u64(std::uint64_t* buf, std::uint32_t n_pow2, int tid) {
    const int lane = tid & 31;
    // Initial in-warp bitonic runs of length 32, alternating desc/asc per warp.
    if (static_cast<std::uint32_t>(tid) < n_pow2) {
        std::uint64_t v = buf[tid];
#pragma unroll
        for (int size = 2; size <= 32; size *= 2) {
            const bool descending = ((tid & size) == 0);
#pragma unroll
            for (int stride = size / 2; stride > 0; stride /= 2) {
                const std::uint32_t lo = static_cast<std::uint32_t>(v);
                const std::uint32_t hi = static_cast<std::uint32_t>(v >> 32);
                const std::uint32_t olo = __shfl_xor_sync(0xffffffffu, lo, stride);
                const std::uint32_t ohi = __shfl_xor_sync(0xffffffffu, hi, stride);
                const std::uint64_t other = (static_cast<std::uint64_t>(ohi) << 32) | olo;
                const bool lower = (lane & stride) == 0;
                v = (lower == descending) ? max(v, other) : min(v, other);
            }
        }
        buf[tid] = v;
    }
    __syncthreads();

    for (std::uint32_t size = 64u; size <= n_pow2; size <<= 1) {
        for (std::uint32_t stride = size >> 1; stride >= 32u; stride >>= 1) {
            if (static_cast<std::uint32_t>(tid) < n_pow2 && ((static_cast<std::uint32_t>(tid) & stride) == 0u)) {
                const bool descending = ((static_cast<std::uint32_t>(tid) & size) == 0u);
                const std::uint64_t a = buf[tid];
                const std::uint64_t b = buf[static_cast<std::uint32_t>(tid) | stride];
                const std::uint64_t hi_v = max(a, b);
                const std::uint64_t lo_v = min(a, b);
                buf[tid] = descending ? hi_v : lo_v;
                buf[static_cast<std::uint32_t>(tid) | stride] = descending ? lo_v : hi_v;
            }
            __syncthreads();
        }
        if (static_cast<std::uint32_t>(tid) < n_pow2) {
            std::uint64_t v = buf[tid];
            const bool descending = ((static_cast<std::uint32_t>(tid) & size) == 0u);
#pragma unroll
            for (int stride = 16; stride > 0; stride >>= 1) {
                const std::uint32_t lo = static_cast<std::uint32_t>(v);
                const std::uint32_t hi = static_cast<std::uint32_t>(v >> 32);
                const std::uint32_t olo = __shfl_xor_sync(0xffffffffu, lo, stride);
                const std::uint32_t ohi = __shfl_xor_sync(0xffffffffu, hi, stride);
                const std::uint64_t other = (static_cast<std::uint64_t>(ohi) << 32) | olo;
                const bool lower = (lane & stride) == 0;
                v = (lower == descending) ? max(v, other) : min(v, other);
            }
            buf[tid] = v;
        }
        __syncthreads();
    }
}

struct Scratch {
    std::uint32_t histogram[256];
    std::uint32_t digit;
    std::uint32_t key_min;
    std::uint32_t key_max;
    std::uint32_t remaining;
    std::uint32_t equal_count;
    std::uint32_t pad;
};

__device__ __forceinline__ void find_digit(Scratch& s, int bins, int lane) {
    const int per = bins / 32;
    std::uint32_t sum = 0;
#pragma unroll
    for (int i = 0; i < per; ++i) {
        sum += s.histogram[bins - 1 - (lane * per + i)];
    }
    std::uint32_t inclusive = sum;
#pragma unroll
    for (int offset = 1; offset < 32; offset *= 2) {
        const std::uint32_t v = __shfl_up_sync(0xffffffffu, inclusive, offset);
        if (lane >= offset) inclusive += v;
    }
    const std::uint32_t before = inclusive - sum;
    const std::uint32_t remaining = s.remaining;
    __syncwarp();
    if (before < remaining && remaining <= inclusive) {
        std::uint32_t acc = before;
        for (int i = 0; i < per; ++i) {
            const std::uint32_t c = s.histogram[bins - 1 - (lane * per + i)];
            if (acc < remaining && remaining <= acc + c) {
                s.digit = bins - 1 - (lane * per + i);
                s.remaining = remaining - acc;
                s.equal_count = c;
            }
            acc += c;
        }
    }
}

template <int Bins>
__device__ __forceinline__ void find_bin(const std::uint32_t* histogram, std::uint32_t need, int lane,
                                         std::uint32_t* bin_out, std::uint32_t* above_out) {
    constexpr int kPer = Bins / 32;
    std::uint32_t sum = 0;
#pragma unroll 8
    for (int i = 0; i < kPer; ++i) {
        sum += histogram[Bins - 1 - (lane * kPer + i)];
    }
    std::uint32_t inclusive = sum;
#pragma unroll
    for (int o = 1; o < 32; o *= 2) {
        const std::uint32_t v = __shfl_up_sync(0xffffffffu, inclusive, o);
        if (lane >= o) inclusive += v;
    }
    const std::uint32_t before = inclusive - sum;
    if (before < need && need <= inclusive) {
        std::uint32_t acc = before;
        for (int i = 0; i < kPer; ++i) {
            const std::uint32_t c = histogram[Bins - 1 - (lane * kPer + i)];
            if (acc < need && need <= acc + c) {
                *bin_out = Bins - 1 - (lane * kPer + i);
                *above_out = acc;
            }
            acc += c;
        }
    }
}

// Exact threshold of the best `k` entries held in registers across `threads` threads.
// Key 0 marks an empty slot; real keys are nonzero.
template <int PerThread>
__device__ Threshold register_threshold(const std::uint32_t (&key)[PerThread],
                                        const std::uint32_t (&pos)[PerThread],
                                        std::uint32_t k, Scratch& s, int tid, int threads, int bar) {
    std::uint32_t prefix = 0;
    if (tid == 0) s.remaining = k;
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        const std::uint32_t mask = pass == 0 ? 0u : (0xffffffffu << (shift + 8));
        for (int i = tid; i < 256; i += threads) s.histogram[i] = 0;
        named_barrier(bar, threads);
#pragma unroll
        for (int j = 0; j < PerThread; ++j) {
            const bool act = (key[j] != 0u) && ((key[j] & mask) == prefix);
            const std::uint32_t b = act ? ((key[j] >> shift) & 0xffu) : 0u;
            fast_hist_add(s.histogram, act, b);
        }
        named_barrier(bar, threads);
        if (tid < 32) find_digit(s, 256, tid);
        named_barrier(bar, threads);
        prefix |= s.digit << shift;
    }
    const std::uint32_t need = s.remaining;
    const std::uint32_t equal = s.equal_count;
    named_barrier(bar, threads);
    if (need == equal) {
        if (tid == 0) s.digit = 0;
        named_barrier(bar, threads);
#pragma unroll
        for (int j = 0; j < PerThread; ++j) {
            if (key[j] == prefix) atomicMax(&s.digit, pos[j]);
        }
        named_barrier(bar, threads);
        const Threshold t{prefix, s.digit};
        named_barrier(bar, threads);
        return t;
    }
    std::uint32_t pprefix = 0;
    if (tid == 0) s.remaining = need;
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        const std::uint32_t mask = pass == 0 ? 0u : (0xffffffffu << (shift + 8));
        for (int i = tid; i < 256; i += threads) s.histogram[i] = 0;
        named_barrier(bar, threads);
#pragma unroll
        for (int j = 0; j < PerThread; ++j) {
            const std::uint32_t inv = ~pos[j];
            const bool act = (key[j] == prefix) && ((inv & mask) == pprefix);
            const std::uint32_t b = act ? ((inv >> shift) & 0xffu) : 0u;
            fast_hist_add(s.histogram, act, b);
        }
        named_barrier(bar, threads);
        if (tid < 32) find_digit(s, 256, tid);
        named_barrier(bar, threads);
        pprefix |= s.digit << shift;
    }
    named_barrier(bar, threads);
    return {prefix, ~pprefix};
}

// Exact threshold over n > k entries accessed via functors `key_at(i)` and `pos_at(i)`,
// optionally skipping upper byte passes that are already identical across all entries.
template <class KeyAt, class PosAt>
__device__ Threshold radix_threshold_from_pass(std::uint32_t n, std::uint32_t k, KeyAt key_at, PosAt pos_at,
                                               int start_pass, std::uint32_t init_prefix, std::uint32_t init_mask,
                                               Scratch& s, int tid, int threads, int bar) {
    const std::uint32_t padded = (n + threads - 1) / threads * threads;
    std::uint32_t prefix = init_prefix;
    std::uint32_t mask = init_mask;
    if (tid == 0) {
        s.remaining = k;
        s.equal_count = n;
    }
    if (start_pass < 4) {
#pragma unroll 1
        for (int pass = start_pass; pass < 4; ++pass) {
            const int shift = 24 - 8 * pass;
            for (int i = tid; i < 256; i += threads) s.histogram[i] = 0;
            named_barrier(bar, threads);
            for (std::uint32_t i = tid; i < padded; i += threads) {
                const std::uint32_t key = i < n ? key_at(i) : 0u;
                const bool act = (i < n) && (key != 0u) && ((key & mask) == prefix);
                const std::uint32_t b = act ? ((key >> shift) & 0xffu) : 0u;
                warp_hist_add(s.histogram, act, b);
            }
            named_barrier(bar, threads);
            if (tid < 32) find_digit(s, 256, tid);
            named_barrier(bar, threads);
            prefix |= s.digit << shift;
            mask |= 0xffu << shift;
        }
    } else {
        named_barrier(bar, threads);
    }
    const std::uint32_t threshold_key = prefix;
    const std::uint32_t need = s.remaining;
    const std::uint32_t equal = s.equal_count;
    named_barrier(bar, threads);
    if (need == equal) {
        if (tid == 0) s.digit = 0;
        named_barrier(bar, threads);
        for (std::uint32_t i = tid; i < n; i += threads) {
            if (key_at(i) == threshold_key) atomicMax(&s.digit, pos_at(i));
        }
        named_barrier(bar, threads);
        const Threshold t{threshold_key, s.digit};
        named_barrier(bar, threads);
        return t;
    }
    std::uint32_t pprefix = 0;
    std::uint32_t pmask = 0;
    if (tid == 0) s.remaining = need;
#pragma unroll 1
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        for (int i = tid; i < 256; i += threads) s.histogram[i] = 0;
        named_barrier(bar, threads);
        for (std::uint32_t i = tid; i < padded; i += threads) {
            const bool tie = i < n && key_at(i) == threshold_key;
            const std::uint32_t inv = tie ? ~pos_at(i) : 0u;
            const bool act = tie && ((inv & pmask) == pprefix);
            const std::uint32_t b = act ? ((inv >> shift) & 0xffu) : 0u;
            warp_hist_add(s.histogram, act, b);
        }
        named_barrier(bar, threads);
        if (tid < 32) find_digit(s, 256, tid);
        named_barrier(bar, threads);
        pprefix |= s.digit << shift;
        pmask |= 0xffu << shift;
    }
    named_barrier(bar, threads);
    return {threshold_key, ~pprefix};
}

// Exact threshold over n > k entries accessed via functors `key_at(i)` and `pos_at(i)`.
template <class KeyAt, class PosAt>
__device__ Threshold radix_threshold(std::uint32_t n, std::uint32_t k, KeyAt key_at, PosAt pos_at,
                                     Scratch& s, int tid, int threads, int bar) {
    return radix_threshold_from_pass(n, k, key_at, pos_at, 0, 0u, 0u, s, tid, threads, bar);
}

// Fast 1-pass approximate compaction of a candidate buffer down to
// <= `limit` entries (a strict superset of top-`keep`) using `Threads` cooperating
// threads (e.g. 128 or 512), falling back to exact `register_threshold` on heavy ties.
template <int Capacity, int Threads = 128>
__device__ void compact_buffer_t(float* scores, std::uint32_t* positions, std::uint32_t& count,
                                 Threshold& threshold, std::uint32_t keep, std::uint32_t limit,
                                 Scratch& scratch, int t, int bar) {
    static_assert(Capacity % Threads == 0);
    constexpr int kPerThread = Capacity / Threads;
    const std::uint32_t n = count;
    const int lane = t & 31;
    float held_score[kPerThread];
    std::uint32_t held_pos[kPerThread];
    std::uint32_t held_key[kPerThread];
    std::uint32_t lo = 0xffffffffu;
    std::uint32_t hi = 0u;
#pragma unroll
    for (int j = 0; j < kPerThread; ++j) {
        const std::uint32_t i = static_cast<std::uint32_t>(t + Threads * j);
        held_key[j] = 0u;
        held_pos[j] = 0u;
        held_score[j] = 0.0f;
        if (i < n) {
            held_score[j] = scores[i];
            held_pos[j] = positions[i];
            held_key[j] = order_key(held_score[j]);
            lo = min(lo, held_key[j]);
            if (held_key[j] < 0xff800000u) hi = max(hi, held_key[j]);
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o /= 2) {
        lo = min(lo, __shfl_xor_sync(0xffffffffu, lo, o));
        hi = max(hi, __shfl_xor_sync(0xffffffffu, hi, o));
    }
    if (t == 0) {
        scratch.key_min = 0xffffffffu;
        scratch.key_max = 0u;
    }
    for (int i = t; i < 256; i += Threads) scratch.histogram[i] = 0u;
    named_barrier(bar, Threads);
    if (lane == 0) {
        atomicMin(&scratch.key_min, lo);
        atomicMax(&scratch.key_max, hi);
    }
    named_barrier(bar, Threads);
    const std::uint32_t kmin_s = scratch.key_min;
    const std::uint32_t kmax_s = (scratch.key_max >= kmin_s) ? scratch.key_max : kmin_s;
    const std::uint32_t differ = kmin_s ^ kmax_s;
    const int top = differ ? 31 - __clz(differ) : 0;
    const int shift = max(0, top - 7);
    const std::uint32_t high_mask_h = static_cast<std::uint32_t>(~((1ull << (shift + 8)) - 1ull));
    const std::uint32_t hi_cap = (kmin_s & high_mask_h) | (0xffu << shift);
#pragma unroll
    for (int j = 0; j < kPerThread; ++j) {
        const std::uint32_t i = static_cast<std::uint32_t>(t + Threads * j);
        const bool act = (i < n);
        const std::uint32_t bin_idx = act ? ((held_key[j] >= hi_cap) ? 255u : ((held_key[j] >> shift) & 0xffu)) : 0u;
        fast_hist_add(scratch.histogram, act, bin_idx);
    }
    if (t == 0) scratch.remaining = keep;
    named_barrier(bar, Threads);
    if (t < 32) find_digit(scratch, 256, t);
    named_barrier(bar, Threads);
    const std::uint32_t bin = scratch.digit;
    const std::uint32_t survivors = keep - scratch.remaining + scratch.equal_count;
    const std::uint32_t key_min = scratch.key_min;
    named_barrier(bar, Threads);
    if (differ == 0u || survivors > limit) {
        const Threshold th = register_threshold<kPerThread>(held_key, held_pos, keep, scratch, t, Threads, bar);
        if (t == 0) scratch.digit = 0u;
        named_barrier(bar, Threads);
#pragma unroll
        for (int j = 0; j < kPerThread; ++j) {
            const std::uint32_t i = static_cast<std::uint32_t>(t + Threads * j);
            const bool stay = i < n && kept(held_key[j], held_pos[j], th);
            const std::uint32_t mask = __ballot_sync(0xffffffffu, stay);
            if (mask) {
                const int leader = __ffs(mask) - 1;
                std::uint32_t base = 0u;
                if (lane == leader) base = atomicAdd(&scratch.digit, static_cast<std::uint32_t>(__popc(mask)));
                base = __shfl_sync(0xffffffffu, base, leader);
                if (stay) {
                    const std::uint32_t slot = base + __popc(mask & ((1u << lane) - 1u));
                    scores[slot] = held_score[j];
                    positions[slot] = held_pos[j];
                }
            }
        }
        named_barrier(bar, Threads);
        if (t == 0) {
            count = scratch.digit;
            threshold = th;
        }
        named_barrier(bar, Threads);
        return;
    }
    const std::uint32_t high_mask = static_cast<std::uint32_t>(~((1ull << (shift + 8)) - 1ull));
    const std::uint32_t edge = (key_min & high_mask) | (bin << shift);
    if (t == 0) scratch.digit = 0u;
    named_barrier(bar, Threads);
#pragma unroll
    for (int j = 0; j < kPerThread; ++j) {
        const std::uint32_t i = static_cast<std::uint32_t>(t + Threads * j);
        const bool stay = i < n && held_key[j] >= edge;
        const std::uint32_t mask = __ballot_sync(0xffffffffu, stay);
        if (mask) {
            const int leader = __ffs(mask) - 1;
            std::uint32_t base = 0u;
            if (lane == leader) base = atomicAdd(&scratch.digit, static_cast<std::uint32_t>(__popc(mask)));
            base = __shfl_sync(0xffffffffu, base, leader);
            if (stay) {
                const std::uint32_t slot = base + __popc(mask & ((1u << lane) - 1u));
                scores[slot] = held_score[j];
                positions[slot] = held_pos[j];
            }
        }
    }
    named_barrier(bar, Threads);
    if (t == 0) {
        count = scratch.digit;
        threshold = edge == 0u ? Threshold{0u, 0u} : Threshold{edge - 1u, 0xffffffffu};
    }
    named_barrier(bar, Threads);
}

// Low-register SMEM-streaming compaction for large buffers on 128-thread CTAs.
// Avoids holding Capacity/Threads arrays in registers so caller kernels stay <= 128 regs.
template <int Capacity, int Threads = 128>
__device__ __noinline__ void compact_buffer_smem(float* scores, std::uint32_t* positions,
                                                 std::uint32_t& count, Threshold& threshold,
                                                 std::uint32_t keep, std::uint32_t limit,
                                                 Scratch& scratch, int t, int bar) {
    const std::uint32_t n = count;
    const int lane = t & 31;
    std::uint32_t lo = 0xffffffffu;
    std::uint32_t hi = 0u;
    for (std::uint32_t i = static_cast<std::uint32_t>(t); i < n; i += Threads) {
        const std::uint32_t k = order_key(scores[i]);
        lo = min(lo, k);
        if (k < 0xff800000u) hi = max(hi, k);
    }
#pragma unroll
    for (int o = 16; o > 0; o /= 2) {
        lo = min(lo, __shfl_xor_sync(0xffffffffu, lo, o));
        hi = max(hi, __shfl_xor_sync(0xffffffffu, hi, o));
    }
    if (t == 0) {
        scratch.key_min = 0xffffffffu;
        scratch.key_max = 0u;
    }
    for (int i = t; i < 256; i += Threads) scratch.histogram[i] = 0u;
    named_barrier(bar, Threads);
    if (lane == 0) {
        atomicMin(&scratch.key_min, lo);
        atomicMax(&scratch.key_max, hi);
    }
    named_barrier(bar, Threads);
    const std::uint32_t kmin_s = scratch.key_min;
    const std::uint32_t kmax_s = (scratch.key_max >= kmin_s) ? scratch.key_max : kmin_s;
    const std::uint32_t differ = kmin_s ^ kmax_s;
    const int top = differ ? 31 - __clz(differ) : 0;
    const int shift = max(0, top - 7);
    const std::uint32_t high_mask_h = static_cast<std::uint32_t>(~((1ull << (shift + 8)) - 1ull));
    const std::uint32_t hi_cap = (kmin_s & high_mask_h) | (0xffu << shift);
    for (std::uint32_t i = static_cast<std::uint32_t>(t); i < n; i += Threads) {
        const std::uint32_t k = order_key(scores[i]);
        const std::uint32_t bin_idx = (k >= hi_cap) ? 255u : ((k >> shift) & 0xffu);
        atomicAdd(&scratch.histogram[bin_idx], 1u);
    }
    if (t == 0) scratch.remaining = keep;
    named_barrier(bar, Threads);
    if (t < 32) find_digit(scratch, 256, t);
    named_barrier(bar, Threads);
    const std::uint32_t bin = scratch.digit;
    const std::uint32_t survivors = keep - scratch.remaining + scratch.equal_count;
    const std::uint32_t key_min = scratch.key_min;
    named_barrier(bar, Threads);

    Threshold th{0u, 0u};
    bool use_exact = (differ == 0u || survivors > limit);
    std::uint32_t edge = 0u;
    if (use_exact) {
        auto key_at = [&](std::uint32_t i) { return order_key(scores[i]); };
        auto pos_at = [&](std::uint32_t i) { return positions[i]; };
        th = radix_threshold(n, keep, key_at, pos_at, scratch, t, Threads, bar);
    } else {
        const std::uint32_t high_mask = static_cast<std::uint32_t>(~((1ull << (shift + 8)) - 1ull));
        edge = (key_min & high_mask) | (bin << shift);
        th = (edge == 0u) ? Threshold{0u, 0u} : Threshold{edge - 1u, 0xffffffffu};
    }

    // In-place compaction in chunks of 4 * Threads so each chunk reads strictly
    // ahead of all prior writes (scratch.digit <= base_i) with 1 barrier per chunk.
    if (t == 0) scratch.digit = 0u;
    named_barrier(bar, Threads);
    constexpr int kVec = 4;
    constexpr std::uint32_t kChunk = static_cast<std::uint32_t>(Threads * kVec);
    for (std::uint32_t base_i = 0u; base_i < n; base_i += kChunk) {
        float sc[kVec];
        std::uint32_t id[kVec];
        bool stay[kVec];
        std::uint32_t my_cnt = 0u;
#pragma unroll
        for (int j = 0; j < kVec; ++j) {
            const std::uint32_t i = base_i + static_cast<std::uint32_t>(j * Threads + t);
            sc[j] = 0.0f;
            id[j] = 0u;
            stay[j] = false;
            if (i < n) {
                sc[j] = scores[i];
                id[j] = positions[i];
                const std::uint32_t k = order_key(sc[j]);
                stay[j] = use_exact ? kept(k, id[j], th) : (k >= edge);
                my_cnt += stay[j] ? 1u : 0u;
            }
        }
        named_barrier(bar, Threads);
        std::uint32_t prefix = my_cnt;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const std::uint32_t up = __shfl_up_sync(0xffffffffu, prefix, off);
            if (lane >= off) prefix += up;
        }
        std::uint32_t warp_base = 0u;
        if (lane == 31 && prefix > 0u) {
            warp_base = atomicAdd(&scratch.digit, prefix);
        }
        warp_base = __shfl_sync(0xffffffffu, warp_base, 31);
        std::uint32_t slot = warp_base + (prefix - my_cnt);
#pragma unroll
        for (int j = 0; j < kVec; ++j) {
            if (stay[j]) {
                scores[slot] = sc[j];
                positions[slot] = id[j];
                ++slot;
            }
        }
    }
    named_barrier(bar, Threads);
    if (t == 0) {
        count = scratch.digit;
        threshold = th;
    }
    named_barrier(bar, Threads);
}

template <int Capacity>
__device__ void compact_buffer(float* scores, std::uint32_t* positions, std::uint32_t& count,
                               Threshold& threshold, std::uint32_t keep, std::uint32_t limit,
                               Scratch& scratch, int t, int bar) {
    compact_buffer_t<Capacity, 128>(scores, positions, count, threshold, keep, limit, scratch, t, bar);
}

// Appends (score, id) from active lanes with one shared atomic per warp.
__device__ __forceinline__ void warp_append(bool want, float score, std::uint32_t id,
                                            std::uint32_t* count, float* scores,
                                            std::uint32_t* ids, int lane) {
    const std::uint32_t mask = __ballot_sync(0xffffffffu, want);
    if (mask == 0u) return;
    const int leader = __ffs(mask) - 1;
    std::uint32_t base = 0u;
    if (lane == leader) base = atomicAdd(count, static_cast<std::uint32_t>(__popc(mask)));
    base = __shfl_sync(0xffffffffu, base, leader);
    if (want) {
        const std::uint32_t slot = base + __popc(mask & ((1u << lane) - 1u));
        scores[slot] = score;
        ids[slot] = id;
    }
}

__device__ __forceinline__ void warp_push_entry(bool want, Entry value, std::uint32_t* cursor,
                                                Entry* out, int lane) {
    const std::uint32_t mask = __ballot_sync(0xffffffffu, want);
    if (mask == 0u) return;
    const int leader = __ffs(mask) - 1;
    std::uint32_t base = 0u;
    if (lane == leader) base = atomicAdd(cursor, static_cast<std::uint32_t>(__popc(mask)));
    base = __shfl_sync(0xffffffffu, base, leader);
    if (want) {
        out[base + __popc(mask & ((1u << lane) - 1u))] = value;
    }
}

// 1-warp in-register 128-element bitonic sort (4 items/lane, ZERO SMEM, ZERO barriers!).
__device__ __forceinline__ void cmp_swap_u32(std::uint32_t& a, std::uint32_t& b, bool asc) {
    const std::uint32_t mn = min(a, b);
    const std::uint32_t mx = max(a, b);
    a = asc ? mn : mx;
    b = asc ? mx : mn;
}

__device__ __forceinline__ void warp_bitonic_merge_32_u32(std::uint32_t& v, int lane, bool asc) {
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
        const std::uint32_t o = __shfl_xor_sync(0xffffffffu, v, s);
        const bool lo = (lane & s) == 0;
        v = (lo == asc) ? min(v, o) : max(v, o);
    }
}

__device__ __forceinline__ void warp_bitonic_merge_128_u32(std::uint32_t (&v)[4], int lane, bool asc) {
    cmp_swap_u32(v[0], v[2], asc);
    cmp_swap_u32(v[1], v[3], asc);
    cmp_swap_u32(v[0], v[1], asc);
    cmp_swap_u32(v[2], v[3], asc);
    warp_bitonic_merge_32_u32(v[0], lane, asc);
    warp_bitonic_merge_32_u32(v[1], lane, asc);
    warp_bitonic_merge_32_u32(v[2], lane, asc);
    warp_bitonic_merge_32_u32(v[3], lane, asc);
}

__device__ __forceinline__ void warp_bitonic_sort_128_u32(std::uint32_t (&v)[4], int lane, bool asc) {
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const bool r_asc = ((r & 1) == 0) ? asc : !asc;
#pragma unroll
        for (int size = 2; size <= 32; size <<= 1) {
            const bool dir = (size == 32) ? r_asc : (((lane & size) == 0) == r_asc);
#pragma unroll
            for (int s = size >> 1; s > 0; s >>= 1) {
                const std::uint32_t o = __shfl_xor_sync(0xffffffffu, v[r], s);
                const bool lo = (lane & s) == 0;
                v[r] = (lo == dir) ? min(v[r], o) : max(v[r], o);
            }
        }
    }
    cmp_swap_u32(v[0], v[1], asc);
    warp_bitonic_merge_32_u32(v[0], lane, asc);
    warp_bitonic_merge_32_u32(v[1], lane, asc);
    cmp_swap_u32(v[2], v[3], !asc);
    warp_bitonic_merge_32_u32(v[2], lane, !asc);
    warp_bitonic_merge_32_u32(v[3], lane, !asc);
    warp_bitonic_merge_128_u32(v, lane, asc);
}

// Ultra-fast 128-thread (4-warp) 512-element bitonic sort (zero scratch, race-free WAR+RAW barriers!).
__device__ __forceinline__ void fast_sort_512_4warp(
    std::uint32_t* buf, std::uint32_t n, int tid, int threads, int bar) {
    const int sub_bar = (threads == 128) ? bar : ((bar == 0) ? 1 : (bar + 1));
    if (tid < 128) {
        const int warp = tid >> 5;
        const int lane = tid & 31;
        std::uint32_t v[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int idx = warp * 128 + r * 32 + lane;
            v[r] = (static_cast<std::uint32_t>(idx) < n) ? buf[idx] : 0xffffffffu;
        }
        warp_bitonic_sort_128_u32(v, lane, (warp & 1) == 0);
#pragma unroll
        for (int r = 0; r < 4; ++r) buf[warp * 128 + r * 32 + lane] = v[r];
        named_barrier(sub_bar, 128);

        const int partner128 = warp ^ 1;
        const bool lo128 = (warp & 1) == 0;
        const bool asc256 = (warp < 2);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const std::uint32_t other = buf[partner128 * 128 + r * 32 + lane];
            v[r] = (lo128 == asc256) ? min(v[r], other) : max(v[r], other);
        }
        named_barrier(sub_bar, 128);  // WAR guard before overwriting buf[warp]
        warp_bitonic_merge_128_u32(v, lane, asc256);
#pragma unroll
        for (int r = 0; r < 4; ++r) buf[warp * 128 + r * 32 + lane] = v[r];
        named_barrier(sub_bar, 128);

        const int partner256 = warp ^ 2;
        const bool lo256 = (warp < 2);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const std::uint32_t other = buf[partner256 * 128 + r * 32 + lane];
            v[r] = lo256 ? min(v[r], other) : max(v[r], other);
        }
        named_barrier(sub_bar, 128);  // WAR guard before overwriting buf[warp]
#pragma unroll
        for (int r = 0; r < 4; ++r) buf[warp * 128 + r * 32 + lane] = v[r];
        named_barrier(sub_bar, 128);

#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const std::uint32_t other = buf[partner128 * 128 + r * 32 + lane];
            v[r] = lo128 ? min(v[r], other) : max(v[r], other);
        }
        named_barrier(sub_bar, 128);  // WAR guard before overwriting buf[warp]
        warp_bitonic_merge_128_u32(v, lane, true);
#pragma unroll
        for (int r = 0; r < 4; ++r) buf[warp * 128 + r * 32 + lane] = v[r];
    }
    named_barrier(bar, threads);
}

// Ultra-fast 512-thread (16-warp) 2048-element bitonic sort (zero scratch, race-free WAR+RAW barriers!).
__device__ __forceinline__ void fast_sort_2048_16warp(
    std::uint32_t* buf, std::uint32_t n, int tid, int threads, int bar) {
    const int sub_bar = (threads == 512) ? bar : ((bar == 0) ? 1 : (bar + 1));
    if (tid < 512) {
        const int warp = tid >> 5;
        const int lane = tid & 31;
        std::uint32_t v[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int idx = warp * 128 + r * 32 + lane;
            v[r] = (static_cast<std::uint32_t>(idx) < n) ? buf[idx] : 0xffffffffu;
        }
        warp_bitonic_sort_128_u32(v, lane, (warp & 1) == 0);
#pragma unroll
        for (int r = 0; r < 4; ++r) buf[warp * 128 + r * 32 + lane] = v[r];
        named_barrier(sub_bar, 512);

        for (int wsize = 2; wsize <= 16; wsize <<= 1) {
            const bool asc = (wsize == 16) ? true : ((warp & wsize) == 0);
            for (int wstride = wsize >> 1; wstride >= 1; wstride >>= 1) {
                const int partner = warp ^ wstride;
                const bool lo = (warp & wstride) == 0;
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const std::uint32_t other = buf[partner * 128 + r * 32 + lane];
                    v[r] = (lo == asc) ? min(v[r], other) : max(v[r], other);
                }
                named_barrier(sub_bar, 512);  // WAR guard before overwriting buf[warp]
                if (wstride > 1) {
#pragma unroll
                    for (int r = 0; r < 4; ++r) buf[warp * 128 + r * 32 + lane] = v[r];
                    named_barrier(sub_bar, 512);
                }
            }
            warp_bitonic_merge_128_u32(v, lane, asc);
#pragma unroll
            for (int r = 0; r < 4; ++r) buf[warp * 128 + r * 32 + lane] = v[r];
            if (wsize < 16) named_barrier(sub_bar, 512);
        }
    }
    named_barrier(bar, threads);
}

// Ascending sort of `n <= Count` uint32 values in shared memory.
// Uses zero-scratch 4-reg/thread bitonic sort for Count in {512, 2048},
// falling back to warp-32 bitonic + binary-search merges for other (Count, threads) shapes.
// Slots `[n, Count)` are padded with 0xffffffffu.
template <int Count>
__device__ void cta_sort(std::uint32_t* values, std::uint32_t* scratch, std::uint32_t n,
                         int tid, int threads, int bar) {
    static_assert((Count & (Count - 1)) == 0 && Count >= 64);
    if constexpr (Count == 512) {
        if (threads >= 128) {
            fast_sort_512_4warp(values, n, tid, threads, bar);
            return;
        }
    }
    if constexpr (Count == 2048) {
        if (threads >= 512) {
            fast_sort_2048_16warp(values, n, tid, threads, bar);
            return;
        }
    }
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int warps = threads >> 5;
    for (int run = warp; run < Count / 32; run += warps) {
        const int i = run * 32 + lane;
        std::uint32_t v = static_cast<std::uint32_t>(i) < n ? values[i] : 0xffffffffu;
#pragma unroll
        for (int size = 2; size <= 32; size *= 2) {
#pragma unroll
            for (int stride = size / 2; stride > 0; stride /= 2) {
                const std::uint32_t other = __shfl_xor_sync(0xffffffffu, v, stride);
                const bool ascending = (lane & size) == 0 || size == 32;
                const bool lower = (lane & stride) == 0;
                v = (lower == ascending) ? min(v, other) : max(v, other);
            }
        }
        values[i] = v;
    }
    named_barrier(bar, threads);
    std::uint32_t* src = values;
    std::uint32_t* dst = scratch;
    int run_shift = 5;
#pragma unroll 1
    for (int run = 32; run < Count; run *= 2, ++run_shift) {
        const int two_run_mask = (run << 1) - 1;
        for (int i = tid; i < Count; i += threads) {
            const int pair = i >> (run_shift + 1);
            const int offset = i & two_run_mask;
            const bool left = offset < run;
            const int index = left ? offset : offset - run;
            const std::uint32_t* other = src + (pair << (run_shift + 1)) + (left ? run : 0);
            const std::uint32_t x = src[i];
            int lo = 0;
            int hi = run;
            while (lo < hi) {
                const int mid = (lo + hi) >> 1;
                const bool before = left ? (other[mid] < x) : (other[mid] <= x);
                if (before) lo = mid + 1;
                else hi = mid;
            }
            dst[(pair << (run_shift + 1)) + index + lo] = x;
        }
        named_barrier(bar, threads);
        std::uint32_t* tmp = src;
        src = dst;
        dst = tmp;
    }
    if (src != values) {
        for (int i = tid; i < Count; i += threads) values[i] = src[i];
        named_barrier(bar, threads);
    }
}

// Ultra-fast, compact-SASS, 1024-thread SMEM-staged exact top-K selection over
// `total <= 16384` entries in `(stage_key, stage_pos)` with `keep < total`.
// - Adaptive 12-bit [kmin, kmax] 4096-bin histogram (clamping +inf to bin 4095)
// - Packed 1-barrier zero-atomic prefix compaction (zero s.cursor atomic contention)
// - Single-warp 64-bit bitonic tie-break for boundary bins with <= 32 items (zero barriers!)
// Writes exact `keep` entries into either `local_out` (if non-null) or `merged_out`.
template <int kThreads>
static __device__ __noinline__ std::uint32_t select_staged_smem_t(
    std::uint32_t* stage_key,
    const std::uint32_t* stage_pos,
    std::uint32_t total,
    std::uint32_t keep,
    std::uint32_t key_min,
    std::uint32_t key_max,
    std::uint32_t* histogram,       // [4096], zeroed on entry; unioned with collect_keys/ids!
    std::uint32_t* collect_keys,    // [2048], aliases histogram[0..2047]
    std::uint32_t* collect_ids,     // [2048], aliases histogram[2048..4095]
    std::uint32_t* warp_sums,       // [32]
    Scratch& scratch,
    std::uint32_t* merged_out,      // non-null when !to_local
    Entry* local_out,               // non-null when to_local
    int tid,
    std::uint32_t key_min_gt0 = 0xffffffffu,
    std::uint32_t cnt_gt0 = 0u) {
    static_assert(kThreads == 512 || kThreads == 1024);
    constexpr int kWarps = kThreads / 32;
    constexpr std::uint32_t kCollectCap = 256u;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const bool to_local = (local_out != nullptr);

    // When >= keep entries are strictly > +0.0f, ignore all <= 0.0f entries completely:
    // eliminates ReLU-zero atomic storms AND gives full 4096-bin resolution over positives!
    const bool pos_only = (cnt_gt0 >= keep) && (key_min_gt0 > 0x80000000u) && (key_min_gt0 != 0xffffffffu);
    const std::uint32_t kmin_s = pos_only ? key_min_gt0 : key_min;
    const std::uint32_t kmax_s = (key_max >= kmin_s) ? key_max : kmin_s;
    const std::uint32_t span = kmax_s - kmin_s;
    const int top = span ? (31 - __clz(span)) : 0;
    const int shift = max(0, top - 11);

    // 1. Build 4096-bin subtraction-adaptive histogram from SMEM stage_key.
    const std::uint32_t padded_total = (total + static_cast<std::uint32_t>(kThreads) - 1u) /
                                       static_cast<std::uint32_t>(kThreads) * static_cast<std::uint32_t>(kThreads);
#pragma unroll 1
    for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < padded_total; i += kThreads) {
        const std::uint32_t k = (i < total) ? stage_key[i] : 0u;
        const bool act = (i < total) && (!pos_only || k > 0x80000000u);
        const std::uint32_t b = act ? adaptive_bin_sub_4096(k, kmin_s, kmax_s, shift) : 0u;
        warp_hist_add(histogram, act, b);
    }
    __syncthreads();

    // 2. Parallel CTA scan over 4096 bins -> exact (bin1, above1, in_bin1).
    find_bin_cta_t<kThreads>(histogram, keep, tid, warp_sums, &scratch.digit, &scratch.remaining);
    __syncthreads();

    const std::uint32_t bin1 = scratch.digit;
    const std::uint32_t in_bin1 = histogram[bin1];
    __syncthreads();  // Safe to reuse histogram storage as collect_keys/collect_ids now.

    auto write_out = [&](std::uint32_t idx, std::uint32_t k, std::uint32_t pos) {
        if (idx < keep) {
            if (to_local) {
                local_out[idx] = Entry{key_score(k), pos};
            } else {
                merged_out[idx] = pos;
            }
        }
    };

    // Helper: 1-barrier packed CTA prefix scan of (cnt_a << 16 | cnt_b).
    auto cta_excl_scan_packed = [&](std::uint32_t packed, std::uint32_t& total_out) -> std::uint32_t {
        std::uint32_t winc = packed;
#pragma unroll
        for (int o = 1; o < 32; o *= 2) {
            const std::uint32_t v = __shfl_up_sync(0xffffffffu, winc, o);
            if (lane >= o) winc += v;
        }
        if (lane == 31) warp_sums[warp] = winc;
        __syncthreads();
        if (warp == 0) {
            const std::uint32_t ws = (lane < kWarps) ? warp_sums[lane] : 0u;
            std::uint32_t wscan = ws;
#pragma unroll
            for (int o = 1; o < kWarps; o *= 2) {
                const std::uint32_t v = __shfl_up_sync(0xffffffffu, wscan, o);
                if (lane >= o) wscan += v;
            }
            if (lane < kWarps) warp_sums[lane] = wscan - ws;
            if (lane == kWarps - 1) scratch.pad = wscan;
        }
        __syncthreads();
        total_out = scratch.pad;
        return warp_sums[warp] + (winc - packed);
    };

    if (in_bin1 <= kCollectCap) {
        // 3A. Count per-thread (gt, eq) with zero atomics.
        std::uint32_t my_gt = 0u;
        std::uint32_t my_eq = 0u;
#pragma unroll 1
        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < total; i += kThreads) {
            const std::uint32_t k = stage_key[i];
            if (pos_only && k <= 0x80000000u) continue;
            const std::uint32_t b = adaptive_bin_sub_4096(k, kmin_s, kmax_s, shift);
            if (b > bin1) ++my_gt;
            else if (b == bin1) ++my_eq;
        }
        std::uint32_t tot_packed = 0u;
        const std::uint32_t excl_packed = cta_excl_scan_packed((my_gt << 16) | my_eq, tot_packed);
        std::uint32_t dst_gt = excl_packed >> 16;
        std::uint32_t dst_eq = excl_packed & 0xffffu;
        const std::uint32_t above1 = tot_packed >> 16;
        const std::uint32_t collected = tot_packed & 0xffffu;

        // 3B. Scatter gt directly to output and eq to collect_keys/ids with ZERO atomics!
#pragma unroll 1
        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < total; i += kThreads) {
            const std::uint32_t k = stage_key[i];
            if (pos_only && k <= 0x80000000u) continue;
            const std::uint32_t b = adaptive_bin_sub_4096(k, kmin_s, kmax_s, shift);
            if (b > bin1) {
                write_out(dst_gt++, k, stage_pos[i]);
            } else if (b == bin1) {
                if (dst_eq < kCollectCap) {
                    collect_keys[dst_eq] = k;
                    collect_ids[dst_eq] = stage_pos[i];
                }
                ++dst_eq;
            }
        }
        __syncthreads();

        const std::uint32_t rem = (above1 < keep) ? (keep - above1) : 0u;
        if (rem == 0u || collected == 0u) {
            return min(above1, keep);
        }
        if (collected <= rem) {
#pragma unroll 1
            for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < collected; i += kThreads) {
                write_out(above1 + i, collect_keys[i], collect_ids[i]);
            }
            __syncthreads();
            return min(above1 + collected, keep);
        }
        if (collected <= 32u) {
            if (warp == 0) {
                std::uint64_t pack = 0ull;
                if (static_cast<std::uint32_t>(lane) < collected) {
                    pack = (static_cast<std::uint64_t>(collect_keys[lane]) << 32) |
                           static_cast<std::uint64_t>(~collect_ids[lane]);
                }
                pack = warp_bitonic_desc_u64(pack, lane);
                if (static_cast<std::uint32_t>(lane) < rem) {
                    const std::uint32_t k = static_cast<std::uint32_t>(pack >> 32);
                    const std::uint32_t pos = ~static_cast<std::uint32_t>(pack);
                    write_out(above1 + static_cast<std::uint32_t>(lane), k, pos);
                }
            }
            __syncthreads();
            return keep;
        }
        // Fast multi-warp CTA descending bitonic sort using disjoint SMEM slice collect_keys[512..1023].
        const std::uint32_t n_pow2 = (collected <= 64u) ? 64u : ((collected <= 128u) ? 128u : 256u);
        auto* buf64 = reinterpret_cast<std::uint64_t*>(
            (reinterpret_cast<std::uintptr_t>(collect_keys + 512) + 7u) & ~static_cast<std::uintptr_t>(7u));
        if (static_cast<std::uint32_t>(tid) < n_pow2) {
            buf64[tid] = (static_cast<std::uint32_t>(tid) < collected)
                             ? ((static_cast<std::uint64_t>(collect_keys[tid]) << 32) |
                                static_cast<std::uint64_t>(~collect_ids[tid]))
                             : 0ull;
        }
        __syncthreads();
        cta_bitonic_desc_u64(buf64, n_pow2, tid);
        if (static_cast<std::uint32_t>(tid) < rem) {
            const std::uint64_t pack = buf64[tid];
            const std::uint32_t k = static_cast<std::uint32_t>(pack >> 32);
            const std::uint32_t pos = ~static_cast<std::uint32_t>(pack);
            write_out(above1 + static_cast<std::uint32_t>(tid), k, pos);
        }
        __syncthreads();
        return keep;
    }

    // Extreme heavy-tie boundary bin (in_bin1 > 2048, e.g. heavy_zero / all_zeros):
    // Emit gt via zero-atomic scan, zero out non-bin1 entries in SMEM stage_key,
    // and track exact (eq_kmin, eq_kmax, eq_pmin, eq_pmax) in registers!
    std::uint32_t my_gt = 0u;
#pragma unroll 1
    for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < total; i += kThreads) {
        const std::uint32_t k = stage_key[i];
        if (pos_only && k <= 0x80000000u) continue;
        if (adaptive_bin_sub_4096(k, kmin_s, kmax_s, shift) > bin1) ++my_gt;
    }
    std::uint32_t above1 = 0u;
    std::uint32_t dst_gt = cta_excl_scan_packed(my_gt, above1);
    std::uint32_t eq_kmin = 0xffffffffu;
    std::uint32_t eq_kmax = 0u;
    std::uint32_t eq_pmin = 0xffffffffu;
    std::uint32_t eq_pmax = 0u;
#pragma unroll 1
    for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < total; i += kThreads) {
        const std::uint32_t k = stage_key[i];
        if (pos_only && k <= 0x80000000u) {
            stage_key[i] = 0u;
            continue;
        }
        const std::uint32_t b = adaptive_bin_sub_4096(k, kmin_s, kmax_s, shift);
        if (b > bin1) {
            write_out(dst_gt++, k, stage_pos[i]);
            stage_key[i] = 0u;
        } else if (b < bin1) {
            stage_key[i] = 0u;
        } else {
            eq_kmin = min(eq_kmin, k);
            eq_kmax = max(eq_kmax, k);
            const std::uint32_t p = stage_pos[i];
            eq_pmin = min(eq_pmin, p);
            eq_pmax = max(eq_pmax, p);
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        eq_kmin = min(eq_kmin, __shfl_xor_sync(0xffffffffu, eq_kmin, o));
        eq_kmax = max(eq_kmax, __shfl_xor_sync(0xffffffffu, eq_kmax, o));
        eq_pmin = min(eq_pmin, __shfl_xor_sync(0xffffffffu, eq_pmin, o));
        eq_pmax = max(eq_pmax, __shfl_xor_sync(0xffffffffu, eq_pmax, o));
    }
    if (tid == 0) {
        scratch.key_min = 0xffffffffu;
        scratch.key_max = 0u;
        scratch.remaining = 0xffffffffu;
        scratch.equal_count = 0u;
    }
    __syncthreads();
    if (lane == 0) {
        atomicMin(&scratch.key_min, eq_kmin);
        atomicMax(&scratch.key_max, eq_kmax);
        atomicMin(&scratch.remaining, eq_pmin);
        atomicMax(&scratch.equal_count, eq_pmax);
    }
    __syncthreads();

    std::uint32_t rem = (above1 < keep) ? (keep - above1) : 0u;
    if (rem == 0u) return min(above1, keep);

    std::uint32_t eq_lo_k = scratch.key_min;
    std::uint32_t eq_hi_k = scratch.key_max;
    std::uint32_t pmin = scratch.remaining;
    std::uint32_t pmax = scratch.equal_count;

    // Fast 1-2 pass 4096-bin adaptive zoom when bin1 had >256 items with distinct keys
    // (ReLU-sparse / heavy-tailed FP32 scores). Refines 24+ additional bits (>32 bits total!),
    // eliminating the 5-8 pass radix_threshold_from_pass fallback!
    for (int zoom = 0; zoom < 2 && eq_lo_k < eq_hi_k && rem > 0u; ++zoom) {
        const std::uint32_t zspan = eq_hi_k - eq_lo_k;
        const int ztop = zspan ? (31 - __clz(zspan)) : 0;
        const int zshift = max(0, ztop - 11);
        for (int i = tid; i < 4096; i += kThreads) histogram[i] = 0u;
        __syncthreads();
#pragma unroll 1
        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < padded_total; i += kThreads) {
            const std::uint32_t k = (i < total) ? stage_key[i] : 0u;
            const bool act = (i < total) && (k != 0u);
            const std::uint32_t b = act ? adaptive_bin_sub_4096(k, eq_lo_k, eq_hi_k, zshift) : 0u;
            warp_hist_add(histogram, act, b);
        }
        __syncthreads();
        find_bin_cta_t<kThreads>(histogram, rem, tid, warp_sums, &scratch.digit, &scratch.remaining);
        __syncthreads();
        const std::uint32_t zbin = scratch.digit;
        const std::uint32_t z_in_bin = histogram[zbin];
        __syncthreads();

        if (z_in_bin <= kCollectCap) {
            std::uint32_t my_zgt = 0u;
            std::uint32_t my_zeq = 0u;
#pragma unroll 1
            for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < total; i += kThreads) {
                const std::uint32_t k = stage_key[i];
                if (k == 0u) continue;
                const std::uint32_t b = adaptive_bin_sub_4096(k, eq_lo_k, eq_hi_k, zshift);
                if (b > zbin) ++my_zgt;
                else if (b == zbin) ++my_zeq;
            }
            std::uint32_t ztot = 0u;
            const std::uint32_t zexcl = cta_excl_scan_packed((my_zgt << 16) | my_zeq, ztot);
            std::uint32_t zdst_gt = above1 + (zexcl >> 16);
            std::uint32_t zdst_eq = zexcl & 0xffffu;
            const std::uint32_t z_above = ztot >> 16;
            const std::uint32_t z_coll = ztot & 0xffffu;
#pragma unroll 1
            for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < total; i += kThreads) {
                const std::uint32_t k = stage_key[i];
                if (k == 0u) continue;
                const std::uint32_t b = adaptive_bin_sub_4096(k, eq_lo_k, eq_hi_k, zshift);
                if (b > zbin) {
                    write_out(zdst_gt++, k, stage_pos[i]);
                } else if (b == zbin) {
                    if (zdst_eq < kCollectCap) {
                        collect_keys[zdst_eq] = k;
                        collect_ids[zdst_eq] = stage_pos[i];
                    }
                    ++zdst_eq;
                }
            }
            __syncthreads();
            const std::uint32_t zrem = (z_above < rem) ? (rem - z_above) : 0u;
            const std::uint32_t base_out = above1 + z_above;
            if (zrem == 0u || z_coll == 0u) return min(base_out, keep);
            if (z_coll <= zrem) {
#pragma unroll 1
                for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < z_coll; i += kThreads) {
                    write_out(base_out + i, collect_keys[i], collect_ids[i]);
                }
                __syncthreads();
                return min(base_out + z_coll, keep);
            }
            if (z_coll <= 32u) {
                if (warp == 0) {
                    std::uint64_t pack = 0ull;
                    if (static_cast<std::uint32_t>(lane) < z_coll) {
                        pack = (static_cast<std::uint64_t>(collect_keys[lane]) << 32) |
                               static_cast<std::uint64_t>(~collect_ids[lane]);
                    }
                    pack = warp_bitonic_desc_u64(pack, lane);
                    if (static_cast<std::uint32_t>(lane) < zrem) {
                        write_out(base_out + static_cast<std::uint32_t>(lane),
                                  static_cast<std::uint32_t>(pack >> 32),
                                  ~static_cast<std::uint32_t>(pack));
                    }
                }
                __syncthreads();
                return keep;
            }
            const std::uint32_t n_pow2 = (z_coll <= 64u) ? 64u : ((z_coll <= 128u) ? 128u : 256u);
            auto* buf64 = reinterpret_cast<std::uint64_t*>(
                (reinterpret_cast<std::uintptr_t>(collect_keys + 512) + 7u) & ~static_cast<std::uintptr_t>(7u));
            if (static_cast<std::uint32_t>(tid) < n_pow2) {
                buf64[tid] = (static_cast<std::uint32_t>(tid) < z_coll)
                                 ? ((static_cast<std::uint64_t>(collect_keys[tid]) << 32) |
                                    static_cast<std::uint64_t>(~collect_ids[tid]))
                                 : 0ull;
            }
            __syncthreads();
            cta_bitonic_desc_u64(buf64, n_pow2, tid);
            if (static_cast<std::uint32_t>(tid) < zrem) {
                const std::uint64_t pack = buf64[tid];
                write_out(base_out + static_cast<std::uint32_t>(tid),
                          static_cast<std::uint32_t>(pack >> 32),
                          ~static_cast<std::uint32_t>(pack));
            }
            __syncthreads();
            return keep;
        }

        std::uint32_t my_zgt = 0u;
#pragma unroll 1
        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < total; i += kThreads) {
            const std::uint32_t k = stage_key[i];
            if (k != 0u && adaptive_bin_sub_4096(k, eq_lo_k, eq_hi_k, zshift) > zbin) ++my_zgt;
        }
        std::uint32_t z_above = 0u;
        std::uint32_t zdst_gt = above1 + cta_excl_scan_packed(my_zgt, z_above);
        std::uint32_t nkmin = 0xffffffffu, nkmax = 0u, npmin = 0xffffffffu, npmax = 0u;
#pragma unroll 1
        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < total; i += kThreads) {
            const std::uint32_t k = stage_key[i];
            if (k == 0u) continue;
            const std::uint32_t b = adaptive_bin_sub_4096(k, eq_lo_k, eq_hi_k, zshift);
            if (b > zbin) {
                write_out(zdst_gt++, k, stage_pos[i]);
                stage_key[i] = 0u;
            } else if (b < zbin) {
                stage_key[i] = 0u;
            } else {
                nkmin = min(nkmin, k);
                nkmax = max(nkmax, k);
                const std::uint32_t p = stage_pos[i];
                npmin = min(npmin, p);
                npmax = max(npmax, p);
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            nkmin = min(nkmin, __shfl_xor_sync(0xffffffffu, nkmin, o));
            nkmax = max(nkmax, __shfl_xor_sync(0xffffffffu, nkmax, o));
            npmin = min(npmin, __shfl_xor_sync(0xffffffffu, npmin, o));
            npmax = max(npmax, __shfl_xor_sync(0xffffffffu, npmax, o));
        }
        if (tid == 0) {
            scratch.key_min = 0xffffffffu;
            scratch.key_max = 0u;
            scratch.remaining = 0xffffffffu;
            scratch.equal_count = 0u;
        }
        __syncthreads();
        if (lane == 0) {
            atomicMin(&scratch.key_min, nkmin);
            atomicMax(&scratch.key_max, nkmax);
            atomicMin(&scratch.remaining, npmin);
            atomicMax(&scratch.equal_count, npmax);
        }
        __syncthreads();
        above1 += z_above;
        rem = (above1 < keep) ? (keep - above1) : 0u;
        if (rem == 0u) return min(above1, keep);
        eq_lo_k = scratch.key_min;
        eq_hi_k = scratch.key_max;
        pmin = scratch.remaining;
        pmax = scratch.equal_count;
    }

    // Fast 1-pass 4096-bin position tie-breaker when ALL items in bin1 have identical score
    // (heavy ReLU zeros / equal ties): 1 histogram + 1 bitonic sort instead of 8 radix passes!
    if (eq_lo_k == eq_hi_k) {
        const std::uint32_t pspan = (pmax > pmin) ? (pmax - pmin) : 0u;
        const int ptop = pspan ? (31 - __clz(pspan)) : 0;
        const int pshift = max(0, ptop - 11);
        for (int i = tid; i < 4096; i += kThreads) histogram[i] = 0u;
        __syncthreads();
#pragma unroll 1
        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < padded_total; i += kThreads) {
            const bool act = (i < total) && (stage_key[i] != 0u);
            const std::uint32_t pb = act ? ((pmax - stage_pos[i]) >> pshift) : 0u;
            warp_hist_add(histogram, act, pb);
        }
        __syncthreads();
        find_bin_cta_t<kThreads>(histogram, rem, tid, warp_sums, &scratch.digit, &scratch.remaining);
        __syncthreads();
        const std::uint32_t pbin1 = scratch.digit;
        const std::uint32_t p_in_bin1 = histogram[pbin1];
        __syncthreads();

        if (p_in_bin1 <= 256u) {
            std::uint32_t my_pgt = 0u;
            std::uint32_t my_peq = 0u;
#pragma unroll 1
            for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < total; i += kThreads) {
                if (stage_key[i] != 0u) {
                    const std::uint32_t pb = (pmax - stage_pos[i]) >> pshift;
                    if (pb > pbin1) ++my_pgt;
                    else if (pb == pbin1) ++my_peq;
                }
            }
            std::uint32_t ptot = 0u;
            const std::uint32_t pexcl = cta_excl_scan_packed((my_pgt << 16) | my_peq, ptot);
            std::uint32_t pdst_gt = above1 + (pexcl >> 16);
            std::uint32_t pdst_eq = pexcl & 0xffffu;
            const std::uint32_t p_above1 = ptot >> 16;
            const std::uint32_t p_coll = ptot & 0xffffu;
#pragma unroll 1
            for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < total; i += kThreads) {
                if (stage_key[i] != 0u) {
                    const std::uint32_t pos = stage_pos[i];
                    const std::uint32_t pb = (pmax - pos) >> pshift;
                    if (pb > pbin1) {
                        write_out(pdst_gt++, eq_lo_k, pos);
                    } else if (pb == pbin1) {
                        collect_ids[pdst_eq++] = pos;
                    }
                }
            }
            __syncthreads();
            const std::uint32_t prem = (p_above1 < rem) ? (rem - p_above1) : 0u;
            if (prem == 0u || p_coll == 0u) return min(above1 + p_above1, keep);
            if (p_coll <= prem) {
#pragma unroll 1
                for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < p_coll; i += kThreads) {
                    write_out(above1 + p_above1 + i, eq_lo_k, collect_ids[i]);
                }
                __syncthreads();
                return min(above1 + p_above1 + p_coll, keep);
            }
            if (p_coll <= 32u) {
                if (warp == 0) {
                    std::uint64_t pack = 0ull;
                    if (static_cast<std::uint32_t>(lane) < p_coll) {
                        pack = static_cast<std::uint64_t>(~collect_ids[lane]) | (1ull << 32);
                    }
                    pack = warp_bitonic_desc_u64(pack, lane);
                    if (static_cast<std::uint32_t>(lane) < prem) {
                        write_out(above1 + p_above1 + static_cast<std::uint32_t>(lane), eq_lo_k, ~static_cast<std::uint32_t>(pack));
                    }
                }
                __syncthreads();
                return keep;
            }
            const std::uint32_t n_pow2 = (p_coll <= 64u) ? 64u : ((p_coll <= 128u) ? 128u : 256u);
            auto* buf64 = reinterpret_cast<std::uint64_t*>(
                (reinterpret_cast<std::uintptr_t>(collect_keys + 512) + 7u) & ~static_cast<std::uintptr_t>(7u));
            if (static_cast<std::uint32_t>(tid) < n_pow2) {
                buf64[tid] = (static_cast<std::uint32_t>(tid) < p_coll)
                                 ? (static_cast<std::uint64_t>(~collect_ids[tid]) | (1ull << 32))
                                 : 0ull;
            }
            __syncthreads();
            cta_bitonic_desc_u64(buf64, n_pow2, tid);
            if (static_cast<std::uint32_t>(tid) < prem) {
                write_out(above1 + p_above1 + static_cast<std::uint32_t>(tid), eq_lo_k, ~static_cast<std::uint32_t>(buf64[tid]));
            }
            __syncthreads();
            return keep;
        }
    }

    const std::uint32_t diff_b = eq_lo_k ^ eq_hi_k;
    int start_pass = 0;
    std::uint32_t init_mask = 0u;
    if (diff_b == 0u) {
        start_pass = 4;
        init_mask = 0xffffffffu;
    } else if ((diff_b & 0xffffff00u) == 0u) {
        start_pass = 3;
        init_mask = 0xffffff00u;
    } else if ((diff_b & 0xffff0000u) == 0u) {
        start_pass = 2;
        init_mask = 0xffff0000u;
    } else if ((diff_b & 0xff000000u) == 0u) {
        start_pass = 1;
        init_mask = 0xff000000u;
    }
    const std::uint32_t init_prefix = eq_lo_k & init_mask;

    auto sk_at = [&](std::uint32_t idx) { return stage_key[idx]; };
    auto sp_at = [&](std::uint32_t idx) { return stage_pos[idx]; };
    const Threshold th = radix_threshold_from_pass(
        total, rem, sk_at, sp_at, start_pass, init_prefix, init_mask, scratch, tid, kThreads, 0);
    __syncthreads();
    std::uint32_t my_w = 0u;
#pragma unroll 1
    for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < total; i += kThreads) {
        const std::uint32_t k = stage_key[i];
        if (k != 0u && kept(k, stage_pos[i], th)) ++my_w;
    }
    std::uint32_t tot_w = 0u;
    std::uint32_t dst_w = above1 + cta_excl_scan_packed(my_w, tot_w);
#pragma unroll 1
    for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < total; i += kThreads) {
        const std::uint32_t k = stage_key[i];
        if (k != 0u && kept(k, stage_pos[i], th)) write_out(dst_w++, k, stage_pos[i]);
    }
    __syncthreads();
    return min(above1 + tot_w, keep);
}

// Register-resident exact top-K selector for total <= kThreads * kPerThread (e.g. 4096).
// Zero SMEM staging of keys/positions! Uses adaptive 4096-bin histogram + positive-key
// filtering + warp-convergent atomics + zero-atomic CTA prefix scatter + single-warp bitonic.
template <int kThreads, int kPerThread>
__device__ __forceinline__ std::uint32_t select_register_topk_t(
    std::uint32_t (&rkey)[kPerThread],
    const std::uint32_t (&rpos)[kPerThread],
    std::uint32_t keep,
    std::uint32_t key_min,
    std::uint32_t key_max,
    std::uint32_t key_min_gt0,
    std::uint32_t cnt_gt0,
    std::uint32_t* histogram,       // [4096], zeroed on entry; unioned with collect_keys/ids!
    std::uint32_t* collect_keys,    // [2048], aliases histogram[0..2047]
    std::uint32_t* collect_ids,     // [2048], aliases histogram[2048..4095]
    std::uint32_t* warp_sums,       // [32]
    Scratch& scratch,
    std::uint32_t* merged_out,      // non-null when !to_local
    Entry* local_out,               // non-null when to_local
    int tid) {
    static_assert(kThreads == 512 || kThreads == 1024);
    constexpr int kWarps = kThreads / 32;
    constexpr std::uint32_t kCollectCap = 256u;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const bool to_local = (local_out != nullptr);

    const bool pos_only = (cnt_gt0 >= keep) && (key_min_gt0 > 0x80000000u) && (key_min_gt0 != 0xffffffffu);
    const std::uint32_t kmin_s = pos_only ? key_min_gt0 : key_min;
    const std::uint32_t kmax_s = (key_max >= kmin_s) ? key_max : kmin_s;
    const std::uint32_t span = kmax_s - kmin_s;
    const int top = span ? (31 - __clz(span)) : 0;
    const int shift = max(0, top - 11);

    std::uint32_t rbin[kPerThread];
#pragma unroll
    for (int j = 0; j < kPerThread; ++j) {
        const std::uint32_t k = rkey[j];
        const bool act = (k != 0u) && (!pos_only || k > 0x80000000u);
        rbin[j] = act ? adaptive_bin_sub_4096(k, kmin_s, kmax_s, shift) : 0xffffffffu;
        warp_hist_add(histogram, act, act ? rbin[j] : 0u);
    }
    __syncthreads();

    find_bin_cta_t<kThreads>(histogram, keep, tid, warp_sums, &scratch.digit, &scratch.remaining);
    __syncthreads();

    const std::uint32_t bin1 = scratch.digit;
    const std::uint32_t in_bin1 = histogram[bin1];
    __syncthreads();

    auto write_out = [&](std::uint32_t idx, std::uint32_t k, std::uint32_t pos) {
        if (idx < keep) {
            if (to_local) {
                local_out[idx] = Entry{key_score(k), pos};
            } else {
                merged_out[idx] = pos;
            }
        }
    };

    auto cta_excl_scan_packed = [&](std::uint32_t packed, std::uint32_t& total_out) -> std::uint32_t {
        std::uint32_t winc = packed;
#pragma unroll
        for (int o = 1; o < 32; o *= 2) {
            const std::uint32_t v = __shfl_up_sync(0xffffffffu, winc, o);
            if (lane >= o) winc += v;
        }
        if (lane == 31) warp_sums[warp] = winc;
        __syncthreads();
        if (warp == 0) {
            const std::uint32_t ws = (lane < kWarps) ? warp_sums[lane] : 0u;
            std::uint32_t wscan = ws;
#pragma unroll
            for (int o = 1; o < kWarps; o *= 2) {
                const std::uint32_t v = __shfl_up_sync(0xffffffffu, wscan, o);
                if (lane >= o) wscan += v;
            }
            if (lane < kWarps) warp_sums[lane] = wscan - ws;
            if (lane == kWarps - 1) scratch.pad = wscan;
        }
        __syncthreads();
        total_out = scratch.pad;
        return warp_sums[warp] + (winc - packed);
    };

    if (in_bin1 <= kCollectCap) {
        std::uint32_t my_gt = 0u;
        std::uint32_t my_eq = 0u;
#pragma unroll
        for (int j = 0; j < kPerThread; ++j) {
            const std::uint32_t b = rbin[j];
            if (b != 0xffffffffu) {
                if (b > bin1) ++my_gt;
                else if (b == bin1) ++my_eq;
            }
        }
        std::uint32_t tot_packed = 0u;
        const std::uint32_t excl_packed = cta_excl_scan_packed((my_gt << 16) | my_eq, tot_packed);
        std::uint32_t dst_gt = excl_packed >> 16;
        std::uint32_t dst_eq = excl_packed & 0xffffu;
        const std::uint32_t above1 = tot_packed >> 16;
        const std::uint32_t collected = tot_packed & 0xffffu;

#pragma unroll
        for (int j = 0; j < kPerThread; ++j) {
            const std::uint32_t b = rbin[j];
            if (b != 0xffffffffu) {
                if (b > bin1) {
                    write_out(dst_gt++, rkey[j], rpos[j]);
                } else if (b == bin1) {
                    if (dst_eq < kCollectCap) {
                        collect_keys[dst_eq] = rkey[j];
                        collect_ids[dst_eq] = rpos[j];
                    }
                    ++dst_eq;
                }
            }
        }
        __syncthreads();

        const std::uint32_t rem = (above1 < keep) ? (keep - above1) : 0u;
        if (rem == 0u || collected == 0u) return min(above1, keep);
        if (collected <= rem) {
#pragma unroll 1
            for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < collected; i += kThreads) {
                write_out(above1 + i, collect_keys[i], collect_ids[i]);
            }
            __syncthreads();
            return min(above1 + collected, keep);
        }
        if (collected <= 32u) {
            if (warp == 0) {
                std::uint64_t pack = 0ull;
                if (static_cast<std::uint32_t>(lane) < collected) {
                    pack = (static_cast<std::uint64_t>(collect_keys[lane]) << 32) |
                           static_cast<std::uint64_t>(~collect_ids[lane]);
                }
                pack = warp_bitonic_desc_u64(pack, lane);
                if (static_cast<std::uint32_t>(lane) < rem) {
                    const std::uint32_t k = static_cast<std::uint32_t>(pack >> 32);
                    const std::uint32_t pos = ~static_cast<std::uint32_t>(pack);
                    write_out(above1 + static_cast<std::uint32_t>(lane), k, pos);
                }
            }
            __syncthreads();
            return keep;
        }
        const std::uint32_t n_pow2 = (collected <= 64u) ? 64u : ((collected <= 128u) ? 128u : 256u);
        auto* buf64 = reinterpret_cast<std::uint64_t*>(
            (reinterpret_cast<std::uintptr_t>(collect_keys + 512) + 7u) & ~static_cast<std::uintptr_t>(7u));
        if (static_cast<std::uint32_t>(tid) < n_pow2) {
            buf64[tid] = (static_cast<std::uint32_t>(tid) < collected)
                             ? ((static_cast<std::uint64_t>(collect_keys[tid]) << 32) |
                                static_cast<std::uint64_t>(~collect_ids[tid]))
                             : 0ull;
        }
        __syncthreads();
        cta_bitonic_desc_u64(buf64, n_pow2, tid);
        if (static_cast<std::uint32_t>(tid) < rem) {
            const std::uint64_t pack = buf64[tid];
            const std::uint32_t k = static_cast<std::uint32_t>(pack >> 32);
            const std::uint32_t pos = ~static_cast<std::uint32_t>(pack);
            write_out(above1 + static_cast<std::uint32_t>(tid), k, pos);
        }
        __syncthreads();
        return keep;
    }

    // Extreme heavy-tie boundary bin (in_bin1 > 2048): emit gt, zero non-bin1 in registers,
    // and use fast 1-pass 4096-bin position tie-breaker when all remaining keys are identical!
    std::uint32_t my_gt = 0u;
#pragma unroll
    for (int j = 0; j < kPerThread; ++j) {
        if (rbin[j] != 0xffffffffu && rbin[j] > bin1) ++my_gt;
    }
    std::uint32_t above1 = 0u;
    std::uint32_t dst_gt = cta_excl_scan_packed(my_gt, above1);
    std::uint32_t eq_kmin = 0xffffffffu;
    std::uint32_t eq_kmax = 0u;
    std::uint32_t eq_pmin = 0xffffffffu;
    std::uint32_t eq_pmax = 0u;
#pragma unroll
    for (int j = 0; j < kPerThread; ++j) {
        const std::uint32_t b = rbin[j];
        if (b != 0xffffffffu && b > bin1) {
            write_out(dst_gt++, rkey[j], rpos[j]);
            rkey[j] = 0u;
        } else if (b != bin1) {
            rkey[j] = 0u;
        } else {
            eq_kmin = min(eq_kmin, rkey[j]);
            eq_kmax = max(eq_kmax, rkey[j]);
            eq_pmin = min(eq_pmin, rpos[j]);
            eq_pmax = max(eq_pmax, rpos[j]);
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        eq_kmin = min(eq_kmin, __shfl_xor_sync(0xffffffffu, eq_kmin, o));
        eq_kmax = max(eq_kmax, __shfl_xor_sync(0xffffffffu, eq_kmax, o));
        eq_pmin = min(eq_pmin, __shfl_xor_sync(0xffffffffu, eq_pmin, o));
        eq_pmax = max(eq_pmax, __shfl_xor_sync(0xffffffffu, eq_pmax, o));
    }
    if (tid == 0) {
        scratch.key_min = 0xffffffffu;
        scratch.key_max = 0u;
        scratch.remaining = 0xffffffffu;
        scratch.equal_count = 0u;
    }
    __syncthreads();
    if (lane == 0) {
        atomicMin(&scratch.key_min, eq_kmin);
        atomicMax(&scratch.key_max, eq_kmax);
        atomicMin(&scratch.remaining, eq_pmin);
        atomicMax(&scratch.equal_count, eq_pmax);
    }
    __syncthreads();

    std::uint32_t rem = (above1 < keep) ? (keep - above1) : 0u;
    if (rem == 0u) return min(above1, keep);

    std::uint32_t eq_lo_k = scratch.key_min;
    std::uint32_t eq_hi_k = scratch.key_max;
    std::uint32_t pmin = scratch.remaining;
    std::uint32_t pmax = scratch.equal_count;

    for (int zoom = 0; zoom < 2 && eq_lo_k < eq_hi_k && rem > 0u; ++zoom) {
        const std::uint32_t zspan = eq_hi_k - eq_lo_k;
        const int ztop = zspan ? (31 - __clz(zspan)) : 0;
        const int zshift = max(0, ztop - 11);
        for (int i = tid; i < 4096; i += kThreads) histogram[i] = 0u;
        __syncthreads();
#pragma unroll
        for (int j = 0; j < kPerThread; ++j) {
            const std::uint32_t k = rkey[j];
            const bool act = (k != 0u);
            rbin[j] = act ? adaptive_bin_sub_4096(k, eq_lo_k, eq_hi_k, zshift) : 0xffffffffu;
            warp_hist_add(histogram, act, act ? rbin[j] : 0u);
        }
        __syncthreads();
        find_bin_cta_t<kThreads>(histogram, rem, tid, warp_sums, &scratch.digit, &scratch.remaining);
        __syncthreads();
        const std::uint32_t zbin = scratch.digit;
        const std::uint32_t z_in_bin = histogram[zbin];
        __syncthreads();

        if (z_in_bin <= kCollectCap) {
            std::uint32_t my_zgt = 0u;
            std::uint32_t my_zeq = 0u;
#pragma unroll
            for (int j = 0; j < kPerThread; ++j) {
                const std::uint32_t b = rbin[j];
                if (b != 0xffffffffu) {
                    if (b > zbin) ++my_zgt;
                    else if (b == zbin) ++my_zeq;
                }
            }
            std::uint32_t ztot = 0u;
            const std::uint32_t zexcl = cta_excl_scan_packed((my_zgt << 16) | my_zeq, ztot);
            std::uint32_t zdst_gt = above1 + (zexcl >> 16);
            std::uint32_t zdst_eq = zexcl & 0xffffu;
            const std::uint32_t z_above = ztot >> 16;
            const std::uint32_t z_coll = ztot & 0xffffu;
#pragma unroll
            for (int j = 0; j < kPerThread; ++j) {
                const std::uint32_t b = rbin[j];
                if (b != 0xffffffffu) {
                    if (b > zbin) {
                        write_out(zdst_gt++, rkey[j], rpos[j]);
                    } else if (b == zbin) {
                        if (zdst_eq < kCollectCap) {
                            collect_keys[zdst_eq] = rkey[j];
                            collect_ids[zdst_eq] = rpos[j];
                        }
                        ++zdst_eq;
                    }
                }
            }
            __syncthreads();
            const std::uint32_t zrem = (z_above < rem) ? (rem - z_above) : 0u;
            const std::uint32_t base_out = above1 + z_above;
            if (zrem == 0u || z_coll == 0u) return min(base_out, keep);
            if (z_coll <= zrem) {
#pragma unroll 1
                for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < z_coll; i += kThreads) {
                    write_out(base_out + i, collect_keys[i], collect_ids[i]);
                }
                __syncthreads();
                return min(base_out + z_coll, keep);
            }
            if (z_coll <= 32u) {
                if (warp == 0) {
                    std::uint64_t pack = 0ull;
                    if (static_cast<std::uint32_t>(lane) < z_coll) {
                        pack = (static_cast<std::uint64_t>(collect_keys[lane]) << 32) |
                               static_cast<std::uint64_t>(~collect_ids[lane]);
                    }
                    pack = warp_bitonic_desc_u64(pack, lane);
                    if (static_cast<std::uint32_t>(lane) < zrem) {
                        write_out(base_out + static_cast<std::uint32_t>(lane),
                                  static_cast<std::uint32_t>(pack >> 32),
                                  ~static_cast<std::uint32_t>(pack));
                    }
                }
                __syncthreads();
                return keep;
            }
            const std::uint32_t n_pow2 = (z_coll <= 64u) ? 64u : ((z_coll <= 128u) ? 128u : 256u);
            auto* buf64 = reinterpret_cast<std::uint64_t*>(
                (reinterpret_cast<std::uintptr_t>(collect_keys + 512) + 7u) & ~static_cast<std::uintptr_t>(7u));
            if (static_cast<std::uint32_t>(tid) < n_pow2) {
                buf64[tid] = (static_cast<std::uint32_t>(tid) < z_coll)
                                 ? ((static_cast<std::uint64_t>(collect_keys[tid]) << 32) |
                                    static_cast<std::uint64_t>(~collect_ids[tid]))
                                 : 0ull;
            }
            __syncthreads();
            cta_bitonic_desc_u64(buf64, n_pow2, tid);
            if (static_cast<std::uint32_t>(tid) < zrem) {
                const std::uint64_t pack = buf64[tid];
                write_out(base_out + static_cast<std::uint32_t>(tid),
                          static_cast<std::uint32_t>(pack >> 32),
                          ~static_cast<std::uint32_t>(pack));
            }
            __syncthreads();
            return keep;
        }

        std::uint32_t my_zgt = 0u;
#pragma unroll
        for (int j = 0; j < kPerThread; ++j) {
            if (rbin[j] != 0xffffffffu && rbin[j] > zbin) ++my_zgt;
        }
        std::uint32_t z_above = 0u;
        std::uint32_t zdst_gt = above1 + cta_excl_scan_packed(my_zgt, z_above);
        std::uint32_t nkmin = 0xffffffffu, nkmax = 0u, npmin = 0xffffffffu, npmax = 0u;
#pragma unroll
        for (int j = 0; j < kPerThread; ++j) {
            const std::uint32_t b = rbin[j];
            if (b != 0xffffffffu && b > zbin) {
                write_out(zdst_gt++, rkey[j], rpos[j]);
                rkey[j] = 0u;
            } else if (b != zbin) {
                rkey[j] = 0u;
            } else {
                nkmin = min(nkmin, rkey[j]);
                nkmax = max(nkmax, rkey[j]);
                npmin = min(npmin, rpos[j]);
                npmax = max(npmax, rpos[j]);
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            nkmin = min(nkmin, __shfl_xor_sync(0xffffffffu, nkmin, o));
            nkmax = max(nkmax, __shfl_xor_sync(0xffffffffu, nkmax, o));
            npmin = min(npmin, __shfl_xor_sync(0xffffffffu, npmin, o));
            npmax = max(npmax, __shfl_xor_sync(0xffffffffu, npmax, o));
        }
        if (tid == 0) {
            scratch.key_min = 0xffffffffu;
            scratch.key_max = 0u;
            scratch.remaining = 0xffffffffu;
            scratch.equal_count = 0u;
        }
        __syncthreads();
        if (lane == 0) {
            atomicMin(&scratch.key_min, nkmin);
            atomicMax(&scratch.key_max, nkmax);
            atomicMin(&scratch.remaining, npmin);
            atomicMax(&scratch.equal_count, npmax);
        }
        __syncthreads();
        above1 += z_above;
        rem = (above1 < keep) ? (keep - above1) : 0u;
        if (rem == 0u) return min(above1, keep);
        eq_lo_k = scratch.key_min;
        eq_hi_k = scratch.key_max;
        pmin = scratch.remaining;
        pmax = scratch.equal_count;
    }

    if (eq_lo_k == eq_hi_k) {
        const std::uint32_t pspan = (pmax > pmin) ? (pmax - pmin) : 0u;
        const int ptop = pspan ? (31 - __clz(pspan)) : 0;
        const int pshift = max(0, ptop - 11);
        for (int i = tid; i < 4096; i += kThreads) histogram[i] = 0u;
        __syncthreads();
#pragma unroll
        for (int j = 0; j < kPerThread; ++j) {
            const bool act = (rkey[j] != 0u);
            const std::uint32_t pb = act ? ((pmax - rpos[j]) >> pshift) : 0u;
            warp_hist_add(histogram, act, pb);
        }
        __syncthreads();
        find_bin_cta_t<kThreads>(histogram, rem, tid, warp_sums, &scratch.digit, &scratch.remaining);
        __syncthreads();
        const std::uint32_t pbin1 = scratch.digit;
        const std::uint32_t p_in_bin1 = histogram[pbin1];
        __syncthreads();

        if (p_in_bin1 <= 256u) {
            std::uint32_t my_pgt = 0u;
            std::uint32_t my_peq = 0u;
#pragma unroll
            for (int j = 0; j < kPerThread; ++j) {
                if (rkey[j] != 0u) {
                    const std::uint32_t pb = (pmax - rpos[j]) >> pshift;
                    if (pb > pbin1) ++my_pgt;
                    else if (pb == pbin1) ++my_peq;
                }
            }
            std::uint32_t ptot = 0u;
            const std::uint32_t pexcl = cta_excl_scan_packed((my_pgt << 16) | my_peq, ptot);
            std::uint32_t pdst_gt = above1 + (pexcl >> 16);
            std::uint32_t pdst_eq = pexcl & 0xffffu;
            const std::uint32_t p_above1 = ptot >> 16;
            const std::uint32_t p_coll = ptot & 0xffffu;
#pragma unroll
            for (int j = 0; j < kPerThread; ++j) {
                if (rkey[j] != 0u) {
                    const std::uint32_t pos = rpos[j];
                    const std::uint32_t pb = (pmax - pos) >> pshift;
                    if (pb > pbin1) {
                        write_out(pdst_gt++, eq_lo_k, pos);
                    } else if (pb == pbin1) {
                        collect_ids[pdst_eq++] = pos;
                    }
                }
            }
            __syncthreads();
            const std::uint32_t prem = (p_above1 < rem) ? (rem - p_above1) : 0u;
            if (prem == 0u || p_coll == 0u) return min(above1 + p_above1, keep);
            if (p_coll <= prem) {
#pragma unroll 1
                for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < p_coll; i += kThreads) {
                    write_out(above1 + p_above1 + i, eq_lo_k, collect_ids[i]);
                }
                __syncthreads();
                return min(above1 + p_above1 + p_coll, keep);
            }
            if (p_coll <= 32u) {
                if (warp == 0) {
                    std::uint64_t pack = 0ull;
                    if (static_cast<std::uint32_t>(lane) < p_coll) {
                        pack = static_cast<std::uint64_t>(~collect_ids[lane]) | (1ull << 32);
                    }
                    pack = warp_bitonic_desc_u64(pack, lane);
                    if (static_cast<std::uint32_t>(lane) < prem) {
                        write_out(above1 + p_above1 + static_cast<std::uint32_t>(lane), eq_lo_k, ~static_cast<std::uint32_t>(pack));
                    }
                }
                __syncthreads();
                return keep;
            }
            const std::uint32_t n_pow2 = (p_coll <= 64u) ? 64u : ((p_coll <= 128u) ? 128u : 256u);
            auto* buf64 = reinterpret_cast<std::uint64_t*>(
                (reinterpret_cast<std::uintptr_t>(collect_keys + 512) + 7u) & ~static_cast<std::uintptr_t>(7u));
            if (static_cast<std::uint32_t>(tid) < n_pow2) {
                buf64[tid] = (static_cast<std::uint32_t>(tid) < p_coll)
                                 ? (static_cast<std::uint64_t>(~collect_ids[tid]) | (1ull << 32))
                                 : 0ull;
            }
            __syncthreads();
            cta_bitonic_desc_u64(buf64, n_pow2, tid);
            if (static_cast<std::uint32_t>(tid) < prem) {
                write_out(above1 + p_above1 + static_cast<std::uint32_t>(tid), eq_lo_k, ~static_cast<std::uint32_t>(buf64[tid]));
            }
            __syncthreads();
            return keep;
        }
    }

    const Threshold th = register_threshold<kPerThread>(rkey, rpos, rem, scratch, tid, kThreads, 0);
    std::uint32_t my_w = 0u;
#pragma unroll
    for (int j = 0; j < kPerThread; ++j) {
        if (rkey[j] != 0u && kept(rkey[j], rpos[j], th)) ++my_w;
    }
    std::uint32_t tot_w = 0u;
    std::uint32_t dst_w = above1 + cta_excl_scan_packed(my_w, tot_w);
#pragma unroll
    for (int j = 0; j < kPerThread; ++j) {
        if (rkey[j] != 0u && kept(rkey[j], rpos[j], th)) write_out(dst_w++, rkey[j], rpos[j]);
    }
    __syncthreads();
    return min(above1 + tot_w, keep);
}

__device__ __forceinline__ std::uint32_t select_staged_smem_1024(
    std::uint32_t* stage_key,
    const std::uint32_t* stage_pos,
    std::uint32_t total,
    std::uint32_t keep,
    std::uint32_t key_min,
    std::uint32_t key_max,
    std::uint32_t* histogram,
    std::uint32_t* collect_keys,
    std::uint32_t* collect_ids,
    std::uint32_t* warp_sums,
    Scratch& scratch,
    std::uint32_t* merged_out,
    Entry* local_out,
    int tid,
    std::uint32_t key_min_gt0 = 0xffffffffu,
    std::uint32_t cnt_gt0 = 0u) {
    return select_staged_smem_t<1024>(
        stage_key, stage_pos, total, keep, key_min, key_max,
        histogram, collect_keys, collect_ids, warp_sums, scratch, merged_out, local_out, tid,
        key_min_gt0, cnt_gt0);
}

// ============================================================================
// Ultra-Fast 1024-Bin (10-bit) Adaptive Register/SMEM Exact Top-K Selector
// - Only 6.2 KB SMEM (4 KB histogram + 2 KB bitonic buf64 + 128 B warp_sums)!
// - Single-store histogram zeroing (tid < 1024), 1-warp zero-barrier uint4 find_bin_1024!
// - 4x sharper than 256-bin -> hits in_bin <= 32 warp bitonic on Pass 0 even on relu_sparse!
// - Supports optional named_barrier(BarId, kThreads) for warp-specialized TMA math WGs!
// - Guaranteed <= 5 key passes + <= 4 pos tie-break passes (zero radix fallback!)
// ============================================================================

struct alignas(16) Fast256Scratch {
    alignas(16) std::uint32_t hist[1024];  // 4096 B (10-bit resolution!)
    std::uint32_t warp_sums[32];           // 128 B
    std::uint64_t buf64[256];              // 2048 B: packed (key << 32) | ~pos
    std::uint32_t bin;
    std::uint32_t in_bin;
    std::uint32_t kmin;
    std::uint32_t kmax_fin;
    std::uint32_t kmax_all;
    std::uint32_t pmin;
    std::uint32_t pmax;
    std::uint32_t tot_packed;
};

__device__ __forceinline__ std::uint32_t adaptive_bin_1024(
    std::uint32_t key, std::uint32_t kmin_s, std::uint32_t kmax_fin_s, int shift) {
    return (key > kmax_fin_s) ? 1023u : ((key - kmin_s) >> shift);
}

// Single-warp descending prefix scan over 1024 bins using vectorized uint4 loads (ZERO barriers!).
__device__ __forceinline__ void find_bin_1024(
    const std::uint32_t* hist, std::uint32_t need, int lane,
    std::uint32_t* bin_out, std::uint32_t* in_bin_out) {
    const int base = (31 - lane) * 32;  // lane 0 -> 992..1023, lane 31 -> 0..31
    const auto* h4 = reinterpret_cast<const uint4*>(hist + base);
    std::uint32_t sum = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int j = (i + lane) & 7;  // swizzled bank order
        const uint4 q = h4[j];
        sum += (q.x + q.y) + (q.z + q.w);
    }
    std::uint32_t inc = sum;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const std::uint32_t v = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += v;
    }
    const std::uint32_t before = inc - sum;
    if (before < need && need <= inc) {
        std::uint32_t acc = before;
#pragma unroll 1
        for (int i = 7; i >= 0; --i) {
            const uint4 q = h4[i];
            if (acc < need && need <= acc + q.w) { *bin_out = static_cast<std::uint32_t>(base + i * 4 + 3); *in_bin_out = q.w; }
            acc += q.w;
            if (acc < need && need <= acc + q.z) { *bin_out = static_cast<std::uint32_t>(base + i * 4 + 2); *in_bin_out = q.z; }
            acc += q.z;
            if (acc < need && need <= acc + q.y) { *bin_out = static_cast<std::uint32_t>(base + i * 4 + 1); *in_bin_out = q.y; }
            acc += q.y;
            if (acc < need && need <= acc + q.x) { *bin_out = static_cast<std::uint32_t>(base + i * 4 + 0); *in_bin_out = q.x; }
            acc += q.x;
        }
    }
}

template <int kThreads, int kBarId = -1>
__device__ __forceinline__ void fast_sync_t() {
    if constexpr (kBarId < 0) {
        __syncthreads();
    } else {
        named_barrier(kBarId, kThreads);
    }
}

// Parallel CTA-wide descending prefix scan over 1024 bins (ZERO bank conflicts,
// faster than 1-warp find_bin_1024).
template <int kThreads, int kBarId = -1>
__device__ __forceinline__ void find_bin_1024_cta(
    const std::uint32_t* hist, std::uint32_t need, int tid, int lane, int warp,
    std::uint32_t* warp_sums, std::uint32_t* bin_out, std::uint32_t* in_bin_out) {
    static_assert(kThreads == 256 || kThreads == 512 || kThreads == 1024);
    constexpr int kWarps = kThreads / 32;
    if constexpr (kThreads == 1024) {
        const int b = 1023 - tid;
        const std::uint32_t c = hist[b];
        std::uint32_t winc = c;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const std::uint32_t v = __shfl_up_sync(0xffffffffu, winc, o);
            if (lane >= o) winc += v;
        }
        if (lane == 31) warp_sums[warp] = winc;
        fast_sync_t<kThreads, kBarId>();
        if (warp == 0) {
            const std::uint32_t ws = warp_sums[lane];
            std::uint32_t wscan = ws;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const std::uint32_t v = __shfl_up_sync(0xffffffffu, wscan, o);
                if (lane >= o) wscan += v;
            }
            warp_sums[lane] = wscan - ws;
            if (lane == 31 && wscan < need) {
                *bin_out = 0u;
                *in_bin_out = hist[0];
            }
        }
        fast_sync_t<kThreads, kBarId>();
        const std::uint32_t before = warp_sums[warp] + (winc - c);
        if (before < need && need <= before + c) {
            *bin_out = static_cast<std::uint32_t>(b);
            *in_bin_out = c;
        }
    } else if constexpr (kThreads == 512) {
        const int b0 = 1023 - 2 * tid;
        const std::uint32_t c0 = hist[b0];
        const std::uint32_t c1 = hist[b0 - 1];
        const std::uint32_t csum = c0 + c1;
        std::uint32_t winc = csum;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const std::uint32_t v = __shfl_up_sync(0xffffffffu, winc, o);
            if (lane >= o) winc += v;
        }
        if (lane == 31) warp_sums[warp] = winc;
        fast_sync_t<kThreads, kBarId>();
        if (warp == 0) {
            const std::uint32_t ws = (lane < kWarps) ? warp_sums[lane] : 0u;
            std::uint32_t wscan = ws;
#pragma unroll
            for (int o = 1; o < kWarps; o <<= 1) {
                const std::uint32_t v = __shfl_up_sync(0xffffffffu, wscan, o);
                if (lane >= o) wscan += v;
            }
            if (lane < kWarps) warp_sums[lane] = wscan - ws;
            if (lane == kWarps - 1 && wscan < need) {
                *bin_out = 0u;
                *in_bin_out = hist[0];
            }
        }
        fast_sync_t<kThreads, kBarId>();
        const std::uint32_t before = warp_sums[warp] + (winc - csum);
        if (before < need && need <= before + csum) {
            if (need <= before + c0) {
                *bin_out = static_cast<std::uint32_t>(b0);
                *in_bin_out = c0;
            } else {
                *bin_out = static_cast<std::uint32_t>(b0 - 1);
                *in_bin_out = c1;
            }
        }
    } else {
        const int b0 = 1023 - 4 * tid;
        const std::uint32_t c0 = hist[b0];
        const std::uint32_t c1 = hist[b0 - 1];
        const std::uint32_t c2 = hist[b0 - 2];
        const std::uint32_t c3 = hist[b0 - 3];
        const std::uint32_t csum = c0 + c1 + c2 + c3;
        std::uint32_t winc = csum;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const std::uint32_t v = __shfl_up_sync(0xffffffffu, winc, o);
            if (lane >= o) winc += v;
        }
        if (lane == 31) warp_sums[warp] = winc;
        fast_sync_t<kThreads, kBarId>();
        if (warp == 0) {
            const std::uint32_t ws = (lane < kWarps) ? warp_sums[lane] : 0u;
            std::uint32_t wscan = ws;
#pragma unroll
            for (int o = 1; o < kWarps; o <<= 1) {
                const std::uint32_t v = __shfl_up_sync(0xffffffffu, wscan, o);
                if (lane >= o) wscan += v;
            }
            if (lane < kWarps) warp_sums[lane] = wscan - ws;
            if (lane == kWarps - 1 && wscan < need) {
                *bin_out = 0u;
                *in_bin_out = hist[0];
            }
        }
        fast_sync_t<kThreads, kBarId>();
        const std::uint32_t before = warp_sums[warp] + (winc - csum);
        if (before < need && need <= before + csum) {
            if (need <= before + c0) {
                *bin_out = static_cast<std::uint32_t>(b0);
                *in_bin_out = c0;
            } else if (need <= before + c0 + c1) {
                *bin_out = static_cast<std::uint32_t>(b0 - 1);
                *in_bin_out = c1;
            } else if (need <= before + c0 + c1 + c2) {
                *bin_out = static_cast<std::uint32_t>(b0 - 2);
                *in_bin_out = c2;
            } else {
                *bin_out = static_cast<std::uint32_t>(b0 - 3);
                *in_bin_out = c3;
            }
        }
    }
}

template <int kThreads, int kBarId = -1>
__device__ __forceinline__ void cta_bitonic_desc_u64_bar(std::uint64_t* buf, std::uint32_t n_pow2, int tid) {
    const int lane = tid & 31;
    if (static_cast<std::uint32_t>(tid) < n_pow2) {
        std::uint64_t v = buf[tid];
#pragma unroll
        for (int size = 2; size <= 32; size *= 2) {
            const bool descending = ((tid & size) == 0);
#pragma unroll
            for (int stride = size / 2; stride > 0; stride /= 2) {
                const std::uint32_t lo = static_cast<std::uint32_t>(v);
                const std::uint32_t hi = static_cast<std::uint32_t>(v >> 32);
                const std::uint32_t olo = __shfl_xor_sync(0xffffffffu, lo, stride);
                const std::uint32_t ohi = __shfl_xor_sync(0xffffffffu, hi, stride);
                const std::uint64_t other = (static_cast<std::uint64_t>(ohi) << 32) | olo;
                const bool lower = (lane & stride) == 0;
                v = (lower == descending) ? max(v, other) : min(v, other);
            }
        }
        buf[tid] = v;
    }
    fast_sync_t<kThreads, kBarId>();

    for (std::uint32_t size = 64u; size <= n_pow2; size <<= 1) {
        for (std::uint32_t stride = size >> 1; stride >= 32u; stride >>= 1) {
            if (static_cast<std::uint32_t>(tid) < n_pow2 && ((static_cast<std::uint32_t>(tid) & stride) == 0u)) {
                const bool descending = ((static_cast<std::uint32_t>(tid) & size) == 0u);
                const std::uint64_t a = buf[tid];
                const std::uint64_t b = buf[static_cast<std::uint32_t>(tid) | stride];
                const std::uint64_t hi_v = max(a, b);
                const std::uint64_t lo_v = min(a, b);
                buf[tid] = descending ? hi_v : lo_v;
                buf[static_cast<std::uint32_t>(tid) | stride] = descending ? lo_v : hi_v;
            }
            fast_sync_t<kThreads, kBarId>();
        }
        if (static_cast<std::uint32_t>(tid) < n_pow2) {
            std::uint64_t v = buf[tid];
            const bool descending = ((static_cast<std::uint32_t>(tid) & size) == 0u);
#pragma unroll
            for (int stride = 16; stride > 0; stride >>= 1) {
                const std::uint32_t lo = static_cast<std::uint32_t>(v);
                const std::uint32_t hi = static_cast<std::uint32_t>(v >> 32);
                const std::uint32_t olo = __shfl_xor_sync(0xffffffffu, lo, stride);
                const std::uint32_t ohi = __shfl_xor_sync(0xffffffffu, hi, stride);
                const std::uint64_t other = (static_cast<std::uint64_t>(ohi) << 32) | olo;
                const bool lower = (lane & stride) == 0;
                v = (lower == descending) ? max(v, other) : min(v, other);
            }
            buf[tid] = v;
        }
        fast_sync_t<kThreads, kBarId>();
    }
}

template <int kThreads, int kBarId = -1>
__device__ __forceinline__ std::uint32_t fast256_cta_excl_scan(
    Fast256Scratch& fs, std::uint32_t packed, int lane, int warp, std::uint32_t& total_out) {
    constexpr int kWarps = kThreads / 32;
    std::uint32_t winc = packed;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const std::uint32_t v = __shfl_up_sync(0xffffffffu, winc, o);
        if (lane >= o) winc += v;
    }
    if (lane == 31) fs.warp_sums[warp] = winc;
    fast_sync_t<kThreads, kBarId>();
    if (warp == 0) {
        const std::uint32_t ws = (lane < kWarps) ? fs.warp_sums[lane] : 0u;
        std::uint32_t wscan = ws;
#pragma unroll
        for (int o = 1; o < kWarps; o <<= 1) {
            const std::uint32_t v = __shfl_up_sync(0xffffffffu, wscan, o);
            if (lane >= o) wscan += v;
        }
        if (lane < kWarps) fs.warp_sums[lane] = wscan - ws;
        if (lane == kWarps - 1) fs.tot_packed = wscan;
    }
    fast_sync_t<kThreads, kBarId>();
    total_out = fs.tot_packed;
    return fs.warp_sums[warp] + (winc - packed);
}

template <int kThreads, int kBarId = -1>
__device__ __forceinline__ std::uint32_t fast256_finish_buf64(
    Fast256Scratch& fs,
    std::uint32_t collected,
    std::uint32_t rem,
    std::uint32_t base_out,
    std::uint32_t keep,
    std::uint32_t* merged_out,
    Entry* local_out,
    int tid,
    int lane,
    int warp,
    float* scores_out = nullptr) {
    const bool to_local = (local_out != nullptr);
    auto write_pack = [&](std::uint32_t dst_idx, std::uint64_t pack) {
        if (dst_idx < keep) {
            const std::uint32_t k = static_cast<std::uint32_t>(pack >> 32);
            const std::uint32_t pos = ~static_cast<std::uint32_t>(pack);
            if (to_local) {
                local_out[dst_idx] = Entry{key_score(k), pos};
            } else {
                merged_out[dst_idx] = pos;
                if (scores_out != nullptr) scores_out[dst_idx] = key_score(k);
            }
        }
    };

    if (rem == 0u || collected == 0u) return min(base_out, keep);
    if (collected <= rem) {
        if (static_cast<std::uint32_t>(tid) < collected) {
            write_pack(base_out + static_cast<std::uint32_t>(tid), fs.buf64[tid]);
        }
        fast_sync_t<kThreads, kBarId>();
        return min(base_out + collected, keep);
    }
    if (collected <= 32u) {
        if (warp == 0) {
            std::uint64_t pack = (static_cast<std::uint32_t>(lane) < collected) ? fs.buf64[lane] : 0ull;
            pack = warp_bitonic_desc_u64(pack, lane);
            if (static_cast<std::uint32_t>(lane) < rem) {
                write_pack(base_out + static_cast<std::uint32_t>(lane), pack);
            }
        }
        fast_sync_t<kThreads, kBarId>();
        return keep;
    }
    const std::uint32_t n_pow2 = (collected <= 64u) ? 64u : ((collected <= 128u) ? 128u : 256u);
    if (static_cast<std::uint32_t>(tid) >= collected && static_cast<std::uint32_t>(tid) < n_pow2) {
        fs.buf64[tid] = 0ull;
    }
    fast_sync_t<kThreads, kBarId>();
    cta_bitonic_desc_u64_bar<kThreads, kBarId>(fs.buf64, n_pow2, tid);
    if (static_cast<std::uint32_t>(tid) < rem) {
        write_pack(base_out + static_cast<std::uint32_t>(tid), fs.buf64[tid]);
    }
    fast_sync_t<kThreads, kBarId>();
    return keep;
}

template <int kThreads, int kPerThread, int kBarId = -1>
__device__ __forceinline__ std::uint32_t select_fast256_reg_t(
    std::uint32_t (&rkey)[kPerThread],
    const std::uint32_t (&rpos)[kPerThread],
    std::uint32_t keep,
    std::uint32_t key_min,
    std::uint32_t key_max_fin,
    std::uint32_t key_max_all,
    std::uint32_t key_min_gt0,
    std::uint32_t cnt_gt0,
    Fast256Scratch& fs,
    std::uint32_t* merged_out,
    Entry* local_out,
    int tid,
    bool hist_zeroed = false,
    std::uint32_t cnt_eq0 = 0u,
    float* scores_out = nullptr) {
    static_assert(kThreads == 256 || kThreads == 512 || kThreads == 1024);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const bool to_local = (local_out != nullptr);

    auto zero_hist = [&]() {
        if constexpr (kThreads == 1024) {
            fs.hist[tid] = 0u;
        } else if constexpr (kThreads == 512) {
            fs.hist[tid] = 0u;
            fs.hist[tid + 512] = 0u;
        } else {
            fs.hist[tid] = 0u;
            fs.hist[tid + 256] = 0u;
            fs.hist[tid + 512] = 0u;
            fs.hist[tid + 768] = 0u;
        }
    };

    auto write_out = [&](std::uint32_t idx, std::uint32_t k, std::uint32_t pos) {
        if (idx < keep) {
            if (to_local) {
                local_out[idx] = Entry{key_score(k), pos};
            } else {
                merged_out[idx] = pos;
                if (scores_out != nullptr) scores_out[idx] = key_score(k);
            }
        }
    };

    const bool pos_only = (cnt_gt0 >= keep) && (key_min_gt0 > 0x80000000u) && (key_min_gt0 != 0xffffffffu);
    if (pos_only) {
#pragma unroll
        for (int j = 0; j < kPerThread; ++j) {
            if (rkey[j] <= 0x80000000u) rkey[j] = 0u;
        }
    }

    std::uint32_t lo_k = pos_only ? key_min_gt0 : key_min;
    std::uint32_t hi_k_all = max(key_max_all, lo_k);
    std::uint32_t hi_k_fin = (key_max_fin >= lo_k) ? key_max_fin : hi_k_all;
    std::uint32_t out_off = 0u;
    std::uint32_t rem = keep;
    bool hist_clean = hist_zeroed;
    bool have_pbounds = false;
    std::uint32_t pmin = 0xffffffffu;
    std::uint32_t pmax = 0u;

    // 0. Zero-tie ReLU-sparse fast path: if cnt_gt0 < keep <= cnt_gt0 + cnt_eq0,
    // emit ALL positive scores immediately and jump straight to position tie-break on 0.0f
    // with ZERO key histogram passes!
    if (!pos_only && cnt_gt0 < keep && cnt_gt0 + cnt_eq0 >= keep) {
        fast_sync_t<kThreads, kBarId>();
        if (tid == 0) {
            fs.pmin = 0xffffffffu;
            fs.pmax = 0u;
        }
        std::uint32_t my_gt = 0u;
#pragma unroll
        for (int j = 0; j < kPerThread; ++j) {
            if (rkey[j] > 0x80000000u) ++my_gt;
        }
        std::uint32_t above = 0u;
        std::uint32_t dst_gt = fast256_cta_excl_scan<kThreads, kBarId>(fs, my_gt, lane, warp, above);
        std::uint32_t npmin = 0xffffffffu, npmax = 0u;
#pragma unroll
        for (int j = 0; j < kPerThread; ++j) {
            const std::uint32_t k = rkey[j];
            if (k > 0x80000000u) {
                write_out(dst_gt++, k, rpos[j]);
                rkey[j] = 0u;
            } else if (k == 0x80000000u) {
                npmin = min(npmin, rpos[j]);
                npmax = max(npmax, rpos[j]);
            } else {
                rkey[j] = 0u;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            npmin = min(npmin, __shfl_xor_sync(0xffffffffu, npmin, o));
            npmax = max(npmax, __shfl_xor_sync(0xffffffffu, npmax, o));
        }
        if (lane == 0) {
            atomicMin(&fs.pmin, npmin);
            atomicMax(&fs.pmax, npmax);
        }
        fast_sync_t<kThreads, kBarId>();
        out_off = above;
        rem = (above < keep) ? (keep - above) : 0u;
        if (rem == 0u) return min(out_off, keep);
        lo_k = 0x80000000u;
        hi_k_all = 0x80000000u;
        hi_k_fin = 0x80000000u;
        pmin = fs.pmin;
        pmax = fs.pmax;
        have_pbounds = true;
    }

    // 1. Adaptive-span 1024-bin key zoom (guaranteed <= 5 passes, 1 pass >99% of time!).
#pragma unroll 1
    for (int pass = 0; pass < 5 && lo_k < hi_k_all && rem > 0u; ++pass) {
        if (!hist_clean) {
            zero_hist();
            fast_sync_t<kThreads, kBarId>();
        }
        const std::uint32_t span = hi_k_fin - lo_k;
        const int top = span ? (31 - __clz(span)) : 0;
        const int shift = max(0, top - 9);

#pragma unroll
        for (int j = 0; j < kPerThread; ++j) {
            const std::uint32_t k = rkey[j];
            const bool act = (k != 0u);
            const std::uint32_t b = act ? adaptive_bin_1024(k, lo_k, hi_k_fin, shift) : 0u;
            warp_hist_add(fs.hist, act, b);
        }
        hist_clean = false;
        fast_sync_t<kThreads, kBarId>();

        find_bin_1024_cta<kThreads, kBarId>(fs.hist, rem, tid, lane, warp, fs.warp_sums, &fs.bin, &fs.in_bin);
        fast_sync_t<kThreads, kBarId>();

        const std::uint32_t bin = fs.bin;
        const std::uint32_t in_bin = fs.in_bin;

        if (in_bin <= ((pass == 0) ? 128u : 256u)) {
            std::uint32_t my_gt = 0u;
            std::uint32_t my_eq = 0u;
#pragma unroll
            for (int j = 0; j < kPerThread; ++j) {
                const std::uint32_t k = rkey[j];
                if (k != 0u) {
                    const std::uint32_t b = adaptive_bin_1024(k, lo_k, hi_k_fin, shift);
                    if (b > bin) ++my_gt;
                    else if (b == bin) ++my_eq;
                }
            }
            std::uint32_t tot = 0u;
            const std::uint32_t excl = fast256_cta_excl_scan<kThreads, kBarId>(fs, (my_gt << 16) | my_eq, lane, warp, tot);
            std::uint32_t dst_gt = out_off + (excl >> 16);
            std::uint32_t dst_eq = excl & 0xffffu;
            const std::uint32_t above = tot >> 16;
            const std::uint32_t collected = tot & 0xffffu;
#pragma unroll
            for (int j = 0; j < kPerThread; ++j) {
                const std::uint32_t k = rkey[j];
                if (k != 0u) {
                    const std::uint32_t b = adaptive_bin_1024(k, lo_k, hi_k_fin, shift);
                    if (b > bin) {
                        write_out(dst_gt++, k, rpos[j]);
                    } else if (b == bin) {
                        if (dst_eq < 256u) {
                            fs.buf64[dst_eq] = (static_cast<std::uint64_t>(k) << 32) |
                                               static_cast<std::uint64_t>(~rpos[j]);
                        }
                        ++dst_eq;
                    }
                }
            }
            fast_sync_t<kThreads, kBarId>();
            const std::uint32_t base_out = out_off + above;
            const std::uint32_t rem_after = (above < rem) ? (rem - above) : 0u;
            return fast256_finish_buf64<kThreads, kBarId>(
                fs, collected, rem_after, base_out, keep, merged_out, local_out, tid, lane, warp, scores_out);
        }

        // Zoom refine: pre-zero hist & init min/max BEFORE scan's barrier (saves 2 barriers!).
        zero_hist();
        if (tid == 0) {
            fs.kmin = 0xffffffffu;
            fs.kmax_fin = 0u;
            fs.kmax_all = 0u;
            fs.pmin = 0xffffffffu;
            fs.pmax = 0u;
        }
        std::uint32_t my_gt = 0u;
#pragma unroll
        for (int j = 0; j < kPerThread; ++j) {
            const std::uint32_t k = rkey[j];
            if (k != 0u && adaptive_bin_1024(k, lo_k, hi_k_fin, shift) > bin) ++my_gt;
        }
        std::uint32_t above = 0u;
        std::uint32_t dst_gt = out_off + fast256_cta_excl_scan<kThreads, kBarId>(fs, my_gt, lane, warp, above);
        hist_clean = true;

        std::uint32_t nkmin = 0xffffffffu, nkmax_fin = 0u, nkmax_all = 0u;
        std::uint32_t npmin = 0xffffffffu, npmax = 0u;
#pragma unroll
        for (int j = 0; j < kPerThread; ++j) {
            const std::uint32_t k = rkey[j];
            if (k != 0u) {
                const std::uint32_t b = adaptive_bin_1024(k, lo_k, hi_k_fin, shift);
                if (b > bin) {
                    write_out(dst_gt++, k, rpos[j]);
                    rkey[j] = 0u;
                } else if (b < bin) {
                    rkey[j] = 0u;
                } else {
                    nkmin = min(nkmin, k);
                    nkmax_all = max(nkmax_all, k);
                    if (k < 0xff800000u) nkmax_fin = max(nkmax_fin, k);
                    npmin = min(npmin, rpos[j]);
                    npmax = max(npmax, rpos[j]);
                }
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            nkmin = min(nkmin, __shfl_xor_sync(0xffffffffu, nkmin, o));
            nkmax_fin = max(nkmax_fin, __shfl_xor_sync(0xffffffffu, nkmax_fin, o));
            nkmax_all = max(nkmax_all, __shfl_xor_sync(0xffffffffu, nkmax_all, o));
            npmin = min(npmin, __shfl_xor_sync(0xffffffffu, npmin, o));
            npmax = max(npmax, __shfl_xor_sync(0xffffffffu, npmax, o));
        }
        if (lane == 0) {
            atomicMin(&fs.kmin, nkmin);
            atomicMax(&fs.kmax_fin, nkmax_fin);
            atomicMax(&fs.kmax_all, nkmax_all);
            atomicMin(&fs.pmin, npmin);
            atomicMax(&fs.pmax, npmax);
        }
        fast_sync_t<kThreads, kBarId>();

        out_off += above;
        rem = (above < rem) ? (rem - above) : 0u;
        if (rem == 0u) return min(out_off, keep);
        lo_k = fs.kmin;
        hi_k_all = max(fs.kmax_all, lo_k);
        hi_k_fin = (fs.kmax_fin >= lo_k) ? fs.kmax_fin : hi_k_all;
        pmin = fs.pmin;
        pmax = fs.pmax;
        have_pbounds = true;
    }

    if (rem == 0u) return min(out_off, keep);

    // 2. Exact score tie-breaker (all remaining active keys == lo_k): ascending position!
    const std::uint32_t eq_k = lo_k;
    if (!have_pbounds) {
        std::uint32_t npmin = 0xffffffffu;
        std::uint32_t npmax = 0u;
#pragma unroll
        for (int j = 0; j < kPerThread; ++j) {
            if (rkey[j] != 0u) {
                npmin = min(npmin, rpos[j]);
                npmax = max(npmax, rpos[j]);
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            npmin = min(npmin, __shfl_xor_sync(0xffffffffu, npmin, o));
            npmax = max(npmax, __shfl_xor_sync(0xffffffffu, npmax, o));
        }
        fast_sync_t<kThreads, kBarId>();
        if (tid == 0) {
            fs.pmin = 0xffffffffu;
            fs.pmax = 0u;
        }
        if (!hist_clean) zero_hist();
        fast_sync_t<kThreads, kBarId>();
        hist_clean = true;
        if (lane == 0) {
            atomicMin(&fs.pmin, npmin);
            atomicMax(&fs.pmax, npmax);
        }
        fast_sync_t<kThreads, kBarId>();
        pmin = fs.pmin;
        pmax = fs.pmax;
    }

#pragma unroll 1
    for (int ppass = 0; ppass < 4 && pmin < pmax && rem > 0u; ++ppass) {
        if (!hist_clean) {
            zero_hist();
            fast_sync_t<kThreads, kBarId>();
        }
        const std::uint32_t pspan = pmax - pmin;
        const int ptop = 31 - __clz(pspan);
        const int pshift = max(0, ptop - 9);

#pragma unroll
        for (int j = 0; j < kPerThread; ++j) {
            const bool act = (rkey[j] != 0u);
            const std::uint32_t pb = act ? ((pmax - rpos[j]) >> pshift) : 0u;
            warp_hist_add(fs.hist, act, pb);
        }
        hist_clean = false;
        fast_sync_t<kThreads, kBarId>();

        find_bin_1024_cta<kThreads, kBarId>(fs.hist, rem, tid, lane, warp, fs.warp_sums, &fs.bin, &fs.in_bin);
        fast_sync_t<kThreads, kBarId>();

        const std::uint32_t pbin = fs.bin;
        const std::uint32_t p_in_bin = fs.in_bin;

        if (p_in_bin <= ((ppass == 0) ? 128u : 256u)) {
            std::uint32_t my_gt = 0u;
            std::uint32_t my_eq = 0u;
#pragma unroll
            for (int j = 0; j < kPerThread; ++j) {
                if (rkey[j] != 0u) {
                    const std::uint32_t pb = (pmax - rpos[j]) >> pshift;
                    if (pb > pbin) ++my_gt;
                    else if (pb == pbin) ++my_eq;
                }
            }
            std::uint32_t tot = 0u;
            const std::uint32_t excl = fast256_cta_excl_scan<kThreads, kBarId>(fs, (my_gt << 16) | my_eq, lane, warp, tot);
            std::uint32_t dst_gt = out_off + (excl >> 16);
            std::uint32_t dst_eq = excl & 0xffffu;
            const std::uint32_t above = tot >> 16;
            const std::uint32_t collected = tot & 0xffffu;
#pragma unroll
            for (int j = 0; j < kPerThread; ++j) {
                if (rkey[j] != 0u) {
                    const std::uint32_t pos = rpos[j];
                    const std::uint32_t pb = (pmax - pos) >> pshift;
                    if (pb > pbin) {
                        write_out(dst_gt++, eq_k, pos);
                    } else if (pb == pbin) {
                        if (dst_eq < 256u) {
                            fs.buf64[dst_eq] = (static_cast<std::uint64_t>(eq_k) << 32) |
                                               static_cast<std::uint64_t>(~pos);
                        }
                        ++dst_eq;
                    }
                }
            }
            fast_sync_t<kThreads, kBarId>();
            const std::uint32_t base_out = out_off + above;
            const std::uint32_t rem_after = (above < rem) ? (rem - above) : 0u;
            return fast256_finish_buf64<kThreads, kBarId>(
                fs, collected, rem_after, base_out, keep, merged_out, local_out, tid, lane, warp, scores_out);
        }

        zero_hist();
        if (tid == 0) {
            fs.pmin = 0xffffffffu;
            fs.pmax = 0u;
        }
        std::uint32_t my_gt = 0u;
#pragma unroll
        for (int j = 0; j < kPerThread; ++j) {
            if (rkey[j] != 0u && ((pmax - rpos[j]) >> pshift) > pbin) ++my_gt;
        }
        std::uint32_t above = 0u;
        std::uint32_t dst_gt = out_off + fast256_cta_excl_scan<kThreads, kBarId>(fs, my_gt, lane, warp, above);
        hist_clean = true;

        std::uint32_t npmin = 0xffffffffu, npmax = 0u;
#pragma unroll
        for (int j = 0; j < kPerThread; ++j) {
            if (rkey[j] != 0u) {
                const std::uint32_t pos = rpos[j];
                const std::uint32_t pb = (pmax - pos) >> pshift;
                if (pb > pbin) {
                    write_out(dst_gt++, eq_k, pos);
                    rkey[j] = 0u;
                } else if (pb < pbin) {
                    rkey[j] = 0u;
                } else {
                    npmin = min(npmin, pos);
                    npmax = max(npmax, pos);
                }
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            npmin = min(npmin, __shfl_xor_sync(0xffffffffu, npmin, o));
            npmax = max(npmax, __shfl_xor_sync(0xffffffffu, npmax, o));
        }
        if (lane == 0) {
            atomicMin(&fs.pmin, npmin);
            atomicMax(&fs.pmax, npmax);
        }
        fast_sync_t<kThreads, kBarId>();
        out_off += above;
        rem = (above < rem) ? (rem - above) : 0u;
        if (rem == 0u) return min(out_off, keep);
        pmin = fs.pmin;
        pmax = fs.pmax;
    }

    // Defensive fallback for exact duplicate (key, pos) pairs.
    std::uint32_t my_act = 0u;
#pragma unroll
    for (int j = 0; j < kPerThread; ++j) {
        if (rkey[j] != 0u) ++my_act;
    }
    std::uint32_t tot_act = 0u;
    std::uint32_t dst = fast256_cta_excl_scan<kThreads, kBarId>(fs, my_act, lane, warp, tot_act);
#pragma unroll
    for (int j = 0; j < kPerThread; ++j) {
        if (rkey[j] != 0u) {
            if (dst < rem) write_out(out_off + dst, eq_k, rpos[j]);
            ++dst;
        }
    }
    fast_sync_t<kThreads, kBarId>();
    return min(out_off + min(tot_act, rem), keep);
}

// Ultra-fast 512-thread register-resident 1024-bin in-place SMEM buffer compaction.
// Replaces slow 128-thread 8-pass radix_threshold compaction, handles
// 85%-zero ReLU distributions cleanly via pos_only [lo_gt0, hi_fin] zoom, and guarantees
// exact threshold monotonicity with zero SMEM spills.
template <int kCap, int kBarId = -1>
__device__ __noinline__ void compact_buffer_fast256_512(
    float* scores,
    std::uint32_t* ids,
    std::uint32_t& count,
    Threshold& threshold,
    std::uint32_t keep,
    std::uint32_t limit,
    Fast256Scratch& fs,
    int tid) {
    constexpr int kThreads = 512;
    constexpr int kPer = (kCap + kThreads - 1) / kThreads;
    const std::uint32_t n = count;
    if (n <= limit) return;

    const int lane = tid & 31;
    const int warp = tid >> 5;

    std::uint32_t rkey[kPer];
    std::uint32_t rpos[kPer];
    std::uint32_t lo = 0xffffffffu, hi_fin = 0u, hi_all = 0u, lo_gt0 = 0xffffffffu;
    std::uint32_t c_gt0 = 0u, c_eq0 = 0u;

#pragma unroll
    for (int j = 0; j < kPer; ++j) {
        const std::uint32_t idx = static_cast<std::uint32_t>(tid + j * kThreads);
        rkey[j] = 0u;
        rpos[j] = 0u;
        if (idx < n) {
            const std::uint32_t k = order_key(scores[idx]);
            rkey[j] = k;
            rpos[j] = ids[idx];
            lo = min(lo, k);
            hi_all = max(hi_all, k);
            if (k < 0xff800000u) hi_fin = max(hi_fin, k);
            if (k > 0x80000000u) {
                lo_gt0 = min(lo_gt0, k);
                ++c_gt0;
            } else if (k == 0x80000000u) {
                ++c_eq0;
            }
        }
    }

    fs.hist[tid] = 0u;
    fs.hist[tid + 512] = 0u;
    if (tid == 0) {
        fs.kmin = 0xffffffffu;
        fs.kmax_fin = 0u;
        fs.kmax_all = 0u;
        fs.pmin = 0xffffffffu;  // reuse pmin for lo_gt0
        fs.pmax = 0u;           // reuse pmax for cnt_gt0
        fs.tot_packed = 0u;     // reuse tot_packed for cnt_eq0
    }
    fast_sync_t<kThreads, kBarId>();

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
        atomicMin(&fs.kmin, lo);
        atomicMax(&fs.kmax_fin, hi_fin);
        atomicMax(&fs.kmax_all, hi_all);
        atomicMin(&fs.pmin, lo_gt0);
        atomicAdd(&fs.pmax, c_gt0);
        atomicAdd(&fs.tot_packed, c_eq0);
    }
    fast_sync_t<kThreads, kBarId>();

    const std::uint32_t kmin_s = fs.kmin;
    const std::uint32_t kmax_fin_s = fs.kmax_fin;
    const std::uint32_t kmax_all_s = fs.kmax_all;
    const std::uint32_t lo_gt0_s = fs.pmin;
    const std::uint32_t cnt_gt0_s = fs.pmax;
    const std::uint32_t cnt_eq0_s = fs.tot_packed;

    // Fast 1-pass coarse 1024-bin pruning (99% case: discards everything below boundary bin).
    const bool pos_only = (cnt_gt0_s >= keep) && (lo_gt0_s > 0x80000000u) && (lo_gt0_s != 0xffffffffu);
    const std::uint32_t lo_k = pos_only ? lo_gt0_s : kmin_s;
    const std::uint32_t hi_k_all = max(kmax_all_s, lo_k);
    const std::uint32_t hi_k_fin = (kmax_fin_s >= lo_k) ? kmax_fin_s : hi_k_all;

    if (lo_k < hi_k_all) {
        const std::uint32_t span = hi_k_fin - lo_k;
        const int top = span ? (31 - __clz(span)) : 0;
        const int shift = max(0, top - 9);
#pragma unroll
        for (int j = 0; j < kPer; ++j) {
            const std::uint32_t k = rkey[j];
            const bool act = (k != 0u) && (!pos_only || k > 0x80000000u);
            const std::uint32_t b = act ? adaptive_bin_1024(k, lo_k, hi_k_fin, shift) : 0u;
            warp_hist_add(fs.hist, act, b);
        }
        fast_sync_t<kThreads, kBarId>();
        find_bin_1024_cta<kThreads, kBarId>(fs.hist, keep, tid, lane, warp, fs.warp_sums, &fs.bin, &fs.in_bin);
        fast_sync_t<kThreads, kBarId>();
        const std::uint32_t bin = fs.bin;

        std::uint32_t my_ge = 0u;
        std::uint32_t min_kept_k = 0xffffffffu;
#pragma unroll
        for (int j = 0; j < kPer; ++j) {
            const std::uint32_t k = rkey[j];
            const bool act = (k != 0u) && (!pos_only || k > 0x80000000u);
            if (act && adaptive_bin_1024(k, lo_k, hi_k_fin, shift) >= bin) {
                ++my_ge;
                min_kept_k = min(min_kept_k, k);
            }
        }
        std::uint32_t tot_ge = 0u;
        std::uint32_t dst = fast256_cta_excl_scan<kThreads, kBarId>(fs, my_ge, lane, warp, tot_ge);
        if (tot_ge >= keep && tot_ge <= limit) {
            if (tid == 0) fs.kmin = 0xffffffffu;
            fast_sync_t<kThreads, kBarId>();
#pragma unroll
            for (int j = 0; j < kPer; ++j) {
                const std::uint32_t k = rkey[j];
                const bool act = (k != 0u) && (!pos_only || k > 0x80000000u);
                if (act && adaptive_bin_1024(k, lo_k, hi_k_fin, shift) >= bin) {
                    scores[dst] = key_score(k);
                    ids[dst] = rpos[j];
                    ++dst;
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                min_kept_k = min(min_kept_k, __shfl_xor_sync(0xffffffffu, min_kept_k, o));
            }
            if (lane == 0) atomicMin(&fs.kmin, min_kept_k);
            fast_sync_t<kThreads, kBarId>();
            if (tid == 0) {
                const std::uint32_t mk = fs.kmin;
                count = tot_ge;
                threshold = (mk == 0u || mk == 0xffffffffu) ? Threshold{0u, 0u} : Threshold{mk - 1u, 0xffffffffu};
            }
            fast_sync_t<kThreads, kBarId>();
            return;
        }
        // Re-zero hist for exact selection fallback.
        fs.hist[tid] = 0u;
        fs.hist[tid + 512] = 0u;
        fast_sync_t<kThreads, kBarId>();
    }

    // Exact top-keep fallback (heavy ties / all-0.0f / +inf): writes exact top-keep straight to (scores, ids).
    const std::uint32_t kept = select_fast256_reg_t<kThreads, kPer, kBarId>(
        rkey, rpos, keep, kmin_s, kmax_fin_s, kmax_all_s, lo_gt0_s, cnt_gt0_s,
        fs, ids, nullptr, tid, true, cnt_eq0_s, scores);

    // Compute exact tightest threshold = min_{(k, p) in kept} ((k << 32) | ~p).
    std::uint64_t min_pack = 0xffffffffffffffffull;
    for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < kept; i += kThreads) {
        const std::uint32_t k = order_key(scores[i]);
        const std::uint32_t p = ids[i];
        const std::uint64_t pk = (static_cast<std::uint64_t>(k) << 32) | static_cast<std::uint64_t>(~p);
        if (pk < min_pack) min_pack = pk;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const std::uint32_t lo_w = __shfl_xor_sync(0xffffffffu, static_cast<std::uint32_t>(min_pack), o);
        const std::uint32_t hi_w = __shfl_xor_sync(0xffffffffu, static_cast<std::uint32_t>(min_pack >> 32), o);
        const std::uint64_t other = (static_cast<std::uint64_t>(hi_w) << 32) | lo_w;
        if (other < min_pack) min_pack = other;
    }
    if (lane == 0) fs.buf64[warp] = min_pack;
    fast_sync_t<kThreads, kBarId>();
    if (tid == 0) {
        std::uint64_t best = 0xffffffffffffffffull;
        for (int w = 0; w < 16; ++w) {
            if (fs.buf64[w] < best) best = fs.buf64[w];
        }
        count = kept;
        if (kept >= keep && best != 0xffffffffffffffffull) {
            threshold = Threshold{static_cast<std::uint32_t>(best >> 32),
                                  ~static_cast<std::uint32_t>(best)};
        } else {
            threshold = Threshold{0u, 0u};
        }
    }
    fast_sync_t<kThreads, kBarId>();
}

// SMEM-staged 1024-bin adaptive exact top-K selector for 8192 < total <= 16384
// (e.g. TP8 Layer 20 blk = 8 * 2048 = 16384 or 512K multi-split merges).
template <int kThreads>
__device__ __noinline__ std::uint32_t select_fast256_smem_t(
    std::uint32_t* stage_key,
    const std::uint32_t* stage_pos,
    std::uint32_t total,
    std::uint32_t keep,
    std::uint32_t key_min,
    std::uint32_t key_max_fin,
    std::uint32_t key_max_all,
    std::uint32_t key_min_gt0,
    std::uint32_t cnt_gt0,
    Fast256Scratch& fs,
    std::uint32_t* merged_out,
    Entry* local_out,
    int tid,
    bool hist_zeroed = false,
    std::uint32_t cnt_eq0 = 0u) {
    static_assert(kThreads == 512 || kThreads == 1024);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const bool to_local = (local_out != nullptr);
    const std::uint32_t padded = (total + static_cast<std::uint32_t>(kThreads) - 1u) /
                                 static_cast<std::uint32_t>(kThreads) * static_cast<std::uint32_t>(kThreads);

    auto zero_hist = [&]() {
        if constexpr (kThreads == 1024) {
            fs.hist[tid] = 0u;
        } else {
            fs.hist[tid] = 0u;
            fs.hist[tid + 512] = 0u;
        }
    };

    auto write_out = [&](std::uint32_t idx, std::uint32_t k, std::uint32_t pos) {
        if (idx < keep) {
            if (to_local) {
                local_out[idx] = Entry{key_score(k), pos};
            } else {
                merged_out[idx] = pos;
            }
        }
    };

    const bool pos_only = (cnt_gt0 >= keep) && (key_min_gt0 > 0x80000000u) && (key_min_gt0 != 0xffffffffu);
    std::uint32_t lo_k = pos_only ? key_min_gt0 : key_min;
    std::uint32_t hi_k_all = max(key_max_all, lo_k);
    std::uint32_t hi_k_fin = (key_max_fin >= lo_k) ? key_max_fin : hi_k_all;
    std::uint32_t out_off = 0u;
    std::uint32_t rem = keep;
    bool hist_clean = hist_zeroed;
    bool have_pbounds = false;
    bool pos_only_active = pos_only;
    std::uint32_t pmin = 0xffffffffu;
    std::uint32_t pmax = 0u;

    if (!pos_only_active && cnt_gt0 < keep && cnt_gt0 + cnt_eq0 >= keep) {
        if (tid == 0) {
            fs.pmin = 0xffffffffu;
            fs.pmax = 0u;
        }
        std::uint32_t my_gt = 0u;
#pragma unroll 1
        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < total; i += kThreads) {
            if (stage_key[i] > 0x80000000u) ++my_gt;
        }
        std::uint32_t above = 0u;
        std::uint32_t dst_gt = fast256_cta_excl_scan<kThreads>(fs, my_gt, lane, warp, above);
        std::uint32_t npmin = 0xffffffffu, npmax = 0u;
#pragma unroll 1
        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < total; i += kThreads) {
            const std::uint32_t k = stage_key[i];
            if (k > 0x80000000u) {
                write_out(dst_gt++, k, stage_pos[i]);
                stage_key[i] = 0u;
            } else if (k == 0x80000000u) {
                npmin = min(npmin, stage_pos[i]);
                npmax = max(npmax, stage_pos[i]);
            } else if (k != 0u) {
                stage_key[i] = 0u;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            npmin = min(npmin, __shfl_xor_sync(0xffffffffu, npmin, o));
            npmax = max(npmax, __shfl_xor_sync(0xffffffffu, npmax, o));
        }
        if (lane == 0) {
            atomicMin(&fs.pmin, npmin);
            atomicMax(&fs.pmax, npmax);
        }
        __syncthreads();
        out_off = above;
        rem = (above < keep) ? (keep - above) : 0u;
        if (rem == 0u) return min(out_off, keep);
        lo_k = 0x80000000u;
        hi_k_all = 0x80000000u;
        hi_k_fin = 0x80000000u;
        pmin = fs.pmin;
        pmax = fs.pmax;
        have_pbounds = true;
    }

#pragma unroll 1
    for (int pass = 0; pass < 5 && lo_k < hi_k_all && rem > 0u; ++pass) {
        if (!hist_clean) {
            zero_hist();
            __syncthreads();
        }
        const std::uint32_t span = hi_k_fin - lo_k;
        const int top = span ? (31 - __clz(span)) : 0;
        const int shift = max(0, top - 9);

#pragma unroll 1
        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < padded; i += kThreads) {
            const std::uint32_t k = (i < total) ? stage_key[i] : 0u;
            const bool act = (i < total) && (k != 0u) && (!pos_only_active || k > 0x80000000u);
            const std::uint32_t b = act ? adaptive_bin_1024(k, lo_k, hi_k_fin, shift) : 0u;
            warp_hist_add(fs.hist, act, b);
        }
        hist_clean = false;
        __syncthreads();

        find_bin_1024_cta<kThreads, -1>(fs.hist, rem, tid, lane, warp, fs.warp_sums, &fs.bin, &fs.in_bin);
        __syncthreads();

        const std::uint32_t bin = fs.bin;
        const std::uint32_t in_bin = fs.in_bin;

        if (in_bin <= ((pass == 0) ? 128u : 256u)) {
            std::uint32_t my_gt = 0u;
            std::uint32_t my_eq = 0u;
#pragma unroll 1
            for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < total; i += kThreads) {
                const std::uint32_t k = stage_key[i];
                if (k == 0u || (pos_only_active && k <= 0x80000000u)) continue;
                const std::uint32_t b = adaptive_bin_1024(k, lo_k, hi_k_fin, shift);
                if (b > bin) ++my_gt;
                else if (b == bin) ++my_eq;
            }
            std::uint32_t tot = 0u;
            const std::uint32_t excl = fast256_cta_excl_scan<kThreads>(fs, (my_gt << 16) | my_eq, lane, warp, tot);
            std::uint32_t dst_gt = out_off + (excl >> 16);
            std::uint32_t dst_eq = excl & 0xffffu;
            const std::uint32_t above = tot >> 16;
            const std::uint32_t collected = tot & 0xffffu;
#pragma unroll 1
            for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < total; i += kThreads) {
                const std::uint32_t k = stage_key[i];
                if (k == 0u || (pos_only_active && k <= 0x80000000u)) continue;
                const std::uint32_t b = adaptive_bin_1024(k, lo_k, hi_k_fin, shift);
                if (b > bin) {
                    write_out(dst_gt++, k, stage_pos[i]);
                } else if (b == bin) {
                    if (dst_eq < 256u) {
                        fs.buf64[dst_eq] = (static_cast<std::uint64_t>(k) << 32) |
                                           static_cast<std::uint64_t>(~stage_pos[i]);
                    }
                    ++dst_eq;
                }
            }
            __syncthreads();
            const std::uint32_t base_out = out_off + above;
            const std::uint32_t rem_after = (above < rem) ? (rem - above) : 0u;
            return fast256_finish_buf64<kThreads>(
                fs, collected, rem_after, base_out, keep, merged_out, local_out, tid, lane, warp);
        }

        zero_hist();
        if (tid == 0) {
            fs.kmin = 0xffffffffu;
            fs.kmax_fin = 0u;
            fs.kmax_all = 0u;
            fs.pmin = 0xffffffffu;
            fs.pmax = 0u;
        }
        std::uint32_t my_gt = 0u;
#pragma unroll 1
        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < total; i += kThreads) {
            const std::uint32_t k = stage_key[i];
            if (k != 0u && (!pos_only_active || k > 0x80000000u) &&
                adaptive_bin_1024(k, lo_k, hi_k_fin, shift) > bin) {
                ++my_gt;
            }
        }
        std::uint32_t above = 0u;
        std::uint32_t dst_gt = out_off + fast256_cta_excl_scan<kThreads>(fs, my_gt, lane, warp, above);
        hist_clean = true;

        std::uint32_t nkmin = 0xffffffffu, nkmax_fin = 0u, nkmax_all = 0u;
        std::uint32_t npmin = 0xffffffffu, npmax = 0u;
#pragma unroll 1
        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < total; i += kThreads) {
            const std::uint32_t k = stage_key[i];
            if (k == 0u) continue;
            if (pos_only_active && k <= 0x80000000u) {
                stage_key[i] = 0u;
                continue;
            }
            const std::uint32_t b = adaptive_bin_1024(k, lo_k, hi_k_fin, shift);
            if (b > bin) {
                write_out(dst_gt++, k, stage_pos[i]);
                stage_key[i] = 0u;
            } else if (b < bin) {
                stage_key[i] = 0u;
            } else {
                nkmin = min(nkmin, k);
                nkmax_all = max(nkmax_all, k);
                if (k < 0xff800000u) nkmax_fin = max(nkmax_fin, k);
                const std::uint32_t p = stage_pos[i];
                npmin = min(npmin, p);
                npmax = max(npmax, p);
            }
        }
        pos_only_active = false;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            nkmin = min(nkmin, __shfl_xor_sync(0xffffffffu, nkmin, o));
            nkmax_fin = max(nkmax_fin, __shfl_xor_sync(0xffffffffu, nkmax_fin, o));
            nkmax_all = max(nkmax_all, __shfl_xor_sync(0xffffffffu, nkmax_all, o));
            npmin = min(npmin, __shfl_xor_sync(0xffffffffu, npmin, o));
            npmax = max(npmax, __shfl_xor_sync(0xffffffffu, npmax, o));
        }
        if (lane == 0) {
            atomicMin(&fs.kmin, nkmin);
            atomicMax(&fs.kmax_fin, nkmax_fin);
            atomicMax(&fs.kmax_all, nkmax_all);
            atomicMin(&fs.pmin, npmin);
            atomicMax(&fs.pmax, npmax);
        }
        __syncthreads();

        out_off += above;
        rem = (above < rem) ? (rem - above) : 0u;
        if (rem == 0u) return min(out_off, keep);
        lo_k = fs.kmin;
        hi_k_all = max(fs.kmax_all, lo_k);
        hi_k_fin = (fs.kmax_fin >= lo_k) ? fs.kmax_fin : hi_k_all;
        pmin = fs.pmin;
        pmax = fs.pmax;
        have_pbounds = true;
    }

    if (rem == 0u) return min(out_off, keep);

    const std::uint32_t eq_k = lo_k;
    if (!have_pbounds) {
        std::uint32_t npmin = 0xffffffffu;
        std::uint32_t npmax = 0u;
#pragma unroll 1
        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < total; i += kThreads) {
            const std::uint32_t k = stage_key[i];
            if (k != 0u && (!pos_only_active || k > 0x80000000u)) {
                const std::uint32_t p = stage_pos[i];
                npmin = min(npmin, p);
                npmax = max(npmax, p);
            } else if (pos_only_active && k != 0u) {
                stage_key[i] = 0u;
            }
        }
        pos_only_active = false;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            npmin = min(npmin, __shfl_xor_sync(0xffffffffu, npmin, o));
            npmax = max(npmax, __shfl_xor_sync(0xffffffffu, npmax, o));
        }
        __syncthreads();
        if (tid == 0) {
            fs.pmin = 0xffffffffu;
            fs.pmax = 0u;
        }
        if (!hist_clean) zero_hist();
        __syncthreads();
        hist_clean = true;
        if (lane == 0) {
            atomicMin(&fs.pmin, npmin);
            atomicMax(&fs.pmax, npmax);
        }
        __syncthreads();
        pmin = fs.pmin;
        pmax = fs.pmax;
    }

#pragma unroll 1
    for (int ppass = 0; ppass < 4 && pmin < pmax && rem > 0u; ++ppass) {
        if (!hist_clean) {
            zero_hist();
            __syncthreads();
        }
        const std::uint32_t pspan = pmax - pmin;
        const int ptop = 31 - __clz(pspan);
        const int pshift = max(0, ptop - 9);

#pragma unroll 1
        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < padded; i += kThreads) {
            const bool act = (i < total) && (stage_key[i] != 0u);
            const std::uint32_t pb = act ? ((pmax - stage_pos[i]) >> pshift) : 0u;
            warp_hist_add(fs.hist, act, pb);
        }
        hist_clean = false;
        __syncthreads();

        find_bin_1024_cta<kThreads, -1>(fs.hist, rem, tid, lane, warp, fs.warp_sums, &fs.bin, &fs.in_bin);
        __syncthreads();

        const std::uint32_t pbin = fs.bin;
        const std::uint32_t p_in_bin = fs.in_bin;

        if (p_in_bin <= ((ppass == 0) ? 128u : 256u)) {
            std::uint32_t my_gt = 0u;
            std::uint32_t my_eq = 0u;
#pragma unroll 1
            for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < total; i += kThreads) {
                if (stage_key[i] != 0u) {
                    const std::uint32_t pb = (pmax - stage_pos[i]) >> pshift;
                    if (pb > pbin) ++my_gt;
                    else if (pb == pbin) ++my_eq;
                }
            }
            std::uint32_t tot = 0u;
            const std::uint32_t excl = fast256_cta_excl_scan<kThreads>(fs, (my_gt << 16) | my_eq, lane, warp, tot);
            std::uint32_t dst_gt = out_off + (excl >> 16);
            std::uint32_t dst_eq = excl & 0xffffu;
            const std::uint32_t above = tot >> 16;
            const std::uint32_t collected = tot & 0xffffu;
#pragma unroll 1
            for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < total; i += kThreads) {
                if (stage_key[i] != 0u) {
                    const std::uint32_t pos = stage_pos[i];
                    const std::uint32_t pb = (pmax - pos) >> pshift;
                    if (pb > pbin) {
                        write_out(dst_gt++, eq_k, pos);
                    } else if (pb == pbin) {
                        if (dst_eq < 256u) {
                            fs.buf64[dst_eq] = (static_cast<std::uint64_t>(eq_k) << 32) |
                                               static_cast<std::uint64_t>(~pos);
                        }
                        ++dst_eq;
                    }
                }
            }
            __syncthreads();
            const std::uint32_t base_out = out_off + above;
            const std::uint32_t rem_after = (above < rem) ? (rem - above) : 0u;
            return fast256_finish_buf64<kThreads>(
                fs, collected, rem_after, base_out, keep, merged_out, local_out, tid, lane, warp);
        }

        zero_hist();
        if (tid == 0) {
            fs.pmin = 0xffffffffu;
            fs.pmax = 0u;
        }
        std::uint32_t my_gt = 0u;
#pragma unroll 1
        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < total; i += kThreads) {
            if (stage_key[i] != 0u && ((pmax - stage_pos[i]) >> pshift) > pbin) ++my_gt;
        }
        std::uint32_t above = 0u;
        std::uint32_t dst_gt = out_off + fast256_cta_excl_scan<kThreads>(fs, my_gt, lane, warp, above);
        hist_clean = true;

        std::uint32_t npmin = 0xffffffffu, npmax = 0u;
#pragma unroll 1
        for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < total; i += kThreads) {
            if (stage_key[i] != 0u) {
                const std::uint32_t pos = stage_pos[i];
                const std::uint32_t pb = (pmax - pos) >> pshift;
                if (pb > pbin) {
                    write_out(dst_gt++, eq_k, pos);
                    stage_key[i] = 0u;
                } else if (pb < pbin) {
                    stage_key[i] = 0u;
                } else {
                    npmin = min(npmin, pos);
                    npmax = max(npmax, pos);
                }
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            npmin = min(npmin, __shfl_xor_sync(0xffffffffu, npmin, o));
            npmax = max(npmax, __shfl_xor_sync(0xffffffffu, npmax, o));
        }
        if (lane == 0) {
            atomicMin(&fs.pmin, npmin);
            atomicMax(&fs.pmax, npmax);
        }
        __syncthreads();
        out_off += above;
        rem = (above < rem) ? (rem - above) : 0u;
        if (rem == 0u) return min(out_off, keep);
        pmin = fs.pmin;
        pmax = fs.pmax;
    }

    std::uint32_t my_act = 0u;
#pragma unroll 1
    for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < total; i += kThreads) {
        if (stage_key[i] != 0u) ++my_act;
    }
    std::uint32_t tot_act = 0u;
    std::uint32_t dst = fast256_cta_excl_scan<kThreads>(fs, my_act, lane, warp, tot_act);
#pragma unroll 1
    for (std::uint32_t i = static_cast<std::uint32_t>(tid); i < total; i += kThreads) {
        if (stage_key[i] != 0u) {
            if (dst < rem) write_out(out_off + dst, eq_k, stage_pos[i]);
            ++dst;
        }
    }
    __syncthreads();
    return min(out_off + min(tot_act, rem), keep);
}

// Register-key + SMEM-position 1024-bin top-weighted selector for 8192 < total <= 16384
// (TP8 Layer 20 blk = 16384 @ 1024T -> 16 rkey regs/thread, ZERO stage_key SMEM reads/writes!).
// Invariant: element `j` of thread `tid` has position stored at `stage_pos[tid + j * kThreads]`.
template <int kThreads, int kPerThread, int kBarId = -1>
__device__ __forceinline__ std::uint32_t select_fast256_rkey_smem_pos_t(
    std::uint32_t (&rkey)[kPerThread],
    const std::uint32_t* stage_pos,
    std::uint32_t keep,
    std::uint32_t key_min,
    std::uint32_t key_max_fin,
    std::uint32_t key_max_all,
    std::uint32_t key_min_gt0,
    std::uint32_t cnt_gt0,
    Fast256Scratch& fs,
    std::uint32_t* merged_out,
    Entry* local_out,
    int tid,
    bool hist_zeroed = false,
    std::uint32_t cnt_eq0 = 0u) {
    static_assert(kThreads == 256 || kThreads == 512 || kThreads == 1024);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const bool to_local = (local_out != nullptr);

    auto zero_hist = [&]() {
        if constexpr (kThreads == 1024) {
            fs.hist[tid] = 0u;
        } else if constexpr (kThreads == 512) {
            fs.hist[tid] = 0u;
            fs.hist[tid + 512] = 0u;
        } else {
            fs.hist[tid] = 0u;
            fs.hist[tid + 256] = 0u;
            fs.hist[tid + 512] = 0u;
            fs.hist[tid + 768] = 0u;
        }
    };

    auto pos_of = [&](int j) -> std::uint32_t {
        return stage_pos[static_cast<std::uint32_t>(tid) + static_cast<std::uint32_t>(j) * static_cast<std::uint32_t>(kThreads)];
    };

    auto write_out = [&](std::uint32_t idx, std::uint32_t k, std::uint32_t pos) {
        if (idx < keep) {
            if (to_local) {
                local_out[idx] = Entry{key_score(k), pos};
            } else {
                merged_out[idx] = pos;
            }
        }
    };

    const bool pos_only = (cnt_gt0 >= keep) && (key_min_gt0 > 0x80000000u) && (key_min_gt0 != 0xffffffffu);
    if (pos_only) {
#pragma unroll
        for (int j = 0; j < kPerThread; ++j) {
            if (rkey[j] <= 0x80000000u) rkey[j] = 0u;
        }
    }

    std::uint32_t lo_k = pos_only ? key_min_gt0 : key_min;
    std::uint32_t hi_k_all = max(key_max_all, lo_k);
    std::uint32_t hi_k_fin = (key_max_fin >= lo_k) ? key_max_fin : hi_k_all;
    std::uint32_t out_off = 0u;
    std::uint32_t rem = keep;
    bool hist_clean = hist_zeroed;
    bool have_pbounds = false;
    std::uint32_t pmin = 0xffffffffu;
    std::uint32_t pmax = 0u;

    if (!pos_only && cnt_gt0 < keep && cnt_gt0 + cnt_eq0 >= keep) {
        fast_sync_t<kThreads, kBarId>();
        if (tid == 0) {
            fs.pmin = 0xffffffffu;
            fs.pmax = 0u;
        }
        std::uint32_t my_gt = 0u;
#pragma unroll
        for (int j = 0; j < kPerThread; ++j) {
            if (rkey[j] > 0x80000000u) ++my_gt;
        }
        std::uint32_t above = 0u;
        std::uint32_t dst_gt = fast256_cta_excl_scan<kThreads, kBarId>(fs, my_gt, lane, warp, above);
        std::uint32_t npmin = 0xffffffffu, npmax = 0u;
#pragma unroll
        for (int j = 0; j < kPerThread; ++j) {
            const std::uint32_t k = rkey[j];
            if (k > 0x80000000u) {
                write_out(dst_gt++, k, pos_of(j));
                rkey[j] = 0u;
            } else if (k == 0x80000000u) {
                const std::uint32_t p = pos_of(j);
                npmin = min(npmin, p);
                npmax = max(npmax, p);
            } else {
                rkey[j] = 0u;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            npmin = min(npmin, __shfl_xor_sync(0xffffffffu, npmin, o));
            npmax = max(npmax, __shfl_xor_sync(0xffffffffu, npmax, o));
        }
        if (lane == 0) {
            atomicMin(&fs.pmin, npmin);
            atomicMax(&fs.pmax, npmax);
        }
        fast_sync_t<kThreads, kBarId>();
        out_off = above;
        rem = (above < keep) ? (keep - above) : 0u;
        if (rem == 0u) return min(out_off, keep);
        lo_k = 0x80000000u;
        hi_k_all = 0x80000000u;
        hi_k_fin = 0x80000000u;
        pmin = fs.pmin;
        pmax = fs.pmax;
        have_pbounds = true;
    }

#pragma unroll 1
    for (int pass = 0; pass < 5 && lo_k < hi_k_all && rem > 0u; ++pass) {
        if (!hist_clean) {
            zero_hist();
            fast_sync_t<kThreads, kBarId>();
        }
        const std::uint32_t span = hi_k_fin - lo_k;
        const int top = span ? (31 - __clz(span)) : 0;
        const int shift = max(0, top - 9);

#pragma unroll
        for (int j = 0; j < kPerThread; ++j) {
            const std::uint32_t k = rkey[j];
            const bool act = (k != 0u);
            const std::uint32_t b = act ? adaptive_bin_1024(k, lo_k, hi_k_fin, shift) : 0u;
            warp_hist_add(fs.hist, act, b);
        }
        hist_clean = false;
        fast_sync_t<kThreads, kBarId>();

        find_bin_1024_cta<kThreads, kBarId>(fs.hist, rem, tid, lane, warp, fs.warp_sums, &fs.bin, &fs.in_bin);
        fast_sync_t<kThreads, kBarId>();

        const std::uint32_t bin = fs.bin;
        const std::uint32_t in_bin = fs.in_bin;

        if (in_bin <= ((pass == 0) ? 128u : 256u)) {
            std::uint32_t my_gt = 0u;
            std::uint32_t my_eq = 0u;
#pragma unroll
            for (int j = 0; j < kPerThread; ++j) {
                const std::uint32_t k = rkey[j];
                if (k != 0u) {
                    const std::uint32_t b = adaptive_bin_1024(k, lo_k, hi_k_fin, shift);
                    if (b > bin) ++my_gt;
                    else if (b == bin) ++my_eq;
                }
            }
            std::uint32_t tot = 0u;
            const std::uint32_t excl = fast256_cta_excl_scan<kThreads, kBarId>(fs, (my_gt << 16) | my_eq, lane, warp, tot);
            std::uint32_t dst_gt = out_off + (excl >> 16);
            std::uint32_t dst_eq = excl & 0xffffu;
            const std::uint32_t above = tot >> 16;
            const std::uint32_t collected = tot & 0xffffu;
#pragma unroll
            for (int j = 0; j < kPerThread; ++j) {
                const std::uint32_t k = rkey[j];
                if (k != 0u) {
                    const std::uint32_t b = adaptive_bin_1024(k, lo_k, hi_k_fin, shift);
                    if (b > bin) {
                        write_out(dst_gt++, k, pos_of(j));
                    } else if (b == bin) {
                        if (dst_eq < 256u) {
                            fs.buf64[dst_eq] = (static_cast<std::uint64_t>(k) << 32) |
                                               static_cast<std::uint64_t>(~pos_of(j));
                        }
                        ++dst_eq;
                    }
                }
            }
            fast_sync_t<kThreads, kBarId>();
            const std::uint32_t base_out = out_off + above;
            const std::uint32_t rem_after = (above < rem) ? (rem - above) : 0u;
            return fast256_finish_buf64<kThreads, kBarId>(
                fs, collected, rem_after, base_out, keep, merged_out, local_out, tid, lane, warp);
        }

        zero_hist();
        if (tid == 0) {
            fs.kmin = 0xffffffffu;
            fs.kmax_fin = 0u;
            fs.kmax_all = 0u;
            fs.pmin = 0xffffffffu;
            fs.pmax = 0u;
        }
        std::uint32_t my_gt = 0u;
#pragma unroll
        for (int j = 0; j < kPerThread; ++j) {
            const std::uint32_t k = rkey[j];
            if (k != 0u && adaptive_bin_1024(k, lo_k, hi_k_fin, shift) > bin) ++my_gt;
        }
        std::uint32_t above = 0u;
        std::uint32_t dst_gt = out_off + fast256_cta_excl_scan<kThreads, kBarId>(fs, my_gt, lane, warp, above);
        hist_clean = true;

        std::uint32_t nkmin = 0xffffffffu, nkmax_fin = 0u, nkmax_all = 0u;
        std::uint32_t npmin = 0xffffffffu, npmax = 0u;
#pragma unroll
        for (int j = 0; j < kPerThread; ++j) {
            const std::uint32_t k = rkey[j];
            if (k != 0u) {
                const std::uint32_t b = adaptive_bin_1024(k, lo_k, hi_k_fin, shift);
                if (b > bin) {
                    write_out(dst_gt++, k, pos_of(j));
                    rkey[j] = 0u;
                } else if (b < bin) {
                    rkey[j] = 0u;
                } else {
                    nkmin = min(nkmin, k);
                    nkmax_all = max(nkmax_all, k);
                    if (k < 0xff800000u) nkmax_fin = max(nkmax_fin, k);
                    const std::uint32_t p = pos_of(j);
                    npmin = min(npmin, p);
                    npmax = max(npmax, p);
                }
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            nkmin = min(nkmin, __shfl_xor_sync(0xffffffffu, nkmin, o));
            nkmax_fin = max(nkmax_fin, __shfl_xor_sync(0xffffffffu, nkmax_fin, o));
            nkmax_all = max(nkmax_all, __shfl_xor_sync(0xffffffffu, nkmax_all, o));
            npmin = min(npmin, __shfl_xor_sync(0xffffffffu, npmin, o));
            npmax = max(npmax, __shfl_xor_sync(0xffffffffu, npmax, o));
        }
        if (lane == 0) {
            atomicMin(&fs.kmin, nkmin);
            atomicMax(&fs.kmax_fin, nkmax_fin);
            atomicMax(&fs.kmax_all, nkmax_all);
            atomicMin(&fs.pmin, npmin);
            atomicMax(&fs.pmax, npmax);
        }
        fast_sync_t<kThreads, kBarId>();

        out_off += above;
        rem = (above < rem) ? (rem - above) : 0u;
        if (rem == 0u) return min(out_off, keep);
        lo_k = fs.kmin;
        hi_k_all = max(fs.kmax_all, lo_k);
        hi_k_fin = (fs.kmax_fin >= lo_k) ? fs.kmax_fin : hi_k_all;
        pmin = fs.pmin;
        pmax = fs.pmax;
        have_pbounds = true;
    }

    if (rem == 0u) return min(out_off, keep);

    const std::uint32_t eq_k = lo_k;
    if (!have_pbounds) {
        std::uint32_t npmin = 0xffffffffu, npmax = 0u;
#pragma unroll
        for (int j = 0; j < kPerThread; ++j) {
            if (rkey[j] != 0u) {
                const std::uint32_t p = pos_of(j);
                npmin = min(npmin, p);
                npmax = max(npmax, p);
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            npmin = min(npmin, __shfl_xor_sync(0xffffffffu, npmin, o));
            npmax = max(npmax, __shfl_xor_sync(0xffffffffu, npmax, o));
        }
        fast_sync_t<kThreads, kBarId>();
        if (tid == 0) {
            fs.pmin = 0xffffffffu;
            fs.pmax = 0u;
        }
        if (!hist_clean) zero_hist();
        fast_sync_t<kThreads, kBarId>();
        hist_clean = true;
        if (lane == 0) {
            atomicMin(&fs.pmin, npmin);
            atomicMax(&fs.pmax, npmax);
        }
        fast_sync_t<kThreads, kBarId>();
        pmin = fs.pmin;
        pmax = fs.pmax;
    }

#pragma unroll 1
    for (int ppass = 0; ppass < 4 && pmin < pmax && rem > 0u; ++ppass) {
        if (!hist_clean) {
            zero_hist();
            fast_sync_t<kThreads, kBarId>();
        }
        const std::uint32_t pspan = pmax - pmin;
        const int ptop = 31 - __clz(pspan);
        const int pshift = max(0, ptop - 9);

#pragma unroll
        for (int j = 0; j < kPerThread; ++j) {
            const bool act = (rkey[j] != 0u);
            const std::uint32_t pb = act ? ((pmax - pos_of(j)) >> pshift) : 0u;
            warp_hist_add(fs.hist, act, pb);
        }
        hist_clean = false;
        fast_sync_t<kThreads, kBarId>();

        find_bin_1024_cta<kThreads, kBarId>(fs.hist, rem, tid, lane, warp, fs.warp_sums, &fs.bin, &fs.in_bin);
        fast_sync_t<kThreads, kBarId>();

        const std::uint32_t pbin = fs.bin;
        const std::uint32_t p_in_bin = fs.in_bin;

        if (p_in_bin <= ((ppass == 0) ? 128u : 256u)) {
            std::uint32_t my_gt = 0u;
            std::uint32_t my_eq = 0u;
#pragma unroll
            for (int j = 0; j < kPerThread; ++j) {
                if (rkey[j] != 0u) {
                    const std::uint32_t pb = (pmax - pos_of(j)) >> pshift;
                    if (pb > pbin) ++my_gt;
                    else if (pb == pbin) ++my_eq;
                }
            }
            std::uint32_t tot = 0u;
            const std::uint32_t excl = fast256_cta_excl_scan<kThreads, kBarId>(fs, (my_gt << 16) | my_eq, lane, warp, tot);
            std::uint32_t dst_gt = out_off + (excl >> 16);
            std::uint32_t dst_eq = excl & 0xffffu;
            const std::uint32_t above = tot >> 16;
            const std::uint32_t collected = tot & 0xffffu;
#pragma unroll
            for (int j = 0; j < kPerThread; ++j) {
                if (rkey[j] != 0u) {
                    const std::uint32_t pos = pos_of(j);
                    const std::uint32_t pb = (pmax - pos) >> pshift;
                    if (pb > pbin) {
                        write_out(dst_gt++, eq_k, pos);
                    } else if (pb == pbin) {
                        if (dst_eq < 256u) {
                            fs.buf64[dst_eq] = (static_cast<std::uint64_t>(eq_k) << 32) |
                                               static_cast<std::uint64_t>(~pos);
                        }
                        ++dst_eq;
                    }
                }
            }
            fast_sync_t<kThreads, kBarId>();
            const std::uint32_t base_out = out_off + above;
            const std::uint32_t rem_after = (above < rem) ? (rem - above) : 0u;
            return fast256_finish_buf64<kThreads, kBarId>(
                fs, collected, rem_after, base_out, keep, merged_out, local_out, tid, lane, warp);
        }

        zero_hist();
        if (tid == 0) {
            fs.pmin = 0xffffffffu;
            fs.pmax = 0u;
        }
        std::uint32_t my_gt = 0u;
#pragma unroll
        for (int j = 0; j < kPerThread; ++j) {
            if (rkey[j] != 0u && ((pmax - pos_of(j)) >> pshift) > pbin) ++my_gt;
        }
        std::uint32_t above = 0u;
        std::uint32_t dst_gt = out_off + fast256_cta_excl_scan<kThreads, kBarId>(fs, my_gt, lane, warp, above);
        hist_clean = true;

        std::uint32_t npmin = 0xffffffffu, npmax = 0u;
#pragma unroll
        for (int j = 0; j < kPerThread; ++j) {
            if (rkey[j] != 0u) {
                const std::uint32_t pos = pos_of(j);
                const std::uint32_t pb = (pmax - pos) >> pshift;
                if (pb > pbin) {
                    write_out(dst_gt++, eq_k, pos);
                    rkey[j] = 0u;
                } else if (pb < pbin) {
                    rkey[j] = 0u;
                } else {
                    npmin = min(npmin, pos);
                    npmax = max(npmax, pos);
                }
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            npmin = min(npmin, __shfl_xor_sync(0xffffffffu, npmin, o));
            npmax = max(npmax, __shfl_xor_sync(0xffffffffu, npmax, o));
        }
        if (lane == 0) {
            atomicMin(&fs.pmin, npmin);
            atomicMax(&fs.pmax, npmax);
        }
        fast_sync_t<kThreads, kBarId>();
        out_off += above;
        rem = (above < rem) ? (rem - above) : 0u;
        if (rem == 0u) return min(out_off, keep);
        pmin = fs.pmin;
        pmax = fs.pmax;
    }

    std::uint32_t my_act = 0u;
#pragma unroll
    for (int j = 0; j < kPerThread; ++j) {
        if (rkey[j] != 0u) ++my_act;
    }
    std::uint32_t tot_act = 0u;
    std::uint32_t dst = fast256_cta_excl_scan<kThreads, kBarId>(fs, my_act, lane, warp, tot_act);
#pragma unroll
    for (int j = 0; j < kPerThread; ++j) {
        if (rkey[j] != 0u) {
            if (dst < rem) write_out(out_off + dst, eq_k, pos_of(j));
            ++dst;
        }
    }
    fast_sync_t<kThreads, kBarId>();
    return min(out_off + min(tot_act, rem), keep);
}

}  // namespace keel_deepseek_v41::indexer::select
