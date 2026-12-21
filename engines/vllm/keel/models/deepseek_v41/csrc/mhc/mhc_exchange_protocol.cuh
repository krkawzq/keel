#pragma once

// System-scope PTX communication primitives and bounded spin-wait helpers for
// Oneshot Lamport and Exchange (Two-Step, Lamport, Pull, NVLS) TP reductions.

#include "mhc_device.cuh"
#include "mhc_types.h"
#include "common/mhc_wait.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace keel_deepseek_v41::mhc::xchg {

__device__ __forceinline__ std::uint32_t ld_acquire_sys(const std::uint32_t* address) {
    std::uint32_t value;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(value) : "l"(address) : "memory");
    return value;
}

__device__ __forceinline__ std::uint32_t ld_relaxed_gpu(const std::uint32_t* address) {
    std::uint32_t value;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(value) : "l"(address) : "memory");
    return value;
}

__device__ __forceinline__ void st_release_sys(std::uint32_t* address, std::uint32_t value) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(address), "r"(value) : "memory");
}

__device__ __forceinline__ uint4 ld_relaxed_sys_u4(const void* address) {
    uint4 v;
    asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(address)
                 : "memory");
    return v;
}

__device__ __forceinline__ void st_relaxed_sys_u4(void* address, uint4 v) {
    asm volatile("st.relaxed.sys.global.v4.b32 [%0], {%1,%2,%3,%4};" ::"l"(address), "r"(v.x), "r"(v.y), "r"(v.z),
                 "r"(v.w)
                 : "memory");
}

__device__ __forceinline__ uint2 ld_relaxed_sys_u2(const void* address) {
    uint2 v;
    asm volatile("ld.relaxed.sys.global.v2.b32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(address) : "memory");
    return v;
}

__device__ __forceinline__ void st_relaxed_sys_u2(void* address, uint2 v) {
    asm volatile("st.relaxed.sys.global.v2.b32 [%0], {%1,%2};" ::"l"(address), "r"(v.x), "r"(v.y) : "memory");
}

__device__ __forceinline__ uint4 ld_cg_u4(const void* address) {
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(address)
                 : "memory");
    return v;
}

__device__ __forceinline__ uint2 ld_cg_u2(const void* address) {
    uint2 v;
    asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(address) : "memory");
    return v;
}

__device__ __forceinline__ uint2 multimem_sum_bf16_4(const void* address) {
    uint2 v;
    asm volatile("multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v2.bf16x2 {%0,%1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(address)
                 : "memory");
    return v;
}

__device__ __forceinline__ float4 multimem_sum_f32_4(const void* address) {
    float4 v;
    asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(address)
                 : "memory");
    return v;
}

__device__ __forceinline__ uint4 multimem_sum_bf16_8(const void* address) {
    uint4 v;
    asm volatile("multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(address)
                 : "memory");
    return v;
}

__device__ __forceinline__ void multimem_st_u4(void* address, uint4 v) {
    asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1,%2,%3,%4};" ::"l"(address), "r"(v.x), "r"(v.y),
                 "r"(v.z), "r"(v.w)
                 : "memory");
}

// ------------------------------------------------------------ Lamport markers

inline constexpr std::uint32_t kLamportEmpty = 0xffffffffu;

__device__ __forceinline__ uint2 lamport_encode_bf16(uint2 v) {
    constexpr std::uint32_t kNan = 0x7fff7fffu;
    v.x = v.x == kLamportEmpty ? kNan : v.x;
    v.y = v.y == kLamportEmpty ? kNan : v.y;
    return v;
}

__device__ __forceinline__ uint4 lamport_encode_bf16_u4(uint4 v) {
    constexpr std::uint32_t kNan = 0x7fff7fffu;
    v.x = v.x == kLamportEmpty ? kNan : v.x;
    v.y = v.y == kLamportEmpty ? kNan : v.y;
    v.z = v.z == kLamportEmpty ? kNan : v.z;
    v.w = v.w == kLamportEmpty ? kNan : v.w;
    return v;
}

__device__ __forceinline__ uint4 lamport_encode_f32(uint4 v) {
    constexpr std::uint32_t kNan = 0x7fffffffu;
    v.x = v.x == kLamportEmpty ? kNan : v.x;
    v.y = v.y == kLamportEmpty ? kNan : v.y;
    v.z = v.z == kLamportEmpty ? kNan : v.z;
    v.w = v.w == kLamportEmpty ? kNan : v.w;
    return v;
}

__device__ __forceinline__ bool lamport_ready_u2(uint2 v) {
    return v.x != kLamportEmpty && v.y != kLamportEmpty;
}

__device__ __forceinline__ bool lamport_ready_u4(uint4 v) {
    return v.x != kLamportEmpty && v.y != kLamportEmpty && v.z != kLamportEmpty && v.w != kLamportEmpty;
}

// ------------------------------------------------------------ bounded wait

__device__ __forceinline__ unsigned long long global_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ const WaitConfig* wait_config(const unsigned char* arena) {
    return arena ? reinterpret_cast<const WaitConfig*>(arena + kWaitConfigOffset) : nullptr;
}

static __device__ __noinline__ void wait_timeout(const unsigned char* arena, WaitTag tag, int rank, std::uint32_t e,
                                                 std::uint32_t a, std::uint32_t b, std::uint32_t c,
                                                 unsigned long long now, unsigned long long waited) {
    const auto* config = wait_config(arena);
    if (config && config->fault) {
        WaitFault* fault = config->fault;
        if (atomicCAS_system(&fault->state, 0u, WaitFault::kWriting) != 0u) return;
        fault->tag = tag;
        fault->rank = rank;
        fault->cta = blockIdx.x + blockIdx.y * gridDim.x + blockIdx.z * gridDim.x * gridDim.y;
        fault->thread = threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * blockDim.x * blockDim.y;
        fault->e = e;
        fault->a = a;
        fault->b = b;
        fault->c = c;
        fault->globaltimer_ns = now;
        fault->waited_ns = waited;
        __threadfence_system();
        st_release_sys(&fault->state, WaitFault::kReady);
        __threadfence_system();
    }
    __trap();
}

struct SpinWatch {
    unsigned long long start = 0;
    std::uint32_t polls = 0;

    template <class Report>
    __device__ __forceinline__ void check(const unsigned char* arena, Report report) {
        if ((++polls & 1023u) != 0) return;
        const unsigned long long now = global_ns();
        if (start == 0) {
            start = now;
            return;
        }
        const unsigned long long elapsed = now - start;
        const auto* config = wait_config(arena);
        const std::uint64_t limit = config ? config->timeout_ns : 0;
        if (elapsed >= (limit ? limit : kDefaultWaitTimeoutNs)) {
            report(now, elapsed);
        }
    }
};

__device__ __forceinline__ bool reached(std::uint32_t flag, std::uint32_t epoch) {
    return static_cast<std::int32_t>(flag - epoch) >= 0;
}

template <WaitTag Tag>
__device__ __forceinline__ void wait_flag(const std::uint32_t* flag, const unsigned char* arena, int rank, int peer,
                                          std::uint32_t slot, std::uint32_t e, const std::uint32_t* epoch) {
    SpinWatch watch;
    for (;;) {
        const std::uint32_t seen = ld_acquire_sys(flag);
        if (reached(seen, e)) return;
        watch.check(arena, [&](unsigned long long now, unsigned long long elapsed) {
            const std::uint32_t a = Tag == kWaitSlot ? slot : static_cast<std::uint32_t>(peer);
            std::uint32_t c = 0;
            if constexpr (Tag == kWaitRank) c = epoch ? ld_relaxed_gpu(epoch) : 0u;
            if constexpr (Tag == kWaitSlot)
                c = (static_cast<std::uint32_t>(peer) << 24) | ((epoch ? ld_relaxed_gpu(epoch) : 0u) & 0xffffffu);
            wait_timeout(arena, Tag, rank, e, a, seen, c, now, elapsed);
        });
    }
}

template <WaitTag Tag, int Tp>
__device__ __forceinline__ void watch_inbox(SpinWatch& watch, const PartialSource& s, std::uint32_t e,
                                            std::uint32_t row, int slice, const bool (&ready)[Tp]) {
    const unsigned char* arena = s.arena[s.rank];
    watch.check(arena, [&](unsigned long long now, unsigned long long elapsed) {
#pragma unroll
        for (int q = 0; q < Tp; ++q) {
            if (ready[q]) continue;
            wait_timeout(arena, Tag, s.rank, e, static_cast<std::uint32_t>(q), row, static_cast<std::uint32_t>(slice),
                         now, elapsed);
            break;
        }
    });
}

// ------------------------------------------------------------ epoch & flags

__device__ __forceinline__ std::uint32_t read_epoch(const PartialSource& s) {
    return ld_relaxed_gpu(s.epoch) + 1u;
}

__device__ __forceinline__ void arrive(const PartialSource& s, std::uint32_t ctas, std::uint32_t e) {
    __threadfence();
    const std::uint32_t seen = atomicAdd(s.ticket, 1u);
    if (seen == ctas - 1u) {
        atomicExch(s.ticket, 0u);
        __threadfence();
        atomicExch(s.epoch, e);
    }
}

template <int Tp>
__device__ __forceinline__ void rank_handshake(const PartialSource& s, int thread, std::uint32_t e) {
    if (thread < Tp && thread != s.rank) {
        st_release_sys(s.rank_flags[thread] + s.rank * kFlagStride, e);
        wait_flag<kWaitRank>(s.rank_flags[s.rank] + thread * kFlagStride, s.arena[s.rank], s.rank, thread, 0, e,
                             s.epoch);
    }
}

template <int Tp>
__device__ __forceinline__ void publish_slot(const PartialSource& s, int thread, std::uint32_t slot, std::uint32_t e) {
    if (thread < Tp && thread != s.rank) {
        st_release_sys(s.cta_flags[thread] + static_cast<std::size_t>(slot) * kMaxTp + s.rank, e);
    }
}

template <int Tp>
__device__ __forceinline__ void publish_slot_all_ranks(const PartialSource& s, int thread, std::uint32_t slot,
                                                       std::uint32_t e) {
    if (thread < Tp) {
        st_release_sys(s.cta_flags[thread] + static_cast<std::size_t>(slot) * kMaxTp + s.rank, e);
    }
}

template <int Tp>
__device__ __forceinline__ void await_slot(const PartialSource& s, int thread, std::uint32_t slot, std::uint32_t e) {
    if (thread < Tp && thread != s.rank) {
        const std::uint32_t* flag = s.cta_flags[s.rank] + static_cast<std::size_t>(slot) * kMaxTp + thread;
        wait_flag<kWaitSlot>(flag, s.arena[s.rank], s.rank, thread, slot, e, s.epoch);
    }
}

__device__ __forceinline__ void await_slot_pair_from_rank(const PartialSource& s, int thread, std::uint32_t slot_even,
                                                          int peer, std::uint32_t e) {
    if (thread < 2) {
        const std::uint32_t target_slot = slot_even + static_cast<std::uint32_t>(thread);
        const std::uint32_t* flag = s.cta_flags[s.rank] + static_cast<std::size_t>(target_slot) * kMaxTp + peer;
        wait_flag<kWaitSlot>(flag, s.arena[s.rank], s.rank, peer, target_slot, e, s.epoch);
    }
}

__device__ __forceinline__ void await_slot_quad_from_rank(const PartialSource& s, int thread, std::uint32_t slot_quad,
                                                          int peer, std::uint32_t e) {
    if (thread < 4) {
        const std::uint32_t target_slot = slot_quad + static_cast<std::uint32_t>(thread);
        const std::uint32_t* flag = s.cta_flags[s.rank] + static_cast<std::size_t>(target_slot) * kMaxTp + peer;
        wait_flag<kWaitSlot>(flag, s.arena[s.rank], s.rank, peer, target_slot, e, s.epoch);
    }
}

// Rank-order FP32 sum with single BF16 rounding (4 dims per lane).
template <int Tp>
__device__ __forceinline__ void rank_order_sum_4(const float (&v)[Tp][4], float (&y)[4]) {
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        float sum = v[0][d];
#pragma unroll
        for (int q = 1; q < Tp; ++q) sum = __fadd_rn(sum, v[q][d]);
        y[d] = round_bf16(sum);
    }
}

// Rank-order FP32 sum with single BF16 rounding (8 dims per lane).
template <int Tp>
__device__ __forceinline__ void rank_order_sum_8(const float (&v)[Tp][8], float (&y)[8]) {
#pragma unroll
    for (int d = 0; d < 8; ++d) {
        float sum = v[0][d];
#pragma unroll
        for (int q = 1; q < Tp; ++q) sum = __fadd_rn(sum, v[q][d]);
        y[d] = round_bf16(sum);
    }
}

}  // namespace keel_deepseek_v41::mhc::xchg
