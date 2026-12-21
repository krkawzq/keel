#pragma once

// Minimal device-side bounded spin-wait and timeout fault publisher for HX.

#include "common/mhc_wait.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace deepseek_v41::kernels::sm90a::junction {
using keel_deepseek_v41::mhc::kDefaultWaitTimeoutNs;
using keel_deepseek_v41::mhc::kWaitConfigOffset;
using keel_deepseek_v41::mhc::kWaitHeaderBytes;
using keel_deepseek_v41::mhc::kWaitHeadExchange;
using keel_deepseek_v41::mhc::WaitConfig;
using keel_deepseek_v41::mhc::WaitFault;
using keel_deepseek_v41::mhc::WaitTag;
}  // namespace deepseek_v41::kernels::sm90a::junction

namespace deepseek_v41::kernels::sm90a::junction::xchg {

__device__ __forceinline__ void st_release_sys(std::uint32_t* address, std::uint32_t value) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(address), "r"(value) : "memory");
}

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

// Counts failed polls on the hot path; reads the timer and timeout config once per 1024 polls.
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
            report(true, now, elapsed);
        }
    }
};

}  // namespace deepseek_v41::kernels::sm90a::junction::xchg
