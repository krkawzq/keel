#pragma once

// Shared Hopper SM90a shared-memory addressing, TMA barrier/load primitives,
// PDL helpers, and opt-in cross-module timeline instrumentation.

// --------------------------------------------------------------------------
// Shared memory address & proxy fence helpers
// --------------------------------------------------------------------------

#include <cuda_runtime.h>

#include <cstdint>

namespace deepseek_v41::kernels::sm90a {

// The pointer addresses shared memory in the calling CTA.
__device__ __forceinline__ std::uint32_t shared_address(const void* pointer) {
    return static_cast<std::uint32_t>(__cvta_generic_to_shared(pointer));
}

// Publish this thread's generic shared-memory stores to the async proxy.
// The caller orders producer and consumer threads separately.
__device__ __forceinline__ void fence_proxy_async_shared() {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

}  // namespace deepseek_v41::kernels::sm90a

// --------------------------------------------------------------------------
// TMA mbarrier, bulk 2D tensor loads, and PDL griddepcontrol primitives
// --------------------------------------------------------------------------

#include <cuda.h>

namespace deepseek_v41::kernels::sm90a {

// A transaction barrier in shared memory. One thread initializes it before
// the CTA synchronizes; waiters track the phase parity themselves.
__device__ __forceinline__ void mbarrier_init(std::uint64_t* barrier, std::uint32_t arrivals) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(shared_address(barrier)), "r"(arrivals));
}

// Make barrier initialization visible to the async proxy and other threads.
__device__ __forceinline__ void fence_barrier_init() {
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

__device__ __forceinline__ void mbarrier_arrive_expect_tx(std::uint64_t* barrier, std::uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(shared_address(barrier)), "r"(bytes) : "memory");
}

__device__ __forceinline__ void mbarrier_wait(std::uint64_t* barrier, std::uint32_t parity) {
    asm volatile(
        "{\n"
        ".reg .pred done;\n"
        "wait:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1;\n"
        "@!done bra wait;\n"
        "}\n" :: "r"(shared_address(barrier)), "r"(parity) : "memory");
}

__device__ __forceinline__ void prefetch_tensor_map(const CUtensorMap* map) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(map) : "memory");
}

// Loads a 2D box at (inner, outer) element coordinates; completion is
// counted in bytes on the barrier.
__device__ __forceinline__ void tma_load_2d(void* destination, const CUtensorMap* map, std::uint64_t* barrier,
                                            int inner, int outer) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
        " [%0], [%1, {%3, %4}], [%2];"
        :: "r"(shared_address(destination)), "l"(map), "r"(shared_address(barrier)), "r"(inner), "r"(outer)
        : "memory");
}

// Programmatic dependent launch. Work before the wait must not read data the
// preceding grid produces or write data it consumes.
__device__ __forceinline__ void wait_prerequisite_grid() {
    asm volatile("griddepcontrol.wait;" ::: "memory");
}

// Loads of grid-independent data (weights, scales) issued before
// wait_prerequisite_grid. Plain ld.global: ptxas may sink __ldg and
// non-coherent loads below the wait. Check the SASS when adding call sites.
__device__ __forceinline__ uint2 prefetch_global_v2(const void* address) {
    uint2 value;
    asm volatile("ld.global.v2.u32 {%0, %1}, [%2];" : "=r"(value.x), "=r"(value.y) : "l"(address));
    return value;
}

__device__ __forceinline__ uint4 prefetch_global_v4(const void* address) {
    uint4 value;
    asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w) : "l"(address));
    return value;
}

__device__ __forceinline__ std::uint32_t prefetch_global_u32(const void* address) {
    std::uint32_t value;
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(value) : "l"(address));
    return value;
}

__device__ __forceinline__ std::uint8_t prefetch_global_u8(const void* address) {
    std::uint16_t value;
    asm volatile("ld.global.u8 %0, [%1];" : "=h"(value) : "l"(address));
    return static_cast<std::uint8_t>(value);
}

__device__ __forceinline__ void allow_dependent_grid() {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

}  // namespace deepseek_v41::kernels::sm90a

// --------------------------------------------------------------------------
// Optional cross-module launch timeline instrumentation (DEEPSEEK_V41_TIMELINE)
// --------------------------------------------------------------------------

// Cross-module launch timeline: %globaltimer stamps at four points of every PDL kernel on the layer
// chain, so a trace can relate one kernel's trigger to the next kernel's residency across modules.
//
// Everything below is compiled only with DEEPSEEK_V41_TIMELINE. Without it the marks expand to nothing and no
// symbol is emitted, so default builds are unchanged. Names use the DEEPSEEK_V41_TL_ / g_deepseek_v41_timeline
// prefix so this switch can be on together with module-private tracers (e.g. DEEPSEEK_V41_SPARSE_MLA_TRACE).
//
// Recording: a mark appends {kernel id, phase, time} to one device event list. Only thread 0 of block
// (0,0,0) records (DEEPSEEK_V41_TL_MARK), or the single thread the caller guarantees (DEEPSEEK_V41_TL_MARK_ONE), so a
// launch contributes at most one event per phase. Launches of one kernel id are stream-ordered, so
// the k-th event of a phase belongs to the k-th launch of that id; the reader pairs them in order.

#include <cstdint>

namespace deepseek_v41::timeline {

// Phase numbers shared with the junction timeline table.
enum Phase : std::uint32_t {
    kEntry = 0,      // first statement of the kernel body
    kWaited = 11,    // right after griddepcontrol.wait returned
    kTriggered = 6,  // right next to griddepcontrol.launch_dependents
    kExit = 9,       // last statement of the kernel body
};

// Kernel ids. Append only; a module adds its own entry when it adds marks.
enum Kernel : std::uint32_t {
    kSwaKv = 1,
    kQProjection = 2,
    kSparseMla = 3,
    kOutputProjection = 4,  // wo_a and wo_b launches of the same kernel, told apart by order
    kRouter = 5,
    kRouterTail = 6,
    kRouterSplit = 7,
    kExperts = 8,
    kSharedW13 = 9,
    kSharedW2 = 10,
    kCombine = 11,
    kKernelIds = 32,
};

struct Event {
    std::uint32_t kernel;
    std::uint32_t phase;
    std::uint64_t ns;
};

// Device buffer bound by the measuring host: a u32 event count followed by `capacity` events.
struct List {
    std::uint32_t* count = nullptr;
    Event* events = nullptr;
    std::uint32_t capacity = 0;
};

}  // namespace deepseek_v41::timeline

#if defined(DEEPSEEK_V41_TIMELINE) && defined(__CUDACC__)

#include <cuda_runtime.h>

#include <vector>

namespace deepseek_v41::timeline {

// One registry of per-translation-unit binders: without relocatable device code each .cu file owns
// its copy of the device list, so binding walks every copy.
using Binder = cudaError_t (*)(const List&);
inline std::vector<Binder>& binders() {
    static std::vector<Binder> all;
    return all;
}

// Points every translation unit's device list at `list` (zero `count` before each replay).
inline cudaError_t bind(const List& list) {
    for (auto* binder : binders()) {
        if (const cudaError_t status = binder(list); status != cudaSuccess) return status;
    }
    return cudaSuccess;
}

namespace {
__device__ List g_deepseek_v41_timeline;
struct Registrar {
    Registrar() {
        binders().push_back([](const List& list) { return cudaMemcpyToSymbol(g_deepseek_v41_timeline, &list, sizeof list); });
    }
};
const Registrar g_deepseek_v41_timeline_registrar;
}  // namespace

__device__ __forceinline__ void record(std::uint32_t kernel, std::uint32_t phase) {
    const List list = g_deepseek_v41_timeline;
    if (list.count == nullptr) return;
    std::uint64_t now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now) : : "memory");
    const std::uint32_t slot = atomicAdd(list.count, 1u);
    if (slot < list.capacity) list.events[slot] = Event{kernel, phase, now};
}

}  // namespace deepseek_v41::timeline

#define DEEPSEEK_V41_TL_MARK(kernel, phase)                                                                  \
    do {                                                                                              \
        if ((blockIdx.x | blockIdx.y | blockIdx.z | threadIdx.x | threadIdx.y | threadIdx.z) == 0)  \
            ::deepseek_v41::timeline::record(::deepseek_v41::timeline::kernel, ::deepseek_v41::timeline::phase);           \
    } while (0)
#define DEEPSEEK_V41_TL_MARK_ONE(kernel, phase) ::deepseek_v41::timeline::record(::deepseek_v41::timeline::kernel, ::deepseek_v41::timeline::phase)

#else

#define DEEPSEEK_V41_TL_MARK(kernel, phase) \
    do {                             \
    } while (0)
#define DEEPSEEK_V41_TL_MARK_ONE(kernel, phase) \
    do {                                 \
    } while (0)

#endif
