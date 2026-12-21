#pragma once

// Bounded spin-wait diagnostics shared by mHC (Oneshot / Exchange) and Spec
// (Head-Exchange) NVLink TP kernels.
//
// Timeout writes a fault record into host-mapped pinned memory before trapping
// so the host can inspect diagnostics even after a sticky CUDA error.

#include <cuda_runtime.h>

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <string>

namespace keel_deepseek_v41::mhc {

inline constexpr std::uint64_t kDefaultWaitTimeoutNs = 60'000'000'000ull;
inline constexpr std::size_t kWaitConfigOffset = 3584;
inline constexpr std::size_t kWaitHeaderBytes = 4096;

enum WaitTag : std::uint32_t {
    kWaitRank = 4,           // a = peer, b = flag seen, c = local epoch
    kWaitSlot = 5,           // a = slot, b = flag seen, c = peer << 24 | (local epoch & 0xffffff)
    kWaitLamport = 6,        // a = peer, b = row, c = chunk
    kWaitBarrier = 8,        // a = peer, b = flag seen
    kWaitOneshot = 9,        // a = peer, b = row, c = chunk (e is this region's use count + 1)
    kWaitHeadExchange = 16,  // output head / sampling (score, id) exchange
};

struct WaitFault {
    static constexpr std::uint32_t kWriting = 1;
    static constexpr std::uint32_t kReady = 0x4a574654u;  // "JWFT"
    std::uint32_t state, tag, rank, cta, thread, e, a, b, c;
    std::uint64_t globaltimer_ns, waited_ns;
};

struct WaitConfig {
    std::uint64_t timeout_ns;
    WaitFault* fault;
};
static_assert(kWaitConfigOffset + sizeof(WaitConfig) <= kWaitHeaderBytes);

// Empty until a device publishes its first timeout. Safe after a CUDA trap.
inline std::string format_wait_fault(const WaitFault* fault) {
    if (!fault || __atomic_load_n(&fault->state, __ATOMIC_ACQUIRE) != WaitFault::kReady) return {};
    const char* tag = "unknown";
    std::uint32_t peer = fault->a;
    std::int64_t slot = -1;
    switch (fault->tag) {
        case kWaitRank: tag = "rank"; break;
        case kWaitSlot: tag = "slot"; peer = fault->c >> 24; slot = fault->a; break;
        case kWaitLamport: tag = "lamport"; slot = fault->b; break;
        case kWaitBarrier: tag = "device-barrier"; break;
        case kWaitOneshot: tag = "oneshot"; slot = fault->b; break;
        case kWaitHeadExchange: tag = "head-exchange"; slot = fault->b; break;
    }
    char line[320];
    std::snprintf(
        line, sizeof(line),
        "WAIT_FAULT tag=%s rank=%u cta=%u thread=%u peer=%u slot=%lld epoch=%u a=%u b=%u c=%u "
        "globaltimer_ns=%llu waited_ns=%llu",
        tag, fault->rank, fault->cta, fault->thread, peer, static_cast<long long>(slot),
        fault->e, fault->a, fault->b, fault->c,
        static_cast<unsigned long long>(fault->globaltimer_ns),
        static_cast<unsigned long long>(fault->waited_ns));
    return line;
}

namespace wait_detail {

// A pinned page remains readable by the host after a sticky CUDA error,
// when copying diagnostic state from device memory would fail.
class WaitFaultPage {
public:
    WaitFaultPage() = default;
    ~WaitFaultPage() {
        if (!host_) return;
        int prev = -1;
        const bool saved = (cudaGetDevice(&prev) == cudaSuccess);
        if (device_id_ >= 0 && cudaSetDevice(device_id_) == cudaSuccess) {
            cudaFreeHost(host_);
        } else {
            cudaFreeHost(host_);
        }
        if (saved && prev >= 0 && prev != device_id_) {
            (void)cudaSetDevice(prev);
        }
        host_ = nullptr;
        device_ = nullptr;
    }
    WaitFaultPage(const WaitFaultPage&) = delete;
    WaitFaultPage& operator=(const WaitFaultPage&) = delete;

    cudaError_t initialize(unsigned char* arena) {
        if (const auto status = cudaGetDevice(&device_id_); status != cudaSuccess) return status;
        void* host = nullptr;
        const auto allocated = cudaHostAlloc(&host, 4096, cudaHostAllocMapped | cudaHostAllocPortable);
        if (allocated != cudaSuccess) return allocated;
        std::memset(host, 0, 4096);
        host_ = new (host) WaitFault{};
        void* device = nullptr;
        const auto mapped = cudaHostGetDevicePointer(&device, host, 0);
        if (mapped != cudaSuccess) return mapped;
        device_ = static_cast<WaitFault*>(device);

        std::uint64_t ns = 0;
        const char* ms = std::getenv("KEEL_MHC_WAIT_TIMEOUT_MS");
        if (!ms || !*ms) ms = std::getenv("DEEPSEEK_V41_JUNCTION_WAIT_TIMEOUT_MS");
        if (ms && *ms >= '0' && *ms <= '9') {
            errno = 0;
            char* end = nullptr;
            const auto value = std::strtoull(ms, &end, 10);
            if (*end == '\0' && errno == 0 &&
                value <= std::numeric_limits<std::uint64_t>::max() / 1'000'000) {
                ns = value * 1'000'000;
            }
        }
        return set_timeout(arena, ns);
    }

    cudaError_t set_timeout(unsigned char* arena, std::uint64_t ns) {
        if (!arena || !device_) return cudaErrorInvalidValue;
        const WaitConfig config{ns, device_};
        const auto copied =
            cudaMemcpy(arena + kWaitConfigOffset, &config, sizeof(config), cudaMemcpyHostToDevice);
        return copied == cudaSuccess ? cudaStreamSynchronize(nullptr) : copied;
    }

    const WaitFault* fault() const { return host_; }

private:
    int device_id_ = -1;
    WaitFault* host_ = nullptr;
    WaitFault* device_ = nullptr;
};

}  // namespace wait_detail
}  // namespace keel_deepseek_v41::mhc
