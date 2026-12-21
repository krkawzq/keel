#pragma once

// Peer memory mapping helpers supporting both multi-process CUDA IPC and
// in-process UVA peer access across TP ranks.

#include "mhc_types.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>

namespace keel_deepseek_v41::mhc::peer {

inline constexpr int kMaxRanks = kMaxTp;

class DeviceGuard {
public:
    explicit DeviceGuard(int device);
    ~DeviceGuard();
    DeviceGuard(const DeviceGuard&) = delete;
    DeviceGuard& operator=(const DeviceGuard&) = delete;
    cudaError_t status() const { return status_; }

private:
    int previous_ = -1;
    bool switched_ = false;
    cudaError_t status_ = cudaSuccess;
};

namespace detail {

struct RankStatus {
    std::int32_t rank;
    char error[192];
};

RankStatus rank_status(int rank, const std::string& error);
std::string rank_error(const RankStatus& status, int expected_rank);

inline constexpr std::size_t kAppBytes = 64;

struct BufferBlob {
    static constexpr std::uint32_t kMagic = 0x50534233u;
    std::uint32_t magic;
    RankStatus status;
    std::int32_t tp, device;
    std::uint64_t bytes, address, pid, pid_namespace;
    std::uint64_t allocation_bytes, offset;
    std::int32_t sm_count, cc_major, cc_minor;
    unsigned char app_data[kAppBytes];
    cudaError_t ipc_status;
    cudaIpcMemHandle_t ipc;
};

cudaError_t allocate_buffer(unsigned char** local, std::size_t bytes);
BufferBlob describe_buffer(int rank, int tp, int device, const void* local, std::size_t bytes,
                           const std::string& error);

class PeerMappings {
public:
    std::string validate(const BufferBlob* all, int tp, std::size_t bytes);
    std::string open(const BufferBlob* all, int rank, int tp);
    std::string close();
    unsigned char* get(int rank) const { return pointers_[rank]; }
    bool in_process() const { return in_process_; }

private:
    unsigned char* pointers_[kMaxRanks]{};
    void* ipc_bases_[kMaxRanks]{};
    bool in_process_ = false;
};

}  // namespace detail
}  // namespace keel_deepseek_v41::mhc::peer
