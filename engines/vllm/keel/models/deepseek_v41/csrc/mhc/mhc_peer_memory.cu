#include "mhc_peer_memory.h"

#include <cuda.h>

#include <sys/stat.h>
#include <unistd.h>

#include <cstdio>
#include <cstring>
#include <limits>

namespace keel_deepseek_v41::mhc::peer {

DeviceGuard::DeviceGuard(int device) {
    status_ = cudaGetDevice(&previous_);
    if (status_ == cudaSuccess && previous_ != device) {
        status_ = cudaSetDevice(device);
        switched_ = status_ == cudaSuccess;
    }
}

DeviceGuard::~DeviceGuard() {
    if (switched_) cudaSetDevice(previous_);
}

namespace {

bool same_process(const detail::BufferBlob& a, const detail::BufferBlob& b) {
    return a.pid == b.pid && a.pid_namespace == b.pid_namespace;
}

cudaError_t enable_peer_access(int device) {
    const auto status = cudaDeviceEnablePeerAccess(device, 0);
    if (status == cudaErrorPeerAccessAlreadyEnabled) {
        cudaGetLastError();
        return cudaSuccess;
    }
    return status;
}

}  // namespace

namespace detail {

RankStatus rank_status(int rank, const std::string& error) {
    RankStatus status{};
    status.rank = rank;
    std::snprintf(status.error, sizeof(status.error), "%s", error.c_str());
    return status;
}

std::string rank_error(const RankStatus& status, int expected_rank) {
    const std::string rank = "rank " + std::to_string(expected_rank);
    if (status.rank != expected_rank) return rank + ": blob rank mismatch";
    if (status.error[0]) return rank + ": " + std::string(status.error, strnlen(status.error, sizeof(status.error)));
    return {};
}

cudaError_t allocate_buffer(unsigned char** local, std::size_t bytes) {
    constexpr std::size_t alignment = 2 * 1024 * 1024;
    if (bytes > std::numeric_limits<std::size_t>::max() - (alignment - 1)) return cudaErrorInvalidValue;
    // Allocate at 2 MiB granularity so CUDA IPC handles map an exact backing block.
    const auto rounded = bytes == 0 ? alignment : (bytes + alignment - 1) & ~(alignment - 1);
    return cudaMalloc(local, rounded);
}

BufferBlob describe_buffer(int rank, int tp, int device, const void* local, std::size_t bytes,
                           const std::string& error) {
    BufferBlob blob{};
    blob.magic = BufferBlob::kMagic;
    blob.tp = tp;
    blob.device = device;
    blob.bytes = bytes;
    blob.status = rank_status(rank, error);
    if (!error.empty()) return blob;
    if (!local) {
        blob.status = rank_status(rank, "no local buffer");
        return blob;
    }
    struct stat ns{};
    if (stat("/proc/self/ns/pid", &ns) != 0) {
        blob.status = rank_status(rank, "cannot identify the local PID namespace");
        return blob;
    }
    blob.pid = static_cast<std::uint64_t>(getpid());
    blob.pid_namespace = ns.st_ino;
    blob.address = reinterpret_cast<std::uintptr_t>(local);
    const DeviceGuard guard(device);
    if (guard.status() != cudaSuccess) {
        blob.status = rank_status(rank, std::string("select device: ") + cudaGetErrorString(guard.status()));
        return blob;
    }
    CUdeviceptr base = 0;
    std::size_t allocation_bytes = 0;
    const auto result = cuMemGetAddressRange(&base, &allocation_bytes, blob.address);
    if (result != CUDA_SUCCESS) {
        const char* reason = nullptr;
        cuGetErrorString(result, &reason);
        blob.status = rank_status(rank, std::string("cuMemGetAddressRange: ") + (reason ? reason : "unknown driver error"));
        return blob;
    }
    if (!base || base > blob.address || blob.address - base >= allocation_bytes ||
        bytes > allocation_bytes - (blob.address - base)) {
        blob.status = rank_status(rank, "buffer lies outside its CUDA allocation");
        return blob;
    }
    blob.allocation_bytes = allocation_bytes;
    blob.offset = blob.address - base;
    blob.ipc_status = cudaIpcGetMemHandle(&blob.ipc, reinterpret_cast<void*>(base));
    if (blob.ipc_status != cudaSuccess) cudaGetLastError();
    return blob;
}

std::string PeerMappings::validate(const BufferBlob* all, int tp, std::size_t bytes) {
    for (int q = 0; q < tp; ++q) {
        if (all[q].magic != BufferBlob::kMagic) return "rank " + std::to_string(q) + ": invalid buffer blob";
        if (auto error = rank_error(all[q].status, q); !error.empty()) return error;
    }
    for (int q = 0; q < tp; ++q) {
        if (all[q].tp != tp || all[q].bytes != bytes || !all[q].address ||
            all[q].offset >= all[q].allocation_bytes || all[q].offset >= all[q].address ||
            all[q].bytes > all[q].allocation_bytes - all[q].offset)
            return "rank " + std::to_string(q) + ": incompatible buffer layout";
    }

    in_process_ = true;
    for (int q = 1; q < tp; ++q) in_process_ &= same_process(all[0], all[q]);
    for (int q = 0; q < tp; ++q) {
        if (in_process_ && all[q].offset != 0)
            return "rank " + std::to_string(q) + ": in-process buffer is not an allocation base";
        if (!in_process_ && all[q].ipc_status != cudaSuccess)
            return "rank " + std::to_string(q) + ": cudaIpcGetMemHandle: " + cudaGetErrorString(all[q].ipc_status);
        for (int p = 0; p < q; ++p) {
            if (!in_process_ && same_process(all[p], all[q])) return "mixed rank group across processes";
            if (in_process_ && all[p].device == all[q].device) return "multiple ranks on the same CUDA device";
        }
    }
    return {};
}

std::string PeerMappings::open(const BufferBlob* all, int rank, int tp) {
    pointers_[rank] = reinterpret_cast<unsigned char*>(all[rank].address);
    for (int q = 0; q < tp; ++q) {
        if (q == rank) continue;
        const auto& remote = all[q];
        if (in_process_) {
            auto* address = reinterpret_cast<unsigned char*>(remote.address);
            cudaPointerAttributes attributes{};
            const auto queried = cudaPointerGetAttributes(&attributes, address);
            if (queried != cudaSuccess)
                return "cudaPointerGetAttributes for rank " + std::to_string(q) + ": " + cudaGetErrorString(queried);
            if (attributes.devicePointer) {
                pointers_[q] = static_cast<unsigned char*>(attributes.devicePointer);
                continue;
            }
            const auto status = enable_peer_access(remote.device);
            if (status != cudaSuccess)
                return "cudaDeviceEnablePeerAccess for rank " + std::to_string(q) + ": " + cudaGetErrorString(status);
            pointers_[q] = address;
        } else {
            void* pointer = nullptr;
            const auto status = cudaIpcOpenMemHandle(&pointer, remote.ipc, cudaIpcMemLazyEnablePeerAccess);
            if (status != cudaSuccess)
                return "cudaIpcOpenMemHandle for rank " + std::to_string(q) + ": " + cudaGetErrorString(status);
            ipc_bases_[q] = pointer;
            pointers_[q] = static_cast<unsigned char*>(pointer) + remote.offset;
        }
    }
    return {};
}

std::string PeerMappings::close() {
    std::string error;
    for (int q = 0; q < kMaxRanks; ++q) {
        pointers_[q] = nullptr;
        if (!ipc_bases_[q]) continue;
        const auto status = cudaIpcCloseMemHandle(ipc_bases_[q]);
        if (status == cudaSuccess) {
            ipc_bases_[q] = nullptr;
        } else if (error.empty()) {
            error = "cudaIpcCloseMemHandle for rank " + std::to_string(q) + ": " + cudaGetErrorString(status);
        }
    }
    return error;
}

}  // namespace detail
}  // namespace keel_deepseek_v41::mhc::peer

#include "mhc_k5_prequant.cuh"
