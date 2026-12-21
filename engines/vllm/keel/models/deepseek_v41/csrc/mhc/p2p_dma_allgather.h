#pragma once

// Zero-SM, deadlock-free single-node NVLink AllGather using multi-CE full-duplex
// hardware Copy Engine DMA (one push stream per remote peer + dedicated drain
// stream) + CUDA Driver stream memory ops (cuStreamWriteValue32 / cuStreamWaitValue32).
//
// Because neither transfers nor cross-rank waits occupy any SMs, this primitive
// can execute concurrently on side streams (Vision DDP, Engram WKV) alongside
// SM-resident main-stream collectives (mHC P2P) without SM-starvation deadlock.

#include "mhc_peer_memory.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>

namespace keel_deepseek_v41::mhc {

class P2pDmaAllGatherContext {
public:
    static constexpr int kSlots = 4;
    static constexpr std::size_t kFlagStride = 64;
    static constexpr std::size_t kHeaderBytes = 4096;  // 4 * 8 * 64 ready + 4 * 8 * 64 ack

    P2pDmaAllGatherContext(int rank, int tp, std::size_t chunk_bytes);
    ~P2pDmaAllGatherContext();
    P2pDmaAllGatherContext(const P2pDmaAllGatherContext&) = delete;
    P2pDmaAllGatherContext& operator=(const P2pDmaAllGatherContext&) = delete;

    std::size_t blob_bytes() const;
    int export_blob(unsigned char* blob);
    int import_blobs(const unsigned char* blobs);
    int close_imports();

    cudaError_t all_gather(const void* send_ptr, void* recv_ptr, std::size_t bytes_per_rank, cudaStream_t stream);

    bool ready() const { return ready_; }
    const std::string& error() const { return error_; }
    int rank() const { return rank_; }
    int tp() const { return tp_; }
    int device() const { return device_; }
    std::size_t chunk_bytes() const { return chunk_bytes_; }

private:
    int fail(const std::string& message);

    std::size_t ready_flag_offset(int slot, int src_rank) const {
        return (static_cast<std::size_t>(slot) * peer::kMaxRanks + static_cast<std::size_t>(src_rank)) * kFlagStride;
    }
    std::size_t ack_flag_offset(int slot, int dst_rank) const {
        return 2048u +
               (static_cast<std::size_t>(slot) * peer::kMaxRanks + static_cast<std::size_t>(dst_rank)) * kFlagStride;
    }
    std::size_t payload_offset(int slot, int src_rank) const {
        return kHeaderBytes +
               (static_cast<std::size_t>(slot) * static_cast<std::size_t>(tp_) + static_cast<std::size_t>(src_rank)) *
                   chunk_bytes_;
    }

    int rank_ = 0;
    int tp_ = 1;
    int device_ = -1;
    std::size_t chunk_bytes_ = 0;
    std::size_t arena_bytes_ = 0;
    std::uint32_t epoch_ = 0;
    std::uint64_t total_chunks_ = 0;
    bool ready_ = false;
    bool closing_ = false;
    bool imports_closed_ = false;
    std::string error_;
    unsigned char* arena_ = nullptr;
    cudaStream_t push_streams_[peer::kMaxRanks]{};
    cudaStream_t drain_stream_ = nullptr;
    cudaEvent_t ev_start_ = nullptr;
    cudaEvent_t ev_push_done_[peer::kMaxRanks]{};
    cudaEvent_t ev_drain_done_ = nullptr;
    peer::detail::PeerMappings peers_;
};

}  // namespace keel_deepseek_v41::mhc
