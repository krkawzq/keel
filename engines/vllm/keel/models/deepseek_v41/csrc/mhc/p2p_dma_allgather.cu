#include "p2p_dma_allgather.h"

#include <cuda.h>

#include <algorithm>
#include <cstring>
#include <vector>

namespace keel_deepseek_v41::mhc {

namespace {

std::size_t align_up(std::size_t n, std::size_t align) { return (n + align - 1u) & ~(align - 1u); }

cudaError_t check_cu(CUresult res, const char* what, std::string* err_out) {
    if (res == CUDA_SUCCESS) return cudaSuccess;
    if (err_out) {
        const char* msg = nullptr;
        cuGetErrorString(res, &msg);
        *err_out = std::string(what) + ": " + (msg ? msg : "unknown CUDA driver error");
    }
    return cudaErrorUnknown;
}

}  // namespace

P2pDmaAllGatherContext::P2pDmaAllGatherContext(int rank, int tp, std::size_t chunk_bytes)
    : rank_(rank), tp_(tp), chunk_bytes_(align_up(std::max<std::size_t>(chunk_bytes, 4096u), 256u)) {
    if (tp < 2 || tp > peer::kMaxRanks) {
        fail("unsupported tp size for P2pDmaAllGatherContext");
        return;
    }
    if (rank < 0 || rank >= tp) {
        fail("rank out of range");
        return;
    }
    const auto dev_status = cudaGetDevice(&device_);
    if (dev_status != cudaSuccess) {
        fail(std::string("cudaGetDevice: ") + cudaGetErrorString(dev_status));
        return;
    }
    int mem_ops = 0;
    const auto attr_res = cuDeviceGetAttribute(&mem_ops, CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V1, device_);
    if (attr_res != CUDA_SUCCESS || mem_ops == 0) {
        fail("CUDA device does not support CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V1");
        return;
    }

    arena_bytes_ = kHeaderBytes + static_cast<std::size_t>(kSlots) * static_cast<std::size_t>(tp_) * chunk_bytes_;
    const auto alloc_status = peer::detail::allocate_buffer(&arena_, arena_bytes_);
    if (alloc_status != cudaSuccess) {
        fail(std::string("allocate_buffer: ") + cudaGetErrorString(alloc_status));
        return;
    }
    const auto zero_status = cudaMemset(arena_, 0, kHeaderBytes);
    if (zero_status != cudaSuccess) {
        fail(std::string("cudaMemset(header): ") + cudaGetErrorString(zero_status));
        return;
    }

    for (int d = 1; d < tp_; ++d) {
        if (auto st = cudaStreamCreateWithFlags(&push_streams_[d], cudaStreamNonBlocking); st != cudaSuccess) {
            fail(std::string("cudaStreamCreateWithFlags(push): ") + cudaGetErrorString(st));
            return;
        }
        if (auto st = cudaEventCreateWithFlags(&ev_push_done_[d], cudaEventDisableTiming); st != cudaSuccess) {
            fail(std::string("cudaEventCreateWithFlags(push_done): ") + cudaGetErrorString(st));
            return;
        }
    }
    if (auto st = cudaStreamCreateWithFlags(&drain_stream_, cudaStreamNonBlocking); st != cudaSuccess) {
        fail(std::string("cudaStreamCreateWithFlags(drain): ") + cudaGetErrorString(st));
        return;
    }
    if (auto st = cudaEventCreateWithFlags(&ev_start_, cudaEventDisableTiming); st != cudaSuccess) {
        fail(std::string("cudaEventCreateWithFlags(start): ") + cudaGetErrorString(st));
        return;
    }
    if (auto st = cudaEventCreateWithFlags(&ev_drain_done_, cudaEventDisableTiming); st != cudaSuccess) {
        fail(std::string("cudaEventCreateWithFlags(drain_done): ") + cudaGetErrorString(st));
        return;
    }

    const auto sync_status = cudaDeviceSynchronize();
    if (sync_status != cudaSuccess) {
        fail(std::string("cudaDeviceSynchronize(init): ") + cudaGetErrorString(sync_status));
        return;
    }
}

P2pDmaAllGatherContext::~P2pDmaAllGatherContext() {
    closing_ = true;
    (void)close_imports();
    const peer::DeviceGuard guard(device_);
    if (ev_start_) {
        cudaEventDestroy(ev_start_);
        ev_start_ = nullptr;
    }
    if (ev_drain_done_) {
        cudaEventDestroy(ev_drain_done_);
        ev_drain_done_ = nullptr;
    }
    for (int d = 0; d < peer::kMaxRanks; ++d) {
        if (ev_push_done_[d]) {
            cudaEventDestroy(ev_push_done_[d]);
            ev_push_done_[d] = nullptr;
        }
        if (push_streams_[d]) {
            cudaStreamDestroy(push_streams_[d]);
            push_streams_[d] = nullptr;
        }
    }
    if (drain_stream_) {
        cudaStreamDestroy(drain_stream_);
        drain_stream_ = nullptr;
    }
    if (arena_) {
        cudaFree(arena_);
        arena_ = nullptr;
    }
}

int P2pDmaAllGatherContext::fail(const std::string& message) {
    if (error_.empty()) error_ = message;
    ready_ = false;
    return -1;
}

std::size_t P2pDmaAllGatherContext::blob_bytes() const { return sizeof(peer::detail::BufferBlob); }

int P2pDmaAllGatherContext::export_blob(unsigned char* blob) {
    if (!blob) return fail("null export blob");
    const auto desc = peer::detail::describe_buffer(rank_, tp_, device_, arena_, arena_bytes_, error_);
    std::memcpy(blob, &desc, sizeof(desc));
    return error_.empty() ? 0 : -1;
}

int P2pDmaAllGatherContext::import_blobs(const unsigned char* blobs) {
    if (!blobs) return fail("null import blobs");
    if (!error_.empty()) return -1;

    std::vector<peer::detail::BufferBlob> all(static_cast<std::size_t>(tp_));
    std::memcpy(all.data(), blobs, static_cast<std::size_t>(tp_) * sizeof(peer::detail::BufferBlob));

    if (auto err = peers_.validate(all.data(), tp_, arena_bytes_); !err.empty()) return fail(err);
    const peer::DeviceGuard guard(device_);
    if (guard.status() != cudaSuccess) {
        return fail(std::string("select device: ") + cudaGetErrorString(guard.status()));
    }
    if (auto err = peers_.open(all.data(), rank_, tp_); !err.empty()) return fail(err);

    ready_ = true;
    return 0;
}

int P2pDmaAllGatherContext::close_imports() {
    if (imports_closed_) return 0;
    imports_closed_ = true;
    ready_ = false;
    const peer::DeviceGuard guard(device_);
    auto err = peers_.close();
    if (!err.empty() && !closing_) return fail(err);
    return 0;
}

cudaError_t P2pDmaAllGatherContext::all_gather(const void* send_ptr, void* recv_ptr, std::size_t bytes_per_rank,
                                               cudaStream_t stream) {
    if (!ready_) return cudaErrorInitializationError;
    if (bytes_per_rank == 0) return cudaSuccess;
    if (!send_ptr || !recv_ptr) return cudaErrorInvalidValue;

    const auto* src_bytes = static_cast<const unsigned char*>(send_ptr);
    auto* dst_bytes = static_cast<unsigned char*>(recv_ptr);
    const auto cu_drain = reinterpret_cast<CUstream>(drain_stream_);
    unsigned char* const my_base = peers_.get(rank_);

    // Fork caller stream to per-peer TX Copy Engine streams + RX drain stream (0 SMs).
    if (auto st = cudaEventRecord(ev_start_, stream); st != cudaSuccess) return st;
    for (int d = 1; d < tp_; ++d) {
        if (auto st = cudaStreamWaitEvent(push_streams_[d], ev_start_, 0); st != cudaSuccess) return st;
    }
    if (auto st = cudaStreamWaitEvent(drain_stream_, ev_start_, 0); st != cudaSuccess) return st;

    // Copy local shard in one shot on drain_stream_ while remote pushes start in parallel.
    unsigned char* const local_out = dst_bytes + static_cast<std::size_t>(rank_) * bytes_per_rank;
    if (local_out != src_bytes) {
        if (auto st = cudaMemcpyAsync(local_out, src_bytes, bytes_per_rank, cudaMemcpyDeviceToDevice, drain_stream_);
            st != cudaSuccess) {
            return st;
        }
    }

    for (std::size_t offset = 0; offset < bytes_per_rank; offset += chunk_bytes_) {
        const std::size_t chunk_len = std::min(chunk_bytes_, bytes_per_rank - offset);
        const std::uint32_t epoch = ++epoch_;
        const int slot = static_cast<int>(total_chunks_ & static_cast<std::uint64_t>(kSlots - 1));
        const bool need_ack = (total_chunks_ >= static_cast<std::uint64_t>(kSlots));
        const std::uint32_t prev_epoch = epoch - static_cast<std::uint32_t>(kSlots);

        // Per-peer parallel TX streams: saturate multiple H200 hardware Copy Engines simultaneously.
        for (int d = 1; d < tp_; ++d) {
            const int peer = (rank_ + d) % tp_;
            cudaStream_t ps = push_streams_[d];
            const auto cu_ps = reinterpret_cast<CUstream>(ps);
            if (need_ack) {
                const auto ack_va = reinterpret_cast<CUdeviceptr>(my_base + ack_flag_offset(slot, peer));
                if (auto st = check_cu(cuStreamWaitValue32(cu_ps, ack_va, prev_epoch, CU_STREAM_WAIT_VALUE_GEQ),
                                       "cuStreamWaitValue32(ack)", &error_);
                    st != cudaSuccess) {
                    return st;
                }
            }
            unsigned char* const peer_base = peers_.get(peer);
            void* const peer_dst = peer_base + payload_offset(slot, rank_);
            if (auto st = cudaMemcpyAsync(peer_dst, src_bytes + offset, chunk_len, cudaMemcpyDeviceToDevice, ps);
                st != cudaSuccess) {
                return st;
            }
            const auto ready_va = reinterpret_cast<CUdeviceptr>(peer_base + ready_flag_offset(slot, rank_));
            if (auto st = check_cu(cuStreamWriteValue32(cu_ps, ready_va, epoch, CU_STREAM_WRITE_VALUE_DEFAULT),
                                   "cuStreamWriteValue32(ready)", &error_);
                st != cudaSuccess) {
                return st;
            }
        }

        // RX stream: wait for each peer's ready flag, copy into recv_buf, and immediately ack slot reuse.
        for (int d = 1; d < tp_; ++d) {
            const int peer = (rank_ + d) % tp_;
            const auto my_ready_va = reinterpret_cast<CUdeviceptr>(my_base + ready_flag_offset(slot, peer));
            if (auto st = check_cu(cuStreamWaitValue32(cu_drain, my_ready_va, epoch, CU_STREAM_WAIT_VALUE_GEQ),
                                   "cuStreamWaitValue32(ready)", &error_);
                st != cudaSuccess) {
                return st;
            }
            const void* const my_src = my_base + payload_offset(slot, peer);
            unsigned char* const peer_out = dst_bytes + static_cast<std::size_t>(peer) * bytes_per_rank + offset;
            if (auto st = cudaMemcpyAsync(peer_out, my_src, chunk_len, cudaMemcpyDeviceToDevice, drain_stream_);
                st != cudaSuccess) {
                return st;
            }
            unsigned char* const peer_base = peers_.get(peer);
            const auto peer_ack_va = reinterpret_cast<CUdeviceptr>(peer_base + ack_flag_offset(slot, rank_));
            if (auto st = check_cu(cuStreamWriteValue32(cu_drain, peer_ack_va, epoch, CU_STREAM_WRITE_VALUE_DEFAULT),
                                   "cuStreamWriteValue32(ack)", &error_);
                st != cudaSuccess) {
                return st;
            }
        }

        ++total_chunks_;
    }

    // Join all Copy Engine streams back onto caller stream (0 SMs).
    for (int d = 1; d < tp_; ++d) {
        if (auto st = cudaEventRecord(ev_push_done_[d], push_streams_[d]); st != cudaSuccess) return st;
        if (auto st = cudaStreamWaitEvent(stream, ev_push_done_[d], 0); st != cudaSuccess) return st;
    }
    if (auto st = cudaEventRecord(ev_drain_done_, drain_stream_); st != cudaSuccess) return st;
    if (auto st = cudaStreamWaitEvent(stream, ev_drain_done_, 0); st != cudaSuccess) return st;
    return cudaSuccess;
}

}  // namespace keel_deepseek_v41::mhc
