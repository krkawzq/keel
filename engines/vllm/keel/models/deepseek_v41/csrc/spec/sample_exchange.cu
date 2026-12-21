#include "sample_exchange.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <unistd.h>

namespace deepseek_v41::kernels::sm90a::sample {

cudaError_t prepare_exchange_kernels(int tp, HeadExchangeLaunchLimits& limits);

namespace {

struct Blob {
    unsigned char* arena;
    cudaIpcMemHandle_t handle;
    cudaUUID_t uuid;
    pid_t pid;
    int device;
    int major;
    int minor;
    int multi_processor_count;
    int rank;
    int tp;
    std::uint32_t row_capacity;
    ExchangeTransport transport;
};

constexpr std::size_t kIpcAllocationAlignment = 2 * 1024 * 1024;

bool same_uuid(const cudaUUID_t& a, const cudaUUID_t& b) { return std::memcmp(a.bytes, b.bytes, sizeof(a.bytes)) == 0; }

}  // namespace

SampleExchange::SampleExchange(int rank, int tp, std::uint32_t row_capacity, ExchangeTransport transport)
    : rank_(rank), tp_(tp), row_capacity_(row_capacity), transport_(transport) {
    if ((tp != 2 && tp != 4 && tp != 8) || rank < 0 || rank >= tp || row_capacity == 0) {
        fail("invalid HX rank, TP or row capacity");
        return;
    }
    auto status = cudaGetDevice(&device_);
    if (status != cudaSuccess) {
        fail("cudaGetDevice", status);
        return;
    }

    uses_offset_ = keel_deepseek_v41::mhc::kWaitHeaderBytes +
                   2 * static_cast<std::size_t>(row_capacity_) * tp_ * sizeof(std::uint64_t);
    const std::size_t after_uses = uses_offset_ + static_cast<std::size_t>(row_capacity_) * sizeof(std::uint32_t);
    bulk_inbox_offset_ = (after_uses + 127u) & ~std::size_t{127u};
    bulk_slot_capacity_ = std::min<std::uint32_t>(
        std::max<std::uint32_t>(row_capacity_, 128u), kHeadExchangeBulkMaxSlots);
    const std::size_t bulk_inbox_bytes = 2 * static_cast<std::size_t>(bulk_slot_capacity_) * tp_ *
                                         kHeadExchangeBulkStrideWords * sizeof(std::uint64_t);
    bulk_uses_offset_ = bulk_inbox_offset_ + bulk_inbox_bytes;
    const std::size_t bytes = bulk_uses_offset_ + static_cast<std::size_t>(bulk_slot_capacity_) * sizeof(std::uint32_t);
    // Keep IPC allocations isolated from unrelated CUDA suballocations.
    const std::size_t allocation = transport_ == ExchangeTransport::ipc
        ? (bytes + kIpcAllocationAlignment - 1) & ~(kIpcAllocationAlignment - 1)
        : bytes;
    status = cudaMalloc(&arena_, allocation);
    if (status == cudaSuccess) status = cudaMemset(arena_, 0, bytes);
    if (status == cudaSuccess) status = cudaStreamSynchronize(nullptr);
    if (status == cudaSuccess) status = wait_.initialize(arena_);
    if (status != cudaSuccess) fail("HX arena initialization", status);
}

SampleExchange::~SampleExchange() {
    int prev = -1;
    const bool saved = (cudaGetDevice(&prev) == cudaSuccess);
    if (device_ >= 0) (void)cudaSetDevice(device_);
    (void)close_imports();
    if (arena_ != nullptr) {
        (void)cudaFree(arena_);
        arena_ = nullptr;
    }
    if (saved && prev >= 0 && prev != device_) {
        (void)cudaSetDevice(prev);
    }
}

int SampleExchange::fail(const std::string& message) {
    error_ = message;
    ready_ = false;
    return -1;
}

int SampleExchange::fail(const char* operation, cudaError_t status) {
    return fail(std::string(operation) + ": " + cudaGetErrorString(status));
}

std::size_t SampleExchange::blob_bytes() const { return sizeof(Blob); }

int SampleExchange::export_blob(unsigned char* blob) {
    if (!error_.empty()) return -1;
    if (blob == nullptr) return fail("null HX export blob");
    cudaDeviceProp prop{};
    auto status = cudaGetDeviceProperties(&prop, device_);
    if (status != cudaSuccess) return fail("cudaGetDeviceProperties", status);

    Blob data{};
    data.arena = transport_ == ExchangeTransport::peer_pointer ? arena_ : nullptr;
    data.uuid = prop.uuid;
    data.pid = getpid();
    data.device = device_;
    data.major = prop.major;
    data.minor = prop.minor;
    data.multi_processor_count = prop.multiProcessorCount;
    data.rank = rank_;
    data.tp = tp_;
    data.row_capacity = row_capacity_;
    data.transport = transport_;
    if (transport_ == ExchangeTransport::ipc) {
        status = cudaIpcGetMemHandle(&data.handle, arena_);
        if (status != cudaSuccess) return fail("cudaIpcGetMemHandle", status);
    }
    std::memcpy(blob, &data, sizeof(data));
    return 0;
}

int SampleExchange::import_blobs(const unsigned char* blobs) {
    if (!error_.empty()) return -1;
    if (blobs == nullptr) return fail("null HX import blobs");
    if (ready_) return fail("HX blobs already imported");
    int current = -1;
    auto status = cudaGetDevice(&current);
    if (status != cudaSuccess) return fail("cudaGetDevice", status);
    if (current != device_) return fail("HX import requires the owning device");

    Blob data[kHeadExchangeMaxTp];
    std::memcpy(data, blobs, tp_ * sizeof(Blob));
    const pid_t pid = getpid();
    const bool ipc = transport_ == ExchangeTransport::ipc;
    if (data[rank_].pid != pid || data[rank_].device != device_ || (!ipc && data[rank_].arena != arena_)) {
        return fail("HX local blob does not match the owning arena");
    }
    for (int q = 0; q < tp_; ++q) {
        const auto& peer = data[q];
        if (peer.transport != transport_ || peer.rank != q || peer.tp != tp_ || peer.row_capacity != row_capacity_) {
            return fail("HX ranks disagree on the arena layout");
        }
        if (ipc ? (q != rank_ && peer.pid == pid) : (peer.pid != pid || peer.arena == nullptr)) {
            return fail("HX blob process does not match the transport");
        }
        for (int previous = 0; previous < q; ++previous) {
            if (same_uuid(peer.uuid, data[previous].uuid)) {
                return fail("HX requires a separate physical GPU for each rank");
            }
        }
    }

    cudaDeviceProp local{};
    status = cudaGetDeviceProperties(&local, device_);
    if (status != cudaSuccess) return fail("cudaGetDeviceProperties", status);
    for (int q = 0; q < tp_; ++q) {
        if (q == rank_) continue;
        // Identical launch geometry lets corresponding clusters process the
        // same row sequence while all clusters are resident.
        if (data[q].major != local.major || data[q].minor != local.minor ||
            data[q].multi_processor_count != local.multiProcessorCount) {
            return fail("HX requires matching GPU architecture and SM count across ranks");
        }

        if (ipc) {
            void* peer = nullptr;
            status = cudaIpcOpenMemHandle(&peer, data[q].handle, cudaIpcMemLazyEnablePeerAccess);
            if (status != cudaSuccess) return fail("cudaIpcOpenMemHandle", status);
            peers_[q] = static_cast<unsigned char*>(peer);
        } else {
            status = cudaDeviceEnablePeerAccess(data[q].device, 0);
            if (status == cudaErrorPeerAccessAlreadyEnabled) {
                (void)cudaGetLastError();
            } else if (status != cudaSuccess) {
                return fail("cudaDeviceEnablePeerAccess", status);
            }
            peers_[q] = data[q].arena;
        }
    }
    peers_[rank_] = arena_;
    ready_ = true;
    return 0;
}

cudaError_t SampleExchange::close_imports() {
    if (transport_ != ExchangeTransport::ipc) return cudaSuccess;
    ready_ = false;
    cudaError_t result = cudaSuccess;
    for (int q = 0; q < tp_; ++q) {
        if (q == rank_ || !peers_[q]) continue;
        const auto status = cudaIpcCloseMemHandle(peers_[q]);
        if (status == cudaSuccess) peers_[q] = nullptr;
        else if (result == cudaSuccess) result = status;
    }
    return result;
}

cudaError_t SampleExchange::prepare() {
    int current = -1;
    const auto status = cudaGetDevice(&current);
    if (status != cudaSuccess) return status;
    if (!ready_ || current != device_) return cudaErrorInvalidValue;
    HeadExchangeLaunchLimits limits{};
    const auto prepared = prepare_exchange_kernels(tp_, limits);
    if (prepared == cudaSuccess) limits_ = limits;
    return prepared;
}

void SampleExchange::bind(HeadExchangeView* out) const {
    *out = {};
    if (!ready_) return;
    for (int q = 0; q < tp_; ++q) {
        out->inbox[q] = reinterpret_cast<std::uint64_t*>(peers_[q] + keel_deepseek_v41::mhc::kWaitHeaderBytes);
        out->bulk_inbox[q] = reinterpret_cast<std::uint64_t*>(peers_[q] + bulk_inbox_offset_);
    }
    out->uses = reinterpret_cast<std::uint32_t*>(arena_ + uses_offset_);
    out->bulk_uses = reinterpret_cast<std::uint32_t*>(arena_ + bulk_uses_offset_);
    out->bulk_slot_capacity = bulk_slot_capacity_;
    out->arena = arena_;
    out->rank = rank_;
    out->tp = tp_;
    out->row_capacity = row_capacity_;
    out->limits = limits_;
}

}  // namespace deepseek_v41::kernels::sm90a::sample
