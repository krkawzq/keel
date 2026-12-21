#include "mhc_comm_context.h"
#include "mhc_exchange_protocol.cuh"

#include <cuda.h>
#include <cuda_bf16.h>

#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>

namespace keel_deepseek_v41::mhc {

namespace {

std::size_t align256(std::size_t bytes) { return (bytes + 255u) & ~static_cast<std::size_t>(255u); }

struct ExchangeBlob0 {
    peer::detail::BufferBlob arena;
    std::uint32_t capacity;
    std::uint32_t lamport_capacity;
    int fixed_row_blocks;
    bool multicast_supported;
};

struct ExchangeBlob1 {
    int round;
    peer::detail::RankStatus status;
    bool multicast_possible;
    bool ordered;
    unsigned long long multicast_handle;
    std::uintptr_t multicast_owner;
    char socket[108];
};

inline constexpr std::size_t kProbeElements = 1 << 16;

__device__ float probe_value(int rank, std::uint32_t i) {
    std::uint32_t x = (i * 2654435761u) ^ (static_cast<std::uint32_t>(rank) * 0x9e3779b9u + 0x7f4a7c15u);
    x ^= x >> 15;
    x *= 0x2c1b3c6du;
    x ^= x >> 12;
    x *= 0x297a2d39u;
    x ^= x >> 15;
    const int exponent = static_cast<int>(x % 49u) - 24;
    const float mantissa = 1.0f + static_cast<float>((x >> 8) & 0xffffu) / 65536.0f;
    return ldexpf((x & 0x80000000u) ? -mantissa : mantissa, exponent);
}

__global__ void nvls_probe_write(float* f32, std::uint16_t* bf16, int rank) {
    for (std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < kProbeElements; i += gridDim.x * blockDim.x) {
        f32[i] = probe_value(rank, i);
        bf16[i] = __bfloat16_as_ushort(__float2bfloat16_rn(probe_value(rank, i)));
    }
}

__global__ void nvls_probe_check(const float* f32, const std::uint16_t* bf16, int tp, unsigned* mismatches) {
    for (std::uint32_t v = blockIdx.x * blockDim.x + threadIdx.x; v < kProbeElements / 8; v += gridDim.x * blockDim.x) {
        const float4 a = xchg::multimem_sum_f32_4(f32 + 8 * v);
        const float4 b = xchg::multimem_sum_f32_4(f32 + 8 * v + 4);
        const uint4 h = xchg::multimem_sum_bf16_8(bf16 + 8 * v);
        const float got[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        const std::uint32_t words[4] = {h.x, h.y, h.z, h.w};
        unsigned bad = 0;
        for (int d = 0; d < 8; ++d) {
            const std::uint32_t i = 8 * v + d;
            float sum = probe_value(0, i);
            float sum_bf16 = round_bf16(probe_value(0, i));
            for (int q = 1; q < tp; ++q) {
                sum = __fadd_rn(sum, probe_value(q, i));
                sum_bf16 = __fadd_rn(sum_bf16, round_bf16(probe_value(q, i)));
            }
            const std::uint32_t got_bf16 = (d & 1) ? (words[d / 2] >> 16) : (words[d / 2] & 0xffffu);
            bad += __float_as_uint(got[d]) != __float_as_uint(sum);
            bad += got_bf16 != (__float_as_uint(round_bf16(sum_bf16)) >> 16);
        }
        if (bad) atomicAdd(mismatches, bad);
    }
}

int send_fd(int socket, const char* name, int fd) {
    sockaddr_un address{};
    address.sun_family = AF_UNIX;
    std::memcpy(address.sun_path, name, sizeof(address.sun_path));
    char payload = 'm';
    iovec io{&payload, 1};
    alignas(cmsghdr) char control[CMSG_SPACE(sizeof(int))]{};
    msghdr message{};
    message.msg_name = &address;
    message.msg_namelen = offsetof(sockaddr_un, sun_path) + 1 + strnlen(address.sun_path + 1, sizeof(address.sun_path) - 1);
    message.msg_iov = &io;
    message.msg_iovlen = 1;
    message.msg_control = control;
    message.msg_controllen = sizeof(control);
    cmsghdr* header = CMSG_FIRSTHDR(&message);
    header->cmsg_level = SOL_SOCKET;
    header->cmsg_type = SCM_RIGHTS;
    header->cmsg_len = CMSG_LEN(sizeof(int));
    std::memcpy(CMSG_DATA(header), &fd, sizeof(int));
    return sendmsg(socket, &message, MSG_DONTWAIT) == 1 ? 0 : -1;
}

int receive_fd(int socket) {
    char payload = 0;
    iovec io{&payload, 1};
    alignas(cmsghdr) char control[CMSG_SPACE(sizeof(int))]{};
    msghdr message{};
    message.msg_iov = &io;
    message.msg_iovlen = 1;
    message.msg_control = control;
    message.msg_controllen = sizeof(control);
    if (recvmsg(socket, &message, MSG_DONTWAIT | MSG_CMSG_CLOEXEC) != 1) return -1;
    cmsghdr* header = CMSG_FIRSTHDR(&message);
    if (!header || header->cmsg_level != SOL_SOCKET || header->cmsg_type != SCM_RIGHTS ||
        header->cmsg_len != CMSG_LEN(sizeof(int))) {
        errno = EPROTO;
        return -1;
    }
    int fd = -1;
    std::memcpy(&fd, CMSG_DATA(header), sizeof(int));
    return fd;
}

const char* driver_error(CUresult status) {
    const char* text = nullptr;
    cuGetErrorString(status, &text);
    return text ? text : "unknown driver error";
}

}  // namespace

// ------------------------------------------------------------ MhcOneshotContext

MhcOneshotContext::MhcOneshotContext(int rank, int tp, std::uint32_t capacity)
    : rank_(rank), tp_(tp), capacity_(capacity > 0 ? capacity : 1u) {
    if (tp < 2 || tp > kMaxTp || rank < 0 || rank >= tp) {
        fail("oneshot: rank or tp out of range");
        return;
    }
    if (const auto status = cudaGetDevice(&device_); status != cudaSuccess) {
        fail(std::string("cudaGetDevice: ") + cudaGetErrorString(status));
        return;
    }
    slot_bytes_ = align256(static_cast<std::size_t>(capacity_) * kHidden * sizeof(float));
    inbox_bytes_ = 2u * static_cast<std::size_t>(tp_) * slot_bytes_;
    uses_offset_ = kWaitHeaderBytes + inbox_bytes_;
    bytes_ = uses_offset_ + align256(static_cast<std::size_t>(capacity_) * kWarpSlices * sizeof(std::uint32_t));
    if (const auto status = peer::detail::allocate_buffer(&arena_, bytes_); status != cudaSuccess) {
        fail(std::string("cudaMalloc(oneshot): ") + cudaGetErrorString(status));
        return;
    }
    auto status = cudaMemset(arena_, 0, kWaitHeaderBytes);
    if (status == cudaSuccess) status = cudaMemset(arena_ + kWaitHeaderBytes, 0xff, inbox_bytes_);
    if (status == cudaSuccess) status = cudaMemset(arena_ + uses_offset_, 0, bytes_ - uses_offset_);
    if (status == cudaSuccess) status = cudaStreamSynchronize(nullptr);
    if (status != cudaSuccess) {
        fail(std::string("oneshot arena init: ") + cudaGetErrorString(status));
        return;
    }
    if (const auto wstatus = wait_.initialize(arena_); wstatus != cudaSuccess) {
        fail(std::string("oneshot wait fault init: ") + cudaGetErrorString(wstatus));
    }
}

int MhcOneshotContext::close_imports() {
    if (imports_closed_) return 0;
    closing_ = true;
    ready_ = false;
    if (arena_) {
        const peer::DeviceGuard guard(device_);
        if (guard.status() != cudaSuccess) {
            error_ = std::string("select device for close_imports: ") + cudaGetErrorString(guard.status());
            return -1;
        }
        if (auto err = peers_.close(); !err.empty()) {
            error_ = err;
            return -1;
        }
    }
    imports_closed_ = true;
    return 0;
}

MhcOneshotContext::~MhcOneshotContext() {
    if (close_imports() != 0 || !arena_) return;
    const peer::DeviceGuard guard(device_);
    if (guard.status() == cudaSuccess) cudaFree(arena_);
}

int MhcOneshotContext::fail(const std::string& message) {
    if (error_.empty()) error_ = message;
    return -1;
}

std::size_t MhcOneshotContext::blob_bytes() const {
    return confirming_ ? sizeof(peer::detail::RankStatus) : sizeof(peer::detail::BufferBlob);
}

int MhcOneshotContext::export_blob(unsigned char* blob) {
    if (confirming_) {
        const auto status = peer::detail::rank_status(rank_, error_);
        std::memcpy(blob, &status, sizeof(status));
    } else {
        const auto local = peer::detail::describe_buffer(rank_, tp_, device_, arena_, bytes_, error_);
        std::memcpy(blob, &local, sizeof(local));
    }
    return 0;
}

int MhcOneshotContext::import_blobs(const unsigned char* blobs) {
    if (closing_) return fail("oneshot context is closing");
    if (ready_) return 0;
    if (confirming_) {
        for (int q = 0; q < tp_; ++q) {
            peer::detail::RankStatus status;
            std::memcpy(&status, blobs + q * sizeof(status), sizeof(status));
            if (auto err = peer::detail::rank_error(status, q); !err.empty()) return fail(err);
        }
        ready_ = true;
        return 0;
    }
    if (!error_.empty()) return -1;
    peer::detail::BufferBlob all[kMaxTp];
    std::memcpy(all, blobs, tp_ * sizeof(all[0]));
    if (auto err = peers_.validate(all, tp_, bytes_); !err.empty()) return fail(err);

    const peer::DeviceGuard guard(device_);
    if (guard.status() == cudaSuccess) {
        error_ = peers_.open(all, rank_, tp_);
    } else {
        fail(std::string("select device: ") + cudaGetErrorString(guard.status()));
    }
    if (peers_.in_process()) {
        confirming_ = true;
        return 1;
    }
    ready_ = error_.empty();
    return ready_ ? 0 : -1;
}

cudaError_t MhcOneshotContext::set_wait_timeout(std::uint64_t ns) {
    if (!arena_) return cudaErrorInvalidValue;
    const peer::DeviceGuard guard(device_);
    return guard.status() == cudaSuccess ? wait_.set_timeout(arena_, ns) : guard.status();
}

void MhcOneshotContext::bind(PartialSource* out) const {
    *out = PartialSource{};
    if (!ready_) return;
    for (int q = 0; q < tp_; ++q) {
        out->lamport_inbox[q] = peers_.get(q) + kWaitHeaderBytes;
        out->arena[q] = peers_.get(q);
    }
    out->lamport_slot_stride = slot_bytes_;
    out->lamport_parity_stride = static_cast<std::size_t>(tp_) * slot_bytes_;
    out->epoch = reinterpret_cast<std::uint32_t*>(arena_ + uses_offset_);
    out->rank = rank_;
    out->tp = tp_;
    out->capacity = capacity_;
}

// ------------------------------------------------------------ MhcExchangeContext

ExchangeArenaLayout::ExchangeArenaLayout(int tp, std::uint32_t capacity) {
    const std::size_t cap = capacity > 0 ? capacity : 1u;
    const std::size_t row_f32 = static_cast<std::size_t>(kHidden) * sizeof(float);
    const std::size_t row_bf16 = static_cast<std::size_t>(kHidden) * sizeof(Bf16Bits);
    const std::size_t shard_cap = shard_capacity(static_cast<std::uint32_t>(cap), tp);
    lamport_capacity = std::min<std::uint32_t>(static_cast<std::uint32_t>(cap), 512u);

    cta_slots = 640;
    partial = align256(cta_flags + cta_slots * kMaxTp * sizeof(std::uint32_t));
    parity_stride = align256(cap * row_f32);

    rs_inbox = partial + 2u * parity_stride;
    rs_slot_stride = align256(shard_cap * row_f32);
    rs_parity_stride = static_cast<std::size_t>(tp) * rs_slot_stride;

    lamport_inbox = rs_inbox + 2u * rs_parity_stride;
    lamport_slot_stride = align256(static_cast<std::size_t>(lamport_capacity) * row_f32);
    lamport_parity_stride = static_cast<std::size_t>(tp) * lamport_slot_stride;

    ag_buf = lamport_inbox + 2u * lamport_parity_stride;
    ag_parity_stride = align256(cap * row_bf16);

    bytes = ag_buf + 2u * ag_parity_stride;
}

std::size_t ExchangeArenaLayout::multicast_payload_bytes() const {
    const std::size_t payload = 2u * parity_stride + 2u * ag_parity_stride + 256u;
    return std::max(payload, kProbeElements * (sizeof(float) + sizeof(Bf16Bits)));
}

struct MhcExchangeContext::MulticastOwner {
    int device = -1;
    CUmemGenericAllocationHandle handle = 0;
    std::atomic<unsigned> bindings{0};

    ~MulticastOwner() {
        if (bindings.load() != 0) return;
        const peer::DeviceGuard guard(device);
        if (guard.status() == cudaSuccess && handle) cuMemRelease(handle);
    }
};

MhcExchangeContext::MhcExchangeContext(int rank, int tp, std::uint32_t capacity, bool enable_multicast)
    : rank_(rank),
      tp_(tp),
      capacity_(capacity > 0 ? capacity : 1u),
      enable_multicast_(enable_multicast),
      layout_(tp, capacity > 0 ? capacity : 1u) {
    if (tp != 4 && tp != 8) {
        fail("exchange: tp must be 4 or 8");
        return;
    }
    if (rank < 0 || rank >= tp) {
        fail("exchange: rank out of range");
        return;
    }
    check_runtime(cudaGetDevice(&device_), "cudaGetDevice");
    if (!error_.empty()) return;

    int sm_count = 80;
    (void)cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device_);
    // Fixed 5-group grid guaranteed co-resident across all ranks (<= sm_count CTAs).
    fixed_row_blocks_ = std::max(1, std::min(24, sm_count / 5));

    check_runtime(peer::detail::allocate_buffer(&arena_, layout_.bytes), "allocate exchange arena");
    if (!error_.empty()) return;
    check_runtime(cudaMemset(arena_, 0, layout_.lamport_inbox), "clear exchange header, partials, rs_inbox");
    if (!error_.empty()) return;
    if (layout_.lamport_inbox_bytes() != 0) {
        check_runtime(cudaMemset(arena_ + layout_.lamport_inbox, 0xff, layout_.lamport_inbox_bytes()),
                      "fill exchange Lamport inbox");
        if (!error_.empty()) return;
    }
    check_runtime(cudaMemset(arena_ + layout_.ag_buf, 0, layout_.bytes - layout_.ag_buf), "clear exchange ag_buf");
    if (!error_.empty()) return;
    check_runtime(cudaStreamSynchronize(nullptr), "synchronize exchange arena init");
    if (!error_.empty()) return;
    check_runtime(wait_.initialize(arena_), "initialize exchange wait fault page");
    if (!error_.empty()) return;

    if (!enable_multicast_) return;
    int supported = 0;
    CUdevice dev;
    if (cuDeviceGet(&dev, device_) == CUDA_SUCCESS &&
        cuDeviceGetAttribute(&supported, CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED, dev) == CUDA_SUCCESS) {
        multicast_supported_ = (supported != 0);
    }
}

int MhcExchangeContext::close_imports() {
    if (imports_closed_) return 0;
    closing_ = true;
    ready_ = false;
    multicast_ready_ = false;
    multicast_rank_ordered_ = false;
    if (!arena_) {
        imports_closed_ = true;
        return 0;
    }
    const peer::DeviceGuard guard(device_);
    if (guard.status() != cudaSuccess) {
        error_ = std::string("select device for close_imports: ") + cudaGetErrorString(guard.status());
        return -1;
    }
    auto err = peers_.close();
    const auto check_close = [&](CUresult status, const char* op) {
        if (status != CUDA_SUCCESS && err.empty()) err = std::string(op) + ": " + driver_error(status);
        return status == CUDA_SUCCESS;
    };
    if (multicast_mapped_ && check_close(cuMemUnmap(multicast_va_, multicast_bytes_), "unmap multicast VA"))
        multicast_mapped_ = false;
    if (unicast_mapped_ && check_close(cuMemUnmap(unicast_va_, multicast_bytes_), "unmap unicast VA"))
        unicast_mapped_ = false;
    if (multicast_bound_ && !multicast_mapped_ && !unicast_mapped_) {
        CUdevice dev;
        if (check_close(cuDeviceGet(&dev, device_), "get device for multicast unbind") &&
            check_close(cuMulticastUnbind(multicast_handle_, dev, 0, multicast_bytes_), "cuMulticastUnbind")) {
            multicast_bound_ = false;
            if (multicast_owner_) --multicast_owner_->bindings;
        }
    }
    if (rank_ != 0 && !multicast_owner_ && multicast_handle_ && !multicast_bound_ &&
        check_close(cuMemRelease(multicast_handle_), "release imported multicast handle")) {
        multicast_handle_ = 0;
    }
    if (!err.empty()) {
        error_ = err;
        return -1;
    }
    imports_closed_ = true;
    return 0;
}

MhcExchangeContext::~MhcExchangeContext() {
    if (socket_ >= 0) close(socket_);
    if (close_imports() != 0 || !arena_) return;
    const peer::DeviceGuard guard(device_);
    if (guard.status() != cudaSuccess) return;
    if (unicast_va_) cuMemAddressFree(unicast_va_, multicast_bytes_);
    if (multicast_va_) cuMemAddressFree(multicast_va_, multicast_bytes_);
    if (physical_handle_) cuMemRelease(physical_handle_);
    if (rank_ == 0 && multicast_handle_ && !multicast_owner_) cuMemRelease(multicast_handle_);
    cudaFree(arena_);
}

int MhcExchangeContext::fail(const std::string& message) {
    if (error_.empty()) error_ = message;
    return -1;
}

void MhcExchangeContext::check_runtime(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) fail(std::string(operation) + ": " + cudaGetErrorString(status));
}

std::size_t MhcExchangeContext::blob_bytes() const {
    return round_ == Round::arena ? sizeof(ExchangeBlob0) : sizeof(ExchangeBlob1);
}

int MhcExchangeContext::export_blob(unsigned char* blob) {
    if (round_ == Round::arena) {
        ExchangeBlob0 local{};
        local.arena = peer::detail::describe_buffer(rank_, tp_, device_, arena_, layout_.bytes, error_);
        local.capacity = capacity_;
        local.lamport_capacity = layout_.lamport_capacity;
        local.fixed_row_blocks = fixed_row_blocks_;
        local.multicast_supported = multicast_supported_;
        std::memcpy(blob, &local, sizeof(local));
    } else {
        ExchangeBlob1 local{};
        local.round = static_cast<int>(round_);
        local.status = peer::detail::rank_status(rank_, error_);
        local.multicast_possible = use_multicast_;
        if (rank_ == 0 && multicast_owner_) {
            local.multicast_handle = multicast_handle_;
            local.multicast_owner = reinterpret_cast<std::uintptr_t>(&multicast_owner_);
        }
        local.ordered = multicast_rank_ordered_;
        std::memcpy(local.socket, socket_name_, sizeof(local.socket));
        std::memcpy(blob, &local, sizeof(local));
    }
    return 0;
}

int MhcExchangeContext::import_blobs(const unsigned char* blobs) {
    if (closing_) return fail("exchange context is closing");
    if (ready_) return 0;
    if (round_ == Round::arena) return import_arena(blobs);

    ExchangeBlob1 all[kMaxTp];
    std::memcpy(all, blobs, tp_ * sizeof(all[0]));
    bool multicast = true;
    bool ordered = true;
    for (int q = 0; q < tp_; ++q) {
        if (all[q].round != static_cast<int>(round_))
            return fail("rank " + std::to_string(q) + ": wrong exchange handshake round");
        if (auto err = peer::detail::rank_error(all[q].status, q); !err.empty()) return fail(err);
        multicast &= all[q].multicast_possible;
        ordered &= all[q].ordered;
    }
    if (!multicast || round_ == Round::verdict) {
        multicast_ready_ = multicast;
        multicast_rank_ordered_ = multicast && ordered;
        ready_ = true;
        return 0;
    }

    const peer::DeviceGuard guard(device_);
    check_runtime(guard.status(), "select device");
    switch (round_) {
        case Round::descriptor:
            round_ = peers_.in_process() ? Round::bind : Round::join;
            if (!error_.empty()) break;
            if (peers_.in_process()) {
                join_multicast(blobs);
            } else if (rank_ == 0) {
                int fd = -1;
                auto status = cuMemExportToShareableHandle(&fd, multicast_handle_,
                                                           CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0);
                if (status != CUDA_SUCCESS) {
                    use_multicast_ = false;
                    break;
                }
                for (int q = 1; q < tp_; ++q) {
                    if (send_fd(socket_, all[q].socket, fd) != 0) {
                        use_multicast_ = false;
                        break;
                    }
                }
                close(fd);
            }
            break;
        case Round::join:
            round_ = Round::bind;
            if (error_.empty()) join_multicast(blobs);
            break;
        case Round::bind:
            round_ = Round::probe;
            if (error_.empty()) bind_multicast();
            break;
        case Round::probe:
            round_ = Round::clear;
            if (error_.empty()) probe_multicast();
            break;
        case Round::clear:
            round_ = Round::verdict;
            if (error_.empty())
                check_runtime(cudaMemset(reinterpret_cast<void*>(unicast_va_), 0, multicast_bytes_),
                              "clear NVLS buffer");
            if (error_.empty()) check_runtime(cudaStreamSynchronize(nullptr), "synchronize NVLS clear");
            break;
        case Round::arena:
        case Round::verdict:
            break;
    }
    return 1;
}

int MhcExchangeContext::import_arena(const unsigned char* blobs) {
    if (!error_.empty()) return -1;
    ExchangeBlob0 all[kMaxTp];
    peer::detail::BufferBlob buffers[kMaxTp];
    std::memcpy(all, blobs, tp_ * sizeof(all[0]));
    for (int q = 0; q < tp_; ++q) buffers[q] = all[q].arena;
    if (auto err = peers_.validate(buffers, tp_, layout_.bytes); !err.empty()) return fail(err);

    use_multicast_ = enable_multicast_;
    int min_row_blocks = fixed_row_blocks_;
    for (int q = 0; q < tp_; ++q) {
        if (all[q].capacity != capacity_ || all[q].lamport_capacity != layout_.lamport_capacity)
            return fail("rank " + std::to_string(q) + ": exchange capacity mismatch");
        use_multicast_ &= all[q].multicast_supported;
        min_row_blocks = std::min(min_row_blocks, all[q].fixed_row_blocks);
    }
    fixed_row_blocks_ = std::max(1, min_row_blocks);

    round_ = Round::descriptor;
    const peer::DeviceGuard guard(device_);
    check_runtime(guard.status(), "select device");
    if (!error_.empty()) return 1;
    error_ = peers_.open(buffers, rank_, tp_);
    if (error_.empty() && use_multicast_) prepare_multicast();
    return 1;
}

void MhcExchangeContext::prepare_multicast() {
    const bool in_process = peers_.in_process();
    CUmulticastObjectProp prop{};
    prop.numDevices = static_cast<unsigned>(tp_);
    prop.handleTypes = in_process ? CU_MEM_HANDLE_TYPE_NONE : CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
    prop.size = layout_.multicast_payload_bytes();
    std::size_t granularity = 0;
    auto status = cuMulticastGetGranularity(&granularity, &prop, CU_MULTICAST_GRANULARITY_RECOMMENDED);
    if (status != CUDA_SUCCESS) {
        use_multicast_ = false;
        return;
    }
    multicast_bytes_ = (prop.size + granularity - 1) / granularity * granularity;

    if (!in_process && rank_ != 0) {
        socket_ = ::socket(AF_UNIX, SOCK_DGRAM | SOCK_CLOEXEC, 0);
        if (socket_ < 0) {
            use_multicast_ = false;
            return;
        }
        sockaddr_un address{};
        address.sun_family = AF_UNIX;
        socklen_t size = offsetof(sockaddr_un, sun_path);
        if (::bind(socket_, reinterpret_cast<sockaddr*>(&address), size) != 0) {
            use_multicast_ = false;
            return;
        }
        size = sizeof(address);
        if (getsockname(socket_, reinterpret_cast<sockaddr*>(&address), &size) != 0) {
            use_multicast_ = false;
            return;
        }
        std::memcpy(socket_name_, address.sun_path, sizeof(socket_name_));
    }
    if (rank_ != 0) return;
    if (!in_process) {
        socket_ = ::socket(AF_UNIX, SOCK_DGRAM | SOCK_CLOEXEC, 0);
        if (socket_ < 0) {
            use_multicast_ = false;
            return;
        }
    }
    prop.size = multicast_bytes_;
    CUmemGenericAllocationHandle handle = 0;
    status = cuMulticastCreate(&handle, &prop);
    if (status != CUDA_SUCCESS) {
        use_multicast_ = false;
        return;
    }
    multicast_handle_ = handle;
    if (in_process) {
        auto owner = std::make_shared<MulticastOwner>();
        owner->device = device_;
        owner->handle = handle;
        multicast_owner_ = std::move(owner);
    }
}

void MhcExchangeContext::join_multicast(const unsigned char* root_blob) {
    if (rank_ != 0) {
        if (peers_.in_process()) {
            ExchangeBlob1 root;
            std::memcpy(&root, root_blob, sizeof(root));
            const auto* owner = reinterpret_cast<const std::shared_ptr<MulticastOwner>*>(root.multicast_owner);
            if (!root.multicast_handle || !owner) {
                use_multicast_ = false;
                return;
            }
            multicast_owner_ = *owner;
            multicast_handle_ = root.multicast_handle;
        } else {
            const int fd = receive_fd(socket_);
            if (fd < 0) {
                use_multicast_ = false;
                return;
            }
            CUmemGenericAllocationHandle handle = 0;
            const auto status = cuMemImportFromShareableHandle(
                &handle, reinterpret_cast<void*>(static_cast<std::uintptr_t>(fd)),
                CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR);
            close(fd);
            if (status != CUDA_SUCCESS) {
                use_multicast_ = false;
                return;
            }
            multicast_handle_ = handle;
        }
    }
    CUdevice dev;
    auto status = cuDeviceGet(&dev, device_);
    if (status == CUDA_SUCCESS) status = cuMulticastAddDevice(multicast_handle_, dev);
    if (status != CUDA_SUCCESS) use_multicast_ = false;
}

void MhcExchangeContext::bind_multicast() {
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device_;
    prop.requestedHandleTypes =
        peers_.in_process() ? CU_MEM_HANDLE_TYPE_NONE : CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
    auto status = cuMemCreate(&physical_handle_, multicast_bytes_, &prop, 0);
    if (status != CUDA_SUCCESS) {
        use_multicast_ = false;
        return;
    }
    status = cuMulticastBindMem(multicast_handle_, 0, physical_handle_, 0, multicast_bytes_, 0);
    if (status != CUDA_SUCCESS) {
        use_multicast_ = false;
        return;
    }
    multicast_bound_ = true;
    if (multicast_owner_) ++multicast_owner_->bindings;

    CUmemAccessDesc access{};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = device_;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    const auto map = [&](CUdeviceptr& address, CUmemGenericAllocationHandle handle, bool& mapped) {
        auto res = cuMemAddressReserve(&address, multicast_bytes_, 0, 0, 0);
        if (res == CUDA_SUCCESS) {
            res = cuMemMap(address, multicast_bytes_, 0, handle, 0);
            mapped = (res == CUDA_SUCCESS);
        }
        if (res == CUDA_SUCCESS) res = cuMemSetAccess(address, multicast_bytes_, &access, 1);
        return res == CUDA_SUCCESS;
    };
    if (!map(unicast_va_, physical_handle_, unicast_mapped_) ||
        !map(multicast_va_, multicast_handle_, multicast_mapped_)) {
        use_multicast_ = false;
        return;
    }
    nvls_probe_write<<<64, 256>>>(reinterpret_cast<float*>(unicast_va_),
                                  reinterpret_cast<std::uint16_t*>(unicast_va_ + kProbeElements * 4), rank_);
    check_runtime(cudaGetLastError(), "launch NVLS probe write");
    if (error_.empty()) check_runtime(cudaStreamSynchronize(nullptr), "sync NVLS probe write");
}

void MhcExchangeContext::probe_multicast() {
    unsigned* mismatches = nullptr;
    check_runtime(cudaMalloc(&mismatches, sizeof(unsigned)), "alloc NVLS probe counter");
    if (error_.empty()) check_runtime(cudaMemset(mismatches, 0, sizeof(unsigned)), "zero NVLS probe counter");
    if (error_.empty()) {
        nvls_probe_check<<<32, 256>>>(reinterpret_cast<const float*>(multicast_va_),
                                      reinterpret_cast<const std::uint16_t*>(multicast_va_ + kProbeElements * 4), tp_,
                                      mismatches);
        check_runtime(cudaGetLastError(), "launch NVLS probe check");
    }
    if (error_.empty()) {
        check_runtime(cudaMemcpy(&probe_mismatches_, mismatches, sizeof(unsigned), cudaMemcpyDeviceToHost),
                      "read NVLS probe result");
    }
    if (mismatches) (void)cudaFree(mismatches);
    multicast_rank_ordered_ = error_.empty() && probe_mismatches_ == 0;
}

cudaError_t MhcExchangeContext::set_wait_timeout(std::uint64_t ns) {
    if (!arena_) return cudaErrorInvalidValue;
    const peer::DeviceGuard guard(device_);
    return guard.status() == cudaSuccess ? wait_.set_timeout(arena_, ns) : guard.status();
}

int MhcExchangeContext::bind(PartialSource* out) const {
    if (!ready_ || !out) return -1;
    PartialSource s{};
    s.rank = rank_;
    s.tp = tp_;
    s.capacity = capacity_;
    s.lamport_capacity = layout_.lamport_capacity;
    s.fixed_row_blocks = fixed_row_blocks_;
    s.parity_stride = layout_.parity_stride;
    s.rs_slot_stride = layout_.rs_slot_stride;
    s.rs_parity_stride = layout_.rs_parity_stride;
    s.lamport_slot_stride = layout_.lamport_slot_stride;
    s.lamport_parity_stride = layout_.lamport_parity_stride;
    s.ag_parity_stride = layout_.ag_parity_stride;
    s.epoch = reinterpret_cast<std::uint32_t*>(arena_ + layout_.epoch);
    s.ticket = reinterpret_cast<std::uint32_t*>(arena_ + layout_.ticket);
    for (int q = 0; q < tp_; ++q) {
        unsigned char* base = peers_.get(q);
        s.arena[q] = base;
        s.partial[q] = base + layout_.partial;
        s.rs_inbox[q] = base + layout_.rs_inbox;
        s.lamport_inbox[q] = base + layout_.lamport_inbox;
        s.ag_buf[q] = base + layout_.ag_buf;
        s.rank_flags[q] = reinterpret_cast<std::uint32_t*>(base + layout_.rank_flags);
        s.cta_flags[q] = reinterpret_cast<std::uint32_t*>(base + layout_.cta_flags);
    }
    if (multicast_ready_) {
        s.multicast = reinterpret_cast<const void*>(multicast_va_);
        s.unicast = reinterpret_cast<void*>(unicast_va_);
        s.multicast_ag = reinterpret_cast<void*>(multicast_va_ + 2u * layout_.parity_stride);
        s.unicast_ag = reinterpret_cast<void*>(unicast_va_ + 2u * layout_.parity_stride);
    }
    *out = s;
    return 0;
}

}  // namespace keel_deepseek_v41::mhc
