#pragma once

// Host-side symmetric CUDA IPC / UVA communication contexts for TP4/TP8 mHC
// junction reductions:
// - MhcOneshotContext: lock-free Lamport 1-shot push for small T (T <= 32..64).
// - MhcExchangeContext: epoch-driven Two-Step (RS+AG), Lamport, Pull, and
// optional NVLS multicast for medium/large T.
// Both contexts are CUDA Graph capture-safe after import_blobs() returns 0.

#include "mhc_peer_memory.h"
#include "mhc_types.h"
#include "common/mhc_wait.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace keel_deepseek_v41::mhc {

class MhcOneshotContext {
public:
    MhcOneshotContext(int rank, int tp, std::uint32_t capacity);
    ~MhcOneshotContext();
    MhcOneshotContext(const MhcOneshotContext&) = delete;
    MhcOneshotContext& operator=(const MhcOneshotContext&) = delete;

    std::size_t blob_bytes() const;
    int export_blob(unsigned char* blob);
    int import_blobs(const unsigned char* blobs);
    int close_imports();

    bool ready() const { return ready_; }
    const std::string& error() const { return error_; }
    int rank() const { return rank_; }
    int tp() const { return tp_; }
    int device() const { return device_; }
    std::uint32_t capacity() const { return capacity_; }

    void bind(PartialSource* out) const;
    cudaError_t set_wait_timeout(std::uint64_t ns);
    const WaitFault* wait_fault() const { return wait_.fault(); }

private:
    wait_detail::WaitFaultPage wait_;
    int fail(const std::string& message);

    int rank_, tp_;
    std::uint32_t capacity_;
    std::size_t slot_bytes_ = 0;
    std::size_t inbox_bytes_ = 0;
    std::size_t uses_offset_ = 0;
    std::size_t bytes_ = 0;
    int device_ = -1;
    bool confirming_ = false;
    bool closing_ = false;
    bool imports_closed_ = false;
    bool ready_ = false;
    std::string error_;
    unsigned char* arena_ = nullptr;
    peer::detail::PeerMappings peers_;
};

struct ExchangeArenaLayout {
    std::size_t rank_flags = 0;
    std::size_t epoch = 1024;
    std::size_t ticket = 1152;
    std::size_t barrier = 2048;
    std::size_t cta_flags = kWaitHeaderBytes;
    std::size_t partial = 0;
    std::size_t rs_inbox = 0;
    std::size_t lamport_inbox = 0;
    std::size_t ag_buf = 0;
    std::size_t bytes = 0;

    std::size_t parity_stride = 0;
    std::size_t rs_slot_stride = 0;
    std::size_t rs_parity_stride = 0;
    std::size_t lamport_slot_stride = 0;
    std::size_t lamport_parity_stride = 0;
    std::size_t ag_parity_stride = 0;
    std::uint32_t lamport_capacity = 0;
    std::size_t cta_slots = 640;

    ExchangeArenaLayout(int tp, std::uint32_t capacity);
    std::size_t lamport_inbox_bytes() const { return ag_buf - lamport_inbox; }
    std::size_t multicast_payload_bytes() const;
};

class MhcExchangeContext {
public:
    MhcExchangeContext(int rank, int tp, std::uint32_t capacity, bool enable_multicast = true);
    ~MhcExchangeContext();
    MhcExchangeContext(const MhcExchangeContext&) = delete;
    MhcExchangeContext& operator=(const MhcExchangeContext&) = delete;

    std::size_t blob_bytes() const;
    int export_blob(unsigned char* blob);
    int import_blobs(const unsigned char* blobs);
    int close_imports();

    bool ready() const { return ready_; }
    bool multicast_ready() const { return multicast_ready_; }
    bool multicast_rank_ordered() const { return multicast_rank_ordered_; }
    unsigned multicast_probe_mismatches() const { return probe_mismatches_; }
    const std::string& error() const { return error_; }
    int rank() const { return rank_; }
    int tp() const { return tp_; }
    int device() const { return device_; }
    std::uint32_t capacity() const { return capacity_; }
    std::uint32_t lamport_capacity() const { return layout_.lamport_capacity; }
    int fixed_row_blocks() const { return fixed_row_blocks_; }

    int bind(PartialSource* out) const;
    const unsigned char* ag_base() const { return arena_ ? arena_ + layout_.ag_buf : nullptr; }
    const unsigned char* unicast_ag_base() const {
        return multicast_ready_ ? reinterpret_cast<const unsigned char*>(unicast_va_ + 2u * layout_.parity_stride)
                                : nullptr;
    }
    std::size_t ag_parity_stride() const { return layout_.ag_parity_stride; }
    const std::uint32_t* epoch() const {
        return arena_ ? reinterpret_cast<const std::uint32_t*>(arena_ + layout_.epoch) : nullptr;
    }

    cudaError_t set_wait_timeout(std::uint64_t ns);
    const WaitFault* wait_fault() const { return wait_.fault(); }

private:
    wait_detail::WaitFaultPage wait_;
    int fail(const std::string& message);

    enum class Round { arena, descriptor, join, bind, probe, clear, verdict };
    struct MulticastOwner;

    int import_arena(const unsigned char* blobs);
    void prepare_multicast();
    void join_multicast(const unsigned char* root_blob);
    void bind_multicast();
    void probe_multicast();
    void check_runtime(cudaError_t status, const char* operation);

    int rank_, tp_;
    std::uint32_t capacity_;
    bool enable_multicast_;
    ExchangeArenaLayout layout_;
    int device_ = -1;
    int fixed_row_blocks_ = 16;
    Round round_ = Round::arena;
    bool closing_ = false;
    bool imports_closed_ = false;
    bool ready_ = false;
    bool multicast_supported_ = false;
    bool use_multicast_ = false;
    bool multicast_bound_ = false;
    bool unicast_mapped_ = false;
    bool multicast_mapped_ = false;
    bool multicast_rank_ordered_ = false;
    bool multicast_ready_ = false;
    unsigned probe_mismatches_ = 0;
    std::string error_;
    unsigned char* arena_ = nullptr;
    peer::detail::PeerMappings peers_;
    int socket_ = -1;
    char socket_name_[108]{};
    std::shared_ptr<MulticastOwner> multicast_owner_;
    unsigned long long multicast_handle_ = 0;
    unsigned long long physical_handle_ = 0;
    unsigned long long multicast_va_ = 0;
    unsigned long long unicast_va_ = 0;
    std::size_t multicast_bytes_ = 0;
};

struct MhcCommBundle {
    int rank = 0;
    int tp_size = 1;
    int device = -1;
    std::uint32_t max_rows = 0;
    std::unique_ptr<MhcOneshotContext> oneshot;
    std::unique_ptr<MhcExchangeContext> exchange;
};

// Single-kernel fused NVLS (multimem.ld_reduce + multimem.st) + mHC post-pre / combine / final-collapse
// launch entrypoints (defined in mhc_tp_exchange.cu).
cudaError_t launch_mhc_exchange_nvls_post_pre(const PartialSource& source, const MhcPostPreParams& params, int tp,
                                              bool x_is_f32, bool weight_is_f32, cudaStream_t stream);

cudaError_t launch_mhc_exchange_nvls_combine_post_pre(const PartialSource& source, const MhcPostPreParams& params,
                                                      int tp, bool weight_is_f32, cudaStream_t stream);

cudaError_t launch_mhc_exchange_nvls_final_collapse(const PartialSource& source, const MhcFinalCollapseParams& params,
                                                    int tp, bool x_is_f32, cudaStream_t stream);

cudaError_t launch_mhc_exchange_nvls_combine_final_collapse(const PartialSource& source,
                                                            const MhcFinalCollapseParams& params, int tp,
                                                            cudaStream_t stream);

}  // namespace keel_deepseek_v41::mhc
