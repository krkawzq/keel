#pragma once

#include "common/mhc_wait.h"

#include <cstddef>
#include <cstdint>
#include <string>

namespace deepseek_v41::kernels::sm90a::sample {

inline constexpr int kHeadExchangeMaxTp = 8;
inline constexpr std::uint32_t kHeadExchangeBulkMaxTopK = 128;
inline constexpr std::uint32_t kHeadExchangeBulkMetaWords = 4;  // meta0, meta1, meta2, ready_tag
inline constexpr std::uint32_t kHeadExchangeBulkStrideWords =
    kHeadExchangeBulkMaxTopK + kHeadExchangeBulkMetaWords;  // 132 uint64 words per (slot, rank)
inline constexpr std::uint32_t kHeadExchangeBulkMaxSlots = 528;  // >= 4 CTAs/SM * 132 SMs

struct HeadExchangeLaunchLimits {
    unsigned sample[5]{};
    unsigned verify[5]{};
};

enum class ExchangeTransport { peer_pointer, ipc };

struct HeadExchangeView {
    std::uint64_t* inbox[kHeadExchangeMaxTp]{};
    std::uint32_t* uses = nullptr;
    const unsigned char* arena = nullptr;
    int rank = -1;
    int tp = 0;
    std::uint32_t row_capacity = 0;
    HeadExchangeLaunchLimits limits{};
    // Bulk Top-K / metadata exchange region (shared inside the same IPC arena).
    std::uint64_t* bulk_inbox[kHeadExchangeMaxTp]{};
    std::uint32_t* bulk_uses = nullptr;
    std::uint32_t bulk_slot_capacity = 0;
};

// Owns one rank's HX arena on the current CUDA device. Ranks exchange blobs
// once, outside capture, then bind the same arena into serial launches or
// CUDA Graphs.
class SampleExchange {
public:
    SampleExchange(int rank, int tp, std::uint32_t row_capacity,
                   ExchangeTransport transport = ExchangeTransport::peer_pointer);
    ~SampleExchange();
    SampleExchange(const SampleExchange&) = delete;
    SampleExchange& operator=(const SampleExchange&) = delete;

    // Blobs are concatenated in rank order. Export and import return 0 on
    // success and -1 on error.
    std::size_t blob_bytes() const;
    int export_blob(unsigned char* blob);
    int import_blobs(const unsigned char* blobs);
    // Call on every rank's owning device, then rendezvous before launching.
    cudaError_t prepare();
    // Once all launches have completed, every IPC rank closes its imports
    // before any rank destroys its arena.
    cudaError_t close_imports();
    bool ready() const { return ready_; }
    int rank() const { return rank_; }
    int tp() const { return tp_; }
    int device() const { return device_; }
    std::uint32_t row_capacity() const { return row_capacity_; }
    const std::string& error() const { return error_; }
    void bind(HeadExchangeView* out) const;

    cudaError_t set_wait_timeout(std::uint64_t ns) { return wait_.set_timeout(arena_, ns); }
    const keel_deepseek_v41::mhc::WaitFault* wait_fault() const { return wait_.fault(); }

private:
    int fail(const std::string& message);
    int fail(const char* operation, cudaError_t status);

    keel_deepseek_v41::mhc::wait_detail::WaitFaultPage wait_;
    int rank_, tp_;
    std::uint32_t row_capacity_;
    ExchangeTransport transport_;
    int device_ = -1;
    std::size_t uses_offset_ = 0;
    std::size_t bulk_inbox_offset_ = 0;
    std::size_t bulk_uses_offset_ = 0;
    std::uint32_t bulk_slot_capacity_ = 0;
    unsigned char* arena_ = nullptr;
    unsigned char* peers_[kHeadExchangeMaxTp]{};
    HeadExchangeLaunchLimits limits_{};
    bool ready_ = false;
    std::string error_;
};

}  // namespace deepseek_v41::kernels::sm90a::sample
