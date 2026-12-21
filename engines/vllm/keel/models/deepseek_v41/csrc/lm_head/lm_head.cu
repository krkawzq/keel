// SM90a LM Head dispatch:
// - T <= 16 (or strided T <= 32): streaming HMMA + cp.async (high HBM bandwidth)
// - T >= 17 (up to 4096+): Hopper TMA + SS-WGMMA (HGMMA.64xNx16) warp-specialized
//   persistent kernels (Swap-AB for BN in {32,40,64,80,128,160,192}, Normal-AB for BN in {128,256})
// - Fused LM Head + Local Greedy Argmax with per-row grammar bitmask, dynamic 4-token bans,
//   forced-token fast-exit/compaction, and strict empty (-inf, -1) semantics
// - Fused LM Head + Local Top-K (K <= 64) + Base-2 LSE (FUSE_TOPK_LSE)
// - Sparse-Vocab LM Head GEMV (direct gather over U allowed vocab rows)
// - PDL-pipelined Final RMSNorm + LM Head

#include "common/keel_deepseek_v41_contract.h"
#include "lm_head/lm_head_ops.h"
#include "lm_head/lm_head_placeholder.cuh"
#include "lm_head/lm_head_wgmma.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <torch/types.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

namespace keel_deepseek_v41 {
namespace {

using namespace keel_deepseek_v41::lm_head::detail;
namespace wg = keel_deepseek_v41::lm_head::wgmma;

inline constexpr int kMaxDevs = 64;
inline constexpr int kMaxStreamSlots = 8;
inline constexpr int kScratchMaxT = 4096;
inline constexpr int kScratchMaxVTiles = 512;  // ceil(32768/64)=512 for small_t; persistent WGMMA uses <= 144
inline constexpr int kScratchMaxCounters = 512;
inline constexpr std::size_t kScratchTopkMaxPairs = 65536;  // T * partials_stride <= 65536 covers all T <= 4096

int lm_head_l2_wb_max_t() {
    static const int v = []() {
        const char* env = std::getenv("KEEL_DEEPSEEK_V41_LM_HEAD_L2_WB_MAX_T");
        if (env == nullptr || env[0] == '\0') return 384;
        return std::atoi(env);
    }();
    return v;
}

bool lm_head_row_max_enabled() {
    static const bool v = []() {
        const char* env = std::getenv("KEEL_DEEPSEEK_V41_LM_HEAD_ROW_MAX");
        if (env == nullptr || env[0] == '\0') return true;
        return std::atoi(env) != 0;
    }();
    return v;
}

bool should_keep_logits_in_l2(int64_t T, int64_t W) {
    const int max_t = lm_head_l2_wb_max_t();
    return max_t > 0 && T <= max_t && W <= 32768;
}

struct SmallTVariant {
    int bm;
    int bn;
    int threads;
    int smem;
    const void* entry;
    const void* entry_argmax;
};

template <int BM, int BN, int WM, int STAGES, int THREADS, int BK>
SmallTVariant make_small_variant() {
    return SmallTVariant{
        BM,
        BN,
        THREADS,
        placeholder_smem_bytes<BM, BN, STAGES, BK>(),
        reinterpret_cast<const void*>(&lm_head_placeholder_kernel<BM, BN, WM, STAGES, THREADS, BK, false>),
        reinterpret_cast<const void*>(&lm_head_placeholder_kernel<BM, BN, WM, STAGES, THREADS, BK, true>),
    };
}

const std::array<SmallTVariant, 5>& small_t_variants() {
    static const std::array<SmallTVariant, 5> kVariants = {
        make_small_variant<128, 8, 8, 3, 256, 128>(),   // 0: T<=8, W>16384 (104 KB, 256 CTAs @ 32768, 2 CTAs/SM)
        make_small_variant<64, 8, 4, 3, 128, 256>(),    // 1: T<=8, W<=16384 (110 KB, 256 CTAs @ 16384, 2 CTAs/SM)
        make_small_variant<128, 16, 8, 3, 256, 128>(),  // 2: T=9..16, W>16384 (110 KB, 256 CTAs @ 32768, 2 CTAs/SM)
        make_small_variant<64, 16, 4, 4, 128, 128>(),   // 3: T=9..16, W<=16384 (80 KB, 256 CTAs @ 16384, 2 CTAs/SM)
        make_small_variant<64, 32, 4, 4, 128, 128>(),   // 4: T=17..32 strided fallback
    };
    return kVariants;
}

struct WgmmaVariant {
    int bn;
    int stages;
    int b_box_rows;
    bool swap_ab;
    int cluster;
    int smem;
    int smem_argmax;
    const void* entry;
    const void* entry_argmax;
};

template <int BN, int STAGES, int B_BOX_ROWS, bool SWAP_AB, int CLUSTER = 1>
WgmmaVariant make_wgmma_variant() {
    return WgmmaVariant{
        BN,
        STAGES,
        B_BOX_ROWS,
        SWAP_AB,
        CLUSTER,
        wg::wgmma_smem_bytes<BN, STAGES, SWAP_AB, false>(),
        wg::wgmma_smem_bytes<BN, STAGES, SWAP_AB, true>(),
        reinterpret_cast<const void*>(&wg::lm_head_wgmma_persistent_kernel<BN, STAGES, SWAP_AB, false, CLUSTER>),
        reinterpret_cast<const void*>(&wg::lm_head_wgmma_persistent_kernel<BN, STAGES, SWAP_AB, true, CLUSTER>),
    };
}

enum WgmmaVariantIdx : int {
    kWgmSwap32 = 0,
    kWgmSwap40 = 1,
    kWgmSwap64 = 2,
    kWgmSwap80 = 3,
    kWgmSwap128 = 4,
    kWgmSwap160 = 5,
    kWgmNorm128 = 6,
    kWgmNorm256 = 7,
    kWgmSwap160C2 = 8,
    kWgmSwap192C2 = 9,
    kWgmNorm128C2 = 10,
    kWgmNorm256C2 = 11,
};

const std::array<WgmmaVariant, 12>& wgmma_variants() {
    static const std::array<WgmmaVariant, 12> kVariants = {
        make_wgmma_variant<32, 6, 32, true, 1>(),     // 0: Swap-AB BN=32 C1
        make_wgmma_variant<40, 6, 40, true, 1>(),     // 1: Swap-AB BN=40 C1
        make_wgmma_variant<64, 6, 64, true, 1>(),     // 2: Swap-AB BN=64 C1
        make_wgmma_variant<80, 6, 80, true, 1>(),     // 3: Swap-AB BN=80 C1 (0% waste @ T=80!)
        make_wgmma_variant<128, 5, 128, true, 1>(),   // 4: Swap-AB BN=128 C1
        make_wgmma_variant<160, 5, 160, true, 1>(),   // 5: Swap-AB BN=160 C1
        make_wgmma_variant<128, 5, 128, false, 1>(),  // 6: Normal-AB BN=128 C1
        make_wgmma_variant<256, 4, 128, false, 1>(),  // 7: Normal-AB BN=256 C1
        make_wgmma_variant<160, 5, 160, true, 2>(),   // 8: Swap-AB BN=160 C2 (TMA multicast W @ T=257..320, 640!)
        make_wgmma_variant<192, 4, 192, true, 2>(),   // 9: Swap-AB BN=192 C2 (TMA multicast W @ T=321..384, 768!)
        make_wgmma_variant<128, 5, 128, false, 2>(),  // 10: Normal-AB BN=128 C2 (TMA multicast W!)
        make_wgmma_variant<256, 4, 128, false, 2>(),  // 11: Normal-AB BN=256 C2 (TMA multicast W!)
    };
    return kVariants;
}

// Per-(device, stream) scratch buffers (up to kMaxStreamSlots concurrent streams per device)
// so concurrent CUDA streams on the same GPU never clobber argmax_partials, x_norm_buf,
// active_row_map, or topk_partials. Unwarmed streams under active CUDA graph capture safely
// reuse pre-allocated slot 0 without calling cudaMalloc.
struct RowMaxCacheEntry {
    bool valid = false;
    const void* data_ptr = nullptr;
    std::optional<c10::weak_intrusive_ptr<c10::StorageImpl>> storage_weak;
    int64_t rows = 0;
    int64_t row_stride = 0;
    int64_t width = 0;
    bool has_version = false;
    std::uint32_t tensor_version = 0u;
    const std::uint32_t* row_max_ord = nullptr;
};

struct StreamScratch {
    std::atomic<std::uintptr_t> stream_key{0};  // 0 = unused, else (uintptr_t)stream + 1
    std::uint64_t* argmax_partials = nullptr;
    std::uint32_t* argmax_counters = nullptr;
    std::uint16_t* x_norm_buf = nullptr;
    std::int32_t* active_row_map = nullptr;
    std::int32_t* active_row_count = nullptr;
    std::uint32_t* local_row_max_ord = nullptr;
    std::atomic<bool> topk_ready{false};
    std::uint64_t* topk_partials = nullptr;
    float2* lse_partials = nullptr;
    int max_t = 0;
    bool is_ephemeral_capture = false;
    std::vector<at::Tensor> capture_owners;
    std::mutex row_max_mu;
    RowMaxCacheEntry row_max_cache;
};

thread_local StreamScratch* g_tls_capture_scratch = nullptr;

struct CaptureCounterPool {
    static constexpr int kPoolSlots = 64;
    std::uint32_t* slab = nullptr;
    std::atomic<std::uint64_t> free_mask{0ull};
    std::atomic<bool> retired{false};
};

struct DeviceState {
    std::atomic<bool> prepared{false};
    std::mutex mu;
    int sm_count = 132;
    std::atomic<int> num_slots{0};
    StreamScratch slots[kMaxStreamSlots];
    std::vector<std::unique_ptr<StreamScratch>> overflow_slots;
    std::atomic<bool> has_captured_outputs{false};
    bool capture_storage_overflow = false;
    std::vector<c10::weak_intrusive_ptr<c10::StorageImpl>> captured_output_storages;
    std::shared_ptr<CaptureCounterPool> capture_counter_pool;
};

DeviceState& device_state_for(int device) {
    // Immortal heap array avoids static destruction ordering hazards with late CUDA callbacks.
    static auto* s = new std::array<DeviceState, kMaxDevs>();
    return (*s)[device];
}

struct CaptureCounterLease {
    std::shared_ptr<CaptureCounterPool> pool;
    int slot = -1;
};

void CUDART_CB release_capture_counter_cb(void* raw) {
    auto* lease = static_cast<CaptureCounterLease*>(raw);
    if (lease == nullptr) return;
    if (lease->pool && lease->slot >= 0 && lease->slot < CaptureCounterPool::kPoolSlots &&
        !lease->pool->retired.load(std::memory_order_acquire)) {
        lease->pool->free_mask.fetch_or(
            1ull << static_cast<unsigned>(lease->slot), std::memory_order_release);
    }
    delete lease;
}

std::shared_ptr<CaptureCounterPool> ensure_capture_counter_pool_locked(
    DeviceState& dev, cudaStream_t stream, bool sync_and_publish) {
    if (dev.capture_counter_pool && !dev.capture_counter_pool->retired.load(std::memory_order_acquire)) {
        return dev.capture_counter_pool;
    }
    const std::size_t total_elems =
        static_cast<std::size_t>(CaptureCounterPool::kPoolSlots) *
        static_cast<std::size_t>(kScratchMaxCounters);
    const std::size_t total_bytes = total_elems * sizeof(std::uint32_t);
    std::uint32_t* slab = nullptr;
    if (cudaMalloc(&slab, total_bytes) != cudaSuccess || slab == nullptr) {
        (void)cudaGetLastError();
        return nullptr;
    }
    if (cudaMemsetAsync(slab, 0, total_bytes, stream) != cudaSuccess) {
        (void)cudaGetLastError();
        (void)cudaFree(slab);
        return nullptr;
    }
    if (sync_and_publish) {
        if (cudaStreamSynchronize(stream) != cudaSuccess) {
            (void)cudaGetLastError();
            (void)cudaFree(slab);
            return nullptr;
        }
    }
    auto pool = std::make_shared<CaptureCounterPool>();
    pool->slab = slab;
    if (sync_and_publish) {
        pool->free_mask.store(~0ull, std::memory_order_release);
    }
    dev.capture_counter_pool = pool;
    return pool;
}

std::uint32_t* acquire_graph_capture_counter(int device, cudaStream_t stream) {
    if (device < 0 || device >= kMaxDevs) return nullptr;
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    unsigned long long cap_id = 0ull;
    cudaGraph_t graph = nullptr;
    if (cudaStreamGetCaptureInfo(stream, &cap_status, &cap_id, &graph) != cudaSuccess ||
        cap_status != cudaStreamCaptureStatusActive || graph == nullptr) {
        return nullptr;
    }
    auto& dev = device_state_for(device);
    std::shared_ptr<CaptureCounterPool> pool;
    {
        std::lock_guard<std::mutex> lock(dev.mu);
        pool = dev.capture_counter_pool;
    }
    if (!pool || pool->slab == nullptr || pool->retired.load(std::memory_order_acquire)) {
        return nullptr;
    }
    int slot = -1;
    std::uint64_t mask = pool->free_mask.load(std::memory_order_acquire);
    while (mask != 0ull) {
        const int bit = __builtin_ctzll(mask);
        const std::uint64_t next = mask & ~(1ull << static_cast<unsigned>(bit));
        if (pool->free_mask.compare_exchange_weak(
                mask, next, std::memory_order_acq_rel, std::memory_order_acquire)) {
            slot = bit;
            break;
        }
    }
    if (slot < 0) return nullptr;

    std::uint32_t* ptr =
        pool->slab + static_cast<std::size_t>(slot) * static_cast<std::size_t>(kScratchMaxCounters);
    auto* lease = new CaptureCounterLease{std::move(pool), slot};
    cudaUserObject_t obj = nullptr;
    if (cudaUserObjectCreate(&obj, lease, &release_capture_counter_cb, 1u, cudaUserObjectNoDestructorSync) != cudaSuccess) {
        (void)cudaGetLastError();
        release_capture_counter_cb(lease);
        return nullptr;
    }
    if (cudaGraphRetainUserObject(graph, obj, 1u, cudaGraphUserObjectMove) != cudaSuccess) {
        (void)cudaGetLastError();
        (void)cudaUserObjectRelease(obj, 1u);
        return nullptr;
    }
    return ptr;
}

void clear_row_max_entry(RowMaxCacheEntry& e) {
    e.valid = false;
    e.data_ptr = nullptr;
    e.storage_weak.reset();
    e.rows = 0;
    e.row_stride = 0;
    e.width = 0;
    e.has_version = false;
    e.tensor_version = 0u;
    e.row_max_ord = nullptr;
}

std::size_t logits_tensor_byte_span(const at::Tensor& dst) {
    if (!dst.defined() || dst.data_ptr() == nullptr) return 0u;
    if (dst.dim() == 2 && dst.size(0) > 0 && dst.stride(0) > 0) {
        return static_cast<std::size_t>(dst.size(0)) * static_cast<std::size_t>(dst.stride(0)) * sizeof(float);
    }
    if (dst.numel() > 0) {
        return static_cast<std::size_t>(dst.numel()) * static_cast<std::size_t>(dst.element_size());
    }
    return 0u;
}

void invalidate_range_locked(
    DeviceState& dev,
    const void* logits_ptr,
    std::size_t byte_len) {
    if (logits_ptr == nullptr) return;
    const auto q_beg = reinterpret_cast<std::uintptr_t>(logits_ptr);
    const std::size_t q_bytes = (byte_len > 0u) ? byte_len : 1u;
    const auto q_end = (q_beg + q_bytes >= q_beg) ? (q_beg + q_bytes) : ~std::uintptr_t{0};
    auto clear_if_match = [q_beg, q_end](StreamScratch& sc) {
        std::lock_guard<std::mutex> lock(sc.row_max_mu);
        auto& e = sc.row_max_cache;
        if (!e.valid || e.data_ptr == nullptr) return;
        const auto e_beg = reinterpret_cast<std::uintptr_t>(e.data_ptr);
        const std::size_t e_bytes = (e.rows > 0 && e.row_stride > 0)
            ? (static_cast<std::size_t>(e.rows) * static_cast<std::size_t>(e.row_stride) * sizeof(float))
            : sizeof(float);
        const auto e_end = (e_beg + e_bytes >= e_beg) ? (e_beg + e_bytes) : ~std::uintptr_t{0};
        if (q_beg < e_end && e_beg < q_end) {
            clear_row_max_entry(e);
        }
    };
    const int n = dev.num_slots.load(std::memory_order_relaxed);
    for (int i = 0; i < n; ++i) {
        clear_if_match(dev.slots[i]);
    }
    for (auto& up : dev.overflow_slots) {
        clear_if_match(*up);
    }
}

void mark_captured_output_storage_locked(
    DeviceState& dev,
    const at::Tensor& dst,
    std::vector<c10::intrusive_ptr<c10::StorageImpl>>& storage_trash) {
    if (!dst.defined() || !dst.has_storage()) return;
    auto* target_impl = dst.storage().unsafeGetStorageImpl();
    auto clear_same_storage = [target_impl, &storage_trash](StreamScratch& sc) {
        std::lock_guard<std::mutex> lock(sc.row_max_mu);
        auto& e = sc.row_max_cache;
        if (!e.valid || !e.storage_weak.has_value()) return;
        if (e.storage_weak->expired()) {
            clear_row_max_entry(e);
            return;
        }
        auto locked = e.storage_weak->lock();
        if (!locked) {
            clear_row_max_entry(e);
            return;
        }
        const bool same = (locked.get() == target_impl);
        storage_trash.push_back(std::move(locked));
        if (same) {
            clear_row_max_entry(e);
        }
    };
    const int n = dev.num_slots.load(std::memory_order_relaxed);
    for (int i = 0; i < n; ++i) {
        clear_same_storage(dev.slots[i]);
    }
    for (auto& up : dev.overflow_slots) {
        clear_same_storage(*up);
    }
    bool found = false;
    auto& list = dev.captured_output_storages;
    std::size_t write_idx = 0u;
    for (std::size_t i = 0; i < list.size(); ++i) {
        if (list[i].expired()) continue;
        auto locked = list[i].lock();
        if (!locked) continue;
        if (locked.get() == target_impl) found = true;
        storage_trash.push_back(std::move(locked));
        if (write_idx != i) list[write_idx] = std::move(list[i]);
        ++write_idx;
    }
    list.erase(list.begin() + static_cast<std::ptrdiff_t>(write_idx), list.end());
    if (!found) {
        constexpr std::size_t kMaxTrackedCapturedStorages = 4096u;
        if (list.size() < kMaxTrackedCapturedStorages) {
            list.push_back(dst.storage().getWeakStorageImpl());
        } else {
            dev.capture_storage_overflow = true;
        }
    }
    dev.has_captured_outputs.store(true, std::memory_order_release);
}

bool is_captured_output_storage_locked(
    DeviceState& dev,
    const at::Tensor& dst,
    std::vector<c10::intrusive_ptr<c10::StorageImpl>>& storage_trash) {
    if (!dst.defined() || !dst.has_storage()) return false;
    if (!dev.has_captured_outputs.load(std::memory_order_acquire)) return false;
    if (dev.capture_storage_overflow) return true;
    auto* target_impl = dst.storage().unsafeGetStorageImpl();
    auto& list = dev.captured_output_storages;
    bool found = false;
    std::size_t write_idx = 0u;
    for (std::size_t i = 0; i < list.size(); ++i) {
        if (list[i].expired()) continue;
        auto locked = list[i].lock();
        if (!locked) continue;
        if (locked.get() == target_impl) found = true;
        storage_trash.push_back(std::move(locked));
        if (write_idx != i) list[write_idx] = std::move(list[i]);
        ++write_idx;
    }
    list.erase(list.begin() + static_cast<std::ptrdiff_t>(write_idx), list.end());
    if (list.empty() && !dev.capture_storage_overflow) {
        dev.has_captured_outputs.store(false, std::memory_order_release);
    }
    return found;
}

void alloc_stream_scratch(StreamScratch& sc, cudaStream_t stream) {
    sc.max_t = kScratchMaxT;
    const std::size_t partials_bytes =
        static_cast<std::size_t>(kScratchMaxVTiles) * static_cast<std::size_t>(kScratchMaxT) * sizeof(std::uint64_t);
    TORCH_CHECK(cudaMalloc(&sc.argmax_partials, partials_bytes) == cudaSuccess,
                "lm_head: cudaMalloc(argmax_partials) failed");
    TORCH_CHECK(cudaMalloc(&sc.argmax_counters, static_cast<std::size_t>(kScratchMaxCounters) * sizeof(std::uint32_t)) == cudaSuccess,
                "lm_head: cudaMalloc(argmax_counters) failed");
    TORCH_CHECK(cudaMemsetAsync(sc.argmax_counters, 0,
                                static_cast<std::size_t>(kScratchMaxCounters) * sizeof(std::uint32_t), stream) == cudaSuccess,
                "lm_head: cudaMemsetAsync(argmax_counters) failed");
    TORCH_CHECK(cudaMalloc(&sc.x_norm_buf, static_cast<std::size_t>(kScratchMaxT) * kK * sizeof(std::uint16_t)) == cudaSuccess,
                "lm_head: cudaMalloc(x_norm_buf) failed");
    TORCH_CHECK(cudaMalloc(&sc.active_row_map, static_cast<std::size_t>(kScratchMaxT) * sizeof(std::int32_t)) == cudaSuccess,
                "lm_head: cudaMalloc(active_row_map) failed");
    TORCH_CHECK(cudaMalloc(&sc.active_row_count, 256u) == cudaSuccess,
                "lm_head: cudaMalloc(active_row_count) failed");
    TORCH_CHECK(cudaMalloc(&sc.local_row_max_ord, static_cast<std::size_t>(kScratchMaxT) * sizeof(std::uint32_t)) == cudaSuccess,
                "lm_head: cudaMalloc(local_row_max_ord) failed");
}

void record_row_max_cache(
    int device, cudaStream_t stream, StreamScratch& sc, const at::Tensor& dst, std::uint32_t* row_max_ord) {
    if (device < 0 || device >= kMaxDevs) return;
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool capturing = sc.is_ephemeral_capture ||
                           (cudaStreamIsCapturing(stream, &cap_status) != cudaSuccess ||
                            cap_status != cudaStreamCaptureStatusNone);
    auto& dev = device_state_for(device);
    // Keep any locked StorageImpl handles alive until after mutex release.
    std::vector<c10::intrusive_ptr<c10::StorageImpl>> storage_trash;
    // Acquire dev.mu -> sc.row_max_mu atomically so capture-storage inspection and
    // cache publication cannot interleave with concurrent capture registration.
    std::lock_guard<std::mutex> dev_lock(dev.mu);
    if (dst.defined() && dst.data_ptr() != nullptr) {
        invalidate_range_locked(dev, dst.data_ptr(), logits_tensor_byte_span(dst));
    }
    if (capturing) {
        mark_captured_output_storage_locked(dev, dst, storage_trash);
        return;
    }
    const bool captured_storage = is_captured_output_storage_locked(dev, dst, storage_trash);
    std::lock_guard<std::mutex> lock(sc.row_max_mu);
    auto& e = sc.row_max_cache;
    // Skip caching when tensor version tracking is disabled (e.g. inference_mode tensors)
    // or when the storage was written during CUDA Graph capture.
    const bool version_ok = dst.defined() && dst.unsafeGetTensorImpl()->version_counter().enabled();
    if (row_max_ord == nullptr || !version_ok || captured_storage) {
        clear_row_max_entry(e);
        return;
    }
    e.valid = true;
    e.data_ptr = dst.data_ptr();
    e.storage_weak = dst.storage().getWeakStorageImpl();
    e.rows = dst.size(0);
    e.row_stride = dst.stride(0);
    e.width = dst.size(1);
    const auto& vc = dst.unsafeGetTensorImpl()->version_counter();
    e.has_version = true;
    e.tensor_version = vc.current_version();
    e.row_max_ord = row_max_ord;
}

void set_smem_attr(const void* fn, int smem_bytes) {
    const cudaError_t err =
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
    TORCH_CHECK(err == cudaSuccess,
                "lm_head: cudaFuncSetAttribute(MaxDynamicSharedMemorySize=", smem_bytes,
                ") failed: ", cudaGetErrorString(err));
    (void)cudaFuncSetAttribute(
        fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
}

void ensure_lm_head_prepared(int device, cudaStream_t stream) {
    TORCH_CHECK(device >= 0 && device < kMaxDevs, "lm_head: invalid device ", device);
    auto& dev = device_state_for(device);
    if (dev.prepared.load(std::memory_order_acquire)) return;
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    (void)cudaStreamIsCapturing(stream, &cap_status);
    TORCH_CHECK(cap_status == cudaStreamCaptureStatusNone,
                "lm_head: run one eager warmup call on device ", device, " before CUDA Graph capture");
    std::lock_guard<std::mutex> lock(dev.mu);
    if (dev.prepared.load(std::memory_order_relaxed)) return;
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));

    for (const auto& v : small_t_variants()) {
        set_smem_attr(v.entry, v.smem);
        set_smem_attr(v.entry_argmax, v.smem);
    }
    for (const auto& v : wgmma_variants()) {
        set_smem_attr(v.entry, v.smem);
        if (v.entry_argmax != nullptr) {
            set_smem_attr(v.entry_argmax, v.smem_argmax);
        }
    }
    set_smem_attr(
        reinterpret_cast<const void*>(&wg::lm_head_wgmma_topk_lse_kernel<4>),
        wg::wgmma_topk_lse_smem_bytes<4>());

    int sm_count = 132;
    (void)cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device);
    dev.sm_count = std::max(1, sm_count);

    // Pre-allocate slot 0 for the prepare stream and slot 1 as an unclaimed capture slot
    // so an unwarmed CUDA Graph capture stream never aliases the prepare stream's scratch.
    auto& sc0 = dev.slots[0];
    alloc_stream_scratch(sc0, stream);
    auto& sc1 = dev.slots[1];
    alloc_stream_scratch(sc1, stream);
    auto counter_pool = ensure_capture_counter_pool_locked(dev, stream, /*sync_and_publish=*/false);
    TORCH_CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "lm_head: scratch sync failed");
    if (counter_pool) {
        counter_pool->free_mask.store(~0ull, std::memory_order_release);
    }
    sc0.stream_key.store(reinterpret_cast<std::uintptr_t>(stream) + 1u, std::memory_order_release);
    sc1.stream_key.store(0u, std::memory_order_release);
    dev.num_slots.store(2, std::memory_order_release);
    dev.prepared.store(true, std::memory_order_release);
}

StreamScratch* try_find_persistent_scratch(int device, cudaStream_t stream) {
    auto& dev = device_state_for(device);
    const std::uintptr_t key = reinterpret_cast<std::uintptr_t>(stream) + 1u;
    const int n = dev.num_slots.load(std::memory_order_acquire);
    for (int i = 0; i < n; ++i) {
        if (dev.slots[i].stream_key.load(std::memory_order_acquire) == key) {
            return &dev.slots[i];
        }
    }
    std::lock_guard<std::mutex> lock(dev.mu);
    const int cur = dev.num_slots.load(std::memory_order_relaxed);
    for (int i = 0; i < cur; ++i) {
        if (dev.slots[i].stream_key.load(std::memory_order_relaxed) == key) {
            return &dev.slots[i];
        }
    }
    for (auto& up : dev.overflow_slots) {
        if (up->stream_key.load(std::memory_order_relaxed) == key) {
            return up.get();
        }
    }
    return nullptr;
}

struct ScopedLmHeadScratch {
    StreamScratch* prev_tls = nullptr;
    std::unique_ptr<StreamScratch> ephemeral;

    ScopedLmHeadScratch(int device, cudaStream_t stream) : prev_tls(g_tls_capture_scratch) {
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        (void)cudaStreamIsCapturing(stream, &cap_status);
        if (cap_status == cudaStreamCaptureStatusNone) return;

        // Allocate isolated graph-pool scratch during CUDA Graph capture so independent graphs
        // captured on the same stream never alias scratch buffers on concurrent replay.
        auto sc = std::make_unique<StreamScratch>();
        sc->is_ephemeral_capture = true;
        sc->max_t = kScratchMaxT;
        const auto opts = at::TensorOptions().device(at::Device(at::kCUDA, static_cast<c10::DeviceIndex>(device)));
        const int64_t partials_u64 =
            static_cast<int64_t>(kScratchMaxVTiles) * static_cast<int64_t>(kScratchMaxT);
        sc->capture_owners.reserve(8);
        sc->capture_owners.push_back(at::empty({partials_u64}, opts.dtype(at::kLong)));
        sc->argmax_partials = reinterpret_cast<std::uint64_t*>(sc->capture_owners.back().data_ptr<int64_t>());
        if (std::uint32_t* pooled_cnt = acquire_graph_capture_counter(device, stream)) {
            sc->argmax_counters = pooled_cnt;
        } else {
            sc->capture_owners.push_back(at::zeros({kScratchMaxCounters}, opts.dtype(at::kInt)));
            sc->argmax_counters = reinterpret_cast<std::uint32_t*>(sc->capture_owners.back().data_ptr<int32_t>());
        }
        sc->capture_owners.push_back(at::empty({static_cast<int64_t>(kScratchMaxT) * kK}, opts.dtype(at::kShort)));
        sc->x_norm_buf = reinterpret_cast<std::uint16_t*>(sc->capture_owners.back().data_ptr<int16_t>());
        sc->capture_owners.push_back(at::empty({kScratchMaxT}, opts.dtype(at::kInt)));
        sc->active_row_map = sc->capture_owners.back().data_ptr<std::int32_t>();
        sc->capture_owners.push_back(at::empty({64}, opts.dtype(at::kInt)));
        sc->active_row_count = sc->capture_owners.back().data_ptr<std::int32_t>();
        sc->capture_owners.push_back(at::empty({kScratchMaxT}, opts.dtype(at::kInt)));
        sc->local_row_max_ord = reinterpret_cast<std::uint32_t*>(sc->capture_owners.back().data_ptr<int32_t>());
        g_tls_capture_scratch = sc.get();
        ephemeral = std::move(sc);
    }

    ~ScopedLmHeadScratch() {
        g_tls_capture_scratch = prev_tls;
    }
};

StreamScratch& scratch_for(int device, cudaStream_t stream) {
    if (g_tls_capture_scratch != nullptr) {
        return *g_tls_capture_scratch;
    }
    auto& dev = device_state_for(device);
    const std::uintptr_t key = reinterpret_cast<std::uintptr_t>(stream) + 1u;
    const int n = dev.num_slots.load(std::memory_order_acquire);
    for (int i = 0; i < n; ++i) {
        if (dev.slots[i].stream_key.load(std::memory_order_acquire) == key) {
            return dev.slots[i];
        }
    }
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    (void)cudaStreamIsCapturing(stream, &cap_status);
    const bool capturing = (cap_status != cudaStreamCaptureStatusNone);

    std::lock_guard<std::mutex> lock(dev.mu);
    const int cur = dev.num_slots.load(std::memory_order_relaxed);
    for (int i = 0; i < cur; ++i) {
        if (dev.slots[i].stream_key.load(std::memory_order_relaxed) == key) {
            return dev.slots[i];
        }
    }
    for (auto& up : dev.overflow_slots) {
        if (up->stream_key.load(std::memory_order_relaxed) == key) {
            return *up;
        }
    }
    // Claim an already-allocated unclaimed slot if available (safe during CUDA Graph capture).
    for (int i = 0; i < cur; ++i) {
        if (dev.slots[i].stream_key.load(std::memory_order_relaxed) == 0u) {
            dev.slots[i].stream_key.store(key, std::memory_order_release);
            return dev.slots[i];
        }
    }
    TORCH_CHECK(!capturing,
                "lm_head: stream is not warmed for concurrent CUDA Graph capture; "
                "run one eager warmup call on this stream before capturing");
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    (void)ensure_capture_counter_pool_locked(dev, stream, /*sync_and_publish=*/true);
    if (cur < kMaxStreamSlots) {
        auto& sc = dev.slots[cur];
        alloc_stream_scratch(sc, stream);
        sc.stream_key.store(key, std::memory_order_release);
        dev.num_slots.store(cur + 1, std::memory_order_release);
        return sc;
    }
    auto sc = std::make_unique<StreamScratch>();
    alloc_stream_scratch(*sc, stream);
    sc->stream_key.store(key, std::memory_order_release);
    StreamScratch* raw = sc.get();
    dev.overflow_slots.push_back(std::move(sc));
    return *raw;
}

bool ensure_topk_scratch(int device, StreamScratch& sc, cudaStream_t stream) {
    if (sc.topk_ready.load(std::memory_order_acquire)) return true;
    if (sc.is_ephemeral_capture) {
        const auto opts = at::TensorOptions().device(at::Device(at::kCUDA, static_cast<c10::DeviceIndex>(device)));
        sc.capture_owners.push_back(
            at::empty({static_cast<int64_t>(kScratchTopkMaxPairs) * wg::kMaxTopK}, opts.dtype(at::kLong)));
        sc.topk_partials = reinterpret_cast<std::uint64_t*>(sc.capture_owners.back().data_ptr<int64_t>());
        sc.capture_owners.push_back(
            at::empty({static_cast<int64_t>(kScratchTopkMaxPairs) * 2}, opts.dtype(at::kFloat)));
        sc.lse_partials = reinterpret_cast<float2*>(sc.capture_owners.back().data_ptr<float>());
        sc.topk_ready.store(true, std::memory_order_release);
        return true;
    }
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    (void)cudaStreamIsCapturing(stream, &cap_status);
    if (cap_status != cudaStreamCaptureStatusNone) {
        return false;
    }
    auto& dev = device_state_for(device);
    std::lock_guard<std::mutex> lock(dev.mu);
    if (sc.topk_ready.load(std::memory_order_relaxed)) return true;
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    TORCH_CHECK(cudaMalloc(&sc.topk_partials, kScratchTopkMaxPairs * wg::kMaxTopK * sizeof(std::uint64_t)) == cudaSuccess,
                "lm_head: cudaMalloc(topk_partials) failed");
    TORCH_CHECK(cudaMalloc(&sc.lse_partials, kScratchTopkMaxPairs * sizeof(float2)) == cudaSuccess,
                "lm_head: cudaMalloc(lse_partials) failed");
    sc.topk_ready.store(true, std::memory_order_release);
    return true;
}

int select_wgmma_variant(int64_t T, int64_t W, bool fuse_argmax) {
    if (T <= 32) return kWgmSwap32;
    if (T <= 40) return kWgmSwap40;
    if (T <= 64) return kWgmSwap64;
    if (T <= 80) return kWgmSwap80;
    if (T <= 128) {
        return (W <= 16384) ? kWgmNorm128 : kWgmNorm256;
    }
    if (!fuse_argmax && T <= 160) return kWgmSwap160;
    if (T <= 256) {
        return (fuse_argmax && W <= 16384) ? kWgmNorm128C2 : kWgmNorm256C2;
    }
    // T = 257..384: full logits use 2-CTA multicast Swap-AB (1x W read); fused argmax uses
    // Normal-AB (kWgmNorm256/128) to avoid Swap-AB SMEM cross-row argmax reduction overhead.
    if (!fuse_argmax && T <= 320) return kWgmSwap160C2;
    if (!fuse_argmax && T <= 384) return kWgmSwap192C2;
    if (!fuse_argmax && T == 640) return kWgmSwap160C2;
    const int num_m_tiles = static_cast<int>((T + 127) / 128);
    if ((num_m_tiles & 1) == 0) {
        return (W <= 16384 && T < 1024) ? kWgmNorm128C2 : kWgmNorm256C2;
    }
    return (W <= 16384 && T < 1024) ? kWgmNorm128 : kWgmNorm256;
}

void* resolve_device_accessible_ptr(const at::Tensor& t, int device, const char* op_name, const char* name) {
    if (t.is_cuda()) {
        TORCH_CHECK(t.get_device() == device, op_name, ": ", name, " must be on device ", device, ", got ", t.get_device());
        return t.data_ptr();
    }
    void* dev_ptr = nullptr;
    const cudaError_t err = cudaHostGetDevicePointer(&dev_ptr, t.data_ptr(), 0);
    TORCH_CHECK(err == cudaSuccess && dev_ptr != nullptr, op_name, ": ", name,
                " must be a CUDA tensor or pinned/mapped host tensor (", cudaGetErrorString(err), ")");
    return dev_ptr;
}

struct MaskDispatchArgs {
    const std::uint32_t* banned_bitmask = nullptr;
    int banned_is_global = 0;
    int banned_words = 0;
    const std::int32_t* grammar_bitmask = nullptr;
    int grammar_stride_words = 0;
    int grammar_capacity = 0;
    int bitmask_is_sharded = 1;
    int bitmask_per_row = 1;
    const std::uint8_t* grammar_active = nullptr;
    int grammar_active_capacity = 0;
    const std::int32_t* dynamic_banned_tokens = nullptr;
    int dynamic_banned_capacity = 0;
    const std::int32_t* row_requests = nullptr;
    const std::int32_t* forced_tokens = nullptr;
    int forced_tokens_capacity = 0;
    const std::int32_t* any_unforced_row_dev = nullptr;
    int total_vocab = kVocabSize;
};

MaskDispatchArgs parse_mask_args(
    int64_t T,
    int64_t W,
    int64_t vocab_begin,
    int device,
    const char* op_name,
    const c10::optional<at::Tensor>& banned_bitmask,
    const c10::optional<at::Tensor>& grammar_bitmask,
    bool bitmask_is_sharded,
    bool bitmask_per_row,
    const c10::optional<at::Tensor>& grammar_active,
    const c10::optional<at::Tensor>& dynamic_banned_tokens,
    const c10::optional<at::Tensor>& row_requests,
    const c10::optional<at::Tensor>& forced_tokens,
    const c10::optional<at::Tensor>& any_unforced_row_dev,
    int64_t total_vocab_arg = 0) {
    MaskDispatchArgs m{};
    m.bitmask_is_sharded = bitmask_is_sharded ? 1 : 0;
    m.bitmask_per_row = bitmask_per_row ? 1 : 0;

    if (row_requests.has_value() && row_requests->defined()) {
        const auto& rr = *row_requests;
        TORCH_CHECK(rr.is_contiguous() && rr.scalar_type() == at::kInt && rr.numel() >= T,
                    op_name, ": row_requests must be contiguous int32 with numel >= ", T);
        m.row_requests = static_cast<const std::int32_t*>(resolve_device_accessible_ptr(rr, device, op_name, "row_requests"));
    }
    if (grammar_bitmask.has_value() && grammar_bitmask->defined()) {
        const auto& gm = *grammar_bitmask;
        const int64_t need_words = bitmask_is_sharded ? ((W + 31) / 32) : ((std::max<int64_t>(0, vocab_begin) + W + 31) / 32);
        const int64_t min_rows = bitmask_per_row ? T : (m.row_requests != nullptr ? 1 : T);
        TORCH_CHECK(gm.is_contiguous() && gm.scalar_type() == at::kInt && gm.dim() == 2 &&
                        gm.size(0) >= min_rows && gm.size(1) >= need_words,
                    op_name, ": grammar_bitmask must be contiguous 2D int32 [>=", min_rows, ", >=", need_words, "]");
        m.grammar_bitmask = static_cast<const std::int32_t*>(resolve_device_accessible_ptr(gm, device, op_name, "grammar_bitmask"));
        m.grammar_stride_words = static_cast<int>(gm.size(1));
        m.grammar_capacity = static_cast<int>(gm.size(0));
    }
    if (grammar_active.has_value() && grammar_active->defined()) {
        const auto& ga = *grammar_active;
        TORCH_CHECK(ga.is_contiguous() && (ga.scalar_type() == at::kByte || ga.scalar_type() == at::kBool) && ga.numel() >= 1,
                    op_name, ": grammar_active must be contiguous uint8/bool with numel >= 1");
        m.grammar_active = static_cast<const std::uint8_t*>(resolve_device_accessible_ptr(ga, device, op_name, "grammar_active"));
        m.grammar_active_capacity = static_cast<int>(ga.numel());
    }
    if (dynamic_banned_tokens.has_value() && dynamic_banned_tokens->defined()) {
        const auto& db = *dynamic_banned_tokens;
        TORCH_CHECK(db.is_contiguous() && db.scalar_type() == at::kInt && db.dim() == 2 && db.size(1) == 4 && db.size(0) >= 1,
                    op_name, ": dynamic_banned_tokens must be contiguous 2D int32 [>=1, 4]");
        m.dynamic_banned_tokens = static_cast<const std::int32_t*>(resolve_device_accessible_ptr(db, device, op_name, "dynamic_banned_tokens"));
        m.dynamic_banned_capacity = static_cast<int>(db.size(0));
    }
    if (forced_tokens.has_value() && forced_tokens->defined()) {
        const auto& ft = *forced_tokens;
        TORCH_CHECK(ft.is_contiguous() && ft.scalar_type() == at::kInt && ft.numel() >= 1,
                    op_name, ": forced_tokens must be contiguous int32 with numel >= 1");
        m.forced_tokens = static_cast<const std::int32_t*>(resolve_device_accessible_ptr(ft, device, op_name, "forced_tokens"));
        m.forced_tokens_capacity = static_cast<int>(ft.numel());
    }
    if (any_unforced_row_dev.has_value() && any_unforced_row_dev->defined()) {
        const auto& au = *any_unforced_row_dev;
        TORCH_CHECK(au.is_contiguous() && au.scalar_type() == at::kInt && au.numel() >= 1,
                    op_name, ": any_unforced_row_dev must be contiguous int32 with numel >= 1");
        m.any_unforced_row_dev = static_cast<const std::int32_t*>(resolve_device_accessible_ptr(au, device, op_name, "any_unforced_row_dev"));
    }
    int64_t tv = total_vocab_arg;
    if (tv > 0) {
        TORCH_CHECK(vocab_begin + W <= tv && tv <= INT32_MAX,
                    op_name, ": total_vocab (", tv, ") must be >= vocab_begin + W (",
                    vocab_begin + W, ") and fit int32");
    } else if (!bitmask_is_sharded && m.grammar_bitmask != nullptr && m.grammar_stride_words > 0) {
        tv = std::max<int64_t>(vocab_begin + W, static_cast<int64_t>(m.grammar_stride_words) * 32);
    } else {
        tv = std::max<int64_t>(vocab_begin + W, static_cast<int64_t>(kVocabSize));
    }
    TORCH_CHECK(tv <= INT32_MAX, op_name, ": resolved total_vocab exceeds int32");
    m.total_vocab = static_cast<int>(tv);

    if (banned_bitmask.has_value() && banned_bitmask->defined()) {
        const auto& bm = *banned_bitmask;
        const int64_t local_words = (W + 31) / 32;
        const int64_t global_words = (tv + 31) / 32;
        TORCH_CHECK(bm.is_cuda() && bm.get_device() == device && bm.is_contiguous() &&
                        bm.scalar_type() == at::kInt && bm.numel() >= local_words,
                    op_name, ": banned_bitmask must be contiguous int32 on the input GPU with numel >= ", local_words);
        m.banned_bitmask = reinterpret_cast<const std::uint32_t*>(bm.data_ptr<std::int32_t>());
        m.banned_words = static_cast<int>(std::min<int64_t>(bm.numel(), INT32_MAX));
        m.banned_is_global = (bm.numel() >= global_words) ? 1 : 0;
    }
    return m;
}

void launch_build_active_row_map_pdl(
    int T,
    int vocab_begin,
    int W,
    int top_k,
    const MaskDispatchArgs& mask,
    std::int32_t* active_row_map,
    std::int32_t* active_row_count,
    float* out_vals,
    std::int32_t* out_ids,
    float* out_lse_max,
    float* out_lse_sum,
    cudaStream_t stream) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(1u, 1u, 1u);
    cfg.blockDim = dim3(256u, 1u, 1u);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;

    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;

    const cudaError_t err = cudaLaunchKernelEx(
        &cfg,
        wg::build_active_row_map_pdl_kernel,
        T,
        vocab_begin,
        W,
        mask.total_vocab,
        top_k,
        mask.banned_bitmask,
        mask.banned_is_global,
        mask.banned_words,
        mask.forced_tokens,
        mask.forced_tokens_capacity,
        mask.grammar_active,
        mask.grammar_active_capacity,
        mask.bitmask_per_row,
        mask.row_requests,
        mask.dynamic_banned_tokens,
        mask.dynamic_banned_capacity,
        mask.any_unforced_row_dev,
        active_row_map,
        active_row_count,
        out_vals,
        out_ids,
        out_lse_max,
        out_lse_sum);
    TORCH_CHECK(err == cudaSuccess, "build_active_row_map_pdl launch failed: ", cudaGetErrorString(err));
}

void launch_small_t_internal(
    const std::uint16_t* x_ptr,
    std::uint64_t x_stride,
    const std::uint16_t* w_ptr,
    float* logits_ptr,
    std::uint64_t logits_stride,
    float* out_vals_ptr,
    std::int32_t* out_ids_ptr,
    int64_t T,
    int64_t W,
    int vocab_begin,
    bool fuse_argmax,
    int device,
    cudaStream_t stream,
    int block_size = 0,
    int active_steps = 0,
    const MaskDispatchArgs& mask = {},
    std::uint32_t* local_row_max_ord = nullptr) {
    int var_idx = 0;
    if (T <= 8) {
        var_idx = (W > 16384) ? 0 : 1;
    } else if (T <= 16) {
        var_idx = (W > 16384) ? 2 : 3;
    } else {
        var_idx = 4;
    }
    const auto& v = small_t_variants()[var_idx];
    const auto& sc = scratch_for(device, stream);

    const int num_m_tiles = static_cast<int>((W + v.bm - 1) / v.bm);
    const int partials_stride = (num_m_tiles + 15) & ~15;
    std::uint64_t* partials_ptr = sc.argmax_partials;
    at::Tensor partials_dyn;
    if (fuse_argmax && (T > sc.max_t || partials_stride > kScratchMaxVTiles)) {
        partials_dyn = at::empty(
            {static_cast<int64_t>(T) * partials_stride},
            at::TensorOptions().dtype(at::kLong).device(at::kCUDA, static_cast<c10::DeviceIndex>(device)));
        partials_ptr = reinterpret_cast<std::uint64_t*>(partials_dyn.data_ptr());
    }

    PlaceholderParams params{};
    params.x = x_ptr;
    params.x_stride = x_stride;
    params.w = w_ptr;
    params.logits = logits_ptr;
    params.logits_stride = logits_stride;
    params.device_rows = nullptr;
    params.host_rows = static_cast<std::uint32_t>(T);
    params.rows_after_wait = 0u;
    params.width = static_cast<int>(W);
    params.out_vals = out_vals_ptr;
    params.out_ids = out_ids_ptr;
    params.argmax_partials = partials_ptr;
    params.argmax_counters = sc.argmax_counters;
    params.argmax_partials_stride = partials_stride;
    params.vocab_begin = vocab_begin;
    params.total_vocab = mask.total_vocab;
    params.block_size = block_size;
    params.active_steps = active_steps;
    params.banned_bitmask = mask.banned_bitmask;
    params.banned_is_global = mask.banned_is_global;
    params.banned_words = mask.banned_words;
    params.grammar_bitmask = mask.grammar_bitmask;
    params.grammar_stride_words = mask.grammar_stride_words;
    params.grammar_capacity = mask.grammar_capacity;
    params.bitmask_is_sharded = mask.bitmask_is_sharded;
    params.bitmask_per_row = mask.bitmask_per_row;
    params.grammar_active = mask.grammar_active;
    params.grammar_active_capacity = mask.grammar_active_capacity;
    params.dynamic_banned_tokens = mask.dynamic_banned_tokens;
    params.dynamic_banned_capacity = mask.dynamic_banned_capacity;
    params.row_requests = mask.row_requests;
    params.forced_tokens = mask.forced_tokens;
    params.forced_tokens_capacity = mask.forced_tokens_capacity;
    params.any_unforced_row_dev = mask.any_unforced_row_dev;
    params.keep_l2 = (!fuse_argmax && should_keep_logits_in_l2(T, W)) ? 1 : 0;
    params.local_row_max_ord = fuse_argmax ? nullptr : local_row_max_ord;

    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(
        static_cast<unsigned>((T + v.bn - 1) / v.bn),
        static_cast<unsigned>((W + v.bm - 1) / v.bm),
        1u);
    cfg.blockDim = dim3(static_cast<unsigned>(v.threads), 1u, 1u);
    cfg.dynamicSmemBytes = static_cast<std::size_t>(v.smem);
    cfg.stream = stream;

    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;

    void* kernel_args[] = {&params};
    const void* fn = fuse_argmax ? v.entry_argmax : v.entry;
    const cudaError_t err = cudaLaunchKernelExC(&cfg, fn, kernel_args);
    TORCH_CHECK(err == cudaSuccess, "lm_head small_t launch failed: ", cudaGetErrorString(err));
}

void launch_wgmma_internal(
    const std::uint16_t* x_ptr,
    std::uint64_t x_stride,
    const std::uint16_t* w_ptr,
    float* logits_ptr,
    std::uint64_t logits_stride,
    float* out_vals_ptr,
    std::int32_t* out_ids_ptr,
    int64_t T,
    int64_t W,
    int vocab_begin,
    bool fuse_argmax,
    bool allow_pdl,
    int var_idx,
    int device,
    cudaStream_t stream,
    const MaskDispatchArgs& mask = {},
    const std::int32_t* active_row_map = nullptr,
    const std::int32_t* active_row_count = nullptr,
    std::uint32_t* local_row_max_ord = nullptr) {
    const auto& v = wgmma_variants()[var_idx];
    const int sm_count = device_state_for(device).sm_count;
    const auto& sc = scratch_for(device, stream);

    CUtensorMap map_a{};
    CUtensorMap map_b{};
    CUresult r1, r2;
    if (v.swap_ab) {
        r1 = wg::make_bf16_tma_map(&map_a, w_ptr, static_cast<int>(W), static_cast<std::uint64_t>(kK), 128);
        r2 = wg::make_bf16_tma_map(&map_b, x_ptr, static_cast<int>(T), x_stride, v.b_box_rows);
    } else {
        r1 = wg::make_bf16_tma_map(&map_a, x_ptr, static_cast<int>(T), x_stride, 128);
        r2 = wg::make_bf16_tma_map(&map_b, w_ptr, static_cast<int>(W), static_cast<std::uint64_t>(kK), v.b_box_rows);
    }
    TORCH_CHECK(r1 == CUDA_SUCCESS && r2 == CUDA_SUCCESS,
                "lm_head_wgmma: cuTensorMapEncodeTiled failed: r1=", static_cast<int>(r1),
                " r2=", static_cast<int>(r2));

    const int M = v.swap_ab ? static_cast<int>(W) : static_cast<int>(T);
    const int N = v.swap_ab ? static_cast<int>(T) : static_cast<int>(W);
    const int num_m_tiles = (M + 127) / 128;
    const int num_n_tiles = (N + v.bn - 1) / v.bn;
    int grid_ctas = 1;
    int partials_stride = 16;

    std::uint64_t* partials_ptr = sc.argmax_partials;
    std::uint32_t* counters_ptr = sc.argmax_counters;
    at::Tensor partials_dyn;
    at::Tensor counters_dyn;

    if (fuse_argmax) {
        const int num_groups = v.swap_ab ? num_n_tiles : num_m_tiles;
        const int num_w_tiles = v.swap_ab ? num_m_tiles : num_n_tiles;
        if (v.cluster == 2) {
            const int num_pairs = num_groups >> 1;
            const int max_clusters_per_pair = std::max(1, std::min(num_w_tiles, (sm_count / 2) / num_pairs));
            grid_ctas = num_pairs * max_clusters_per_pair * 2;
            partials_stride = (max_clusters_per_pair + 15) & ~15;
        } else {
            const int max_per_group = std::max(1, std::min(num_w_tiles, sm_count / num_groups));
            grid_ctas = num_groups * max_per_group;
            partials_stride = (max_per_group + 15) & ~15;
        }
        // Fast static scratch for T <= 4096 (CG-safe); dynamic fallback for super-batch T = 8192/16384+.
        if (T > sc.max_t || partials_stride > kScratchMaxVTiles) {
            partials_dyn = at::empty(
                {static_cast<int64_t>(T) * partials_stride},
                at::TensorOptions().dtype(at::kLong).device(at::kCUDA, static_cast<c10::DeviceIndex>(device)));
            partials_ptr = reinterpret_cast<std::uint64_t*>(partials_dyn.data_ptr());
        }
        if (num_groups > kScratchMaxCounters) {
            counters_dyn = at::zeros(
                {num_groups},
                at::TensorOptions().dtype(at::kInt).device(at::kCUDA, static_cast<c10::DeviceIndex>(device)));
            counters_ptr = reinterpret_cast<std::uint32_t*>(counters_dyn.data_ptr());
        }
    } else if (v.cluster == 2) {
        const int pair_items = v.swap_ab
                                   ? (num_m_tiles * ((num_n_tiles + 1) / 2))
                                   : (((num_m_tiles + 1) / 2) * num_n_tiles);
        const int max_clusters = sm_count / 2;
        const int clusters = std::max(1, std::min(max_clusters, pair_items));
        grid_ctas = clusters * 2;
    } else {
        const int total_tiles = num_m_tiles * num_n_tiles;
        grid_ctas = std::min(sm_count, total_tiles);
    }

    wg::WgmmaParams params{};
    params.logits = logits_ptr;
    params.logits_stride = logits_stride;
    params.out_vals = out_vals_ptr;
    params.out_ids = out_ids_ptr;
    params.argmax_partials = partials_ptr;
    params.argmax_counters = counters_ptr;
    params.argmax_partials_stride = partials_stride;
    params.T = static_cast<int>(T);
    params.W = static_cast<int>(W);
    params.vocab_begin = vocab_begin;
    params.total_vocab = mask.total_vocab;
    params.banned_bitmask = mask.banned_bitmask;
    params.banned_is_global = mask.banned_is_global;
    params.banned_words = mask.banned_words;
    params.grammar_bitmask = mask.grammar_bitmask;
    params.grammar_stride_words = mask.grammar_stride_words;
    params.grammar_capacity = mask.grammar_capacity;
    params.bitmask_is_sharded = mask.bitmask_is_sharded;
    params.bitmask_per_row = mask.bitmask_per_row;
    params.grammar_active = mask.grammar_active;
    params.grammar_active_capacity = mask.grammar_active_capacity;
    params.dynamic_banned_tokens = mask.dynamic_banned_tokens;
    params.dynamic_banned_capacity = mask.dynamic_banned_capacity;
    params.row_requests = mask.row_requests;
    params.forced_tokens = mask.forced_tokens;
    params.forced_tokens_capacity = mask.forced_tokens_capacity;
    params.any_unforced_row_dev = mask.any_unforced_row_dev;
    params.active_row_map = active_row_map;
    params.active_row_count = active_row_count;
    params.keep_l2 = (!fuse_argmax && should_keep_logits_in_l2(T, W)) ? 1 : 0;
    params.local_row_max_ord = fuse_argmax ? nullptr : local_row_max_ord;

    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(static_cast<unsigned>(grid_ctas), 1u, 1u);
    cfg.blockDim = dim3(static_cast<unsigned>(wg::kThreads), 1u, 1u);
    cfg.dynamicSmemBytes = static_cast<std::size_t>(fuse_argmax ? v.smem_argmax : v.smem);
    cfg.stream = stream;

    cudaLaunchAttribute attrs[2]{};
    int num_attrs = 0;
    if (v.cluster > 1) {
        attrs[num_attrs].id = cudaLaunchAttributeClusterDimension;
        attrs[num_attrs].val.clusterDim = {static_cast<unsigned>(v.cluster), 1u, 1u};
        ++num_attrs;
    }
    if (allow_pdl) {
        attrs[num_attrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[num_attrs].val.programmaticStreamSerializationAllowed = 1;
        ++num_attrs;
    }
    cfg.attrs = (num_attrs > 0) ? attrs : nullptr;
    cfg.numAttrs = num_attrs;

    void* kernel_args[] = {&map_a, &map_b, &params};
    const void* fn = fuse_argmax ? v.entry_argmax : v.entry;
    const cudaError_t err = cudaLaunchKernelExC(&cfg, fn, kernel_args);
    TORCH_CHECK(err == cudaSuccess, "lm_head_wgmma launch failed: ", cudaGetErrorString(err));
}

void launch_wgmma_topk_lse_internal(
    const std::uint16_t* x_ptr,
    std::uint64_t x_stride,
    const std::uint16_t* w_ptr,
    float* out_vals_ptr,
    std::int32_t* out_ids_ptr,
    float* out_lse_max_ptr,
    float* out_lse_sum_ptr,
    int64_t T,
    int64_t W,
    int top_k,
    int vocab_begin,
    bool allow_pdl,
    int device,
    cudaStream_t stream,
    const MaskDispatchArgs& mask,
    const std::int32_t* active_row_map,
    const std::int32_t* active_row_count) {
    const int sm_count = device_state_for(device).sm_count;
    auto& sc = scratch_for(device, stream);
    const bool has_topk_sc = ensure_topk_scratch(device, sc, stream);

    CUtensorMap map_a{};
    CUtensorMap map_b{};
    const CUresult r1 = wg::make_bf16_tma_map(&map_a, x_ptr, static_cast<int>(T), x_stride, 128);
    const CUresult r2 = wg::make_bf16_tma_map(&map_b, w_ptr, static_cast<int>(W), static_cast<std::uint64_t>(kK), 128);
    TORCH_CHECK(r1 == CUDA_SUCCESS && r2 == CUDA_SUCCESS,
                "lm_head_wgmma_topk_lse: cuTensorMapEncodeTiled failed: r1=", static_cast<int>(r1),
                " r2=", static_cast<int>(r2));

    const int num_groups = static_cast<int>((T + 127) / 128);
    const int num_w_tiles = static_cast<int>((W + 127) / 128);
    const int max_per_group = std::max(1, std::min(std::min(num_w_tiles, 128), sm_count / num_groups));
    const int grid_ctas = num_groups * max_per_group;
    const int partials_stride = (max_per_group + 15) & ~15;

    std::uint64_t* topk_partials_ptr = sc.topk_partials;
    float2* lse_partials_ptr = sc.lse_partials;
    std::uint32_t* counters_ptr = sc.argmax_counters;
    at::Tensor topk_dyn;
    at::Tensor lse_dyn;
    at::Tensor counters_dyn;

    const std::size_t need_pairs = static_cast<std::size_t>(T) * static_cast<std::size_t>(partials_stride);
    if (!has_topk_sc || need_pairs > kScratchTopkMaxPairs) {
        topk_dyn = at::empty(
            {static_cast<int64_t>(need_pairs * top_k)},
            at::TensorOptions().dtype(at::kLong).device(at::kCUDA, static_cast<c10::DeviceIndex>(device)));
        lse_dyn = at::empty(
            {static_cast<int64_t>(need_pairs * 2)},
            at::TensorOptions().dtype(at::kFloat).device(at::kCUDA, static_cast<c10::DeviceIndex>(device)));
        topk_partials_ptr = reinterpret_cast<std::uint64_t*>(topk_dyn.data_ptr());
        lse_partials_ptr = reinterpret_cast<float2*>(lse_dyn.data_ptr());
    }
    if (num_groups > kScratchMaxCounters) {
        counters_dyn = at::zeros(
            {num_groups},
            at::TensorOptions().dtype(at::kInt).device(at::kCUDA, static_cast<c10::DeviceIndex>(device)));
        counters_ptr = reinterpret_cast<std::uint32_t*>(counters_dyn.data_ptr());
    }

    wg::WgmmaParams params{};
    params.out_vals = out_vals_ptr;
    params.out_ids = out_ids_ptr;
    params.argmax_counters = counters_ptr;
    params.argmax_partials_stride = partials_stride;
    params.T = static_cast<int>(T);
    params.W = static_cast<int>(W);
    params.vocab_begin = vocab_begin;
    params.total_vocab = mask.total_vocab;
    params.banned_bitmask = mask.banned_bitmask;
    params.banned_is_global = mask.banned_is_global;
    params.banned_words = mask.banned_words;
    params.grammar_bitmask = mask.grammar_bitmask;
    params.grammar_stride_words = mask.grammar_stride_words;
    params.grammar_capacity = mask.grammar_capacity;
    params.bitmask_is_sharded = mask.bitmask_is_sharded;
    params.bitmask_per_row = mask.bitmask_per_row;
    params.grammar_active = mask.grammar_active;
    params.grammar_active_capacity = mask.grammar_active_capacity;
    params.dynamic_banned_tokens = mask.dynamic_banned_tokens;
    params.dynamic_banned_capacity = mask.dynamic_banned_capacity;
    params.row_requests = mask.row_requests;
    params.forced_tokens = mask.forced_tokens;
    params.forced_tokens_capacity = mask.forced_tokens_capacity;
    params.any_unforced_row_dev = mask.any_unforced_row_dev;
    params.active_row_map = active_row_map;
    params.active_row_count = active_row_count;
    params.top_k = top_k;
    params.out_lse_max = out_lse_max_ptr;
    params.out_lse_sum = out_lse_sum_ptr;
    params.topk_partials = topk_partials_ptr;
    params.lse_partials = lse_partials_ptr;

    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(static_cast<unsigned>(grid_ctas), 1u, 1u);
    cfg.blockDim = dim3(static_cast<unsigned>(wg::kThreads), 1u, 1u);
    cfg.dynamicSmemBytes = static_cast<std::size_t>(wg::wgmma_topk_lse_smem_bytes<4>());
    cfg.stream = stream;

    cudaLaunchAttribute attr{};
    if (allow_pdl) {
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
    }

    void* kernel_args[] = {&map_a, &map_b, &params};
    const void* fn = reinterpret_cast<const void*>(&wg::lm_head_wgmma_topk_lse_kernel<4>);
    const cudaError_t err = cudaLaunchKernelExC(&cfg, fn, kernel_args);
    TORCH_CHECK(err == cudaSuccess, "lm_head_wgmma_topk_lse launch failed: ", cudaGetErrorString(err));
}

int64_t resolve_strided_rows(int64_t T_in, int64_t block_size, int64_t active_steps, bool& is_strided) {
    if (block_size <= 0 || active_steps <= 0 || active_steps == block_size) {
        is_strided = false;
        return T_in;
    }
    TORCH_CHECK(active_steps < block_size,
                "lm_head: active_steps (", active_steps, ") must be <= block_size (", block_size, ")");
    TORCH_CHECK(T_in % block_size == 0,
                "lm_head: input rows T=", T_in, " must be divisible by block_size=", block_size);
    is_strided = true;
    return (T_in / block_size) * active_steps;
}

void launch_rmsnorm_pdl(
    const std::uint16_t* x_ptr,
    std::uint64_t x_stride,
    const std::uint16_t* norm_w_ptr,
    std::uint16_t* out_ptr,
    float eps,
    int T_out,
    int block_size,
    int active_steps,
    cudaStream_t stream,
    int vocab_begin = 0,
    int W = 0,
    const MaskDispatchArgs& mask = {},
    const std::int32_t* active_row_map = nullptr,
    const std::int32_t* active_row_count = nullptr,
    std::uint32_t* local_row_max_ord = nullptr) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(static_cast<unsigned>(T_out), 1u, 1u);
    cfg.blockDim = dim3(320u, 1u, 1u);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;

    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;

    const cudaError_t err = cudaLaunchKernelEx(
        &cfg,
        wg::rmsnorm_bf16_5120_pdl_kernel,
        x_ptr,
        x_stride,
        norm_w_ptr,
        out_ptr,
        eps,
        T_out,
        block_size,
        active_steps,
        mask.total_vocab,
        vocab_begin,
        W,
        mask.banned_bitmask,
        mask.banned_is_global,
        mask.banned_words,
        mask.any_unforced_row_dev,
        active_row_map,
        active_row_count,
        mask.forced_tokens,
        mask.forced_tokens_capacity,
        mask.grammar_active,
        mask.grammar_active_capacity,
        mask.bitmask_per_row,
        mask.row_requests,
        mask.dynamic_banned_tokens,
        mask.dynamic_banned_capacity,
        local_row_max_ord);
    TORCH_CHECK(err == cudaSuccess, "rmsnorm_bf16_5120_pdl launch failed: ", cudaGetErrorString(err));
}

void launch_compact_strided_pdl(
    const std::uint16_t* x_ptr,
    std::uint64_t x_stride,
    std::uint16_t* out_ptr,
    int T_out,
    int block_size,
    int active_steps,
    cudaStream_t stream,
    const std::int32_t* active_row_map = nullptr,
    const std::int32_t* active_row_count = nullptr,
    std::uint32_t* local_row_max_ord = nullptr) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(static_cast<unsigned>(T_out), 1u, 1u);
    cfg.blockDim = dim3(320u, 1u, 1u);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;

    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;

    const cudaError_t err = cudaLaunchKernelEx(
        &cfg,
        wg::compact_strided_bf16_5120_pdl_kernel,
        x_ptr,
        x_stride,
        out_ptr,
        T_out,
        block_size,
        active_steps,
        active_row_map,
        active_row_count,
        local_row_max_ord);
    TORCH_CHECK(err == cudaSuccess, "compact_strided_bf16_5120_pdl launch failed: ", cudaGetErrorString(err));
}

void launch_sparse_vocab_pdl(
    const std::uint16_t* x_ptr,
    std::uint64_t x_stride,
    const std::uint16_t* w_ptr,
    const std::int32_t* allowed_local_ids,
    const std::int32_t* allowed_count_dev,
    float* out_logits,
    std::uint64_t out_stride,
    int T,
    int U_cap,
    int W,
    int block_size,
    int active_steps,
    int sm_count,
    cudaStream_t stream) {
    const int grid_ctas = std::max(1, std::min(U_cap, sm_count * 4));
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(static_cast<unsigned>(grid_ctas), 1u, 1u);
    cfg.blockDim = dim3(320u, 1u, 1u);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;

    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;

    const cudaError_t err = cudaLaunchKernelEx(
        &cfg,
        wg::lm_head_sparse_vocab_kernel,
        x_ptr,
        x_stride,
        w_ptr,
        allowed_local_ids,
        allowed_count_dev,
        out_logits,
        out_stride,
        T,
        U_cap,
        W,
        block_size,
        active_steps);
    TORCH_CHECK(err == cudaSuccess, "lm_head_sparse_vocab launch failed: ", cudaGetErrorString(err));
}

at::Tensor ensure_bf16_aligned(const at::Tensor& t) {
    if (t.stride(1) == 1 && (t.stride(0) % 8 == 0) &&
        (reinterpret_cast<std::uintptr_t>(t.data_ptr()) % 16 == 0)) {
        return t;
    }
    return t.contiguous();
}

at::Tensor validate_or_alloc_logits(
    const at::Tensor& ref, const c10::optional<at::Tensor>& out, int64_t T, int64_t W) {
    if (out.has_value() && out->defined()) {
        TORCH_CHECK(out->is_cuda() && out->get_device() == ref.get_device() &&
                        out->scalar_type() == at::kFloat && out->dim() == 2 &&
                        out->size(0) == T && out->size(1) == W && out->stride(1) == 1 &&
                        out->stride(0) >= W && (out->stride(0) % 4 == 0),
                    "lm_head: invalid out tensor");
        return *out;
    }
    return at::empty({T, W}, ref.options().dtype(at::kFloat));
}

at::Tensor validate_or_alloc_sparse_logits(
    const at::Tensor& ref, const c10::optional<at::Tensor>& out, int64_t T, int64_t U_cap) {
    if (out.has_value() && out->defined()) {
        TORCH_CHECK(out->is_cuda() && out->get_device() == ref.get_device() &&
                        out->scalar_type() == at::kFloat && out->dim() == 2 &&
                        out->size(0) == T && out->size(1) == U_cap && out->stride(1) == 1 &&
                        out->stride(0) >= U_cap,
                    "lm_head_sparse_vocab: invalid out tensor");
        return *out;
    }
    return at::empty({T, U_cap}, ref.options().dtype(at::kFloat));
}

}  // namespace

void lm_head_prepare() {
    int device = -1;
    TORCH_CHECK(cudaGetDevice(&device) == cudaSuccess, "lm_head_prepare: cudaGetDevice failed");
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device)).stream();
    ensure_lm_head_prepared(device, stream);
}

const std::uint32_t* lookup_lm_head_row_max_ord(
    int device,
    cudaStream_t stream,
    const at::Tensor& logits) {
    if (!lm_head_row_max_enabled()) return nullptr;
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) != cudaSuccess ||
        cap_status != cudaStreamCaptureStatusNone) {
        return nullptr;
    }
    if (device < 0 || device >= kMaxDevs || !logits.defined() || !logits.is_cuda() ||
        logits.get_device() != device || logits.scalar_type() != at::kFloat || logits.dim() != 2) {
        return nullptr;
    }
    auto& dev = device_state_for(device);
    if (!dev.prepared.load(std::memory_order_acquire)) return nullptr;
    auto* sc_ptr = try_find_persistent_scratch(device, stream);
    if (sc_ptr == nullptr) return nullptr;
    auto& sc = *sc_ptr;
    c10::intrusive_ptr<c10::StorageImpl> kept_storage;
    std::lock_guard<std::mutex> lock(sc.row_max_mu);
    const auto& e = sc.row_max_cache;
    if (!e.valid || !e.has_version || e.row_max_ord == nullptr || !e.storage_weak.has_value()) {
        return nullptr;
    }
    if (e.storage_weak->expired()) return nullptr;
    kept_storage = e.storage_weak->lock();
    if (!kept_storage || kept_storage.get() != logits.storage().unsafeGetStorageImpl()) return nullptr;
    if (e.data_ptr != logits.data_ptr()) return nullptr;
    if (logits.size(0) > e.rows || logits.stride(0) != e.row_stride || logits.size(1) != e.width) {
        return nullptr;
    }
    const auto& vc = logits.unsafeGetTensorImpl()->version_counter();
    if (!vc.enabled() || vc.current_version() != e.tensor_version) return nullptr;
    return e.row_max_ord;
}

void invalidate_lm_head_row_max_ord(
    int device,
    cudaStream_t stream,
    const void* logits_ptr,
    std::size_t byte_len) {
    (void)stream;
    if (device < 0 || device >= kMaxDevs || logits_ptr == nullptr) return;
    auto& dev = device_state_for(device);
    if (!dev.prepared.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> dev_lock(dev.mu);
    invalidate_range_locked(dev, logits_ptr, byte_len);
}

void invalidate_lm_head_row_max_ord_for_tensor(
    int device,
    cudaStream_t stream,
    const at::Tensor& logits) {
    if (device < 0 || device >= kMaxDevs || !logits.defined()) return;
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool capturing =
        (cudaStreamIsCapturing(stream, &cap_status) != cudaSuccess ||
         cap_status != cudaStreamCaptureStatusNone);
    auto& dev = device_state_for(device);
    std::vector<c10::intrusive_ptr<c10::StorageImpl>> storage_trash;
    std::lock_guard<std::mutex> dev_lock(dev.mu);
    if (logits.data_ptr() != nullptr) {
        invalidate_range_locked(dev, logits.data_ptr(), logits_tensor_byte_span(logits));
    }
    if (capturing) {
        mark_captured_output_storage_locked(dev, logits, storage_trash);
    }
}

at::Tensor lm_head_lookup_row_max_ord(const at::Tensor& logits) {
    TORCH_CHECK(logits.is_cuda() && logits.scalar_type() == at::kFloat && logits.dim() == 2,
                "lm_head_lookup_row_max_ord: logits must be 2D CUDA float32");
    const int device = logits.get_device();
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device)).stream();
    const std::uint32_t* ptr = lookup_lm_head_row_max_ord(device, stream, logits);
    if (ptr == nullptr) {
        return at::empty({0}, logits.options().dtype(at::kInt));
    }
    const int64_t T = logits.size(0);
    at::Tensor out = at::empty({T}, logits.options().dtype(at::kInt));
    if (T > 0) {
        const cudaError_t err = cudaMemcpyAsync(
            out.data_ptr(), ptr, static_cast<std::size_t>(T) * sizeof(std::uint32_t),
            cudaMemcpyDeviceToDevice, stream);
        TORCH_CHECK(err == cudaSuccess, "lm_head_lookup_row_max_ord: cudaMemcpyAsync failed: ",
                    cudaGetErrorString(err));
    }
    return out;
}

at::Tensor lm_head_small_t(
    const at::Tensor& x_norm,
    const at::Tensor& w_head,
    const c10::optional<at::Tensor>& out) {
    TORCH_CHECK(x_norm.is_cuda() && x_norm.scalar_type() == at::kBFloat16 && x_norm.dim() == 2,
                "lm_head_small_t: x_norm must be 2D CUDA bfloat16 [T, 5120]");
    TORCH_CHECK(w_head.is_cuda() && w_head.scalar_type() == at::kBFloat16 && w_head.dim() == 2,
                "lm_head_small_t: w_head must be 2D CUDA bfloat16 [W, 5120]");

    const int64_t T = x_norm.size(0);
    const int64_t K = x_norm.size(1);
    const int64_t W = w_head.size(0);
    TORCH_CHECK(K == kK && w_head.size(1) == kK, "lm_head_small_t: hidden dim must be 5120");
    TORCH_CHECK(T <= 32, "lm_head_small_t: supports T <= 32, got ", T);
    TORCH_CHECK(W > 0 && (W % 4 == 0), "lm_head_small_t: W must be positive and a multiple of 4");

    const int device = x_norm.get_device();
    TORCH_CHECK(w_head.get_device() == device, "lm_head_small_t: weight device mismatch");
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    at::Tensor dst = validate_or_alloc_logits(x_norm, out, T, W);
    if (T == 0) return dst;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device)).stream();
    ensure_lm_head_prepared(device, stream);
    ScopedLmHeadScratch sc_scope(device, stream);
    auto& sc = scratch_for(device, stream);
    std::uint32_t* row_max_ptr = (lm_head_row_max_enabled() && T <= sc.max_t) ? sc.local_row_max_ord : nullptr;
    if (row_max_ptr != nullptr) {
        TORCH_CHECK(cudaMemsetAsync(row_max_ptr, 0, static_cast<std::size_t>(T) * sizeof(std::uint32_t), stream) ==
                        cudaSuccess,
                    "lm_head_small_t: cudaMemsetAsync(local_row_max_ord) failed");
    }
    at::Tensor x_c = ensure_bf16_aligned(x_norm);
    at::Tensor w_c = w_head.contiguous();

    launch_small_t_internal(
        reinterpret_cast<const std::uint16_t*>(x_c.data_ptr()),
        static_cast<std::uint64_t>(x_c.stride(0)),
        reinterpret_cast<const std::uint16_t*>(w_c.data_ptr()),
        dst.data_ptr<float>(),
        static_cast<std::uint64_t>(dst.stride(0)),
        nullptr,
        nullptr,
        T,
        W,
        0,
        false,
        device,
        stream,
        0,
        0,
        {},
        row_max_ptr);
    record_row_max_cache(device, stream, sc, dst, row_max_ptr);
    return dst;
}

at::Tensor lm_head_forward(
    const at::Tensor& x_norm,
    const at::Tensor& w_head,
    const c10::optional<at::Tensor>& out,
    std::int64_t block_size,
    std::int64_t active_steps,
    const c10::optional<at::Tensor>& forced_tokens,
    const c10::optional<at::Tensor>& any_unforced_row_dev,
    const c10::optional<at::Tensor>& grammar_active,
    const c10::optional<at::Tensor>& dynamic_banned_tokens,
    const c10::optional<at::Tensor>& row_requests,
    bool bitmask_per_row,
    std::int64_t total_vocab,
    const c10::optional<at::Tensor>& banned_bitmask,
    std::int64_t vocab_begin) {
    TORCH_CHECK(x_norm.is_cuda() && x_norm.scalar_type() == at::kBFloat16 && x_norm.dim() == 2,
                "lm_head_forward: x_norm must be 2D CUDA bfloat16 [T, 5120]");
    TORCH_CHECK(w_head.is_cuda() && w_head.scalar_type() == at::kBFloat16 && w_head.dim() == 2,
                "lm_head_forward: w_head must be 2D CUDA bfloat16 [W, 5120]");

    const int64_t T_in = x_norm.size(0);
    const int64_t K = x_norm.size(1);
    const int64_t W = w_head.size(0);
    TORCH_CHECK(K == kK && w_head.size(1) == kK, "lm_head_forward: hidden dim must be 5120");
    TORCH_CHECK(W > 0 && (W % 4 == 0), "lm_head_forward: W must be positive and a multiple of 4");
    TORCH_CHECK(vocab_begin >= 0 && vocab_begin <= INT32_MAX - W,
                "lm_head_forward: vocabulary must fit int32");

    bool is_strided = false;
    const int64_t T = resolve_strided_rows(T_in, block_size, active_steps, is_strided);

    const int device = x_norm.get_device();
    TORCH_CHECK(w_head.get_device() == device, "lm_head_forward: weight device mismatch");
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    at::Tensor dst = validate_or_alloc_logits(x_norm, out, T, W);
    if (T == 0) return dst;

    const MaskDispatchArgs mask = parse_mask_args(
        T, W, vocab_begin, device, "lm_head_forward",
        banned_bitmask, c10::nullopt, true, bitmask_per_row,
        grammar_active, dynamic_banned_tokens, row_requests, forced_tokens, any_unforced_row_dev,
        total_vocab);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device)).stream();
    ensure_lm_head_prepared(device, stream);
    ScopedLmHeadScratch sc_scope(device, stream);
    auto& sc = scratch_for(device, stream);
    std::uint32_t* row_max_ptr = (lm_head_row_max_enabled() && T <= sc.max_t) ? sc.local_row_max_ord : nullptr;
    at::Tensor x_c = ensure_bf16_aligned(x_norm);
    at::Tensor w_c = w_head.contiguous();

    // T <= 16 (or strided T <= 32 without compaction): HMMA small_t.
    if (T <= 16 || (is_strided && T <= 32 && mask.forced_tokens == nullptr)) {
        if (row_max_ptr != nullptr) {
            TORCH_CHECK(cudaMemsetAsync(row_max_ptr, 0, static_cast<std::size_t>(T) * sizeof(std::uint32_t), stream) ==
                            cudaSuccess,
                        "lm_head_forward: cudaMemsetAsync(local_row_max_ord) failed");
        }
        launch_small_t_internal(
            reinterpret_cast<const std::uint16_t*>(x_c.data_ptr()),
            static_cast<std::uint64_t>(x_c.stride(0)),
            reinterpret_cast<const std::uint16_t*>(w_c.data_ptr()),
            dst.data_ptr<float>(),
            static_cast<std::uint64_t>(dst.stride(0)),
            nullptr,
            nullptr,
            T,
            W,
            static_cast<int>(vocab_begin),
            false,
            device,
            stream,
            is_strided ? static_cast<int>(block_size) : 0,
            is_strided ? static_cast<int>(active_steps) : 0,
            mask,
            row_max_ptr);
    } else if (is_strided || mask.forced_tokens != nullptr) {
        at::Tensor x_tmp_dyn, map_dyn;
        std::uint16_t* x_buf = sc.x_norm_buf;
        std::int32_t* active_map = nullptr;
        std::int32_t* active_cnt = nullptr;
        if (T > sc.max_t) {
            x_tmp_dyn = at::empty({T, kK}, x_norm.options());
            x_buf = reinterpret_cast<std::uint16_t*>(x_tmp_dyn.data_ptr());
        }
        if (mask.forced_tokens != nullptr) {
            active_cnt = sc.active_row_count;
            active_map = sc.active_row_map;
            if (T > sc.max_t) {
                map_dyn = at::empty({T}, x_norm.options().dtype(at::kInt));
                active_map = map_dyn.data_ptr<std::int32_t>();
            }
            launch_build_active_row_map_pdl(
                static_cast<int>(T), static_cast<int>(vocab_begin), static_cast<int>(W), 0, mask,
                active_map, active_cnt, nullptr, nullptr, nullptr, nullptr, stream);
        }
        launch_compact_strided_pdl(
            reinterpret_cast<const std::uint16_t*>(x_c.data_ptr()),
            static_cast<std::uint64_t>(x_c.stride(0)),
            x_buf,
            static_cast<int>(T),
            is_strided ? static_cast<int>(block_size) : 0,
            is_strided ? static_cast<int>(active_steps) : 0,
            stream,
            active_map,
            active_cnt,
            row_max_ptr);
        const int var_idx = select_wgmma_variant(T, W, false);
        launch_wgmma_internal(
            x_buf,
            static_cast<std::uint64_t>(kK),
            reinterpret_cast<const std::uint16_t*>(w_c.data_ptr()),
            dst.data_ptr<float>(),
            static_cast<std::uint64_t>(dst.stride(0)),
            nullptr,
            nullptr,
            T,
            W,
            static_cast<int>(vocab_begin),
            false,
            T <= 160 || mask.forced_tokens != nullptr || mask.any_unforced_row_dev != nullptr,
            var_idx,
            device,
            stream,
            mask,
            active_map,
            active_cnt,
            row_max_ptr);
    } else {
        if (row_max_ptr != nullptr) {
            TORCH_CHECK(cudaMemsetAsync(row_max_ptr, 0, static_cast<std::size_t>(T) * sizeof(std::uint32_t), stream) ==
                            cudaSuccess,
                        "lm_head_forward: cudaMemsetAsync(local_row_max_ord) failed");
        }
        const int var_idx = select_wgmma_variant(T, W, false);
        launch_wgmma_internal(
            reinterpret_cast<const std::uint16_t*>(x_c.data_ptr()),
            static_cast<std::uint64_t>(x_c.stride(0)),
            reinterpret_cast<const std::uint16_t*>(w_c.data_ptr()),
            dst.data_ptr<float>(),
            static_cast<std::uint64_t>(dst.stride(0)),
            nullptr,
            nullptr,
            T,
            W,
            static_cast<int>(vocab_begin),
            false,
            T <= 64 || mask.any_unforced_row_dev != nullptr,
            var_idx,
            device,
            stream,
            mask,
            nullptr,
            nullptr,
            row_max_ptr);
    }
    record_row_max_cache(device, stream, sc, dst, row_max_ptr);
    return dst;
}

std::tuple<at::Tensor, at::Tensor> lm_head_local_argmax(
    const at::Tensor& x_norm,
    const at::Tensor& w_head,
    std::int64_t vocab_begin,
    const c10::optional<at::Tensor>& out_vals,
    const c10::optional<at::Tensor>& out_ids,
    const c10::optional<at::Tensor>& banned_bitmask,
    const c10::optional<at::Tensor>& grammar_bitmask,
    bool bitmask_is_sharded,
    bool bitmask_per_row,
    const c10::optional<at::Tensor>& grammar_active,
    const c10::optional<at::Tensor>& dynamic_banned_tokens,
    const c10::optional<at::Tensor>& row_requests,
    const c10::optional<at::Tensor>& forced_tokens,
    const c10::optional<at::Tensor>& any_unforced_row_dev,
    std::int64_t total_vocab) {
    TORCH_CHECK(x_norm.is_cuda() && x_norm.scalar_type() == at::kBFloat16 && x_norm.dim() == 2,
                "lm_head_local_argmax: x_norm must be 2D CUDA bfloat16 [T, 5120]");
    TORCH_CHECK(w_head.is_cuda() && w_head.scalar_type() == at::kBFloat16 && w_head.dim() == 2,
                "lm_head_local_argmax: w_head must be 2D CUDA bfloat16 [W, 5120]");

    const int64_t T = x_norm.size(0);
    const int64_t K = x_norm.size(1);
    const int64_t W = w_head.size(0);
    TORCH_CHECK(K == kK && w_head.size(1) == kK, "lm_head_local_argmax: hidden dim must be 5120");
    TORCH_CHECK(W > 0 && (W % 4 == 0), "lm_head_local_argmax: W must be positive and a multiple of 4");
    TORCH_CHECK(vocab_begin >= 0 && vocab_begin <= INT32_MAX - W,
                "lm_head_local_argmax: vocabulary must fit int32");
    TORCH_CHECK(w_head.device() == x_norm.device(), "lm_head_local_argmax: weight device mismatch");

    const int device = x_norm.get_device();
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));

    at::Tensor vals = (out_vals.has_value() && out_vals->defined())
                          ? *out_vals
                          : at::empty({T}, x_norm.options().dtype(at::kFloat));
    at::Tensor ids = (out_ids.has_value() && out_ids->defined())
                         ? *out_ids
                         : at::empty({T}, x_norm.options().dtype(at::kInt));
    TORCH_CHECK(vals.is_cuda() && vals.get_device() == device && vals.is_contiguous() && vals.scalar_type() == at::kFloat && vals.numel() >= T,
                "lm_head_local_argmax: invalid out_vals");
    TORCH_CHECK(ids.is_cuda() && ids.get_device() == device && ids.is_contiguous() && ids.scalar_type() == at::kInt && ids.numel() >= T,
                "lm_head_local_argmax: invalid out_ids");
    if (T == 0) return {vals, ids};

    const MaskDispatchArgs mask = parse_mask_args(
        T, W, vocab_begin, device, "lm_head_local_argmax",
        banned_bitmask, grammar_bitmask, bitmask_is_sharded, bitmask_per_row,
        grammar_active, dynamic_banned_tokens, row_requests, forced_tokens, any_unforced_row_dev,
        total_vocab);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device)).stream();
    ensure_lm_head_prepared(device, stream);
    ScopedLmHeadScratch sc_scope(device, stream);
    at::Tensor x_c = ensure_bf16_aligned(x_norm);
    at::Tensor w_c = w_head.contiguous();

    if (T <= 16) {
        launch_small_t_internal(
            reinterpret_cast<const std::uint16_t*>(x_c.data_ptr()),
            static_cast<std::uint64_t>(x_c.stride(0)),
            reinterpret_cast<const std::uint16_t*>(w_c.data_ptr()),
            nullptr,
            0,
            vals.data_ptr<float>(),
            ids.data_ptr<std::int32_t>(),
            T,
            W,
            static_cast<int>(vocab_begin),
            true,
            device,
            stream,
            0,
            0,
            mask);
    } else if (mask.forced_tokens != nullptr) {
        const auto& sc = scratch_for(device, stream);
        at::Tensor x_tmp_dyn, map_dyn;
        std::uint16_t* x_buf = sc.x_norm_buf;
        std::int32_t* active_map = sc.active_row_map;
        std::int32_t* active_cnt = sc.active_row_count;
        if (T > sc.max_t) {
            x_tmp_dyn = at::empty({T, kK}, x_norm.options());
            x_buf = reinterpret_cast<std::uint16_t*>(x_tmp_dyn.data_ptr());
            map_dyn = at::empty({T}, x_norm.options().dtype(at::kInt));
            active_map = map_dyn.data_ptr<std::int32_t>();
        }
        launch_build_active_row_map_pdl(
            static_cast<int>(T), static_cast<int>(vocab_begin), static_cast<int>(W), 1, mask,
            active_map, active_cnt, vals.data_ptr<float>(), ids.data_ptr<std::int32_t>(), nullptr, nullptr, stream);
        launch_compact_strided_pdl(
            reinterpret_cast<const std::uint16_t*>(x_c.data_ptr()),
            static_cast<std::uint64_t>(x_c.stride(0)),
            x_buf,
            static_cast<int>(T),
            0,
            0,
            stream,
            active_map,
            active_cnt);
        const int var_idx = select_wgmma_variant(T, W, true);
        launch_wgmma_internal(
            x_buf,
            static_cast<std::uint64_t>(kK),
            reinterpret_cast<const std::uint16_t*>(w_c.data_ptr()),
            nullptr,
            0,
            vals.data_ptr<float>(),
            ids.data_ptr<std::int32_t>(),
            T,
            W,
            static_cast<int>(vocab_begin),
            true,
            true,
            var_idx,
            device,
            stream,
            mask,
            active_map,
            active_cnt);
    } else {
        const int var_idx = select_wgmma_variant(T, W, true);
        launch_wgmma_internal(
            reinterpret_cast<const std::uint16_t*>(x_c.data_ptr()),
            static_cast<std::uint64_t>(x_c.stride(0)),
            reinterpret_cast<const std::uint16_t*>(w_c.data_ptr()),
            nullptr,
            0,
            vals.data_ptr<float>(),
            ids.data_ptr<std::int32_t>(),
            T,
            W,
            static_cast<int>(vocab_begin),
            true,
            T <= 64 || mask.any_unforced_row_dev != nullptr,
            var_idx,
            device,
            stream,
            mask);
    }
    return {vals, ids};
}

at::Tensor rmsnorm_lm_head(
    const at::Tensor& x,
    const at::Tensor& norm_weight,
    double eps,
    const at::Tensor& w_head,
    const c10::optional<at::Tensor>& out,
    std::int64_t block_size,
    std::int64_t active_steps,
    const c10::optional<at::Tensor>& forced_tokens,
    const c10::optional<at::Tensor>& any_unforced_row_dev,
    const c10::optional<at::Tensor>& grammar_active,
    const c10::optional<at::Tensor>& dynamic_banned_tokens,
    const c10::optional<at::Tensor>& row_requests,
    bool bitmask_per_row,
    std::int64_t total_vocab,
    const c10::optional<at::Tensor>& banned_bitmask,
    std::int64_t vocab_begin) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() == 2 && x.size(1) == kK,
                "rmsnorm_lm_head: x must be 2D CUDA bfloat16 [T, 5120]");
    TORCH_CHECK(norm_weight.is_cuda() && norm_weight.is_contiguous() &&
                    norm_weight.scalar_type() == at::kBFloat16 && norm_weight.numel() == kK,
                "rmsnorm_lm_head: norm_weight must be contiguous CUDA bfloat16 [5120]");
    TORCH_CHECK(w_head.is_cuda() && w_head.scalar_type() == at::kBFloat16 && w_head.dim() == 2 && w_head.size(1) == kK,
                "rmsnorm_lm_head: w_head must be 2D CUDA bfloat16 [W, 5120]");

    const int64_t T_in = x.size(0);
    const int64_t W = w_head.size(0);
    TORCH_CHECK(W > 0 && (W % 4 == 0), "rmsnorm_lm_head: W must be positive and a multiple of 4");
    TORCH_CHECK(vocab_begin >= 0 && vocab_begin <= INT32_MAX - W,
                "rmsnorm_lm_head: vocabulary must fit int32");

    bool is_strided = false;
    const int64_t T = resolve_strided_rows(T_in, block_size, active_steps, is_strided);

    const int device = x.get_device();
    TORCH_CHECK(w_head.get_device() == device && norm_weight.get_device() == device,
                "rmsnorm_lm_head: weight device mismatch");
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    at::Tensor dst = validate_or_alloc_logits(x, out, T, W);
    if (T == 0) return dst;

    const MaskDispatchArgs mask = parse_mask_args(
        T, W, vocab_begin, device, "rmsnorm_lm_head",
        banned_bitmask, c10::nullopt, true, bitmask_per_row,
        grammar_active, dynamic_banned_tokens, row_requests, forced_tokens, any_unforced_row_dev,
        total_vocab);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device)).stream();
    ensure_lm_head_prepared(device, stream);
    ScopedLmHeadScratch sc_scope(device, stream);
    auto& sc = scratch_for(device, stream);
    std::uint32_t* row_max_ptr = (lm_head_row_max_enabled() && T <= sc.max_t) ? sc.local_row_max_ord : nullptr;
    at::Tensor x_norm_dyn, map_dyn;
    std::uint16_t* x_norm_ptr = sc.x_norm_buf;
    if (T > sc.max_t) {
        x_norm_dyn = at::empty({T, kK}, x.options());
        x_norm_ptr = reinterpret_cast<std::uint16_t*>(x_norm_dyn.data_ptr());
    }

    at::Tensor x_c = ensure_bf16_aligned(x);
    at::Tensor w_c = w_head.contiguous();

    std::int32_t* active_map = nullptr;
    std::int32_t* active_cnt = nullptr;
    const bool use_compaction = (T > 16 && mask.forced_tokens != nullptr);
    if (use_compaction) {
        active_cnt = sc.active_row_count;
        active_map = sc.active_row_map;
        if (T > sc.max_t) {
            map_dyn = at::empty({T}, x.options().dtype(at::kInt));
            active_map = map_dyn.data_ptr<std::int32_t>();
        }
        launch_build_active_row_map_pdl(
            static_cast<int>(T), static_cast<int>(vocab_begin), static_cast<int>(W), 0, mask,
            active_map, active_cnt, nullptr, nullptr, nullptr, nullptr, stream);
    }

    launch_rmsnorm_pdl(
        reinterpret_cast<const std::uint16_t*>(x_c.data_ptr()),
        static_cast<std::uint64_t>(x_c.stride(0)),
        reinterpret_cast<const std::uint16_t*>(norm_weight.data_ptr()),
        x_norm_ptr,
        static_cast<float>(eps),
        static_cast<int>(T),
        is_strided ? static_cast<int>(block_size) : 0,
        is_strided ? static_cast<int>(active_steps) : 0,
        stream,
        static_cast<int>(vocab_begin),
        static_cast<int>(W),
        mask,
        active_map,
        active_cnt,
        row_max_ptr);

    if (T <= 16) {
        launch_small_t_internal(
            x_norm_ptr,
            static_cast<std::uint64_t>(kK),
            reinterpret_cast<const std::uint16_t*>(w_c.data_ptr()),
            dst.data_ptr<float>(),
            static_cast<std::uint64_t>(dst.stride(0)),
            nullptr,
            nullptr,
            T,
            W,
            static_cast<int>(vocab_begin),
            false,
            device,
            stream,
            0,
            0,
            mask,
            row_max_ptr);
    } else {
        const int var_idx = select_wgmma_variant(T, W, false);
        launch_wgmma_internal(
            x_norm_ptr,
            static_cast<std::uint64_t>(kK),
            reinterpret_cast<const std::uint16_t*>(w_c.data_ptr()),
            dst.data_ptr<float>(),
            static_cast<std::uint64_t>(dst.stride(0)),
            nullptr,
            nullptr,
            T,
            W,
            static_cast<int>(vocab_begin),
            false,
            T <= 160 || use_compaction || mask.any_unforced_row_dev != nullptr,
            var_idx,
            device,
            stream,
            mask,
            active_map,
            active_cnt,
            row_max_ptr);
    }
    record_row_max_cache(device, stream, sc, dst, row_max_ptr);
    return dst;
}

std::tuple<at::Tensor, at::Tensor> rmsnorm_quant_fp8(
    const at::Tensor& x,
    const at::Tensor& norm_weight,
    double eps,
    std::int64_t block_size,
    std::int64_t active_steps,
    const c10::optional<at::Tensor>& out_fp8,
    const c10::optional<at::Tensor>& out_scales) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() == 2 && x.size(1) == kK,
                "rmsnorm_quant_fp8: x must be 2D CUDA bfloat16 [T, 5120]");
    TORCH_CHECK(norm_weight.is_cuda() && norm_weight.is_contiguous() &&
                    norm_weight.scalar_type() == at::kBFloat16 && norm_weight.numel() == kK,
                "rmsnorm_quant_fp8: norm_weight must be contiguous CUDA bfloat16 [5120]");

    const int64_t T_in = x.size(0);
    bool is_strided = false;
    const int64_t T = resolve_strided_rows(T_in, block_size, active_steps, is_strided);
    const int device = x.get_device();
    TORCH_CHECK(norm_weight.get_device() == device, "rmsnorm_quant_fp8: weight device mismatch");
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));

    at::Tensor dst_fp8 = (out_fp8.has_value() && out_fp8->defined())
                             ? *out_fp8
                             : at::empty({T, kK}, x.options().dtype(at::kFloat8_e4m3fn));
    at::Tensor dst_scales = (out_scales.has_value() && out_scales->defined())
                                ? *out_scales
                                : at::empty({T, 1}, x.options().dtype(at::kFloat));
    TORCH_CHECK(dst_fp8.is_cuda() && dst_fp8.get_device() == device && dst_fp8.is_contiguous() &&
                    dst_fp8.scalar_type() == at::kFloat8_e4m3fn && dst_fp8.dim() == 2 &&
                    dst_fp8.size(0) == T && dst_fp8.size(1) == kK,
                "rmsnorm_quant_fp8: invalid out_fp8");
    TORCH_CHECK(dst_scales.is_cuda() && dst_scales.get_device() == device && dst_scales.is_contiguous() &&
                    dst_scales.scalar_type() == at::kFloat && dst_scales.numel() == T,
                "rmsnorm_quant_fp8: invalid out_scales");
    if (T == 0) return {dst_fp8, dst_scales};

    at::Tensor x_c = ensure_bf16_aligned(x);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device)).stream();
    wg::rmsnorm_quant_fp8_5120_kernel<<<static_cast<unsigned>(T), 320, 0, stream>>>(
        reinterpret_cast<const std::uint16_t*>(x_c.data_ptr()),
        static_cast<std::uint64_t>(x_c.stride(0)),
        reinterpret_cast<const std::uint16_t*>(norm_weight.data_ptr()),
        reinterpret_cast<std::uint8_t*>(dst_fp8.data_ptr()),
        dst_scales.data_ptr<float>(),
        static_cast<float>(eps),
        static_cast<int>(T),
        is_strided ? static_cast<int>(block_size) : 0,
        is_strided ? static_cast<int>(active_steps) : 0);
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "rmsnorm_quant_fp8_5120_kernel launch failed");
    return {dst_fp8, dst_scales};
}

std::tuple<at::Tensor, at::Tensor> rmsnorm_lm_head_local_argmax(
    const at::Tensor& x,
    const at::Tensor& norm_weight,
    double eps,
    const at::Tensor& w_head,
    std::int64_t vocab_begin,
    const c10::optional<at::Tensor>& out_vals,
    const c10::optional<at::Tensor>& out_ids,
    std::int64_t block_size,
    std::int64_t active_steps,
    const c10::optional<at::Tensor>& banned_bitmask,
    const c10::optional<at::Tensor>& grammar_bitmask,
    bool bitmask_is_sharded,
    bool bitmask_per_row,
    const c10::optional<at::Tensor>& grammar_active,
    const c10::optional<at::Tensor>& dynamic_banned_tokens,
    const c10::optional<at::Tensor>& row_requests,
    const c10::optional<at::Tensor>& forced_tokens,
    const c10::optional<at::Tensor>& any_unforced_row_dev,
    std::int64_t total_vocab) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() == 2 && x.size(1) == kK,
                "rmsnorm_lm_head_local_argmax: x must be 2D CUDA bfloat16 [T, 5120]");
    TORCH_CHECK(norm_weight.is_cuda() && norm_weight.is_contiguous() &&
                    norm_weight.scalar_type() == at::kBFloat16 && norm_weight.numel() == kK,
                "rmsnorm_lm_head_local_argmax: norm_weight must be contiguous CUDA bfloat16 [5120]");
    TORCH_CHECK(w_head.is_cuda() && w_head.scalar_type() == at::kBFloat16 && w_head.dim() == 2 && w_head.size(1) == kK,
                "rmsnorm_lm_head_local_argmax: w_head must be 2D CUDA bfloat16 [W, 5120]");

    const int64_t T_in = x.size(0);
    const int64_t W = w_head.size(0);
    TORCH_CHECK(W > 0 && (W % 4 == 0), "rmsnorm_lm_head_local_argmax: W must be positive and a multiple of 4");
    TORCH_CHECK(vocab_begin >= 0 && vocab_begin <= INT32_MAX - W,
                "rmsnorm_lm_head_local_argmax: vocabulary must fit int32");
    TORCH_CHECK(w_head.device() == x.device() && norm_weight.device() == x.device(),
                "rmsnorm_lm_head_local_argmax: weight device mismatch");

    bool is_strided = false;
    const int64_t T = resolve_strided_rows(T_in, block_size, active_steps, is_strided);

    const int device = x.get_device();
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));

    at::Tensor vals = (out_vals.has_value() && out_vals->defined())
                          ? *out_vals
                          : at::empty({T}, x.options().dtype(at::kFloat));
    at::Tensor ids = (out_ids.has_value() && out_ids->defined())
                         ? *out_ids
                         : at::empty({T}, x.options().dtype(at::kInt));
    TORCH_CHECK(vals.is_cuda() && vals.get_device() == device && vals.is_contiguous() && vals.scalar_type() == at::kFloat && vals.numel() >= T,
                "rmsnorm_lm_head_local_argmax: invalid out_vals");
    TORCH_CHECK(ids.is_cuda() && ids.get_device() == device && ids.is_contiguous() && ids.scalar_type() == at::kInt && ids.numel() >= T,
                "rmsnorm_lm_head_local_argmax: invalid out_ids");
    if (T == 0) return {vals, ids};

    const MaskDispatchArgs mask = parse_mask_args(
        T, W, vocab_begin, device, "rmsnorm_lm_head_local_argmax",
        banned_bitmask, grammar_bitmask, bitmask_is_sharded, bitmask_per_row,
        grammar_active, dynamic_banned_tokens, row_requests, forced_tokens, any_unforced_row_dev,
        total_vocab);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device)).stream();
    ensure_lm_head_prepared(device, stream);
    ScopedLmHeadScratch sc_scope(device, stream);
    const auto& sc = scratch_for(device, stream);
    at::Tensor x_norm_dyn, map_dyn;
    std::uint16_t* x_norm_ptr = sc.x_norm_buf;
    if (T > sc.max_t) {
        x_norm_dyn = at::empty({T, kK}, x.options());
        x_norm_ptr = reinterpret_cast<std::uint16_t*>(x_norm_dyn.data_ptr());
    }

    at::Tensor x_c = ensure_bf16_aligned(x);
    at::Tensor w_c = w_head.contiguous();

    std::int32_t* active_map = nullptr;
    std::int32_t* active_cnt = nullptr;
    const bool use_compaction = (T > 16 && mask.forced_tokens != nullptr);
    if (use_compaction) {
        active_cnt = sc.active_row_count;
        active_map = sc.active_row_map;
        if (T > sc.max_t) {
            map_dyn = at::empty({T}, x.options().dtype(at::kInt));
            active_map = map_dyn.data_ptr<std::int32_t>();
        }
        launch_build_active_row_map_pdl(
            static_cast<int>(T), static_cast<int>(vocab_begin), static_cast<int>(W), 1, mask,
            active_map, active_cnt, vals.data_ptr<float>(), ids.data_ptr<std::int32_t>(), nullptr, nullptr, stream);
    }

    launch_rmsnorm_pdl(
        reinterpret_cast<const std::uint16_t*>(x_c.data_ptr()),
        static_cast<std::uint64_t>(x_c.stride(0)),
        reinterpret_cast<const std::uint16_t*>(norm_weight.data_ptr()),
        x_norm_ptr,
        static_cast<float>(eps),
        static_cast<int>(T),
        is_strided ? static_cast<int>(block_size) : 0,
        is_strided ? static_cast<int>(active_steps) : 0,
        stream,
        static_cast<int>(vocab_begin),
        static_cast<int>(W),
        mask,
        active_map,
        active_cnt);

    if (T <= 16) {
        launch_small_t_internal(
            x_norm_ptr,
            static_cast<std::uint64_t>(kK),
            reinterpret_cast<const std::uint16_t*>(w_c.data_ptr()),
            nullptr,
            0,
            vals.data_ptr<float>(),
            ids.data_ptr<std::int32_t>(),
            T,
            W,
            static_cast<int>(vocab_begin),
            true,
            device,
            stream,
            0,
            0,
            mask);
    } else {
        const int var_idx = select_wgmma_variant(T, W, true);
        launch_wgmma_internal(
            x_norm_ptr,
            static_cast<std::uint64_t>(kK),
            reinterpret_cast<const std::uint16_t*>(w_c.data_ptr()),
            nullptr,
            0,
            vals.data_ptr<float>(),
            ids.data_ptr<std::int32_t>(),
            T,
            W,
            static_cast<int>(vocab_begin),
            true,
            T <= 160 || use_compaction || mask.any_unforced_row_dev != nullptr,
            var_idx,
            device,
            stream,
            mask,
            active_map,
            active_cnt);
    }
    return {vals, ids};
}

at::Tensor lm_head_sparse_vocab(
    const at::Tensor& x_norm,
    const at::Tensor& w_head,
    const at::Tensor& allowed_local_ids,
    const c10::optional<at::Tensor>& allowed_count_dev,
    const c10::optional<at::Tensor>& out,
    std::int64_t block_size,
    std::int64_t active_steps) {
    TORCH_CHECK(x_norm.is_cuda() && x_norm.scalar_type() == at::kBFloat16 && x_norm.dim() == 2 && x_norm.size(1) == kK,
                "lm_head_sparse_vocab: x_norm must be 2D CUDA bfloat16 [T, 5120]");
    TORCH_CHECK(w_head.is_cuda() && w_head.scalar_type() == at::kBFloat16 && w_head.dim() == 2 && w_head.size(1) == kK,
                "lm_head_sparse_vocab: w_head must be 2D CUDA bfloat16 [W, 5120]");
    TORCH_CHECK(allowed_local_ids.is_contiguous() && allowed_local_ids.scalar_type() == at::kInt && allowed_local_ids.dim() == 1,
                "lm_head_sparse_vocab: allowed_local_ids must be 1D contiguous int32 [U_cap]");

    const int64_t T_in = x_norm.size(0);
    const int64_t W = w_head.size(0);
    const int64_t U_cap = allowed_local_ids.size(0);
    TORCH_CHECK(W > 0, "lm_head_sparse_vocab: W must be positive");

    bool is_strided = false;
    const int64_t T = resolve_strided_rows(T_in, block_size, active_steps, is_strided);

    const int device = x_norm.get_device();
    TORCH_CHECK(w_head.get_device() == device, "lm_head_sparse_vocab: weight device mismatch");
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    at::Tensor dst = validate_or_alloc_sparse_logits(x_norm, out, T, U_cap);

    const auto* allowed_ptr = static_cast<const std::int32_t*>(
        resolve_device_accessible_ptr(allowed_local_ids, device, "lm_head_sparse_vocab", "allowed_local_ids"));
    const std::int32_t* cnt_ptr = nullptr;
    if (allowed_count_dev.has_value() && allowed_count_dev->defined()) {
        TORCH_CHECK(allowed_count_dev->is_contiguous() && allowed_count_dev->scalar_type() == at::kInt &&
                        allowed_count_dev->numel() >= 1,
                    "lm_head_sparse_vocab: allowed_count_dev must be contiguous int32 with numel >= 1");
        cnt_ptr = static_cast<const std::int32_t*>(
            resolve_device_accessible_ptr(*allowed_count_dev, device, "lm_head_sparse_vocab", "allowed_count_dev"));
    }
    if (T == 0 || U_cap == 0) return dst;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device)).stream();
    ensure_lm_head_prepared(device, stream);
    const int sm_count = device_state_for(device).sm_count;
    at::Tensor x_c = ensure_bf16_aligned(x_norm);
    at::Tensor w_c = w_head.contiguous();

    launch_sparse_vocab_pdl(
        reinterpret_cast<const std::uint16_t*>(x_c.data_ptr()),
        static_cast<std::uint64_t>(x_c.stride(0)),
        reinterpret_cast<const std::uint16_t*>(w_c.data_ptr()),
        allowed_ptr,
        cnt_ptr,
        dst.data_ptr<float>(),
        static_cast<std::uint64_t>(dst.stride(0)),
        static_cast<int>(T),
        static_cast<int>(U_cap),
        static_cast<int>(W),
        is_strided ? static_cast<int>(block_size) : 0,
        is_strided ? static_cast<int>(active_steps) : 0,
        sm_count,
        stream);
    invalidate_lm_head_row_max_ord_for_tensor(device, stream, dst);
    return dst;
}

at::Tensor rmsnorm_lm_head_sparse_vocab(
    const at::Tensor& x,
    const at::Tensor& norm_weight,
    double eps,
    const at::Tensor& w_head,
    const at::Tensor& allowed_local_ids,
    const c10::optional<at::Tensor>& allowed_count_dev,
    const c10::optional<at::Tensor>& out,
    std::int64_t block_size,
    std::int64_t active_steps) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() == 2 && x.size(1) == kK,
                "rmsnorm_lm_head_sparse_vocab: x must be 2D CUDA bfloat16 [T, 5120]");
    TORCH_CHECK(norm_weight.is_cuda() && norm_weight.is_contiguous() &&
                    norm_weight.scalar_type() == at::kBFloat16 && norm_weight.numel() == kK,
                "rmsnorm_lm_head_sparse_vocab: norm_weight must be contiguous CUDA bfloat16 [5120]");
    TORCH_CHECK(w_head.is_cuda() && w_head.scalar_type() == at::kBFloat16 && w_head.dim() == 2 && w_head.size(1) == kK,
                "rmsnorm_lm_head_sparse_vocab: w_head must be 2D CUDA bfloat16 [W, 5120]");
    TORCH_CHECK(allowed_local_ids.is_contiguous() && allowed_local_ids.scalar_type() == at::kInt && allowed_local_ids.dim() == 1,
                "rmsnorm_lm_head_sparse_vocab: allowed_local_ids must be 1D contiguous int32 [U_cap]");

    const int64_t T_in = x.size(0);
    const int64_t W = w_head.size(0);
    const int64_t U_cap = allowed_local_ids.size(0);
    TORCH_CHECK(W > 0, "rmsnorm_lm_head_sparse_vocab: W must be positive");

    bool is_strided = false;
    const int64_t T = resolve_strided_rows(T_in, block_size, active_steps, is_strided);

    const int device = x.get_device();
    TORCH_CHECK(w_head.get_device() == device && norm_weight.get_device() == device,
                "rmsnorm_lm_head_sparse_vocab: weight device mismatch");
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    at::Tensor dst = validate_or_alloc_sparse_logits(x, out, T, U_cap);

    const auto* allowed_ptr = static_cast<const std::int32_t*>(
        resolve_device_accessible_ptr(allowed_local_ids, device, "rmsnorm_lm_head_sparse_vocab", "allowed_local_ids"));
    const std::int32_t* cnt_ptr = nullptr;
    if (allowed_count_dev.has_value() && allowed_count_dev->defined()) {
        TORCH_CHECK(allowed_count_dev->is_contiguous() && allowed_count_dev->scalar_type() == at::kInt &&
                        allowed_count_dev->numel() >= 1,
                    "rmsnorm_lm_head_sparse_vocab: allowed_count_dev must be contiguous int32 with numel >= 1");
        cnt_ptr = static_cast<const std::int32_t*>(
            resolve_device_accessible_ptr(*allowed_count_dev, device, "rmsnorm_lm_head_sparse_vocab", "allowed_count_dev"));
    }
    if (T == 0 || U_cap == 0) return dst;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device)).stream();
    ensure_lm_head_prepared(device, stream);
    ScopedLmHeadScratch sc_scope(device, stream);
    const int sm_count = device_state_for(device).sm_count;
    const auto& sc = scratch_for(device, stream);
    at::Tensor x_norm_dyn;
    std::uint16_t* x_norm_ptr = sc.x_norm_buf;
    if (T > sc.max_t) {
        x_norm_dyn = at::empty({T, kK}, x.options());
        x_norm_ptr = reinterpret_cast<std::uint16_t*>(x_norm_dyn.data_ptr());
    }

    at::Tensor x_c = ensure_bf16_aligned(x);
    at::Tensor w_c = w_head.contiguous();

    launch_rmsnorm_pdl(
        reinterpret_cast<const std::uint16_t*>(x_c.data_ptr()),
        static_cast<std::uint64_t>(x_c.stride(0)),
        reinterpret_cast<const std::uint16_t*>(norm_weight.data_ptr()),
        x_norm_ptr,
        static_cast<float>(eps),
        static_cast<int>(T),
        is_strided ? static_cast<int>(block_size) : 0,
        is_strided ? static_cast<int>(active_steps) : 0,
        stream);

    launch_sparse_vocab_pdl(
        x_norm_ptr,
        static_cast<std::uint64_t>(kK),
        reinterpret_cast<const std::uint16_t*>(w_c.data_ptr()),
        allowed_ptr,
        cnt_ptr,
        dst.data_ptr<float>(),
        static_cast<std::uint64_t>(dst.stride(0)),
        static_cast<int>(T),
        static_cast<int>(U_cap),
        static_cast<int>(W),
        0,
        0,
        sm_count,
        stream);
    invalidate_lm_head_row_max_ord_for_tensor(device, stream, dst);
    return dst;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> lm_head_local_topk_lse(
    const at::Tensor& x_norm,
    const at::Tensor& w_head,
    std::int64_t top_k,
    std::int64_t vocab_begin,
    const c10::optional<at::Tensor>& out_vals,
    const c10::optional<at::Tensor>& out_ids,
    const c10::optional<at::Tensor>& out_lse_max,
    const c10::optional<at::Tensor>& out_lse_sum,
    const c10::optional<at::Tensor>& banned_bitmask,
    const c10::optional<at::Tensor>& grammar_bitmask,
    bool bitmask_is_sharded,
    bool bitmask_per_row,
    const c10::optional<at::Tensor>& grammar_active,
    const c10::optional<at::Tensor>& dynamic_banned_tokens,
    const c10::optional<at::Tensor>& row_requests,
    const c10::optional<at::Tensor>& forced_tokens,
    const c10::optional<at::Tensor>& any_unforced_row_dev,
    std::int64_t total_vocab) {
    TORCH_CHECK(x_norm.is_cuda() && x_norm.scalar_type() == at::kBFloat16 && x_norm.dim() == 2 && x_norm.size(1) == kK,
                "lm_head_local_topk_lse: x_norm must be 2D CUDA bfloat16 [T, 5120]");
    TORCH_CHECK(w_head.is_cuda() && w_head.scalar_type() == at::kBFloat16 && w_head.dim() == 2 && w_head.size(1) == kK,
                "lm_head_local_topk_lse: w_head must be 2D CUDA bfloat16 [W, 5120]");
    TORCH_CHECK(top_k >= 1 && top_k <= wg::kMaxTopK,
                "lm_head_local_topk_lse: top_k must be in [1, ", wg::kMaxTopK, "], got ", top_k);

    const int64_t T = x_norm.size(0);
    const int64_t W = w_head.size(0);
    TORCH_CHECK(W > 0 && (W % 4 == 0), "lm_head_local_topk_lse: W must be positive and a multiple of 4");
    TORCH_CHECK(vocab_begin >= 0 && vocab_begin <= INT32_MAX - W,
                "lm_head_local_topk_lse: vocabulary must fit int32");
    TORCH_CHECK(w_head.device() == x_norm.device(), "lm_head_local_topk_lse: weight device mismatch");

    const int device = x_norm.get_device();
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));

    at::Tensor vals = (out_vals.has_value() && out_vals->defined())
                          ? *out_vals
                          : at::empty({T, top_k}, x_norm.options().dtype(at::kFloat));
    at::Tensor ids = (out_ids.has_value() && out_ids->defined())
                         ? *out_ids
                         : at::empty({T, top_k}, x_norm.options().dtype(at::kInt));
    at::Tensor lse_max = (out_lse_max.has_value() && out_lse_max->defined())
                             ? *out_lse_max
                             : at::empty({T}, x_norm.options().dtype(at::kFloat));
    at::Tensor lse_sum = (out_lse_sum.has_value() && out_lse_sum->defined())
                             ? *out_lse_sum
                             : at::empty({T}, x_norm.options().dtype(at::kFloat));
    TORCH_CHECK(vals.is_cuda() && vals.get_device() == device && vals.is_contiguous() && vals.scalar_type() == at::kFloat &&
                    vals.dim() == 2 && vals.size(0) >= T && vals.size(1) == top_k,
                "lm_head_local_topk_lse: invalid out_vals");
    TORCH_CHECK(ids.is_cuda() && ids.get_device() == device && ids.is_contiguous() && ids.scalar_type() == at::kInt &&
                    ids.dim() == 2 && ids.size(0) >= T && ids.size(1) == top_k,
                "lm_head_local_topk_lse: invalid out_ids");
    TORCH_CHECK(lse_max.is_cuda() && lse_max.get_device() == device && lse_max.is_contiguous() &&
                    lse_max.scalar_type() == at::kFloat && lse_max.numel() >= T,
                "lm_head_local_topk_lse: invalid out_lse_max");
    TORCH_CHECK(lse_sum.is_cuda() && lse_sum.get_device() == device && lse_sum.is_contiguous() &&
                    lse_sum.scalar_type() == at::kFloat && lse_sum.numel() >= T,
                "lm_head_local_topk_lse: invalid out_lse_sum");
    if (T == 0) return {vals, ids, lse_max, lse_sum};

    const MaskDispatchArgs mask = parse_mask_args(
        T, W, vocab_begin, device, "lm_head_local_topk_lse",
        banned_bitmask, grammar_bitmask, bitmask_is_sharded, bitmask_per_row,
        grammar_active, dynamic_banned_tokens, row_requests, forced_tokens, any_unforced_row_dev,
        total_vocab);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device)).stream();
    ensure_lm_head_prepared(device, stream);
    ScopedLmHeadScratch sc_scope(device, stream);
    at::Tensor x_c = ensure_bf16_aligned(x_norm);
    at::Tensor w_c = w_head.contiguous();

    const std::uint16_t* x_ptr = reinterpret_cast<const std::uint16_t*>(x_c.data_ptr());
    std::uint64_t x_stride = static_cast<std::uint64_t>(x_c.stride(0));
    std::int32_t* active_map = nullptr;
    std::int32_t* active_cnt = nullptr;
    at::Tensor x_tmp_dyn, map_dyn;

    if (mask.forced_tokens != nullptr) {
        const auto& sc = scratch_for(device, stream);
        std::uint16_t* x_buf = sc.x_norm_buf;
        active_map = sc.active_row_map;
        active_cnt = sc.active_row_count;
        if (T > sc.max_t) {
            x_tmp_dyn = at::empty({T, kK}, x_norm.options());
            x_buf = reinterpret_cast<std::uint16_t*>(x_tmp_dyn.data_ptr());
            map_dyn = at::empty({T}, x_norm.options().dtype(at::kInt));
            active_map = map_dyn.data_ptr<std::int32_t>();
        }
        launch_build_active_row_map_pdl(
            static_cast<int>(T), static_cast<int>(vocab_begin), static_cast<int>(W), static_cast<int>(top_k), mask,
            active_map, active_cnt,
            vals.data_ptr<float>(), ids.data_ptr<std::int32_t>(),
            lse_max.data_ptr<float>(), lse_sum.data_ptr<float>(),
            stream);
        launch_compact_strided_pdl(
            x_ptr, x_stride, x_buf, static_cast<int>(T), 0, 0, stream, active_map, active_cnt);
        x_ptr = x_buf;
        x_stride = static_cast<std::uint64_t>(kK);
    }

    launch_wgmma_topk_lse_internal(
        x_ptr,
        x_stride,
        reinterpret_cast<const std::uint16_t*>(w_c.data_ptr()),
        vals.data_ptr<float>(),
        ids.data_ptr<std::int32_t>(),
        lse_max.data_ptr<float>(),
        lse_sum.data_ptr<float>(),
        T,
        W,
        static_cast<int>(top_k),
        static_cast<int>(vocab_begin),
        true,
        device,
        stream,
        mask,
        active_map,
        active_cnt);
    return {vals, ids, lse_max, lse_sum};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> rmsnorm_lm_head_local_topk_lse(
    const at::Tensor& x,
    const at::Tensor& norm_weight,
    double eps,
    const at::Tensor& w_head,
    std::int64_t top_k,
    std::int64_t vocab_begin,
    const c10::optional<at::Tensor>& out_vals,
    const c10::optional<at::Tensor>& out_ids,
    const c10::optional<at::Tensor>& out_lse_max,
    const c10::optional<at::Tensor>& out_lse_sum,
    std::int64_t block_size,
    std::int64_t active_steps,
    const c10::optional<at::Tensor>& banned_bitmask,
    const c10::optional<at::Tensor>& grammar_bitmask,
    bool bitmask_is_sharded,
    bool bitmask_per_row,
    const c10::optional<at::Tensor>& grammar_active,
    const c10::optional<at::Tensor>& dynamic_banned_tokens,
    const c10::optional<at::Tensor>& row_requests,
    const c10::optional<at::Tensor>& forced_tokens,
    const c10::optional<at::Tensor>& any_unforced_row_dev,
    std::int64_t total_vocab) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() == 2 && x.size(1) == kK,
                "rmsnorm_lm_head_local_topk_lse: x must be 2D CUDA bfloat16 [T, 5120]");
    TORCH_CHECK(norm_weight.is_cuda() && norm_weight.is_contiguous() &&
                    norm_weight.scalar_type() == at::kBFloat16 && norm_weight.numel() == kK,
                "rmsnorm_lm_head_local_topk_lse: norm_weight must be contiguous CUDA bfloat16 [5120]");
    TORCH_CHECK(w_head.is_cuda() && w_head.scalar_type() == at::kBFloat16 && w_head.dim() == 2 && w_head.size(1) == kK,
                "rmsnorm_lm_head_local_topk_lse: w_head must be 2D CUDA bfloat16 [W, 5120]");
    TORCH_CHECK(top_k >= 1 && top_k <= wg::kMaxTopK,
                "rmsnorm_lm_head_local_topk_lse: top_k must be in [1, ", wg::kMaxTopK, "], got ", top_k);

    const int64_t T_in = x.size(0);
    const int64_t W = w_head.size(0);
    TORCH_CHECK(W > 0 && (W % 4 == 0), "rmsnorm_lm_head_local_topk_lse: W must be positive and a multiple of 4");
    TORCH_CHECK(vocab_begin >= 0 && vocab_begin <= INT32_MAX - W,
                "rmsnorm_lm_head_local_topk_lse: vocabulary must fit int32");
    TORCH_CHECK(w_head.device() == x.device() && norm_weight.device() == x.device(),
                "rmsnorm_lm_head_local_topk_lse: weight device mismatch");

    bool is_strided = false;
    const int64_t T = resolve_strided_rows(T_in, block_size, active_steps, is_strided);

    const int device = x.get_device();
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));

    at::Tensor vals = (out_vals.has_value() && out_vals->defined())
                          ? *out_vals
                          : at::empty({T, top_k}, x.options().dtype(at::kFloat));
    at::Tensor ids = (out_ids.has_value() && out_ids->defined())
                         ? *out_ids
                         : at::empty({T, top_k}, x.options().dtype(at::kInt));
    at::Tensor lse_max = (out_lse_max.has_value() && out_lse_max->defined())
                             ? *out_lse_max
                             : at::empty({T}, x.options().dtype(at::kFloat));
    at::Tensor lse_sum = (out_lse_sum.has_value() && out_lse_sum->defined())
                             ? *out_lse_sum
                             : at::empty({T}, x.options().dtype(at::kFloat));
    TORCH_CHECK(vals.is_cuda() && vals.get_device() == device && vals.is_contiguous() && vals.scalar_type() == at::kFloat &&
                    vals.dim() == 2 && vals.size(0) >= T && vals.size(1) == top_k,
                "rmsnorm_lm_head_local_topk_lse: invalid out_vals");
    TORCH_CHECK(ids.is_cuda() && ids.get_device() == device && ids.is_contiguous() && ids.scalar_type() == at::kInt &&
                    ids.dim() == 2 && ids.size(0) >= T && ids.size(1) == top_k,
                "rmsnorm_lm_head_local_topk_lse: invalid out_ids");
    TORCH_CHECK(lse_max.is_cuda() && lse_max.get_device() == device && lse_max.is_contiguous() &&
                    lse_max.scalar_type() == at::kFloat && lse_max.numel() >= T,
                "rmsnorm_lm_head_local_topk_lse: invalid out_lse_max");
    TORCH_CHECK(lse_sum.is_cuda() && lse_sum.get_device() == device && lse_sum.is_contiguous() &&
                    lse_sum.scalar_type() == at::kFloat && lse_sum.numel() >= T,
                "rmsnorm_lm_head_local_topk_lse: invalid out_lse_sum");
    if (T == 0) return {vals, ids, lse_max, lse_sum};

    const MaskDispatchArgs mask = parse_mask_args(
        T, W, vocab_begin, device, "rmsnorm_lm_head_local_topk_lse",
        banned_bitmask, grammar_bitmask, bitmask_is_sharded, bitmask_per_row,
        grammar_active, dynamic_banned_tokens, row_requests, forced_tokens, any_unforced_row_dev,
        total_vocab);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device)).stream();
    ensure_lm_head_prepared(device, stream);
    ScopedLmHeadScratch sc_scope(device, stream);
    const auto& sc = scratch_for(device, stream);
    at::Tensor x_norm_dyn, map_dyn;
    std::uint16_t* x_norm_ptr = sc.x_norm_buf;
    if (T > sc.max_t) {
        x_norm_dyn = at::empty({T, kK}, x.options());
        x_norm_ptr = reinterpret_cast<std::uint16_t*>(x_norm_dyn.data_ptr());
    }

    at::Tensor x_c = ensure_bf16_aligned(x);
    at::Tensor w_c = w_head.contiguous();

    std::int32_t* active_map = nullptr;
    std::int32_t* active_cnt = nullptr;
    if (mask.forced_tokens != nullptr) {
        active_cnt = sc.active_row_count;
        active_map = sc.active_row_map;
        if (T > sc.max_t) {
            map_dyn = at::empty({T}, x.options().dtype(at::kInt));
            active_map = map_dyn.data_ptr<std::int32_t>();
        }
        launch_build_active_row_map_pdl(
            static_cast<int>(T), static_cast<int>(vocab_begin), static_cast<int>(W), static_cast<int>(top_k), mask,
            active_map, active_cnt,
            vals.data_ptr<float>(), ids.data_ptr<std::int32_t>(),
            lse_max.data_ptr<float>(), lse_sum.data_ptr<float>(),
            stream);
    }

    launch_rmsnorm_pdl(
        reinterpret_cast<const std::uint16_t*>(x_c.data_ptr()),
        static_cast<std::uint64_t>(x_c.stride(0)),
        reinterpret_cast<const std::uint16_t*>(norm_weight.data_ptr()),
        x_norm_ptr,
        static_cast<float>(eps),
        static_cast<int>(T),
        is_strided ? static_cast<int>(block_size) : 0,
        is_strided ? static_cast<int>(active_steps) : 0,
        stream,
        static_cast<int>(vocab_begin),
        static_cast<int>(W),
        mask,
        active_map,
        active_cnt);

    launch_wgmma_topk_lse_internal(
        x_norm_ptr,
        static_cast<std::uint64_t>(kK),
        reinterpret_cast<const std::uint16_t*>(w_c.data_ptr()),
        vals.data_ptr<float>(),
        ids.data_ptr<std::int32_t>(),
        lse_max.data_ptr<float>(),
        lse_sum.data_ptr<float>(),
        T,
        W,
        static_cast<int>(top_k),
        static_cast<int>(vocab_begin),
        true,
        device,
        stream,
        mask,
        active_map,
        active_cnt);
    return {vals, ids, lse_max, lse_sum};
}

}  // namespace keel_deepseek_v41
