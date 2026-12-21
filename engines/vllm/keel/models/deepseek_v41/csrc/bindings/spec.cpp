// PyTorch custom operator bindings for SM90a HX exchange, 5-step fused Markov
// drafting, greedy/stochastic speculative verify, and sharded Decode/Prefill
// sampling.

#include "common/keel_deepseek_v41_contract.h"
#include "lm_head/lm_head_ops.h"
#include "spec/sample.h"
#include "spec/sample_exchange.h"
#include "spec/sample_filtered.h"
#include "spec/sample_markov.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <torch/library.h>
#include <torch/types.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include <tuple>
#include <unordered_map>

namespace keel_deepseek_v41 {
namespace {

namespace sm90 = deepseek_v41::kernels::sm90a::sample;
namespace ctx = deepseek_v41::context;

}  // namespace
}  // namespace keel_deepseek_v41

namespace deepseek_v41::kernels::sm90a::sample {
cudaError_t markov_sample_ex(const MarkovPlan& plan, const MarkovParams& p,
                             const std::int32_t* q_logits_slot_ids,
                             bool local, bool pdl, cudaStream_t stream);
std::size_t verify_stochastic_filtered_workspace_bytes(std::uint32_t request_capacity, std::uint32_t max_qlen);
cudaError_t verify_stochastic_filtered_ex(const VerifyFilteredParams& p, std::uint32_t max_qlen,
                                          const std::int32_t* q_logits_slot_ids, void* workspace,
                                          std::size_t workspace_bytes, bool pdl, cudaStream_t stream);
}  // namespace deepseek_v41::kernels::sm90a::sample

namespace keel_deepseek_v41 {
namespace {

void check_cuda(cudaError_t status, const char* what) {
    TORCH_CHECK(status == cudaSuccess, what, " failed: ", cudaGetErrorString(status));
}

bool verify_row_max_fast_enabled() {
    static const bool v = []() {
        const char* env = std::getenv("KEEL_DEEPSEEK_V41_VERIFY_ROW_MAX_FAST");
        if (env == nullptr || env[0] == '\0') return true;
        return std::atoi(env) != 0;
    }();
    return v;
}

int select_row_cluster_ctas(std::uint32_t row_capacity) {
    if (row_capacity <= 16) return 16;
    if (row_capacity <= 64) return 8;
    if (row_capacity <= 256) return 4;
    if (row_capacity <= 512) return 2;
    return 1;
}

// ------------------------------------------------------------ HX Registry

struct HxRegistry {
    std::mutex mu;
    std::int64_t next_handle = 1;
    std::unordered_map<std::int64_t, std::shared_ptr<sm90::SampleExchange>> entries;
};

HxRegistry& hx_registry() {
    static auto* reg = new HxRegistry();
    return *reg;
}

std::shared_ptr<sm90::SampleExchange> get_hx(std::int64_t handle) {
    auto& reg = hx_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    auto it = reg.entries.find(handle);
    TORCH_CHECK(it != reg.entries.end(), "invalid hx_handle: ", handle);
    return it->second;
}

// --------------------------------------------------------- Markov Plan Registry

struct DeviceBuffer {
    int device = -1;
    void* ptr = nullptr;
    std::size_t bytes = 0;
    // Keep replaced allocations alive until destruction so captured CUDA Graphs never UAF.
    std::vector<std::pair<int, void*>> retired;

    ~DeviceBuffer() {
        int prev = -1;
        const bool saved = (cudaGetDevice(&prev) == cudaSuccess);
        if (ptr != nullptr) {
            if (device >= 0) (void)cudaSetDevice(device);
            (void)cudaFree(ptr);
            ptr = nullptr;
        }
        for (auto& [rdev, rptr] : retired) {
            if (rptr != nullptr) {
                if (rdev >= 0) (void)cudaSetDevice(rdev);
                (void)cudaFree(rptr);
            }
        }
        retired.clear();
        if (saved && prev >= 0) (void)cudaSetDevice(prev);
    }

    void ensure(int dev, std::size_t required_bytes, bool zero_on_alloc) {
        if (ptr != nullptr && device == dev && bytes >= required_bytes) return;
        c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev));
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        (void)cudaStreamIsCapturing(at::cuda::getCurrentCUDAStream(dev).stream(), &cap_status);
        TORCH_CHECK(
            cap_status == cudaStreamCaptureStatusNone,
            "DeviceBuffer::ensure cannot grow during CUDA Graph capture (need ",
            required_bytes,
            " B, have ",
            bytes,
            " B); pre-warm before capture");
        if (ptr != nullptr) {
            retired.emplace_back(device, ptr);
            ptr = nullptr;
            bytes = 0;
        }
        device = dev;
        check_cuda(cudaMalloc(&ptr, required_bytes), "cudaMalloc(DeviceBuffer)");
        if (zero_on_alloc) {
            check_cuda(cudaMemset(ptr, 0, required_bytes), "cudaMemset(DeviceBuffer)");
            check_cuda(cudaStreamSynchronize(nullptr), "cudaStreamSynchronize(DeviceBuffer)");
        }
        bytes = required_bytes;
    }
};

struct MarkovPlanEntry {
    sm90::MarkovPlan plan;
    std::mutex ws_mu;
    DeviceBuffer local_ws;
    std::uint32_t local_ws_capacity = 0;
    DeviceBuffer q_ws;
};

struct MarkovRegistry {
    std::mutex mu;
    std::int64_t next_handle = 1;
    std::map<std::tuple<int, int, bool>, std::int64_t> cache_key_to_handle;
    std::unordered_map<std::int64_t, std::shared_ptr<MarkovPlanEntry>> entries;
};

MarkovRegistry& markov_registry() {
    static auto* reg = new MarkovRegistry();
    return *reg;
}

std::shared_ptr<MarkovPlanEntry> get_markov_plan(std::int64_t handle) {
    auto& reg = markov_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    auto it = reg.entries.find(handle);
    TORCH_CHECK(it != reg.entries.end(), "invalid markov plan_handle: ", handle);
    return it->second;
}

// -------------------------------------------------- Per-device cached scalars & scratch

// Caches immutable device uint32_t constants so optional device_*_count can be
// omitted without allocating inside CUDA Graph capture.
const std::uint32_t* cached_device_u32(int device, std::uint32_t value) {
    static std::mutex mu;
    static std::map<std::pair<int, std::uint32_t>, std::uint32_t*> cache;
    std::lock_guard<std::mutex> lock(mu);
    const auto key = std::make_pair(device, value);
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    std::uint32_t* d_val = nullptr;
    check_cuda(cudaMalloc(&d_val, sizeof(std::uint32_t)), "cudaMalloc(cached_device_u32)");
    check_cuda(cudaMemcpy(d_val, &value, sizeof(std::uint32_t), cudaMemcpyHostToDevice),
               "cudaMemcpy(cached_device_u32)");
    cache.emplace(key, d_val);
    return d_val;
}

struct VerifyScratch {
    std::mutex mu;
    // Keyed by (row_capacity, request_capacity) so verify_greedy's ws.tokens[]
    // for a larger bucket never aliases ws.tickets[] of a smaller bucket.
    std::map<std::pair<std::uint32_t, std::uint32_t>, DeviceBuffer> verify_ws_by_shape;
    DeviceBuffer verify_filt_ws;
    DeviceBuffer row_requests;
    DeviceBuffer row_count;
};

VerifyScratch& verify_scratch_for(int device, cudaStream_t stream) {
    static std::mutex mu;
    static std::map<std::pair<int, std::uintptr_t>, std::unique_ptr<VerifyScratch>> map;
    const auto key = std::make_pair(device, reinterpret_cast<std::uintptr_t>(stream));
    std::lock_guard<std::mutex> lock(mu);
    auto& ptr = map[key];
    if (!ptr) ptr = std::make_unique<VerifyScratch>();
    return *ptr;
}

const std::uint32_t* resolve_device_count(const c10::optional<at::Tensor>& opt, int device,
                                          std::uint32_t fallback_value, const char* name) {
    if (!opt.has_value()) return cached_device_u32(device, fallback_value);
    const auto& t = *opt;
    TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(t.get_device() == device, name, " must be on device ", device, ", got ", t.get_device());
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(t.scalar_type() == at::kInt, name, " must have dtype int32");
    TORCH_CHECK(t.numel() >= 1, name, " must have at least 1 element");
    return reinterpret_cast<const std::uint32_t*>(t.data_ptr<std::int32_t>());
}

const std::uint64_t* check_optional_u64_ptr(const c10::optional<at::Tensor>& opt, int device, std::int64_t min_len,
                                            const char* name) {
    if (!opt.has_value()) return nullptr;
    const auto& t = *opt;
    TORCH_CHECK(t.is_cuda() && t.get_device() == device && t.is_contiguous(), name,
                " must be a contiguous CUDA tensor on device ", device);
    TORCH_CHECK(t.scalar_type() == at::kLong, name, " must have dtype int64");
    TORCH_CHECK(t.numel() >= min_len, name, " has too few elements");
    return reinterpret_cast<const std::uint64_t*>(t.data_ptr<std::int64_t>());
}

std::uint64_t* check_optional_mutable_u64_ptr(const c10::optional<at::Tensor>& opt, int device, std::int64_t min_len,
                                              const char* name) {
    if (!opt.has_value()) return nullptr;
    const auto& t = *opt;
    TORCH_CHECK(t.is_cuda() && t.get_device() == device && t.is_contiguous(), name,
                " must be a contiguous CUDA tensor on device ", device);
    TORCH_CHECK(t.scalar_type() == at::kLong, name, " must have dtype int64");
    TORCH_CHECK(t.numel() >= min_len, name, " has too few elements");
    return reinterpret_cast<std::uint64_t*>(t.data_ptr<std::int64_t>());
}

const float* check_optional_f32_ptr(const c10::optional<at::Tensor>& opt, int device, std::int64_t min_len,
                                    const char* name) {
    if (!opt.has_value()) return nullptr;
    const auto& t = *opt;
    TORCH_CHECK(t.is_cuda() && t.get_device() == device && t.is_contiguous(), name,
                " must be a contiguous CUDA tensor on device ", device);
    TORCH_CHECK(t.scalar_type() == at::kFloat, name, " must have dtype float32");
    TORCH_CHECK(t.numel() >= min_len, name, " has too few elements");
    return t.data_ptr<float>();
}

const std::uint32_t* check_optional_u32_ptr(const c10::optional<at::Tensor>& opt, int device, std::int64_t min_len,
                                            const char* name) {
    if (!opt.has_value()) return nullptr;
    const auto& t = *opt;
    TORCH_CHECK(t.is_cuda() && t.get_device() == device && t.is_contiguous(), name,
                " must be a contiguous CUDA tensor on device ", device);
    TORCH_CHECK(t.scalar_type() == at::kInt, name, " must have dtype int32");
    TORCH_CHECK(t.numel() >= min_len, name, " has too few elements");
    return reinterpret_cast<const std::uint32_t*>(t.data_ptr<std::int32_t>());
}

const std::int32_t* check_optional_i32_ptr(const c10::optional<at::Tensor>& opt, int device, std::int64_t min_len,
                                           const char* name);

void* resolve_device_accessible_ptr(const at::Tensor& t, int device, const char* name) {
    if (t.is_cuda()) {
        TORCH_CHECK(t.get_device() == device, name, " must be on device ", device, ", got ", t.get_device());
        return t.data_ptr();
    }
    void* dev_ptr = nullptr;
    const cudaError_t err = cudaHostGetDevicePointer(&dev_ptr, t.data_ptr(), 0);
    TORCH_CHECK(err == cudaSuccess && dev_ptr != nullptr, name,
                " must be a CUDA tensor or CUDA pinned/mapped host tensor (cudaHostGetDevicePointer failed: ",
                cudaGetErrorString(err), ")");
    return dev_ptr;
}

const std::int32_t* check_optional_dev_or_pinned_i32_ptr(const c10::optional<at::Tensor>& opt, int device,
                                                         std::int64_t min_len, const char* name) {
    if (!opt.has_value() || !opt->defined()) return nullptr;
    const auto& t = *opt;
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(t.scalar_type() == at::kInt, name, " must have dtype int32");
    TORCH_CHECK(t.numel() >= min_len, name, " has too few elements");
    return static_cast<const std::int32_t*>(resolve_device_accessible_ptr(t, device, name));
}

std::int32_t* check_optional_dev_or_pinned_mutable_i32_ptr(const c10::optional<at::Tensor>& opt, int device,
                                                           std::int64_t min_len, const char* name) {
    if (!opt.has_value() || !opt->defined()) return nullptr;
    const auto& t = *opt;
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(t.scalar_type() == at::kInt, name, " must have dtype int32");
    TORCH_CHECK(t.numel() >= min_len, name, " has too few elements");
    return static_cast<std::int32_t*>(resolve_device_accessible_ptr(t, device, name));
}

const std::uint8_t* check_optional_dev_or_pinned_u8_ptr(const c10::optional<at::Tensor>& opt, int device,
                                                        std::int64_t min_len, const char* name) {
    if (!opt.has_value() || !opt->defined()) return nullptr;
    const auto& t = *opt;
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(t.scalar_type() == at::kByte || t.scalar_type() == at::kBool, name,
                " must have dtype uint8 or bool");
    TORCH_CHECK(t.numel() >= min_len, name, " has too few elements");
    return static_cast<const std::uint8_t*>(resolve_device_accessible_ptr(t, device, name));
}

std::uint8_t* check_optional_dev_or_pinned_mutable_u8_ptr(const c10::optional<at::Tensor>& opt, int device,
                                                          std::int64_t min_len, const char* name) {
    if (!opt.has_value() || !opt->defined()) return nullptr;
    const auto& t = *opt;
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(t.scalar_type() == at::kByte || t.scalar_type() == at::kBool, name,
                " must have dtype uint8 or bool");
    TORCH_CHECK(t.numel() >= min_len, name, " has too few elements");
    return static_cast<std::uint8_t*>(resolve_device_accessible_ptr(t, device, name));
}

const std::uint32_t* check_optional_dev_or_pinned_u32_ptr(const c10::optional<at::Tensor>& opt, int device,
                                                          std::int64_t min_len, const char* name) {
    if (!opt.has_value() || !opt->defined()) return nullptr;
    const auto& t = *opt;
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(t.scalar_type() == at::kInt || t.scalar_type() == at::kUInt32, name,
                " must have dtype int32 or uint32");
    TORCH_CHECK(t.numel() >= min_len, name, " has too few elements");
    return static_cast<const std::uint32_t*>(resolve_device_accessible_ptr(t, device, name));
}

const std::uint64_t* check_optional_dev_or_pinned_u64_ptr(const c10::optional<at::Tensor>& opt, int device,
                                                          std::int64_t min_len, const char* name) {
    if (!opt.has_value() || !opt->defined()) return nullptr;
    const auto& t = *opt;
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(t.scalar_type() == at::kLong || t.scalar_type() == at::kUInt64, name,
                " must have dtype int64 or uint64");
    TORCH_CHECK(t.numel() >= min_len, name, " has too few elements");
    return static_cast<const std::uint64_t*>(resolve_device_accessible_ptr(t, device, name));
}

std::uint64_t* check_optional_dev_or_pinned_mutable_u64_ptr(const c10::optional<at::Tensor>& opt, int device,
                                                            std::int64_t min_len, const char* name) {
    if (!opt.has_value() || !opt->defined()) return nullptr;
    const auto& t = *opt;
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(t.scalar_type() == at::kLong || t.scalar_type() == at::kUInt64, name,
                " must have dtype int64 or uint64");
    TORCH_CHECK(t.numel() >= min_len, name, " has too few elements");
    return static_cast<std::uint64_t*>(resolve_device_accessible_ptr(t, device, name));
}

// -------------------------------------------------------- HX Operator Impls

std::int64_t hx_create_impl(std::int64_t rank, std::int64_t tp, std::int64_t row_capacity, bool use_ipc) {
    TORCH_CHECK(row_capacity > 0, "hx_create: row_capacity must be > 0");
    const auto transport = use_ipc ? sm90::ExchangeTransport::ipc : sm90::ExchangeTransport::peer_pointer;
    auto entry = std::make_shared<sm90::SampleExchange>(
        static_cast<int>(rank), static_cast<int>(tp), static_cast<std::uint32_t>(row_capacity), transport);
    TORCH_CHECK(entry->error().empty(), "hx_create failed: ", entry->error());

    auto& reg = hx_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    const std::int64_t handle = reg.next_handle++;
    reg.entries.emplace(handle, std::move(entry));
    return handle;
}

at::Tensor hx_export_blob_impl(std::int64_t handle) {
    auto entry = get_hx(handle);
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(entry->device()));
    const auto nbytes = static_cast<std::int64_t>(entry->blob_bytes());
    at::Tensor blob = at::empty({nbytes}, at::TensorOptions().dtype(at::kByte).device(at::kCPU));
    const int rc = entry->export_blob(blob.data_ptr<std::uint8_t>());
    TORCH_CHECK(rc == 0, "hx_export_blob failed: ", entry->error());
    return blob;
}

void hx_import_blobs_impl(std::int64_t handle, const at::Tensor& all_blobs) {
    auto entry = get_hx(handle);
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(entry->device()));
    TORCH_CHECK(all_blobs.device().is_cpu(), "hx_import_blobs: all_blobs must be on CPU");
    TORCH_CHECK(all_blobs.scalar_type() == at::kByte, "hx_import_blobs: all_blobs must have dtype uint8");
    const at::Tensor contig = all_blobs.contiguous();
    const auto expected = static_cast<std::int64_t>(entry->tp()) * static_cast<std::int64_t>(entry->blob_bytes());
    TORCH_CHECK(contig.numel() == expected, "hx_import_blobs: expected ", expected, " bytes, got ", contig.numel());
    const int rc = entry->import_blobs(contig.data_ptr<std::uint8_t>());
    TORCH_CHECK(rc == 0, "hx_import_blobs failed: ", entry->error());
}

void hx_prepare_impl(std::int64_t handle) {
    auto entry = get_hx(handle);
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(entry->device()));
    check_cuda(entry->prepare(), "SampleExchange::prepare");
}

void hx_close_impl(std::int64_t handle) {
    std::shared_ptr<sm90::SampleExchange> entry;
    {
        auto& reg = hx_registry();
        std::lock_guard<std::mutex> lock(reg.mu);
        auto it = reg.entries.find(handle);
        if (it == reg.entries.end()) return;
        entry = std::move(it->second);
        reg.entries.erase(it);
    }
    if (entry) {
        c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(entry->device()));
        (void)entry->close_imports();
    }
}

// ------------------------------------------------------ Markov Operator Impls

std::int64_t markov_prepare_impl(std::int64_t tp, bool temperature) {
    int device = -1;
    check_cuda(cudaGetDevice(&device), "cudaGetDevice");
    const auto key = std::make_tuple(device, static_cast<int>(tp), temperature);

    auto& reg = markov_registry();
    {
        std::lock_guard<std::mutex> lock(reg.mu);
        auto it = reg.cache_key_to_handle.find(key);
        if (it != reg.cache_key_to_handle.end()) return it->second;
    }

    auto entry = std::make_shared<MarkovPlanEntry>();
    check_cuda(sm90::prepare_markov(static_cast<int>(tp), &entry->plan, temperature), "prepare_markov");

    std::lock_guard<std::mutex> lock(reg.mu);
    auto it = reg.cache_key_to_handle.find(key);
    if (it != reg.cache_key_to_handle.end()) return it->second;
    const std::int64_t handle = reg.next_handle++;
    reg.cache_key_to_handle.emplace(key, handle);
    reg.entries.emplace(handle, std::move(entry));
    return handle;
}

std::int64_t markov_q_workspace_bytes_impl(std::int64_t capacity) {
    TORCH_CHECK(capacity > 0, "capacity must be > 0");
    return static_cast<std::int64_t>(sm90::markov_q_workspace_bytes(static_cast<std::uint32_t>(capacity)));
}

std::int64_t markov_local_workspace_bytes_impl(std::int64_t capacity) {
    TORCH_CHECK(capacity > 0, "capacity must be > 0");
    return static_cast<std::int64_t>(sm90::markov_local_workspace_bytes(static_cast<std::uint32_t>(capacity)));
}

void markov_draft_step_impl(std::int64_t plan_handle, std::int64_t hx_handle, const at::Tensor& base_logits,
                            const at::Tensor& w1, const at::Tensor& w2, const at::Tensor& anchors,
                            const c10::optional<at::Tensor>& device_req_count,
                            const c10::optional<at::Tensor>& temperatures,
                            const c10::optional<at::Tensor>& draft_temperatures,
                            const c10::optional<at::Tensor>& rng_seed, const c10::optional<at::Tensor>& rng_counter,
                            const c10::optional<at::Tensor>& anchor_positions, bool skip_last_proposal,
                            const at::Tensor& draft_tokens_out, const c10::optional<at::Tensor>& q_stats_out,
                            const c10::optional<at::Tensor>& q_logits_out,
                            const c10::optional<at::Tensor>& q_workspace, std::int64_t active_steps,
                            const c10::optional<at::Tensor>& q_logits_slot_ids,
                            const c10::optional<at::Tensor>& dynamic_banned_tokens,
                            const c10::optional<at::Tensor>& forced_draft_tokens,
                            const c10::optional<at::Tensor>& pinned_draft_out,
                            const c10::optional<at::Tensor>& pinned_draft_ready_seq,
                            const c10::optional<at::Tensor>& draft_step_seq_dev,
                            const c10::optional<at::Tensor>& step0_grammar_bitmask, bool step0_bitmask_is_sharded,
                            const c10::optional<at::Tensor>& step0_grammar_active, std::int64_t grammar_bitmask_steps,
                            const c10::optional<at::Tensor>& pinned_draft_ring_slot_idx_dev,
                            std::int64_t pinned_draft_ring_slots, std::int64_t pinned_draft_ring_max_reqs,
                            std::int64_t pinned_draft_ready_seq_slot_stride,
                            const c10::optional<at::Tensor>& constraint_requests,
                            const c10::optional<at::Tensor>& constraint_forced,
                            const c10::optional<at::Tensor>& top_k,
                            const c10::optional<at::Tensor>& top_p,
                            const c10::optional<at::Tensor>& min_p) {
    auto plan_entry = get_markov_plan(plan_handle);
    const auto& plan = plan_entry->plan;
    const int tp = plan.geometry.tp;
    const int shard_w = sm90::shard_width(tp);

    TORCH_CHECK(base_logits.is_cuda() && base_logits.is_contiguous() && base_logits.scalar_type() == at::kFloat,
                "base_logits must be contiguous CUDA float32");
    TORCH_CHECK(w1.is_cuda() && w1.is_contiguous() && w1.scalar_type() == at::kBFloat16,
                "w1 must be contiguous CUDA bfloat16");
    TORCH_CHECK(w2.is_cuda() && w2.is_contiguous() && w2.scalar_type() == at::kBFloat16,
                "w2 must be contiguous CUDA bfloat16");
    TORCH_CHECK(anchors.is_cuda() && anchors.is_contiguous() && anchors.scalar_type() == at::kInt,
                "anchors must be contiguous CUDA int32");
    TORCH_CHECK(draft_tokens_out.is_cuda() && draft_tokens_out.is_contiguous() &&
                    draft_tokens_out.scalar_type() == at::kInt,
                "draft_tokens_out must be contiguous CUDA int32");

    const int device = base_logits.get_device();
    TORCH_CHECK(device == plan.device, "markov_draft_step device mismatch with prepared plan");
    TORCH_CHECK(w1.get_device() == device && w2.get_device() == device &&
                    anchors.get_device() == device && draft_tokens_out.get_device() == device,
                "markov_draft_step input/output CUDA tensors must be on device ", device);
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const std::int64_t b_cap = anchors.size(0);
    TORCH_CHECK(b_cap > 0 && b_cap <= sm90::kMarkovMaxRequests, "request_capacity out of range: ", b_cap);
    TORCH_CHECK(w1.dim() == 2 && w1.size(0) == sm90::kVocab && w1.size(1) == sm90::kMarkovRank,
                "w1 must have shape [129280, 256]");
    TORCH_CHECK(w2.dim() == 2 && w2.size(0) == shard_w && w2.size(1) == sm90::kMarkovRank,
                "w2 must have shape [W, 256]");
    TORCH_CHECK(draft_tokens_out.dim() == 2 && draft_tokens_out.size(0) >= b_cap &&
                    draft_tokens_out.size(1) >= sm90::kDraftBlock,
                "draft_tokens_out must have shape [>=B_cap, >=5]");

    TORCH_CHECK(active_steps >= 0 && active_steps <= sm90::kDraftBlock,
                "active_steps must be in [0, ", sm90::kDraftBlock, "], got ", active_steps);
    const int eff_steps =
        (active_steps > 0)
            ? static_cast<int>(active_steps)
            : ((!plan.geometry.temperature && skip_last_proposal) ? (sm90::kDraftBlock - 1) : sm90::kDraftBlock);

    int base_req_stride_rows = sm90::kDraftBlock;
    if (base_logits.dim() == 2) {
        TORCH_CHECK(base_logits.size(1) == shard_w, "2D base_logits width mismatch");
        if (base_logits.size(0) >= b_cap * sm90::kDraftBlock) {
            base_req_stride_rows = sm90::kDraftBlock;
        } else {
            TORCH_CHECK(base_logits.size(0) % b_cap == 0,
                        "packed 2D base_logits rows must be divisible by request_capacity");
            base_req_stride_rows = static_cast<int>(base_logits.size(0) / b_cap);
            TORCH_CHECK(base_req_stride_rows >= eff_steps && base_req_stride_rows <= sm90::kDraftBlock,
                        "packed 2D base_logits rows/req (", base_req_stride_rows,
                        ") must be in [", eff_steps, ", ", sm90::kDraftBlock, "]");
        }
    } else if (base_logits.dim() == 3) {
        TORCH_CHECK(base_logits.size(0) >= b_cap && base_logits.size(1) >= eff_steps &&
                        base_logits.size(1) <= sm90::kDraftBlock && base_logits.size(2) == shard_w,
                    "3D base_logits must have shape [>=B_cap, active_steps..5, W]");
        base_req_stride_rows = static_cast<int>(base_logits.size(1));
    } else {
        TORCH_CHECK(false, "base_logits must be 2D or 3D");
    }

    sm90::MarkovParams p{};
    p.base.data = base_logits.data_ptr<float>();
    p.base.row_stride = static_cast<std::size_t>(shard_w);
    p.base.width = shard_w;
    p.w1 = reinterpret_cast<const std::uint16_t*>(w1.data_ptr());
    p.w2 = reinterpret_cast<const std::uint16_t*>(w2.data_ptr());
    p.request_count = resolve_device_count(device_req_count, device, static_cast<std::uint32_t>(b_cap),
                                           "device_req_count");
    p.request_capacity = static_cast<std::uint32_t>(b_cap);
    p.anchors = anchors.data_ptr<std::int32_t>();
    p.draft_tokens.data = draft_tokens_out.data_ptr<std::int32_t>();
    p.draft_tokens.row_stride = static_cast<std::size_t>(draft_tokens_out.size(1));
    p.temperatures = check_optional_f32_ptr(temperatures, device, b_cap, "temperatures");
    p.draft_temperatures = check_optional_f32_ptr(draft_temperatures, device, b_cap, "draft_temperatures");
    p.top_k = check_optional_i32_ptr(top_k, device, b_cap, "top_k");
    p.top_p = check_optional_f32_ptr(top_p, device, b_cap, "top_p");
    p.min_p = check_optional_f32_ptr(min_p, device, b_cap, "min_p");
    p.rng_seeds = check_optional_u64_ptr(rng_seed, device, b_cap, "rng_seed");
    p.rng_counters = check_optional_u64_ptr(rng_counter, device, b_cap, "rng_counter");
    p.anchor_positions = check_optional_u32_ptr(anchor_positions, device, b_cap, "anchor_positions");
    p.skip_last_proposal = skip_last_proposal;
    p.active_steps = static_cast<int>(active_steps);
    p.base_req_stride_rows = base_req_stride_rows;

    if (dynamic_banned_tokens.has_value() && dynamic_banned_tokens->defined()) {
        const auto& db = *dynamic_banned_tokens;
        TORCH_CHECK(db.is_contiguous() && db.scalar_type() == at::kInt && db.dim() == 2 &&
                        db.size(0) >= b_cap && db.size(1) == 4,
                    "dynamic_banned_tokens must be contiguous [>=B_cap, 4] int32");
        p.dynamic_banned_tokens =
            static_cast<const std::int32_t*>(resolve_device_accessible_ptr(db, device, "dynamic_banned_tokens"));
    }
    if (forced_draft_tokens.has_value() && forced_draft_tokens->defined()) {
        const auto& fd = *forced_draft_tokens;
        TORCH_CHECK(fd.is_contiguous() && fd.scalar_type() == at::kInt && fd.dim() == 2 &&
                        fd.size(0) >= b_cap && fd.size(1) == sm90::kDraftBlock,
                    "forced_draft_tokens must be contiguous [>=B_cap, 5] int32");
        p.forced_draft_tokens =
            static_cast<const sm90::TokenId*>(resolve_device_accessible_ptr(fd, device, "forced_draft_tokens"));
    }
    TORCH_CHECK(grammar_bitmask_steps >= 1 && grammar_bitmask_steps <= sm90::kDraftBlock,
                "grammar_bitmask_steps must be in [1, ", sm90::kDraftBlock, "], got ", grammar_bitmask_steps);
    p.grammar_bitmask_steps = static_cast<std::uint32_t>(grammar_bitmask_steps);
    p.step0_bitmask_is_sharded = step0_bitmask_is_sharded;
    const std::int64_t total_vocab = static_cast<std::int64_t>(shard_w) * tp;
    const std::int64_t min_bm_words =
        step0_bitmask_is_sharded ? ((shard_w + 31) / 32) : ((total_vocab + 31) / 32);
    if (step0_grammar_bitmask.has_value() && step0_grammar_bitmask->defined()) {
        const auto& gm = *step0_grammar_bitmask;
        TORCH_CHECK(gm.is_contiguous() && (gm.scalar_type() == at::kInt || gm.scalar_type() == at::kUInt32),
                    "step0_grammar_bitmask must be contiguous int32 or uint32");
        std::int64_t bm_req_cap = 0;
        std::int64_t bm_stride = 0;
        if (gm.dim() == 2) {
            TORCH_CHECK(gm.size(0) >= b_cap * grammar_bitmask_steps && gm.size(1) >= min_bm_words,
                        "2D step0_grammar_bitmask must have shape [>=", b_cap * grammar_bitmask_steps,
                        ", >=", min_bm_words, "]");
            bm_req_cap = gm.size(0) / grammar_bitmask_steps;
            bm_stride = gm.size(1);
        } else if (gm.dim() == 3) {
            TORCH_CHECK(gm.size(0) >= b_cap && gm.size(1) == grammar_bitmask_steps && gm.size(2) >= min_bm_words,
                        "3D step0_grammar_bitmask must have shape [>=", b_cap, ", ", grammar_bitmask_steps,
                        ", >=", min_bm_words, "]");
            bm_req_cap = gm.size(0);
            bm_stride = gm.size(2);
        } else {
            TORCH_CHECK(false, "step0_grammar_bitmask must be 2D or 3D");
        }
        p.step0_grammar_bitmask =
            static_cast<const std::uint32_t*>(resolve_device_accessible_ptr(gm, device, "step0_grammar_bitmask"));
        p.step0_bitmask_stride = static_cast<std::uint32_t>(bm_stride);
        p.step0_grammar_capacity = static_cast<std::uint32_t>(bm_req_cap);
    }
    if (step0_grammar_active.has_value() && step0_grammar_active->defined()) {
        p.step0_grammar_active = check_optional_dev_or_pinned_u8_ptr(
            step0_grammar_active, device, b_cap * grammar_bitmask_steps, "step0_grammar_active");
        const auto act_req_cap = static_cast<std::uint32_t>(step0_grammar_active->numel() / grammar_bitmask_steps);
        p.step0_grammar_capacity =
            (p.step0_grammar_capacity == 0u) ? act_req_cap : std::min(p.step0_grammar_capacity, act_req_cap);
    }

    if (constraint_requests.has_value() && constraint_requests->defined()) {
        const auto& cr = *constraint_requests;
        TORCH_CHECK(cr.is_contiguous() && cr.scalar_type() == at::kLong,
                    "markov_draft_step: constraint_requests must be contiguous int64");
        TORCH_CHECK(cr.dim() == 2 && cr.size(0) >= b_cap && cr.size(1) == sm90::kMarkovConstraintReqStride,
                    "markov_draft_step: constraint_requests must have shape [>=", b_cap, ", ",
                    sm90::kMarkovConstraintReqStride, "]");
        p.constraint_requests =
            static_cast<const std::int64_t*>(resolve_device_accessible_ptr(cr, device, "constraint_requests"));
    }
    if (constraint_forced.has_value() && constraint_forced->defined()) {
        const auto& cf = *constraint_forced;
        TORCH_CHECK(cf.is_contiguous() && cf.scalar_type() == at::kLong,
                    "markov_draft_step: constraint_forced must be contiguous int64");
        TORCH_CHECK(cf.dim() == 1 && cf.size(0) >= b_cap,
                    "markov_draft_step: constraint_forced must have shape [>=", b_cap, "]");
        p.constraint_forced =
            static_cast<const std::int64_t*>(resolve_device_accessible_ptr(cf, device, "constraint_forced"));
    }

    TORCH_CHECK(pinned_draft_ring_slots >= 1,
                "pinned_draft_ring_slots must be >= 1, got ", pinned_draft_ring_slots);
    TORCH_CHECK(pinned_draft_ring_max_reqs >= 0,
                "pinned_draft_ring_max_reqs must be >= 0, got ", pinned_draft_ring_max_reqs);
    TORCH_CHECK(pinned_draft_ready_seq_slot_stride >= 1,
                "pinned_draft_ready_seq_slot_stride must be >= 1, got ", pinned_draft_ready_seq_slot_stride);
    std::int64_t eff_ring_max_reqs = (pinned_draft_ring_max_reqs > 0) ? pinned_draft_ring_max_reqs : b_cap;
    if (pinned_draft_out.has_value() && pinned_draft_out->defined()) {
        const auto& po = *pinned_draft_out;
        TORCH_CHECK(po.is_contiguous() && po.scalar_type() == at::kInt,
                    "pinned_draft_out must be contiguous int32");
        if (po.dim() == 3) {
            if (pinned_draft_ring_max_reqs == 0) {
                eff_ring_max_reqs = po.size(1);
            }
            TORCH_CHECK(po.size(0) >= pinned_draft_ring_slots && po.size(1) == eff_ring_max_reqs &&
                            eff_ring_max_reqs >= b_cap && po.size(2) == sm90::kDraftBlock,
                        "3D pinned_draft_out must have shape [>=", pinned_draft_ring_slots, ", ",
                        eff_ring_max_reqs, " (>=B_cap), 5]");
        } else if (po.dim() == 2) {
            TORCH_CHECK(eff_ring_max_reqs >= b_cap &&
                            po.size(0) >= pinned_draft_ring_slots * eff_ring_max_reqs &&
                            po.size(1) == sm90::kDraftBlock,
                        "2D pinned_draft_out must have shape [>=", pinned_draft_ring_slots * eff_ring_max_reqs,
                        ", 5]");
        } else {
            TORCH_CHECK(false, "pinned_draft_out must be 2D or 3D contiguous int32");
        }
        p.pinned_draft_out =
            static_cast<sm90::TokenId*>(resolve_device_accessible_ptr(po, device, "pinned_draft_out"));
    } else if (pinned_draft_ring_max_reqs > 0) {
        TORCH_CHECK(eff_ring_max_reqs >= b_cap,
                    "pinned_draft_ring_max_reqs (", eff_ring_max_reqs, ") must be >= B_cap (", b_cap, ")");
    }
    const std::int64_t min_ready_seq_len =
        (pinned_draft_ring_slots - 1) * pinned_draft_ready_seq_slot_stride + 1;
    p.pinned_draft_ready_seq = check_optional_dev_or_pinned_mutable_u64_ptr(
        pinned_draft_ready_seq, device, min_ready_seq_len, "pinned_draft_ready_seq");
    p.draft_step_seq_dev =
        check_optional_dev_or_pinned_u64_ptr(draft_step_seq_dev, device, 1, "draft_step_seq_dev");
    p.pinned_draft_ring_slot_idx_dev = check_optional_dev_or_pinned_u32_ptr(
        pinned_draft_ring_slot_idx_dev, device, 1, "pinned_draft_ring_slot_idx_dev");
    p.pinned_draft_ring_slots = static_cast<std::uint32_t>(pinned_draft_ring_slots);
    p.pinned_draft_ring_max_reqs = static_cast<std::uint32_t>(eff_ring_max_reqs);
    p.pinned_draft_ready_seq_slot_stride = static_cast<std::size_t>(pinned_draft_ready_seq_slot_stride);
    if (p.pinned_draft_out != nullptr || p.pinned_draft_ready_seq != nullptr) {
        TORCH_CHECK(pinned_draft_ring_slots == 1 || p.pinned_draft_ring_slot_idx_dev != nullptr,
                    "pinned_draft_ring_slot_idx_dev is required when pinned_draft_ring_slots > 1");
        TORCH_CHECK(p.pinned_draft_ready_seq == nullptr || p.draft_step_seq_dev != nullptr,
                    "draft_step_seq_dev is required when pinned_draft_ready_seq is provided");
    }

    if (q_stats_out.has_value()) {
        const auto& qs = *q_stats_out;
        TORCH_CHECK(qs.is_cuda() && qs.get_device() == device && qs.is_contiguous() && qs.scalar_type() == at::kFloat,
                    "q_stats_out must be contiguous CUDA float32 on device ", device);
        TORCH_CHECK(qs.numel() >= b_cap * sm90::kDraftBlock * 3, "q_stats_out too small");
        p.q_stats = qs.data_ptr<float>();
    }
    const std::int32_t* q_slot_ids_ptr = nullptr;
    if (q_logits_slot_ids.has_value()) {
        const auto& qsids = *q_logits_slot_ids;
        TORCH_CHECK(qsids.is_cuda() && qsids.get_device() == device && qsids.is_contiguous() &&
                        qsids.scalar_type() == at::kInt,
                    "q_logits_slot_ids must be contiguous CUDA int32 on device ", device);
        TORCH_CHECK(qsids.numel() >= b_cap, "q_logits_slot_ids has too few elements");
        q_slot_ids_ptr = qsids.data_ptr<std::int32_t>();
    }
    if (q_logits_out.has_value()) {
        const auto& ql = *q_logits_out;
        TORCH_CHECK(ql.is_cuda() && ql.get_device() == device && ql.is_contiguous() && ql.scalar_type() == at::kFloat,
                    "q_logits_out must be contiguous CUDA float32 on device ", device);
        if (q_slot_ids_ptr != nullptr) {
            TORCH_CHECK(ql.dim() == 3 && ql.size(0) > 0 && ql.size(1) == sm90::kDraftBlock && ql.size(2) == shard_w,
                        "slab q_logits_out must have shape [max_seqs, 5, W]");
            p.q_logits_slab_capacity = static_cast<std::uint32_t>(ql.size(0));
        } else {
            TORCH_CHECK(ql.numel() >= b_cap * sm90::kDraftBlock * shard_w, "q_logits_out too small");
            p.q_logits_slab_capacity = static_cast<std::uint32_t>(b_cap);
        }
        // A contiguous view may start partway through a vector store.
        TORCH_CHECK(reinterpret_cast<std::uintptr_t>(ql.data_ptr<float>()) % 16 == 0,
                    "q_logits_out must be 16-byte aligned");
        p.q_logits = ql.data_ptr<float>();
        p.write_q_logits = true;
        p.q_logits_stride = static_cast<std::size_t>(shard_w);
    }

    if (plan.geometry.temperature) {
        const std::size_t needed = sm90::markov_q_workspace_bytes(p.request_capacity);
        if (q_workspace.has_value()) {
            const auto& qw = *q_workspace;
            TORCH_CHECK(qw.is_cuda() && qw.get_device() == device && qw.is_contiguous(),
                        "q_workspace must be contiguous CUDA tensor on device ", device);
            TORCH_CHECK(static_cast<std::size_t>(qw.nbytes()) >= needed, "q_workspace too small");
            p.q_workspace = qw.data_ptr();
            p.q_workspace_bytes = static_cast<std::size_t>(qw.nbytes());
        } else {
            std::lock_guard<std::mutex> lock(plan_entry->ws_mu);
            plan_entry->q_ws.ensure(device, needed, false);
            p.q_workspace = plan_entry->q_ws.ptr;
            p.q_workspace_bytes = plan_entry->q_ws.bytes;
        }
    }

    const bool local_mode = (hx_handle < 0);
    if (local_mode) {
        p.base.vocab_begin = 0;
        std::lock_guard<std::mutex> lock(plan_entry->ws_mu);
        const std::uint32_t ws_cap = std::max(p.request_capacity, plan_entry->local_ws_capacity);
        const std::size_t ws_bytes = sm90::markov_local_workspace_bytes(ws_cap);
        if (plan_entry->local_ws.ptr == nullptr || ws_bytes > plan_entry->local_ws.bytes) {
            plan_entry->local_ws.ensure(device, ws_bytes, true);
            plan_entry->local_ws_capacity = ws_cap;
        }
        p.exchange = sm90::bind_markov_local_workspace(plan, plan_entry->local_ws.ptr, plan_entry->local_ws_capacity);
        if (plan.geometry.temperature) {
            if (q_slot_ids_ptr != nullptr) {
                check_cuda(sm90::markov_sample_ex(plan, p, q_slot_ids_ptr, true, true, stream), "markov_sample_ex");
            } else {
                check_cuda(sm90::markov_sample_local(plan, p, true, stream), "markov_sample_local");
            }
        } else {
            check_cuda(sm90::markov_greedy_local(plan, p, true, stream), "markov_greedy_local");
        }
    } else {
        auto hx = get_hx(hx_handle);
        TORCH_CHECK(hx->ready(), "hx_handle is not ready; call hx_import_blobs and hx_prepare first");
        TORCH_CHECK(hx->tp() == tp, "hx_handle tp (", hx->tp(), ") != markov plan tp (", tp, ")");
        sm90::HeadExchangeView hx_view{};
        hx->bind(&hx_view);
        p.base.vocab_begin = hx_view.rank * shard_w;
        p.exchange = {hx_view, plan.geometry};
        if (plan.geometry.temperature) {
            if (q_slot_ids_ptr != nullptr) {
                check_cuda(sm90::markov_sample_ex(plan, p, q_slot_ids_ptr, false, true, stream), "markov_sample_ex");
            } else {
                check_cuda(sm90::markov_sample(plan, p, true, stream), "markov_sample");
            }
        } else {
            check_cuda(sm90::markov_greedy(plan, p, true, stream), "markov_greedy");
        }
    }
}

void publish_draft_ready_impl(const at::Tensor& draft_tokens,
                              const c10::optional<at::Tensor>& req_count,
                              const c10::optional<at::Tensor>& pinned_draft_out,
                              const c10::optional<at::Tensor>& pinned_draft_ready_seq,
                              const c10::optional<at::Tensor>& draft_step_seq_dev) {
    TORCH_CHECK(draft_tokens.is_cuda() && draft_tokens.is_contiguous() && draft_tokens.scalar_type() == at::kInt,
                "publish_draft_ready: draft_tokens must be contiguous CUDA int32");
    TORCH_CHECK(draft_tokens.dim() == 1 || draft_tokens.dim() == 2,
                "publish_draft_ready: draft_tokens must be 1D [B_cap] or 2D [B_cap, W]");
    const std::int64_t b_cap = draft_tokens.size(0);
    const std::int64_t width = (draft_tokens.dim() == 2) ? draft_tokens.size(1) : 1;
    TORCH_CHECK(b_cap > 0 && width > 0, "publish_draft_ready: draft_tokens must be non-empty");

    const int device = draft_tokens.get_device();
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const std::uint32_t* d_req_count =
        resolve_device_count(req_count, device, static_cast<std::uint32_t>(b_cap), "req_count");

    sm90::TokenId* pinned_out_ptr = nullptr;
    if (pinned_draft_out.has_value() && pinned_draft_out->defined()) {
        const auto& po = *pinned_draft_out;
        TORCH_CHECK(po.is_contiguous() && po.scalar_type() == at::kInt,
                    "publish_draft_ready: pinned_draft_out must be contiguous int32");
        if (po.dim() == 2) {
            TORCH_CHECK(po.size(0) >= b_cap && po.size(1) == width,
                        "publish_draft_ready: pinned_draft_out shape mismatch");
        } else {
            TORCH_CHECK(po.numel() >= b_cap * width, "publish_draft_ready: pinned_draft_out too small");
        }
        pinned_out_ptr = static_cast<sm90::TokenId*>(resolve_device_accessible_ptr(po, device, "pinned_draft_out"));
    }
    std::uint64_t* ready_seq_ptr =
        check_optional_dev_or_pinned_mutable_u64_ptr(pinned_draft_ready_seq, device, 1, "pinned_draft_ready_seq");
    const std::uint64_t* step_seq_ptr =
        check_optional_dev_or_pinned_u64_ptr(draft_step_seq_dev, device, 1, "draft_step_seq_dev");

    check_cuda(
        sm90::publish_draft_ready(draft_tokens.data_ptr<std::int32_t>(), d_req_count,
                                  static_cast<std::uint32_t>(b_cap), static_cast<int>(width),
                                  pinned_out_ptr, ready_seq_ptr, step_seq_ptr, true, stream),
        "publish_draft_ready");
}

void publish_draft_ready_ring_impl(const at::Tensor& draft_tokens,
                                   const c10::optional<at::Tensor>& req_count,
                                   const at::Tensor& pinned_draft_ring, std::int64_t ring_max_reqs,
                                   const at::Tensor& pinned_ready_seq_ring, std::int64_t ready_seq_slot_stride,
                                   const at::Tensor& ring_slot_idx_dev, std::int64_t num_slots,
                                   const at::Tensor& draft_step_seq_dev, bool pdl) {
    TORCH_CHECK(draft_tokens.is_cuda() && draft_tokens.is_contiguous() && draft_tokens.scalar_type() == at::kInt,
                "publish_draft_ready_ring: draft_tokens must be contiguous CUDA int32");
    TORCH_CHECK(draft_tokens.dim() == 1 || draft_tokens.dim() == 2,
                "publish_draft_ready_ring: draft_tokens must be 1D [B_cap] or 2D [B_cap, W]");
    const std::int64_t b_cap = draft_tokens.size(0);
    const std::int64_t width = (draft_tokens.dim() == 2) ? draft_tokens.size(1) : 1;
    TORCH_CHECK(b_cap > 0 && width > 0, "publish_draft_ready_ring: draft_tokens must be non-empty");
    TORCH_CHECK(num_slots >= 1, "publish_draft_ready_ring: num_slots must be >= 1, got ", num_slots);
    TORCH_CHECK(ring_max_reqs >= 0, "publish_draft_ready_ring: ring_max_reqs must be >= 0, got ", ring_max_reqs);
    TORCH_CHECK(ready_seq_slot_stride >= 1,
                "publish_draft_ready_ring: ready_seq_slot_stride must be >= 1, got ", ready_seq_slot_stride);

    const int device = draft_tokens.get_device();
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const std::uint32_t* d_req_count =
        resolve_device_count(req_count, device, static_cast<std::uint32_t>(b_cap), "req_count");

    TORCH_CHECK(pinned_draft_ring.is_contiguous() && pinned_draft_ring.scalar_type() == at::kInt,
                "publish_draft_ready_ring: pinned_draft_ring must be contiguous int32");
    std::int64_t eff_ring_max_reqs = (ring_max_reqs > 0) ? ring_max_reqs : b_cap;
    if (pinned_draft_ring.dim() == 3) {
        if (ring_max_reqs == 0) {
            eff_ring_max_reqs = pinned_draft_ring.size(1);
        }
        TORCH_CHECK(pinned_draft_ring.size(0) >= num_slots && pinned_draft_ring.size(1) == eff_ring_max_reqs &&
                        eff_ring_max_reqs >= b_cap && pinned_draft_ring.size(2) == width,
                    "publish_draft_ready_ring: 3D pinned_draft_ring shape mismatch");
    } else if (pinned_draft_ring.dim() == 2) {
        if (width == 1) {
            if (ring_max_reqs == 0 && pinned_draft_ring.size(0) >= num_slots && pinned_draft_ring.size(1) >= b_cap) {
                eff_ring_max_reqs = pinned_draft_ring.size(1);
            }
            TORCH_CHECK(eff_ring_max_reqs >= b_cap &&
                            pinned_draft_ring.numel() >= num_slots * eff_ring_max_reqs,
                        "publish_draft_ready_ring: 2D pinned_draft_ring too small");
        } else {
            TORCH_CHECK(eff_ring_max_reqs >= b_cap && pinned_draft_ring.size(1) == width &&
                            pinned_draft_ring.size(0) >= num_slots * eff_ring_max_reqs,
                        "publish_draft_ready_ring: 2D pinned_draft_ring shape mismatch");
        }
    } else if (pinned_draft_ring.dim() == 1) {
        TORCH_CHECK(eff_ring_max_reqs >= b_cap &&
                        pinned_draft_ring.numel() >= num_slots * eff_ring_max_reqs * width,
                    "publish_draft_ready_ring: 1D pinned_draft_ring too small");
    } else {
        TORCH_CHECK(false, "publish_draft_ready_ring: pinned_draft_ring must be 1D, 2D, or 3D");
    }
    auto* pinned_ring_ptr = static_cast<sm90::TokenId*>(
        resolve_device_accessible_ptr(pinned_draft_ring, device, "pinned_draft_ring"));

    const std::int64_t min_ready_seq_len = (num_slots - 1) * ready_seq_slot_stride + 1;
    TORCH_CHECK(pinned_ready_seq_ring.is_contiguous() &&
                    (pinned_ready_seq_ring.scalar_type() == at::kLong ||
                     pinned_ready_seq_ring.scalar_type() == at::kUInt64) &&
                    pinned_ready_seq_ring.numel() >= min_ready_seq_len,
                "publish_draft_ready_ring: pinned_ready_seq_ring must be contiguous int64/uint64 with >=",
                min_ready_seq_len, " elements");
    auto* ready_seq_ring_ptr = static_cast<std::uint64_t*>(
        resolve_device_accessible_ptr(pinned_ready_seq_ring, device, "pinned_ready_seq_ring"));

    TORCH_CHECK(ring_slot_idx_dev.is_contiguous() &&
                    (ring_slot_idx_dev.scalar_type() == at::kInt ||
                     ring_slot_idx_dev.scalar_type() == at::kUInt32) &&
                    ring_slot_idx_dev.numel() >= 1,
                "publish_draft_ready_ring: ring_slot_idx_dev must be contiguous int32/uint32 with >=1 element");
    const auto* slot_idx_ptr = static_cast<const std::uint32_t*>(
        resolve_device_accessible_ptr(ring_slot_idx_dev, device, "ring_slot_idx_dev"));

    TORCH_CHECK(draft_step_seq_dev.is_contiguous() &&
                    (draft_step_seq_dev.scalar_type() == at::kLong ||
                     draft_step_seq_dev.scalar_type() == at::kUInt64) &&
                    draft_step_seq_dev.numel() >= 1,
                "publish_draft_ready_ring: draft_step_seq_dev must be contiguous int64/uint64 with >=1 element");
    const auto* step_seq_ptr = static_cast<const std::uint64_t*>(
        resolve_device_accessible_ptr(draft_step_seq_dev, device, "draft_step_seq_dev"));

    check_cuda(
        sm90::publish_draft_ready_ring(
            draft_tokens.data_ptr<std::int32_t>(), d_req_count, static_cast<std::uint32_t>(b_cap),
            static_cast<int>(width), pinned_ring_ptr, static_cast<std::uint32_t>(eff_ring_max_reqs),
            ready_seq_ring_ptr, static_cast<std::size_t>(ready_seq_slot_stride), slot_idx_ptr,
            static_cast<std::uint32_t>(num_slots), step_seq_ptr, pdl, stream),
        "publish_draft_ready_ring");
}

// ------------------------------------------------------ Verify Operator Impl

void verify_accept_step_impl(std::int64_t hx_handle, std::int64_t tp, const at::Tensor& target_logits,
                             const at::Tensor& query_spans, const at::Tensor& draft_tokens,
                             const c10::optional<at::Tensor>& device_req_count,
                             const c10::optional<at::Tensor>& temperatures,
                             const c10::optional<at::Tensor>& draft_temperatures,
                             const c10::optional<at::Tensor>& rng_seed, const c10::optional<at::Tensor>& rng_counter,
                             const c10::optional<at::Tensor>& q_stats, const c10::optional<at::Tensor>& q_logits,
                             const at::Tensor& accepted_counts_out, const at::Tensor& next_tokens_out) {
    TORCH_CHECK(tp == 1 || tp == 2 || tp == 4 || tp == 8, "verify_accept_step: unsupported tp ", tp);
    TORCH_CHECK(target_logits.is_cuda() && target_logits.is_contiguous() && target_logits.scalar_type() == at::kFloat,
                "target_logits must be contiguous CUDA float32");
    TORCH_CHECK(query_spans.is_cuda() && query_spans.is_contiguous() && query_spans.scalar_type() == at::kInt,
                "query_spans must be contiguous CUDA int32");
    TORCH_CHECK(draft_tokens.is_cuda() && draft_tokens.is_contiguous() && draft_tokens.scalar_type() == at::kInt,
                "draft_tokens must be contiguous CUDA int32");
    TORCH_CHECK(accepted_counts_out.is_cuda() && accepted_counts_out.is_contiguous() &&
                    accepted_counts_out.scalar_type() == at::kInt,
                "accepted_counts_out must be contiguous CUDA int32");
    TORCH_CHECK(next_tokens_out.is_cuda() && next_tokens_out.is_contiguous() &&
                    next_tokens_out.scalar_type() == at::kInt,
                "next_tokens_out must be contiguous CUDA int32");

    TORCH_CHECK(target_logits.dim() == 2, "target_logits must be 2D [T_cap, W]");
    TORCH_CHECK(query_spans.dim() == 2 && query_spans.size(1) == 3, "query_spans must be [B_cap, 3]");
    TORCH_CHECK(draft_tokens.dim() == 2, "draft_tokens must be [B_cap, max_spec]");

    const int device = target_logits.get_device();
    TORCH_CHECK(query_spans.get_device() == device && draft_tokens.get_device() == device &&
                    accepted_counts_out.get_device() == device && next_tokens_out.get_device() == device,
                "verify_accept_step CUDA tensors must be on device ", device);
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const std::int64_t t_cap = target_logits.size(0);
    const std::int64_t width = target_logits.size(1);
    const std::int64_t b_cap = query_spans.size(0);
    const std::int64_t max_spec = draft_tokens.size(1);

    TORCH_CHECK(t_cap > 0 && b_cap > 0, "target_logits and query_spans must be non-empty");
    TORCH_CHECK(width == sm90::shard_width(static_cast<int>(tp)),
                "target_logits width (", width, ") != shard_width(", tp, ")");
    TORCH_CHECK(draft_tokens.size(0) >= b_cap, "draft_tokens batch size < B_cap");
    TORCH_CHECK(accepted_counts_out.numel() >= b_cap && next_tokens_out.numel() >= b_cap,
                "verify output tensors too small");

    sm90::HeadExchangeView hx_view{};
    int vocab_begin = 0;
    if (tp > 1) {
        TORCH_CHECK(hx_handle >= 0, "verify_accept_step requires valid hx_handle for tp > 1");
        auto hx = get_hx(hx_handle);
        TORCH_CHECK(hx->ready(), "hx_handle is not ready");
        TORCH_CHECK(hx->tp() == tp, "hx_handle tp mismatch");
        hx->bind(&hx_view);
        vocab_begin = hx_view.rank * static_cast<int>(width);
    } else if (hx_handle >= 0) {
        auto hx = get_hx(hx_handle);
        TORCH_CHECK(hx->ready(), "hx_handle is not ready");
        hx->bind(&hx_view);
        vocab_begin = hx_view.rank * static_cast<int>(width);
    }

    const std::uint32_t* d_req_count =
        resolve_device_count(device_req_count, device, static_cast<std::uint32_t>(b_cap), "device_req_count");
    const auto* spans_ptr = reinterpret_cast<const ctx::QuerySpan*>(query_spans.data_ptr<std::int32_t>());

    // Fast path: pure greedy verify via clustered verify_greedy when temperatures is not supplied.
    if (!temperatures.has_value()) {
        const std::size_t ws_bytes =
            sm90::verify_workspace_bytes(static_cast<std::uint32_t>(t_cap), static_cast<std::uint32_t>(b_cap));
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        const bool is_capturing =
            (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess && cap_status != cudaStreamCaptureStatusNone);
        at::Tensor ws_cap_owner, rr_cap_owner, rc_cap_owner;
        void* verify_ws_ptr = nullptr;
        std::uint32_t* d_row_count = nullptr;
        std::uint32_t* d_row_requests = nullptr;
        if (is_capturing) {
            const auto dev_opts = target_logits.options();
            ws_cap_owner = at::zeros({static_cast<std::int64_t>(ws_bytes)}, dev_opts.dtype(at::kByte));
            rr_cap_owner = at::empty({t_cap}, dev_opts.dtype(at::kInt));
            rc_cap_owner = at::empty({1}, dev_opts.dtype(at::kInt));
            verify_ws_ptr = ws_cap_owner.data_ptr();
            d_row_requests = reinterpret_cast<std::uint32_t*>(rr_cap_owner.data_ptr<std::int32_t>());
            d_row_count = reinterpret_cast<std::uint32_t*>(rc_cap_owner.data_ptr<std::int32_t>());
        } else {
            auto& scratch = verify_scratch_for(device, stream);
            std::lock_guard<std::mutex> lock(scratch.mu);
            auto& verify_ws = scratch.verify_ws_by_shape[{
                static_cast<std::uint32_t>(t_cap), static_cast<std::uint32_t>(b_cap)}];
            verify_ws.ensure(device, ws_bytes, true);
            scratch.row_requests.ensure(device, static_cast<std::size_t>(t_cap) * sizeof(std::uint32_t), false);
            scratch.row_count.ensure(device, sizeof(std::uint32_t), false);
            verify_ws_ptr = verify_ws.ptr;
            d_row_count = static_cast<std::uint32_t*>(scratch.row_count.ptr);
            d_row_requests = static_cast<std::uint32_t*>(scratch.row_requests.ptr);
        }

        check_cuda(sm90::build_verify_row_map(spans_ptr, d_req_count, static_cast<std::uint32_t>(b_cap),
                                              static_cast<std::uint32_t>(t_cap), static_cast<std::size_t>(max_spec),
                                              d_row_count, d_row_requests, stream),
                   "build_verify_row_map");

        sm90::VerifyParams vp{};
        vp.logits.data = target_logits.data_ptr<float>();
        vp.logits.row_stride = static_cast<std::size_t>(width);
        vp.logits.vocab_begin = vocab_begin;
        vp.logits.width = static_cast<std::int32_t>(width);
        vp.row_count = d_row_count;
        vp.row_capacity = static_cast<std::uint32_t>(t_cap);
        vp.request_capacity = static_cast<std::uint32_t>(b_cap);
        vp.query_spans = spans_ptr;
        vp.row_requests = d_row_requests;
        vp.draft_tokens.data = draft_tokens.data_ptr<std::int32_t>();
        vp.draft_tokens.row_stride = static_cast<std::size_t>(max_spec);
        vp.rng_counters = check_optional_mutable_u64_ptr(rng_counter, device, b_cap, "rng_counter");
        vp.accepted_counts = reinterpret_cast<std::uint32_t*>(accepted_counts_out.data_ptr<std::int32_t>());
        vp.sampled_tokens = next_tokens_out.data_ptr<std::int32_t>();
        vp.workspace = verify_ws_ptr;
        vp.tp = static_cast<int>(tp);
        vp.exchange = hx_view;

        const int cluster_ctas = select_row_cluster_ctas(static_cast<std::uint32_t>(t_cap));
        check_cuda(sm90::verify_greedy(vp, cluster_ctas, true, stream), "verify_greedy");
        return;
    }

    // Unified stochastic + greedy speculative verify.
    sm90::VerifyStochasticParams sp{};
    sp.logits.data = target_logits.data_ptr<float>();
    sp.logits.row_stride = static_cast<std::size_t>(width);
    sp.logits.vocab_begin = vocab_begin;
    sp.logits.width = static_cast<std::int32_t>(width);
    sp.request_count = d_req_count;
    sp.request_capacity = static_cast<std::uint32_t>(b_cap);
    sp.row_capacity = static_cast<std::uint32_t>(t_cap);
    sp.query_spans = spans_ptr;
    sp.draft_tokens.data = draft_tokens.data_ptr<std::int32_t>();
    sp.draft_tokens.row_stride = static_cast<std::size_t>(max_spec);
    sp.temperatures = check_optional_f32_ptr(temperatures, device, b_cap, "temperatures");
    sp.draft_temperatures = check_optional_f32_ptr(draft_temperatures, device, b_cap, "draft_temperatures");
    sp.rng_seeds = check_optional_u64_ptr(rng_seed, device, b_cap, "rng_seed");
    sp.rng_counters = check_optional_mutable_u64_ptr(rng_counter, device, b_cap, "rng_counter");

    if (q_stats.has_value()) {
        const auto& qs = *q_stats;
        TORCH_CHECK(qs.is_cuda() && qs.get_device() == device && qs.is_contiguous() && qs.scalar_type() == at::kFloat,
                    "q_stats must be contiguous CUDA float32 on device ", device);
        TORCH_CHECK((qs.dim() == 2 || qs.dim() == 3) && qs.size(-1) == 3,
                    "q_stats must have shape [B, steps, 3] or [rows, 3]");
        if (qs.dim() == 3) {
            TORCH_CHECK(qs.size(0) >= b_cap && qs.size(1) > 0,
                        "q_stats 3D must have shape [>=B_cap, steps>0, 3]");
            sp.q_stats_req_stride_steps = static_cast<std::size_t>(qs.size(1));
        } else if (b_cap == 1) {
            TORCH_CHECK(qs.size(0) > 0, "q_stats 2D must have at least 1 row");
            sp.q_stats_req_stride_steps = static_cast<std::size_t>(qs.size(0));
        } else {
            TORCH_CHECK(qs.size(0) >= b_cap * max_spec,
                        "q_stats 2D rows (", qs.size(0), ") < B_cap * max_spec (", b_cap * max_spec, ")");
            sp.q_stats_req_stride_steps = static_cast<std::size_t>(max_spec);
        }
        sp.q_stats = qs.data_ptr<float>();
    }
    if (q_logits.has_value()) {
        const auto& ql = *q_logits;
        TORCH_CHECK(ql.is_cuda() && ql.get_device() == device && ql.is_contiguous() && ql.scalar_type() == at::kFloat,
                    "q_logits must be contiguous CUDA float32 on device ", device);
        TORCH_CHECK((reinterpret_cast<std::uintptr_t>(ql.data_ptr<float>()) & 15u) == 0u,
                    "q_logits data pointer must be 16-byte aligned");
        TORCH_CHECK((ql.dim() == 2 || ql.dim() == 3) && ql.size(-1) == width,
                    "q_logits must have shape [B, steps, W] or [rows, W] with W=", width);
        if (ql.dim() == 3) {
            TORCH_CHECK(ql.size(0) >= b_cap && ql.size(1) > 0,
                        "q_logits 3D must have shape [>=B_cap, steps>0, W]");
            sp.q_logits_req_stride_steps = static_cast<std::size_t>(ql.size(1));
        } else if (b_cap == 1) {
            TORCH_CHECK(ql.size(0) > 0, "q_logits 2D must have at least 1 row");
            sp.q_logits_req_stride_steps = static_cast<std::size_t>(ql.size(0));
        } else {
            TORCH_CHECK(ql.size(0) >= b_cap * max_spec,
                        "q_logits 2D rows (", ql.size(0), ") < B_cap * max_spec (", b_cap * max_spec, ")");
            sp.q_logits_req_stride_steps = static_cast<std::size_t>(max_spec);
        }
        sp.q_logits = ql.data_ptr<float>();
        sp.q_logits_row_stride = static_cast<std::size_t>(width);
    }
    sp.accepted_counts = reinterpret_cast<std::uint32_t*>(accepted_counts_out.data_ptr<std::int32_t>());
    sp.sampled_tokens = next_tokens_out.data_ptr<std::int32_t>();
    sp.tp = static_cast<int>(tp);
    sp.exchange = hx_view;

    check_cuda(sm90::verify_stochastic(sp, true, stream), "verify_stochastic");
}

// --------------------------------------------------- Sample Decode Operator Impl

void sample_decode_step_impl(std::int64_t hx_handle, std::int64_t tp, const at::Tensor& logits,
                             const c10::optional<at::Tensor>& device_row_count,
                             const c10::optional<at::Tensor>& temperatures,
                             const c10::optional<at::Tensor>& rng_seed, const c10::optional<at::Tensor>& rng_counter,
                             const c10::optional<at::Tensor>& positions, const at::Tensor& tokens_out) {
    TORCH_CHECK(tp == 1 || tp == 2 || tp == 4 || tp == 8, "sample_decode_step: unsupported tp ", tp);
    TORCH_CHECK(logits.is_cuda() && logits.is_contiguous() && logits.scalar_type() == at::kFloat,
                "logits must be contiguous CUDA float32");
    TORCH_CHECK(logits.dim() == 2, "logits must be 2D [row_cap, W]");
    TORCH_CHECK(tokens_out.is_cuda() && tokens_out.is_contiguous() && tokens_out.scalar_type() == at::kInt,
                "tokens_out must be contiguous CUDA int32");

    const int device = logits.get_device();
    TORCH_CHECK(tokens_out.get_device() == device, "sample_decode_step: tokens_out must be on device ", device);
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const std::int64_t row_cap = logits.size(0);
    const std::int64_t width = logits.size(1);
    TORCH_CHECK(row_cap > 0, "logits must have at least 1 row");
    TORCH_CHECK(width == sm90::shard_width(static_cast<int>(tp)),
                "logits width (", width, ") != shard_width(", tp, ")");
    TORCH_CHECK(tokens_out.numel() >= row_cap, "tokens_out too small");

    sm90::HeadExchangeView hx_view{};
    int vocab_begin = 0;
    if (tp > 1) {
        TORCH_CHECK(hx_handle >= 0, "sample_decode_step requires valid hx_handle for tp > 1");
        auto hx = get_hx(hx_handle);
        TORCH_CHECK(hx->ready(), "hx_handle is not ready");
        TORCH_CHECK(hx->tp() == tp, "hx_handle tp mismatch");
        hx->bind(&hx_view);
        vocab_begin = hx_view.rank * static_cast<int>(width);
    }

    sm90::SampleRowsParams p{};
    p.logits.data = logits.data_ptr<float>();
    p.logits.row_stride = static_cast<std::size_t>(width);
    p.logits.vocab_begin = vocab_begin;
    p.logits.width = static_cast<std::int32_t>(width);
    p.row_count = resolve_device_count(device_row_count, device, static_cast<std::uint32_t>(row_cap),
                                       "device_row_count");
    p.row_capacity = static_cast<std::uint32_t>(row_cap);
    p.temperatures = check_optional_f32_ptr(temperatures, device, row_cap, "temperatures");
    p.rng_seeds = check_optional_u64_ptr(rng_seed, device, row_cap, "rng_seed");
    p.rng_counters = check_optional_u64_ptr(rng_counter, device, row_cap, "rng_counter");
    p.positions = check_optional_u32_ptr(positions, device, row_cap, "positions");
    p.next_tokens = tokens_out.data_ptr<std::int32_t>();
    p.tp = static_cast<int>(tp);
    p.exchange = hx_view;

    const int cluster_ctas = select_row_cluster_ctas(static_cast<std::uint32_t>(row_cap));
    check_cuda(sm90::sample_rows(p, cluster_ctas, true, stream), "sample_rows");
}

// --------------------------------------------------- Filtered / HX / Workspace Ops

const std::int32_t* check_optional_i32_ptr(const c10::optional<at::Tensor>& opt, int device, std::int64_t min_len,
                                           const char* name) {
    if (!opt.has_value()) return nullptr;
    const auto& t = *opt;
    TORCH_CHECK(t.is_cuda() && t.get_device() == device && t.is_contiguous(), name,
                " must be a contiguous CUDA tensor on device ", device);
    TORCH_CHECK(t.scalar_type() == at::kInt, name, " must have dtype int32");
    TORCH_CHECK(t.numel() >= min_len, name, " has too few elements");
    return t.data_ptr<std::int32_t>();
}

void bind_hx_for_tp(std::int64_t hx_handle, std::int64_t tp, std::int64_t width,
                    sm90::HeadExchangeView& hx_view, int& vocab_begin) {
    constexpr std::int64_t kMaxExchangeVocab = static_cast<std::int64_t>(1u << sm90::kExchangeIdBits);
    TORCH_CHECK(width > 0 && (width % 4) == 0 && width * tp <= kMaxExchangeVocab,
                "invalid sharded vocab width: width=", width, " tp=", tp,
                " exceeds exchange limit (", kMaxExchangeVocab, ")");
    hx_view = {};
    vocab_begin = 0;
    if (tp > 1) {
        TORCH_CHECK(hx_handle >= 0, "valid hx_handle required for tp > 1");
        auto hx = get_hx(hx_handle);
        TORCH_CHECK(hx->ready(), "hx_handle is not ready");
        TORCH_CHECK(hx->tp() == tp, "hx_handle tp mismatch");
        hx->bind(&hx_view);
        vocab_begin = hx_view.rank * static_cast<int>(width);
    } else if (hx_handle >= 0) {
        auto hx = get_hx(hx_handle);
        TORCH_CHECK(hx->ready(), "hx_handle is not ready");
        hx->bind(&hx_view);
        vocab_begin = hx_view.rank * static_cast<int>(width);
    }
}

void apply_logits_mask_penalties_sharded_impl(
    const at::Tensor& logits, std::int64_t vocab_begin, const c10::optional<at::Tensor>& device_row_count,
    const c10::optional<at::Tensor>& row_requests, const c10::optional<at::Tensor>& query_spans,
    const c10::optional<at::Tensor>& draft_tokens, const c10::optional<at::Tensor>& banned_tokens,
    double banned_fill_value, const c10::optional<at::Tensor>& grammar_bitmask, bool bitmask_is_sharded,
    bool bitmask_per_row, const c10::optional<at::Tensor>& grammar_active,
    const c10::optional<at::Tensor>& repetition_penalties, const c10::optional<at::Tensor>& presence_penalties,
    const c10::optional<at::Tensor>& frequency_penalties, const c10::optional<at::Tensor>& prompt_bitmask,
    bool prompt_bitmask_is_sharded, const c10::optional<at::Tensor>& gen_counts,
    const c10::optional<at::Tensor>& device_banned_count) {
    TORCH_CHECK(logits.is_cuda() && logits.is_contiguous() && logits.scalar_type() == at::kFloat,
                "logits must be contiguous CUDA float32");
    TORCH_CHECK(logits.dim() == 2, "logits must be 2D [row_cap, W]");
    const std::int64_t row_cap = logits.size(0);
    const std::int64_t width = logits.size(1);
    if (row_cap == 0) return;
    TORCH_CHECK(width > 0 && (width % 4) == 0, "logits width must be positive multiple of 4");

    const int device = logits.get_device();
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    sm90::LogitsPreprocessParams p{};
    p.logits = logits.data_ptr<float>();
    p.row_stride = static_cast<std::size_t>(width);
    p.vocab_begin = static_cast<std::int32_t>(vocab_begin);
    p.width = static_cast<std::int32_t>(width);
    p.row_count = resolve_device_count(device_row_count, device, static_cast<std::uint32_t>(row_cap),
                                       "device_row_count");
    p.row_capacity = static_cast<std::uint32_t>(row_cap);
    p.row_requests = check_optional_u32_ptr(row_requests, device, row_cap, "row_requests");

    std::uint32_t req_cap = 0u;
    auto narrow_req_cap = [&](std::int64_t cap, const char* name) {
        TORCH_CHECK(cap > 0 && cap <= INT32_MAX, name, " request capacity must be in [1, INT32_MAX], got ", cap);
        const auto ucap = static_cast<std::uint32_t>(cap);
        req_cap = (req_cap == 0u) ? ucap : std::min(req_cap, ucap);
    };

    if (query_spans.has_value()) {
        const auto& qs = *query_spans;
        TORCH_CHECK(qs.is_cuda() && qs.get_device() == device && qs.is_contiguous() && qs.scalar_type() == at::kInt &&
                        qs.dim() == 2 && qs.size(0) > 0 && qs.size(1) == 3,
                    "query_spans must be [req_cap>0, 3] CUDA int32 on device ", device);
        p.query_spans = reinterpret_cast<const ctx::QuerySpan*>(qs.data_ptr<std::int32_t>());
        p.query_spans_capacity = static_cast<std::uint32_t>(qs.size(0));
        narrow_req_cap(qs.size(0), "query_spans");
    }
    if (draft_tokens.has_value()) {
        const auto& dt = *draft_tokens;
        TORCH_CHECK(dt.is_cuda() && dt.get_device() == device && dt.is_contiguous() && dt.scalar_type() == at::kInt &&
                        dt.dim() == 2 && dt.size(1) >= 0 && dt.size(1) <= INT32_MAX,
                    "draft_tokens must be 2D CUDA int32 on device ", device);
        if (query_spans.has_value()) {
            const auto& qs = *query_spans;
            TORCH_CHECK(dt.size(0) >= qs.size(0),
                        "draft_tokens rows (", dt.size(0), ") < query_spans rows (", qs.size(0), ")");
            const std::int64_t max_span_rows =
                1 + std::min<std::int64_t>(dt.size(1), static_cast<std::int64_t>(sm90::kMaxVerifySpec));
            if (!device_row_count.has_value() && qs.size(0) > 0) {
                TORCH_CHECK(row_cap <= qs.size(0) * max_span_rows,
                            "logits rows (", row_cap, ") exceed query_spans capacity for draft_tokens width (",
                            dt.size(1), ")");
            }
            narrow_req_cap(dt.size(0), "draft_tokens");
        }
        p.draft_tokens.data = dt.data_ptr<std::int32_t>();
        p.draft_tokens.row_stride = static_cast<std::size_t>(dt.size(1));
    }
    if (banned_tokens.has_value()) {
        const auto& bt = *banned_tokens;
        TORCH_CHECK(bt.device() == logits.device() && bt.is_contiguous() && bt.scalar_type() == at::kInt &&
                        bt.dim() == 2 && bt.size(1) <= INT32_MAX &&
                        (row_requests || device_row_count || bt.size(0) >= row_cap),
                    "banned_tokens must be 2D [req_cap, max_banned] CUDA int32");
        if (bt.size(1) > 0) {
            narrow_req_cap(bt.size(0), "banned_tokens");
        }
        p.banned_tokens = bt.data_ptr<std::int32_t>();
        p.max_banned = static_cast<std::int32_t>(bt.size(1));
        p.device_banned_count = check_optional_i32_ptr(device_banned_count, device, 1, "device_banned_count");
        p.banned_fill_value = static_cast<float>(banned_fill_value);
    }
    const std::int64_t prep_gram_min = bitmask_per_row ? row_cap : (row_requests.has_value() ? 1 : row_cap);
    const std::int64_t prep_needed_words =
        bitmask_is_sharded ? ((width + 31) / 32) : ((std::max<std::int64_t>(0, vocab_begin) + width + 31) / 32);
    if (grammar_bitmask.has_value() && grammar_bitmask->defined()) {
        const auto& gm = *grammar_bitmask;
        TORCH_CHECK(gm.is_contiguous() && gm.scalar_type() == at::kInt && gm.dim() == 2 &&
                        gm.size(0) >= prep_gram_min && gm.size(1) >= prep_needed_words,
                    "grammar_bitmask must be 2D contiguous int32 [>=", prep_gram_min, ", >=", prep_needed_words, "]");
        if (!bitmask_per_row) narrow_req_cap(gm.size(0), "grammar_bitmask");
        p.grammar_bitmask =
            static_cast<const std::int32_t*>(resolve_device_accessible_ptr(gm, device, "grammar_bitmask"));
        p.bitmask_stride_words = static_cast<std::int32_t>(gm.size(1));
        p.bitmask_is_sharded = bitmask_is_sharded;
        p.bitmask_per_row = bitmask_per_row;
    }
    p.grammar_active = check_optional_dev_or_pinned_u8_ptr(grammar_active, device, prep_gram_min, "grammar_active");
    if (!bitmask_per_row && grammar_active.has_value() && grammar_active->defined()) {
        narrow_req_cap(grammar_active->numel(), "grammar_active");
    }
    p.repetition_penalties = check_optional_f32_ptr(repetition_penalties, device, 1, "repetition_penalties");
    if (p.repetition_penalties != nullptr) narrow_req_cap(repetition_penalties->numel(), "repetition_penalties");
    p.presence_penalties = check_optional_f32_ptr(presence_penalties, device, 1, "presence_penalties");
    if (p.presence_penalties != nullptr) narrow_req_cap(presence_penalties->numel(), "presence_penalties");
    p.frequency_penalties = check_optional_f32_ptr(frequency_penalties, device, 1, "frequency_penalties");
    if (p.frequency_penalties != nullptr) narrow_req_cap(frequency_penalties->numel(), "frequency_penalties");
    if (prompt_bitmask.has_value()) {
        const auto& pm = *prompt_bitmask;
        TORCH_CHECK(pm.is_cuda() && pm.get_device() == device && pm.is_contiguous() && pm.scalar_type() == at::kInt &&
                        pm.dim() == 2 && pm.size(0) > 0,
                    "prompt_bitmask must be 2D CUDA int32 [req_cap>0, words] on device ", device);
        narrow_req_cap(pm.size(0), "prompt_bitmask");
        p.prompt_bitmask = pm.data_ptr<std::int32_t>();
        p.prompt_bitmask_stride_words = static_cast<std::int32_t>(pm.size(1));
        p.prompt_bitmask_is_sharded = prompt_bitmask_is_sharded;
    }
    if (gen_counts.has_value()) {
        const auto& gc = *gen_counts;
        TORCH_CHECK(gc.is_cuda() && gc.get_device() == device && gc.is_contiguous() && gc.scalar_type() == at::kInt &&
                        gc.dim() == 2 && gc.size(0) > 0 && gc.size(1) == width,
                    "gen_counts must be 2D [req_cap>0, W] CUDA int32 on device ", device);
        narrow_req_cap(gc.size(0), "gen_counts");
        p.gen_counts = gc.data_ptr<std::int32_t>();
        p.gen_counts_stride = static_cast<std::size_t>(width);
    }
    p.request_capacity = req_cap;
    if (!row_requests.has_value() && !device_row_count.has_value() && req_cap > 0u) {
        TORCH_CHECK(static_cast<std::int64_t>(req_cap) >= row_cap,
                    "request-indexed tensor capacity (", req_cap, ") < logits rows (", row_cap, ")");
    }

    invalidate_lm_head_row_max_ord_for_tensor(device, stream, logits);
    check_cuda(sm90::apply_logits_mask_penalties_sharded(p, true, stream), "apply_logits_mask_penalties_sharded");
}

void sample_decode_filtered_step_impl(
    std::int64_t hx_handle, std::int64_t tp, const at::Tensor& logits,
    const c10::optional<at::Tensor>& device_row_count, const c10::optional<at::Tensor>& row_requests,
    const c10::optional<at::Tensor>& temperatures, const c10::optional<at::Tensor>& top_k,
    const c10::optional<at::Tensor>& top_p, const c10::optional<at::Tensor>& min_p,
    const c10::optional<at::Tensor>& rng_seed, const c10::optional<at::Tensor>& rng_counter,
    const c10::optional<at::Tensor>& positions, const at::Tensor& tokens_out,
    const c10::optional<at::Tensor>& filtered_probs_out,
    const c10::optional<at::Tensor>& grammar_bitmask, bool bitmask_is_sharded, bool bitmask_per_row,
    const c10::optional<at::Tensor>& grammar_active, const c10::optional<at::Tensor>& forced_tokens,
    const c10::optional<at::Tensor>& dynamic_banned_tokens, const c10::optional<at::Tensor>& bitmask_ready_seq,
    std::int64_t bitmask_expected_seq, const c10::optional<at::Tensor>& bitmask_expected_seq_dev,
    const c10::optional<at::Tensor>& any_grammar_active_dev,
    const c10::optional<at::Tensor>& grammar_row_map) {
    TORCH_CHECK(tp == 1 || tp == 2 || tp == 4 || tp == 8, "sample_decode_filtered_step: unsupported tp ", tp);
    TORCH_CHECK(logits.is_cuda() && logits.is_contiguous() && logits.scalar_type() == at::kFloat,
                "logits must be contiguous CUDA float32");
    TORCH_CHECK(logits.dim() == 2, "logits must be 2D [row_cap, W]");
    TORCH_CHECK(tokens_out.is_cuda() && tokens_out.is_contiguous() && tokens_out.scalar_type() == at::kInt,
                "tokens_out must be contiguous CUDA int32");

    const std::int64_t row_cap = logits.size(0);
    const std::int64_t width = logits.size(1);
    TORCH_CHECK(row_cap > 0 && width > 0 && (width % 4) == 0, "invalid logits shape");
    TORCH_CHECK(tokens_out.numel() >= row_cap, "tokens_out too small");

    const int device = logits.get_device();
    TORCH_CHECK(tokens_out.get_device() == device, "sample_decode_filtered_step: tokens_out must be on device ", device);
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    sm90::HeadExchangeView hx_view{};
    int vocab_begin = 0;
    bind_hx_for_tp(hx_handle, tp, width, hx_view, vocab_begin);

    const std::int64_t req_min = row_requests.has_value() ? 1 : row_cap;
    const std::int64_t gram_min = bitmask_per_row ? row_cap : req_min;
    const std::int64_t total_vocab = width * tp;
    const std::int64_t needed_words =
        bitmask_is_sharded ? ((width + 31) / 32) : ((total_vocab + 31) / 32);

    sm90::SampleRowsFilteredParams p{};
    p.logits.data = logits.data_ptr<float>();
    p.logits.row_stride = static_cast<std::size_t>(width);
    p.logits.vocab_begin = vocab_begin;
    p.logits.width = static_cast<std::int32_t>(width);
    p.row_count = resolve_device_count(device_row_count, device, static_cast<std::uint32_t>(row_cap),
                                       "device_row_count");
    p.row_capacity = static_cast<std::uint32_t>(row_cap);
    p.row_requests = check_optional_u32_ptr(row_requests, device, row_cap, "row_requests");
    p.temperatures = check_optional_f32_ptr(temperatures, device, req_min, "temperatures");
    p.top_k = check_optional_i32_ptr(top_k, device, req_min, "top_k");
    p.top_p = check_optional_f32_ptr(top_p, device, req_min, "top_p");
    p.min_p = check_optional_f32_ptr(min_p, device, req_min, "min_p");
    p.rng_seeds = check_optional_u64_ptr(rng_seed, device, req_min, "rng_seed");
    p.rng_counters = check_optional_u64_ptr(rng_counter, device, req_min, "rng_counter");
    p.positions = check_optional_u32_ptr(positions, device, req_min, "positions");
    p.next_tokens = tokens_out.data_ptr<std::int32_t>();
    if (filtered_probs_out.has_value()) {
        const auto& fp = *filtered_probs_out;
        TORCH_CHECK(fp.is_cuda() && fp.get_device() == device && fp.is_contiguous() && fp.scalar_type() == at::kFloat &&
                        fp.dim() == 2 && fp.size(0) >= row_cap && fp.size(1) == width,
                    "filtered_probs_out must be [>=row_cap, W] CUDA float32 on device ", device);
        p.filtered_probs_out = fp.data_ptr<float>();
        p.filtered_probs_stride = static_cast<std::size_t>(width);
    }
    p.bitmask_is_sharded = bitmask_is_sharded;
    p.bitmask_per_row = bitmask_per_row;
    p.grammar_row_map = check_optional_dev_or_pinned_i32_ptr(grammar_row_map, device, gram_min, "grammar_row_map");
    const std::int64_t gram_table_min = (p.grammar_row_map != nullptr) ? 1 : gram_min;
    if (grammar_bitmask.has_value() && grammar_bitmask->defined()) {
        const auto& gm = *grammar_bitmask;
        TORCH_CHECK(gm.is_contiguous() && (gm.scalar_type() == at::kInt || gm.scalar_type() == at::kUInt32) &&
                        gm.dim() == 2 && gm.size(0) >= gram_table_min && gm.size(1) >= needed_words,
                    "grammar_bitmask must be 2D contiguous int32/uint32 [>=", gram_table_min,
                    ", >=", needed_words, "]");
        p.grammar_bitmask =
            static_cast<const std::int32_t*>(resolve_device_accessible_ptr(gm, device, "grammar_bitmask"));
        p.bitmask_stride_words = static_cast<std::int32_t>(gm.size(1));
        p.grammar_capacity = static_cast<std::uint32_t>(gm.size(0));
    }
    if (grammar_active.has_value() && grammar_active->defined()) {
        p.grammar_active =
            check_optional_dev_or_pinned_u8_ptr(grammar_active, device, gram_table_min, "grammar_active");
        p.grammar_active_capacity = static_cast<std::uint32_t>(grammar_active->numel());
        if (p.grammar_capacity == 0u) p.grammar_capacity = p.grammar_active_capacity;
    }
    if (forced_tokens.has_value() && forced_tokens->defined()) {
        p.forced_tokens =
            check_optional_dev_or_pinned_i32_ptr(forced_tokens, device, gram_table_min, "forced_tokens");
        p.forced_tokens_capacity = static_cast<std::uint32_t>(forced_tokens->numel());
        if (p.grammar_capacity == 0u) p.grammar_capacity = p.forced_tokens_capacity;
    }
    if (dynamic_banned_tokens.has_value() && dynamic_banned_tokens->defined()) {
        const auto& db = *dynamic_banned_tokens;
        TORCH_CHECK(db.is_contiguous() && db.scalar_type() == at::kInt && db.dim() == 2 && db.size(1) == 4 &&
                        db.size(0) >= req_min,
                    "dynamic_banned_tokens must be contiguous [>=", req_min, ", 4] int32");
        p.dynamic_banned_tokens =
            static_cast<const std::int32_t*>(resolve_device_accessible_ptr(db, device, "dynamic_banned_tokens"));
        p.dynamic_banned_capacity = static_cast<std::uint32_t>(db.size(0));
    }
    p.bitmask_ready_seq = check_optional_dev_or_pinned_u64_ptr(bitmask_ready_seq, device, 1, "bitmask_ready_seq");
    TORCH_CHECK(bitmask_expected_seq >= 0, "bitmask_expected_seq must be >= 0");
    p.bitmask_expected_seq = static_cast<std::uint64_t>(bitmask_expected_seq);
    p.bitmask_expected_seq_dev =
        check_optional_dev_or_pinned_u64_ptr(bitmask_expected_seq_dev, device, 1, "bitmask_expected_seq_dev");
    p.any_grammar_active_dev =
        check_optional_dev_or_pinned_i32_ptr(any_grammar_active_dev, device, 1, "any_grammar_active_dev");
    p.tp = static_cast<int>(tp);
    p.exchange = hx_view;

    check_cuda(sm90::sample_rows_filtered(p, true, stream), "sample_rows_filtered");
}

void verify_accept_filtered_step_impl(
    std::int64_t hx_handle, std::int64_t tp, const at::Tensor& target_logits, const at::Tensor& query_spans,
    const at::Tensor& draft_tokens, const c10::optional<at::Tensor>& device_req_count,
    const c10::optional<at::Tensor>& temperatures, const c10::optional<at::Tensor>& draft_temperatures,
    const c10::optional<at::Tensor>& top_k, const c10::optional<at::Tensor>& top_p,
    const c10::optional<at::Tensor>& min_p, const c10::optional<at::Tensor>& rng_seed,
    const c10::optional<at::Tensor>& rng_counter, const c10::optional<at::Tensor>& q_stats,
    const c10::optional<at::Tensor>& q_logits, const at::Tensor& accepted_counts_out,
    const at::Tensor& next_tokens_out, const c10::optional<at::Tensor>& q_logits_slot_ids,
    bool draft_includes_bonus,
    const c10::optional<at::Tensor>& grammar_bitmask, bool bitmask_is_sharded, bool bitmask_per_row,
    const c10::optional<at::Tensor>& grammar_active, const c10::optional<at::Tensor>& forced_tokens,
    const c10::optional<at::Tensor>& dynamic_banned_tokens, const c10::optional<at::Tensor>& bitmask_ready_seq,
    std::int64_t bitmask_expected_seq, const c10::optional<at::Tensor>& bitmask_expected_seq_dev,
    const c10::optional<at::Tensor>& any_grammar_active_dev,
    const c10::optional<at::Tensor>& trigger_guard_tokens, const c10::optional<at::Tensor>& trigger_fired_out,
    const c10::optional<at::Tensor>& grammar_row_map,
    const c10::optional<at::Tensor>& active_req_mask) {
    TORCH_CHECK(tp == 1 || tp == 2 || tp == 4 || tp == 8, "verify_accept_filtered_step: unsupported tp ", tp);
    TORCH_CHECK(target_logits.is_cuda() && target_logits.is_contiguous() && target_logits.scalar_type() == at::kFloat &&
                    target_logits.dim() == 2,
                "target_logits must be 2D contiguous CUDA float32");
    TORCH_CHECK(query_spans.is_cuda() && query_spans.is_contiguous() && query_spans.scalar_type() == at::kInt &&
                    query_spans.dim() == 2 && query_spans.size(1) == 3,
                "query_spans must be [B_cap, 3] CUDA int32");
    TORCH_CHECK(draft_tokens.is_cuda() && draft_tokens.is_contiguous() && draft_tokens.scalar_type() == at::kInt &&
                    draft_tokens.dim() == 2,
                "draft_tokens must be [B_cap, max_spec] CUDA int32");
    TORCH_CHECK(accepted_counts_out.is_cuda() && accepted_counts_out.is_contiguous() &&
                    accepted_counts_out.scalar_type() == at::kInt,
                "accepted_counts_out must be CUDA int32");
    TORCH_CHECK(next_tokens_out.is_cuda() && next_tokens_out.is_contiguous() &&
                    next_tokens_out.scalar_type() == at::kInt,
                "next_tokens_out must be CUDA int32");

    const std::int64_t t_cap = target_logits.size(0);
    const std::int64_t width = target_logits.size(1);
    const std::int64_t b_cap = query_spans.size(0);
    const std::int64_t max_spec = draft_tokens.size(1);
    TORCH_CHECK(t_cap > 0 && width > 0 && (width % 4) == 0 && b_cap > 0 && max_spec > 0,
                "invalid verify_accept_filtered_step shapes");
    TORCH_CHECK(draft_tokens.size(0) >= b_cap && accepted_counts_out.numel() >= b_cap &&
                    next_tokens_out.numel() >= b_cap,
                "verify output tensors too small");

    const int device = target_logits.get_device();
    TORCH_CHECK(query_spans.get_device() == device && draft_tokens.get_device() == device &&
                    accepted_counts_out.get_device() == device && next_tokens_out.get_device() == device,
                "verify_accept_filtered_step CUDA tensors must be on device ", device);
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    sm90::HeadExchangeView hx_view{};
    int vocab_begin = 0;
    bind_hx_for_tp(hx_handle, tp, width, hx_view, vocab_begin);

    const std::int32_t* q_slot_ids_ptr = check_optional_i32_ptr(q_logits_slot_ids, device, b_cap, "q_logits_slot_ids");
    const std::int64_t gram_min = bitmask_per_row ? t_cap : b_cap;
    const std::int64_t total_vocab = width * tp;
    const std::int64_t needed_words =
        bitmask_is_sharded ? ((width + 31) / 32) : ((total_vocab + 31) / 32);

    sm90::VerifyFilteredParams sp{};
    sp.logits.data = target_logits.data_ptr<float>();
    sp.logits.row_stride = static_cast<std::size_t>(width);
    sp.logits.vocab_begin = vocab_begin;
    sp.logits.width = static_cast<std::int32_t>(width);
    sp.request_count = resolve_device_count(device_req_count, device, static_cast<std::uint32_t>(b_cap),
                                            "device_req_count");
    sp.request_capacity = static_cast<std::uint32_t>(b_cap);
    sp.row_capacity = static_cast<std::uint32_t>(t_cap);
    sp.query_spans = reinterpret_cast<const ctx::QuerySpan*>(query_spans.data_ptr<std::int32_t>());
    sp.draft_tokens.data = draft_tokens.data_ptr<std::int32_t>();
    sp.draft_tokens.row_stride = static_cast<std::size_t>(max_spec);
    sp.temperatures = check_optional_f32_ptr(temperatures, device, b_cap, "temperatures");
    sp.draft_temperatures = check_optional_f32_ptr(draft_temperatures, device, b_cap, "draft_temperatures");
    sp.top_k = check_optional_i32_ptr(top_k, device, b_cap, "top_k");
    sp.top_p = check_optional_f32_ptr(top_p, device, b_cap, "top_p");
    sp.min_p = check_optional_f32_ptr(min_p, device, b_cap, "min_p");
    sp.rng_seeds = check_optional_u64_ptr(rng_seed, device, b_cap, "rng_seed");
    sp.rng_counters = check_optional_mutable_u64_ptr(rng_counter, device, b_cap, "rng_counter");
    if (q_stats.has_value()) {
        const auto& qs = *q_stats;
        TORCH_CHECK(qs.is_cuda() && qs.get_device() == device && qs.is_contiguous() && qs.scalar_type() == at::kFloat,
                    "q_stats must be contiguous CUDA float32 on device ", device);
        TORCH_CHECK((qs.dim() == 2 || qs.dim() == 3) && qs.size(-1) == 3,
                    "q_stats must have shape [B, steps, 3] or [rows, 3]");
        if (qs.dim() == 3) {
            TORCH_CHECK(qs.size(0) >= b_cap && qs.size(1) > 0,
                        "q_stats 3D must have shape [>=B_cap, steps>0, 3]");
            sp.q_stats_req_stride_steps = static_cast<std::size_t>(qs.size(1));
        } else if (b_cap == 1) {
            TORCH_CHECK(qs.size(0) > 0, "q_stats 2D must have at least 1 row");
            sp.q_stats_req_stride_steps = static_cast<std::size_t>(qs.size(0));
        } else {
            TORCH_CHECK(qs.size(0) >= b_cap * max_spec,
                        "q_stats 2D rows (", qs.size(0), ") < B_cap * max_spec (", b_cap * max_spec, ")");
            sp.q_stats_req_stride_steps = static_cast<std::size_t>(max_spec);
        }
        sp.q_stats = qs.data_ptr<float>();
    }
    if (q_logits.has_value()) {
        const auto& ql = *q_logits;
        TORCH_CHECK(ql.is_cuda() && ql.get_device() == device && ql.is_contiguous() && ql.scalar_type() == at::kFloat,
                    "q_logits must be contiguous CUDA float32 on device ", device);
        TORCH_CHECK((reinterpret_cast<std::uintptr_t>(ql.data_ptr<float>()) & 15u) == 0u,
                    "q_logits data pointer must be 16-byte aligned");
        if (q_slot_ids_ptr != nullptr) {
            TORCH_CHECK(ql.dim() == 3 && ql.size(0) > 0 && ql.size(1) > 0 && ql.size(2) == width,
                        "slab q_logits must have shape [max_seqs>0, steps>0, W]");
            sp.q_logits_slab_capacity = static_cast<std::uint32_t>(ql.size(0));
            sp.q_logits_req_stride_steps = static_cast<std::size_t>(ql.size(1));
        } else {
            TORCH_CHECK((ql.dim() == 2 || ql.dim() == 3) && ql.size(-1) == width,
                        "q_logits must have shape [B, steps, W] or [rows, W] with W=", width);
            if (ql.dim() == 3) {
                TORCH_CHECK(ql.size(0) >= b_cap && ql.size(1) > 0,
                            "q_logits 3D must have shape [>=B_cap, steps>0, W]");
                sp.q_logits_req_stride_steps = static_cast<std::size_t>(ql.size(1));
                sp.q_logits_slab_capacity = static_cast<std::uint32_t>(ql.size(0));
            } else if (b_cap == 1) {
                TORCH_CHECK(ql.size(0) > 0, "q_logits 2D must have at least 1 row");
                sp.q_logits_req_stride_steps = static_cast<std::size_t>(ql.size(0));
                sp.q_logits_slab_capacity = 1u;
            } else {
                TORCH_CHECK(ql.size(0) >= b_cap * max_spec,
                            "q_logits 2D rows (", ql.size(0), ") < B_cap * max_spec (", b_cap * max_spec, ")");
                sp.q_logits_req_stride_steps = static_cast<std::size_t>(max_spec);
                sp.q_logits_slab_capacity = static_cast<std::uint32_t>(ql.size(0) / max_spec);
            }
        }
        sp.q_logits = ql.data_ptr<float>();
        sp.q_logits_row_stride = static_cast<std::size_t>(width);
    }
    sp.accepted_counts = reinterpret_cast<std::uint32_t*>(accepted_counts_out.data_ptr<std::int32_t>());
    sp.sampled_tokens = next_tokens_out.data_ptr<std::int32_t>();
    sp.bitmask_is_sharded = bitmask_is_sharded;
    sp.bitmask_per_row = bitmask_per_row;
    sp.grammar_row_map = check_optional_dev_or_pinned_i32_ptr(grammar_row_map, device, gram_min, "grammar_row_map");
    const std::int64_t gram_table_min = (sp.grammar_row_map != nullptr) ? 1 : gram_min;
    std::uint32_t gram_cap = 0u;
    if (grammar_bitmask.has_value() && grammar_bitmask->defined()) {
        const auto& gm = *grammar_bitmask;
        TORCH_CHECK(gm.is_contiguous() && (gm.scalar_type() == at::kInt || gm.scalar_type() == at::kUInt32) &&
                        gm.dim() == 2 && gm.size(0) >= gram_table_min && gm.size(1) >= needed_words,
                    "grammar_bitmask must be 2D contiguous int32/uint32 [>=", gram_table_min,
                    ", >=", needed_words, "]");
        sp.grammar_bitmask =
            static_cast<const std::int32_t*>(resolve_device_accessible_ptr(gm, device, "grammar_bitmask"));
        sp.bitmask_stride_words = static_cast<std::int32_t>(gm.size(1));
        gram_cap = static_cast<std::uint32_t>(gm.size(0));
    }
    if (grammar_active.has_value() && grammar_active->defined()) {
        sp.grammar_active =
            check_optional_dev_or_pinned_u8_ptr(grammar_active, device, gram_table_min, "grammar_active");
        const auto act_cap = static_cast<std::uint32_t>(grammar_active->numel());
        gram_cap = (gram_cap == 0u) ? act_cap : std::min(gram_cap, act_cap);
    }
    if (forced_tokens.has_value() && forced_tokens->defined()) {
        sp.forced_tokens =
            check_optional_dev_or_pinned_i32_ptr(forced_tokens, device, gram_table_min, "forced_tokens");
        const auto forced_cap = static_cast<std::uint32_t>(forced_tokens->numel());
        gram_cap = (gram_cap == 0u) ? forced_cap : std::min(gram_cap, forced_cap);
    }
    sp.grammar_capacity = gram_cap;
    if (dynamic_banned_tokens.has_value() && dynamic_banned_tokens->defined()) {
        const auto& db = *dynamic_banned_tokens;
        TORCH_CHECK(db.is_contiguous() && db.scalar_type() == at::kInt && db.dim() == 2 &&
                        db.size(0) >= b_cap && db.size(1) == 4,
                    "dynamic_banned_tokens must be contiguous [>=B_cap, 4] int32");
        sp.dynamic_banned_tokens =
            static_cast<const std::int32_t*>(resolve_device_accessible_ptr(db, device, "dynamic_banned_tokens"));
        sp.dynamic_banned_capacity = static_cast<std::uint32_t>(db.size(0));
    }
    sp.bitmask_ready_seq = check_optional_dev_or_pinned_u64_ptr(bitmask_ready_seq, device, 1, "bitmask_ready_seq");
    TORCH_CHECK(bitmask_expected_seq >= 0, "bitmask_expected_seq must be >= 0");
    sp.bitmask_expected_seq = static_cast<std::uint64_t>(bitmask_expected_seq);
    sp.bitmask_expected_seq_dev =
        check_optional_dev_or_pinned_u64_ptr(bitmask_expected_seq_dev, device, 1, "bitmask_expected_seq_dev");
    sp.any_grammar_active_dev =
        check_optional_dev_or_pinned_i32_ptr(any_grammar_active_dev, device, 1, "any_grammar_active_dev");
    sp.trigger_guard_tokens =
        check_optional_dev_or_pinned_i32_ptr(trigger_guard_tokens, device, b_cap, "trigger_guard_tokens");
    sp.trigger_fired_out =
        check_optional_dev_or_pinned_mutable_u8_ptr(trigger_fired_out, device, b_cap, "trigger_fired_out");
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool is_capturing =
        (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess && cap_status != cudaStreamCaptureStatusNone);
    sp.active_req_mask = check_optional_i32_ptr(active_req_mask, device, b_cap + 1, "active_req_mask");
    // Restrict row-max cache reuse to TP=1 so TP>1 ranks never diverge in HX collective
    // sequences due to rank-local capture-storage or version-counter history.
    sp.local_row_max_ord =
        (tp == 1 && !is_capturing && sp.active_req_mask == nullptr && verify_row_max_fast_enabled())
            ? lookup_lm_head_row_max_ord(device, stream, target_logits)
            : nullptr;
    sp.tp = static_cast<int>(tp);
    sp.exchange = hx_view;

    // A ragged batch or sentinel can lower the average below the longest span.
    const auto max_qlen = static_cast<std::uint32_t>(std::min<std::int64_t>(
        sm90::kMaxVerifyWidth, std::min<std::int64_t>(max_spec, sm90::kMaxVerifyWidth) + !draft_includes_bonus));

    const std::size_t needed =
        sm90::verify_stochastic_filtered_workspace_bytes(static_cast<std::uint32_t>(b_cap), max_qlen);
    at::Tensor ws_cap_owner;
    void* ws_ptr = nullptr;
    std::size_t ws_bytes = 0;
    if (is_capturing) {
        ws_cap_owner = at::empty({static_cast<std::int64_t>(needed)}, target_logits.options().dtype(at::kByte));
        ws_ptr = ws_cap_owner.data_ptr();
        ws_bytes = needed;
    } else {
        auto& scratch = verify_scratch_for(device, stream);
        std::lock_guard<std::mutex> lock(scratch.mu);
        const std::size_t reserve =
            std::max(needed, sm90::verify_stochastic_filtered_workspace_bytes(512u, sm90::kMaxVerifyWidth));
        scratch.verify_filt_ws.ensure(device, reserve, false);
        ws_ptr = scratch.verify_filt_ws.ptr;
        ws_bytes = scratch.verify_filt_ws.bytes;
    }

    check_cuda(
        sm90::verify_stochastic_filtered_ex(sp, max_qlen, q_slot_ids_ptr, ws_ptr, ws_bytes, true, stream),
        "verify_stochastic_filtered_ex");
}

void wait_grammar_bitmask_ready_impl(
    std::int64_t hx_handle, std::int64_t tp,
    const c10::optional<at::Tensor>& bitmask_ready_seq, std::int64_t bitmask_expected_seq,
    const c10::optional<at::Tensor>& bitmask_expected_seq_dev,
    const c10::optional<at::Tensor>& any_grammar_active_dev, bool pdl) {
    TORCH_CHECK(tp == 1 || tp == 2 || tp == 4 || tp == 8, "wait_grammar_bitmask_ready: unsupported tp ", tp);
    TORCH_CHECK(bitmask_expected_seq >= 0, "wait_grammar_bitmask_ready: bitmask_expected_seq must be >= 0");

    int device = -1;
    std::shared_ptr<sm90::SampleExchange> hx;
    if (hx_handle >= 0) {
        hx = get_hx(hx_handle);
        TORCH_CHECK(hx->ready(), "hx_handle is not ready");
        if (tp > 1) {
            TORCH_CHECK(hx->tp() == tp, "hx_handle tp mismatch");
        }
        device = hx->device();
    } else {
        auto pick_dev = [&](const c10::optional<at::Tensor>& opt) {
            if (device < 0 && opt.has_value() && opt->defined() && opt->is_cuda()) {
                device = opt->get_device();
            }
        };
        pick_dev(bitmask_ready_seq);
        pick_dev(bitmask_expected_seq_dev);
        pick_dev(any_grammar_active_dev);
        if (device < 0) {
            check_cuda(cudaGetDevice(&device), "cudaGetDevice");
        }
    }

    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    sm90::WaitGrammarBitmaskReadyParams p{};
    if (hx) {
        sm90::HeadExchangeView hx_view{};
        hx->bind(&hx_view);
        p.hx_arena = hx_view.arena;
        p.rank = hx_view.rank;
    }
    p.bitmask_ready_seq = check_optional_dev_or_pinned_u64_ptr(bitmask_ready_seq, device, 1, "bitmask_ready_seq");
    p.bitmask_expected_seq = static_cast<std::uint64_t>(bitmask_expected_seq);
    p.bitmask_expected_seq_dev =
        check_optional_dev_or_pinned_u64_ptr(bitmask_expected_seq_dev, device, 1, "bitmask_expected_seq_dev");
    p.any_grammar_active_dev =
        check_optional_dev_or_pinned_i32_ptr(any_grammar_active_dev, device, 1, "any_grammar_active_dev");

    check_cuda(sm90::wait_grammar_bitmask_ready(p, pdl, stream), "wait_grammar_bitmask_ready");
}

void stage_grammar_bitmask_to_device_impl(
    std::int64_t hx_handle, std::int64_t tp,
    const c10::optional<at::Tensor>& bitmask_src, const c10::optional<at::Tensor>& grammar_active_src,
    const c10::optional<at::Tensor>& forced_tokens_src, const c10::optional<at::Tensor>& bitmask_dst,
    const c10::optional<at::Tensor>& grammar_active_dst, const c10::optional<at::Tensor>& forced_tokens_dst,
    const c10::optional<at::Tensor>& row_index_map, const c10::optional<at::Tensor>& row_count,
    const c10::optional<at::Tensor>& bitmask_ready_seq, std::int64_t bitmask_expected_seq,
    const c10::optional<at::Tensor>& bitmask_expected_seq_dev,
    const c10::optional<at::Tensor>& any_grammar_active_dev,
    const c10::optional<at::Tensor>& any_grammar_active_dst, bool pdl) {
    TORCH_CHECK(tp == 1 || tp == 2 || tp == 4 || tp == 8, "stage_grammar_bitmask_to_device: unsupported tp ", tp);
    TORCH_CHECK(bitmask_expected_seq >= 0, "stage_grammar_bitmask_to_device: bitmask_expected_seq must be >= 0");

    int device = -1;
    std::shared_ptr<sm90::SampleExchange> hx;
    if (hx_handle >= 0) {
        hx = get_hx(hx_handle);
        TORCH_CHECK(hx->ready(), "hx_handle is not ready");
        if (tp > 1) {
            TORCH_CHECK(hx->tp() == tp, "hx_handle tp mismatch");
        }
        device = hx->device();
    } else {
        auto pick_dev = [&](const c10::optional<at::Tensor>& opt) {
            if (device < 0 && opt.has_value() && opt->defined() && opt->is_cuda()) {
                device = opt->get_device();
            }
        };
        pick_dev(bitmask_dst);
        pick_dev(grammar_active_dst);
        pick_dev(forced_tokens_dst);
        pick_dev(any_grammar_active_dst);
        pick_dev(bitmask_src);
        pick_dev(grammar_active_src);
        pick_dev(forced_tokens_src);
        pick_dev(row_index_map);
        pick_dev(row_count);
        pick_dev(bitmask_ready_seq);
        pick_dev(bitmask_expected_seq_dev);
        pick_dev(any_grammar_active_dev);
        if (device < 0) {
            check_cuda(cudaGetDevice(&device), "cudaGetDevice");
        }
    }

    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    sm90::StageGrammarBitmaskParams p{};
    if (hx) {
        sm90::HeadExchangeView hx_view{};
        hx->bind(&hx_view);
        p.hx_arena = hx_view.arena;
        p.rank = hx_view.rank;
    }

    const bool has_bm_src = bitmask_src.has_value() && bitmask_src->defined();
    const bool has_bm_dst = bitmask_dst.has_value() && bitmask_dst->defined();
    TORCH_CHECK(!has_bm_src || has_bm_dst,
                "stage_grammar_bitmask_to_device: bitmask_dst is required when bitmask_src is provided");

    std::int64_t row_cap = 0;
    if (has_bm_dst) {
        const auto& bd = *bitmask_dst;
        TORCH_CHECK(bd.is_contiguous() && (bd.scalar_type() == at::kInt || bd.scalar_type() == at::kUInt32) &&
                        bd.dim() == 2 && bd.size(0) > 0 && bd.size(1) > 0,
                    "bitmask_dst must be 2D contiguous int32/uint32 [row_cap>0, stride_words>0]");
        p.bitmask_dst = static_cast<std::int32_t*>(resolve_device_accessible_ptr(bd, device, "bitmask_dst"));
        p.bitmask_stride_words = static_cast<std::int32_t>(bd.size(1));
        row_cap = bd.size(0);
    }
    if (grammar_active_dst.has_value() && grammar_active_dst->defined()) {
        const std::int64_t min_len = (row_cap > 0) ? row_cap : 1;
        p.grammar_active_dst =
            check_optional_dev_or_pinned_mutable_u8_ptr(grammar_active_dst, device, min_len, "grammar_active_dst");
        if (row_cap == 0) row_cap = grammar_active_dst->numel();
    }
    if (forced_tokens_dst.has_value() && forced_tokens_dst->defined()) {
        const std::int64_t min_len = (row_cap > 0) ? row_cap : 1;
        p.forced_tokens_dst =
            check_optional_dev_or_pinned_mutable_i32_ptr(forced_tokens_dst, device, min_len, "forced_tokens_dst");
        if (row_cap == 0) row_cap = forced_tokens_dst->numel();
    }
    if (row_index_map.has_value() && row_index_map->defined()) {
        p.row_index_map = check_optional_dev_or_pinned_i32_ptr(row_index_map, device, 1, "row_index_map");
        row_cap = (row_cap > 0) ? std::min<std::int64_t>(row_cap, row_index_map->numel()) : row_index_map->numel();
    }

    std::int64_t src_cap = 0;
    if (has_bm_src) {
        const auto& bs = *bitmask_src;
        TORCH_CHECK(bs.is_contiguous() && (bs.scalar_type() == at::kInt || bs.scalar_type() == at::kUInt32) &&
                        bs.dim() == 2 && bs.size(0) > 0 && bs.size(1) == p.bitmask_stride_words,
                    "bitmask_src must be 2D contiguous int32/uint32 with matching stride words (",
                    p.bitmask_stride_words, ")");
        p.bitmask_src = static_cast<const std::int32_t*>(resolve_device_accessible_ptr(bs, device, "bitmask_src"));
        src_cap = bs.size(0);
    }
    if (grammar_active_src.has_value() && grammar_active_src->defined()) {
        p.grammar_active_src =
            check_optional_dev_or_pinned_u8_ptr(grammar_active_src, device, 1, "grammar_active_src");
        src_cap = (src_cap == 0) ? grammar_active_src->numel() : std::min<std::int64_t>(src_cap, grammar_active_src->numel());
    }
    if (forced_tokens_src.has_value() && forced_tokens_src->defined()) {
        p.forced_tokens_src =
            check_optional_dev_or_pinned_i32_ptr(forced_tokens_src, device, 1, "forced_tokens_src");
        src_cap = (src_cap == 0) ? forced_tokens_src->numel() : std::min<std::int64_t>(src_cap, forced_tokens_src->numel());
    }

    p.row_count = check_optional_dev_or_pinned_u32_ptr(row_count, device, 1, "row_count");
    p.bitmask_ready_seq = check_optional_dev_or_pinned_u64_ptr(bitmask_ready_seq, device, 1, "bitmask_ready_seq");
    p.bitmask_expected_seq = static_cast<std::uint64_t>(bitmask_expected_seq);
    p.bitmask_expected_seq_dev =
        check_optional_dev_or_pinned_u64_ptr(bitmask_expected_seq_dev, device, 1, "bitmask_expected_seq_dev");
    p.any_grammar_active_dev =
        check_optional_dev_or_pinned_i32_ptr(any_grammar_active_dev, device, 1, "any_grammar_active_dev");
    p.any_grammar_active_dst =
        check_optional_dev_or_pinned_mutable_i32_ptr(any_grammar_active_dst, device, 1, "any_grammar_active_dst");

    if (row_cap == 0) {
        if (p.bitmask_ready_seq == nullptr && p.any_grammar_active_dst == nullptr) {
            return;
        }
        row_cap = 1;
    }
    p.row_capacity = static_cast<std::uint32_t>(row_cap);
    p.src_row_capacity = static_cast<std::uint32_t>((src_cap > 0) ? src_cap : row_cap);

    check_cuda(sm90::stage_grammar_bitmask_to_device(p, pdl, stream), "stage_grammar_bitmask_to_device");
}

void hx_merge_row_argmax_impl(std::int64_t hx_handle, std::int64_t tp, const at::Tensor& local_vals,
                              const at::Tensor& local_ids, const c10::optional<at::Tensor>& device_row_count,
                              const at::Tensor& tokens_out) {
    TORCH_CHECK(tp == 1 || tp == 2 || tp == 4 || tp == 8, "hx_merge_row_argmax: unsupported tp ", tp);
    TORCH_CHECK(local_vals.is_cuda() && local_vals.is_contiguous() && local_vals.scalar_type() == at::kFloat,
                "local_vals must be contiguous CUDA float32");
    TORCH_CHECK(local_ids.is_cuda() && local_ids.is_contiguous() && local_ids.scalar_type() == at::kInt,
                "local_ids must be contiguous CUDA int32");
    TORCH_CHECK(tokens_out.is_cuda() && tokens_out.is_contiguous() && tokens_out.scalar_type() == at::kInt,
                "tokens_out must be contiguous CUDA int32");
    const std::int64_t row_cap = local_vals.numel();
    if (row_cap == 0) return;
    TORCH_CHECK(local_ids.numel() >= row_cap && tokens_out.numel() >= row_cap, "hx_merge_row_argmax size mismatch");

    const int device = local_vals.get_device();
    TORCH_CHECK(local_ids.get_device() == device && tokens_out.get_device() == device,
                "hx_merge_row_argmax CUDA tensors must be on device ", device);
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    sm90::HeadExchangeView hx_view{};
    int dummy_begin = 0;
    bind_hx_for_tp(hx_handle, tp, 4, hx_view, dummy_begin);

    sm90::HxMergeRowArgmaxParams p{};
    p.local_vals = local_vals.data_ptr<float>();
    p.local_ids = local_ids.data_ptr<std::int32_t>();
    p.row_count = resolve_device_count(device_row_count, device, static_cast<std::uint32_t>(row_cap),
                                       "device_row_count");
    p.row_capacity = static_cast<std::uint32_t>(row_cap);
    p.tokens_out = tokens_out.data_ptr<std::int32_t>();
    p.tp = static_cast<int>(tp);
    p.exchange = hx_view;
    check_cuda(sm90::hx_merge_row_argmax(p, true, stream), "hx_merge_row_argmax");
}

void verify_greedy_from_argmax_impl(std::int64_t hx_handle, std::int64_t tp, const at::Tensor& local_vals,
                                    const at::Tensor& local_ids, const at::Tensor& query_spans,
                                    const at::Tensor& draft_tokens, const c10::optional<at::Tensor>& device_req_count,
                                    const c10::optional<at::Tensor>& rng_counter, const at::Tensor& accepted_counts_out,
                                    const at::Tensor& next_tokens_out) {
    TORCH_CHECK(tp == 1 || tp == 2 || tp == 4 || tp == 8, "verify_greedy_from_argmax: unsupported tp ", tp);
    TORCH_CHECK(local_vals.is_cuda() && local_vals.is_contiguous() && local_vals.scalar_type() == at::kFloat,
                "local_vals must be contiguous CUDA float32");
    TORCH_CHECK(local_ids.is_cuda() && local_ids.is_contiguous() && local_ids.scalar_type() == at::kInt,
                "local_ids must be contiguous CUDA int32");
    TORCH_CHECK(query_spans.is_cuda() && query_spans.is_contiguous() && query_spans.scalar_type() == at::kInt &&
                    query_spans.dim() == 2 && query_spans.size(1) == 3,
                "query_spans must be [B_cap, 3] CUDA int32");
    TORCH_CHECK(draft_tokens.is_cuda() && draft_tokens.is_contiguous() && draft_tokens.scalar_type() == at::kInt &&
                    draft_tokens.dim() == 2,
                "draft_tokens must be [B_cap, max_spec] CUDA int32");
    TORCH_CHECK(accepted_counts_out.is_cuda() && accepted_counts_out.is_contiguous() &&
                    accepted_counts_out.scalar_type() == at::kInt,
                "accepted_counts_out must be CUDA int32");
    TORCH_CHECK(next_tokens_out.is_cuda() && next_tokens_out.is_contiguous() &&
                    next_tokens_out.scalar_type() == at::kInt,
                "next_tokens_out must be CUDA int32");

    const std::int64_t row_cap = local_vals.numel();
    const std::int64_t b_cap = query_spans.size(0);
    TORCH_CHECK(row_cap > 0 && b_cap > 0 && local_ids.numel() >= row_cap && draft_tokens.size(0) >= b_cap &&
                    accepted_counts_out.numel() >= b_cap && next_tokens_out.numel() >= b_cap,
                "verify_greedy_from_argmax size mismatch");

    const int device = local_vals.get_device();
    TORCH_CHECK(local_ids.get_device() == device && query_spans.get_device() == device &&
                    draft_tokens.get_device() == device && accepted_counts_out.get_device() == device &&
                    next_tokens_out.get_device() == device,
                "verify_greedy_from_argmax CUDA tensors must be on device ", device);
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    sm90::HeadExchangeView hx_view{};
    int dummy_begin = 0;
    bind_hx_for_tp(hx_handle, tp, 4, hx_view, dummy_begin);

    sm90::VerifyGreedyFromArgmaxParams p{};
    p.local_vals = local_vals.data_ptr<float>();
    p.local_ids = local_ids.data_ptr<std::int32_t>();
    p.request_count = resolve_device_count(device_req_count, device, static_cast<std::uint32_t>(b_cap),
                                           "device_req_count");
    p.request_capacity = static_cast<std::uint32_t>(b_cap);
    p.row_capacity = static_cast<std::uint32_t>(row_cap);
    p.query_spans = reinterpret_cast<const ctx::QuerySpan*>(query_spans.data_ptr<std::int32_t>());
    p.draft_tokens.data = draft_tokens.data_ptr<std::int32_t>();
    p.draft_tokens.row_stride = static_cast<std::size_t>(draft_tokens.size(1));
    p.rng_counters = check_optional_mutable_u64_ptr(rng_counter, device, b_cap, "rng_counter");
    p.accepted_counts = reinterpret_cast<std::uint32_t*>(accepted_counts_out.data_ptr<std::int32_t>());
    p.sampled_tokens = next_tokens_out.data_ptr<std::int32_t>();
    p.tp = static_cast<int>(tp);
    p.exchange = hx_view;
    check_cuda(sm90::verify_greedy_from_argmax(p, true, stream), "verify_greedy_from_argmax");
}

void verify_accept_from_local_topk_impl(
    std::int64_t hx_handle, std::int64_t tp, const at::Tensor& local_vals, const at::Tensor& local_ids,
    const at::Tensor& query_spans, const at::Tensor& draft_tokens,
    const c10::optional<at::Tensor>& device_req_count,
    const c10::optional<at::Tensor>& temperatures, const c10::optional<at::Tensor>& top_k,
    const c10::optional<at::Tensor>& top_p, const c10::optional<at::Tensor>& min_p,
    const c10::optional<at::Tensor>& rng_seed, const c10::optional<at::Tensor>& rng_counter,
    const at::Tensor& accepted_counts_out, const at::Tensor& next_tokens_out,
    const c10::optional<at::Tensor>& fallback_flags) {
    TORCH_CHECK(tp == 1 || tp == 2 || tp == 4 || tp == 8, "verify_accept_from_local_topk: unsupported tp ", tp);
    TORCH_CHECK(local_vals.is_cuda() && local_vals.is_contiguous() && local_vals.scalar_type() == at::kFloat &&
                    local_vals.dim() == 2,
                "local_vals must be 2D contiguous CUDA float32 [T, K]");
    TORCH_CHECK(local_ids.is_cuda() && local_ids.is_contiguous() && local_ids.scalar_type() == at::kInt &&
                    local_ids.dim() == 2 && local_ids.sizes() == local_vals.sizes(),
                "local_ids must match local_vals shape as CUDA int32");
    TORCH_CHECK(query_spans.is_cuda() && query_spans.is_contiguous() && query_spans.scalar_type() == at::kInt &&
                    query_spans.dim() == 2 && query_spans.size(1) == 3,
                "query_spans must be [B_cap, 3] CUDA int32");
    TORCH_CHECK(draft_tokens.is_cuda() && draft_tokens.is_contiguous() && draft_tokens.scalar_type() == at::kInt &&
                    draft_tokens.dim() == 2,
                "draft_tokens must be [B_cap, max_spec] CUDA int32");
    TORCH_CHECK(accepted_counts_out.is_cuda() && accepted_counts_out.is_contiguous() &&
                    accepted_counts_out.scalar_type() == at::kInt,
                "accepted_counts_out must be CUDA int32");
    TORCH_CHECK(next_tokens_out.is_cuda() && next_tokens_out.is_contiguous() &&
                    next_tokens_out.scalar_type() == at::kInt,
                "next_tokens_out must be CUDA int32");

    const std::int64_t row_cap = local_vals.size(0);
    const std::int64_t local_k = local_vals.size(1);
    const std::int64_t b_cap = query_spans.size(0);
    TORCH_CHECK(row_cap > 0 && local_k >= 1 && local_k <= 64 && b_cap > 0 && draft_tokens.size(0) >= b_cap &&
                    accepted_counts_out.numel() >= b_cap && next_tokens_out.numel() >= b_cap,
                "verify_accept_from_local_topk invalid shapes");

    const int device = local_vals.get_device();
    TORCH_CHECK(local_ids.get_device() == device && query_spans.get_device() == device &&
                    draft_tokens.get_device() == device && accepted_counts_out.get_device() == device &&
                    next_tokens_out.get_device() == device,
                "verify_accept_from_local_topk CUDA tensors must be on device ", device);
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    sm90::HeadExchangeView hx_view{};
    int dummy_begin = 0;
    bind_hx_for_tp(hx_handle, tp, 4, hx_view, dummy_begin);

    sm90::VerifyFromLocalTopKParams p{};
    p.local_vals = local_vals.data_ptr<float>();
    p.local_ids = local_ids.data_ptr<std::int32_t>();
    p.local_k = static_cast<std::int32_t>(local_k);
    p.request_count = resolve_device_count(device_req_count, device, static_cast<std::uint32_t>(b_cap),
                                           "device_req_count");
    p.request_capacity = static_cast<std::uint32_t>(b_cap);
    p.row_capacity = static_cast<std::uint32_t>(row_cap);
    p.query_spans = reinterpret_cast<const ctx::QuerySpan*>(query_spans.data_ptr<std::int32_t>());
    p.draft_tokens.data = draft_tokens.data_ptr<std::int32_t>();
    p.draft_tokens.row_stride = static_cast<std::size_t>(draft_tokens.size(1));
    p.temperatures = check_optional_f32_ptr(temperatures, device, b_cap, "temperatures");
    p.top_k = check_optional_i32_ptr(top_k, device, b_cap, "top_k");
    p.top_p = check_optional_f32_ptr(top_p, device, b_cap, "top_p");
    p.min_p = check_optional_f32_ptr(min_p, device, b_cap, "min_p");
    p.rng_seeds = check_optional_u64_ptr(rng_seed, device, b_cap, "rng_seed");
    p.rng_counters = check_optional_mutable_u64_ptr(rng_counter, device, b_cap, "rng_counter");
    p.accepted_counts = reinterpret_cast<std::uint32_t*>(accepted_counts_out.data_ptr<std::int32_t>());
    p.sampled_tokens = next_tokens_out.data_ptr<std::int32_t>();
    if (fallback_flags.has_value()) {
        const auto& ff = *fallback_flags;
        TORCH_CHECK(ff.is_cuda() && ff.get_device() == device && ff.is_contiguous() && ff.scalar_type() == at::kInt &&
                        ff.numel() >= b_cap + 1,
                    "fallback_flags must be contiguous CUDA int32 with numel >= B_cap + 1");
        p.fallback_flags = ff.data_ptr<std::int32_t>();
    }
    p.tp = static_cast<int>(tp);
    p.exchange = hx_view;
    check_cuda(sm90::verify_accept_from_local_topk(p, true, stream), "verify_accept_from_local_topk");
}

void sharded_token_logprob_impl(std::int64_t hx_handle, std::int64_t tp, const at::Tensor& sharded_logits,
                                const at::Tensor& token_ids, const at::Tensor& logprobs_out) {
    TORCH_CHECK(tp == 1 || tp == 2 || tp == 4 || tp == 8, "sharded_token_logprob: unsupported tp ", tp);
    TORCH_CHECK(sharded_logits.is_cuda() && sharded_logits.is_contiguous() &&
                    sharded_logits.scalar_type() == at::kFloat && sharded_logits.dim() == 2,
                "sharded_logits must be 2D contiguous CUDA float32");
    TORCH_CHECK(token_ids.is_cuda() && token_ids.is_contiguous() && token_ids.scalar_type() == at::kInt,
                "token_ids must be contiguous CUDA int32");
    TORCH_CHECK(logprobs_out.is_cuda() && logprobs_out.is_contiguous() && logprobs_out.scalar_type() == at::kFloat,
                "logprobs_out must be contiguous CUDA float32");

    const std::int64_t row_cap = sharded_logits.size(0);
    const std::int64_t width = sharded_logits.size(1);
    if (row_cap == 0) return;
    TORCH_CHECK(width > 0 && (width % 4) == 0 && token_ids.numel() >= row_cap && logprobs_out.numel() >= row_cap,
                "sharded_token_logprob shape mismatch");

    const int device = sharded_logits.get_device();
    TORCH_CHECK(token_ids.get_device() == device && logprobs_out.get_device() == device,
                "sharded_token_logprob CUDA tensors must be on device ", device);
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    sm90::HeadExchangeView hx_view{};
    int vocab_begin = 0;
    bind_hx_for_tp(hx_handle, tp, width, hx_view, vocab_begin);

    sm90::ShardedTokenLogprobParams p{};
    p.logits.data = sharded_logits.data_ptr<float>();
    p.logits.row_stride = static_cast<std::size_t>(width);
    p.logits.vocab_begin = vocab_begin;
    p.logits.width = static_cast<std::int32_t>(width);
    p.token_ids = token_ids.data_ptr<std::int32_t>();
    p.row_capacity = static_cast<std::uint32_t>(row_cap);
    p.logprobs_out = logprobs_out.data_ptr<float>();
    p.tp = static_cast<int>(tp);
    p.exchange = hx_view;
    check_cuda(sm90::sharded_token_logprob(p, true, stream), "sharded_token_logprob");
}

void sharded_token_logprob_topk_impl(
    std::int64_t hx_handle, std::int64_t tp, const at::Tensor& sharded_logits,
    const c10::optional<at::Tensor>& token_ids, std::int64_t top_k,
    const at::Tensor& logprobs_out,
    const c10::optional<at::Tensor>& top_logprobs_out,
    const c10::optional<at::Tensor>& top_ids_out,
    const c10::optional<at::Tensor>& query_spans,
    const c10::optional<at::Tensor>& row_requests,
    const c10::optional<at::Tensor>& draft_tokens,
    const c10::optional<at::Tensor>& accepted_counts,
    const c10::optional<at::Tensor>& next_tokens,
    const c10::optional<at::Tensor>& device_req_count,
    const c10::optional<at::Tensor>& req_score_mask) {
    TORCH_CHECK(tp == 1 || tp == 2 || tp == 4 || tp == 8,
                "sharded_token_logprob_topk: unsupported tp ", tp);
    TORCH_CHECK(top_k >= 0 && top_k <= static_cast<std::int64_t>(sm90::kHeadExchangeBulkMaxTopK),
                "sharded_token_logprob_topk: top_k out of range [0, 128]: ", top_k);
    TORCH_CHECK(sharded_logits.is_cuda() && sharded_logits.is_contiguous() &&
                    sharded_logits.scalar_type() == at::kFloat && sharded_logits.dim() == 2,
                "sharded_logits must be 2D contiguous CUDA float32");
    TORCH_CHECK(logprobs_out.is_cuda() && logprobs_out.is_contiguous() &&
                    logprobs_out.scalar_type() == at::kFloat,
                "logprobs_out must be contiguous CUDA float32");

    const std::int64_t row_cap = sharded_logits.size(0);
    const std::int64_t width = sharded_logits.size(1);
    if (row_cap == 0) return;
    TORCH_CHECK(width > 0 && (width % 4) == 0 && logprobs_out.numel() >= row_cap,
                "sharded_token_logprob_topk shape mismatch");

    const int device = sharded_logits.get_device();
    TORCH_CHECK(logprobs_out.get_device() == device,
                "logprobs_out must be on device ", device);
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    sm90::HeadExchangeView hx_view{};
    int vocab_begin = 0;
    bind_hx_for_tp(hx_handle, tp, width, hx_view, vocab_begin);

    sm90::ShardedTokenLogprobTopKParams p{};
    p.logits.data = sharded_logits.data_ptr<float>();
    p.logits.row_stride = static_cast<std::size_t>(width);
    p.logits.vocab_begin = vocab_begin;
    p.logits.width = static_cast<std::int32_t>(width);
    p.row_capacity = static_cast<std::uint32_t>(row_cap);
    p.top_k = static_cast<std::int32_t>(top_k);
    p.logprobs_out = logprobs_out.data_ptr<float>();
    p.tp = static_cast<int>(tp);
    p.exchange = hx_view;

    if (top_k > 0) {
        TORCH_CHECK(top_logprobs_out.has_value() && top_ids_out.has_value(),
                    "top_logprobs_out and top_ids_out are required when top_k > 0");
        const auto& tlp = *top_logprobs_out;
        const auto& tid = *top_ids_out;
        TORCH_CHECK(tlp.is_cuda() && tlp.get_device() == device && tlp.is_contiguous() &&
                        tlp.scalar_type() == at::kFloat && tlp.numel() >= row_cap * top_k,
                    "top_logprobs_out must be contiguous CUDA float32 with >= row_cap * top_k elements");
        TORCH_CHECK(tid.is_cuda() && tid.get_device() == device && tid.is_contiguous() &&
                        tid.scalar_type() == at::kInt && tid.numel() >= row_cap * top_k,
                    "top_ids_out must be contiguous CUDA int32 with >= row_cap * top_k elements");
        p.top_logprobs_out = tlp.data_ptr<float>();
        p.top_ids_out = tid.data_ptr<std::int32_t>();
    }

    if (query_spans.has_value()) {
        TORCH_CHECK(row_requests.has_value() && draft_tokens.has_value() &&
                        accepted_counts.has_value() && next_tokens.has_value(),
                    "Verify mode requires row_requests, draft_tokens, accepted_counts, next_tokens");
        const auto& qs = *query_spans;
        const auto& rr = *row_requests;
        const auto& dt = *draft_tokens;
        const auto& ac = *accepted_counts;
        const auto& nt = *next_tokens;
        TORCH_CHECK(qs.is_cuda() && qs.get_device() == device && qs.is_contiguous() &&
                        qs.scalar_type() == at::kInt && qs.dim() == 2 && qs.size(1) == 3,
                    "query_spans must be [req_cap, 3] contiguous CUDA int32");
        const std::int64_t b_cap = qs.size(0);
        TORCH_CHECK(b_cap > 0, "query_spans must be non-empty");
        TORCH_CHECK(rr.is_cuda() && rr.get_device() == device && rr.is_contiguous() &&
                        rr.scalar_type() == at::kInt && rr.numel() >= row_cap,
                    "row_requests must be contiguous CUDA int32 with >= row_cap elements");
        TORCH_CHECK(dt.is_cuda() && dt.get_device() == device && dt.is_contiguous() &&
                        dt.scalar_type() == at::kInt && dt.dim() == 2 && dt.size(0) >= b_cap,
                    "draft_tokens must be [>=req_cap, stride] contiguous CUDA int32");
        TORCH_CHECK(ac.is_cuda() && ac.get_device() == device && ac.is_contiguous() &&
                        ac.scalar_type() == at::kInt && ac.numel() >= b_cap,
                    "accepted_counts must be contiguous CUDA int32 with >= req_cap elements");
        TORCH_CHECK(nt.is_cuda() && nt.get_device() == device && nt.is_contiguous() &&
                        nt.scalar_type() == at::kInt && nt.numel() >= b_cap,
                    "next_tokens must be contiguous CUDA int32 with >= req_cap elements");
        p.request_capacity = static_cast<std::uint32_t>(b_cap);
        p.request_count = resolve_device_count(
            device_req_count, device, static_cast<std::uint32_t>(b_cap), "device_req_count");
        p.query_spans = reinterpret_cast<const ctx::QuerySpan*>(qs.data_ptr<std::int32_t>());
        p.row_requests = reinterpret_cast<const std::uint32_t*>(rr.data_ptr<std::int32_t>());
        p.draft_tokens.data = dt.data_ptr<std::int32_t>();
        p.draft_tokens.row_stride = static_cast<std::size_t>(dt.size(1));
        p.accepted_counts = reinterpret_cast<const std::uint32_t*>(ac.data_ptr<std::int32_t>());
        p.next_tokens = nt.data_ptr<std::int32_t>();
        if (req_score_mask.has_value()) {
            const auto& rsm = *req_score_mask;
            TORCH_CHECK(rsm.is_cuda() && rsm.get_device() == device && rsm.is_contiguous() &&
                            rsm.scalar_type() == at::kByte && rsm.numel() >= b_cap,
                        "req_score_mask must be contiguous CUDA uint8 with >= req_cap elements");
            p.req_score_mask = rsm.data_ptr<std::uint8_t>();
        }
    } else {
        TORCH_CHECK(token_ids.has_value(), "token_ids is required when query_spans is None");
        const auto& tids = *token_ids;
        TORCH_CHECK(tids.is_cuda() && tids.get_device() == device && tids.is_contiguous() &&
                        tids.scalar_type() == at::kInt && tids.numel() >= row_cap,
                    "token_ids must be contiguous CUDA int32 with >= row_cap elements");
        p.token_ids = tids.data_ptr<std::int32_t>();
    }

    check_cuda(sm90::sharded_token_logprob_topk(p, true, stream), "sharded_token_logprob_topk");
}

void scatter_mtp_workspace_state_impl(
    const at::Tensor& req_slot_ids, const c10::optional<at::Tensor>& device_req_count,
    const c10::optional<at::Tensor>& draft_tokens_src, const c10::optional<at::Tensor>& draft_tokens_dst,
    std::int64_t copy_width, const c10::optional<at::Tensor>& q_stats_src, const c10::optional<at::Tensor>& q_stats_dst,
    const c10::optional<at::Tensor>& q_logits_src, const c10::optional<at::Tensor>& q_logits_dst) {
    TORCH_CHECK(req_slot_ids.is_cuda() && req_slot_ids.is_contiguous() && req_slot_ids.scalar_type() == at::kInt,
                "req_slot_ids must be contiguous CUDA int32");
    const std::int64_t b_cap = req_slot_ids.numel();
    if (b_cap == 0) return;

    const int device = req_slot_ids.get_device();
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    sm90::ScatterMtpWorkspaceParams p{};
    p.req_slot_ids = req_slot_ids.data_ptr<std::int32_t>();
    p.request_count = resolve_device_count(device_req_count, device, static_cast<std::uint32_t>(b_cap),
                                           "device_req_count");
    p.request_capacity = static_cast<std::uint32_t>(b_cap);
    p.copy_width = static_cast<std::int32_t>(copy_width);
    if (draft_tokens_src.has_value() && draft_tokens_dst.has_value()) {
        const auto& s = *draft_tokens_src;
        const auto& d = *draft_tokens_dst;
        TORCH_CHECK(s.is_cuda() && s.get_device() == device && s.is_contiguous() && s.scalar_type() == at::kInt &&
                        s.dim() == 2,
                    "draft_tokens_src must be 2D CUDA int32 on device ", device);
        TORCH_CHECK(d.is_cuda() && d.get_device() == device && d.is_contiguous() && d.scalar_type() == at::kInt &&
                        d.dim() == 2,
                    "draft_tokens_dst must be 2D CUDA int32 on device ", device);
        p.draft_tokens_src = s.data_ptr<std::int32_t>();
        p.draft_tokens_dst = d.data_ptr<std::int32_t>();
        p.draft_src_stride = static_cast<std::int32_t>(s.size(1));
        p.draft_dst_stride = static_cast<std::int32_t>(d.size(1));
    }
    if (q_stats_src.has_value() && q_stats_dst.has_value()) {
        const auto& s = *q_stats_src;
        const auto& d = *q_stats_dst;
        TORCH_CHECK(s.is_cuda() && s.get_device() == device && s.is_contiguous() && s.scalar_type() == at::kFloat,
                    "q_stats_src must be contiguous CUDA float32 on device ", device);
        TORCH_CHECK(d.is_cuda() && d.get_device() == device && d.is_contiguous() && d.scalar_type() == at::kFloat,
                    "q_stats_dst must be contiguous CUDA float32 on device ", device);
        p.q_stats_src = s.data_ptr<float>();
        p.q_stats_dst = d.data_ptr<float>();
    }
    if (q_logits_src.has_value() && q_logits_dst.has_value()) {
        const auto& s = *q_logits_src;
        const auto& d = *q_logits_dst;
        TORCH_CHECK(s.is_cuda() && s.get_device() == device && s.is_contiguous() && s.scalar_type() == at::kFloat,
                    "q_logits_src must be contiguous CUDA float32 on device ", device);
        TORCH_CHECK(d.is_cuda() && d.get_device() == device && d.is_contiguous() && d.scalar_type() == at::kFloat &&
                        d.dim() == 3,
                    "q_logits_dst must be 3D [max_seqs, 5, W] contiguous CUDA float32 on device ", device);
        p.q_logits_src = s.data_ptr<float>();
        p.q_logits_dst = d.data_ptr<float>();
        p.local_vocab_width = static_cast<std::int32_t>(d.size(2));
    }
    check_cuda(sm90::scatter_mtp_workspace_state(p, stream), "scatter_mtp_workspace_state");
}

void gather_q_logits_from_slab_impl(const at::Tensor& req_slot_ids, const c10::optional<at::Tensor>& device_req_count,
                                    const at::Tensor& q_logits_slab, const at::Tensor& q_logits_dst,
                                    std::int64_t dst_steps) {
    TORCH_CHECK(req_slot_ids.is_cuda() && req_slot_ids.is_contiguous() && req_slot_ids.scalar_type() == at::kInt,
                "req_slot_ids must be contiguous CUDA int32");
    TORCH_CHECK(q_logits_slab.is_cuda() && q_logits_slab.is_contiguous() && q_logits_slab.scalar_type() == at::kFloat &&
                    q_logits_slab.dim() == 3,
                "q_logits_slab must be 3D [max_seqs, src_steps, W] CUDA float32");
    TORCH_CHECK(q_logits_dst.is_cuda() && q_logits_dst.is_contiguous() && q_logits_dst.scalar_type() == at::kFloat,
                "q_logits_dst must be contiguous CUDA float32");
    const std::int64_t b_cap = req_slot_ids.numel();
    if (b_cap == 0) return;

    const std::int64_t src_steps = q_logits_slab.size(1);
    const std::int64_t eff_dst_steps =
        (dst_steps > 0) ? dst_steps : ((q_logits_dst.dim() == 3) ? q_logits_dst.size(1) : src_steps);
    TORCH_CHECK(src_steps > 0 && eff_dst_steps > 0, "gather_q_logits_from_slab: steps must be > 0");

    const int device = req_slot_ids.get_device();
    TORCH_CHECK(q_logits_slab.get_device() == device && q_logits_dst.get_device() == device,
                "gather_q_logits_from_slab CUDA tensors must be on device ", device);
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    sm90::GatherQLogitsSlabParams p{};
    p.req_slot_ids = req_slot_ids.data_ptr<std::int32_t>();
    p.request_count = resolve_device_count(device_req_count, device, static_cast<std::uint32_t>(b_cap),
                                           "device_req_count");
    p.request_capacity = static_cast<std::uint32_t>(b_cap);
    p.q_logits_slab = q_logits_slab.data_ptr<float>();
    p.q_logits_dst = q_logits_dst.data_ptr<float>();
    p.local_vocab_width = static_cast<std::int32_t>(q_logits_slab.size(2));
    p.src_steps = static_cast<std::int32_t>(src_steps);
    p.dst_steps = static_cast<std::int32_t>(eff_dst_steps);
    check_cuda(sm90::gather_q_logits_from_slab(p, stream), "gather_q_logits_from_slab");
}

}  // namespace

void register_spec_ops(torch::Library& m) {
    // HX multi-rank exchange lifecycle.
    m.def("hx_create(int rank, int tp, int row_capacity, bool use_ipc) -> int");
    m.def("hx_export_blob(int handle) -> Tensor");
    m.def("hx_import_blobs(int handle, Tensor all_blobs) -> ()");
    m.def("hx_prepare(int handle) -> ()");
    m.def("hx_close(int handle) -> ()");

    m.impl("hx_create", &hx_create_impl);
    m.impl("hx_export_blob", &hx_export_blob_impl);
    m.impl("hx_import_blobs", &hx_import_blobs_impl);
    m.impl("hx_prepare", &hx_prepare_impl);
    m.impl("hx_close", &hx_close_impl);

    // 5-step fused Markov drafting.
    m.def("markov_prepare(int tp, bool temperature) -> int");
    m.def("markov_q_workspace_bytes(int capacity) -> int");
    m.def("markov_local_workspace_bytes(int capacity) -> int");
    m.def(
        "markov_draft_step(int plan_handle, int hx_handle, Tensor base_logits, Tensor w1, Tensor w2, Tensor anchors, "
        "Tensor? device_req_count, Tensor? temperatures, Tensor? draft_temperatures, Tensor? rng_seed, "
        "Tensor? rng_counter, Tensor? anchor_positions, bool skip_last_proposal, Tensor draft_tokens_out, "
        "Tensor? q_stats_out, Tensor? q_logits_out, Tensor? q_workspace, int active_steps=0, "
        "Tensor? q_logits_slot_ids=None, Tensor? dynamic_banned_tokens=None, Tensor? forced_draft_tokens=None, "
        "Tensor? pinned_draft_out=None, Tensor? pinned_draft_ready_seq=None, Tensor? draft_step_seq_dev=None, "
        "Tensor? step0_grammar_bitmask=None, bool step0_bitmask_is_sharded=True, "
        "Tensor? step0_grammar_active=None, int grammar_bitmask_steps=1, "
        "Tensor? pinned_draft_ring_slot_idx_dev=None, int pinned_draft_ring_slots=1, "
        "int pinned_draft_ring_max_reqs=0, int pinned_draft_ready_seq_slot_stride=1, "
        "Tensor? constraint_requests=None, Tensor? constraint_forced=None, "
        "Tensor? top_k=None, Tensor? top_p=None, Tensor? min_p=None) -> ()");
    m.def(
        "publish_draft_ready(Tensor draft_tokens, Tensor? req_count, Tensor? pinned_draft_out, "
        "Tensor? pinned_draft_ready_seq, Tensor? draft_step_seq_dev) -> ()");
    m.def(
        "publish_draft_ready_ring(Tensor draft_tokens, Tensor? req_count, Tensor pinned_draft_ring, "
        "int ring_max_reqs, Tensor pinned_ready_seq_ring, int ready_seq_slot_stride, "
        "Tensor ring_slot_idx_dev, int num_slots, Tensor draft_step_seq_dev, bool pdl=True) -> ()");

    m.impl("markov_prepare", &markov_prepare_impl);
    m.impl("markov_q_workspace_bytes", &markov_q_workspace_bytes_impl);
    m.impl("markov_local_workspace_bytes", &markov_local_workspace_bytes_impl);
    m.impl("markov_draft_step", &markov_draft_step_impl);
    m.impl("publish_draft_ready", &publish_draft_ready_impl);
    m.impl("publish_draft_ready_ring", &publish_draft_ready_ring_impl);

    // Target verify accept & residual resampling.
    m.def(
        "verify_accept_step(int hx_handle, int tp, Tensor target_logits, Tensor query_spans, Tensor draft_tokens, "
        "Tensor? device_req_count, Tensor? temperatures, Tensor? draft_temperatures, Tensor? rng_seed, "
        "Tensor? rng_counter, Tensor? q_stats, Tensor? q_logits, Tensor accepted_counts_out, "
        "Tensor next_tokens_out) -> ()");
    m.impl("verify_accept_step", &verify_accept_step_impl);

    // Sharded Decode/Prefill sampling.
    m.def(
        "sample_decode_step(int hx_handle, int tp, Tensor logits, Tensor? device_row_count, Tensor? temperatures, "
        "Tensor? rng_seed, Tensor? rng_counter, Tensor? positions, Tensor tokens_out) -> ()");
    m.impl("sample_decode_step", &sample_decode_step_impl);

    // Local-shard logits preprocessing (banned tokens / grammar bitmask / penalties).
    m.def(
        "apply_logits_mask_penalties_sharded(Tensor logits, int vocab_begin, Tensor? device_row_count, "
        "Tensor? row_requests, Tensor? query_spans, Tensor? draft_tokens, Tensor? banned_tokens, "
        "float banned_fill_value, Tensor? grammar_bitmask, bool bitmask_is_sharded, bool bitmask_per_row, "
        "Tensor? grammar_active, Tensor? repetition_penalties, Tensor? presence_penalties, "
        "Tensor? frequency_penalties, Tensor? prompt_bitmask, bool prompt_bitmask_is_sharded, "
        "Tensor? gen_counts, Tensor? device_banned_count=None) -> ()");
    m.impl("apply_logits_mask_penalties_sharded", &apply_logits_mask_penalties_sharded_impl);

    // Sharded HX filtered Decode/Prefill sampling (top_k / top_p / min_p + fused grammar / dynamic ban / fence).
    m.def(
        "sample_decode_filtered_step(int hx_handle, int tp, Tensor logits, Tensor? device_row_count, "
        "Tensor? row_requests, Tensor? temperatures, Tensor? top_k, Tensor? top_p, Tensor? min_p, "
        "Tensor? rng_seed, Tensor? rng_counter, Tensor? positions, Tensor tokens_out, "
        "Tensor? filtered_probs_out=None, Tensor? grammar_bitmask=None, bool bitmask_is_sharded=True, "
        "bool bitmask_per_row=True, Tensor? grammar_active=None, Tensor? forced_tokens=None, "
        "Tensor? dynamic_banned_tokens=None, Tensor? bitmask_ready_seq=None, int bitmask_expected_seq=0, "
        "Tensor? bitmask_expected_seq_dev=None, Tensor? any_grammar_active_dev=None, "
        "Tensor? grammar_row_map=None) -> ()");
    m.impl("sample_decode_filtered_step", &sample_decode_filtered_step_impl);

    // Sharded HX filtered SpecVerify (top_k / top_p / min_p + fused grammar / dynamic ban / fence / trigger guard).
    m.def(
        "verify_accept_filtered_step(int hx_handle, int tp, Tensor target_logits, Tensor query_spans, "
        "Tensor draft_tokens, Tensor? device_req_count, Tensor? temperatures, Tensor? draft_temperatures, "
        "Tensor? top_k, Tensor? top_p, Tensor? min_p, Tensor? rng_seed, Tensor? rng_counter, "
        "Tensor? q_stats, Tensor? q_logits, Tensor accepted_counts_out, Tensor next_tokens_out, "
        "Tensor? q_logits_slot_ids=None, bool draft_includes_bonus=False, Tensor? grammar_bitmask=None, "
        "bool bitmask_is_sharded=True, bool bitmask_per_row=True, Tensor? grammar_active=None, "
        "Tensor? forced_tokens=None, Tensor? dynamic_banned_tokens=None, Tensor? bitmask_ready_seq=None, "
        "int bitmask_expected_seq=0, Tensor? bitmask_expected_seq_dev=None, Tensor? any_grammar_active_dev=None, "
        "Tensor? trigger_guard_tokens=None, Tensor? trigger_fired_out=None, Tensor? grammar_row_map=None, "
        "Tensor? active_req_mask=None) -> ()");
    m.impl("verify_accept_filtered_step", &verify_accept_filtered_step_impl);

    // 1-CTA grammar bitmask acquire gatekeeper & device ring staging.
    m.def(
        "wait_grammar_bitmask_ready(int hx_handle, int tp, Tensor? bitmask_ready_seq, "
        "int bitmask_expected_seq=0, Tensor? bitmask_expected_seq_dev=None, "
        "Tensor? any_grammar_active_dev=None, bool pdl=True) -> ()");
    m.impl("wait_grammar_bitmask_ready", &wait_grammar_bitmask_ready_impl);

    m.def(
        "stage_grammar_bitmask_to_device(int hx_handle, int tp, Tensor? bitmask_src, "
        "Tensor? grammar_active_src, Tensor? forced_tokens_src, Tensor? bitmask_dst, "
        "Tensor? grammar_active_dst, Tensor? forced_tokens_dst, Tensor? row_index_map=None, "
        "Tensor? row_count=None, Tensor? bitmask_ready_seq=None, int bitmask_expected_seq=0, "
        "Tensor? bitmask_expected_seq_dev=None, Tensor? any_grammar_active_dev=None, "
        "Tensor? any_grammar_active_dst=None, bool pdl=True) -> ()");
    m.impl("stage_grammar_bitmask_to_device", &stage_grammar_bitmask_to_device_impl);

    // HX greedy argmax merge & fused greedy Verify from local argmax.
    m.def(
        "hx_merge_row_argmax(int hx_handle, int tp, Tensor local_vals, Tensor local_ids, "
        "Tensor? device_row_count, Tensor tokens_out) -> ()");
    m.impl("hx_merge_row_argmax", &hx_merge_row_argmax_impl);

    m.def(
        "verify_greedy_from_argmax(int hx_handle, int tp, Tensor local_vals, Tensor local_ids, "
        "Tensor query_spans, Tensor draft_tokens, Tensor? device_req_count, Tensor? rng_counter, "
        "Tensor accepted_counts_out, Tensor next_tokens_out) -> ()");
    m.impl("verify_greedy_from_argmax", &verify_greedy_from_argmax_impl);
    m.def(
        "verify_accept_from_local_topk(int hx_handle, int tp, Tensor local_vals, Tensor local_ids, "
        "Tensor query_spans, Tensor draft_tokens, Tensor? device_req_count, "
        "Tensor? temperatures, Tensor? top_k, Tensor? top_p, Tensor? min_p, "
        "Tensor? rng_seed, Tensor? rng_counter, "
        "Tensor(a!) accepted_counts_out, Tensor(b!) next_tokens_out, Tensor? fallback_flags=None) -> ()");
    m.impl("verify_accept_from_local_topk", &verify_accept_from_local_topk_impl);

    // HX distributed LSE sharded token logprob & fused top-k scores.
    m.def(
        "sharded_token_logprob(int hx_handle, int tp, Tensor sharded_logits, Tensor token_ids, "
        "Tensor logprobs_out) -> ()");
    m.impl("sharded_token_logprob", &sharded_token_logprob_impl);

    m.def(
        "sharded_token_logprob_topk(int hx_handle, int tp, Tensor sharded_logits, "
        "Tensor? token_ids, int top_k, Tensor logprobs_out, "
        "Tensor? top_logprobs_out=None, Tensor? top_ids_out=None, "
        "Tensor? query_spans=None, Tensor? row_requests=None, Tensor? draft_tokens=None, "
        "Tensor? accepted_counts=None, Tensor? next_tokens=None, "
        "Tensor? device_req_count=None, Tensor? req_score_mask=None) -> ()");
    m.impl("sharded_token_logprob_topk", &sharded_token_logprob_topk_impl);

    // In-graph MTP scatter & Verify q_logits slab gather.
    m.def(
        "scatter_mtp_workspace_state(Tensor req_slot_ids, Tensor? device_req_count, Tensor? draft_tokens_src, "
        "Tensor? draft_tokens_dst, int copy_width, Tensor? q_stats_src, Tensor? q_stats_dst, "
        "Tensor? q_logits_src, Tensor? q_logits_dst) -> ()");
    m.impl("scatter_mtp_workspace_state", &scatter_mtp_workspace_state_impl);

    m.def(
        "gather_q_logits_from_slab(Tensor req_slot_ids, Tensor? device_req_count, Tensor q_logits_slab, "
        "Tensor q_logits_dst, int dst_steps=0) -> ()");
    m.impl("gather_q_logits_from_slab", &gather_q_logits_from_slab_impl);
}

}  // namespace keel_deepseek_v41
