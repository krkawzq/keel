// PyTorch custom operator bindings for SM90a mHC junction, fused Engram gate,
// and multi-process TP4/TP8 CUDA IPC (Oneshot Lamport + Exchange) communication.

#include "common/keel_deepseek_v41_contract.h"
#include "mhc/mhc_comm_context.h"
#include "mhc/mhc_k5_prequant.h"
#include "mhc/mhc_kernels.h"
#include "mhc/mhc_types.h"
#include "mhc/p2p_dma_allgather.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <torch/library.h>
#include <torch/types.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <tuple>
#include <unordered_map>

namespace keel_deepseek_v41 {

namespace {
thread_local int g_tbo_reserve_sms = 0;
thread_local int g_tbo_comm_ctas = 0;
thread_local int g_mhc_mixes_slot = 0;
}  // namespace

int get_tbo_reserve_sms() { return g_tbo_reserve_sms; }
void set_tbo_reserve_sms(int reserve_sms) { g_tbo_reserve_sms = (reserve_sms > 0) ? reserve_sms : 0; }
int get_tbo_comm_ctas() { return g_tbo_comm_ctas; }
void set_tbo_comm_ctas(int comm_ctas) { g_tbo_comm_ctas = (comm_ctas > 0) ? comm_ctas : 0; }

namespace {

using namespace keel_deepseek_v41::mhc;

void check_cuda(cudaError_t status, const char* what) {
    TORCH_CHECK(status == cudaSuccess, what, " failed: ", cudaGetErrorString(status));
}

// ------------------------------------------------------------ Comm Registry

struct MhcCommRegistry {
    std::mutex mu;
    std::int64_t next_handle = 1;
    std::unordered_map<std::int64_t, std::shared_ptr<MhcCommBundle>> entries;
};

MhcCommRegistry& comm_registry() {
    static auto* reg = new MhcCommRegistry();
    return *reg;
}

struct P2pDmaRegistry {
    std::mutex mu;
    std::int64_t next_handle = 1;
    std::unordered_map<std::int64_t, std::shared_ptr<P2pDmaAllGatherContext>> entries;
};

P2pDmaRegistry& p2p_dma_registry() {
    static auto* reg = new P2pDmaRegistry();
    return *reg;
}

std::shared_ptr<P2pDmaAllGatherContext> get_p2p_dma(std::int64_t handle) {
    auto& reg = p2p_dma_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    auto it = reg.entries.find(handle);
    TORCH_CHECK(it != reg.entries.end() && it->second != nullptr, "invalid p2p_dma handle: ", handle);
    return it->second;
}

// ------------------------------------------------------------ Side-Stream hc_mixes State

struct MhcSideStreamState {
    bool mixes_pending = false;
    bool deferred_pending = false;
    MhcMixesParams deferred_mp{};
    at::Tensor deferred_act;
    at::Tensor deferred_post;
    at::Tensor deferred_res;
    at::Tensor deferred_pre;
    at::Tensor deferred_hc_fn;
    at::Tensor deferred_hc_scale;
    at::Tensor deferred_hc_base;
    c10::cuda::CUDAStream mixes_stream = c10::cuda::getDefaultCUDAStream();
    cudaEvent_t ev_res_ready = nullptr;
    cudaEvent_t ev_mixes_done = nullptr;

    ~MhcSideStreamState() {
        if (ev_res_ready) cudaEventDestroy(ev_res_ready);
        if (ev_mixes_done) cudaEventDestroy(ev_mixes_done);
    }
};

constexpr int kMaxSideDevices = 64;
constexpr int kNumSideSlots = 2;

MhcSideStreamState& get_side_state_slot(int device, int slot) {
    // A split launch and its join belong to the same executor thread. Two slots
    // allow Stage-1 TBO microbatches A and B to overlap independent mhc_mixes
    // side-stream launches without cross-microbatch event serialization.
    static thread_local std::array<std::array<std::unique_ptr<MhcSideStreamState>, kNumSideSlots>, kMaxSideDevices>
        states;
    TORCH_CHECK(device >= 0 && device < kMaxSideDevices, "invalid CUDA device index: ", device);
    const int s = (slot & 1);
    auto& state = states[device][s];
    if (!state) {
        c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
        auto st = std::make_unique<MhcSideStreamState>();
        if (s == 0 || !states[device][0]) {
            st->mixes_stream = c10::cuda::getStreamFromPool(false, static_cast<c10::DeviceIndex>(device));
        } else {
            st->mixes_stream = states[device][0]->mixes_stream;
        }
        check_cuda(cudaEventCreateWithFlags(&st->ev_res_ready, cudaEventDisableTiming),
                   "cudaEventCreateWithFlags(ev_res_ready)");
        check_cuda(cudaEventCreateWithFlags(&st->ev_mixes_done, cudaEventDisableTiming),
                   "cudaEventCreateWithFlags(ev_mixes_done)");
        state = std::move(st);
    }
    return *state;
}

MhcSideStreamState& get_side_state(int device) { return get_side_state_slot(device, g_mhc_mixes_slot); }

void sync_pending_mixes_slot(int device, int slot, cudaStream_t main_stream) {
    auto& st = get_side_state_slot(device, slot);
    if (st.deferred_pending) {
        MhcMixesParams mp = st.deferred_mp;
        at::Tensor act = std::move(st.deferred_act);
        at::Tensor post_out = std::move(st.deferred_post);
        at::Tensor res_out = std::move(st.deferred_res);
        at::Tensor pre_out = std::move(st.deferred_pre);
        at::Tensor hc_fn = std::move(st.deferred_hc_fn);
        at::Tensor hc_scale = std::move(st.deferred_hc_scale);
        at::Tensor hc_base = std::move(st.deferred_hc_base);
        st.deferred_pending = false;
        check_cuda(launch_mhc_mixes(mp, main_stream), "launch_mhc_mixes(deferred_fallback)");
    }
    if (st.mixes_pending) {
        check_cuda(cudaStreamWaitEvent(main_stream, st.ev_mixes_done, 0),
                   "cudaStreamWaitEvent(main_stream, ev_mixes_done)");
        st.mixes_pending = false;
    }
}

void sync_pending_mixes(int device, cudaStream_t main_stream) {
    sync_pending_mixes_slot(device, g_mhc_mixes_slot, main_stream);
}

void dispatch_side_mixes(int device, cudaStream_t main_stream, MhcMixesParams mp,
                         const at::Tensor& act, const at::Tensor& post_out, const at::Tensor& res_out,
                         const at::Tensor& pre_out) {
    mp.low_contention = true;
    auto& st = get_side_state(device);
    check_cuda(cudaEventRecord(st.ev_res_ready, main_stream), "cudaEventRecord(ev_res_ready)");
    check_cuda(cudaStreamWaitEvent(st.mixes_stream.stream(), st.ev_res_ready, 0),
               "cudaStreamWaitEvent(mixes_stream, ev_res_ready)");
    // Record stream only on dynamic activation/output tensors; hc_fn/hc_scale/hc_base are
    // persistent model parameters whose lifetime outlives the step.
    c10::cuda::CUDACachingAllocator::recordStream(act.storage().data_ptr(), st.mixes_stream);
    c10::cuda::CUDACachingAllocator::recordStream(post_out.storage().data_ptr(), st.mixes_stream);
    c10::cuda::CUDACachingAllocator::recordStream(res_out.storage().data_ptr(), st.mixes_stream);
    c10::cuda::CUDACachingAllocator::recordStream(pre_out.storage().data_ptr(), st.mixes_stream);
    check_cuda(launch_mhc_mixes(mp, st.mixes_stream.stream()), "launch_mhc_mixes(side)");
    check_cuda(cudaEventRecord(st.ev_mixes_done, st.mixes_stream.stream()), "cudaEventRecord(ev_mixes_done)");
    st.mixes_pending = true;
}

void stage_deferred_mixes(int device, MhcMixesParams mp, const at::Tensor& act, const at::Tensor& post_out,
                          const at::Tensor& res_out, const at::Tensor& pre_out, const at::Tensor& hc_fn,
                          const at::Tensor& hc_scale, const at::Tensor& hc_base) {
    mp.low_contention = true;
    auto& st = get_side_state(device);
    st.deferred_mp = mp;
    st.deferred_act = act;
    st.deferred_post = post_out;
    st.deferred_res = res_out;
    st.deferred_pre = pre_out;
    st.deferred_hc_fn = hc_fn;
    st.deferred_hc_scale = hc_scale;
    st.deferred_hc_base = hc_base;
    st.deferred_pending = true;
}

void mhc_launch_deferred_mixes_impl() {
    int device = -1;
    check_cuda(cudaGetDevice(&device), "cudaGetDevice");
    auto& st = get_side_state(device);
    if (!st.deferred_pending) {
        return;
    }
    cudaStream_t main_stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device)).stream();
    MhcMixesParams mp = st.deferred_mp;
    at::Tensor act = std::move(st.deferred_act);
    at::Tensor post_out = std::move(st.deferred_post);
    at::Tensor res_out = std::move(st.deferred_res);
    at::Tensor pre_out = std::move(st.deferred_pre);
    at::Tensor hc_fn = std::move(st.deferred_hc_fn);
    at::Tensor hc_scale = std::move(st.deferred_hc_scale);
    at::Tensor hc_base = std::move(st.deferred_hc_base);
    st.deferred_pending = false;
    c10::cuda::CUDACachingAllocator::recordStream(hc_fn.storage().data_ptr(), st.mixes_stream);
    c10::cuda::CUDACachingAllocator::recordStream(hc_scale.storage().data_ptr(), st.mixes_stream);
    c10::cuda::CUDACachingAllocator::recordStream(hc_base.storage().data_ptr(), st.mixes_stream);
    dispatch_side_mixes(device, main_stream, mp, act, post_out, res_out, pre_out);
}

bool mhc_has_deferred_mixes_impl() {
    int device = -1;
    check_cuda(cudaGetDevice(&device), "cudaGetDevice");
    return get_side_state(device).deferred_pending;
}

bool is_bf16_split_fn(const at::Tensor& hc_fn) {
    return hc_fn.dim() == 3 && hc_fn.scalar_type() == at::kBFloat16;
}

bool is_packed_fn(const at::Tensor& hc_fn) {
    return hc_fn.scalar_type() == at::kHalf || is_bf16_split_fn(hc_fn);
}

std::int64_t hc_fn_cols(const at::Tensor& hc_fn) {
    return (hc_fn.dim() == 3) ? hc_fn.size(2) : hc_fn.size(1);
}

void bind_hc_fn_to_mixes(MhcMixesParams& mp, const at::Tensor& hc_fn) {
    if (is_bf16_split_fn(hc_fn)) {
        mp.hc_fn = nullptr;
        mp.hc_fn_f16 = nullptr;
        mp.hc_fn_bf16_split = reinterpret_cast<const Bf16Bits*>(hc_fn.data_ptr());
    } else if (hc_fn.scalar_type() == at::kHalf) {
        mp.hc_fn = nullptr;
        mp.hc_fn_f16 = reinterpret_cast<const std::uint16_t*>(hc_fn.data_ptr());
        mp.hc_fn_bf16_split = nullptr;
    } else {
        mp.hc_fn = hc_fn.data_ptr<float>();
        mp.hc_fn_f16 = nullptr;
        mp.hc_fn_bf16_split = nullptr;
    }
}

void mhc_sync_mixes_impl() {
    int device = -1;
    check_cuda(cudaGetDevice(&device), "cudaGetDevice");
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device)).stream();
    sync_pending_mixes(device, stream);
}

void mhc_sync_all_mixes_impl() {
    int device = -1;
    check_cuda(cudaGetDevice(&device), "cudaGetDevice");
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device)).stream();
    for (int s = 0; s < kNumSideSlots; ++s) {
        sync_pending_mixes_slot(device, s, stream);
    }
}

void mhc_set_mixes_slot_impl(std::int64_t slot) { g_mhc_mixes_slot = static_cast<int>(slot & 1); }

void mhc_set_tbo_sm_budget_impl(std::int64_t reserve_sms, std::int64_t comm_ctas) {
    set_tbo_reserve_sms(static_cast<int>(reserve_sms));
    set_tbo_comm_ctas(static_cast<int>(comm_ctas));
}

std::shared_ptr<MhcCommBundle> get_comm_bundle(std::int64_t handle) {
    auto& reg = comm_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    auto it = reg.entries.find(handle);
    TORCH_CHECK(it != reg.entries.end(), "invalid mhc comm_handle: ", handle);
    return it->second;
}

// ------------------------------------------------------------ Validation helpers

void check_aligned(const at::Tensor& t, std::size_t align, const char* op, const char* arg) {
    if (t.numel() == 0) return;
    TORCH_CHECK((reinterpret_cast<std::uintptr_t>(t.data_ptr()) & (align - 1u)) == 0u,
                op, ": ", arg, " must be ", align, "-byte aligned");
}

std::size_t tensor_span_bytes(const at::Tensor& t) {
    if (t.numel() == 0) return 0u;
    std::size_t max_off = 0u;
    for (std::int64_t d = 0; d < t.dim(); ++d) {
        max_off += static_cast<std::size_t>(t.size(d) - 1) * static_cast<std::size_t>(t.stride(d));
    }
    return (max_off + 1u) * static_cast<std::size_t>(t.element_size());
}

bool tensor_ranges_overlap(const at::Tensor& a, const at::Tensor& b) {
    const std::size_t a_bytes = tensor_span_bytes(a);
    const std::size_t b_bytes = tensor_span_bytes(b);
    if (a_bytes == 0u || b_bytes == 0u) return false;
    const auto a_lo = reinterpret_cast<std::uintptr_t>(a.data_ptr());
    const auto a_hi = a_lo + a_bytes;
    const auto b_lo = reinterpret_cast<std::uintptr_t>(b.data_ptr());
    const auto b_hi = b_lo + b_bytes;
    return a_lo < b_hi && b_lo < a_hi;
}

struct ActiveTensorSpan {
    const char* name;
    std::uintptr_t lo;
    std::uintptr_t hi;
    bool is_write;
};

template <std::size_t Capacity>
class TensorOverlapChecker {
public:
    void add(const char* name, const at::Tensor& t, bool is_write) {
        const std::size_t bytes = tensor_span_bytes(t);
        if (bytes == 0u) return;
        const auto lo = reinterpret_cast<std::uintptr_t>(t.data_ptr());
        TORCH_CHECK(count_ < Capacity, "internal: TensorOverlapChecker capacity exceeded");
        spans_[count_++] = ActiveTensorSpan{name, lo, lo + bytes, is_write};
    }

    void add_opt(const char* name, const c10::optional<at::Tensor>& opt, bool is_write) {
        if (opt.has_value() && opt->defined()) {
            add(name, *opt, is_write);
        }
    }

    void check_all(const char* op) const {
        for (std::size_t i = 0; i < count_; ++i) {
            for (std::size_t j = i + 1; j < count_; ++j) {
                if (!spans_[i].is_write && !spans_[j].is_write) continue;
                if (spans_[i].lo < spans_[j].hi && spans_[j].lo < spans_[i].hi) {
                    TORCH_CHECK(false, op, ": ", spans_[i].name, " must not overlap ", spans_[j].name);
                }
            }
        }
    }

private:
    std::array<ActiveTensorSpan, Capacity> spans_{};
    std::size_t count_ = 0;
};

void validate_common_weights(const at::Tensor& hc_fn, const at::Tensor& hc_scale, const at::Tensor& hc_base,
                             const at::Tensor& norm_weight, int device, std::int64_t expected_fn_cols,
                             bool allow_both_fn_cols) {
    const bool bf16_split = is_bf16_split_fn(hc_fn);
    TORCH_CHECK(hc_fn.is_cuda() && hc_fn.is_contiguous() &&
                    (hc_fn.scalar_type() == at::kFloat || hc_fn.scalar_type() == at::kHalf || bf16_split),
                "hc_fn must be contiguous CUDA float32 [24, K], float16 [24, K], or pre-split bfloat16 [2, 24, K]");
    TORCH_CHECK(hc_fn.get_device() == device, "hc_fn device mismatch");
    if (bf16_split) {
        TORCH_CHECK(hc_fn.dim() == 3 && hc_fn.size(0) == 2 && hc_fn.size(1) == kMix,
                    "pre-split hc_fn must have shape [2, 24, K]");
    } else {
        TORCH_CHECK(hc_fn.dim() == 2 && hc_fn.size(0) == kMix, "hc_fn must have shape [24, K]");
    }
    const std::int64_t fn_cols = hc_fn_cols(hc_fn);
    if (allow_both_fn_cols) {
        TORCH_CHECK(fn_cols == kHidden || fn_cols == kFlat,
                    "hc_fn must have shape [24, 5120] or [24, 20480]");
    } else {
        TORCH_CHECK(fn_cols == expected_fn_cols, "hc_fn must have shape [24, ", expected_fn_cols, "]");
    }
    check_aligned(hc_fn, 16u, "mhc", "hc_fn");

    TORCH_CHECK(hc_scale.is_cuda() && hc_scale.is_contiguous() && hc_scale.scalar_type() == at::kFloat,
                "hc_scale must be contiguous CUDA float32");
    TORCH_CHECK(hc_scale.get_device() == device && hc_scale.numel() == 3, "hc_scale must have 3 elements on device");
    check_aligned(hc_scale, 4u, "mhc", "hc_scale");

    TORCH_CHECK(hc_base.is_cuda() && hc_base.is_contiguous() && hc_base.scalar_type() == at::kFloat,
                "hc_base must be contiguous CUDA float32");
    TORCH_CHECK(hc_base.get_device() == device && hc_base.numel() == kMix, "hc_base must have 24 elements on device");
    check_aligned(hc_base, 4u, "mhc", "hc_base");

    TORCH_CHECK(norm_weight.is_cuda() && norm_weight.is_contiguous(), "norm_weight must be contiguous CUDA tensor");
    TORCH_CHECK(norm_weight.scalar_type() == at::kBFloat16 || norm_weight.scalar_type() == at::kFloat,
                "norm_weight must be bfloat16 or float32");
    TORCH_CHECK(norm_weight.get_device() == device && norm_weight.numel() == kHidden,
                "norm_weight must have 5120 elements on device");
    check_aligned(norm_weight, 16u, "mhc", "norm_weight");
}

void validate_post_mix(const at::Tensor& post_mix, std::int64_t rows, int device) {
    TORCH_CHECK(post_mix.is_cuda() && post_mix.is_contiguous() && post_mix.scalar_type() == at::kFloat,
                "post_mix must be contiguous CUDA float32");
    TORCH_CHECK(post_mix.get_device() == device, "post_mix device mismatch");
    const bool ok_2d = (post_mix.dim() == 2 && post_mix.size(0) == rows && post_mix.size(1) == kStreams);
    const bool ok_3d =
        (post_mix.dim() == 3 && post_mix.size(0) == rows && post_mix.size(1) == kStreams && post_mix.size(2) == 1);
    TORCH_CHECK(ok_2d || ok_3d, "post_mix must have shape [T, 4] or [T, 4, 1]");
    check_aligned(post_mix, 16u, "mhc", "post_mix");
}

void validate_and_bind_engram(MhcPostPreParams& p, std::int64_t rows, int device,
                              const c10::optional<at::Tensor>& engram_kv,
                              const c10::optional<at::Tensor>& engram_q_weight,
                              const c10::optional<at::Tensor>& engram_k_weight,
                              const c10::optional<at::Tensor>& engram_token_mask,
                              const c10::optional<at::Tensor>& engram_weight) {
    if (!engram_kv.has_value()) return;
    const auto& kv = *engram_kv;

    TORCH_CHECK(kv.is_cuda() && kv.is_contiguous() && kv.scalar_type() == at::kBFloat16,
                "engram_kv must be contiguous CUDA bfloat16");
    TORCH_CHECK(kv.get_device() == device && kv.dim() == 2 && kv.size(0) == rows && kv.size(1) == kEngramKv,
                "engram_kv must have shape [T, 25600]");
    TORCH_CHECK(reinterpret_cast<std::uintptr_t>(kv.data_ptr()) % 16 == 0,
                "engram_kv must be 16-byte aligned");
    p.engram_kv = reinterpret_cast<const Bf16Bits*>(kv.data_ptr());

    if (engram_weight.has_value()) {
        const auto& ew = *engram_weight;
        TORCH_CHECK(ew.is_cuda() && ew.is_contiguous() && ew.scalar_type() == at::kFloat,
                    "engram_weight must be contiguous CUDA float32");
        TORCH_CHECK(ew.get_device() == device && ew.dim() == 2 && ew.size(0) == kStreams && ew.size(1) == kHidden,
                    "engram_weight must have shape [4, 5120]");
        TORCH_CHECK(reinterpret_cast<std::uintptr_t>(ew.data_ptr()) % 16 == 0,
                    "engram_weight must be 16-byte aligned");
        p.engram_weight = ew.data_ptr<float>();
    } else {
        TORCH_CHECK(engram_q_weight.has_value() && engram_k_weight.has_value(),
                    "engram_weight or (engram_q_weight, engram_k_weight) are required when engram_kv is provided");
        const auto& qw = *engram_q_weight;
        const auto& kw = *engram_k_weight;
        TORCH_CHECK(qw.is_cuda() && qw.is_contiguous() && qw.scalar_type() == at::kBFloat16,
                    "engram_q_weight must be contiguous CUDA bfloat16");
        TORCH_CHECK(qw.get_device() == device && qw.dim() == 2 && qw.size(0) == kStreams && qw.size(1) == kHidden,
                    "engram_q_weight must have shape [4, 5120]");
        TORCH_CHECK(kw.is_cuda() && kw.is_contiguous() && kw.scalar_type() == at::kBFloat16,
                    "engram_k_weight must be contiguous CUDA bfloat16");
        TORCH_CHECK(kw.get_device() == device && kw.dim() == 2 && kw.size(0) == kStreams && kw.size(1) == kHidden,
                    "engram_k_weight must have shape [4, 5120]");
        TORCH_CHECK(reinterpret_cast<std::uintptr_t>(qw.data_ptr()) % 16 == 0 &&
                        reinterpret_cast<std::uintptr_t>(kw.data_ptr()) % 16 == 0,
                    "engram Q/K weights must be 16-byte aligned");
        p.engram_q_weight = reinterpret_cast<const Bf16Bits*>(qw.data_ptr());
        p.engram_k_weight = reinterpret_cast<const Bf16Bits*>(kw.data_ptr());
    }

    if (engram_token_mask.has_value()) {
        const auto& mask = *engram_token_mask;
        TORCH_CHECK(mask.is_cuda() && mask.is_contiguous(), "engram_token_mask must be contiguous CUDA tensor");
        TORCH_CHECK(mask.scalar_type() == at::kBool || mask.scalar_type() == at::kByte,
                    "engram_token_mask must have dtype bool or uint8");
        TORCH_CHECK(mask.get_device() == device && mask.numel() == rows, "engram_token_mask must have T elements");
        p.engram_mask = reinterpret_cast<const std::uint8_t*>(mask.data_ptr());
    }
}

void bind_aux_output(const c10::optional<at::Tensor>& aux_out, bool capture_aux, std::int64_t rows, int device,
                     const at::TensorOptions& bf16_opts, c10::optional<at::Tensor>& out_holder, Bf16Bits*& ptr,
                     std::size_t& row_stride) {
    if (aux_out.has_value()) {
        const auto& ao = *aux_out;
        TORCH_CHECK(ao.is_cuda() && ao.scalar_type() == at::kBFloat16 && ao.get_device() == device,
                    "aux_out must be CUDA bfloat16 on the same device");
        TORCH_CHECK(ao.dim() == 2 && ao.size(0) == rows && ao.size(1) == kHidden,
                    "aux_out must have shape [T, 5120]");
        TORCH_CHECK(ao.stride(1) == 1 && ao.stride(0) >= kHidden && (ao.stride(0) % 8) == 0,
                    "aux_out must have stride(1)==1, stride(0)>=5120, and stride(0) divisible by 8");
        check_aligned(ao, 16u, "mhc", "aux_out");
        out_holder = ao;
        ptr = reinterpret_cast<Bf16Bits*>(ao.data_ptr());
        row_stride = static_cast<std::size_t>(ao.stride(0));
    } else if (capture_aux) {
        out_holder = at::empty({rows, kHidden}, bf16_opts);
        ptr = reinterpret_cast<Bf16Bits*>(out_holder->data_ptr());
        row_stride = kHidden;
    } else {
        ptr = nullptr;
        row_stride = kHidden;
    }
}

at::Tensor validate_or_alloc_bf16_3d(const c10::optional<at::Tensor>& out, std::int64_t rows, int device,
                                     const at::TensorOptions& opts, const at::Tensor* forbid_alias, const char* name) {
    if (out.has_value() && out->defined()) {
        const auto& t = *out;
        TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == at::kBFloat16 && t.get_device() == device &&
                        t.dim() == 3 && t.size(0) == rows && t.size(1) == kStreams && t.size(2) == kHidden,
                    name, ": residual_out must be contiguous CUDA bfloat16 [T, 4, 5120]");
        check_aligned(t, 16u, name, "residual_out");
        if (forbid_alias != nullptr && rows > 0) {
            TORCH_CHECK(!tensor_ranges_overlap(t, *forbid_alias), name,
                        ": residual_out must not overlap residual input");
        }
        return t;
    }
    return at::empty({rows, kStreams, kHidden}, opts);
}

at::Tensor validate_or_alloc_bf16_2d(const c10::optional<at::Tensor>& out, std::int64_t rows, int device,
                                     const at::TensorOptions& opts, const char* name) {
    if (out.has_value() && out->defined()) {
        const auto& t = *out;
        TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == at::kBFloat16 && t.get_device() == device &&
                        t.dim() == 2 && t.size(0) == rows && t.size(1) == kHidden,
                    name, ": normed_out must be contiguous CUDA bfloat16 [T, 5120]");
        check_aligned(t, 16u, name, "normed_out");
        return t;
    }
    return at::empty({rows, kHidden}, opts);
}

at::Tensor validate_or_alloc_f32_2d(const c10::optional<at::Tensor>& out, std::int64_t rows, int device,
                                    const at::TensorOptions& opts, const char* name) {
    if (out.has_value() && out->defined()) {
        const auto& t = *out;
        TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == at::kFloat && t.get_device() == device &&
                        t.dim() == 2 && t.size(0) == rows && t.size(1) == kStreams,
                    name, ": mix_out must be contiguous CUDA float32 [T, 4]");
        check_aligned(t, 16u, name, "mix_out");
        return t;
    }
    return at::empty({rows, kStreams}, opts);
}

at::Tensor validate_or_alloc_f32_3d(const c10::optional<at::Tensor>& out, std::int64_t rows, int device,
                                    const at::TensorOptions& opts, const char* name) {
    if (out.has_value() && out->defined()) {
        const auto& t = *out;
        TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == at::kFloat && t.get_device() == device &&
                        t.dim() == 3 && t.size(0) == rows && t.size(1) == kStreams && t.size(2) == kStreams,
                    name, ": res_mix_out must be contiguous CUDA float32 [T, 4, 4]");
        check_aligned(t, 16u, name, "res_mix_out");
        return t;
    }
    return at::empty({rows, kStreams, kStreams}, opts);
}

void validate_and_bind_combine(MhcCombineParams& c, const at::Tensor& slots_fp32, const at::Tensor& topk_ids,
                               const c10::optional<at::Tensor>& shared_out, std::int64_t& out_rows, int& out_device,
                               const char* name) {
    TORCH_CHECK(topk_ids.is_cuda() && topk_ids.is_contiguous() && topk_ids.scalar_type() == at::kInt &&
                    topk_ids.dim() == 2,
                name, ": topk_ids must be contiguous CUDA int32 [T, K]");
    check_aligned(topk_ids, 4u, name, "topk_ids");
    const std::int64_t rows = topk_ids.size(0);
    const std::int64_t top_k = topk_ids.size(1);
    const int device = topk_ids.get_device();
    TORCH_CHECK(top_k == 6 || top_k == 3, name, ": top_k must be 6 or 3, got ", top_k);

    TORCH_CHECK(slots_fp32.is_cuda() && slots_fp32.is_contiguous() &&
                    (slots_fp32.scalar_type() == at::kFloat || slots_fp32.scalar_type() == at::kBFloat16) &&
                    slots_fp32.get_device() == device,
                name, ": slots must be contiguous CUDA float32 or bfloat16 on same device");
    const bool ok_2d = (slots_fp32.dim() == 2 && slots_fp32.size(0) == rows * top_k && slots_fp32.size(1) == kHidden);
    const bool ok_3d = (slots_fp32.dim() == 3 && slots_fp32.size(0) == rows && slots_fp32.size(1) == top_k &&
                        slots_fp32.size(2) == kHidden);
    TORCH_CHECK(ok_2d || ok_3d, name, ": slots must have shape [T*K, 5120] or [T, K, 5120]");

    TORCH_CHECK(reinterpret_cast<std::uintptr_t>(slots_fp32.data_ptr()) % 16 == 0,
                name, ": slots must be 16-byte aligned");
    c.slots_is_bf16 = (slots_fp32.scalar_type() == at::kBFloat16);
    c.slots_fp32 = c.slots_is_bf16 ? nullptr : slots_fp32.data_ptr<float>();
    c.slots_bf16 = c.slots_is_bf16 ? reinterpret_cast<const Bf16Bits*>(slots_fp32.data_ptr()) : nullptr;
    c.topk_ids = topk_ids.data_ptr<std::int32_t>();
    c.top_k = static_cast<int>(top_k);
    c.shared_out = nullptr;
    c.shared_is_f32 = false;
    if (shared_out.has_value() && shared_out->defined()) {
        const auto& sh = *shared_out;
        TORCH_CHECK(sh.is_cuda() && sh.is_contiguous() && sh.get_device() == device && sh.dim() == 2 &&
                        sh.size(0) == rows && sh.size(1) == kHidden,
                    name, ": shared_out must be contiguous CUDA [T, 5120] on same device");
        TORCH_CHECK(sh.scalar_type() == at::kBFloat16 || sh.scalar_type() == at::kFloat,
                    name, ": shared_out must be bfloat16 or float32");
        TORCH_CHECK(reinterpret_cast<std::uintptr_t>(sh.data_ptr()) % 16 == 0,
                    name, ": shared_out must be 16-byte aligned");
        c.shared_out = sh.data_ptr();
        c.shared_is_f32 = (sh.scalar_type() == at::kFloat);
    }
    out_rows = rows;
    out_device = device;
}

template <class Params>
void validate_and_bind_fp8(Params& p, std::int64_t rows, int device, const c10::optional<at::Tensor>& fp8_out_opt,
                           const c10::optional<at::Tensor>& fp8_scale_out_opt, bool skip_bf16_normed,
                           const char* name, bool has_fp8_tok = false) {
    const bool has_fp8 = fp8_out_opt.has_value() && fp8_out_opt->defined();
    const bool has_sc = fp8_scale_out_opt.has_value() && fp8_scale_out_opt->defined();
    if (!has_fp8 && !has_sc) {
        TORCH_CHECK(!skip_bf16_normed || has_fp8_tok, name,
                    ": skip_bf16_normed=True requires fp8_out/fp8_scale_out or fp8_tok_out/fp8_tok_scale_out");
        p.fp8_out = nullptr;
        p.fp8_scale_out = nullptr;
        p.fp8_t_aligned = 0;
        p.skip_bf16_normed = skip_bf16_normed && has_fp8_tok;
        return;
    }
    TORCH_CHECK(has_fp8 && has_sc, name, ": fp8_out and fp8_scale_out must either both be provided or both be None");
    const auto& fp8 = *fp8_out_opt;
    const auto& sc = *fp8_scale_out_opt;
    TORCH_CHECK(fp8.is_cuda() && fp8.is_contiguous() && fp8.get_device() == device && fp8.dim() == 2 &&
                    fp8.size(0) == rows && fp8.size(1) == kHidden,
                name, ": fp8_out must be contiguous CUDA [T, 5120] on same device");
    TORCH_CHECK(fp8.scalar_type() == at::kByte || fp8.scalar_type() == at::kFloat8_e4m3fn,
                name, ": fp8_out must have dtype uint8 or float8_e4m3fn");
    TORCH_CHECK(sc.is_cuda() && sc.is_contiguous() && sc.get_device() == device && sc.dim() == 2 &&
                    sc.size(0) == (kHidden / 128),
                name, ": fp8_scale_out must be contiguous CUDA [40, T_aligned] on same device");
    TORCH_CHECK(sc.scalar_type() == at::kInt || sc.scalar_type() == at::kFloat,
                name, ": fp8_scale_out must have dtype int32 or float32");
    const std::int64_t t_aligned = sc.size(1);
    TORCH_CHECK(t_aligned >= rows && (t_aligned % 128) == 0,
                name, ": fp8_scale_out.size(1) (", t_aligned, ") must be >= rows (", rows, ") and a multiple of 128");
    check_aligned(fp8, 16u, name, "fp8_out");
    check_aligned(sc, 4u, name, "fp8_scale_out");
    p.fp8_out = reinterpret_cast<std::uint8_t*>(fp8.data_ptr());
    p.fp8_scale_out = reinterpret_cast<std::uint32_t*>(sc.data_ptr());
    p.fp8_t_aligned = static_cast<std::uint32_t>(t_aligned);
    p.skip_bf16_normed = skip_bf16_normed;
}

template <class Params>
void validate_and_bind_fp8_tok(Params& p, std::int64_t rows, int device,
                               const c10::optional<at::Tensor>& fp8_tok_out_opt,
                               const c10::optional<at::Tensor>& fp8_tok_scale_out_opt, const char* name) {
    const bool has_fp8 = fp8_tok_out_opt.has_value() && fp8_tok_out_opt->defined();
    const bool has_sc = fp8_tok_scale_out_opt.has_value() && fp8_tok_scale_out_opt->defined();
    if (!has_fp8 && !has_sc) {
        p.fp8_tok_out = nullptr;
        p.fp8_tok_scale_out = nullptr;
        return;
    }
    TORCH_CHECK(has_fp8 && has_sc, name,
                ": fp8_tok_out and fp8_tok_scale_out must either both be provided or both be None");
    const auto& fp8 = *fp8_tok_out_opt;
    const auto& sc = *fp8_tok_scale_out_opt;
    TORCH_CHECK(fp8.is_cuda() && fp8.is_contiguous() && fp8.get_device() == device && fp8.dim() == 2 &&
                    fp8.size(0) == rows && fp8.size(1) == kHidden,
                name, ": fp8_tok_out must be contiguous CUDA [T, 5120] on same device");
    TORCH_CHECK(fp8.scalar_type() == at::kByte || fp8.scalar_type() == at::kFloat8_e4m3fn,
                name, ": fp8_tok_out must have dtype uint8 or float8_e4m3fn");
    TORCH_CHECK(sc.is_cuda() && sc.is_contiguous() && sc.get_device() == device && sc.dim() == 1 &&
                    sc.size(0) == rows && sc.scalar_type() == at::kFloat,
                name, ": fp8_tok_scale_out must be contiguous CUDA [T] float32 on same device");
    check_aligned(fp8, 16u, name, "fp8_tok_out");
    check_aligned(sc, 4u, name, "fp8_tok_scale_out");
    p.fp8_tok_out = reinterpret_cast<std::uint8_t*>(fp8.data_ptr());
    p.fp8_tok_scale_out = sc.data_ptr<float>();
}

void validate_and_bind_reduced_y(MhcPostPreParams& p, std::int64_t rows, int device,
                                 const c10::optional<at::Tensor>& reduced_y_out_opt,
                                 const c10::optional<at::Tensor>& reduced_y_row_map_opt,
                                 std::int64_t reduced_y_begin, std::int64_t reduced_y_end,
                                 const char* name) {
    if (!reduced_y_out_opt.has_value() || !reduced_y_out_opt->defined()) {
        p.reduced_y_out = nullptr;
        p.reduced_y_row_map = nullptr;
        p.reduced_y_begin = 0u;
        p.reduced_y_end = 0u;
        return;
    }
    const auto& out = *reduced_y_out_opt;
    TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.get_device() == device &&
                    out.scalar_type() == at::kBFloat16 && out.dim() == 2 && out.size(1) == kHidden,
                name, ": reduced_y_out must be contiguous CUDA [T_late, 5120] bfloat16");
    check_aligned(out, 16u, name, "reduced_y_out");
    p.reduced_y_out = reinterpret_cast<Bf16Bits*>(out.data_ptr());
    if (reduced_y_row_map_opt.has_value() && reduced_y_row_map_opt->defined()) {
        const auto& rmap = *reduced_y_row_map_opt;
        TORCH_CHECK(rmap.is_cuda() && rmap.is_contiguous() && rmap.get_device() == device &&
                        rmap.scalar_type() == at::kInt && rmap.dim() == 1 && rmap.size(0) == rows,
                    name, ": reduced_y_row_map must be contiguous CUDA [T] int32");
        check_aligned(rmap, 4u, name, "reduced_y_row_map");
        p.reduced_y_row_map = rmap.data_ptr<std::int32_t>();
        p.reduced_y_begin = 0u;
        p.reduced_y_end = 0u;
    } else {
        TORCH_CHECK(reduced_y_begin >= 0 && reduced_y_end >= reduced_y_begin && reduced_y_end <= rows &&
                        (reduced_y_end - reduced_y_begin) <= out.size(0),
                    name, ": invalid reduced_y slice [", reduced_y_begin, ", ", reduced_y_end, ") for out rows=",
                    out.size(0), " total rows=", rows);
        p.reduced_y_row_map = nullptr;
        p.reduced_y_begin = static_cast<std::uint32_t>(reduced_y_begin);
        p.reduced_y_end = static_cast<std::uint32_t>(reduced_y_end);
    }
}

// ------------------------------------------------------------ Operator Impls

void mhc_prepare_impl() {
    int device = -1;
    check_cuda(cudaGetDevice(&device), "cudaGetDevice");
    (void)get_side_state(device);
    check_cuda(prepare_mhc_kernels(), "prepare_mhc_kernels");
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> mhc_expand_pre_impl(
    const at::Tensor& x, const at::Tensor& hc_fn, const at::Tensor& hc_scale, const at::Tensor& hc_base,
    const at::Tensor& norm_weight, double rms_norm_eps, double hc_eps, double hc_post_alpha,
    std::int64_t hc_sinkhorn_iters, double norm_eps, bool split_mixes,
    const c10::optional<at::Tensor>& residual_out_opt, const c10::optional<at::Tensor>& normed_out_opt,
    const c10::optional<at::Tensor>& post_mix_out_opt, const c10::optional<at::Tensor>& res_mix_out_opt,
    const c10::optional<at::Tensor>& next_pre_mix_out_opt, bool defer_mixes,
    const c10::optional<at::Tensor>& fp8_out_opt, const c10::optional<at::Tensor>& fp8_scale_out_opt,
    bool skip_bf16_normed) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == at::kBFloat16,
                "mhc_expand_pre: x must be contiguous CUDA bfloat16");
    TORCH_CHECK(x.dim() == 2 && x.size(1) == kHidden, "mhc_expand_pre: x must have shape [T, 5120]");
    check_aligned(x, 16u, "mhc_expand_pre", "x");
    TORCH_CHECK(hc_sinkhorn_iters >= 1, "hc_sinkhorn_iters must be >= 1");

    const int device = x.get_device();
    validate_common_weights(hc_fn, hc_scale, hc_base, norm_weight, device, kHidden, true);

    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    const std::int64_t rows = x.size(0);
    const auto bf16_opts = x.options().dtype(at::kBFloat16);
    const auto f32_opts = x.options().dtype(at::kFloat);

    at::Tensor residual =
        validate_or_alloc_bf16_3d(residual_out_opt, rows, device, bf16_opts, nullptr, "mhc_expand_pre");
    at::Tensor post_mix = validate_or_alloc_f32_2d(post_mix_out_opt, rows, device, f32_opts, "mhc_expand_pre");
    at::Tensor res_mix = validate_or_alloc_f32_3d(res_mix_out_opt, rows, device, f32_opts, "mhc_expand_pre");
    at::Tensor normed = validate_or_alloc_bf16_2d(normed_out_opt, rows, device, bf16_opts, "mhc_expand_pre");
    at::Tensor next_pre = validate_or_alloc_f32_2d(next_pre_mix_out_opt, rows, device, f32_opts, "mhc_expand_pre");

    const bool hc_fn_packed = is_packed_fn(hc_fn);
    MhcExpandParams p{};
    p.rows = static_cast<std::uint32_t>(rows);
    p.x = reinterpret_cast<const Bf16Bits*>(x.data_ptr());
    p.hc_fn = hc_fn_packed ? nullptr : hc_fn.data_ptr<float>();
    p.broadcast_fn = (hc_fn_cols(hc_fn) == kHidden);
    p.hc_scale = hc_scale.data_ptr<float>();
    p.hc_base = hc_base.data_ptr<float>();
    p.norm_weight = norm_weight.data_ptr();
    p.residual_out = reinterpret_cast<Bf16Bits*>(residual.data_ptr());
    p.post_mix_out = post_mix.data_ptr<float>();
    p.res_mix_out = res_mix.data_ptr<float>();
    p.normed_out = reinterpret_cast<Bf16Bits*>(normed.data_ptr());
    p.next_pre_mix_out = next_pre.data_ptr<float>();
    p.skip_mixes = split_mixes || hc_fn_packed;
    p.hp.rms_norm_eps = static_cast<float>(rms_norm_eps);
    p.hp.hc_eps = static_cast<float>(hc_eps);
    p.hp.hc_post_alpha = static_cast<float>(hc_post_alpha);
    p.hp.hc_sinkhorn_iters = static_cast<int>(hc_sinkhorn_iters);
    p.hp.norm_eps = static_cast<float>(norm_eps);
    validate_and_bind_fp8(p, rows, device, fp8_out_opt, fp8_scale_out_opt, skip_bf16_normed, "mhc_expand_pre");

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device)).stream();
    sync_pending_mixes(device, stream);
    if (rows == 0) {
        return {residual, post_mix, res_mix, normed, next_pre};
    }

    const bool weight_is_f32 = (norm_weight.scalar_type() == at::kFloat);
    check_cuda(launch_mhc_expand_pre(p, weight_is_f32, stream), "launch_mhc_expand_pre");
    if (split_mixes || hc_fn_packed) {
        MhcMixesParams mp{};
        mp.rows = p.rows;
        mp.act = p.broadcast_fn ? p.x : p.residual_out;
        bind_hc_fn_to_mixes(mp, hc_fn);
        mp.broadcast_fn = p.broadcast_fn;
        mp.hc_scale = p.hc_scale;
        mp.hc_base = p.hc_base;
        mp.post_mix_out = p.post_mix_out;
        mp.res_mix_out = p.res_mix_out;
        mp.next_pre_mix_out = p.next_pre_mix_out;
        mp.hp = p.hp;
        if (split_mixes) {
            const at::Tensor& act_ref = p.broadcast_fn ? x : residual;
            if (defer_mixes) {
                stage_deferred_mixes(device, mp, act_ref, post_mix, res_mix, next_pre, hc_fn, hc_scale, hc_base);
            } else {
                dispatch_side_mixes(device, stream, mp, act_ref, post_mix, res_mix, next_pre);
            }
        } else {
            check_cuda(launch_mhc_mixes(mp, stream), "launch_mhc_mixes(expand_pre_f16)");
        }
    }
    return {residual, post_mix, res_mix, normed, next_pre};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, c10::optional<at::Tensor>>
mhc_fused_post_pre_impl(const at::Tensor& x, const at::Tensor& residual, const at::Tensor& post_mix,
                        const at::Tensor& res_mix, const c10::optional<at::Tensor>& pre_mix, const at::Tensor& hc_fn,
                        const at::Tensor& hc_scale, const at::Tensor& hc_base, const at::Tensor& norm_weight,
                        const c10::optional<at::Tensor>& engram_kv, const c10::optional<at::Tensor>& engram_q_weight,
                        const c10::optional<at::Tensor>& engram_k_weight,
                        const c10::optional<at::Tensor>& engram_token_mask, bool capture_aux, double rms_norm_eps,
                        double hc_eps, double hc_post_alpha, std::int64_t hc_sinkhorn_iters, double norm_eps,
                        double engram_clamp, const c10::optional<at::Tensor>& engram_weight,
                        const c10::optional<at::Tensor>& aux_out, bool split_mixes, bool norm_only,
                        const c10::optional<at::Tensor>& residual_out_opt,
                        const c10::optional<at::Tensor>& normed_out_opt,
                        const c10::optional<at::Tensor>& post_mix_out_opt,
                        const c10::optional<at::Tensor>& res_mix_out_opt,
                        const c10::optional<at::Tensor>& next_pre_mix_out_opt, bool defer_mixes,
                        const c10::optional<at::Tensor>& fp8_out_opt,
                        const c10::optional<at::Tensor>& fp8_scale_out_opt, bool skip_bf16_normed,
                        const c10::optional<at::Tensor>& fp8_tok_out_opt,
                        const c10::optional<at::Tensor>& fp8_tok_scale_out_opt,
                        const c10::optional<at::Tensor>& reduced_y_out_opt,
                        const c10::optional<at::Tensor>& reduced_y_row_map_opt, std::int64_t reduced_y_begin,
                        std::int64_t reduced_y_end) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous(), "mhc_fused_post_pre: x must be contiguous CUDA tensor");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kFloat,
                "mhc_fused_post_pre: x must be bfloat16 or float32");
    TORCH_CHECK(x.dim() == 2 && x.size(1) == kHidden, "mhc_fused_post_pre: x must have shape [T, 5120]");
    TORCH_CHECK(hc_sinkhorn_iters >= 1, "hc_sinkhorn_iters must be >= 1");

    const std::int64_t rows = x.size(0);
    const int device = x.get_device();

    TORCH_CHECK(residual.is_cuda() && residual.is_contiguous() && residual.scalar_type() == at::kBFloat16,
                "residual must be contiguous CUDA bfloat16");
    TORCH_CHECK(residual.get_device() == device && residual.dim() == 3 && residual.size(0) == rows &&
                    residual.size(1) == kStreams && residual.size(2) == kHidden,
                "residual must have shape [T, 4, 5120]");
    check_aligned(x, 16u, "mhc_fused_post_pre", "x");
    check_aligned(residual, 16u, "mhc_fused_post_pre", "residual");
    validate_post_mix(post_mix, rows, device);
    TORCH_CHECK(res_mix.is_cuda() && res_mix.is_contiguous() && res_mix.scalar_type() == at::kFloat,
                "res_mix must be contiguous CUDA float32");
    TORCH_CHECK(res_mix.get_device() == device && res_mix.dim() == 3 && res_mix.size(0) == rows &&
                    res_mix.size(1) == kStreams && res_mix.size(2) == kStreams,
                "res_mix must have shape [T, 4, 4]");
    check_aligned(res_mix, 16u, "mhc_fused_post_pre", "res_mix");
    if (pre_mix.has_value()) {
        const auto& pm = *pre_mix;
        TORCH_CHECK(pm.is_cuda() && pm.is_contiguous() && pm.scalar_type() == at::kFloat,
                    "pre_mix must be contiguous CUDA float32");
        TORCH_CHECK(pm.get_device() == device && pm.dim() == 2 && pm.size(0) == rows && pm.size(1) == kStreams,
                    "pre_mix must have shape [T, 4]");
        check_aligned(pm, 16u, "mhc_fused_post_pre", "pre_mix");
    }
    validate_common_weights(hc_fn, hc_scale, hc_base, norm_weight, device, kFlat, false);
    if (norm_only) {
        TORCH_CHECK(!engram_kv.has_value(), "mhc_fused_post_pre: norm_only does not support engram_kv");
    }

    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    const auto bf16_opts = residual.options().dtype(at::kBFloat16);
    const auto f32_opts = residual.options().dtype(at::kFloat);

    at::Tensor residual_out =
        norm_only
            ? at::empty({0}, bf16_opts)
            : validate_or_alloc_bf16_3d(residual_out_opt, rows, device, bf16_opts, &residual,
                                        "mhc_fused_post_pre");
    at::Tensor next_post =
        norm_only ? at::empty({0}, f32_opts)
                  : validate_or_alloc_f32_2d(post_mix_out_opt, rows, device, f32_opts, "mhc_fused_post_pre");
    at::Tensor next_res =
        norm_only ? at::empty({0}, f32_opts)
                  : validate_or_alloc_f32_3d(res_mix_out_opt, rows, device, f32_opts, "mhc_fused_post_pre");
    at::Tensor normed = validate_or_alloc_bf16_2d(normed_out_opt, rows, device, bf16_opts, "mhc_fused_post_pre");
    at::Tensor next_pre =
        norm_only ? at::empty({0}, f32_opts)
                  : validate_or_alloc_f32_2d(next_pre_mix_out_opt, rows, device, f32_opts, "mhc_fused_post_pre");
    c10::optional<at::Tensor> aux_opt;
    Bf16Bits* aux_ptr = nullptr;
    std::size_t aux_stride = kHidden;
    bind_aux_output(aux_out, capture_aux, rows, device, bf16_opts, aux_opt, aux_ptr, aux_stride);

    const bool hc_fn_packed = is_packed_fn(hc_fn);
    MhcPostPreParams p{};
    p.rows = static_cast<std::uint32_t>(rows);
    p.x = x.data_ptr();
    p.residual_in = reinterpret_cast<const Bf16Bits*>(residual.data_ptr());
    p.post_mix_in = post_mix.data_ptr<float>();
    p.res_mix_in = res_mix.data_ptr<float>();
    p.pre_mix_in = pre_mix.has_value() ? pre_mix->data_ptr<float>() : nullptr;
    p.hc_fn = hc_fn_packed ? nullptr : hc_fn.data_ptr<float>();
    p.hc_scale = hc_scale.data_ptr<float>();
    p.hc_base = hc_base.data_ptr<float>();
    p.norm_weight = norm_weight.data_ptr();
    p.residual_out = norm_only ? nullptr : reinterpret_cast<Bf16Bits*>(residual_out.data_ptr());
    p.post_mix_out = norm_only ? nullptr : next_post.data_ptr<float>();
    p.res_mix_out = norm_only ? nullptr : next_res.data_ptr<float>();
    p.normed_out = reinterpret_cast<Bf16Bits*>(normed.data_ptr());
    p.next_pre_mix_out = norm_only ? nullptr : next_pre.data_ptr<float>();
    p.aux_out = aux_ptr;
    p.aux_row_stride = aux_stride;
    p.skip_mixes = split_mixes || norm_only || hc_fn_packed;
    p.norm_only = norm_only;
    p.hp.rms_norm_eps = static_cast<float>(rms_norm_eps);
    p.hp.hc_eps = static_cast<float>(hc_eps);
    p.hp.hc_post_alpha = static_cast<float>(hc_post_alpha);
    p.hp.hc_sinkhorn_iters = static_cast<int>(hc_sinkhorn_iters);
    p.hp.norm_eps = static_cast<float>(norm_eps);
    p.hp.engram_clamp = static_cast<float>(engram_clamp);

    validate_and_bind_engram(p, rows, device, engram_kv, engram_q_weight, engram_k_weight, engram_token_mask,
                             engram_weight);
    validate_and_bind_fp8_tok(p, rows, device, fp8_tok_out_opt, fp8_tok_scale_out_opt, "mhc_fused_post_pre");
    validate_and_bind_fp8(p, rows, device, fp8_out_opt, fp8_scale_out_opt, skip_bf16_normed, "mhc_fused_post_pre",
                          p.fp8_tok_out != nullptr);
    validate_and_bind_reduced_y(p, rows, device, reduced_y_out_opt, reduced_y_row_map_opt, reduced_y_begin,
                                reduced_y_end, "mhc_fused_post_pre");

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device)).stream();
    sync_pending_mixes(device, stream);
    if (rows == 0) {
        return {residual_out, next_post, next_res, normed, next_pre, aux_opt};
    }

    const bool x_is_f32 = (x.scalar_type() == at::kFloat);
    const bool weight_is_f32 = (norm_weight.scalar_type() == at::kFloat);
    check_cuda(launch_mhc_fused_post_pre(p, x_is_f32, weight_is_f32, stream), "launch_mhc_fused_post_pre");
    if ((split_mixes || hc_fn_packed) && !norm_only) {
        MhcMixesParams mp{};
        mp.rows = p.rows;
        mp.act = p.residual_out;
        bind_hc_fn_to_mixes(mp, hc_fn);
        mp.broadcast_fn = false;
        mp.hc_scale = p.hc_scale;
        mp.hc_base = p.hc_base;
        mp.post_mix_out = p.post_mix_out;
        mp.res_mix_out = p.res_mix_out;
        mp.next_pre_mix_out = p.next_pre_mix_out;
        mp.hp = p.hp;
        if (split_mixes) {
            if (defer_mixes) {
                stage_deferred_mixes(device, mp, residual_out, next_post, next_res, next_pre, hc_fn, hc_scale,
                                     hc_base);
            } else {
                dispatch_side_mixes(device, stream, mp, residual_out, next_post, next_res, next_pre);
            }
        } else {
            check_cuda(launch_mhc_mixes(mp, stream), "launch_mhc_mixes(fused_post_pre_f16)");
        }
    }
    return {residual_out, next_post, next_res, normed, next_pre, aux_opt};
}

std::tuple<at::Tensor, c10::optional<at::Tensor>> mhc_final_collapse_impl(
    const at::Tensor& x, const at::Tensor& residual, const at::Tensor& post_mix, const at::Tensor& res_mix,
    const at::Tensor& pre_mix, bool capture_aux, const c10::optional<at::Tensor>& aux_out) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous(), "mhc_final_collapse: x must be contiguous CUDA tensor");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kFloat,
                "mhc_final_collapse: x must be bfloat16 or float32");
    TORCH_CHECK(x.dim() == 2 && x.size(1) == kHidden, "mhc_final_collapse: x must have shape [T, 5120]");

    const std::int64_t rows = x.size(0);
    const int device = x.get_device();
    TORCH_CHECK(residual.is_cuda() && residual.is_contiguous() && residual.scalar_type() == at::kBFloat16,
                "residual must be contiguous CUDA bfloat16");
    TORCH_CHECK(residual.get_device() == device && residual.dim() == 3 && residual.size(0) == rows &&
                    residual.size(1) == kStreams && residual.size(2) == kHidden,
                "residual must have shape [T, 4, 5120]");
    check_aligned(x, 16u, "mhc_final_collapse", "x");
    check_aligned(residual, 16u, "mhc_final_collapse", "residual");
    validate_post_mix(post_mix, rows, device);
    TORCH_CHECK(res_mix.is_cuda() && res_mix.is_contiguous() && res_mix.scalar_type() == at::kFloat &&
                    res_mix.get_device() == device && res_mix.dim() == 3 && res_mix.size(0) == rows &&
                    res_mix.size(1) == kStreams && res_mix.size(2) == kStreams,
                "res_mix must have shape [T, 4, 4] float32");
    check_aligned(res_mix, 16u, "mhc_final_collapse", "res_mix");
    TORCH_CHECK(pre_mix.is_cuda() && pre_mix.is_contiguous() && pre_mix.scalar_type() == at::kFloat &&
                    pre_mix.get_device() == device && pre_mix.dim() == 2 && pre_mix.size(0) == rows &&
                    pre_mix.size(1) == kStreams,
                "pre_mix must have shape [T, 4] float32");
    check_aligned(pre_mix, 16u, "mhc_final_collapse", "pre_mix");

    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    const auto bf16_opts = residual.options().dtype(at::kBFloat16);
    at::Tensor collapsed = at::empty({rows, kHidden}, bf16_opts);
    c10::optional<at::Tensor> aux_opt;
    Bf16Bits* aux_ptr = nullptr;
    std::size_t aux_stride = kHidden;
    bind_aux_output(aux_out, capture_aux, rows, device, bf16_opts, aux_opt, aux_ptr, aux_stride);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device)).stream();
    sync_pending_mixes(device, stream);
    if (rows == 0) return {collapsed, aux_opt};

    MhcFinalCollapseParams p{};
    p.rows = static_cast<std::uint32_t>(rows);
    p.x = x.data_ptr();
    p.residual_in = reinterpret_cast<const Bf16Bits*>(residual.data_ptr());
    p.post_mix_in = post_mix.data_ptr<float>();
    p.res_mix_in = res_mix.data_ptr<float>();
    p.pre_mix_in = pre_mix.data_ptr<float>();
    p.collapsed_out = reinterpret_cast<Bf16Bits*>(collapsed.data_ptr());
    p.aux_out = aux_ptr;
    p.aux_row_stride = aux_stride;

    const bool x_is_f32 = (x.scalar_type() == at::kFloat);
    check_cuda(launch_mhc_final_collapse(p, x_is_f32, stream), "launch_mhc_final_collapse");
    return {collapsed, aux_opt};
}

// ------------------------------------------------------------ TP Comm Lifecycle

std::int64_t mhc_comm_create_impl(std::int64_t rank, std::int64_t tp_size, std::int64_t max_rows, bool enable_oneshot,
                                  bool enable_exchange) {
    TORCH_CHECK(tp_size == 4 || tp_size == 8, "mhc_comm_create: tp_size must be 4 or 8, got ", tp_size);
    TORCH_CHECK(rank >= 0 && rank < tp_size, "mhc_comm_create: rank out of range");
    TORCH_CHECK(max_rows > 0, "mhc_comm_create: max_rows must be > 0");
    TORCH_CHECK(enable_oneshot || enable_exchange,
                "mhc_comm_create: at least one of enable_oneshot or enable_exchange must be true");

    int device = -1;
    check_cuda(cudaGetDevice(&device), "cudaGetDevice");
    // Pre-configure kernel attributes and side-stream resources on this device before any CUDA Graph capture.
    (void)get_side_state(device);
    check_cuda(prepare_mhc_kernels(), "prepare_mhc_kernels");

    auto bundle = std::make_shared<MhcCommBundle>();
    bundle->rank = static_cast<int>(rank);
    bundle->tp_size = static_cast<int>(tp_size);
    bundle->device = device;
    bundle->max_rows = static_cast<std::uint32_t>(max_rows);

    if (enable_oneshot) {
        const std::uint32_t os_cap = std::min<std::uint32_t>(bundle->max_rows, 128u);
        bundle->oneshot = std::make_unique<MhcOneshotContext>(bundle->rank, bundle->tp_size, os_cap);
        TORCH_CHECK(bundle->oneshot->error().empty(), "MhcOneshotContext create failed: ", bundle->oneshot->error());
    }
    if (enable_exchange) {
        bundle->exchange = std::make_unique<MhcExchangeContext>(bundle->rank, bundle->tp_size, bundle->max_rows, true);
        TORCH_CHECK(bundle->exchange->error().empty(), "MhcExchangeContext create failed: ", bundle->exchange->error());
    }

    auto& reg = comm_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    const std::int64_t handle = reg.next_handle++;
    reg.entries.emplace(handle, std::move(bundle));
    return handle;
}

at::Tensor mhc_comm_export_blob_impl(std::int64_t handle, std::int64_t kind) {
    auto bundle = get_comm_bundle(handle);
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(bundle->device));
    if (kind == static_cast<std::int64_t>(CommKind::kOneshot)) {
        TORCH_CHECK(bundle->oneshot != nullptr, "mhc_comm_export_blob: oneshot context not enabled");
        const auto nbytes = static_cast<std::int64_t>(bundle->oneshot->blob_bytes());
        at::Tensor blob = at::empty({nbytes}, at::TensorOptions().dtype(at::kByte).device(at::kCPU));
        const int rc = bundle->oneshot->export_blob(blob.data_ptr<std::uint8_t>());
        TORCH_CHECK(rc == 0, "oneshot export_blob failed: ", bundle->oneshot->error());
        return blob;
    }
    if (kind == static_cast<std::int64_t>(CommKind::kExchange)) {
        TORCH_CHECK(bundle->exchange != nullptr, "mhc_comm_export_blob: exchange context not enabled");
        const auto nbytes = static_cast<std::int64_t>(bundle->exchange->blob_bytes());
        at::Tensor blob = at::empty({nbytes}, at::TensorOptions().dtype(at::kByte).device(at::kCPU));
        const int rc = bundle->exchange->export_blob(blob.data_ptr<std::uint8_t>());
        TORCH_CHECK(rc == 0, "exchange export_blob failed: ", bundle->exchange->error());
        return blob;
    }
    TORCH_CHECK(false, "mhc_comm_export_blob: invalid kind ", kind, " (expected 0=oneshot or 1=exchange)");
}

std::int64_t mhc_comm_import_blobs_impl(std::int64_t handle, std::int64_t kind, const at::Tensor& blobs_2d_u8) {
    auto bundle = get_comm_bundle(handle);
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(bundle->device));
    TORCH_CHECK(blobs_2d_u8.device().is_cpu(), "mhc_comm_import_blobs: blobs must be on CPU");
    TORCH_CHECK(blobs_2d_u8.scalar_type() == at::kByte, "mhc_comm_import_blobs: blobs must have dtype uint8");
    const at::Tensor contig = blobs_2d_u8.contiguous();

    if (kind == static_cast<std::int64_t>(CommKind::kOneshot)) {
        TORCH_CHECK(bundle->oneshot != nullptr, "mhc_comm_import_blobs: oneshot context not enabled");
        const auto expected =
            static_cast<std::int64_t>(bundle->tp_size) * static_cast<std::int64_t>(bundle->oneshot->blob_bytes());
        TORCH_CHECK(contig.numel() == expected, "mhc_comm_import_blobs(oneshot): expected ", expected, " bytes, got ",
                    contig.numel());
        return static_cast<std::int64_t>(bundle->oneshot->import_blobs(contig.data_ptr<std::uint8_t>()));
    }
    if (kind == static_cast<std::int64_t>(CommKind::kExchange)) {
        TORCH_CHECK(bundle->exchange != nullptr, "mhc_comm_import_blobs: exchange context not enabled");
        const auto expected =
            static_cast<std::int64_t>(bundle->tp_size) * static_cast<std::int64_t>(bundle->exchange->blob_bytes());
        TORCH_CHECK(contig.numel() == expected, "mhc_comm_import_blobs(exchange): expected ", expected, " bytes, got ",
                    contig.numel());
        return static_cast<std::int64_t>(bundle->exchange->import_blobs(contig.data_ptr<std::uint8_t>()));
    }
    TORCH_CHECK(false, "mhc_comm_import_blobs: invalid kind ", kind, " (expected 0=oneshot or 1=exchange)");
}

void mhc_comm_close_impl(std::int64_t handle) {
    std::shared_ptr<MhcCommBundle> bundle;
    {
        auto& reg = comm_registry();
        std::lock_guard<std::mutex> lock(reg.mu);
        auto it = reg.entries.find(handle);
        if (it == reg.entries.end()) return;
        bundle = std::move(it->second);
        reg.entries.erase(it);
    }
    if (!bundle) return;
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(bundle->device));
    if (bundle->oneshot) (void)bundle->oneshot->close_imports();
    if (bundle->exchange) (void)bundle->exchange->close_imports();
}

std::tuple<bool, bool, bool, bool, std::int64_t> mhc_comm_info_impl(std::int64_t handle) {
    auto bundle = get_comm_bundle(handle);
    const bool oneshot_ready = (bundle->oneshot && bundle->oneshot->ready());
    const bool exchange_ready = (bundle->exchange && bundle->exchange->ready());
    const bool mc_ready = (exchange_ready && bundle->exchange->multicast_ready());
    const bool mc_ordered = (mc_ready && bundle->exchange->multicast_rank_ordered());
    const std::int64_t mismatches =
        exchange_ready ? static_cast<std::int64_t>(bundle->exchange->multicast_probe_mismatches()) : -1;
    return {oneshot_ready, exchange_ready, mc_ready, mc_ordered, mismatches};
}

// ------------------------------------------------------------ Zero-SM P2P DMA AllGather

std::int64_t p2p_dma_create_impl(std::int64_t rank, std::int64_t tp_size, std::int64_t chunk_bytes) {
    TORCH_CHECK(tp_size >= 2 && tp_size <= peer::kMaxRanks, "p2p_dma_create: unsupported tp_size ", tp_size);
    TORCH_CHECK(rank >= 0 && rank < tp_size, "p2p_dma_create: rank out of range");
    TORCH_CHECK(chunk_bytes > 0, "p2p_dma_create: chunk_bytes must be > 0");
    auto ctx = std::make_shared<P2pDmaAllGatherContext>(
        static_cast<int>(rank), static_cast<int>(tp_size), static_cast<std::size_t>(chunk_bytes));
    TORCH_CHECK(ctx->error().empty(), "P2pDmaAllGatherContext create failed: ", ctx->error());
    auto& reg = p2p_dma_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    const std::int64_t handle = reg.next_handle++;
    reg.entries.emplace(handle, std::move(ctx));
    return handle;
}

at::Tensor p2p_dma_export_blob_impl(std::int64_t handle) {
    auto ctx = get_p2p_dma(handle);
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(ctx->device()));
    const auto nbytes = static_cast<std::int64_t>(ctx->blob_bytes());
    at::Tensor blob = at::empty({nbytes}, at::TensorOptions().dtype(at::kByte).device(at::kCPU));
    const int rc = ctx->export_blob(blob.data_ptr<std::uint8_t>());
    TORCH_CHECK(rc == 0, "p2p_dma_export_blob failed: ", ctx->error());
    return blob;
}

std::int64_t p2p_dma_import_blobs_impl(std::int64_t handle, const at::Tensor& blobs_2d_u8) {
    auto ctx = get_p2p_dma(handle);
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(ctx->device()));
    TORCH_CHECK(blobs_2d_u8.device().is_cpu(), "p2p_dma_import_blobs: blobs must be on CPU");
    TORCH_CHECK(blobs_2d_u8.scalar_type() == at::kByte, "p2p_dma_import_blobs: blobs must have dtype uint8");
    const at::Tensor contig = blobs_2d_u8.contiguous();
    const auto expected =
        static_cast<std::int64_t>(ctx->tp()) * static_cast<std::int64_t>(ctx->blob_bytes());
    TORCH_CHECK(contig.numel() == expected, "p2p_dma_import_blobs: expected ", expected, " bytes, got ",
                contig.numel());
    return static_cast<std::int64_t>(ctx->import_blobs(contig.data_ptr<std::uint8_t>()));
}

void p2p_dma_allgather_impl(std::int64_t handle, const at::Tensor& send_buf, const at::Tensor& recv_buf) {
    auto ctx = get_p2p_dma(handle);
    TORCH_CHECK(ctx->ready(), "p2p_dma_allgather: context not ready (", ctx->error(), ")");
    TORCH_CHECK(send_buf.is_cuda() && recv_buf.is_cuda(), "p2p_dma_allgather: tensors must be on CUDA");
    TORCH_CHECK(send_buf.get_device() == ctx->device() && recv_buf.get_device() == ctx->device(),
                "p2p_dma_allgather: device mismatch");
    TORCH_CHECK(send_buf.is_contiguous() && recv_buf.is_contiguous(),
                "p2p_dma_allgather: tensors must be contiguous");
    const std::size_t send_bytes = static_cast<std::size_t>(send_buf.numel()) * send_buf.element_size();
    const std::size_t recv_bytes = static_cast<std::size_t>(recv_buf.numel()) * recv_buf.element_size();
    TORCH_CHECK(recv_bytes == static_cast<std::size_t>(ctx->tp()) * send_bytes,
                "p2p_dma_allgather: recv_buf bytes (", recv_bytes, ") != tp * send_buf bytes (",
                static_cast<std::size_t>(ctx->tp()) * send_bytes, ")");
    if (send_bytes == 0) return;

    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(ctx->device()));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(ctx->device())).stream();
    const auto status = ctx->all_gather(send_buf.data_ptr(), recv_buf.data_ptr(), send_bytes, stream);
    TORCH_CHECK(status == cudaSuccess, "p2p_dma_allgather failed: ", cudaGetErrorString(status),
                ctx->error().empty() ? "" : (std::string(" (") + ctx->error() + ")"));
}

void p2p_dma_close_impl(std::int64_t handle) {
    std::shared_ptr<P2pDmaAllGatherContext> ctx;
    {
        auto& reg = p2p_dma_registry();
        std::lock_guard<std::mutex> lock(reg.mu);
        auto it = reg.entries.find(handle);
        if (it == reg.entries.end()) return;
        ctx = std::move(it->second);
        reg.entries.erase(it);
    }
    if (!ctx) return;
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(ctx->device()));
    (void)ctx->close_imports();
}

bool p2p_dma_ready_impl(std::int64_t handle) {
    auto& reg = p2p_dma_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    auto it = reg.entries.find(handle);
    return it != reg.entries.end() && it->second != nullptr && it->second->ready();
}

bool nvls_allow_unordered() {
    const char* env = std::getenv("KEEL_DEEPSEEK_V41_NVLS_ALLOW_UNORDERED");
    if (env == nullptr || env[0] == '\0') return true;
    return !(env[0] == '0' && env[1] == '\0');
}

CommMode checked_comm_mode(std::int64_t value, const MhcCommBundle& bundle, bool combine) {
    TORCH_CHECK(value >= 0 && value <= static_cast<std::int64_t>(CommMode::kExchangeNvls),
                "invalid mHC comm_mode: ", value);
    const auto mode = static_cast<CommMode>(value);
    TORCH_CHECK(!combine || (mode != CommMode::kExchangeLamport && mode != CommMode::kExchangePull),
                "mHC slot combine requires Auto, Oneshot, TwoStep or NVLS");
    if (mode == CommMode::kExchangeNvls && !nvls_allow_unordered()) {
        TORCH_CHECK(bundle.exchange && bundle.exchange->multicast_rank_ordered(),
                    "NVLS rank ordering required by KEEL_DEEPSEEK_V41_NVLS_ALLOW_UNORDERED=0");
    }
    return mode;
}

bool tp4_prefer_nvls() {
    const char* env = std::getenv("KEEL_DEEPSEEK_V41_TP4_PREFER_NVLS");
    return env != nullptr && env[0] != '\0' && !(env[0] == '0' && env[1] == '\0');
}

bool can_auto_nvls(const MhcCommBundle& bundle, std::int64_t rows, bool x_is_f32) {
    if (bundle.tp_size < 4 || !bundle.exchange || !bundle.exchange->ready() || !bundle.exchange->multicast_ready()) {
        return false;
    }
    if (!bundle.exchange->multicast_rank_ordered() && !nvls_allow_unordered()) {
        return false;
    }
    if (bundle.tp_size < 8) {
        // Single-kernel Fused Two-Step P2P (including dbuf at T=2048..16384) is the
        // default below TP8 and remains strict rank-ordered bit-exact. Chunked L2-hot
        // dbuf NVLS SHARP is opt-in via KEEL_DEEPSEEK_V41_TP4_PREFER_NVLS=1 (covers up
        // to T=16384) or explicit comm_mode=kExchangeNvls (5).
        if (!tp4_prefer_nvls()) return false;
        return rows <= 16384;
    }
    return rows <= (x_is_f32 ? 256 : 384);
}

// ------------------------------------------------------------ TP Junction Step
//
// Collective precondition: every rank in the TP group must invoke a TP step
// with valid, aligned, non-overlapping tensors and a compatible comm_mode.
// Per-rank validation rejects invalid inputs locally before launching GPU
// communication; asymmetric single-rank caller errors are bounded on peers by
// the wait timeout (KEEL_MHC_WAIT_TIMEOUT_MS).

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, c10::optional<at::Tensor>>
mhc_junction_tp_step_impl(std::int64_t comm_handle, const at::Tensor& x_partial, const at::Tensor& residual,
                          const at::Tensor& post_mix, const at::Tensor& res_mix,
                          const c10::optional<at::Tensor>& pre_mix, const at::Tensor& hc_fn, const at::Tensor& hc_scale,
                          const at::Tensor& hc_base, const at::Tensor& norm_weight,
                          const c10::optional<at::Tensor>& engram_kv, const c10::optional<at::Tensor>& engram_q_weight,
                          const c10::optional<at::Tensor>& engram_k_weight,
                          const c10::optional<at::Tensor>& engram_token_mask, bool capture_aux, double rms_norm_eps,
                          double hc_eps, double hc_post_alpha, std::int64_t hc_sinkhorn_iters, double norm_eps,
                          double engram_clamp, std::int64_t comm_mode, const c10::optional<at::Tensor>& engram_weight,
                          const c10::optional<at::Tensor>& aux_out, bool split_mixes,
                          const c10::optional<at::Tensor>& residual_out_opt,
                          const c10::optional<at::Tensor>& normed_out_opt,
                          const c10::optional<at::Tensor>& post_mix_out_opt,
                          const c10::optional<at::Tensor>& res_mix_out_opt,
                          const c10::optional<at::Tensor>& next_pre_mix_out_opt, bool defer_mixes,
                          bool norm_only, const c10::optional<at::Tensor>& fp8_out_opt,
                          const c10::optional<at::Tensor>& fp8_scale_out_opt, bool skip_bf16_normed,
                          const c10::optional<at::Tensor>& fp8_tok_out_opt,
                          const c10::optional<at::Tensor>& fp8_tok_scale_out_opt,
                          const c10::optional<at::Tensor>& reduced_y_out_opt,
                          const c10::optional<at::Tensor>& reduced_y_row_map_opt,
                          std::int64_t reduced_y_begin, std::int64_t reduced_y_end) {
    auto bundle = get_comm_bundle(comm_handle);

    TORCH_CHECK(x_partial.is_cuda() && x_partial.is_contiguous(),
                "mhc_junction_tp_step: x_partial must be contiguous CUDA tensor");
    TORCH_CHECK(x_partial.scalar_type() == at::kBFloat16 || x_partial.scalar_type() == at::kFloat,
                "mhc_junction_tp_step: x_partial must be bfloat16 or float32");
    TORCH_CHECK(x_partial.dim() == 2 && x_partial.size(1) == kHidden,
                "mhc_junction_tp_step: x_partial must have shape [T, 5120]");
    check_aligned(x_partial, 16u, "mhc_junction_tp_step", "x_partial");
    TORCH_CHECK(hc_sinkhorn_iters >= 1, "hc_sinkhorn_iters must be >= 1");

    const std::int64_t rows = x_partial.size(0);
    const int device = x_partial.get_device();
    TORCH_CHECK(device == bundle->device, "mhc_junction_tp_step: tensor device mismatch with comm_handle");
    TORCH_CHECK(rows <= static_cast<std::int64_t>(bundle->max_rows),
                "mhc_junction_tp_step: rows (", rows, ") exceeds comm max_rows (", bundle->max_rows, ")");

    TORCH_CHECK(residual.is_cuda() && residual.is_contiguous() && residual.scalar_type() == at::kBFloat16 &&
                    residual.get_device() == device && residual.dim() == 3 && residual.size(0) == rows &&
                    residual.size(1) == kStreams && residual.size(2) == kHidden,
                "residual must have shape [T, 4, 5120] bfloat16");
    check_aligned(residual, 16u, "mhc_junction_tp_step", "residual");
    validate_post_mix(post_mix, rows, device);
    TORCH_CHECK(res_mix.is_cuda() && res_mix.is_contiguous() && res_mix.scalar_type() == at::kFloat &&
                    res_mix.get_device() == device && res_mix.dim() == 3 && res_mix.size(0) == rows &&
                    res_mix.size(1) == kStreams && res_mix.size(2) == kStreams,
                "res_mix must have shape [T, 4, 4] float32");
    check_aligned(res_mix, 16u, "mhc_junction_tp_step", "res_mix");
    if (pre_mix.has_value()) {
        const auto& pm = *pre_mix;
        TORCH_CHECK(pm.is_cuda() && pm.is_contiguous() && pm.scalar_type() == at::kFloat &&
                        pm.get_device() == device && pm.dim() == 2 && pm.size(0) == rows && pm.size(1) == kStreams,
                    "pre_mix must have shape [T, 4] float32");
        check_aligned(pm, 16u, "mhc_junction_tp_step", "pre_mix");
    }
    validate_common_weights(hc_fn, hc_scale, hc_base, norm_weight, device, kFlat, false);
    if (norm_only) {
        TORCH_CHECK(!engram_kv.has_value(), "mhc_junction_tp_step: norm_only does not support engram_kv");
    }

    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    const auto bf16_opts = residual.options().dtype(at::kBFloat16);
    const auto f32_opts = residual.options().dtype(at::kFloat);

    at::Tensor residual_out =
        norm_only ? at::empty({0}, bf16_opts)
                  : validate_or_alloc_bf16_3d(residual_out_opt, rows, device, bf16_opts, &residual,
                                              "mhc_junction_tp_step");
    at::Tensor next_post = norm_only ? at::empty({0}, f32_opts)
                                     : validate_or_alloc_f32_2d(post_mix_out_opt, rows, device, f32_opts,
                                                                "mhc_junction_tp_step");
    at::Tensor next_res = norm_only ? at::empty({0}, f32_opts)
                                    : validate_or_alloc_f32_3d(res_mix_out_opt, rows, device, f32_opts,
                                                               "mhc_junction_tp_step");
    at::Tensor normed = validate_or_alloc_bf16_2d(normed_out_opt, rows, device, bf16_opts, "mhc_junction_tp_step");
    at::Tensor next_pre = norm_only ? at::empty({0}, f32_opts)
                                    : validate_or_alloc_f32_2d(next_pre_mix_out_opt, rows, device, f32_opts,
                                                               "mhc_junction_tp_step");
    c10::optional<at::Tensor> aux_opt;
    Bf16Bits* aux_ptr = nullptr;
    std::size_t aux_stride = kHidden;
    bind_aux_output(aux_out, capture_aux, rows, device, bf16_opts, aux_opt, aux_ptr, aux_stride);

    const bool hc_fn_packed = is_packed_fn(hc_fn);
    MhcPostPreParams p{};
    p.rows = static_cast<std::uint32_t>(rows);
    p.residual_in = reinterpret_cast<const Bf16Bits*>(residual.data_ptr());
    p.post_mix_in = post_mix.data_ptr<float>();
    p.res_mix_in = res_mix.data_ptr<float>();
    p.pre_mix_in = pre_mix.has_value() ? pre_mix->data_ptr<float>() : nullptr;
    p.hc_fn = hc_fn_packed ? nullptr : hc_fn.data_ptr<float>();
    p.hc_scale = hc_scale.data_ptr<float>();
    p.hc_base = hc_base.data_ptr<float>();
    p.norm_weight = norm_weight.data_ptr();
    p.residual_out = norm_only ? nullptr : reinterpret_cast<Bf16Bits*>(residual_out.data_ptr());
    p.post_mix_out = norm_only ? nullptr : next_post.data_ptr<float>();
    p.res_mix_out = norm_only ? nullptr : next_res.data_ptr<float>();
    p.normed_out = reinterpret_cast<Bf16Bits*>(normed.data_ptr());
    p.next_pre_mix_out = norm_only ? nullptr : next_pre.data_ptr<float>();
    p.aux_out = aux_ptr;
    p.aux_row_stride = aux_stride;
    p.skip_mixes = split_mixes || hc_fn_packed || norm_only;
    p.norm_only = norm_only;
    p.hp.rms_norm_eps = static_cast<float>(rms_norm_eps);
    p.hp.hc_eps = static_cast<float>(hc_eps);
    p.hp.hc_post_alpha = static_cast<float>(hc_post_alpha);
    p.hp.hc_sinkhorn_iters = static_cast<int>(hc_sinkhorn_iters);
    p.hp.norm_eps = static_cast<float>(norm_eps);
    p.hp.engram_clamp = static_cast<float>(engram_clamp);

    // Validate all optional bindings, aliasing constraints, and communication mode
    // before synchronizing deferred mixes or launching collectives.
    validate_and_bind_engram(p, rows, device, engram_kv, engram_q_weight, engram_k_weight, engram_token_mask,
                             engram_weight);
    validate_and_bind_fp8_tok(p, rows, device, fp8_tok_out_opt, fp8_tok_scale_out_opt, "mhc_junction_tp_step");
    validate_and_bind_fp8(p, rows, device, fp8_out_opt, fp8_scale_out_opt, skip_bf16_normed, "mhc_junction_tp_step",
                          p.fp8_tok_out != nullptr);
    validate_and_bind_reduced_y(p, rows, device, reduced_y_out_opt, reduced_y_row_map_opt, reduced_y_begin,
                                reduced_y_end, "mhc_junction_tp_step");

    if (rows > 0) {
        TensorOverlapChecker<32> overlaps;
        overlaps.add("x_partial", x_partial, false);
        overlaps.add("residual", residual, false);
        overlaps.add("post_mix", post_mix, false);
        overlaps.add("res_mix", res_mix, false);
        overlaps.add_opt("pre_mix", pre_mix, false);
        overlaps.add("norm_weight", norm_weight, false);
        if (!norm_only) {
            overlaps.add("hc_fn", hc_fn, false);
            overlaps.add("hc_scale", hc_scale, false);
            overlaps.add("hc_base", hc_base, false);
            overlaps.add("residual_out", residual_out, true);
            overlaps.add("post_mix_out", next_post, true);
            overlaps.add("res_mix_out", next_res, true);
            overlaps.add("next_pre_mix_out", next_pre, true);
        }
        if (engram_kv.has_value()) {
            overlaps.add("engram_kv", *engram_kv, false);
            if (engram_weight.has_value()) {
                overlaps.add("engram_weight", *engram_weight, false);
            } else {
                overlaps.add_opt("engram_q_weight", engram_q_weight, false);
                overlaps.add_opt("engram_k_weight", engram_k_weight, false);
            }
            overlaps.add_opt("engram_token_mask", engram_token_mask, false);
        }
        if (!p.skip_bf16_normed) {
            overlaps.add("normed_out", normed, true);
        }
        overlaps.add_opt("aux_out", aux_opt, true);
        if (p.fp8_out != nullptr) {
            overlaps.add_opt("fp8_out", fp8_out_opt, true);
            overlaps.add_opt("fp8_scale_out", fp8_scale_out_opt, true);
        }
        if (p.fp8_tok_out != nullptr) {
            overlaps.add_opt("fp8_tok_out", fp8_tok_out_opt, true);
            overlaps.add_opt("fp8_tok_scale_out", fp8_tok_scale_out_opt, true);
        }
        if (p.reduced_y_out != nullptr) {
            overlaps.add_opt("reduced_y_out", reduced_y_out_opt, true);
            if (p.reduced_y_row_map != nullptr) {
                overlaps.add_opt("reduced_y_row_map", reduced_y_row_map_opt, false);
            }
        }
        overlaps.check_all("mhc_junction_tp_step");
    }

    const bool x_is_f32 = (x_partial.scalar_type() == at::kFloat);
    const bool weight_is_f32 = (norm_weight.scalar_type() == at::kFloat);

    // Auto (TP, dtype, T) dispatch thresholds:
    // TP4 BF16: Oneshot <= 96, Single-kernel Fused P2P > 96 (ch4 <= 320, ch2 321..512, ch1 513..1024, dbuf > 1024;
    //           engram_kv != nullptr uses single-kernel fused engram; explicit comm_mode=kExchangeNvls or
    //           KEEL_DEEPSEEK_V41_TP4_PREFER_NVLS=1 uses single-kernel Fused NVLS).
    // TP4 FP32: Oneshot <= 48, Single-kernel Fused P2P > 48.
    // TP8 BF16: Oneshot <= 24, Fused NVLS 25..384 (when rank-ordered or allowed), Fused/Two-Step P2P > 384.
    // TP8 FP32: Oneshot <= 12, Fused NVLS 13..256 (when rank-ordered or allowed), Fused/Two-Step P2P > 256.
    CommMode selected = checked_comm_mode(comm_mode, *bundle, /*combine=*/false);
    PartialSource ex_src{};
    if (rows > 0) {
        if (selected == CommMode::kAuto) {
            const std::int64_t oneshot_max_rows =
                (bundle->tp_size >= 8) ? (x_is_f32 ? 12 : 24) : (x_is_f32 ? 48 : 96);
            const bool can_oneshot =
                bundle->oneshot && bundle->oneshot->ready() && rows <= oneshot_max_rows &&
                rows <= static_cast<std::int64_t>(bundle->oneshot->capacity());
            if (can_oneshot) {
                selected = CommMode::kOneshot;
            } else if (bundle->exchange && bundle->exchange->ready()) {
                if (can_auto_nvls(*bundle, rows, x_is_f32)) {
                    selected = CommMode::kExchangeNvls;
                } else {
                    selected = CommMode::kExchangeTwoStep;
                }
            } else if (bundle->oneshot && bundle->oneshot->ready() &&
                       rows <= static_cast<std::int64_t>(bundle->oneshot->capacity())) {
                selected = CommMode::kOneshot;
            } else {
                TORCH_CHECK(false, "mhc_junction_tp_step: no ready comm context covers rows=", rows);
            }
        }
        if (selected == CommMode::kOneshot) {
            TORCH_CHECK(bundle->oneshot && bundle->oneshot->ready(),
                        "mhc_junction_tp_step: oneshot context is not ready");
            TORCH_CHECK(rows <= static_cast<std::int64_t>(bundle->oneshot->capacity()),
                        "mhc_junction_tp_step: rows exceeds oneshot capacity");
            bundle->oneshot->bind(&p.partials);
            p.partials.local = x_partial.data_ptr();
        } else {
            TORCH_CHECK(bundle->exchange && bundle->exchange->ready(),
                        "mhc_junction_tp_step: exchange context is not ready");
            if (selected == CommMode::kExchangeNvls) {
                TORCH_CHECK(bundle->exchange->multicast_ready(),
                            "mhc_junction_tp_step: NVLS multicast is not available on this comm context");
            }
            TORCH_CHECK(bundle->exchange->bind(&ex_src) == 0, "mhc_junction_tp_step: exchange bind failed");
            TORCH_CHECK(rows <= static_cast<std::int64_t>(ex_src.capacity),
                        "mhc_junction_tp_step: rows (", rows, ") exceeds exchange capacity (", ex_src.capacity, ")");
            if (selected == CommMode::kExchangeLamport) {
                TORCH_CHECK(rows <= static_cast<std::int64_t>(ex_src.lamport_capacity),
                            "mhc_junction_tp_step: rows (", rows, ") exceeds Lamport exchange capacity (",
                            ex_src.lamport_capacity, ")");
            }
        }
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device)).stream();
    sync_pending_mixes(device, stream);
    if (rows == 0) {
        return {residual_out, next_post, next_res, normed, next_pre, aux_opt};
    }

    bool used_fused_exchange = false;
    if (selected == CommMode::kOneshot) {
        check_cuda(launch_mhc_oneshot_tp_step(p, bundle->tp_size, x_is_f32, weight_is_f32, stream),
                   "launch_mhc_oneshot_tp_step");
    } else {
        const std::uint32_t shard_cap = shard_capacity(static_cast<std::uint32_t>(rows), bundle->tp_size);
        const bool want_fused_p2p = (bundle->tp_size == 4) ? true : (shard_cap >= 128u);
        if (selected == CommMode::kExchangeNvls) {
            p.x = x_partial.data_ptr();
            check_cuda(launch_mhc_exchange_nvls_post_pre(ex_src, p, bundle->tp_size, x_is_f32, weight_is_f32, stream),
                       "launch_mhc_exchange_nvls_post_pre");
            used_fused_exchange = true;
        } else if (selected == CommMode::kExchangeTwoStep && want_fused_p2p) {
            p.x = x_partial.data_ptr();
            check_cuda(launch_mhc_exchange_p2p_post_pre(ex_src, p, bundle->tp_size, x_is_f32, weight_is_f32, stream),
                       "launch_mhc_exchange_p2p_post_pre");
            used_fused_exchange = true;
        } else {
            check_cuda(launch_mhc_exchange_ar(ex_src, x_partial.data_ptr(), static_cast<std::uint32_t>(rows),
                                              bundle->tp_size, x_is_f32, selected, stream),
                       "launch_mhc_exchange_ar");

            p.x = nullptr;
            p.ag_base = (selected == CommMode::kExchangeNvls) ? bundle->exchange->unicast_ag_base()
                                                              : bundle->exchange->ag_base();
            p.ag_parity_stride = bundle->exchange->ag_parity_stride();
            p.ag_epoch = bundle->exchange->epoch();
            check_cuda(launch_mhc_fused_post_pre(p, /*x_is_f32=*/false, weight_is_f32, stream),
                       "launch_mhc_fused_post_pre(exchange)");
        }
    }

    if (!norm_only && (split_mixes || hc_fn_packed || used_fused_exchange)) {
        MhcMixesParams mp{};
        mp.rows = p.rows;
        mp.act = p.residual_out;
        bind_hc_fn_to_mixes(mp, hc_fn);
        mp.broadcast_fn = false;
        mp.hc_scale = p.hc_scale;
        mp.hc_base = p.hc_base;
        mp.post_mix_out = p.post_mix_out;
        mp.res_mix_out = p.res_mix_out;
        mp.next_pre_mix_out = p.next_pre_mix_out;
        mp.hp = p.hp;
        if (split_mixes) {
            if (defer_mixes) {
                stage_deferred_mixes(device, mp, residual_out, next_post, next_res, next_pre, hc_fn, hc_scale,
                                     hc_base);
            } else {
                dispatch_side_mixes(device, stream, mp, residual_out, next_post, next_res, next_pre);
            }
        } else {
            check_cuda(launch_mhc_mixes(mp, stream), "launch_mhc_mixes(tp_step_f16)");
        }
    }
    return {residual_out, next_post, next_res, normed, next_pre, aux_opt};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, c10::optional<at::Tensor>>
mhc_junction_tp_step_combine_impl(
    std::int64_t comm_handle, const at::Tensor& slots_fp32, const at::Tensor& topk_ids,
    const c10::optional<at::Tensor>& shared_out, const at::Tensor& residual, const at::Tensor& post_mix,
    const at::Tensor& res_mix, const c10::optional<at::Tensor>& pre_mix, const at::Tensor& hc_fn,
    const at::Tensor& hc_scale, const at::Tensor& hc_base, const at::Tensor& norm_weight,
    const c10::optional<at::Tensor>& engram_kv, const c10::optional<at::Tensor>& engram_q_weight,
    const c10::optional<at::Tensor>& engram_k_weight, const c10::optional<at::Tensor>& engram_token_mask,
    bool capture_aux, double rms_norm_eps, double hc_eps, double hc_post_alpha, std::int64_t hc_sinkhorn_iters,
    double norm_eps, double engram_clamp, std::int64_t comm_mode, const c10::optional<at::Tensor>& engram_weight,
    const c10::optional<at::Tensor>& aux_out, bool split_mixes, const c10::optional<at::Tensor>& residual_out_opt,
    const c10::optional<at::Tensor>& normed_out_opt, const c10::optional<at::Tensor>& post_mix_out_opt,
    const c10::optional<at::Tensor>& res_mix_out_opt, const c10::optional<at::Tensor>& next_pre_mix_out_opt,
    bool defer_mixes, bool norm_only, const c10::optional<at::Tensor>& fp8_out_opt,
    const c10::optional<at::Tensor>& fp8_scale_out_opt, bool skip_bf16_normed,
    const c10::optional<at::Tensor>& reduced_y_out_opt,
    const c10::optional<at::Tensor>& reduced_y_row_map_opt,
    std::int64_t reduced_y_begin, std::int64_t reduced_y_end) {
    auto bundle = get_comm_bundle(comm_handle);
    TORCH_CHECK(hc_sinkhorn_iters >= 1, "hc_sinkhorn_iters must be >= 1");

    MhcCombineParams combine{};
    std::int64_t rows = 0;
    int device = -1;
    validate_and_bind_combine(combine, slots_fp32, topk_ids, shared_out, rows, device, "mhc_junction_tp_step_combine");

    TORCH_CHECK(device == bundle->device, "mhc_junction_tp_step_combine: tensor device mismatch with comm_handle");
    TORCH_CHECK(rows <= static_cast<std::int64_t>(bundle->max_rows),
                "mhc_junction_tp_step_combine: rows (", rows, ") exceeds comm max_rows (", bundle->max_rows, ")");

    TORCH_CHECK(residual.is_cuda() && residual.is_contiguous() && residual.scalar_type() == at::kBFloat16 &&
                    residual.get_device() == device && residual.dim() == 3 && residual.size(0) == rows &&
                    residual.size(1) == kStreams && residual.size(2) == kHidden,
                "residual must have shape [T, 4, 5120] bfloat16");
    check_aligned(residual, 16u, "mhc_junction_tp_step_combine", "residual");
    validate_post_mix(post_mix, rows, device);
    TORCH_CHECK(res_mix.is_cuda() && res_mix.is_contiguous() && res_mix.scalar_type() == at::kFloat &&
                    res_mix.get_device() == device && res_mix.dim() == 3 && res_mix.size(0) == rows &&
                    res_mix.size(1) == kStreams && res_mix.size(2) == kStreams,
                "res_mix must have shape [T, 4, 4] float32");
    check_aligned(res_mix, 16u, "mhc_junction_tp_step_combine", "res_mix");
    if (pre_mix.has_value()) {
        const auto& pm = *pre_mix;
        TORCH_CHECK(pm.is_cuda() && pm.is_contiguous() && pm.scalar_type() == at::kFloat &&
                        pm.get_device() == device && pm.dim() == 2 && pm.size(0) == rows && pm.size(1) == kStreams,
                    "pre_mix must have shape [T, 4] float32");
        check_aligned(pm, 16u, "mhc_junction_tp_step_combine", "pre_mix");
    }
    validate_common_weights(hc_fn, hc_scale, hc_base, norm_weight, device, kFlat, false);
    if (norm_only) {
        TORCH_CHECK(!engram_kv.has_value(), "mhc_junction_tp_step_combine: norm_only does not support engram_kv");
    }

    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    const auto bf16_opts = residual.options().dtype(at::kBFloat16);
    const auto f32_opts = residual.options().dtype(at::kFloat);

    at::Tensor residual_out =
        norm_only ? at::empty({0}, bf16_opts)
                  : validate_or_alloc_bf16_3d(residual_out_opt, rows, device, bf16_opts, &residual,
                                              "mhc_junction_tp_step_combine");
    at::Tensor next_post = norm_only ? at::empty({0}, f32_opts)
                                     : validate_or_alloc_f32_2d(post_mix_out_opt, rows, device, f32_opts,
                                                                "mhc_junction_tp_step_combine");
    at::Tensor next_res = norm_only ? at::empty({0}, f32_opts)
                                    : validate_or_alloc_f32_3d(res_mix_out_opt, rows, device, f32_opts,
                                                               "mhc_junction_tp_step_combine");
    at::Tensor normed = validate_or_alloc_bf16_2d(normed_out_opt, rows, device, bf16_opts, "mhc_junction_tp_step_combine");
    at::Tensor next_pre = norm_only ? at::empty({0}, f32_opts)
                                    : validate_or_alloc_f32_2d(next_pre_mix_out_opt, rows, device, f32_opts,
                                                               "mhc_junction_tp_step_combine");
    c10::optional<at::Tensor> aux_opt;
    Bf16Bits* aux_ptr = nullptr;
    std::size_t aux_stride = kHidden;
    bind_aux_output(aux_out, capture_aux, rows, device, bf16_opts, aux_opt, aux_ptr, aux_stride);

    MhcPostPreParams p{};
    p.rows = static_cast<std::uint32_t>(rows);
    p.residual_in = reinterpret_cast<const Bf16Bits*>(residual.data_ptr());
    p.post_mix_in = post_mix.data_ptr<float>();
    p.res_mix_in = res_mix.data_ptr<float>();
    p.pre_mix_in = pre_mix.has_value() ? pre_mix->data_ptr<float>() : nullptr;
    p.hc_fn = is_packed_fn(hc_fn) ? nullptr : hc_fn.data_ptr<float>();
    p.hc_scale = hc_scale.data_ptr<float>();
    p.hc_base = hc_base.data_ptr<float>();
    p.norm_weight = norm_weight.data_ptr();
    p.residual_out = norm_only ? nullptr : reinterpret_cast<Bf16Bits*>(residual_out.data_ptr());
    p.post_mix_out = norm_only ? nullptr : next_post.data_ptr<float>();
    p.res_mix_out = norm_only ? nullptr : next_res.data_ptr<float>();
    p.normed_out = reinterpret_cast<Bf16Bits*>(normed.data_ptr());
    p.next_pre_mix_out = norm_only ? nullptr : next_pre.data_ptr<float>();
    p.aux_out = aux_ptr;
    p.aux_row_stride = aux_stride;
    p.skip_mixes = true;  // Always use u4_nomix_combine + launch_mhc_mixes (split or synchronous)
    p.norm_only = norm_only;
    p.combine = combine;
    p.hp.rms_norm_eps = static_cast<float>(rms_norm_eps);
    p.hp.hc_eps = static_cast<float>(hc_eps);
    p.hp.hc_post_alpha = static_cast<float>(hc_post_alpha);
    p.hp.hc_sinkhorn_iters = static_cast<int>(hc_sinkhorn_iters);
    p.hp.norm_eps = static_cast<float>(norm_eps);
    p.hp.engram_clamp = static_cast<float>(engram_clamp);

    // Validate all optional bindings, aliasing constraints, and communication mode
    // before synchronizing deferred mixes or launching collectives.
    validate_and_bind_engram(p, rows, device, engram_kv, engram_q_weight, engram_k_weight, engram_token_mask,
                             engram_weight);
    validate_and_bind_fp8(p, rows, device, fp8_out_opt, fp8_scale_out_opt, skip_bf16_normed, "mhc_junction_tp_step_combine");
    validate_and_bind_reduced_y(p, rows, device, reduced_y_out_opt, reduced_y_row_map_opt, reduced_y_begin,
                                reduced_y_end, "mhc_junction_tp_step_combine");

    if (rows > 0) {
        TensorOverlapChecker<32> overlaps;
        overlaps.add("slots", slots_fp32, false);
        overlaps.add("topk_ids", topk_ids, false);
        overlaps.add_opt("shared_out", shared_out, false);
        overlaps.add("residual", residual, false);
        overlaps.add("post_mix", post_mix, false);
        overlaps.add("res_mix", res_mix, false);
        overlaps.add_opt("pre_mix", pre_mix, false);
        overlaps.add("norm_weight", norm_weight, false);
        if (!norm_only) {
            overlaps.add("hc_fn", hc_fn, false);
            overlaps.add("hc_scale", hc_scale, false);
            overlaps.add("hc_base", hc_base, false);
            overlaps.add("residual_out", residual_out, true);
            overlaps.add("post_mix_out", next_post, true);
            overlaps.add("res_mix_out", next_res, true);
            overlaps.add("next_pre_mix_out", next_pre, true);
        }
        if (engram_kv.has_value()) {
            overlaps.add("engram_kv", *engram_kv, false);
            if (engram_weight.has_value()) {
                overlaps.add("engram_weight", *engram_weight, false);
            } else {
                overlaps.add_opt("engram_q_weight", engram_q_weight, false);
                overlaps.add_opt("engram_k_weight", engram_k_weight, false);
            }
            overlaps.add_opt("engram_token_mask", engram_token_mask, false);
        }
        if (!p.skip_bf16_normed) {
            overlaps.add("normed_out", normed, true);
        }
        overlaps.add_opt("aux_out", aux_opt, true);
        if (p.fp8_out != nullptr) {
            overlaps.add_opt("fp8_out", fp8_out_opt, true);
            overlaps.add_opt("fp8_scale_out", fp8_scale_out_opt, true);
        }
        if (p.reduced_y_out != nullptr) {
            overlaps.add_opt("reduced_y_out", reduced_y_out_opt, true);
            if (p.reduced_y_row_map != nullptr) {
                overlaps.add_opt("reduced_y_row_map", reduced_y_row_map_opt, false);
            }
        }
        overlaps.check_all("mhc_junction_tp_step_combine");
    }

    const bool weight_is_f32 = (norm_weight.scalar_type() == at::kFloat);

    CommMode selected = checked_comm_mode(comm_mode, *bundle, /*combine=*/true);
    PartialSource ex_src{};
    if (rows > 0) {
        if (selected == CommMode::kAuto) {
            const std::int64_t oneshot_max_rows = (bundle->tp_size >= 8) ? 24 : 112;
            const bool can_oneshot =
                bundle->oneshot && bundle->oneshot->ready() && rows <= oneshot_max_rows &&
                rows <= static_cast<std::int64_t>(bundle->oneshot->capacity());
            if (can_oneshot) {
                selected = CommMode::kOneshot;
            } else if (bundle->exchange && bundle->exchange->ready()) {
                if (can_auto_nvls(*bundle, rows, /*x_is_f32=*/false)) {
                    selected = CommMode::kExchangeNvls;
                } else {
                    selected = CommMode::kExchangeTwoStep;
                }
            } else if (bundle->oneshot && bundle->oneshot->ready() &&
                       rows <= static_cast<std::int64_t>(bundle->oneshot->capacity())) {
                selected = CommMode::kOneshot;
            } else {
                TORCH_CHECK(false, "mhc_junction_tp_step_combine: no ready comm context covers rows=", rows);
            }
        }
        if (selected == CommMode::kOneshot) {
            TORCH_CHECK(bundle->oneshot && bundle->oneshot->ready(),
                        "mhc_junction_tp_step_combine: oneshot context is not ready");
            TORCH_CHECK(rows <= static_cast<std::int64_t>(bundle->oneshot->capacity()),
                        "mhc_junction_tp_step_combine: rows exceeds oneshot capacity");
            bundle->oneshot->bind(&p.partials);
        } else {
            TORCH_CHECK(bundle->exchange && bundle->exchange->ready(),
                        "mhc_junction_tp_step_combine: exchange context is not ready");
            if (selected == CommMode::kExchangeNvls) {
                TORCH_CHECK(bundle->exchange->multicast_ready(),
                            "mhc_junction_tp_step_combine: NVLS multicast is not available on this comm context");
            }
            TORCH_CHECK(bundle->exchange->bind(&ex_src) == 0, "mhc_junction_tp_step_combine: exchange bind failed");
        }
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device)).stream();
    sync_pending_mixes(device, stream);
    if (rows == 0) {
        return {residual_out, next_post, next_res, normed, next_pre, aux_opt};
    }

    if (selected == CommMode::kOneshot) {
        check_cuda(launch_mhc_oneshot_tp_step_combine(p, bundle->tp_size, weight_is_f32, stream),
                   "launch_mhc_oneshot_tp_step_combine");
    } else {
        const std::uint32_t shard_cap = shard_capacity(static_cast<std::uint32_t>(rows), bundle->tp_size);
        const bool want_fused_p2p = (bundle->tp_size == 4) ? true : (shard_cap >= 96u);
        if (selected == CommMode::kExchangeNvls) {
            check_cuda(launch_mhc_exchange_nvls_combine_post_pre(ex_src, p, bundle->tp_size, weight_is_f32, stream),
                       "launch_mhc_exchange_nvls_combine_post_pre");
        } else if (selected == CommMode::kExchangeTwoStep && want_fused_p2p) {
            check_cuda(launch_mhc_exchange_p2p_combine_post_pre(ex_src, p, bundle->tp_size, weight_is_f32, stream),
                       "launch_mhc_exchange_p2p_combine_post_pre");
        } else {
            check_cuda(launch_mhc_exchange_ar_combine(ex_src, combine, static_cast<std::uint32_t>(rows),
                                                      bundle->tp_size, selected, stream),
                       "launch_mhc_exchange_ar_combine");

            p.x = nullptr;
            p.ag_base = (selected == CommMode::kExchangeNvls) ? bundle->exchange->unicast_ag_base()
                                                              : bundle->exchange->ag_base();
            p.ag_parity_stride = bundle->exchange->ag_parity_stride();
            p.ag_epoch = bundle->exchange->epoch();
            check_cuda(launch_mhc_fused_post_pre(p, /*x_is_f32=*/false, weight_is_f32, stream),
                       "launch_mhc_fused_post_pre(exchange_combine)");
        }
    }

    if (!norm_only) {
        MhcMixesParams mp{};
        mp.rows = p.rows;
        mp.act = p.residual_out;
        bind_hc_fn_to_mixes(mp, hc_fn);
        mp.broadcast_fn = false;
        mp.hc_scale = p.hc_scale;
        mp.hc_base = p.hc_base;
        mp.post_mix_out = p.post_mix_out;
        mp.res_mix_out = p.res_mix_out;
        mp.next_pre_mix_out = p.next_pre_mix_out;
        mp.hp = p.hp;
        if (split_mixes) {
            if (defer_mixes) {
                stage_deferred_mixes(device, mp, residual_out, next_post, next_res, next_pre, hc_fn, hc_scale, hc_base);
            } else {
                dispatch_side_mixes(device, stream, mp, residual_out, next_post, next_res, next_pre);
            }
        } else {
            check_cuda(launch_mhc_mixes(mp, stream), "launch_mhc_mixes(tp_step_combine)");
        }
    }
    return {residual_out, next_post, next_res, normed, next_pre, aux_opt};
}

std::tuple<at::Tensor, c10::optional<at::Tensor>> mhc_final_collapse_tp_step_impl(
    std::int64_t comm_handle, const at::Tensor& x_partial, const at::Tensor& residual, const at::Tensor& post_mix,
    const at::Tensor& res_mix, const at::Tensor& pre_mix, bool capture_aux, std::int64_t comm_mode,
    const c10::optional<at::Tensor>& aux_out) {
    auto bundle = get_comm_bundle(comm_handle);

    TORCH_CHECK(x_partial.is_cuda() && x_partial.is_contiguous(),
                "mhc_final_collapse_tp_step: x_partial must be contiguous CUDA tensor");
    TORCH_CHECK(x_partial.scalar_type() == at::kBFloat16 || x_partial.scalar_type() == at::kFloat,
                "mhc_final_collapse_tp_step: x_partial must be bfloat16 or float32");
    TORCH_CHECK(x_partial.dim() == 2 && x_partial.size(1) == kHidden,
                "mhc_final_collapse_tp_step: x_partial must have shape [T, 5120]");

    const std::int64_t rows = x_partial.size(0);
    const int device = x_partial.get_device();
    TORCH_CHECK(device == bundle->device, "mhc_final_collapse_tp_step: tensor device mismatch with comm_handle");
    TORCH_CHECK(rows <= static_cast<std::int64_t>(bundle->max_rows),
                "mhc_final_collapse_tp_step: rows (", rows, ") exceeds comm max_rows (", bundle->max_rows, ")");

    TORCH_CHECK(residual.is_cuda() && residual.is_contiguous() && residual.scalar_type() == at::kBFloat16 &&
                    residual.get_device() == device && residual.dim() == 3 && residual.size(0) == rows &&
                    residual.size(1) == kStreams && residual.size(2) == kHidden,
                "residual must have shape [T, 4, 5120] bfloat16");
    check_aligned(x_partial, 16u, "mhc_final_collapse_tp_step", "x_partial");
    check_aligned(residual, 16u, "mhc_final_collapse_tp_step", "residual");
    validate_post_mix(post_mix, rows, device);
    TORCH_CHECK(res_mix.is_cuda() && res_mix.is_contiguous() && res_mix.scalar_type() == at::kFloat &&
                    res_mix.get_device() == device && res_mix.dim() == 3 && res_mix.size(0) == rows &&
                    res_mix.size(1) == kStreams && res_mix.size(2) == kStreams,
                "res_mix must have shape [T, 4, 4] float32");
    check_aligned(res_mix, 16u, "mhc_final_collapse_tp_step", "res_mix");
    TORCH_CHECK(pre_mix.is_cuda() && pre_mix.is_contiguous() && pre_mix.scalar_type() == at::kFloat &&
                    pre_mix.get_device() == device && pre_mix.dim() == 2 && pre_mix.size(0) == rows &&
                    pre_mix.size(1) == kStreams,
                "pre_mix must have shape [T, 4] float32");
    check_aligned(pre_mix, 16u, "mhc_final_collapse_tp_step", "pre_mix");

    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    const auto bf16_opts = residual.options().dtype(at::kBFloat16);
    at::Tensor collapsed = at::empty({rows, kHidden}, bf16_opts);
    c10::optional<at::Tensor> aux_opt;
    Bf16Bits* aux_ptr = nullptr;
    std::size_t aux_stride = kHidden;
    bind_aux_output(aux_out, capture_aux, rows, device, bf16_opts, aux_opt, aux_ptr, aux_stride);

    MhcFinalCollapseParams p{};
    p.rows = static_cast<std::uint32_t>(rows);
    p.residual_in = reinterpret_cast<const Bf16Bits*>(residual.data_ptr());
    p.post_mix_in = post_mix.data_ptr<float>();
    p.res_mix_in = res_mix.data_ptr<float>();
    p.pre_mix_in = pre_mix.data_ptr<float>();
    p.collapsed_out = reinterpret_cast<Bf16Bits*>(collapsed.data_ptr());
    p.aux_out = aux_ptr;
    p.aux_row_stride = aux_stride;

    const bool x_is_f32 = (x_partial.scalar_type() == at::kFloat);
    CommMode selected = checked_comm_mode(comm_mode, *bundle, /*combine=*/false);
    PartialSource ex_src{};
    if (rows > 0) {
        if (selected == CommMode::kAuto) {
            const std::int64_t oneshot_max_rows =
                (bundle->tp_size >= 8) ? (x_is_f32 ? 12 : 24) : (x_is_f32 ? 48 : 112);
            const bool can_oneshot =
                bundle->oneshot && bundle->oneshot->ready() && rows <= oneshot_max_rows &&
                rows <= static_cast<std::int64_t>(bundle->oneshot->capacity());
            if (can_oneshot) {
                selected = CommMode::kOneshot;
            } else if (bundle->exchange && bundle->exchange->ready()) {
                if (can_auto_nvls(*bundle, rows, x_is_f32)) {
                    selected = CommMode::kExchangeNvls;
                } else {
                    selected = CommMode::kExchangeTwoStep;
                }
            } else if (bundle->oneshot && bundle->oneshot->ready() &&
                       rows <= static_cast<std::int64_t>(bundle->oneshot->capacity())) {
                selected = CommMode::kOneshot;
            } else {
                TORCH_CHECK(false, "mhc_final_collapse_tp_step: no ready comm context covers rows=", rows);
            }
        }
        if (selected == CommMode::kOneshot) {
            TORCH_CHECK(bundle->oneshot && bundle->oneshot->ready(),
                        "mhc_final_collapse_tp_step: oneshot context is not ready");
            TORCH_CHECK(rows <= static_cast<std::int64_t>(bundle->oneshot->capacity()),
                        "mhc_final_collapse_tp_step: rows exceeds oneshot capacity");
            bundle->oneshot->bind(&p.partials);
            p.partials.local = x_partial.data_ptr();
        } else {
            TORCH_CHECK(bundle->exchange && bundle->exchange->ready(),
                        "mhc_final_collapse_tp_step: exchange context is not ready");
            if (selected == CommMode::kExchangeNvls) {
                TORCH_CHECK(bundle->exchange->multicast_ready(),
                            "mhc_final_collapse_tp_step: NVLS multicast is not available on this comm context");
            }
            TORCH_CHECK(bundle->exchange->bind(&ex_src) == 0, "mhc_final_collapse_tp_step: exchange bind failed");
            TORCH_CHECK(rows <= static_cast<std::int64_t>(ex_src.capacity),
                        "mhc_final_collapse_tp_step: rows (", rows, ") exceeds exchange capacity (", ex_src.capacity,
                        ")");
            if (selected == CommMode::kExchangeLamport) {
                TORCH_CHECK(rows <= static_cast<std::int64_t>(ex_src.lamport_capacity),
                            "mhc_final_collapse_tp_step: rows (", rows, ") exceeds Lamport exchange capacity (",
                            ex_src.lamport_capacity, ")");
            }
        }
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device)).stream();
    sync_pending_mixes(device, stream);
    if (rows == 0) {
        return {collapsed, aux_opt};
    }

    if (selected == CommMode::kOneshot) {
        check_cuda(launch_mhc_oneshot_final_collapse_tp_step(p, bundle->tp_size, x_is_f32, stream),
                   "launch_mhc_oneshot_final_collapse_tp_step");
    } else {
        if (selected == CommMode::kExchangeNvls) {
            p.x = x_partial.data_ptr();
            check_cuda(launch_mhc_exchange_nvls_final_collapse(ex_src, p, bundle->tp_size, x_is_f32, stream),
                       "launch_mhc_exchange_nvls_final_collapse");
        } else if (selected == CommMode::kExchangeTwoStep) {
            p.x = x_partial.data_ptr();
            check_cuda(launch_mhc_exchange_p2p_final_collapse(ex_src, p, bundle->tp_size, x_is_f32, stream),
                       "launch_mhc_exchange_p2p_final_collapse");
        } else {
            check_cuda(launch_mhc_exchange_ar(ex_src, x_partial.data_ptr(), static_cast<std::uint32_t>(rows),
                                              bundle->tp_size, x_is_f32, selected, stream),
                       "launch_mhc_exchange_ar(final_collapse)");

            p.x = nullptr;
            p.ag_base = (selected == CommMode::kExchangeNvls) ? bundle->exchange->unicast_ag_base()
                                                              : bundle->exchange->ag_base();
            p.ag_parity_stride = bundle->exchange->ag_parity_stride();
            p.ag_epoch = bundle->exchange->epoch();
            check_cuda(launch_mhc_final_collapse(p, /*x_is_f32=*/false, stream),
                       "launch_mhc_final_collapse(exchange)");
        }
    }

    return {collapsed, aux_opt};
}

std::tuple<at::Tensor, c10::optional<at::Tensor>> mhc_final_collapse_tp_step_combine_impl(
    std::int64_t comm_handle, const at::Tensor& slots_fp32, const at::Tensor& topk_ids,
    const c10::optional<at::Tensor>& shared_out, const at::Tensor& residual, const at::Tensor& post_mix,
    const at::Tensor& res_mix, const at::Tensor& pre_mix, bool capture_aux, std::int64_t comm_mode,
    const c10::optional<at::Tensor>& aux_out) {
    auto bundle = get_comm_bundle(comm_handle);

    MhcCombineParams combine{};
    std::int64_t rows = 0;
    int device = -1;
    validate_and_bind_combine(combine, slots_fp32, topk_ids, shared_out, rows, device,
                              "mhc_final_collapse_tp_step_combine");

    TORCH_CHECK(device == bundle->device,
                "mhc_final_collapse_tp_step_combine: tensor device mismatch with comm_handle");
    TORCH_CHECK(rows <= static_cast<std::int64_t>(bundle->max_rows),
                "mhc_final_collapse_tp_step_combine: rows (", rows, ") exceeds comm max_rows (", bundle->max_rows, ")");

    TORCH_CHECK(residual.is_cuda() && residual.is_contiguous() && residual.scalar_type() == at::kBFloat16 &&
                    residual.get_device() == device && residual.dim() == 3 && residual.size(0) == rows &&
                    residual.size(1) == kStreams && residual.size(2) == kHidden,
                "residual must have shape [T, 4, 5120] bfloat16");
    check_aligned(residual, 16u, "mhc_final_collapse_tp_step_combine", "residual");
    validate_post_mix(post_mix, rows, device);
    TORCH_CHECK(res_mix.is_cuda() && res_mix.is_contiguous() && res_mix.scalar_type() == at::kFloat &&
                    res_mix.get_device() == device && res_mix.dim() == 3 && res_mix.size(0) == rows &&
                    res_mix.size(1) == kStreams && res_mix.size(2) == kStreams,
                "res_mix must have shape [T, 4, 4] float32");
    check_aligned(res_mix, 16u, "mhc_final_collapse_tp_step_combine", "res_mix");
    TORCH_CHECK(pre_mix.is_cuda() && pre_mix.is_contiguous() && pre_mix.scalar_type() == at::kFloat &&
                    pre_mix.get_device() == device && pre_mix.dim() == 2 && pre_mix.size(0) == rows &&
                    pre_mix.size(1) == kStreams,
                "pre_mix must have shape [T, 4] float32");
    check_aligned(pre_mix, 16u, "mhc_final_collapse_tp_step_combine", "pre_mix");

    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    const auto bf16_opts = residual.options().dtype(at::kBFloat16);
    at::Tensor collapsed = at::empty({rows, kHidden}, bf16_opts);
    c10::optional<at::Tensor> aux_opt;
    Bf16Bits* aux_ptr = nullptr;
    std::size_t aux_stride = kHidden;
    bind_aux_output(aux_out, capture_aux, rows, device, bf16_opts, aux_opt, aux_ptr, aux_stride);

    MhcFinalCollapseParams p{};
    p.rows = static_cast<std::uint32_t>(rows);
    p.residual_in = reinterpret_cast<const Bf16Bits*>(residual.data_ptr());
    p.post_mix_in = post_mix.data_ptr<float>();
    p.res_mix_in = res_mix.data_ptr<float>();
    p.pre_mix_in = pre_mix.data_ptr<float>();
    p.collapsed_out = reinterpret_cast<Bf16Bits*>(collapsed.data_ptr());
    p.aux_out = aux_ptr;
    p.aux_row_stride = aux_stride;
    p.combine = combine;

    CommMode selected = checked_comm_mode(comm_mode, *bundle, /*combine=*/true);
    PartialSource ex_src{};
    if (rows > 0) {
        if (selected == CommMode::kAuto) {
            const std::int64_t oneshot_max_rows = (bundle->tp_size >= 8) ? 24 : 112;
            const bool can_oneshot =
                bundle->oneshot && bundle->oneshot->ready() && rows <= oneshot_max_rows &&
                rows <= static_cast<std::int64_t>(bundle->oneshot->capacity());
            if (can_oneshot) {
                selected = CommMode::kOneshot;
            } else if (bundle->exchange && bundle->exchange->ready()) {
                if (can_auto_nvls(*bundle, rows, /*x_is_f32=*/false)) {
                    selected = CommMode::kExchangeNvls;
                } else {
                    selected = CommMode::kExchangeTwoStep;
                }
            } else if (bundle->oneshot && bundle->oneshot->ready() &&
                       rows <= static_cast<std::int64_t>(bundle->oneshot->capacity())) {
                selected = CommMode::kOneshot;
            } else {
                TORCH_CHECK(false, "mhc_final_collapse_tp_step_combine: no ready comm context covers rows=", rows);
            }
        }
        if (selected == CommMode::kOneshot) {
            TORCH_CHECK(bundle->oneshot && bundle->oneshot->ready(),
                        "mhc_final_collapse_tp_step_combine: oneshot context is not ready");
            TORCH_CHECK(rows <= static_cast<std::int64_t>(bundle->oneshot->capacity()),
                        "mhc_final_collapse_tp_step_combine: rows exceeds oneshot capacity");
            bundle->oneshot->bind(&p.partials);
        } else {
            TORCH_CHECK(bundle->exchange && bundle->exchange->ready(),
                        "mhc_final_collapse_tp_step_combine: exchange context is not ready");
            if (selected == CommMode::kExchangeNvls) {
                TORCH_CHECK(bundle->exchange->multicast_ready(),
                            "mhc_final_collapse_tp_step_combine: NVLS multicast is not available on this comm context");
            }
            TORCH_CHECK(bundle->exchange->bind(&ex_src) == 0,
                        "mhc_final_collapse_tp_step_combine: exchange bind failed");
            TORCH_CHECK(rows <= static_cast<std::int64_t>(ex_src.capacity),
                        "mhc_final_collapse_tp_step_combine: rows (", rows, ") exceeds exchange capacity (",
                        ex_src.capacity, ")");
        }
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device)).stream();
    sync_pending_mixes(device, stream);
    if (rows == 0) {
        return {collapsed, aux_opt};
    }

    if (selected == CommMode::kOneshot) {
        check_cuda(launch_mhc_oneshot_final_collapse_tp_step_combine(p, bundle->tp_size, stream),
                   "launch_mhc_oneshot_final_collapse_tp_step_combine");
    } else {
        if (selected == CommMode::kExchangeNvls) {
            check_cuda(launch_mhc_exchange_nvls_combine_final_collapse(ex_src, p, bundle->tp_size, stream),
                       "launch_mhc_exchange_nvls_combine_final_collapse");
        } else if (selected == CommMode::kExchangeTwoStep) {
            check_cuda(launch_mhc_exchange_p2p_combine_final_collapse(ex_src, p, bundle->tp_size, stream),
                       "launch_mhc_exchange_p2p_combine_final_collapse");
        } else {
            check_cuda(launch_mhc_exchange_ar_combine(ex_src, combine, static_cast<std::uint32_t>(rows),
                                                      bundle->tp_size, selected, stream),
                       "launch_mhc_exchange_ar_combine(final_collapse)");

            p.x = nullptr;
            p.ag_base = (selected == CommMode::kExchangeNvls) ? bundle->exchange->unicast_ag_base()
                                                              : bundle->exchange->ag_base();
            p.ag_parity_stride = bundle->exchange->ag_parity_stride();
            p.ag_epoch = bundle->exchange->epoch();
            check_cuda(launch_mhc_final_collapse(p, /*x_is_f32=*/false, stream),
                       "launch_mhc_final_collapse(exchange_combine)");
        }
    }

    return {collapsed, aux_opt};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> mhc_expand_pre_tp_step_impl(
    std::int64_t comm_handle, const at::Tensor& x_partial, const at::Tensor& hc_fn, const at::Tensor& hc_scale,
    const at::Tensor& hc_base, const at::Tensor& norm_weight, double rms_norm_eps, double hc_eps, double hc_post_alpha,
    std::int64_t hc_sinkhorn_iters, double norm_eps, std::int64_t comm_mode, bool split_mixes,
    const c10::optional<at::Tensor>& residual_out_opt, const c10::optional<at::Tensor>& normed_out_opt,
    const c10::optional<at::Tensor>& post_mix_out_opt, const c10::optional<at::Tensor>& res_mix_out_opt,
    const c10::optional<at::Tensor>& next_pre_mix_out_opt, bool defer_mixes,
    const c10::optional<at::Tensor>& fp8_out_opt, const c10::optional<at::Tensor>& fp8_scale_out_opt,
    bool skip_bf16_normed) {
    auto bundle = get_comm_bundle(comm_handle);

    TORCH_CHECK(x_partial.is_cuda() && x_partial.is_contiguous() && x_partial.scalar_type() == at::kBFloat16,
                "mhc_expand_pre_tp_step: x_partial must be contiguous CUDA bfloat16");
    TORCH_CHECK(x_partial.dim() == 2 && x_partial.size(1) == kHidden,
                "mhc_expand_pre_tp_step: x_partial must have shape [T, 5120]");
    check_aligned(x_partial, 16u, "mhc_expand_pre_tp_step", "x_partial");
    TORCH_CHECK(hc_sinkhorn_iters >= 1, "hc_sinkhorn_iters must be >= 1");

    const std::int64_t rows = x_partial.size(0);
    const int device = x_partial.get_device();
    TORCH_CHECK(device == bundle->device, "mhc_expand_pre_tp_step: tensor device mismatch with comm_handle");
    TORCH_CHECK(rows <= static_cast<std::int64_t>(bundle->max_rows),
                "mhc_expand_pre_tp_step: rows (", rows, ") exceeds comm max_rows (", bundle->max_rows, ")");
    validate_common_weights(hc_fn, hc_scale, hc_base, norm_weight, device, kHidden, true);

    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    const auto bf16_opts = x_partial.options().dtype(at::kBFloat16);
    const auto f32_opts = x_partial.options().dtype(at::kFloat);

    at::Tensor residual =
        validate_or_alloc_bf16_3d(residual_out_opt, rows, device, bf16_opts, nullptr, "mhc_expand_pre_tp_step");
    at::Tensor post_mix = validate_or_alloc_f32_2d(post_mix_out_opt, rows, device, f32_opts, "mhc_expand_pre_tp_step");
    at::Tensor res_mix = validate_or_alloc_f32_3d(res_mix_out_opt, rows, device, f32_opts, "mhc_expand_pre_tp_step");
    at::Tensor normed = validate_or_alloc_bf16_2d(normed_out_opt, rows, device, bf16_opts, "mhc_expand_pre_tp_step");
    at::Tensor next_pre =
        validate_or_alloc_f32_2d(next_pre_mix_out_opt, rows, device, f32_opts, "mhc_expand_pre_tp_step");

    MhcExpandParams p{};
    p.rows = static_cast<std::uint32_t>(rows);
    p.hc_fn = is_packed_fn(hc_fn) ? nullptr : hc_fn.data_ptr<float>();
    p.broadcast_fn = (hc_fn_cols(hc_fn) == kHidden);
    p.hc_scale = hc_scale.data_ptr<float>();
    p.hc_base = hc_base.data_ptr<float>();
    p.norm_weight = norm_weight.data_ptr();
    p.residual_out = reinterpret_cast<Bf16Bits*>(residual.data_ptr());
    p.post_mix_out = post_mix.data_ptr<float>();
    p.res_mix_out = res_mix.data_ptr<float>();
    p.normed_out = reinterpret_cast<Bf16Bits*>(normed.data_ptr());
    p.next_pre_mix_out = next_pre.data_ptr<float>();
    p.skip_mixes = true;  // Oneshot/Exchange expand writes residual_out; mixes read stream 0 via stride=kFlat.
    p.hp.rms_norm_eps = static_cast<float>(rms_norm_eps);
    p.hp.hc_eps = static_cast<float>(hc_eps);
    p.hp.hc_post_alpha = static_cast<float>(hc_post_alpha);
    p.hp.hc_sinkhorn_iters = static_cast<int>(hc_sinkhorn_iters);
    p.hp.norm_eps = static_cast<float>(norm_eps);
    validate_and_bind_fp8(p, rows, device, fp8_out_opt, fp8_scale_out_opt, skip_bf16_normed, "mhc_expand_pre_tp_step");

    const bool weight_is_f32 = (norm_weight.scalar_type() == at::kFloat);
    CommMode selected = checked_comm_mode(comm_mode, *bundle, /*combine=*/false);
    PartialSource ex_src{};
    if (rows > 0) {
        if (selected == CommMode::kAuto) {
            const std::int64_t oneshot_max_rows = (bundle->tp_size >= 8) ? 24 : 112;
            const bool can_oneshot =
                bundle->oneshot && bundle->oneshot->ready() && rows <= oneshot_max_rows &&
                rows <= static_cast<std::int64_t>(bundle->oneshot->capacity());
            if (can_oneshot) {
                selected = CommMode::kOneshot;
            } else if (bundle->exchange && bundle->exchange->ready()) {
                if (can_auto_nvls(*bundle, rows, /*x_is_f32=*/false)) {
                    selected = CommMode::kExchangeNvls;
                } else {
                    selected = CommMode::kExchangeTwoStep;
                }
            } else if (bundle->oneshot && bundle->oneshot->ready() &&
                       rows <= static_cast<std::int64_t>(bundle->oneshot->capacity())) {
                selected = CommMode::kOneshot;
            } else {
                TORCH_CHECK(false, "mhc_expand_pre_tp_step: no ready comm context covers rows=", rows);
            }
        }
        if (selected == CommMode::kOneshot) {
            TORCH_CHECK(bundle->oneshot && bundle->oneshot->ready(),
                        "mhc_expand_pre_tp_step: oneshot context is not ready");
            TORCH_CHECK(rows <= static_cast<std::int64_t>(bundle->oneshot->capacity()),
                        "mhc_expand_pre_tp_step: rows exceeds oneshot capacity");
            bundle->oneshot->bind(&p.partials);
            p.partials.local = x_partial.data_ptr();
        } else {
            TORCH_CHECK(bundle->exchange && bundle->exchange->ready(),
                        "mhc_expand_pre_tp_step: exchange context is not ready");
            if (selected == CommMode::kExchangeNvls) {
                TORCH_CHECK(bundle->exchange->multicast_ready(),
                            "mhc_expand_pre_tp_step: NVLS multicast is not available on this comm context");
            }
            TORCH_CHECK(bundle->exchange->bind(&ex_src) == 0, "mhc_expand_pre_tp_step: exchange bind failed");
            TORCH_CHECK(rows <= static_cast<std::int64_t>(ex_src.capacity),
                        "mhc_expand_pre_tp_step: rows (", rows, ") exceeds exchange capacity (", ex_src.capacity, ")");
            if (selected == CommMode::kExchangeLamport) {
                TORCH_CHECK(rows <= static_cast<std::int64_t>(ex_src.lamport_capacity),
                            "mhc_expand_pre_tp_step: rows (", rows, ") exceeds Lamport exchange capacity (",
                            ex_src.lamport_capacity, ")");
            }
        }
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device)).stream();
    sync_pending_mixes(device, stream);
    if (rows == 0) {
        return {residual, post_mix, res_mix, normed, next_pre};
    }

    if (selected == CommMode::kOneshot) {
        check_cuda(launch_mhc_oneshot_expand_pre_tp_step(p, bundle->tp_size, weight_is_f32, stream),
                   "launch_mhc_oneshot_expand_pre_tp_step");
    } else {
        check_cuda(launch_mhc_exchange_ar(ex_src, x_partial.data_ptr(), static_cast<std::uint32_t>(rows),
                                          bundle->tp_size, /*x_is_f32=*/false, selected, stream),
                   "launch_mhc_exchange_ar(expand_pre)");

        p.x = nullptr;
        p.ag_base = (selected == CommMode::kExchangeNvls) ? bundle->exchange->unicast_ag_base()
                                                          : bundle->exchange->ag_base();
        p.ag_parity_stride = bundle->exchange->ag_parity_stride();
        p.ag_epoch = bundle->exchange->epoch();
        check_cuda(launch_mhc_expand_pre(p, weight_is_f32, stream), "launch_mhc_expand_pre(exchange)");
    }

    MhcMixesParams mp{};
    mp.rows = p.rows;
    mp.act = p.residual_out;
    mp.act_row_stride = static_cast<std::size_t>(kFlat);
    bind_hc_fn_to_mixes(mp, hc_fn);
    mp.broadcast_fn = p.broadcast_fn;
    mp.hc_scale = p.hc_scale;
    mp.hc_base = p.hc_base;
    mp.post_mix_out = p.post_mix_out;
    mp.res_mix_out = p.res_mix_out;
    mp.next_pre_mix_out = p.next_pre_mix_out;
    mp.hp = p.hp;
    if (split_mixes) {
        if (defer_mixes) {
            stage_deferred_mixes(device, mp, residual, post_mix, res_mix, next_pre, hc_fn, hc_scale, hc_base);
        } else {
            dispatch_side_mixes(device, stream, mp, residual, post_mix, res_mix, next_pre);
        }
    } else {
        check_cuda(launch_mhc_mixes(mp, stream), "launch_mhc_mixes(expand_pre_tp_step)");
    }
    return {residual, post_mix, res_mix, normed, next_pre};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> mhc_mixes_impl(
    const at::Tensor& act, const at::Tensor& hc_fn, const at::Tensor& hc_scale, const at::Tensor& hc_base,
    double rms_norm_eps, double hc_eps, double hc_post_alpha, std::int64_t hc_sinkhorn_iters,
    const c10::optional<at::Tensor>& post_mix_out_opt, const c10::optional<at::Tensor>& res_mix_out_opt,
    const c10::optional<at::Tensor>& next_pre_mix_out_opt) {
    TORCH_CHECK(act.is_cuda() && act.scalar_type() == at::kBFloat16, "mhc_mixes: act must be CUDA bfloat16");
    TORCH_CHECK(act.dim() == 2 && act.stride(1) == 1, "mhc_mixes: act must be 2D with stride(1)==1");
    TORCH_CHECK(act.size(1) == kHidden || act.size(1) == kFlat, "mhc_mixes: act.size(1) must be 5120 or 20480");
    TORCH_CHECK((act.stride(0) % 8) == 0, "mhc_mixes: act.stride(0) must be a multiple of 8");
    TORCH_CHECK(hc_sinkhorn_iters >= 1, "hc_sinkhorn_iters must be >= 1");

    const int device = act.get_device();
    const std::int64_t rows = act.size(0);
    const bool bcast = (act.size(1) == kHidden);
    const bool bf16_split = is_bf16_split_fn(hc_fn);
    TORCH_CHECK(hc_fn.is_cuda() && hc_fn.is_contiguous() &&
                    (hc_fn.scalar_type() == at::kFloat || hc_fn.scalar_type() == at::kHalf || bf16_split) &&
                    hc_fn.get_device() == device &&
                    (bf16_split ? (hc_fn.dim() == 3 && hc_fn.size(0) == 2 && hc_fn.size(1) == kMix &&
                                   hc_fn.size(2) == act.size(1))
                                : (hc_fn.dim() == 2 && hc_fn.size(0) == kMix && hc_fn.size(1) == act.size(1))),
                "mhc_mixes: hc_fn shape/dtype/device mismatch");
    TORCH_CHECK(hc_scale.is_cuda() && hc_scale.is_contiguous() && hc_scale.scalar_type() == at::kFloat &&
                    hc_scale.get_device() == device && hc_scale.numel() == 3,
                "mhc_mixes: hc_scale mismatch");
    TORCH_CHECK(hc_base.is_cuda() && hc_base.is_contiguous() && hc_base.scalar_type() == at::kFloat &&
                    hc_base.get_device() == device && hc_base.numel() == kMix,
                "mhc_mixes: hc_base mismatch");

    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    const auto f32_opts = act.options().dtype(at::kFloat);
    at::Tensor post_mix = validate_or_alloc_f32_2d(post_mix_out_opt, rows, device, f32_opts, "mhc_mixes");
    at::Tensor res_mix = validate_or_alloc_f32_3d(res_mix_out_opt, rows, device, f32_opts, "mhc_mixes");
    at::Tensor next_pre = validate_or_alloc_f32_2d(next_pre_mix_out_opt, rows, device, f32_opts, "mhc_mixes");
    if (rows == 0) return {post_mix, res_mix, next_pre};

    MhcMixesParams mp{};
    mp.rows = static_cast<std::uint32_t>(rows);
    mp.act = reinterpret_cast<const Bf16Bits*>(act.data_ptr());
    mp.act_row_stride = static_cast<std::size_t>(act.stride(0));
    bind_hc_fn_to_mixes(mp, hc_fn);
    mp.broadcast_fn = bcast;
    mp.hc_scale = hc_scale.data_ptr<float>();
    mp.hc_base = hc_base.data_ptr<float>();
    mp.post_mix_out = post_mix.data_ptr<float>();
    mp.res_mix_out = res_mix.data_ptr<float>();
    mp.next_pre_mix_out = next_pre.data_ptr<float>();
    mp.hp.rms_norm_eps = static_cast<float>(rms_norm_eps);
    mp.hp.hc_eps = static_cast<float>(hc_eps);
    mp.hp.hc_post_alpha = static_cast<float>(hc_post_alpha);
    mp.hp.hc_sinkhorn_iters = static_cast<int>(hc_sinkhorn_iters);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device)).stream();
    check_cuda(launch_mhc_mixes(mp, stream), "launch_mhc_mixes");
    return {post_mix, res_mix, next_pre};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> mhc_trim_block_rows_quad_impl(
    const at::Tensor& residual, const at::Tensor& pre_mix, const at::Tensor& post_mix, const at::Tensor& res_mix,
    std::int64_t num_blocks, std::int64_t block_size, std::int64_t active_steps) {
    TORCH_CHECK(residual.is_cuda() && pre_mix.is_cuda() && post_mix.is_cuda() && res_mix.is_cuda(),
                "mhc_trim_block_rows_quad: all inputs must be CUDA tensors");
    const int device = residual.get_device();
    TORCH_CHECK(pre_mix.get_device() == device && post_mix.get_device() == device && res_mix.get_device() == device,
                "mhc_trim_block_rows_quad: device mismatch");
    TORCH_CHECK(num_blocks >= 0 && block_size > 0 && active_steps >= 0 && active_steps <= block_size,
                "mhc_trim_block_rows_quad: invalid block geometry");
    const std::int64_t src_rows = num_blocks * block_size;
    const std::int64_t dst_rows = num_blocks * active_steps;
    TORCH_CHECK(residual.is_contiguous() && residual.scalar_type() == at::kBFloat16 && residual.dim() == 3 &&
                    residual.size(0) == src_rows && residual.size(1) == kStreams && residual.size(2) == kHidden,
                "mhc_trim_block_rows_quad: residual must be contiguous [B*block_size, 4, 5120] bf16");
    TORCH_CHECK(pre_mix.is_contiguous() && pre_mix.scalar_type() == at::kFloat && pre_mix.dim() == 2 &&
                    pre_mix.size(0) == src_rows && pre_mix.size(1) == kStreams,
                "mhc_trim_block_rows_quad: pre_mix must be contiguous [B*block_size, 4] f32");
    TORCH_CHECK(post_mix.is_contiguous() && post_mix.scalar_type() == at::kFloat && post_mix.dim() == 2 &&
                    post_mix.size(0) == src_rows && post_mix.size(1) == kStreams,
                "mhc_trim_block_rows_quad: post_mix must be contiguous [B*block_size, 4] f32");
    TORCH_CHECK(res_mix.is_contiguous() && res_mix.scalar_type() == at::kFloat && res_mix.dim() == 3 &&
                    res_mix.size(0) == src_rows && res_mix.size(1) == kStreams && res_mix.size(2) == kStreams,
                "mhc_trim_block_rows_quad: res_mix must be contiguous [B*block_size, 4, 4] f32");

    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    at::Tensor res_out = at::empty({dst_rows, kStreams, kHidden}, residual.options());
    at::Tensor pre_out = at::empty({dst_rows, kStreams}, pre_mix.options());
    at::Tensor post_out = at::empty({dst_rows, kStreams}, post_mix.options());
    at::Tensor rmix_out = at::empty({dst_rows, kStreams, kStreams}, res_mix.options());
    if (dst_rows > 0) {
        cudaStream_t stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device)).stream();
        check_cuda(
            launch_mhc_trim_block_rows_quad(
                reinterpret_cast<const Bf16Bits*>(residual.data_ptr()),
                reinterpret_cast<Bf16Bits*>(res_out.data_ptr()), pre_mix.data_ptr<float>(), pre_out.data_ptr<float>(),
                post_mix.data_ptr<float>(), post_out.data_ptr<float>(), res_mix.data_ptr<float>(),
                rmix_out.data_ptr<float>(), static_cast<std::uint32_t>(num_blocks),
                static_cast<std::uint32_t>(block_size), static_cast<std::uint32_t>(active_steps), stream),
            "launch_mhc_trim_block_rows_quad");
    }
    return {res_out, pre_out, post_out, rmix_out};
}

}  // namespace

void register_mhc_ops(torch::Library& m) {
    m.def("mhc_prepare() -> ()");
    m.impl("mhc_prepare", &mhc_prepare_impl);

    m.def("mhc_sync_mixes() -> ()");
    m.impl("mhc_sync_mixes", &mhc_sync_mixes_impl);

    m.def("mhc_sync_all_mixes() -> ()");
    m.impl("mhc_sync_all_mixes", &mhc_sync_all_mixes_impl);

    m.def("mhc_set_mixes_slot(int slot) -> ()");
    m.impl("mhc_set_mixes_slot", &mhc_set_mixes_slot_impl);

    m.def("mhc_set_tbo_sm_budget(int reserve_sms, int comm_ctas) -> ()");
    m.impl("mhc_set_tbo_sm_budget", &mhc_set_tbo_sm_budget_impl);

    m.def("mhc_launch_deferred_mixes() -> ()");
    m.impl("mhc_launch_deferred_mixes", &mhc_launch_deferred_mixes_impl);

    m.def("mhc_has_deferred_mixes() -> bool");
    m.impl("mhc_has_deferred_mixes", &mhc_has_deferred_mixes_impl);

    m.def(
        "mhc_mixes(Tensor act, Tensor hc_fn, Tensor hc_scale, Tensor hc_base, "
        "float rms_norm_eps=1e-20, float hc_eps=1e-6, float hc_post_alpha=2.0, int hc_sinkhorn_iters=20, "
        "Tensor? post_mix_out=None, Tensor? res_mix_out=None, Tensor? next_pre_mix_out=None) "
        "-> (Tensor, Tensor, Tensor)");
    m.impl("mhc_mixes", &mhc_mixes_impl);

    m.def(
        "mhc_expand_pre(Tensor x, Tensor hc_fn, Tensor hc_scale, Tensor hc_base, Tensor norm_weight, "
        "float rms_norm_eps=1e-20, float hc_eps=1e-6, float hc_post_alpha=2.0, int hc_sinkhorn_iters=20, "
        "float norm_eps=1e-20, bool split_mixes=False, Tensor? residual_out=None, Tensor? normed_out=None, "
        "Tensor? post_mix_out=None, Tensor? res_mix_out=None, Tensor? next_pre_mix_out=None, "
        "bool defer_mixes=False, Tensor? fp8_out=None, Tensor? fp8_scale_out=None, bool skip_bf16_normed=False) "
        "-> (Tensor, Tensor, Tensor, Tensor, Tensor)");
    m.impl("mhc_expand_pre", &mhc_expand_pre_impl);

    m.def(
        "mhc_fused_post_pre(Tensor x, Tensor residual, Tensor post_mix, Tensor res_mix, Tensor? pre_mix, "
        "Tensor hc_fn, Tensor hc_scale, Tensor hc_base, Tensor norm_weight, Tensor? engram_kv=None, "
        "Tensor? engram_q_weight=None, Tensor? engram_k_weight=None, Tensor? engram_token_mask=None, "
        "bool capture_aux=False, float rms_norm_eps=1e-20, float hc_eps=1e-6, float hc_post_alpha=2.0, "
        "int hc_sinkhorn_iters=20, float norm_eps=1e-20, float engram_clamp=1e-6, "
        "Tensor? engram_weight=None, Tensor? aux_out=None, bool split_mixes=False, bool norm_only=False, "
        "Tensor? residual_out=None, Tensor? normed_out=None, Tensor? post_mix_out=None, "
        "Tensor? res_mix_out=None, Tensor? next_pre_mix_out=None, bool defer_mixes=False, "
        "Tensor? fp8_out=None, Tensor? fp8_scale_out=None, bool skip_bf16_normed=False, "
        "Tensor? fp8_tok_out=None, Tensor? fp8_tok_scale_out=None, "
        "Tensor? reduced_y_out=None, Tensor? reduced_y_row_map=None, int reduced_y_begin=0, int reduced_y_end=0) "
        "-> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor?)");
    m.impl("mhc_fused_post_pre", &mhc_fused_post_pre_impl);

    m.def(
        "mhc_final_collapse(Tensor x, Tensor residual, Tensor post_mix, Tensor res_mix, Tensor pre_mix, "
        "bool capture_aux=False, Tensor? aux_out=None) -> (Tensor, Tensor?)");
    m.impl("mhc_final_collapse", &mhc_final_collapse_impl);

    m.def(
        "mhc_comm_create(int rank, int tp_size, int max_rows, bool enable_oneshot=True, bool enable_exchange=True) "
        "-> int");
    m.def("mhc_comm_export_blob(int handle, int kind) -> Tensor");
    m.def("mhc_comm_import_blobs(int handle, int kind, Tensor blobs_2d_u8) -> int");
    m.def("mhc_comm_close(int handle) -> ()");
    m.def("mhc_comm_info(int handle) -> (bool, bool, bool, bool, int)");

    m.impl("mhc_comm_create", &mhc_comm_create_impl);
    m.impl("mhc_comm_export_blob", &mhc_comm_export_blob_impl);
    m.impl("mhc_comm_import_blobs", &mhc_comm_import_blobs_impl);
    m.impl("mhc_comm_close", &mhc_comm_close_impl);
    m.impl("mhc_comm_info", &mhc_comm_info_impl);

    m.def("p2p_dma_create(int rank, int tp_size, int chunk_bytes) -> int");
    m.def("p2p_dma_export_blob(int handle) -> Tensor");
    m.def("p2p_dma_import_blobs(int handle, Tensor blobs_2d_u8) -> int");
    m.def("p2p_dma_allgather(int handle, Tensor send_buf, Tensor recv_buf) -> ()");
    m.def("p2p_dma_close(int handle) -> ()");
    m.def("p2p_dma_ready(int handle) -> bool");

    m.impl("p2p_dma_create", &p2p_dma_create_impl);
    m.impl("p2p_dma_export_blob", &p2p_dma_export_blob_impl);
    m.impl("p2p_dma_import_blobs", &p2p_dma_import_blobs_impl);
    m.impl("p2p_dma_allgather", &p2p_dma_allgather_impl);
    m.impl("p2p_dma_close", &p2p_dma_close_impl);
    m.impl("p2p_dma_ready", &p2p_dma_ready_impl);

    m.def(
        "mhc_junction_tp_step(int comm_handle, Tensor x_partial, Tensor residual, Tensor post_mix, Tensor res_mix, "
        "Tensor? pre_mix, Tensor hc_fn, Tensor hc_scale, Tensor hc_base, Tensor norm_weight, "
        "Tensor? engram_kv=None, Tensor? engram_q_weight=None, Tensor? engram_k_weight=None, "
        "Tensor? engram_token_mask=None, bool capture_aux=False, float rms_norm_eps=1e-20, float hc_eps=1e-6, "
        "float hc_post_alpha=2.0, int hc_sinkhorn_iters=20, float norm_eps=1e-20, float engram_clamp=1e-6, "
        "int comm_mode=0, Tensor? engram_weight=None, Tensor? aux_out=None, bool split_mixes=False, "
        "Tensor? residual_out=None, Tensor? normed_out=None, Tensor? post_mix_out=None, "
        "Tensor? res_mix_out=None, Tensor? next_pre_mix_out=None, bool defer_mixes=False, bool norm_only=False, "
        "Tensor? fp8_out=None, Tensor? fp8_scale_out=None, bool skip_bf16_normed=False, "
        "Tensor? fp8_tok_out=None, Tensor? fp8_tok_scale_out=None, "
        "Tensor? reduced_y_out=None, Tensor? reduced_y_row_map=None, int reduced_y_begin=0, int reduced_y_end=0) "
        "-> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor?)");
    m.impl("mhc_junction_tp_step", &mhc_junction_tp_step_impl);

    m.def(
        "mhc_expand_pre_tp_step(int comm_handle, Tensor x_partial, Tensor hc_fn, Tensor hc_scale, Tensor hc_base, "
        "Tensor norm_weight, float rms_norm_eps=1e-20, float hc_eps=1e-6, float hc_post_alpha=2.0, "
        "int hc_sinkhorn_iters=20, float norm_eps=1e-20, int comm_mode=0, bool split_mixes=False, "
        "Tensor? residual_out=None, Tensor? normed_out=None, Tensor? post_mix_out=None, "
        "Tensor? res_mix_out=None, Tensor? next_pre_mix_out=None, bool defer_mixes=False, "
        "Tensor? fp8_out=None, Tensor? fp8_scale_out=None, bool skip_bf16_normed=False) "
        "-> (Tensor, Tensor, Tensor, Tensor, Tensor)");
    m.impl("mhc_expand_pre_tp_step", &mhc_expand_pre_tp_step_impl);

    m.def(
        "mhc_final_collapse_tp_step(int comm_handle, Tensor x_partial, Tensor residual, Tensor post_mix, "
        "Tensor res_mix, Tensor pre_mix, bool capture_aux=False, int comm_mode=0, Tensor? aux_out=None) "
        "-> (Tensor, Tensor?)");
    m.impl("mhc_final_collapse_tp_step", &mhc_final_collapse_tp_step_impl);

    m.def(
        "mhc_junction_tp_step_combine(int comm_handle, Tensor slots_fp32, Tensor topk_ids, Tensor? shared_out, "
        "Tensor residual, Tensor post_mix, Tensor res_mix, Tensor? pre_mix, Tensor hc_fn, Tensor hc_scale, "
        "Tensor hc_base, Tensor norm_weight, Tensor? engram_kv=None, Tensor? engram_q_weight=None, "
        "Tensor? engram_k_weight=None, Tensor? engram_token_mask=None, bool capture_aux=False, "
        "float rms_norm_eps=1e-20, float hc_eps=1e-6, float hc_post_alpha=2.0, int hc_sinkhorn_iters=20, "
        "float norm_eps=1e-20, float engram_clamp=1e-6, int comm_mode=0, Tensor? engram_weight=None, "
        "Tensor? aux_out=None, bool split_mixes=False, Tensor? residual_out=None, Tensor? normed_out=None, "
        "Tensor? post_mix_out=None, Tensor? res_mix_out=None, Tensor? next_pre_mix_out=None, "
        "bool defer_mixes=False, bool norm_only=False, Tensor? fp8_out=None, Tensor? fp8_scale_out=None, "
        "bool skip_bf16_normed=False, "
        "Tensor? reduced_y_out=None, Tensor? reduced_y_row_map=None, int reduced_y_begin=0, int reduced_y_end=0) "
        "-> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor?)");
    m.impl("mhc_junction_tp_step_combine", &mhc_junction_tp_step_combine_impl);

    m.def(
        "mhc_final_collapse_tp_step_combine(int comm_handle, Tensor slots_fp32, Tensor topk_ids, Tensor? shared_out, "
        "Tensor residual, Tensor post_mix, Tensor res_mix, Tensor pre_mix, bool capture_aux=False, int comm_mode=0, "
        "Tensor? aux_out=None) -> (Tensor, Tensor?)");
    m.impl("mhc_final_collapse_tp_step_combine", &mhc_final_collapse_tp_step_combine_impl);

    m.def(
        "mhc_attn_k5_from_fp8(Tensor x_fp8, Tensor x_scale, Tensor weight, Tensor weight_scale, "
        "Tensor q_norm_weight, Tensor kv_norm_weight, float rms_eps=1e-6) -> (Tensor, Tensor)");
    m.impl("mhc_attn_k5_from_fp8", &mhc_attn_k5_from_fp8_op);

    m.def(
        "mhc_trim_block_rows_quad(Tensor residual, Tensor pre_mix, Tensor post_mix, Tensor res_mix, "
        "int num_blocks, int block_size, int active_steps) -> (Tensor, Tensor, Tensor, Tensor)");
    m.impl("mhc_trim_block_rows_quad", &mhc_trim_block_rows_quad_impl);
}

}  // namespace keel_deepseek_v41
