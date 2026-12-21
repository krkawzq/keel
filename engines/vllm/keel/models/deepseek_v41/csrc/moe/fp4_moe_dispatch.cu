// SM90a fp4_moe (g8/g16/g32, KB=4) + fp4_low_lat (res8, T <= 8) dispatch,
// per-device zero-once persistent workspaces, and PyTorch op entrypoints.

#include "moe/fp4_experts/runtime.cuh"
#include "moe/moe_ops.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/types.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <optional>
#include <vector>

namespace keel_deepseek_v41 {

// Implemented in fp4_moe_low_lat.cu
cudaError_t prepare_fp4_low_lat_kernels(int tp_size);
std::size_t fp4_low_lat_workspace_bytes(int tp_size, int top_k);
int launch_fp4_low_lat_res8(const deepseek_v41::kernels::sm90a::moe::MoeLaunch& launch, int tp_size, cudaStream_t stream);
int launch_fp4_low_lat_g8(const deepseek_v41::kernels::sm90a::moe::MoeLaunch& launch, int tp_size, cudaStream_t stream);

// Implemented in fp4_moe_high_t.cu
bool fp4_high_t_supports_direct_reduce_bf16(int tp_size, int bm);
void* ensure_fp4_high_t_bf16_slots(int device, int T, int K);
int select_fp4_high_t_bm(int64_t T, int tp, deepseek_v41::kernels::sm90a::moe::LayerKind kind);
cudaError_t prepare_fp4_high_t_kernels(int tp_size, int min_rows);
void fp4_high_t_act_buf_state(
    int device,
    const void*& act_ptr,
    std::uint64_t& gen,
    bool& graph_captured_act_write);
void launch_moe_prep_sort_only(
    const __nv_bfloat16* x_bf16,
    const std::int32_t* topk_ids,
    std::int32_t* expert_count,
    std::int32_t* expert_offset,
    std::int32_t* sorted_slot,
    std::int32_t* active_experts,
    std::int32_t* num_active,
    std::int32_t* tile_hist,
    int T,
    int E,
    int K,
    cudaStream_t stream,
    bool skip_quant = false,
    const void** out_act_ptr = nullptr,
    std::uint64_t* out_act_gen = nullptr);
void launch_moe_combine_slots_bf16(
    const __nv_bfloat16* slots_bf16,
    const std::int32_t* topk_ids,
    const void* shared_out,
    bool shared_is_fp32,
    void* out,
    bool out_is_fp32,
    int T,
    int K,
    cudaStream_t stream);
void launch_moe_direct_reduce_seed_bf16(
    const void* shared_out,
    bool shared_is_fp32,
    __nv_bfloat16* dst,
    int T,
    cudaStream_t stream);
int launch_fp4_high_t(
    const deepseek_v41::kernels::sm90a::moe::MoeLaunch& l,
    int tp_size,
    int bm,
    bool bf16_slots,
    void* slots_ptr,
    bool x_already_unzipped,
    cudaStream_t stream,
    const std::uint8_t* prequant_x_fp8 = nullptr,
    const float* prequant_x_scale = nullptr,
    bool direct_reduce_bf16 = false);

// Implemented in router.cu
bool try_launch_router_topk_prep_fp4(
    const at::Tensor& x_contig,
    const at::Tensor& w_contig,
    const float* bias_ptr,
    at::Tensor& topk_weights,
    at::Tensor& topk_ids,
    std::uint8_t* x_fp8,
    std::uint8_t* x_scale,
    std::int32_t* expert_count,
    std::int32_t* expert_offset,
    std::int32_t* sorted_slot,
    std::int32_t* active_experts,
    std::int32_t* num_active,
    int T,
    int H,
    int E,
    int K,
    bool renormalize,
    float routed_scaling_factor,
    const std::string& scoring_func,
    int device,
    cudaStream_t stream);

// Implemented in fp4_moe_pack.cu
void launch_moe_fp4_prep(
    const __nv_bfloat16* x_bf16,
    const std::int32_t* topk_ids,
    std::uint8_t* x_fp8,
    std::uint8_t* x_scale,
    std::int32_t* expert_count,
    std::int32_t* expert_offset,
    std::int32_t* sorted_slot,
    std::int32_t* active_experts,
    std::int32_t* num_active,
    std::int32_t* tile_hist,
    int T,
    int E,
    int K,
    cudaStream_t stream);

void launch_moe_combine_slots(
    const float* slots,
    const std::int32_t* topk_ids,
    const void* shared_out,
    bool shared_is_fp32,
    void* out,
    bool out_is_fp32,
    int T,
    int K,
    cudaStream_t stream);

namespace {

namespace d3 = deepseek_v41::kernels::sm90a::moe::fp4;
namespace moe_c = deepseek_v41::kernels::sm90a::moe;

inline constexpr int kMaxDevices = 64;
inline constexpr int kHidden = 5120;
inline constexpr int kHiddenGroups = 160;
inline constexpr int kIntermediate = 2304;
inline constexpr int kW1Window = 16;
inline constexpr int kW13Windows = kHiddenGroups / kW1Window;  // 10
inline constexpr int kRowTiles = kHidden / 64;                 // 80
inline constexpr int kMaxExperts = 384;
inline constexpr int kMaxTopK = 6;
inline constexpr int kMaxFp4MidTRows = 8192;
inline constexpr int kMaxFp4HighTRows = 16384;

inline constexpr int64_t b1_block_bytes(int g) {
    return static_cast<int64_t>(g) * 1024 + static_cast<int64_t>((g + 3) / 4) * 256;
}

void validate_b1_weights(
    const at::Tensor& b1_w13,
    const at::Tensor& b1_w2,
    int tp_size,
    int64_t num_experts,
    const char* op_name) {
    TORCH_CHECK(b1_w13.is_cuda() && b1_w13.is_contiguous() && b1_w13.scalar_type() == at::kByte,
                op_name, ": b1_w13 must be contiguous CUDA uint8");
    TORCH_CHECK(b1_w2.is_cuda() && b1_w2.is_contiguous() && b1_w2.scalar_type() == at::kByte,
                op_name, ": b1_w2 must be contiguous CUDA uint8");
    const int i_local = kIntermediate / tp_size;
    const int hb = i_local / 32;  // 18 for TP4, 9 for TP8
    const int64_t need_w13_bytes =
        num_experts * static_cast<int64_t>(hb) * kW13Windows * b1_block_bytes(kW1Window);
    const int64_t need_w2_bytes =
        num_experts * static_cast<int64_t>(kRowTiles) * b1_block_bytes(hb);
    TORCH_CHECK(b1_w13.numel() >= need_w13_bytes,
                op_name, ": b1_w13 byte capacity (", b1_w13.numel(), ") < required ",
                need_w13_bytes, " for tp=", tp_size, ", num_experts=", num_experts);
    TORCH_CHECK(b1_w2.numel() >= need_w2_bytes,
                op_name, ": b1_w2 byte capacity (", b1_w2.numel(), ") < required ",
                need_w2_bytes, " for tp=", tp_size, ", num_experts=", num_experts);
    TORCH_CHECK((reinterpret_cast<std::uintptr_t>(b1_w13.data_ptr()) & 15u) == 0u &&
                    (reinterpret_cast<std::uintptr_t>(b1_w2.data_ptr()) & 15u) == 0u,
                op_name, ": b1_w13 and b1_w2 pointers must be 16-byte aligned");
}

// fp4_moe form selection by token count (CUDA Graph):
// 0: res8 (fp4_low_lat, T <= 8)
// 1: g8 (KB=4, WGS=3)
// 2: g16 (KB=4, WGS=2, LG)
// 3: g32 (KB=2, WGS=2, LG)
// 4: g48 (KB=2, WGS=2, LG)
// 5: g64 (KB=1, WGS=2, LG, TP8 only)
bool use_w2_direct_reduce_bf16() {
    const char* s = std::getenv("KEEL_DEEPSEEK_V41_MOE_W2_DIRECT_REDUCE");
    if (!s || !s[0]) return false;
    return std::atoi(s) != 0;
}

int select_fp4_moe_form(int64_t T, int tp, moe_c::LayerKind kind) {
    if (T <= 8) return 0;
    if (kind == moe_c::LayerKind::main) {
        if (tp == 4) {
            if (T <= 448) return 1;
            if (T <= 960) return 2;
            if (T <= 1792) return 3;
            if (T <= 3072) return 4;
            if (T <= 5120) return 3;
            return 4;
        }
        if (T <= 576) return 1;
        if (T <= 960) return 2;
        if (T <= 1792) return 3;
        if (T <= 3072) return 4;
        if (T <= 5120) return 5;
        return 4;
    }
    // Draft (E=128, K=3): ~1.5x tokens/expert vs main.
    if (T <= 448) return 1;
    if (T <= 640) return 2;
    if (T <= 1280) return 3;
    if (T <= 2560) return 4;
    if (tp == 8 && T <= 4096) return 5;
    return 4;
}

// Separate zero-once workspace slots per (tp_idx, kind_idx, form_idx):
// tp_idx: 0 -> TP4, 1 -> TP8
// kind_idx: 0 -> main (E=384, K=6), 1 -> draft (E=128, K=3)
// form_idx: 0 -> res8 (T<=8), 1 -> g8, 2 -> g16, 3 -> g32, 4 -> g48, 5 -> g64
// Byte address interval [base, end) for scratch overlap tracking.
struct ScratchRange {
    std::uintptr_t base = 0;
    std::uintptr_t end = 0;
};

inline bool scratch_ranges_overlap(ScratchRange a, ScratchRange b) {
    return a.base < a.end && b.base < b.end && a.base < b.end && b.base < a.end;
}

inline bool tensor_version(const at::Tensor& t, std::uint32_t& out_ver) {
    const auto& vc = t.unsafeGetTensorImpl()->version_counter();
    if (!vc.enabled()) {
        out_ver = 0u;
        return false;
    }
    out_ver = vc.current_version();
    return true;
}

inline bool same_live_storage(
    const std::optional<c10::weak_intrusive_ptr<c10::StorageImpl>>& recorded,
    const at::Tensor& t) {
    if (!recorded.has_value()) return false;
    auto locked = recorded->lock();
    return locked.get() != nullptr && locked.get() == t.storage().unsafeGetStorageImpl();
}

// Tracks the most recent prep submission on a device so moe_fp4_routed_prepped
// only reuses activations or routing metadata that are provably valid on the
// same stream and capture session.
//
// Paired API contract: callers must not mutate hidden_states (x), topk_ids, or
// external scratch in-place between moe_fp4_router_prep and its paired
// moe_fp4_routed_prepped call. For regular tensors, version_counter() provides
// additional host-side mutation checks; for torch.inference_mode() tensors
// (where PyTorch disables version_counter()), storage liveness and identity are
// verified via weak_intrusive_ptr<StorageImpl> under this immutable-input contract.
//
// Concurrency contract: Fp4MoeDeviceState::mu serializes host-side state updates
// and kernel launches per device on the same stream. Device-wide High-T activation
// buffers, h_bf16, atomic counters, and persistent Mid-T workspaces remain shared
// per device even with distinct external scratch tensors; cross-stream callers on
// the same device must therefore establish explicit CUDA stream synchronization.
struct Fp4MoeLastPrep {
    bool valid = false;
    const void* scratch_ptr = nullptr;      // Non-null resolved pointer (ext base or internal expert_count)
    ScratchRange scratch_range{};           // Byte interval [base, end) of scratch buffer
    bool scratch_is_ext = false;
    std::optional<c10::weak_intrusive_ptr<c10::StorageImpl>> scratch_storage;
    bool scratch_has_version = false;
    std::uint32_t scratch_version = 0;
    const void* x_ptr = nullptr;
    std::optional<c10::weak_intrusive_ptr<c10::StorageImpl>> x_storage;
    bool x_has_version = false;
    std::uint32_t x_version = 0;
    const void* topk_ids_ptr = nullptr;
    int64_t topk_ids_numel = 0;
    std::optional<c10::weak_intrusive_ptr<c10::StorageImpl>> topk_ids_storage;
    bool topk_ids_has_version = false;
    std::uint32_t topk_ids_version = 0;
    const void* high_t_act_ptr = nullptr;   // Non-null resolved High-T activation buffer when prepared_high_t_x
    std::uint64_t high_t_buf_gen = 0;       // Exact HighTDeviceState::act_buf_gen produced by this prep
    cudaStream_t stream = nullptr;
    bool capturing = false;
    unsigned long long capture_id = 0;      // 0 for eager; cudaStreamGetCaptureInfo id during Active capture
    int64_t rows = 0;
    moe_c::LayerKind kind = moe_c::LayerKind::main;
    bool prepared_routing = false;
    bool prepared_high_t_x = false;
    bool prepared_mid_t_mxfp8 = false;
};

inline void query_stream_capture(cudaStream_t stream, bool& capturing, unsigned long long& capture_id) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    unsigned long long id = 0ull;
    const cudaError_t err = cudaStreamGetCaptureInfo(stream, &status, &id);
    TORCH_CHECK(err == cudaSuccess,
                "fp4_moe: cudaStreamGetCaptureInfo failed: ", cudaGetErrorString(err));
    TORCH_CHECK(status != cudaStreamCaptureStatusInvalidated,
                "fp4_moe: CUDA stream capture is invalidated");
    if (status == cudaStreamCaptureStatusActive) {
        capturing = true;
        capture_id = id;
    } else {
        capturing = false;
        capture_id = 0ull;
    }
}

struct Fp4MoeDeviceState {
    std::mutex mu;
    bool prepared_tp[2] = {false, false};
    void* ws_ptr[2][2][6]{};
    std::size_t ws_bytes[2][2][6]{};

    int scratch_cap = 0;
    at::Tensor x_fp8;
    at::Tensor x_scale;
    at::Tensor expert_count;
    at::Tensor expert_offset;
    at::Tensor sorted_slot;
    at::Tensor active_experts;
    at::Tensor num_active;
    at::Tensor tile_hist;
    at::Tensor slots_fp32;
    Fp4MoeLastPrep last_prep;
    // Scratch address intervals written during CUDA Graph capture; eager callers
    // overlapping any of these intervals cannot assume host-tracked prep survived replay.
    std::vector<ScratchRange> graph_captured_scratch_ranges;
    bool graph_captured_any_scratch = false;
    // Keep replaced scratch tensors alive so captured CUDA Graphs never UAF on growth.
    std::vector<at::Tensor> retired_scratch;
};

inline ScratchRange make_scratch_range(
    bool use_ext_scratch,
    const c10::optional<at::Tensor>& scratch,
    const std::int32_t* expert_count_ptr) {
    if (use_ext_scratch) {
        const auto base = reinterpret_cast<std::uintptr_t>(scratch->data_ptr<std::uint8_t>());
        const auto bytes = static_cast<std::size_t>(scratch->numel());
        return ScratchRange{base, base + bytes};
    }
    const auto base = reinterpret_cast<std::uintptr_t>(expert_count_ptr);
    return ScratchRange{base, base + static_cast<std::size_t>(kMaxExperts) * sizeof(std::int32_t)};
}

inline void mark_scratch_graph_captured_locked(Fp4MoeDeviceState& st, ScratchRange range) {
    if (range.base >= range.end || st.graph_captured_any_scratch) return;
    for (auto& existing : st.graph_captured_scratch_ranges) {
        if (existing.base <= range.base && range.end <= existing.end) {
            return;
        }
        if (existing.base <= range.end && range.base <= existing.end) {
            existing.base = std::min(existing.base, range.base);
            existing.end = std::max(existing.end, range.end);
            return;
        }
    }
    if (st.graph_captured_scratch_ranges.size() < 64u) {
        st.graph_captured_scratch_ranges.push_back(range);
    } else {
        st.graph_captured_any_scratch = true;
    }
}

inline bool is_scratch_graph_captured_locked(const Fp4MoeDeviceState& st, ScratchRange range) {
    if (st.graph_captured_any_scratch) return true;
    if (range.base >= range.end) return false;
    for (const auto& existing : st.graph_captured_scratch_ranges) {
        if (scratch_ranges_overlap(existing, range)) return true;
    }
    return false;
}

inline void record_last_prep_locked(
    Fp4MoeDeviceState& st,
    const void* scratch_ptr,
    ScratchRange scratch_range,
    const at::Tensor* ext_scratch_tensor,
    const at::Tensor& x_tensor,
    const at::Tensor& topk_ids_tensor,
    const void* high_t_act_ptr,
    std::uint64_t high_t_buf_gen,
    cudaStream_t stream,
    bool capturing,
    unsigned long long capture_id,
    int64_t rows,
    moe_c::LayerKind kind,
    bool prepared_routing,
    bool prepared_high_t_x,
    bool prepared_mid_t_mxfp8) {
    st.last_prep.valid = true;
    st.last_prep.scratch_ptr = scratch_ptr;
    st.last_prep.scratch_range = scratch_range;
    st.last_prep.scratch_is_ext = (ext_scratch_tensor != nullptr);
    if (ext_scratch_tensor != nullptr) {
        st.last_prep.scratch_storage = ext_scratch_tensor->storage().getWeakStorageImpl();
        st.last_prep.scratch_has_version =
            tensor_version(*ext_scratch_tensor, st.last_prep.scratch_version);
    } else {
        st.last_prep.scratch_storage.reset();
        st.last_prep.scratch_has_version = false;
        st.last_prep.scratch_version = 0u;
    }
    st.last_prep.x_ptr = x_tensor.data_ptr();
    st.last_prep.x_storage = x_tensor.storage().getWeakStorageImpl();
    st.last_prep.x_has_version = tensor_version(x_tensor, st.last_prep.x_version);
    st.last_prep.topk_ids_ptr = topk_ids_tensor.data_ptr();
    st.last_prep.topk_ids_numel = topk_ids_tensor.numel();
    st.last_prep.topk_ids_storage = topk_ids_tensor.storage().getWeakStorageImpl();
    st.last_prep.topk_ids_has_version = tensor_version(topk_ids_tensor, st.last_prep.topk_ids_version);
    st.last_prep.high_t_act_ptr = prepared_high_t_x ? high_t_act_ptr : nullptr;
    st.last_prep.high_t_buf_gen = prepared_high_t_x ? high_t_buf_gen : 0u;
    st.last_prep.stream = stream;
    st.last_prep.capturing = capturing;
    st.last_prep.capture_id = capture_id;
    st.last_prep.rows = rows;
    st.last_prep.kind = kind;
    st.last_prep.prepared_routing = prepared_routing;
    st.last_prep.prepared_high_t_x = prepared_high_t_x;
    st.last_prep.prepared_mid_t_mxfp8 = prepared_mid_t_mxfp8;
}

inline bool matches_last_prep_locked(
    const Fp4MoeLastPrep& lp,
    const void* cur_scratch_ptr,
    const at::Tensor* ext_scratch_tensor,
    const at::Tensor& x_tensor,
    const at::Tensor& topk_ids_tensor,
    cudaStream_t stream,
    bool capturing,
    unsigned long long capture_id,
    int64_t rows,
    moe_c::LayerKind kind) {
    const bool cur_is_ext = (ext_scratch_tensor != nullptr);
    if (!lp.valid || lp.scratch_ptr == nullptr || lp.scratch_ptr != cur_scratch_ptr ||
        lp.scratch_is_ext != cur_is_ext ||
        lp.x_ptr != x_tensor.data_ptr() || lp.topk_ids_ptr != topk_ids_tensor.data_ptr() ||
        lp.topk_ids_numel != topk_ids_tensor.numel() || lp.stream != stream ||
        lp.capturing != capturing || lp.capture_id != capture_id ||
        lp.rows != rows || lp.kind != kind) {
        return false;
    }
    if (cur_is_ext) {
        if (!same_live_storage(lp.scratch_storage, *ext_scratch_tensor)) {
            return false;
        }
        std::uint32_t cur_sc_ver = 0u;
        const bool cur_sc_has_ver = tensor_version(*ext_scratch_tensor, cur_sc_ver);
        if (lp.scratch_has_version != cur_sc_has_ver || lp.scratch_version != cur_sc_ver) {
            return false;
        }
    }
    if (!same_live_storage(lp.x_storage, x_tensor) ||
        !same_live_storage(lp.topk_ids_storage, topk_ids_tensor)) {
        return false;
    }
    std::uint32_t cur_x_ver = 0u;
    const bool cur_x_has_ver = tensor_version(x_tensor, cur_x_ver);
    if (lp.x_has_version != cur_x_has_ver || lp.x_version != cur_x_ver) {
        return false;
    }
    std::uint32_t cur_ids_ver = 0u;
    const bool cur_ids_has_ver = tensor_version(topk_ids_tensor, cur_ids_ver);
    if (lp.topk_ids_has_version != cur_ids_has_ver || lp.topk_ids_version != cur_ids_ver) {
        return false;
    }
    return true;
}

Fp4MoeDeviceState& get_device_state(int device) {
    static auto* states = new std::array<Fp4MoeDeviceState, kMaxDevices>();
    TORCH_CHECK(device >= 0 && device < kMaxDevices, "fp4_moe: invalid CUDA device ", device);
    return (*states)[device];
}

template <class C>
cudaError_t prepare_fp4_mid_t_cfg() {
    int sms = 0;
    constexpr int smem = static_cast<int>(d3::smem_bytes<C>());
    cudaError_t e = d3::launch_sms<&d3::experts_fp4_mid_t_kernel<C, 0, false>, smem>(true, sms);
    if (e != cudaSuccess) return e;
    return d3::launch_sms<&d3::experts_fp4_mid_t_kernel<C, 0, true>, smem>(true, sms);
}

std::size_t compute_ws_bytes(int tp_size, moe_c::LayerKind kind, int form_idx) {
    const int top_k = (kind == moe_c::LayerKind::main) ? 6 : 3;
    if (form_idx == 0) {
        return fp4_low_lat_workspace_bytes(tp_size, top_k);
    }
    const int sms = d3::device_sms();
    TORCH_CHECK(sms > 0, "fp4_moe: failed to query SM count");
    const auto g = moe_c::fp4_tile_groups(kind, tp_size);
    if (tp_size == 4) {
        if (form_idx == 1) return d3::workspace_layout<d3::Tp4G8>(static_cast<int>(g.g8), top_k, sms).total;
        if (form_idx == 2) return d3::workspace_layout<d3::Tp4G16>(static_cast<int>(g.g16), top_k, sms).total;
        if (form_idx == 3) return d3::workspace_layout<d3::Tp4G32>(kMaxFp4MidTRows, top_k, sms).total;
        return d3::workspace_layout<d3::Tp4G48>(kMaxFp4MidTRows, top_k, sms).total;
    }
    if (form_idx == 1) return d3::workspace_layout<d3::Tp8G8>(static_cast<int>(g.g8), top_k, sms).total;
    if (form_idx == 2) return d3::workspace_layout<d3::Tp8G16>(static_cast<int>(g.g16), top_k, sms).total;
    if (form_idx == 3) return d3::workspace_layout<d3::Tp8G32>(kMaxFp4MidTRows, top_k, sms).total;
    if (form_idx == 4) return d3::workspace_layout<d3::Tp8G48>(kMaxFp4MidTRows, top_k, sms).total;
    return d3::workspace_layout<d3::Tp8G64>(kMaxFp4MidTRows, top_k, sms).total;
}

void* ensure_ws_locked(Fp4MoeDeviceState& st, int tp_size, moe_c::LayerKind kind, int form_idx) {
    const int tp_idx = (tp_size == 8) ? 1 : 0;
    const int k_idx = (kind == moe_c::LayerKind::draft) ? 1 : 0;
    if (st.ws_ptr[tp_idx][k_idx][form_idx] != nullptr) {
        return st.ws_ptr[tp_idx][k_idx][form_idx];
    }
    const std::size_t bytes = compute_ws_bytes(tp_size, kind, form_idx);
    TORCH_CHECK(bytes > 0, "fp4_moe: workspace_bytes returned 0");
    void* ptr = nullptr;
    cudaError_t err = cudaMalloc(&ptr, bytes);
    TORCH_CHECK(err == cudaSuccess, "fp4_moe: cudaMalloc(", bytes, ") failed: ", cudaGetErrorString(err));
    err = cudaMemset(ptr, 0, bytes);
    TORCH_CHECK(err == cudaSuccess, "fp4_moe: cudaMemset failed: ", cudaGetErrorString(err));
    err = cudaDeviceSynchronize();
    TORCH_CHECK(err == cudaSuccess, "fp4_moe: cudaDeviceSynchronize failed: ", cudaGetErrorString(err));
    st.ws_ptr[tp_idx][k_idx][form_idx] = ptr;
    st.ws_bytes[tp_idx][k_idx][form_idx] = bytes;
    return ptr;
}

void ensure_scratch_locked(Fp4MoeDeviceState& st, int device, int need_rows) {
    if (st.scratch_cap >= need_rows && st.slots_fp32.defined()) return;
    auto retire = [&](at::Tensor& t) {
        if (t.defined()) {
            st.retired_scratch.push_back(std::move(t));
        }
    };
    retire(st.x_fp8);
    retire(st.x_scale);
    retire(st.expert_count);
    retire(st.expert_offset);
    retire(st.sorted_slot);
    retire(st.active_experts);
    retire(st.num_active);
    retire(st.tile_hist);
    retire(st.slots_fp32);
    int cap = std::max(need_rows, 512);
    cap = std::min(cap, kMaxFp4HighTRows);
    const int fp32_cap = std::min(cap, kMaxFp4MidTRows);
    const auto dev = at::Device(at::kCUDA, static_cast<c10::DeviceIndex>(device));
    const auto u8_opts = at::TensorOptions().dtype(at::kByte).device(dev);
    const auto i32_opts = at::TensorOptions().dtype(at::kInt).device(dev);
    const auto f32_opts = at::TensorOptions().dtype(at::kFloat).device(dev);
    st.x_fp8 = at::empty({fp32_cap, kHidden}, u8_opts);
    st.x_scale = at::empty({fp32_cap, kHiddenGroups}, u8_opts);
    st.expert_count = at::empty({kMaxExperts}, i32_opts);
    st.expert_offset = at::empty({kMaxExperts + 1}, i32_opts);
    st.sorted_slot = at::empty({cap * kMaxTopK}, i32_opts);
    st.active_experts = at::empty({kMaxExperts}, i32_opts);
    st.num_active = at::empty({1}, i32_opts);
    st.tile_hist = at::empty({((cap + 127) / 128) * kMaxExperts}, i32_opts);
    // 8192 * K * H * 4B = 1.05 GB holds 8192 rows of FP32 slots OR 16384 rows of High-T BF16 slots!
    st.slots_fp32 = at::empty({fp32_cap * kMaxTopK, kHidden}, f32_opts);
    st.scratch_cap = cap;
    st.last_prep = {};
}

inline constexpr std::size_t align_up_256(std::size_t n) {
    return (n + 255u) & ~std::size_t{255u};
}

struct Fp4MoeScratchLayout {
    std::size_t off_expert_count;
    std::size_t off_expert_offset;
    std::size_t off_sorted_slot;
    std::size_t off_active_experts;
    std::size_t off_num_active;
    std::size_t off_tile_hist;
    std::size_t off_sort_end;
    std::size_t off_x_fp8;
    std::size_t off_x_scale;
    std::size_t off_slots_fp32;
    std::size_t slots_bytes;
    std::size_t total_bytes;
    std::size_t mid_t_bf16_total_bytes;
    std::size_t high_t_bf16_total_bytes;
};

Fp4MoeScratchLayout compute_scratch_layout(int64_t rows, int top_k) {
    const std::size_t r = static_cast<std::size_t>(std::max<int64_t>(rows, 0));
    const std::size_t k = static_cast<std::size_t>(top_k);
    const std::size_t tiles = (r + 127u) / 128u;
    Fp4MoeScratchLayout l{};
    std::size_t off = 0;
    // Place tiny sort metadata first (~0.3 MB at T=8192) so High-T BF16-slot path
    // fits in <= 504 MB at T=8192 (inside 4096-row shared_scratch = 525 MB!).
    l.off_expert_count = off;
    off = align_up_256(off + static_cast<std::size_t>(kMaxExperts) * sizeof(std::int32_t));
    l.off_expert_offset = off;
    off = align_up_256(off + static_cast<std::size_t>(kMaxExperts + 1) * sizeof(std::int32_t));
    l.off_sorted_slot = off;
    off = align_up_256(off + r * k * sizeof(std::int32_t));
    l.off_active_experts = off;
    off = align_up_256(off + static_cast<std::size_t>(kMaxExperts) * sizeof(std::int32_t));
    l.off_num_active = off;
    off = align_up_256(off + sizeof(std::int32_t));
    l.off_tile_hist = off;
    off = align_up_256(off + std::max<std::size_t>(tiles, 1u) * static_cast<std::size_t>(kMaxExperts) * sizeof(std::int32_t));
    l.off_sort_end = off;
    const std::size_t bf16_slots_bytes = r * k * static_cast<std::size_t>(kHidden) * sizeof(__nv_bfloat16);
    l.high_t_bf16_total_bytes = align_up_256(off + bf16_slots_bytes);
    l.off_x_fp8 = off;
    off = align_up_256(off + r * static_cast<std::size_t>(kHidden));
    l.off_x_scale = off;
    off = align_up_256(off + r * static_cast<std::size_t>(kHiddenGroups));
    l.off_slots_fp32 = off;
    l.mid_t_bf16_total_bytes = align_up_256(off + bf16_slots_bytes);
    l.slots_bytes = r * k * static_cast<std::size_t>(kHidden) * sizeof(float);
    off = align_up_256(off + l.slots_bytes);
    l.total_bytes = off;
    return l;
}

void ensure_prepared_locked(Fp4MoeDeviceState& st, int device, int tp_size, int max_rows, bool alloc_scratch) {
    const int tp_idx = (tp_size == 8) ? 1 : 0;
    if (!st.prepared_tp[tp_idx]) {
        TORCH_CHECK(prepare_fp4_low_lat_kernels(tp_size) == cudaSuccess,
                    "fp4_moe: prepare_fp4_low_lat_kernels failed");
        TORCH_CHECK(prepare_fp4_high_t_kernels(tp_size, max_rows) == cudaSuccess,
                    "fp4_moe: prepare_fp4_high_t_kernels failed");
        const int num_forms = (tp_size == 8) ? 6 : 5;
        if (tp_size == 4) {
            TORCH_CHECK(prepare_fp4_mid_t_cfg<d3::Tp4G8>() == cudaSuccess, "prepare Tp4G8 failed");
            TORCH_CHECK(prepare_fp4_mid_t_cfg<d3::Tp4G16>() == cudaSuccess, "prepare Tp4G16 failed");
            TORCH_CHECK(prepare_fp4_mid_t_cfg<d3::Tp4G32>() == cudaSuccess, "prepare Tp4G32 failed");
            TORCH_CHECK(prepare_fp4_mid_t_cfg<d3::Tp4G48>() == cudaSuccess, "prepare Tp4G48 failed");
        } else {
            TORCH_CHECK(prepare_fp4_mid_t_cfg<d3::Tp8G8>() == cudaSuccess, "prepare Tp8G8 failed");
            TORCH_CHECK(prepare_fp4_mid_t_cfg<d3::Tp8G16>() == cudaSuccess, "prepare Tp8G16 failed");
            TORCH_CHECK(prepare_fp4_mid_t_cfg<d3::Tp8G32>() == cudaSuccess, "prepare Tp8G32 failed");
            TORCH_CHECK(prepare_fp4_mid_t_cfg<d3::Tp8G48>() == cudaSuccess, "prepare Tp8G48 failed");
            TORCH_CHECK(prepare_fp4_mid_t_cfg<d3::Tp8G64>() == cudaSuccess, "prepare Tp8G64 failed");
        }
        // Pre-allocate zero-once workspaces for main & draft across all forms
        // outside CUDA Graph capture so replays never call cudaMalloc/cudaMemset.
        for (auto kind : {moe_c::LayerKind::main, moe_c::LayerKind::draft}) {
            for (int form = 0; form < num_forms; ++form) {
                (void)ensure_ws_locked(st, tp_size, kind, form);
            }
        }
        st.prepared_tp[tp_idx] = true;
    } else if (max_rows > kMaxFp4MidTRows) {
        TORCH_CHECK(prepare_fp4_high_t_kernels(tp_size, max_rows) == cudaSuccess,
                    "fp4_moe: prepare_fp4_high_t_kernels grow failed");
    }
    if (alloc_scratch) {
        ensure_scratch_locked(st, device, std::min(max_rows, kMaxFp4HighTRows));
    }
}

}  // namespace

int64_t moe_fp4_scratch_bytes(int64_t max_rows) {
    TORCH_CHECK(max_rows >= 0, "moe_fp4_scratch_bytes: max_rows must be >= 0");
    const int64_t capped = std::min<int64_t>(max_rows, kMaxFp4MidTRows);
    return static_cast<int64_t>(compute_scratch_layout(capped, kMaxTopK).total_bytes);
}

void moe_fp4_prepare(int64_t tp_size, int64_t max_rows, bool alloc_scratch) {
    TORCH_CHECK(tp_size == 4 || tp_size == 8, "moe_fp4_prepare: tp_size must be 4 or 8");
    int device = -1;
    TORCH_CHECK(cudaGetDevice(&device) == cudaSuccess, "cudaGetDevice failed");
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    auto& st = get_device_state(device);
    std::lock_guard<std::mutex> lock(st.mu);
    ensure_prepared_locked(
        st,
        device,
        static_cast<int>(tp_size),
        static_cast<int>(std::max<int64_t>(max_rows, 512)),
        alloc_scratch);
}

at::Tensor moe_fp4_routed(
    const at::Tensor& hidden_states,
    const at::Tensor& topk_weights,
    const at::Tensor& topk_ids,
    const at::Tensor& b1_w13,
    const at::Tensor& b1_w2,
    int64_t tp_size,
    int64_t num_experts,
    const c10::optional<at::Tensor>& scratch,
    int64_t reserve_sms,
    const c10::optional<at::Tensor>& prequant_x_fp8,
    const c10::optional<at::Tensor>& prequant_x_scale,
    bool bf16_slots) {
    TORCH_CHECK(tp_size == 4 || tp_size == 8, "moe_fp4_routed: tp_size must be 4 or 8");
    TORCH_CHECK(reserve_sms >= 0, "moe_fp4_routed: reserve_sms must be >= 0");
    TORCH_CHECK(num_experts == 384 || num_experts == 128,
                "moe_fp4_routed: num_experts must be 384 (main) or 128 (draft)");
    TORCH_CHECK(hidden_states.is_cuda() && hidden_states.scalar_type() == at::kBFloat16 &&
                    hidden_states.dim() == 2 && hidden_states.size(1) == kHidden,
                "moe_fp4_routed: hidden_states must be [T, 5120] CUDA bfloat16");

    const int64_t T = hidden_states.size(0);
    const int top_k = (num_experts == 384) ? 6 : 3;
    const int tp = static_cast<int>(tp_size);
    const moe_c::LayerKind kind = (num_experts == 384) ? moe_c::LayerKind::main : moe_c::LayerKind::draft;
    const int high_t_bm = select_fp4_high_t_bm(T, tp, kind);
    const bool high_t_bf16 = bf16_slots && (high_t_bm > 0);
    const int64_t max_allowed_rows = high_t_bf16 ? kMaxFp4HighTRows : kMaxFp4MidTRows;
    TORCH_CHECK(T <= max_allowed_rows, "moe_fp4_routed: T (", T, ") exceeds max ", max_allowed_rows);
    TORCH_CHECK(topk_weights.is_cuda() && topk_weights.scalar_type() == at::kFloat &&
                    topk_weights.dim() == 2 && topk_weights.size(0) == T && topk_weights.size(1) == top_k,
                "moe_fp4_routed: topk_weights must be [T, K] CUDA float32");
    TORCH_CHECK(topk_ids.is_cuda() && topk_ids.scalar_type() == at::kInt &&
                    topk_ids.dim() == 2 && topk_ids.size(0) == T && topk_ids.size(1) == top_k,
                "moe_fp4_routed: topk_ids must be [T, K] CUDA int32");
    validate_b1_weights(b1_w13, b1_w2, tp, num_experts, "moe_fp4_routed");

    const int device = hidden_states.get_device();
    TORCH_CHECK(topk_weights.get_device() == device && topk_ids.get_device() == device &&
                    b1_w13.get_device() == device && b1_w2.get_device() == device,
                "moe_fp4_routed: inputs must be on the same device");
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    if (T == 0) {
        return at::empty({0, kHidden}, hidden_states.options().dtype(bf16_slots ? at::kBFloat16 : at::kFloat));
    }

    const int form_idx = select_fp4_moe_form(T, tp, kind);

    auto& st = get_device_state(device);
    void* ws_ptr = nullptr;
    const bool use_ext_scratch = scratch.has_value() && scratch->defined() && scratch->numel() > 0;
    bool used_persistent_scratch = use_ext_scratch;
    at::Tensor x_fp8, x_scale, expert_count, expert_offset, sorted_slot, active_experts, num_active, tile_hist,
        slots_out;
    std::uint8_t* x_fp8_ptr = nullptr;
    std::uint8_t* x_scale_ptr = nullptr;
    std::int32_t* expert_count_ptr = nullptr;
    std::int32_t* expert_offset_ptr = nullptr;
    std::int32_t* sorted_slot_ptr = nullptr;
    std::int32_t* active_experts_ptr = nullptr;
    std::int32_t* num_active_ptr = nullptr;
    std::int32_t* tile_hist_ptr = nullptr;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device)).stream();
    bool capturing = false;
    unsigned long long capture_id = 0ull;
    query_stream_capture(stream, capturing, capture_id);

    {
        std::lock_guard<std::mutex> lock(st.mu);
        const int tp_idx = (tp == 8) ? 1 : 0;
        const int k_idx = (kind == moe_c::LayerKind::draft) ? 1 : 0;
        if (!capturing) {
            ensure_prepared_locked(st, device, tp, static_cast<int>(T), !use_ext_scratch);
            ws_ptr = ensure_ws_locked(st, tp, kind, form_idx);
        } else {
            TORCH_CHECK(st.prepared_tp[tp_idx] && st.ws_ptr[tp_idx][k_idx][form_idx] != nullptr,
                        "moe_fp4_routed: call moe_fp4_prepare(tp_size, max_rows) before CUDA Graph capture");
            ws_ptr = st.ws_ptr[tp_idx][k_idx][form_idx];
        }
        if (use_ext_scratch) {
            const at::Tensor& sb = *scratch;
            const auto lay = compute_scratch_layout(T, top_k);
            TORCH_CHECK(sb.is_cuda() && sb.get_device() == device && sb.scalar_type() == at::kByte &&
                            sb.is_contiguous() && sb.dim() == 1,
                        "moe_fp4_routed: scratch must be contiguous 1D CUDA uint8 on the same device");
            const std::size_t avail = static_cast<std::size_t>(sb.numel());
            const bool use_lazy_bf16_slots =
                (high_t_bf16 && T > kMaxFp4MidTRows && !capturing && avail < lay.high_t_bf16_total_bytes);
            const std::size_t need_bytes = use_lazy_bf16_slots
                ? lay.off_sort_end
                : (high_t_bf16 ? lay.high_t_bf16_total_bytes
                               : (bf16_slots ? lay.mid_t_bf16_total_bytes : lay.total_bytes));
            TORCH_CHECK(avail >= need_bytes,
                        "moe_fp4_routed: scratch too small (need ", need_bytes, ", got ", avail, ")");
            auto* base = sb.data_ptr<std::uint8_t>();
            TORCH_CHECK((reinterpret_cast<std::uintptr_t>(base) & 255u) == 0u,
                        "moe_fp4_routed: scratch base pointer must be 256-byte aligned");
            x_fp8_ptr = base + lay.off_x_fp8;
            x_scale_ptr = base + lay.off_x_scale;
            expert_count_ptr = reinterpret_cast<std::int32_t*>(base + lay.off_expert_count);
            expert_offset_ptr = reinterpret_cast<std::int32_t*>(base + lay.off_expert_offset);
            sorted_slot_ptr = reinterpret_cast<std::int32_t*>(base + lay.off_sorted_slot);
            active_experts_ptr = reinterpret_cast<std::int32_t*>(base + lay.off_active_experts);
            num_active_ptr = reinterpret_cast<std::int32_t*>(base + lay.off_num_active);
            tile_hist_ptr = reinterpret_cast<std::int32_t*>(base + lay.off_tile_hist);
            if (bf16_slots) {
                if (use_lazy_bf16_slots) {
                    void* lazy_ptr = ensure_fp4_high_t_bf16_slots(device, static_cast<int>(T), top_k);
                    slots_out = at::from_blob(
                        lazy_ptr,
                        {T * top_k, kHidden},
                        hidden_states.options().dtype(at::kBFloat16));
                } else {
                    const std::size_t bf16_off = (high_t_bm > 0) ? lay.off_sort_end : lay.off_slots_fp32;
                    const std::size_t bf16_bytes =
                        static_cast<std::size_t>(T) * static_cast<std::size_t>(top_k) * static_cast<std::size_t>(kHidden) *
                        sizeof(__nv_bfloat16);
                    slots_out = sb.narrow(0, static_cast<int64_t>(bf16_off), static_cast<int64_t>(bf16_bytes))
                                    .view(at::kBFloat16)
                                    .view({T * top_k, kHidden});
                }
            } else {
                slots_out = sb.narrow(0, static_cast<int64_t>(lay.off_slots_fp32), static_cast<int64_t>(lay.slots_bytes))
                                .view(at::kFloat)
                                .view({T * top_k, kHidden});
            }
        } else if (st.scratch_cap >= T && st.slots_fp32.defined()) {
            used_persistent_scratch = true;
            x_fp8 = st.x_fp8;
            x_scale = st.x_scale;
            expert_count = st.expert_count;
            expert_offset = st.expert_offset;
            sorted_slot = st.sorted_slot;
            active_experts = st.active_experts;
            num_active = st.num_active;
            tile_hist = st.tile_hist;
            if (bf16_slots) {
                const int64_t bf16_bytes = T * top_k * kHidden * static_cast<int64_t>(sizeof(__nv_bfloat16));
                slots_out = st.slots_fp32.view(at::kByte)
                                .reshape({-1})
                                .narrow(0, 0, bf16_bytes)
                                .view(at::kBFloat16)
                                .view({T * top_k, kHidden});
            } else {
                slots_out = st.slots_fp32.narrow(0, 0, T * top_k);
            }
        } else {
            const auto u8_opts = hidden_states.options().dtype(at::kByte);
            const auto i32_opts = hidden_states.options().dtype(at::kInt);
            const auto slot_opts = hidden_states.options().dtype(bf16_slots ? at::kBFloat16 : at::kFloat);
            x_fp8 = at::empty({T, kHidden}, u8_opts);
            x_scale = at::empty({T, kHiddenGroups}, u8_opts);
            expert_count = at::empty({num_experts}, i32_opts);
            expert_offset = at::empty({num_experts + 1}, i32_opts);
            sorted_slot = at::empty({T * top_k}, i32_opts);
            active_experts = at::empty({num_experts}, i32_opts);
            num_active = at::empty({1}, i32_opts);
            tile_hist = at::empty({((T + 127) / 128) * num_experts}, i32_opts);
            slots_out = at::empty({T * top_k, kHidden}, slot_opts);
        }
    }

    if (!use_ext_scratch) {
        x_fp8_ptr = x_fp8.data_ptr<std::uint8_t>();
        x_scale_ptr = x_scale.data_ptr<std::uint8_t>();
        expert_count_ptr = expert_count.data_ptr<std::int32_t>();
        expert_offset_ptr = expert_offset.data_ptr<std::int32_t>();
        sorted_slot_ptr = sorted_slot.data_ptr<std::int32_t>();
        active_experts_ptr = active_experts.data_ptr<std::int32_t>();
        num_active_ptr = num_active.data_ptr<std::int32_t>();
        tile_hist_ptr = tile_hist.data_ptr<std::int32_t>();
    }

    at::Tensor x_c = hidden_states.contiguous();
    at::Tensor tw_c = topk_weights.contiguous();
    at::Tensor ti_c = topk_ids.contiguous();

    const bool has_pq_fp8 = prequant_x_fp8.has_value() && prequant_x_fp8->defined();
    const bool has_pq_sc = prequant_x_scale.has_value() && prequant_x_scale->defined();
    TORCH_CHECK(has_pq_fp8 == has_pq_sc,
                "moe_fp4_routed: prequant_x_fp8 and prequant_x_scale must either both be provided or both be None");
    const std::uint8_t* pq_fp8_ptr = nullptr;
    const float* pq_sc_ptr = nullptr;
    if (has_pq_fp8) {
        const auto& pxf = *prequant_x_fp8;
        const auto& pxs = *prequant_x_scale;
        TORCH_CHECK(pxf.is_cuda() && pxf.is_contiguous() && pxf.get_device() == device && pxf.dim() == 2 &&
                        pxf.size(0) == T && pxf.size(1) == kHidden &&
                        (pxf.scalar_type() == at::kByte || pxf.scalar_type() == at::kFloat8_e4m3fn),
                    "moe_fp4_routed: prequant_x_fp8 must be contiguous CUDA [T, 5120] uint8 or float8_e4m3fn");
        TORCH_CHECK((reinterpret_cast<std::uintptr_t>(pxf.data_ptr()) & 15u) == 0u,
                    "moe_fp4_routed: prequant_x_fp8 base pointer must be 16-byte aligned");
        TORCH_CHECK(pxs.is_cuda() && pxs.is_contiguous() && pxs.get_device() == device && pxs.dim() == 1 &&
                        pxs.size(0) == T && pxs.scalar_type() == at::kFloat,
                    "moe_fp4_routed: prequant_x_scale must be contiguous CUDA [T] float32");
        TORCH_CHECK((reinterpret_cast<std::uintptr_t>(pxs.data_ptr()) & (alignof(float) - 1u)) == 0u,
                    "moe_fp4_routed: prequant_x_scale base pointer must be 4-byte aligned");
        pq_fp8_ptr = reinterpret_cast<const std::uint8_t*>(pxf.data_ptr());
        pq_sc_ptr = pxs.data_ptr<float>();
    }

    d3::Packed packed{};
    packed.w13 = const_cast<std::uint8_t*>(b1_w13.data_ptr<std::uint8_t>());
    packed.w2 = const_cast<std::uint8_t*>(b1_w2.data_ptr<std::uint8_t>());
    packed.routed_weights = moe_c::RoutedWeights::b1;

    moe_c::MoeLaunch l{};
    l.in.x_fp8 = x_fp8_ptr;
    l.in.x_scale = x_scale_ptr;
    l.in.x_bf16 = reinterpret_cast<const __nv_bfloat16*>(x_c.data_ptr());
    l.in.row_count = nullptr;
    l.in.rows = static_cast<int>(T);
    l.in.capacity = static_cast<int>(T);
    l.routing.topk_idx = ti_c.data_ptr<std::int32_t>();
    l.routing.topk_weight = tw_c.data_ptr<float>();
    l.routing.expert_count = expert_count_ptr;
    l.routing.expert_offset = expert_offset_ptr;
    l.routing.sorted_slot = sorted_slot_ptr;
    l.routing.active_experts = active_experts_ptr;
    l.routing.num_active = num_active_ptr;
    l.slots.rows = static_cast<float*>(slots_out.data_ptr());
    l.parallel.mode = moe_c::ParallelMode::expert_tp;
    l.parallel.tp = tp;
    l.parallel.rank = 0;
    l.parallel.ep = 1;
    l.kind = kind;
    l.packed = &packed;
    l.workspace = ws_ptr;
    l.pdl = true;
    l.combine_flags = bf16_slots ? 8 : 0;
    l.reserve_sms = static_cast<int>(reserve_sms);

    int rc = 0;
    {
        // Serialize host-side prep, last_prep publication, and consumer kernel launch
        // on the same stream under Fp4MoeDeviceState::mu (lock order: Fp4MoeDeviceState::mu
        // -> HighTDeviceState::mu). Device-wide High-T activation/h_bf16/counter buffers
        // and Mid-T workspaces remain shared per device; isolating external scratch alone
        // is insufficient for concurrent cross-stream calls without explicit stream sync.
        std::lock_guard<std::mutex> lock(st.mu);
        const void* ht_act_ptr = nullptr;
        std::uint64_t ht_act_gen = 0u;
        if (high_t_bm > 0) {
            launch_moe_prep_sort_only(
                reinterpret_cast<const __nv_bfloat16*>(x_c.data_ptr()),
                ti_c.data_ptr<std::int32_t>(),
                expert_count_ptr,
                expert_offset_ptr,
                sorted_slot_ptr,
                active_experts_ptr,
                num_active_ptr,
                tile_hist_ptr,
                static_cast<int>(T),
                static_cast<int>(num_experts),
                top_k,
                stream,
                /*skip_quant=*/(pq_fp8_ptr != nullptr),
                &ht_act_ptr,
                &ht_act_gen);
        } else {
            launch_moe_fp4_prep(
                reinterpret_cast<const __nv_bfloat16*>(x_c.data_ptr()),
                ti_c.data_ptr<std::int32_t>(),
                x_fp8_ptr,
                x_scale_ptr,
                expert_count_ptr,
                expert_offset_ptr,
                sorted_slot_ptr,
                active_experts_ptr,
                num_active_ptr,
                tile_hist_ptr,
                static_cast<int>(T),
                static_cast<int>(num_experts),
                top_k,
                stream);
        }
        const void* cur_scratch_ptr = static_cast<const void*>(expert_count_ptr);
        const ScratchRange cur_scratch_range = make_scratch_range(use_ext_scratch, scratch, expert_count_ptr);
        const bool wrote_ht = (high_t_bm > 0) && (ht_act_ptr != nullptr) && (ht_act_gen != 0u);
        if (used_persistent_scratch) {
            if (capturing) {
                mark_scratch_graph_captured_locked(st, cur_scratch_range);
            }
            record_last_prep_locked(
                st,
                cur_scratch_ptr,
                cur_scratch_range,
                use_ext_scratch ? &(*scratch) : nullptr,
                x_c,
                ti_c,
                ht_act_ptr,
                ht_act_gen,
                stream,
                capturing,
                capture_id,
                T,
                kind,
                /*prepared_routing=*/true,
                /*prepared_high_t_x=*/wrote_ht,
                /*prepared_mid_t_mxfp8=*/(high_t_bm == 0));
        } else {
            st.last_prep = {};
        }
        if (high_t_bm > 0) {
            rc = launch_fp4_high_t(
                l, tp, high_t_bm, bf16_slots, slots_out.data_ptr(), /*x_already_unzipped=*/true, stream,
                pq_fp8_ptr, pq_sc_ptr);
        } else if (form_idx == 0) {
            rc = launch_fp4_low_lat_res8(l, tp, stream);
        } else if (tp == 4) {
            if (form_idx == 1) rc = launch_fp4_low_lat_g8(l, tp, stream);
            else if (form_idx == 2) rc = d3::launch<d3::Tp4G16>(l, stream);
            else if (form_idx == 3) rc = d3::launch<d3::Tp4G32>(l, stream);
            else rc = d3::launch<d3::Tp4G48>(l, stream);
        } else {
            if (form_idx == 1) {
                rc = (T <= 64) ? launch_fp4_low_lat_g8(l, tp, stream) : d3::launch<d3::Tp8G8>(l, stream);
            }
            else if (form_idx == 2) rc = d3::launch<d3::Tp8G16>(l, stream);
            else if (form_idx == 3) rc = d3::launch<d3::Tp8G32>(l, stream);
            else if (form_idx == 4) rc = d3::launch<d3::Tp8G48>(l, stream);
            else rc = d3::launch<d3::Tp8G64>(l, stream);
        }
    }
    TORCH_CHECK(rc == 0, "moe_fp4_routed: kernel launch failed with cudaError ", rc,
                " (", cudaGetErrorString(static_cast<cudaError_t>(rc)), ")");
    return slots_out;
}

at::Tensor moe_combine_slots(
    const at::Tensor& slots_fp32,
    const at::Tensor& topk_ids,
    const c10::optional<at::Tensor>& shared_out,
    const c10::optional<at::Tensor>& out,
    bool out_fp32) {
    const bool slots_is_bf16 = (slots_fp32.scalar_type() == at::kBFloat16);
    TORCH_CHECK(slots_fp32.is_cuda() && (slots_fp32.scalar_type() == at::kFloat || slots_is_bf16) &&
                    slots_fp32.dim() == 2 && slots_fp32.size(1) == kHidden,
                "moe_combine_slots: slots must be [T*K, 5120] CUDA float32 or bfloat16");
    TORCH_CHECK(topk_ids.is_cuda() && topk_ids.scalar_type() == at::kInt && topk_ids.dim() == 2,
                "moe_combine_slots: topk_ids must be [T, K] CUDA int32");
    const int64_t T = topk_ids.size(0);
    const int64_t K = topk_ids.size(1);
    TORCH_CHECK(K == 6 || K == 3, "moe_combine_slots: K must be 6 or 3, got ", K);
    TORCH_CHECK(slots_fp32.size(0) == T * K, "moe_combine_slots: slots_fp32 rows mismatch T*K");
    TORCH_CHECK(topk_ids.device() == slots_fp32.device(),
                "moe_combine_slots: slots and topk_ids must be on the same device");

    c10::cuda::CUDAGuard guard(slots_fp32.device());
    at::Tensor dst;
    if (out.has_value() && out->defined()) {
        TORCH_CHECK(out->device() == slots_fp32.device() && out->is_contiguous() && out->dim() == 2 &&
                        out->size(0) == T && out->size(1) == kHidden,
                    "moe_combine_slots: invalid out tensor");
        TORCH_CHECK(out->scalar_type() == at::kBFloat16 || out->scalar_type() == at::kFloat,
                    "moe_combine_slots: out must be bfloat16 or float32");
        dst = *out;
    } else {
        dst = at::empty({T, kHidden}, slots_fp32.options().dtype(out_fp32 ? at::kFloat : at::kBFloat16));
    }
    if (T == 0) return dst;

    at::Tensor sh_c;
    const void* sh_ptr = nullptr;
    bool sh_f32 = false;
    if (shared_out.has_value() && shared_out->defined()) {
        TORCH_CHECK(shared_out->device() == slots_fp32.device() && shared_out->dim() == 2 &&
                        shared_out->size(0) == T && shared_out->size(1) == kHidden,
                    "moe_combine_slots: shared_out must be [T, 5120] CUDA tensor");
        TORCH_CHECK(shared_out->scalar_type() == at::kBFloat16 || shared_out->scalar_type() == at::kFloat,
                    "moe_combine_slots: shared_out must be bfloat16 or float32");
        sh_c = shared_out->contiguous();
        sh_ptr = sh_c.data_ptr();
        sh_f32 = (sh_c.scalar_type() == at::kFloat);
    }

    at::Tensor slots_c = slots_fp32.contiguous();
    TORCH_CHECK(reinterpret_cast<std::uintptr_t>(slots_c.data_ptr()) % 16 == 0 &&
                    reinterpret_cast<std::uintptr_t>(sh_ptr) % (slots_is_bf16 || sh_f32 ? 16 : 8) == 0 &&
                    reinterpret_cast<std::uintptr_t>(dst.data_ptr()) %
                        (slots_is_bf16 || dst.scalar_type() == at::kFloat ? 16 : 8) == 0,
                "moe_combine_slots: misaligned vector input or output");
    at::Tensor ids_c = topk_ids.contiguous();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(slots_c.get_device()).stream();
    if (slots_is_bf16) {
        launch_moe_combine_slots_bf16(
            reinterpret_cast<const __nv_bfloat16*>(slots_c.data_ptr()),
            ids_c.data_ptr<std::int32_t>(),
            sh_ptr,
            sh_f32,
            dst.data_ptr(),
            dst.scalar_type() == at::kFloat,
            static_cast<int>(T),
            static_cast<int>(K),
            stream);
    } else {
        launch_moe_combine_slots(
            slots_c.data_ptr<float>(),
            ids_c.data_ptr<std::int32_t>(),
            sh_ptr,
            sh_f32,
            dst.data_ptr(),
            dst.scalar_type() == at::kFloat,
            static_cast<int>(T),
            static_cast<int>(K),
            stream);
    }
    return dst;
}

std::tuple<at::Tensor, at::Tensor> moe_fp4_router_prep(
    const at::Tensor& hidden_states,
    const at::Tensor& gate_weight,
    const c10::optional<at::Tensor>& e_score_correction_bias,
    int64_t top_k,
    bool renormalize,
    double routed_scaling_factor,
    const std::string& scoring_func,
    const c10::optional<at::Tensor>& scratch,
    const c10::optional<at::Tensor>& bias_vl,
    const c10::optional<at::Tensor>& image_mask,
    const c10::optional<at::Tensor>& prequant_x_fp8,
    const c10::optional<at::Tensor>& prequant_x_scale) {
    TORCH_CHECK(hidden_states.is_cuda() && hidden_states.scalar_type() == at::kBFloat16 &&
                    hidden_states.dim() == 2 && hidden_states.size(1) == kHidden,
                "moe_fp4_router_prep: hidden_states must be [T, 5120] CUDA bfloat16");
    TORCH_CHECK(gate_weight.device() == hidden_states.device() &&
                    gate_weight.dim() == 2 && gate_weight.size(1) == kHidden,
                "moe_fp4_router_prep: gate_weight must be [E, 5120] CUDA tensor");
    const int64_t T = hidden_states.size(0);
    const int64_t E = gate_weight.size(0);
    TORCH_CHECK((E == 384 && top_k == 6) || (E == 128 && top_k == 3),
                "moe_fp4_router_prep: expected (E=384,K=6) or (E=128,K=3)");
    const moe_c::LayerKind kind = (E == 384) ? moe_c::LayerKind::main : moe_c::LayerKind::draft;
    const bool use_high_t_prep = (select_fp4_high_t_bm(T, 4, kind) > 0);
    const int64_t max_allowed_rows = use_high_t_prep ? kMaxFp4HighTRows : kMaxFp4MidTRows;
    TORCH_CHECK(T <= max_allowed_rows, "moe_fp4_router_prep: T exceeds max ", max_allowed_rows);

    const int device = hidden_states.get_device();
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    at::Tensor topk_weights = at::empty({T, top_k}, hidden_states.options().dtype(at::kFloat));
    at::Tensor topk_ids = at::empty({T, top_k}, hidden_states.options().dtype(at::kInt));
    if (T == 0) {
        return std::make_tuple(topk_weights, topk_ids);
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device)).stream();
    bool capturing = false;
    unsigned long long capture_id = 0ull;
    query_stream_capture(stream, capturing, capture_id);

    const bool use_ext_scratch = scratch.has_value() && scratch->defined() && scratch->numel() > 0;
    std::uint8_t* x_fp8_ptr = nullptr;
    std::uint8_t* x_scale_ptr = nullptr;
    std::int32_t* expert_count_ptr = nullptr;
    std::int32_t* expert_offset_ptr = nullptr;
    std::int32_t* sorted_slot_ptr = nullptr;
    std::int32_t* active_experts_ptr = nullptr;
    std::int32_t* num_active_ptr = nullptr;
    std::int32_t* tile_hist_ptr = nullptr;

    if (use_ext_scratch) {
        const at::Tensor& sb = *scratch;
        const auto lay = compute_scratch_layout(T, static_cast<int>(top_k));
        // Validate only the regions router_prep writes: sort metadata for High-T,
        // and sort metadata + MXFP8 activations/scales for Mid-T. Output slot
        // capacity is validated by moe_fp4_routed_prepped according to output mode.
        const std::size_t need_bytes = use_high_t_prep ? lay.off_sort_end : lay.off_slots_fp32;
        TORCH_CHECK(sb.is_cuda() && sb.get_device() == device && sb.scalar_type() == at::kByte &&
                        sb.is_contiguous() && sb.dim() == 1,
                    "moe_fp4_router_prep: scratch must be contiguous 1D CUDA uint8");
        TORCH_CHECK(static_cast<std::size_t>(sb.numel()) >= need_bytes,
                    "moe_fp4_router_prep: scratch too small");
        auto* base = sb.data_ptr<std::uint8_t>();
        TORCH_CHECK((reinterpret_cast<std::uintptr_t>(base) & 255u) == 0u,
                    "moe_fp4_router_prep: scratch must be 256-byte aligned");
        x_fp8_ptr = base + lay.off_x_fp8;
        x_scale_ptr = base + lay.off_x_scale;
        expert_count_ptr = reinterpret_cast<std::int32_t*>(base + lay.off_expert_count);
        expert_offset_ptr = reinterpret_cast<std::int32_t*>(base + lay.off_expert_offset);
        sorted_slot_ptr = reinterpret_cast<std::int32_t*>(base + lay.off_sorted_slot);
        active_experts_ptr = reinterpret_cast<std::int32_t*>(base + lay.off_active_experts);
        num_active_ptr = reinterpret_cast<std::int32_t*>(base + lay.off_num_active);
        tile_hist_ptr = reinterpret_cast<std::int32_t*>(base + lay.off_tile_hist);
    } else {
        auto& st = get_device_state(device);
        std::lock_guard<std::mutex> lock(st.mu);
        if (!capturing) {
            ensure_scratch_locked(st, device, static_cast<int>(T));
        }
        TORCH_CHECK(st.scratch_cap >= T && st.slots_fp32.defined(),
                    "moe_fp4_router_prep: call moe_fp4_prepare before capture when scratch=None");
        x_fp8_ptr = st.x_fp8.data_ptr<std::uint8_t>();
        x_scale_ptr = st.x_scale.data_ptr<std::uint8_t>();
        expert_count_ptr = st.expert_count.data_ptr<std::int32_t>();
        expert_offset_ptr = st.expert_offset.data_ptr<std::int32_t>();
        sorted_slot_ptr = st.sorted_slot.data_ptr<std::int32_t>();
        active_experts_ptr = st.active_experts.data_ptr<std::int32_t>();
        num_active_ptr = st.num_active.data_ptr<std::int32_t>();
        tile_hist_ptr = st.tile_hist.data_ptr<std::int32_t>();
    }

    at::Tensor x_c = hidden_states.contiguous();
    at::Tensor w_c = gate_weight.contiguous();
    at::Tensor bias_c;
    const float* bias_ptr = nullptr;
    if (e_score_correction_bias.has_value() && e_score_correction_bias->defined()) {
        TORCH_CHECK(e_score_correction_bias->device() == hidden_states.device() && e_score_correction_bias->dim() == 1 &&
                        e_score_correction_bias->size(0) == E && e_score_correction_bias->scalar_type() == at::kFloat,
                    "moe_fp4_router_prep: invalid e_score_correction_bias");
        bias_c = e_score_correction_bias->contiguous();
        bias_ptr = bias_c.data_ptr<float>();
    }

    const bool has_vl_bias =
        bias_vl.has_value() && bias_vl->defined() && image_mask.has_value() && image_mask->defined();
    const bool has_pq_fp8 = prequant_x_fp8.has_value() && prequant_x_fp8->defined();
    const bool has_pq_sc = prequant_x_scale.has_value() && prequant_x_scale->defined();
    TORCH_CHECK(has_pq_fp8 == has_pq_sc,
                "moe_fp4_router_prep: prequant_x_fp8 and prequant_x_scale must either both be provided or both be None");
    if (has_pq_fp8) {
        const auto& pxf = *prequant_x_fp8;
        const auto& pxs = *prequant_x_scale;
        TORCH_CHECK(pxf.is_cuda() && pxf.is_contiguous() && pxf.get_device() == device && pxf.dim() == 2 &&
                        pxf.size(0) == T && pxf.size(1) == kHidden &&
                        (pxf.scalar_type() == at::kByte || pxf.scalar_type() == at::kFloat8_e4m3fn),
                    "moe_fp4_router_prep: prequant_x_fp8 must be contiguous CUDA [T, 5120] uint8 or float8_e4m3fn");
        TORCH_CHECK((reinterpret_cast<std::uintptr_t>(pxf.data_ptr()) & 15u) == 0u,
                    "moe_fp4_router_prep: prequant_x_fp8 base pointer must be 16-byte aligned");
        TORCH_CHECK(pxs.is_cuda() && pxs.is_contiguous() && pxs.get_device() == device && pxs.dim() == 1 &&
                        pxs.size(0) == T && pxs.scalar_type() == at::kFloat,
                    "moe_fp4_router_prep: prequant_x_scale must be contiguous CUDA [T] float32");
        TORCH_CHECK((reinterpret_cast<std::uintptr_t>(pxs.data_ptr()) & (alignof(float) - 1u)) == 0u,
                    "moe_fp4_router_prep: prequant_x_scale base pointer must be 4-byte aligned");
    }

    auto refresh_internal_scratch_locked = [&](Fp4MoeDeviceState& st_dev) {
        if (!use_ext_scratch) {
            TORCH_CHECK(st_dev.scratch_cap >= T && st_dev.slots_fp32.defined(),
                        "moe_fp4_router_prep: call moe_fp4_prepare before capture when scratch=None");
            x_fp8_ptr = st_dev.x_fp8.data_ptr<std::uint8_t>();
            x_scale_ptr = st_dev.x_scale.data_ptr<std::uint8_t>();
            expert_count_ptr = st_dev.expert_count.data_ptr<std::int32_t>();
            expert_offset_ptr = st_dev.expert_offset.data_ptr<std::int32_t>();
            sorted_slot_ptr = st_dev.sorted_slot.data_ptr<std::int32_t>();
            active_experts_ptr = st_dev.active_experts.data_ptr<std::int32_t>();
            num_active_ptr = st_dev.num_active.data_ptr<std::int32_t>();
            tile_hist_ptr = st_dev.tile_hist.data_ptr<std::int32_t>();
        }
    };

    // The small router produces MXFP8, but a forced High-T tile consumes K128 activations.
    if (!use_high_t_prep && !has_vl_bias) {
        auto& st_dev = get_device_state(device);
        std::lock_guard<std::mutex> lock(st_dev.mu);
        refresh_internal_scratch_locked(st_dev);
        if (try_launch_router_topk_prep_fp4(
                x_c, w_c, bias_ptr, topk_weights, topk_ids,
                x_fp8_ptr, x_scale_ptr,
                expert_count_ptr, expert_offset_ptr, sorted_slot_ptr, active_experts_ptr, num_active_ptr,
                static_cast<int>(T), kHidden, static_cast<int>(E), static_cast<int>(top_k),
                renormalize, static_cast<float>(routed_scaling_factor), scoring_func, device, stream)) {
            const void* cur_scratch_ptr = static_cast<const void*>(expert_count_ptr);
            const ScratchRange cur_scratch_range =
                make_scratch_range(use_ext_scratch, scratch, expert_count_ptr);
            if (capturing) {
                mark_scratch_graph_captured_locked(st_dev, cur_scratch_range);
            }
            record_last_prep_locked(
                st_dev,
                cur_scratch_ptr,
                cur_scratch_range,
                use_ext_scratch ? &(*scratch) : nullptr,
                x_c,
                topk_ids,
                nullptr,
                0u,
                stream,
                capturing,
                capture_id,
                T,
                kind,
                /*prepared_routing=*/true,
                /*prepared_high_t_x=*/false,
                /*prepared_mid_t_mxfp8=*/true);
            return std::make_tuple(topk_weights, topk_ids);
        }
    }

    // Fallback for T > 64, VLM bias_vl, or FP32 gate_weight: native router_topk + prep (sort+quant for High-T).
    const char* fp8_r_env = std::getenv("KEEL_DEEPSEEK_V41_ROUTER_FP8");
    const bool use_fp8_router =
        has_pq_fp8 && !has_vl_bias && w_c.scalar_type() == at::kBFloat16 &&
        T >= 160 && T <= 768 && (fp8_r_env && fp8_r_env[0] && std::atoi(fp8_r_env) != 0);
    if (use_fp8_router) {
        std::tie(topk_weights, topk_ids) = moe_router_topk_fp8(
            *prequant_x_fp8, *prequant_x_scale, w_c, e_score_correction_bias, top_k,
            renormalize, routed_scaling_factor, scoring_func);
    } else {
        std::tie(topk_weights, topk_ids) = moe_router_topk(
            x_c, w_c, e_score_correction_bias, top_k, renormalize, routed_scaling_factor, scoring_func,
            bias_vl, image_mask);
    }
    {
        // Keep High-T kernel/buffer preparation, prep submission, and last_prep publication
        // under Fp4MoeDeviceState::mu (lock order: Fp4MoeDeviceState::mu -> HighTDeviceState::mu)
        // so concurrent host threads cannot grow High-T buffers across another thread's check/launch.
        auto& st_dev = get_device_state(device);
        std::lock_guard<std::mutex> lock(st_dev.mu);
        if (use_high_t_prep && !capturing) {
            TORCH_CHECK(prepare_fp4_high_t_kernels(4, static_cast<int>(T)) == cudaSuccess,
                        "moe_fp4_router_prep: prepare_fp4_high_t_kernels failed");
        }
        refresh_internal_scratch_locked(st_dev);
        const void* cur_scratch_ptr = static_cast<const void*>(expert_count_ptr);
        const ScratchRange cur_scratch_range =
            make_scratch_range(use_ext_scratch, scratch, expert_count_ptr);
        if (use_high_t_prep) {
            const void* ht_act_ptr = nullptr;
            std::uint64_t ht_act_gen = 0u;
            launch_moe_prep_sort_only(
                reinterpret_cast<const __nv_bfloat16*>(x_c.data_ptr()),
                topk_ids.data_ptr<std::int32_t>(),
                expert_count_ptr,
                expert_offset_ptr,
                sorted_slot_ptr,
                active_experts_ptr,
                num_active_ptr,
                tile_hist_ptr,
                static_cast<int>(T),
                static_cast<int>(E),
                static_cast<int>(top_k),
                stream,
                /*skip_quant=*/has_pq_fp8,
                &ht_act_ptr,
                &ht_act_gen);
            if (capturing) {
                mark_scratch_graph_captured_locked(st_dev, cur_scratch_range);
            }
            const bool wrote_ht = (ht_act_ptr != nullptr) && (ht_act_gen != 0u);
            record_last_prep_locked(
                st_dev,
                cur_scratch_ptr,
                cur_scratch_range,
                use_ext_scratch ? &(*scratch) : nullptr,
                x_c,
                topk_ids,
                ht_act_ptr,
                ht_act_gen,
                stream,
                capturing,
                capture_id,
                T,
                kind,
                /*prepared_routing=*/true,
                /*prepared_high_t_x=*/wrote_ht,
                /*prepared_mid_t_mxfp8=*/false);
        } else {
            launch_moe_fp4_prep(
                reinterpret_cast<const __nv_bfloat16*>(x_c.data_ptr()),
                topk_ids.data_ptr<std::int32_t>(),
                x_fp8_ptr,
                x_scale_ptr,
                expert_count_ptr,
                expert_offset_ptr,
                sorted_slot_ptr,
                active_experts_ptr,
                num_active_ptr,
                tile_hist_ptr,
                static_cast<int>(T),
                static_cast<int>(E),
                static_cast<int>(top_k),
                stream);
            if (capturing) {
                mark_scratch_graph_captured_locked(st_dev, cur_scratch_range);
            }
            record_last_prep_locked(
                st_dev,
                cur_scratch_ptr,
                cur_scratch_range,
                use_ext_scratch ? &(*scratch) : nullptr,
                x_c,
                topk_ids,
                nullptr,
                0u,
                stream,
                capturing,
                capture_id,
                T,
                kind,
                /*prepared_routing=*/true,
                /*prepared_high_t_x=*/false,
                /*prepared_mid_t_mxfp8=*/true);
        }
    }
    return std::make_tuple(topk_weights, topk_ids);
}

// Paired with moe_fp4_router_prep: callers must keep hidden_states, topk_ids,
// and external scratch unmodified between prep and moe_fp4_routed_prepped
// (especially under torch.inference_mode(), where PyTorch disables version_counter()).
at::Tensor moe_fp4_routed_prepped(
    const at::Tensor& hidden_states,
    const at::Tensor& topk_weights,
    const at::Tensor& topk_ids,
    const at::Tensor& b1_w13,
    const at::Tensor& b1_w2,
    int64_t tp_size,
    int64_t num_experts,
    const c10::optional<at::Tensor>& scratch,
    const c10::optional<at::Tensor>& shared_out,
    const c10::optional<at::Tensor>& out,
    bool fused_combine,
    bool out_fp32,
    int64_t reserve_sms,
    const c10::optional<at::Tensor>& prequant_x_fp8,
    const c10::optional<at::Tensor>& prequant_x_scale,
    bool bf16_slots) {
    TORCH_CHECK(tp_size == 4 || tp_size == 8, "moe_fp4_routed_prepped: tp_size must be 4 or 8");
    TORCH_CHECK(reserve_sms >= 0, "moe_fp4_routed_prepped: reserve_sms must be >= 0");
    TORCH_CHECK(num_experts == 384 || num_experts == 128,
                "moe_fp4_routed_prepped: num_experts must be 384 or 128");
    TORCH_CHECK(hidden_states.is_cuda() && hidden_states.scalar_type() == at::kBFloat16 &&
                    hidden_states.dim() == 2 && hidden_states.size(1) == kHidden,
                "moe_fp4_routed_prepped: hidden_states must be [T, 5120] CUDA bfloat16");

    const int64_t T = hidden_states.size(0);
    const int top_k = (num_experts == 384) ? 6 : 3;
    const int tp_check = static_cast<int>(tp_size);
    const moe_c::LayerKind kind_check = (num_experts == 384) ? moe_c::LayerKind::main : moe_c::LayerKind::draft;
    const bool high_t_bf16_single_pass =
        (fused_combine || bf16_slots) && (select_fp4_high_t_bm(T, tp_check, kind_check) > 0);
    const int64_t max_allowed_rows = high_t_bf16_single_pass ? kMaxFp4HighTRows : kMaxFp4MidTRows;
    TORCH_CHECK(T <= max_allowed_rows, "moe_fp4_routed_prepped: T exceeds max ", max_allowed_rows);
    TORCH_CHECK(topk_weights.is_cuda() && topk_weights.scalar_type() == at::kFloat &&
                    topk_weights.dim() == 2 && topk_weights.size(0) == T && topk_weights.size(1) == top_k,
                "moe_fp4_routed_prepped: invalid topk_weights");
    TORCH_CHECK(topk_ids.is_cuda() && topk_ids.scalar_type() == at::kInt &&
                    topk_ids.dim() == 2 && topk_ids.size(0) == T && topk_ids.size(1) == top_k,
                "moe_fp4_routed_prepped: invalid topk_ids");
    validate_b1_weights(b1_w13, b1_w2, tp_check, num_experts, "moe_fp4_routed_prepped");

    const int device = hidden_states.get_device();
    TORCH_CHECK(topk_weights.get_device() == device && topk_ids.get_device() == device &&
                    b1_w13.get_device() == device && b1_w2.get_device() == device,
                "moe_fp4_routed_prepped: inputs must be on the same device");
    const bool has_explicit_out = fused_combine && out.has_value() && out->defined();
    if (has_explicit_out) {
        TORCH_CHECK(out->device() == hidden_states.device() && out->is_contiguous() && out->dim() == 2 &&
                        out->size(0) == T && out->size(1) == kHidden,
                    "moe_fp4_routed_prepped: invalid out tensor");
        TORCH_CHECK(out->scalar_type() == at::kBFloat16 || out->scalar_type() == at::kFloat,
                    "moe_fp4_routed_prepped: out must be bfloat16 or float32");
    }
    const bool resolved_out_fp32 = has_explicit_out
        ? (out->scalar_type() == at::kFloat)
        : out_fp32;
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    if (T == 0) {
        if (fused_combine) {
            if (has_explicit_out) {
                return *out;
            }
            return at::empty({0, kHidden}, hidden_states.options().dtype(resolved_out_fp32 ? at::kFloat : at::kBFloat16));
        }
        return at::empty({0, kHidden}, hidden_states.options().dtype(at::kFloat));
    }

    const int tp = static_cast<int>(tp_size);
    const moe_c::LayerKind kind = (num_experts == 384) ? moe_c::LayerKind::main : moe_c::LayerKind::draft;
    const int form_idx = select_fp4_moe_form(T, tp, kind);

    auto& st = get_device_state(device);
    void* ws_ptr = nullptr;
    const bool use_ext_scratch = scratch.has_value() && scratch->defined() && scratch->numel() > 0;
    at::Tensor slots_out;
    std::uint8_t* x_fp8_ptr = nullptr;
    std::uint8_t* x_scale_ptr = nullptr;
    std::int32_t* expert_count_ptr = nullptr;
    std::int32_t* expert_offset_ptr = nullptr;
    std::int32_t* sorted_slot_ptr = nullptr;
    std::int32_t* active_experts_ptr = nullptr;
    std::int32_t* num_active_ptr = nullptr;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device)).stream();
    bool capturing = false;
    unsigned long long capture_id = 0ull;
    query_stream_capture(stream, capturing, capture_id);

    const int high_t_bm = select_fp4_high_t_bm(T, tp, kind);
    const bool use_direct_reduce_bf16 =
        fused_combine && (high_t_bm > 0) && use_w2_direct_reduce_bf16() && !resolved_out_fp32 &&
        fp4_high_t_supports_direct_reduce_bf16(tp, high_t_bm);
    void* high_t_bf16_slots_ptr = nullptr;
    bool high_t_overwrites_mid_t_mxfp8 = false;
    {
        std::lock_guard<std::mutex> lock(st.mu);
        const int tp_idx = (tp == 8) ? 1 : 0;
        const int k_idx = (kind == moe_c::LayerKind::draft) ? 1 : 0;
        if (!capturing) {
            ensure_prepared_locked(st, device, tp, static_cast<int>(T), !use_ext_scratch);
            ws_ptr = ensure_ws_locked(st, tp, kind, form_idx);
        } else {
            TORCH_CHECK(st.prepared_tp[tp_idx] && st.ws_ptr[tp_idx][k_idx][form_idx] != nullptr,
                        "moe_fp4_routed_prepped: call moe_fp4_prepare before capture");
            ws_ptr = st.ws_ptr[tp_idx][k_idx][form_idx];
        }
        if (use_ext_scratch) {
            const at::Tensor& sb = *scratch;
            const auto lay = compute_scratch_layout(T, top_k);
            const bool need_bf16_slots_layout = (high_t_bm > 0 && (fused_combine || bf16_slots));
            const bool use_lazy_bf16_slots =
                (need_bf16_slots_layout && !use_direct_reduce_bf16 && T > kMaxFp4MidTRows && !capturing &&
                 static_cast<std::size_t>(sb.numel()) < lay.high_t_bf16_total_bytes);
            high_t_overwrites_mid_t_mxfp8 =
                (need_bf16_slots_layout && !use_direct_reduce_bf16 && !use_lazy_bf16_slots);
            const std::size_t need_bytes = (use_lazy_bf16_slots || use_direct_reduce_bf16)
                ? lay.off_sort_end
                : (need_bf16_slots_layout
                       ? lay.high_t_bf16_total_bytes
                       : ((!fused_combine && bf16_slots) ? lay.mid_t_bf16_total_bytes : lay.total_bytes));
            TORCH_CHECK(sb.is_cuda() && sb.get_device() == device && sb.scalar_type() == at::kByte &&
                            sb.is_contiguous() && sb.dim() == 1 &&
                            static_cast<std::size_t>(sb.numel()) >= need_bytes,
                        "moe_fp4_routed_prepped: invalid scratch");
            auto* base = sb.data_ptr<std::uint8_t>();
            TORCH_CHECK((reinterpret_cast<std::uintptr_t>(base) & 255u) == 0u,
                        "moe_fp4_routed_prepped: scratch must be 256-byte aligned");
            x_fp8_ptr = base + lay.off_x_fp8;
            x_scale_ptr = base + lay.off_x_scale;
            expert_count_ptr = reinterpret_cast<std::int32_t*>(base + lay.off_expert_count);
            expert_offset_ptr = reinterpret_cast<std::int32_t*>(base + lay.off_expert_offset);
            sorted_slot_ptr = reinterpret_cast<std::int32_t*>(base + lay.off_sorted_slot);
            active_experts_ptr = reinterpret_cast<std::int32_t*>(base + lay.off_active_experts);
            num_active_ptr = reinterpret_cast<std::int32_t*>(base + lay.off_num_active);
            if (need_bf16_slots_layout) {
                if (!use_direct_reduce_bf16) {
                    high_t_bf16_slots_ptr = use_lazy_bf16_slots
                        ? ensure_fp4_high_t_bf16_slots(device, static_cast<int>(T), top_k)
                        : static_cast<void*>(base + lay.off_sort_end);
                    if (!fused_combine) {
                        if (use_lazy_bf16_slots) {
                            slots_out = at::from_blob(
                                high_t_bf16_slots_ptr,
                                {T * top_k, kHidden},
                                hidden_states.options().dtype(at::kBFloat16));
                        } else {
                            const int64_t bf16_bytes =
                                T * top_k * kHidden * static_cast<int64_t>(sizeof(__nv_bfloat16));
                            slots_out = sb.narrow(0, static_cast<int64_t>(lay.off_sort_end), bf16_bytes)
                                            .view(at::kBFloat16)
                                            .view({T * top_k, kHidden});
                        }
                    }
                }
            } else if (!fused_combine && bf16_slots) {
                const int64_t bf16_bytes =
                    T * top_k * kHidden * static_cast<int64_t>(sizeof(__nv_bfloat16));
                slots_out = sb.narrow(0, static_cast<int64_t>(lay.off_slots_fp32), bf16_bytes)
                                .view(at::kBFloat16)
                                .view({T * top_k, kHidden});
            } else {
                slots_out = sb.narrow(0, static_cast<int64_t>(lay.off_slots_fp32), static_cast<int64_t>(lay.slots_bytes))
                                .view(at::kFloat)
                                .view({T * top_k, kHidden});
            }
        } else {
            TORCH_CHECK(st.scratch_cap >= T && st.slots_fp32.defined(),
                        "moe_fp4_routed_prepped: call moe_fp4_router_prep first");
            x_fp8_ptr = st.x_fp8.data_ptr<std::uint8_t>();
            x_scale_ptr = st.x_scale.data_ptr<std::uint8_t>();
            expert_count_ptr = st.expert_count.data_ptr<std::int32_t>();
            expert_offset_ptr = st.expert_offset.data_ptr<std::int32_t>();
            sorted_slot_ptr = st.sorted_slot.data_ptr<std::int32_t>();
            active_experts_ptr = st.active_experts.data_ptr<std::int32_t>();
            num_active_ptr = st.num_active.data_ptr<std::int32_t>();
            if (high_t_bm > 0 && (fused_combine || bf16_slots)) {
                high_t_bf16_slots_ptr = st.slots_fp32.data_ptr();
                if (!fused_combine) {
                    const int64_t bf16_bytes =
                        T * top_k * kHidden * static_cast<int64_t>(sizeof(__nv_bfloat16));
                    slots_out = st.slots_fp32.view(at::kByte)
                                    .reshape({-1})
                                    .narrow(0, 0, bf16_bytes)
                                    .view(at::kBFloat16)
                                    .view({T * top_k, kHidden});
                }
            } else if (!fused_combine && bf16_slots) {
                const int64_t bf16_bytes =
                    T * top_k * kHidden * static_cast<int64_t>(sizeof(__nv_bfloat16));
                slots_out = st.slots_fp32.view(at::kByte)
                                .reshape({-1})
                                .narrow(0, 0, bf16_bytes)
                                .view(at::kBFloat16)
                                .view({T * top_k, kHidden});
            } else {
                slots_out = st.slots_fp32.narrow(0, 0, T * top_k);
            }
        }
    }

    at::Tensor x_c = hidden_states.contiguous();
    at::Tensor tw_c = topk_weights.contiguous();
    at::Tensor ti_c = topk_ids.contiguous();

    const bool has_pq_fp8 = prequant_x_fp8.has_value() && prequant_x_fp8->defined();
    const bool has_pq_sc = prequant_x_scale.has_value() && prequant_x_scale->defined();
    TORCH_CHECK(has_pq_fp8 == has_pq_sc,
                "moe_fp4_routed_prepped: prequant_x_fp8 and prequant_x_scale must either both be provided or both be None");
    const std::uint8_t* pq_fp8_ptr = nullptr;
    const float* pq_sc_ptr = nullptr;
    if (has_pq_fp8) {
        const auto& pxf = *prequant_x_fp8;
        const auto& pxs = *prequant_x_scale;
        TORCH_CHECK(pxf.is_cuda() && pxf.is_contiguous() && pxf.get_device() == device && pxf.dim() == 2 &&
                        pxf.size(0) == T && pxf.size(1) == kHidden &&
                        (pxf.scalar_type() == at::kByte || pxf.scalar_type() == at::kFloat8_e4m3fn),
                    "moe_fp4_routed_prepped: prequant_x_fp8 must be contiguous CUDA [T, 5120] uint8 or float8_e4m3fn");
        TORCH_CHECK((reinterpret_cast<std::uintptr_t>(pxf.data_ptr()) & 15u) == 0u,
                    "moe_fp4_routed_prepped: prequant_x_fp8 base pointer must be 16-byte aligned");
        TORCH_CHECK(pxs.is_cuda() && pxs.is_contiguous() && pxs.get_device() == device && pxs.dim() == 1 &&
                        pxs.size(0) == T && pxs.scalar_type() == at::kFloat,
                    "moe_fp4_routed_prepped: prequant_x_scale must be contiguous CUDA [T] float32");
        TORCH_CHECK((reinterpret_cast<std::uintptr_t>(pxs.data_ptr()) & (alignof(float) - 1u)) == 0u,
                    "moe_fp4_routed_prepped: prequant_x_scale base pointer must be 4-byte aligned");
        pq_fp8_ptr = reinterpret_cast<const std::uint8_t*>(pxf.data_ptr());
        pq_sc_ptr = pxs.data_ptr<float>();
    }

    at::Tensor combined_dst;
    at::Tensor sh_c;
    const void* sh_ptr = nullptr;
    int combine_flags = 0;
    if (fused_combine) {
        if (has_explicit_out) {
            combined_dst = *out;
        } else {
            combined_dst = at::empty({T, kHidden}, hidden_states.options().dtype(resolved_out_fp32 ? at::kFloat : at::kBFloat16));
        }
        if (resolved_out_fp32) {
            combine_flags |= 4;
        }
        if (shared_out.has_value() && shared_out->defined()) {
            TORCH_CHECK(shared_out->device() == hidden_states.device() && shared_out->dim() == 2 &&
                            shared_out->size(0) == T && shared_out->size(1) == kHidden,
                        "moe_fp4_routed_prepped: invalid shared_out");
            TORCH_CHECK(shared_out->scalar_type() == at::kBFloat16 || shared_out->scalar_type() == at::kFloat,
                        "moe_fp4_routed_prepped: shared_out must be bfloat16 or float32");
            sh_c = shared_out->contiguous();
            sh_ptr = sh_c.data_ptr();
            combine_flags |= 1;
            if (sh_c.scalar_type() == at::kFloat) {
                combine_flags |= 2;
            }
        }
        const std::uintptr_t out_align = (high_t_bm > 0 || resolved_out_fp32) ? 16u : 8u;
        TORCH_CHECK((reinterpret_cast<std::uintptr_t>(combined_dst.data_ptr()) & (out_align - 1u)) == 0u,
                    "moe_fp4_routed_prepped: out must be ", out_align, "-byte aligned");
        if (sh_ptr != nullptr) {
            const std::uintptr_t sh_align =
                (high_t_bm > 0 || sh_c.scalar_type() == at::kFloat) ? 16u : 8u;
            TORCH_CHECK((reinterpret_cast<std::uintptr_t>(sh_ptr) & (sh_align - 1u)) == 0u,
                        "moe_fp4_routed_prepped: shared_out must be ", sh_align, "-byte aligned");
        }
    } else if (bf16_slots) {
        combine_flags |= 8;
    }

    d3::Packed packed{};
    packed.w13 = const_cast<std::uint8_t*>(b1_w13.data_ptr<std::uint8_t>());
    packed.w2 = const_cast<std::uint8_t*>(b1_w2.data_ptr<std::uint8_t>());
    packed.routed_weights = moe_c::RoutedWeights::b1;

    moe_c::MoeLaunch l{};
    l.in.x_fp8 = x_fp8_ptr;
    l.in.x_scale = x_scale_ptr;
    l.in.x_bf16 = reinterpret_cast<const __nv_bfloat16*>(x_c.data_ptr());
    l.in.row_count = nullptr;
    l.in.rows = static_cast<int>(T);
    l.in.capacity = static_cast<int>(T);
    l.routing.topk_idx = ti_c.data_ptr<std::int32_t>();
    l.routing.topk_weight = tw_c.data_ptr<float>();
    l.routing.expert_count = expert_count_ptr;
    l.routing.expert_offset = expert_offset_ptr;
    l.routing.sorted_slot = sorted_slot_ptr;
    l.routing.active_experts = active_experts_ptr;
    l.routing.num_active = num_active_ptr;
    l.slots.rows = slots_out.defined() ? static_cast<float*>(slots_out.data_ptr()) : nullptr;
    l.parallel.mode = moe_c::ParallelMode::expert_tp;
    l.parallel.tp = tp;
    l.parallel.rank = 0;
    l.parallel.ep = 1;
    l.kind = kind;
    l.packed = &packed;
    l.workspace = ws_ptr;
    l.pdl = true;
    l.shared_out = sh_ptr;
    l.combined_out = fused_combine ? combined_dst.data_ptr() : nullptr;
    l.combine_flags = combine_flags;
    l.reserve_sms = static_cast<int>(reserve_sms);

    int rc = 0;
    std::int32_t* th_ptr = use_ext_scratch
        ? reinterpret_cast<std::int32_t*>(
              scratch->data_ptr<std::uint8_t>() + compute_scratch_layout(T, top_k).off_tile_hist)
        : nullptr;

    auto refresh_internal_scratch_locked = [&]() {
        if (!use_ext_scratch) {
            TORCH_CHECK(st.scratch_cap >= T && st.slots_fp32.defined(),
                        "moe_fp4_routed_prepped: call moe_fp4_router_prep first");
            x_fp8_ptr = st.x_fp8.data_ptr<std::uint8_t>();
            x_scale_ptr = st.x_scale.data_ptr<std::uint8_t>();
            expert_count_ptr = st.expert_count.data_ptr<std::int32_t>();
            expert_offset_ptr = st.expert_offset.data_ptr<std::int32_t>();
            sorted_slot_ptr = st.sorted_slot.data_ptr<std::int32_t>();
            active_experts_ptr = st.active_experts.data_ptr<std::int32_t>();
            num_active_ptr = st.num_active.data_ptr<std::int32_t>();
            th_ptr = st.tile_hist.data_ptr<std::int32_t>();
            l.in.x_fp8 = x_fp8_ptr;
            l.in.x_scale = x_scale_ptr;
            l.routing.expert_count = expert_count_ptr;
            l.routing.expert_offset = expert_offset_ptr;
            l.routing.sorted_slot = sorted_slot_ptr;
            l.routing.active_experts = active_experts_ptr;
            l.routing.num_active = num_active_ptr;
            if (high_t_bm > 0 && fused_combine && !use_direct_reduce_bf16) {
                high_t_bf16_slots_ptr = st.slots_fp32.data_ptr();
            }
        }
    };

    const at::Tensor* ext_scratch_ptr = use_ext_scratch ? &(*scratch) : nullptr;
    if (high_t_bm > 0) {
        // Serialize last_prep validation, optional routing/activation rebuild, and
        // High-T kernel launch on the same stream under Fp4MoeDeviceState::mu
        // (lock order: Fp4MoeDeviceState::mu -> HighTDeviceState::mu). Device-wide
        // High-T activation/h_bf16/counter buffers and Mid-T workspaces remain shared
        // per device; isolating external scratch alone is insufficient for concurrent
        // cross-stream calls without explicit CUDA stream synchronization.
        std::lock_guard<std::mutex> lock(st.mu);
        refresh_internal_scratch_locked();
        const void* cur_scratch_ptr = static_cast<const void*>(expert_count_ptr);
        const ScratchRange cur_scratch_range =
            make_scratch_range(use_ext_scratch, scratch, expert_count_ptr);
        const void* cur_ht_ptr = nullptr;
        std::uint64_t cur_ht_gen = 0u;
        bool graph_captured_act_write = false;
        fp4_high_t_act_buf_state(device, cur_ht_ptr, cur_ht_gen, graph_captured_act_write);

        const auto& lp = st.last_prep;
        const bool matched_prep = matches_last_prep_locked(
            lp, cur_scratch_ptr, ext_scratch_ptr, x_c, ti_c, stream, capturing, capture_id, T, kind);
        const bool eager_scratch_replay_hazard =
            (!capturing && is_scratch_graph_captured_locked(st, cur_scratch_range));
        const bool eager_act_replay_hazard = (!capturing && graph_captured_act_write);
        const bool prep_has_routing = matched_prep && lp.prepared_routing && !eager_scratch_replay_hazard;
        bool x_already_prepped =
            matched_prep && lp.prepared_high_t_x && !eager_act_replay_hazard &&
            (lp.high_t_act_ptr != nullptr) && (lp.high_t_act_ptr == cur_ht_ptr) &&
            (lp.high_t_buf_gen == cur_ht_gen);

        if (!prep_has_routing) {
            // Rebuild routing metadata (and High-T activations unless external prequant is provided)
            // whenever internal scratch was reallocated, an intervening prep overwrote state,
            // topk_ids/scratch changed, or eager execution overlaps a graph-captured scratch range.
            const void* ht_act_ptr = nullptr;
            std::uint64_t ht_act_gen = 0u;
            launch_moe_prep_sort_only(
                reinterpret_cast<const __nv_bfloat16*>(x_c.data_ptr()),
                ti_c.data_ptr<std::int32_t>(),
                expert_count_ptr,
                expert_offset_ptr,
                sorted_slot_ptr,
                active_experts_ptr,
                num_active_ptr,
                th_ptr,
                static_cast<int>(T),
                static_cast<int>(num_experts),
                top_k,
                stream,
                /*skip_quant=*/has_pq_fp8,
                &ht_act_ptr,
                &ht_act_gen);
            const bool wrote_ht = (ht_act_ptr != nullptr) && (ht_act_gen != 0u);
            record_last_prep_locked(
                st,
                cur_scratch_ptr,
                cur_scratch_range,
                ext_scratch_ptr,
                x_c,
                ti_c,
                ht_act_ptr,
                ht_act_gen,
                stream,
                capturing,
                capture_id,
                T,
                kind,
                /*prepared_routing=*/true,
                /*prepared_high_t_x=*/wrote_ht,
                /*prepared_mid_t_mxfp8=*/false);
            x_already_prepped = wrote_ht;
        }
        if (capturing) {
            mark_scratch_graph_captured_locked(st, cur_scratch_range);
        }
        if (high_t_overwrites_mid_t_mxfp8 &&
            scratch_ranges_overlap(st.last_prep.scratch_range, cur_scratch_range)) {
            // High-T BF16 slots start at off_sort_end == off_x_fp8 in external scratch,
            // overwriting any prior Mid-T MXFP8 activations in this scratch buffer.
            st.last_prep.prepared_mid_t_mxfp8 = false;
        }
        if (fused_combine) {
            const bool out_f32 = resolved_out_fp32;
            const bool sh_f32 = (combine_flags & 2) != 0;
            if (use_direct_reduce_bf16) {
                launch_moe_direct_reduce_seed_bf16(
                    sh_ptr, sh_f32, reinterpret_cast<__nv_bfloat16*>(combined_dst.data_ptr()),
                    static_cast<int>(T), stream);
                rc = launch_fp4_high_t(
                    l, tp, high_t_bm, /*bf16_slots=*/true, combined_dst.data_ptr(),
                    /*x_already_prepped=*/x_already_prepped, stream, pq_fp8_ptr, pq_sc_ptr, /*direct_reduce_bf16=*/true);
            } else {
                TORCH_CHECK(high_t_bf16_slots_ptr != nullptr,
                            "moe_fp4_routed_prepped: high_t_bf16_slots_ptr is null");
                rc = launch_fp4_high_t(
                    l, tp, high_t_bm, /*bf16_slots=*/true, high_t_bf16_slots_ptr,
                    /*x_already_prepped=*/x_already_prepped, stream, pq_fp8_ptr, pq_sc_ptr);
                if (rc == 0) {
                    launch_moe_combine_slots_bf16(
                        static_cast<const __nv_bfloat16*>(high_t_bf16_slots_ptr),
                        ti_c.data_ptr<std::int32_t>(),
                        sh_ptr,
                        sh_f32,
                        combined_dst.data_ptr(),
                        out_f32,
                        static_cast<int>(T),
                        top_k,
                        stream);
                }
            }
        } else {
            rc = launch_fp4_high_t(
                l, tp, high_t_bm, /*bf16_slots=*/bf16_slots, slots_out.data_ptr(),
                /*x_already_prepped=*/x_already_prepped, stream, pq_fp8_ptr, pq_sc_ptr);
        }
    } else {
        // Serialize Mid-T prep validation/rebuild and consumer kernel launch under
        // Fp4MoeDeviceState::mu on the same stream. Device-wide workspaces remain
        // shared per device; cross-stream callers require explicit stream sync.
        std::lock_guard<std::mutex> lock(st.mu);
        refresh_internal_scratch_locked();
        const void* cur_scratch_ptr = static_cast<const void*>(expert_count_ptr);
        const ScratchRange cur_scratch_range =
            make_scratch_range(use_ext_scratch, scratch, expert_count_ptr);
        const void* cur_ht_ptr = nullptr;
        std::uint64_t cur_ht_gen = 0u;
        bool graph_captured_act_write = false;
        fp4_high_t_act_buf_state(device, cur_ht_ptr, cur_ht_gen, graph_captured_act_write);

        const auto& lp = st.last_prep;
        const bool matched_prep = matches_last_prep_locked(
            lp, cur_scratch_ptr, ext_scratch_ptr, x_c, ti_c, stream, capturing, capture_id, T, kind);
        const bool eager_scratch_replay_hazard =
            (!capturing && is_scratch_graph_captured_locked(st, cur_scratch_range));
        const bool prep_has_mid_t_mxfp8 =
            matched_prep && lp.prepared_routing && lp.prepared_mid_t_mxfp8 && !eager_scratch_replay_hazard;
        if (!prep_has_mid_t_mxfp8) {
            const bool preserve_ht_x =
                matched_prep && lp.prepared_high_t_x && !(!capturing && graph_captured_act_write) &&
                (lp.high_t_act_ptr != nullptr) && (lp.high_t_act_ptr == cur_ht_ptr) &&
                (lp.high_t_buf_gen == cur_ht_gen);
            const void* prev_ht_ptr = preserve_ht_x ? lp.high_t_act_ptr : nullptr;
            const std::uint64_t prev_ht_gen = preserve_ht_x ? lp.high_t_buf_gen : 0u;
            launch_moe_fp4_prep(
                reinterpret_cast<const __nv_bfloat16*>(x_c.data_ptr()),
                ti_c.data_ptr<std::int32_t>(),
                x_fp8_ptr, x_scale_ptr,
                expert_count_ptr, expert_offset_ptr, sorted_slot_ptr, active_experts_ptr, num_active_ptr, th_ptr,
                static_cast<int>(T), static_cast<int>(num_experts), top_k, stream);
            record_last_prep_locked(
                st,
                cur_scratch_ptr,
                cur_scratch_range,
                ext_scratch_ptr,
                x_c,
                ti_c,
                prev_ht_ptr,
                prev_ht_gen,
                stream,
                capturing,
                capture_id,
                T,
                kind,
                /*prepared_routing=*/true,
                /*prepared_high_t_x=*/preserve_ht_x,
                /*prepared_mid_t_mxfp8=*/true);
        }
        if (capturing) {
            mark_scratch_graph_captured_locked(st, cur_scratch_range);
        }
        if (form_idx == 0) {
            rc = launch_fp4_low_lat_res8(l, tp, stream);
        } else if (tp == 4) {
            if (form_idx == 1) rc = launch_fp4_low_lat_g8(l, tp, stream);
            else if (form_idx == 2) rc = d3::launch<d3::Tp4G16>(l, stream);
            else if (form_idx == 3) rc = d3::launch<d3::Tp4G32>(l, stream);
            else rc = d3::launch<d3::Tp4G48>(l, stream);
        } else {
            if (form_idx == 1) {
                rc = (T <= 64) ? launch_fp4_low_lat_g8(l, tp, stream) : d3::launch<d3::Tp8G8>(l, stream);
            }
            else if (form_idx == 2) rc = d3::launch<d3::Tp8G16>(l, stream);
            else if (form_idx == 3) rc = d3::launch<d3::Tp8G32>(l, stream);
            else if (form_idx == 4) rc = d3::launch<d3::Tp8G48>(l, stream);
            else rc = d3::launch<d3::Tp8G64>(l, stream);
        }
    }
    TORCH_CHECK(rc == 0, "moe_fp4_routed_prepped: kernel launch failed with cudaError ", rc,
                " (", cudaGetErrorString(static_cast<cudaError_t>(rc)), ")");
    return fused_combine ? combined_dst : slots_out;
}

}  // namespace keel_deepseek_v41
