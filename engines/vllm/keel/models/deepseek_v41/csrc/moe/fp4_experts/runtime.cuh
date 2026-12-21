#pragma once

// Lean runtime helpers for Keel DeepSeek V4.1 SM90a fp4_moe / fp4_low_lat kernels.

#include "moe/fp4_experts/experts_mid_t.cuh"
#include "moe/fp4_experts/tile_select.h"

#include <mutex>
#include <unordered_map>
#include <unordered_set>

namespace deepseek_v41::kernels::sm90a::moe::fp4 {

struct Packed {
    std::uint8_t* w13 = nullptr;
    std::uint8_t* w2 = nullptr;
    RoutedWeights routed_weights = RoutedWeights::b1;
};

struct Workspace {
    std::size_t h, hscale, part, tile_cnt, ready, done, p2next, rt_done, total;
};

inline cudaError_t device_sms(int device, bool initialize, int& sms) {
    static std::mutex mutex;
    static std::unordered_map<int, int> counts;
    const std::lock_guard lock(mutex);
    const auto it = counts.find(device);
    if (it != counts.end()) {
        sms = it->second;
        return cudaSuccess;
    }
    if (!initialize) return cudaErrorNotReady;
    const cudaError_t status = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
    if (status == cudaSuccess) counts.emplace(device, sms);
    return status;
}

inline int device_sms() {
    int device, sms;
    if (cudaGetDevice(&device) != cudaSuccess || device_sms(device, true, sms) != cudaSuccess) return 0;
    return sms;
}

template <auto Kernel, int Smem>
cudaError_t launch_sms(bool prepare, int& sms) {
    int device;
    cudaError_t status = cudaGetDevice(&device);
    if (status != cudaSuccess) return status;
    status = device_sms(device, prepare, sms);
    if (status != cudaSuccess || !prepare) return status;

    static std::mutex mutex;
    static std::unordered_set<int> prepared;
    const std::lock_guard lock(mutex);
    if (prepared.find(device) != prepared.end()) return cudaSuccess;
    status = cudaFuncSetAttribute(Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Smem);
    if (status == cudaSuccess) prepared.insert(device);
    return status;
}

template <auto Kernel, int Smem>
int prepare_instance(const MoeLaunch&, cudaStream_t) {
    int sms;
    return static_cast<int>(launch_sms<Kernel, Smem>(true, sms));
}

template <class C, int PartCopies = 1>
inline Workspace workspace_layout(int capacity, int top_k, int sms) {
    Workspace w{};
    const std::size_t slots = static_cast<std::size_t>(capacity) * top_k;
    auto take = [&](std::size_t bytes) {
        const std::size_t at = w.total;
        w.total += (bytes + 255) / 256 * 256;
        return at;
    };
    const LayerKind kind = top_k == LayerShape<LayerKind::main>::top_k ? LayerKind::main : LayerKind::draft;
    const std::size_t max_v = C::max_virtual(fp4_capacity_limit<C>(kind), top_k);
    w.tile_cnt = take(max_v * C::TILES * sizeof(int));
    w.ready = take(max_v * sizeof(int));
    w.done = take(sizeof(int));
    w.p2next = take(2 * sizeof(int));
    w.rt_done = take(kRowTiles * sizeof(int));
    w.part = take(static_cast<std::size_t>(sms) * C::WGS * 128 * C::NA * sizeof(float) * PartCopies);
    w.h = take(slots * C::D);
    w.hscale = take(slots * kHsStride);
    return w;
}

template <class C>
inline Workspace workspace_layout(int capacity, int top_k) {
    return workspace_layout<C>(capacity, top_k, device_sms());
}

template <class C, int TopK, int PartCopies>
std::size_t workspace_bytes(int capacity, const ParallelConfig&) {
    const int sms = device_sms();
    return sms > 0 && capacity >= 0 ? workspace_layout<C, PartCopies>(capacity, TopK, sms).total : 0;
}

template <class C, int TopK, int PartCopies>
WorkspaceRequest workspace_request(std::uint32_t capacity, const ParallelConfig&, std::uint16_t) {
    const int sms = device_sms();
    if (sms <= 0) return {};
    const auto layout = workspace_layout<C, PartCopies>(static_cast<int>(capacity), TopK, sms);
    return {"fp4_moe", layout.total, 256, WorkspaceRequest::Init::zero_once,
            WorkspaceRequest::Sharing::serial, 0, layout.part};
}

template <class C, int PartCopies = 1>
void declare_workspace(MoeVariant& v) {
    const bool main = v.kind == LayerKind::main;
    v.workspace_bytes = main ? &workspace_bytes<C, LayerShape<LayerKind::main>::top_k, PartCopies>
                             : &workspace_bytes<C, LayerShape<LayerKind::draft>::top_k, PartCopies>;
    v.workspace_request = main ? &workspace_request<C, LayerShape<LayerKind::main>::top_k, PartCopies>
                               : &workspace_request<C, LayerShape<LayerKind::draft>::top_k, PartCopies>;
    v.pdl_decl = [](std::uint16_t) {
        return PdlDecl{true, C::GATHER ? PreWaitReads::weights_only : PreWaitReads::upstream_n2};
    };
}

template <class C>
void label_b1(MoeVariant& v) {
    static_assert(C::W1 == 16, "the B1 layout has w13 blocks of 16 k32 groups");
    v.routed_weights = RoutedWeights::b1;
    v.pack_layout = kPackLayoutB1;
}

template <class C>
int pack(const CanonicalLayer&, const ParallelConfig&, void**, std::size_t*) {
    return static_cast<int>(cudaErrorNotSupported);
}

inline void release(void*) {}

template <class C>
int launch(const MoeLaunch& l, cudaStream_t stream) {
    if (l.parallel.mode != ParallelMode::expert_tp || l.parallel.tp != kIntermediate / C::D)
        return static_cast<int>(cudaErrorInvalidValue);
    const bool host_rows = l.in.row_count == nullptr;
    const int top_k = l.kind == LayerKind::main ? 6 : 3;
    if (host_rows && (!C::GATHER && l.in.rows > C::NT)) return static_cast<int>(cudaErrorInvalidValue);
    if (C::GATHER && !fp4_supports_capacity<C>(l.in.capacity, l.kind))
        return static_cast<int>(cudaErrorInvalidValue);
    constexpr int smem = static_cast<int>(smem_bytes<C>());
    const bool fused_combine = (l.combined_out != nullptr);
    int sms;
    const cudaError_t status = fused_combine
                                   ? launch_sms<&experts_fp4_mid_t_kernel<C, 0, true>, smem>(host_rows, sms)
                                   : launch_sms<&experts_fp4_mid_t_kernel<C, 0, false>, smem>(host_rows, sms);
    if (status != cudaSuccess) return static_cast<int>(status);
    const Workspace w = workspace_layout<C>(l.in.capacity, top_k, sms);
    auto* ws = static_cast<std::uint8_t*>(l.workspace);
    const auto* pk = static_cast<const Packed*>(l.packed);
    Params p;
    p.x_before_wait = false;
    p.x_fp8 = l.in.x_fp8;
    p.x_scale = l.in.x_scale;
    p.rows = l.in.rows;
    p.row_count = l.in.row_count;
    p.top_k = top_k;
    p.experts = l.kind == LayerKind::main ? 384 : 128;
    p.expert_count = l.routing.expert_count;
    p.expert_offset = l.routing.expert_offset;
    p.sorted_slot = l.routing.sorted_slot;
    p.active_experts = l.routing.active_experts;
    p.num_active = l.routing.num_active;
    p.topk_weight = l.routing.topk_weight;
    p.topk_idx = l.routing.topk_idx;
    p.w13 = pk->w13;
    p.w2 = pk->w2;
    p.slots = l.slots.rows;
    p.h_fp8 = ws + w.h;
    p.h_scale = ws + w.hscale;
    p.part = reinterpret_cast<float*>(ws + w.part);
    p.tile_cnt = reinterpret_cast<int*>(ws + w.tile_cnt);
    p.ready = reinterpret_cast<int*>(ws + w.ready);
    p.workers_done = reinterpret_cast<int*>(ws + w.done);
    p.p2_next = reinterpret_cast<int*>(ws + w.p2next);
    p.rt_done = reinterpret_cast<int*>(ws + w.rt_done);
    p.shared_out = l.shared_out;
    p.combined_out = l.combined_out;
    p.combine_flags = l.combine_flags;
    const int grid_sms = (l.reserve_sms > 0 && sms - l.reserve_sms >= 16) ? (sms - l.reserve_sms) : sms;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(grid_sms);
    cfg.blockDim = dim3(C::kThreads);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = l.pdl ? 1 : 0;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    if (fused_combine) {
        return static_cast<int>(cudaLaunchKernelEx(&cfg, experts_fp4_mid_t_kernel<C, 0, true>, p));
    }
    return static_cast<int>(cudaLaunchKernelEx(&cfg, experts_fp4_mid_t_kernel<C, 0, false>, p));
}

// KB=4 three-worker configs + large-group configs.
using Tp4Res8 = Cfg<576, 8, 16, 2, 3, false, 4>;
using Tp4G8 = Cfg<576, 8, 16, 2, 3, true, 4>;
using Tp8Res8 = Cfg<288, 8, 16, 2, 3, false, 4>;
using Tp8G8 = Cfg<288, 8, 16, 2, 3, true, 4>;
using Tp4G16 = Cfg<576, 16, 16, 4, 2, true, 4, 1>;
using Tp4G32 = Cfg<576, 32, 16, 2, 2, true, 2, 1>;
using Tp4G48 = Cfg<576, 48, 16, 2, 2, true, 2, 1>;
using Tp8G16 = Cfg<288, 16, 16, 4, 2, true, 4, 1>;
using Tp8G32 = Cfg<288, 32, 16, 3, 2, true, 2, 1>;
using Tp8G48 = Cfg<288, 48, 16, 2, 2, true, 2, 1>;
using Tp8G64 = Cfg<288, 64, 16, 2, 2, true, 1, 1>;

}  // namespace deepseek_v41::kernels::sm90a::moe::fp4
